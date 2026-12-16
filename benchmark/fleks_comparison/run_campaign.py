#!/usr/bin/env python3
"""
Automated performance campaign comparing LingXiaoPIC.jl vs FLEKS
on 2D Fadeev magnetic reconnection (Hybrid-PIC and Semi-Implicit Full-PIC)
across 1x1, 2x1, and 2x2 (MPI x threads) with 3 repeats each.
"""

import csv
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
LINGXIAO_ROOT = BASE_DIR.parent.parent
FLEKS_ROOT = Path("/home/hyzhou/simulation/FLEKS")
FLEKS_EXE = FLEKS_ROOT / "bin" / "FLEKS.exe"
MPIRUN_SYSTEM = "/usr/bin/mpirun"
RESULTS_DIR = BASE_DIR / "results"
RUN_TMP_DIR = BASE_DIR / "run_tmp"

CONFIGS = [
    ("1x1", 1, 1),
    ("2x1", 2, 1),
    ("2x2", 2, 2),
]
REPEATS = 3

SOLVERS = {
    "hybrid": {
        "label": "Hybrid-PIC",
        "param_file": BASE_DIR / "PARAM.in.fadeev_hybrid",
        "julia_script": BASE_DIR / "bench_fadeev_hybrid.jl",
        "nsteps": 600,
        "np_init": 204800,
        "phases": ["particle_push", "moment_deposition", "field_advance", "other"],
    },
    "fullpic": {
        "label": "Semi-Implicit Full-PIC",
        "param_file": BASE_DIR / "PARAM.in.fadeev_pic",
        "julia_script": BASE_DIR / "bench_fadeev_pic.jl",
        "nsteps": 200,
        "np_init": 409600,
        "phases": ["mass_matrix", "gmres_E_solve", "particle_push", "field_update_and_moments", "other"],
    },
}


def get_mpich_mpiexec() -> str:
    cmd = [
        "julia",
        f"--project={BASE_DIR}",
        "-e",
        "using AMReX; print(getfield(AMReX.jlamrex_jll, Symbol(AMReX.jlamrex_jll.MPIPreferences.binary)).mpiexec().exec[1])",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return res.stdout.strip()


def parse_fleks_tinyprofiler(stdout: str, nsteps: int) -> dict:
    total_m = re.search(
        r"TinyProfiler total time across processes \[min\.\.\.avg\.\.\.max\]:\s*([0-9.eE+-]+)\s*\.\.\.\s*([0-9.eE+-]+)\s*\.\.\.\s*([0-9.eE+-]+)",
        stdout,
    )
    if not total_m:
        raise RuntimeError("Could not parse TinyProfiler total time from FLEKS output")
    total_e2e_max = float(total_m.group(3))

    # Extract the second table (Incl. Min / Incl. Avg / Incl. Max)
    incl_idx = stdout.find("Incl. Min")
    if incl_idx < 0:
        raise RuntimeError("Could not find TinyProfiler Inclusive table in FLEKS output")
    incl_block = stdout[incl_idx:]
    # Stop at the closing dashed line after data rows
    lines = incl_block.splitlines()
    incl = {}
    in_rows = False
    for line in lines:
        s = line.strip()
        if s.startswith("---"):
            if not in_rows:
                in_rows = True
                continue
            else:
                break
        if in_rows and s:
            parts = s.split()
            if len(parts) >= 6:
                name = parts[0]
                try:
                    ncalls = int(parts[1])
                    incl_max = float(parts[4])
                    incl[name] = (ncalls, incl_max)
                except ValueError:
                    pass

    if "Domain::update" not in incl:
        raise RuntimeError("Domain::update not found in FLEKS TinyProfiler Inclusive table")

    domain_calls, domain_wall = incl["Domain::update"]
    if domain_calls != nsteps:
        raise RuntimeError(f"Expected Domain::update NCalls={nsteps}, got {domain_calls}")

    # Parse MPI / OMP banners
    mpi_m = re.search(r"MPI initialized with (\d+) MPI processes", stdout)
    omp_m = re.search(r"OMP initialized with (\d+) OMP threads", stdout)
    nprocs = int(mpi_m.group(1)) if mpi_m else -1
    nthreads = int(omp_m.group(1)) if omp_m else -1

    return {
        "nprocs": nprocs,
        "nthreads": nthreads,
        "wall_s": domain_wall,
        "e2e_wall_s": total_e2e_max,
        "incl": incl,
    }


def extract_fleks_phases(solver: str, incl: dict, wall_s: float, nsteps: int) -> dict:
    def get_t(name: str, scale_to_nsteps: bool = False) -> float:
        if name not in incl:
            return 0.0
        ncalls, val = incl[name]
        if scale_to_nsteps and ncalls > nsteps and ncalls > 0:
            return val * (nsteps / ncalls)
        return val

    if solver == "hybrid":
        push = get_t("Pic::mover")
        moments = get_t("Pic::sum_moments", scale_to_nsteps=True)
        field = get_t("Pic::update_B_hybrid")
        other = max(0.0, wall_s - (push + moments + field))
        return {
            "particle_push": push,
            "moment_deposition": moments,
            "field_advance": field,
            "other": other,
        }
    else:
        mm = get_t("Pic::calc_mass_matrix")
        esolve = get_t("Pic::update_E_impl")
        push = get_t("Pic::mover")
        fum = get_t("Pic::update_B") + get_t("Pic::sum_moments", scale_to_nsteps=True)
        other = max(0.0, wall_s - (mm + esolve + push + fum))
        return {
            "mass_matrix": mm,
            "gmres_E_solve": esolve,
            "particle_push": push,
            "field_update_and_moments": fum,
            "other": other,
        }


def extract_julia_phases(solver: str, timers: dict, wall_s: float) -> dict:
    if solver == "hybrid":
        push = timers.get("step_hybrid!/push_particles!", 0.0)
        moments = timers.get("step_hybrid!/sum_all_species_moments!", 0.0)
        field = timers.get("step_hybrid!/update_B_hybrid!", 0.0)
        other = max(0.0, wall_s - (push + moments + field))
        return {
            "particle_push": push,
            "moment_deposition": moments,
            "field_advance": field,
            "other": other,
        }
    else:
        mm = timers.get("step_implicit_pic!/calc_mass_matrix!", 0.0)
        esolve = timers.get("step_implicit_pic!/solve_implicit_E!", 0.0)
        push = timers.get("step_implicit_pic!/push_particles_implicit_pc!", 0.0)
        fum = timers.get("step_implicit_pic!/update_fields_from_E_theta!", 0.0) + timers.get(
            "step_implicit_pic!/sum_implicit_species_moments!", 0.0
        )
        other = max(0.0, wall_s - (mm + esolve + push + fum))
        return {
            "mass_matrix": mm,
            "gmres_E_solve": esolve,
            "particle_push": push,
            "field_update_and_moments": fum,
            "other": other,
        }


def run_fleks(solver: str, cfg_name: str, nr: int, nt: int, rep: int) -> dict:
    spec = SOLVERS[solver]
    workdir = RUN_TMP_DIR / f"fleks_{solver}_{cfg_name}_r{rep}"
    if workdir.exists():
        shutil.rmtree(workdir)
    workdir.mkdir(parents=True)
    shutil.copy2(spec["param_file"], workdir / "PARAM.in")

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(nt)
    env["OMP_PROC_BIND"] = "close"
    env["OMP_PLACES"] = "cores"

    cmd = [MPIRUN_SYSTEM, "-np", str(nr), str(FLEKS_EXE)]
    t0 = time.perf_counter()
    res = subprocess.run(cmd, cwd=workdir, env=env, capture_output=True, text=True)
    proc_wall = time.perf_counter() - t0
    (workdir / "stdout.log").write_text(res.stdout + "\n--- STDERR ---\n" + res.stderr)
    if res.returncode != 0:
        raise RuntimeError(f"FLEKS failed ({solver} {cfg_name} r{rep}):\n{res.stderr}\n{res.stdout[-1500:]}")

    parsed = parse_fleks_tinyprofiler(res.stdout, spec["nsteps"])
    if parsed["nprocs"] != nr or parsed["nthreads"] != nt:
        raise RuntimeError(
            f"FLEKS config mismatch: expected {nr}x{nt}, got {parsed['nprocs']}x{parsed['nthreads']}"
        )

    phases = extract_fleks_phases(solver, parsed["incl"], parsed["wall_s"], spec["nsteps"])
    return {
        "solver": solver,
        "code": "fleks",
        "config": cfg_name,
        "nprocs": nr,
        "nthreads": nt,
        "repeat": rep,
        "nsteps": spec["nsteps"],
        "np_init": spec["np_init"],
        "wall_s": parsed["wall_s"],
        "startup_or_e2e_s": parsed["e2e_wall_s"],
        "proc_wall_s": proc_wall,
        "phases": phases,
    }


def run_lingxiaopic(solver: str, cfg_name: str, nr: int, nt: int, rep: int, mpiexec: str) -> dict:
    spec = SOLVERS[solver]
    workdir = RUN_TMP_DIR / f"jl_{solver}_{cfg_name}_r{rep}"
    if workdir.exists():
        shutil.rmtree(workdir)
    workdir.mkdir(parents=True)

    env = os.environ.copy()
    env.pop("LD_LIBRARY_PATH", None)
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"

    cmd = [
        mpiexec,
        "-n",
        str(nr),
        "julia",
        "-t",
        str(nt),
        f"--project={BASE_DIR}",
        str(spec["julia_script"]),
        f"--nsteps={spec['nsteps']}",
        "--warmup=2",
    ]
    t0 = time.perf_counter()
    res = subprocess.run(cmd, cwd=LINGXIAO_ROOT, env=env, capture_output=True, text=True)
    proc_wall = time.perf_counter() - t0
    (workdir / "stdout.log").write_text(res.stdout + "\n--- STDERR ---\n" + res.stderr)
    if res.returncode != 0:
        raise RuntimeError(
            f"LingXiaoPIC failed ({solver} {cfg_name} r{rep}):\n{res.stderr}\n{res.stdout[-1500:]}"
        )

    m = re.search(r"BENCH_JSON:\s*(\{.*\})", res.stdout)
    if not m:
        raise RuntimeError(f"Missing BENCH_JSON in LingXiaoPIC output ({solver} {cfg_name} r{rep})")
    data = json.loads(m.group(1))
    if data["nprocs"] != nr or data["nthreads"] != nt:
        raise RuntimeError(
            f"LingXiaoPIC config mismatch: expected {nr}x{nt}, got {data['nprocs']}x{data['nthreads']}"
        )

    phases = extract_julia_phases(solver, data["timers_s"], data["wall_s"])
    return {
        "solver": solver,
        "code": "lingxiaopic",
        "config": cfg_name,
        "nprocs": nr,
        "nthreads": nt,
        "repeat": rep,
        "nsteps": spec["nsteps"],
        "np_init": data["np_init"],
        "np_final": data["np_final"],
        "E_B_init": data["E_B_init"],
        "E_B_final": data["E_B_final"],
        "E_E_final": data["E_E_final"],
        "E_kin_init": data["E_kin_init"],
        "E_kin_final": data["E_kin_final"],
        "gmres_iters_mean": data.get("gmres_iters_mean", ""),
        "wall_s": data["wall_s"],
        "startup_or_e2e_s": data["startup_warmup_s"],
        "proc_wall_s": proc_wall,
        "phases": phases,
    }


def write_csvs(raw_rows: list) -> tuple[list, list]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. raw_runs.csv
    raw_fields = [
        "solver", "code", "config", "nprocs", "nthreads", "repeat", "nsteps", "np_init",
        "wall_s", "ms_per_step", "us_per_part_step", "startup_or_e2e_s", "proc_wall_s",
    ]
    with open(RESULTS_DIR / "raw_runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=raw_fields)
        w.writeheader()
        for r in raw_rows:
            ms_step = (r["wall_s"] * 1000.0) / r["nsteps"]
            us_pps = (r["wall_s"] * 1.0e6) / (r["np_init"] * r["nsteps"])
            w.writerow({
                "solver": r["solver"],
                "code": r["code"],
                "config": r["config"],
                "nprocs": r["nprocs"],
                "nthreads": r["nthreads"],
                "repeat": r["repeat"],
                "nsteps": r["nsteps"],
                "np_init": r["np_init"],
                "wall_s": f"{r['wall_s']:.6f}",
                "ms_per_step": f"{ms_step:.4f}",
                "us_per_part_step": f"{us_pps:.5f}",
                "startup_or_e2e_s": f"{r['startup_or_e2e_s']:.6f}",
                "proc_wall_s": f"{r['proc_wall_s']:.6f}",
            })

    # 2. summary.csv
    summary_rows = []
    phase_rows = []
    # Group by (solver, code, config)
    grouped = {}
    for r in raw_rows:
        grouped.setdefault((r["solver"], r["code"], r["config"]), []).append(r)

    serial_medians = {}
    for solver in SOLVERS:
        for code in ("fleks", "lingxiaopic"):
            walls = [r["wall_s"] for r in grouped[(solver, code, "1x1")]]
            serial_medians[(solver, code)] = statistics.median(walls)

    fleks_medians = {}
    for solver in SOLVERS:
        for cfg_name, _, _ in CONFIGS:
            walls = [r["wall_s"] for r in grouped[(solver, "fleks", cfg_name)]]
            fleks_medians[(solver, cfg_name)] = statistics.median(walls)

    for solver in SOLVERS:
        spec = SOLVERS[solver]
        for code in ("fleks", "lingxiaopic"):
            for cfg_name, nr, nt in CONFIGS:
                runs = grouped[(solver, code, cfg_name)]
                walls = [r["wall_s"] for r in runs]
                med = statistics.median(walls)
                mn = min(walls)
                mx = max(walls)
                ms_step = (med * 1000.0) / spec["nsteps"]
                us_pps = (med * 1.0e6) / (spec["np_init"] * spec["nsteps"])
                speedup = serial_medians[(solver, code)] / med
                eff = speedup / (nr * nt)
                ratio_vs_fleks = med / fleks_medians[(solver, cfg_name)]
                med_startup_e2e = statistics.median([r["startup_or_e2e_s"] for r in runs])

                summary_rows.append({
                    "solver": solver,
                    "code": code,
                    "config": cfg_name,
                    "nprocs": nr,
                    "nthreads": nt,
                    "nsteps": spec["nsteps"],
                    "np_init": spec["np_init"],
                    "median_wall_s": med,
                    "min_wall_s": mn,
                    "max_wall_s": mx,
                    "ms_per_step": ms_step,
                    "us_per_part_step": us_pps,
                    "speedup_vs_1x1": speedup,
                    "parallel_efficiency": eff,
                    "ratio_vs_fleks": ratio_vs_fleks,
                    "median_startup_or_e2e_s": med_startup_e2e,
                })

                for ph in spec["phases"]:
                    ph_vals = [r["phases"][ph] for r in runs]
                    ph_med = statistics.median(ph_vals)
                    ph_pct = 100.0 * ph_med / med if med > 0 else 0.0
                    phase_rows.append({
                        "solver": solver,
                        "code": code,
                        "config": cfg_name,
                        "phase": ph,
                        "median_s": ph_med,
                        "share_pct": ph_pct,
                    })

    sum_fields = [
        "solver", "code", "config", "nprocs", "nthreads", "nsteps", "np_init",
        "median_wall_s", "min_wall_s", "max_wall_s", "ms_per_step", "us_per_part_step",
        "speedup_vs_1x1", "parallel_efficiency", "ratio_vs_fleks", "median_startup_or_e2e_s",
    ]
    with open(RESULTS_DIR / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=sum_fields)
        w.writeheader()
        for row in summary_rows:
            w.writerow({
                k: (f"{v:.6f}" if isinstance(v, float) else v)
                for k, v in row.items()
            })

    ph_fields = ["solver", "code", "config", "phase", "median_s", "share_pct"]
    with open(RESULTS_DIR / "phase_breakdown.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=ph_fields)
        w.writeheader()
        for row in phase_rows:
            w.writerow({
                k: (f"{v:.6f}" if isinstance(v, float) else v)
                for k, v in row.items()
            })

    return summary_rows, phase_rows


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    RUN_TMP_DIR.mkdir(parents=True, exist_ok=True)

    mpiexec = get_mpich_mpiexec()
    print(f"Resolved MPICH mpiexec: {mpiexec}")
    print(f"FLEKS executable: {FLEKS_EXE}")

    raw_rows = []
    total_runs = len(SOLVERS) * 2 * len(CONFIGS) * REPEATS
    idx = 0

    for solver in ("hybrid", "fullpic"):
        for cfg_name, nr, nt in CONFIGS:
            for rep in range(1, REPEATS + 1):
                idx += 1
                print(f"[{idx}/{total_runs}] FLEKS {solver} {cfg_name} repeat {rep}...", flush=True)
                r_f = run_fleks(solver, cfg_name, nr, nt, rep)
                print(f"    -> wall_s={r_f['wall_s']:.4f}s (e2e={r_f['startup_or_e2e_s']:.4f}s)", flush=True)
                raw_rows.append(r_f)

                idx += 1
                print(f"[{idx}/{total_runs}] LingXiaoPIC {solver} {cfg_name} repeat {rep}...", flush=True)
                r_j = run_lingxiaopic(solver, cfg_name, nr, nt, rep, mpiexec)
                print(f"    -> wall_s={r_j['wall_s']:.4f}s (startup+warmup={r_j['startup_or_e2e_s']:.2f}s)", flush=True)
                raw_rows.append(r_j)

    summary_rows, phase_rows = write_csvs(raw_rows)
    print("\n=== SUMMARY ===")
    for s in summary_rows:
        print(
            f"{s['solver']:8s} {s['code']:12s} {s['config']:4s} "
            f"med={s['median_wall_s']:.4f}s [{s['min_wall_s']:.4f}, {s['max_wall_s']:.4f}] "
            f"ms/step={s['ms_per_step']:.3f} us/pps={s['us_per_part_step']:.4f} "
            f"speedup={s['speedup_vs_1x1']:.2f}x eff={s['parallel_efficiency']*100:.1f}% "
            f"ratio_vs_fleks={s['ratio_vs_fleks']:.3f}x"
        )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Memory usage and high-water-mark comparison campaign for LingXiaoPIC.jl vs FLEKS
on 2D Fadeev reconnection (Hybrid-PIC 600 steps, Full-PIC 200 steps) across
1x1, 2x1, and 2x2 (MPI x threads) with 2 repeats each + FLEKS runtime floor runs.
"""

import csv
import json
import os
import re
import shutil
import statistics
import subprocess
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
LINGXIAO_ROOT = BASE_DIR.parent.parent
FLEKS_EXE = Path("/home/hyzhou/simulation/FLEKS/bin/FLEKS.exe")
MPIRUN_SYSTEM = "/usr/bin/mpirun"
RESULTS_DIR = BASE_DIR / "results"
RUN_TMP_DIR = BASE_DIR / "run_tmp_mem"

CONFIGS = [
    ("1x1", 1, 1),
    ("2x1", 2, 1),
    ("2x2", 2, 2),
]
REPEATS = 2
SAMPLE_EVERY = 50

SOLVERS = {
    "hybrid": {
        "param_file": BASE_DIR / "PARAM.in.fadeev_hybrid",
        "nsteps": 600,
    },
    "fullpic": {
        "param_file": BASE_DIR / "PARAM.in.fadeev_pic",
        "nsteps": 200,
    },
}

BYTE_UNITS = {
    "B": 1.0,
    "KiB": 1024.0,
    "MiB": 1024.0**2,
    "GiB": 1024.0**3,
    "TiB": 1024.0**4,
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


def parse_rank_maxrss_mib(stderr_and_stdout: str, expected_ranks: int) -> dict:
    vals_kb = [int(m.group(1)) for m in re.finditer(r"RANK_TIME_MAXRSS_KB=(\d+)", stderr_and_stdout)]
    if len(vals_kb) != expected_ranks:
        raise RuntimeError(
            f"Expected {expected_ranks} RANK_TIME_MAXRSS_KB lines, got {len(vals_kb)}: {vals_kb}"
        )
    vals_mib = [v / 1024.0 for v in vals_kb]
    return {
        "min_mib": min(vals_mib),
        "avg_mib": sum(vals_mib) / len(vals_mib),
        "max_mib": max(vals_mib),
        "sum_mib": sum(vals_mib),
    }


def make_fleks_param_with_lb(src_param: Path, sample_every: int) -> str:
    text = src_param.read_text()
    # Add dnReportLB and doCompact under #MONITOR
    pattern = r"(#MONITOR\s*\n\s*\d+\s+dnReport)\s*\n"
    replacement = rf"\1\n{sample_every:<24d}dnReportLB\nT                       doCompact\n"
    new_text, count = re.subn(pattern, replacement, text, count=1)
    if count != 1:
        raise RuntimeError(f"Could not patch #MONITOR in {src_param}")
    return new_text


def make_fleks_floor_param(src_param: Path) -> str:
    text = make_fleks_param_with_lb(src_param, 1)
    text = re.sub(r"64\s+nCellX", "16                      nCellX", text)
    text = re.sub(r"32\s+nCellY", "16                      nCellY", text)
    text = re.sub(r"16\s+maxBlockSizeX", "8                       maxBlockSizeX", text)
    text = re.sub(r"16\s+maxBlockSizeY", "8                       maxBlockSizeY", text)
    text = re.sub(r"10\s+nParticle per cell in X", "1                       nParticle per cell in X", text)
    text = re.sub(r"10\s+nParticle per cell in Y", "1                       nParticle per cell in Y", text)
    text = re.sub(r"600\s+MaxIter", "1                       MaxIter", text)
    return text


def parse_fleks_load_balance_rss(stdout: str, sample_every: int, nprocs: int) -> list:
    # Each report has: |Memory(MB)          |          57.8 |         57.8 |         57.9 |         0|
    matches = re.findall(
        r"\|\s*Memory\(MB\)\s*\|\s*([0-9.eE+-]+)\s*\|\s*([0-9.eE+-]+)\s*\|\s*([0-9.eE+-]+)\s*\|\s*\d+\s*\|",
        stdout,
    )
    out = []
    for idx, (mn, av, mx) in enumerate(matches, start=1):
        step = idx * sample_every
        # Note: FLEKS utility read_mem_usage() divides by 1024*1024, so its "MB" is actually MiB.
        avg_mib = float(av)
        out.append({
            "step": step,
            "rss_min_mib": float(mn),
            "rss_avg_mib": avg_mib,
            "rss_max_mib": float(mx),
            "rss_sum_mib": avg_mib * nprocs,
        })
    return out


def parse_fleks_arena_tables(stdout: str) -> list:
    # Parse Async Memory Usage, Pinned Memory Usage, Cpu Memory Usage blocks
    arenas = []
    lines = stdout.splitlines()
    i = 0
    while i < len(lines):
        m = re.match(r"^(Async Memory|Pinned Memory|Cpu Memory)\s+Usage:\s*$", lines[i].strip())
        if not m:
            i += 1
            continue
        arena_name = m.group(1)
        # Expect dashed line, header line, dashed line, data rows, dashed line
        if i + 3 >= len(lines):
            break
        header = lines[i + 2].strip()
        is_multi = "MaxMem max" in header
        j = i + 4
        while j < len(lines) and not lines[j].strip().startswith("---"):
            row = lines[j].strip()
            if row:
                toks = row.split()
                # Multi-rank: Name Nalloc AvgMem(min,avg,max -> 6 toks) MaxMem(min,avg,max -> 6 toks) => 13 trailing toks
                # Single-rank: Name Nalloc AvgMem(2 toks) MaxMem(2 toks) => 5 trailing toks
                n_trail = 13 if is_multi else 5
                if len(toks) > n_trail:
                    region = " ".join(toks[: len(toks) - n_trail])
                    trail = toks[len(toks) - n_trail :]
                    nalloc = int(trail[0])
                    if is_multi:
                        avg_b = float(trail[5]) * BYTE_UNITS[trail[6]]
                        max_b = float(trail[11]) * BYTE_UNITS[trail[12]]
                    else:
                        avg_b = float(trail[1]) * BYTE_UNITS[trail[2]]
                        max_b = float(trail[3]) * BYTE_UNITS[trail[4]]
                    arenas.append({
                        "arena": arena_name,
                        "region": region,
                        "nalloc": nalloc,
                        "avg_mem_max_mib": avg_b / (1024.0**2),
                        "max_mem_max_mib": max_b / (1024.0**2),
                    })
            j += 1
        i = j + 1
    return arenas


def run_fleks_floor(cfg_name: str, nr: int, nt: int) -> dict:
    workdir = RUN_TMP_DIR / f"fleks_floor_{cfg_name}"
    if workdir.exists():
        shutil.rmtree(workdir)
    workdir.mkdir(parents=True)
    (workdir / "PARAM.in").write_text(make_fleks_floor_param(SOLVERS["hybrid"]["param_file"]))

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(nt)
    env["OMP_PROC_BIND"] = "close"
    env["OMP_PLACES"] = "cores"

    cmd = [
        MPIRUN_SYSTEM,
        "-np",
        str(nr),
        "/usr/bin/time",
        "-f",
        "RANK_TIME_MAXRSS_KB=%M",
        str(FLEKS_EXE),
        "tiny_profiler.print_threshold=0",
    ]
    res = subprocess.run(cmd, cwd=workdir, env=env, capture_output=True, text=True)
    combined = res.stdout + "\n" + res.stderr
    (workdir / "run.log").write_text(combined)
    if res.returncode != 0:
        raise RuntimeError(f"FLEKS floor failed ({cfg_name}):\n{combined[-1500:]}")
    return parse_rank_maxrss_mib(combined, nr)


def run_fleks_mem(solver: str, cfg_name: str, nr: int, nt: int, rep: int, floor_stats: dict) -> tuple[dict, list, list]:
    spec = SOLVERS[solver]
    workdir = RUN_TMP_DIR / f"fleks_{solver}_{cfg_name}_r{rep}"
    if workdir.exists():
        shutil.rmtree(workdir)
    workdir.mkdir(parents=True)
    (workdir / "PARAM.in").write_text(make_fleks_param_with_lb(spec["param_file"], SAMPLE_EVERY))

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(nt)
    env["OMP_PROC_BIND"] = "close"
    env["OMP_PLACES"] = "cores"

    cmd = [
        MPIRUN_SYSTEM,
        "-np",
        str(nr),
        "/usr/bin/time",
        "-f",
        "RANK_TIME_MAXRSS_KB=%M",
        str(FLEKS_EXE),
        "tiny_profiler.print_threshold=0",
    ]
    res = subprocess.run(cmd, cwd=workdir, env=env, capture_output=True, text=True)
    combined = res.stdout + "\n" + res.stderr
    (workdir / "run.log").write_text(combined)
    if res.returncode != 0:
        raise RuntimeError(f"FLEKS mem failed ({solver} {cfg_name} r{rep}):\n{combined[-1500:]}")

    os_rss = parse_rank_maxrss_mib(combined, nr)
    ts = parse_fleks_load_balance_rss(res.stdout, SAMPLE_EVERY, nr)
    expected_pts = spec["nsteps"] // SAMPLE_EVERY
    if len(ts) != expected_pts:
        raise RuntimeError(
            f"FLEKS {solver} {cfg_name} r{rep}: expected {expected_pts} LB reports, got {len(ts)}"
        )

    arenas = parse_fleks_arena_tables(res.stdout)
    rss_first = ts[0]["rss_max_mib"]
    rss_end = ts[-1]["rss_max_mib"]
    rss_end_sum = ts[-1]["rss_sum_mib"]
    loop_peak_max = max(p["rss_max_mib"] for p in ts)
    loop_peak_sum = max(p["rss_sum_mib"] for p in ts)

    row = {
        "solver": solver,
        "code": "fleks",
        "config": cfg_name,
        "nprocs": nr,
        "nthreads": nt,
        "repeat": rep,
        "nsteps": spec["nsteps"],
        "os_peak_rss_max_mib": os_rss["max_mib"],
        "os_peak_rss_sum_mib": os_rss["sum_mib"],
        "os_peak_rss_min_mib": os_rss["min_mib"],
        "os_peak_rss_avg_mib": os_rss["avg_mib"],
        "runtime_floor_max_mib": floor_stats["max_mib"],
        "runtime_floor_sum_mib": floor_stats["sum_mib"],
        "delta_peak_max_mib": os_rss["max_mib"] - floor_stats["max_mib"],
        "delta_peak_sum_mib": os_rss["sum_mib"] - floor_stats["sum_mib"],
        "steady_start_rss_max_mib": rss_first,
        "steady_end_rss_max_mib": rss_end,
        "steady_end_rss_sum_mib": rss_end_sum,
        "loop_peak_rss_max_mib": loop_peak_max,
        "loop_peak_rss_sum_mib": loop_peak_sum,
        "rss_growth_max_mib": rss_end - rss_first,
        "vmhwm_max_mib": os_rss["max_mib"],
        "vmhwm_sum_mib": os_rss["sum_mib"],
        "post_init_rss_max_mib": "",
        "post_step1_rss_max_mib": "",
        "end_pre_gc_rss_max_mib": rss_end,
        "end_post_gc_rss_max_mib": "",
        "gc_live_init_max_mib": "",
        "gc_live_end_max_mib": "",
        "steady_step_alloc_max_mib": "",
        "gc_alloc_max_mib": "",
        "gc_pause_max_ms": "",
        "gc_cycles_max": "",
        "gc_major_max": "",
    }
    ts_rows = [
        {
            "solver": solver,
            "code": "fleks",
            "config": cfg_name,
            "repeat": rep,
            **pt,
        }
        for pt in ts
    ]
    arena_rows = [
        {
            "solver": solver,
            "config": cfg_name,
            "repeat": rep,
            **ar,
        }
        for ar in arenas
    ]
    return row, ts_rows, arena_rows


def run_lingxiaopic_mem(solver: str, cfg_name: str, nr: int, nt: int, rep: int, mpiexec: str) -> tuple[dict, list]:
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
        "/usr/bin/time",
        "-f",
        "RANK_TIME_MAXRSS_KB=%M",
        "julia",
        "-t",
        str(nt),
        f"--project={BASE_DIR}",
        str(BASE_DIR / "bench_memory_fadeev.jl"),
        f"--solver={solver}",
        f"--nsteps={spec['nsteps']}",
        f"--sample_every={SAMPLE_EVERY}",
    ]
    res = subprocess.run(cmd, cwd=LINGXIAO_ROOT, env=env, capture_output=True, text=True)
    combined = res.stdout + "\n" + res.stderr
    (workdir / "run.log").write_text(combined)
    if res.returncode != 0:
        raise RuntimeError(f"LingXiaoPIC mem failed ({solver} {cfg_name} r{rep}):\n{combined[-1500:]}")

    os_rss = parse_rank_maxrss_mib(combined, nr)
    m = re.search(r"MEM_JSON:\s*(\{.*\})", res.stdout)
    if not m:
        raise RuntimeError(f"Missing MEM_JSON in LingXiaoPIC output ({solver} {cfg_name} r{rep})")
    data = json.loads(m.group(1))
    if data["nprocs"] != nr or data["nthreads"] != nt:
        raise RuntimeError(
            f"Config mismatch: expected {nr}x{nt}, got {data['nprocs']}x{data['nthreads']}"
        )

    ts = data["timeseries"]
    # steady_start is step 1 (post-JIT), steady_end is step nsteps (pre-GC)
    rss_step1 = data["post_step1_rss_max_mib"]
    rss_end = data["end_pre_gc_rss_max_mib"]

    row = {
        "solver": solver,
        "code": "lingxiaopic",
        "config": cfg_name,
        "nprocs": nr,
        "nthreads": nt,
        "repeat": rep,
        "nsteps": spec["nsteps"],
        "os_peak_rss_max_mib": os_rss["max_mib"],
        "os_peak_rss_sum_mib": os_rss["sum_mib"],
        "os_peak_rss_min_mib": os_rss["min_mib"],
        "os_peak_rss_avg_mib": os_rss["avg_mib"],
        "runtime_floor_max_mib": data["baseline_rss_max_mib"],
        "runtime_floor_sum_mib": data["baseline_rss_sum_mib"],
        "delta_peak_max_mib": os_rss["max_mib"] - data["baseline_rss_max_mib"],
        "delta_peak_sum_mib": os_rss["sum_mib"] - data["baseline_rss_sum_mib"],
        "steady_start_rss_max_mib": rss_step1,
        "steady_end_rss_max_mib": rss_end,
        "steady_end_rss_sum_mib": data["end_pre_gc_rss_sum_mib"],
        "loop_peak_rss_max_mib": data["loop_peak_rss_max_mib"],
        "loop_peak_rss_sum_mib": data["loop_peak_rss_sum_mib"],
        "rss_growth_max_mib": rss_end - rss_step1,
        "vmhwm_max_mib": data["vmhwm_max_mib"],
        "vmhwm_sum_mib": data["vmhwm_sum_mib"],
        "post_init_rss_max_mib": data["post_init_rss_max_mib"],
        "post_step1_rss_max_mib": data["post_step1_rss_max_mib"],
        "end_pre_gc_rss_max_mib": data["end_pre_gc_rss_max_mib"],
        "end_post_gc_rss_max_mib": data["end_post_gc_rss_max_mib"],
        "gc_live_init_max_mib": data["gc_live_init_max_mib"],
        "gc_live_end_max_mib": data["gc_live_end_max_mib"],
        "steady_step_alloc_max_mib": data["steady_step_alloc_max_mib"],
        "gc_alloc_max_mib": data["gc_alloc_max_mib"],
        "gc_pause_max_ms": data["gc_pause_max_ms"],
        "gc_cycles_max": data["gc_cycles_max"],
        "gc_major_max": data["gc_major_max"],
    }
    ts_rows = [
        {
            "solver": solver,
            "code": "lingxiaopic",
            "config": cfg_name,
            "repeat": rep,
            "step": pt["step"],
            "rss_min_mib": pt["rss_min_mib"],
            "rss_avg_mib": pt["rss_avg_mib"],
            "rss_max_mib": pt["rss_max_mib"],
            "rss_sum_mib": pt["rss_sum_mib"],
        }
        for pt in ts
    ]
    return row, ts_rows


def fmt(v):
    if v == "" or v is None:
        return ""
    if isinstance(v, float):
        return f"{v:.4f}"
    return v


def write_outputs(raw_rows: list, ts_rows: list, arena_rows: list) -> list:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    raw_fields = list(raw_rows[0].keys())
    with open(RESULTS_DIR / "memory_raw.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=raw_fields)
        w.writeheader()
        for r in raw_rows:
            w.writerow({k: fmt(v) for k, v in r.items()})

    ts_fields = [
        "solver", "code", "config", "repeat", "step",
        "rss_min_mib", "rss_avg_mib", "rss_max_mib", "rss_sum_mib",
    ]
    with open(RESULTS_DIR / "memory_timeseries.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=ts_fields)
        w.writeheader()
        for r in ts_rows:
            w.writerow({k: fmt(v) for k, v in r.items()})

    arena_fields = ["solver", "config", "repeat", "arena", "region", "nalloc", "avg_mem_max_mib", "max_mem_max_mib"]
    with open(RESULTS_DIR / "fleks_arena_memory.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=arena_fields)
        w.writeheader()
        for r in arena_rows:
            w.writerow({k: fmt(v) for k, v in r.items()})

    grouped = {}
    for r in raw_rows:
        grouped.setdefault((r["solver"], r["code"], r["config"]), []).append(r)

    fleks_peaks = {}
    for solver in SOLVERS:
        for cfg_name, _, _ in CONFIGS:
            runs = grouped[(solver, "fleks", cfg_name)]
            fleks_peaks[(solver, cfg_name)] = statistics.median([r["os_peak_rss_max_mib"] for r in runs])

    summary_rows = []
    num_cols = [
        "os_peak_rss_max_mib", "os_peak_rss_sum_mib",
        "runtime_floor_max_mib", "runtime_floor_sum_mib",
        "delta_peak_max_mib", "delta_peak_sum_mib",
        "steady_start_rss_max_mib", "steady_end_rss_max_mib", "steady_end_rss_sum_mib",
        "loop_peak_rss_max_mib", "rss_growth_max_mib", "vmhwm_max_mib",
    ]
    opt_cols = [
        "post_init_rss_max_mib", "post_step1_rss_max_mib",
        "end_pre_gc_rss_max_mib", "end_post_gc_rss_max_mib",
        "gc_live_init_max_mib", "gc_live_end_max_mib",
        "steady_step_alloc_max_mib", "gc_alloc_max_mib",
        "gc_pause_max_ms", "gc_cycles_max", "gc_major_max",
    ]

    for solver in ("hybrid", "fullpic"):
        for code in ("fleks", "lingxiaopic"):
            for cfg_name, nr, nt in CONFIGS:
                runs = grouped[(solver, code, cfg_name)]
                srow = {
                    "solver": solver,
                    "code": code,
                    "config": cfg_name,
                    "nprocs": nr,
                    "nthreads": nt,
                    "nsteps": SOLVERS[solver]["nsteps"],
                }
                for c in num_cols:
                    srow[c] = statistics.median([float(r[c]) for r in runs])
                for c in opt_cols:
                    vals = [float(r[c]) for r in runs if r[c] != ""]
                    srow[c] = statistics.median(vals) if vals else ""
                srow["ratio_peak_max_vs_fleks"] = (
                    srow["os_peak_rss_max_mib"] / fleks_peaks[(solver, cfg_name)]
                )
                summary_rows.append(srow)

    sum_fields = list(summary_rows[0].keys())
    with open(RESULTS_DIR / "memory_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=sum_fields)
        w.writeheader()
        for r in summary_rows:
            w.writerow({k: fmt(v) for k, v in r.items()})

    return summary_rows


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    RUN_TMP_DIR.mkdir(parents=True, exist_ok=True)

    mpiexec = get_mpich_mpiexec()
    print(f"MPICH mpiexec: {mpiexec}")

    # 1. Measure FLEKS minimal runtime floor for each config
    floors = {}
    for cfg_name, nr, nt in CONFIGS:
        print(f"[Floor] FLEKS {cfg_name}...", flush=True)
        floors[cfg_name] = run_fleks_floor(cfg_name, nr, nt)
        print(
            f"    -> floor max={floors[cfg_name]['max_mib']:.2f} MiB, sum={floors[cfg_name]['sum_mib']:.2f} MiB",
            flush=True,
        )

    raw_rows = []
    ts_rows = []
    arena_rows = []

    total = len(SOLVERS) * 2 * len(CONFIGS) * REPEATS
    idx = 0
    for solver in ("hybrid", "fullpic"):
        for cfg_name, nr, nt in CONFIGS:
            for rep in range(1, REPEATS + 1):
                idx += 1
                print(f"[{idx}/{total}] FLEKS {solver} {cfg_name} r{rep}...", flush=True)
                rf, tsf, arf = run_fleks_mem(solver, cfg_name, nr, nt, rep, floors[cfg_name])
                print(
                    f"    -> OS Peak max={rf['os_peak_rss_max_mib']:.2f} MiB (sum={rf['os_peak_rss_sum_mib']:.2f} MiB), steady end={rf['steady_end_rss_max_mib']:.2f} MiB",
                    flush=True,
                )
                raw_rows.append(rf)
                ts_rows.extend(tsf)
                arena_rows.extend(arf)

                idx += 1
                print(f"[{idx}/{total}] LingXiaoPIC {solver} {cfg_name} r{rep}...", flush=True)
                rj, tsj = run_lingxiaopic_mem(solver, cfg_name, nr, nt, rep, mpiexec)
                print(
                    f"    -> OS Peak max={rj['os_peak_rss_max_mib']:.2f} MiB (VmHWM={rj['vmhwm_max_mib']:.2f} MiB, sum={rj['os_peak_rss_sum_mib']:.2f} MiB), steady={rj['steady_end_rss_max_mib']:.2f} MiB, baseline={rj['runtime_floor_max_mib']:.2f} MiB",
                    flush=True,
                )
                raw_rows.append(rj)
                ts_rows.extend(tsj)

    summary_rows = write_outputs(raw_rows, ts_rows, arena_rows)
    print("\n=== MEMORY SUMMARY (MEDIAN) ===")
    for s in summary_rows:
        print(
            f"{s['solver']:8s} {s['code']:12s} {s['config']:4s} "
            f"OS_Peak_max={s['os_peak_rss_max_mib']:.2f} MiB (sum={s['os_peak_rss_sum_mib']:.2f} MiB) "
            f"Floor={s['runtime_floor_max_mib']:.2f} MiB Delta={s['delta_peak_max_mib']:.2f} MiB "
            f"Steady_end={s['steady_end_rss_max_mib']:.2f} MiB Growth={s['rss_growth_max_mib']:+.2f} MiB "
            f"Ratio={s['ratio_peak_max_vs_fleks']:.2f}x"
        )


if __name__ == "__main__":
    main()

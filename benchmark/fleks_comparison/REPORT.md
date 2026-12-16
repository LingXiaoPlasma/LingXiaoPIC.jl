# LingXiaoPIC.jl vs. FLEKS Local CPU Performance Comparison

**Date:** 2026-12-15  
**Host CPU:** Intel Core Ultra 7 265K (20 cores, 1 thread/core, Linux / WSL2)  
**Benchmark Problem:** 2D Fadeev Magnetic Reconnection (fake-2D `64×32×1` in 3D AMReX, single-level)  
**Revisions:** `LingXiaoPIC.jl` (`cb87bbf`), `FLEKS` (`6f10169`, `SWMF` `694307e58`)

---

## 1. Executive Summary

- **Hybrid-PIC (600 steps, 204,800 ions):** `LingXiaoPIC.jl` outperformed `FLEKS` across every tested configuration:
  - **`1x1` (serial):** `7.734 s` vs. `10.020 s` (**1.30× faster**, ratio `0.772×`)
  - **`2x1` (2 MPI × 1 thread):** `4.277 s` vs. `5.309 s` (**1.24× faster**, ratio `0.806×`)
  - **`2x2` (2 MPI × 2 threads):** `4.053 s` vs. `6.594 s` (**1.63× faster**, ratio `0.615×`)
- **Semi-Implicit Full-PIC (200 steps, 409,600 ions + electrons):**
  - **`1x1` (serial):** Near parity — `13.829 s` (`LingXiaoPIC.jl`) vs. `13.600 s` (`FLEKS`, ratio `1.017×`).
  - **`2x1` (2 MPI × 1 thread):** Near parity — `7.131 s` (`LingXiaoPIC.jl`) vs. `7.311 s` (`FLEKS`, ratio `0.975×`).
  - **`2x2` (2 MPI × 2 threads):** `LingXiaoPIC.jl` scaled to `5.246 s` (`2.64×` vs. `1x1`), whereas `FLEKS` regressed to `7.587 s` — making `LingXiaoPIC.jl` **1.45× faster** (`0.691×`).
- **Why `2x2` diverged:** On this compact `64×32×1` grid decomposed into 8 boxes of `16×16×1` cells (4 boxes per rank, 256 cells per box), `LingXiaoPIC.jl` parallelizes over boxes via `Threads.@threads :static` only in the particle/mass-matrix/moment kernels while keeping 256-cell field loops single-threaded. `FLEKS` uses 2-pass colored cell-tile OpenMP loops (`deposit_cell_tiles_colored`) plus fine-grained `parallel_for_omp` over 256-cell `MFIter` boxes thousands of times per run, so OpenMP fork/join and coloring barrier overhead outweighed 2-thread gains.

---

## 2. Experimental Setup & Parity Verification

### 2.1 Build & Runtime Environment

| Component | Configuration |
|---|---|
| **FLEKS** | `./Config.pl -openmp` (`g++`/`mpicxx` `-O3 -fopenmp -march=native -fopenmp-simd`, `nDim=3`, `nLevMax=2`, `tiny_profile=True`, `debug=False`, `InstallDir3D_omp`), launched via `/usr/bin/mpirun` (system OpenMPI) with `OMP_NUM_THREADS={1,2}`, `OMP_PROC_BIND=close`, `OMP_PLACES=cores`. Same OpenMP-enabled binary used across `1x1`, `2x1`, `2x2` (`FLEKS` restored to `-noopenmp` afterward). |
| **LingXiaoPIC.jl** | Julia `1.13.4`, dedicated CPU subproject `benchmark/fleks_comparison/Project.toml` + `LocalPreferences.toml` (`CUDA_Runtime_jll` `"version" => "none"` so `AMReX.is_gpu_build() == false` and `jlamrex_jll` loads its CPU+OpenMP+MPI build), launched via `MPICH_jll` `mpiexec` with `env -u LD_LIBRARY_PATH OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 julia -t {1,2}`. |
| **Grid & Decomposition** | Domain `[-31.4, 31.4] × [-15.7, 15.7] × [-0.5, 0.5]`, `n_cells = (64, 32, 1)`, single level (`max_level = 0`), `max_grid_size = 16` (`16×16×1` → 8 boxes total = 4 boxes/rank at 2 MPI = 2 boxes/thread at `2x2`). Note: `GridConfig.max_grid_size` in `LingXiaoPIC.jl` is a scalar `Int`, so `16×16×1` is matched identically in both codes. |
| **Boundary Conditions** | Periodic in `x` and `z`; outflow (`BC_OUTFLOW` / `PBC_OUTFLOW`) in `y`. Zero plot/log I/O during timed runs (`#SAVEPLOT 0`, `#MONITOR 999999`, `#SAVELOG 999999`). |

### 2.2 Matched Physics & Solver Parameters

| Parameter | Hybrid-PIC (`PARAM.in.fadeev_hybrid` / `bench_fadeev_hybrid.jl`) | Semi-Implicit Full-PIC (`PARAM.in.fadeev_pic` / `bench_fadeev_pic.jl`) |
|---|---|---|
| **Normalization** | `PhysicalUnits(; L = 1.0e5u"m", c = 1.0e5u"m/s")` (`lNormSI = 1e5`, `uNormSI = 1e5`) | Same |
| **IC (`FadeevIC`)** | `L = 5.0`, `eps = 0.4`, `numIslands = 2`, `b0 = 1.0`, `bg = 0.0`, `perturb = -0.05`, `nb = 0.2`, `n_bg = 12.5 /cc` (`n0_peak = n_bg_code / 0.2`) | Same |
| **Species** | 1 species: ions (`m = 1.0, q = 1.0`, `T = 304,000 K`, `ppc = 10×10×1` → `204,800` particles) | 2 species: ions (`m = 1.0, q = 1.0`) + electrons (`m = 0.04, q = -1.0`), `T = 304,000 K`, `ppc = 10×10×1` → `409,600` particles |
| **Time Step & Steps** | `dt = 0.02`, `600` steps (`t_end = 12.0`) | `dt = 0.005`, `200` steps (`t_end = 1.0`) |
| **Solver Options** | RK4 (`use_rk4=true`, `n_subcycle=1`, `PC=false`), Hall ON, `Te = 20 eV` (`γ=1`), `ne0 = 1 /cc`, `eta = 8e5 m²/s` (`0.00100531` code), `rho_min_ohm = 1e-6`, MC upwind (`upwindSensorFloor=1.0`), resampling OFF | `θ = 0.51`, `ratioDivC2C = 0.0`, `tol = 1e-6`, `max_iter = 200`, AMReX/Krylov GMRES + explicit `blockjacobi` preconditioner (`PRECOND_BLOCK_JACOBI`), `divE` cleaning OFF, resampling OFF |

### 2.3 10-Step Physics & GMRES Parity Verification (`1x1`)

| Solver | Metric | FLEKS | LingXiaoPIC.jl | Relative Diff |
|---|---|---|---|---|
| **Hybrid-PIC** (10 steps) | `np_init` → `np_final` | `204,800` → `204,324` | `204,800` → `204,313` | `0.000%` / `0.005%` |
| | `E_B_init` → `E_B_final` | `58.29128867` → `58.24735399` | `58.29128867` → `58.24932949` | `0.000%` / `0.003%` |
| | `E_E_final` | `0.189701` | `0.197106` | `3.90%` |
| | `E_kin_init` → `E_kin_final` | `220.7469` → `220.3159` | `220.7712` → `220.2959` | `0.011%` / `0.009%` |
| **Full-PIC** (10 steps) | `np_init` → `np_final` | `409,600` → `408,852` | `409,600` → `408,974` | `0.000%` / `0.030%` |
| | `E_B_init` → `E_B_final` | `58.29128867` → `58.29843929` | `58.29128867` → `58.29611606` | `0.000%` / `0.004%` |
| | `E_E_final` | `0.266971` | `0.266195` | `0.29%` |
| | `E_kin_init` → `E_kin_final` | `440.9131` → `439.9320` | `441.4032` → `440.5124` | `0.111%` / `0.132%` |
| | GMRES iters / step | `2.0` (`20` total) | `2.0` (`20` total) | Exact match |

Across the full 200-step `LingXiaoPIC.jl` Full-PIC campaign runs, GMRES also averaged `2.0000` iterations/step (`min=2, max=2`, `400` total) on `1x1`, `2x1`, and `2x2`.

---

## 3. Steady-State Performance & Scaling Results

Timing methodology:
- **FLEKS:** Steady-state time loop `Domain::update` (`Incl. Max` across ranks from AMReX `TinyProfiler`, excluding `Domain::init`, `regrid`, and `set_ic`).
- **LingXiaoPIC.jl:** Steady-state time loop wall time (`time_ns()` across `AMReX.parallel_barrier()`, after a 2-step JIT warmup simulation and `reset_timer!`).
- **Repeats:** 3 interleaved repeats per `(solver, config)` (`1x1`, `2x1`, `2x2`).

### 3.1 Main Comparison Table

| Solver | Config (MPI×Thr) | Code | Median Wall (s) | Min–Max (s) | ms / step | μs / part-step | Speedup vs 1×1 | Parallel Eff. | Ratio (`JL / FLEKS`) |
|---|---|---|---|---|---|---|---|---|---|
| **Hybrid-PIC** | `1x1` | FLEKS | `10.020` | `9.952–10.090` | `16.700` | `0.0815` | `1.00×` | `100.0%` | `1.000×` |
| (600 steps, 204.8k pt) | `1x1` | **LingXiaoPIC.jl** | **`7.734`** | `7.722–7.761` | **`12.890`** | **`0.0629`** | `1.00×` | `100.0%` | **`0.772×`** |
| | `2x1` | FLEKS | `5.309` | `5.256–5.323` | `8.848` | `0.0432` | `1.89×` | `94.4%` | `1.000×` |
| | `2x1` | **LingXiaoPIC.jl** | **`4.277`** | `4.275–4.277` | **`7.128`** | **`0.0348`** | `1.81×` | `90.4%` | **`0.806×`** |
| | `2x2` | FLEKS | `6.594` | `6.444–6.625` | `10.990` | `0.0537` | `1.52×` | `38.0%` | `1.000×` |
| | `2x2` | **LingXiaoPIC.jl** | **`4.053`** | `3.898–4.124` | **`6.755`** | **`0.0330`** | **`1.91×`** | **`47.7%`** | **`0.615×`** |
| **Full-PIC** | `1x1` | **FLEKS** | **`13.600`** | `13.500–13.760` | **`68.000`** | **`0.1660`** | `1.00×` | `100.0%` | `1.000×` |
| (200 steps, 409.6k pt) | `1x1` | LingXiaoPIC.jl | `13.829` | `13.799–14.004` | `69.146` | `0.1688` | `1.00×` | `100.0%` | `1.017×` |
| | `2x1` | FLEKS | `7.311` | `7.248–7.527` | `36.555` | `0.0892` | `1.86×` | `93.0%` | `1.000×` |
| | `2x1` | **LingXiaoPIC.jl** | **`7.131`** | `7.118–7.193` | **`35.656`** | **`0.0871`** | **`1.94×`** | **`97.0%`** | **`0.975×`** |
| | `2x2` | FLEKS | `7.587` | `7.562–7.690` | `37.935` | `0.0926` | `1.79×` | `44.8%` | `1.000×` |
| | `2x2` | **LingXiaoPIC.jl** | **`5.246`** | `5.232–5.250` | **`26.228`** | **`0.0640`** | **`2.64×`** | **`65.9%`** | **`0.691×`** |

### 3.2 Startup, JIT Warmup, and End-to-End Overhead (Reported Separately)

| Solver | Config | FLEKS `TinyProfiler` Total (s) | FLEKS Init/Exit Overhead (s) | LingXiaoPIC.jl Startup + 2-Step JIT Warmup (s) |
|---|---|---|---|---|
| **Hybrid-PIC** | `1x1` | `10.100` | `0.080` | `10.832` |
| | `2x1` | `5.348` | `0.039` | `11.548` |
| | `2x2` | `6.636` | `0.042` | `11.031` |
| **Full-PIC** | `1x1` | `13.750` | `0.150` | `14.524` |
| | `2x1` | `7.393` | `0.082` | `15.315` |
| | `2x2` | `7.671` | `0.084` | `14.660` |

*Note:* Julia's ~10.8–15.3 s one-time startup + JIT compilation cost is amortized on longer production runs, whereas for very short runs (<15 s) it doubles total process turnaround time relative to the precompiled C++ binary.

---

## 4. Phase-Level Breakdown & Bottleneck Analysis

Phase mapping:
- **Hybrid-PIC:** `particle_push` (`Pic::mover` vs. `push_particles!`), `moment_deposition` (`Pic::sum_moments` scaled by `600/601` vs. `sum_all_species_moments!`), `field_advance` (`Pic::update_B_hybrid` vs. `update_B_hybrid!`), `other` (residual).
- **Full-PIC:** `mass_matrix` (`Pic::calc_mass_matrix` vs. `calc_mass_matrix!`), `gmres_E_solve` (`Pic::update_E_impl` vs. `solve_implicit_E!`), `particle_push` (`Pic::mover` vs. `push_particles_implicit_pc!`), `field_update_and_moments` (`Pic::update_B + Pic::sum_moments*(200/201)` vs. `update_fields_from_E_theta! + sum_implicit_species_moments!`), `other` (residual).

### 4.1 Hybrid-PIC Phase Breakdown (Median Seconds & Share of Steady-State Wall Time)

| Config | Phase | FLEKS (s) | FLEKS (%) | LingXiaoPIC.jl (s) | LingXiaoPIC.jl (%) | `JL / FLEKS` |
|---|---|---|---|---|---|---|
| `1x1` | `particle_push` | `4.973` | `49.6%` | `2.787` | `36.0%` | `0.560×` |
| | `moment_deposition` | `2.740` | `27.3%` | `2.984` | `38.6%` | `1.089×` |
| | `field_advance` | `2.197` | `21.9%` | `1.954` | `25.3%` | `0.889×` |
| | `other` | `0.114` | `1.1%` | `0.003` | `0.0%` | — |
| `2x1` | `particle_push` | `2.557` | `48.2%` | `1.485` | `34.7%` | `0.581×` |
| | `moment_deposition` | `1.388` | `26.1%` | `1.692` | `39.6%` | `1.219×` |
| | `field_advance` | `1.286` | `24.2%` | `1.106` | `25.9%` | `0.860×` |
| | `other` | `0.075` | `1.4%` | `0.003` | `0.1%` | — |
| `2x2` | `particle_push` | `2.630` | `39.9%` | `1.381` | `34.1%` | `0.525×` |
| | `moment_deposition` | `1.570` | `23.8%` | `1.528` | `37.7%` | `0.973×` |
| | `field_advance` | `2.306` | `35.0%` | `1.179` | `29.1%` | `0.511×` |
| | `other` | `0.086` | `1.3%` | `0.003` | `0.1%` | — |

### 4.2 Semi-Implicit Full-PIC Phase Breakdown (Median Seconds & Share of Steady-State Wall Time)

| Config | Phase | FLEKS (s) | FLEKS (%) | LingXiaoPIC.jl (s) | LingXiaoPIC.jl (%) | `JL / FLEKS` |
|---|---|---|---|---|---|---|
| `1x1` | `mass_matrix` | `7.138` | `52.5%` | `6.544` | `47.3%` | `0.917×` |
| | `gmres_E_solve` | `0.610` | `4.5%` | `0.521` | `3.8%` | `0.855×` |
| | `particle_push` | `3.798` | `27.9%` | `4.586` | `33.2%` | `1.207×` |
| | `field_update_and_moments` | `2.050` | `15.1%` | `2.104` | `15.2%` | `1.026×` |
| | `other` | `0.007` | `0.0%` | `0.083` | `0.6%` | — |
| `2x1` | `mass_matrix` | `3.874` | `53.0%` | `3.228` | `45.3%` | `0.833×` |
| | `gmres_E_solve` | `0.364` | `5.0%` | `0.345` | `4.8%` | `0.946×` |
| | `particle_push` | `1.981` | `27.1%` | `2.310` | `32.4%` | `1.166×` |
| | `field_update_and_moments` | `1.085` | `14.8%` | `1.201` | `16.8%` | `1.107×` |
| | `other` | `0.000` | `0.0%` | `0.054` | `0.8%` | — |
| `2x2` | `mass_matrix` | `3.910` | `51.5%` | `2.230` | `42.5%` | `0.570×` |
| | `gmres_E_solve` | `0.497` | `6.6%` | `0.354` | `6.8%` | `0.712×` |
| | `particle_push` | `1.969` | `26.0%` | `1.601` | `30.5%` | `0.813×` |
| | `field_update_and_moments` | `1.214` | `16.0%` | `0.998` | `19.0%` | `0.822×` |
| | `other` | `0.000` | `0.0%` | `0.061` | `1.2%` | — |

### 4.3 Key Observations

1. **Hybrid-PIC Mover Advantage in `LingXiaoPIC.jl`:** `push_particles!` (`2.787 s` serial) is **~1.8× faster** than FLEKS `Pic::mover` (`4.973 s` serial, where `ParticleContainer::RedistributeCPU()` accounts for over half of `Pic::mover` in FLEKS's `2x1` profile: `1.44 s` redistribute vs `1.10 s` particle push). Meanwhile, `sum_all_species_moments!` is slightly slower in `LingXiaoPIC.jl` (`2.984 s` vs `2.740 s` in `1x1`, `1.692 s` vs `1.388 s` in `2x1`), leaving room for deposition optimization in `LingXiaoPIC.jl`.
2. **Full-PIC Phase Trade-Off (`1x1` and `2x1`):** `LingXiaoPIC.jl` beats FLEKS on `calc_mass_matrix!` (`6.544 s` vs `7.138 s` at `1x1`, `3.228 s` vs `3.874 s` at `2x1`) and `solve_implicit_E!` (`0.521 s` vs `0.610 s`), whereas FLEKS `Pic::mover` is ~17–21% faster than `push_particles_implicit_pc!` (`3.798 s` vs `4.586 s` at `1x1`).
3. **OpenMP vs. Julia Threading Granularity (`2x2`):**
   - In **FLEKS**, `Pic::update_B_hybrid` jumped from `1.286 s` (`2x1`) to `2.306 s` (`2x2`) — a **1.79× slowdown** — because `Pic::assemble_ohm_E` (`3,001` calls), `Pic::apply_field_bc` (`12,011` calls), and `FabArray::FillBoundary` (`19,225` calls) trigger fine-grained `parallel_for_omp` regions on `16×16×1` (256-cell) boxes. Similarly, `Pic::calc_mass_matrix` (`3.874 s → 3.910 s`) and `Pic::mover` (`1.981 s → 1.969 s`) did not accelerate with 2 threads because `deposit_cell_tiles_colored` activates its 2-pass home/stray coloring overhead whenever `OMP_NUM_THREADS > 1`.
   - In **LingXiaoPIC.jl**, `Threads.@threads :static` operates at **box granularity** (4 boxes/rank → 2 boxes/thread) inside `calc_mass_matrix!`, `push_particles*!`, and `sum_*_moments!`, with zero cell-coloring passes and single-threaded 256-cell field loops. This gave `1.45×` thread speedup in `calc_mass_matrix!` (`3.228 s → 2.230 s`) and `1.44×` in `push_particles_implicit_pc!` (`2.310 s → 1.601 s`), driving the overall `2.64×` speedup at `2x2`. (In Hybrid `2x2`, thread speedup is modest — `4.277 s → 4.053 s` — because 25% of runtime sits in single-threaded `update_B_hybrid!` and each rank only has 4 boxes for 2 threads).
4. **Outlook for Larger Grids:** A larger grid (e.g., `256×128` or 3D) with larger boxes and more boxes per rank would amortize FLEKS's OpenMP fork/join barriers and improve thread scaling for both codes; the `2x2` regression observed here is characteristic of small-box (`16×16×1`) workloads with `OMP_NUM_THREADS=2`.

---

## 5. Artifacts Produced

- Matched FLEKS decks: `PARAM.in.fadeev_hybrid`, `PARAM.in.fadeev_pic`
- Julia benchmark drivers: `bench_fadeev_hybrid.jl`, `bench_fadeev_pic.jl`
- Dedicated CPU Julia environment: `Project.toml`, `LocalPreferences.toml` (`CUDA_Runtime_jll` disabled)
- Campaign runner: `run_campaign.py`
- Raw & aggregated CSVs: `results/raw_runs.csv` (36 runs), `results/summary.csv` (12 summaries), `results/phase_breakdown.csv` (54 phase rows)
- Companion memory & watermark comparison: [`MEMORY_REPORT.md`](./MEMORY_REPORT.md)

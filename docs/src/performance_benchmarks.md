# Performance & Memory Benchmarks

This page records baseline CPU timing, parallel scaling, phase breakdowns, and memory watermarks comparing `LingXiaoPIC.jl` against the reference C++ [FLEKS](https://github.com/SWMFsoftware/FLEKS) code on a matched 2D magnetic reconnection problem. The raw scripts, input decks, and CSV outputs live in `benchmark/fleks_comparison/`.

## Benchmark Specification & Provenance

- **Date:** 2026-12-15 – 2026-12-16
- **Host CPU:** Intel Core Ultra 7 265K (20 physical cores, 1 thread/core, Linux / WSL2)
- **Software Versions:**
  - `LingXiaoPIC.jl` (`cb87bbf`), Julia `1.13.4`, `AMReX.jl` backed by CPU `jlamrex_jll` (`CUDA_Runtime_jll` `"version" => "none"`), `MPICH_jll` (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `julia -t {1,2}`).
  - `FLEKS` (`6f10169`, `SWMF` `694307e58`), compiled with `./Config.pl -openmp` (`g++`/`mpicxx -O3 -fopenmp -march=native -fopenmp-simd`, `nDim=3`, `nLevMax=2`, `tiny_profile=True`, `debug=False`, `InstallDir3D_omp`), launched via system OpenMPI (`/usr/bin/mpirun`, `OMP_NUM_THREADS={1,2}`, `OMP_PROC_BIND=close`, `OMP_PLACES=cores`).
- **Problem Setup ([`FadeevIC`](@ref)):**
  - Domain: `[-31.4, 31.4] × [-15.7, 15.7] × [-0.5, 0.5]` in `PhysicalUnits(; L = 1.0e5u"m", c = 1.0e5u"m/s")` (`lNormSI = 1e5`, `uNormSI = 1e5`).
  - Grid: `n_cells = (64, 32, 1)` fake-2D on a single level (`max_level = 0`), `max_grid_size = 16` (`16×16×1` boxes → 8 boxes total, 4 boxes/rank at 2 MPI, 2 boxes/thread at `2x2`).
  - Boundaries: periodic in `x` and `z`, outflow (`BC_OUTFLOW` / `PBC_OUTFLOW`) in `y`; zero plot/log I/O during timed runs; resampling disabled (`#RESAMPLING F`).
  - **Hybrid-PIC ([`HybridSimulation`](@ref)):** 1 ion species (`m = 1.0`, `q = 1.0`, `n_bg = 12.5 cm⁻³`, `T = 304,000 K`, `ppc = (10, 10, 1)` → `204,800` particles), RK4 Faraday (`n_subcycle = 1`, `use_predictor_corrector = false`), Hall ON, `Te = 20 eV` (`γ = 1`), `ne0 = 1 cm⁻³`, `eta = 8×10⁵ m²/s` (`0.00100531` code), `rho_min_ohm = 1.0e-6`, MC upwind (`upwindSensorFloor = 1.0`), `dt = 0.02`, `600` steps (`t_end = 12.0`).
  - **Semi-Implicit Full-PIC ([`ImplicitPICSimulation`](@ref)):** ions + electrons (`m_e = 0.04`, `q_e = -1.0`, `ppc = (10, 10, 1)` → `409,600` total particles), `θ = 0.51`, `ratio_div_c2c = 0.0`, `tol = 1e-6`, `max_iter = 200`, GMRES + `PRECOND_BLOCK_JACOBI` (`blockjacobi`), `correct_divE = false`, `dt = 0.005`, `200` steps (`t_end = 1.0`).

### 10-Step Physics & Krylov Parity Check (`1x1`)

| Solver | Metric | FLEKS | LingXiaoPIC.jl | Relative Diff |
|---|---|---:|---:|---:|
| **Hybrid-PIC** (10 steps) | `np_init → np_final` | `204,800 → 204,324` | `204,800 → 204,313` | `0.000%` / `0.005%` |
| | `E_B_init → E_B_final` | `58.29128867 → 58.24735399` | `58.29128867 → 58.24932949` | `0.000%` / `0.003%` |
| | `E_E_final` | `0.189701` | `0.197106` | `3.90%` |
| | `E_kin_init → E_kin_final` | `220.7469 → 220.3159` | `220.7712 → 220.2959` | `0.011%` / `0.009%` |
| **Full-PIC** (10 steps) | `np_init → np_final` | `409,600 → 408,852` | `409,600 → 408,974` | `0.000%` / `0.030%` |
| | `E_B_init → E_B_final` | `58.29128867 → 58.29843929` | `58.29128867 → 58.29611606` | `0.000%` / `0.004%` |
| | `E_E_final` | `0.266971` | `0.266195` | `0.29%` |
| | `E_kin_init → E_kin_final` | `440.9131 → 439.9320` | `441.4032 → 440.5124` | `0.111%` / `0.132%` |
| | GMRES iters / step | `2.0` (`20` total) | `2.0` (`20` total) | Exact match |

Across all 200-step Full-PIC campaign runs, GMRES averaged `2.0000` iterations/step (`min = 2`, `max = 2`, `400` total) in `LingXiaoPIC.jl`.

## Steady-State Timing & Scaling

Steady-state loop times exclude initialization and Julia JIT compilation (`Domain::update` `Incl. Max` in FLEKS `TinyProfiler`; `time_ns()` across `AMReX.parallel_barrier()` after a 2-step warmup simulation in `LingXiaoPIC.jl`), with 3 interleaved repeats per `(solver, config)` cell.

| Solver | Config (MPI×Thr) | Code | Median Wall (s) | Min–Max (s) | ms / step | μs / part-step | Speedup vs 1×1 | Parallel Eff. | Ratio (`JL / FLEKS`) |
|---|---|---|---:|---|---:|---:|---:|---:|---:|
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

### Startup & JIT Overhead (Measured Separately)

| Solver | Config | FLEKS `TinyProfiler` Total (s) | FLEKS Init/Exit Overhead (s) | LingXiaoPIC.jl Startup + 2-Step JIT Warmup (s) |
|---|---|---:|---:|---:|
| **Hybrid-PIC** | `1x1` | `10.100` | `0.080` | `10.832` |
| | `2x1` | `5.348` | `0.039` | `11.548` |
| | `2x2` | `6.636` | `0.042` | `11.031` |
| **Full-PIC** | `1x1` | `13.750` | `0.150` | `14.524` |
| | `2x1` | `7.393` | `0.082` | `15.315` |
| | `2x2` | `7.671` | `0.084` | `14.660` |

## Phase-Level Breakdown

Phase mapping (`TimerOutputs` in `LingXiaoPIC.jl` vs. `Incl. Max` in FLEKS `TinyProfiler`):
- **Hybrid-PIC:** `particle_push` (`push_particles!` vs. `Pic::mover`), `moment_deposition` (`sum_all_species_moments!` vs. `Pic::sum_moments × 600/601`), `field_advance` (`update_B_hybrid!` vs. `Pic::update_B_hybrid`), `other` (residual).
- **Full-PIC:** `mass_matrix` (`calc_mass_matrix!` vs. `Pic::calc_mass_matrix`), `gmres_E_solve` (`solve_implicit_E!` vs. `Pic::update_E_impl`), `particle_push` (`push_particles_implicit_pc!` vs. `Pic::mover`), `field_update_and_moments` (`update_fields_from_E_theta! + sum_implicit_species_moments!` vs. `Pic::update_B + Pic::sum_moments × 200/201`), `other` (residual).

### Hybrid-PIC Phase Breakdown (Median Seconds & Share)

| Config | Phase | FLEKS (s) | FLEKS (%) | LingXiaoPIC.jl (s) | LingXiaoPIC.jl (%) | `JL / FLEKS` |
|---|---|---:|---:|---:|---:|---:|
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

### Semi-Implicit Full-PIC Phase Breakdown (Median Seconds & Share)

| Config | Phase | FLEKS (s) | FLEKS (%) | LingXiaoPIC.jl (s) | LingXiaoPIC.jl (%) | `JL / FLEKS` |
|---|---|---:|---:|---:|---:|---:|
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

On this `64×32×1` grid (`16×16×1` boxes, 4 boxes/rank, 256 cells/box), `LingXiaoPIC.jl` parallelizes at **box granularity** via `Threads.@threads :static` inside particle push, mass matrix, and moment deposition while keeping 256-cell field loops single-threaded (`1.45×` thread speedup in `calc_mass_matrix!` and `1.44×` in `push_particles_implicit_pc!` at `2x2` vs. `2x1`). `FLEKS` activates 2-pass colored cell-tile OpenMP loops (`deposit_cell_tiles_colored`) and fine-grained `parallel_for_omp` regions over 256-cell `MFIter` boxes thousands of times per run, causing OpenMP barrier/fork-join overhead to outweigh 2-thread gains (`Pic::update_B_hybrid` slowed from `1.286 s` at `2x1` to `2.306 s` at `2x2`).

## Memory Usage & High-Water Marks

Memory watermarks were measured across 2 repeats per `(solver, code, config)` cell using `/usr/bin/time` (`ru_maxrss` per MPI rank), `/proc/self/status` (`VmHWM`/`VmRSS` in `LingXiaoPIC.jl`, matching `ru_maxrss` to `0.0000 MiB`), FLEKS `report_load_balance()` (`dnReportLB = 50`), and AMReX `TinyProfiler` (`tiny_profiler.print_threshold=0`).

### OS High-Water Mark & Runtime Floor Comparison (Median)

| Solver | Config | Code | OS Peak RSS / Rank Max (MiB) | OS Peak RSS Sum All Ranks (MiB) | Runtime Floor / Rank (MiB) | Incremental Peak Delta / Rank (MiB) | Steady-State End RSS / Rank (MiB) | Steady-State Growth (MiB) | Peak Ratio (`JL / FLEKS`) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Hybrid-PIC** | `1x1` | FLEKS | `76.20` | `76.20` | `41.44` | `34.75` | `76.20` | `+0.10` | `1.00×` |
| (600 steps) | `1x1` | LingXiaoPIC.jl | `1,273.44` | `1,273.44` | `1,234.60` | `38.84` | `1,109.37` | `+4.53` | `16.71×` |
| | `2x1` | FLEKS | `57.96` | `115.75` | `39.95` | `18.02` | `57.95` | `+0.00` | `1.00×` |
| | `2x1` | LingXiaoPIC.jl | `1,290.29` | `2,557.01` | `1,230.84` | `59.45` | `1,031.37` | `+6.17` | `22.26×` |
| | `2x2` | FLEKS | `67.94` | `135.65` | `48.07` | `19.88` | `67.95` | `+0.00` | `1.00×` |
| | `2x2` | LingXiaoPIC.jl | `1,253.39` | `2,476.36` | `1,207.81` | `45.58` | `1,014.27` | `+9.61` | `18.45×` |
| **Full-PIC** | `1x1` | FLEKS | `151.97` | `151.97` | `41.44` | `110.53` | `151.95` | `+0.00` | `1.00×` |
| (200 steps) | `1x1` | LingXiaoPIC.jl | `1,278.04` | `1,278.04` | `1,234.38` | `43.66` | `1,083.88` | `+0.39` | `8.41×` |
| | `2x1` | FLEKS | `97.25` | `194.40` | `39.95` | `57.30` | `97.25` | `+0.00` | `1.00×` |
| | `2x1` | LingXiaoPIC.jl | `1,275.11` | `2,532.27` | `1,227.94` | `47.17` | `1,050.75` | `+0.08` | `13.11×` |
| | `2x2` | FLEKS | `107.62` | `214.95` | `48.07` | `59.55` | `107.60` | `+0.00` | `1.00×` |
| | `2x2` | LingXiaoPIC.jl | `1,235.37` | `2,435.51` | `1,197.31` | `38.06` | `1,026.23` | `+0.55` | `11.48×` |

### Internal Arena & Julia GC Telemetry

**FLEKS AMReX Arena Peaks (`MaxMem max` per Rank, MiB):**

| Solver | Config | `Domain::regrid` (Cpu) | `FillBoundary_nowait()` (Cpu) | `Pts::sum_moments_node_deposit` (Cpu) | `GMRES` + `Precond` (Cpu) | `The_Pinned_Arena` |
|---|---|---:|---:|---:|---:|---:|
| **Hybrid-PIC** | `1x1` | `14.00` | `2.70` | `—` | `—` | `8.00` |
| | `2x1` | `7.33` | `1.55` | `—` | `—` | `8.00` |
| | `2x2` | `7.33` | `1.55` | `0.44` | `—` | `8.00` |
| **Full-PIC** | `1x1` | `41.00` | `2.70` | `—` | `0.95` | `8.00` |
| | `2x1` | `20.00` | `1.55` | `—` | `0.47` | `8.00` |
| | `2x2` | `20.00` | `1.55` | `0.44` | `0.47` | `8.00` |

**`LingXiaoPIC.jl` Lifecycle & Steady-State GC Telemetry (Median per Rank):**

| Solver | Config | Baseline RSS (MiB) | Post-Init RSS (MiB) | Post-Step1 RSS (MiB) | End Post-GC RSS (MiB) | GC Live Init → End (MiB) | Steady Step Allocs (`2..N`, MiB) | GC Cycles / Pause |
|---|---|---:|---:|---:|---:|---|---:|---:|
| **Hybrid-PIC** | `1x1` | `1,234.60` | `1,237.10` | `1,104.84` | `1,031.66` | `49.06 → 46.09` | `0.0000` (`0 B`) | `0 / 0.0 ms` |
| (599 steady steps) | `2x1` | `1,230.84` | `1,234.98` | `1,025.20` | `1,031.37` | `49.06 → 46.09` | `0.0000` (`0 B`) | `0 / 0.0 ms` |
| | `2x2` | `1,207.81` | `1,211.72` | `1,004.66` | `1,014.27` | `49.31 → 46.10` | `5.3835` (`~9.2 KiB/step`) | `0 / 0.0 ms` |
| **Full-PIC** | `1x1` | `1,234.38` | `1,247.81` | `1,083.49` | `1,083.88` | `49.05 → 47.63` | `0.0002` (`~1 B/step`) | `0 / 0.0 ms` |
| (199 steady steps) | `2x1` | `1,227.94` | `1,234.09` | `1,050.67` | `1,050.75` | `49.05 → 46.84` | `0.0002` (`~1 B/step`) | `0 / 0.0 ms` |
| | `2x2` | `1,197.31` | `1,203.28` | `1,025.68` | `1,026.23` | `49.30 → 46.85` | `5.7908` (`~29.8 KiB/step`) | `0 / 0.0 ms` |

Key memory takeaways:
- **Per-rank Julia/LLVM baseline (`~1.20–1.23 GiB` → `~1.01–1.11 GiB` steady state):** Duplicated per MPI rank (`1x1 → 2x1` doubles aggregate RSS from `1.27 GiB` to `2.56 GiB`), but **shared across Julia threads** (`2x1 → 2x2` adds zero extra runtime memory).
- **Zero GC overhead in steady state:** `0` GC cycles and `0.0 ms` GC pause across all 12 `LingXiaoPIC.jl` runs; Hybrid RSS growth (`+4.5–9.6 MiB` after step 300) comes from AMReX C++ `ParticleTile` vector capacity growth in magnetic-island boxes during nonlinear reconnection while `gc_live` decreases (`49.06 → 46.09 MiB`).

## Memory Optimization & HPC Launch Recommendations

Dependency slimming (`BorisPushersCore`, `[weakdeps]` extensions for `FastInterpolations`, `Unitful`, `Exosphere`, and `IonosphereElectrodynamics`) and lazy optional `MultiFab` allocation cut `LingXiaoPIC.jl`'s per-rank `VmHWM` on 2D Fadeev reconnection by **41–50%** (`1,273–1,290 MiB` → **`640–758 MiB`**, and **`440.3 MiB/rank` `PSS`** on 2-rank MPI) with `0 B` steady-state Hybrid allocations:

| Solver & Config | Pre-Opt `VmHWM` / Rank | Post-Opt Default `VmHWM` / Rank | Post-Opt + HPC Flags + `reclaim_memory!()` |
|---|---:|---:|---:|
| Hybrid-PIC (`1x1`) | `1,273.4 MiB` | `721.5 MiB` (`-43.3%`, `13.48 ms/step`) | **`680.8 MiB`** (`-46.5%`, `13.26 ms/step`) |
| Hybrid-PIC (`2x1`) | `1,290.3 MiB` | `732.1 MiB` (`-43.3%`, `7.35 ms/step`) | **`679.5 MiB`** (`-47.3%`, `7.05 ms/step`; `PSS` `440.3 MiB/rank`) |
| Full-PIC (`1x1`) | `1,278.0 MiB` | `757.5 MiB` (`-40.7%`, `66.83 ms/step`) | **`668.4 MiB`** (`-47.7%`, `72.68 ms/step`) |
| Full-PIC (`2x1`) | `1,275.1 MiB` | `715.8 MiB` (`-43.9%`, `36.35 ms/step`) | **`639.8 MiB`** (`-49.8%`, `38.13 ms/step`) |

Recommended launch configuration for memory-constrained HPC MPI jobs (CPU):

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MALLOC_ARENA_MAX=2 \
  mpiexec -n <ranks> env -u LD_LIBRARY_PATH \
  julia --heap-size-hint=128M --gcthreads=1,0 --project=... script.jl
```

- Set `OMP_NUM_THREADS=1` unless using AMReX C++ OpenMP kernels; leaving it unset on multi-core nodes causes AMReX/libomp to spawn per-core threads per MPI rank (~`+175 MiB`/rank on 20-core nodes).
- Use `reclaim_memory!()` (opt-in helper calling `GC.gc(true)` + glibc `malloc_trim(0)` on Linux) once after step 1 (post-JIT warmup) to return `~24–87 MiB`/rank of temporary compiler/glibc heap pages.
- For Hybrid-PIC, `--heap-size-hint=128M --gcthreads=1,0` and `MALLOC_ARENA_MAX=2` have zero speed penalty; for Full-PIC Krylov runs, omit those flags if prioritizing peak throughput (`~4–6%` faster) over the extra `~80–90 MiB`/rank RSS savings.

## Actionable Optimization Targets & Future Benchmarks

1. **Hybrid Moment Deposition (`sum_all_species_moments!`):** Currently `2.98 s` vs. FLEKS `2.74 s` at `1x1` (`1.69 s` vs. `1.39 s` at `2x1`) and `38.6–39.6%` of Hybrid wall time. Profile particle-to-node CIC deposition loop layout and boundary reduction (`sum_boundary!`) for SIMD and cache locality.
2. **Full-PIC Implicit Particle Mover (`push_particles_implicit_pc!`):** Currently `4.59 s` vs. FLEKS `3.80 s` at `1x1` (`2.31 s` vs. `1.98 s` at `2x1`) and `33.2%` of Full-PIC wall time. Compare inner Boris + Esirkepov current deposition kernels against FLEKS `ParticlesMover.cpp`.
3. **Hybrid Field Advance Threading & Rectangular `max_grid_size`:** `update_B_hybrid!` (`25.3–29.1%` of Hybrid wall time) is single-threaded at `2x2` (`1.106 s` at `2x1` vs. `1.179 s` at `2x2`). Parallelizing larger-box `assemble_ohm_E!` / Faraday stages and extending [`GridConfig`](@ref) `max_grid_size` to accept `NTuple{3, Int}` (matching `AMReX.AmrCore`) will improve multi-thread scaling on 2D/3D grids.
4. **Eliminate `Threads.@threads` Task-Spawn Allocations (`2x2`):** At `2x2`, `Threads.@threads :static` allocates `~9.2 KiB/step` (Hybrid) and `~29.8 KiB/step` (Full-PIC). Replacing or hoisting closure captures (or using `Polyester.jl` / persistent worker tasks where safe) can restore strict `0 B` multi-threaded steady-state allocations.
5. **Remaining Memory Follow-Ups (Sibling Packages & AOT):** `BorisPushersCore`, `[weakdeps]` extensions, lazy `HybridSimulation` `MultiFab`s, and `reclaim_memory!()` are complete; remaining gains live in sibling packages (`TimerOutputs`/`PrettyTables` optionalization in `LingXiaoBase.jl`, guarding `LazyArtifacts`/`Pkg` on custom `AMReX.jl` shims and migrating remaining `CxxWrap` constructors to pure C-ABI) and custom `PackageCompiler.jl` sysimages / Julia `--trim`.
6. **Future Benchmark Matrix:** Expand `benchmark/fleks_comparison/` to larger single-level 2D grids (`128×64`, `256×128`), true 3D periodic/outflow benchmarks, 2-level AMR with dynamic particle splitting/merging, and CUDA GPU comparisons against `FLEKS-GPU`.

## Reproducing the Benchmarks

```bash
# 1. Steady-state timing & phase breakdown (from LingXiaoPIC.jl root, with FLEKS built -openmp):
python3 benchmark/fleks_comparison/run_campaign.py

# 2. Memory usage & OS high-water-mark campaign:
python3 benchmark/fleks_comparison/run_memory_campaign.py

# 3. Microbenchmark & kernel regression suite (AirspeedVelocity.jl):
benchpkg LingXiaoPIC --rev=main,dirty
```

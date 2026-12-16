# LingXiaoPIC.jl vs. FLEKS Memory Usage & Watermark Comparison

**Date:** 2026-12-16  
**Host CPU:** Intel Core Ultra 7 265K (20 cores, 1 thread/core, Linux / WSL2)  
**Benchmark Problem:** 2D Fadeev Magnetic Reconnection (`64×32×1`, `16×16×1` boxes, `10×10` PPC; Hybrid-PIC 600 steps, Semi-Implicit Full-PIC 200 steps)  
**Revisions:** `LingXiaoPIC.jl` (`cb87bbf`), `FLEKS` (`6f10169`, `SWMF` `694307e58`)

---

## 1. Executive Summary

- **Total Process High-Water Mark (`ru_maxrss` / `VmHWM`):**
  - **`FLEKS`** is compact end-to-end: **`76.2 MiB`** (`1x1`) to **`58.0 MiB`/rank** (`2x1`, `115.7 MiB` aggregate) and **`67.9 MiB`/rank** (`2x2`, `135.6 MiB` aggregate) for Hybrid-PIC; and **`152.0 MiB`** (`1x1`), **`97.2 MiB`/rank** (`2x1`, `194.4 MiB` aggregate), and **`107.6 MiB`/rank** (`2x2`, `215.0 MiB` aggregate) for Full-PIC.
  - **`LingXiaoPIC.jl`** has a **`~1.24–1.29 GiB` per-rank OS Peak RSS** (`8.4×–22.3×` higher than `FLEKS` per rank, and `~2.44–2.56 GiB` aggregate across 2 MPI ranks).
- **Root Cause of the ~1.2 GiB Floor:** Over **94%** of `LingXiaoPIC.jl`'s per-rank RSS (`~1.20–1.23 GiB` baseline *before* constructing any grid or particle container, settling to `~1.01–1.11 GiB` steady-state after GC) comes from the **Julia runtime, LLVM JIT compiler, and loaded package caches** (`LingXiaoPIC`, `AMReX`, `Krylov`, `FastInterpolations`, `OrdinaryDiffEqCore`, `Unitful`, etc.). This fixed runtime floor is **duplicated per MPI process** (`1x1` → `2x1` doubles aggregate RSS from `1.27 GiB` to `2.56 GiB`), whereas **Julia threads (`2x2` vs. `2x1`) share the runtime** (`2x2` aggregate RSS `2.44–2.48 GiB` adds zero extra process overhead).
- **Incremental Simulation Footprint & Heap Hygiene:**
  - Above each code's runtime floor, `FLEKS`'s incremental peak delta is **`+34.8 MiB`** (Hybrid `1x1`) and **`+110.5 MiB`** (Full-PIC `1x1`), scaling inversely with MPI ranks (`110.5 → 57.3 MiB`/rank at `2x1`).
  - `LingXiaoPIC.jl`'s steady-state solver loop exhibits **zero Julia heap allocations in `1x1`/`2x1` Hybrid-PIC** (`0.0000 MiB` over 599 steps) and **`0.0002 MiB` total** (`~1 KiB`/step) in `1x1`/`2x1` Full-PIC, with **`0` GC cycles and `0.0 ms` GC pause time** across all 12 runs (`1x1`, `2x1`, and `2x2`), and `gc_live_end` (`46.1–47.6 MiB`) staying below `gc_live_init` (`49.0–49.3 MiB`).

---

## 2. Measurement Methodology

| Metric | FLEKS Measurement | LingXiaoPIC.jl Measurement |
|---|---|---|
| **OS High-Water Mark** | `/usr/bin/time -f "RANK_TIME_MAXRSS_KB=%M"` per MPI rank (`ru_maxrss`, converted to MiB via `/1024`) | Same `/usr/bin/time` per MPI rank **plus** `/proc/self/status` `VmHWM` reduced across ranks via AMReX MPI collectives (matched to `<0.01 MiB` on all 12 runs) |
| **Runtime Floor** | Minimal `16×16×1` (`8×8×1` blocks, `1×1` PPC, 1 step) FLEKS run at `1x1`, `2x1`, `2x2` (`41.4 / 39.9 / 48.1 MiB` per rank) | `/proc/self/status` `VmRSS` immediately after `using LingXiaoPIC` + `AMReX.amrex_init(false)` before building `PICGrid` (`1,197–1,235 MiB` per rank) |
| **Steady-State Trajectory** | FLEKS `report_load_balance()` (`read_mem_usage()` from `/proc/self/stat` RSS) sampled every 50 steps via `#MONITOR ... 50 dnReportLB` | `/proc/self/status` `VmRSS` sampled at init (`step 0`), post-JIT (`step 1`), and every 50 steps over `2..nsteps` |
| **Internal Memory Breakdown** | AMReX `TinyProfiler` (`tiny_profiler.print_threshold=0`): `Cpu Memory`, `Pinned Memory`, `Async Memory` arena peak & avg bytes per region | Lifecycle checkpoints (`baseline` → `post_init` → `post_step1` → `end_pre_gc` → `end_post_gc`), `Base.gc_live_bytes()`, `Base.GC_Diff`, and `TimerOutputs` allocation totals |

All runs used the OpenMP-enabled `FLEKS.exe` (`OMP_NUM_THREADS={1,2}`) and CPU `jlamrex_jll` (`CUDA_Runtime_jll` `"version" => "none"`) with `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 julia -t {1,2}`, 2 repeats per `(solver, code, config)` cell.

---

## 3. Memory Watermark Comparison (Median Across Repeats)

| Solver | Config (MPI×Thr) | Code | OS Peak RSS / Rank Max (MiB) | OS Peak RSS Sum All Ranks (MiB) | Runtime Floor / Rank (MiB) | Incremental Peak Delta / Rank (MiB) | Steady-State End RSS / Rank (MiB) | Steady-State RSS Growth (MiB) | Peak Ratio (`JL / FLEKS`) |
|---|---|---|---|---|---|---|---|---|---|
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

*Notes:*
1. In `LingXiaoPIC.jl`, `VmHWM` (`OS Peak RSS`) occurs during initial package loading + JIT compilation (`baseline` / `post_init`), before `GC.gc()` drops steady-state RSS down to `~1,014–1,109 MiB`. Because that transient ~200 MiB spike masks the smaller simulation-state allocation, `Incremental Peak Delta` (`OS Peak - baseline`) reflects JIT/package-init variance (`~38–59 MiB`) rather than pure grid/particle memory.
2. Notice the `2x1 → 2x2` threading cost in `FLEKS`: enabling `OMP_NUM_THREADS=2` adds `~8–10 MiB`/rank (`39.95 → 48.07 MiB` floor; `57.96 → 67.94 MiB` Hybrid; `97.25 → 107.62 MiB` Full-PIC) from OpenMP thread stacks/runtime and `Pts::sum_moments_node_deposit` thread scratch buffers (`0.44 MiB` in `Cpu Memory`).

---

## 4. Internal Memory Breakdown

### 4.1 FLEKS AMReX Arena Watermarks (`MaxMem max` per Rank, MiB)

| Solver | Config | `Domain::regrid` (Cpu) | `FillBoundary_nowait()` (Cpu) | `Pts::sum_moments_node_deposit` (Cpu) | `GMRES::solve()` + `E_iterate` + `build_E_precond` (Cpu) | `The_Pinned_Arena` (Pinned) | Total Tracked Arena Peak |
|---|---|---:|---:|---:|---:|---:|---:|
| **Hybrid-PIC** | `1x1` | `14.00` | `2.70` | `—` | `—` | `8.00` | `~24.9 MiB` |
| | `2x1` | `7.33` | `1.55` | `—` | `—` | `8.00` | `~17.0 MiB` |
| | `2x2` | `7.33` | `1.55` | `0.44` | `—` | `8.00` | `~17.5 MiB` |
| **Full-PIC** | `1x1` | `41.00` | `2.70` | `—` | `0.95` | `8.00` | `~52.9 MiB` |
| | `2x1` | `20.00` | `1.55` | `—` | `0.47` | `8.00` | `~30.3 MiB` |
| | `2x2` | `20.00` | `1.55` | `0.44` | `0.47` | `8.00` | `~30.7 MiB` |

*Note:* Particle containers (`ParticleContainer` SoA/AoS storage allocated via AMReX `The_Arena` / standard `PODVector` outside `Domain::regrid` in this AMReX build) account for the remaining `~10–58 MiB` difference between tracked `Cpu/Pinned Memory` regions and `FLEKS`'s OS `Incremental Peak Delta` (`34.8 MiB` Hybrid `1x1`, `110.5 MiB` Full-PIC `1x1`).

### 4.2 `LingXiaoPIC.jl` Lifecycle & Julia GC Telemetry (Median per Rank)

| Solver | Config | Baseline RSS (MiB) | Post-Init RSS (MiB) | Post-Step1 RSS (MiB) | End Pre-GC RSS (MiB) | End Post-GC RSS (MiB) | GC Live Init → End (MiB) | Steady Step Allocs (`2..N`, MiB) | GC Cycles / Pause (ms) |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| **Hybrid-PIC** | `1x1` | `1,234.60` | `1,237.10` | `1,104.84` | `1,109.37` | `1,031.66` | `49.06 → 46.09` | `0.0000` (`0 B`) | `0 / 0.0` |
| (599 steady steps) | `2x1` | `1,230.84` | `1,234.98` | `1,025.20` | `1,031.37` | `1,031.37` | `49.06 → 46.09` | `0.0000` (`0 B`) | `0 / 0.0` |
| | `2x2` | `1,207.81` | `1,211.72` | `1,004.66` | `1,014.27` | `1,014.27` | `49.31 → 46.10` | `5.3835` (`~9.2 KiB/step`) | `0 / 0.0` |
| **Full-PIC** | `1x1` | `1,234.38` | `1,247.81` | `1,083.49` | `1,083.88` | `1,083.88` | `49.05 → 47.63` | `0.0002` (`~1 B/step`) | `0 / 0.0` |
| (199 steady steps) | `2x1` | `1,227.94` | `1,234.09` | `1,050.67` | `1,050.75` | `1,050.75` | `49.05 → 46.84` | `0.0002` (`~1 B/step`) | `0 / 0.0` |
| | `2x2` | `1,197.31` | `1,203.28` | `1,025.68` | `1,026.23` | `1,026.23` | `49.30 → 46.85` | `5.7908` (`~29.8 KiB/step`) | `0 / 0.0` |

*Key insights from Julia GC & allocation telemetry:*
- **Zero-allocation steady-state hot loops:** Over 599 Hybrid steps (`1x1`, `2x1`), `step_hybrid!` allocates **`0 B`**; over 199 Full-PIC steps (`1x1`, `2x1`), `step_implicit_pic!` allocates only `0.0002 MiB` total (`~200 B` total, i.e., `~1 B/step` amortized). Under `2x2` (`julia -t 2`), `Threads.@threads :static` task scheduling allocates `~9.2 KiB/step` (Hybrid) and `~29.8 KiB/step` (Full-PIC) of short-lived task/closure buffers (`5.4–5.8 MiB` total), triggering **zero GC pauses**.
- **Hybrid `1x1` repeat-2 note:** In `hybrid 1x1 r2`, `post_step1` RSS stayed at `1,174.37 MiB` during steps `1..600` (because no GC ran to unmap pre-step-1 compiler buffers) before `end_post_gc` returned it to `1,018.95 MiB`.

---

## 5. Steady-State Watermark Stability (Leak Check)

- **`FLEKS`:** Completely flat from step `50` to step `N`: `+0.00 to +0.10 MiB` across all Hybrid (`600` steps) and Full-PIC (`200` steps) runs.
- **`LingXiaoPIC.jl` Full-PIC (200 steps):** Flat to `<0.6 MiB` (`+0.39 MiB` at `1x1`, `+0.08 MiB` at `2x1`, `+0.55 MiB` at `2x2`).
- **`LingXiaoPIC.jl` Hybrid-PIC (600 steps):** Gradual `+4.5 to +9.6 MiB` RSS increase (`1x1 r1`: `1,035.31 → 1,044.37 MiB`, with `+7.19 MiB` occurring after step 300 / `t = 6` during nonlinear reconnection; `2x1`: `+5.6–6.7 MiB`; `2x2`: `+9.4–9.8 MiB`), while `gc_live_end` **decreased** (`49.06 → 46.09 MiB`) and Julia heap allocations were `0 B` (`1x1`/`2x1`). This reflects monotonic AMReX C++ `ParticleTile` vector capacity growth in the magnetic-island boxes as plasma concentrates into fewer boxes during nonlinear reconnection (a C++ `PODVector` capacity watermark rather than a Julia heap leak).

---

## 6. Practical Implications

1. **Per-rank vs. Multi-node Scaling:** For small problems (`<150 MiB` simulation state), `LingXiaoPIC.jl`'s `~1.0–1.25 GiB` per-rank Julia/LLVM runtime floor dominates memory footprint. Prefer **fewer MPI ranks with more Julia threads** (or larger domains per rank) when memory-constrained, since threads share the `~1.2 GiB` runtime while each MPI rank duplicates it.
2. **Large-Problem Crossover:** Because `LingXiaoPIC.jl`'s steady-state per-step allocations are essentially zero (`0 B` Hybrid, `~1 B/step` Full-PIC single-threaded) and its C++ AMReX grid/particle containers mirror `FLEKS`, the fixed `~1.2 GiB` runtime overhead becomes a small fraction once per-rank simulation state reaches multi-GB scale.

---

## 7. Artifacts Produced

- Memory benchmark driver: [bench_memory_fadeev.jl](file:///home/hyzhou/simulation/LingXiaoPlasma/LingXiaoPIC.jl/benchmark/fleks_comparison/bench_memory_fadeev.jl)
- Memory campaign runner: [run_memory_campaign.py](file:///home/hyzhou/simulation/LingXiaoPlasma/LingXiaoPIC.jl/benchmark/fleks_comparison/run_memory_campaign.py)
- Results CSVs: [memory_summary.csv](file:///home/hyzhou/simulation/LingXiaoPlasma/LingXiaoPIC.jl/benchmark/fleks_comparison/results/memory_summary.csv), [memory_raw.csv](file:///home/hyzhou/simulation/LingXiaoPlasma/LingXiaoPIC.jl/benchmark/fleks_comparison/results/memory_raw.csv), [memory_timeseries.csv](file:///home/hyzhou/simulation/LingXiaoPlasma/LingXiaoPIC.jl/benchmark/fleks_comparison/results/memory_timeseries.csv), [fleks_arena_memory.csv](file:///home/hyzhou/simulation/LingXiaoPlasma/LingXiaoPIC.jl/benchmark/fleks_comparison/results/fleks_arena_memory.csv)

---

## 8. Post-Optimization Memory & Timing Measurements (`perf/memory-reduction`)

Following [Issue #7](https://github.com/LingXiaoPlasma/LingXiaoPIC.jl/issues/7), the optimizations below were implemented on branch `perf/memory-reduction`:

1. **Zero-dependency `BorisPushersCore`**: Replaced `BorisPushers` (which transitively pulled in `KernelAbstractions`, `Adapt`, `Atomix`, `LLVM.jl`, `SciMLBase`, `OrdinaryDiffEqCore`, and activated `LingXiaoPICKAExt` on CPU-only runs).
2. **Optional `[weakdeps]` extensions**: Moved `FastInterpolations`, `Unitful`, `Exosphere`, and `IonosphereElectrodynamics` to package extensions.
3. **Lazy `MultiFab` allocation in `HybridSimulation`**: Disabled optional buffers (`center_lap_B`, `node_hyper_E`, `node_eta_map`, `node_eta_hyper_map`, `center_hyp_phi`, `center_div_B`, fluid `Pe` buffers, `smooth_scratch`, `center_B_star`, `node_E_star`, `center_B_start`, and per-species `node_plasma_prev`) remain empty, and SSPRK3 reuses a single `k_stages` slot per level instead of 4.
4. **Opt-in `reclaim_memory!()` + single-solver benchmark dispatch**: Exported `reclaim_memory!(; gc = true)` (`GC.gc(true)` + Linux glibc `malloc_trim(0)`) and refactored `bench_memory_fadeev.jl` so each invocation JIT-compiles only the selected solver (`--reclaim`).

### 8.1 Core Loading Footprint (`/proc/self/smaps_rollup`, CPU, `NormalizedUnits`, No Optional Weakdeps)

| Lifecycle Stage | RSS (MiB) | `VmHWM` (MiB) | `PSS` (MiB) | `Private_Dirty` (MiB) |
|---|---:|---:|---:|---:|
| Bare `julia` | `210.7` | `210.7` | `208.6` | `101.3` |
| `+ using AMReX` | `415.4` | `415.1` | `413.1` | `209.7` |
| `+ using LingXiaoPIC` | `503.6` (`+88.2`) | `503.3` | `501.0` | `264.3` |
| `+ amrex_init(false)` (`OMP_NUM_THREADS=1`) | `525.7` | `525.1` | `523.0` | `281.7` |
| `+ HybridSimulation` + Fadeev grid (`10×10` PPC) | `580.4` | `580.0` | `577.8` | `330.7` |
| `+ step_hybrid!` JIT | `580.7` | `580.1` | `578.0` | `330.7` |
| `+ reclaim_memory!()` | `557.1` | `580.1` | `554.4` | `307.1` |

Compared to the pre-optimization `+ using LingXiaoPIC` baseline (`639.4 MiB` RSS, `+225 MiB` over `AMReX`), package loading overhead dropped by **`-135.8 MiB` (`-60.8%`)**.

### 8.2 Fadeev Benchmark Before vs. After (CPU, `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`)

All runs below load `Unitful` + `TimerOutputs` via `bench_memory_fadeev.jl` (Hybrid 600 steps, Full-PIC 200 steps). "Opt + Reclaim" uses `--heap-size-hint=128M --gcthreads=1,0`, `MALLOC_ARENA_MAX=2`, and `--reclaim`.

| Solver | Config | Mode | Baseline RSS / Rank (MiB) | `VmHWM` / Rank (MiB) | `VmHWM` Sum (MiB) | End Post-GC RSS (MiB) | Steady Step Time (ms/step) | Steady Allocs / GC (ms) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **Hybrid-PIC** | `1x1` | Pre-opt (`cb87bbf`) | `1,234.6` | `1,273.4` | `1,273.4` | `1,031.7` | `—` *(12.89 in `REPORT.md`)* | `0 B` / `0.0` |
| | `1x1` | Post-opt (default flags) | `662.0` | `721.5` (`-43.3%`) | `721.5` | `656.0` | `13.48` | `0 B` / `0.0` |
| | `1x1` | Post-opt + Opt Flags + Reclaim | `604.5` | **`680.8` (`-46.5%`)** | **`680.8`** | **`599.4`** | **`13.26`** | `0 B` / `0.0` |
| | `2x1` | Pre-opt (`cb87bbf`) | `1,230.8` | `1,290.3` | `2,557.0` | `1,031.4` | `—` | `0 B` / `0.0` |
| | `2x1` | Post-opt (default flags) | `669.3` | `732.1` (`-43.3%`) | `1,452.4` | `643.0` | `7.35` | `0 B` / `0.0` |
| | `2x1` | Post-opt + Opt Flags + Reclaim | `606.3` | **`679.5` (`-47.3%`)** | **`1,350.0`** | **`589.8`** | **`7.05`** | `0 B` / `0.0` |
| **Full-PIC** | `1x1` | Pre-opt (`cb87bbf`) | `1,234.4` | `1,278.0` | `1,278.0` | `1,083.9` | `—` | `~1 B/step` / `0.0` |
| | `1x1` | Post-opt (default flags) | `699.6` | `757.5` (`-40.7%`) | `757.5` | `735.0` | **`66.83`** *(repeats `67.5–68.4`)* | `~1 B/step` / `0.0` |
| | `1x1` | Post-opt + Opt Flags + Reclaim | `620.4` | **`668.4` (`-47.7%`)** | **`668.4`** | **`643.0`** | `72.68` *(repeats `70.8–73.6`)* | `~1 B/step` / `0.0` |
| | `2x1` | Pre-opt (`cb87bbf`) | `1,227.9` | `1,275.1` | `2,532.3` | `1,050.8` | `—` | `~1 B/step` / `0.0` |
| | `2x1` | Post-opt (default flags) | `700.3` | `715.8` (`-43.9%`) | `1,429.9` | `694.4` | `36.35` | `~1 B/step` / `0.0` |
| | `2x1` | Post-opt + Opt Flags + Reclaim | `628.4` | **`639.8` (`-49.8%`)** | **`1,277.9`** | **`619.5`** | `38.13` | `~1 B/step` / `0.0` |

In a dedicated 2-rank MPI `HybridSimulation` (`10×10` PPC) `smaps_rollup` check with Opt Flags + `reclaim_memory!()`, per-rank `RSS` was **`570.3 MiB`**, `Shared_Clean` **`256.2–256.3 MiB`** (shared across ranks on the same node), `Private_Dirty` **`312.3–312.4 MiB`**, and true proportional resident memory (`PSS`) **`440.3 MiB/rank`** (`~325 MiB/rank` amortized on a 20-rank node).

> **Trade-off Note:** For Full-PIC GMRES runs, `--heap-size-hint=128M` / `MALLOC_ARENA_MAX=2` saves an extra `~80–90 MiB/rank` RSS at a small `~4–6%` Krylov/malloc runtime cost (`~36.4 → 38.1 ms/step` at `2x1`), whereas Hybrid-PIC runs at equal or slightly faster speed (`7.35 → 7.05 ms/step` at `2x1`) with those flags enabled.

<img align="right" src="docs/src/assets/logo.svg" alt="LingXiaoPlasma logo" width="110">

# LingXiaoPIC.jl

[![Stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://lingxiaoplasma.github.io/LingXiaoPIC.jl/stable)
[![Dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://lingxiaoplasma.github.io/LingXiaoPIC.jl/dev)
[![Build Status](https://github.com/LingXiaoPlasma/LingXiaoPIC.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/LingXiaoPlasma/LingXiaoPIC.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![Coverage](https://codecov.io/gh/LingXiaoPlasma/LingXiaoPIC.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/LingXiaoPlasma/LingXiaoPIC.jl)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)

Pure-Julia implementation of the **Flexible Exascale Kinetic Simulator ([FLEKS](https://github.com/SWMFsoftware/FLEKS))** (**灵鸮 / 凌霄**, *Língxiāo*) for space and astrophysical plasma simulations on block-structured Adaptive Mesh Refinement (AMR) grids, built on [`AMReX.jl`](https://github.com/henry2004y/AMReX.jl).

## Key Features

- **Hybrid-PIC Solver (`HybridSimulation`)**: Kinetic ion macro-particles coupled to a massless fluid electron closure with Predictor-Corrector RK4/SSPRK3 magnetic sub-cycling, generalized Ohm's law (convective, Hall, ambipolar electron pressure, MUSCL-Rusanov upwind diffusion, and optional resistive/hyper-resistive dissipation), and internal planetary body obstacles (`BODY_INSULATING`, `BODY_LINETIED`, `BODY_CONDUCTING`).
- **Semi-Implicit ($\theta$-Scheme) Full-PIC Solver (`ImplicitPICSimulation`)**: Unconditionally stable $\theta$-implicit Maxwell field solver with 81/243-component nodal particle mass matrix $M_{ij}$, Esirkepov charge-conserving current deposition, matrix-free `Krylov.jl` GMRES/BiCGSTAB solvers with preconditioners (`PRECOND_DIAG`, `PRECOND_BLOCK_JACOBI`, `PRECOND_DILU`, `PRECOND_MBILU`, `PRECOND_BILU`), and elliptic $\nabla\cdot\mathbf{E}$ cleaning.
- **Explicit Full-PIC Solver (`ExplicitPICSimulation`)**: Leapfrog and 2nd-order predictor-corrector electromagnetic PIC integration with sub-cycled Maxwell updates and Esirkepov charge-conserving current deposition.
- **Block-Structured AMR & Exact Particle Resampling**: Multi-level staggered cell/node grids (`PICGrid`), status bitmasks (`Bit`), coarse-fine synchronization (`sync_amr_fields!`), cell-wise octree particle splitting (`split_particles!`), and exact mass-, momentum-, and energy-conserving 3-to-2 cluster merging (`merge_particles!`).
- **Space Physics, Exosphere & Reactions**: Static intrinsic magnetic fields (`DipoleB0`, spherical harmonic `CrustalB0`), neutral exosphere models (`ExosphereModel`) with EUV attenuation (`ShadowCylinder`, `OpticalDepth`, Chapman function), photo/electron-impact ionization, charge exchange, recombination, chemistry networks (`ReactionSet`), and ionospheric emission (`IonosphereEmission`).
- **Consistent Unit Systems & Preset Initial Conditions**: `Unitful.jl`-backed unit systems (`PhysicalUnits`, `PlanetaryUnits`, `NormalizedUnits`) that convert physical inputs to code units once at setup, plus ready-to-use equilibrium and wave presets (`GemIC`, `FadeevIC`, `ForceFreeIC`, `WaveIC`, `TopHatIC`, `BeamIC`).
- **Diagnostics & Post-Processing**: Relativistic and non-relativistic test particle tracing (`TestParticleTracker`), guiding-center drift decomposition (`calc_guiding_center_drifts`), cubic spline field interpolants (`FastInterpolations.jl`), and `TimerOutputs.jl` profiling.

## Installation

`LingXiaoPIC.jl` requires `AMReX.jl`. Install both packages in development mode:

```julia
using Pkg
Pkg.add("AMReX")
Pkg.develop(url="https://github.com/LingXiaoPlasma/LingXiaoPIC.jl")
```

Or from local checkouts:

```julia
using Pkg
Pkg.develop(path="/path/to/AMReX.jl")
Pkg.develop(path="/path/to/LingXiaoPIC.jl")
```

## Quick Start

```julia
using AMReX
using LingXiaoPIC

AMReX.amrex_init()

# 1. Configure a 1D/Fake-2D periodic domain
grid_cfg = GridConfig(
    n_cells     = (32, 4, 1),
    prob_lo     = (0.0, 0.0, 0.0),
    prob_hi     = (4.0, 0.5, 1.0),
    is_periodic = (true, true, true),
)
grid = PICGrid(grid_cfg)

# 2. Define a cold proton background species
sp_cfg = SpeciesConfig(
    name    = "ion",
    charge  = 1.0,
    mass    = 1.0,
    ppc     = (2, 2, 1),
    density = 1.0 / (4π),
    u_th    = (1e-5, 1e-5, 1e-5),
)

# 3. Configure the Hybrid-PIC solver with Hall physics & RK4 sub-cycling
solver_cfg = HybridSolverConfig(
    use_rk4                 = true,
    n_subcycle              = 4,
    use_predictor_corrector = true,
    use_hall                = true,
)

sim = HybridSimulation(grid, [sp_cfg]; solver_cfg=solver_cfg)

# 4. Initialize right-hand circularly polarized Whistler wave
k  = 2π / 4.0
dB = 0.01
init_hybrid_fields!(sim;
    B_fn = (x, y, z) -> (1.0, dB * cos(k * x), -dB * sin(k * x)),
    E_fn = (x, y, z) -> (0.0, 0.0, 0.0),
)
init_particles_maxwellian!(sim.species[1], grid)
sum_all_species_moments!(sim)

# 5. Advance in time
for step in 1:20
    step_hybrid!(sim, 0.01)
end

print_timer(sim)
AMReX.amrex_finalize()
```

## Runnable Physics Demos

Self-contained [`Literate.jl`](https://github.com/fredrikekre/Literate.jl) + [`CairoMakie.jl`](https://docs.makie.org/) demonstration scripts are available in [`examples/`](examples/):

- `examples/waves_dispersion.jl` — Whistler, Alfvén, and light wave dispersion
- `examples/gem_reconnection.jl` — GEM challenge magnetic reconnection
- `examples/instabilities_shocks.jl` — Two-stream instability and shock formation
- `examples/planetary_interaction.jl` — Planetary magnetosphere, intrinsic dipole/crustal field, and exospheric pickup ions
- `examples/amr_test_particles.jl` — Multi-level AMR particle splitting/merging and guiding-center test particle tracing
- `examples/iaw_landau_damping.jl` — Ion acoustic wave (IAW) Landau damping
- `examples/pcai_instability.jl` — Proton cyclotron anisotropy instability (PCAI)
- `examples/hfa_beam_td.jl` — 2D Hot Flow Anomaly driven by a foreshock proton beam interacting with a thick tangential discontinuity (Vu et al. 2022)
- `examples/hfa_planar_shock.jl` — 2D Hot Flow Anomaly from a moving thick tangential discontinuity interacting with a reflecting planar shock (Vu et al. 2022)

## Running the Test Suite

Run the full test suite (including `Aqua.jl` code quality checks and all 16 physics verification modules):

```bash
julia --project=LingXiaoPIC.jl -e 'using Pkg; Pkg.test()'
```

You can also run specific test suites via `test_args`:

```bash
# Run only Whistler & Ohm's law tests
julia --project=LingXiaoPIC.jl -e 'using Pkg; Pkg.test(; test_args=["whistler"])'

# Run boundary condition, inner body, and exosphere/reaction tests
julia --project=LingXiaoPIC.jl -e 'using Pkg; Pkg.test(; test_args=["bc", "body", "reactions"])'
```

## Performance & Memory Benchmarks

Matched 2D Fadeev reconnection benchmarks against C++ `FLEKS` (`64×32×1`, `16×16×1` boxes, `10×10` PPC; `1x1`, `2x1`, `2x2` MPI × threads) are recorded in [docs/src/performance_benchmarks.md](docs/src/performance_benchmarks.md), [benchmark/fleks_comparison/REPORT.md](benchmark/fleks_comparison/REPORT.md), and [benchmark/fleks_comparison/MEMORY_REPORT.md](benchmark/fleks_comparison/MEMORY_REPORT.md):

- **Hybrid-PIC (600 steps, 204.8k ions):** `LingXiaoPIC.jl` is `1.30×` faster at `1x1` (`7.73 s` vs. `10.02 s`), `1.24×` faster at `2x1` (`4.28 s` vs. `5.31 s`), and `1.63×` faster at `2x2` (`4.05 s` vs. `6.59 s`), with `0 B` steady-state Julia heap allocations (`1x1`/`2x1`) and `0` GC pauses.
- **Semi-Implicit Full-PIC (200 steps, 409.6k particles):** Near-parity at `1x1` (`13.83 s` vs. `13.60 s`) and `2x1` (`7.13 s` vs. `7.31 s`), and `1.45×` faster at `2x2` (`5.25 s` vs. `7.59 s`) via box-level `Threads.@threads :static` scaling (`2.64×` vs. `1x1`), matching GMRES at `2.0` iterations/step.
- **Memory Footprint:** `LingXiaoPIC.jl` carries a `~1.0–1.25 GiB` per-rank Julia/LLVM runtime floor (duplicated per MPI rank, shared across Julia threads) vs. `FLEKS`'s `~40–48 MiB` C++/MPI/OpenMP floor (`OS Peak RSS`: `1,235–1,290 MiB`/rank vs. `58–152 MiB`/rank).


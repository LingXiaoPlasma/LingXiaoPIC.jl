```@raw html
---
layout: home

hero:
  name: "LingXiaoPIC.jl"
  text: "Flexible Exascale Kinetic Simulator in Julia"
  tagline: "High-performance Hybrid-PIC and Semi-Implicit Full-PIC space plasma simulations on block-structured AMReX meshes."
  image:
    src: /logo.svg
    alt: LingXiaoPlasma logo
  actions:
    - theme: brand
      text: Getting Started
      link: /getting_started
    - theme: brand
      text: Runnable Demos
      link: /examples/waves_dispersion
    - theme: alt
      text: Hybrid-PIC Guide
      link: /hybrid_pic
    - theme: alt
      text: API Reference
      link: /api

features:
  - title: Hybrid-PIC & Generalized Ohm's Law
    details: Kinetic ion macro-particles coupled to a massless fluid electron closure with Predictor-Corrector RK4/SSPRK3 magnetic sub-cycling, Hall, ambipolar pressure, and MUSCL-Rusanov upwind diffusion (plus optional resistive/hyper-resistive terms for compatibility and comparison).
  - title: Semi-Implicit (θ-Scheme) Full-PIC
    details: Unconditionally stable θ-implicit Maxwell field solver with Esirkepov charge-conserving current deposition, 81/243-component nodal mass matrix, matrix-free Krylov.jl GMRES/BiCGSTAB, and accurate div(E) cleaning.
  - title: Block-Structured AMR & Exact Resampling
    details: Multi-level adaptive mesh refinement via AMReX.jl alongside cell-wise octree particle splitting and exact mass-, momentum-, and energy-conserving 3-to-2 cluster merging.
  - title: Rich Diagnostics & Zero-Allocation Design
    details: Relativistic/non-relativistic test particle tracing, guiding-center drift decomposition, FastInterpolations.jl cubic spline field evaluators, TimerOutputs.jl profiling, and AirspeedVelocity.jl benchmarks.
---
```

# Overview

**LingXiaoPIC.jl** (**灵鸮 / 凌霄**, *Língxiāo*) is a pure-Julia port of the [SWMFsoftware/FLEKS](https://github.com/SWMFsoftware/FLEKS) C++ kinetic plasma code, built atop **AMReX.jl**. By combining AMReX's block-structured domain decomposition and Structure-of-Arrays (SoA) particle containers with idiomatic, zero-allocation Julia kernels, `LingXiaoPIC.jl` delivers high performance alongside interactive composability.

## Quick Example: Hybrid-PIC Whistler Wave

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
k = 2π / 4.0
dB = 0.01
init_hybrid_fields!(sim;
    B_func = (x, y, z) -> (1.0, dB * cos(k * x), -dB * sin(k * x)),
    E_func = (x, y, z) -> (0.0, 0.0, 0.0)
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


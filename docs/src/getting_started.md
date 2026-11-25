# Getting Started

## Installation

`LingXiaoPIC.jl` depends on `AMReX.jl` for block-structured AMR and SoA particle containers, alongside pure-Julia packages (`Krylov.jl`, `LinearOperators.jl`, `FastInterpolations.jl`, `StaticArrays.jl`, `OffsetArrays.jl`, `TimerOutputs.jl`, `PrecompileTools.jl`).

```julia
using Pkg
Pkg.develop(path="/path/to/AMReX.jl")
Pkg.develop(path="/path/to/LingXiaoPIC.jl")
```

## Simulation Workflow

Every `LingXiaoPIC.jl` simulation follows a clean, declarative workflow:

1. **Initialize AMReX**: Call `AMReX.amrex_init()`.
2. **Build the Grid**: Construct a [`GridConfig`](@ref) and [`PICGrid`](@ref) (optionally passing geometric refinement shapes `BoxShape`, `SphereShape`, etc.).
3. **Define Species & Boundary Conditions**: Construct one or more [`SpeciesConfig`](@ref) structs, [`FieldBCConfig`](@ref), and [`ParticleBCConfig`](@ref).
4. **Construct the Solver**:
   - [`HybridSimulation`](@ref) for Hybrid-PIC (kinetic ions + fluid electrons).
   - [`ImplicitPICSimulation`](@ref) for Semi-Implicit ($\theta$-scheme) Full-PIC (kinetic electrons + kinetic ions).
   - [`TestParticleTracker`](@ref) for tracing test particles in prescribed or gridded electromagnetic fields.
5. **Initialize Fields & Particles**:
   - Call `init_hybrid_fields!` or `init_implicit_fields!` with analytical closures `(x, y, z) -> (Fx, Fy, Fz)`.
   - Call `init_particles_maxwellian!` for each species.
6. **Time Stepping & Diagnostics**:
   - Advance via `step_hybrid!(sim, dt)` or `step_implicit_pic!(sim, dt)`.
   - Query magnetic/electric/kinetic energies (`calc_B_energy`, `calc_E_energy`, `sim.total_plasma_energy`) and profiling tables (`print_timer(sim)`).

## Running the Test Suite

`LingXiaoPIC.jl` includes a modular test suite ported from the C++ FLEKS standalone verification tests. You can run the entire suite or filter specific test modules via `test_args`:

```julia
using Pkg

# Run all 11 test modules:
Pkg.test("LingXiaoPIC")

# Run only Whistler & Ohm's law tests:
Pkg.test("LingXiaoPIC"; test_args=["--test=whistler"])

# Run boundary condition and inner body tests:
Pkg.test("LingXiaoPIC"; test_args=["bc", "body"])
```


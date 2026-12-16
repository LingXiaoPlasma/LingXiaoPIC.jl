# I/O, Restart, Diagnostics & Test Particles

## Simulation I/O, Plotfiles & Checkpointing (`src/io.jl`)

`LingXiaoPIC.jl` provides native multi-level AMReX plotfiles, SWMF/BATSRUS `.out` IDL binary outputs, checkpoint/restart persistence, diagnostic log writers, and cadence scheduling for `HybridSimulation`, `ImplicitPICSimulation`, and `ExplicitPICSimulation`.

### Native AMReX & HDF5 Plotfiles

[`write_sim_plotfile!`](@ref) packs cell-centered fields and moments (expanding `{fluid}` and `{all}` macros via [`expand_plot_vars`](@ref)) across all AMR levels into a standard AMReX plotfile directory (or HDF5 plotfile with `hdf5 = true`), with optional `ParticleContainer` export (`include_particles = true`):

```julia
write_sim_plotfile!(sim, "plt_000100"; vars = ["{fluid}"], include_particles = true)
write_sim_plotfile!(sim, "plt_000100_h5"; vars = ["Bx", "By", "Bz", "Ex", "Ey", "Ez", "Pe"], hdf5 = true)
```

### SWMF `.out` IDL Binary Output

[`write_idl_out!`](@ref) writes single-file Fortran-unformatted SWMF `.out` binary files (`real4 = true` for `Float32`, `real4 = false` for `Float64`) directly readable by `Batsrus.jl` (`load("file.out")`) and `flekspy`, with optional `(plot_min, plot_max)` sub-box slicing:

```julia
write_idl_out!(sim, "z=0_n000100.out"; vars = ["{fluid}"], real4 = true)
```

### Checkpoint & Restart

[`save_checkpoint!`](@ref) and [`load_checkpoint!`](@ref) persist and restore all electromagnetic `MultiFab`s (via `AMReX.vismf_write` / `vismf_read!`), all species `ParticleContainer`s (via `AMReX.checkpoint` / `AMReX.restart!`), and time/step/ID metadata:

```julia
save_checkpoint!(sim, "restart_000100")
# In a fresh simulation with matching GridConfig and SpeciesConfig:
load_checkpoint!(sim_restarted, "restart_000100")
```

### Diagnostic Logs & Event Scheduling

- **[`EventSchedule`](@ref)** (`is_time_to!`, `next_event_time`): Step (`dn`) and simulation-time (`dt`) cadence triggers.
- **[`LogWriter`](@ref)** & **[`write_sim_log!`](@ref)**: Appends global energies ($E_B, E_E, E_{\text{tot}}, E_{K,s}$), particle counts, $\max|\nabla\cdot\mathbf{B}|$, and $\max|\nabla\cdot\mathbf{E}|$ to a tabular `.log` file on MPI rank 0.
- **[`SimulationController`](@ref)** & **[`process_outputs!`](@ref)**: Unified orchestrator driving multiple [`PlotSpec`](@ref) streams (`:amrex`, `:amrex_hdf5`, `:idl_out`), checkpoints, and log writers inside a time loop.

## Test Particle Tracker (`TestParticleTracker`)

[`TestParticleTracker`](@ref) traces ensembles of non-self-consistent test ions or electrons through analytical closures or gridded `MultiFab` electromagnetic fields (`node_E`, `node_B`), and supports seeding directly from PIC species and saving/reloading trajectories:

```julia
tracker = TestParticleTracker(grid; charge=1.0, mass=1.0, relativistic=false)
ids = add_test_particles!(tracker, [(0.5, 0.5, 0.0)], [(0.1, 0.0, 0.05)])
# Or seed directly from a PIC species inside a geometric region:
ids = init_test_particles_from_pic!(tracker, sim.species[1], grid;
        region = BoxShape((0.0, 0.0, -1.0), (1.0, 1.0, 1.0)), stride = 4, max_particles = 500)

for step in 1:100
    step_test_particles!(tracker, dt; E_fn = E_func, B_fn = B_func)
end

save_test_particles(tracker, "trajectories.csv")
load_test_particles!(tracker2, "trajectories.csv")
```

### Guiding-Center Drift & Adiabatic Invariant Diagnostics

- **[`calc_magnetic_moment`](@ref)**: Computes the first adiabatic invariant
  $$\mu = \frac{\gamma^2 m v_\perp^2}{2 B}$$
  for both non-relativistic ($\gamma = 1$) and relativistic ($\gamma = \sqrt{1 + u^2/c^2}$) particles.
- **[`calc_guiding_center_drifts`](@ref)**: Decomposes guiding-center motion into:
  - $\mathbf{E}\times\mathbf{B}$ drift: $\mathbf{v}_{E\times B} = \frac{\mathbf{E}\times\mathbf{B}}{B^2}$
  - $\nabla B$ drift: $\mathbf{v}_{\nabla B} = \frac{m v_\perp^2}{2 q B^3}(\mathbf{B}\times\nabla B)$
  - Curvature drift: $\mathbf{v}_{\text{curv}} = \frac{m v_\parallel^2}{q B^2}(\hat{\mathbf{b}}\times\boldsymbol{\kappa})$
  - Polarization drift: $\mathbf{v}_{\text{pol}} = \frac{m}{q B^2}\frac{d\mathbf{E}_\perp}{dt}$

## High-Order Spline Interpolation (`FastInterpolations.jl`)

For post-processing, field-line tracing, and high-order test particle evaluation, `LingXiaoPIC.jl` provides an optional package extension (`LingXiaoPICFastInterpolationsExt`, activated by `using FastInterpolations`) backed by `src/interpolation.jl`:

- **[`build_scalar_interpolant`](@ref)** & **[`build_vector_field_interpolant`](@ref)**: Build zero-allocation `:linear`, `:quadratic`, or `:cubic` spline interpolants from any cell-centered or nodal `MultiFab`.
- **[`field_jacobian`](@ref)**: Evaluates the exact $3\times 3$ spatial Jacobian $\partial F_i / \partial x_j$ (`SMatrix{3, 3, Float64, 9}`) using analytic spline derivatives `FastInterpolations.deriv1` with **zero heap allocations**.
- **[`grad_field_magnitude`](@ref)**: Computes $\nabla|\mathbf{B}| = (\mathbb{J}_B^\top \mathbf{B}) / |\mathbf{B}|$ directly from the analytic spline Jacobian for high-accuracy $\nabla B$ drift calculations.
- **[`interpolate_along_line!`](@ref)**: Evaluates a gridded vector field along an arbitrary 1D trajectory cut in a single zero-allocation pass.

## Profiling (`TimerOutputs.jl`) & Benchmarks (`AirspeedVelocity.jl`)

Every `HybridSimulation`, `ImplicitPICSimulation`, and `TestParticleTracker` embeds a `TimerOutput` instance recording time and allocations across each algorithmic phase:

```julia
print_timer(sim)       # Pretty-print hierarchical timing & allocation table
reset_timer!(sim)      # Reset counters before a benchmark window
```

Both `AMReX.jl/benchmark/benchmarks.jl` and `LingXiaoPIC.jl/benchmark/benchmarks.jl` define a `BenchmarkGroup` (`const SUITE = BenchmarkGroup()`) compatible with `AirspeedVelocity.jl` (`benchpkg`) for continuous performance regression tracking.


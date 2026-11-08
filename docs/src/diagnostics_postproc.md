# Diagnostics, Test Particles & Interpolation

## Test Particle Tracker (`TestParticleTracker`)

[`TestParticleTracker`](@ref) traces ensembles of non-self-consistent test ions or electrons through analytical closures or gridded `MultiFab` electromagnetic fields (`node_E`, `node_B`):

```julia
tracker = TestParticleTracker(grid; charge=1.0, mass=1.0, relativistic=false)
ids = add_test_particles!(tracker, [(0.5, 0.5, 0.0)], [(0.1, 0.0, 0.05)])

for step in 1:100
    step_test_particles!(tracker, dt, E_func, B_func)
end

hist = tracker.trajectories[ids[1]]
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

For post-processing, field-line tracing, and high-order test particle evaluation, `FLEKS.jl` integrates `FastInterpolations.jl` in `src/interpolation.jl`:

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

Both `AMReX.jl/benchmark/benchmarks.jl` and `FLEKS.jl/benchmark/benchmarks.jl` define a `BenchmarkGroup` (`const SUITE = BenchmarkGroup()`) compatible with `AirspeedVelocity.jl` (`benchpkg`) for continuous performance regression tracking.


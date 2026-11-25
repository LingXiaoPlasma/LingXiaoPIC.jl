# Explicit Full-PIC Solver

[`ExplicitPICSimulation`](@ref) is a port of C++ FLEKS `PicExplicit.cpp`. It is an explicit electromagnetic particle-in-cell solver on the staggered grid: **E** and **J** are stored at nodes and **B** at cell centers. It uses normalized Gaussian units with $c = 1$:

```math
\frac{\partial \mathbf B}{\partial t} = -\nabla\times\mathbf E,\qquad
\frac{\partial \mathbf E}{\partial t} = \nabla\times\mathbf B - 4\pi\mathbf J .
```

## Time integration

**Leapfrog** (default):

1. Boris push $\mathbf v^{n-1/2}\to\mathbf v^{n+1/2}$, $\mathbf x^n\to\mathbf x^{n+1}$ with $(\mathbf E^n,\mathbf B^n)$.
2. Deposit the charge-conserving Esirkepov current $\mathbf J^{n+1/2}$ during the same pass. Optionally apply binomial smoothing; inside the body the current is zeroed.
3. Run `n_subcycle` explicit Maxwell leapfrog substeps, with $\Delta t_s = \Delta t/n_\text{sub}$:

```math
\mathbf B \mathrel{-}= \tfrac12\Delta t_s\nabla\times\mathbf E,\quad
\mathbf E \mathrel{+}= \Delta t_s(\nabla\times\mathbf B - 4\pi\mathbf J),\quad
\mathbf B \mathrel{-}= \tfrac12\Delta t_s\nabla\times\mathbf E .
```

**Second-order predictor-corrector** (`use_predictor_corrector = true`):

1. Trial current $\mathbf J^*$ at $t^n$ (particles are not moved).
2. Trial fields $(\mathbf E^*,\mathbf B^*)$.
3. Time-centred fields $\tfrac12(\mathbf E^n+\mathbf E^*)$ and $\tfrac12(\mathbf B^n+\mathbf B^*)$.
4. Corrector push and $\mathbf J^{n+1/2}$.
5. Restore $(\mathbf E^n,\mathbf B^n)$ and advance them with $\mathbf J^{n+1/2}$.

Because the Esirkepov deposition conserves charge, $\nabla\cdot\mathbf E - 4\pi\rho$ is preserved to round-off and no divergence cleaning is needed. The stable step is given by [`explicit_cfl_dt`](@ref).

## Example: vacuum light wave

```julia
using LingXiaoPIC
grid = PICGrid(GridConfig(n_cells=(32, 4, 1), prob_hi=(2π, π/4, 1.0)))
sim = ExplicitPICSimulation(grid, SpeciesConfig[];
                            solver_cfg=ExplicitSolverConfig(use_predictor_corrector=true))
init_explicit_fields!(sim; E_fn=(x, y, z) -> (0.0, 0.1cos(x), 0.0),
                           B_fn=(x, y, z) -> (0.0, 0.0, 0.1cos(x)))
dt = 0.5 * explicit_cfl_dt(sim)
for _ in 1:100
    step_explicit_pic!(sim, dt)
end
```

Physical inputs work the same way as for the other solvers:

```julia
using Unitful
us  = PhysicalUnits(; L=1u"km")          # c = speed of light by default
el  = Species(name="e", charge=-1, mass=9.109e-31u"kg", n=1u"cm^-3", temperature=1u"keV")
sim = ExplicitPICSimulation(PICGrid(us, dom), [el]; units=us,
                            options=ExplicitSolverConfig(relativistic=true))
```

## Verification (`test/test_explicit_lightwave.jl`)

Ported from C++ `tests/lightwave`:

- **Light wave:** after one period, energy is conserved to < 1e-6 (the C++ bound is a ratio in [0.3, 3]) and the phase error is < 2%, for both integrators.
- **Sub-cycling:** `n_subcycle = 2` with step $2\Delta t$ reproduces step $\Delta t$.
- **Langmuir oscillation:** $\omega = \omega_{pe}$ within 2%, and Gauss's law is preserved to round-off.


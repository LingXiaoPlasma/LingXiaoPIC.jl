# Hybrid-PIC Solver

## Physical Formulation

In the **Hybrid-PIC** model ([`HybridSimulation`](@ref)), ions (and optional heavy species or neutrals) are treated as kinetic macro-particles evolved via the non-relativistic Boris pusher, while electrons are modeled as a massless charge-neutralizing fluid ($n_e = \rho_i / e$).

### Generalized Ohm's Law

The nodal electric field $\mathbf{E}$ is evaluated from the generalized Ohm's law ([`assemble_ohm_E!`](@ref)):

$$\mathbf{E} = -\mathbf{u}_i \times \mathbf{B} + \frac{1}{\rho_{\text{eff}}}\mathbf{J} \times \mathbf{B} - \frac{\nabla p_e}{\rho_{\text{eff}}} + \mathbf{E}_{\text{upwind}} + \eta \mathbf{J} - \eta_H \nabla^2 \mathbf{J}$$

where:
- $\mathbf{J} = \frac{1}{4\pi}\nabla \times \mathbf{B}$ is the total current density (in Gaussian-normalized FLEKS units where $4\pi$ is absorbed via `invFourPI`),
- $\rho_{\text{eff}} = \max(\rho_i, \rho_{\text{min,ohm}})$ prevents vacuum division-by-zero in low-density wakes (`rho_min_ohm = 0.05` by default),
- $-\mathbf{u}_i \times \mathbf{B}$ is the convective (ideal MHD) electric field,
- $\frac{1}{\rho_{\text{eff}}}\mathbf{J} \times \mathbf{B}$ is the **Hall term** (`use_hall = true`), which decouples ions and electrons at ion inertial scales $d_i$ and supports dispersive Whistler waves,
- $-\frac{\nabla p_e}{\rho_{\text{eff}}}$ is the **ambipolar electron pressure gradient** ([`compute_ambipolar_E!`](@ref)), supporting either an adiabatic/isothermal polytropic closure $p_e = p_{e0}(\rho/\rho_0)^{\gamma_e}$ or a full advection-compression PDE for $p_e$ (`use_electron_pressure_eq = true`) discretized with 2nd-order MUSCL-Rusanov fluxes,
- $\mathbf{E}_{\text{upwind}}$ is the **2nd-order MUSCL-Rusanov upwind diffusion** (`use_upwind = true`, `upwind_limiter_theta`), the **recommended** magnetic stabilization mechanism in almost all cases: it scales with local characteristic wave speed rather than $k^4$, avoids the severe $\Delta t \propto \Delta x^4$ explicit stability penalty, and preserves discrete $\nabla\cdot\mathbf{B} = 0$ to machine precision through Faraday's curl,
- $\eta \mathbf{J}$ (`eta_resistivity`) provides physical resistive diffusion, and $-\eta_H \nabla^2 \mathbf{J}$ (`eta_hyper`) provides hyper-resistive current sheet dissipation, retained only for backward compatibility and comparison purposes.

### Faraday's Law & Magnetic Sub-Cycling

The cell-centered magnetic field $\mathbf{B}_c$ is advanced via Faraday's law:

$$\frac{\partial \mathbf{B}_c}{\partial t} = -\nabla \times \mathbf{E}_n$$

where $\mathbf{E}_n$ includes the generalized Ohm's law terms above (including $\mathbf{E}_{\text{upwind}}$ when `use_upwind = true`, ensuring $\nabla\cdot\mathbf{B}_c = 0$ is preserved identically), using either classical 4-stage Runge-Kutta (`use_rk4 = true`) or 3-stage Strong-Stability-Preserving Runge-Kutta (`use_rk4 = false`, SSPRK3), sub-cycled `n_subcycle` times per ion particle step $\Delta t$ ([`update_B_hybrid!`](@ref)).

### Predictor-Corrector Time Integration

When `use_predictor_corrector = true` in [`HybridSolverConfig`](@ref), [`step_hybrid!`](@ref) executes a 2-stage Predictor-Corrector cycle:
1. **Save State**: Particle tile coordinates and velocities are snapshotted (`save_particles_for_pc!`), and time-$n$ moments $\rho^n, \mathbf{M}^n$ are stored in `node_plasma_prev`.
2. **Predictor Push**: Particles are pushed a full step $\Delta t$ using $(\mathbf{E}^n, \mathbf{B}^n)$ and deposited at $\mathbf{x}^{n+1/2}$ to estimate time-centered moments, while $\mathbf{B}$ is sub-cycled to $\mathbf{B}^{*,n+1}$ with per-stage velocity reconstruction between $\mathbf{u}^n$ and $\mathbf{u}^*$.
3. **Corrector Push**: Particles are restored to time $n$ (`restore_particles_from_pc!`), pushed with time-centered fields $\mathbf{E}^{*,n+1/2}, \mathbf{B}^{*,n+1/2}$, and $\mathbf{B}^n$ is sub-cycled to $\mathbf{B}^{n+1}$.

### Electron Pressure Fluid Equation, Regional Dissipation, $\nabla\cdot\mathbf{B}$ Cleaning & Auto-Subcycling

- **Electron Pressure PDE ([`update_Pe_hybrid!`](@ref))**: When `use_electron_pressure_eq = true`, advances `center_Pe_state` via operator-split MUSCL/TVD conservative advection with exponential or explicit compression, Spitzer/field-aligned electron heat conduction (`heat_cond_kappa0`, `field_aligned_conduction`), and Ohmic + collisional electron-ion heating (`ei_collision_rate`).
- **Regional Dissipation ([`RegionalDissipation`](@ref))**: Adds spatially localized anomalous resistivity $\eta(\mathbf{x})$ and hyper-resistivity $\eta_H(\mathbf{x})$ inside any `AbstractGeoShape` via `HybridSolverConfig(regional_dissipation = [...])`.
- **Hyperbolic $\nabla\cdot\mathbf{B}$ Cleaning ([`solve_hyp_divB!`](@ref))**: Enabled via `use_hyperbolic_divB_cleaning = true` (`hyp_decay`), evolving a Dedner auxiliary scalar $\phi_B$ to propagate and damp divergence errors.
- **Adaptive CFL & Auto-Subcycling ([`calc_hybrid_dt_and_subcycle`](@ref))**: Computes the ion-kinetic macro-step $\Delta t$ and required Faraday subcycle count `n_subcycle` from whistler/Hall, resistive, and hyper-resistive RK4/SSPRK3 stability limits (applied automatically when `auto_subcycle = true`).


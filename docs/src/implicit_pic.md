# Semi-Implicit Full-PIC Solver

## $\theta$-Implicit Electromagnetic Formulation

Explicit full-PIC algorithms must resolve both the electron plasma frequency $\omega_{pe}\Delta t < 2$ and the speed-of-light Courant condition $c\Delta t < \Delta x$. **FLEKS.jl** implements the semi-implicit Moment-Implicit / Energy-Conserving $\theta$-scheme ([`ImplicitPICSimulation`](@ref)), which eliminates the strict $\omega_{pe}$ and light-wave CFL constraints for large-scale kinetic plasma simulations.

### Time-Centered Field Equations

Using the time-centered midpoint weighting $\theta = 0.5$ (`solver_cfg.theta = 0.5`, the only permitted value so exact discrete energy conservation and second-order temporal accuracy are preserved), the half-step electric field $\mathbf{E}^{n+1/2} = \frac{1}{2}(\mathbf{E}^{n+1} + \mathbf{E}^n)$ satisfies the coupled implicit Maxwell-Vlasov system:

$$\mathbf{E}^{n+1/2} + \frac{4\pi \theta \Delta t}{2}(\mathbf{J}^{n+1} + \mathbf{J}^n) - \theta \Delta t \nabla \times \mathbf{B}^{n+1/2} = \mathbf{E}^n$$

where Faraday's law gives $\mathbf{B}^{n+1} = \mathbf{B}^n - \Delta t \nabla \times \mathbf{E}^{n+1/2}$.

### Particle Mass Matrix $M_{ij}$ & Hat Current $\hat{\mathbf{J}}$

Linearizing the implicit Boris velocity update with respect to $\mathbf{E}^{n+1/2}$ yields a linear relation between the time-centered current density and the unknown nodal electric field:

$$\mathbf{J}_{\text{bar}}(\mathbf{x}_g) = \hat{\mathbf{J}}(\mathbf{x}_g) + \frac{1}{4\pi \theta \Delta t}\sum_{g'} \mathbb{M}_{g, g'} \mathbf{E}^{n+1/2}(\mathbf{x}_{g'})$$

In [`calc_mass_matrix!`](@ref), each particle deposits:
1. Its explicit rotation-advected current contribution into $\hat{\mathbf{J}}$ (`node_J_hat`), and
2. Its $3\times 3$ magnetorotational susceptibility tensor coupled across neighboring CIC stencil nodes into the **nodal mass matrix** `node_mm` (**81 components** per node in Fake-2D corresponding to a $3\times 3$ node stencil $\times$ $3\times 3$ tensor, or **243 components** per node in 3D corresponding to a $3\times 3\times 3$ node stencil $\times$ $3\times 3$ tensor).

### Matrix-Free Krylov Solver (`Krylov.jl`)

Substituting $\mathbf{J}_{\text{bar}}$ into Ampère's law yields the linear system $\mathcal{A}\mathbf{E}^{n+1/2} = \mathbf{b}$ implemented matrix-free in [`apply_maxwell_matvec!`](@ref):

$$\mathcal{A}\mathbf{E}^{n+1/2} = \mathbf{E}^{n+1/2} + \sum_{g'} \mathbb{M}_{g, g'}\mathbf{E}^{n+1/2}_{g'} + (\theta \Delta t)^2 \nabla \times (\nabla \times \mathbf{E}^{n+1/2})$$

`FLEKS.jl` wraps $\mathcal{A}$ in a zero-allocation `LinearOperator` from `LinearOperators.jl` and solves for $\mathbf{E}^\theta$ using preallocated `Krylov.GmresWorkspace` (`SOLVER_GMRES`) or `Krylov.BicgstabWorkspace` (`SOLVER_BICGSTAB`) in [`solve_implicit_E!`](@ref).

Supported preconditioners (`PrecondType`):
- `PRECOND_BLOCK_JACOBI`: Exact inversion of the $3\times 3$ nodal self-coupling block $(I_3 + \mathbb{M}_{00})^{-1}$ at every owned node via `StaticArrays.SMatrix{3,3}`.
- `PRECOND_DIAG`: Point-Jacobi diagonal scaling.
- `PRECOND_DILU` / `PRECOND_MBILU` / `PRECOND_BILU`: Block Incomplete LU factorizations.

### Energy-Conserving Spatial Smoothing (Lapenta 2023)

When `smooth_E = true` (`n_smooth_E`, `coef_smooth_E`), `FLEKS.jl` applies a symmetric directional binomial smoothing operator $\mathbb{S} = \mathbb{S}^T$ consistently to both sides of the particle-field coupling (Lapenta 2023, *Physics* 5(1), 72–89):
- Particles are pushed with the smoothed half-step electric field $\tilde{\mathbf{E}}^{n+1/2} = \mathbb{S}\mathbf{E}^{n+1/2}$.
- Ampère's law uses the adjoint-smoothed current $\tilde{\mathbf{J}} = \mathbb{S}\bar{\mathbf{J}}$, replacing $\hat{\mathbf{J}} \to \mathbb{S}\hat{\mathbf{J}}$ and $\mathbb{M}\mathbf{E}^{n+1/2} \to \mathbb{S}\mathbb{M}\mathbb{S}\mathbf{E}^{n+1/2}$ in the matrix-free operator.

Because $\langle \bar{\mathbf{J}}, \mathbb{S}\mathbf{E}^{n+1/2} \rangle = \langle \mathbb{S}\bar{\mathbf{J}}, \mathbf{E}^{n+1/2} \rangle$, short-wavelength grid-scale noise is suppressed while **exact discrete energy conservation** is preserved to Krylov solver tolerance.

### Two Solver Modes: Linear ECsim vs. Exact Energy- & Charge-Conserving PIC

`ImplicitPICSimulation` supports two clean operating modes controlled by `ImplicitSolverConfig(charge_conserving = ...)`:

1. **Mode 1 — Linear ECsim (`charge_conserving = false`, default)**:
   - One linear Krylov solve per timestep using the nodal mass matrix `node_mm`.
   - Preserves **exact discrete energy conservation** to Krylov tolerance (both unsmoothed and with Lapenta 2023 symmetric smoothing `smooth_E = true`).
   - [`divE_cleaning!`](@ref) solves the cell-centered Poisson equation $-\nabla_h\cdot(\nabla_h\phi) = 4\pi \bar{\rho}_c - \nabla_h\cdot\mathbf{E}$ (using $4\pi\mathbb{S}\bar{\rho}_c$ when `smooth_E = true`) and projects $\mathbf{E} \leftarrow \mathbf{E} - \nabla_h\phi$. It is intended primarily for one-time $t = 0$ initialization of charge-consistent fields; running it per step (`correct_divE = true`) breaks exact energy conservation.

2. **Mode 2 — Exact Energy- & Charge-Conserving Implicit PIC (`charge_conserving = true`)**:
   - Pairs segment-split nodal Esirkepov current deposition (`deposit_esirkepov_split!`) with its **exact discrete adjoint electric-field gather** (`gather_esirkepov_adjoint`) in both Fake-2D and 3D, with adaptive particle orbit sub-cycling (`subcycle_cfl`, `subcycle_wc_dt`) and 2nd-order time-centered $\mathbf{B}^{n+1/2}$.
   - Uses the linear ECsim operator $A_{\text{ECsim}}^{-1}$ as a physics-based preconditioner for Anderson-accelerated quasi-Newton (`anderson_m`, `nl_tol`, `nl_max_iter`), with automatic fallback to right-preconditioned JFNK (`use_jfnk`, `jfnk_eps`) at large $\Delta t$.
   - Simultaneously preserves **exact discrete energy conservation** ($\Delta E_{\text{tot}}/E_0 \sim 10^{-15}$) and **exact discrete Gauss's law** ($\nabla_h\cdot\mathbf{E}^{n+1} = 4\pi A_{n\to c}\rho^{n+1}$, or $4\pi\mathbb{S}A_{n\to c}\rho^{n+1}$ when `smooth_E = true`) on periodic uniform grids.


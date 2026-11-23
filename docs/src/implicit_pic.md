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

### Esirkepov Charge Conservation & $\nabla\cdot\mathbf{E}$ Cleaning

During the particle predictor-corrector iteration ([`push_particles_implicit_pc!`](@ref)), particles can deposit current via **Esirkepov's exact charge-conserving W-method** ([`deposit_esirkepov!`](@ref)). In addition, [`divE_cleaning!`](@ref) provides an elliptic Poisson/mass-matrix-modified potential correction $\mathbf{E} \leftarrow \mathbf{E} - (I + \mathbb{M}_c)\nabla\phi$ to enforce Gauss's law $\nabla\cdot\mathbf{E} = 4\pi\rho_q$ to high precision.


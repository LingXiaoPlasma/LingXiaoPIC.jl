# Semi-Implicit Full-PIC Solver

## $\theta$-Implicit Electromagnetic Formulation

Explicit full-PIC algorithms must resolve both the electron plasma frequency $\omega_{pe}\Delta t < 2$ and the speed-of-light Courant condition $c\Delta t < \Delta x$. **LingXiaoPIC.jl** implements the semi-implicit Moment-Implicit / Energy-Conserving $\theta$-scheme ([`ImplicitPICSimulation`](@ref)), which eliminates the strict $\omega_{pe}$ and light-wave CFL constraints for large-scale kinetic plasma simulations.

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

`LingXiaoPIC.jl` wraps $\mathcal{A}$ in a zero-allocation `LinearOperator` from `LinearOperators.jl` and solves for $\mathbf{E}^\theta$ using preallocated `Krylov.GmresWorkspace` (`SOLVER_GMRES`) or `Krylov.BicgstabWorkspace` (`SOLVER_BICGSTAB`) in [`solve_implicit_E!`](@ref).

Supported preconditioners (`PrecondType`):
- `PRECOND_BLOCK_JACOBI`: Exact inversion of the $3\times 3$ nodal self-coupling block $(I_3 + \mathbb{M}_{00})^{-1}$ at every owned node via `StaticArrays.SMatrix{3,3}`.
- `PRECOND_DIAG`: Point-Jacobi diagonal scaling.
- `PRECOND_DILU` / `PRECOND_MBILU` / `PRECOND_BILU`: Block Incomplete LU factorizations.

### Energy-Conserving Spatial Smoothing (Lapenta 2023)

When `smooth_E = true` (`n_smooth_E`, `coef_smooth_E`), `LingXiaoPIC.jl` applies a symmetric directional binomial smoothing operator $\mathbb{S} = \mathbb{S}^T$ consistently to both sides of the particle-field coupling (Lapenta 2023, *Physics* 5(1), 72–89):
- Particles are pushed with the smoothed half-step electric field $\tilde{\mathbf{E}}^{n+1/2} = \mathbb{S}\mathbf{E}^{n+1/2}$.
- Ampère's law uses the adjoint-smoothed current $\tilde{\mathbf{J}} = \mathbb{S}\bar{\mathbf{J}}$, replacing $\hat{\mathbf{J}} \to \mathbb{S}\hat{\mathbf{J}}$ and $\mathbb{M}\mathbf{E}^{n+1/2} \to \mathbb{S}\mathbb{M}\mathbb{S}\mathbf{E}^{n+1/2}$ in the matrix-free operator.

Because $\langle \bar{\mathbf{J}}, \mathbb{S}\mathbf{E}^{n+1/2} \rangle = \langle \mathbb{S}\bar{\mathbf{J}}, \mathbf{E}^{n+1/2} \rangle$, short-wavelength grid-scale noise is suppressed while **exact discrete energy conservation** is preserved to Krylov solver tolerance.

### Two Solver Modes: Linear ECsim vs. Exact Energy- & Charge-Conserving PIC

`ImplicitPICSimulation` supports two clean operating modes controlled by `ImplicitSolverConfig(charge_conserving = ...)`:

1. **Mode 1 — Linear ECsim (`charge_conserving = false`, default)**:
   - One linear Krylov solve per timestep using the nodal mass matrix `node_mm`.
   - Preserves **exact discrete energy conservation** to Krylov tolerance (both unsmoothed and with Lapenta 2023 symmetric smoothing `smooth_E = true`).
   - [`divE_cleaning!`](@ref) implements **GL-ECSIM particle-position-adjustment cleaning** (Chen & Tóth 2019; C++ FLEKS `PicDivE.cpp`): it solves the variable-coefficient SPD Poisson equation $-\nabla_h\cdot(4\pi\chi\nabla_h\phi) = 4\pi \bar{\rho}_c - \nabla_h\cdot\mathbf{E}$ (with $\chi = \sum_s (q_s/m_s)\rho_s \ge 0$, using $4\pi\mathbb{S}\bar{\rho}_c$ when `smooth_E = true`) and shifts charged particle positions by $\delta\mathbf{x}_p = -(q_s/m_s)\nabla_h\phi(\mathbf{x}_p)$ without modifying $\mathbf{E}$, $\mathbf{B}$, or $\mathbf{v}_p$. Because total discrete energy depends only on $(\mathbf{E}, \mathbf{B}, \mathbf{v}_p)$, enabling `correct_divE = true` preserves **exact discrete energy conservation** at $\theta = 0.5$.

2. **Mode 2 — Exact Energy- & Charge-Conserving Implicit PIC (`charge_conserving = true`)**:
   - Pairs segment-split nodal Esirkepov current deposition (`deposit_esirkepov_split!`) with its **exact discrete adjoint electric-field gather** (`gather_esirkepov_adjoint`) in both Fake-2D and 3D, with adaptive particle orbit sub-cycling (`subcycle_cfl`, `subcycle_wc_dt`) and 2nd-order time-centered $\mathbf{B}^{n+1/2}$.
   - Uses the linear ECsim operator $A_{\text{ECsim}}^{-1}$ as a physics-based preconditioner for Anderson-accelerated quasi-Newton (`anderson_m`, `nl_tol`, `nl_max_iter`), with automatic fallback to right-preconditioned JFNK (`use_jfnk`, `jfnk_eps`) at large $\Delta t$.
   - Simultaneously preserves **exact discrete energy conservation** ($\Delta E_{\text{tot}}/E_0 \sim 10^{-15}$) and **exact discrete Gauss's law** ($\nabla_h\cdot\mathbf{E}^{n+1} = 4\pi A_{n\to c}\rho^{n+1}$, or $4\pi\mathbb{S}A_{n\to c}\rho^{n+1}$ when `smooth_E = true`) on periodic uniform grids.

### Mode 1 vs. Mode 2 Comparison

Representative head-to-head benchmarks (warm-started, periodic 2D magnetized two-stream instability and thermal plasma equilibrium) highlight the accuracy–cost trade-off:

#### Physical Accuracy (Two-Stream Instability, $T = 10$, $32\times 4$, $B_x = 0.5$)

| Config | $\gamma$ | $W_{E,\text{peak}}$ | $t_{\text{peak}}$ | $\max|\Delta E|/E_0$ | $\max\|\nabla\cdot\mathbf{E}-4\pi\rho\|$ | $|\Delta P_x|$ | Avg NL iters | `ms/step` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Ref: Mode 1 (`dt=0.05`) | `0.5496` | `6.60e-3` | `8.10` | `1.65e-13` | `2.59e+0` | `5.69e-3` | `0` | `3.63` |
| Ref: Mode 2 (`dt=0.05`) | `0.6165` | `4.99e-3` | `9.25` | `1.29e-13` | `1.39e-10` | `1.26e-2` | `3.91` | `12.15` |
| Mode 1 unsm (`dt=0.2`) | `0.5979` | `4.87e-3` | `9.20` | `4.20e-13` | `4.61e+0` | `9.96e-3` | `0` | `5.58` |
| Mode 1 `sm=1` (`dt=0.2`) | `0.7120` | `1.65e-3` | `10.00` | `6.62e-13` | `1.03e+0` | `3.48e-4` | `0` | `7.75` |
| Mode 2 `tol=1e-8` (`dt=0.2`) | `0.6129` | `5.16e-3` | `9.40` | `9.36e-10` | `2.92e-7` | `1.22e-2` | `4.12` | `21.08` |
| Mode 2 `tol=1e-10` (`dt=0.2`) | `0.6129` | `5.16e-3` | `9.40` | `1.27e-11` | `5.53e-9` | `1.22e-2` | `5.12` | `24.44` |
| Mode 2 `tol=1e-12` (`dt=0.2`) | `0.6129` | `5.16e-3` | `9.40` | `1.33e-14` | `1.53e-11` | `1.22e-2` | `6.82` | `35.80` |
| Mode 2 `sm=1, tol=1e-10` | `0.6839` | `3.37e-3` | `10.00` | `5.02e-13` | `3.13e-10` | `1.61e-4` | `3.98` | `32.97` |

#### Large-$\Delta t$ Stability & Performance Scaling (Magnetized Two-Stream, $16\times 4$)

| $\Delta t$ | Mode | $\max|\Delta E|/E_0$ | $\max\|\nabla\cdot\mathbf{E}-4\pi\rho\|$ | Rel. Gauss err | Avg NL iters | `ms/step` | Cost Ratio (`M2/M1`) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.05` | Mode 1 | `4.28e-16` | `5.22e-2` | `2.75e+0` | `0` | `2.07` | — |
| `0.05` | Mode 2 | `1.57e-15` | `1.21e-10` | `3.85e-7` | `2.90` | `4.41` | `2.1×` |
| `0.20` | Mode 1 | `7.27e-15` | `4.71e-1` | `1.91e+0` | `0` | `2.29` | — |
| `0.20` | Mode 2 | `2.02e-13` | `7.21e-10` | `3.33e-8` | `4.90` | `9.83` | `4.3×` |
| `0.50` | Mode 1 | `1.15e-13` | `1.13e+0` | `1.74e+0` | `0` | `3.74` | — |
| `0.50` | Mode 2 | `9.79e-14` | `3.54e-10` | `1.15e-8` | `7.90` | `35.72` | `9.6×` |
| `1.00` | Mode 1 | `3.94e-13` | `3.40e+0` | `1.90e+0` | `0` | `5.04` | — |
| `1.00` | Mode 2 | `6.27e-15` | `1.73e-12` | `1.34e-12` | `9.00` | `69.20` | `13.7×` |

#### Practical Selection Guide

- **Mode 1 (`charge_conserving = false`)**: Best for large-scale 3D, planetary, or magnetic reconnection runs at large $\omega_{pe}\Delta t$ where throughput is paramount. Pair with `smooth_E = true` to suppress grid-scale electrostatic noise while retaining exact energy conservation (`~10⁻¹³`) at 1 linear solve per step.
- **Mode 2 (`charge_conserving = true`)**: Best for electrostatic instabilities, sheaths, charge-separation physics, and high-fidelity benchmarks requiring **both** exact energy conservation and exact Gauss's law (`~10⁻¹⁰`, 9–10 orders of magnitude tighter than Mode 1) with stronger temporal convergence. Setting `nl_tol = 1e-8`–`1e-10` is typically sufficient for physical convergence (`~2.4×–4×` Mode 1 cost at moderate $\Delta t$); enabling `smooth_E = true` on noisy, low-PPC thermal plasmas further accelerates nonlinear convergence by ~2×.

### Preconditioners, Stabilization, $\nabla\cdot\mathbf{B}$ Cleaning & CFL

- **Preconditioners (`precond_type`)**: Supports `PRECOND_NONE`, `PRECOND_DIAG`, `PRECOND_BLOCK_JACOBI`, and block-ILU sweeps (`PRECOND_DILU`, `PRECOND_MBILU`, `PRECOND_BILU`).
- **Upwind Magnetic Stabilization**: Setting `use_curl_upwind_B = true` (or `use_upwind_B = true`, controlled by `fixed_upwind_vel`) adds Rusanov curl-upwind dissipation in Faraday's law ([`update_fields_from_E_theta!`](@ref)).
- **Hyperbolic $\nabla\cdot\mathbf{B}$ Cleaning**: Setting `use_hyperbolic_divB_cleaning = true` (`hyp_decay`) invokes [`solve_hyp_divB!`](@ref) after the magnetic field advance.
- **Frozen Fields & Adaptive CFL**: Setting `solve_em = false` pushes particles in frozen $(\mathbf{E}, \mathbf{B})$ fields; [`calc_implicit_dt`](@ref) estimates the kinetic CFL step size across all species and levels.

### Multi-Level AMR & Stabilization Extensions

- **Single-Solve Composite AMR $\nabla\cdot\mathbf{E}$ Cleaning**: Uses `divE_method = :center_mm` (default when `composite_amr = true` with `!charge_conserving && !smooth_E && divE_solver !== :mlmg`; `:nodal_chi` otherwise) with exact adjoint extension and folding operators [`dive_extend!`](@ref) and [`dive_fold!`](@ref). Verify adjointness, symmetry, and positive semidefiniteness on a simulation hierarchy with [`verify_single_solve_divE_operators`](@ref).
- **Composite AMR Implicit Maxwell Solver**: Setting `composite_amr = true` couples all AMR levels in a single global Krylov solve (`gmres_restart`, default `28`) using [`composite_prolong!`](@ref), [`composite_fold!`](@ref), [`sync_emf_at_interface!`](@ref), and covered-cell magnetic relaxation [`relax_covered_B_to_fine!`](@ref).
- **Comoving-Frame & Upwind-E Stabilization**: Supports comoving-frame solves (`solve_in_comoving`, `n_smooth_u_bg`), upwind electric-field stabilization (`use_upwind_E`, `limiter_theta_E`, `use_lagged_limiter`, `c_max_E`), MUSCL-limited curl-upwind $\mathbf{B}$ (`limiter_theta_B`), and current smoothing (`smooth_J`, `n_smooth_J`, `coef_smooth_J`).


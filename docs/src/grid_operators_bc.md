# Grid, Staggered Operators & Boundary Conditions

## Staggered Grid Layout (`PICGrid`)

`LingXiaoPIC.jl` employs a staggered electromagnetic grid arrangement matching C++ FLEKS:

- **Cell centers** `(i + 0.5, j + 0.5, k + 0.5)` store:
  - Primary magnetic field $\mathbf{B}_c$ (`center_B`)
  - Electron scalar pressure $p_e$ (`center_Pe`)
  - Electrostatic cleaning potential $\phi$ (`center_phi`)
- **Cell nodes (corners)** `(i, j, k)` store:
  - Electric field $\mathbf{E}_n$ (`node_E`, `node_E_theta`)
  - Node-averaged magnetic field $\mathbf{B}_n$ (`node_B`)
  - Current density $\mathbf{J}_n$ (`node_J`, `node_J_hat`)
  - Plasma moments $\rho_s, \mathbf{u}_s, \mathbb{P}_s$ (`node_plasma`)

### Fake-2D Mode (`nz == 1`)

When `n_cells[3] == 1`, `grid.is_fake_2d` is automatically enabled. All 3 vector components $(F_x, F_y, F_z)$ and 3 velocity components $(u_x, u_y, u_z)$ are evolved, while $z$-derivatives $\partial/\partial z \equiv 0$ and the $k=1$ nodal layer is clamped identically to $k=0$ via [`apply_fake2d_k_clamp!`](@ref).

## Status Bitmasks (`Bit`)

`PICGrid` maintains integer status masks `cell_status[lev+1]` and `node_status[lev+1]` (`AMReX.JliMultiFabAllocated`) encoding geometric and AMR topological states via bitwise flags in the [`Bit`](@ref) submodule:

| Flag | Query Helper | Meaning |
| :--- | :--- | :--- |
| `iOwner_` | `Bit.is_owner(s)` | Valid interior cell/node owned by the current patch |
| `iLevBny_` | `Bit.is_lev_boundary(s)` | Ghost cell/node at a coarse-fine AMR level boundary |
| `iDomainBny_` | `Bit.is_domain_boundary(s)` | Ghost cell/node outside a non-periodic physical domain |
| `iDomainEdge_` | `Bit.is_domain_edge(s)` | Node lying directly on a non-periodic physical boundary |
| `iRefined_` | `Bit.is_refined(s)` | Coarse cell/node covered by a finer AMR level |
| `iBody_` | `Bit.is_body(s)` | Cell/node inside an internal spherical obstacle ($r \le R_{\text{body}}$) |

## Discrete Vector Calculus Operators

`LingXiaoPIC.jl` provides allocation-free 2nd-order staggered finite-difference operators in `src/grid_utility.jl`:

- **Curl**: [`curl_center_to_node!`](@ref), [`curl_node_to_center!`](@ref)
- **Gradient**: [`grad_center_to_node!`](@ref), [`grad_node_to_center!`](@ref)
- **Divergence**: [`div_node_to_center!`](@ref), [`div_center_to_node!`](@ref), [`div_center_to_center!`](@ref)
- **Laplacian**: [`lap_center_to_center!`](@ref), [`lap_node_to_node!`](@ref)
- **Averaging & Smoothing**: [`average_center_to_node!`](@ref), [`average_node_to_center!`](@ref), [`smooth_multifab!`](@ref), [`muscl_slope`](@ref)

Because cell-to-node and node-to-cell stencils are mutually adjoint on the dual cube/vertex complex, these operators satisfy the discrete vector identities to **machine precision** ($\sim 10^{-16}$):

$$\nabla_{\text{n}\to\text{c}} \cdot (\nabla_{\text{c}\to\text{n}} \times \mathbf{B}_c) = 0, \qquad \nabla_{\text{c}\to\text{n}} \cdot (\nabla_{\text{n}\to\text{c}} \times \mathbf{E}_n) = 0$$

$$\nabla_{\text{n}\to\text{c}} \times (\nabla_{\text{c}\to\text{n}} \phi_c) = \mathbf{0}, \qquad \nabla_{\text{c}\to\text{n}} \times (\nabla_{\text{n}\to\text{c}} \phi_n) = \mathbf{0}$$

## Domain & Internal Body Boundary Conditions

### Domain Field & Particle BCs
Configured via [`FieldBCConfig`](@ref) and [`ParticleBCConfig`](@ref):
- **`BC_PERIODIC` / `PBC_PERIODIC`**: Periodic halo exchange and $O(1)$ modular particle wrapping.
- **`BC_FIXED` / `BC_INFLOW`**: Clamps boundary ghost cells/nodes to prescribed upstream solar-wind or inflow vectors, with optional time-varying [`DiscontinuityBC`](@ref) and [`WaveBoundaryManager`](@ref) perturbations.
- **`BC_OUTFLOW` / `BC_VACUUM` / `PBC_ABSORB` / `PBC_OUTFLOW`**: Zero-gradient Neumann field extrapolation and absorption of exiting macro-particles.
- **`BC_ABSORB`** ([`AbsorbLayerConfig`](@ref), [`apply_absorbing_layer!`](@ref)): Smooth polynomial sponge layer damping field perturbations toward `(B_ref, E_ref)` near non-periodic walls.
- **`BC_CONDUCTING` / `PBC_REFLECT`**: Tangential $\mathbf{E}_{\parallel} = \mathbf{0}$, normal $B_{\perp} = 0$, specular particle velocity reflection, and ghost-node moment folding ([`fold_wall_ghost_nodes!`](@ref)).
- **`BC_WAVE`** ([`WaveComponent`](@ref), [`WaveWindow`](@ref), [`WaveBoundaryManager`](@ref)): Monochromatic, Gaussian wave-packet, spectral, or custom wave emitters with $\cos^2$ ramp-in and $C^2$ quintic smoothstep spatial windowing.
- **[`TurbulentInflow`](@ref)**: Broadband divergence-free Alfvénic/Elsässer wave spectrum ($\mathbf{k}_n \cdot \mathbf{B}_n = 0$ identically) with configurable spectral index, cross-helicity $\sigma_c$, and polarization.
- **[`DiscontinuityBC`](@ref)**: Planar solar-wind tangential (`DISC_TD`), rotational (`DISC_RD`, constant $|B_t|$ + Walén velocity jump), and general (`DISC_GENERAL`) discontinuities propagating across inflow boundaries.
- **`PBC_INFLOW` / `PBC_OPEN`**: Exact flux-weighted drifting-Maxwellian particle injection ([`inject_inflow_particles!`](@ref) with [`InflowBCConfig`](@ref)) and local-moment thermal replenishment at open boundaries ([`inject_open_particles!`](@ref)).

### Internal Spherical Body (`use_body = true`)
When `GridConfig(use_body=true, body_center=..., body_radius=..., body_field_bc=...)` is enabled:
- **`BODY_CONDUCTING`**: Zeros $\mathbf{E}$ inside $r \le R_{\text{body}}$.
- **`BODY_LINETIED`**: Strongly damps $\mathbf{E}$ inside the body to model a finite-conductance ionosphere.
- **`BODY_INSULATING`**: Fixes interior $\mathbf{B} = \mathbf{B}_{\text{body}}$ and zeros interior $\mathbf{E}$.
- Particles entering $r \le R_{\text{body}}$ are either absorbed (`absorb_at_body = true`) or specularly reflected (`absorb_at_body = false`) off the spherical surface normal $\hat{\mathbf{n}} = (\mathbf{x} - \mathbf{x}_0)/|\mathbf{x} - \mathbf{x}_0|$.


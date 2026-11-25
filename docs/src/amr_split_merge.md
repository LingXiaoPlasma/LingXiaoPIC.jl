# Multi-Level AMR & Particle Resampling

## Multi-Level Adaptive Mesh Refinement

`PICGrid` supports static and dynamic multi-level block-structured meshes (`max_level >= 1`). Refined patches are specified via geometric shapes (`BoxShape`, `SphereShape`, `ShellShape`, `ParaboloidShape`) passed to `PICGrid(cfg; refine_shapes=...)`.

### Multi-Level Field Synchronization (`sync_amr_fields!`)

[`sync_amr_fields!`](@ref) keeps electromagnetic fields consistent across coarse and fine levels:
1. **Fine-to-Coarse Restriction**:
   - `AMReX.average_down!` restricts fine cell-centered $\mathbf{B}_c$ onto underlying coarse cells.
   - `AMReX.average_down_nodal!` restricts fine nodal $\mathbf{B}_n$ and $\mathbf{E}_n$ onto underlying coarse nodes.
2. **Coarse-to-Fine Prolongation**:
   - `AMReX.fill_patch_two_levels!` interpolates coarse fields into fine-level coarse-fine boundary ghost cells (`Bit.is_lev_boundary`) using `CellConservativeLinear` (for cell fields) and `NodeBilinear` (for nodal fields).

## Dynamic Particle Splitting & Merging

In multi-scale or multi-level PIC simulations, macro-particle counts per cell can become either depleted (causing statistical noise) or overly dense (increasing memory and compute cost). `LingXiaoPIC.jl` provides cell-wise particle resampling in `src/split_merge.jl` configured by [`SplitMergeConfig`](@ref):

### 1. Octree Particle Splitting (`split_particles!`)

[`split_particles!`](@ref) bins active particles by cell using a flat $O(N_p)$ cell-linked-list and splits overweight particles ($|q_p| > \text{split\_limit} \times q_{\text{target}}$) into two child particles:
- Total charge/mass $q_1 + q_2 = q_p$ is conserved exactly ($q_1 = q_2 = \frac{1}{2}q_p$).
- Momentum and kinetic energy are conserved identically ($\mathbf{u}_1 = \mathbf{u}_2 = \mathbf{u}_p$).
- Child positions are symmetrically displaced within the parent cell.

### 2. Exact Conservation Cluster Merging (`merge_particles!`)

[`merge_particles!`](@ref) reduces particle counts in over-populated cells by merging clusters of $M \ge 3$ close particles in phase space into **2 daughter particles** via [`merge_cluster_exact!`](@ref):
- **Total Charge/Mass**: $q_A + q_B = \sum_{k=1}^M q_k = Q$ ($q_A = q_B = Q/2$).
- **Center of Charge**: $\mathbf{x}_A, \mathbf{x}_B$ preserve the cluster mean position $\bar{\mathbf{x}}$ and spatial variance.
- **Exact 3-Momentum & Kinetic Energy Conservation**: Daughter velocities are constructed as:
  $$\mathbf{u}_A = \bar{\mathbf{u}} + \sigma_u \hat{\mathbf{n}}, \qquad \mathbf{u}_B = \bar{\mathbf{u}} - \sigma_u \hat{\mathbf{n}}$$
  where $\bar{\mathbf{u}} = \frac{1}{Q}\sum_{k=1}^M q_k \mathbf{u}_k$ is the center-of-momentum velocity and $\sigma_u^2 = \frac{1}{Q}\sum_{k=1}^M q_k \|\mathbf{u}_k - \bar{\mathbf{u}}\|^2$ is the velocity dispersion, guaranteeing **exact conservation of all 3 momentum components and total kinetic energy** to machine precision ($\sim 10^{-15}$).


# # Multi-Level AMR, Particle Resampling & Test Particle Tracing
#
# This tutorial showcases three advanced capabilities in **LingXiaoPIC.jl**:
#
# 1. **Multi-Level Block-Structured AMR (`max_level = 1`)**: Refining a geometric region via
#    `BoxShape`, evolving fields across coarse-fine interfaces with [`sync_amr_fields!`](@ref),
#    and evaluating high-order `FastInterpolations.jl` cubic spline interpolants
#    ([`build_vector_field_interpolant`](@ref), [`interpolate_along_line!`](@ref)).
# 2. **Exact-Conservation Particle Splitting & Merging**: Octree splitting ([`split_particles!`](@ref))
#    and exact 6-to-5 cluster merging ([`merge_particles!`](@ref)) that preserve total mass,
#    all three momentum components, and kinetic energy to machine precision ($\sim 10^{-14}$).
# 3. **Guiding-Center Test Particle Tracing**: Tracing ions in crossed $\mathbf{E}\times\mathbf{B}$
#    and inhomogeneous $\nabla B$ magnetic fields with [`TestParticleTracker`](@ref),
#    [`calc_magnetic_moment`](@ref), and [`calc_guiding_center_drifts`](@ref).
#
# Run standalone via:
# ```bash
# julia --project=docs examples/amr_test_particles.jl
# ```

using AMReX
using FastInterpolations
using LingXiaoPIC
using CairoMakie
using Printf
using Random

!AMReX.amrex_initialized() && AMReX.amrex_init(false)

# ## 1. Two-Level AMR Hierarchy & High-Order Field Interpolation
#
# We construct a 2-level AMR grid on $[0, 1] \times [0, 1]$ with a central refined patch
# $[0.25, 0.75] \times [0.25, 0.75]$ (`ref_ratio = 2`):

refine_patch = BoxShape((0.25, 0.25, 0.0), (0.75, 0.75, 1.0))
grid_amr = PICGrid(
    GridConfig(
        n_cells = (16, 16, 1),
        prob_lo = (0.0, 0.0, 0.0),
        prob_hi = (1.0, 1.0, 1.0),
        is_periodic = (true, true, true),
        max_level = 1,
        ref_ratio = 2,
        max_grid_size = 8,
    );
    refine_shapes = AbstractGeoShape[refine_patch]
)

sp_amr = SpeciesConfig(
    name = "protons", charge = 1.0, mass = 1.0,
    ppc = (2, 2, 1), density = 1.0, u_th = (0.02, 0.02, 0.02), quiet_start = true
)
sim_amr = HybridSimulation(
    grid_amr, [sp_amr];
    solver_cfg = HybridSolverConfig(
        use_rk4 = true,
        n_subcycle = 2,
        use_hall = true,
        use_upwind = true,
        upwind_limiter_theta = 1.5,
    ),
)
init_particles_maxwellian!(sim_amr.species[1], grid_amr; rng = MersenneTwister(1200))
init_hybrid_fields!(
    sim_amr;
    B_fn = (x, y, z) -> (0.1 * sin(2π * x) * cos(2π * y), -0.1 * cos(2π * x) * sin(2π * y), 1.0 + 0.25 * sin(2π * x) * sin(2π * y))
)

for _ in 1:5
    step_hybrid!(sim_amr, 0.005)
    sync_amr_fields!(grid_amr, sim_amr.center_B, sim_amr.node_B, sim_amr.node_E, sim_amr.field_bc)
end

# Extract the coarse-level refinement mask (`Bit.is_refined`) and evaluate a cubic spline
# vector field interpolant along the diagonal $x = y \in [0, 1]$:

(xr_c, yr_c), bz_coarse = extract_level_grid_data(grid_amr, sim_amr.center_B[1]; lev = 0, comp = 3)
(xr_f, yr_f), bz_fine = extract_level_grid_data(grid_amr, sim_amr.center_B[2]; lev = 1, comp = 3)

vfi = build_vector_field_interpolant(grid_amr, sim_amr.node_B[1]; lev = 0, method = :cubic)
s_pts = range(0.0, 1.0; length = 100)
line_B = zeros(Float64, 3, length(s_pts))
interpolate_along_line!(line_B, vfi, (0.0, 0.0, 0.0), (1.0, 1.0, 0.0))
bz_diag = line_B[3, :];

# ## 2. Exact Mass, Momentum & Energy Conservation in Particle Split/Merge
#
# Next, we test octree particle splitting (`split_particles!`) followed by exact 6-to-5
# phase-space cluster merging (`merge_particles!`):

function measure_invariants(sp::PicParticles, grid::PICGrid)
    Q, Px, Py, Pz, K = 0.0, 0.0, 0.0, 0.0, 0.0
    for lev in 0:(n_levels(grid) - 1)
        AMReX.each_particle_tile(sp.pc, lev) do pti
            np = Int(AMReX.num_particles(pti))
            idv = AMReX.idcpu_vec(pti)
            qpv = AMReX.real_vec(pti, iqp_)
            upv = AMReX.real_vec(pti, iup_)
            vpv = AMReX.real_vec(pti, ivp_)
            wpv = AMReX.real_vec(pti, iwp_)
            for p in 1:np
                if AMReX.is_valid_idcpu(idv[p])
                    m = abs(qpv[p]) * sp.mass / max(abs(sp.charge), 1.0e-30)
                    u, v, w = upv[p], vpv[p], wpv[p]
                    Q += m
                    Px += m * u
                    Py += m * v
                    Pz += m * w
                    K += 0.5 * m * (u^2 + v^2 + w^2)
                end
            end
        end
    end
    return (N = Int(AMReX.total_number_of_particles(sp.pc)), mass = Q, p = hypot(Px, Py, Pz), ke = K)
end

grid_sm = PICGrid(GridConfig(n_cells = (4, 4, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (1.0, 1.0, 1.0)))
sp_sm = PicParticles(
    grid_sm,
    SpeciesConfig(
        name = "ions", charge = 1.0, mass = 2.0, ppc = (4, 4, 1), density = 1.5,
        u_bulk = (0.2, -0.1, 0.05), u_th = (0.15, 0.12, 0.1), quiet_start = false
    ),
    1
)
init_particles_maxwellian!(sp_sm, grid_sm; rng = MersenneTwister(1101), random_pos = true)
inv_init = measure_invariants(sp_sm, grid_sm)

split_particles!(
    sp_sm, grid_sm, SplitMergeConfig(enable_split = true, enable_merge = false, split_limit = 0.5);
    rng = MersenneTwister(1102)
)
inv_split = measure_invariants(sp_sm, grid_sm)

merge_particles!(
    sp_sm, grid_sm, SplitMergeConfig(enable_split = false, enable_merge = true, merge_limit = 1.0, n_part_combine = 6, n_part_new = 5);
    rng = MersenneTwister(1103)
)
inv_merge = measure_invariants(sp_sm, grid_sm)

@printf(
    "Resampling counts: N_init = %d -> N_split = %d -> N_merge = %d\n",
    inv_init.N, inv_split.N, inv_merge.N
)
@printf(
    "Relative errors after split+merge: ΔM/M = %.2e, Δ|P|/|P| = %.2e, ΔKE/KE = %.2e\n",
    abs(inv_merge.mass - inv_init.mass) / inv_init.mass,
    abs(inv_merge.p - inv_init.p) / inv_init.p,
    abs(inv_merge.ke - inv_init.ke) / inv_init.ke
)

# ## 3. Test Particle Tracing & Guiding-Center Drift Decomposition
#
# Finally, we trace a test proton in a combined crossed electric field $\mathbf{E} = (0, E_y, 0)$
# and weakly inhomogeneous magnetic field $B_z(x) = B_0 (1 + \alpha x)$, comparing its
# cycloid drift trajectory against the analytical guiding-center $\mathbf{E}\times\mathbf{B}$
# and $\nabla B$ drifts:

grid_tp = PICGrid(GridConfig(n_cells = (8, 8, 8), prob_lo = (-10.0, -10.0, -10.0), prob_hi = (10.0, 10.0, 10.0)))
Ey_tp = 0.15
B0_tp = 2.0
alpha_grad = 0.04

tracker = TestParticleTracker(grid_tp; charge = 1.0, mass = 1.0, relativistic = false, record_history = true)
pids = add_test_particles!(tracker, [(0.0, 0.0, 0.0)], [(0.0, 0.35, 0.05)])

dt_tp = 0.04
for _ in 1:350
    step_test_particles!(
        tracker, dt_tp;
        E_fn = (x, y, z, t) -> (0.0, Ey_tp, 0.0),
        B_fn = (x, y, z, t) -> (0.0, 0.0, B0_tp * (1.0 + alpha_grad * x))
    )
end

traj = tracker.trajectories[pids[1]]
tx = [st.x for st in traj]
ty = [st.y for st in traj]
t_vec = [st.t for st in traj]
mu_lab_vec = [st.mu for st in traj]

# Note that `st.mu` evaluates $m u_\perp^2 / (2B)$ in the **laboratory frame**, which oscillates
# at the gyrofrequency $\Omega_c$ because the background electric field $E_y$ does reversible
# work $q E_y \Delta y(t)$ across each Larmor orbit (equivalently, the cross term between the
# guiding-center drift $\mathbf{v}_{E\times B}$ and the gyration velocity $\tilde{\mathbf{v}}_\perp$).
# In the **$\mathbf{E}\times\mathbf{B}$ drift frame** ($\mathbf{w}_\perp = \mathbf{u}_\perp - \mathbf{v}_{E\times B}(x)$),
# the true first adiabatic invariant $\mu_{\text{gc}} = m |\mathbf{w}_\perp|^2 / (2 B(x))$ is
# conserved up to the small finite-Larmor-radius parameter $\epsilon = r_L |\nabla B| / B \approx 0.7\%$:

mu_gc_vec = [
    begin
        bz_loc = B0_tp * (1.0 + alpha_grad * st.x)
        vexb_x = Ey_tp / bz_loc
        calc_magnetic_moment(1.0, st.ux - vexb_x, st.uy, st.uz, 0.0, 0.0, bz_loc)
    end
        for st in traj
]

v_exb, v_gb = calc_guiding_center_drifts(
    1.0, 1.0, 0.0, 0.35, 0.05,
    (0.0, Ey_tp, 0.0), (0.0, 0.0, B0_tp), (B0_tp * alpha_grad, 0.0, 0.0)
)
@printf(
    "Guiding-center drift velocities: v_ExB = (%.4f, %.4f), v_∇B = (%.4f, %.4f)\n",
    v_exb[1], v_exb[2], v_gb[1], v_gb[2]
)
@printf(
    "Drift-frame adiabatic invariant variation: max|Δμ_gc / μ_gc(0)| = %.2f%%\n",
    100 * maximum(abs.(mu_gc_vec .- mu_gc_vec[1])) / mu_gc_vec[1]
)

# ## 4. Visualization

fig = Figure(size = (1080, 740), fontsize = 17)

ax1 = Axis(
    fig[1, 1],
    title = L"(a) 2-Level AMR $B_z(x, y)$ & Refined Patch",
    titlesize = 18,
    xlabel = L"x",
    ylabel = L"y",
    aspect = DataAspect()
)
hm1 = heatmap!(ax1, collect(xr_c), collect(yr_c), bz_coarse; colormap = :viridis)
lines!(
    ax1, [0.25, 0.75, 0.75, 0.25, 0.25], [0.25, 0.25, 0.75, 0.75, 0.25];
    color = :white, linewidth = 2.8, linestyle = :dash, label = L"Level-$1$ AMR Box"
)
lines!(
    ax1, collect(s_pts), collect(s_pts);
    color = :crimson, linewidth = 2.5, label = L"Spline Cut ($x = y$)"
)
axislegend(ax1; position = :lt, framevisible = true, backgroundcolor = (:white, 0.7), framecolor = (:black, 0.35), labelsize = 13)
Colorbar(fig[1, 2], hm1; label = L"B_z", height = @lift(Fixed(widths($(ax1.scene.viewport))[2])))

ax2 = Axis(
    fig[1, 3],
    title = L"(b) Cubic Spline Evaluation Along $x = y$",
    titlesize = 18,
    xlabel = L"Coordinate $s = x = y$",
    ylabel = L"Interpolated $B_z(s, s)$"
)
lines!(
    ax2, collect(s_pts), [1.0 + 0.25 * sin(2π * s)^2 for s in s_pts];
    label = L"Initial Analytic $B_z(s, s)$", color = :gray40, linestyle = :dash, linewidth = 2.5
)
lines!(
    ax2, collect(s_pts), bz_diag;
    label = L"Evolved Cubic Spline $B_z$", color = :crimson, linewidth = 3.0
)
vlines!(ax2, [0.25, 0.75]; color = :black, linestyle = :dot, linewidth = 1.8, label = L"AMR Coarse-Fine ($s = 0.25, 0.75$)")
axislegend(ax2; position = :cb, framevisible = true, backgroundcolor = (:white, 0.7), framecolor = (:black, 0.35), labelsize = 13)

ax3 = Axis(
    fig[2, 1:2],
    title = L"(c) Test Particle Trajectory: $\mathbf{E}\times\mathbf{B} + \nabla B$ Cycloid Drift",
    titlesize = 18,
    xlabel = L"$x$ ($\mathbf{E}\times\mathbf{B}$ drift direction)",
    ylabel = L"$y$ ($\nabla B$ drift direction)"
)
lines!(ax3, tx, ty; color = :royalblue, linewidth = 2.6, label = L"Boris Trajectory $(x(t), y(t))$")
lines!(
    ax3, v_exb[1] .* t_vec, v_gb[2] .* t_vec;
    color = :darkorange, linestyle = :dash, linewidth = 2.5, label = L"Guiding-Center Drift ($\mathbf{v}_{\mathrm{gc}} t$)"
)
axislegend(ax3; position = :lt, framevisible = true, backgroundcolor = (:white, 0.7), framecolor = (:black, 0.35), labelsize = 14)

ax4 = Axis(
    fig[2, 3],
    title = L"(d) First Adiabatic Invariant $\mu(t) / \mu(0)$",
    titlesize = 18,
    xlabel = L"Time $t\;[\Omega_c^{-1}]$",
    ylabel = L"Normalized $\mu(t) / \mu(0)$"
)
lines!(
    ax4, t_vec[2:end], mu_lab_vec[2:end] ./ mu_lab_vec[2];
    color = (:teal, 0.65), linestyle = :dash, linewidth = 2.2, label = L"Lab-Frame $\mu_{\mathrm{lab}}(t)$"
)
lines!(
    ax4, t_vec, mu_gc_vec ./ mu_gc_vec[1];
    color = :crimson, linewidth = 3.0, label = L"$\mathbf{E}\times\mathbf{B}$ Drift-Frame $\mu_{\mathrm{gc}}(t)$"
)
ylims!(ax4, 0.5, 1.55)
axislegend(ax4; position = :rt, framevisible = true, backgroundcolor = (:white, 0.7), framecolor = (:black, 0.35), labelsize = 13)

colsize!(fig.layout, 1, Relative(0.42))
colsize!(fig.layout, 3, Relative(0.46))

if abspath(PROGRAM_FILE) == @__FILE__
    GC.gc()
    AMReX.amrex_finalize()
end

fig

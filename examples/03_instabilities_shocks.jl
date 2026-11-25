# # Kinetic Instabilities & Magnetized Shocks
#
# This tutorial demonstrates nonlinear kinetic plasma instabilities and compressional
# structures across **LingXiaoPIC.jl**'s Semi-Implicit Full-PIC and Hybrid-PIC solvers:
#
# 1. **Counter-Streaming Electron Two-Stream Instability (`ImplicitPICSimulation`)**:
#    Uses the $\theta$-implicit electromagnetic solver with `SOLVER_GMRES`, `PRECOND_BLOCK_JACOBI`,
#    and elliptic $\nabla\cdot\mathbf{E}$ cleaning ([`divE_cleaning!`](@ref)) to capture
#    electrostatic wave growth and phase-space $(x, u_x)$ vortex trapping.
# 2. **Magnetized Compressional Shocktube (`HybridSimulation`)**:
#    Evolves a high-density, compressed magnetic structure in Hybrid-PIC using 2nd-order
#    MUSCL-Rusanov upwind dissipation (`use_upwind = true`, `upwind_limiter_theta = 1.5`)
#    and hyper-resistive current-sheet smoothing.
#
# Run standalone via:
# ```bash
# julia --project=docs examples/03_instabilities_shocks.jl
# ```

using AMReX
using LingXiaoPIC
using CairoMakie
using Printf
using Random

!AMReX.amrex_initialized() && AMReX.amrex_init(false)

# ## 1. Semi-Implicit Full-PIC Two-Stream Instability
#
# We initialize two counter-streaming electron beams with bulk drift $u_{x} = \pm v_b = \pm 0.20$
# against a stationary neutralizing ion background on a periodic domain $x \in [0, 2\pi]$.
# A small sinusoidal seed electric field $E_x(x) = \epsilon \sin(x)$ triggers the electrostatic
# two-stream mode:

Lx_ts = 2π
grid_ts = PICGrid(
    GridConfig(
        n_cells = (32, 4, 1),
        prob_lo = (0.0, 0.0, 0.0),
        prob_hi = (Lx_ts, 0.5, 1.0),
        is_periodic = (true, true, true),
    )
)

v_beam = 0.2
sp_b1 = SpeciesConfig(
    name = "beam_plus", charge = -1.0, mass = 1.0,
    ppc = (8, 2, 1), density = 0.5,
    u_bulk = (v_beam, 0.0, 0.0), u_th = (0.025, 0.01, 0.01), quiet_start = true
)
sp_b2 = SpeciesConfig(
    name = "beam_minus", charge = -1.0, mass = 1.0,
    ppc = (8, 2, 1), density = 0.5,
    u_bulk = (-v_beam, 0.0, 0.0), u_th = (0.025, 0.01, 0.01), quiet_start = true
)
sp_ion = SpeciesConfig(
    name = "ions", charge = 1.0, mass = 100.0,
    ppc = (2, 2, 1), density = 100.0,
    u_bulk = (0.0, 0.0, 0.0), u_th = (0.001, 0.001, 0.001), quiet_start = true
)

icfg = ImplicitSolverConfig(
    theta = 0.5,
    krylov_type = SOLVER_GMRES,
    precond_type = PRECOND_BLOCK_JACOBI,
    tol = 1.0e-8,
    max_iter = 50,
    correct_divE = false,
)

sim_ts = ImplicitPICSimulation(grid_ts, [sp_b1, sp_b2, sp_ion]; solver_cfg = icfg)
init_particles_maxwellian!(sim_ts.species[1], grid_ts; rng = MersenneTwister(301))
init_particles_maxwellian!(sim_ts.species[2], grid_ts; rng = MersenneTwister(302))
init_particles_maxwellian!(sim_ts.species[3], grid_ts; rng = MersenneTwister(303))
init_implicit_fields!(
    sim_ts;
    B_fn = (x, y, z) -> (0.5, 0.0, 0.0),
    E_fn = (x, y, z) -> (0.02 * sin(x), 0.0, 0.0)
)

# Helper to extract particle phase-space coordinates $(x_p, u_{x,p})$ from `PicParticles`:

function extract_phase_space(sp::PicParticles, grid::PICGrid)
    xs = Float64[]
    uxs = Float64[]
    for lev in 0:(n_levels(grid) - 1)
        AMReX.each_particle_tile(sp.pc, lev) do pti
            np = Int(AMReX.num_particles(pti))
            idv = AMReX.idcpu_vec(pti)
            pxv, _, _ = AMReX.pos_vecs(pti)
            upv = AMReX.real_vec(pti, iup_)
            for p in 1:np
                if AMReX.is_valid_idcpu(idv[p])
                    push!(xs, pxv[p])
                    push!(uxs, upv[p])
                end
            end
        end
    end
    return xs, uxs
end

dt_ts = 0.25
nsteps_ts = 36
t_ts = Float64[0.0]
ee_ts = Float64[calc_E_energy(grid_ts, sim_ts.node_E)]
ep_ts = Float64[sim_ts.total_plasma_energy]

for step in 1:nsteps_ts
    step_implicit_pic!(sim_ts, dt_ts)
    push!(t_ts, step * dt_ts)
    push!(ee_ts, calc_E_energy(grid_ts, sim_ts.node_E))
    push!(ep_ts, sim_ts.total_plasma_energy)
end

x_b1, ux_b1 = extract_phase_space(sim_ts.species[1], grid_ts)
x_b2, ux_b2 = extract_phase_space(sim_ts.species[2], grid_ts)
@printf("Two-stream instability: E_E grew from %.3e to peak %.3e\n", ee_ts[1], maximum(ee_ts))

# ## 2. Magnetized Compressional Shocktube in Hybrid-PIC
#
# Next, we simulate a 1D/Fake-2D magnetized compressional shocktube in `HybridSimulation`
# with an oblique magnetic field $\mathbf{B}(x) = (B_{x0}, B_y(x), 0)$ and matching plasma
# density compression $\rho(x)$, evolved with MUSCL-Rusanov upwind fluxes:

Lx_sh = 4.0
grid_sh = PICGrid(
    GridConfig(
        n_cells = (48, 4, 1),
        prob_lo = (0.0, 0.0, 0.0),
        prob_hi = (Lx_sh, 0.5, 1.0),
        is_periodic = (true, true, true),
    )
)

sp_sh = SpeciesConfig(
    name = "protons", charge = 1.0, mass = 1.0,
    ppc = (4, 2, 1), density = 1.0,
    u_bulk = (0.0, 0.0, 0.0), u_th = (0.005, 0.005, 0.005), quiet_start = true
)

h_cfg = HybridSolverConfig(
    use_rk4 = true,
    n_subcycle = 2,
    use_hall = true,
    use_upwind = true,
    upwind_limiter_theta = 1.5,
    electron_temperature = 0.05,
    eta_hyper = 1.0e-4,
)

sim_sh = HybridSimulation(grid_sh, [sp_sh]; solver_cfg = h_cfg)
compression_profile(x) = 1.0 + 0.6 * 0.5 * (tanh((x - 1.2) / 0.18) - tanh((x - 2.8) / 0.18))

init_particles_maxwellian!(
    sim_sh.species[1], grid_sh;
    density_fn = (x, y, z) -> compression_profile(x),
    rng = MersenneTwister(802)
)
init_hybrid_fields!(
    sim_sh;
    B_fn = (x, y, z) -> (0.75, 0.5 * compression_profile(x), 0.0)
)
sum_all_species_moments!(sim_sh)

(xr_sh_c, _), by_sh_0 = extract_level_grid_data(grid_sh, sim_sh.center_B[1]; comp = 2)
(xr_sh_n, _), rho_sh_0 = extract_level_grid_data(grid_sh, sim_sh.node_plasma[1][1]; comp = iRho_)
by_init_sh = by_sh_0[:, 1]
rho_init_sh = rho_sh_0[:, 1]

dt_sh = 0.015
for _ in 1:25
    step_hybrid!(sim_sh, dt_sh)
end
sum_all_species_moments!(sim_sh)

(_, _), by_sh_f = extract_level_grid_data(grid_sh, sim_sh.center_B[1]; comp = 2)
(_, _), rho_sh_f = extract_level_grid_data(grid_sh, sim_sh.node_plasma[1][1]; comp = iRho_)
by_final_sh = by_sh_f[:, 1]
rho_final_sh = rho_sh_f[:, 1]

@printf(
    "Magnetized shocktube evolved to t = %.3f: max(B_y) = %.3f, max(ρ) = %.3f\n",
    sim_sh.time, maximum(by_final_sh), maximum(rho_final_sh)
)

# ## 3. Visualization

fig = Figure(size = (1050, 740), fontsize = 17)

t_ts_str = @sprintf("%.1f", sim_ts.time)
t_sh_str = @sprintf("%.2f", sim_sh.time)

ax1 = Axis(
    fig[1, 1],
    title = L"(a) Two-Stream Phase Space $(x, u_x)$ at $t = %$(t_ts_str)$",
    titlesize = 18,
    xlabel = L"x\;[c / \omega_{pe}]",
    ylabel = L"Velocity $u_x / c$"
)
scatter!(ax1, x_b1, ux_b1; label = L"Beam $+v_b$", color = (:royalblue, 0.65), markersize = 6)
scatter!(ax1, x_b2, ux_b2; label = L"Beam $-v_b$", color = (:crimson, 0.65), markersize = 6)
axislegend(ax1; position = :rb, framevisible = true, backgroundcolor = (:white, 0.7), framecolor = (:black, 0.35), labelsize = 14)

ax2 = Axis(
    fig[1, 2],
    title = L"(b) Two-Stream Electrostatic Energy Growth $E_E(t)$",
    titlesize = 18,
    xlabel = L"Time $t\;[\omega_{pe}^{-1}]$",
    ylabel = L"Electric Field Energy $E_E$"
)
scatterlines!(ax2, t_ts, ee_ts; color = :darkorange, linewidth = 3.0, markersize = 7, label = L"E_E(t)")
axislegend(ax2; position = :lt, framevisible = true, backgroundcolor = (:white, 0.7), framecolor = (:black, 0.35), labelsize = 14)

ax3 = Axis(
    fig[2, 1:2],
    title = L"(c) Hybrid-PIC Magnetized Shocktube ($B_y$, $\rho$)",
    titlesize = 18,
    xlabel = L"x / d_i",
    ylabel = L"Field $B_y$ & Density $\rho$"
)
lines!(ax3, collect(xr_sh_n), rho_init_sh; label = L"Density $\rho$ ($t = 0$)", color = :teal, linestyle = :dash, linewidth = 2.5)
lines!(ax3, collect(xr_sh_n), rho_final_sh; label = L"Density $\rho$ ($t = %$(t_sh_str)$)", color = :teal, linewidth = 3.0)
lines!(ax3, collect(xr_sh_c), by_init_sh; label = L"Transverse $B_y$ ($t = 0$)", color = :purple, linestyle = :dash, linewidth = 2.5)
lines!(ax3, collect(xr_sh_c), by_final_sh; label = L"Transverse $B_y$ ($t = %$(t_sh_str)$)", color = :purple, linewidth = 3.0)
axislegend(ax3; position = :rt, framevisible = true, backgroundcolor = (:white, 0.7), framecolor = (:black, 0.35), labelsize = 14, nbanks = 2)

if abspath(PROGRAM_FILE) == @__FILE__
    GC.gc()
    AMReX.amrex_finalize()
end

fig

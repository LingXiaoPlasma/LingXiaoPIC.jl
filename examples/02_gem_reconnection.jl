# # Magnetic Reconnection & Preset Initial Conditions (`GemIC`)
#
# This demo showcases **FLEKS.jl**'s preset initial condition framework (`src/initial_conditions.jl`)
# and simulates a 2D **Geospace Environmental Modeling (GEM) / Double Harris current sheet** in
# the Hybrid-PIC solver (`HybridSimulation`).
#
# Key features demonstrated:
# - Constructing [`GemIC`](@ref) using both physical units ([`PhysicalUnits`](@ref) with `Unitful`)
#   and dimensionless code units ([`NormalizedUnits`](@ref)).
# - Verifying total magnetohydrostatic pressure balance $P_{\text{tot}}(y) = n(y) T + B_x(y)^2 / (8\pi)$
#   and consistent diamagnetic species drift currents $\mathbf{J} = \nabla\times\mathbf{B} / (4\pi)$.
# - Loading particles and localized X-point perturbations with [`apply_initial_condition!`](@ref)
#   and evolving the double current sheet from its initial state ($t = 0.63\,\Omega_{ci}^{-1} \approx 0.10\,T_{ci}$)
#   into the nonlinear reconnection regime ($t = 12.0\,\Omega_{ci}^{-1} \approx 1.91\,T_{ci}$),
#   forming magnetic islands (plasmoids) and the signature **quadrupolar Hall magnetic field** $B_z(x, y)$.
#
# Run standalone via:
# ```bash
# julia --project=docs examples/02_gem_reconnection.jl
# ```

using AMReX
using FLEKS
using Unitful
using CairoMakie
using UniformStreamlines
using Printf
using Random

!AMReX.amrex_initialized() && AMReX.amrex_init(false)

# ## 1. Physical vs Normalized Unit Construction
#
# In `FLEKS.jl`, any preset initial condition can be specified directly in SI/space-plasma
# units (`nT`, `km`, `cm^-3`, `keV`) and converted once into normalized Gaussian code units:

us_phys = PhysicalUnits(; L=100u"km", c=3000u"km/s")
ic_phys = GemIC(us_phys; b0=20u"nT", lambda=500u"km", n_b=0.2u"cm^-3", T_total=1u"keV", apert=0.1)
@printf("Physical GemIC converted to code units: b0 = %.4f, lambda = %.2f L₀\n",
        ic_phys.b0, ic_phys.lambda)

# ## 2. Double Harris Sheet Equilibrium & Pressure Balance
#
# In `FLEKS.jl` Gaussian code units ($\nabla\times\mathbf{B} = 4\pi\mathbf{J}$, $P_{\text{mag}} = B^2 / 8\pi$),
# a reference field $B_0 = 1.0$ and density $n_0 = 1.0$ give an ion gyrofrequency $\Omega_{ci} = 1.0$,
# an ion gyroperiod $T_{ci} = 2\pi / \Omega_{ci} \approx 6.283$, and an ion inertial length
# $d_i = 1 / \sqrt{4\pi} \approx 0.2821$ code units.
#
# For a self-consistent periodic domain in both $x$ and $y$, we configure a `:double`
# Harris current sheet on $[-L_x/2, L_x/2] \times [-L_y/2, L_y/2] = [-8\,d_i, 8\,d_i]^2$
# with current sheets at $y = \pm 4\,d_i$, sheet half-thickness $\lambda = 0.5\,d_i$,
# lobe background density $n_b = 0.2$, and temperature ratio $T_i / T_e = 5$ (matching Birn et al. 2001):

nu = NormalizedUnits()
di = 1.0 / sqrt(4π)
B0 = 1.0
T_tot = B0^2 / (8π)     # 0.03979 code units so sheet peak increment Δn = 1.0 (n_peak = 1.2)
nb = 0.20
Te_ratio = 0.2          # T_e / T_i = 0.2 (T_i / T_e = 5)
Ti = T_tot / (1.0 + Te_ratio)
Te = T_tot - Ti

Lx = 16.0 * di
Ly = 16.0 * di
grid = FLEKSGrid(GridConfig(
    n_cells     = (64, 64, 1),
    prob_lo     = (-0.5 * Lx, -0.5 * Ly, 0.0),
    prob_hi     = ( 0.5 * Lx,  0.5 * Ly, 1.0),
    is_periodic = (true, true, true),
))

ion_cfg = SpeciesConfig(
    name        = "protons",
    charge      = 1.0,
    mass        = 1.0,
    ppc         = (6, 6, 1),
    density     = 1.0,
    u_th        = ntuple(_ -> sqrt(Ti), 3),
    quiet_start = true,
)

solver_cfg = HybridSolverConfig(
    use_rk4                 = true,
    n_subcycle              = 10,
    use_predictor_corrector = true,
    use_hall                = true,
    electron_temperature    = Te,
    electron_gamma          = 1.0,
    eta_resistivity         = 2e-4,
    eta_hyper               = 1e-4,
    rho_min_ohm             = 0.05,
    smooth_moments          = true,
    n_smooth_moments        = 2,
    smooth_E                = true,
    n_smooth_E              = 1,
    use_upwind              = true,
    upwind_limiter_theta    = 1.5,
)

sim = HybridSimulation(grid, [ion_cfg]; solver_cfg=solver_cfg)

gem_ic = GemIC(nu;
    b0                   = B0,
    lambda               = 0.5 * di,
    n_b                  = nb,
    T_total              = T_tot,
    te_over_ti           = Te_ratio,
    apert                = 0.12,
    gauss_x              = 1.5 * di,
    gauss_y              = 1.0 * di,
    variant              = :double,
    uniform_ion_pressure = true,
)

ric = apply_initial_condition!(sim, gem_ic; rng=MersenneTwister(2026));

# Let us evaluate the analytical 1D equilibrium cross-section across $y / d_i \in [-8, 8]$
# (without perturbation) to verify exact pressure balance $P_{\text{mag}}(y) + P_{\text{th}}(y) = \text{const}$:

ic_eq = resolve_ic(GemIC(nu; b0=B0, lambda=0.5*di, n_b=nb, T_total=T_tot, variant=:double), grid)
geom_eq = FLEKS._gem_geom(ic_eq)
y_prof = range(-0.5 * Ly, 0.5 * Ly; length=240)
y_prof_di = collect(y_prof) ./ di
n_prof = [FLEKS.gem_density(ic_eq, geom_eq, y) for y in y_prof]
bx_prof = [last(FLEKS.ic_fields(ic_eq, 0.0, y, 0.0))[1] for y in y_prof]
p_th_prof = n_prof .* T_tot
p_mag_prof = (bx_prof .^ 2) ./ (8π)
p_tot_prof = p_th_prof .+ p_mag_prof

@printf("Max relative deviation in total Harris pressure P_tot(y): %.2e\n",
        (maximum(p_tot_prof) - minimum(p_tot_prof)) / maximum(p_tot_prof))

# ## 3. Time Evolution: Early State ($t = 0.63\,\Omega_{ci}^{-1}$) to Nonlinear Hall Reconnection ($t = 12.0\,\Omega_{ci}^{-1}$)
#
# First, we advance 25 steps ($\Delta t = 0.025\,\Omega_{ci}^{-1}$) to capture the early-stage
# current sheet at $t_1 = 0.63\,\Omega_{ci}^{-1} \approx 0.10\,T_{ci}$ (where $T_{ci} = 2\pi / \Omega_{ci}$
# is the ion gyroperiod):

dt = 0.025
for step in 1:25
    step_hybrid!(sim, dt)
end
t_early = sim.time
t_early_Tci = t_early / (2π)

sum_all_species_moments!(sim)
(xr_n, yr_n), rho_early = extract_level_grid_data(grid, sim.node_plasma[1][1]; comp=iRho_)
(xr_c, yr_c), bx_early  = extract_level_grid_data(grid, sim.center_B[1]; comp=1)
rho_early = copy(rho_early)
bx_early  = copy(bx_early)

@printf("Early snapshot at t = %.2f Ω_ci⁻¹ (%.2f T_ci): E_B = %.4f, E_plasma = %.4f\n",
        t_early, t_early_Tci, calc_B_energy(grid, sim.center_B), sim.total_plasma_energy)

# Next, we continue evolving the simulation to $t_2 = 12.0\,\Omega_{ci}^{-1} \approx 1.91\,T_{ci}$
# (`step = 480`), where fast Hall reconnection is fully developed. Because ions demagnetize at scale $d_i$
# while massless fluid electrons remain frozen to $\mathbf{B}$, in-plane Hall currents generate an
# out-of-plane **quadrupolar Hall magnetic field** $B_z(x, y)$ around the two X-points
# $(+4\,d_i, +4\,d_i)$ and $(-4\,d_i, -4\,d_i)$:

for step in 26:480
    step_hybrid!(sim, dt)
end
t_late = sim.time
t_late_Tci = t_late / (2π)

sum_all_species_moments!(sim)
(_, _), rho_late = extract_level_grid_data(grid, sim.node_plasma[1][1]; comp=iRho_)
(_, _), bx_late  = extract_level_grid_data(grid, sim.center_B[1]; comp=1)
(_, _), by_late  = extract_level_grid_data(grid, sim.center_B[1]; comp=2)
(_, _), bz_late  = extract_level_grid_data(grid, sim.center_B[1]; comp=3)
(_, _), jz_late  = extract_level_grid_data(grid, sim.node_J[1]; comp=3)

@printf("Nonlinear reconnection at t = %.2f Ω_ci⁻¹ (%.2f T_ci): max|B_y| = %.4f, max|B_z| = %.4f, max|J_z| = %.4f\n",
        t_late, t_late_Tci, maximum(abs.(by_late)), maximum(abs.(bz_late)), maximum(abs.(jz_late)))

# ## 4. Visualization
#
# We plot a 3-row figure showing:
# - **Row 1**: `(a)` 1D magnetohydrostatic pressure balance across the double Harris sheet,
# - **Row 2**: `(b)` Plasma density $\rho(x, y)$ and `(c)` Harris field $B_x(x, y)$ at early time
#   $t = 0.63\,\Omega_{ci}^{-1}\;(0.10\,T_{ci})$,
# - **Row 3**: `(d)` Evolved plasma density $\rho(x, y)$ with magnetic islands and `(e)` the quadrupolar
#   Hall magnetic field $B_z(x, y)$ overlaid with in-plane magnetic field lines at
#   $t = 12.0\,\Omega_{ci}^{-1}\;(1.91\,T_{ci})$.

xs_n = collect(xr_n) ./ di
ys_n = collect(yr_n) ./ di
xs_c = collect(xr_c) ./ di
ys_c = collect(yr_c) ./ di

str_B_late = evenstream(xs_c, ys_c, bx_late, by_late; min_density=1.2, max_density=2.2)

fig = Figure(size=(1120, 1180), fontsize=17)

ax1 = Axis(fig[1, 1:4],
    title     = L"(a) Double Harris Sheet Pressure Balance across $y$",
    titlesize = 18,
    xlabel    = L"y / d_i",
    ylabel    = L"Pressure $P$ [code]"
)
lines!(ax1, y_prof_di, p_th_prof;  label=L"Thermal Pressure $n(y) T_{\mathrm{tot}}$", color=:crimson, linewidth=3.0)
lines!(ax1, y_prof_di, p_mag_prof; label=L"Magnetic Pressure $B_x(y)^2 / 8\pi$", color=:royalblue, linewidth=3.0)
lines!(ax1, y_prof_di, p_tot_prof; label=L"Total Pressure $P_{\mathrm{tot}}(y)$", color=:black, linestyle=:dash, linewidth=3.0)
axislegend(ax1; position=:rc, framevisible=true, backgroundcolor=(:white, 0.70), framecolor=(:black, 0.35), labelsize=15)

early_str = @sprintf("%.2f\\,\\Omega_{ci}^{-1}\\;(%.2f\\,T_{ci})", t_early, t_early_Tci)
ax2 = Axis(fig[2, 1],
    title     = L"(b) Density $\rho(x, y)$ at $t = %$(early_str)$",
    titlesize = 17,
    xlabel    = L"x / d_i",
    ylabel    = L"y / d_i",
    aspect    = DataAspect()
)
hm2 = heatmap!(ax2, xs_n, ys_n, rho_early; colormap=:inferno)
Colorbar(fig[2, 2], hm2; label=L"\rho", height=@lift(Fixed(widths($(ax2.scene.viewport))[2])))

ax3 = Axis(fig[2, 3],
    title     = L"(c) Harris $B_x$ & Neutral Lines at $t = %$(early_str)$",
    titlesize = 17,
    xlabel    = L"x / d_i",
    ylabel    = L"y / d_i",
    aspect    = DataAspect()
)
bmax = max(maximum(abs.(bx_early)), 1e-4)
hm3 = heatmap!(ax3, xs_c, ys_c, bx_early; colormap=:balance, colorrange=(-bmax, bmax))
contour!(ax3, xs_c, ys_c, bx_early; levels=[-0.5, 0.0, 0.5], color=:black, linewidth=1.8, linestyle=:dash)
Colorbar(fig[2, 4], hm3; label=L"B_x", height=@lift(Fixed(widths($(ax3.scene.viewport))[2])))

late_str = @sprintf("%.1f\\,\\Omega_{ci}^{-1}\\;(%.2f\\,T_{ci})", t_late, t_late_Tci)
ax4 = Axis(fig[3, 1],
    title     = L"(d) Evolved Plasmoids $\rho$ & $\mathbf{B}$-Lines at $t = %$(late_str)$",
    titlesize = 17,
    xlabel    = L"x / d_i",
    ylabel    = L"y / d_i",
    aspect    = DataAspect()
)
hm4 = heatmap!(ax4, xs_n, ys_n, rho_late; colormap=:inferno)
streamlines!(ax4, str_B_late; color=(:white, 0.82), linewidth=1.5, with_arrows=true, markersize=9)
Colorbar(fig[3, 2], hm4; label=L"\rho", height=@lift(Fixed(widths($(ax4.scene.viewport))[2])))

ax5 = Axis(fig[3, 3],
    title     = L"(e) Hall Quadrupole $B_z$ & $\mathbf{B}$-Lines at $t = %$(late_str)$",
    titlesize = 17,
    xlabel    = L"x / d_i",
    ylabel    = L"y / d_i",
    aspect    = DataAspect()
)
bzlim = max(maximum(abs.(bz_late)), 1e-3)
hm5 = heatmap!(ax5, xs_c, ys_c, bz_late; colormap=:balance, colorrange=(-bzlim, bzlim))
streamlines!(ax5, str_B_late; color=(:black, 0.72), linewidth=1.5, with_arrows=true, markersize=9)
Colorbar(fig[3, 4], hm5; label=L"B_z", height=@lift(Fixed(widths($(ax5.scene.viewport))[2])))

colsize!(fig.layout, 1, Auto(1.0))
colsize!(fig.layout, 3, Auto(1.0))
rowsize!(fig.layout, 1, Fixed(210))
rowsize!(fig.layout, 2, Aspect(1, 1.0))
rowsize!(fig.layout, 3, Aspect(1, 1.0))
resize_to_layout!(fig)

if abspath(PROGRAM_FILE) == @__FILE__
    GC.gc()
    AMReX.amrex_finalize()
end

fig

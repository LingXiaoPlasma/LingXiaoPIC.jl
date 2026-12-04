# # Hybrid-PIC Proton Cyclotron Anisotropy Instability (PCAI)
#
# This demo ports the **Proton Cyclotron Anisotropy Instability (PCAI)** 1D-3V Hybrid-PIC
# benchmark deck (`fleks_decks/pcai/PARAM.in`, `plot_pcai.jl`, and `compare_pcai.py`) to **LingXiaoPIC.jl**.
#
# Physical setup:
# - **Bi-Maxwellian Temperature Anisotropy**: Kinetic protons are initialized with an anisotropic
#   velocity distribution $T_\perp / T_\parallel = 3.0$ and parallel plasma beta $\beta_\parallel = 1.0$
#   in a uniform background magnetic field $\mathbf{B}_0 = B_{x0}\hat{\mathbf{x}}$ ($B_{x0} = 10.44\,\text{nT}$,
#   giving $\Omega_{ci} = 1.0\,\text{rad/s}$ and $d_i \approx 101.8\,\text{km}$).
# - **Spontaneous Instability from Thermal Noise (`frac = 0.0`)**: Without any initial magnetic field
#   perturbation, thermal velocity fluctuations excite parallel-propagating ($\mathbf{k} \parallel \mathbf{B}_0$),
#   left-hand circularly polarized electromagnetic ion-cyclotron (EMIC / Alfvén-cyclotron) waves.
#   For the fundamental box mode ($L_x = 10.5\,d_i$, $k_1 d_i \approx 0.609$), the hot-plasma kinetic
#   dispersion relation
#   $$k^2 d_i^2 = -s \omega + \zeta_0 Z(\zeta_s) + \left(\frac{T_\perp}{T_\parallel} - 1\right)\left[1 + \zeta_s Z(\zeta_s)\right]$$
#   predicts an exponential growth rate $\gamma / \Omega_{ci} \approx 0.162$ ($\omega_r / \Omega_{ci} \approx 0.44$).
# - **Nonlinear Saturation & Pitch-Angle Scattering**: As the growing wave amplitude reaches
#   $\delta |B_\perp| / B_0 \sim 0.25$, resonant pitch-angle scattering pitch-scatters ions from
#   $v_\perp$ into $v_\parallel$, relaxing $P_\perp / P_\parallel$ from $3.0$ down to the analytical
#   marginal stability plateau of the fundamental mode:
#   $$A_{\text{marg}}(k_1) = 1 + \frac{(k_1 d_i)^2}{2} + (k_1 d_i)\sqrt{1 + \frac{(k_1 d_i)^2}{4}} \approx 1.819$$
#
# Run standalone via:
# ```bash
# julia --project=docs examples/pcai_instability.jl
# ```

using AMReX
using LingXiaoPIC
using Unitful
using CairoMakie
using Printf
using Random
using Statistics

!AMReX.amrex_initialized() && AMReX.amrex_init(false)

# ## 1. Physical Unit System & Bi-Maxwellian Hybrid-PIC Setup
#
# Matching `#NORMALIZATION` (`lNormSI = 100 km`, `uNormSI = 100 km/s`) in `fleks_decks/pcai/PARAM.in`:

us = PhysicalUnits(; L = 100u"km", c = 100u"km/s")

dom_pcai = Domain(;
    lo = (-525u"km", -25u"km", -25u"km"),
    hi = (525u"km", 25u"km", 25u"km"),
    n_cells = (64, 2, 1),
    periodic = (true, true, true),
    max_grid_size = 32,
)
grid_pcai = PICGrid(us, dom_pcai)

sp_pcai = Species(;
    name = "H+",
    charge = 1,
    mass = 1.0u"u",
    n = 5.0u"cm^-3",
    temperature = 6.28e5u"K",
    ppc = (250, 1, 1),
    quiet_start = false,
)

opt_pcai = HybridOptions(;
    Te = 54.2u"eV",
    n_ref = 5.0u"cm^-3",
    electron_gamma = 5.0 / 3.0,
    rho_min_ohm = 0.004,
    use_rk4 = true,
    n_subcycle = 4,
    use_predictor_corrector = true,
    use_hall = true,
    smooth_moments = true,
    n_smooth_moments = 1,
    use_upwind = true,
    upwind_limiter_theta = 1.5,
)

sim_pcai = HybridSimulation(grid_pcai, [sp_pcai]; units = us, options = opt_pcai)

# ## 2. Initializing Temperature Anisotropy (`WaveIC` with `aniso = 3.0`)
#
# Using [`WaveIC`](@ref) with `profile = :hybridwave`, `frac = 0.0`, and `aniso = 3.0`,
# `apply_initial_condition!` scales the perpendicular thermal speeds $(u_{\text{th},y}, u_{\text{th},z})$
# by $\sqrt{T_\perp / T_\parallel} = \sqrt{3}$ while keeping $\mathbf{B}(x, 0) = (B_{x0}, 0, 0)$ uniform:

ic_pcai = WaveIC(
    us, :hybridwave;
    B_guide = 10.44u"nT",
    n_ref = 5.0u"cm^-3",
    wave_mode = 1,
    frac = 0.0,
    aniso = 3.0,
)
ric_pcai = apply_initial_condition!(sim_pcai, ic_pcai; rng = MersenneTwister(42))

rho0_code = sim_pcai.species[1].config.density
B0_code = ric_pcai.B_guide
di_code = 1.0 / sqrt(4π * rho0_code)
k1_di = ric_pcai.k * di_code
A_marg = 1.0 + 0.5 * k1_di^2 + k1_di * sqrt(1.0 + 0.25 * k1_di^2)
gamma_th = 0.162

@printf(
    "PCAI setup: d_i = %.4f L₀, Ω_ci = %.4f s⁻¹, k₁ d_i = %.4f, marginal anisotropy A_marg = %.4f\n",
    di_code, B0_code, k1_di, A_marg
)

# ## 3. Time Evolution & Instability Diagnostics
#
# We evolve the simulation to $t \Omega_{ci} = 60.0$ ($\approx 9.55$ ion gyroperiods $T_{ci} = 2\pi / \Omega_{ci}$)
# with $\Delta t = 0.02\,\Omega_{ci}^{-1}$ (`3000` steps) and record:
# 1. The space-time transverse ion bulk velocity $u_{y,i}(x, t)$,
# 2. The RMS transverse ion velocity perturbation $\delta |U_i|$,
# 3. The domain-averaged pressure anisotropy $P_\perp / P_\parallel = \frac{\langle P_{yy} + P_{zz}\rangle}{2\langle P_{xx}\rangle}$, and
# 4. The RMS transverse magnetic field $\delta |B_\perp| / B_0$ and fundamental mode $|\hat{b}_{k_1}| / B_0$:

dt_pcai = to_code(us, :time, 0.02u"s")
nsteps_pcai = 3000
diag_stride = 25

(xr_c, _), _ = extract_level_grid_data(grid_pcai, sim_pcai.center_B[1]; comp = 1)
(xr_n, _), _ = extract_level_grid_data(grid_pcai, sim_pcai.node_plasma[1][1]; comp = iRho_)
xs_c_di = collect(xr_c) ./ di_code
xs_n_di = collect(xr_n)[1:(end - 1)] ./ di_code
k_pcai = ric_pcai.k

t_hist = Float64[]
dUi_hist = Float64[]
dB_hist = Float64[]
bk1_hist = Float64[]
aniso_hist = Float64[]
uy_xt = Vector{Vector{Float64}}()

function record_pcai_state!(sim)
    sum_moments!(sim.species[1], sim.grid, sim.node_plasma[1], sim.node_B)
    (_, _), by_2d = extract_level_grid_data(sim.grid, sim.center_B[1]; comp = 2)
    (_, _), bz_2d = extract_level_grid_data(sim.grid, sim.center_B[1]; comp = 3)
    (_, _), rho_2d = extract_level_grid_data(sim.grid, sim.node_plasma[1][1]; comp = iRho_)
    (_, _), mx_2d = extract_level_grid_data(sim.grid, sim.node_plasma[1][1]; comp = iMx_)
    (_, _), my_2d = extract_level_grid_data(sim.grid, sim.node_plasma[1][1]; comp = iMy_)
    (_, _), mz_2d = extract_level_grid_data(sim.grid, sim.node_plasma[1][1]; comp = iMz_)
    (_, _), pxx_2d = extract_level_grid_data(sim.grid, sim.node_plasma[1][1]; comp = iPxx_)
    (_, _), pyy_2d = extract_level_grid_data(sim.grid, sim.node_plasma[1][1]; comp = iPyy_)
    (_, _), pzz_2d = extract_level_grid_data(sim.grid, sim.node_plasma[1][1]; comp = iPzz_)

    by_1d = vec(mean(by_2d; dims = 2)) ./ B0_code
    bz_1d = vec(mean(bz_2d; dims = 2)) ./ B0_code
    b_complex = by_1d .+ im .* bz_1d
    cp = abs(mean(b_complex .* exp.(-im .* k_pcai .* collect(xr_c))))
    cm = abs(mean(b_complex .* exp.(+im .* k_pcai .* collect(xr_c))))

    rho_1d = vec(mean(@view(rho_2d[1:(end - 1), 1:(end - 1)]); dims = 2))
    ux_1d = vec(mean(@view(mx_2d[1:(end - 1), 1:(end - 1)]); dims = 2)) ./ rho_1d
    uy_1d = vec(mean(@view(my_2d[1:(end - 1), 1:(end - 1)]); dims = 2)) ./ rho_1d
    uz_1d = vec(mean(@view(mz_2d[1:(end - 1), 1:(end - 1)]); dims = 2)) ./ rho_1d

    pxx_mean = mean(@view pxx_2d[1:(end - 1), 1:(end - 1)])
    pperp_mean = 0.5 * (mean(@view pyy_2d[1:(end - 1), 1:(end - 1)]) + mean(@view pzz_2d[1:(end - 1), 1:(end - 1)]))

    push!(t_hist, sim.time * B0_code)
    push!(dUi_hist, sqrt(mean(ux_1d .^ 2 .+ uy_1d .^ 2 .+ uz_1d .^ 2)))
    push!(dB_hist, sqrt(mean(by_1d .^ 2 .+ bz_1d .^ 2)))
    push!(bk1_hist, hypot(cp, cm))
    push!(aniso_hist, pperp_mean / pxx_mean)
    return push!(uy_xt, copy(uy_1d))
end

record_pcai_state!(sim_pcai)
for step in 1:nsteps_pcai
    step_hybrid!(sim_pcai, dt_pcai)
    if step % diag_stride == 0
        record_pcai_state!(sim_pcai)
    end
end

@printf("PCAI evolution complete (t Ω_ci = %.1f, %.2f T_ci):\n", t_hist[end], t_hist[end] / (2π))
@printf(
    "  Initial P_perp / P_par = %.3f -> Final P_perp / P_par = %.3f (marginal A_marg = %.3f)\n",
    aniso_hist[1], aniso_hist[end], A_marg
)
@printf("  Peak transverse magnetic wave amplitude δ|B_perp| / B_0 = %.4f\n", maximum(dB_hist))

# ## 4. Visualization (2×2 Diagnostic Figure)
#
# Reproducing the 2×2 diagnostic layout of `fleks_decks/pcai/plot_pcai.jl` and `compare_pcai.py`:
# - `(a)` Space-time heatmap of ion transverse velocity $u_{y,i}(x, t)$,
# - `(b)` Semilog growth of ion bulk velocity perturbation $\delta |U_i|$ vs linear kinetic theory ($\gamma / \Omega_{ci} = 0.162$),
# - `(c)` Pitch-angle relaxation of pressure anisotropy $P_\perp / P_\parallel$ toward the marginal stability plateau $A_{\text{marg}}$, and
# - `(d)` Semilog growth of transverse magnetic field $\delta |B_\perp| / B_0$ and fundamental mode $|\hat{b}_{k_1}| / B_0$.

uy_mat = Matrix{Float64}(undef, length(t_hist), length(xs_n_di))
for (it, col) in enumerate(uy_xt)
    uy_mat[it, :] = col
end

iref = findfirst(t -> t >= 18.0, t_hist)
iref = iref === nothing ? (length(t_hist) ÷ 3) : iref
t_ref = t_hist[iref]
t_growth = collect(range(6.0, 28.0; length = 100))
dUi_theory = dUi_hist[iref] .* exp.(gamma_th .* (t_growth .- t_ref))
dB_theory = dB_hist[iref] .* exp.(gamma_th .* (t_growth .- t_ref))

fig = Figure(size = (1140, 780), fontsize = 17)

gamma_th_str = @sprintf("%.3f", gamma_th)
A_marg_str = @sprintf("%.3f", A_marg)

ax1 = Axis(
    fig[1, 1],
    title = L"(a) Ion Transverse Velocity $u_{y,i}(x, t)$",
    titlesize = 18,
    xlabel = L"t \Omega_{ci}\;[\mathrm{rad}]",
    ylabel = L"Position $x / d_i$"
)
vmax_uy = max(maximum(abs.(uy_mat)), 1.0e-4)
hm1 = heatmap!(ax1, t_hist, xs_n_di, uy_mat; colormap = :balance, colorrange = (-vmax_uy, vmax_uy))
Colorbar(fig[1, 2], hm1; label = L"u_{y,i} / c_0")

ax2 = Axis(
    fig[1, 3],
    title = L"(b) Ion Velocity Perturbation $\delta|U_i|$",
    titlesize = 18,
    xlabel = L"t \Omega_{ci}\;[\mathrm{rad}]",
    ylabel = L"\delta|U_i| / c_0",
    yscale = log10
)
vspan!(ax2, 6.0, 28.0; color = (:seagreen, 0.1))
lines!(ax2, t_hist, dUi_hist; color = :dodgerblue3, linewidth = 2.6, label = L"LingXiaoPIC.jl $\delta|U_i|$")
lines!(
    ax2, t_growth, dUi_theory; color = :black, linestyle = :dash, linewidth = 2.6,
    label = L"Linear Theory ($\gamma / \Omega_{ci} = %$(gamma_th_str)$)"
)
axislegend(ax2; position = :rb, framevisible = true, backgroundcolor = (:white, 0.65), framecolor = (:black, 0.35), labelsize = 14)

ax3 = Axis(
    fig[2, 1],
    title = L"(c) Pressure Anisotropy Relaxation $P_\perp / P_\parallel$",
    titlesize = 18,
    xlabel = L"t \Omega_{ci}\;[\mathrm{rad}]",
    ylabel = L"P_\perp / P_\parallel"
)
hlines!(ax3, [3.0]; color = :black, linestyle = :dot, linewidth = 1.8, label = L"Initial $T_\perp / T_\parallel = 3.0$")
hlines!(
    ax3, [A_marg]; color = :darkorange, linestyle = :dash, linewidth = 2.6,
    label = L"Marginal Stability $A_{\mathrm{marg}}(k_1) = %$(A_marg_str)$"
)
hlines!(ax3, [1.0]; color = :gray50, linestyle = :dashdot, linewidth = 1.6, label = L"Isotropic ($1.0$)")
lines!(ax3, t_hist, aniso_hist; color = :crimson, linewidth = 3.0, label = L"LingXiaoPIC.jl $P_\perp / P_\parallel$")
ylims!(ax3, 0.85, 3.35)
axislegend(ax3; position = :rt, framevisible = true, backgroundcolor = (:white, 0.65), framecolor = (:black, 0.35), labelsize = 14)

ax4 = Axis(
    fig[2, 3],
    title = L"(d) Transverse Magnetic Wave $\delta|B_\perp| / B_0$",
    titlesize = 18,
    xlabel = L"t \Omega_{ci}\;[\mathrm{rad}]",
    ylabel = L"Wave Amplitude / $B_0$",
    yscale = log10
)
vspan!(ax4, 6.0, 28.0; color = (:seagreen, 0.1))
lines!(ax4, t_hist[2:end], dB_hist[2:end]; color = :seagreen, linewidth = 2.8, label = L"Total RMS $\delta|B_\perp| / B_0$")
lines!(ax4, t_hist[2:end], bk1_hist[2:end]; color = :purple, linewidth = 2.2, linestyle = :dot, label = L"Fundamental Mode $|\hat{b}_{k_1}| / B_0$")
lines!(
    ax4, t_growth, dB_theory; color = :black, linestyle = :dash, linewidth = 2.6,
    label = L"Linear Theory ($\gamma / \Omega_{ci} = %$(gamma_th_str)$)"
)
axislegend(ax4; position = :rb, framevisible = true, backgroundcolor = (:white, 0.65), framecolor = (:black, 0.35), labelsize = 14)

if abspath(PROGRAM_FILE) == @__FILE__
    GC.gc()
    AMReX.amrex_finalize()
end

fig

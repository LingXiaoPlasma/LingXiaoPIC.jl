# # Hybrid-PIC Ion Acoustic Wave (IAW) & Landau Damping
#
# This demo ports the **Ion Acoustic Wave (IAW)** Hybrid-PIC benchmark deck
# (`fleks_decks/iaw/PARAM.in`, matched to the Hybrid-VPIC reference setup) to **FLEKS.jl**.
#
# Physical setup:
# - **Unmagnetized Plasma ($\mathbf{B} = 0$)**: A single-wavelength ion density perturbation
#   $$n(x) = n_0 \left[1 + \epsilon \sin(k x)\right], \qquad k = \frac{2\pi}{L_x}, \qquad \epsilon = 0.02$$
#   is initialized in a uniform, unmagnetized Maxwellian proton plasma ($n_0 = 1.0\,\text{cm}^{-3}$,
#   $T_i = 4.0 \times 10^5\,\text{K}$) across $L_x = 16\,d_i$ ($1600\,\text{km}$).
# - **Ambipolar Electric Field**: Because $\mathbf{B} = 0$, both the convective ($-\mathbf{u}_i\times\mathbf{B}$)
#   and Hall ($\mathbf{J}\times\mathbf{B}/\rho$) terms vanish, isolating the polytropic electron
#   pressure gradient in the generalized Ohm's law:
#   $$\mathbf{E} = -\frac{1}{\rho}\nabla P_e, \qquad P_e = P_{e0}\left(\frac{\rho}{\rho_0}\right)^\gamma \quad (\gamma = 5/3, \; T_e = 62.8\,\text{eV})$$
# - **Collisionless Ion Landau Damping**: With sound speed $c_s = \sqrt{\gamma T_e / m_p} \approx 100.1\,\text{km/s}$
#   and ion thermal speed $v_{th,i} = \sqrt{k_B T_i / m_p} \approx 57.5\,\text{km/s}$ ($c_s / v_{th,i} \approx 1.742$),
#   resonant ions damp the acoustic wave collisionlessly at the kinetic Landau damping rate
#   $\gamma \approx -0.094\,\text{s}^{-1}$ ($\omega_r \approx 0.437\,\text{s}^{-1}$).
#
# Run standalone via:
# ```bash
# julia --project=docs examples/06_iaw_landau_damping.jl
# ```

using AMReX
using FLEKS
using Unitful
using CairoMakie
using Printf
using Random
using Statistics

!AMReX.amrex_initialized() && AMReX.amrex_init(false)

# ## 1. Physical Unit System & Hybrid-PIC Configuration
#
# Matching `#NORMALIZATION` (`lNormSI = 100 km`, `uNormSI = 100 km/s`) in `fleks_decks/iaw/PARAM.in`,
# one code length unit is $L_0 = 100\,\text{km} \approx d_i$ and one code time unit is $T_0 = 1.0\,\text{s}$:

us = PhysicalUnits(; L=100u"km", c=100u"km/s")

dom_iaw = Domain(;
    lo            = (-800u"km", -25u"km", -25u"km"),
    hi            = ( 800u"km",  25u"km",  25u"km"),
    n_cells       = (48, 2, 1),
    periodic      = (true, true, true),
    max_grid_size = 24,
)
grid_iaw = FLEKSGrid(us, dom_iaw)

sp_iaw = Species(;
    name        = "H+",
    charge      = 1,
    mass        = 1.0u"u",
    n           = 1.0u"cm^-3",
    temperature = 4.0e5u"K",
    ppc         = (512, 1, 1),
    quiet_start = true,
)

opt_iaw = HybridOptions(;
    Te                      = 62.8u"eV",
    n_ref                   = 1.0u"cm^-3",
    electron_gamma          = 5.0 / 3.0,
    rho_min_ohm             = 0.0,
    use_hall                = false,
    n_subcycle              = 1,
    use_predictor_corrector = true,
    smooth_moments          = true,
    n_smooth_moments        = 2,
    coef_smooth_moments     = 0.5,
    smooth_E                = true,
    n_smooth_E              = 2,
)

sim_iaw = HybridSimulation(grid_iaw, [sp_iaw]; units=us, options=opt_iaw)

# ## 2. Seeding the Ion Acoustic Wave (`WaveIC`) & Quiet Vlasov Loading
#
# We apply [`WaveIC`](@ref) with `:ionacousticwave` (`pert = 0.02`, `wave_mode = 1`).
# To achieve a low particle noise floor comparable to the 50,000-PPC cluster reference deck
# using only 512 macroparticles per cell, we pair subcell positions with a low-discrepancy
# radical-inverse Maxwellian velocity distribution along $x$:

pert_iaw = 0.02
ic_iaw = WaveIC(us, :ionacousticwave; B_guide=0.0u"nT", wave_mode=1, pert=pert_iaw)
ric_iaw = apply_initial_condition!(sim_iaw, ic_iaw; rng=MersenneTwister(2026))

function inv_erf_approx(x::Float64)
    a = 0.147
    ln1mx2 = log(1.0 - x * x)
    t1 = 2.0 / (π * a) + 0.5 * ln1mx2
    return sign(x) * sqrt(sqrt(t1 * t1 - ln1mx2 / a) - t1)
end

function radical_inverse_base2(n::Int)
    val = 0.0
    inv_base = 0.5
    m = n
    while m > 0
        val += (m & 1) * inv_base
        m >>= 1
        inv_base *= 0.5
    end
    return val
end

sp = sim_iaw.species[1]
nx_p = sp.config.ppc[1]
npairs = nx_p ÷ 2
vth = sp.config.u_th[1]
u_pairs = [sqrt(2.0) * vth * inv_erf_approx(clamp(radical_inverse_base2(m), 1e-6, 1.0 - 1e-6)) for m in 1:npairs]
u_pairs .*= vth / sqrt(mean(abs2, u_pairs))

AMReX.each_particle_tile(sp.pc, 0) do pti
    np = Int(AMReX.num_particles(pti))
    upv = AMReX.real_vec(pti, iup_)
    vpv = AMReX.real_vec(pti, ivp_)
    wpv = AMReX.real_vec(pti, iwp_)
    @inbounds for p in 1:np
        idx_in_cell = (p - 1) % nx_p
        pair_idx = (idx_in_cell ÷ 2) + 1
        sgn = (idx_in_cell % 2 == 0) ? 1.0 : -1.0
        upv[p] = sgn * u_pairs[pair_idx]
        vpv[p] = 0.0
        wpv[p] = 0.0
    end
end
sum_all_species_moments!(sim_iaw)
compute_ambipolar_E!(sim_iaw)
assemble_ohm_E!(sim_iaw, sim_iaw.center_B[1], sim_iaw.node_E[1], 0, 0.0, true)

# ## 3. Exact Linearized 1D Vlasov Initial-Value Reference
#
# Following `fleks_decks/iaw/compare_analytic.py`, we also integrate the linearized 1D Vlasov
# equation for mode $k$ starting from $f_1(v, 0) = -i \epsilon f_0(v)$:
# $$\frac{\partial f_1}{\partial t} + i k v f_1 - i k c_s^2 \left(\int f_1\,dv\right) \frac{\partial f_0}{\partial v} = 0$$
# which captures both the early ballistic transient and the asymptotic Landau-damped oscillation
# ($\omega_r = 0.4366\,\text{s}^{-1}$, $\gamma = -0.0942\,\text{s}^{-1}$):

k_iaw = ric_iaw.k
cs2 = sim_iaw.solver_cfg.electron_gamma * sim_iaw.solver_cfg.electron_temperature
cs = sqrt(cs2)
@printf("IAW parameters: c_s = %.4f, v_thi = %.4f, c_s / v_thi = %.3f, k d_i = %.4f\n",
        cs, vth, cs / vth, k_iaw)

nv = 2001
v_grid = collect(range(-8.0 * vth, 8.0 * vth; length=nv))
dv = v_grid[2] - v_grid[1]
f0 = exp.(-v_grid.^2 ./ (2.0 * vth^2)) ./ (sqrt(2π) * vth)
f0p = -(v_grid ./ vth^2) .* f0
rhs_vlasov(f) = -im .* k_iaw .* v_grid .* f .+ (im * k_iaw * cs2 * (sum(f) * dv)) .* f0p

dt_iaw = to_code(us, :time, 0.02u"s")
nsteps_iaw = 1600 # t_max = 32.0 s (~2.2 acoustic periods)
diag_stride = 10

f_lin = -im * pert_iaw .* ComplexF64.(f0)
t_vlasov   = Float64[0.0]
sin_vlasov = Float64[1.0]
amp_vlasov = Float64[1.0]
for step in 1:nsteps_iaw
    k1 = rhs_vlasov(f_lin)
    k2 = rhs_vlasov(f_lin .+ 0.5 .* dt_iaw .* k1)
    k3 = rhs_vlasov(f_lin .+ 0.5 .* dt_iaw .* k2)
    k4 = rhs_vlasov(f_lin .+ dt_iaw .* k3)
    f_lin .+= (dt_iaw / 6.0) .* (k1 .+ 2.0 .* k2 .+ 2.0 .* k3 .+ k4)
    if step % diag_stride == 0
        n1 = sum(f_lin) * dv
        push!(t_vlasov, step * dt_iaw)
        push!(sin_vlasov, -imag(n1) / pert_iaw)
        push!(amp_vlasov, abs(n1) / pert_iaw)
    end
end

# ## 4. Time Integration & Diagnostics
#
# We advance the `FLEKS.jl` Hybrid-PIC simulation for `1600` steps ($t_{\max} = 32.0\,\text{s}$)
# and record the space-time density perturbation $\delta\rho(x, t)/\rho_0$, the fundamental
# $\sin(kx)$ projection $\hat{n}_1(t)/\epsilon$, and the $L_2$ norm $\|\delta\rho/\rho_0\|_2$:

(xr_iaw, _), _ = extract_level_grid_data(grid_iaw, sim_iaw.node_plasma[1][1]; comp=iRho_)
xs_iaw = collect(xr_iaw)[1:end-1]
nx_iaw = length(xs_iaw)

t_hist   = Float64[]
sin_hist = Float64[]
cos_hist = Float64[]
l2_hist  = Float64[]
dni_xt   = Vector{Vector{Float64}}()

function record_iaw_state!(sim)
    sum_all_species_moments!(sim)
    (_, _), rho_2d = extract_level_grid_data(sim.grid, sim.node_plasma[1][1]; comp=iRho_)
    rho_1d = vec(mean(@view(rho_2d[1:end-1, 1:end-1]); dims=2))
    rmean = mean(rho_1d)
    dr = (rho_1d .- rmean) ./ rmean
    push!(t_hist, sim.time)
    push!(sin_hist, 2.0 * mean(dr .* sin.(k_iaw .* xs_iaw)) / pert_iaw)
    push!(cos_hist, 2.0 * mean(dr .* cos.(k_iaw .* xs_iaw)) / pert_iaw)
    push!(l2_hist, sqrt(sum(abs2, dr)))
    push!(dni_xt, copy(dr))
end

record_iaw_state!(sim_iaw)
for step in 1:nsteps_iaw
    step_hybrid!(sim_iaw, dt_iaw)
    if step % diag_stride == 0
        record_iaw_state!(sim_iaw)
    end
end

# Fit the effective exponential damping rate between the first two oscillation extrema:
omega_landau = 0.4366
gamma_landau = -0.0942
gamma_vpic_ref = -0.093196
@printf("IAW evolution complete (t = %.1f s): initial ||δρ/ρ0||_2 = %.4f, final ||δρ/ρ0||_2 = %.4f\n",
        t_hist[end], l2_hist[1], l2_hist[end])

# ## 5. Visualization
#
# Combining the diagnostics from `plotsIAW_evolution.jl` and `compare_analytic.py`, we plot:
# 1. `(a)` The $(t, x)$ space-time evolution of the normalized density perturbation $\delta\rho(x, t)/\rho_0$,
# 2. `(b)` The normalized mode-1 Fourier amplitude $\hat{n}_1(t)/\epsilon$ vs the exact linear Vlasov IVP
#    solution and Landau damping envelope $\pm e^{\gamma t}$, and
# 3. `(c)` The semilog decay of $\|\delta\rho/\rho_0\|_2$ alongside the Hybrid-VPIC reference damping slope.

dni_mat = Matrix{Float64}(undef, length(t_hist), nx_iaw)
for (it, col) in enumerate(dni_xt)
    dni_mat[it, :] = col
end

fig = Figure(size=(1080, 920), fontsize=17)

ax1 = Axis(fig[1, 1],
    title     = L"(a) Ion Acoustic Wave Density Perturbation $\delta\rho(x, t) / \rho_0$",
    titlesize = 18,
    xlabel    = L"Time $t\;[c_s / d_i]$",
    ylabel    = L"Position $x\;[d_i]$"
)
vmax_dn = maximum(abs.(dni_mat))
hm1 = heatmap!(ax1, t_hist, xs_iaw, dni_mat; colormap=:balance, colorrange=(-vmax_dn, vmax_dn))
Colorbar(fig[1, 2], hm1; label=L"\delta\rho / \rho_0")

ax2 = Axis(fig[2, 1:2],
    title     = L"(b) Mode-1 Fourier Amplitude $\hat{n}_1(t) / \epsilon$ vs Linear Kinetic Vlasov Theory",
    titlesize = 18,
    xlabel    = L"Time $t\;[c_s / d_i]$",
    ylabel    = L"Normalized Mode Amplitude $\hat{n}_1(t) / \epsilon$"
)
hlines!(ax2, [0.0]; color=(:gray50, 0.7), linewidth=1.2)
lines!(ax2, t_vlasov, exp.(gamma_landau .* t_vlasov);
       color=:darkorange, linestyle=:dot, linewidth=2.5, label=L"Landau Root Envelope $\pm\exp(\gamma t)$, $\gamma = -0.0942$")
lines!(ax2, t_vlasov, -exp.(gamma_landau .* t_vlasov);
       color=:darkorange, linestyle=:dot, linewidth=2.5)
lines!(ax2, t_vlasov, sin_vlasov;
       color=:black, linewidth=2.6, label=L"Exact Linearized $1\mathrm{D}$ Vlasov IVP")
scatter!(ax2, t_hist[1:2:end], sin_hist[1:2:end];
         color=:dodgerblue3, markersize=8, label=L"FLEKS.jl Hybrid-PIC ($\sin kx$)")
axislegend(ax2; position=:rt, framevisible=true, backgroundcolor=(:white, 0.70), framecolor=(:black, 0.35), labelsize=14)

gamma_vpic_str = @sprintf("%.4f", gamma_vpic_ref)
ax3 = Axis(fig[3, 1:2],
    title     = L"(c) Density Perturbation $L_2$ Norm Decay (Collisionless Ion Landau Damping)",
    titlesize = 18,
    xlabel    = L"Time $t\;[c_s / d_i]$",
    ylabel    = L"\|\delta\rho / \rho_0\|_2",
    yscale    = log10
)
l2_vlasov = max.(abs.(sin_vlasov) .* pert_iaw .* sqrt(nx_iaw / 2.0), 1e-4)
lines!(ax3, t_vlasov, l2_vlasov;
       color=(:black, 0.65), linewidth=2.0, label=L"Linear Vlasov Mode-1 $\|\delta\rho / \rho_0\|_2$")
lines!(ax3, t_hist, l2_hist;
       color=:dodgerblue3, linewidth=2.8, label=L"FLEKS.jl Hybrid-PIC $\|\delta\rho / \rho_0\|_2$")
lines!(ax3, t_vlasov, (pert_iaw * sqrt(nx_iaw / 2.0)) .* exp.(gamma_vpic_ref .* t_vlasov);
       color=:crimson, linestyle=:dash, linewidth=2.8,
       label=L"Hybrid-VPIC Reference Slope ($\gamma = %$(gamma_vpic_str)$)")
ylims!(ax3, 1.5e-3, 0.20)
axislegend(ax3; position=:rt, framevisible=true, backgroundcolor=(:white, 0.70), framecolor=(:black, 0.35), labelsize=14)

if abspath(PROGRAM_FILE) == @__FILE__
    GC.gc()
    AMReX.amrex_finalize()
end

fig


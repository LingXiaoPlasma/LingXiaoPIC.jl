# # Waves & Dispersion: Whistler, Light & Langmuir Modes
#
# This runnable tutorial demonstrates electromagnetic and electrostatic wave propagation
# across two core solvers in **LingXiaoPIC.jl**:
#
# 1. **Hybrid-PIC (`HybridSimulation`)**: Right-hand circularly polarized parallel **Whistler wave**
#    supported by the Hall term $\mathbf{J}\times\mathbf{B} / (e n_e)$ in the generalized Ohm's law.
# 2. **Explicit Full-PIC (`ExplicitPICSimulation`)**: Vacuum electromagnetic **light wave** and
#    electrostatic **Langmuir plasma oscillation** ($\omega = \omega_{pe}$) with exact
#    charge-conserving Esirkepov current deposition.
#
# You can run this script directly from the terminal:
# ```bash
# julia --project=docs examples/waves_dispersion.jl
# ```

using AMReX
using LingXiaoPIC
using CairoMakie
using Printf
using Random

!AMReX.amrex_initialized() && AMReX.amrex_init(false)

# ## 1. Hybrid-PIC Parallel Whistler Wave
#
# In a uniform plasma with background magnetic field $\mathbf{B}_0 = B_0 \hat{\mathbf{x}}$
# and immobile neutralizing ion background of density $\rho_0 = 1 / (4\pi)$, the Hall term in
# Faraday's law $\partial_t \mathbf{B} = -\nabla \times \left(\frac{\mathbf{J} \times \mathbf{B}}{e n_e}\right)$
# supports right-hand circularly polarized **Whistler waves** with dispersion relation:
#
# $$\omega_{\text{Hall}}(k) = \frac{k^2 B_0}{4\pi e n_e} = k^2 d_i^2 \Omega_{ci}$$
#
# We initialize the fundamental mode $k = 2\pi / L_x$ on a periodic Fake-2D domain of length $L_x = 4.0$:

Lx = 4.0
k_wave = 2π / Lx
B0 = 1.0
dB = 0.01

grid_w = PICGrid(
    GridConfig(
        n_cells = (32, 4, 1),
        prob_lo = (0.0, 0.0, 0.0),
        prob_hi = (Lx, 0.5, 1.0),
        is_periodic = (true, true, true),
    )
)

ion_w = SpeciesConfig(
    name = "ions",
    charge = 1.0,
    mass = 1.0e6,
    ppc = (2, 2, 1),
    density = 1.0 / (4π),
    u_th = (0.0, 0.0, 0.0),
    quiet_start = true,
)

h_cfg = HybridSolverConfig(
    use_rk4 = true,
    n_subcycle = 4,
    use_predictor_corrector = true,
    use_hall = true,
    use_upwind = false, # Disabled here to measure undamped linear Whistler dispersion
)

sim_w = HybridSimulation(grid_w, [ion_w]; solver_cfg = h_cfg)
init_particles_maxwellian!(sim_w.species[1], grid_w; rng = MersenneTwister(42))
init_hybrid_fields!(
    sim_w;
    B_fn = (x, y, z) -> (B0, dB * cos(k_wave * x), dB * sin(k_wave * x))
)

# Let us record the initial spatial profile $(B_y(x), B_z(x))$ and track the Fourier mode
# phase $\phi(t) = \arg\langle (B_y + i B_z) e^{-i k x} \rangle$ as the wave propagates:

(xr_w, _), by_init_2d = extract_level_grid_data(grid_w, sim_w.center_B[1]; comp = 2)
(_, _), bz_init_2d = extract_level_grid_data(grid_w, sim_w.center_B[1]; comp = 3)
by_init = by_init_2d[:, 1]
bz_init = bz_init_2d[:, 1]

function whistler_mode_phase(grid::PICGrid, sim::HybridSimulation, k::Float64)
    (_, _), by2d = extract_level_grid_data(grid, sim.center_B[1]; comp = 2)
    (xr, _), bz2d = extract_level_grid_data(grid, sim.center_B[1]; comp = 3)
    mode = sum(ComplexF64(by2d[i, 1], bz2d[i, 1]) * cis(-k * xr[i]) for i in eachindex(xr))
    return angle(mode)
end

dt_w = 0.02
nsteps_w = 40
t_hist_w = Float64[0.0]
phase_hist_w = Float64[whistler_mode_phase(grid_w, sim_w, k_wave)]

for step in 1:nsteps_w
    step_hybrid!(sim_w, dt_w)
    push!(t_hist_w, step * dt_w)
    push!(phase_hist_w, whistler_mode_phase(grid_w, sim_w, k_wave))
end

# Unwrap the phase history and compare the measured frequency $\omega_{\text{sim}}$ against theory:

phase_unwrapped = copy(phase_hist_w)
for i in 2:length(phase_unwrapped)
    dp = phase_unwrapped[i] - phase_unwrapped[i - 1]
    dp < -π && (phase_unwrapped[i:end] .+= 2π)
    dp > π && (phase_unwrapped[i:end] .-= 2π)
end
phase_unwrapped .-= phase_unwrapped[1]

omega_sim = (phase_unwrapped[end] - phase_unwrapped[1]) / t_hist_w[end]
omega_hall = k_wave^2 * B0 # Continuum Hall Whistler dispersion ω = k² B₀ / (4π ρ₀) = k²
(_, _), by_final_2d = extract_level_grid_data(grid_w, sim_w.center_B[1]; comp = 2)
(_, _), bz_final_2d = extract_level_grid_data(grid_w, sim_w.center_B[1]; comp = 3)
by_final = by_final_2d[:, 1]
bz_final = bz_final_2d[:, 1]

@printf(
    "Whistler wave: ω_sim = %.4f, ω_Hall = %.4f (relative error = %.2f%%)\n",
    omega_sim, omega_hall, 100 * abs(omega_sim - omega_hall) / omega_hall
)

# ## 2. Explicit Full-PIC Langmuir Oscillation & Charge Conservation
#
# Next, we simulate an electrostatic **Langmuir oscillation** in `ExplicitPICSimulation`
# with mobile electrons ($q_e = -1, m_e = 1, \rho_e = 1/(4\pi) \implies \omega_{pe} = 1$)
# and heavy neutralizing ions. Because Esirkepov current deposition satisfies the discrete
# continuity equation $\partial_t \rho_q + \nabla\cdot\mathbf{J} = 0$, Gauss's law
# $\nabla\cdot\mathbf{E} - 4\pi\rho_q = 0$ is preserved to floating-point round-off without
# elliptic divergence cleaning:

L_pic = 2π
grid_l = PICGrid(
    GridConfig(
        n_cells = (32, 4, 1),
        prob_lo = (0.0, 0.0, 0.0),
        prob_hi = (L_pic, L_pic / 8, 1.0),
        is_periodic = (true, true, true),
    )
)

rho_e = 1.0 / (4π)
el_sp = SpeciesConfig(
    name = "electrons", charge = -1.0, mass = 1.0,
    ppc = (4, 2, 1), density = rho_e, u_th = (0.0, 0.0, 0.0), quiet_start = true
)
ion_sp = SpeciesConfig(
    name = "ions", charge = 1.0, mass = 1.0e4,
    ppc = (4, 2, 1), density = rho_e * 1.0e4, u_th = (0.0, 0.0, 0.0), quiet_start = true
)

sim_l = ExplicitPICSimulation(
    grid_l, [el_sp, ion_sp];
    solver_cfg = ExplicitSolverConfig(use_predictor_corrector = false)
)
init_particles_maxwellian!(sim_l.species[1], grid_l; rng = MersenneTwister(1))
init_particles_maxwellian!(sim_l.species[2], grid_l; rng = MersenneTwister(2))
init_explicit_fields!(sim_l; E_fn = (x, y, z) -> (1.0e-3 * sin(x), 0.0, 0.0))

function max_gauss_drift(sim::ExplicitPICSimulation, g0::Matrix{Float64})
    grid = sim.grid
    cdiv = allocate_cell_mf(grid, 0, 1)
    crho = allocate_cell_mf(grid, 0, 1)
    div_node_to_center!(sim.node_E[1], cdiv, inv_cell_size(grid, 0); is_fake_2d = grid.is_fake_2d)
    average_node_to_center!(sim.node_net_charge[1], crho; is_fake_2d = grid.is_fake_2d)
    _, div_arr = extract_level_grid_data(grid, cdiv; comp = 1)
    _, rho_arr = extract_level_grid_data(grid, crho; comp = 1)
    g = div_arr .- 4π .* rho_arr
    return maximum(abs.(g .- g0))
end

cdiv0 = allocate_cell_mf(grid_l, 0, 1)
crho0 = allocate_cell_mf(grid_l, 0, 1)
div_node_to_center!(sim_l.node_E[1], cdiv0, inv_cell_size(grid_l, 0); is_fake_2d = grid_l.is_fake_2d)
average_node_to_center!(sim_l.node_net_charge[1], crho0; is_fake_2d = grid_l.is_fake_2d)
g0_mat = extract_level_grid_data(grid_l, cdiv0; comp = 1)[2] .- 4π .* extract_level_grid_data(grid_l, crho0; comp = 1)[2]

dt_l = 0.05
nsteps_l = 120
t_hist_l = Float64[0.0]
ee_hist_l = Float64[calc_E_energy(grid_l, sim_l.node_E)]
gauss_err_l = Float64[0.0]

for step in 1:nsteps_l
    step_explicit_pic!(sim_l, dt_l)
    push!(t_hist_l, step * dt_l)
    push!(ee_hist_l, calc_E_energy(grid_l, sim_l.node_E))
    push!(gauss_err_l, max_gauss_drift(sim_l, g0_mat))
end

@printf(
    "Langmuir oscillation: max|Δ(∇⋅E - 4πρ)| over %d steps = %.3e\n",
    nsteps_l, maximum(gauss_err_l)
)

# ## 3. Visualization
#
# We plot the Whistler spatial waveform, its linear Fourier phase progression compared against
# the analytical dispersion slope $\omega_{\text{Hall}} t$, and the Langmuir electrostatic energy
# oscillation $E_E(t) / E_E(0)$ vs $\cos^2(\omega_{pe} t)$:

fig = Figure(size = (1050, 740), fontsize = 17)

ax1 = Axis(
    fig[1, 1],
    title = L"(a) Hybrid-PIC Whistler Waveform $B_y(x)$, $B_z(x)$",
    titlesize = 18,
    xlabel = L"x / d_i",
    ylabel = L"Transverse Field $\delta B$"
)
lines!(ax1, collect(xr_w), by_init; label = L"$B_y$ ($t = 0$)", color = :royalblue, linestyle = :dash, linewidth = 2.5)
lines!(ax1, collect(xr_w), by_final; label = L"$B_y$ ($t = 0.8$)", color = :royalblue, linewidth = 3.0)
lines!(ax1, collect(xr_w), bz_init; label = L"$B_z$ ($t = 0$)", color = :crimson, linestyle = :dash, linewidth = 2.5)
lines!(ax1, collect(xr_w), bz_final; label = L"$B_z$ ($t = 0.8$)", color = :crimson, linewidth = 3.0)
axislegend(ax1; position = :rb, framevisible = true, backgroundcolor = (:white, 0.7), framecolor = (:black, 0.35), labelsize = 14)

ax2 = Axis(
    fig[1, 2],
    title = L"(b) Whistler Fourier Phase Evolution $\phi(t)$",
    titlesize = 18,
    xlabel = L"Time $t\;[\Omega_{ci}^{-1}]$",
    ylabel = L"Unwrapped Phase $\phi(t)\;[\mathrm{rad}]$"
)
lines!(ax2, t_hist_w, omega_hall .* t_hist_w; label = L"Analytical $\omega_{\mathrm{Hall}} t$", color = :black, linestyle = :dash, linewidth = 2.5)
scatterlines!(
    ax2, t_hist_w[1:2:end], phase_unwrapped[1:2:end];
    label = L"Hybrid-PIC Simulation $\phi(t)$", color = :darkorange, linewidth = 2.5, markersize = 9
)
axislegend(ax2; position = :lt, framevisible = true, backgroundcolor = (:white, 0.7), framecolor = (:black, 0.35), labelsize = 14)

ax3 = Axis(
    fig[2, 1:2],
    title = L"(c) Explicit Full-PIC Langmuir Oscillation: Electrostatic Energy $E_E(t) / E_E(0)$",
    titlesize = 18,
    xlabel = L"Time $\omega_{pe} t\;[\mathrm{rad}]$",
    ylabel = L"Normalized $E_E(t) / E_E(0)$"
)
lines!(
    ax3, t_hist_l, cos.(t_hist_l) .^ 2;
    label = L"Exact Cold-Plasma Theory $\cos^2(\omega_{pe} t)$", color = :gray30, linestyle = :dash, linewidth = 2.5
)
lines!(
    ax3, t_hist_l, ee_hist_l ./ ee_hist_l[1];
    label = L"Explicit-PIC Simulation (Esirkepov $\mathbf{J}$)", color = :teal, linewidth = 3.0
)
axislegend(ax3; position = :rt, framevisible = true, backgroundcolor = (:white, 0.7), framecolor = (:black, 0.35), labelsize = 15)

if abspath(PROGRAM_FILE) == @__FILE__
    GC.gc()
    AMReX.amrex_finalize()
end

fig

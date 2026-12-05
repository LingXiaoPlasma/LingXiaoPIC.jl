# Scaled 2D Global Magnetosphere Benchmark (Implicit Full-PIC A/B Comparison)
#
# Compares four inner/outer boundary treatments on an unresolved-Debye-length
# (dx / lambda_De = 21.8, omega_pe * dt = 2.0, theta = 0.5, m_i / m_e = 25,
# R_mp / rho_ci ~ 2.86, M_A ~ 3.57, M_ms ~ 2.64) Fake-2D global magnetosphere
# under configurable IMF (southward default):
#   1. `naive`:       BODY_PBC_ABSORB + uncoupled outer injection + base ECSIM
#   2. `tier1`:       BODY_PBC_LOGICAL_SHEATH + BodyReservoirConfig + pair_couple_bc
#   3. `tier12`:      Tier 1 + BodyCollarConfig (tapered sigma_par & theta(r)) +
#                     checkerboard stabilizer (ratio_div_c2c)
#   4. `tier12_divE`:    Tier 1 + Tier 2 + GL-ECSIM divE cleaning (with collar mask_divE)
#   5. `m1_base`:        Tier 1 + Tier 2 (Mode 1 ECSIM baseline)
#   6. `m1_upwind`:      Tier 1 + Tier 2 + Mode 1 FLEKS Rusanov curl-upwind B
#   7. `m1_upwind_divE`: Tier 1 + Tier 2 + curl-upwind B + GL-ECSIM divE cleaning
#   8. `m2_cc`:          Tier 1 + Tier 2 + Mode 2 exact energy- and charge-conserving implicit PIC
#
# Note: Mode 1 uses a single-step (dt) linearized mass matrix M, so max_mode1_subcycles=1
# keeps M and the particle mover consistent across high-omega_ce*dt regions (RelSIM).
#
# Run standalone:
#   OMP_NUM_THREADS=1 julia --project=LingXiaoPIC.jl LingXiaoPIC.jl/examples/scaled_magnetosphere_implicit.jl

using AMReX
using LingXiaoPIC
using Printf
using Random
using Statistics
using LinearAlgebra

const FOUR_PI = 4.0 * π

function _particle_charge_and_kinematics(
        sp_i::PicParticles, sp_e::PicParticles,
        R_body::Float64, dx_val::Float64, m_e::Float64, T_sw::Float64;
        relativistic::Bool = false,
    )
    r_shell_hi = R_body + 3.0 * dx_val
    n_i = 0
    q_i_tot = 0.0
    AMReX.each_particle_tile(sp_i.pc, 0) do pti
        np = Int(AMReX.num_particles(pti))
        np == 0 && return
        idv = AMReX.idcpu_vec(pti)
        qpv = AMReX.real_vec(pti, iqp_)
        @inbounds for p in 1:np
            AMReX.is_valid_idcpu(idv[p]) || continue
            n_i += 1
            q_i_tot += qpv[p]
        end
    end

    n_e = 0
    q_e_tot = 0.0
    max_gamma_e = 1.0
    n_rel_e = 0
    w_shell = 0.0
    ke_w_shell = 0.0

    AMReX.each_particle_tile(sp_e.pc, 0) do pti
        np = Int(AMReX.num_particles(pti))
        np == 0 && return
        idv = AMReX.idcpu_vec(pti)
        pxv, pyv, _ = AMReX.pos_vecs(pti)
        qpv = AMReX.real_vec(pti, iqp_)
        upv = AMReX.real_vec(pti, iup_)
        vpv = AMReX.real_vec(pti, ivp_)
        wpv = AMReX.real_vec(pti, iwp_)
        @inbounds for p in 1:np
            AMReX.is_valid_idcpu(idv[p]) || continue
            n_e += 1
            qp = qpv[p]
            q_e_tot += qp
            u2 = upv[p] * upv[p] + vpv[p] * vpv[p] + wpv[p] * wpv[p]
            gam = sqrt(1.0 + u2)
            gam > max_gamma_e && (max_gamma_e = gam)
            (gam - 1.0) > 0.1 && (n_rel_e += 1)
            r = hypot(pxv[p], pyv[p])
            if R_body < r <= r_shell_hi
                w = abs(qp)
                ke = relativistic ? (m_e * u2 / (gam + 1.0)) : (0.5 * m_e * u2)
                w_shell += w
                ke_w_shell += w * ke
            end
        end
    end

    frac_net_Q = abs(q_i_tot) > 0.0 ? (q_i_tot + q_e_tot) / q_i_tot : 0.0
    mean_ke_e_shell_Tsw = w_shell > 0.0 ? (ke_w_shell / w_shell) / T_sw : 0.0
    frac_rel_e = n_e > 0 ? n_rel_e / n_e : 0.0
    return (
        n_i = n_i,
        n_e = n_e,
        frac_net_Q = frac_net_Q,
        max_gamma_e = max_gamma_e,
        mean_ke_e_shell_Tsw = mean_ke_e_shell_Tsw,
        frac_rel_e = frac_rel_e,
    )
end

function _compute_field_diagnostics(
        sim::ImplicitPICSimulation,
        center_rho_buf::AMReX.JlMultiFabAllocated,
        R_body::Float64,
        dx_val::Float64,
        n0::Float64,
        E_sw_z::Float64,
    )
    grid = sim.grid
    div_node_to_center!(sim.node_E[1], sim.center_div_E[1], inv_cell_size(grid, 0); is_fake_2d = true)
    average_node_to_center!(sim.node_net_charge[1], center_rho_buf; is_fake_2d = true)

    (xr_n, yr_n), rho_q = extract_level_grid_data(grid, sim.node_net_charge[1]; comp = 1)
    (_, _), ex = extract_level_grid_data(grid, sim.node_E[1]; comp = 1)
    (_, _), ey = extract_level_grid_data(grid, sim.node_E[1]; comp = 2)
    (_, _), ez = extract_level_grid_data(grid, sim.node_E[1]; comp = 3)

    b_tot_mf = lorentz_node_B(sim)[1]
    (_, _), bx = extract_level_grid_data(grid, b_tot_mf; comp = 1)
    (_, _), by = extract_level_grid_data(grid, b_tot_mf; comp = 2)
    (_, _), bz = extract_level_grid_data(grid, b_tot_mf; comp = 3)

    (xr_c, yr_c), div_e = extract_level_grid_data(grid, sim.center_div_E[1]; comp = 1)
    (_, _), rho_c = extract_level_grid_data(grid, center_rho_buf; comp = 1)

    r_shell_hi = R_body + 3.0 * dx_val
    nx_n, ny_n = size(rho_q)
    rho_shell_sq = 0.0
    rho_shell_max = 0.0
    n_shell = 0
    epar_shell_sq = 0.0
    epar_shell_max = 0.0

    rho_outer_sq = 0.0
    rho_outer_max = 0.0
    n_outer = 0

    epar_norm = zeros(Float64, nx_n, ny_n)

    inv_E_sw = 1.0 / abs(E_sw_z)
    @inbounds for j in 1:ny_n, i in 1:nx_n
        x = xr_n[i]
        y = yr_n[j]
        r = hypot(x, y)
        bmag = sqrt(bx[i, j]^2 + by[i, j]^2 + bz[i, j]^2)
        ep = bmag > 1.0e-12 ? (ex[i, j] * bx[i, j] + ey[i, j] * by[i, j] + ez[i, j] * bz[i, j]) / bmag : 0.0
        ep_n = ep * inv_E_sw
        epar_norm[i, j] = ep_n
        rq_n = rho_q[i, j] / n0
        arq_n = abs(rq_n)
        aep_n = abs(ep_n)

        if R_body < r <= r_shell_hi
            n_shell += 1
            rho_shell_sq += rq_n * rq_n
            arq_n > rho_shell_max && (rho_shell_max = arq_n)
            epar_shell_sq += ep_n * ep_n
            aep_n > epar_shell_max && (epar_shell_max = aep_n)
        elseif r > r_shell_hi
            n_outer += 1
            rho_outer_sq += rq_n * rq_n
            arq_n > rho_outer_max && (rho_outer_max = arq_n)
        end
    end

    r_gauss_lo = R_body + dx_val
    r_gauss_hi = R_body + 4.0 * dx_val
    nx_c, ny_c = size(div_e)
    gauss_sq = 0.0
    n_gauss = 0
    inv_4pi_n0 = 1.0 / (FOUR_PI * n0)
    @inbounds for j in 1:ny_c, i in 1:nx_c
        r = hypot(xr_c[i], yr_c[j])
        if r_gauss_lo <= r <= r_gauss_hi
            n_gauss += 1
            g = (div_e[i, j] - FOUR_PI * rho_c[i, j]) * inv_4pi_n0
            gauss_sq += g * g
        end
    end

    rms_rho_q_shell = n_shell > 0 ? sqrt(rho_shell_sq / n_shell) : 0.0
    rms_rho_q_outer = n_outer > 0 ? sqrt(rho_outer_sq / n_outer) : 0.0
    rms_Epar_shell = n_shell > 0 ? sqrt(epar_shell_sq / n_shell) : 0.0
    rms_gauss_shell = n_gauss > 0 ? sqrt(gauss_sq / n_gauss) : 0.0

    return (
        rms_rho_q_shell = rms_rho_q_shell,
        max_rho_q_shell = rho_shell_max,
        rms_rho_q_outer = rms_rho_q_outer,
        max_rho_q_outer = rho_outer_max,
        rms_gauss_shell = rms_gauss_shell,
        rms_Epar_shell = rms_Epar_shell,
        max_Epar_shell = epar_shell_max,
        xr_n = xr_n,
        yr_n = yr_n,
        rhoq_norm = rho_q ./ n0,
        epar_norm = epar_norm,
        bx = bx,
        by = by,
        bz = bz,
        ex = ex,
        ey = ey,
        ez = ez,
    )
end

function _write_snapshot_bin(
        path::String,
        sim::ImplicitPICSimulation,
        fdiag,
        n0::Float64,
        m_i::Float64,
        m_e::Float64,
        R_body::Float64,
        R_collar::Float64,
    )
    grid = sim.grid
    (_, _), ni_rho = extract_level_grid_data(grid, sim.node_plasma[1][1]; comp = iRho_)
    (_, _), ne_rho = extract_level_grid_data(grid, sim.node_plasma[2][1]; comp = iRho_)
    ni_norm = ni_rho ./ (m_i * n0)
    ne_norm = ne_rho ./ (m_e * n0)
    nx_n, ny_n = size(ni_norm)
    xr = fdiag.xr_n
    yr = fdiag.yr_n

    open(path, "w") do io
        write(
            io,
            Float64(nx_n), Float64(ny_n),
            Float64(first(xr)), Float64(last(xr)),
            Float64(first(yr)), Float64(last(yr)),
            R_body, R_collar,
        )
        write(io, Matrix{Float64}(ni_norm))
        write(io, Matrix{Float64}(ne_norm))
        write(io, Matrix{Float64}(fdiag.rhoq_norm))
        write(io, Matrix{Float64}(fdiag.epar_norm))
        write(io, Matrix{Float64}(fdiag.bx))
        write(io, Matrix{Float64}(fdiag.by))
        write(io, Matrix{Float64}(fdiag.bz))
        write(io, Matrix{Float64}(fdiag.ex))
        write(io, Matrix{Float64}(fdiag.ey))
        write(io, Matrix{Float64}(fdiag.ez))
    end
    return nothing
end

"""
    _shielded_delta_B(x, y, z, m_dip, B_imf_vec, r1, r2)

Initial perturbation field δB(t = 0) = ∇×((g(r) - 1) A_z ẑ) + B_imf such that
B_tot(0) = B0 + δB(0) is divergence-free everywhere, equals the unshielded 2D
line dipole + B_imf for r <= r1, and equals B_imf identically for r >= r2
(and thus on all outer BC_INFLOW faces), eliminating boundary-frozen dipole tilt.
"""
function _shielded_delta_B(x::Real, y::Real, z::Real, m_dip::Real, B_imf_vec, r1::Real, r2::Real)
    xf = Float64(x)
    yf = Float64(y)
    r = hypot(xf, yf)
    if r <= r1 || r < 1.0e-12
        return B_imf_vec
    end
    r2_inv = 1.0 / (r * r)
    r4_inv = r2_inv * r2_inv
    Az = Float64(m_dip) * xf * r2_inv
    b0x = -2.0 * Float64(m_dip) * xf * yf * r4_inv
    b0y = Float64(m_dip) * (xf * xf - yf * yf) * r4_inv
    if r >= r2
        w = -1.0
        dg_dr = 0.0
    else
        s = (r - r1) / (r2 - r1)
        g = 1.0 - s^3 * (10.0 - 15.0 * s + 6.0 * s^2)
        w = g - 1.0
        dg_dr = -30.0 * s^2 * (1.0 - s)^2 / (r2 - r1)
    end
    coeff = Az * dg_dr / r
    return (
        B_imf_vec[1] + w * b0x + coeff * yf,
        B_imf_vec[2] + w * b0y - coeff * xf,
        B_imf_vec[3],
    )
end

function run_magnetosphere_case(
        case_name::String;
        nsteps::Int = 480,
        diag_every::Int = 15,
        out_dir::String,
    )
    # Physical & dimensionless setup (c = 1, omega_pi = 1, d_i = 1)
    n0 = 1.0 / FOUR_PI
    m_i = 1.0
    m_e = 0.04 # m_i / m_e = 25 => omega_pe = 5.0, d_e = 0.2
    imf_sign = parse(Float64, get(ENV, "IMF_SIGN", "-1.0"))
    va_over_c = parse(Float64, get(ENV, "VA_OVER_C", "0.06"))
    B_imf = va_over_c
    B_imf_vec = (0.0, imf_sign * B_imf, 0.0)
    u_sw = 3.5 * va_over_c # M_A ~ 3.57, rho_{ci,sw} = 3.5 d_i
    E_sw_z = -imf_sign * u_sw * B_imf
    E_sw_vec = (0.0, 0.0, E_sw_z)
    beta_i = 0.25
    beta_e = 0.75 # beta_tot = 1.0, M_ms ~ 2.64
    T_i_sw = 0.5 * beta_i * B_imf^2
    T_e_sw = 0.5 * beta_e * B_imf^2
    vth_i = sqrt(T_i_sw / m_i)
    vth_e = sqrt(T_e_sw / m_e)

    R_body = 3.2
    R_collar = 5.6
    R_mp_init = 10.0
    m_dip = 400.0 * va_over_c
    dx_val = 0.8
    dt = 0.4 * (0.06 / va_over_c)

    use_rel = lowercase(get(ENV, "RELATIVISTIC", "false")) in ("1", "true", "yes")
    n_smooth_default = (startswith(case_name, "m1_") || case_name == "m2_cc") ? 2 : 4
    n_smooth_E = parse(Int, get(ENV, "N_SMOOTH_E", string(n_smooth_default)))

    gcfg = GridConfig(
        n_cells = (100, 80, 1),
        prob_lo = (-36.0, -32.0, -0.4),
        prob_hi = (44.0, 32.0, 0.4),
        is_periodic = (false, false, true),
        max_grid_size = 64,
        n_ghost = 2,
        use_body = true,
        body_center = (0.0, 0.0, 0.0),
        body_radius = R_body,
        body_field_bc = BODY_LINETIED,
    )
    grid = PICGrid(gcfg)

    sp_i_cfg = SpeciesConfig(
        name = "H+", charge = 1.0, mass = m_i, ppc = (4, 4, 1),
        density = n0 * m_i, u_bulk = (u_sw, 0.0, 0.0), u_th = (vth_i, vth_i, vth_i),
        quiet_start = true,
    )
    sp_e_cfg = SpeciesConfig(
        name = "e-", charge = -1.0, mass = m_e, ppc = (4, 4, 1),
        density = n0 * m_e, u_bulk = (u_sw, 0.0, 0.0), u_th = (vth_e, vth_e, vth_e),
        quiet_start = true,
    )
    species_cfgs = [sp_i_cfg, sp_e_cfg]

    b0_model = LineDipoleB0((0.0, 0.0), (0.0, -m_dip); r_min = 0.5 * R_body)

    fbc = FieldBCConfig(
        lo = (BC_INFLOW, BC_INFLOW, BC_PERIODIC),
        hi = (BC_OUTFLOW, BC_INFLOW, BC_PERIODIC),
        fixed_B_lo = (B_imf_vec, B_imf_vec, (0.0, 0.0, 0.0)),
        fixed_B_hi = ((0.0, 0.0, 0.0), B_imf_vec, (0.0, 0.0, 0.0)),
        fixed_E_lo = (E_sw_vec, E_sw_vec, (0.0, 0.0, 0.0)),
        fixed_E_hi = ((0.0, 0.0, 0.0), E_sw_vec, (0.0, 0.0, 0.0)),
        body_mode = BODY_LINETIED,
        B_body = (0.0, 0.0, 0.0),
    )

    is_m2_cc = (case_name == "m2_cc")
    use_upwind = (case_name == "m1_upwind" || case_name == "m1_upwind_divE")
    use_dive = (case_name == "tier12_divE" || case_name == "m1_upwind_divE") && !is_m2_cc
    is_tier1_or_2 = (case_name in ("tier1", "tier12", "tier12_divE", "m1_base", "m1_upwind", "m1_upwind_divE", "m2_cc"))
    is_tier2 = (case_name in ("tier12", "tier12_divE", "m1_base", "m1_upwind", "m1_upwind_divE", "m2_cc"))
    fixed_upwind_vel = use_upwind ? parse(Float64, get(ENV, "UPWIND_VEL", "0.25")) : 0.0

    pbc = ParticleBCConfig(
        lo = (PBC_INFLOW, PBC_INFLOW, PBC_PERIODIC),
        hi = (PBC_OUTFLOW, PBC_INFLOW, PBC_PERIODIC),
        absorb_at_body = !is_tier1_or_2,
        body_mode = is_tier1_or_2 ? BODY_PBC_LOGICAL_SHEATH : BODY_PBC_ABSORB,
        pair_couple_bc = is_tier1_or_2,
    )
    inflow_cfg = LingXiaoPIC.inflow_bc_from_species(species_cfgs, pbc)

    sheath_cfg = is_tier1_or_2 ? LogicalSheathConfig(
        n_theta = 1,
        n_phi = 24,
        reflected_bc = :specular,
        T_cold_e = 0.5 * T_e_sw,
        min_electrons_per_patch = 2,
        deposit_current = true,
    ) : nothing

    body_reservoir = is_tier1_or_2 ? BodyReservoirConfig(
        r_min = R_body,
        r_max = 4.8,
        taper_width = 0.8,
        n_floor = 0.35 * n0,
        T_ion = 0.5 * T_i_sw,
        T_elec = 0.5 * T_e_sw,
        ppc_target = 8,
        tau_neutralize = 4.0 * dt,
        tau_cool = 10.0 * dt,
        cool_species = :electrons,
        use_ExB_drift = true,
    ) : nothing

    body_collar = is_tier2 ? BodyCollarConfig(
        r_min = R_body,
        r_max = R_collar,
        taper_width = 1.6,
        sigma_par = 4.0 / (FOUR_PI * dt),
        sigma_perp = 0.0,
        taper_theta = !is_m2_cc,
        theta_inner = 1.0,
        deadbeat_cap = true,
        max_damping = 0.95,
        mask_divE = !is_m2_cc,
    ) : nothing

    icfg = ImplicitSolverConfig(
        theta = 0.5,
        tol = 1.0e-6,
        max_iter = 120,
        krylov_type = SOLVER_GMRES,
        precond_type = PRECOND_BLOCK_JACOBI,
        charge_conserving = is_m2_cc,
        nl_tol = parse(Float64, get(ENV, "NL_TOL", "2.0e-4")),
        nl_max_iter = parse(Int, get(ENV, "NL_MAX_ITER", "8")),
        anderson_m = 4,
        subcycle_cfl = 0.5,
        subcycle_wc_dt = is_m2_cc ? 2.0 : 0.5,
        relativistic = use_rel,
        pusher = use_rel ? PUSHER_HIGUERA_CARY : PUSHER_BORIS,
        smooth_E = (n_smooth_E > 0),
        n_smooth_E = n_smooth_E,
        coef_smooth_E = 0.5,
        correct_divE = use_dive,
        divE_solver = :gmres,
        divE_shift_mode = :mass_weighted,
        n_divE_iter = 2,
        divE_tol = 1.0e-4,
        divE_max_iter = 30,
        use_curl_upwind_B = use_upwind,
        fixed_upwind_vel = fixed_upwind_vel,
        ratio_div_c2c = (is_tier2 && !is_m2_cc) ? 0.1 : 0.0,
        max_mode1_subcycles = 1,
    )

    sim = ImplicitPICSimulation(
        grid, species_cfgs;
        solver_cfg = icfg,
        field_bc = fbc,
        part_bc = pbc,
        units = NormalizedUnits(),
        intrinsic_field = b0_model,
        inflow_cfg = inflow_cfg,
        bc_rng = MersenneTwister(202),
        sheath_cfg = sheath_cfg,
        body_reservoir = body_reservoir,
        body_collar = body_collar,
    )

    f_sw(x, y) = 0.5 * (1.0 + tanh((hypot(x, y) - R_mp_init) / 1.5))
    n_init_frac(x, y) = 0.35 + 0.65 * f_sw(x, y)
    density_fn_i(x, y, z) = n_init_frac(x, y) * n0 * m_i
    density_fn_e(x, y, z) = n_init_frac(x, y) * n0 * m_e
    u_bulk_fn(x, y, z) = (u_sw * f_sw(x, y), 0.0, 0.0)
    init_particles_maxwellian!(
        sim.species[1], grid;
        density_fn = density_fn_i, u_bulk_fn = u_bulk_fn, rng = MersenneTwister(101), random_pos = false,
    )
    init_particles_maxwellian!(
        sim.species[2], grid;
        density_fn = density_fn_e, u_bulk_fn = u_bulk_fn, rng = MersenneTwister(102), random_pos = false,
    )

    init_implicit_fields!(
        sim;
        B_fn = (x, y, z) -> _shielded_delta_B(x, y, z, m_dip, B_imf_vec, 6.5, 17.5),
        E_fn = (x, y, z) -> (0.0, 0.0, E_sw_z * f_sw(x, y)),
    )
    sum_implicit_species_moments!(sim)

    center_rho_buf = allocate_cell_mf(grid, 0, 1)
    csv_path = joinpath(out_dir, "timeseries_$(case_name).csv")
    snap_path = joinpath(out_dir, "snapshot_$(case_name).bin")

    rows = NamedTuple[]
    step_times = Float64[]
    failed_step = 0
    last_fdiag = nothing

    io_csv = open(csv_path, "w")
    println(
        io_csv,
        "step,t,N_i,N_e,frac_net_Q,rms_rho_q_shell,max_rho_q_shell,rms_rho_q_outer,max_rho_q_outer,rms_gauss_shell,rms_Epar_shell,max_Epar_shell,max_gamma_e,mean_ke_e_shell_Tsw,frac_rel_e,krylov_iters,krylov_rnorm,E_B,E_E,E_i,E_e,wall_s",
    )

    function _record!(step_idx::Int, wall_s::Float64)
        sum_implicit_species_moments!(sim)
        pdiag = _particle_charge_and_kinematics(
            sim.species[1], sim.species[2], R_body, dx_val, m_e, T_e_sw;
            relativistic = use_rel,
        )
        fdiag = _compute_field_diagnostics(sim, center_rho_buf, R_body, dx_val, n0, E_sw_z)
        last_fdiag = fdiag
        E_B = calc_B_energy(grid, sim.center_B)
        E_E = calc_E_energy(grid, sim.node_E)
        E_i = sim.species_energy[1]
        E_e = sim.species_energy[2]
        kit_val = is_m2_cc ? sim.last_nl_iters : sim.last_krylov_iters
        rnorm_val = is_m2_cc ? sim.last_nl_rnorm : sim.last_krylov_rnorm
        row = (
            step = step_idx,
            t = sim.time,
            N_i = pdiag.n_i,
            N_e = pdiag.n_e,
            frac_net_Q = pdiag.frac_net_Q,
            rms_rho_q_shell = fdiag.rms_rho_q_shell,
            max_rho_q_shell = fdiag.max_rho_q_shell,
            rms_rho_q_outer = fdiag.rms_rho_q_outer,
            max_rho_q_outer = fdiag.max_rho_q_outer,
            rms_gauss_shell = fdiag.rms_gauss_shell,
            rms_Epar_shell = fdiag.rms_Epar_shell,
            max_Epar_shell = fdiag.max_Epar_shell,
            max_gamma_e = pdiag.max_gamma_e,
            mean_ke_e_shell_Tsw = pdiag.mean_ke_e_shell_Tsw,
            frac_rel_e = pdiag.frac_rel_e,
            krylov_iters = kit_val,
            krylov_rnorm = rnorm_val,
            E_B = E_B,
            E_E = E_E,
            E_i = E_i,
            E_e = E_e,
            wall_s = wall_s,
        )
        push!(rows, row)
        @printf(
            io_csv,
            "%d,%.6f,%d,%d,%.8e,%.8e,%.8e,%.8e,%.8e,%.8e,%.8e,%.8e,%.8e,%.8e,%.8e,%d,%.8e,%.8e,%.8e,%.8e,%.8e,%.4f\n",
            row.step, row.t, row.N_i, row.N_e, row.frac_net_Q,
            row.rms_rho_q_shell, row.max_rho_q_shell,
            row.rms_rho_q_outer, row.max_rho_q_outer,
            row.rms_gauss_shell, row.rms_Epar_shell, row.max_Epar_shell,
            row.max_gamma_e, row.mean_ke_e_shell_Tsw, row.frac_rel_e,
            row.krylov_iters, row.krylov_rnorm, row.E_B, row.E_E, row.E_i, row.E_e, row.wall_s,
        )
        flush(io_csv)
        return row
    end

    r0 = _record!(0, 0.0)
    @printf(
        "[%s] step %3d (t=%.1f): rms_rq_sh=%.3e max_rq_sh=%.3e rms_Ep=%.3e max_gam=%.4f kit=%d\n",
        case_name, 0, r0.t, r0.rms_rho_q_shell, r0.max_rho_q_shell, r0.rms_Epar_shell, r0.max_gamma_e, r0.krylov_iters,
    )

    for s in 1:nsteps
        t0 = time()
        step_implicit_pic!(sim, dt)
        dt_wall = time() - t0
        push!(step_times, dt_wall)

        E_B_chk = calc_B_energy(grid, sim.center_B)
        E_E_chk = calc_E_energy(grid, sim.node_E)
        rnorm_chk = is_m2_cc ? sim.last_nl_rnorm : sim.last_krylov_rnorm
        if !isfinite(rnorm_chk) || !isfinite(E_B_chk) || !isfinite(E_E_chk)
            failed_step = s
            @printf("[%s] ABORTED at step %d: non-finite state detected (rnorm=%g, E_B=%g, E_E=%g)\n",
                case_name, s, rnorm_chk, E_B_chk, E_E_chk)
            break
        end

        if s % diag_every == 0 || s == nsteps
            rk = _record!(s, dt_wall)
            if s % 60 == 0 && last_fdiag !== nothing
                _write_snapshot_bin(snap_path, sim, last_fdiag, n0, m_i, m_e, R_body, R_collar)
            end
            if s % max(diag_every, 20) == 0 || s == nsteps
                @printf(
                    "[%s] step %3d (t=%.1f): rms_rq_sh=%.3e max_rq_sh=%.3e rms_Ep=%.3e max_gam=%.4f ke_sh=%.2f kit=%d (%.3fs)\n",
                    case_name, s, rk.t, rk.rms_rho_q_shell, rk.max_rho_q_shell, rk.rms_Epar_shell,
                    rk.max_gamma_e, rk.mean_ke_e_shell_Tsw, rk.krylov_iters, dt_wall,
                )
            end
        end
    end

    close(io_csv)
    if last_fdiag !== nothing
        _write_snapshot_bin(snap_path, sim, last_fdiag, n0, m_i, m_e, R_body, R_collar)
    end

    steady_s_per_step = length(step_times) > 1 ? mean(@view step_times[2:end]) : (isempty(step_times) ? 0.0 : step_times[1])
    total_wall = sum(step_times)

    summary = (
        case = case_name,
        failed_step = failed_step,
        completed_steps = length(step_times),
        steady_s_per_step = steady_s_per_step,
        total_wall = total_wall,
        init_max_rq_sh = r0.max_rho_q_shell,
        peak_rms_rq_sh = maximum(r -> r.rms_rho_q_shell, rows),
        peak_max_rq_sh = maximum(r -> r.max_rho_q_shell, rows),
        final_rms_rq_sh = rows[end].rms_rho_q_shell,
        final_max_rq_sh = rows[end].max_rho_q_shell,
        final_rms_gauss_sh = rows[end].rms_gauss_shell,
        final_rms_Epar_sh = rows[end].rms_Epar_shell,
        peak_max_gamma_e = maximum(r -> r.max_gamma_e, rows),
        final_max_gamma_e = rows[end].max_gamma_e,
        final_ke_e_sh_Tsw = rows[end].mean_ke_e_shell_Tsw,
        final_frac_net_Q = rows[end].frac_net_Q,
        mean_kit = mean(r -> Float64(r.krylov_iters), rows[min(2, end):end]),
    )
    return summary
end

function main()
    !AMReX.amrex_initialized() && AMReX.amrex_init(false)
    try
        cases_str = get(ENV, "CASES", "naive,tier1,tier12,tier12_divE")
        cases = filter(!isempty, strip.(split(cases_str, ",")))
        nsteps = parse(Int, get(ENV, "NSTEPS", "480"))
        diag_every = parse(Int, get(ENV, "DIAG_EVERY", "15"))
        out_dir = get(
            ENV,
            "OUT_DIR",
            "/home/hyzhou/.gemini/antigravity/brain/ae56eac3-8321-4fd7-8120-e77735b89742/scratch/magnetosphere",
        )
        mkpath(out_dir)

        va_over_c = parse(Float64, get(ENV, "VA_OVER_C", "0.06"))
        use_rel = lowercase(get(ENV, "RELATIVISTIC", "false")) in ("1", "true", "yes")
        n_smooth_env = get(ENV, "N_SMOOTH_E", "auto")
        dx_val = 0.8
        dt_val = 0.4 * (0.06 / va_over_c)
        lambda_de = sqrt(0.5 * 0.75 * va_over_c^2 / 0.04) / 5.0
        @printf("=== Scaled 2D Global Magnetosphere (Implicit Full-PIC) ===\n")
        @printf(
            "v_A/c = %.3f, dx/lambda_De = %.1f, omega_pe*dt = %.1f, theta = 0.5, rel = %s, n_smooth_E = %s, m_i/m_e = 25, nsteps = %d\n",
            va_over_c, dx_val / lambda_de, 5.0 * dt_val, string(use_rel), n_smooth_env, nsteps,
        )
        @printf("Output directory: %s\n\n", out_dir)

        summaries = NamedTuple[]
        for c in cases
            s = run_magnetosphere_case(String(c); nsteps = nsteps, diag_every = diag_every, out_dir = out_dir)
            push!(summaries, s)
            GC.gc()
        end

        println("\n=== Summary Table ===")
        @printf(
            "%-8s | %5s | %6s | %9s | %9s | %9s | %9s | %9s | %9s | %9s | %6s\n",
            "case", "steps", "s/step", "rms_rq_sh", "pk_rq_sh", "rms_gauss", "rms_Ep_sh", "pk_gam_e", "ke_sh/Tsw", "netQ_frac", "kit",
        )
        for s in summaries
            @printf(
                "%-8s | %5d | %6.3f | %9.3e | %9.3e | %9.3e | %9.3e | %9.4f | %9.3f | %+9.2e | %6.1f\n",
                s.case, s.completed_steps, s.steady_s_per_step,
                s.final_rms_rq_sh, s.peak_max_rq_sh, s.final_rms_gauss_sh,
                s.final_rms_Epar_sh, s.peak_max_gamma_e, s.final_ke_e_sh_Tsw,
                s.final_frac_net_Q, s.mean_kit,
            )
        end
    finally
        GC.gc()
        AMReX.amrex_finalize()
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end

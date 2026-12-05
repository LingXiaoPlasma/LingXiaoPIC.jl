# Scaled 2D Global Magnetosphere Benchmark (Hybrid-PIC Counterpart)
#
# Matches the dimensionless geometry, plasma beta, Mach numbers, shielded 2D line dipole,
# inner/outer boundary conditions, and binary snapshot schema of
# `scaled_magnetosphere_implicit.jl` using `HybridSimulation` (kinetic H+ ions with
# massless polytropic fluid electrons, Hall Ohm's law, and RK4 Faraday subcycling).
#
# Run standalone:
#   OMP_NUM_THREADS=1 julia --project=LingXiaoPIC.jl LingXiaoPIC.jl/examples/scaled_magnetosphere_hybrid.jl

using AMReX
using LingXiaoPIC
using Printf
using Random
using Statistics

const FOUR_PI = 4.0 * π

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

function _compute_hybrid_diagnostics(
        sim::HybridSimulation,
        R_body::Float64,
        dx_val::Float64,
        n0::Float64,
        m_i::Float64,
        E_sw_z::Float64,
    )
    grid = sim.grid
    (xr_n, yr_n), rho_m = extract_level_grid_data(grid, sim.node_plasma[1][1]; comp = iRho_)
    (_, _), rho_m_sm = extract_level_grid_data(grid, sim.node_plasma[2][1]; comp = iRho_)
    (_, _), ex = extract_level_grid_data(grid, sim.node_E[1]; comp = 1)
    (_, _), ey = extract_level_grid_data(grid, sim.node_E[1]; comp = 2)
    (_, _), ez = extract_level_grid_data(grid, sim.node_E[1]; comp = 3)

    b_tot_mf = lorentz_node_B(sim)[1]
    (_, _), bx = extract_level_grid_data(grid, b_tot_mf; comp = 1)
    (_, _), by = extract_level_grid_data(grid, b_tot_mf; comp = 2)
    (_, _), bz = extract_level_grid_data(grid, b_tot_mf; comp = 3)

    ni_norm = rho_m ./ (m_i * n0)
    ni_sm = rho_m_sm ./ (m_i * n0)
    ne_norm = copy(ni_norm)
    nx_n, ny_n = size(ni_norm)
    rhoq_norm = zeros(Float64, nx_n, ny_n)
    epar_norm = zeros(Float64, nx_n, ny_n)

    r_shell_hi = R_body + 3.0 * dx_val
    epar_shell_sq = 0.0
    epar_shell_max = 0.0
    n_shell = 0
    max_ni_norm = 0.0
    max_ni_sm = 0.0
    inv_E_sw = 1.0 / abs(E_sw_z)

    @inbounds for j in 1:ny_n, i in 1:nx_n
        r = hypot(xr_n[i], yr_n[j])
        bmag = sqrt(bx[i, j]^2 + by[i, j]^2 + bz[i, j]^2)
        ep = bmag > 1.0e-12 ? (ex[i, j] * bx[i, j] + ey[i, j] * by[i, j] + ez[i, j] * bz[i, j]) / bmag : 0.0
        ep_n = ep * inv_E_sw
        epar_norm[i, j] = ep_n
        if r > R_body
            ni_norm[i, j] > max_ni_norm && (max_ni_norm = ni_norm[i, j])
            ni_sm[i, j] > max_ni_sm && (max_ni_sm = ni_sm[i, j])
        end
        if R_body < r <= r_shell_hi
            n_shell += 1
            epar_shell_sq += ep_n * ep_n
            abs(ep_n) > epar_shell_max && (epar_shell_max = abs(ep_n))
        end
    end

    rms_Epar_shell = n_shell > 0 ? sqrt(epar_shell_sq / n_shell) : 0.0
    return (
        rms_Epar_shell = rms_Epar_shell,
        max_Epar_shell = epar_shell_max,
        max_ni_norm = max_ni_norm,
        max_ni_sm = max_ni_sm,
        xr_n = xr_n,
        yr_n = yr_n,
        ni_norm = ni_norm,
        ne_norm = ne_norm,
        rhoq_norm = rhoq_norm,
        epar_norm = epar_norm,
        bx = bx,
        by = by,
        bz = bz,
        ex = ex,
        ey = ey,
        ez = ez,
    )
end

function _write_hybrid_snapshot_bin(
        path::String,
        fdiag,
        R_body::Float64,
        R_collar::Float64,
    )
    nx_n, ny_n = size(fdiag.ni_norm)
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
        write(io, Matrix{Float64}(fdiag.ni_norm))
        write(io, Matrix{Float64}(fdiag.ne_norm))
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

function run_magnetosphere_hybrid(;
        nsteps::Int = 480,
        diag_every::Int = 15,
        out_dir::String,
    )
    case_tag = get(ENV, "CASE_TAG", "hybrid")
    n0 = 1.0 / FOUR_PI
    m_i = 1.0
    imf_sign = parse(Float64, get(ENV, "IMF_SIGN", "-1.0"))
    va_over_c = parse(Float64, get(ENV, "VA_OVER_C", "0.06"))
    B_imf = va_over_c
    B_imf_vec = (0.0, imf_sign * B_imf, 0.0)
    u_sw = 3.5 * va_over_c
    E_sw_z = -imf_sign * u_sw * B_imf
    E_sw_vec = (0.0, 0.0, E_sw_z)
    beta_i = parse(Float64, get(ENV, "BETA_I", "0.25"))
    beta_e = parse(Float64, get(ENV, "BETA_E", "0.75"))
    T_i_sw = 0.5 * beta_i * B_imf^2
    T_e_sw = 0.5 * beta_e * B_imf^2
    vth_i = sqrt(T_i_sw / m_i)

    R_mp_init = parse(Float64, get(ENV, "R_MP", "10.0"))
    scale = R_mp_init / 10.0
    R_body = 3.2 * scale
    R_collar = 5.6 * scale
    m_dip = 400.0 * scale * scale * va_over_c
    r_shield_1 = 6.5 * scale
    r_shield_2 = 17.5 * scale
    tanh_width = 1.5 * scale

    dx_val = parse(Float64, get(ENV, "DX", "0.8"))
    dt = parse(Float64, get(ENV, "DT", string(0.4 * (0.06 / va_over_c))))
    x_lo = parse(Float64, get(ENV, "X_LO", string(-36.0 * scale)))
    x_hi = parse(Float64, get(ENV, "X_HI", string(44.0 * scale)))
    y_half = parse(Float64, get(ENV, "Y_HALF", string(32.0 * scale)))
    nx = round(Int, (x_hi - x_lo) / dx_val)
    ny = round(Int, (2.0 * y_half) / dx_val)
    n_subcycle = parse(Int, get(ENV, "N_SUBCYCLE", "10"))

    ppc_n = parse(Int, get(ENV, "PPC", "8"))
    shape_order = parse(Int, get(ENV, "SHAPE_ORDER", "2"))
    use_pc = lowercase(get(ENV, "USE_PC", "true")) in ("1", "true", "yes")
    n_smooth_m = parse(Int, get(ENV, "N_SMOOTH_M", "1"))
    coef_smooth_m = parse(Float64, get(ENV, "COEF_SMOOTH_M", "0.3"))
    smooth_e = lowercase(get(ENV, "SMOOTH_E", "false")) in ("1", "true", "yes")
    n_smooth_e = parse(Int, get(ENV, "N_SMOOTH_E", "0"))
    upwind_theta = parse(Float64, get(ENV, "UPWIND_THETA", "1.5"))
    eta_res = parse(Float64, get(ENV, "ETA_RES", "0.0"))
    rho_min_frac = parse(Float64, get(ENV, "RHO_MIN_FRAC", "0.10"))
    use_pe_eq = lowercase(get(ENV, "USE_PE_EQ", "false")) in ("1", "true", "yes")
    electron_gamma = parse(Float64, get(ENV, "ELECTRON_GAMMA", string(5.0 / 3.0)))
    snap_every = parse(Int, get(ENV, "SNAP_EVERY", "0"))

    gcfg = GridConfig(
        n_cells = (nx, ny, 1),
        prob_lo = (x_lo, -y_half, -0.5 * dx_val),
        prob_hi = (x_hi, y_half, 0.5 * dx_val),
        is_periodic = (false, false, true),
        max_grid_size = 64,
        n_ghost = max(2, shape_order),
        use_body = true,
        body_center = (0.0, 0.0, 0.0),
        body_radius = R_body,
        body_field_bc = BODY_LINETIED,
    )
    grid = PICGrid(gcfg)

    sp_i_cfg = SpeciesConfig(
        name = "H+", charge = 1.0, mass = m_i, ppc = (ppc_n, ppc_n, 1),
        density = n0 * m_i, u_bulk = (u_sw, 0.0, 0.0), u_th = (vth_i, vth_i, vth_i),
        quiet_start = true,
    )
    species_cfgs = [sp_i_cfg]

    b0_model = LineDipoleB0((0.0, 0.0), (0.0, -m_dip); r_min = 0.5 * R_body)

    y_bc_mode = lowercase(get(ENV, "Y_BC", "open"))
    fbc_y, pbc_y = if y_bc_mode == "open"
        (BC_OUTFLOW, PBC_OPEN)
    elseif y_bc_mode == "outflow"
        (BC_OUTFLOW, PBC_OUTFLOW)
    elseif y_bc_mode == "inflow"
        (BC_INFLOW, PBC_INFLOW)
    else
        throw(ArgumentError("Unsupported Y_BC=$y_bc_mode (expected open, outflow, or inflow)"))
    end

    fbc = FieldBCConfig(
        lo = (BC_INFLOW, fbc_y, BC_PERIODIC),
        hi = (BC_OUTFLOW, fbc_y, BC_PERIODIC),
        fixed_B_lo = (B_imf_vec, fbc_y == BC_INFLOW ? B_imf_vec : (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        fixed_B_hi = ((0.0, 0.0, 0.0), fbc_y == BC_INFLOW ? B_imf_vec : (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        fixed_E_lo = (E_sw_vec, fbc_y == BC_INFLOW ? E_sw_vec : (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        fixed_E_hi = ((0.0, 0.0, 0.0), fbc_y == BC_INFLOW ? E_sw_vec : (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        body_mode = BODY_LINETIED,
        B_body = (0.0, 0.0, 0.0),
    )

    pbc = ParticleBCConfig(
        lo = (PBC_INFLOW, pbc_y, PBC_PERIODIC),
        hi = (PBC_OUTFLOW, pbc_y, PBC_PERIODIC),
        absorb_at_body = true,
    )
    inflow_cfg = LingXiaoPIC.inflow_bc_from_species(species_cfgs, pbc)

    body_reservoir = BodyReservoirConfig(
        r_min = R_body,
        r_max = 4.8 * scale,
        taper_width = 0.8 * scale,
        n_floor = 0.35 * n0,
        T_ion = 0.5 * T_i_sw,
        T_elec = 0.5 * T_e_sw,
        ppc_target = max(8, 2 * ppc_n),
        tau_neutralize = 0.0,
        use_ExB_drift = true,
    )

    hcfg = HybridSolverConfig(
        use_rk4 = true,
        n_subcycle = n_subcycle,
        auto_subcycle = true,
        use_predictor_corrector = use_pc,
        use_hall = true,
        electron_temperature = T_e_sw,
        electron_density0 = n0,
        electron_gamma = electron_gamma,
        use_electron_pressure_eq = use_pe_eq,
        rho_min_ohm = rho_min_frac * n0,
        use_upwind = true,
        upwind_limiter_theta = upwind_theta,
        smooth_moments = (n_smooth_m > 0),
        n_smooth_moments = n_smooth_m,
        coef_smooth_moments = coef_smooth_m,
        smooth_E = (smooth_e && n_smooth_e > 0),
        n_smooth_E = n_smooth_e,
        eta_resistivity = eta_res,
        eta_hyper = 0.0,
        shape_order = shape_order,
    )

    sim = HybridSimulation(
        grid, species_cfgs;
        solver_cfg = hcfg,
        field_bc = fbc,
        part_bc = pbc,
        units = NormalizedUnits(),
        intrinsic_field = b0_model,
        inflow_cfg = inflow_cfg,
        bc_rng = MersenneTwister(202),
        body_reservoir = body_reservoir,
    )

    f_sw(x, y) = 0.5 * (1.0 + tanh((hypot(x, y) - R_mp_init) / tanh_width))
    n_init_frac(x, y) = 0.35 + 0.65 * f_sw(x, y)
    density_fn_i(x, y, z) = n_init_frac(x, y) * n0 * m_i
    u_bulk_fn(x, y, z) = (u_sw * f_sw(x, y), 0.0, 0.0)
    init_particles_maxwellian!(
        sim.species[1], grid;
        density_fn = density_fn_i, u_bulk_fn = u_bulk_fn, rng = MersenneTwister(101), random_pos = false,
    )

    init_hybrid_fields!(
        sim;
        B_fn = (x, y, z) -> _shielded_delta_B(x, y, z, m_dip, B_imf_vec, r_shield_1, r_shield_2),
        E_fn = (x, y, z) -> (0.0, 0.0, E_sw_z * f_sw(x, y)),
    )

    csv_path = joinpath(out_dir, "timeseries_$(case_tag).csv")
    snap_path = joinpath(out_dir, "snapshot_$(case_tag).bin")
    frame_dir = snap_every > 0 ? joinpath(out_dir, "frames_$(case_tag)") : ""
    snap_every > 0 && mkpath(frame_dir)
    rows = NamedTuple[]
    step_times = Float64[]
    failed_step = 0
    last_fdiag = nothing

    io_csv = open(csv_path, "w")
    println(io_csv, "step,t,N_i,rms_Epar_shell,max_Epar_shell,max_ni_norm,n_sub_auto,E_B,E_i,wall_s,max_ni_sm")

    function _record!(step_idx::Int, wall_s::Float64)
        sum_all_species_moments!(sim)
        fdiag = _compute_hybrid_diagnostics(sim, R_body, dx_val, n0, m_i, E_sw_z)
        last_fdiag = fdiag
        n_i = Int(AMReX.total_number_of_particles(sim.species[1].pc))
        _, n_auto = calc_hybrid_dt_and_subcycle(sim; dt_override = dt)
        n_sub_used = max(hcfg.n_subcycle, n_auto)
        E_B = calc_B_energy(grid, sim.center_B)
        E_i = sim.species_energy[1]
        row = (
            step = step_idx,
            t = sim.time,
            N_i = n_i,
            rms_Epar_shell = fdiag.rms_Epar_shell,
            max_Epar_shell = fdiag.max_Epar_shell,
            max_ni_norm = fdiag.max_ni_norm,
            n_sub_auto = n_sub_used,
            E_B = E_B,
            E_i = E_i,
            wall_s = wall_s,
            max_ni_sm = fdiag.max_ni_sm,
        )
        push!(rows, row)
        @printf(
            io_csv,
            "%d,%.6f,%d,%.8e,%.8e,%.8e,%d,%.8e,%.8e,%.4f,%.8e\n",
            row.step, row.t, row.N_i, row.rms_Epar_shell, row.max_Epar_shell,
            row.max_ni_norm, row.n_sub_auto, row.E_B, row.E_i, row.wall_s, row.max_ni_sm,
        )
        flush(io_csv)
        return row
    end

    r0 = _record!(0, 0.0)
    if snap_every > 0
        _write_hybrid_snapshot_bin(joinpath(frame_dir, @sprintf("snap_%04d.bin", 0)), last_fdiag, R_body, R_collar)
    end
    @printf(
        "[%s] step %3d (t=%.1f): N_i=%d max_ni=%.2f(sm=%.2f) rms_Ep=%.3e n_sub=%d\n",
        case_tag, 0, r0.t, r0.N_i, r0.max_ni_norm, r0.max_ni_sm, r0.rms_Epar_shell, r0.n_sub_auto,
    )
    flush(stdout)

    for s in 1:nsteps
        t0 = time()
        step_hybrid!(sim, dt)
        dt_wall = time() - t0
        push!(step_times, dt_wall)

        E_B_chk = calc_B_energy(grid, sim.center_B)
        (_, _), bx_chk = extract_level_grid_data(grid, lorentz_node_B(sim)[1]; comp = 1)
        max_bx_chk = maximum(abs, bx_chk)
        if !isfinite(E_B_chk) || !isfinite(max_bx_chk)
            failed_step = s
            @printf("[%s] ABORTED at step %d: non-finite state (E_B=%g, max|Bx|=%g)\n",
                case_tag, s, E_B_chk, max_bx_chk)
            break
        end

        do_diag = (s % diag_every == 0 || s == nsteps)
        do_snap = (snap_every > 0 && (s % snap_every == 0 || s == nsteps))
        if do_diag
            rk = _record!(s, dt_wall)
            if s % max(diag_every, 20) == 0 || s == nsteps
                @printf(
                    "[%s] step %3d (t=%.1f): N_i=%d max_ni=%.2f(sm=%.2f) rms_Ep=%.3e n_sub=%d (%.3fs)\n",
                    case_tag, s, rk.t, rk.N_i, rk.max_ni_norm, rk.max_ni_sm, rk.rms_Epar_shell, rk.n_sub_auto, dt_wall,
                )
                flush(stdout)
            end
        elseif do_snap
            sum_all_species_moments!(sim)
            last_fdiag = _compute_hybrid_diagnostics(sim, R_body, dx_val, n0, m_i, E_sw_z)
        end
        if do_snap
            _write_hybrid_snapshot_bin(joinpath(frame_dir, @sprintf("snap_%04d.bin", s)), last_fdiag, R_body, R_collar)
        end
    end

    close(io_csv)
    if last_fdiag !== nothing
        _write_hybrid_snapshot_bin(snap_path, last_fdiag, R_body, R_collar)
    end

    steady_s = length(step_times) > 1 ? mean(@view step_times[2:end]) : (isempty(step_times) ? 0.0 : step_times[1])
    @printf(
        "\n=== Hybrid Summary (%s) ===\nsteps=%d failed_step=%d steady=%.3fs/step total=%.1fs max_ni=%.2f(sm=%.2f) final_rms_Ep=%.3e max_nsub=%d\n",
        case_tag, length(step_times), failed_step, steady_s, sum(step_times),
        rows[end].max_ni_norm, rows[end].max_ni_sm, rows[end].rms_Epar_shell, maximum(r -> r.n_sub_auto, rows),
    )
    return nothing
end

function main()
    !AMReX.amrex_initialized() && AMReX.amrex_init(false)
    try
        nsteps = parse(Int, get(ENV, "NSTEPS", "480"))
        diag_every = parse(Int, get(ENV, "DIAG_EVERY", "15"))
        out_dir = get(
            ENV,
            "OUT_DIR",
            "/home/hyzhou/.gemini/antigravity/brain/9c24b2b6-63fa-4280-a5dd-a70a11438190/scratch/hybrid_improved",
        )
        mkpath(out_dir)

        va_over_c = parse(Float64, get(ENV, "VA_OVER_C", "0.06"))
        beta_i = parse(Float64, get(ENV, "BETA_I", "0.25"))
        beta_e = parse(Float64, get(ENV, "BETA_E", "0.75"))
        ppc_n = parse(Int, get(ENV, "PPC", "8"))
        shape_order = parse(Int, get(ENV, "SHAPE_ORDER", "2"))
        use_pc = lowercase(get(ENV, "USE_PC", "true")) in ("1", "true", "yes")
        n_smooth_m = parse(Int, get(ENV, "N_SMOOTH_M", "1"))
        coef_smooth_m = parse(Float64, get(ENV, "COEF_SMOOTH_M", "0.3"))
        smooth_e = lowercase(get(ENV, "SMOOTH_E", "false")) in ("1", "true", "yes")
        n_smooth_e = parse(Int, get(ENV, "N_SMOOTH_E", "0"))
        upwind_theta = parse(Float64, get(ENV, "UPWIND_THETA", "1.5"))
        eta_res = parse(Float64, get(ENV, "ETA_RES", "0.0"))
        use_pe_eq = lowercase(get(ENV, "USE_PE_EQ", "false")) in ("1", "true", "yes")
        electron_gamma = parse(Float64, get(ENV, "ELECTRON_GAMMA", string(5.0 / 3.0)))
        snap_every = parse(Int, get(ENV, "SNAP_EVERY", "0"))
        r_mp = parse(Float64, get(ENV, "R_MP", "10.0"))
        dx_val = parse(Float64, get(ENV, "DX", "0.8"))
        dt = parse(Float64, get(ENV, "DT", string(0.4 * (0.06 / va_over_c))))
        n_subcycle = parse(Int, get(ENV, "N_SUBCYCLE", "10"))
        y_bc_mode = lowercase(get(ENV, "Y_BC", "open"))
        @printf("=== Scaled 2D Global Magnetosphere (Hybrid-PIC) ===\n")
        @printf(
            "R_mp=%.1f, dx=%.2f, dt=%.3f, n_sub=%d, y_bc=%s, v_A/c=%.3f, beta_i=%.2f, beta_e=%.2f, ppc=%dx%d, shape=%d, pc=%s, sm_m=%d(%.2f), sm_E=%s(%d), up_th=%.1f, eta=%.4f, gamma_e=%.3f, pe_eq=%s, nsteps=%d, snap_every=%d\n",
            r_mp, dx_val, dt, n_subcycle, y_bc_mode, va_over_c, beta_i, beta_e, ppc_n, ppc_n, shape_order, string(use_pc),
            n_smooth_m, coef_smooth_m, string(smooth_e), n_smooth_e, upwind_theta, eta_res, electron_gamma, string(use_pe_eq), nsteps, snap_every,
        )
        @printf("Output directory: %s\n\n", out_dir)

        run_magnetosphere_hybrid(; nsteps = nsteps, diag_every = diag_every, out_dir = out_dir)
    finally
        GC.gc()
        AMReX.amrex_finalize()
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end

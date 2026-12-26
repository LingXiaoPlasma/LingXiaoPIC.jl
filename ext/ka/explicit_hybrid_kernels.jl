# GPU KernelAbstractions ports for ExplicitPICSimulation and HybridSimulation.

# ---------------------------------------------------------------------------
# Explicit PIC Helpers
# ---------------------------------------------------------------------------

@kernel function _fill_mf_fn_kernel!(
        d_mf, @Const(plo::NTuple{3, Float64}), @Const(dx::NTuple{3, Float64}),
        @Const(off::Float64), @Const(is_fake_2d::Bool), fn,
        @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    )
    lin = @index(Global, Linear)
    if lin <= mx * my * mz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        em = @inbounds d_mf[fab_idx]
        if tx0 < Int(em.valid_dims[1]) && ty0 < Int(em.valid_dims[2]) && tz0 < Int(em.valid_dims[3])
            i = Int(em.valid_lo[1]) + tx0
            j = Int(em.valid_lo[2]) + ty0
            k = Int(em.valid_lo[3]) + tz0
            x = plo[1] + (i + off) * dx[1]
            y = plo[2] + (j + off) * dx[2]
            z = is_fake_2d ? 0.0 : (plo[3] + (k + off) * dx[3])
            f = fn(x, y, z)
            arr = em.arr
            @inbounds begin
                arr[i, j, k, 1] = f[1]
                if length(f) >= 2
                    arr[i, j, k, 2] = f[2]
                end
                if length(f) >= 3
                    arr[i, j, k, 3] = f[3]
                end
            end
        end
    end
end

function LP._gpu_fill_mf_fn!(
        mf::AMReX.JlMultiFab, plo::NTuple{3, Float64}, dx::NTuple{3, Float64},
        off::Float64, is_fake_2d::Bool, fn::F,
    )::Nothing where {F}
    _with_ext_stream(; sync_on_exit = true) do
        if isbitstype(F)
            d_mf = _get_desc(mf)
            backend = KA.get_backend(d_mf.entries)
            mx = Int(d_mf.max_valid_dims[1]); my = Int(d_mf.max_valid_dims[2]); mz = Int(d_mf.max_valid_dims[3])
            _launch_3d!(
                _fill_mf_fn_kernel!, backend, mx, my, mz, d_mf.n_fabs,
                d_mf, plo, dx, off, is_fake_2d, fn, mx, my, mz, d_mf.n_fabs,
            )
        else
            pinned = AMReX.pinned_multifab(mf)
            AMReX.each_fab(pinned; tiling = false) do _, vbx, arr
                rx, ry, rz = AMReX.bounds(vbx)
                @inbounds for k in rz, j in ry, i in rx
                    x = plo[1] + (i + off) * dx[1]
                    y = plo[2] + (j + off) * dx[2]
                    z = is_fake_2d ? 0.0 : (plo[3] + (k + off) * dx[3])
                    f = fn(x, y, z)
                    arr[i, j, k, 1] = f[1]; arr[i, j, k, 2] = f[2]; arr[i, j, k, 3] = f[3]
                end
            end
            AMReX.copy_mf_to_device!(mf, pinned; nghost = 0, sync = true)
        end
    end
    return nothing
end

@kernel function _zero_body_interior_3c_kernel!(
        d_j, d_ns, @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    )
    lin = @index(Global, Linear)
    if lin <= mx * my * mz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        ej = @inbounds d_j[fab_idx]
        ens = @inbounds d_ns[fab_idx]
        if tx0 < Int(ej.valid_dims[1]) && ty0 < Int(ej.valid_dims[2]) && tz0 < Int(ej.valid_dims[3])
            i = Int(ej.valid_lo[1]) + tx0
            j = Int(ej.valid_lo[2]) + ty0
            k = Int(ej.valid_lo[3]) + tz0
            @inbounds if Bit.is_body_interior(ens.arr[i, j, k, 1])
                z0 = zero(eltype(ej.arr))
                ej.arr[i, j, k, 1] = z0
                ej.arr[i, j, k, 2] = z0
                ej.arr[i, j, k, 3] = z0
            end
        end
    end
end

function LP._gpu_finalize_explicit_current!(sim::LP.ExplicitPICSimulation)::Nothing
    grid = sim.grid
    cfg = sim.solver_cfg
    _with_ext_stream(; sync_on_exit = true) do
        backend = _grid_backend(grid)
        for lev in 0:(LP.n_levels(grid) - 1)
            geom = LP.geometry(grid, lev)
            J = sim.node_J[lev + 1]
            if cfg.smooth_current
                for _ in 1:cfg.n_smooth
                    LP.smooth_multifab!(
                        J, sim.smooth_scratch3[lev + 1], geom; coef = cfg.smooth_coef,
                        is_fake_2d = grid.is_fake_2d, ndim = grid.ndim,
                    )
                end
            end
            if grid.config.use_body
                d_j = _get_desc(J)
                d_ns = _get_desc(grid.node_status[lev + 1])
                mx = Int(d_j.max_valid_dims[1]); my = Int(d_j.max_valid_dims[2]); mz = Int(d_j.max_valid_dims[3])
                _launch_3d!(
                    _zero_body_interior_3c_kernel!, backend, mx, my, mz, d_j.n_fabs,
                    d_j, d_ns, mx, my, mz, d_j.n_fabs,
                )
            end
            AMReX.fill_boundary!(J, geom)
            LP.apply_fake2d_k_clamp!(J, grid.is_fake_2d)
        end
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Hybrid PIC Solver Kernels
# ---------------------------------------------------------------------------

function LP._gpu_populate_regional_dissipation!(
        node_eta_map, node_eta_hyper_map, grid::LP.PICGrid, regional_dissipation,
    )::Nothing
    isempty(regional_dissipation) && return nothing
    has_eta = !isempty(node_eta_map)
    has_etah = !isempty(node_eta_hyper_map)
    (has_eta || has_etah) || return nothing
    _with_ext_stream(; sync_on_exit = true) do
        for lev in 0:(LP.n_levels(grid) - 1)
            plo = LP.prob_lo(grid, lev)
            dx = LP.cell_size(grid, lev)
            eta_mf = has_eta ? node_eta_map[lev + 1] : nothing
            etah_mf = has_etah ? node_eta_hyper_map[lev + 1] : nothing
            p_eta = eta_mf === nothing ? nothing : AMReX.pinned_multifab(eta_mf)
            p_etah = etah_mf === nothing ? nothing : AMReX.pinned_multifab(etah_mf)
            p_eta !== nothing && AMReX.copy_mf_to_host!(p_eta, eta_mf; nghost = -1, sync = false)
            p_etah !== nothing && AMReX.copy_mf_to_host!(p_etah, etah_mf; nghost = -1, sync = false)
            AMReX.sync_julia_stream!()
            for rd in regional_dissipation
                LP._add_regional_dissipation_mf!(
                    p_eta, p_etah, plo, dx, grid.is_fake_2d,
                    rd.shape, rd.eta, rd.eta_hyper,
                )
            end
            p_eta !== nothing && AMReX.copy_mf_to_device!(eta_mf, p_eta; nghost = -1, sync = false)
            p_etah !== nothing && AMReX.copy_mf_to_device!(etah_mf, p_etah; nghost = -1, sync = false)
            AMReX.sync_julia_stream!()
        end
    end
    return nothing
end

function LP._gpu_init_hybrid_fields!(sim::LP.HybridSimulation, B_fn::FB, E_fn::FE)::Nothing where {FB, FE}
    grid = sim.grid
    nlev = LP.n_levels(grid)
    _with_ext_stream(; sync_on_exit = true) do
        for lev in 0:(nlev - 1)
            plo = LP.prob_lo(grid, lev)
            dx = LP.cell_size(grid, lev)
            cB = sim.center_B[lev + 1]
            LP._fill_mf_fn!(cB, plo, dx, 0.5, grid.is_fake_2d, B_fn)
            LP._apply_sim_center_B_bc!(sim, lev, cB; time = sim.time)
            LP.average_center_to_node!(cB, sim.node_B[lev + 1]; is_fake_2d = grid.is_fake_2d)
            LP._apply_sim_node_B_bc!(sim, lev, sim.node_B[lev + 1]; time = sim.time)
        end

        LP.sum_all_species_moments!(sim)
        LP.save_current_moments_to_prev!(sim)

        if sim.solver_cfg.use_electron_pressure_eq
            LP.init_electron_pressure!(sim)
        end
        LP.compute_ambipolar_E!(sim)

        for lev in 0:(nlev - 1)
            if E_fn !== nothing
                plo = LP.prob_lo(grid, lev)
                dx = LP.cell_size(grid, lev)
                nE = sim.node_E[lev + 1]
                LP._fill_mf_fn!(nE, plo, dx, 0.0, grid.is_fake_2d, E_fn)
                LP._apply_sim_node_E_bc!(sim, lev, nE; time = sim.time)
            else
                LP.assemble_ohm_E!(sim, sim.center_B[lev + 1], sim.node_E[lev + 1], lev, 0.0, true; time = sim.time)
            end
        end
    end
    return nothing
end

@kernel function _polytropic_pe_kernel!(
        d_pe, @Const(p0::FT), @Const(inv_rho0::FT),
        @Const(gamma::FT), @Const(te::FT),
        @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    ) where {FT <: AbstractFloat}
    lin = @index(Global, Linear)
    if lin <= mx * my * mz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        ep = @inbounds d_pe[fab_idx]
        if tx0 < Int(ep.valid_dims[1]) && ty0 < Int(ep.valid_dims[2]) && tz0 < Int(ep.valid_dims[3])
            i = Int(ep.valid_lo[1]) + tx0
            j = Int(ep.valid_lo[2]) + ty0
            k = Int(ep.valid_lo[3]) + tz0
            arr = ep.arr
            @inbounds arr[i, j, k, 1] = LP.polytropic_closure(arr[i, j, k, 1], p0, inv_rho0, gamma, te)
        end
    end
end

function LP._gpu_init_electron_pressure!(sim::LP.HybridSimulation)::Nothing
    isempty(sim.center_Pe_state) && return nothing
    grid = sim.grid
    cfg = sim.solver_cfg
    nlev = LP.n_levels(grid)
    itot = length(sim.species) + 1
    p0 = cfg.electron_density0 * cfg.electron_temperature
    inv_rho0 = cfg.electron_density0 > 0.0 ? (1.0 / cfg.electron_density0) : 0.0
    _with_ext_stream(; sync_on_exit = true) do
        backend = _grid_backend(grid)
        for lev in 0:(nlev - 1)
            AMReX.copy!(sim.node_rho_temp[lev + 1], sim.node_plasma[itot][lev + 1], 0, 0, 1, Int(AMReX.n_grow(sim.node_rho_temp[lev + 1])))
            LP.average_node_to_center!(sim.node_rho_temp[lev + 1], sim.center_Pe_state[lev + 1]; is_fake_2d = grid.is_fake_2d)
            d_pe = _get_desc(sim.center_Pe_state[lev + 1])
            mx = Int(d_pe.max_valid_dims[1]); my = Int(d_pe.max_valid_dims[2]); mz = Int(d_pe.max_valid_dims[3])
            _launch_3d!(
                _polytropic_pe_kernel!, backend, mx, my, mz, d_pe.n_fabs,
                d_pe, _FT(p0), _FT(inv_rho0), _FT(cfg.electron_gamma), _FT(cfg.electron_temperature), mx, my, mz, d_pe.n_fabs,
            )
            LP.apply_pe_zero_gradient_bc!(grid, lev, sim.center_Pe_state[lev + 1])
        end
    end
    return nothing
end

@kernel function _scale_ambipolar_E_kernel!(
        d_e, d_m, @Const(rho_min::FT),
        @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    ) where {FT <: AbstractFloat}
    lin = @index(Global, Linear)
    if lin <= mx * my * mz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        ee = @inbounds d_e[fab_idx]
        em = @inbounds d_m[fab_idx]
        if tx0 < Int(ee.valid_dims[1]) && ty0 < Int(ee.valid_dims[2]) && tz0 < Int(ee.valid_dims[3])
            i = Int(ee.valid_lo[1]) + tx0
            j = Int(ee.valid_lo[2]) + ty0
            k = Int(ee.valid_lo[3]) + tz0
            arr_e = ee.arr; arr_m = em.arr
            z0 = zero(FT)
            @inbounds begin
                rho = arr_m[i, j, k, LP.iRho_]
                if rho > z0
                    inv_rho_eff = -one(FT) / max(rho, rho_min)
                    arr_e[i, j, k, 1] *= inv_rho_eff
                    arr_e[i, j, k, 2] *= inv_rho_eff
                    arr_e[i, j, k, 3] *= inv_rho_eff
                else
                    arr_e[i, j, k, 1] = z0
                    arr_e[i, j, k, 2] = z0
                    arr_e[i, j, k, 3] = z0
                end
            end
        end
    end
end

function LP._gpu_compute_ambipolar_E!(sim::LP.HybridSimulation)::Nothing
    cfg = sim.solver_cfg
    grid = sim.grid
    nlev = LP.n_levels(grid)
    _with_ext_stream(; sync_on_exit = true) do
        if cfg.electron_temperature <= 0.0 && !cfg.use_electron_pressure_eq
            for lev in 0:(nlev - 1)
                AMReX.set_val!(sim.node_E_ambi[lev + 1], 0.0)
            end
            return nothing
        end
        backend = _grid_backend(grid)
        itot = length(sim.species) + 1
        p0 = cfg.electron_density0 * cfg.electron_temperature
        inv_rho0 = cfg.electron_density0 > 0.0 ? (1.0 / cfg.electron_density0) : 0.0
        rho_min = cfg.rho_min_ohm

        for lev in 0:(nlev - 1)
            cPe = sim.center_Pe[lev + 1]
            if cfg.use_electron_pressure_eq
                AMReX.copy!(cPe, sim.center_Pe_state[lev + 1], 0, 0, 1, Int(AMReX.n_grow(cPe)))
            else
                AMReX.copy!(sim.node_rho_temp[lev + 1], sim.node_plasma[itot][lev + 1], 0, 0, 1, Int(AMReX.n_grow(sim.node_rho_temp[lev + 1])))
                LP.average_node_to_center!(sim.node_rho_temp[lev + 1], cPe; is_fake_2d = grid.is_fake_2d)
                d_pe = _get_desc(cPe)
                mxp = Int(d_pe.max_valid_dims[1]); myp = Int(d_pe.max_valid_dims[2]); mzp = Int(d_pe.max_valid_dims[3])
                _launch_3d!(
                    _polytropic_pe_kernel!, backend, mxp, myp, mzp, d_pe.n_fabs,
                    d_pe, _FT(p0), _FT(inv_rho0), _FT(cfg.electron_gamma), _FT(cfg.electron_temperature), mxp, myp, mzp, d_pe.n_fabs,
                )
            end

            LP.apply_pe_zero_gradient_bc!(grid, lev, cPe)
            nE_ambi = sim.node_E_ambi[lev + 1]
            LP.grad_center_to_node!(cPe, nE_ambi, LP.inv_cell_size(grid, lev); is_fake_2d = grid.is_fake_2d)

            d_e = _get_desc(nE_ambi)
            d_m = _get_desc(sim.node_plasma[itot][lev + 1])
            mx = Int(d_e.max_valid_dims[1]); my = Int(d_e.max_valid_dims[2]); mz = Int(d_e.max_valid_dims[3])
            _launch_3d!(
                _scale_ambipolar_E_kernel!, backend, mx, my, mz, d_e.n_fabs,
                d_e, d_m, _FT(rho_min), mx, my, mz, d_e.n_fabs,
            )
            LP._apply_ambipolar_E_bc!(grid, lev, nE_ambi, sim.field_bc)
        end
    end
    return nothing
end

@kernel function _assemble_ohm_E_kernel!(
        d_E, d_J, d_B, d_Bin, d_cur, d_prev, d_ambi, d_eta,
        @Const(has_regional_eta::Bool), @Const(eta::FT),
        @Const(w_cur::FT), @Const(w_prev::FT), @Const(rho_min::FT),
        @Const(use_pc::Bool), @Const(use_hall::Bool), @Const(do_ambi::Bool),
        @Const(do_upwind::Bool), @Const(lim_type::Int), @Const(cs2_up::FT),
        @Const(upwind_fixed_speed::FT), @Const(upwind_whistler_coef::FT),
        @Const(inv_dx::NTuple{3, FT}), @Const(upwind_dirs::NTuple{3, Bool}),
        @Const(k_min_off::Int), @Const(inv_nt::FT),
        @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    ) where {FT <: AbstractFloat}
    lin = @index(Global, Linear)
    if lin <= mx * my * mz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        eE = @inbounds d_E[fab_idx]
        if tx0 < Int(eE.valid_dims[1]) && ty0 < Int(eE.valid_dims[2]) && tz0 < Int(eE.valid_dims[3])
            i = Int(eE.valid_lo[1]) + tx0
            j = Int(eE.valid_lo[2]) + ty0
            k = Int(eE.valid_lo[3]) + tz0
            arr_E = eE.arr
            arr_J = @inbounds d_J[fab_idx].arr
            arr_B = @inbounds d_B[fab_idx].arr
            arr_Bin = @inbounds d_Bin[fab_idx].arr
            arr_cur = @inbounds d_cur[fab_idx].arr
            arr_prev = @inbounds d_prev[fab_idx].arr
            arr_ambi = @inbounds d_ambi[fab_idx].arr
            arr_eta = @inbounds d_eta[fab_idx].arr
            z0 = zero(FT)
            one_t = one(FT)
            half = FT(0.5)
            qtr = FT(0.25)
            inv4pi = FT(LP.invFourPI)

            @inbounds begin
                rho_cur = arr_cur[i, j, k, LP.iRho_]
                rho_prev = arr_prev[i, j, k, LP.iRho_]
                rho = w_cur * rho_cur + w_prev * rho_prev
                inv_rho_eff = rho > z0 ? (one_t / max(rho, rho_min)) : z0

                if use_pc
                    ui = (w_cur * arr_cur[i, j, k, LP.iMx_] + w_prev * arr_prev[i, j, k, LP.iMx_]) * inv_rho_eff
                    vi = (w_cur * arr_cur[i, j, k, LP.iMy_] + w_prev * arr_prev[i, j, k, LP.iMy_]) * inv_rho_eff
                    wi = (w_cur * arr_cur[i, j, k, LP.iMz_] + w_prev * arr_prev[i, j, k, LP.iMz_]) * inv_rho_eff
                else
                    inv_rc = rho_cur > z0 ? (one_t / max(rho_cur, rho_min)) : z0
                    inv_rp = rho_prev > z0 ? (one_t / max(rho_prev, rho_min)) : z0
                    ui = w_cur * (arr_cur[i, j, k, LP.iMx_] * inv_rc) + w_prev * (arr_prev[i, j, k, LP.iMx_] * inv_rp)
                    vi = w_cur * (arr_cur[i, j, k, LP.iMy_] * inv_rc) + w_prev * (arr_prev[i, j, k, LP.iMy_] * inv_rp)
                    wi = w_cur * (arr_cur[i, j, k, LP.iMz_] * inv_rc) + w_prev * (arr_prev[i, j, k, LP.iMz_] * inv_rp)
                end

                bx = arr_B[i, j, k, 1]; by = arr_B[i, j, k, 2]; bz = arr_B[i, j, k, 3]
                jx = arr_J[i, j, k, 1]; jy = arr_J[i, j, k, 2]; jz = arr_J[i, j, k, 3]

                ex = -(vi * bz - wi * by)
                ey = -(wi * bx - ui * bz)
                ez = -(ui * by - vi * bx)

                eta_loc = has_regional_eta ? arr_eta[i, j, k, 1] : eta
                if eta_loc > z0
                    ex += eta_loc * jx; ey += eta_loc * jy; ez += eta_loc * jz
                end

                if do_ambi
                    ex += arr_ambi[i, j, k, 1]; ey += arr_ambi[i, j, k, 2]; ez += arr_ambi[i, j, k, 3]
                end

                if rho > z0 && use_hall
                    ex += (jy * bz - jz * by) * inv_rho_eff
                    ey += (jz * bx - jx * bz) * inv_rho_eff
                    ez += (jx * by - jy * bx) * inv_rho_eff
                end

                if do_upwind && (rho > z0 || upwind_fixed_speed > z0)
                    uex = use_hall ? (ui - jx * inv_rho_eff) : ui
                    uey = use_hall ? (vi - jy * inv_rho_eff) : vi
                    uez = use_hall ? (wi - jz * inv_rho_eff) : wi
                    b2 = bx * bx + by * by + bz * bz
                    b_abs = sqrt(b2)
                    c_fast = sqrt(b2 * inv_rho_eff * inv4pi + cs2_up)

                    if upwind_dirs[1]
                        a_x = upwind_fixed_speed > z0 ? upwind_fixed_speed :
                            (abs(uex) + c_fast + upwind_whistler_coef * qtr * b_abs * inv_rho_eff * inv_dx[1])
                        half_ax = half * a_x
                        jy_sum = z0; jz_sum = z0
                        for dk in k_min_off:0, dj in -1:0
                            jj = j + dj; kk = k + dk
                            for c in 2:3
                                bm2 = arr_Bin[i - 2, jj, kk, c]
                                bm1 = arr_Bin[i - 1, jj, kk, c]
                                b0 = arr_Bin[i, jj, kk, c]
                                bp1 = arr_Bin[i + 1, jj, kk, c]
                                sL = LP.muscl_slope(lim_type, bm1 - bm2, b0 - bm1)
                                sR = LP.muscl_slope(lim_type, b0 - bm1, bp1 - b0)
                                jmp = (b0 - half * sR) - (bm1 + half * sL)
                                c == 2 ? (jy_sum += jmp) : (jz_sum += jmp)
                            end
                        end
                        ey -= half_ax * (jz_sum * inv_nt)
                        ez += half_ax * (jy_sum * inv_nt)
                    end

                    if upwind_dirs[2]
                        a_y = upwind_fixed_speed > z0 ? upwind_fixed_speed :
                            (abs(uey) + c_fast + upwind_whistler_coef * qtr * b_abs * inv_rho_eff * inv_dx[2])
                        half_ay = half * a_y
                        jx_sum = z0; jz_sum = z0
                        for dk in k_min_off:0, di in -1:0
                            ii = i + di; kk = k + dk
                            for c in (1, 3)
                                bm2 = arr_Bin[ii, j - 2, kk, c]
                                bm1 = arr_Bin[ii, j - 1, kk, c]
                                b0 = arr_Bin[ii, j, kk, c]
                                bp1 = arr_Bin[ii, j + 1, kk, c]
                                sL = LP.muscl_slope(lim_type, bm1 - bm2, b0 - bm1)
                                sR = LP.muscl_slope(lim_type, b0 - bm1, bp1 - b0)
                                jmp = (b0 - half * sR) - (bm1 + half * sL)
                                c == 1 ? (jx_sum += jmp) : (jz_sum += jmp)
                            end
                        end
                        ex += half_ay * (jz_sum * inv_nt)
                        ez -= half_ay * (jx_sum * inv_nt)
                    end

                    if upwind_dirs[3]
                        a_z = upwind_fixed_speed > z0 ? upwind_fixed_speed :
                            (abs(uez) + c_fast + upwind_whistler_coef * qtr * b_abs * inv_rho_eff * inv_dx[3])
                        half_az = half * a_z
                        jx_sum = z0; jy_sum = z0
                        for dj in -1:0, di in -1:0
                            ii = i + di; jj = j + dj
                            for c in 1:2
                                bm2 = arr_Bin[ii, jj, k - 2, c]
                                bm1 = arr_Bin[ii, jj, k - 1, c]
                                b0 = arr_Bin[ii, jj, k, c]
                                bp1 = arr_Bin[ii, jj, k + 1, c]
                                sL = LP.muscl_slope(lim_type, bm1 - bm2, b0 - bm1)
                                sR = LP.muscl_slope(lim_type, b0 - bm1, bp1 - b0)
                                jmp = (b0 - half * sR) - (bm1 + half * sL)
                                c == 1 ? (jx_sum += jmp) : (jy_sum += jmp)
                            end
                        end
                        ex -= half_az * (jy_sum * inv_nt)
                        ey += half_az * (jx_sum * inv_nt)
                    end
                end

                arr_E[i, j, k, 1] = ex
                arr_E[i, j, k, 2] = ey
                arr_E[i, j, k, 3] = ez
            end
        end
    end
end

@kernel function _regional_hyper_E_kernel!(
        d_E, d_h, d_eh, @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    )
    lin = @index(Global, Linear)
    if lin <= mx * my * mz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        eE = @inbounds d_E[fab_idx]
        if tx0 < Int(eE.valid_dims[1]) && ty0 < Int(eE.valid_dims[2]) && tz0 < Int(eE.valid_dims[3])
            i = Int(eE.valid_lo[1]) + tx0
            j = Int(eE.valid_lo[2]) + ty0
            k = Int(eE.valid_lo[3]) + tz0
            arr_E = eE.arr
            arr_h = @inbounds d_h[fab_idx].arr
            arr_eh = @inbounds d_eh[fab_idx].arr
            inv4pi = oftype(arr_eh[i, j, k, 1], LP.invFourPI)
            @inbounds begin
                f_loc = arr_eh[i, j, k, 1] * inv4pi
                arr_E[i, j, k, 1] -= f_loc * arr_h[i, j, k, 1]
                arr_E[i, j, k, 2] -= f_loc * arr_h[i, j, k, 2]
                arr_E[i, j, k, 3] -= f_loc * arr_h[i, j, k, 3]
            end
        end
    end
end

function LP._gpu_assemble_ohm_E!(
        sim::LP.HybridSimulation, B_in, E_out, lev::Int, hstep::Float64,
        include_ambi::Bool, time::Float64,
    )::Nothing
    grid = sim.grid
    cfg = sim.solver_cfg
    geom = LP.geometry(grid, lev)
    inv_dx = LP.inv_cell_size(grid, lev)
    is_fake_2d = grid.is_fake_2d
    itot = length(sim.species) + 1

    _with_ext_stream(; sync_on_exit = true) do
        nJ = sim.node_J[lev + 1]
        LP.curl_center_to_node!(B_in, nJ, inv_dx; is_fake_2d = is_fake_2d)
        AMReX.scale!(nJ, LP.invFourPI)
        AMReX.fill_boundary!(nJ, geom)

        nB = sim.node_B_stage[lev + 1]
        LP.average_center_to_node!(B_in, nB; is_fake_2d = is_fake_2d)
        LP._apply_sim_node_B_bc!(sim, lev, nB; time = time)
        if sim.b0 !== nothing
            AMReX.plus!(nB, sim.b0.node_B0[lev + 1], 0, 0, 3, Int(AMReX.n_grow(nB)))
        end

        w_prev = clamp(1.0 - hstep, 0.0, 1.0)
        w_cur = 1.0 - w_prev
        has_regional_eta = !isempty(cfg.regional_dissipation)
        do_ambi = include_ambi && (cfg.electron_temperature > 0.0 || cfg.use_electron_pressure_eq)
        lim_type = cfg.upwind_limiter_theta <= 0.0 ? 0 : (cfg.upwind_limiter_theta <= 1.0 ? 1 : 3)
        cs2_up = cfg.electron_temperature > 0.0 ? (cfg.electron_gamma * cfg.electron_temperature) : 0.0
        dom_nx, dom_ny, dom_nz = grid.config.n_cells
        upwind_dirs = (dom_nx > 1, dom_ny > 1, !is_fake_2d && dom_nz > 1)
        k_min_off = is_fake_2d ? 0 : -1
        inv_nt = is_fake_2d ? 0.5 : 0.25

        has_regional_eta = !isempty(sim.node_eta_map)
        d_E = _get_desc(E_out)
        d_J = _get_desc(nJ)
        d_B = _get_desc(nB)
        d_Bin = _get_desc(B_in)
        d_cur = _get_desc(sim.node_plasma[itot][lev + 1])
        d_prev = _get_desc(sim.node_plasma_prev[itot][lev + 1])
        d_ambi = _get_desc(sim.node_E_ambi[lev + 1])
        d_eta = has_regional_eta ? _get_desc(sim.node_eta_map[lev + 1]) : d_J
        backend = KA.get_backend(d_E.entries)
        mx = Int(d_E.max_valid_dims[1]); my = Int(d_E.max_valid_dims[2]); mz = Int(d_E.max_valid_dims[3])

        _launch_3d!(
            _assemble_ohm_E_kernel!, backend, mx, my, mz, d_E.n_fabs,
            d_E, d_J, d_B, d_Bin, d_cur, d_prev, d_ambi, d_eta,
            has_regional_eta, _FT(cfg.eta_resistivity), _FT(w_cur), _FT(w_prev), _FT(cfg.rho_min_ohm),
            cfg.use_predictor_corrector, cfg.use_hall, do_ambi, cfg.use_upwind,
            lim_type, _FT(cs2_up), _FT(cfg.upwind_fixed_speed), _FT(cfg.upwind_whistler_coef),
            _FT.(inv_dx), upwind_dirs, k_min_off, _FT(inv_nt), mx, my, mz, d_E.n_fabs,
        )

        has_regional_eta_h = !isempty(sim.node_eta_hyper_map)
        if cfg.eta_hyper > 0.0 || has_regional_eta_h
            lap_B = sim.center_lap_B[lev + 1]
            hyp_E = sim.node_hyper_E[lev + 1]
            LP.lap_center_to_center!(B_in, lap_B, inv_dx; is_fake_2d = is_fake_2d)
            AMReX.fill_boundary!(lap_B, geom)
            LP.apply_fake2d_k_clamp!(lap_B, is_fake_2d)

            LP.curl_center_to_node!(lap_B, hyp_E, inv_dx; is_fake_2d = is_fake_2d)
            AMReX.fill_boundary!(hyp_E, geom)
            if has_regional_eta_h
                d_h = _get_desc(hyp_E)
                d_eh = _get_desc(sim.node_eta_hyper_map[lev + 1])
                _launch_3d!(
                    _regional_hyper_E_kernel!, backend, mx, my, mz, d_E.n_fabs,
                    d_E, d_h, d_eh, mx, my, mz, d_E.n_fabs,
                )
            else
                f_global = cfg.eta_hyper * LP.invFourPI
                AMReX.saxpy!(E_out, -f_global, hyp_E, 0, 0, 3, 0)
            end
        end

        LP._apply_sim_node_E_bc!(sim, lev, E_out; time = time)
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Electron Pressure Equation (update_Pe_hybrid!)
# ---------------------------------------------------------------------------

@kernel function _pe_compute_ue_kernel!(
        d_ue, d_m, d_j, @Const(rho_min::FT),
        @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    ) where {FT <: AbstractFloat}
    lin = @index(Global, Linear)
    if lin <= mx * my * mz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        eu = @inbounds d_ue[fab_idx]
        if tx0 < Int(eu.valid_dims[1]) && ty0 < Int(eu.valid_dims[2]) && tz0 < Int(eu.valid_dims[3])
            i = Int(eu.valid_lo[1]) + tx0
            j = Int(eu.valid_lo[2]) + ty0
            k = Int(eu.valid_lo[3]) + tz0
            arr_ue = eu.arr
            arr_m = @inbounds d_m[fab_idx].arr
            arr_j = @inbounds d_j[fab_idx].arr
            z0 = zero(FT)
            inv4pi = FT(LP.invFourPI)
            @inbounds begin
                rho = arr_m[i, j, k, LP.iRho_]
                if rho > z0
                    inv_r = one(FT) / max(rho, rho_min)
                    arr_ue[i, j, k, 1] = (arr_m[i, j, k, LP.iMx_] - arr_j[i, j, k, 1] * inv4pi) * inv_r
                    arr_ue[i, j, k, 2] = (arr_m[i, j, k, LP.iMy_] - arr_j[i, j, k, 2] * inv4pi) * inv_r
                    arr_ue[i, j, k, 3] = (arr_m[i, j, k, LP.iMz_] - arr_j[i, j, k, 3] * inv4pi) * inv_r
                else
                    arr_ue[i, j, k, 1] = z0; arr_ue[i, j, k, 2] = z0; arr_ue[i, j, k, 3] = z0
                end
            end
        end
    end
end

@kernel function _pe_advect_compress_kernel!(
        d_pe, d_out, d_ue,
        @Const(inv_dx_x::FT), @Const(inv_dx_y::FT), @Const(inv_dx_z::FT),
        @Const(dt::FT), @Const(gamma_m1::FT), @Const(pe_min::FT),
        @Const(lim_type::Int), @Const(pe_compression_exp::Bool), @Const(is_fake_2d::Bool),
        @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    ) where {FT <: AbstractFloat}
    lin = @index(Global, Linear)
    if lin <= mx * my * mz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        ep = @inbounds d_pe[fab_idx]
        if tx0 < Int(ep.valid_dims[1]) && ty0 < Int(ep.valid_dims[2]) && tz0 < Int(ep.valid_dims[3])
            i = Int(ep.valid_lo[1]) + tx0
            j = Int(ep.valid_lo[2]) + ty0
            k = Int(ep.valid_lo[3]) + tz0
            arr_pe = ep.arr
            arr_out = @inbounds d_out[fab_idx].arr
            arr_ue = @inbounds d_ue[fab_idx].arr
            z0 = zero(FT)
            half = FT(0.5)
            qtr = FT(0.25)
            @inbounds begin
                div_flux = z0; div_ue = z0
                if inv_dx_x > z0
                    ue_L = is_fake_2d ? half * (arr_ue[i, j, k, 1] + arr_ue[i, j + 1, k, 1]) :
                        qtr * (arr_ue[i, j, k, 1] + arr_ue[i, j + 1, k, 1] + arr_ue[i, j, k + 1, 1] + arr_ue[i, j + 1, k + 1, 1])
                    ue_R = is_fake_2d ? half * (arr_ue[i + 1, j, k, 1] + arr_ue[i + 1, j + 1, k, 1]) :
                        qtr * (arr_ue[i + 1, j, k, 1] + arr_ue[i + 1, j + 1, k, 1] + arr_ue[i + 1, j, k + 1, 1] + arr_ue[i + 1, j + 1, k + 1, 1])
                    s_c = LP.muscl_slope(lim_type, arr_pe[i, j, k, 1] - arr_pe[i - 1, j, k, 1], arr_pe[i + 1, j, k, 1] - arr_pe[i, j, k, 1])
                    s_l = LP.muscl_slope(lim_type, arr_pe[i - 1, j, k, 1] - arr_pe[i - 2, j, k, 1], arr_pe[i, j, k, 1] - arr_pe[i - 1, j, k, 1])
                    s_r = LP.muscl_slope(lim_type, arr_pe[i + 1, j, k, 1] - arr_pe[i, j, k, 1], arr_pe[i + 2, j, k, 1] - arr_pe[i + 1, j, k, 1])
                    f_L = ue_L >= z0 ? ue_L * max(pe_min, arr_pe[i - 1, j, k, 1] + half * s_l) : ue_L * max(pe_min, arr_pe[i, j, k, 1] - half * s_c)
                    f_R = ue_R >= z0 ? ue_R * max(pe_min, arr_pe[i, j, k, 1] + half * s_c) : ue_R * max(pe_min, arr_pe[i + 1, j, k, 1] - half * s_r)
                    div_flux += (f_R - f_L) * inv_dx_x
                    div_ue += (ue_R - ue_L) * inv_dx_x
                end
                if inv_dx_y > z0
                    ue_L = is_fake_2d ? half * (arr_ue[i, j, k, 2] + arr_ue[i + 1, j, k, 2]) :
                        qtr * (arr_ue[i, j, k, 2] + arr_ue[i + 1, j, k, 2] + arr_ue[i, j, k + 1, 2] + arr_ue[i + 1, j, k + 1, 2])
                    ue_R = is_fake_2d ? half * (arr_ue[i, j + 1, k, 2] + arr_ue[i + 1, j + 1, k, 2]) :
                        qtr * (arr_ue[i, j + 1, k, 2] + arr_ue[i + 1, j + 1, k, 2] + arr_ue[i, j + 1, k + 1, 2] + arr_ue[i + 1, j + 1, k + 1, 2])
                    s_c = LP.muscl_slope(lim_type, arr_pe[i, j, k, 1] - arr_pe[i, j - 1, k, 1], arr_pe[i, j + 1, k, 1] - arr_pe[i, j, k, 1])
                    s_l = LP.muscl_slope(lim_type, arr_pe[i, j - 1, k, 1] - arr_pe[i, j - 2, k, 1], arr_pe[i, j, k, 1] - arr_pe[i, j - 1, k, 1])
                    s_r = LP.muscl_slope(lim_type, arr_pe[i, j + 1, k, 1] - arr_pe[i, j, k, 1], arr_pe[i, j + 2, k, 1] - arr_pe[i, j + 1, k, 1])
                    f_L = ue_L >= z0 ? ue_L * max(pe_min, arr_pe[i, j - 1, k, 1] + half * s_l) : ue_L * max(pe_min, arr_pe[i, j, k, 1] - half * s_c)
                    f_R = ue_R >= z0 ? ue_R * max(pe_min, arr_pe[i, j, k, 1] + half * s_c) : ue_R * max(pe_min, arr_pe[i, j + 1, k, 1] - half * s_r)
                    div_flux += (f_R - f_L) * inv_dx_y
                    div_ue += (ue_R - ue_L) * inv_dx_y
                end
                if inv_dx_z > z0
                    ue_L = qtr * (arr_ue[i, j, k, 3] + arr_ue[i + 1, j, k, 3] + arr_ue[i, j + 1, k, 3] + arr_ue[i + 1, j + 1, k, 3])
                    ue_R = qtr * (arr_ue[i, j, k + 1, 3] + arr_ue[i + 1, j, k + 1, 3] + arr_ue[i, j + 1, k + 1, 3] + arr_ue[i + 1, j + 1, k + 1, 3])
                    s_c = LP.muscl_slope(lim_type, arr_pe[i, j, k, 1] - arr_pe[i, j, k - 1, 1], arr_pe[i, j, k + 1, 1] - arr_pe[i, j, k, 1])
                    s_l = LP.muscl_slope(lim_type, arr_pe[i, j, k - 1, 1] - arr_pe[i, j, k - 2, 1], arr_pe[i, j, k, 1] - arr_pe[i, j, k - 1, 1])
                    s_r = LP.muscl_slope(lim_type, arr_pe[i, j, k + 1, 1] - arr_pe[i, j, k, 1], arr_pe[i, j, k + 2, 1] - arr_pe[i, j, k + 1, 1])
                    f_L = ue_L >= z0 ? ue_L * max(pe_min, arr_pe[i, j, k - 1, 1] + half * s_l) : ue_L * max(pe_min, arr_pe[i, j, k, 1] - half * s_c)
                    f_R = ue_R >= z0 ? ue_R * max(pe_min, arr_pe[i, j, k, 1] + half * s_c) : ue_R * max(pe_min, arr_pe[i, j, k + 1, 1] - half * s_r)
                    div_flux += (f_R - f_L) * inv_dx_z
                    div_ue += (ue_R - ue_L) * inv_dx_z
                end
                pe = arr_pe[i, j, k, 1]
                if pe_compression_exp
                    p_adv = max(pe - dt * div_flux, pe_min)
                    arr_out[i, j, k, 1] = max(p_adv * exp(-gamma_m1 * div_ue * dt), pe_min)
                else
                    arr_out[i, j, k, 1] = max(pe - dt * (div_flux + gamma_m1 * pe * div_ue), pe_min)
                end
            end
        end
    end
end

@kernel function _pe_compute_te_kernel!(
        d_te, d_pe, d_rho, @Const(rho_min::FT), @Const(pe_min::FT),
        @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    ) where {FT <: AbstractFloat}
    lin = @index(Global, Linear)
    if lin <= mx * my * mz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        et = @inbounds d_te[fab_idx]
        if tx0 < Int(et.valid_dims[1]) && ty0 < Int(et.valid_dims[2]) && tz0 < Int(et.valid_dims[3])
            i = Int(et.valid_lo[1]) + tx0
            j = Int(et.valid_lo[2]) + ty0
            k = Int(et.valid_lo[3]) + tz0
            arr_pe = @inbounds d_pe[fab_idx].arr
            arr_r = @inbounds d_rho[fab_idx].arr
            @inbounds begin
                ne = max(arr_r[i, j, k, 1], rho_min)
                et.arr[i, j, k, 1] = max(arr_pe[i, j, k, 1], pe_min) / ne
            end
        end
    end
end

@kernel function _pe_heat_flux_kernel!(
        d_q, d_te, d_b, @Const(kappa0::FT), @Const(pe_min::FT), @Const(f_align::FT),
        @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    ) where {FT <: AbstractFloat}
    lin = @index(Global, Linear)
    if lin <= mx * my * mz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        eq = @inbounds d_q[fab_idx]
        if tx0 < Int(eq.valid_dims[1]) && ty0 < Int(eq.valid_dims[2]) && tz0 < Int(eq.valid_dims[3])
            i = Int(eq.valid_lo[1]) + tx0
            j = Int(eq.valid_lo[2]) + ty0
            k = Int(eq.valid_lo[3]) + tz0
            arr_q = eq.arr
            arr_te = @inbounds d_te[fab_idx].arr
            arr_b = @inbounds d_b[fab_idx].arr
            @inbounds begin
                te_n = max(arr_te[i, j, k, 1], pe_min)
                kappa = kappa0 * te_n^FT(2.5)
                gx = arr_q[i, j, k, 1]; gy = arr_q[i, j, k, 2]; gz = arr_q[i, j, k, 3]
                if f_align > zero(FT)
                    bx = arr_b[i, j, k, 1]; by = arr_b[i, j, k, 2]; bz = arr_b[i, j, k, 3]
                    b2 = bx * bx + by * by + bz * bz
                    if b2 > FT(1.0e-30)
                        bdotg = (bx * gx + by * gy + bz * gz) / b2
                        om_f = one(FT) - f_align
                        gx = om_f * gx + f_align * bdotg * bx
                        gy = om_f * gy + f_align * bdotg * by
                        gz = om_f * gz + f_align * bdotg * bz
                    end
                end
                arr_q[i, j, k, 1] = -kappa * gx
                arr_q[i, j, k, 2] = -kappa * gy
                arr_q[i, j, k, 3] = -kappa * gz
            end
        end
    end
end

@kernel function _pe_apply_heat_div_kernel!(
        d_pe, d_dq, @Const(gamma_m1_dt_c::FT), @Const(pe_min::FT),
        @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    ) where {FT <: AbstractFloat}
    lin = @index(Global, Linear)
    if lin <= mx * my * mz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        ep = @inbounds d_pe[fab_idx]
        if tx0 < Int(ep.valid_dims[1]) && ty0 < Int(ep.valid_dims[2]) && tz0 < Int(ep.valid_dims[3])
            i = Int(ep.valid_lo[1]) + tx0
            j = Int(ep.valid_lo[2]) + ty0
            k = Int(ep.valid_lo[3]) + tz0
            arr_pe = ep.arr
            arr_dq = @inbounds d_dq[fab_idx].arr
            @inbounds arr_pe[i, j, k, 1] = max(arr_pe[i, j, k, 1] - gamma_m1_dt_c * arr_dq[i, j, k, 1], pe_min)
        end
    end
end

@kernel function _pe_ohmic_ei_heating_kernel!(
        d_pe, d_j, d_eta, d_m, d_r,
        @Const(has_eta_map::Bool), @Const(eta_scalar::FT),
        @Const(ei_rate::FT), @Const(gamma_m1_dt::FT),
        @Const(rho_min::FT), @Const(pe_min::FT),
        @Const(is_fake_2d::Bool), @Const(node_avg_w::FT),
        @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    ) where {FT <: AbstractFloat}
    lin = @index(Global, Linear)
    if lin <= mx * my * mz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        ep = @inbounds d_pe[fab_idx]
        if tx0 < Int(ep.valid_dims[1]) && ty0 < Int(ep.valid_dims[2]) && tz0 < Int(ep.valid_dims[3])
            i = Int(ep.valid_lo[1]) + tx0
            j = Int(ep.valid_lo[2]) + ty0
            k = Int(ep.valid_lo[3]) + tz0
            arr_pe = ep.arr
            arr_j = @inbounds d_j[fab_idx].arr
            arr_eta = @inbounds d_eta[fab_idx].arr
            arr_m = @inbounds d_m[fab_idx].arr
            arr_r = @inbounds d_r[fab_idx].arr
            z0 = zero(FT)
            inv4pi = FT(LP.invFourPI)
            @inbounds begin
                jx = z0; jy = z0; jz = z0; eta_c = z0; p_iso_sum = z0
                kmax = is_fake_2d ? 0 : 1
                for dk in 0:kmax, dj in 0:1, di in 0:1
                    ni = i + di; nj = j + dj; nk = is_fake_2d ? 0 : (k + dk)
                    jx += arr_j[ni, nj, nk, 1]; jy += arr_j[ni, nj, nk, 2]; jz += arr_j[ni, nj, nk, 3]
                    eta_c += has_eta_map ? arr_eta[ni, nj, nk, 1] : eta_scalar
                    if ei_rate > z0
                        p_iso_sum += arr_m[ni, nj, nk, LP.iPxx_] + arr_m[ni, nj, nk, LP.iPyy_] + arr_m[ni, nj, nk, LP.iPzz_]
                    end
                end
                jx *= node_avg_w * inv4pi
                jy *= node_avg_w * inv4pi
                jz *= node_avg_w * inv4pi
                eta_c *= node_avg_w
                h_ohm = eta_c * (jx * jx + jy * jy + jz * jz)
                h_coll = z0
                if ei_rate > z0
                    ne = max(arr_r[i, j, k, 1], rho_min)
                    pi_iso = (p_iso_sum * node_avg_w) / FT(3.0)
                    ti = pi_iso / ne
                    te = max(arr_pe[i, j, k, 1], pe_min) / ne
                    h_coll = ei_rate * ne * (ti - te)
                end
                arr_pe[i, j, k, 1] = max(arr_pe[i, j, k, 1] + gamma_m1_dt * (h_ohm + h_coll), pe_min)
            end
        end
    end
end

function LP._gpu_update_Pe_hybrid!(sim::LP.HybridSimulation, dt::Float64)::Nothing
    cfg = sim.solver_cfg
    grid = sim.grid
    nlev = LP.n_levels(grid)
    itot = length(sim.species) + 1
    is_fake_2d = grid.is_fake_2d
    gamma_m1 = cfg.electron_gamma - 1.0
    pe_min = cfg.pe_min
    rho_min = cfg.rho_min_ohm
    lim_type = cfg.pe_limiter_type

    _with_ext_stream(; sync_on_exit = true) do
        backend = _grid_backend(grid)
        for lev in 0:(nlev - 1)
            geom = LP.geometry(grid, lev)
            inv_dx = LP.inv_cell_size(grid, lev)
            dom_nx, dom_ny, dom_nz = grid.config.n_cells
            inv_dx_x = dom_nx > 1 ? inv_dx[1] : 0.0
            inv_dx_y = dom_ny > 1 ? inv_dx[2] : 0.0
            inv_dx_z = (!is_fake_2d && dom_nz > 1) ? inv_dx[3] : 0.0

            nJ = sim.node_J[lev + 1]
            LP.curl_center_to_node!(sim.center_B[lev + 1], nJ, inv_dx; is_fake_2d = is_fake_2d)
            AMReX.fill_boundary!(nJ, geom)
            nUe = sim.node_ue[lev + 1]
            mom_mf = sim.node_plasma[itot][lev + 1]
            d_ue = _get_desc(nUe); d_m = _get_desc(mom_mf); d_j = _get_desc(nJ)
            mxu = Int(d_ue.max_valid_dims[1]); myu = Int(d_ue.max_valid_dims[2]); mzu = Int(d_ue.max_valid_dims[3])
            _launch_3d!(
                _pe_compute_ue_kernel!, backend, mxu, myu, mzu, d_ue.n_fabs,
                d_ue, d_m, d_j, _FT(rho_min), mxu, myu, mzu, d_ue.n_fabs,
            )
            LP.apply_pe_zero_gradient_bc!(grid, lev, nUe)

            cPe_st = sim.center_Pe_state[lev + 1]
            cPe_new = sim.center_Pe[lev + 1]
            LP.apply_pe_zero_gradient_bc!(grid, lev, cPe_st)
            d_pe = _get_desc(cPe_st); d_out = _get_desc(cPe_new)
            mx = Int(d_pe.max_valid_dims[1]); my = Int(d_pe.max_valid_dims[2]); mz = Int(d_pe.max_valid_dims[3])
            _launch_3d!(
                _pe_advect_compress_kernel!, backend, mx, my, mz, d_pe.n_fabs,
                d_pe, d_out, d_ue, _FT(inv_dx_x), _FT(inv_dx_y), _FT(inv_dx_z),
                _FT(dt), _FT(gamma_m1), _FT(pe_min), lim_type, cfg.pe_compression_exp, is_fake_2d,
                mx, my, mz, d_pe.n_fabs,
            )
            AMReX.copy!(cPe_st, cPe_new, 0, 0, 1, 0)

            if cfg.heat_cond_kappa0 > 0.0
                cRho = sim.center_Pe_rho[lev + 1]
                cTe = sim.center_Pe_Te[lev + 1]
                AMReX.copy!(sim.node_rho_temp[lev + 1], mom_mf, 0, 0, 1, Int(AMReX.n_grow(sim.node_rho_temp[lev + 1])))
                LP.average_node_to_center!(sim.node_rho_temp[lev + 1], cRho; is_fake_2d = is_fake_2d)
                d_rho = _get_desc(cRho); d_te = _get_desc(cTe)
                f_align = cfg.field_aligned_conduction ? clamp(cfg.field_aligned_fraction, 0.0, 1.0) : 0.0
                n_sub_c = cfg.heat_cond_method == :subcycle ? max(1, cfg.n_cond_subcycle_max) : max(1, cfg.n_cond_iter)
                dt_c = dt / n_sub_c

                for _ in 1:n_sub_c
                    _launch_3d!(
                        _pe_compute_te_kernel!, backend, mx, my, mz, d_te.n_fabs,
                        d_te, d_pe, d_rho, _FT(rho_min), _FT(pe_min), mx, my, mz, d_te.n_fabs,
                    )
                    LP.apply_pe_zero_gradient_bc!(grid, lev, cTe)
                    LP.grad_center_to_node!(cTe, nUe, inv_dx; is_fake_2d = is_fake_2d)
                    LP.average_center_to_node!(cTe, sim.node_rho_temp[lev + 1]; is_fake_2d = is_fake_2d)
                    AMReX.fill_boundary!(sim.node_rho_temp[lev + 1], geom)
                    LP.average_center_to_node!(sim.center_B[lev + 1], sim.node_B_stage[lev + 1]; is_fake_2d = is_fake_2d)
                    AMReX.fill_boundary!(sim.node_B_stage[lev + 1], geom)

                    d_te_n = _get_desc(sim.node_rho_temp[lev + 1])
                    d_b_n = _get_desc(sim.node_B_stage[lev + 1])
                    _launch_3d!(
                        _pe_heat_flux_kernel!, backend, mxu, myu, mzu, d_ue.n_fabs,
                        d_ue, d_te_n, d_b_n, _FT(cfg.heat_cond_kappa0), _FT(pe_min), _FT(f_align), mxu, myu, mzu, d_ue.n_fabs,
                    )
                    LP.apply_pe_zero_gradient_bc!(grid, lev, nUe)
                    LP.div_node_to_center!(nUe, cPe_new, inv_dx; is_fake_2d = is_fake_2d)
                    _launch_3d!(
                        _pe_apply_heat_div_kernel!, backend, mx, my, mz, d_pe.n_fabs,
                        d_pe, d_out, _FT(gamma_m1 * dt_c), _FT(pe_min), mx, my, mz, d_pe.n_fabs,
                    )
                end
            end

            if cfg.ei_collision_rate > 0.0 || cfg.eta_resistivity > 0.0 || !isempty(sim.node_eta_map)
                AMReX.copy!(sim.node_rho_temp[lev + 1], mom_mf, 0, 0, 1, Int(AMReX.n_grow(sim.node_rho_temp[lev + 1])))
                LP.average_node_to_center!(sim.node_rho_temp[lev + 1], sim.center_Pe_rho[lev + 1]; is_fake_2d = is_fake_2d)
                node_avg_w = is_fake_2d ? 0.25 : 0.125
                has_eta_map = !isempty(sim.node_eta_map)
                d_eta = has_eta_map ? _get_desc(sim.node_eta_map[lev + 1]) : d_j
                d_r = _get_desc(sim.center_Pe_rho[lev + 1])
                _launch_3d!(
                    _pe_ohmic_ei_heating_kernel!, backend, mx, my, mz, d_pe.n_fabs,
                    d_pe, d_j, d_eta, d_m, d_r,
                    has_eta_map, _FT(cfg.eta_resistivity),
                    _FT(cfg.ei_collision_rate), _FT(gamma_m1 * dt), _FT(rho_min), _FT(pe_min), is_fake_2d, _FT(node_avg_w),
                    mx, my, mz, d_pe.n_fabs,
                )
            end

            LP.apply_pe_zero_gradient_bc!(grid, lev, cPe_st)
        end
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Hyperbolic div(B) Cleaning, Adaptive CFL, and Field Energy Reductions
# ---------------------------------------------------------------------------

@kernel function _hyp_update_phi_kernel!(
        d_phi, d_db, @Const(coef::FT), @Const(decay::FT),
        @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    ) where {FT <: AbstractFloat}
    lin = @index(Global, Linear)
    if lin <= mx * my * mz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        ep = @inbounds d_phi[fab_idx]
        if tx0 < Int(ep.valid_dims[1]) && ty0 < Int(ep.valid_dims[2]) && tz0 < Int(ep.valid_dims[3])
            i = Int(ep.valid_lo[1]) + tx0
            j = Int(ep.valid_lo[2]) + ty0
            k = Int(ep.valid_lo[3]) + tz0
            arr_phi = ep.arr
            arr_db = @inbounds d_db[fab_idx].arr
            @inbounds arr_phi[i, j, k, 1] = (arr_phi[i, j, k, 1] + coef * arr_db[i, j, k, 1]) * decay
        end
    end
end

@kernel function _hyp_correct_B_kernel!(
        d_b, d_phi, @Const(hdt_idx::FT), @Const(hdt_idy::FT), @Const(hdt_idz::FT),
        @Const(is_fake_2d::Bool), @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    ) where {FT <: AbstractFloat}
    lin = @index(Global, Linear)
    if lin <= mx * my * mz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        eb = @inbounds d_b[fab_idx]
        if tx0 < Int(eb.valid_dims[1]) && ty0 < Int(eb.valid_dims[2]) && tz0 < Int(eb.valid_dims[3])
            i = Int(eb.valid_lo[1]) + tx0
            j = Int(eb.valid_lo[2]) + ty0
            k = Int(eb.valid_lo[3]) + tz0
            arr_b = eb.arr
            arr_phi = @inbounds d_phi[fab_idx].arr
            @inbounds begin
                arr_b[i, j, k, 1] -= hdt_idx * (arr_phi[i + 1, j, k, 1] - arr_phi[i - 1, j, k, 1])
                arr_b[i, j, k, 2] -= hdt_idy * (arr_phi[i, j + 1, k, 1] - arr_phi[i, j - 1, k, 1])
                if !is_fake_2d
                    arr_b[i, j, k, 3] -= hdt_idz * (arr_phi[i, j, k + 1, 1] - arr_phi[i, j, k - 1, 1])
                end
            end
        end
    end
end

function LP._gpu_solve_hyp_divB!(sim::LP.HybridSimulation, dt::Float64, time::Float64)::Nothing
    dt <= 0.0 && return nothing
    grid = sim.grid
    decay = 1.0 - clamp(sim.solver_cfg.hyp_decay, 0.0, 1.0)
    is_fake_2d = grid.is_fake_2d
    _with_ext_stream(; sync_on_exit = true) do
        backend = _grid_backend(grid)
        for lev in 0:(LP.n_levels(grid) - 1)
            dx = LP.cell_size(grid, lev)
            inv_dx = LP.inv_cell_size(grid, lev)
            ch = 0.8 * min(dx[1], dx[2]) / dt
            coef = -dt * ch * ch
            cB = sim.center_B[lev + 1]
            cDivB = sim.center_div_B[lev + 1]
            cPhi = sim.center_hyp_phi[lev + 1]

            LP.div_center_to_center!(cB, cDivB, inv_dx; is_fake_2d = is_fake_2d)
            d_phi = _get_desc(cPhi); d_db = _get_desc(cDivB); d_b = _get_desc(cB)
            mx = Int(d_phi.max_valid_dims[1]); my = Int(d_phi.max_valid_dims[2]); mz = Int(d_phi.max_valid_dims[3])
            _launch_3d!(
                _hyp_update_phi_kernel!, backend, mx, my, mz, d_phi.n_fabs,
                d_phi, d_db, _FT(coef), _FT(decay), mx, my, mz, d_phi.n_fabs,
            )
            LP.apply_pe_zero_gradient_bc!(grid, lev, cPhi)
            _launch_3d!(
                _hyp_correct_B_kernel!, backend, mx, my, mz, d_b.n_fabs,
                d_b, d_phi, _FT(0.5 * dt * inv_dx[1]), _FT(0.5 * dt * inv_dx[2]), _FT(0.5 * dt * inv_dx[3]),
                is_fake_2d, mx, my, mz, d_b.n_fabs,
            )
            LP._apply_sim_center_B_bc!(sim, lev, cB; time = time)
        end
    end
    return nothing
end

@kernel function _cfl_bmax_pass1_kernel!(
        d_b, buf, @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    )
    gid = @index(Group, Linear)
    lid = @index(Local, Linear)
    ngroups = _RED_MAX_GROUPS
    smem = @localmem Float64 (256,)
    b_max = 0.0
    total = mx * my * mz * nf
    stride = ngroups * 256
    idx = (gid - 1) * 256 + lid
    @inbounds while idx <= total
        tx0, ty0, tz0, fab_idx = _decode_4d(idx, mx, my, mz)
        eb = d_b[fab_idx]
        if tx0 < Int(eb.valid_dims[1]) && ty0 < Int(eb.valid_dims[2]) && tz0 < Int(eb.valid_dims[3])
            i = Int(eb.valid_lo[1]) + tx0; j = Int(eb.valid_lo[2]) + ty0; k = Int(eb.valid_lo[3]) + tz0
            arr_b = eb.arr
            bm = sqrt(arr_b[i, j, k, 1]^2 + arr_b[i, j, k, 2]^2 + arr_b[i, j, k, 3]^2)
            bm > b_max && (b_max = bm)
        end
        idx += stride
    end
    @inbounds smem[lid] = b_max
    @synchronize()
    s = 128
    @inbounds while s >= 1
        if lid <= s
            other = smem[lid + s]
            other > smem[lid] && (smem[lid] = other)
        end
        @synchronize()
        s >>= 1
    end
    @inbounds if lid == 1
        buf[(gid - 1) * 3 + 1] = smem[1]
    end
end

@kernel function _cfl_mom_pass1_kernel!(
        d_m, buf, @Const(fixed_umax::Bool), @Const(rho_min_ohm::Float64),
        @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    )
    gid = @index(Group, Linear)
    lid = @index(Local, Linear)
    ngroups = _RED_MAX_GROUPS
    s_u = @localmem Float64 (256,)
    s_r = @localmem Float64 (256,)
    u_loc = 0.0
    r_loc = Inf
    total = mx * my * mz * nf
    stride = ngroups * 256
    idx = (gid - 1) * 256 + lid
    @inbounds while idx <= total
        tx0, ty0, tz0, fab_idx = _decode_4d(idx, mx, my, mz)
        em = d_m[fab_idx]
        if tx0 < Int(em.valid_dims[1]) && ty0 < Int(em.valid_dims[2]) && tz0 < Int(em.valid_dims[3])
            i = Int(em.valid_lo[1]) + tx0; j = Int(em.valid_lo[2]) + ty0; k = Int(em.valid_lo[3]) + tz0
            arr_m = em.arr
            rho = arr_m[i, j, k, LP.iRho_]
            if rho > 0.0
                rho_eff = max(rho, rho_min_ohm)
                rho_eff < r_loc && (r_loc = rho_eff)
                if !fixed_umax
                    inv_rho = 1.0 / rho
                    ux = arr_m[i, j, k, LP.iUx_] * inv_rho
                    uy = arr_m[i, j, k, LP.iUy_] * inv_rho
                    uz = arr_m[i, j, k, LP.iUz_] * inv_rho
                    vth = sqrt(max(0.0, (arr_m[i, j, k, LP.iPxx_] + arr_m[i, j, k, LP.iPyy_] + arr_m[i, j, k, LP.iPzz_]) / (3.0 * rho)))
                    um = sqrt(ux * ux + uy * uy + uz * uz) + 3.0 * vth
                    um > u_loc && (u_loc = um)
                end
            end
        end
        idx += stride
    end
    @inbounds begin
        s_u[lid] = u_loc
        s_r[lid] = r_loc
    end
    @synchronize()
    s = 128
    @inbounds while s >= 1
        if lid <= s
            ou = s_u[lid + s]; ou > s_u[lid] && (s_u[lid] = ou)
            or = s_r[lid + s]; or < s_r[lid] && (s_r[lid] = or)
        end
        @synchronize()
        s >>= 1
    end
    @inbounds if lid == 1
        buf[(gid - 1) * 3 + 2] = s_u[1]
        buf[(gid - 1) * 3 + 3] = s_r[1]
    end
end

function LP._gpu_calc_hybrid_dt_and_subcycle(sim::LP.HybridSimulation, dt_override::Float64)::Tuple{Float64, Int}
    grid = sim.grid
    cfg = sim.solver_cfg
    itot = length(sim.species) + 1
    cfl_real = cfg.use_rk4 ? 2.785 : 2.513
    cfl_whistler = cfg.use_rk4 ? 2.785 : 1.732
    safety = 0.85

    max_reg_eta = isempty(cfg.regional_dissipation) ? 0.0 : maximum(rd -> rd.eta, cfg.regional_dissipation)
    max_reg_etah = isempty(cfg.regional_dissipation) ? 0.0 : maximum(rd -> rd.eta_hyper, cfg.regional_dissipation)
    max_eta = cfg.eta_resistivity + max_reg_eta
    max_etah = cfg.eta_hyper + max_reg_etah

    dt_macro = Inf
    dt_sub = Inf
    fixed_umax = cfg.fixed_umax > 0.0

    _with_ext_stream(; sync_on_exit = true) do
        backend = _grid_backend(grid)
        red = _get_red_scratch(backend)
        for lev in 0:(LP.n_levels(grid) - 1)
            dx = LP.cell_size(grid, lev)
            dx_min = grid.is_fake_2d ? min(dx[1], dx[2]) : min(dx[1], dx[2], dx[3])
            inv_dx_max = 1.0 / dx_min

            d_b = _get_desc(sim.center_B[lev + 1])
            d_m = _get_desc(sim.node_plasma[itot][lev + 1])
            mxb = Int(d_b.max_valid_dims[1]); myb = Int(d_b.max_valid_dims[2]); mzb = Int(d_b.max_valid_dims[3])
            mxm = Int(d_m.max_valid_dims[1]); mym = Int(d_m.max_valid_dims[2]); mzm = Int(d_m.max_valid_dims[3])

            ng = _RED_MAX_GROUPS
            _cfl_bmax_pass1_kernel!(backend, 256)(
                d_b.entries, red.d_buf, mxb, myb, mzb, d_b.n_fabs; ndrange = ng * 256,
            )
            _cfl_mom_pass1_kernel!(backend, 256)(
                d_m.entries, red.d_buf, fixed_umax, cfg.rho_min_ohm, mxm, mym, mzm, d_m.n_fabs; ndrange = ng * 256,
            )
            _red_max2_min1_pass2_kernel!(backend, 256)(red.d_buf, ng; ndrange = 3 * 256)
            KA.synchronize(backend)
            copyto!(red.h_buf, 1, red.d_buf, 1, 3)

            b_max = AMReX.parallel_reduce_max_real(red.h_buf[1])
            u_loc = fixed_umax ? cfg.fixed_umax : red.h_buf[2]
            u_max = AMReX.parallel_reduce_max_real(u_loc)
            r_loc = isfinite(red.h_buf[3]) ? red.h_buf[3] : 1.0e300
            rho_min_obs = AMReX.parallel_reduce_min_real(r_loc)

            if u_max > 1.0e-12
                dt_macro = min(dt_macro, cfg.cfl * dx_min / u_max)
            end
            if cfg.use_hall && b_max > 0.0 && rho_min_obs < 1.0e299
                k_nyq = π * inv_dx_max
                omega_w = (b_max / (LP.fourPI * rho_min_obs)) * k_nyq * k_nyq
                if omega_w > 1.0e-12
                    dt_sub = min(dt_sub, safety * cfl_whistler / omega_w)
                end
            end
            if max_eta > 0.0
                omega_eta = (max_eta * LP.invFourPI) * 4.0 * grid.ndim * inv_dx_max^2
                dt_sub = min(dt_sub, safety * cfl_real / omega_eta)
            end
            if max_etah > 0.0
                omega_h = (max_etah * LP.invFourPI) * 16.0 * (grid.ndim^2) * inv_dx_max^4
                dt_sub = min(dt_sub, safety * cfl_real / omega_h)
            end
        end
    end

    dt_use = dt_override > 0.0 ? dt_override : (isfinite(dt_macro) ? dt_macro : 0.01)
    n_sub = isfinite(dt_sub) && dt_sub > 0.0 ? max(1, ceil(Int, dt_use / dt_sub)) : max(1, cfg.n_subcycle)
    return (dt_use, n_sub)
end

@kernel function _calc_B_energy_pass1_kernel!(
        d_b, d_cs, buf, @Const(vol_coef::Float64),
        @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    )
    gid = @index(Group, Linear)
    lid = @index(Local, Linear)
    smem = @localmem Float64 (256,)
    acc = 0.0
    total = mx * my * mz * nf
    stride = _RED_MAX_GROUPS * 256
    idx = (gid - 1) * 256 + lid
    @inbounds while idx <= total
        tx0, ty0, tz0, fab_idx = _decode_4d(idx, mx, my, mz)
        eb = d_b[fab_idx]
        if tx0 < Int(eb.valid_dims[1]) && ty0 < Int(eb.valid_dims[2]) && tz0 < Int(eb.valid_dims[3])
            i = Int(eb.valid_lo[1]) + tx0; j = Int(eb.valid_lo[2]) + ty0; k = Int(eb.valid_lo[3]) + tz0
            if !Bit.is_refined(d_cs[fab_idx].arr[i, j, k, 1])
                arr = eb.arr
                acc += (arr[i, j, k, 1]^2 + arr[i, j, k, 2]^2 + arr[i, j, k, 3]^2) * vol_coef
            end
        end
        idx += stride
    end
    @inbounds smem[lid] = acc
    @synchronize()
    s = 128
    @inbounds while s >= 1
        if lid <= s
            smem[lid] += smem[lid + s]
        end
        @synchronize()
        s >>= 1
    end
    @inbounds if lid == 1
        buf[gid] = smem[1]
    end
end

function LP._gpu_calc_B_energy(grid::LP.PICGrid, center_B)::Float64
    total = _with_ext_stream(; sync_on_exit = true) do
        backend = _grid_backend(grid)
        red = _get_red_scratch(backend)
        acc = 0.0
        for lev in 0:(LP.n_levels(grid) - 1)
            vol = LP.cell_volume(grid, lev)
            d_cs = _get_desc(grid.cell_status[lev + 1])
            d_b = _get_desc(center_B[lev + 1])
            mx = Int(d_b.max_valid_dims[1]); my = Int(d_b.max_valid_dims[2]); mz = Int(d_b.max_valid_dims[3])
            ng = _RED_MAX_GROUPS
            _calc_B_energy_pass1_kernel!(backend, 256)(
                d_b.entries, d_cs.entries, red.d_buf, vol * 0.5 * LP.invFourPI, mx, my, mz, d_b.n_fabs;
                ndrange = ng * 256,
            )
            _red_sum_pass2_kernel!(backend, 256)(red.d_buf, ng, 1; ndrange = 256)
            KA.synchronize(backend)
            copyto!(red.h_buf, 1, red.d_buf, 1, 1)
            acc += red.h_buf[1]
        end
        return acc
    end
    return AMReX.parallel_reduce_sum(total)
end

@kernel function _calc_E_energy_pass1_kernel!(
        d_e, d_cs, buf, @Const(vol_coef::Float64), @Const(k_off::Int),
        @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    )
    gid = @index(Group, Linear)
    lid = @index(Local, Linear)
    smem = @localmem Float64 (256,)
    acc = 0.0
    total = mx * my * mz * nf
    stride = _RED_MAX_GROUPS * 256
    idx = (gid - 1) * 256 + lid
    @inbounds while idx <= total
        tx0, ty0, tz0, fab_idx = _decode_4d(idx, mx, my, mz)
        ecs = d_cs[fab_idx]
        if tx0 < Int(ecs.valid_dims[1]) && ty0 < Int(ecs.valid_dims[2]) && tz0 < Int(ecs.valid_dims[3])
            i = Int(ecs.valid_lo[1]) + tx0; j = Int(ecs.valid_lo[2]) + ty0; k = Int(ecs.valid_lo[3]) + tz0
            if !Bit.is_refined(ecs.arr[i, j, k, 1])
                arr = d_e[fab_idx].arr
                s_c = 0.0
                for dk in 0:k_off, dj in 0:1, di in 0:1
                    ii = i + di; jj = j + dj; kk = k + dk
                    s_c += arr[ii, jj, kk, 1]^2 + arr[ii, jj, kk, 2]^2 + arr[ii, jj, kk, 3]^2
                end
                acc += s_c * vol_coef
            end
        end
        idx += stride
    end
    @inbounds smem[lid] = acc
    @synchronize()
    s = 128
    @inbounds while s >= 1
        if lid <= s
            smem[lid] += smem[lid + s]
        end
        @synchronize()
        s >>= 1
    end
    @inbounds if lid == 1
        buf[gid] = smem[1]
    end
end

function LP._gpu_calc_E_energy(grid::LP.PICGrid, node_E)::Float64
    avg_w = grid.is_fake_2d ? 0.25 : 0.125
    k_off = grid.is_fake_2d ? 0 : 1
    total = _with_ext_stream(; sync_on_exit = true) do
        backend = _grid_backend(grid)
        red = _get_red_scratch(backend)
        acc = 0.0
        for lev in 0:(LP.n_levels(grid) - 1)
            vol = LP.cell_volume(grid, lev)
            d_cs = _get_desc(grid.cell_status[lev + 1])
            d_e = _get_desc(node_E[lev + 1])
            mx = Int(d_cs.max_valid_dims[1]); my = Int(d_cs.max_valid_dims[2]); mz = Int(d_cs.max_valid_dims[3])
            ng = _RED_MAX_GROUPS
            _calc_E_energy_pass1_kernel!(backend, 256)(
                d_e.entries, d_cs.entries, red.d_buf, 0.5 * avg_w * vol * LP.invFourPI, k_off, mx, my, mz, d_cs.n_fabs;
                ndrange = ng * 256,
            )
            _red_sum_pass2_kernel!(backend, 256)(red.d_buf, ng, 1; ndrange = 256)
            KA.synchronize(backend)
            copyto!(red.h_buf, 1, red.d_buf, 1, 1)
            acc += red.h_buf[1]
        end
        return acc
    end
    return AMReX.parallel_reduce_sum(total)
end

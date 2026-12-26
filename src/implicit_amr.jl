# ============================================================================
# Semi-Implicit AMR Composite Maxwell Solver, Co-Moving Frame (u_bg / e_bg),
# Susceptibility-Gated Upwind-E, MUSCL Curl-Upwind-B, and Wake-Interface
# Stabilization
#
# Ports FLEKS:
#   - src/Pic.cpp (update_U0_E0)
#   - src/PicFieldSolver.cpp (prepare_node_chi_p, prepare_upwind_E_speed,
#                             prepare_curl_upwind_vac_speed, add_upwind_E_matvec,
#                             add_curl_upwind_E, add_ghost_curl_upwind_E)
#   - include/PicUpwind.h (MUSCL slope limiter & face jumps)
#   - include/Utility.h (limiter_theta)
#   - src/PicComposite.cpp (composite_setup, composite_matvec, composite_rhs,
#                           composite_smooth_J, update_E_composite)
# ============================================================================

function _ensure_nodal_shell_cache!(sim::ImplicitPICSimulation)::_NodalShellCache
    c = sim.nodal_shell_cache
    nlev = n_levels(sim.grid)
    if c === nothing || c.nlev_built != nlev
        c = _NodalShellCache(nlev)
        sim.nodal_shell_cache = c
    end
    return c
end

function _ensure_relax_state!(sim::ImplicitPICSimulation)::_CoveredBRelaxState
    rs = sim.relax_state
    nlev = n_levels(sim.grid)
    if rs === nothing || length(rs.target) != max(0, nlev - 1)
        rs = _CoveredBRelaxState(sim.grid)
        sim.relax_state = rs
    end
    return rs
end

function _ensure_node_mf_vec(
        existing::Union{Nothing, Vector{AMReX.JlMultiFabAllocated}},
        grid::PICGrid, ncomp::Int, ng::Int,
    )::Vector{AMReX.JlMultiFabAllocated}
    nlev = n_levels(grid)
    if existing !== nothing && length(existing) == nlev
        ok = true
        for l in 0:(nlev - 1)
            mf = existing[l + 1]
            if Int(AMReX.n_comp(mf)) != ncomp || Int(AMReX.n_grow(mf)) != ng
                ok = false
                break
            end
        end
        ok && return existing
    end
    return [allocate_node_mf(grid, l, ncomp, ng; init_val = 0.0) for l in 0:(nlev - 1)]
end

@inline function _limiter_theta(theta::Float64, u0::Float64, u1::Float64, u2::Float64)::Float64
    du21 = u2 - u1
    if du21 == 0.0
        du21 = 1.0e-99
    end
    r = (u1 - u0) / du21
    phi = max(0.0, min(theta * r, 0.5 * (1.0 + r), theta))
    return 1.0 - phi
end

@inline function _muscl_pe_slope(lim_type::Int, dL::Float64, dR::Float64)::Float64
    if lim_type == 0 || dL * dR <= 0.0
        return 0.0
    elseif lim_type == 1
        return dL > 0.0 ? min(dL, dR) : max(dL, dR)
    elseif lim_type == 2
        return 2.0 * dL * dR / (dL + dR)
    elseif lim_type == 3
        c = 0.5 * (dL + dR)
        s = dL > 0.0 ? 1.0 : -1.0
        return s * min(2.0 * abs(dL), min(2.0 * abs(dR), abs(c)))
    end
    return 0.0
end

@inline function _local_u_speed(u_arr, i::Int, j::Int, k::Int)::Float64
    @inbounds begin
        ux = u_arr[i, j, k, 1]
        uy = u_arr[i, j, k, 2]
        uz = u_arr[i, j, k, 3]
        return sqrt(ux * ux + uy * uy + uz * uz)
    end
end

@inline function _apply_curl_upwind_increment!(
        e_arr, i::Int, j::Int, k::Int, dir::Int, half_a::Float64,
        jx::Float64, jy::Float64, jz::Float64,
    )
    @inbounds if dir == 1
        e_arr[i, j, k, 2] -= half_a * jz
        e_arr[i, j, k, 3] += half_a * jy
    elseif dir == 2
        e_arr[i, j, k, 1] += half_a * jz
        e_arr[i, j, k, 3] -= half_a * jx
    else
        e_arr[i, j, k, 1] -= half_a * jy
        e_arr[i, j, k, 2] += half_a * jx
    end
    return nothing
end

# ----------------------------------------------------------------------------
# Co-moving background velocity (u_bg) and convection E field (e_bg = -u_bg x B)
# Ports FLEKS Pic::update_U0_E0 (src/Pic.cpp:3241-3452)
# ----------------------------------------------------------------------------

function _fill_u_bg_domain_bny!(sim::ImplicitPICSimulation, lev::Int, u_mf::AMReX.JlMultiFab)
    grid = sim.grid
    is_fake_2d = grid.is_fake_2d
    is_per = grid.config.is_periodic
    if all(d -> is_per[d] || (is_fake_2d && d == 3), 1:3)
        AMReX.fill_boundary!(u_mf, geometry(grid, lev))
        apply_fake2d_k_clamp!(u_mf, is_fake_2d)
        return nothing
    end
    drx, dry, drz = grid.domain_bounds[lev + 1]
    dlo = (first(drx), first(dry), first(drz))
    dhi = (last(drx) + 1, last(dry) + 1, last(drz) + 1)
    plo = prob_lo(grid, lev)
    dx = cell_size(grid, lev)
    ns_mf = grid.node_status[lev + 1]
    disc = sim.disc_bc
    icfg = sim.inflow_cfg

    has_inflow_u = false
    u_inf = (0.0, 0.0, 0.0)
    if icfg !== nothing
        # Use the first configured inflow face to seed domain-boundary u_bg
        for side_tup in (icfg.lo, icfg.hi), face_sp in side_tup
            face_sp === nothing && continue
            m_tot = 0.0; mx = 0.0; my = 0.0; mz = 0.0
            for (s_idx, sp_s) in enumerate(face_sp)
                rho = sp_s.density
                m_tot += rho
                mx += rho * sp_s.u_bulk[1]
                my += rho * sp_s.u_bulk[2]
                mz += rho * sp_s.u_bulk[3]
            end
            if m_tot > 0.0
                u_inf = (mx / m_tot, my / m_tot, mz / m_tot)
                has_inflow_u = true
                break
            end
            has_inflow_u && break
        end
    end

    AMReX.each_fab(u_mf) do mfi, _, arr
        ns_arr = AMReX.iarray4(ns_mf, mfi)
        frx, fry, frz = axes(arr)[1:3]
        @inbounds for k in frz, j in fry, i in frx
            st = ns_arr[i, j, k, 1]
            Bit.is_domain_boundary(st) || continue
            if disc !== nothing
                x = plo[1] + i * dx[1]
                y = plo[2] + j * dx[2]
                z = is_fake_2d ? plo[3] : (plo[3] + k * dx[3])
                ux, uy, uz = eval_disc_u_bulk(disc, (x, y, z), sim.time)
                arr[i, j, k, 1] = ux
                arr[i, j, k, 2] = uy
                arr[i, j, k, 3] = uz
            elseif has_inflow_u
                arr[i, j, k, 1] = u_inf[1]
                arr[i, j, k, 2] = u_inf[2]
                arr[i, j, k, 3] = u_inf[3]
            else
                ic = is_per[1] ? i : clamp(i, dlo[1], dhi[1])
                jc = is_per[2] ? j : clamp(j, dlo[2], dhi[2])
                kc = (is_fake_2d || is_per[3]) ? k : clamp(k, dlo[3], dhi[3])
                arr[i, j, k, 1] = arr[ic, jc, kc, 1]
                arr[i, j, k, 2] = arr[ic, jc, kc, 2]
                arr[i, j, k, 3] = arr[ic, jc, kc, 3]
            end
        end
    end
    AMReX.fill_boundary!(u_mf, geometry(grid, lev))
    apply_fake2d_k_clamp!(u_mf, is_fake_2d)
    return nothing
end

function _fill_e_bg_domain_bny!(sim::ImplicitPICSimulation, lev::Int, e_mf::AMReX.JlMultiFab, u_mf::AMReX.JlMultiFab)
    grid = sim.grid
    is_fake_2d = grid.is_fake_2d
    is_per = grid.config.is_periodic
    if all(d -> is_per[d] || (is_fake_2d && d == 3), 1:3)
        AMReX.fill_boundary!(e_mf, geometry(grid, lev))
        apply_fake2d_k_clamp!(e_mf, is_fake_2d)
        return nothing
    end
    has_b0 = sim.b0 !== nothing
    b0_mf = has_b0 ? sim.b0.node_B0[lev + 1] : nothing
    ns_mf = grid.node_status[lev + 1]
    AMReX.copy!(sim.smooth_scratch3[lev + 1], sim.node_E[lev + 1], 0, 0, 3, Int(AMReX.n_grow(sim.node_E[lev + 1])))
    _apply_sim_node_E_bc!(sim, lev, sim.smooth_scratch3[lev + 1]; time = sim.time, clamp_lev_boundary = (lev == 0))

    AMReX.each_fab(e_mf) do mfi, _, arr
        e_bc = AMReX.array4(sim.smooth_scratch3[lev + 1], mfi)
        u_arr = AMReX.array4(u_mf, mfi)
        b0_arr = has_b0 ? AMReX.array4(b0_mf, mfi) : nothing
        ns_arr = AMReX.iarray4(ns_mf, mfi)
        frx, fry, frz = axes(arr)[1:3]
        @inbounds for k in frz, j in fry, i in frx
            Bit.is_domain_boundary(ns_arr[i, j, k, 1]) || continue
            ex = e_bc[i, j, k, 1]
            ey = e_bc[i, j, k, 2]
            ez = e_bc[i, j, k, 3]
            if has_b0
                b0x = b0_arr[i, j, k, 1]; b0y = b0_arr[i, j, k, 2]; b0z = b0_arr[i, j, k, 3]
                ux = u_arr[i, j, k, 1]; uy = u_arr[i, j, k, 2]; uz = u_arr[i, j, k, 3]
                ex += -uy * b0z + uz * b0y
                ey += -uz * b0x + ux * b0z
                ez += -ux * b0y + uy * b0x
            end
            arr[i, j, k, 1] = ex
            arr[i, j, k, 2] = ey
            arr[i, j, k, 3] = ez
        end
    end
    AMReX.fill_boundary!(e_mf, geometry(grid, lev))
    apply_fake2d_k_clamp!(e_mf, is_fake_2d)
    return nothing
end

function _restrict_covered_nodes!(
        mfs::AbstractVector{<:AMReX.JlMultiFab},
        grid::PICGrid,
        cache::_NodalShellCache,
        fill_dom_cb,
    )
    nlev = n_levels(grid)
    is_fake_2d = grid.is_fake_2d
    for flev in (nlev - 1):-1:1
        clev = flev - 1
        cgeom = geometry(grid, clev)
        fgeom = geometry(grid, flev)
        rx, ry, rz = Int32.(AMReX.ref_ratio_tuple(grid.amr, clev))
        AMReX.override_sync!(mfs[flev + 1], grid.node_status[flev + 1], Bit.is_owner, fgeom; ncomp = 3)
        AMReX.fill_boundary!(mfs[flev + 1], fgeom)
        apply_fake2d_k_clamp!(mfs[flev + 1], is_fake_2d)

        crse_of_fine, _, _ = _ensure_nodal_shell_level!(cache, grid, flev, 3)
        AMReX.set_val!(crse_of_fine, 0.0)
        AMReX.average_down_nodal!(mfs[flev + 1], crse_of_fine, rx, ry, rz, Int32(0))
        from_fine = allocate_node_mf(grid, clev, 3, 0; init_val = 0.0)
        AMReX.parallel_copy!(from_fine, crse_of_fine, cgeom; ncomp = 3, snghost = 0, dnghost = 0)

        ns_crse = grid.node_status[clev + 1]
        AMReX.each_fab(mfs[clev + 1]) do mfi, vbx, c_arr
            f_arr = AMReX.array4(from_fine, mfi)
            ns_arr = AMReX.iarray4(ns_crse, mfi)
            rx0, ry0, rz0 = AMReX.bounds(vbx)
            @inbounds for k in rz0, j in ry0, i in rx0
                if Bit.is_refined(ns_arr[i, j, k, 1])
                    c_arr[i, j, k, 1] = f_arr[i, j, k, 1]
                    c_arr[i, j, k, 2] = f_arr[i, j, k, 2]
                    c_arr[i, j, k, 3] = f_arr[i, j, k, 3]
                end
            end
        end
        AMReX.override_sync!(mfs[clev + 1], ns_crse, Bit.is_owner, cgeom; ncomp = 3)
        fill_dom_cb(clev)
    end
    return nothing
end

function update_u_bg_e_bg!(sim::ImplicitPICSimulation)
    grid = sim.grid
    grid.is_gpu && return _gpu_update_u_bg_e_bg!(sim)
    nlev = n_levels(grid)
    cfg = sim.solver_cfg
    is_fake_2d = grid.is_fake_2d
    ng_node = Int(AMReX.n_grow(sim.node_E[1]))
    u_bg = _ensure_node_mf_vec(sim.u_bg, grid, 3, ng_node)
    e_bg = _ensure_node_mf_vec(sim.e_bg, grid, 3, ng_node)
    sim.u_bg = u_bg
    sim.e_bg = e_bg
    cache = _ensure_nodal_shell_cache!(sim)

    tot_plasma = sim.node_plasma[end]
    for lev in 0:(nlev - 1)
        AMReX.set_val!(u_bg[lev + 1], 0.0)
        AMReX.set_val!(e_bg[lev + 1], 0.0)
        pl_mf = tot_plasma[lev + 1]
        AMReX.each_fab(u_bg[lev + 1]) do mfi, vbx, u_arr
            p_arr = AMReX.array4(pl_mf, mfi)
            rx0, ry0, rz0 = AMReX.bounds(vbx)
            @inbounds for k in rz0, j in ry0, i in rx0
                rho = p_arr[i, j, k, iRho_]
                if rho > 0.0
                    inv_rho = 1.0 / rho
                    u_arr[i, j, k, 1] = p_arr[i, j, k, iMx_] * inv_rho
                    u_arr[i, j, k, 2] = p_arr[i, j, k, iMy_] * inv_rho
                    u_arr[i, j, k, 3] = p_arr[i, j, k, iMz_] * inv_rho
                end
            end
        end
    end

    fill_u_dom = lev -> _fill_u_bg_domain_bny!(sim, lev, u_bg[lev + 1])
    fill_e_dom = lev -> _fill_e_bg_domain_bny!(sim, lev, e_bg[lev + 1], u_bg[lev + 1])

    fill_u_bny = function (lev::Int)
        if lev > 0
            fill_fine_lev_bny_from_coarse!(u_bg[lev], u_bg[lev + 1], grid, lev, 3, cache)
            AMReX.fill_boundary!(u_bg[lev + 1], geometry(grid, lev))
            apply_fake2d_k_clamp!(u_bg[lev + 1], is_fake_2d)
        end
        fill_u_dom(lev)
        return nothing
    end

    if nlev > 1
        _restrict_covered_nodes!(u_bg, grid, cache, fill_u_dom)
    end

    for lev in 0:(nlev - 1)
        fill_u_bny(lev)
        geom = geometry(grid, lev)
        ng_u = Int(AMReX.n_grow(u_bg[lev + 1]))
        for pass in 0:(cfg.n_smooth_u_bg - 1)
            pass > 0 && fill_u_bny(lev)
            di = min((pass % 2) + 1, ng_u)
            di >= 1 && smooth_multifab!(
                u_bg[lev + 1], sim.smooth_scratch3[lev + 1], geom;
                di = di, coef = 0.5, is_fake_2d = is_fake_2d,
            )
        end
    end

    if nlev > 1
        _restrict_covered_nodes!(u_bg, grid, cache, fill_u_dom)
        for lev in 1:(nlev - 1)
            fill_fine_lev_edge_from_coarse!(u_bg[lev], u_bg[lev + 1], grid, lev, 3, cache)
            fill_fine_lev_bny_from_coarse!(u_bg[lev], u_bg[lev + 1], grid, lev, 3, cache)
            AMReX.override_sync!(u_bg[lev + 1], grid.node_status[lev + 1], Bit.is_owner, geometry(grid, lev); ncomp = 3)
            fill_u_dom(lev)
        end
    else
        fill_u_dom(0)
    end

    has_b0 = sim.b0 !== nothing
    for lev in 0:(nlev - 1)
        b_mf = sim.node_B[lev + 1]
        b0_mf = has_b0 ? sim.b0.node_B0[lev + 1] : nothing
        AMReX.each_fab(e_bg[lev + 1]) do mfi, vbx, e_arr
            u_arr = AMReX.array4(u_bg[lev + 1], mfi)
            b_arr = AMReX.array4(b_mf, mfi)
            b0_arr = has_b0 ? AMReX.array4(b0_mf, mfi) : nothing
            rx0, ry0, rz0 = AMReX.bounds(vbx)
            @inbounds for k in rz0, j in ry0, i in rx0
                bx = b_arr[i, j, k, 1] + (has_b0 ? b0_arr[i, j, k, 1] : 0.0)
                by = b_arr[i, j, k, 2] + (has_b0 ? b0_arr[i, j, k, 2] : 0.0)
                bz = b_arr[i, j, k, 3] + (has_b0 ? b0_arr[i, j, k, 3] : 0.0)
                ux = u_arr[i, j, k, 1]; uy = u_arr[i, j, k, 2]; uz = u_arr[i, j, k, 3]
                e_arr[i, j, k, 1] = -uy * bz + uz * by
                e_arr[i, j, k, 2] = -uz * bx + ux * bz
                e_arr[i, j, k, 3] = -ux * by + uy * bx
            end
        end
    end

    if nlev > 1
        _restrict_covered_nodes!(e_bg, grid, cache, fill_e_dom)
        # Fill only outer coarse-fine ghosts (not edge midpoints) so fine
        # interface midpoints retain exact -u_bg x (B1 + B0).
        for lev in 1:(nlev - 1)
            fill_fine_lev_bny_from_coarse!(e_bg[lev], e_bg[lev + 1], grid, lev, 3, cache)
            AMReX.override_sync!(e_bg[lev + 1], grid.node_status[lev + 1], Bit.is_owner, geometry(grid, lev); ncomp = 3)
            fill_e_dom(lev)
        end
    else
        fill_e_dom(0)
    end
    return nothing
end

# ----------------------------------------------------------------------------
# Plasma susceptibility chi_p & wake-interface upwind speeds
# Ports FLEKS PicFieldSolver.cpp:73-272
# ----------------------------------------------------------------------------

function prepare_node_chi_p!(sim::ImplicitPICSimulation, dt::Float64)
    grid = sim.grid
    cfg = sim.solver_cfg
    nlev = n_levels(grid)
    if nlev <= 1 || !(cfg.use_curl_upwind_B || cfg.composite_amr)
        return nothing
    end
    grid.is_gpu && return _gpu_prepare_node_chi_p!(sim, dt)
    is_fake_2d = grid.is_fake_2d
    ng_node = Int(AMReX.n_grow(sim.node_E[1]))
    chi_mfs = _ensure_node_mf_vec(sim.node_chi_p, grid, 1, ng_node)
    sim.node_chi_p = chi_mfs
    c0 = fourPI * cfg.theta * dt
    suscept_scale = is_fake_2d ? 2.25 : 3.375
    base0 = stencil_offset_to_idx(0, 0, 0, is_fake_2d) * 9

    for lev in 0:(nlev - 1)
        geom = geometry(grid, lev)
        mm_mf = sim.node_mm[lev + 1]
        chi_mf = chi_mfs[lev + 1]
        AMReX.set_val!(chi_mf, 0.0)
        AMReX.each_fab(chi_mf) do mfi, vbx, c_arr
            m_arr = AMReX.array4(mm_mf, mfi)
            rx0, ry0, rz0 = AMReX.bounds(vbx)
            @inbounds for k in rz0, j in ry0, i in rx0
                trM = (m_arr[i, j, k, base0 + 1] + m_arr[i, j, k, base0 + 5] + m_arr[i, j, k, base0 + 9]) / 3.0
                c_arr[i, j, k, 1] = max(0.0, suscept_scale * c0 * trM)
            end
        end
        AMReX.override_sync!(chi_mf, grid.node_status[lev + 1], Bit.is_owner, geom; ncomp = 1)
        AMReX.fill_boundary!(chi_mf, geom)
        apply_fake2d_k_clamp!(chi_mf, is_fake_2d)
    end

    if cfg.composite_amr
        cache = _ensure_nodal_shell_cache!(sim)
        for clev in (nlev - 2):-1:0
            sum_two_lev_interface_node!(chi_mfs[clev + 1], chi_mfs[clev + 2], grid, clev, cache)
            AMReX.fill_boundary!(chi_mfs[clev + 1], geometry(grid, clev))
            AMReX.fill_boundary!(chi_mfs[clev + 2], geometry(grid, clev + 1))
            apply_fake2d_k_clamp!(chi_mfs[clev + 1], is_fake_2d)
            apply_fake2d_k_clamp!(chi_mfs[clev + 2], is_fake_2d)
        end
    end
    return nothing
end

function prepare_upwind_E_speed!(sim::ImplicitPICSimulation, dt::Float64)
    grid = sim.grid
    cfg = sim.solver_cfg
    nlev = n_levels(grid)
    if !(cfg.use_upwind_E && cfg.c_max_E <= 0.0 && nlev > 1 && cfg.use_curl_upwind_B)
        return nothing
    end
    grid.is_gpu && return _gpu_prepare_upwind_E_speed!(sim, dt)
    sim.u_bg === nothing && update_u_bg_e_bg!(sim)
    is_fake_2d = grid.is_fake_2d
    max_d = is_fake_2d ? 2 : 3
    ng_node = Int(AMReX.n_grow(sim.node_E[1]))
    u_upw = _ensure_node_mf_vec(sim.u_upwind_E, grid, 1, ng_node)
    sim.u_upwind_E = u_upw
    chi_mfs = sim.node_chi_p
    is_per = grid.config.is_periodic

    for lev in 0:(nlev - 1)
        geom = geometry(grid, lev)
        inv_dx = inv_cell_size(grid, lev)
        max_inv_dx = is_fake_2d ? max(inv_dx[1], inv_dx[2]) : max(inv_dx[1], inv_dx[2], inv_dx[3])
        c_vac_lev = 0.8 * min(1.0, dt * max_inv_dx)
        c_stag = 0.015 * min(1.0, 1.0 / (dt * max_inv_dx))
        has_chi = chi_mfs !== nothing && lev < length(chi_mfs)
        chi_mf = has_chi ? chi_mfs[lev + 1] : nothing
        u_bg_mf = sim.u_bg[lev + 1]
        umf = u_upw[lev + 1]

        AMReX.each_fab(umf) do mfi, vbx, u_arr
            ub_arr = AMReX.array4(u_bg_mf, mfi)
            c_arr = has_chi ? AMReX.array4(chi_mf, mfi) : nothing
            frx, fry, frz = axes(u_arr)[1:3]
            @inbounds for k in frz, j in fry, i in frx
                u_arr[i, j, k, 1] = _local_u_speed(ub_arr, i, j, k)
            end
            rx0, ry0, rz0 = AMReX.bounds(vbx)
            @inbounds for k in rz0, j in ry0, i in rx0
                chi_p = has_chi ? c_arr[i, j, k, 1] : 0.0
                c_vac = c_vac_lev / (1.0 + chi_p)
                u_arr[i, j, k, 1] = max(max(u_arr[i, j, k, 1], c_vac), c_stag)
            end
        end
        AMReX.override_sync!(umf, grid.node_status[lev + 1], Bit.is_owner, geom; ncomp = 1)
        AMReX.fill_boundary!(umf, geom)
        apply_fake2d_k_clamp!(umf, is_fake_2d)
    end

    cache = _ensure_nodal_shell_cache!(sim)
    for lev in 0:(nlev - 1)
        geom = geometry(grid, lev)
        umf = u_upw[lev + 1]
        if lev > 0
            fill_fine_lev_bny_from_coarse!(u_upw[lev], umf, grid, lev, 1, cache)
            AMReX.fill_boundary!(umf, geom)
            apply_fake2d_k_clamp!(umf, is_fake_2d)
        end
        drx, dry, drz = grid.domain_bounds[lev + 1]
        dlo = (first(drx), first(dry), first(drz))
        dhi = (last(drx) + 1, last(dry) + 1, last(drz) + 1)
        ns_mf = grid.node_status[lev + 1]
        AMReX.each_fab(umf) do mfi, _, u_arr
            ns_arr = AMReX.iarray4(ns_mf, mfi)
            frx, fry, frz = axes(u_arr)[1:3]
            @inbounds for k in frz, j in fry, i in frx
                if Bit.is_domain_boundary(ns_arr[i, j, k, 1])
                    ic = is_per[1] ? i : clamp(i, dlo[1], dhi[1])
                    jc = is_per[2] ? j : clamp(j, dlo[2], dhi[2])
                    kc = (max_d < 3 || is_per[3]) ? k : clamp(k, dlo[3], dhi[3])
                    u_arr[i, j, k, 1] = max(u_arr[i, j, k, 1], u_arr[ic, jc, kc, 1])
                end
            end
        end
        AMReX.fill_boundary!(umf, geom)
        apply_fake2d_k_clamp!(umf, is_fake_2d)
    end
    return nothing
end

function prepare_curl_upwind_vac_speed!(sim::ImplicitPICSimulation)
    grid = sim.grid
    cfg = sim.solver_cfg
    nlev = n_levels(grid)
    if !(cfg.use_curl_upwind_B && cfg.use_upwind_B && cfg.fixed_upwind_vel <= 0.0 && nlev > 1)
        return nothing
    end
    grid.is_gpu && return _gpu_prepare_curl_upwind_vac_speed!(sim)
    is_fake_2d = grid.is_fake_2d
    ng_node = Int(AMReX.n_grow(sim.node_E[1]))
    avac_mfs = _ensure_node_mf_vec(sim.a_vac_upwind_B, grid, 1, ng_node)
    sim.a_vac_upwind_B = avac_mfs
    chi_mfs = sim.node_chi_p

    for lev in 0:(nlev - 1)
        geom = geometry(grid, lev)
        has_chi = chi_mfs !== nothing && lev < length(chi_mfs)
        chi_mf = has_chi ? chi_mfs[lev + 1] : nothing
        amf = avac_mfs[lev + 1]
        AMReX.set_val!(amf, 0.0)
        AMReX.each_fab(amf) do mfi, vbx, a_arr
            c_arr = has_chi ? AMReX.array4(chi_mf, mfi) : nothing
            rx0, ry0, rz0 = AMReX.bounds(vbx)
            @inbounds for k in rz0, j in ry0, i in rx0
                chi_p = has_chi ? c_arr[i, j, k, 1] : 0.0
                a_arr[i, j, k, 1] = 0.05 / (1.0 + chi_p * chi_p)
            end
        end
        AMReX.override_sync!(amf, grid.node_status[lev + 1], Bit.is_owner, geom; ncomp = 1)
        AMReX.fill_boundary!(amf, geom)
        apply_fake2d_k_clamp!(amf, is_fake_2d)
    end

    cache = _ensure_nodal_shell_cache!(sim)
    for lev in 1:(nlev - 1)
        fill_fine_lev_bny_from_coarse!(avac_mfs[lev], avac_mfs[lev + 1], grid, lev, 1, cache)
        AMReX.fill_boundary!(avac_mfs[lev + 1], geometry(grid, lev))
        apply_fake2d_k_clamp!(avac_mfs[lev + 1], is_fake_2d)
    end
    return nothing
end

# ----------------------------------------------------------------------------
# Upwind E matrix-vector term and diagonal contribution
# Ports FLEKS PicFieldSolver.cpp:855-928, 1235-1310
# ----------------------------------------------------------------------------

@inline function _upwind_E_face_speed(
        i::Int, j::Int, k::Int, di::Int, dj::Int, dk::Int, dir::Int,
        cs_arr, ub_arr, c_max::Float64, floor_v::Float64,
    )::Tuple{Float64, Float64}
    if c_max > 0.0
        return (c_max, c_max)
    end
    if cs_arr !== nothing
        u0 = cs_arr[i, j, k, 1]
        ul = max(floor_v, 0.5 * (cs_arr[i - di, j - dj, k - dk, 1] + u0))
        ur = max(floor_v, 0.5 * (u0 + cs_arr[i + di, j + dj, k + dk, 1]))
        return (ul, ur)
    elseif ub_arr !== nothing
        ul = abs(0.5 * (ub_arr[i - di, j - dj, k - dk, dir] + ub_arr[i, j, k, dir]))
        ur = abs(0.5 * (ub_arr[i, j, k, dir] + ub_arr[i + di, j + dj, k + dk, dir]))
        return (ul, ur)
    end
    return (0.0, 0.0)
end

@inline function _upwind_E_diag_at(
        i::Int, j::Int, k::Int,
        cs_arr, ub_arr, le_arr,
        coe::Float64, c_max::Float64, floor_v::Float64, lim_th::Float64,
        is_fake_2d::Bool,
    )::NTuple{3, Float64}
    d1 = 0.0; d2 = 0.0; d3 = 0.0
    max_d = is_fake_2d ? 2 : 3
    if le_arr !== nothing
        lrx, lry, lrz = axes(le_arr)[1:3]
    end
    @inbounds for dir in 1:max_d
        di = dir == 1 ? 1 : 0
        dj = dir == 2 ? 1 : 0
        dk = dir == 3 ? 1 : 0
        ul, ur = _upwind_E_face_speed(i, j, k, di, dj, dk, dir, cs_arr, ub_arr, c_max, floor_v)
        if le_arr !== nothing
            i2 = clamp(i - 2 * di, first(lrx), last(lrx))
            j2 = clamp(j - 2 * dj, first(lry), last(lry))
            k2 = clamp(k - 2 * dk, first(lrz), last(lrz))
            cR1 = _limiter_theta(lim_th, le_arr[i - di, j - dj, k - dk, 1], le_arr[i, j, k, 1], le_arr[i + di, j + dj, k + dk, 1])
            cL1 = _limiter_theta(lim_th, le_arr[i2, j2, k2, 1], le_arr[i - di, j - dj, k - dk, 1], le_arr[i, j, k, 1])
            cR2 = _limiter_theta(lim_th, le_arr[i - di, j - dj, k - dk, 2], le_arr[i, j, k, 2], le_arr[i + di, j + dj, k + dk, 2])
            cL2 = _limiter_theta(lim_th, le_arr[i2, j2, k2, 2], le_arr[i - di, j - dj, k - dk, 2], le_arr[i, j, k, 2])
            cR3 = _limiter_theta(lim_th, le_arr[i - di, j - dj, k - dk, 3], le_arr[i, j, k, 3], le_arr[i + di, j + dj, k + dk, 3])
            cL3 = _limiter_theta(lim_th, le_arr[i2, j2, k2, 3], le_arr[i - di, j - dj, k - dk, 3], le_arr[i, j, k, 3])
            d1 += coe * (cR1 * ur + cL1 * ul)
            d2 += coe * (cR2 * ur + cL2 * ul)
            d3 += coe * (cR3 * ur + cL3 * ul)
        else
            s = coe * (ur + ul)
            d1 += s; d2 += s; d3 += s
        end
    end
    return (d1, d2, d3)
end

function add_upwind_E_matvec!(
        sim::ImplicitPICSimulation,
        vec_mf::AMReX.JlMultiFab,
        out_mf::AMReX.JlMultiFab,
        lev::Int,
        dt::Float64,
    )
    grid = sim.grid
    grid.is_gpu && return _gpu_add_upwind_E_matvec!(sim, vec_mf, out_mf, lev, dt)
    cfg = sim.solver_cfg
    is_fake_2d = grid.is_fake_2d
    max_d = is_fake_2d ? 2 : 3
    dx0 = cell_size(grid, lev)[1]
    coe1 = -0.5 * cfg.theta * dt / dx0
    lim_th = cfg.limiter_theta_E
    c_max = cfg.c_max_E
    use_speed_field = (c_max <= 0.0) && (sim.u_upwind_E !== nothing) && (lev < length(sim.u_upwind_E))
    floor_v = (cfg.use_upwind_B && cfg.fixed_upwind_vel > 0.0) ? cfg.fixed_upwind_vel : 0.0
    cs_mf = use_speed_field ? sim.u_upwind_E[lev + 1] : nothing
    ub_mf = (!use_speed_field && c_max <= 0.0 && sim.u_bg !== nothing && lev < length(sim.u_bg)) ? sim.u_bg[lev + 1] : nothing
    e0_mf = sim.node_E[lev + 1]
    use_lagged = cfg.use_lagged_limiter

    AMReX.each_fab(out_mf) do mfi, vbx, res
        e_arr = AMReX.array4(vec_mf, mfi)
        lim_arr = use_lagged ? AMReX.array4(e0_mf, mfi) : e_arr
        cs_arr = cs_mf === nothing ? nothing : AMReX.array4(cs_mf, mfi)
        ub_arr = ub_mf === nothing ? nothing : AMReX.array4(ub_mf, mfi)
        lrx, lry, lrz = axes(lim_arr)[1:3]
        rx0, ry0, rz0 = AMReX.bounds(vbx)
        @inbounds for c in 1:3, k in rz0, j in ry0, i in rx0
            acc = 0.0
            for dir in 1:max_d
                di = dir == 1 ? 1 : 0
                dj = dir == 2 ? 1 : 0
                dk = dir == 3 ? 1 : 0
                i2 = clamp(i - 2 * di, first(lrx), last(lrx))
                j2 = clamp(j - 2 * dj, first(lry), last(lry))
                k2 = clamp(k - 2 * dk, first(lrz), last(lrz))
                cR = _limiter_theta(
                    lim_th,
                    lim_arr[i - di, j - dj, k - dk, c],
                    lim_arr[i, j, k, c],
                    lim_arr[i + di, j + dj, k + dk, c],
                )
                cL = _limiter_theta(
                    lim_th,
                    lim_arr[i2, j2, k2, c],
                    lim_arr[i - di, j - dj, k - dk, c],
                    lim_arr[i, j, k, c],
                )
                ul, ur = _upwind_E_face_speed(i, j, k, di, dj, dk, dir, cs_arr, ub_arr, c_max, floor_v)
                dE = cR * ur * (e_arr[i + di, j + dj, k + dk, c] - e_arr[i, j, k, c]) -
                    cL * ul * (e_arr[i, j, k, c] - e_arr[i - di, j - dj, k - dk, c])
                acc += dE
            end
            res[i, j, k, c] += coe1 * acc
        end
    end
    return nothing
end

# ----------------------------------------------------------------------------
# MUSCL curl-form upwind B stabilization & ghost-layer curl-upwind EMF
# Ports FLEKS PicUpwind.h + PicFieldSolver.cpp:1882-2120
# ----------------------------------------------------------------------------

function add_curl_upwind_E!(
        sim::ImplicitPICSimulation,
        node_emf_lev::AMReX.JlMultiFab,
        lev::Int,
        dt::Float64,
    )
    grid = sim.grid
    cfg = sim.solver_cfg
    (cfg.use_upwind_B && cfg.use_curl_upwind_B) || return nothing
    grid.is_gpu && return _gpu_add_curl_upwind_E_muscl!(sim, node_emf_lev, lev, dt)
    is_fake_2d = grid.is_fake_2d
    max_d = is_fake_2d ? 2 : 3
    inv_dx = inv_cell_size(grid, lev)
    lim_type = cfg.limiter_theta_B <= 0.0 ? 0 : (cfg.limiter_theta_B <= 1.0 ? 1 : 3)
    fixed_v = cfg.fixed_upwind_vel
    use_vac = (fixed_v <= 0.0) && (n_levels(grid) > 1) &&
        (sim.a_vac_upwind_B !== nothing) && (lev < length(sim.a_vac_upwind_B))
    use_body = grid.config.use_body

    cB = sim.center_B[lev + 1]
    cs_mf = grid.cell_status[lev + 1]
    ub_mf = sim.u_bg !== nothing && lev < length(sim.u_bg) ? sim.u_bg[lev + 1] : nothing
    avac_mf = use_vac ? sim.a_vac_upwind_B[lev + 1] : nothing

    AMReX.each_fab(node_emf_lev) do mfi, vbx, e_arr
        b_arr = AMReX.array4(cB, mfi)
        cs_arr = AMReX.iarray4(cs_mf, mfi)
        ub_arr = ub_mf === nothing ? nothing : AMReX.array4(ub_mf, mfi)
        av_arr = avac_mf === nothing ? nothing : AMReX.array4(avac_mf, mfi)
        brx, bry, brz = axes(b_arr)[1:3]
        bilo, bihi = first(brx), last(brx)
        bjlo, bjhi = first(bry), last(bry)
        bklo, bkhi = first(brz), last(brz)
        rx0, ry0, rz0 = AMReX.bounds(vbx)

        @inline function _slope_at(ii::Int, jj::Int, kk::Int, c::Int, di::Int, dj::Int, dk::Int)::Float64
            i0 = clamp(ii, bilo, bihi); j0 = clamp(jj, bjlo, bjhi); k0 = clamp(kk, bklo, bkhi)
            im = clamp(ii - di, bilo, bihi); jm = clamp(jj - dj, bjlo, bjhi); km = clamp(kk - dk, bklo, bkhi)
            ip = clamp(ii + di, bilo, bihi); jp = clamp(jj + dj, bjlo, bjhi); kp = clamp(kk + dk, bklo, bkhi)
            bm = b_arr[im, jm, km, c]
            b0 = b_arr[i0, j0, k0, c]
            bp = b_arr[ip, jp, kp, c]
            return _muscl_pe_slope(lim_type, b0 - bm, bp - b0)
        end

        @inbounds for k in rz0, j in ry0, i in rx0
            for dir in 1:max_d
                di = dir == 1 ? 1 : 0
                dj = dir == 2 ? 1 : 0
                dk = dir == 3 ? 1 : 0
                t1 = dir == 1 ? 2 : 1
                t2 = dir == 3 ? 2 : 3
                o2_min = (!is_fake_2d || t2 != 3) ? -1 : 0

                jx = 0.0; jy = 0.0; jz = 0.0
                nc = 0
                for o1 in -1:0, o2 in o2_min:0
                    ci = i + (t1 == 1 ? o1 : 0) + (t2 == 1 ? o2 : 0)
                    cj = j + (t1 == 2 ? o1 : 0) + (t2 == 2 ? o2 : 0)
                    ck = k + (t1 == 3 ? o1 : 0) + (t2 == 3 ? o2 : 0)
                    if use_body
                        if Bit.is_body(cs_arr[ci, cj, ck, 1]) || Bit.is_body(cs_arr[ci - di, cj - dj, ck - dk, 1])
                            nc += 1
                            continue
                        end
                    end
                    sL1 = _slope_at(ci - di, cj - dj, ck - dk, 1, di, dj, dk)
                    sR1 = _slope_at(ci, cj, ck, 1, di, dj, dk)
                    sL2 = _slope_at(ci - di, cj - dj, ck - dk, 2, di, dj, dk)
                    sR2 = _slope_at(ci, cj, ck, 2, di, dj, dk)
                    sL3 = _slope_at(ci - di, cj - dj, ck - dk, 3, di, dj, dk)
                    sR3 = _slope_at(ci, cj, ck, 3, di, dj, dk)
                    bm1 = b_arr[ci - di, cj - dj, ck - dk, 1]; b01 = b_arr[ci, cj, ck, 1]
                    bm2 = b_arr[ci - di, cj - dj, ck - dk, 2]; b02 = b_arr[ci, cj, ck, 2]
                    bm3 = b_arr[ci - di, cj - dj, ck - dk, 3]; b03 = b_arr[ci, cj, ck, 3]
                    jx += (b01 - 0.5 * sR1) - (bm1 + 0.5 * sL1)
                    jy += (b02 - 0.5 * sR2) - (bm2 + 0.5 * sL2)
                    jz += (b03 - 0.5 * sR3) - (bm3 + 0.5 * sL3)
                    nc += 1
                end
                inv_n = nc > 0 ? (1.0 / nc) : 0.0
                jx *= inv_n; jy *= inv_n; jz *= inv_n

                a = if fixed_v > 0.0
                    fixed_v
                else
                    av = ub_arr === nothing ? 0.0 : abs(ub_arr[i, j, k, dir])
                    use_vac && (av = max(av, av_arr[i, j, k, 1]))
                    av
                end
                max_a = 1.0 / (dt * inv_dx[dir])
                a = min(a, max_a)
                _apply_curl_upwind_increment!(e_arr, i, j, k, dir, 0.5 * a, jx, jy, jz)
            end
        end
    end
    return nothing
end

function add_ghost_curl_upwind_E!(
        sim::ImplicitPICSimulation,
        node_emf_lev::AMReX.JlMultiFab,
        lev::Int,
        dt::Float64,
    )
    grid = sim.grid
    cfg = sim.solver_cfg
    (lev > 0 && cfg.use_upwind_B && cfg.use_curl_upwind_B) || return nothing
    grid.is_gpu && return _gpu_add_ghost_curl_upwind_E!(sim, node_emf_lev, lev, dt)
    is_fake_2d = grid.is_fake_2d
    max_d = is_fake_2d ? 2 : 3
    g_z = is_fake_2d ? 0 : 1
    inv_dx = inv_cell_size(grid, lev)
    fixed_v = cfg.fixed_upwind_vel
    use_vac = (fixed_v <= 0.0) && (n_levels(grid) > 1) &&
        (sim.a_vac_upwind_B !== nothing) && (lev < length(sim.a_vac_upwind_B))
    geom = geometry(grid, lev)
    cB = sim.center_B[lev + 1]
    ng_b = Int(AMReX.n_grow(cB))

    # Synchronize layer-1 evolved ghosts across fine boxes so corner/edge ghost
    # stencils see identical magnetic field values across MPI ranks.
    b_sync = allocate_cell_mf(grid, lev, 3, ng_b; init_val = 0.0)
    AMReX.copy!(b_sync, cB, 0, 0, 3, ng_b)
    if ng_b >= 1
        AMReX.parallel_copy!(b_sync, cB, geom; ncomp = 3, snghost = 1, dnghost = ng_b, outer_to_inner = true)
        AMReX.copy!(b_sync, cB, 0, 0, 3, 0)
    end
    AMReX.fill_boundary!(b_sync, geom)
    apply_fake2d_k_clamp!(b_sync, is_fake_2d)

    ns_mf = grid.node_status[lev + 1]
    ub_mf = sim.u_bg !== nothing && lev < length(sim.u_bg) ? sim.u_bg[lev + 1] : nothing
    avac_mf = use_vac ? sim.a_vac_upwind_B[lev + 1] : nothing

    AMReX.each_fab(node_emf_lev) do mfi, vbx, e_arr
        b_arr = AMReX.array4(b_sync, mfi)
        ns_arr = AMReX.iarray4(ns_mf, mfi)
        ub_arr = ub_mf === nothing ? nothing : AMReX.array4(ub_mf, mfi)
        av_arr = avac_mf === nothing ? nothing : AMReX.array4(avac_mf, mfi)
        brx, bry, brz = axes(b_arr)[1:3]
        bilo, bihi = first(brx), last(brx)
        bjlo, bjhi = first(bry), last(bry)
        bklo, bkhi = first(brz), last(brz)
        rx0, ry0, rz0 = AMReX.bounds(vbx)
        gx = (first(rx0) - 1):(last(rx0) + 1)
        gy = (first(ry0) - 1):(last(ry0) + 1)
        gz = (first(rz0) - g_z):(last(rz0) + g_z)

        @inbounds for k in gz, j in gy, i in gx
            st = ns_arr[i, j, k, 1]
            (_is_outer_ghost(st) && !Bit.is_body(st)) || continue
            for dir in 1:max_d
                di = dir == 1 ? 1 : 0
                dj = dir == 2 ? 1 : 0
                dk = dir == 3 ? 1 : 0
                t1 = dir == 1 ? 2 : 1
                t2 = dir == 3 ? 2 : 3
                o2_min = (!is_fake_2d || t2 != 3) ? -1 : 0
                jx = 0.0; jy = 0.0; jz = 0.0
                nc = 0
                for o1 in -1:0, o2 in o2_min:0
                    ci = i + (t1 == 1 ? o1 : 0) + (t2 == 1 ? o2 : 0)
                    cj = j + (t1 == 2 ? o1 : 0) + (t2 == 2 ? o2 : 0)
                    ck = k + (t1 == 3 ? o1 : 0) + (t2 == 3 ? o2 : 0)
                    mi = ci - di; mj = cj - dj; mk = ck - dk
                    if !(
                            bilo <= ci <= bihi && bjlo <= cj <= bjhi && bklo <= ck <= bkhi &&
                                bilo <= mi <= bihi && bjlo <= mj <= bjhi && bklo <= mk <= bkhi
                        )
                        continue
                    end
                    jx += b_arr[ci, cj, ck, 1] - b_arr[mi, mj, mk, 1]
                    jy += b_arr[ci, cj, ck, 2] - b_arr[mi, mj, mk, 2]
                    jz += b_arr[ci, cj, ck, 3] - b_arr[mi, mj, mk, 3]
                    nc += 1
                end
                nc == 0 && continue
                inv_n = 1.0 / nc
                jx *= inv_n; jy *= inv_n; jz *= inv_n

                a = if fixed_v > 0.0
                    fixed_v
                else
                    ub_arr === nothing ? 0.0 : _local_u_speed(ub_arr, i, j, k)
                end
                if use_vac
                    a = max(a, av_arr[i, j, k, 1])
                end
                max_a = 1.0 / (dt * inv_dx[dir])
                a = min(a, max_a)
                _apply_curl_upwind_increment!(e_arr, i, j, k, dir, 0.5 * a, jx, jy, jz)
            end
        end
    end
    return nothing
end

# ----------------------------------------------------------------------------
# Composite AMR Semi-Implicit Maxwell Solver (FLEKS PicComposite.cpp)
# ----------------------------------------------------------------------------

mutable struct _CompositeAMRState
    comp_leaf::Vector{AMReX.JlMultiFabAllocated}
    comp_unknown::Vector{AMReX.JliMultiFabAllocated}
    comp_vol::Vector{AMReX.JlMultiFabAllocated}
    comp_fixed::Vector{AMReX.JliMultiFabAllocated}
    comp_x::Vector{AMReX.JlMultiFabAllocated}
    comp_t::Vector{AMReX.JlMultiFabAllocated}
    comp_m::Vector{AMReX.JlMultiFabAllocated}
    comp_in::Vector{AMReX.JlMultiFabAllocated}
    comp_curl::Vector{AMReX.JlMultiFabAllocated}
    comp_j::Union{Nothing, Vector{AMReX.JlMultiFabAllocated}}
    n_unknown::Int
    is_bounded::Bool
    nlev_built::Int
    inv_diag::Vector{SMatrix{3, 3, Float64, 9}}
    rhs_buf::Vector{Float64}
    eold_buf::Vector{Float64}
    matvec_buf::Vector{Float64}
    sol_buf::Vector{Float64}
end

function composite_setup!(sim::ImplicitPICSimulation)::_CompositeAMRState
    grid = sim.grid
    grid.is_gpu && return _gpu_composite_setup!(sim)::_CompositeAMRState
    nlev = n_levels(grid)
    existing = sim.comp_state
    if existing isa _CompositeAMRState && existing.nlev_built == nlev
        return existing
    end

    is_fake_2d = grid.is_fake_2d
    is_per = grid.config.is_periodic
    is_bounded = !all(d -> is_per[d] || (is_fake_2d && d == 3), 1:3)
    dk_lo = is_fake_2d ? 0 : -1
    n_cell_per_node = is_fake_2d ? 4 : 8
    ng_node = Int(AMReX.n_grow(sim.node_E[1]))

    bmode = sim.field_bc.body_mode != BODY_NONE ? sim.field_bc.body_mode : grid.config.body_field_bc
    skip_all_body = grid.config.use_body && (bmode == BODY_LINETIED || bmode == BODY_IONOSPHERE)
    skip_int_body = grid.config.use_body && (bmode == BODY_CONDUCTING)
    has_cond = _has_conducting_wall_bc(grid, sim.field_bc)
    max_d = is_fake_2d ? 2 : 3

    comp_leaf = [allocate_cell_mf(grid, l, 1, 1; init_val = 0.0) for l in 0:(nlev - 1)]
    comp_unknown = [allocate_node_imf(grid, l, 1, 0) for l in 0:(nlev - 1)]
    comp_vol = [allocate_node_mf(grid, l, 1, 0; init_val = 0.0) for l in 0:(nlev - 1)]
    comp_fixed = [allocate_node_imf(grid, l, 3, 0) for l in 0:(nlev - 1)]
    comp_x = [allocate_node_mf(grid, l, 3, ng_node; init_val = 0.0) for l in 0:(nlev - 1)]
    comp_t = [allocate_node_mf(grid, l, 3, 0; init_val = 0.0) for l in 0:(nlev - 1)]
    comp_m = [allocate_node_mf(grid, l, 3, 0; init_val = 0.0) for l in 0:(nlev - 1)]
    comp_in = [allocate_node_mf(grid, l, 3, 0; init_val = 0.0) for l in 0:(nlev - 1)]
    comp_curl = [allocate_cell_mf(grid, l, 3, 1; init_val = 0.0) for l in 0:(nlev - 1)]

    n_unk = 0
    for lev in 0:(nlev - 1)
        geom = geometry(grid, lev)
        cs_mf = grid.cell_status[lev + 1]
        ns_mf = grid.node_status[lev + 1]
        leaf_mf = comp_leaf[lev + 1]
        AMReX.set_val!(leaf_mf, 0.0)
        AMReX.each_fab(leaf_mf) do mfi, vbx, l_arr
            st_arr = AMReX.iarray4(cs_mf, mfi)
            rx0, ry0, rz0 = AMReX.bounds(vbx)
            @inbounds for k in rz0, j in ry0, i in rx0
                l_arr[i, j, k, 1] = Bit.is_refined(st_arr[i, j, k, 1]) ? 0.0 : 1.0
            end
        end
        AMReX.fill_boundary!(leaf_mf, geom)

        if is_bounded
            drx, dry, drz = grid.domain_bounds[lev + 1]
            dlo_c = (first(drx), first(dry), first(drz))
            dhi_c = (last(drx), last(dry), last(drz))
            g_z = is_fake_2d ? 0 : 1
            AMReX.each_fab(leaf_mf) do mfi, vbx, l_arr
                st_arr = AMReX.iarray4(cs_mf, mfi)
                rx0, ry0, rz0 = AMReX.bounds(vbx)
                gx = (first(rx0) - 1):(last(rx0) + 1)
                gy = (first(ry0) - 1):(last(ry0) + 1)
                gz = (first(rz0) - g_z):(last(rz0) + g_z)
                @inbounds for k in gz, j in gy, i in gx
                    if Bit.is_domain_boundary(st_arr[i, j, k, 1])
                        ic = clamp(i, dlo_c[1], dhi_c[1])
                        jc = clamp(j, dlo_c[2], dhi_c[2])
                        kc = is_fake_2d ? k : clamp(k, dlo_c[3], dhi_c[3])
                        l_arr[i, j, k, 1] = l_arr[ic, jc, kc, 1]
                    end
                end
            end
        end

        vol = cell_volume(grid, lev)
        unk_ref = Ref(0)
        AMReX.each_fab(comp_vol[lev + 1]) do mfi, vbx, v_arr
            l_arr = AMReX.array4(leaf_mf, mfi)
            u_arr = AMReX.iarray4(comp_unknown[lev + 1], mfi)
            ns_arr = AMReX.iarray4(ns_mf, mfi)
            cs_arr = AMReX.iarray4(cs_mf, mfi)
            rx0, ry0, rz0 = AMReX.bounds(vbx)
            loc = 0
            @inbounds for k in rz0, j in ry0, i in rx0
                s = 0.0
                for dk in dk_lo:0, dj in -1:0, di in -1:0
                    s += l_arr[i + di, j + dj, k + dk, 1]
                end
                v_arr[i, j, k, 1] = s * vol / n_cell_per_node
                is_edge = lev > 0 && _is_coarse_fine_edge(cs_arr, i, j, k, is_fake_2d)
                st = ns_arr[i, j, k, 1]
                is_b = (skip_all_body && Bit.is_body(st)) || (skip_int_body && Bit.is_body_interior(st))
                active = Bit.is_owner(st) && s > 0.0 && !is_edge && !is_b
                u_arr[i, j, k, 1] = active ? Int32(1) : Int32(0)
                loc += active ? 1 : 0
            end
            unk_ref[] += loc
        end
        n_unk += unk_ref[]
    end

    cache = _ensure_nodal_shell_cache!(sim)
    composite_fold!(comp_vol, 1, grid, cache; do_wall_image = is_bounded)

    # Zero-volume guard (FLEKS commit e382639f): covered coarse nodes with zero
    # leaf volume are never unknowns, set volume to 1 to avoid divide-by-zero.
    for lev in 0:(nlev - 1)
        AMReX.each_fab(comp_vol[lev + 1]) do _, vbx, v_arr
            rx0, ry0, rz0 = AMReX.bounds(vbx)
            @inbounds for k in rz0, j in ry0, i in rx0
                if v_arr[i, j, k, 1] <= 0.0
                    v_arr[i, j, k, 1] = 1.0
                end
            end
        end
    end

    for lev in 0:(nlev - 1)
        drx, dry, drz = grid.domain_bounds[lev + 1]
        dlo = (first(drx), first(dry), first(drz))
        dhi = (last(drx) + 1, last(dry) + 1, last(drz) + 1)
        AMReX.each_fab(comp_fixed[lev + 1]) do _, vbx, f_arr
            rx0, ry0, rz0 = AMReX.bounds(vbx)
            @inbounds for k in rz0, j in ry0, i in rx0
                f_arr[i, j, k, 1] = Int32(0)
                f_arr[i, j, k, 2] = Int32(0)
                f_arr[i, j, k, 3] = Int32(0)
                if is_bounded
                    if has_cond
                        t1, t2, t3 = _cond_wall_tangential_mask(i, j, k, dlo, dhi, is_per, sim.field_bc, max_d)
                        t1 && (f_arr[i, j, k, 1] = Int32(2))
                        t2 && (f_arr[i, j, k, 2] = Int32(2))
                        t3 && (f_arr[i, j, k, 3] = Int32(2))
                    end
                    is_dir = false
                    for d in 1:max_d
                        is_per[d] && continue
                        idx_d = d == 1 ? i : (d == 2 ? j : k)
                        if (_is_dirichlet_bc(sim.field_bc.lo[d]) && idx_d == dlo[d]) ||
                                (_is_dirichlet_bc(sim.field_bc.hi[d]) && idx_d == dhi[d])
                            is_dir = true
                            break
                        end
                    end
                    if is_dir
                        f_arr[i, j, k, 1] = Int32(1)
                        f_arr[i, j, k, 2] = Int32(1)
                        f_arr[i, j, k, 3] = Int32(1)
                    end
                end
            end
        end
    end

    ndof = 3 * n_unk
    st = _CompositeAMRState(
        comp_leaf, comp_unknown, comp_vol, comp_fixed,
        comp_x, comp_t, comp_m, comp_in, comp_curl,
        nothing, n_unk, is_bounded, nlev,
        Vector{SMatrix{3, 3, Float64, 9}}(undef, n_unk),
        Vector{Float64}(undef, ndof),
        Vector{Float64}(undef, ndof),
        Vector{Float64}(undef, ndof),
        Vector{Float64}(undef, ndof),
    )
    sim.comp_state = st
    return st
end

function _composite_unpack!(mfs, p::AbstractVector{Float64}, st::_CompositeAMRState, grid::PICGrid)
    k_ref = Ref(1)
    for lev in 0:(n_levels(grid) - 1)
        AMReX.set_val!(mfs[lev + 1], 0.0)
        unk_mf = st.comp_unknown[lev + 1]
        AMReX.each_fab(mfs[lev + 1]) do mfi, vbx, arr
            u_arr = AMReX.iarray4(unk_mf, mfi)
            rx0, ry0, rz0 = AMReX.bounds(vbx)
            kk = k_ref[]
            @inbounds for k in rz0, j in ry0, i in rx0
                if u_arr[i, j, k, 1] == 1
                    arr[i, j, k, 1] = p[kk]
                    arr[i, j, k, 2] = p[kk + 1]
                    arr[i, j, k, 3] = p[kk + 2]
                    kk += 3
                end
            end
            k_ref[] = kk
        end
    end
    return nothing
end

function _composite_gather!(p::AbstractVector{Float64}, mfs, st::_CompositeAMRState, grid::PICGrid)
    k_ref = Ref(1)
    for lev in 0:(n_levels(grid) - 1)
        unk_mf = st.comp_unknown[lev + 1]
        AMReX.each_fab(mfs[lev + 1]) do mfi, vbx, arr
            u_arr = AMReX.iarray4(unk_mf, mfi)
            rx0, ry0, rz0 = AMReX.bounds(vbx)
            kk = k_ref[]
            @inbounds for k in rz0, j in ry0, i in rx0
                if u_arr[i, j, k, 1] == 1
                    p[kk] = arr[i, j, k, 1]
                    p[kk + 1] = arr[i, j, k, 2]
                    p[kk + 2] = arr[i, j, k, 3]
                    kk += 3
                end
            end
            k_ref[] = kk
        end
    end
    return p
end

function _composite_complete!(mfs, sim::ImplicitPICSimulation)
    grid = sim.grid
    cache = _ensure_nodal_shell_cache!(sim)
    for lev in 0:(n_levels(grid) - 1)
        AMReX.override_sync!(mfs[lev + 1], grid.node_status[lev + 1], Bit.is_owner, geometry(grid, lev); ncomp = 3)
        apply_fake2d_k_clamp!(mfs[lev + 1], grid.is_fake_2d)
    end
    composite_prolong!(mfs, 3, grid, cache)
    return nothing
end

function _composite_set_fixed_rows!(
        out_mf::AMReX.JlMultiFab, dir_mf::AMReX.JlMultiFab, wall_mf::AMReX.JlMultiFab,
        fixed_mf::AMReX.JliMultiFab,
    )
    AMReX.each_fab(out_mf) do mfi, vbx, arr
        d_arr = AMReX.array4(dir_mf, mfi)
        w_arr = AMReX.array4(wall_mf, mfi)
        f_arr = AMReX.iarray4(fixed_mf, mfi)
        rx0, ry0, rz0 = AMReX.bounds(vbx)
        @inbounds for c in 1:3, k in rz0, j in ry0, i in rx0
            fv = f_arr[i, j, k, c]
            if fv == 1
                arr[i, j, k, c] = d_arr[i, j, k, c]
            elseif fv == 2
                arr[i, j, k, c] = w_arr[i, j, k, c]
            end
        end
    end
    return nothing
end

function _composite_curl_transpose!(
        center_mf::AMReX.JlMultiFab, out_mf::AMReX.JlMultiFab,
        st::_CompositeAMRState, grid::PICGrid, lev::Int,
    )
    geom = geometry(grid, lev)
    is_fake_2d = grid.is_fake_2d
    g_z = is_fake_2d ? 0 : 1
    AMReX.fill_boundary!(center_mf, geom)
    leaf_mf = st.comp_leaf[lev + 1]
    AMReX.each_fab(center_mf) do mfi, vbx, c_arr
        l_arr = AMReX.array4(leaf_mf, mfi)
        rx0, ry0, rz0 = AMReX.bounds(vbx)
        gx = (first(rx0) - 1):(last(rx0) + 1)
        gy = (first(ry0) - 1):(last(ry0) + 1)
        gz = (first(rz0) - g_z):(last(rz0) + g_z)
        @inbounds for c in 1:3, k in gz, j in gy, i in gx
            c_arr[i, j, k, c] *= l_arr[i, j, k, 1]
        end
    end
    curl_node_inv_dx = inv_cell_size(grid, lev)
    curl_center_to_node!(center_mf, out_mf, curl_node_inv_dx; is_fake_2d = is_fake_2d)
    vol = cell_volume(grid, lev)
    AMReX.each_fab(out_mf) do _, vbx, o_arr
        rx0, ry0, rz0 = AMReX.bounds(vbx)
        @inbounds for c in 1:3, k in rz0, j in ry0, i in rx0
            o_arr[i, j, k, c] *= vol
        end
    end
    return nothing
end

function _composite_fill_ghost!(
        mfs, sim::ImplicitPICSimulation, st::_CompositeAMRState,
        bc_mode::Symbol, t_eval::Float64,
    )
    grid = sim.grid
    grid.is_gpu && return _gpu_composite_fill_ghost!(mfs, sim, st, bc_mode, t_eval)
    nlev = n_levels(grid)
    is_fake_2d = grid.is_fake_2d
    do_bc = st.is_bounded && bc_mode !== :none
    cache = _ensure_nodal_shell_cache!(sim)

    # Inject covered interior coarse nodes from fine (leaving coarse interface unknowns intact)
    for flev in (nlev - 1):-1:1
        clev = flev - 1
        rx, ry, rz = Int32.(AMReX.ref_ratio_tuple(grid.amr, clev))
        cgeom = geometry(grid, clev)
        crse_of_fine, _, _ = _ensure_nodal_shell_level!(cache, grid, flev, 3)
        AMReX.set_val!(crse_of_fine, 0.0)
        AMReX.average_down_nodal!(mfs[flev + 1], crse_of_fine, rx, ry, rz, Int32(0))
        from_fine = allocate_node_mf(grid, clev, 3, 0; init_val = 0.0)
        AMReX.parallel_copy!(from_fine, crse_of_fine, cgeom; ncomp = 3, snghost = 0, dnghost = 0)
        ns_crse = grid.node_status[clev + 1]
        AMReX.each_fab(mfs[clev + 1]) do mfi, vbx, c_arr
            f_arr = AMReX.array4(from_fine, mfi)
            ns_arr = AMReX.iarray4(ns_crse, mfi)
            rx0, ry0, rz0 = AMReX.bounds(vbx)
            @inbounds for k in rz0, j in ry0, i in rx0
                if Bit.is_refined(ns_arr[i, j, k, 1])
                    c_arr[i, j, k, 1] = f_arr[i, j, k, 1]
                    c_arr[i, j, k, 2] = f_arr[i, j, k, 2]
                    c_arr[i, j, k, 3] = f_arr[i, j, k, 3]
                end
            end
        end
    end

    for lev in 0:(nlev - 1)
        geom = geometry(grid, lev)
        if lev > 0 && do_bc
            fill_fine_lev_edge_from_coarse!(mfs[lev], mfs[lev + 1], grid, lev, 3, cache)
        end
        AMReX.fill_boundary!(mfs[lev + 1], geom)
        apply_fake2d_k_clamp!(mfs[lev + 1], is_fake_2d)
        if lev > 0
            fill_fine_lev_bny_from_coarse!(mfs[lev], mfs[lev + 1], grid, lev, 3, cache)
            AMReX.fill_boundary!(mfs[lev + 1], geom)
            apply_fake2d_k_clamp!(mfs[lev + 1], is_fake_2d)
        end
        do_bc || continue
        if bc_mode === :homogeneous
            _apply_sim_node_E_bc!(sim, lev, mfs[lev + 1]; time = t_eval, clamp_lev_boundary = (lev == 0), homogeneous = true)
        elseif bc_mode === :matvec
            _apply_sim_node_E_bc!(sim, lev, mfs[lev + 1]; time = t_eval, clamp_lev_boundary = (lev == 0), homogeneous = false)
            AMReX.fill_boundary!(mfs[lev + 1], geom)
        else
            _apply_sim_node_E_bc!(sim, lev, mfs[lev + 1]; time = t_eval, clamp_lev_boundary = (lev == 0), homogeneous = false)
        end
    end
    return nothing
end

function _composite_matvec_core!(
        sim::ImplicitPICSimulation, st::_CompositeAMRState, dt::Float64,
        use_zero_bc::Bool, t_eval::Float64,
    )
    grid = sim.grid
    cfg = sim.solver_cfg
    nlev = n_levels(grid)
    is_fake_2d = grid.is_fake_2d
    th_dt = cfg.theta * dt
    c_curl2 = th_dt * th_dt
    c_mm = fourPI * th_dt
    cache = _ensure_nodal_shell_cache!(sim)

    if st.is_bounded
        for lev in 0:(nlev - 1)
            AMReX.copy!(st.comp_in[lev + 1], st.comp_x[lev + 1], 0, 0, 3, 0)
            if use_zero_bc
                f_mf = st.comp_fixed[lev + 1]
                AMReX.each_fab(st.comp_x[lev + 1]) do mfi, vbx, arr
                    fa = AMReX.iarray4(f_mf, mfi)
                    rx0, ry0, rz0 = AMReX.bounds(vbx)
                    @inbounds for c in 1:3, k in rz0, j in ry0, i in rx0
                        if fa[i, j, k, c] == 1
                            arr[i, j, k, c] = 0.0
                        end
                    end
                end
            end
        end
        _composite_fill_ghost!(st.comp_x, sim, st, use_zero_bc ? :homogeneous : :matvec, t_eval)
    elseif cfg.use_upwind_E || cfg.ratio_div_c2c > 0.0
        _composite_fill_ghost!(st.comp_x, sim, st, :none, t_eval)
    end

    for lev in 0:(nlev - 1)
        inv_dx = inv_cell_size(grid, lev)
        vol = cell_volume(grid, lev)
        curl_node_to_center!(st.comp_x[lev + 1], st.comp_curl[lev + 1], inv_dx; is_fake_2d = is_fake_2d)
        _composite_curl_transpose!(st.comp_curl[lev + 1], st.comp_t[lev + 1], st, grid, lev)

        M_mf = sim.node_mm[lev + 1]
        AMReX.each_fab(st.comp_t[lev + 1]) do mfi, vbx, t_arr
            x_arr = AMReX.array4(st.comp_x[lev + 1], mfi)
            m_arr = AMReX.array4(M_mf, mfi)
            m_ptr = pointer(m_arr)
            m_ox, m_oy, m_oz = m_arr.lo
            m_sy = m_arr.dims[1]
            m_sz = m_sy * m_arr.dims[2]
            m_sc = m_sz * m_arr.dims[3]
            rx0, ry0, rz0 = AMReX.bounds(vbx)
            @inbounds for k in rz0, j in ry0, i in rx0
                lin_ijk = 1 + (i - m_ox) + m_sy * (j - m_oy) + m_sz * (k - m_oz)
                mx, my, mz = _mass_matrix_node_mul(m_ptr, lin_ijk, m_sc, x_arr, i, j, k, is_fake_2d)
                t_arr[i, j, k, 1] = c_curl2 * t_arr[i, j, k, 1] + (vol * c_mm) * mx
                t_arr[i, j, k, 2] = c_curl2 * t_arr[i, j, k, 2] + (vol * c_mm) * my
                t_arr[i, j, k, 3] = c_curl2 * t_arr[i, j, k, 3] + (vol * c_mm) * mz
            end
        end
    end

    composite_fold!(st.comp_t, 3, grid, cache; do_wall_image = st.is_bounded)

    for lev in 0:(nlev - 1)
        vol_mf = st.comp_vol[lev + 1]
        AMReX.each_fab(st.comp_t[lev + 1]) do mfi, vbx, t_arr
            v_arr = AMReX.array4(vol_mf, mfi)
            x_arr = AMReX.array4(st.comp_x[lev + 1], mfi)
            rx0, ry0, rz0 = AMReX.bounds(vbx)
            @inbounds for k in rz0, j in ry0, i in rx0
                inv_v = 1.0 / v_arr[i, j, k, 1]
                t_arr[i, j, k, 1] = x_arr[i, j, k, 1] + t_arr[i, j, k, 1] * inv_v
                t_arr[i, j, k, 2] = x_arr[i, j, k, 2] + t_arr[i, j, k, 2] * inv_v
                t_arr[i, j, k, 3] = x_arr[i, j, k, 3] + t_arr[i, j, k, 3] * inv_v
            end
        end
        if cfg.use_upwind_E
            add_upwind_E_matvec!(sim, st.comp_x[lev + 1], st.comp_t[lev + 1], lev, dt)
        end
        if st.is_bounded
            _composite_set_fixed_rows!(st.comp_t[lev + 1], st.comp_x[lev + 1], st.comp_in[lev + 1], st.comp_fixed[lev + 1])
        end
    end
    return nothing
end

function _composite_smooth_J!(sim::ImplicitPICSimulation, st::_CompositeAMRState)
    grid = sim.grid
    cfg = sim.solver_cfg
    nlev = n_levels(grid)
    is_fake_2d = grid.is_fake_2d
    ng_node = Int(AMReX.n_grow(sim.node_E[1]))
    comp_j = _ensure_node_mf_vec(st.comp_j, grid, 3, ng_node)
    st.comp_j = comp_j
    cache = _ensure_nodal_shell_cache!(sim)

    for lev in 0:(nlev - 1)
        vol = cell_volume(grid, lev)
        AMReX.copy!(st.comp_t[lev + 1], sim.node_J_hat[lev + 1], 0, 0, 3, 0)
        AMReX.each_fab(st.comp_t[lev + 1]) do _, vbx, t_arr
            rx0, ry0, rz0 = AMReX.bounds(vbx)
            @inbounds for c in 1:3, k in rz0, j in ry0, i in rx0
                t_arr[i, j, k, c] *= vol
            end
        end
    end
    composite_fold!(st.comp_t, 3, grid, cache; do_wall_image = st.is_bounded)
    for lev in 0:(nlev - 1)
        vol_mf = st.comp_vol[lev + 1]
        AMReX.each_fab(st.comp_t[lev + 1]) do mfi, vbx, t_arr
            v_arr = AMReX.array4(vol_mf, mfi)
            rx0, ry0, rz0 = AMReX.bounds(vbx)
            @inbounds for c in 1:3, k in rz0, j in ry0, i in rx0
                t_arr[i, j, k, c] /= v_arr[i, j, k, 1]
            end
        end
    end

    jvec = st.matvec_buf
    _composite_gather!(jvec, st.comp_t, st, grid)
    _composite_unpack!(st.comp_x, jvec, st, grid)
    _composite_complete!(st.comp_x, sim)
    for lev in 0:(nlev - 1)
        AMReX.copy!(comp_j[lev + 1], sim.node_J_hat[lev + 1], 0, 0, 3, ng_node)
        unk_mf = st.comp_unknown[lev + 1]
        cs_mf = grid.cell_status[lev + 1]
        AMReX.each_fab(comp_j[lev + 1]) do mfi, vbx, ja
            xa = AMReX.array4(st.comp_x[lev + 1], mfi)
            ua = AMReX.iarray4(unk_mf, mfi)
            cs_arr = AMReX.iarray4(cs_mf, mfi)
            rx0, ry0, rz0 = AMReX.bounds(vbx)
            @inbounds for k in rz0, j in ry0, i in rx0
                if ua[i, j, k, 1] == 1 || (lev > 0 && _is_coarse_fine_edge(cs_arr, i, j, k, is_fake_2d))
                    ja[i, j, k, 1] = xa[i, j, k, 1]
                    ja[i, j, k, 2] = xa[i, j, k, 2]
                    ja[i, j, k, 3] = xa[i, j, k, 3]
                end
            end
        end
    end
    _composite_fill_ghost!(comp_j, sim, st, :none, sim.time)

    for pass in 0:(cfg.n_smooth_J - 1)
        for lev in 0:(nlev - 1)
            geom = geometry(grid, lev)
            if lev > 0
                fill_fine_lev_bny_from_coarse!(comp_j[lev], comp_j[lev + 1], grid, lev, 3, cache)
                AMReX.fill_boundary!(comp_j[lev + 1], geom)
            end
            di = min((pass % 2) + 1, ng_node)
            di >= 1 && smooth_multifab!(
                comp_j[lev + 1], sim.smooth_scratch3[lev + 1], geom;
                di = di, coef = cfg.coef_smooth_J, is_fake_2d = is_fake_2d,
            )
        end
    end
    return nothing
end

function _composite_rhs!(
        rhs_vec::AbstractVector{Float64}, sim::ImplicitPICSimulation,
        st::_CompositeAMRState, dt::Float64, t_theta::Float64,
    )
    grid = sim.grid
    cfg = sim.solver_cfg
    nlev = n_levels(grid)
    is_fake_2d = grid.is_fake_2d
    th_dt = cfg.theta * dt
    c_mm = fourPI * th_dt
    do_smooth_j = cfg.smooth_J && cfg.n_smooth_J > 0
    cache = _ensure_nodal_shell_cache!(sim)

    do_smooth_j && _composite_smooth_J!(sim, st)

    for lev in 0:(nlev - 1)
        cB = sim.center_B[lev + 1]
        if st.is_bounded || cfg.use_curl_upwind_B
            if lev == 0
                _apply_sim_center_B_bc!(sim, lev, cB; time = sim.time, clamp_lev_boundary = true)
            else
                AMReX.fill_boundary!(cB, geometry(grid, lev))
                apply_fake2d_k_clamp!(cB, is_fake_2d)
            end
            AMReX.copy!(st.comp_curl[lev + 1], cB, 0, 0, 3, 1)
        else
            AMReX.copy!(st.comp_curl[lev + 1], cB, 0, 0, 3, 0)
        end
        _composite_curl_transpose!(st.comp_curl[lev + 1], st.comp_t[lev + 1], st, grid, lev)
        vol = cell_volume(grid, lev)
        j_mf = sim.node_J_hat[lev + 1]
        use_comov = cfg.solve_in_comoving && sim.e_bg !== nothing && lev < length(sim.e_bg)
        e_bg_mf = use_comov ? sim.e_bg[lev + 1] : nothing
        M_mf = sim.node_mm[lev + 1]
        AMReX.each_fab(st.comp_t[lev + 1]) do mfi, vbx, t_arr
            j_arr = do_smooth_j ? nothing : AMReX.array4(j_mf, mfi)
            ebg_arr = use_comov ? AMReX.array4(e_bg_mf, mfi) : nothing
            m_arr = use_comov ? AMReX.array4(M_mf, mfi) : nothing
            m_ptr = use_comov ? pointer(m_arr) : Ptr{Float64}(0)
            m_ox = use_comov ? m_arr.lo[1] : 0
            m_oy = use_comov ? m_arr.lo[2] : 0
            m_oz = use_comov ? m_arr.lo[3] : 0
            m_sy = use_comov ? m_arr.dims[1] : 0
            m_sz = use_comov ? (m_sy * m_arr.dims[2]) : 0
            m_sc = use_comov ? (m_sz * m_arr.dims[3]) : 0
            rx0, ry0, rz0 = AMReX.bounds(vbx)
            @inbounds for k in rz0, j in ry0, i in rx0
                t1 = t_arr[i, j, k, 1]
                t2 = t_arr[i, j, k, 2]
                t3 = t_arr[i, j, k, 3]
                if !do_smooth_j
                    t1 -= fourPI * vol * j_arr[i, j, k, 1]
                    t2 -= fourPI * vol * j_arr[i, j, k, 2]
                    t3 -= fourPI * vol * j_arr[i, j, k, 3]
                end
                t1 *= th_dt; t2 *= th_dt; t3 *= th_dt
                if use_comov
                    lin_ijk = 1 + (i - m_ox) + m_sy * (j - m_oy) + m_sz * (k - m_oz)
                    mx, my, mz = _mass_matrix_node_mul(m_ptr, lin_ijk, m_sc, ebg_arr, i, j, k, is_fake_2d)
                    t1 += (vol * c_mm) * mx
                    t2 += (vol * c_mm) * my
                    t3 += (vol * c_mm) * mz
                end
                t_arr[i, j, k, 1] = t1
                t_arr[i, j, k, 2] = t2
                t_arr[i, j, k, 3] = t3
            end
        end
    end

    composite_fold!(st.comp_t, 3, grid, cache; do_wall_image = st.is_bounded)

    for lev in 0:(nlev - 1)
        vol_mf = st.comp_vol[lev + 1]
        e_mf = sim.node_E[lev + 1]
        cj_mf = do_smooth_j ? st.comp_j[lev + 1] : nothing
        AMReX.each_fab(st.comp_t[lev + 1]) do mfi, vbx, t_arr
            v_arr = AMReX.array4(vol_mf, mfi)
            e_arr = AMReX.array4(e_mf, mfi)
            ja = do_smooth_j ? AMReX.array4(cj_mf, mfi) : nothing
            rx0, ry0, rz0 = AMReX.bounds(vbx)
            @inbounds for k in rz0, j in ry0, i in rx0
                inv_v = 1.0 / v_arr[i, j, k, 1]
                t1 = e_arr[i, j, k, 1] + t_arr[i, j, k, 1] * inv_v
                t2 = e_arr[i, j, k, 2] + t_arr[i, j, k, 2] * inv_v
                t3 = e_arr[i, j, k, 3] + t_arr[i, j, k, 3] * inv_v
                if do_smooth_j
                    t1 -= c_mm * ja[i, j, k, 1]
                    t2 -= c_mm * ja[i, j, k, 2]
                    t3 -= c_mm * ja[i, j, k, 3]
                end
                t_arr[i, j, k, 1] = t1
                t_arr[i, j, k, 2] = t2
                t_arr[i, j, k, 3] = t3
            end
        end
        if st.is_bounded
            AMReX.copy!(st.comp_x[lev + 1], sim.node_E[lev + 1], 0, 0, 3, Int(AMReX.n_grow(sim.node_E[lev + 1])))
            _apply_sim_node_E_bc!(sim, lev, st.comp_x[lev + 1]; time = t_theta, clamp_lev_boundary = (lev == 0), homogeneous = false)
            _composite_set_fixed_rows!(st.comp_t[lev + 1], st.comp_x[lev + 1], sim.node_E[lev + 1], st.comp_fixed[lev + 1])
        end
    end
    _composite_gather!(rhs_vec, st.comp_t, st, grid)
    return rhs_vec
end

function _composite_build_precond!(sim::ImplicitPICSimulation, st::_CompositeAMRState, dt::Float64)
    grid = sim.grid
    cfg = sim.solver_cfg
    nlev = n_levels(grid)
    is_fake_2d = grid.is_fake_2d
    th_dt = cfg.theta * dt
    c_curl2 = th_dt * th_dt
    c_mm = fourPI * th_dt
    center_s_idx = stencil_offset_to_idx(0, 0, 0, is_fake_2d)
    base0 = center_s_idx * 9
    c_wt = is_fake_2d ? 1.0 : 0.5
    ptype = cfg.precond_type
    I3 = SMatrix{3, 3, Float64, 9}(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    use_upw_E = cfg.use_upwind_E
    upw_cmax = cfg.c_max_E
    upw_floor = (cfg.use_upwind_B && cfg.fixed_upwind_vel > 0.0) ? cfg.fixed_upwind_vel : 0.0
    upw_lim_th = cfg.limiter_theta_E

    k_ref = Ref(1)
    inv_diag = st.inv_diag
    for lev in 0:(nlev - 1)
        inv_dx = inv_cell_size(grid, lev)
        idx2 = inv_dx[1]^2
        idy2 = inv_dx[2]^2
        idz2 = is_fake_2d ? 0.0 : inv_dx[3]^2
        d_cc_x = c_wt * (idy2 + idz2)
        d_cc_y = c_wt * (idx2 + idz2)
        d_cc_z = c_wt * (idx2 + idy2)
        upw_coe = use_upw_E ? (0.5 * th_dt / cell_size(grid, lev)[1]) : 0.0
        upw_use_field = use_upw_E && upw_cmax <= 0.0 && sim.u_upwind_E !== nothing && lev < length(sim.u_upwind_E)
        cs_mf = upw_use_field ? sim.u_upwind_E[lev + 1] : nothing
        ub_mf = (use_upw_E && !upw_use_field && upw_cmax <= 0.0 && sim.u_bg !== nothing && lev < length(sim.u_bg)) ? sim.u_bg[lev + 1] : nothing
        le_mf = (use_upw_E && cfg.use_lagged_limiter) ? sim.node_E[lev + 1] : nothing

        m_mf = sim.node_mm[lev + 1]
        unk_mf = st.comp_unknown[lev + 1]
        fix_mf = st.comp_fixed[lev + 1]
        AMReX.each_fab(m_mf) do mfi, vbx, m_arr
            ua = AMReX.iarray4(unk_mf, mfi)
            fa = AMReX.iarray4(fix_mf, mfi)
            cs_arr = cs_mf === nothing ? nothing : AMReX.array4(cs_mf, mfi)
            ub_arr = ub_mf === nothing ? nothing : AMReX.array4(ub_mf, mfi)
            le_arr = le_mf === nothing ? nothing : AMReX.array4(le_mf, mfi)
            rx0, ry0, rz0 = AMReX.bounds(vbx)
            kk = k_ref[]
            @inbounds for k in rz0, j in ry0, i in rx0
                ua[i, j, k, 1] == 1 || continue
                if ptype == PRECOND_NONE
                    inv_diag[kk] = I3
                else
                    u1 = 0.0; u2 = 0.0; u3 = 0.0
                    if use_upw_E
                        u1, u2, u3 = _upwind_E_diag_at(i, j, k, cs_arr, ub_arr, le_arr, upw_coe, upw_cmax, upw_floor, upw_lim_th, is_fake_2d)
                    end
                    f1 = fa[i, j, k, 1] != 0
                    f2 = fa[i, j, k, 2] != 0
                    f3 = fa[i, j, k, 3] != 0
                    if ptype == PRECOND_DIAG
                        d1 = f1 ? 1.0 : (1.0 + c_curl2 * d_cc_x + c_mm * m_arr[i, j, k, base0 + 1] + u1)
                        d2 = f2 ? 1.0 : (1.0 + c_curl2 * d_cc_y + c_mm * m_arr[i, j, k, base0 + 5] + u2)
                        d3 = f3 ? 1.0 : (1.0 + c_curl2 * d_cc_z + c_mm * m_arr[i, j, k, base0 + 9] + u3)
                        inv_diag[kk] = SMatrix{3, 3, Float64, 9}(
                            1.0 / d1, 0.0, 0.0,
                            0.0, 1.0 / d2, 0.0,
                            0.0, 0.0, 1.0 / d3,
                        )
                    else
                        a11 = 1.0 + c_curl2 * d_cc_x + c_mm * m_arr[i, j, k, base0 + 1] + u1
                        a21 = c_mm * m_arr[i, j, k, base0 + 2]
                        a31 = c_mm * m_arr[i, j, k, base0 + 3]
                        a12 = c_mm * m_arr[i, j, k, base0 + 4]
                        a22 = 1.0 + c_curl2 * d_cc_y + c_mm * m_arr[i, j, k, base0 + 5] + u2
                        a32 = c_mm * m_arr[i, j, k, base0 + 6]
                        a13 = c_mm * m_arr[i, j, k, base0 + 7]
                        a23 = c_mm * m_arr[i, j, k, base0 + 8]
                        a33 = 1.0 + c_curl2 * d_cc_z + c_mm * m_arr[i, j, k, base0 + 9] + u3
                        blk = _decouple_cond_wall_3x3(a11, a21, a31, a12, a22, a32, a13, a23, a33, f1, f2, f3)
                        inv_diag[kk] = inv(blk)
                    end
                end
                kk += 1
            end
            k_ref[] = kk
        end
    end
    return nothing
end

struct _CompositeMaxwellOp
    sim::ImplicitPICSimulation
    st::_CompositeAMRState
    dt::Float64
    t_eval::Float64
    ndof::Int
end
Base.eltype(::Type{_CompositeMaxwellOp}) = Float64
Base.eltype(::_CompositeMaxwellOp) = Float64
Base.size(op::_CompositeMaxwellOp) = (op.ndof, op.ndof)
Base.size(op::_CompositeMaxwellOp, ::Integer) = op.ndof

function LinearAlgebra.mul!(y::MPIDistVector, op::_CompositeMaxwellOp, x::MPIDistVector)
    _composite_unpack!(op.st.comp_x, x.data, op.st, op.sim.grid)
    _composite_complete!(op.st.comp_x, op.sim)
    _composite_matvec_core!(op.sim, op.st, op.dt, true, op.t_eval)
    _composite_gather!(y.data, op.st.comp_t, op.st, op.sim.grid)
    return y
end

struct _CompositePrecondOp
    inv_diag::Vector{SMatrix{3, 3, Float64, 9}}
    ndof::Int
end
Base.eltype(::Type{_CompositePrecondOp}) = Float64
Base.eltype(::_CompositePrecondOp) = Float64
Base.size(op::_CompositePrecondOp) = (op.ndof, op.ndof)
Base.size(op::_CompositePrecondOp, ::Integer) = op.ndof

function LinearAlgebra.mul!(y::MPIDistVector, op::_CompositePrecondOp, x::MPIDistVector)
    inv_d = op.inv_diag
    xd = x.data
    yd = y.data
    @inbounds for idx in eachindex(inv_d)
        B = inv_d[idx]
        o = 3 * (idx - 1)
        x1 = xd[o + 1]; x2 = xd[o + 2]; x3 = xd[o + 3]
        yd[o + 1] = B[1, 1] * x1 + B[1, 2] * x2 + B[1, 3] * x3
        yd[o + 2] = B[2, 1] * x1 + B[2, 2] * x2 + B[2, 3] * x3
        yd[o + 3] = B[3, 1] * x1 + B[3, 2] * x2 + B[3, 3] * x3
    end
    return y
end

function solve_implicit_E_composite!(sim::ImplicitPICSimulation, dt::Float64)
    grid = sim.grid
    grid.is_gpu && return _gpu_solve_implicit_E_composite!(sim, dt)
    cfg = sim.solver_cfg
    nlev = n_levels(grid)
    t_theta = sim.time + cfg.theta * dt
    st = composite_setup!(sim)
    ndof = 3 * st.n_unknown
    total_ndof = AMReX.parallel_nprocs() > 1 ? AMReX.parallel_reduce_sum_long(Int64(ndof)) : Int64(ndof)
    total_ndof == 0 && return nothing

    rhs = st.rhs_buf
    e_old = st.eold_buf
    mv = st.matvec_buf
    sol = st.sol_buf

    _composite_rhs!(rhs, sim, st, dt, t_theta)
    _composite_gather!(e_old, sim.node_E, st, grid)

    # Residual form: A dE = rhs - A E^n (use_zero_bc = false for E^n, true for dE)
    _composite_unpack!(st.comp_x, e_old, st, grid)
    _composite_complete!(st.comp_x, sim)
    _composite_matvec_core!(sim, st, dt, false, t_theta)
    _composite_gather!(mv, st.comp_t, st, grid)
    @inbounds for i in 1:ndof
        rhs[i] -= mv[i]
        sol[i] = 0.0
    end

    _composite_build_precond!(sim, st, dt)
    A_op = _CompositeMaxwellOp(sim, st, dt, t_theta, ndof)
    P_op = _CompositePrecondOp(st.inv_diag, ndof)
    use_bicgstab = cfg.krylov_type == SOLVER_BICGSTAB
    niter, rnorm = _krylov_maxwell_solve!(
        sim, A_op, MPIDistVector(rhs), nothing, P_op,
        use_bicgstab, cfg.tol, cfg.max_iter, sol,
        cfg.gmres_restart,
    )
    sim.last_krylov_iters = niter
    sim.last_krylov_rnorm = rnorm

    @inbounds for i in 1:ndof
        e_old[i] += sol[i]
    end
    _composite_unpack!(sim.node_E_theta, e_old, st, grid)
    _composite_complete!(sim.node_E_theta, sim)
    _composite_fill_ghost!(sim.node_E_theta, sim, st, :final, t_theta)
    return nothing
end

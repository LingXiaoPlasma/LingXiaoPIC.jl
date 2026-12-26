# GPU KernelAbstractions implementations for semi-implicit AMR:
# - Co-moving background velocity u_bg and convection electric field e_bg
# - Plasma susceptibility chi_p and wake-interface upwind speeds
# - Upwind-E matrix-vector term and diagonal contribution
# - MUSCL curl-form upwind-B stabilization and ghost-layer curl-upwind EMF
# - Full Composite AMR Semi-Implicit Maxwell Solver
#
# Mirrors src/implicit_amr.jl with strict CUDA.allowscalar(false) compliance.

# ---------------------------------------------------------------------------
# Comoving RHS helper called from ext/ka/implicit_kernels.jl
# ---------------------------------------------------------------------------

@kernel function _add_comoving_mm_ebg_kernel!(
        d_rhs, d_ebg, d_m, @Const(c_mm_ebg::FT), @Const(is_fake_2d::Bool),
        @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    ) where {FT <: AbstractFloat}
    lin = @index(Global, Linear)
    if lin <= mx * my * mz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        er = @inbounds d_rhs[fab_idx]
        if tx0 < Int(er.valid_dims[1]) && ty0 < Int(er.valid_dims[2]) && tz0 < Int(er.valid_dims[3])
            i = Int(er.valid_lo[1]) + tx0
            j = Int(er.valid_lo[2]) + ty0
            k = Int(er.valid_lo[3]) + tz0
            r_arr = er.arr
            ebg_arr = @inbounds d_ebg[fab_idx].arr
            m_arr = @inbounds d_m[fab_idx].arr
            m1, m2, m3 = _mm_node_mul_dev(m_arr, ebg_arr, i, j, k, is_fake_2d)
            @inbounds begin
                r_arr[i, j, k, 1] += c_mm_ebg * m1
                r_arr[i, j, k, 2] += c_mm_ebg * m2
                r_arr[i, j, k, 3] += c_mm_ebg * m3
            end
        end
    end
end

# ---------------------------------------------------------------------------
# Co-moving background velocity (u_bg) and convection E field (e_bg)
# ---------------------------------------------------------------------------

@kernel function _calc_u_bg_kernel!(
        d_u, d_p,
        @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    )
    lin = @index(Global, Linear)
    if lin <= mx * my * mz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        eu = @inbounds d_u[fab_idx]
        if tx0 < Int(eu.valid_dims[1]) && ty0 < Int(eu.valid_dims[2]) && tz0 < Int(eu.valid_dims[3])
            i = Int(eu.valid_lo[1]) + tx0
            j = Int(eu.valid_lo[2]) + ty0
            k = Int(eu.valid_lo[3]) + tz0
            u_arr = eu.arr
            p_arr = @inbounds d_p[fab_idx].arr
            FT = eltype(u_arr)
            rho = @inbounds Float64(p_arr[i, j, k, LP.iRho_])
            if rho > 0.0
                inv_rho = 1.0 / rho
                @inbounds begin
                    u_arr[i, j, k, 1] = FT(Float64(p_arr[i, j, k, LP.iMx_]) * inv_rho)
                    u_arr[i, j, k, 2] = FT(Float64(p_arr[i, j, k, LP.iMy_]) * inv_rho)
                    u_arr[i, j, k, 3] = FT(Float64(p_arr[i, j, k, LP.iMz_]) * inv_rho)
                end
            end
        end
    end
end

@kernel function _fill_u_bg_dom_bny_kernel!(
        d_u, d_ns,
        @Const(has_disc::Bool), @Const(disc_p::LP._DiscFieldParams), @Const(time_f64::Float64),
        @Const(has_inflow::Bool), @Const(u_inf::NTuple{3, Float64}),
        @Const(plo::NTuple{3, Float64}), @Const(dx::NTuple{3, Float64}),
        @Const(dlo::NTuple{3, Int}), @Const(dhi::NTuple{3, Int}),
        @Const(is_per::NTuple{3, Bool}), @Const(is_fake_2d::Bool),
        @Const(fx::Int), @Const(fy::Int), @Const(fz::Int), @Const(nf::Int),
    )
    lin = @index(Global, Linear)
    if lin <= fx * fy * fz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, fx, fy, fz)
        u_arr = @inbounds d_u[fab_idx].arr
        nx = size(u_arr.data, 1); ny = size(u_arr.data, 2); nz = size(u_arr.data, 3)
        if tx0 < nx && ty0 < ny && tz0 < nz
            i = Int(u_arr.lo[1]) + tx0
            j = Int(u_arr.lo[2]) + ty0
            k = Int(u_arr.lo[3]) + tz0
            st = @inbounds d_ns[fab_idx].arr[i, j, k, 1]
            if Bit.is_domain_boundary(st)
                FT = eltype(u_arr)
                if has_disc
                    x = plo[1] + i * dx[1]
                    y = plo[2] + j * dx[2]
                    z = is_fake_2d ? plo[3] : (plo[3] + k * dx[3])
                    ux, uy, uz = LP._eval_disc_u_bulk_params(disc_p, (x, y, z), time_f64)
                    @inbounds begin
                        u_arr[i, j, k, 1] = FT(ux)
                        u_arr[i, j, k, 2] = FT(uy)
                        u_arr[i, j, k, 3] = FT(uz)
                    end
                elseif has_inflow
                    @inbounds begin
                        u_arr[i, j, k, 1] = FT(u_inf[1])
                        u_arr[i, j, k, 2] = FT(u_inf[2])
                        u_arr[i, j, k, 3] = FT(u_inf[3])
                    end
                else
                    ic = is_per[1] ? i : clamp(i, dlo[1], dhi[1])
                    jc = is_per[2] ? j : clamp(j, dlo[2], dhi[2])
                    kc = (is_fake_2d || is_per[3]) ? k : clamp(k, dlo[3], dhi[3])
                    @inbounds begin
                        u_arr[i, j, k, 1] = u_arr[ic, jc, kc, 1]
                        u_arr[i, j, k, 2] = u_arr[ic, jc, kc, 2]
                        u_arr[i, j, k, 3] = u_arr[ic, jc, kc, 3]
                    end
                end
            end
        end
    end
end

@kernel function _fill_e_bg_dom_bny_kernel!(
        d_e, d_ebc, d_u, d_b0, d_ns, @Const(has_b0::Bool),
        @Const(fx::Int), @Const(fy::Int), @Const(fz::Int), @Const(nf::Int),
    )
    lin = @index(Global, Linear)
    if lin <= fx * fy * fz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, fx, fy, fz)
        e_arr = @inbounds d_e[fab_idx].arr
        nx = size(e_arr.data, 1); ny = size(e_arr.data, 2); nz = size(e_arr.data, 3)
        if tx0 < nx && ty0 < ny && tz0 < nz
            i = Int(e_arr.lo[1]) + tx0
            j = Int(e_arr.lo[2]) + ty0
            k = Int(e_arr.lo[3]) + tz0
            st = @inbounds d_ns[fab_idx].arr[i, j, k, 1]
            if Bit.is_domain_boundary(st)
                FT = eltype(e_arr)
                eb_arr = @inbounds d_ebc[fab_idx].arr
                ex = @inbounds Float64(eb_arr[i, j, k, 1])
                ey = @inbounds Float64(eb_arr[i, j, k, 2])
                ez = @inbounds Float64(eb_arr[i, j, k, 3])
                if has_b0
                    b0_arr = @inbounds d_b0[fab_idx].arr
                    u_arr = @inbounds d_u[fab_idx].arr
                    @inbounds begin
                        b0x = Float64(b0_arr[i, j, k, 1])
                        b0y = Float64(b0_arr[i, j, k, 2])
                        b0z = Float64(b0_arr[i, j, k, 3])
                        ux = Float64(u_arr[i, j, k, 1])
                        uy = Float64(u_arr[i, j, k, 2])
                        uz = Float64(u_arr[i, j, k, 3])
                    end
                    ex += -uy * b0z + uz * b0y
                    ey += -uz * b0x + ux * b0z
                    ez += -ux * b0y + uy * b0x
                end
                @inbounds begin
                    e_arr[i, j, k, 1] = FT(ex)
                    e_arr[i, j, k, 2] = FT(ey)
                    e_arr[i, j, k, 3] = FT(ez)
                end
            end
        end
    end
end

@kernel function _copy_refined_nodes_3_kernel!(
        d_c, d_f, d_ns,
        @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    )
    lin = @index(Global, Linear)
    if lin <= mx * my * mz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        ec = @inbounds d_c[fab_idx]
        if tx0 < Int(ec.valid_dims[1]) && ty0 < Int(ec.valid_dims[2]) && tz0 < Int(ec.valid_dims[3])
            i = Int(ec.valid_lo[1]) + tx0
            j = Int(ec.valid_lo[2]) + ty0
            k = Int(ec.valid_lo[3]) + tz0
            if @inbounds Bit.is_refined(d_ns[fab_idx].arr[i, j, k, 1])
                c_arr = ec.arr
                f_arr = @inbounds d_f[fab_idx].arr
                @inbounds begin
                    c_arr[i, j, k, 1] = f_arr[i, j, k, 1]
                    c_arr[i, j, k, 2] = f_arr[i, j, k, 2]
                    c_arr[i, j, k, 3] = f_arr[i, j, k, 3]
                end
            end
        end
    end
end

@kernel function _calc_e_bg_kernel!(
        d_e, d_u, d_b, d_b0, @Const(has_b0::Bool),
        @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    )
    lin = @index(Global, Linear)
    if lin <= mx * my * mz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        ee = @inbounds d_e[fab_idx]
        if tx0 < Int(ee.valid_dims[1]) && ty0 < Int(ee.valid_dims[2]) && tz0 < Int(ee.valid_dims[3])
            i = Int(ee.valid_lo[1]) + tx0
            j = Int(ee.valid_lo[2]) + ty0
            k = Int(ee.valid_lo[3]) + tz0
            e_arr = ee.arr
            FT = eltype(e_arr)
            u_arr = @inbounds d_u[fab_idx].arr
            b_arr = @inbounds d_b[fab_idx].arr
            b0_arr = @inbounds d_b0[fab_idx].arr
            @inbounds begin
                bx = Float64(b_arr[i, j, k, 1]) + (has_b0 ? Float64(b0_arr[i, j, k, 1]) : 0.0)
                by = Float64(b_arr[i, j, k, 2]) + (has_b0 ? Float64(b0_arr[i, j, k, 2]) : 0.0)
                bz = Float64(b_arr[i, j, k, 3]) + (has_b0 ? Float64(b0_arr[i, j, k, 3]) : 0.0)
                ux = Float64(u_arr[i, j, k, 1])
                uy = Float64(u_arr[i, j, k, 2])
                uz = Float64(u_arr[i, j, k, 3])
                e_arr[i, j, k, 1] = FT(-uy * bz + uz * by)
                e_arr[i, j, k, 2] = FT(-uz * bx + ux * bz)
                e_arr[i, j, k, 3] = FT(-ux * by + uy * bx)
            end
        end
    end
end

function _gpu_fill_u_bg_domain_bny!(
        sim::LP.ImplicitPICSimulation, lev::Int, u_mf::AMReX.JlMultiFab, backend,
    )
    grid = sim.grid
    is_fake_2d = grid.is_fake_2d
    is_per = grid.config.is_periodic
    if all(d -> is_per[d] || (is_fake_2d && d == 3), 1:3)
        AMReX.fill_boundary!(u_mf, LP.geometry(grid, lev))
        LP.apply_fake2d_k_clamp!(u_mf, is_fake_2d)
        return nothing
    end
    drx, dry, drz = grid.domain_bounds[lev + 1]
    dlo = (first(drx), first(dry), first(drz))
    dhi = (last(drx) + 1, last(dry) + 1, last(drz) + 1)
    plo = LP.prob_lo(grid, lev)
    dx = LP.cell_size(grid, lev)
    disc = sim.disc_bc
    has_disc = disc !== nothing
    disc_p = has_disc ? LP._disc_field_params(disc) : _DUMMY_DISC_PARAMS
    icfg = sim.inflow_cfg

    has_inflow_u = false
    u_inf = (0.0, 0.0, 0.0)
    if icfg !== nothing
        for side_tup in (icfg.lo, icfg.hi), face_sp in side_tup
            face_sp === nothing && continue
            m_tot = 0.0; mx = 0.0; my = 0.0; mz = 0.0
            for sp_s in face_sp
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
        end
    end

    d_u, fdims = _get_desc_and_fabdims(u_mf)
    d_ns = _get_desc(grid.node_status[lev + 1])
    _launch_3d!(
        _fill_u_bg_dom_bny_kernel!, backend, Int(fdims[1]), Int(fdims[2]), Int(fdims[3]), d_u.n_fabs,
        d_u, d_ns, has_disc, disc_p, sim.time, has_inflow_u, u_inf, plo, dx, dlo, dhi, is_per, is_fake_2d,
        Int(fdims[1]), Int(fdims[2]), Int(fdims[3]), d_u.n_fabs,
    )
    AMReX.fill_boundary!(u_mf, LP.geometry(grid, lev))
    LP.apply_fake2d_k_clamp!(u_mf, is_fake_2d)
    return nothing
end

function _gpu_fill_e_bg_domain_bny!(
        sim::LP.ImplicitPICSimulation, lev::Int, e_mf::AMReX.JlMultiFab, u_mf::AMReX.JlMultiFab, backend,
    )
    grid = sim.grid
    is_fake_2d = grid.is_fake_2d
    is_per = grid.config.is_periodic
    if all(d -> is_per[d] || (is_fake_2d && d == 3), 1:3)
        AMReX.fill_boundary!(e_mf, LP.geometry(grid, lev))
        LP.apply_fake2d_k_clamp!(e_mf, is_fake_2d)
        return nothing
    end
    has_b0 = sim.b0 !== nothing
    AMReX.copy!(sim.smooth_scratch3[lev + 1], sim.node_E[lev + 1], 0, 0, 3, Int(AMReX.n_grow(sim.node_E[lev + 1])))
    LP._apply_sim_node_E_bc!(sim, lev, sim.smooth_scratch3[lev + 1]; time = sim.time, clamp_lev_boundary = (lev == 0))

    d_e, fdims = _get_desc_and_fabdims(e_mf)
    d_ebc = _get_desc(sim.smooth_scratch3[lev + 1])
    d_u = _get_desc(u_mf)
    d_b0 = has_b0 ? _get_desc(sim.b0.node_B0[lev + 1]) : d_u
    d_ns = _get_desc(grid.node_status[lev + 1])
    _launch_3d!(
        _fill_e_bg_dom_bny_kernel!, backend, Int(fdims[1]), Int(fdims[2]), Int(fdims[3]), d_e.n_fabs,
        d_e, d_ebc, d_u, d_b0, d_ns, has_b0, Int(fdims[1]), Int(fdims[2]), Int(fdims[3]), d_e.n_fabs,
    )
    AMReX.fill_boundary!(e_mf, LP.geometry(grid, lev))
    LP.apply_fake2d_k_clamp!(e_mf, is_fake_2d)
    return nothing
end

function _gpu_restrict_covered_nodes!(
        mfs::AbstractVector{<:AMReX.JlMultiFab},
        grid::LP.PICGrid,
        cache::LP._NodalShellCache,
        fill_dom_cb,
        backend,
    )
    nlev = LP.n_levels(grid)
    is_fake_2d = grid.is_fake_2d
    for flev in (nlev - 1):-1:1
        clev = flev - 1
        cgeom = LP.geometry(grid, clev)
        fgeom = LP.geometry(grid, flev)
        rx, ry, rz = Int32.(AMReX.ref_ratio_tuple(grid.amr, clev))
        _sync_and_override_sync!(mfs[flev + 1], grid.node_status[flev + 1], fgeom, 3)
        AMReX.fill_boundary!(mfs[flev + 1], fgeom)
        LP.apply_fake2d_k_clamp!(mfs[flev + 1], is_fake_2d)

        crse_of_fine, _, _ = LP._ensure_nodal_shell_level!(cache, grid, flev, 3)
        AMReX.set_val!(crse_of_fine, 0.0)
        AMReX.average_down_nodal!(mfs[flev + 1], crse_of_fine, rx, ry, rz, Int32(0))
        from_fine = LP.allocate_node_mf(grid, clev, 3, 0; init_val = 0.0)
        AMReX.sync_julia_stream!()
        AMReX.parallel_copy!(from_fine, crse_of_fine, cgeom; ncomp = 3, snghost = 0, dnghost = 0)

        d_c = _get_desc(mfs[clev + 1])
        d_f = _get_desc(from_fine)
        d_ns = _get_desc(grid.node_status[clev + 1])
        mx = Int(d_c.max_valid_dims[1]); my = Int(d_c.max_valid_dims[2]); mz = Int(d_c.max_valid_dims[3])
        _launch_3d!(
            _copy_refined_nodes_3_kernel!, backend, mx, my, mz, d_c.n_fabs,
            d_c, d_f, d_ns, mx, my, mz, d_c.n_fabs,
        )
        _sync_and_override_sync!(mfs[clev + 1], grid.node_status[clev + 1], cgeom, 3)
        fill_dom_cb(clev)
    end
    return nothing
end

function LP._gpu_update_u_bg_e_bg!(sim::LP.ImplicitPICSimulation)::Nothing
    grid = sim.grid
    nlev = LP.n_levels(grid)
    cfg = sim.solver_cfg
    is_fake_2d = grid.is_fake_2d
    ng_node = Int(AMReX.n_grow(sim.node_E[1]))
    u_bg = LP._ensure_node_mf_vec(sim.u_bg, grid, 3, ng_node)
    e_bg = LP._ensure_node_mf_vec(sim.e_bg, grid, 3, ng_node)
    sim.u_bg = u_bg
    sim.e_bg = e_bg
    cache = LP._ensure_nodal_shell_cache!(sim)

    _with_ext_stream(; sync_on_exit = true) do
        backend = _grid_backend(grid)
        tot_plasma = sim.node_plasma[end]
        for lev in 0:(nlev - 1)
            AMReX.set_val!(u_bg[lev + 1], 0.0)
            AMReX.set_val!(e_bg[lev + 1], 0.0)
            d_u = _get_desc(u_bg[lev + 1])
            d_p = _get_desc(tot_plasma[lev + 1])
            mx = Int(d_u.max_valid_dims[1]); my = Int(d_u.max_valid_dims[2]); mz = Int(d_u.max_valid_dims[3])
            _launch_3d!(
                _calc_u_bg_kernel!, backend, mx, my, mz, d_u.n_fabs,
                d_u, d_p, mx, my, mz, d_u.n_fabs,
            )
        end

        fill_u_dom = lev -> _gpu_fill_u_bg_domain_bny!(sim, lev, u_bg[lev + 1], backend)
        fill_e_dom = lev -> _gpu_fill_e_bg_domain_bny!(sim, lev, e_bg[lev + 1], u_bg[lev + 1], backend)
        fill_u_bny = function (lev::Int)
            if lev > 0
                LP.fill_fine_lev_bny_from_coarse!(u_bg[lev], u_bg[lev + 1], grid, lev, 3, cache)
                AMReX.fill_boundary!(u_bg[lev + 1], LP.geometry(grid, lev))
                LP.apply_fake2d_k_clamp!(u_bg[lev + 1], is_fake_2d)
            end
            fill_u_dom(lev)
            return nothing
        end

        if nlev > 1
            _gpu_restrict_covered_nodes!(u_bg, grid, cache, fill_u_dom, backend)
        end

        for lev in 0:(nlev - 1)
            fill_u_bny(lev)
            geom = LP.geometry(grid, lev)
            ng_u = Int(AMReX.n_grow(u_bg[lev + 1]))
            for pass in 0:(cfg.n_smooth_u_bg - 1)
                pass > 0 && fill_u_bny(lev)
                di = min((pass % 2) + 1, ng_u)
                di >= 1 && LP.smooth_multifab!(
                    u_bg[lev + 1], sim.smooth_scratch3[lev + 1], geom;
                    di = di, coef = 0.5, is_fake_2d = is_fake_2d,
                )
            end
        end

        if nlev > 1
            _gpu_restrict_covered_nodes!(u_bg, grid, cache, fill_u_dom, backend)
            for lev in 1:(nlev - 1)
                LP.fill_fine_lev_edge_from_coarse!(u_bg[lev], u_bg[lev + 1], grid, lev, 3, cache)
                LP.fill_fine_lev_bny_from_coarse!(u_bg[lev], u_bg[lev + 1], grid, lev, 3, cache)
                _sync_and_override_sync!(u_bg[lev + 1], grid.node_status[lev + 1], LP.geometry(grid, lev), 3)
                fill_u_dom(lev)
            end
        else
            fill_u_dom(0)
        end

        has_b0 = sim.b0 !== nothing
        for lev in 0:(nlev - 1)
            d_e = _get_desc(e_bg[lev + 1])
            d_u = _get_desc(u_bg[lev + 1])
            d_b = _get_desc(sim.node_B[lev + 1])
            d_b0 = has_b0 ? _get_desc(sim.b0.node_B0[lev + 1]) : d_b
            mx = Int(d_e.max_valid_dims[1]); my = Int(d_e.max_valid_dims[2]); mz = Int(d_e.max_valid_dims[3])
            _launch_3d!(
                _calc_e_bg_kernel!, backend, mx, my, mz, d_e.n_fabs,
                d_e, d_u, d_b, d_b0, has_b0, mx, my, mz, d_e.n_fabs,
            )
        end

        if nlev > 1
            _gpu_restrict_covered_nodes!(e_bg, grid, cache, fill_e_dom, backend)
            for lev in 1:(nlev - 1)
                LP.fill_fine_lev_bny_from_coarse!(e_bg[lev], e_bg[lev + 1], grid, lev, 3, cache)
                _sync_and_override_sync!(e_bg[lev + 1], grid.node_status[lev + 1], LP.geometry(grid, lev), 3)
                fill_e_dom(lev)
            end
        else
            fill_e_dom(0)
        end
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Plasma susceptibility chi_p & wake-interface upwind speeds
# ---------------------------------------------------------------------------

@kernel function _calc_node_chi_p_kernel!(
        d_chi, d_m, @Const(base0::Int), @Const(scale_c0::Float64),
        @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    )
    lin = @index(Global, Linear)
    if lin <= mx * my * mz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        ec = @inbounds d_chi[fab_idx]
        if tx0 < Int(ec.valid_dims[1]) && ty0 < Int(ec.valid_dims[2]) && tz0 < Int(ec.valid_dims[3])
            i = Int(ec.valid_lo[1]) + tx0
            j = Int(ec.valid_lo[2]) + ty0
            k = Int(ec.valid_lo[3]) + tz0
            c_arr = ec.arr
            m_arr = @inbounds d_m[fab_idx].arr
            FT = eltype(c_arr)
            @inbounds begin
                trM = (
                    Float64(m_arr[i, j, k, base0 + 1]) +
                        Float64(m_arr[i, j, k, base0 + 5]) +
                        Float64(m_arr[i, j, k, base0 + 9])
                ) / 3.0
                c_arr[i, j, k, 1] = FT(max(0.0, scale_c0 * trM))
            end
        end
    end
end

function LP._gpu_prepare_node_chi_p!(sim::LP.ImplicitPICSimulation, dt::Float64)::Nothing
    grid = sim.grid
    cfg = sim.solver_cfg
    nlev = LP.n_levels(grid)
    is_fake_2d = grid.is_fake_2d
    ng_node = Int(AMReX.n_grow(sim.node_E[1]))
    chi_mfs = LP._ensure_node_mf_vec(sim.node_chi_p, grid, 1, ng_node)
    sim.node_chi_p = chi_mfs
    c0 = LP.fourPI * cfg.theta * dt
    suscept_scale = is_fake_2d ? 2.25 : 3.375
    base0 = LP.stencil_offset_to_idx(0, 0, 0, is_fake_2d) * 9

    _with_ext_stream(; sync_on_exit = true) do
        backend = _grid_backend(grid)
        for lev in 0:(nlev - 1)
            geom = LP.geometry(grid, lev)
            chi_mf = chi_mfs[lev + 1]
            AMReX.set_val!(chi_mf, 0.0)
            d_chi = _get_desc(chi_mf)
            d_m = _get_desc(sim.node_mm[lev + 1])
            mx = Int(d_chi.max_valid_dims[1]); my = Int(d_chi.max_valid_dims[2]); mz = Int(d_chi.max_valid_dims[3])
            _launch_3d!(
                _calc_node_chi_p_kernel!, backend, mx, my, mz, d_chi.n_fabs,
                d_chi, d_m, base0, suscept_scale * c0, mx, my, mz, d_chi.n_fabs,
            )
            _sync_and_override_sync!(chi_mf, grid.node_status[lev + 1], geom, 1)
            AMReX.fill_boundary!(chi_mf, geom)
            LP.apply_fake2d_k_clamp!(chi_mf, is_fake_2d)
        end
        if cfg.composite_amr
            cache = LP._ensure_nodal_shell_cache!(sim)
            for clev in (nlev - 2):-1:0
                LP.sum_two_lev_interface_node!(chi_mfs[clev + 1], chi_mfs[clev + 2], grid, clev, cache)
                AMReX.fill_boundary!(chi_mfs[clev + 1], LP.geometry(grid, clev))
                AMReX.fill_boundary!(chi_mfs[clev + 2], LP.geometry(grid, clev + 1))
                LP.apply_fake2d_k_clamp!(chi_mfs[clev + 1], is_fake_2d)
                LP.apply_fake2d_k_clamp!(chi_mfs[clev + 2], is_fake_2d)
            end
        end
    end
    return nothing
end

@kernel function _init_upwind_E_speed_grown_kernel!(
        d_u, d_ub, @Const(fx::Int), @Const(fy::Int), @Const(fz::Int), @Const(nf::Int),
    )
    lin = @index(Global, Linear)
    if lin <= fx * fy * fz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, fx, fy, fz)
        u_arr = @inbounds d_u[fab_idx].arr
        nx = size(u_arr.data, 1); ny = size(u_arr.data, 2); nz = size(u_arr.data, 3)
        if tx0 < nx && ty0 < ny && tz0 < nz
            i = Int(u_arr.lo[1]) + tx0
            j = Int(u_arr.lo[2]) + ty0
            k = Int(u_arr.lo[3]) + tz0
            ub_arr = @inbounds d_ub[fab_idx].arr
            FT = eltype(u_arr)
            @inbounds begin
                ux = Float64(ub_arr[i, j, k, 1])
                uy = Float64(ub_arr[i, j, k, 2])
                uz = Float64(ub_arr[i, j, k, 3])
                u_arr[i, j, k, 1] = FT(sqrt(ux * ux + uy * uy + uz * uz))
            end
        end
    end
end

@kernel function _apply_upwind_E_chi_valid_kernel!(
        d_u, d_chi, @Const(has_chi::Bool),
        @Const(c_vac_lev::Float64), @Const(c_stag::Float64),
        @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    )
    lin = @index(Global, Linear)
    if lin <= mx * my * mz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        eu = @inbounds d_u[fab_idx]
        if tx0 < Int(eu.valid_dims[1]) && ty0 < Int(eu.valid_dims[2]) && tz0 < Int(eu.valid_dims[3])
            i = Int(eu.valid_lo[1]) + tx0
            j = Int(eu.valid_lo[2]) + ty0
            k = Int(eu.valid_lo[3]) + tz0
            u_arr = eu.arr
            FT = eltype(u_arr)
            chi_p = has_chi ? Float64(@inbounds d_chi[fab_idx].arr[i, j, k, 1]) : 0.0
            c_vac = c_vac_lev / (1.0 + chi_p)
            @inbounds begin
                u0 = Float64(u_arr[i, j, k, 1])
                u_arr[i, j, k, 1] = FT(max(max(u0, c_vac), c_stag))
            end
        end
    end
end

@kernel function _clamp_upwind_E_dom_bny_kernel!(
        d_u, d_ns, @Const(dlo::NTuple{3, Int}), @Const(dhi::NTuple{3, Int}),
        @Const(is_per::NTuple{3, Bool}), @Const(max_d::Int),
        @Const(fx::Int), @Const(fy::Int), @Const(fz::Int), @Const(nf::Int),
    )
    lin = @index(Global, Linear)
    if lin <= fx * fy * fz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, fx, fy, fz)
        u_arr = @inbounds d_u[fab_idx].arr
        nx = size(u_arr.data, 1); ny = size(u_arr.data, 2); nz = size(u_arr.data, 3)
        if tx0 < nx && ty0 < ny && tz0 < nz
            i = Int(u_arr.lo[1]) + tx0
            j = Int(u_arr.lo[2]) + ty0
            k = Int(u_arr.lo[3]) + tz0
            if @inbounds Bit.is_domain_boundary(d_ns[fab_idx].arr[i, j, k, 1])
                ic = is_per[1] ? i : clamp(i, dlo[1], dhi[1])
                jc = is_per[2] ? j : clamp(j, dlo[2], dhi[2])
                kc = (max_d < 3 || is_per[3]) ? k : clamp(k, dlo[3], dhi[3])
                @inbounds u_arr[i, j, k, 1] = max(u_arr[i, j, k, 1], u_arr[ic, jc, kc, 1])
            end
        end
    end
end

function LP._gpu_prepare_upwind_E_speed!(sim::LP.ImplicitPICSimulation, dt::Float64)::Nothing
    grid = sim.grid
    nlev = LP.n_levels(grid)
    sim.u_bg === nothing && LP._gpu_update_u_bg_e_bg!(sim)
    is_fake_2d = grid.is_fake_2d
    max_d = is_fake_2d ? 2 : 3
    ng_node = Int(AMReX.n_grow(sim.node_E[1]))
    u_upw = LP._ensure_node_mf_vec(sim.u_upwind_E, grid, 1, ng_node)
    sim.u_upwind_E = u_upw
    chi_mfs = sim.node_chi_p
    is_per = grid.config.is_periodic

    _with_ext_stream(; sync_on_exit = true) do
        backend = _grid_backend(grid)
        for lev in 0:(nlev - 1)
            geom = LP.geometry(grid, lev)
            inv_dx = LP.inv_cell_size(grid, lev)
            max_inv_dx = is_fake_2d ? max(inv_dx[1], inv_dx[2]) : max(inv_dx[1], inv_dx[2], inv_dx[3])
            c_vac_lev = 0.8 * min(1.0, dt * max_inv_dx)
            c_stag = 0.015 * min(1.0, 1.0 / (dt * max_inv_dx))
            has_chi = chi_mfs !== nothing && lev < length(chi_mfs)

            d_u, fdims = _get_desc_and_fabdims(u_upw[lev + 1])
            d_ub = _get_desc(sim.u_bg[lev + 1])
            d_chi = has_chi ? _get_desc(chi_mfs[lev + 1]) : d_u
            _launch_3d!(
                _init_upwind_E_speed_grown_kernel!, backend,
                Int(fdims[1]), Int(fdims[2]), Int(fdims[3]), d_u.n_fabs,
                d_u, d_ub, Int(fdims[1]), Int(fdims[2]), Int(fdims[3]), d_u.n_fabs,
            )
            mx = Int(d_u.max_valid_dims[1]); my = Int(d_u.max_valid_dims[2]); mz = Int(d_u.max_valid_dims[3])
            _launch_3d!(
                _apply_upwind_E_chi_valid_kernel!, backend, mx, my, mz, d_u.n_fabs,
                d_u, d_chi, has_chi, c_vac_lev, c_stag, mx, my, mz, d_u.n_fabs,
            )
            _sync_and_override_sync!(u_upw[lev + 1], grid.node_status[lev + 1], geom, 1)
            AMReX.fill_boundary!(u_upw[lev + 1], geom)
            LP.apply_fake2d_k_clamp!(u_upw[lev + 1], is_fake_2d)
        end

        cache = LP._ensure_nodal_shell_cache!(sim)
        for lev in 0:(nlev - 1)
            geom = LP.geometry(grid, lev)
            umf = u_upw[lev + 1]
            if lev > 0
                LP.fill_fine_lev_bny_from_coarse!(u_upw[lev], umf, grid, lev, 1, cache)
                AMReX.fill_boundary!(umf, geom)
                LP.apply_fake2d_k_clamp!(umf, is_fake_2d)
            end
            drx, dry, drz = grid.domain_bounds[lev + 1]
            dlo = (first(drx), first(dry), first(drz))
            dhi = (last(drx) + 1, last(dry) + 1, last(drz) + 1)
            d_u, fdims = _get_desc_and_fabdims(umf)
            d_ns = _get_desc(grid.node_status[lev + 1])
            _launch_3d!(
                _clamp_upwind_E_dom_bny_kernel!, backend,
                Int(fdims[1]), Int(fdims[2]), Int(fdims[3]), d_u.n_fabs,
                d_u, d_ns, dlo, dhi, is_per, max_d,
                Int(fdims[1]), Int(fdims[2]), Int(fdims[3]), d_u.n_fabs,
            )
            AMReX.fill_boundary!(umf, geom)
            LP.apply_fake2d_k_clamp!(umf, is_fake_2d)
        end
    end
    return nothing
end

@kernel function _calc_curl_upwind_vac_kernel!(
        d_a, d_chi, @Const(has_chi::Bool),
        @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    )
    lin = @index(Global, Linear)
    if lin <= mx * my * mz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        ea = @inbounds d_a[fab_idx]
        if tx0 < Int(ea.valid_dims[1]) && ty0 < Int(ea.valid_dims[2]) && tz0 < Int(ea.valid_dims[3])
            i = Int(ea.valid_lo[1]) + tx0
            j = Int(ea.valid_lo[2]) + ty0
            k = Int(ea.valid_lo[3]) + tz0
            a_arr = ea.arr
            FT = eltype(a_arr)
            chi_p = has_chi ? Float64(@inbounds d_chi[fab_idx].arr[i, j, k, 1]) : 0.0
            @inbounds a_arr[i, j, k, 1] = FT(0.05 / (1.0 + chi_p * chi_p))
        end
    end
end

function LP._gpu_prepare_curl_upwind_vac_speed!(sim::LP.ImplicitPICSimulation)::Nothing
    grid = sim.grid
    nlev = LP.n_levels(grid)
    is_fake_2d = grid.is_fake_2d
    ng_node = Int(AMReX.n_grow(sim.node_E[1]))
    avac_mfs = LP._ensure_node_mf_vec(sim.a_vac_upwind_B, grid, 1, ng_node)
    sim.a_vac_upwind_B = avac_mfs
    chi_mfs = sim.node_chi_p

    _with_ext_stream(; sync_on_exit = true) do
        backend = _grid_backend(grid)
        for lev in 0:(nlev - 1)
            geom = LP.geometry(grid, lev)
            has_chi = chi_mfs !== nothing && lev < length(chi_mfs)
            amf = avac_mfs[lev + 1]
            AMReX.set_val!(amf, 0.0)
            d_a = _get_desc(amf)
            d_chi = has_chi ? _get_desc(chi_mfs[lev + 1]) : d_a
            mx = Int(d_a.max_valid_dims[1]); my = Int(d_a.max_valid_dims[2]); mz = Int(d_a.max_valid_dims[3])
            _launch_3d!(
                _calc_curl_upwind_vac_kernel!, backend, mx, my, mz, d_a.n_fabs,
                d_a, d_chi, has_chi, mx, my, mz, d_a.n_fabs,
            )
            _sync_and_override_sync!(amf, grid.node_status[lev + 1], geom, 1)
            AMReX.fill_boundary!(amf, geom)
            LP.apply_fake2d_k_clamp!(amf, is_fake_2d)
        end

        cache = LP._ensure_nodal_shell_cache!(sim)
        for lev in 1:(nlev - 1)
            LP.fill_fine_lev_bny_from_coarse!(avac_mfs[lev], avac_mfs[lev + 1], grid, lev, 1, cache)
            AMReX.fill_boundary!(avac_mfs[lev + 1], LP.geometry(grid, lev))
            LP.apply_fake2d_k_clamp!(avac_mfs[lev + 1], is_fake_2d)
        end
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Upwind-E matrix-vector term & diagonal helper (shared with implicit_kernels)
# ---------------------------------------------------------------------------

@inline function _gpu_upwind_E_face_speed(
        i::Int, j::Int, k::Int, di::Int, dj::Int, dk::Int, dir::Int,
        has_cs::Bool, cs_arr, has_ub::Bool, ub_arr,
        c_max::Float64, floor_v::Float64,
    )::Tuple{Float64, Float64}
    if c_max > 0.0
        return (c_max, c_max)
    end
    @inbounds if has_cs
        u0 = Float64(cs_arr[i, j, k, 1])
        ul = max(floor_v, 0.5 * (Float64(cs_arr[i - di, j - dj, k - dk, 1]) + u0))
        ur = max(floor_v, 0.5 * (u0 + Float64(cs_arr[i + di, j + dj, k + dk, 1])))
        return (ul, ur)
    elseif has_ub
        ul = abs(0.5 * (Float64(ub_arr[i - di, j - dj, k - dk, dir]) + Float64(ub_arr[i, j, k, dir])))
        ur = abs(0.5 * (Float64(ub_arr[i, j, k, dir]) + Float64(ub_arr[i + di, j + dj, k + dk, dir])))
        return (ul, ur)
    end
    return (0.0, 0.0)
end

@inline function _gpu_upwind_E_diag_at(
        i::Int, j::Int, k::Int,
        has_cs::Bool, cs_arr, has_ub::Bool, ub_arr, has_le::Bool, le_arr,
        coe::Float64, c_max::Float64, floor_v::Float64, lim_th::Float64,
        is_fake_2d::Bool,
    )::NTuple{3, Float64}
    d1 = 0.0; d2 = 0.0; d3 = 0.0
    max_d = is_fake_2d ? 2 : 3
    if has_le
        lx_lo = Int(le_arr.lo[1]); lx_hi = lx_lo + size(le_arr.data, 1) - 1
        ly_lo = Int(le_arr.lo[2]); ly_hi = ly_lo + size(le_arr.data, 2) - 1
        lz_lo = Int(le_arr.lo[3]); lz_hi = lz_lo + size(le_arr.data, 3) - 1
    else
        lx_lo = 0; lx_hi = 0; ly_lo = 0; ly_hi = 0; lz_lo = 0; lz_hi = 0
    end
    @inbounds for dir in 1:max_d
        di = dir == 1 ? 1 : 0
        dj = dir == 2 ? 1 : 0
        dk = dir == 3 ? 1 : 0
        ul, ur = _gpu_upwind_E_face_speed(i, j, k, di, dj, dk, dir, has_cs, cs_arr, has_ub, ub_arr, c_max, floor_v)
        if has_le
            i2 = clamp(i - 2 * di, lx_lo, lx_hi)
            j2 = clamp(j - 2 * dj, ly_lo, ly_hi)
            k2 = clamp(k - 2 * dk, lz_lo, lz_hi)
            cR1 = LP._limiter_theta(lim_th, Float64(le_arr[i - di, j - dj, k - dk, 1]), Float64(le_arr[i, j, k, 1]), Float64(le_arr[i + di, j + dj, k + dk, 1]))
            cL1 = LP._limiter_theta(lim_th, Float64(le_arr[i2, j2, k2, 1]), Float64(le_arr[i - di, j - dj, k - dk, 1]), Float64(le_arr[i, j, k, 1]))
            cR2 = LP._limiter_theta(lim_th, Float64(le_arr[i - di, j - dj, k - dk, 2]), Float64(le_arr[i, j, k, 2]), Float64(le_arr[i + di, j + dj, k + dk, 2]))
            cL2 = LP._limiter_theta(lim_th, Float64(le_arr[i2, j2, k2, 2]), Float64(le_arr[i - di, j - dj, k - dk, 2]), Float64(le_arr[i, j, k, 2]))
            cR3 = LP._limiter_theta(lim_th, Float64(le_arr[i - di, j - dj, k - dk, 3]), Float64(le_arr[i, j, k, 3]), Float64(le_arr[i + di, j + dj, k + dk, 3]))
            cL3 = LP._limiter_theta(lim_th, Float64(le_arr[i2, j2, k2, 3]), Float64(le_arr[i - di, j - dj, k - dk, 3]), Float64(le_arr[i, j, k, 3]))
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

@kernel function _add_upwind_E_matvec_kernel!(
        d_out, d_vec, d_lim,
        @Const(has_cs::Bool), d_cs, @Const(has_ub::Bool), d_ub,
        @Const(coe1::Float64), @Const(lim_th::Float64), @Const(c_max::Float64),
        @Const(floor_v::Float64), @Const(max_d::Int),
        @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    )
    lin = @index(Global, Linear)
    if lin <= mx * my * mz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        eo = @inbounds d_out[fab_idx]
        if tx0 < Int(eo.valid_dims[1]) && ty0 < Int(eo.valid_dims[2]) && tz0 < Int(eo.valid_dims[3])
            i = Int(eo.valid_lo[1]) + tx0
            j = Int(eo.valid_lo[2]) + ty0
            k = Int(eo.valid_lo[3]) + tz0
            res = eo.arr
            FT = eltype(res)
            e_arr = @inbounds d_vec[fab_idx].arr
            lim_arr = @inbounds d_lim[fab_idx].arr
            cs_arr = @inbounds d_cs[fab_idx].arr
            ub_arr = @inbounds d_ub[fab_idx].arr
            lx_lo = Int(lim_arr.lo[1]); lx_hi = lx_lo + size(lim_arr.data, 1) - 1
            ly_lo = Int(lim_arr.lo[2]); ly_hi = ly_lo + size(lim_arr.data, 2) - 1
            lz_lo = Int(lim_arr.lo[3]); lz_hi = lz_lo + size(lim_arr.data, 3) - 1
            @inbounds for c in 1:3
                acc = 0.0
                for dir in 1:max_d
                    di = dir == 1 ? 1 : 0
                    dj = dir == 2 ? 1 : 0
                    dk = dir == 3 ? 1 : 0
                    i2 = clamp(i - 2 * di, lx_lo, lx_hi)
                    j2 = clamp(j - 2 * dj, ly_lo, ly_hi)
                    k2 = clamp(k - 2 * dk, lz_lo, lz_hi)
                    cR = LP._limiter_theta(
                        lim_th,
                        Float64(lim_arr[i - di, j - dj, k - dk, c]),
                        Float64(lim_arr[i, j, k, c]),
                        Float64(lim_arr[i + di, j + dj, k + dk, c]),
                    )
                    cL = LP._limiter_theta(
                        lim_th,
                        Float64(lim_arr[i2, j2, k2, c]),
                        Float64(lim_arr[i - di, j - dj, k - dk, c]),
                        Float64(lim_arr[i, j, k, c]),
                    )
                    ul, ur = _gpu_upwind_E_face_speed(i, j, k, di, dj, dk, dir, has_cs, cs_arr, has_ub, ub_arr, c_max, floor_v)
                    e0 = Float64(e_arr[i, j, k, c])
                    ep = Float64(e_arr[i + di, j + dj, k + dk, c])
                    em = Float64(e_arr[i - di, j - dj, k - dk, c])
                    acc += cR * ur * (ep - e0) - cL * ul * (e0 - em)
                end
                res[i, j, k, c] += FT(coe1 * acc)
            end
        end
    end
end

function LP._gpu_add_upwind_E_matvec!(
        sim::LP.ImplicitPICSimulation,
        vec_mf::AMReX.JlMultiFab,
        out_mf::AMReX.JlMultiFab,
        lev::Int,
        dt::Float64,
    )::Nothing
    grid = sim.grid
    cfg = sim.solver_cfg
    max_d = grid.is_fake_2d ? 2 : 3
    dx0 = LP.cell_size(grid, lev)[1]
    coe1 = -0.5 * cfg.theta * dt / dx0
    lim_th = cfg.limiter_theta_E
    c_max = cfg.c_max_E
    has_cs = (c_max <= 0.0) && (sim.u_upwind_E !== nothing) && (lev < length(sim.u_upwind_E))
    has_ub = !has_cs && c_max <= 0.0 && sim.u_bg !== nothing && lev < length(sim.u_bg)
    floor_v = (cfg.use_upwind_B && cfg.fixed_upwind_vel > 0.0) ? cfg.fixed_upwind_vel : 0.0
    lim_mf = cfg.use_lagged_limiter ? sim.node_E[lev + 1] : vec_mf

    _with_ext_stream(; sync_on_exit = true) do
        backend = _grid_backend(grid)
        d_out = _get_desc(out_mf)
        d_vec = _get_desc(vec_mf)
        d_lim = _get_desc(lim_mf)
        d_cs = has_cs ? _get_desc(sim.u_upwind_E[lev + 1]) : d_out
        d_ub = has_ub ? _get_desc(sim.u_bg[lev + 1]) : d_out
        mx = Int(d_out.max_valid_dims[1]); my = Int(d_out.max_valid_dims[2]); mz = Int(d_out.max_valid_dims[3])
        _launch_3d!(
            _add_upwind_E_matvec_kernel!, backend, mx, my, mz, d_out.n_fabs,
            d_out, d_vec, d_lim, has_cs, d_cs, has_ub, d_ub,
            coe1, lim_th, c_max, floor_v, max_d, mx, my, mz, d_out.n_fabs,
        )
    end
    return nothing
end

# ---------------------------------------------------------------------------
# MUSCL curl-form upwind B, ghost curl-upwind B & body-interior zeroing
# ---------------------------------------------------------------------------

@inline function _gpu_apply_curl_upwind_increment!(
        e_arr, i::Int, j::Int, k::Int, dir::Int, half_a::Float64,
        jx::Float64, jy::Float64, jz::Float64,
    )
    FT = eltype(e_arr)
    @inbounds if dir == 1
        e_arr[i, j, k, 2] -= FT(half_a * jz)
        e_arr[i, j, k, 3] += FT(half_a * jy)
    elseif dir == 2
        e_arr[i, j, k, 1] += FT(half_a * jz)
        e_arr[i, j, k, 3] -= FT(half_a * jx)
    else
        e_arr[i, j, k, 1] -= FT(half_a * jy)
        e_arr[i, j, k, 2] += FT(half_a * jx)
    end
    return nothing
end

@inline function _gpu_muscl_slope_at(
        b_arr, ii::Int, jj::Int, kk::Int, c::Int, di::Int, dj::Int, dk::Int,
        bilo::Int, bihi::Int, bjlo::Int, bjhi::Int, bklo::Int, bkhi::Int, lim_type::Int,
    )::Float64
    i0 = clamp(ii, bilo, bihi); j0 = clamp(jj, bjlo, bjhi); k0 = clamp(kk, bklo, bkhi)
    im = clamp(ii - di, bilo, bihi); jm = clamp(jj - dj, bjlo, bjhi); km = clamp(kk - dk, bklo, bkhi)
    ip = clamp(ii + di, bilo, bihi); jp = clamp(jj + dj, bjlo, bjhi); kp = clamp(kk + dk, bklo, bkhi)
    @inbounds begin
        bm = Float64(b_arr[im, jm, km, c])
        b0 = Float64(b_arr[i0, j0, k0, c])
        bp = Float64(b_arr[ip, jp, kp, c])
    end
    return LP._muscl_pe_slope(lim_type, b0 - bm, bp - b0)
end

@kernel function _add_curl_upwind_E_muscl_kernel!(
        d_e, d_b, d_cs,
        @Const(has_ub::Bool), d_ub, @Const(has_av::Bool), d_av,
        @Const(inv_dx::NTuple{3, Float64}), @Const(dt::Float64),
        @Const(fixed_v::Float64), @Const(lim_type::Int),
        @Const(is_fake_2d::Bool), @Const(use_body::Bool),
        @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    )
    lin = @index(Global, Linear)
    if lin <= mx * my * mz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        ee = @inbounds d_e[fab_idx]
        if tx0 < Int(ee.valid_dims[1]) && ty0 < Int(ee.valid_dims[2]) && tz0 < Int(ee.valid_dims[3])
            i = Int(ee.valid_lo[1]) + tx0
            j = Int(ee.valid_lo[2]) + ty0
            k = Int(ee.valid_lo[3]) + tz0
            e_arr = ee.arr
            b_arr = @inbounds d_b[fab_idx].arr
            cs_arr = @inbounds d_cs[fab_idx].arr
            ub_arr = @inbounds d_ub[fab_idx].arr
            av_arr = @inbounds d_av[fab_idx].arr
            bilo = Int(b_arr.lo[1]); bihi = bilo + size(b_arr.data, 1) - 1
            bjlo = Int(b_arr.lo[2]); bjhi = bjlo + size(b_arr.data, 2) - 1
            bklo = Int(b_arr.lo[3]); bkhi = bklo + size(b_arr.data, 3) - 1
            max_d = is_fake_2d ? 2 : 3
            @inbounds for dir in 1:max_d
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
                    sL1 = _gpu_muscl_slope_at(b_arr, ci - di, cj - dj, ck - dk, 1, di, dj, dk, bilo, bihi, bjlo, bjhi, bklo, bkhi, lim_type)
                    sR1 = _gpu_muscl_slope_at(b_arr, ci, cj, ck, 1, di, dj, dk, bilo, bihi, bjlo, bjhi, bklo, bkhi, lim_type)
                    sL2 = _gpu_muscl_slope_at(b_arr, ci - di, cj - dj, ck - dk, 2, di, dj, dk, bilo, bihi, bjlo, bjhi, bklo, bkhi, lim_type)
                    sR2 = _gpu_muscl_slope_at(b_arr, ci, cj, ck, 2, di, dj, dk, bilo, bihi, bjlo, bjhi, bklo, bkhi, lim_type)
                    sL3 = _gpu_muscl_slope_at(b_arr, ci - di, cj - dj, ck - dk, 3, di, dj, dk, bilo, bihi, bjlo, bjhi, bklo, bkhi, lim_type)
                    sR3 = _gpu_muscl_slope_at(b_arr, ci, cj, ck, 3, di, dj, dk, bilo, bihi, bjlo, bjhi, bklo, bkhi, lim_type)
                    bm1 = Float64(b_arr[ci - di, cj - dj, ck - dk, 1]); b01 = Float64(b_arr[ci, cj, ck, 1])
                    bm2 = Float64(b_arr[ci - di, cj - dj, ck - dk, 2]); b02 = Float64(b_arr[ci, cj, ck, 2])
                    bm3 = Float64(b_arr[ci - di, cj - dj, ck - dk, 3]); b03 = Float64(b_arr[ci, cj, ck, 3])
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
                    av = has_ub ? abs(Float64(ub_arr[i, j, k, dir])) : 0.0
                    has_av && (av = max(av, Float64(av_arr[i, j, k, 1])))
                    av
                end
                max_a = 1.0 / (dt * inv_dx[dir])
                a = min(a, max_a)
                _gpu_apply_curl_upwind_increment!(e_arr, i, j, k, dir, 0.5 * a, jx, jy, jz)
            end
        end
    end
end

function LP._gpu_add_curl_upwind_E_muscl!(
        sim::LP.ImplicitPICSimulation,
        node_emf_lev::AMReX.JlMultiFab,
        lev::Int,
        dt::Float64,
    )::Nothing
    grid = sim.grid
    cfg = sim.solver_cfg
    is_fake_2d = grid.is_fake_2d
    inv_dx = LP.inv_cell_size(grid, lev)
    lim_type = cfg.limiter_theta_B <= 0.0 ? 0 : (cfg.limiter_theta_B <= 1.0 ? 1 : 3)
    fixed_v = cfg.fixed_upwind_vel
    has_ub = sim.u_bg !== nothing && lev < length(sim.u_bg)
    has_av = (fixed_v <= 0.0) && (LP.n_levels(grid) > 1) &&
        (sim.a_vac_upwind_B !== nothing) && (lev < length(sim.a_vac_upwind_B))
    use_body = grid.config.use_body

    _with_ext_stream(; sync_on_exit = true) do
        backend = _grid_backend(grid)
        d_e = _get_desc(node_emf_lev)
        d_b = _get_desc(sim.center_B[lev + 1])
        d_cs = _get_desc(grid.cell_status[lev + 1])
        d_ub = has_ub ? _get_desc(sim.u_bg[lev + 1]) : d_e
        d_av = has_av ? _get_desc(sim.a_vac_upwind_B[lev + 1]) : d_e
        mx = Int(d_e.max_valid_dims[1]); my = Int(d_e.max_valid_dims[2]); mz = Int(d_e.max_valid_dims[3])
        _launch_3d!(
            _add_curl_upwind_E_muscl_kernel!, backend, mx, my, mz, d_e.n_fabs,
            d_e, d_b, d_cs, has_ub, d_ub, has_av, d_av,
            inv_dx, dt, fixed_v, lim_type, is_fake_2d, use_body,
            mx, my, mz, d_e.n_fabs,
        )
    end
    return nothing
end

@kernel function _add_ghost_curl_upwind_E_kernel!(
        d_e, d_b, d_ns,
        @Const(has_ub::Bool), d_ub, @Const(has_av::Bool), d_av,
        @Const(inv_dx::NTuple{3, Float64}), @Const(dt::Float64),
        @Const(fixed_v::Float64), @Const(is_fake_2d::Bool), @Const(g_z::Int),
        @Const(fx::Int), @Const(fy::Int), @Const(fz::Int), @Const(nf::Int),
    )
    lin = @index(Global, Linear)
    if lin <= fx * fy * fz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, fx, fy, fz)
        ee = @inbounds d_e[fab_idx]
        nx = Int(ee.valid_dims[1]) + 2
        ny = Int(ee.valid_dims[2]) + 2
        nz = Int(ee.valid_dims[3]) + 2 * g_z
        if tx0 < nx && ty0 < ny && tz0 < nz
            i = Int(ee.valid_lo[1]) - 1 + tx0
            j = Int(ee.valid_lo[2]) - 1 + ty0
            k = Int(ee.valid_lo[3]) - g_z + tz0
            st = @inbounds d_ns[fab_idx].arr[i, j, k, 1]
            if LP._is_outer_ghost(st) && !Bit.is_body(st)
                e_arr = ee.arr
                b_arr = @inbounds d_b[fab_idx].arr
                ub_arr = @inbounds d_ub[fab_idx].arr
                av_arr = @inbounds d_av[fab_idx].arr
                bilo = Int(b_arr.lo[1]); bihi = bilo + size(b_arr.data, 1) - 1
                bjlo = Int(b_arr.lo[2]); bjhi = bjlo + size(b_arr.data, 2) - 1
                bklo = Int(b_arr.lo[3]); bkhi = bklo + size(b_arr.data, 3) - 1
                max_d = is_fake_2d ? 2 : 3
                @inbounds for dir in 1:max_d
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
                        jx += Float64(b_arr[ci, cj, ck, 1]) - Float64(b_arr[mi, mj, mk, 1])
                        jy += Float64(b_arr[ci, cj, ck, 2]) - Float64(b_arr[mi, mj, mk, 2])
                        jz += Float64(b_arr[ci, cj, ck, 3]) - Float64(b_arr[mi, mj, mk, 3])
                        nc += 1
                    end
                    nc == 0 && continue
                    inv_n = 1.0 / nc
                    jx *= inv_n; jy *= inv_n; jz *= inv_n
                    a = if fixed_v > 0.0
                        fixed_v
                    elseif has_ub
                        ux = Float64(ub_arr[i, j, k, 1])
                        uy = Float64(ub_arr[i, j, k, 2])
                        uz = Float64(ub_arr[i, j, k, 3])
                        sqrt(ux * ux + uy * uy + uz * uz)
                    else
                        0.0
                    end
                    if has_av
                        a = max(a, Float64(av_arr[i, j, k, 1]))
                    end
                    max_a = 1.0 / (dt * inv_dx[dir])
                    a = min(a, max_a)
                    _gpu_apply_curl_upwind_increment!(e_arr, i, j, k, dir, 0.5 * a, jx, jy, jz)
                end
            end
        end
    end
end

function LP._gpu_add_ghost_curl_upwind_E!(
        sim::LP.ImplicitPICSimulation,
        node_emf_lev::AMReX.JlMultiFab,
        lev::Int,
        dt::Float64,
    )::Nothing
    grid = sim.grid
    cfg = sim.solver_cfg
    is_fake_2d = grid.is_fake_2d
    g_z = is_fake_2d ? 0 : 1
    inv_dx = LP.inv_cell_size(grid, lev)
    fixed_v = cfg.fixed_upwind_vel
    has_ub = sim.u_bg !== nothing && lev < length(sim.u_bg)
    has_av = (fixed_v <= 0.0) && (LP.n_levels(grid) > 1) &&
        (sim.a_vac_upwind_B !== nothing) && (lev < length(sim.a_vac_upwind_B))
    geom = LP.geometry(grid, lev)
    cB = sim.center_B[lev + 1]
    ng_b = Int(AMReX.n_grow(cB))

    _with_ext_stream(; sync_on_exit = true) do
        backend = _grid_backend(grid)
        b_sync = LP.allocate_cell_mf(grid, lev, 3, ng_b; init_val = 0.0)
        AMReX.copy!(b_sync, cB, 0, 0, 3, ng_b)
        if ng_b >= 1
            AMReX.sync_julia_stream!()
            AMReX.parallel_copy!(b_sync, cB, geom; ncomp = 3, snghost = 1, dnghost = ng_b, outer_to_inner = true)
            AMReX.copy!(b_sync, cB, 0, 0, 3, 0)
        end
        AMReX.fill_boundary!(b_sync, geom)
        LP.apply_fake2d_k_clamp!(b_sync, is_fake_2d)

        d_e = _get_desc(node_emf_lev)
        d_b = _get_desc(b_sync)
        d_ns = _get_desc(grid.node_status[lev + 1])
        d_ub = has_ub ? _get_desc(sim.u_bg[lev + 1]) : d_e
        d_av = has_av ? _get_desc(sim.a_vac_upwind_B[lev + 1]) : d_e
        fx = Int(d_e.max_valid_dims[1]) + 2
        fy = Int(d_e.max_valid_dims[2]) + 2
        fz = Int(d_e.max_valid_dims[3]) + 2 * g_z
        _launch_3d!(
            _add_ghost_curl_upwind_E_kernel!, backend, fx, fy, fz, d_e.n_fabs,
            d_e, d_b, d_ns, has_ub, d_ub, has_av, d_av,
            inv_dx, dt, fixed_v, is_fake_2d, g_z,
            fx, fy, fz, d_e.n_fabs,
        )
    end
    return nothing
end

@kernel function _zero_body_interior_3_kernel!(
        d_arr, d_cs, @Const(g_z::Int),
        @Const(fx::Int), @Const(fy::Int), @Const(fz::Int), @Const(nf::Int),
    )
    lin = @index(Global, Linear)
    if lin <= fx * fy * fz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, fx, fy, fz)
        ea = @inbounds d_arr[fab_idx]
        nx = Int(ea.valid_dims[1]) + 2
        ny = Int(ea.valid_dims[2]) + 2
        nz = Int(ea.valid_dims[3]) + 2 * g_z
        if tx0 < nx && ty0 < ny && tz0 < nz
            i = Int(ea.valid_lo[1]) - 1 + tx0
            j = Int(ea.valid_lo[2]) - 1 + ty0
            k = Int(ea.valid_lo[3]) - g_z + tz0
            if @inbounds Bit.is_body_interior(d_cs[fab_idx].arr[i, j, k, 1])
                arr = ea.arr
                z0 = zero(eltype(arr))
                @inbounds begin
                    arr[i, j, k, 1] = z0
                    arr[i, j, k, 2] = z0
                    arr[i, j, k, 3] = z0
                end
            end
        end
    end
end

function LP._gpu_zero_body_interior_mf!(
        mf::AMReX.JlMultiFab, cs_mf::AMReX.JliMultiFab, is_fake_2d::Bool,
    )::Nothing
    g_z = is_fake_2d ? 0 : 1
    _with_ext_stream(; sync_on_exit = true) do
        d_arr = _get_desc(mf)
        d_cs = _get_desc(cs_mf)
        backend = KA.get_backend(d_arr.entries)
        fx = Int(d_arr.max_valid_dims[1]) + 2
        fy = Int(d_arr.max_valid_dims[2]) + 2
        fz = Int(d_arr.max_valid_dims[3]) + 2 * g_z
        _launch_3d!(
            _zero_body_interior_3_kernel!, backend, fx, fy, fz, d_arr.n_fabs,
            d_arr, d_cs, g_z, fx, fy, fz, d_arr.n_fabs,
        )
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Full GPU Composite AMR Semi-Implicit Maxwell Solver
# ---------------------------------------------------------------------------

const _COMPOSITE_GPU_CACHE = WeakKeyDict{Any, Any}()

mutable struct _GpuCompositeCache{
        GV <: AbstractVector{Float64},
        VI32 <: AbstractVector{Int32},
        VB3 <: AbstractVector{SMatrix{3, 3, Float64, 9}},
    }
    levels::Vector{_GpuLevelDofMap{VI32}}
    n_unknown::Int
    inv_diag::VB3
    rhs_buf::GV
    eold_buf::GV
    mv_buf::GV
    sol_buf::GV
    gmres_ws::Any
    bicgstab_ws::Any
end

@kernel function _comp_init_leaf_kernel!(
        d_leaf, d_cs,
        @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    )
    lin = @index(Global, Linear)
    if lin <= mx * my * mz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        el = @inbounds d_leaf[fab_idx]
        if tx0 < Int(el.valid_dims[1]) && ty0 < Int(el.valid_dims[2]) && tz0 < Int(el.valid_dims[3])
            i = Int(el.valid_lo[1]) + tx0
            j = Int(el.valid_lo[2]) + ty0
            k = Int(el.valid_lo[3]) + tz0
            arr = el.arr
            FT = eltype(arr)
            @inbounds arr[i, j, k, 1] = Bit.is_refined(d_cs[fab_idx].arr[i, j, k, 1]) ? zero(FT) : one(FT)
        end
    end
end

@kernel function _comp_clamp_leaf_bny_kernel!(
        d_leaf, d_cs,
        @Const(dlo_c::NTuple{3, Int}), @Const(dhi_c::NTuple{3, Int}),
        @Const(is_fake_2d::Bool), @Const(g_z::Int),
        @Const(fx::Int), @Const(fy::Int), @Const(fz::Int), @Const(nf::Int),
    )
    lin = @index(Global, Linear)
    if lin <= fx * fy * fz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, fx, fy, fz)
        el = @inbounds d_leaf[fab_idx]
        nx = Int(el.valid_dims[1]) + 2
        ny = Int(el.valid_dims[2]) + 2
        nz = Int(el.valid_dims[3]) + 2 * g_z
        if tx0 < nx && ty0 < ny && tz0 < nz
            i = Int(el.valid_lo[1]) - 1 + tx0
            j = Int(el.valid_lo[2]) - 1 + ty0
            k = Int(el.valid_lo[3]) - g_z + tz0
            if @inbounds Bit.is_domain_boundary(d_cs[fab_idx].arr[i, j, k, 1])
                ic = clamp(i, dlo_c[1], dhi_c[1])
                jc = clamp(j, dlo_c[2], dhi_c[2])
                kc = is_fake_2d ? k : clamp(k, dlo_c[3], dhi_c[3])
                arr = el.arr
                @inbounds arr[i, j, k, 1] = arr[ic, jc, kc, 1]
            end
        end
    end
end

@kernel function _comp_vol_and_unknown_kernel!(
        d_vol, d_unk, d_leaf, d_ns, d_cs,
        @Const(lev::Int), @Const(vol_share::Float64),
        @Const(is_fake_2d::Bool), @Const(dk_lo::Int),
        @Const(skip_all_body::Bool), @Const(skip_int_body::Bool),
        @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    )
    lin = @index(Global, Linear)
    if lin <= mx * my * mz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        ev = @inbounds d_vol[fab_idx]
        if tx0 < Int(ev.valid_dims[1]) && ty0 < Int(ev.valid_dims[2]) && tz0 < Int(ev.valid_dims[3])
            i = Int(ev.valid_lo[1]) + tx0
            j = Int(ev.valid_lo[2]) + ty0
            k = Int(ev.valid_lo[3]) + tz0
            l_arr = @inbounds d_leaf[fab_idx].arr
            v_arr = ev.arr
            FT = eltype(v_arr)
            s = 0.0
            @inbounds for dk in dk_lo:0, dj in -1:0, di in -1:0
                s += Float64(l_arr[i + di, j + dj, k + dk, 1])
            end
            @inbounds v_arr[i, j, k, 1] = FT(s * vol_share)
            cs_arr = @inbounds d_cs[fab_idx].arr
            is_edge = lev > 0 && LP._is_coarse_fine_edge(cs_arr, i, j, k, is_fake_2d)
            st = @inbounds d_ns[fab_idx].arr[i, j, k, 1]
            is_b = (skip_all_body && Bit.is_body(st)) || (skip_int_body && Bit.is_body_interior(st))
            active = Bit.is_owner(st) && s > 0.0 && !is_edge && !is_b
            @inbounds d_unk[fab_idx].arr[i, j, k, 1] = active ? Int32(1) : Int32(0)
        end
    end
end

@kernel function _comp_zero_vol_guard_kernel!(
        d_vol, @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    )
    lin = @index(Global, Linear)
    if lin <= mx * my * mz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        ev = @inbounds d_vol[fab_idx]
        if tx0 < Int(ev.valid_dims[1]) && ty0 < Int(ev.valid_dims[2]) && tz0 < Int(ev.valid_dims[3])
            i = Int(ev.valid_lo[1]) + tx0
            j = Int(ev.valid_lo[2]) + ty0
            k = Int(ev.valid_lo[3]) + tz0
            arr = ev.arr
            @inbounds if Float64(arr[i, j, k, 1]) <= 0.0
                arr[i, j, k, 1] = one(eltype(arr))
            end
        end
    end
end

@kernel function _comp_init_fixed_kernel!(
        d_fix, @Const(is_bounded::Bool), @Const(has_cond::Bool),
        @Const(dlo::NTuple{3, Int}), @Const(dhi::NTuple{3, Int}),
        @Const(is_per::NTuple{3, Bool}), @Const(fbc::LP.FieldBCConfig), @Const(max_d::Int),
        @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    )
    lin = @index(Global, Linear)
    if lin <= mx * my * mz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        ef = @inbounds d_fix[fab_idx]
        if tx0 < Int(ef.valid_dims[1]) && ty0 < Int(ef.valid_dims[2]) && tz0 < Int(ef.valid_dims[3])
            i = Int(ef.valid_lo[1]) + tx0
            j = Int(ef.valid_lo[2]) + ty0
            k = Int(ef.valid_lo[3]) + tz0
            f_arr = ef.arr
            f1 = Int32(0); f2 = Int32(0); f3 = Int32(0)
            if is_bounded
                if has_cond
                    t1, t2, t3 = LP._cond_wall_tangential_mask(i, j, k, dlo, dhi, is_per, fbc, max_d)
                    t1 && (f1 = Int32(2))
                    t2 && (f2 = Int32(2))
                    t3 && (f3 = Int32(2))
                end
                is_dir = false
                for d in 1:max_d
                    is_per[d] && continue
                    idx_d = d == 1 ? i : (d == 2 ? j : k)
                    if (LP._is_dirichlet_bc(fbc.lo[d]) && idx_d == dlo[d]) ||
                            (LP._is_dirichlet_bc(fbc.hi[d]) && idx_d == dhi[d])
                        is_dir = true
                        break
                    end
                end
                if is_dir
                    f1 = Int32(1); f2 = Int32(1); f3 = Int32(1)
                end
            end
            @inbounds begin
                f_arr[i, j, k, 1] = f1
                f_arr[i, j, k, 2] = f2
                f_arr[i, j, k, 3] = f3
            end
        end
    end
end

function LP._gpu_composite_setup!(sim::LP.ImplicitPICSimulation)
    grid = sim.grid
    nlev = LP.n_levels(grid)
    existing = sim.comp_state
    if existing isa LP._CompositeAMRState && existing.nlev_built == nlev && haskey(_COMPOSITE_GPU_CACHE, existing)
        return existing
    end

    is_fake_2d = grid.is_fake_2d
    is_per = grid.config.is_periodic
    is_bounded = !all(d -> is_per[d] || (is_fake_2d && d == 3), 1:3)
    dk_lo = is_fake_2d ? 0 : -1
    g_z = is_fake_2d ? 0 : 1
    n_cell_per_node = is_fake_2d ? 4 : 8
    ng_node = Int(AMReX.n_grow(sim.node_E[1]))

    bmode = sim.field_bc.body_mode != LP.BODY_NONE ? sim.field_bc.body_mode : grid.config.body_field_bc
    skip_all_body = grid.config.use_body && (bmode == LP.BODY_LINETIED || bmode == LP.BODY_IONOSPHERE)
    skip_int_body = grid.config.use_body && (bmode == LP.BODY_CONDUCTING)
    has_cond = LP._has_conducting_wall_bc(grid, sim.field_bc)
    max_d = is_fake_2d ? 2 : 3

    comp_leaf = [LP.allocate_cell_mf(grid, l, 1, 1; init_val = 0.0) for l in 0:(nlev - 1)]
    comp_unknown = [LP.allocate_node_imf(grid, l, 1, 0) for l in 0:(nlev - 1)]
    comp_vol = [LP.allocate_node_mf(grid, l, 1, 0; init_val = 0.0) for l in 0:(nlev - 1)]
    comp_fixed = [LP.allocate_node_imf(grid, l, 3, 0) for l in 0:(nlev - 1)]
    comp_x = [LP.allocate_node_mf(grid, l, 3, ng_node; init_val = 0.0) for l in 0:(nlev - 1)]
    comp_t = [LP.allocate_node_mf(grid, l, 3, 0; init_val = 0.0) for l in 0:(nlev - 1)]
    comp_m = [LP.allocate_node_mf(grid, l, 3, 0; init_val = 0.0) for l in 0:(nlev - 1)]
    comp_in = [LP.allocate_node_mf(grid, l, 3, 0; init_val = 0.0) for l in 0:(nlev - 1)]
    comp_curl = [LP.allocate_cell_mf(grid, l, 3, 1; init_val = 0.0) for l in 0:(nlev - 1)]

    backend = _grid_backend(grid)
    _with_ext_stream(; sync_on_exit = true) do
        for lev in 0:(nlev - 1)
            geom = LP.geometry(grid, lev)
            d_leaf = _get_desc(comp_leaf[lev + 1])
            d_cs = _get_desc(grid.cell_status[lev + 1])
            d_ns = _get_desc(grid.node_status[lev + 1])
            d_vol = _get_desc(comp_vol[lev + 1])
            d_unk = _get_desc(comp_unknown[lev + 1])
            d_fix = _get_desc(comp_fixed[lev + 1])
            mx = Int(d_leaf.max_valid_dims[1]); my = Int(d_leaf.max_valid_dims[2]); mz = Int(d_leaf.max_valid_dims[3])

            AMReX.set_val!(comp_leaf[lev + 1], 0.0)
            _launch_3d!(
                _comp_init_leaf_kernel!, backend, mx, my, mz, d_leaf.n_fabs,
                d_leaf, d_cs, mx, my, mz, d_leaf.n_fabs,
            )
            AMReX.fill_boundary!(comp_leaf[lev + 1], geom)
            if is_bounded
                drx, dry, drz = grid.domain_bounds[lev + 1]
                dlo_c = (first(drx), first(dry), first(drz))
                dhi_c = (last(drx), last(dry), last(drz))
                fx = mx + 2; fy = my + 2; fz = mz + 2 * g_z
                _launch_3d!(
                    _comp_clamp_leaf_bny_kernel!, backend, fx, fy, fz, d_leaf.n_fabs,
                    d_leaf, d_cs, dlo_c, dhi_c, is_fake_2d, g_z, fx, fy, fz, d_leaf.n_fabs,
                )
            end

            nmx = Int(d_vol.max_valid_dims[1]); nmy = Int(d_vol.max_valid_dims[2]); nmz = Int(d_vol.max_valid_dims[3])
            vol_share = LP.cell_volume(grid, lev) / n_cell_per_node
            _launch_3d!(
                _comp_vol_and_unknown_kernel!, backend, nmx, nmy, nmz, d_vol.n_fabs,
                d_vol, d_unk, d_leaf, d_ns, d_cs, lev, vol_share,
                is_fake_2d, dk_lo, skip_all_body, skip_int_body, nmx, nmy, nmz, d_vol.n_fabs,
            )

            drx, dry, drz = grid.domain_bounds[lev + 1]
            dlo_n = (first(drx), first(dry), first(drz))
            dhi_n = (last(drx) + 1, last(dry) + 1, last(drz) + 1)
            _launch_3d!(
                _comp_init_fixed_kernel!, backend, nmx, nmy, nmz, d_fix.n_fabs,
                d_fix, is_bounded, has_cond, dlo_n, dhi_n, is_per, sim.field_bc, max_d,
                nmx, nmy, nmz, d_fix.n_fabs,
            )
        end

        cache = LP._ensure_nodal_shell_cache!(sim)
        LP.composite_fold!(comp_vol, 1, grid, cache; do_wall_image = is_bounded)

        for lev in 0:(nlev - 1)
            d_vol = _get_desc(comp_vol[lev + 1])
            nmx = Int(d_vol.max_valid_dims[1]); nmy = Int(d_vol.max_valid_dims[2]); nmz = Int(d_vol.max_valid_dims[3])
            _launch_3d!(
                _comp_zero_vol_guard_kernel!, backend, nmx, nmy, nmz, d_vol.n_fabs,
                d_vol, nmx, nmy, nmz, d_vol.n_fabs,
            )
        end
    end

    # Build device DOF maps from comp_unknown via pinned host staging
    levels = Vector{_GpuLevelDofMap{typeof(KA.zeros(backend, Int32, 0))}}(undef, nlev)
    offset = 0
    for lev in 0:(nlev - 1)
        unk_mf = comp_unknown[lev + 1]
        h_unk = AMReX.pinned_imultifab(unk_mf; nghost = 0)
        AMReX.copy_mf_to_host!(h_unk, unk_mf; nghost = 0, sync = true)
        h_fab = Int32[]; h_i = Int32[]; h_j = Int32[]; h_k = Int32[]
        fab_idx = Int32(0)
        AMReX.each_fab(h_unk; tiling = false) do _, vbx, ua
            fab_idx += Int32(1)
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for k in rz, j in ry, i in rx
                if ua[i, j, k, 1] == 1
                    push!(h_fab, fab_idx)
                    push!(h_i, Int32(i))
                    push!(h_j, Int32(j))
                    push!(h_k, Int32(k))
                end
            end
        end
        cnt = length(h_i)
        d_fab = KA.allocate(backend, Int32, cnt)
        d_i = KA.allocate(backend, Int32, cnt)
        d_j = KA.allocate(backend, Int32, cnt)
        d_k = KA.allocate(backend, Int32, cnt)
        if cnt > 0
            copyto!(d_fab, 1, h_fab, 1, cnt)
            copyto!(d_i, 1, h_i, 1, cnt)
            copyto!(d_j, 1, h_j, 1, cnt)
            copyto!(d_k, 1, h_k, 1, cnt)
        end
        levels[lev + 1] = _GpuLevelDofMap(d_fab, d_i, d_j, d_k, offset, cnt)
        offset += cnt
    end

    ndof = 3 * offset
    st = LP._CompositeAMRState(
        comp_leaf, comp_unknown, comp_vol, comp_fixed,
        comp_x, comp_t, comp_m, comp_in, comp_curl,
        nothing, offset, is_bounded, nlev,
        SMatrix{3, 3, Float64, 9}[],
        Float64[], Float64[], Float64[], Float64[],
    )
    gpu_c = _GpuCompositeCache(
        levels, offset,
        KA.allocate(backend, SMatrix{3, 3, Float64, 9}, max(offset, 1)),
        KA.zeros(backend, Float64, ndof),
        KA.zeros(backend, Float64, ndof),
        KA.zeros(backend, Float64, ndof),
        KA.zeros(backend, Float64, ndof),
        nothing, nothing,
    )
    _COMPOSITE_GPU_CACHE[st] = gpu_c
    sim.comp_state = st
    return st
end

@kernel function _comp_unpack_kernel!(
        d_mf, @Const(p),
        @Const(d_fab), @Const(d_i), @Const(d_j), @Const(d_k),
        @Const(offset::Int), @Const(cnt::Int),
    )
    m = @index(Global, Linear)
    @inbounds if m <= cnt
        fab = Int(d_fab[m])
        i = Int(d_i[m]); j = Int(d_j[m]); k = Int(d_k[m])
        arr = d_mf[fab].arr
        FT = eltype(arr)
        base = 3 * (offset + m - 1)
        arr[i, j, k, 1] = FT(p[base + 1])
        arr[i, j, k, 2] = FT(p[base + 2])
        arr[i, j, k, 3] = FT(p[base + 3])
    end
end

@kernel function _comp_gather_kernel!(
        p, @Const(d_mf),
        @Const(d_fab), @Const(d_i), @Const(d_j), @Const(d_k),
        @Const(offset::Int), @Const(cnt::Int),
    )
    m = @index(Global, Linear)
    @inbounds if m <= cnt
        fab = Int(d_fab[m])
        i = Int(d_i[m]); j = Int(d_j[m]); k = Int(d_k[m])
        arr = d_mf[fab].arr
        base = 3 * (offset + m - 1)
        p[base + 1] = Float64(arr[i, j, k, 1])
        p[base + 2] = Float64(arr[i, j, k, 2])
        p[base + 3] = Float64(arr[i, j, k, 3])
    end
end

function _gpu_composite_unpack!(mfs, p, gpu_c::_GpuCompositeCache, grid::LP.PICGrid, backend)
    for lev in 0:(LP.n_levels(grid) - 1)
        AMReX.set_val!(mfs[lev + 1], 0.0)
        lm = gpu_c.levels[lev + 1]
        lm.count == 0 && continue
        d_mf = _get_desc(mfs[lev + 1])
        _comp_unpack_kernel!(backend, 256)(
            d_mf.entries, p, lm.d_fab, lm.d_i, lm.d_j, lm.d_k, lm.offset, lm.count;
            ndrange = lm.count,
        )
    end
    return nothing
end

function _gpu_composite_gather!(p, mfs, gpu_c::_GpuCompositeCache, grid::LP.PICGrid, backend)
    for lev in 0:(LP.n_levels(grid) - 1)
        lm = gpu_c.levels[lev + 1]
        lm.count == 0 && continue
        d_mf = _get_desc(mfs[lev + 1])
        _comp_gather_kernel!(backend, 256)(
            p, d_mf.entries, lm.d_fab, lm.d_i, lm.d_j, lm.d_k, lm.offset, lm.count;
            ndrange = lm.count,
        )
    end
    return p
end

function _gpu_composite_complete!(mfs, sim::LP.ImplicitPICSimulation)
    grid = sim.grid
    cache = LP._ensure_nodal_shell_cache!(sim)
    for lev in 0:(LP.n_levels(grid) - 1)
        _sync_and_override_sync!(mfs[lev + 1], grid.node_status[lev + 1], LP.geometry(grid, lev), 3)
        LP.apply_fake2d_k_clamp!(mfs[lev + 1], grid.is_fake_2d)
    end
    LP.composite_prolong!(mfs, 3, grid, cache)
    return nothing
end

function LP._gpu_composite_fill_ghost!(
        mfs, sim::LP.ImplicitPICSimulation, st::LP._CompositeAMRState,
        bc_mode::Symbol, t_eval::Float64,
    )::Nothing
    grid = sim.grid
    nlev = LP.n_levels(grid)
    is_fake_2d = grid.is_fake_2d
    do_bc = st.is_bounded && bc_mode !== :none
    cache = LP._ensure_nodal_shell_cache!(sim)

    _with_ext_stream(; sync_on_exit = true) do
        backend = _grid_backend(grid)
        for flev in (nlev - 1):-1:1
            clev = flev - 1
            rx, ry, rz = Int32.(AMReX.ref_ratio_tuple(grid.amr, clev))
            cgeom = LP.geometry(grid, clev)
            crse_of_fine, _, _ = LP._ensure_nodal_shell_level!(cache, grid, flev, 3)
            AMReX.set_val!(crse_of_fine, 0.0)
            AMReX.average_down_nodal!(mfs[flev + 1], crse_of_fine, rx, ry, rz, Int32(0))
            from_fine = LP.allocate_node_mf(grid, clev, 3, 0; init_val = 0.0)
            AMReX.sync_julia_stream!()
            AMReX.parallel_copy!(from_fine, crse_of_fine, cgeom; ncomp = 3, snghost = 0, dnghost = 0)
            d_c = _get_desc(mfs[clev + 1])
            d_f = _get_desc(from_fine)
            d_ns = _get_desc(grid.node_status[clev + 1])
            mx = Int(d_c.max_valid_dims[1]); my = Int(d_c.max_valid_dims[2]); mz = Int(d_c.max_valid_dims[3])
            _launch_3d!(
                _copy_refined_nodes_3_kernel!, backend, mx, my, mz, d_c.n_fabs,
                d_c, d_f, d_ns, mx, my, mz, d_c.n_fabs,
            )
        end

        for lev in 0:(nlev - 1)
            geom = LP.geometry(grid, lev)
            if lev > 0 && do_bc
                LP.fill_fine_lev_edge_from_coarse!(mfs[lev], mfs[lev + 1], grid, lev, 3, cache)
            end
            AMReX.fill_boundary!(mfs[lev + 1], geom)
            LP.apply_fake2d_k_clamp!(mfs[lev + 1], is_fake_2d)
            if lev > 0
                LP.fill_fine_lev_bny_from_coarse!(mfs[lev], mfs[lev + 1], grid, lev, 3, cache)
                AMReX.fill_boundary!(mfs[lev + 1], geom)
                LP.apply_fake2d_k_clamp!(mfs[lev + 1], is_fake_2d)
            end
            do_bc || continue
            if bc_mode === :homogeneous
                LP._apply_sim_node_E_bc!(sim, lev, mfs[lev + 1]; time = t_eval, clamp_lev_boundary = (lev == 0), homogeneous = true)
            elseif bc_mode === :matvec
                LP._apply_sim_node_E_bc!(sim, lev, mfs[lev + 1]; time = t_eval, clamp_lev_boundary = (lev == 0), homogeneous = false)
                AMReX.fill_boundary!(mfs[lev + 1], geom)
            else
                LP._apply_sim_node_E_bc!(sim, lev, mfs[lev + 1]; time = t_eval, clamp_lev_boundary = (lev == 0), homogeneous = false)
            end
        end
    end
    return nothing
end

@kernel function _comp_mul_leaf_grown_kernel!(
        d_center, d_leaf, @Const(g_z::Int),
        @Const(fx::Int), @Const(fy::Int), @Const(fz::Int), @Const(nf::Int),
    )
    lin = @index(Global, Linear)
    if lin <= fx * fy * fz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, fx, fy, fz)
        ec = @inbounds d_center[fab_idx]
        nx = Int(ec.valid_dims[1]) + 2
        ny = Int(ec.valid_dims[2]) + 2
        nz = Int(ec.valid_dims[3]) + 2 * g_z
        if tx0 < nx && ty0 < ny && tz0 < nz
            i = Int(ec.valid_lo[1]) - 1 + tx0
            j = Int(ec.valid_lo[2]) - 1 + ty0
            k = Int(ec.valid_lo[3]) - g_z + tz0
            c_arr = ec.arr
            lv = @inbounds d_leaf[fab_idx].arr[i, j, k, 1]
            @inbounds begin
                c_arr[i, j, k, 1] *= lv
                c_arr[i, j, k, 2] *= lv
                c_arr[i, j, k, 3] *= lv
            end
        end
    end
end

@kernel function _comp_scale_valid_3_kernel!(
        d_out, @Const(s::FT),
        @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    ) where {FT <: AbstractFloat}
    lin = @index(Global, Linear)
    if lin <= mx * my * mz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        eo = @inbounds d_out[fab_idx]
        if tx0 < Int(eo.valid_dims[1]) && ty0 < Int(eo.valid_dims[2]) && tz0 < Int(eo.valid_dims[3])
            i = Int(eo.valid_lo[1]) + tx0
            j = Int(eo.valid_lo[2]) + ty0
            k = Int(eo.valid_lo[3]) + tz0
            arr = eo.arr
            @inbounds begin
                arr[i, j, k, 1] *= s
                arr[i, j, k, 2] *= s
                arr[i, j, k, 3] *= s
            end
        end
    end
end

function _gpu_composite_curl_transpose!(
        center_mf::AMReX.JlMultiFab, out_mf::AMReX.JlMultiFab,
        st::LP._CompositeAMRState, grid::LP.PICGrid, lev::Int, backend,
    )
    geom = LP.geometry(grid, lev)
    is_fake_2d = grid.is_fake_2d
    g_z = is_fake_2d ? 0 : 1
    AMReX.fill_boundary!(center_mf, geom)
    d_c = _get_desc(center_mf)
    d_l = _get_desc(st.comp_leaf[lev + 1])
    fx = Int(d_c.max_valid_dims[1]) + 2
    fy = Int(d_c.max_valid_dims[2]) + 2
    fz = Int(d_c.max_valid_dims[3]) + 2 * g_z
    _launch_3d!(
        _comp_mul_leaf_grown_kernel!, backend, fx, fy, fz, d_c.n_fabs,
        d_c, d_l, g_z, fx, fy, fz, d_c.n_fabs,
    )
    LP.curl_center_to_node!(center_mf, out_mf, LP.inv_cell_size(grid, lev); is_fake_2d = is_fake_2d)
    d_o = _get_desc(out_mf)
    mx = Int(d_o.max_valid_dims[1]); my = Int(d_o.max_valid_dims[2]); mz = Int(d_o.max_valid_dims[3])
    _launch_3d!(
        _comp_scale_valid_3_kernel!, backend, mx, my, mz, d_o.n_fabs,
        d_o, _FT(LP.cell_volume(grid, lev)), mx, my, mz, d_o.n_fabs,
    )
    return nothing
end

@kernel function _comp_zero_fixed1_kernel!(
        d_x, d_fix, @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    )
    lin = @index(Global, Linear)
    if lin <= mx * my * mz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        ex = @inbounds d_x[fab_idx]
        if tx0 < Int(ex.valid_dims[1]) && ty0 < Int(ex.valid_dims[2]) && tz0 < Int(ex.valid_dims[3])
            i = Int(ex.valid_lo[1]) + tx0
            j = Int(ex.valid_lo[2]) + ty0
            k = Int(ex.valid_lo[3]) + tz0
            arr = ex.arr
            fa = @inbounds d_fix[fab_idx].arr
            z0 = zero(eltype(arr))
            @inbounds for c in 1:3
                fa[i, j, k, c] == 1 && (arr[i, j, k, c] = z0)
            end
        end
    end
end

@kernel function _comp_add_mm_kernel!(
        d_t, d_x, d_m, @Const(c_curl2::FT), @Const(vol_c_mm::FT), @Const(is_fake_2d::Bool),
        @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    ) where {FT <: AbstractFloat}
    lin = @index(Global, Linear)
    if lin <= mx * my * mz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        et = @inbounds d_t[fab_idx]
        if tx0 < Int(et.valid_dims[1]) && ty0 < Int(et.valid_dims[2]) && tz0 < Int(et.valid_dims[3])
            i = Int(et.valid_lo[1]) + tx0
            j = Int(et.valid_lo[2]) + ty0
            k = Int(et.valid_lo[3]) + tz0
            t_arr = et.arr
            x_arr = @inbounds d_x[fab_idx].arr
            m_arr = @inbounds d_m[fab_idx].arr
            m1, m2, m3 = _mm_node_mul_dev(m_arr, x_arr, i, j, k, is_fake_2d)
            @inbounds begin
                t_arr[i, j, k, 1] = c_curl2 * t_arr[i, j, k, 1] + vol_c_mm * m1
                t_arr[i, j, k, 2] = c_curl2 * t_arr[i, j, k, 2] + vol_c_mm * m2
                t_arr[i, j, k, 3] = c_curl2 * t_arr[i, j, k, 3] + vol_c_mm * m3
            end
        end
    end
end

@kernel function _comp_div_vol_add_x_kernel!(
        d_t, d_vol, d_x, @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    )
    lin = @index(Global, Linear)
    if lin <= mx * my * mz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        et = @inbounds d_t[fab_idx]
        if tx0 < Int(et.valid_dims[1]) && ty0 < Int(et.valid_dims[2]) && tz0 < Int(et.valid_dims[3])
            i = Int(et.valid_lo[1]) + tx0
            j = Int(et.valid_lo[2]) + ty0
            k = Int(et.valid_lo[3]) + tz0
            t_arr = et.arr
            x_arr = @inbounds d_x[fab_idx].arr
            inv_v = one(eltype(t_arr)) / @inbounds d_vol[fab_idx].arr[i, j, k, 1]
            @inbounds begin
                t_arr[i, j, k, 1] = x_arr[i, j, k, 1] + t_arr[i, j, k, 1] * inv_v
                t_arr[i, j, k, 2] = x_arr[i, j, k, 2] + t_arr[i, j, k, 2] * inv_v
                t_arr[i, j, k, 3] = x_arr[i, j, k, 3] + t_arr[i, j, k, 3] * inv_v
            end
        end
    end
end

@kernel function _comp_set_fixed_rows_kernel!(
        d_out, d_dir, d_wall, d_fix,
        @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    )
    lin = @index(Global, Linear)
    if lin <= mx * my * mz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        eo = @inbounds d_out[fab_idx]
        if tx0 < Int(eo.valid_dims[1]) && ty0 < Int(eo.valid_dims[2]) && tz0 < Int(eo.valid_dims[3])
            i = Int(eo.valid_lo[1]) + tx0
            j = Int(eo.valid_lo[2]) + ty0
            k = Int(eo.valid_lo[3]) + tz0
            arr = eo.arr
            da = @inbounds d_dir[fab_idx].arr
            wa = @inbounds d_wall[fab_idx].arr
            fa = @inbounds d_fix[fab_idx].arr
            @inbounds for c in 1:3
                fv = fa[i, j, k, c]
                if fv == 1
                    arr[i, j, k, c] = da[i, j, k, c]
                elseif fv == 2
                    arr[i, j, k, c] = wa[i, j, k, c]
                end
            end
        end
    end
end

function _gpu_composite_matvec_core!(
        sim::LP.ImplicitPICSimulation, st::LP._CompositeAMRState,
        dt::Float64, use_zero_bc::Bool, t_eval::Float64, backend,
    )
    grid = sim.grid
    cfg = sim.solver_cfg
    nlev = LP.n_levels(grid)
    is_fake_2d = grid.is_fake_2d
    th_dt = cfg.theta * dt
    c_curl2 = th_dt * th_dt
    c_mm = LP.fourPI * th_dt
    cache = LP._ensure_nodal_shell_cache!(sim)

    if st.is_bounded
        for lev in 0:(nlev - 1)
            AMReX.copy!(st.comp_in[lev + 1], st.comp_x[lev + 1], 0, 0, 3, 0)
            if use_zero_bc
                d_x = _get_desc(st.comp_x[lev + 1])
                d_f = _get_desc(st.comp_fixed[lev + 1])
                mx = Int(d_x.max_valid_dims[1]); my = Int(d_x.max_valid_dims[2]); mz = Int(d_x.max_valid_dims[3])
                _launch_3d!(
                    _comp_zero_fixed1_kernel!, backend, mx, my, mz, d_x.n_fabs,
                    d_x, d_f, mx, my, mz, d_x.n_fabs,
                )
            end
        end
        LP._gpu_composite_fill_ghost!(st.comp_x, sim, st, use_zero_bc ? :homogeneous : :matvec, t_eval)
    elseif cfg.use_upwind_E || cfg.ratio_div_c2c > 0.0
        LP._gpu_composite_fill_ghost!(st.comp_x, sim, st, :none, t_eval)
    end

    for lev in 0:(nlev - 1)
        inv_dx = LP.inv_cell_size(grid, lev)
        vol = LP.cell_volume(grid, lev)
        LP.curl_node_to_center!(st.comp_x[lev + 1], st.comp_curl[lev + 1], inv_dx; is_fake_2d = is_fake_2d)
        _gpu_composite_curl_transpose!(st.comp_curl[lev + 1], st.comp_t[lev + 1], st, grid, lev, backend)

        d_t = _get_desc(st.comp_t[lev + 1])
        d_x = _get_desc(st.comp_x[lev + 1])
        d_m = _get_desc(sim.node_mm[lev + 1])
        mx = Int(d_t.max_valid_dims[1]); my = Int(d_t.max_valid_dims[2]); mz = Int(d_t.max_valid_dims[3])
        _launch_3d!(
            _comp_add_mm_kernel!, backend, mx, my, mz, d_t.n_fabs,
            d_t, d_x, d_m, _FT(c_curl2), _FT(vol * c_mm), is_fake_2d, mx, my, mz, d_t.n_fabs,
        )
    end

    LP.composite_fold!(st.comp_t, 3, grid, cache; do_wall_image = st.is_bounded)

    for lev in 0:(nlev - 1)
        d_t = _get_desc(st.comp_t[lev + 1])
        d_v = _get_desc(st.comp_vol[lev + 1])
        d_x = _get_desc(st.comp_x[lev + 1])
        mx = Int(d_t.max_valid_dims[1]); my = Int(d_t.max_valid_dims[2]); mz = Int(d_t.max_valid_dims[3])
        _launch_3d!(
            _comp_div_vol_add_x_kernel!, backend, mx, my, mz, d_t.n_fabs,
            d_t, d_v, d_x, mx, my, mz, d_t.n_fabs,
        )
        if cfg.use_upwind_E
            LP._gpu_add_upwind_E_matvec!(sim, st.comp_x[lev + 1], st.comp_t[lev + 1], lev, dt)
        end
        if st.is_bounded
            d_in = _get_desc(st.comp_in[lev + 1])
            d_f = _get_desc(st.comp_fixed[lev + 1])
            _launch_3d!(
                _comp_set_fixed_rows_kernel!, backend, mx, my, mz, d_t.n_fabs,
                d_t, d_x, d_in, d_f, mx, my, mz, d_t.n_fabs,
            )
        end
    end
    return nothing
end

@kernel function _comp_div_vol_kernel!(
        d_t, d_vol, @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    )
    lin = @index(Global, Linear)
    if lin <= mx * my * mz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        et = @inbounds d_t[fab_idx]
        if tx0 < Int(et.valid_dims[1]) && ty0 < Int(et.valid_dims[2]) && tz0 < Int(et.valid_dims[3])
            i = Int(et.valid_lo[1]) + tx0
            j = Int(et.valid_lo[2]) + ty0
            k = Int(et.valid_lo[3]) + tz0
            arr = et.arr
            inv_v = one(eltype(arr)) / @inbounds d_vol[fab_idx].arr[i, j, k, 1]
            @inbounds begin
                arr[i, j, k, 1] *= inv_v
                arr[i, j, k, 2] *= inv_v
                arr[i, j, k, 3] *= inv_v
            end
        end
    end
end

@kernel function _comp_copy_smooth_j_kernel!(
        d_j, d_x, d_unk, d_cs, @Const(lev::Int), @Const(is_fake_2d::Bool),
        @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    )
    lin = @index(Global, Linear)
    if lin <= mx * my * mz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        ej = @inbounds d_j[fab_idx]
        if tx0 < Int(ej.valid_dims[1]) && ty0 < Int(ej.valid_dims[2]) && tz0 < Int(ej.valid_dims[3])
            i = Int(ej.valid_lo[1]) + tx0
            j = Int(ej.valid_lo[2]) + ty0
            k = Int(ej.valid_lo[3]) + tz0
            ua = @inbounds d_unk[fab_idx].arr
            cs_arr = @inbounds d_cs[fab_idx].arr
            if @inbounds (ua[i, j, k, 1] == 1 || (lev > 0 && LP._is_coarse_fine_edge(cs_arr, i, j, k, is_fake_2d)))
                ja = ej.arr
                xa = @inbounds d_x[fab_idx].arr
                @inbounds begin
                    ja[i, j, k, 1] = xa[i, j, k, 1]
                    ja[i, j, k, 2] = xa[i, j, k, 2]
                    ja[i, j, k, 3] = xa[i, j, k, 3]
                end
            end
        end
    end
end

function _gpu_composite_smooth_J!(
        sim::LP.ImplicitPICSimulation, st::LP._CompositeAMRState,
        gpu_c::_GpuCompositeCache, backend,
    )
    grid = sim.grid
    cfg = sim.solver_cfg
    nlev = LP.n_levels(grid)
    is_fake_2d = grid.is_fake_2d
    ng_node = Int(AMReX.n_grow(sim.node_E[1]))
    comp_j = LP._ensure_node_mf_vec(st.comp_j, grid, 3, ng_node)
    st.comp_j = comp_j
    cache = LP._ensure_nodal_shell_cache!(sim)

    for lev in 0:(nlev - 1)
        vol = LP.cell_volume(grid, lev)
        AMReX.copy!(st.comp_t[lev + 1], sim.node_J_hat[lev + 1], 0, 0, 3, 0)
        d_t = _get_desc(st.comp_t[lev + 1])
        mx = Int(d_t.max_valid_dims[1]); my = Int(d_t.max_valid_dims[2]); mz = Int(d_t.max_valid_dims[3])
        _launch_3d!(
            _comp_scale_valid_3_kernel!, backend, mx, my, mz, d_t.n_fabs,
            d_t, _FT(vol), mx, my, mz, d_t.n_fabs,
        )
    end
    LP.composite_fold!(st.comp_t, 3, grid, cache; do_wall_image = st.is_bounded)
    for lev in 0:(nlev - 1)
        d_t = _get_desc(st.comp_t[lev + 1])
        d_v = _get_desc(st.comp_vol[lev + 1])
        mx = Int(d_t.max_valid_dims[1]); my = Int(d_t.max_valid_dims[2]); mz = Int(d_t.max_valid_dims[3])
        _launch_3d!(
            _comp_div_vol_kernel!, backend, mx, my, mz, d_t.n_fabs,
            d_t, d_v, mx, my, mz, d_t.n_fabs,
        )
    end

    jvec = gpu_c.mv_buf
    _gpu_composite_gather!(jvec, st.comp_t, gpu_c, grid, backend)
    _gpu_composite_unpack!(st.comp_x, jvec, gpu_c, grid, backend)
    _gpu_composite_complete!(st.comp_x, sim)
    for lev in 0:(nlev - 1)
        AMReX.copy!(comp_j[lev + 1], sim.node_J_hat[lev + 1], 0, 0, 3, ng_node)
        d_j = _get_desc(comp_j[lev + 1])
        d_x = _get_desc(st.comp_x[lev + 1])
        d_unk = _get_desc(st.comp_unknown[lev + 1])
        d_cs = _get_desc(grid.cell_status[lev + 1])
        mx = Int(d_j.max_valid_dims[1]); my = Int(d_j.max_valid_dims[2]); mz = Int(d_j.max_valid_dims[3])
        _launch_3d!(
            _comp_copy_smooth_j_kernel!, backend, mx, my, mz, d_j.n_fabs,
            d_j, d_x, d_unk, d_cs, lev, is_fake_2d, mx, my, mz, d_j.n_fabs,
        )
    end
    LP._gpu_composite_fill_ghost!(comp_j, sim, st, :none, sim.time)

    for pass in 0:(cfg.n_smooth_J - 1)
        for lev in 0:(nlev - 1)
            geom = LP.geometry(grid, lev)
            if lev > 0
                LP.fill_fine_lev_bny_from_coarse!(comp_j[lev], comp_j[lev + 1], grid, lev, 3, cache)
                AMReX.fill_boundary!(comp_j[lev + 1], geom)
            end
            di = min((pass % 2) + 1, ng_node)
            di >= 1 && LP.smooth_multifab!(
                comp_j[lev + 1], sim.smooth_scratch3[lev + 1], geom;
                di = di, coef = cfg.coef_smooth_J, is_fake_2d = is_fake_2d,
            )
        end
    end
    return nothing
end

@kernel function _comp_rhs_accum_kernel!(
        d_t, d_j, d_ebg, d_m,
        @Const(do_smooth_j::Bool), @Const(use_comov::Bool),
        @Const(fpi_vol::Float64), @Const(th_dt::Float64), @Const(vol_c_mm::Float64),
        @Const(is_fake_2d::Bool),
        @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    )
    lin = @index(Global, Linear)
    if lin <= mx * my * mz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        et = @inbounds d_t[fab_idx]
        if tx0 < Int(et.valid_dims[1]) && ty0 < Int(et.valid_dims[2]) && tz0 < Int(et.valid_dims[3])
            i = Int(et.valid_lo[1]) + tx0
            j = Int(et.valid_lo[2]) + ty0
            k = Int(et.valid_lo[3]) + tz0
            t_arr = et.arr
            FT = eltype(t_arr)
            @inbounds begin
                t1 = Float64(t_arr[i, j, k, 1])
                t2 = Float64(t_arr[i, j, k, 2])
                t3 = Float64(t_arr[i, j, k, 3])
            end
            if !do_smooth_j
                ja = @inbounds d_j[fab_idx].arr
                @inbounds begin
                    t1 -= fpi_vol * Float64(ja[i, j, k, 1])
                    t2 -= fpi_vol * Float64(ja[i, j, k, 2])
                    t3 -= fpi_vol * Float64(ja[i, j, k, 3])
                end
            end
            t1 *= th_dt; t2 *= th_dt; t3 *= th_dt
            if use_comov
                ebg_arr = @inbounds d_ebg[fab_idx].arr
                m_arr = @inbounds d_m[fab_idx].arr
                m1, m2, m3 = _mm_node_mul_dev(m_arr, ebg_arr, i, j, k, is_fake_2d)
                t1 += vol_c_mm * Float64(m1)
                t2 += vol_c_mm * Float64(m2)
                t3 += vol_c_mm * Float64(m3)
            end
            @inbounds begin
                t_arr[i, j, k, 1] = FT(t1)
                t_arr[i, j, k, 2] = FT(t2)
                t_arr[i, j, k, 3] = FT(t3)
            end
        end
    end
end

@kernel function _comp_rhs_finalize_kernel!(
        d_t, d_vol, d_e, d_j, @Const(do_smooth_j::Bool), @Const(c_mm::Float64),
        @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    )
    lin = @index(Global, Linear)
    if lin <= mx * my * mz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        et = @inbounds d_t[fab_idx]
        if tx0 < Int(et.valid_dims[1]) && ty0 < Int(et.valid_dims[2]) && tz0 < Int(et.valid_dims[3])
            i = Int(et.valid_lo[1]) + tx0
            j = Int(et.valid_lo[2]) + ty0
            k = Int(et.valid_lo[3]) + tz0
            t_arr = et.arr
            e_arr = @inbounds d_e[fab_idx].arr
            inv_v = 1.0 / Float64(@inbounds d_vol[fab_idx].arr[i, j, k, 1])
            FT = eltype(t_arr)
            @inbounds begin
                t1 = Float64(e_arr[i, j, k, 1]) + Float64(t_arr[i, j, k, 1]) * inv_v
                t2 = Float64(e_arr[i, j, k, 2]) + Float64(t_arr[i, j, k, 2]) * inv_v
                t3 = Float64(e_arr[i, j, k, 3]) + Float64(t_arr[i, j, k, 3]) * inv_v
            end
            if do_smooth_j
                ja = @inbounds d_j[fab_idx].arr
                @inbounds begin
                    t1 -= c_mm * Float64(ja[i, j, k, 1])
                    t2 -= c_mm * Float64(ja[i, j, k, 2])
                    t3 -= c_mm * Float64(ja[i, j, k, 3])
                end
            end
            @inbounds begin
                t_arr[i, j, k, 1] = FT(t1)
                t_arr[i, j, k, 2] = FT(t2)
                t_arr[i, j, k, 3] = FT(t3)
            end
        end
    end
end

function _gpu_composite_rhs!(
        rhs_vec, sim::LP.ImplicitPICSimulation, st::LP._CompositeAMRState,
        gpu_c::_GpuCompositeCache, dt::Float64, t_theta::Float64, backend,
    )
    grid = sim.grid
    cfg = sim.solver_cfg
    nlev = LP.n_levels(grid)
    is_fake_2d = grid.is_fake_2d
    th_dt = cfg.theta * dt
    c_mm = LP.fourPI * th_dt
    do_smooth_j = cfg.smooth_J && cfg.n_smooth_J > 0
    cache = LP._ensure_nodal_shell_cache!(sim)

    do_smooth_j && _gpu_composite_smooth_J!(sim, st, gpu_c, backend)

    for lev in 0:(nlev - 1)
        cB = sim.center_B[lev + 1]
        if st.is_bounded || cfg.use_curl_upwind_B
            if lev == 0
                LP._apply_sim_center_B_bc!(sim, lev, cB; time = sim.time, clamp_lev_boundary = true)
            else
                AMReX.fill_boundary!(cB, LP.geometry(grid, lev))
                LP.apply_fake2d_k_clamp!(cB, is_fake_2d)
            end
            AMReX.copy!(st.comp_curl[lev + 1], cB, 0, 0, 3, 1)
        else
            AMReX.copy!(st.comp_curl[lev + 1], cB, 0, 0, 3, 0)
        end
        _gpu_composite_curl_transpose!(st.comp_curl[lev + 1], st.comp_t[lev + 1], st, grid, lev, backend)
        vol = LP.cell_volume(grid, lev)
        use_comov = cfg.solve_in_comoving && sim.e_bg !== nothing && lev < length(sim.e_bg)
        d_t = _get_desc(st.comp_t[lev + 1])
        d_j = _get_desc(sim.node_J_hat[lev + 1])
        d_ebg = use_comov ? _get_desc(sim.e_bg[lev + 1]) : d_t
        d_m = _get_desc(sim.node_mm[lev + 1])
        mx = Int(d_t.max_valid_dims[1]); my = Int(d_t.max_valid_dims[2]); mz = Int(d_t.max_valid_dims[3])
        _launch_3d!(
            _comp_rhs_accum_kernel!, backend, mx, my, mz, d_t.n_fabs,
            d_t, d_j, d_ebg, d_m, do_smooth_j, use_comov,
            LP.fourPI * vol, th_dt, vol * c_mm, is_fake_2d, mx, my, mz, d_t.n_fabs,
        )
    end

    LP.composite_fold!(st.comp_t, 3, grid, cache; do_wall_image = st.is_bounded)

    for lev in 0:(nlev - 1)
        d_t = _get_desc(st.comp_t[lev + 1])
        d_v = _get_desc(st.comp_vol[lev + 1])
        d_e = _get_desc(sim.node_E[lev + 1])
        d_j = do_smooth_j ? _get_desc(st.comp_j[lev + 1]) : d_t
        mx = Int(d_t.max_valid_dims[1]); my = Int(d_t.max_valid_dims[2]); mz = Int(d_t.max_valid_dims[3])
        _launch_3d!(
            _comp_rhs_finalize_kernel!, backend, mx, my, mz, d_t.n_fabs,
            d_t, d_v, d_e, d_j, do_smooth_j, c_mm, mx, my, mz, d_t.n_fabs,
        )
        if st.is_bounded
            AMReX.copy!(st.comp_x[lev + 1], sim.node_E[lev + 1], 0, 0, 3, Int(AMReX.n_grow(sim.node_E[lev + 1])))
            LP._apply_sim_node_E_bc!(sim, lev, st.comp_x[lev + 1]; time = t_theta, clamp_lev_boundary = (lev == 0), homogeneous = false)
            d_x = _get_desc(st.comp_x[lev + 1])
            d_f = _get_desc(st.comp_fixed[lev + 1])
            _launch_3d!(
                _comp_set_fixed_rows_kernel!, backend, mx, my, mz, d_t.n_fabs,
                d_t, d_x, d_e, d_f, mx, my, mz, d_t.n_fabs,
            )
        end
    end
    _gpu_composite_gather!(rhs_vec, st.comp_t, gpu_c, grid, backend)
    return rhs_vec
end

@kernel function _comp_build_precond_kernel!(
        inv_diag, d_m, d_fix,
        @Const(d_fab), @Const(d_i), @Const(d_j), @Const(d_k),
        @Const(offset::Int), @Const(cnt::Int),
        @Const(base0::Int), @Const(c_curl2::Float64), @Const(c_mm::Float64),
        @Const(d_cc_x::Float64), @Const(d_cc_y::Float64), @Const(d_cc_z::Float64),
        @Const(is_none::Bool), @Const(is_diag::Bool), @Const(is_fake_2d::Bool),
        @Const(use_upw_E::Bool), @Const(has_cs::Bool), d_cs, @Const(has_ub::Bool), d_ub,
        @Const(has_le::Bool), d_le, @Const(upw_coe::Float64), @Const(upw_cmax::Float64),
        @Const(upw_floor::Float64), @Const(upw_lim_th::Float64),
    )
    m = @index(Global, Linear)
    @inbounds if m <= cnt
        if is_none
            inv_diag[offset + m] = SMatrix{3, 3, Float64, 9}(
                1.0, 0.0, 0.0,
                0.0, 1.0, 0.0,
                0.0, 0.0, 1.0,
            )
        else
            fab = Int(d_fab[m])
            i = Int(d_i[m]); j = Int(d_j[m]); k = Int(d_k[m])
            m_arr = d_m[fab].arr
            fa = d_fix[fab].arr
            u1 = 0.0; u2 = 0.0; u3 = 0.0
            if use_upw_E
                u1, u2, u3 = _gpu_upwind_E_diag_at(
                    i, j, k, has_cs, d_cs[fab].arr, has_ub, d_ub[fab].arr, has_le, d_le[fab].arr,
                    upw_coe, upw_cmax, upw_floor, upw_lim_th, is_fake_2d,
                )
            end
            f1 = fa[i, j, k, 1] != 0
            f2 = fa[i, j, k, 2] != 0
            f3 = fa[i, j, k, 3] != 0
            if is_diag
                d1 = f1 ? 1.0 : (1.0 + c_curl2 * d_cc_x + c_mm * Float64(m_arr[i, j, k, base0 + 1]) + u1)
                d2 = f2 ? 1.0 : (1.0 + c_curl2 * d_cc_y + c_mm * Float64(m_arr[i, j, k, base0 + 5]) + u2)
                d3 = f3 ? 1.0 : (1.0 + c_curl2 * d_cc_z + c_mm * Float64(m_arr[i, j, k, base0 + 9]) + u3)
                inv_diag[offset + m] = SMatrix{3, 3, Float64, 9}(
                    1.0 / d1, 0.0, 0.0,
                    0.0, 1.0 / d2, 0.0,
                    0.0, 0.0, 1.0 / d3,
                )
            else
                a11 = 1.0 + c_curl2 * d_cc_x + c_mm * Float64(m_arr[i, j, k, base0 + 1]) + u1
                a21 = c_mm * Float64(m_arr[i, j, k, base0 + 2])
                a31 = c_mm * Float64(m_arr[i, j, k, base0 + 3])
                a12 = c_mm * Float64(m_arr[i, j, k, base0 + 4])
                a22 = 1.0 + c_curl2 * d_cc_y + c_mm * Float64(m_arr[i, j, k, base0 + 5]) + u2
                a32 = c_mm * Float64(m_arr[i, j, k, base0 + 6])
                a13 = c_mm * Float64(m_arr[i, j, k, base0 + 7])
                a23 = c_mm * Float64(m_arr[i, j, k, base0 + 8])
                a33 = 1.0 + c_curl2 * d_cc_z + c_mm * Float64(m_arr[i, j, k, base0 + 9]) + u3
                blk = LP._decouple_cond_wall_3x3(a11, a21, a31, a12, a22, a32, a13, a23, a33, f1, f2, f3)
                inv_diag[offset + m] = inv(blk)
            end
        end
    end
end

function _gpu_composite_build_precond!(
        sim::LP.ImplicitPICSimulation, st::LP._CompositeAMRState,
        gpu_c::_GpuCompositeCache, dt::Float64, backend,
    )
    grid = sim.grid
    cfg = sim.solver_cfg
    nlev = LP.n_levels(grid)
    is_fake_2d = grid.is_fake_2d
    th_dt = cfg.theta * dt
    c_curl2 = th_dt * th_dt
    c_mm = LP.fourPI * th_dt
    base0 = LP.stencil_offset_to_idx(0, 0, 0, is_fake_2d) * 9
    c_wt = is_fake_2d ? 1.0 : 0.5
    is_none = (cfg.precond_type == LP.PRECOND_NONE)
    is_diag = (cfg.precond_type == LP.PRECOND_DIAG)
    use_upw_E = cfg.use_upwind_E
    upw_cmax = cfg.c_max_E
    upw_floor = (cfg.use_upwind_B && cfg.fixed_upwind_vel > 0.0) ? cfg.fixed_upwind_vel : 0.0
    upw_lim_th = cfg.limiter_theta_E

    for lev in 0:(nlev - 1)
        lm = gpu_c.levels[lev + 1]
        lm.count == 0 && continue
        inv_dx = LP.inv_cell_size(grid, lev)
        idx2 = inv_dx[1]^2
        idy2 = inv_dx[2]^2
        idz2 = is_fake_2d ? 0.0 : inv_dx[3]^2
        d_cc_x = c_wt * (idy2 + idz2)
        d_cc_y = c_wt * (idx2 + idz2)
        d_cc_z = c_wt * (idx2 + idy2)
        upw_coe = use_upw_E ? (0.5 * th_dt / LP.cell_size(grid, lev)[1]) : 0.0
        has_cs = use_upw_E && upw_cmax <= 0.0 && sim.u_upwind_E !== nothing && lev < length(sim.u_upwind_E)
        has_ub = use_upw_E && !has_cs && upw_cmax <= 0.0 && sim.u_bg !== nothing && lev < length(sim.u_bg)
        has_le = use_upw_E && cfg.use_lagged_limiter

        d_m = _get_desc(sim.node_mm[lev + 1])
        d_f = _get_desc(st.comp_fixed[lev + 1])
        d_cs = has_cs ? _get_desc(sim.u_upwind_E[lev + 1]) : d_m
        d_ub = has_ub ? _get_desc(sim.u_bg[lev + 1]) : d_m
        d_le = has_le ? _get_desc(sim.node_E[lev + 1]) : d_m
        _comp_build_precond_kernel!(backend, 256)(
            gpu_c.inv_diag, d_m.entries, d_f.entries,
            lm.d_fab, lm.d_i, lm.d_j, lm.d_k,
            lm.offset, lm.count, base0, c_curl2, c_mm,
            d_cc_x, d_cc_y, d_cc_z, is_none, is_diag, is_fake_2d,
            use_upw_E, has_cs, d_cs.entries, has_ub, d_ub.entries, has_le, d_le.entries,
            upw_coe, upw_cmax, upw_floor, upw_lim_th;
            ndrange = lm.count,
        )
    end
    return nothing
end

struct _GpuCompositeMaxwellOp{B}
    sim::LP.ImplicitPICSimulation
    st::LP._CompositeAMRState
    gpu_c::_GpuCompositeCache
    backend::B
    dt::Float64
    t_eval::Float64
    ndof::Int
end
Base.eltype(::Type{<:_GpuCompositeMaxwellOp}) = Float64
Base.eltype(::_GpuCompositeMaxwellOp) = Float64
Base.size(op::_GpuCompositeMaxwellOp) = (op.ndof, op.ndof)
Base.size(op::_GpuCompositeMaxwellOp, ::Integer) = op.ndof

function LinearAlgebra.mul!(y::AMReX.GenericMPIDistVector, op::_GpuCompositeMaxwellOp, x::AMReX.GenericMPIDistVector)
    _gpu_composite_unpack!(op.st.comp_x, _vec_data(x), op.gpu_c, op.sim.grid, op.backend)
    _gpu_composite_complete!(op.st.comp_x, op.sim)
    _gpu_composite_matvec_core!(op.sim, op.st, op.dt, true, op.t_eval, op.backend)
    _gpu_composite_gather!(_vec_data(y), op.st.comp_t, op.gpu_c, op.sim.grid, op.backend)
    return y
end

struct _GpuCompositePrecondOp{VB, B}
    inv_diag::VB
    n_unknown::Int
    ndof::Int
    backend::B
end
Base.eltype(::Type{<:_GpuCompositePrecondOp}) = Float64
Base.eltype(::_GpuCompositePrecondOp) = Float64
Base.size(op::_GpuCompositePrecondOp) = (op.ndof, op.ndof)
Base.size(op::_GpuCompositePrecondOp, ::Integer) = op.ndof

function LinearAlgebra.mul!(y::AMReX.GenericMPIDistVector, op::_GpuCompositePrecondOp, x::AMReX.GenericMPIDistVector)
    op.n_unknown == 0 && return y
    _apply_invB_kernel!(op.backend, 256)(
        _vec_data(y), op.inv_diag, _vec_data(x), op.n_unknown; ndrange = op.n_unknown,
    )
    return y
end

@kernel function _comp_sub_vec_zero_kernel!(dst, @Const(sub), sol, @Const(n::Int))
    i = @index(Global, Linear)
    @inbounds if i <= n
        dst[i] -= sub[i]
        sol[i] = 0.0
    end
end

@kernel function _comp_add_vec_kernel!(dst, @Const(add), @Const(n::Int))
    i = @index(Global, Linear)
    @inbounds if i <= n
        dst[i] += add[i]
    end
end

function LP._gpu_solve_implicit_E_composite!(sim::LP.ImplicitPICSimulation, dt::Float64)::Nothing
    grid = sim.grid
    cfg = sim.solver_cfg
    t_theta = sim.time + cfg.theta * dt
    st = LP._gpu_composite_setup!(sim)::LP._CompositeAMRState
    gpu_c = _COMPOSITE_GPU_CACHE[st]::_GpuCompositeCache
    ndof = 3 * st.n_unknown
    total_ndof = AMReX.parallel_nprocs() > 1 ? AMReX.parallel_reduce_sum_long(Int64(ndof)) : Int64(ndof)
    total_ndof == 0 && return nothing

    _with_ext_stream(; sync_on_exit = true) do
        backend = _grid_backend(grid)
        rhs = gpu_c.rhs_buf
        e_old = gpu_c.eold_buf
        mv = gpu_c.mv_buf
        sol = gpu_c.sol_buf

        _gpu_composite_rhs!(rhs, sim, st, gpu_c, dt, t_theta, backend)
        _gpu_composite_gather!(e_old, sim.node_E, gpu_c, grid, backend)

        # Residual form: A dE = rhs - A E^n (use_zero_bc = false for E^n, true for dE)
        _gpu_composite_unpack!(st.comp_x, e_old, gpu_c, grid, backend)
        _gpu_composite_complete!(st.comp_x, sim)
        _gpu_composite_matvec_core!(sim, st, dt, false, t_theta, backend)
        _gpu_composite_gather!(mv, st.comp_t, gpu_c, grid, backend)
        if ndof > 0
            _comp_sub_vec_zero_kernel!(backend, 256)(rhs, mv, sol, ndof; ndrange = ndof)
        end

        _gpu_composite_build_precond!(sim, st, gpu_c, dt, backend)
        A_op = _GpuCompositeMaxwellOp(sim, st, gpu_c, backend, dt, t_theta, ndof)
        P_op = _GpuCompositePrecondOp(gpu_c.inv_diag, st.n_unknown, ndof, backend)
        MDV = AMReX.GenericMPIDistVector{Float64, typeof(rhs)}
        tol_eff = _FT === Float32 ? max(cfg.tol, 1.0e-5) : cfg.tol
        use_bicgstab = cfg.krylov_type == LP.SOLVER_BICGSTAB
        niter, rnorm = LP._krylov_maxwell_solve!(
            gpu_c, A_op, MDV(rhs), nothing, P_op,
            use_bicgstab, tol_eff, cfg.max_iter, sol,
            cfg.gmres_restart,
        )
        sim.last_krylov_iters = niter
        sim.last_krylov_rnorm = rnorm

        if ndof > 0
            _comp_add_vec_kernel!(backend, 256)(e_old, sol, ndof; ndrange = ndof)
        end
        _gpu_composite_unpack!(sim.node_E_theta, e_old, gpu_c, grid, backend)
        _gpu_composite_complete!(sim.node_E_theta, sim)
        LP._gpu_composite_fill_ghost!(sim.node_E_theta, sim, st, :final, t_theta)
    end
    return nothing
end

# GPU KernelAbstractions implementations for composite AMR prolongation,
# adjoint folding, nodal EMF interface synchronization, and divergence-free
# covered-B CGLS relaxation (mirrors src/amr_composite.jl).

@inline function _sync_and_override_sync!(
        mf::AMReX.JlMultiFab, status_imf::AMReX.JliMultiFab, geom::AMReX.JlGeometry, ncomp::Int,
    )
    AMReX.sync_julia_stream!()
    AMReX.override_sync!(mf, status_imf, Bit.is_owner, geom; ncomp = ncomp)
    return nothing
end

# ----------------------------------------------------------------------------
# Cell-Centered Single-Solve div(E): T = P R and T^T = R^T P^T
# ----------------------------------------------------------------------------

@kernel function _dive_prolong_ghosts_kernel!(
        d_fine, @Const(d_crse), @Const(d_cs),
        @Const(rx::Int), @Const(ry::Int), @Const(rz::Int),
        @Const(is_fake_2d::Bool), @Const(dk_max::Int), @Const(g_z::Int),
        @Const(fx::Int), @Const(fy::Int), @Const(fz::Int), @Const(nf::Int),
    )
    lin = @index(Global, Linear)
    if lin <= fx * fy * fz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, fx, fy, fz)
        ef = @inbounds d_fine[fab_idx]
        f_arr = ef.arr
        c_arr = @inbounds d_crse[fab_idx].arr
        st_arr = @inbounds d_cs[fab_idx].arr
        ilo = Int(ef.valid_lo[1]); jlo = Int(ef.valid_lo[2]); klo = Int(ef.valid_lo[3])
        nx = Int(ef.valid_dims[1]) + 2
        ny = Int(ef.valid_dims[2]) + 2
        nz = Int(ef.valid_dims[3]) + 2 * g_z
        if tx0 < nx && ty0 < ny && tz0 < nz
            i = ilo - 1 + tx0
            j = jlo - 1 + ty0
            k = klo - g_z + tz0
            if @inbounds LP._is_outer_ghost(st_arr[i, j, k, 1])
                ic, wx = LP._coarse_cell_parent(i, rx)
                jc, wy = LP._coarse_cell_parent(j, ry)
                kc, wz = is_fake_2d ? (k, 0.0) : LP._coarse_cell_parent(k, rz)
                val = 0.0
                @inbounds for dk in 0:dk_max
                    wk = dk == 0 ? (1.0 - wz) : wz
                    for dj in 0:1
                        wj = dj == 0 ? (1.0 - wy) : wy
                        wjk = wj * wk
                        for di in 0:1
                            wi = di == 0 ? (1.0 - wx) : wx
                            val += wi * wjk * Float64(c_arr[ic + di, jc + dj, kc + dk, 1])
                        end
                    end
                end
                @inbounds f_arr[i, j, k, 1] = _FT(val)
            end
        end
    end
end

@kernel function _dive_fold_ghosts_kernel!(
        d_fine, d_crse, @Const(d_cs),
        @Const(rx::Int), @Const(ry::Int), @Const(rz::Int),
        @Const(is_fake_2d::Bool), @Const(dk_max::Int), @Const(g_z::Int),
        @Const(fx::Int), @Const(fy::Int), @Const(fz::Int), @Const(nf::Int),
    )
    lin = @index(Global, Linear)
    if lin <= fx * fy * fz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, fx, fy, fz)
        ef = @inbounds d_fine[fab_idx]
        f_arr = ef.arr
        c_arr = @inbounds d_crse[fab_idx].arr
        st_arr = @inbounds d_cs[fab_idx].arr
        ilo = Int(ef.valid_lo[1]); jlo = Int(ef.valid_lo[2]); klo = Int(ef.valid_lo[3])
        nx = Int(ef.valid_dims[1]) + 2
        ny = Int(ef.valid_dims[2]) + 2
        nz = Int(ef.valid_dims[3]) + 2 * g_z
        if tx0 < nx && ty0 < ny && tz0 < nz
            i = ilo - 1 + tx0
            j = jlo - 1 + ty0
            k = klo - g_z + tz0
            if @inbounds LP._is_outer_ghost(st_arr[i, j, k, 1])
                val = @inbounds Float64(f_arr[i, j, k, 1])
                @inbounds f_arr[i, j, k, 1] = zero(_FT)
                if val != 0.0
                    ic, wx = LP._coarse_cell_parent(i, rx)
                    jc, wy = LP._coarse_cell_parent(j, ry)
                    kc, wz = is_fake_2d ? (k, 0.0) : LP._coarse_cell_parent(k, rz)
                    @inbounds for dk in 0:dk_max
                        wk = dk == 0 ? (1.0 - wz) : wz
                        for dj in 0:1
                            wj = dj == 0 ? (1.0 - wy) : wy
                            wjk = wj * wk
                            for di in 0:1
                                wi = di == 0 ? (1.0 - wx) : wx
                                _atomic_add_od4!(c_arr, ic + di, jc + dj, kc + dk, 1, _FT(wi * wjk * val))
                            end
                        end
                    end
                end
            end
        end
    end
end

@kernel function _dive_restrict_transpose_kernel!(
        d_fine, @Const(d_crse),
        @Const(rx::Int), @Const(ry::Int), @Const(rz::Int),
        @Const(is_fake_2d::Bool), @Const(share::Float64),
        @Const(fx::Int), @Const(fy::Int), @Const(fz::Int), @Const(nf::Int),
    )
    lin = @index(Global, Linear)
    if lin <= fx * fy * fz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, fx, fy, fz)
        ef = @inbounds d_fine[fab_idx]
        f_arr = ef.arr
        c_arr = @inbounds d_crse[fab_idx].arr
        nx = Int(ef.valid_dims[1])
        ny = Int(ef.valid_dims[2])
        nz = Int(ef.valid_dims[3])
        if tx0 < nx && ty0 < ny && tz0 < nz
            i = Int(ef.valid_lo[1]) + tx0
            j = Int(ef.valid_lo[2]) + ty0
            k = Int(ef.valid_lo[3]) + tz0
            ic = fld(i, rx)
            jc = fld(j, ry)
            kc = is_fake_2d ? k : fld(k, rz)
            @inbounds f_arr[i, j, k, 1] += _FT(share * Float64(c_arr[ic, jc, kc, 1]))
        end
    end
end

@kernel function _zero_refined_cells_kernel!(
        d_mf, @Const(d_cs),
        @Const(fx::Int), @Const(fy::Int), @Const(fz::Int), @Const(nf::Int),
    )
    lin = @index(Global, Linear)
    if lin <= fx * fy * fz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, fx, fy, fz)
        em = @inbounds d_mf[fab_idx]
        arr = em.arr
        st_arr = @inbounds d_cs[fab_idx].arr
        nx = Int(em.valid_dims[1])
        ny = Int(em.valid_dims[2])
        nz = Int(em.valid_dims[3])
        if tx0 < nx && ty0 < ny && tz0 < nz
            i = Int(em.valid_lo[1]) + tx0
            j = Int(em.valid_lo[2]) + ty0
            k = Int(em.valid_lo[3]) + tz0
            if @inbounds Bit.is_refined(st_arr[i, j, k, 1])
                @inbounds arr[i, j, k, 1] = zero(_FT)
            end
        end
    end
end

function LP._gpu_dive_extend!(mfs, grid::LP.PICGrid, cache::LP._DivEShellCache)::Nothing
    nlev = LP.n_levels(grid)
    is_fake_2d = grid.is_fake_2d
    dk_max = is_fake_2d ? 0 : 1
    g_z = is_fake_2d ? 0 : 1

    _with_ext_stream(; sync_on_exit = false) do
        backend = _grid_backend(grid)
        for flev in (nlev - 1):-1:1
            clev = flev - 1
            rx, ry, rz = Int32.(AMReX.ref_ratio_tuple(grid.amr, clev))
            AMReX.average_down!(
                mfs[flev + 1], mfs[clev + 1],
                LP.geometry(grid, flev), LP.geometry(grid, clev),
                Int32(0), Int32(1), rx, ry, rz,
            )
        end
        for lev in 0:(nlev - 1)
            AMReX.fill_boundary!(mfs[lev + 1], LP.geometry(grid, lev))
            lev == 0 && continue
            LP._ensure_dive_shell_level!(cache, grid, lev)
            clev = lev - 1
            rx, ry, rz = Int.(AMReX.ref_ratio_tuple(grid.amr, clev))
            ctmp = cache.extend_crse[lev]::AMReX.JlMultiFabAllocated
            AMReX.set_val!(ctmp, 0.0)
            AMReX.parallel_copy!(
                ctmp, mfs[lev], LP.geometry(grid, clev);
                ncomp = 1, snghost = 0, dnghost = 2,
            )
            d_fine = _get_desc(mfs[lev + 1])
            d_crse = _get_desc(ctmp)
            d_cs = _get_desc(grid.cell_status[lev + 1])
            fx = Int(d_fine.max_valid_dims[1]) + 2
            fy = Int(d_fine.max_valid_dims[2]) + 2
            fz = Int(d_fine.max_valid_dims[3]) + 2 * g_z
            _launch_3d!(
                _dive_prolong_ghosts_kernel!, backend, fx, fy, fz, d_fine.n_fabs,
                d_fine, d_crse, d_cs, rx, ry, rz, is_fake_2d, dk_max, g_z,
                fx, fy, fz, d_fine.n_fabs,
            )
        end
    end
    return nothing
end

function LP._gpu_dive_fold!(mfs, grid::LP.PICGrid, cache::LP._DivEShellCache)::Nothing
    nlev = LP.n_levels(grid)
    is_fake_2d = grid.is_fake_2d
    dk_max = is_fake_2d ? 0 : 1
    g_z = is_fake_2d ? 0 : 1

    _with_ext_stream(; sync_on_exit = false) do
        backend = _grid_backend(grid)
        for flev in (nlev - 1):-1:1
            LP._ensure_dive_shell_level!(cache, grid, flev)
            clev = flev - 1
            rx, ry, rz = Int.(AMReX.ref_ratio_tuple(grid.amr, clev))
            ctmp = cache.fold_ghost_crse[flev]::AMReX.JlMultiFabAllocated
            plan = cache.fold_ghost_plans[flev]::AMReX.ParallelAddPlan
            AMReX.set_val!(ctmp, 0.0)
            d_fine = _get_desc(mfs[flev + 1])
            d_crse = _get_desc(ctmp)
            d_cs = _get_desc(grid.cell_status[flev + 1])
            fx = Int(d_fine.max_valid_dims[1]) + 2
            fy = Int(d_fine.max_valid_dims[2]) + 2
            fz = Int(d_fine.max_valid_dims[3]) + 2 * g_z
            _launch_3d!(
                _dive_fold_ghosts_kernel!, backend, fx, fy, fz, d_fine.n_fabs,
                d_fine, d_crse, d_cs, rx, ry, rz, is_fake_2d, dk_max, g_z,
                fx, fy, fz, d_fine.n_fabs,
            )
            AMReX.sync_julia_stream!()
            AMReX.parallel_add!(mfs[clev + 1], ctmp, plan; ncomp = 1, tag = 9101 + flev)
        end
        for clev in 0:(nlev - 2)
            flev = clev + 1
            LP._ensure_dive_shell_level!(cache, grid, flev)
            rx, ry, rz = Int.(AMReX.ref_ratio_tuple(grid.amr, clev))
            share = 1.0 / Float64(rx * ry * (is_fake_2d ? 1 : rz))
            ctmp = cache.fold_avg_crse[flev]::AMReX.JlMultiFabAllocated
            AMReX.set_val!(ctmp, 0.0)
            AMReX.parallel_copy!(
                ctmp, mfs[clev + 1], LP.geometry(grid, clev);
                ncomp = 1, snghost = 0, dnghost = 0,
            )
            d_fine = _get_desc(mfs[flev + 1])
            d_crse = _get_desc(ctmp)
            fx = Int(d_fine.max_valid_dims[1])
            fy = Int(d_fine.max_valid_dims[2])
            fz = Int(d_fine.max_valid_dims[3])
            _launch_3d!(
                _dive_restrict_transpose_kernel!, backend, fx, fy, fz, d_fine.n_fabs,
                d_fine, d_crse, rx, ry, rz, is_fake_2d, share,
                fx, fy, fz, d_fine.n_fabs,
            )
            d_cmf = _get_desc(mfs[clev + 1])
            d_cs = _get_desc(grid.cell_status[clev + 1])
            cx = Int(d_cmf.max_valid_dims[1])
            cy = Int(d_cmf.max_valid_dims[2])
            cz = Int(d_cmf.max_valid_dims[3])
            _launch_3d!(
                _zero_refined_cells_kernel!, backend, cx, cy, cz, d_cmf.n_fabs,
                d_cmf, d_cs, cx, cy, cz, d_cmf.n_fabs,
            )
        end
    end
    return nothing
end

# ----------------------------------------------------------------------------
# Nodal Coarse-Fine Prolongation, Folding, and Interface Synchronization
# ----------------------------------------------------------------------------

@kernel function _fill_fine_nodal_edge_kernel!(
        d_fine, @Const(d_crse), @Const(d_cs),
        @Const(rx::Int), @Const(ry::Int), @Const(rz::Int),
        @Const(ncomp::Int), @Const(is_fake_2d::Bool),
        @Const(fx::Int), @Const(fy::Int), @Const(fz::Int), @Const(nf::Int),
    )
    lin = @index(Global, Linear)
    if lin <= fx * fy * fz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, fx, fy, fz)
        ef = @inbounds d_fine[fab_idx]
        f_arr = ef.arr
        c_arr = @inbounds d_crse[fab_idx].arr
        cs_arr = @inbounds d_cs[fab_idx].arr
        nx = Int(ef.valid_dims[1])
        ny = Int(ef.valid_dims[2])
        nz = Int(ef.valid_dims[3])
        if tx0 < nx && ty0 < ny && tz0 < nz
            i = Int(ef.valid_lo[1]) + tx0
            j = Int(ef.valid_lo[2]) + ty0
            k = Int(ef.valid_lo[3]) + tz0
            if LP._is_coarse_fine_edge(cs_arr, i, j, k, is_fake_2d)
                ic, wx = LP._coarse_node_parent(i, rx)
                jc, wy = LP._coarse_node_parent(j, ry)
                kc, wz = is_fake_2d ? (k, 0.0) : LP._coarse_node_parent(k, rz)
                @inbounds for c in 1:ncomp
                    val = 0.0
                    for dk in 0:1
                        wk = dk == 0 ? (1.0 - wz) : wz
                        wk == 0.0 && continue
                        for dj in 0:1
                            wj = dj == 0 ? (1.0 - wy) : wy
                            wj == 0.0 && continue
                            wjk = wj * wk
                            for di in 0:1
                                wi = di == 0 ? (1.0 - wx) : wx
                                wi == 0.0 && continue
                                val += wi * wjk * Float64(c_arr[ic + di, jc + dj, kc + dk, c])
                            end
                        end
                    end
                    f_arr[i, j, k, c] = _FT(val)
                end
            end
        end
    end
end

@kernel function _fill_fine_nodal_bny_kernel!(
        d_fine, @Const(d_crse), @Const(d_ns),
        @Const(rx::Int), @Const(ry::Int), @Const(rz::Int),
        @Const(ncomp::Int), @Const(ng_f::Int), @Const(g_z::Int), @Const(is_fake_2d::Bool),
        @Const(fx::Int), @Const(fy::Int), @Const(fz::Int), @Const(nf::Int),
    )
    lin = @index(Global, Linear)
    if lin <= fx * fy * fz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, fx, fy, fz)
        ef = @inbounds d_fine[fab_idx]
        f_arr = ef.arr
        c_arr = @inbounds d_crse[fab_idx].arr
        ns_arr = @inbounds d_ns[fab_idx].arr
        ilo = Int(ef.valid_lo[1]); jlo = Int(ef.valid_lo[2]); klo = Int(ef.valid_lo[3])
        nx = Int(ef.valid_dims[1]) + 2 * ng_f
        ny = Int(ef.valid_dims[2]) + 2 * ng_f
        nz = Int(ef.valid_dims[3]) + 2 * g_z
        if tx0 < nx && ty0 < ny && tz0 < nz
            i = ilo - ng_f + tx0
            j = jlo - ng_f + ty0
            k = klo - g_z + tz0
            if @inbounds LP._is_outer_ghost(ns_arr[i, j, k, 1])
                ic, wx = LP._coarse_node_parent(i, rx)
                jc, wy = LP._coarse_node_parent(j, ry)
                kc, wz = is_fake_2d ? (k, 0.0) : LP._coarse_node_parent(k, rz)
                @inbounds for c in 1:ncomp
                    val = 0.0
                    for dk in 0:1
                        wk = dk == 0 ? (1.0 - wz) : wz
                        wk == 0.0 && continue
                        for dj in 0:1
                            wj = dj == 0 ? (1.0 - wy) : wy
                            wj == 0.0 && continue
                            wjk = wj * wk
                            for di in 0:1
                                wi = di == 0 ? (1.0 - wx) : wx
                                wi == 0.0 && continue
                                val += wi * wjk * Float64(c_arr[ic + di, jc + dj, kc + dk, c])
                            end
                        end
                    end
                    f_arr[i, j, k, c] = _FT(val)
                end
            end
        end
    end
end

@kernel function _composite_fold_kernel!(
        @Const(d_fine), d_crse, @Const(d_cs), @Const(d_ns),
        @Const(rx::Int), @Const(ry::Int), @Const(rz::Int),
        @Const(ncomp::Int), @Const(is_fake_2d::Bool),
        @Const(use_wi::Bool), @Const(wlo::NTuple{3, Int}), @Const(whi::NTuple{3, Int}),
        @Const(fx::Int), @Const(fy::Int), @Const(fz::Int), @Const(nf::Int),
    )
    lin = @index(Global, Linear)
    if lin <= fx * fy * fz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, fx, fy, fz)
        ef = @inbounds d_fine[fab_idx]
        f_arr = ef.arr
        c_arr = @inbounds d_crse[fab_idx].arr
        cs_arr = @inbounds d_cs[fab_idx].arr
        ns_arr = @inbounds d_ns[fab_idx].arr
        nx = Int(ef.valid_dims[1])
        ny = Int(ef.valid_dims[2])
        nz = Int(ef.valid_dims[3])
        if tx0 < nx && ty0 < ny && tz0 < nz
            i = Int(ef.valid_lo[1]) + tx0
            j = Int(ef.valid_lo[2]) + ty0
            k = Int(ef.valid_lo[3]) + tz0
            if LP._is_coarse_fine_edge(cs_arr, i, j, k, is_fake_2d) &&
                    @inbounds Bit.is_owner(ns_arr[i, j, k, 1])
                ic, wx = LP._coarse_node_parent(i, rx)
                jc, wy = LP._coarse_node_parent(j, ry)
                kc, wz = is_fake_2d ? (k, 0.0) : LP._coarse_node_parent(k, rz)
                @inbounds for dk in 0:1
                    wk = dk == 0 ? (1.0 - wz) : wz
                    wk == 0.0 && continue
                    if use_wi && wk < 1.0 && (kc + dk == wlo[3] || kc + dk == whi[3])
                        wk *= 2.0
                    end
                    for dj in 0:1
                        wj = dj == 0 ? (1.0 - wy) : wy
                        wj == 0.0 && continue
                        if use_wi && wj < 1.0 && (jc + dj == wlo[2] || jc + dj == whi[2])
                            wj *= 2.0
                        end
                        wjk = wj * wk
                        for di in 0:1
                            wi = di == 0 ? (1.0 - wx) : wx
                            wi == 0.0 && continue
                            if use_wi && wi < 1.0 && (ic + di == wlo[1] || ic + di == whi[1])
                                wi *= 2.0
                            end
                            w = wi * wjk
                            for c in 1:ncomp
                                _atomic_add_od4!(
                                    c_arr, ic + di, jc + dj, kc + dk, c,
                                    _FT(w * Float64(f_arr[i, j, k, c])),
                                )
                            end
                        end
                    end
                end
            end
        end
    end
end

@kernel function _sum_two_lev_interface_kernel!(
        d_crse, @Const(d_from_fine), @Const(d_cs), @Const(dk_lo::Int),
        @Const(cx::Int), @Const(cy::Int), @Const(cz::Int), @Const(nf::Int),
    )
    lin = @index(Global, Linear)
    if lin <= cx * cy * cz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, cx, cy, cz)
        ec = @inbounds d_crse[fab_idx]
        c_arr = ec.arr
        f_arr = @inbounds d_from_fine[fab_idx].arr
        cs_arr = @inbounds d_cs[fab_idx].arr
        nx = Int(ec.valid_dims[1])
        ny = Int(ec.valid_dims[2])
        nz = Int(ec.valid_dims[3])
        if tx0 < nx && ty0 < ny && tz0 < nz
            i = Int(ec.valid_lo[1]) + tx0
            j = Int(ec.valid_lo[2]) + ty0
            k = Int(ec.valid_lo[3]) + tz0
            has_cov = false
            @inbounds for dk in dk_lo:0, dj in -1:0, di in -1:0
                if Bit.is_refined(cs_arr[i + di, j + dj, k + dk, 1])
                    has_cov = true
                end
            end
            if has_cov
                @inbounds c_arr[i, j, k, 1] += f_arr[i, j, k, 1]
            end
        end
    end
end

@kernel function _sync_emf_coarse_interface_kernel!(
        d_crse, @Const(d_from_fine), @Const(d_cs), @Const(dk_lo::Int),
        @Const(cx::Int), @Const(cy::Int), @Const(cz::Int), @Const(nf::Int),
    )
    lin = @index(Global, Linear)
    if lin <= cx * cy * cz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, cx, cy, cz)
        ec = @inbounds d_crse[fab_idx]
        e_arr = ec.arr
        ef_arr = @inbounds d_from_fine[fab_idx].arr
        cs_arr = @inbounds d_cs[fab_idx].arr
        nx = Int(ec.valid_dims[1])
        ny = Int(ec.valid_dims[2])
        nz = Int(ec.valid_dims[3])
        if tx0 < nx && ty0 < ny && tz0 < nz
            i = Int(ec.valid_lo[1]) + tx0
            j = Int(ec.valid_lo[2]) + ty0
            k = Int(ec.valid_lo[3]) + tz0
            has_cov = false
            has_uncov = false
            @inbounds for dk in dk_lo:0, dj in -1:0, di in -1:0
                st = cs_arr[i + di, j + dj, k + dk, 1]
                if Bit.is_refined(st)
                    has_cov = true
                elseif !Bit.is_domain_boundary(st)
                    has_uncov = true
                end
            end
            if has_cov && has_uncov
                @inbounds begin
                    e_arr[i, j, k, 1] = ef_arr[i, j, k, 1]
                    e_arr[i, j, k, 2] = ef_arr[i, j, k, 2]
                    e_arr[i, j, k, 3] = ef_arr[i, j, k, 3]
                end
            end
        end
    end
end

function LP._gpu_fill_fine_lev_edge_from_coarse!(
        crse::AMReX.JlMultiFab, fine::AMReX.JlMultiFab,
        grid::LP.PICGrid, flev::Int, ncomp::Int, cache::LP._NodalShellCache,
    )::Nothing
    clev = flev - 1
    rx, ry, rz = Int.(AMReX.ref_ratio_tuple(grid.amr, clev))
    is_fake_2d = grid.is_fake_2d
    _with_ext_stream(; sync_on_exit = false) do
        backend = _grid_backend(grid)
        ctmp, _, _ = LP._ensure_nodal_shell_level!(cache, grid, flev, ncomp)
        AMReX.set_val!(ctmp, 0.0)
        AMReX.parallel_copy!(
            ctmp, crse, LP.geometry(grid, clev);
            ncomp = ncomp, snghost = 0, dnghost = 0,
        )
        d_fine = _get_desc(fine)
        d_crse = _get_desc(ctmp)
        d_cs = _get_desc(grid.cell_status[flev + 1])
        fx = Int(d_fine.max_valid_dims[1])
        fy = Int(d_fine.max_valid_dims[2])
        fz = Int(d_fine.max_valid_dims[3])
        _launch_3d!(
            _fill_fine_nodal_edge_kernel!, backend, fx, fy, fz, d_fine.n_fabs,
            d_fine, d_crse, d_cs, rx, ry, rz, ncomp, is_fake_2d,
            fx, fy, fz, d_fine.n_fabs,
        )
    end
    return nothing
end

function LP._gpu_fill_fine_lev_bny_from_coarse!(
        crse::AMReX.JlMultiFab, fine::AMReX.JlMultiFab,
        grid::LP.PICGrid, flev::Int, ncomp::Int, cache::LP._NodalShellCache,
    )::Nothing
    clev = flev - 1
    rx, ry, rz = Int.(AMReX.ref_ratio_tuple(grid.amr, clev))
    is_fake_2d = grid.is_fake_2d
    ng_f = Int(AMReX.n_grow(fine))
    g_z = is_fake_2d ? 0 : ng_f
    _with_ext_stream(; sync_on_exit = false) do
        backend = _grid_backend(grid)
        _, ctmp, _ = LP._ensure_nodal_shell_level!(cache, grid, flev, ncomp)
        AMReX.set_val!(ctmp, 0.0)
        AMReX.parallel_copy!(
            ctmp, crse, LP.geometry(grid, clev);
            ncomp = ncomp, snghost = 0, dnghost = 2,
        )
        d_fine = _get_desc(fine)
        d_crse = _get_desc(ctmp)
        d_ns = _get_desc(grid.node_status[flev + 1])
        fx = Int(d_fine.max_valid_dims[1]) + 2 * ng_f
        fy = Int(d_fine.max_valid_dims[2]) + 2 * ng_f
        fz = Int(d_fine.max_valid_dims[3]) + 2 * g_z
        _launch_3d!(
            _fill_fine_nodal_bny_kernel!, backend, fx, fy, fz, d_fine.n_fabs,
            d_fine, d_crse, d_ns, rx, ry, rz, ncomp, ng_f, g_z, is_fake_2d,
            fx, fy, fz, d_fine.n_fabs,
        )
    end
    return nothing
end

function LP._gpu_composite_fold!(
        mfs, ncomp::Int, grid::LP.PICGrid, cache::LP._NodalShellCache, do_wall_image::Bool,
    )::Nothing
    nlev = LP.n_levels(grid)
    is_fake_2d = grid.is_fake_2d
    is_per = grid.config.is_periodic
    is_bounded = !all(d -> is_per[d] || (is_fake_2d && d == 3), 1:3)
    use_wi = is_bounded && do_wall_image

    _with_ext_stream(; sync_on_exit = false) do
        backend = _grid_backend(grid)
        for flev in (nlev - 1):-1:1
            clev = flev - 1
            rx, ry, rz = Int.(AMReX.ref_ratio_tuple(grid.amr, clev))
            ctmp, _, plan = LP._ensure_nodal_shell_level!(cache, grid, flev, ncomp)
            AMReX.set_val!(ctmp, 0.0)
            drx, dry, drz = grid.domain_bounds[clev + 1]
            wlo = (
                is_per[1] ? typemin(Int) : first(drx),
                is_per[2] ? typemin(Int) : first(dry),
                (is_fake_2d || is_per[3]) ? typemin(Int) : first(drz),
            )
            whi = (
                is_per[1] ? typemin(Int) : (last(drx) + 1),
                is_per[2] ? typemin(Int) : (last(dry) + 1),
                (is_fake_2d || is_per[3]) ? typemin(Int) : (last(drz) + 1),
            )
            d_fine = _get_desc(mfs[flev + 1])
            d_crse = _get_desc(ctmp)
            d_cs = _get_desc(grid.cell_status[flev + 1])
            d_ns = _get_desc(grid.node_status[flev + 1])
            fx = Int(d_fine.max_valid_dims[1])
            fy = Int(d_fine.max_valid_dims[2])
            fz = Int(d_fine.max_valid_dims[3])
            _launch_3d!(
                _composite_fold_kernel!, backend, fx, fy, fz, d_fine.n_fabs,
                d_fine, d_crse, d_cs, d_ns, rx, ry, rz, ncomp, is_fake_2d,
                use_wi, wlo, whi, fx, fy, fz, d_fine.n_fabs,
            )
            AMReX.sync_julia_stream!()
            AMReX.parallel_add!(mfs[clev + 1], ctmp, plan; ncomp = ncomp, tag = 9201 + flev)
        end
    end
    return nothing
end

function LP._gpu_sum_two_lev_interface_node!(
        crse_mf::AMReX.JlMultiFab, fine_mf::AMReX.JlMultiFab,
        grid::LP.PICGrid, clev::Int, cache::LP._NodalShellCache,
    )::Nothing
    flev = clev + 1
    rx, ry, rz = Int32.(AMReX.ref_ratio_tuple(grid.amr, clev))
    cgeom = LP.geometry(grid, clev)
    fgeom = LP.geometry(grid, flev)
    is_fake_2d = grid.is_fake_2d
    dk_lo = is_fake_2d ? 0 : -1

    _with_ext_stream(; sync_on_exit = false) do
        backend = _grid_backend(grid)
        crse_of_fine, _, _ = LP._ensure_nodal_shell_level!(cache, grid, flev, 1)
        AMReX.set_val!(crse_of_fine, 0.0)
        AMReX.average_down_nodal!(fine_mf, crse_of_fine, rx, ry, rz, Int32(0))
        from_fine = LP.allocate_node_mf(grid, clev, 1, 0; init_val = 0.0)
        AMReX.parallel_copy!(from_fine, crse_of_fine, cgeom; ncomp = 1, snghost = 0, dnghost = 0)

        d_crse = _get_desc(crse_mf)
        d_ff = _get_desc(from_fine)
        d_cs = _get_desc(grid.cell_status[clev + 1])
        cx = Int(d_crse.max_valid_dims[1])
        cy = Int(d_crse.max_valid_dims[2])
        cz = Int(d_crse.max_valid_dims[3])
        _launch_3d!(
            _sum_two_lev_interface_kernel!, backend, cx, cy, cz, d_crse.n_fabs,
            d_crse, d_ff, d_cs, dk_lo, cx, cy, cz, d_crse.n_fabs,
        )
        _sync_and_override_sync!(crse_mf, grid.node_status[clev + 1], cgeom, 1)
        LP.apply_fake2d_k_clamp!(crse_mf, is_fake_2d)

        LP.fill_fine_lev_edge_from_coarse!(crse_mf, fine_mf, grid, flev, 1, cache)
        _sync_and_override_sync!(fine_mf, grid.node_status[flev + 1], fgeom, 1)
        LP.apply_fake2d_k_clamp!(fine_mf, is_fake_2d)
    end
    return nothing
end

function LP._gpu_sync_emf_at_interface!(
        node_emf, grid::LP.PICGrid, cache::LP._NodalShellCache, apply_bc_cb,
    )::Nothing
    nlev = LP.n_levels(grid)
    nlev <= 1 && return nothing
    is_fake_2d = grid.is_fake_2d
    dk_lo = is_fake_2d ? 0 : -1

    _with_ext_stream(; sync_on_exit = false) do
        backend = _grid_backend(grid)
        for flev in (nlev - 1):-1:1
            clev = flev - 1
            rx, ry, rz = Int32.(AMReX.ref_ratio_tuple(grid.amr, clev))
            cgeom = LP.geometry(grid, clev)
            fgeom = LP.geometry(grid, flev)

            _sync_and_override_sync!(node_emf[flev + 1], grid.node_status[flev + 1], fgeom, 3)
            crse_of_fine, _, _ = LP._ensure_nodal_shell_level!(cache, grid, flev, 3)
            AMReX.set_val!(crse_of_fine, 0.0)
            AMReX.average_down_nodal!(node_emf[flev + 1], crse_of_fine, rx, ry, rz, Int32(0))
            from_fine = LP.allocate_node_mf(grid, clev, 3, 0; init_val = 0.0)
            AMReX.parallel_copy!(from_fine, crse_of_fine, cgeom; ncomp = 3, snghost = 0, dnghost = 0)

            d_crse = _get_desc(node_emf[clev + 1])
            d_ff = _get_desc(from_fine)
            d_cs = _get_desc(grid.cell_status[clev + 1])
            cx = Int(d_crse.max_valid_dims[1])
            cy = Int(d_crse.max_valid_dims[2])
            cz = Int(d_crse.max_valid_dims[3])
            _launch_3d!(
                _sync_emf_coarse_interface_kernel!, backend, cx, cy, cz, d_crse.n_fabs,
                d_crse, d_ff, d_cs, dk_lo, cx, cy, cz, d_crse.n_fabs,
            )
            _sync_and_override_sync!(node_emf[clev + 1], grid.node_status[clev + 1], cgeom, 3)
            LP.apply_fake2d_k_clamp!(node_emf[clev + 1], is_fake_2d)
        end

        for flev in 1:(nlev - 1)
            fgeom = LP.geometry(grid, flev)
            LP.fill_fine_lev_edge_from_coarse!(node_emf[flev], node_emf[flev + 1], grid, flev, 3, cache)
            _sync_and_override_sync!(node_emf[flev + 1], grid.node_status[flev + 1], fgeom, 3)
            LP.apply_fake2d_k_clamp!(node_emf[flev + 1], is_fake_2d)
            if apply_bc_cb !== nothing
                apply_bc_cb(node_emf[flev + 1], flev)
            end
        end
    end
    return nothing
end

# ----------------------------------------------------------------------------
# Divergence-Free CGLS Covered-B Relaxation
# ----------------------------------------------------------------------------

@kernel function _build_inner_node_mask_kernel!(
        d_mask, @Const(d_cs), @Const(k_off::Int),
        @Const(nx_max::Int), @Const(ny_max::Int), @Const(nz_max::Int), @Const(nf::Int),
    )
    lin = @index(Global, Linear)
    if lin <= nx_max * ny_max * nz_max * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, nx_max, ny_max, nz_max)
        em = @inbounds d_mask[fab_idx]
        ma = em.arr
        st_arr = @inbounds d_cs[fab_idx].arr
        nx = Int(em.valid_dims[1])
        ny = Int(em.valid_dims[2])
        nz = Int(em.valid_dims[3])
        if tx0 < nx && ty0 < ny && tz0 < nz
            i = Int(em.valid_lo[1]) + tx0
            j = Int(em.valid_lo[2]) + ty0
            k = Int(em.valid_lo[3]) + tz0
            inner = true
            @inbounds for kk in 0:k_off, jj in 0:1, ii in 0:1
                if !Bit.is_refined(st_arr[i - ii, j - jj, k - kk, 1])
                    inner = false
                end
            end
            @inbounds ma[i, j, k, 1] = inner ? Int32(1) : Int32(0)
        end
    end
end

@kernel function _relax_B_init_rhs_kernel!(
        d_B, d_r, @Const(d_target), @Const(d_cs), @Const(d_chi),
        @Const(use_chi_p::Bool), @Const(is_fake_2d::Bool), @Const(k_off::Int),
        @Const(n_relax::Int), @Const(relax_weight::Float64), @Const(vac_relax_weight::Float64),
        @Const(cx::Int), @Const(cy::Int), @Const(cz::Int), @Const(nf::Int),
    )
    lin = @index(Global, Linear)
    if lin <= cx * cy * cz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, cx, cy, cz)
        eb = @inbounds d_B[fab_idx]
        b_arr = eb.arr
        r_arr = @inbounds d_r[fab_idx].arr
        t_arr = @inbounds d_target[fab_idx].arr
        st_arr = @inbounds d_cs[fab_idx].arr
        nx = Int(eb.valid_dims[1])
        ny = Int(eb.valid_dims[2])
        nz = Int(eb.valid_dims[3])
        if tx0 < nx && ty0 < ny && tz0 < nz
            i = Int(eb.valid_lo[1]) + tx0
            j = Int(eb.valid_lo[2]) + ty0
            k = Int(eb.valid_lo[3]) + tz0
            if @inbounds Bit.is_refined(st_arr[i, j, k, 1])
                w_cell = relax_weight
                if use_chi_p
                    chi_arr = @inbounds d_chi[fab_idx].arr
                    min_chi = 1.0e4
                    @inbounds for ok in 0:k_off, oj in 0:1, oi in 0:1
                        cv = Float64(chi_arr[i + oi, j + oj, k + ok, 1])
                        cv < min_chi && (min_chi = cv)
                    end
                    chi2 = min_chi * min_chi
                    w_cell = vac_relax_weight + (relax_weight - vac_relax_weight) * (chi2 / (1.0 + chi2))
                    if is_fake_2d
                        @inbounds b_arr[i, j, k, 3] += _FT(w_cell * (Float64(t_arr[i, j, k, 3]) - Float64(b_arr[i, j, k, 3])))
                    end
                end
                @inbounds for c in 1:n_relax
                    r_arr[i, j, k, c] = _FT(w_cell * (Float64(t_arr[i, j, k, c]) - Float64(b_arr[i, j, k, c])))
                end
            end
        end
    end
end

@kernel function _relax_B_curlT_kernel!(
        d_s, @Const(d_r), @Const(d_mask),
        @Const(use_z::Bool), @Const(k_off::Int),
        @Const(c_idx::Float64), @Const(c_idy::Float64), @Const(c_idz::Float64),
        @Const(cx::Int), @Const(cy::Int), @Const(cz::Int), @Const(nf::Int),
    )
    lin = @index(Global, Linear)
    if lin <= cx * cy * cz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, cx, cy, cz)
        es = @inbounds d_s[fab_idx]
        sa = es.arr
        da = @inbounds d_r[fab_idx].arr
        ma = @inbounds d_mask[fab_idx].arr
        nx = Int(es.valid_dims[1])
        ny = Int(es.valid_dims[2])
        nz = Int(es.valid_dims[3])
        if tx0 < nx && ty0 < ny && tz0 < nz
            i = Int(es.valid_lo[1]) + tx0
            j = Int(es.valid_lo[2]) + ty0
            k = Int(es.valid_lo[3]) + tz0
            if @inbounds ma[i, j, k, 1] == 0
                @inbounds begin
                    sa[i, j, k, 1] = zero(_FT)
                    sa[i, j, k, 2] = zero(_FT)
                    sa[i, j, k, 3] = zero(_FT)
                end
            else
                pzT_y = 0.0; pzT_x = 0.0
                if use_z
                    @inbounds for jj in 0:1, ii in 0:1
                        pzT_y += Float64(da[i - ii, j - jj, k - 1, 2]) - Float64(da[i - ii, j - jj, k, 2])
                        pzT_x += Float64(da[i - ii, j - jj, k - 1, 1]) - Float64(da[i - ii, j - jj, k, 1])
                    end
                    pzT_y *= c_idz
                    pzT_x *= c_idz
                end
                pyT_x = 0.0; pyT_z = 0.0
                @inbounds for kk in 0:k_off, ii in 0:1
                    pyT_x += Float64(da[i - ii, j - 1, k - kk, 1]) - Float64(da[i - ii, j, k - kk, 1])
                    pyT_z += Float64(da[i - ii, j - 1, k - kk, 3]) - Float64(da[i - ii, j, k - kk, 3])
                end
                pyT_x *= c_idy
                pyT_z *= c_idy
                pxT_z = 0.0; pxT_y = 0.0
                @inbounds for kk in 0:k_off, jj in 0:1
                    pxT_z += Float64(da[i - 1, j - jj, k - kk, 3]) - Float64(da[i, j - jj, k - kk, 3])
                    pxT_y += Float64(da[i - 1, j - jj, k - kk, 2]) - Float64(da[i, j - jj, k - kk, 2])
                end
                pxT_z *= c_idx
                pxT_y *= c_idx
                @inbounds begin
                    sa[i, j, k, 1] = _FT(pzT_y - pyT_z)
                    sa[i, j, k, 2] = _FT(pxT_z - pzT_x)
                    sa[i, j, k, 3] = _FT(pyT_x - pxT_y)
                end
            end
        end
    end
end

@kernel function _relax_B_curl2d_kernel!(
        d_q, @Const(d_p), @Const(c_idx::Float64), @Const(c_idy::Float64),
        @Const(cx::Int), @Const(cy::Int), @Const(cz::Int), @Const(nf::Int),
    )
    lin = @index(Global, Linear)
    if lin <= cx * cy * cz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, cx, cy, cz)
        eq = @inbounds d_q[fab_idx]
        qa = eq.arr
        pa = @inbounds d_p[fab_idx].arr
        nx = Int(eq.valid_dims[1])
        ny = Int(eq.valid_dims[2])
        nz = Int(eq.valid_dims[3])
        if tx0 < nx && ty0 < ny && tz0 < nz
            i = Int(eq.valid_lo[1]) + tx0
            j = Int(eq.valid_lo[2]) + ty0
            k = Int(eq.valid_lo[3]) + tz0
            @inbounds begin
                pyAz = c_idy * (Float64(pa[i, j + 1, 0, 3]) + Float64(pa[i + 1, j + 1, 0, 3]) - Float64(pa[i, j, 0, 3]) - Float64(pa[i + 1, j, 0, 3]))
                pxAz = c_idx * (Float64(pa[i + 1, j, 0, 3]) + Float64(pa[i + 1, j + 1, 0, 3]) - Float64(pa[i, j, 0, 3]) - Float64(pa[i, j + 1, 0, 3]))
                qa[i, j, k, 1] = _FT(pyAz)
                qa[i, j, k, 2] = _FT(-pxAz)
                qa[i, j, k, 3] = zero(_FT)
            end
        end
    end
end

@kernel function _nodal_owner_dot_pass1_kernel!(
        buf, @Const(d_a), @Const(d_b), @Const(d_ns), @Const(ncomp::Int),
        @Const(cx::Int), @Const(cy::Int), @Const(cz::Int), @Const(nf::Int), @Const(ng::Int),
    )
    tid = @index(Local, Linear)
    gid = @index(Group, Linear)
    lmem = @localmem Float64 (256,)
    total = cx * cy * cz * nf
    loc = 0.0
    lin = (gid - 1) * 256 + tid
    stride = ng * 256
    while lin <= total
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, cx, cy, cz)
        ea = @inbounds d_a[fab_idx]
        aa = ea.arr
        ba = @inbounds d_b[fab_idx].arr
        ns = @inbounds d_ns[fab_idx].arr
        nx = Int(ea.valid_dims[1])
        ny = Int(ea.valid_dims[2])
        nz = Int(ea.valid_dims[3])
        if tx0 < nx && ty0 < ny && tz0 < nz
            i = Int(ea.valid_lo[1]) + tx0
            j = Int(ea.valid_lo[2]) + ty0
            k = Int(ea.valid_lo[3]) + tz0
            if @inbounds Bit.is_owner(ns[i, j, k, 1])
                @inbounds for c in 1:ncomp
                    loc += Float64(aa[i, j, k, c]) * Float64(ba[i, j, k, c])
                end
            end
        end
        lin += stride
    end
    @inbounds lmem[tid] = loc
    @synchronize()
    s = 128
    @inbounds while s >= 1
        if tid <= s
            lmem[tid] += lmem[tid + s]
        end
        @synchronize()
        s >>= 1
    end
    if tid == 1
        @inbounds buf[gid] = lmem[1]
    end
end

function _gpu_nodal_owner_dot(
        a::AMReX.JlMultiFab, b::AMReX.JlMultiFab, ns_mf::AMReX.JliMultiFab, ncomp::Int, backend,
    )::Float64
    d_a = _get_desc(a)
    d_b = _get_desc(b)
    d_ns = _get_desc(ns_mf)
    cx = Int(d_a.max_valid_dims[1])
    cy = Int(d_a.max_valid_dims[2])
    cz = Int(d_a.max_valid_dims[3])
    total = cx * cy * cz * d_a.n_fabs
    val = if total > 0
        sc = _get_red_scratch(backend)
        ng = min(_RED_MAX_GROUPS, cld(total, 256))
        _nodal_owner_dot_pass1_kernel!(backend, 256)(
            sc.d_buf, d_a.entries, d_b.entries, d_ns.entries, ncomp,
            cx, cy, cz, d_a.n_fabs, ng; ndrange = ng * 256,
        )
        _red_sum_pass2_kernel!(backend, 256)(sc.d_buf, ng, 1; ndrange = 256)
        AMReX.sync_julia_stream!()
        copyto!(sc.h_buf, 1, sc.d_buf, 1, 1)
        sc.h_buf[1]
    else
        0.0
    end
    return AMReX.parallel_nprocs() > 1 ? Float64(AMReX.parallel_reduce_sum_real(val)) : val
end

function LP._gpu_relax_covered_B_to_fine!(
        center_B, grid::LP.PICGrid, clev::Int, state::LP._CoveredBRelaxState,
        relax_weight::Float64, vac_relax_weight::Float64, node_chi_p,
    )::Nothing
    relax_weight <= 0.0 && return nothing
    flev = clev + 1
    flev >= LP.n_levels(grid) && return nothing

    B = center_B[clev + 1]
    Bf = center_B[flev + 1]
    cgeom = LP.geometry(grid, clev)
    fgeom = LP.geometry(grid, flev)
    rx_r, ry_r, rz_r = Int32.(AMReX.ref_ratio_tuple(grid.amr, clev))
    is_fake_2d = grid.is_fake_2d
    use_z = !is_fake_2d
    n_relax = is_fake_2d ? 2 : 3
    k_off = use_z ? 1 : 0

    idx = clev + 1
    target = state.target[idx]
    r = state.residual[idx]
    q = state.curl_p[idx]
    s = state.curlT_r[idx]
    p = state.dir_p[idx]
    inner_mask = state.inner_mask[idx]
    cs_mf = grid.cell_status[idx]
    ns_mf = grid.node_status[idx]

    use_chi_p = (vac_relax_weight >= 0.0) && (vac_relax_weight < relax_weight) &&
        (node_chi_p !== nothing) && (idx <= length(node_chi_p))

    inv_dx = LP.inv_cell_size(grid, clev)
    c_fac = use_z ? 0.25 : 0.5
    c_idx = c_fac * inv_dx[1]
    c_idy = c_fac * inv_dx[2]
    c_idz = use_z ? (c_fac * inv_dx[3]) : 0.0

    _with_ext_stream(; sync_on_exit = false) do
        backend = _grid_backend(grid)
        AMReX.copy!(target, B, 0, 0, 3, 0)
        AMReX.average_down!(Bf, target, fgeom, cgeom, Int32(0), Int32(3), rx_r, ry_r, rz_r)
        if is_fake_2d && !use_chi_p
            AMReX.lincomb!(B, 1.0 - relax_weight, B, 2, relax_weight, target, 2, 2, 1, 0)
        end

        d_mask = _get_desc(inner_mask)
        d_cs = _get_desc(cs_mf)
        mx = Int(d_mask.max_valid_dims[1])
        my = Int(d_mask.max_valid_dims[2])
        mz = Int(d_mask.max_valid_dims[3])
        _launch_3d!(
            _build_inner_node_mask_kernel!, backend, mx, my, mz, d_mask.n_fabs,
            d_mask, d_cs, k_off, mx, my, mz, d_mask.n_fabs,
        )

        AMReX.set_val!(r, 0.0)
        d_B = _get_desc(B)
        d_r = _get_desc(r)
        d_t = _get_desc(target)
        d_chi = use_chi_p ? _get_desc(node_chi_p[idx]).entries : d_t.entries
        bx = Int(d_B.max_valid_dims[1])
        by = Int(d_B.max_valid_dims[2])
        bz = Int(d_B.max_valid_dims[3])
        _launch_3d!(
            _relax_B_init_rhs_kernel!, backend, bx, by, bz, d_B.n_fabs,
            d_B, d_r, d_t, d_cs, d_chi, use_chi_p, is_fake_2d, k_off,
            n_relax, relax_weight, vac_relax_weight, bx, by, bz, d_B.n_fabs,
        )

        d_s = _get_desc(s)
        sx = Int(d_s.max_valid_dims[1])
        sy = Int(d_s.max_valid_dims[2])
        sz = Int(d_s.max_valid_dims[3])
        function _apply_curlT!()
            AMReX.fill_boundary!(r, cgeom)
            _launch_3d!(
                _relax_B_curlT_kernel!, backend, sx, sy, sz, d_s.n_fabs,
                d_s, d_r, d_mask, use_z, k_off, c_idx, c_idy, c_idz,
                sx, sy, sz, d_s.n_fabs,
            )
            return nothing
        end

        d_q = _get_desc(q)
        d_p = _get_desc(p)
        qx = Int(d_q.max_valid_dims[1])
        qy = Int(d_q.max_valid_dims[2])
        qz = Int(d_q.max_valid_dims[3])
        function _apply_curl!()
            if use_z
                LP.curl_node_to_center!(p, q, inv_dx; is_fake_2d = false)
            else
                _launch_3d!(
                    _relax_B_curl2d_kernel!, backend, qx, qy, qz, d_q.n_fabs,
                    d_q, d_p, c_idx, c_idy, qx, qy, qz, d_q.n_fabs,
                )
            end
            return nothing
        end

        _apply_curlT!()
        AMReX.set_val!(p, 0.0)
        AMReX.copy!(p, s, 0, 0, 3, 0)
        AMReX.fill_boundary!(p, cgeom)
        gamma = _gpu_nodal_owner_dot(s, s, ns_mf, 3, backend)
        gamma0 = gamma
        rel_tol2 = 1.0e-16

        for _ in 1:30
            (gamma > rel_tol2 * gamma0) || break
            _apply_curl!()
            qq = Float64(AMReX.dot_mf(q, q; comp1 = 0, comp2 = 0, ncomp = n_relax, nghost = 0))
            qq <= 0.0 && break
            alpha = gamma / qq
            AMReX.saxpy!(B, alpha, q, 0, 0, n_relax, 0)
            AMReX.saxpy!(r, -alpha, q, 0, 0, n_relax, 0)
            _apply_curlT!()
            gamma_new = _gpu_nodal_owner_dot(s, s, ns_mf, 3, backend)
            beta = gamma_new / gamma
            AMReX.lincomb!(p, 1.0, s, 0, beta, p, 0, 0, 3, 0)
            AMReX.fill_boundary!(p, cgeom)
            gamma = gamma_new
        end
    end
    return nothing
end

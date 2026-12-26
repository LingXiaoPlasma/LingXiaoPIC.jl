# GPU KernelAbstractions ports for grid.jl, grid_utility.jl, bc.jl,
# intrinsic_b.jl, and external_coil.jl.

# ---------------------------------------------------------------------------
# Generic Launch Helper for Batched 3D Stencil Kernels
# ---------------------------------------------------------------------------

@inline _unwrap_desc(x) = x
@inline _unwrap_desc(x::AMReX.BatchedMFDescriptor) = x.entries

@inline function _launch_3d!(
        kernel_fn, backend, mx::Int, my::Int, mz::Int, nf::Int, args...;
        max_threads::Int = 128,
    )
    (mx <= 0 || my <= 0 || mz <= 0 || nf <= 0) && return nothing
    wg = _choose_wg(mx, my, mz; max_threads = max_threads)
    total_lin = mx * my * mz * nf
    bs = wg[1] * wg[2] * wg[3]
    kernel_fn(backend, bs)(map(_unwrap_desc, args)...; ndrange = total_lin)
    return nothing
end

@inline function _decode_4d(idx::Int, nx::Int, ny::Int, nz::Int)
    idx0 = idx - 1
    tx0 = idx0 % nx
    rem1 = idx0 ÷ nx
    ty0 = rem1 % ny
    rem2 = rem1 ÷ ny
    tz0 = rem2 % nz
    fab_idx = rem2 ÷ nz + 1
    return (tx0, ty0, tz0, fab_idx)
end

# ---------------------------------------------------------------------------
# 1. Grid: mark_node_region_bits!
# ---------------------------------------------------------------------------

@kernel function _mark_node_region_bits_kernel!(
        d_ns, @Const(plo::NTuple{3, Float64}), @Const(dx::NTuple{3, Float64}),
        @Const(z_mid::Float64), @Const(is_f2d::Bool),
        in_active_fn, in_buffer_fn,
        @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    )
    lin = @index(Global, Linear)
    total = mx * my * mz * nf
    if lin <= total
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        e = @inbounds d_ns[fab_idx]
        vx = Int(e.valid_dims[1]); vy = Int(e.valid_dims[2]); vz = Int(e.valid_dims[3])
        if tx0 < vx && ty0 < vy && tz0 < vz
            i = Int(e.valid_lo[1]) + tx0
            j = Int(e.valid_lo[2]) + ty0
            k = Int(e.valid_lo[3]) + tz0
            x = plo[1] + i * dx[1]
            y = plo[2] + j * dx[2]
            z = is_f2d ? z_mid : (plo[3] + k * dx[3])
            @inbounds st = e.arr[i, j, k, 1]
            st = Bit.remove_kinetic_active(st)
            st = Bit.remove_kinetic_buffer(st)
            st = Bit.remove_pic_active(st)
            st = Bit.remove_pic_buffer(st)
            if in_active_fn(x, y, z)
                st = Bit.set_kinetic_active(st)
                st = Bit.set_pic_active(st)
            elseif in_buffer_fn(x, y, z)
                st = Bit.set_kinetic_buffer(st)
                st = Bit.set_pic_buffer(st)
            end
            @inbounds e.arr[i, j, k, 1] = st
        end
    end
end

function LP._gpu_mark_node_region_bits!(
        g::LP.PICGrid, in_active_fn::FA, in_buffer_fn::FB,
    )::Nothing where {FA, FB}
    _MARK_REGION_EPOCH[] += 1
    nlev = LP.n_levels(g)
    is_f2d = g.is_fake_2d
    is_bits_fns = isbitstype(FA) && isbitstype(FB)
    _with_ext_stream(; sync_on_exit = true) do
        backend = _grid_backend(g)
        for lev in 0:(nlev - 1)
            ns = g.node_status[lev + 1]
            geom = LP.geometry(g, lev)
            plo = LP.prob_lo(g, lev)
            phi = LP.prob_hi(g, lev)
            dx = LP.cell_size(g, lev)
            z_mid = 0.5 * (plo[3] + phi[3])
            if is_bits_fns
                d_ns = _get_desc(ns)
                mx = Int(d_ns.max_valid_dims[1])
                my = Int(d_ns.max_valid_dims[2])
                mz = Int(d_ns.max_valid_dims[3])
                _launch_3d!(
                    _mark_node_region_bits_kernel!, backend, mx, my, mz, d_ns.n_fabs,
                    d_ns, plo, dx, z_mid, is_f2d, in_active_fn, in_buffer_fn, mx, my, mz, d_ns.n_fabs,
                )
            else
                pinned = AMReX.pinned_imultifab(ns)
                AMReX.copy_mf_to_host!(pinned, ns; nghost = -1, sync = true)
                AMReX.each_fab(pinned) do _, vbx, arr
                    rx, ry, rz = AMReX.bounds(vbx)
                    @inbounds for k in rz, j in ry, i in rx
                        x = plo[1] + i * dx[1]
                        y = plo[2] + j * dx[2]
                        z = is_f2d ? z_mid : (plo[3] + k * dx[3])
                        st = arr[i, j, k, 1]
                        st = Bit.remove_kinetic_active(st)
                        st = Bit.remove_kinetic_buffer(st)
                        st = Bit.remove_pic_active(st)
                        st = Bit.remove_pic_buffer(st)
                        if in_active_fn(x, y, z)
                            st = Bit.set_kinetic_active(st)
                            st = Bit.set_pic_active(st)
                        elseif in_buffer_fn(x, y, z)
                            st = Bit.set_kinetic_buffer(st)
                            st = Bit.set_pic_buffer(st)
                        end
                        arr[i, j, k, 1] = st
                    end
                end
                AMReX.copy_mf_to_device!(ns, pinned; nghost = -1, sync = true)
            end
            AMReX.fill_boundary!(ns, geom)
        end
    end
    return nothing
end

# ---------------------------------------------------------------------------
# 2. Grid Utility Staggered Finite-Difference Operators (all 12)
# ---------------------------------------------------------------------------

@kernel function _curl_center_to_node_kernel!(
        d_c, d_n, @Const(idx::FT), @Const(idy::FT), @Const(idz::FT),
        @Const(is_fake_2d::Bool), @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    ) where {FT <: AbstractFloat}
    lin = @index(Global, Linear)
    if lin <= mx * my * mz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        ec = @inbounds d_c[fab_idx]
        en = @inbounds d_n[fab_idx]
        if tx0 < Int(en.valid_dims[1]) && ty0 < Int(en.valid_dims[2]) && tz0 < Int(en.valid_dims[3])
            i = Int(en.valid_lo[1]) + tx0
            j = Int(en.valid_lo[2]) + ty0
            k = Int(en.valid_lo[3]) + tz0
            c_arr = ec.arr
            n_arr = en.arr
            @inbounds if is_fake_2d
                cx = FT(0.5) * idx
                cy = FT(0.5) * idy
                dBx_dy = cy * (
                    c_arr[i, j, 0, 1] + c_arr[i - 1, j, 0, 1] -
                        c_arr[i, j - 1, 0, 1] - c_arr[i - 1, j - 1, 0, 1]
                )
                dBy_dx = cx * (
                    c_arr[i, j, 0, 2] + c_arr[i, j - 1, 0, 2] -
                        c_arr[i - 1, j, 0, 2] - c_arr[i - 1, j - 1, 0, 2]
                )
                dBz_dx = cx * (
                    c_arr[i, j, 0, 3] + c_arr[i, j - 1, 0, 3] -
                        c_arr[i - 1, j, 0, 3] - c_arr[i - 1, j - 1, 0, 3]
                )
                dBz_dy = cy * (
                    c_arr[i, j, 0, 3] + c_arr[i - 1, j, 0, 3] -
                        c_arr[i, j - 1, 0, 3] - c_arr[i - 1, j - 1, 0, 3]
                )
                n_arr[i, j, k, 1] = dBz_dy
                n_arr[i, j, k, 2] = -dBz_dx
                n_arr[i, j, k, 3] = dBy_dx - dBx_dy
            else
                cx = FT(0.25) * idx
                cy = FT(0.25) * idy
                cz = FT(0.25) * idz
                dBx_dy = cy * (
                    (c_arr[i, j, k, 1] + c_arr[i - 1, j, k, 1] + c_arr[i, j, k - 1, 1] + c_arr[i - 1, j, k - 1, 1]) -
                        (c_arr[i, j - 1, k, 1] + c_arr[i - 1, j - 1, k, 1] + c_arr[i, j - 1, k - 1, 1] + c_arr[i - 1, j - 1, k - 1, 1])
                )
                dBx_dz = cz * (
                    (c_arr[i, j, k, 1] + c_arr[i - 1, j, k, 1] + c_arr[i, j - 1, k, 1] + c_arr[i - 1, j - 1, k, 1]) -
                        (c_arr[i, j, k - 1, 1] + c_arr[i - 1, j, k - 1, 1] + c_arr[i, j - 1, k - 1, 1] + c_arr[i - 1, j - 1, k - 1, 1])
                )
                dBy_dx = cx * (
                    (c_arr[i, j, k, 2] + c_arr[i, j - 1, k, 2] + c_arr[i, j, k - 1, 2] + c_arr[i, j - 1, k - 1, 2]) -
                        (c_arr[i - 1, j, k, 2] + c_arr[i - 1, j - 1, k, 2] + c_arr[i - 1, j, k - 1, 2] + c_arr[i - 1, j - 1, k - 1, 2])
                )
                dBy_dz = cz * (
                    (c_arr[i, j, k, 2] + c_arr[i - 1, j, k, 2] + c_arr[i, j - 1, k, 2] + c_arr[i - 1, j - 1, k, 2]) -
                        (c_arr[i, j, k - 1, 2] + c_arr[i - 1, j, k - 1, 2] + c_arr[i, j - 1, k - 1, 2] + c_arr[i - 1, j - 1, k - 1, 2])
                )
                dBz_dx = cx * (
                    (c_arr[i, j, k, 3] + c_arr[i, j - 1, k, 3] + c_arr[i, j, k - 1, 3] + c_arr[i, j - 1, k - 1, 3]) -
                        (c_arr[i - 1, j, k, 3] + c_arr[i - 1, j - 1, k, 3] + c_arr[i - 1, j, k - 1, 3] + c_arr[i - 1, j - 1, k - 1, 3])
                )
                dBz_dy = cy * (
                    (c_arr[i, j, k, 3] + c_arr[i - 1, j, k, 3] + c_arr[i, j, k - 1, 3] + c_arr[i - 1, j, k - 1, 3]) -
                        (c_arr[i, j - 1, k, 3] + c_arr[i - 1, j - 1, k, 3] + c_arr[i, j - 1, k - 1, 3] + c_arr[i - 1, j - 1, k - 1, 3])
                )
                n_arr[i, j, k, 1] = dBz_dy - dBy_dz
                n_arr[i, j, k, 2] = dBx_dz - dBz_dx
                n_arr[i, j, k, 3] = dBy_dx - dBx_dy
            end
        end
    end
end

function LP._gpu_curl_center_to_node!(
        center_mf::AMReX.JlMultiFab, node_mf::AMReX.JlMultiFab,
        inv_dx::NTuple{3, Float64}, is_fake_2d::Bool,
    )::Nothing
    _with_ext_stream(; sync_on_exit = true) do
        AMReX.set_val!(node_mf, 0.0)
        d_c = _get_desc(center_mf)
        d_n = _get_desc(node_mf)
        backend = KA.get_backend(d_n.entries)
        mx = Int(d_n.max_valid_dims[1]); my = Int(d_n.max_valid_dims[2]); mz = Int(d_n.max_valid_dims[3])
        _launch_3d!(
            _curl_center_to_node_kernel!, backend, mx, my, mz, d_n.n_fabs,
            d_c, d_n, _FT(inv_dx[1]), _FT(inv_dx[2]), _FT(inv_dx[3]), is_fake_2d, mx, my, mz, d_n.n_fabs,
        )
    end
    return nothing
end

@kernel function _curl_node_to_center_kernel!(
        d_n, d_c, @Const(idx::FT), @Const(idy::FT), @Const(idz::FT),
        @Const(n_grow::Int), @Const(is_fake_2d::Bool),
        @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    ) where {FT <: AbstractFloat}
    lin = @index(Global, Linear)
    if lin <= mx * my * mz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        en = @inbounds d_n[fab_idx]
        ec = @inbounds d_c[fab_idx]
        vx = Int(ec.valid_dims[1]) + 2 * n_grow
        vy = Int(ec.valid_dims[2]) + 2 * n_grow
        vz = is_fake_2d ? Int(ec.valid_dims[3]) : (Int(ec.valid_dims[3]) + 2 * n_grow)
        if tx0 < vx && ty0 < vy && tz0 < vz
            i = Int(ec.valid_lo[1]) - n_grow + tx0
            j = Int(ec.valid_lo[2]) - n_grow + ty0
            k = Int(ec.valid_lo[3]) - (is_fake_2d ? 0 : n_grow) + tz0
            n_arr = en.arr
            c_arr = ec.arr
            @inbounds if is_fake_2d
                cx = FT(0.5) * idx
                cy = FT(0.5) * idy
                dEx_dy = cy * (
                    n_arr[i, j + 1, 0, 1] + n_arr[i + 1, j + 1, 0, 1] -
                        n_arr[i, j, 0, 1] - n_arr[i + 1, j, 0, 1]
                )
                dEy_dx = cx * (
                    n_arr[i + 1, j, 0, 2] + n_arr[i + 1, j + 1, 0, 2] -
                        n_arr[i, j, 0, 2] - n_arr[i, j + 1, 0, 2]
                )
                dEz_dx = cx * (
                    n_arr[i + 1, j, 0, 3] + n_arr[i + 1, j + 1, 0, 3] -
                        n_arr[i, j, 0, 3] - n_arr[i, j + 1, 0, 3]
                )
                dEz_dy = cy * (
                    n_arr[i, j + 1, 0, 3] + n_arr[i + 1, j + 1, 0, 3] -
                        n_arr[i, j, 0, 3] - n_arr[i + 1, j, 0, 3]
                )
                c_arr[i, j, k, 1] = dEz_dy
                c_arr[i, j, k, 2] = -dEz_dx
                c_arr[i, j, k, 3] = dEy_dx - dEx_dy
            else
                cx = FT(0.25) * idx
                cy = FT(0.25) * idy
                cz = FT(0.25) * idz
                dEx_dy = cy * (
                    (n_arr[i, j + 1, k, 1] + n_arr[i + 1, j + 1, k, 1] + n_arr[i, j + 1, k + 1, 1] + n_arr[i + 1, j + 1, k + 1, 1]) -
                        (n_arr[i, j, k, 1] + n_arr[i + 1, j, k, 1] + n_arr[i, j, k + 1, 1] + n_arr[i + 1, j, k + 1, 1])
                )
                dEx_dz = cz * (
                    (n_arr[i, j, k + 1, 1] + n_arr[i + 1, j, k + 1, 1] + n_arr[i, j + 1, k + 1, 1] + n_arr[i + 1, j + 1, k + 1, 1]) -
                        (n_arr[i, j, k, 1] + n_arr[i + 1, j, k, 1] + n_arr[i, j + 1, k, 1] + n_arr[i + 1, j + 1, k, 1])
                )
                dEy_dx = cx * (
                    (n_arr[i + 1, j, k, 2] + n_arr[i + 1, j + 1, k, 2] + n_arr[i + 1, j, k + 1, 2] + n_arr[i + 1, j + 1, k + 1, 2]) -
                        (n_arr[i, j, k, 2] + n_arr[i, j + 1, k, 2] + n_arr[i, j, k + 1, 2] + n_arr[i, j + 1, k + 1, 2])
                )
                dEy_dz = cz * (
                    (n_arr[i, j, k + 1, 2] + n_arr[i + 1, j, k + 1, 2] + n_arr[i, j + 1, k + 1, 2] + n_arr[i + 1, j + 1, k + 1, 2]) -
                        (n_arr[i, j, k, 2] + n_arr[i + 1, j, k, 2] + n_arr[i, j + 1, k, 2] + n_arr[i + 1, j + 1, k, 2])
                )
                dEz_dx = cx * (
                    (n_arr[i + 1, j, k, 3] + n_arr[i + 1, j + 1, k, 3] + n_arr[i + 1, j, k + 1, 3] + n_arr[i + 1, j + 1, k + 1, 3]) -
                        (n_arr[i, j, k, 3] + n_arr[i, j + 1, k, 3] + n_arr[i, j, k + 1, 3] + n_arr[i, j + 1, k + 1, 3])
                )
                dEz_dy = cy * (
                    (n_arr[i, j + 1, k, 3] + n_arr[i + 1, j + 1, k, 3] + n_arr[i, j + 1, k + 1, 3] + n_arr[i + 1, j + 1, k + 1, 3]) -
                        (n_arr[i, j, k, 3] + n_arr[i + 1, j, k, 3] + n_arr[i, j, k + 1, 3] + n_arr[i + 1, j, k + 1, 3])
                )
                c_arr[i, j, k, 1] = dEz_dy - dEy_dz
                c_arr[i, j, k, 2] = dEx_dz - dEz_dx
                c_arr[i, j, k, 3] = dEy_dx - dEx_dy
            end
        end
    end
end

function LP._gpu_curl_node_to_center!(
        node_mf::AMReX.JlMultiFab, center_mf::AMReX.JlMultiFab,
        inv_dx::NTuple{3, Float64}, is_fake_2d::Bool,
    )::Nothing
    ng_n = Int(AMReX.n_grow(node_mf))
    ng_c = Int(AMReX.n_grow(center_mf))
    n_grow = (ng_n >= 1 && ng_c >= 1) ? 1 : 0
    _with_ext_stream(; sync_on_exit = true) do
        AMReX.set_val!(center_mf, 0.0)
        d_n = _get_desc(node_mf)
        d_c = _get_desc(center_mf)
        backend = KA.get_backend(d_c.entries)
        mx = Int(d_c.max_valid_dims[1]) + 2 * n_grow
        my = Int(d_c.max_valid_dims[2]) + 2 * n_grow
        mz = is_fake_2d ? Int(d_c.max_valid_dims[3]) : (Int(d_c.max_valid_dims[3]) + 2 * n_grow)
        _launch_3d!(
            _curl_node_to_center_kernel!, backend, mx, my, mz, d_c.n_fabs,
            d_n, d_c, _FT(inv_dx[1]), _FT(inv_dx[2]), _FT(inv_dx[3]), n_grow, is_fake_2d, mx, my, mz, d_c.n_fabs,
        )
    end
    return nothing
end

@kernel function _grad_center_to_node_kernel!(
        d_c, d_n, @Const(idx::FT), @Const(idy::FT), @Const(idz::FT),
        @Const(is_fake_2d::Bool), @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    ) where {FT <: AbstractFloat}
    lin = @index(Global, Linear)
    if lin <= mx * my * mz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        ec = @inbounds d_c[fab_idx]
        en = @inbounds d_n[fab_idx]
        if tx0 < Int(en.valid_dims[1]) && ty0 < Int(en.valid_dims[2]) && tz0 < Int(en.valid_dims[3])
            i = Int(en.valid_lo[1]) + tx0
            j = Int(en.valid_lo[2]) + ty0
            k = Int(en.valid_lo[3]) + tz0
            c_arr = ec.arr
            n_arr = en.arr
            @inbounds if is_fake_2d
                cx = FT(0.5) * idx
                cy = FT(0.5) * idy
                n_arr[i, j, k, 1] = cx * (
                    c_arr[i, j, 0, 1] + c_arr[i, j - 1, 0, 1] -
                        c_arr[i - 1, j, 0, 1] - c_arr[i - 1, j - 1, 0, 1]
                )
                n_arr[i, j, k, 2] = cy * (
                    c_arr[i, j, 0, 1] + c_arr[i - 1, j, 0, 1] -
                        c_arr[i, j - 1, 0, 1] - c_arr[i - 1, j - 1, 0, 1]
                )
                n_arr[i, j, k, 3] = zero(FT)
            else
                cx = FT(0.25) * idx
                cy = FT(0.25) * idy
                cz = FT(0.25) * idz
                n_arr[i, j, k, 1] = cx * (
                    (c_arr[i, j, k, 1] + c_arr[i, j - 1, k, 1] + c_arr[i, j, k - 1, 1] + c_arr[i, j - 1, k - 1, 1]) -
                        (c_arr[i - 1, j, k, 1] + c_arr[i - 1, j - 1, k, 1] + c_arr[i - 1, j, k - 1, 1] + c_arr[i - 1, j - 1, k - 1, 1])
                )
                n_arr[i, j, k, 2] = cy * (
                    (c_arr[i, j, k, 1] + c_arr[i - 1, j, k, 1] + c_arr[i, j, k - 1, 1] + c_arr[i - 1, j, k - 1, 1]) -
                        (c_arr[i, j - 1, k, 1] + c_arr[i - 1, j - 1, k, 1] + c_arr[i, j - 1, k - 1, 1] + c_arr[i - 1, j - 1, k - 1, 1])
                )
                n_arr[i, j, k, 3] = cz * (
                    (c_arr[i, j, k, 1] + c_arr[i - 1, j, k, 1] + c_arr[i, j - 1, k, 1] + c_arr[i - 1, j - 1, k, 1]) -
                        (c_arr[i, j, k - 1, 1] + c_arr[i - 1, j, k - 1, 1] + c_arr[i, j - 1, k - 1, 1] + c_arr[i - 1, j - 1, k - 1, 1])
                )
            end
        end
    end
end

function LP._gpu_grad_center_to_node!(
        center_mf::AMReX.JlMultiFab, node_mf::AMReX.JlMultiFab,
        inv_dx::NTuple{3, Float64}, is_fake_2d::Bool,
    )::Nothing
    _with_ext_stream(; sync_on_exit = true) do
        AMReX.set_val!(node_mf, 0.0)
        d_c = _get_desc(center_mf)
        d_n = _get_desc(node_mf)
        backend = KA.get_backend(d_n.entries)
        mx = Int(d_n.max_valid_dims[1]); my = Int(d_n.max_valid_dims[2]); mz = Int(d_n.max_valid_dims[3])
        _launch_3d!(
            _grad_center_to_node_kernel!, backend, mx, my, mz, d_n.n_fabs,
            d_c, d_n, _FT(inv_dx[1]), _FT(inv_dx[2]), _FT(inv_dx[3]), is_fake_2d, mx, my, mz, d_n.n_fabs,
        )
    end
    return nothing
end

@kernel function _grad_node_to_center_kernel!(
        d_n, d_c, @Const(idx::FT), @Const(idy::FT), @Const(idz::FT),
        @Const(is_fake_2d::Bool), @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    ) where {FT <: AbstractFloat}
    lin = @index(Global, Linear)
    if lin <= mx * my * mz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        en = @inbounds d_n[fab_idx]
        ec = @inbounds d_c[fab_idx]
        if tx0 < Int(ec.valid_dims[1]) && ty0 < Int(ec.valid_dims[2]) && tz0 < Int(ec.valid_dims[3])
            i = Int(ec.valid_lo[1]) + tx0
            j = Int(ec.valid_lo[2]) + ty0
            k = Int(ec.valid_lo[3]) + tz0
            n_arr = en.arr
            c_arr = ec.arr
            @inbounds if is_fake_2d
                cx = FT(0.5) * idx
                cy = FT(0.5) * idy
                c_arr[i, j, k, 1] = cx * (
                    n_arr[i + 1, j, 0, 1] + n_arr[i + 1, j + 1, 0, 1] -
                        n_arr[i, j, 0, 1] - n_arr[i, j + 1, 0, 1]
                )
                c_arr[i, j, k, 2] = cy * (
                    n_arr[i, j + 1, 0, 1] + n_arr[i + 1, j + 1, 0, 1] -
                        n_arr[i, j, 0, 1] - n_arr[i + 1, j, 0, 1]
                )
                c_arr[i, j, k, 3] = zero(FT)
            else
                cx = FT(0.25) * idx
                cy = FT(0.25) * idy
                cz = FT(0.25) * idz
                c_arr[i, j, k, 1] = cx * (
                    (n_arr[i + 1, j, k, 1] + n_arr[i + 1, j + 1, k, 1] + n_arr[i + 1, j, k + 1, 1] + n_arr[i + 1, j + 1, k + 1, 1]) -
                        (n_arr[i, j, k, 1] + n_arr[i, j + 1, k, 1] + n_arr[i, j, k + 1, 1] + n_arr[i, j + 1, k + 1, 1])
                )
                c_arr[i, j, k, 2] = cy * (
                    (n_arr[i, j + 1, k, 1] + n_arr[i + 1, j + 1, k, 1] + n_arr[i, j + 1, k + 1, 1] + n_arr[i + 1, j + 1, k + 1, 1]) -
                        (n_arr[i, j, k, 1] + n_arr[i + 1, j, k, 1] + n_arr[i, j, k + 1, 1] + n_arr[i + 1, j, k + 1, 1])
                )
                c_arr[i, j, k, 3] = cz * (
                    (n_arr[i, j, k + 1, 1] + n_arr[i + 1, j, k + 1, 1] + n_arr[i, j + 1, k + 1, 1] + n_arr[i + 1, j + 1, k + 1, 1]) -
                        (n_arr[i, j, k, 1] + n_arr[i + 1, j, k, 1] + n_arr[i, j + 1, k, 1] + n_arr[i + 1, j + 1, k, 1])
                )
            end
        end
    end
end

function LP._gpu_grad_node_to_center!(
        node_mf::AMReX.JlMultiFab, center_mf::AMReX.JlMultiFab,
        inv_dx::NTuple{3, Float64}, is_fake_2d::Bool,
    )::Nothing
    _with_ext_stream(; sync_on_exit = true) do
        AMReX.set_val!(center_mf, 0.0)
        d_n = _get_desc(node_mf)
        d_c = _get_desc(center_mf)
        backend = KA.get_backend(d_c.entries)
        mx = Int(d_c.max_valid_dims[1]); my = Int(d_c.max_valid_dims[2]); mz = Int(d_c.max_valid_dims[3])
        _launch_3d!(
            _grad_node_to_center_kernel!, backend, mx, my, mz, d_c.n_fabs,
            d_n, d_c, _FT(inv_dx[1]), _FT(inv_dx[2]), _FT(inv_dx[3]), is_fake_2d, mx, my, mz, d_c.n_fabs,
        )
    end
    return nothing
end

@kernel function _div_node_to_center_kernel!(
        d_n, d_c, @Const(idx::FT), @Const(idy::FT), @Const(idz::FT),
        @Const(is_fake_2d::Bool), @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    ) where {FT <: AbstractFloat}
    lin = @index(Global, Linear)
    if lin <= mx * my * mz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        en = @inbounds d_n[fab_idx]
        ec = @inbounds d_c[fab_idx]
        if tx0 < Int(ec.valid_dims[1]) && ty0 < Int(ec.valid_dims[2]) && tz0 < Int(ec.valid_dims[3])
            i = Int(ec.valid_lo[1]) + tx0
            j = Int(ec.valid_lo[2]) + ty0
            k = Int(ec.valid_lo[3]) + tz0
            n_arr = en.arr
            c_arr = ec.arr
            @inbounds if is_fake_2d
                cx = FT(0.5) * idx
                cy = FT(0.5) * idy
                dFx_dx = cx * (
                    n_arr[i + 1, j, 0, 1] + n_arr[i + 1, j + 1, 0, 1] -
                        n_arr[i, j, 0, 1] - n_arr[i, j + 1, 0, 1]
                )
                dFy_dy = cy * (
                    n_arr[i, j + 1, 0, 2] + n_arr[i + 1, j + 1, 0, 2] -
                        n_arr[i, j, 0, 2] - n_arr[i + 1, j, 0, 2]
                )
                c_arr[i, j, k, 1] = dFx_dx + dFy_dy
            else
                cx = FT(0.25) * idx
                cy = FT(0.25) * idy
                cz = FT(0.25) * idz
                dFx_dx = cx * (
                    (n_arr[i + 1, j, k, 1] + n_arr[i + 1, j + 1, k, 1] + n_arr[i + 1, j, k + 1, 1] + n_arr[i + 1, j + 1, k + 1, 1]) -
                        (n_arr[i, j, k, 1] + n_arr[i, j + 1, k, 1] + n_arr[i, j, k + 1, 1] + n_arr[i, j + 1, k + 1, 1])
                )
                dFy_dy = cy * (
                    (n_arr[i, j + 1, k, 2] + n_arr[i + 1, j + 1, k, 2] + n_arr[i, j + 1, k + 1, 2] + n_arr[i + 1, j + 1, k + 1, 2]) -
                        (n_arr[i, j, k, 2] + n_arr[i + 1, j, k, 2] + n_arr[i, j, k + 1, 2] + n_arr[i + 1, j, k + 1, 2])
                )
                dFz_dz = cz * (
                    (n_arr[i, j, k + 1, 3] + n_arr[i + 1, j, k + 1, 3] + n_arr[i, j + 1, k + 1, 3] + n_arr[i + 1, j + 1, k + 1, 3]) -
                        (n_arr[i, j, k, 3] + n_arr[i + 1, j, k, 3] + n_arr[i, j + 1, k, 3] + n_arr[i + 1, j + 1, k, 3])
                )
                c_arr[i, j, k, 1] = dFx_dx + dFy_dy + dFz_dz
            end
        end
    end
end

function LP._gpu_div_node_to_center!(
        node_mf::AMReX.JlMultiFab, center_mf::AMReX.JlMultiFab,
        inv_dx::NTuple{3, Float64}, is_fake_2d::Bool,
    )::Nothing
    _with_ext_stream(; sync_on_exit = true) do
        AMReX.set_val!(center_mf, 0.0)
        d_n = _get_desc(node_mf)
        d_c = _get_desc(center_mf)
        backend = KA.get_backend(d_c.entries)
        mx = Int(d_c.max_valid_dims[1]); my = Int(d_c.max_valid_dims[2]); mz = Int(d_c.max_valid_dims[3])
        _launch_3d!(
            _div_node_to_center_kernel!, backend, mx, my, mz, d_c.n_fabs,
            d_n, d_c, _FT(inv_dx[1]), _FT(inv_dx[2]), _FT(inv_dx[3]), is_fake_2d, mx, my, mz, d_c.n_fabs,
        )
    end
    return nothing
end

@kernel function _div_center_to_node_kernel!(
        d_c, d_n, @Const(idx::FT), @Const(idy::FT), @Const(idz::FT),
        @Const(is_fake_2d::Bool), @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    ) where {FT <: AbstractFloat}
    lin = @index(Global, Linear)
    if lin <= mx * my * mz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        ec = @inbounds d_c[fab_idx]
        en = @inbounds d_n[fab_idx]
        if tx0 < Int(en.valid_dims[1]) && ty0 < Int(en.valid_dims[2]) && tz0 < Int(en.valid_dims[3])
            i = Int(en.valid_lo[1]) + tx0
            j = Int(en.valid_lo[2]) + ty0
            k = Int(en.valid_lo[3]) + tz0
            c_arr = ec.arr
            n_arr = en.arr
            @inbounds if is_fake_2d
                cx = FT(0.5) * idx
                cy = FT(0.5) * idy
                dFx_dx = cx * (
                    c_arr[i, j, 0, 1] + c_arr[i, j - 1, 0, 1] -
                        c_arr[i - 1, j, 0, 1] - c_arr[i - 1, j - 1, 0, 1]
                )
                dFy_dy = cy * (
                    c_arr[i, j, 0, 2] + c_arr[i - 1, j, 0, 2] -
                        c_arr[i, j - 1, 0, 2] - c_arr[i - 1, j - 1, 0, 2]
                )
                n_arr[i, j, k, 1] = dFx_dx + dFy_dy
            else
                cx = FT(0.25) * idx
                cy = FT(0.25) * idy
                cz = FT(0.25) * idz
                dFx_dx = cx * (
                    (c_arr[i, j, k, 1] + c_arr[i, j - 1, k, 1] + c_arr[i, j, k - 1, 1] + c_arr[i, j - 1, k - 1, 1]) -
                        (c_arr[i - 1, j, k, 1] + c_arr[i - 1, j - 1, k, 1] + c_arr[i - 1, j, k - 1, 1] + c_arr[i - 1, j - 1, k - 1, 1])
                )
                dFy_dy = cy * (
                    (c_arr[i, j, k, 2] + c_arr[i - 1, j, k, 2] + c_arr[i, j, k - 1, 2] + c_arr[i - 1, j, k - 1, 2]) -
                        (c_arr[i, j - 1, k, 2] + c_arr[i - 1, j - 1, k, 2] + c_arr[i, j - 1, k - 1, 2] + c_arr[i - 1, j - 1, k - 1, 2])
                )
                dFz_dz = cz * (
                    (c_arr[i, j, k, 3] + c_arr[i - 1, j, k, 3] + c_arr[i, j - 1, k, 3] + c_arr[i - 1, j - 1, k, 3]) -
                        (c_arr[i, j, k - 1, 3] + c_arr[i - 1, j, k - 1, 3] + c_arr[i, j - 1, k - 1, 3] + c_arr[i - 1, j - 1, k - 1, 3])
                )
                n_arr[i, j, k, 1] = dFx_dx + dFy_dy + dFz_dz
            end
        end
    end
end

function LP._gpu_div_center_to_node!(
        center_mf::AMReX.JlMultiFab, node_mf::AMReX.JlMultiFab,
        inv_dx::NTuple{3, Float64}, is_fake_2d::Bool,
    )::Nothing
    _with_ext_stream(; sync_on_exit = true) do
        AMReX.set_val!(node_mf, 0.0)
        d_c = _get_desc(center_mf)
        d_n = _get_desc(node_mf)
        backend = KA.get_backend(d_n.entries)
        mx = Int(d_n.max_valid_dims[1]); my = Int(d_n.max_valid_dims[2]); mz = Int(d_n.max_valid_dims[3])
        _launch_3d!(
            _div_center_to_node_kernel!, backend, mx, my, mz, d_n.n_fabs,
            d_c, d_n, _FT(inv_dx[1]), _FT(inv_dx[2]), _FT(inv_dx[3]), is_fake_2d, mx, my, mz, d_n.n_fabs,
        )
    end
    return nothing
end

@kernel function _div_center_to_center_kernel!(
        d_in, d_out, @Const(cx::FT), @Const(cy::FT), @Const(cz::FT),
        @Const(is_fake_2d::Bool), @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    ) where {FT <: AbstractFloat}
    lin = @index(Global, Linear)
    if lin <= mx * my * mz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        ein = @inbounds d_in[fab_idx]
        eout = @inbounds d_out[fab_idx]
        if tx0 < Int(eout.valid_dims[1]) && ty0 < Int(eout.valid_dims[2]) && tz0 < Int(eout.valid_dims[3])
            i = Int(eout.valid_lo[1]) + tx0
            j = Int(eout.valid_lo[2]) + ty0
            k = Int(eout.valid_lo[3]) + tz0
            in_arr = ein.arr
            out_arr = eout.arr
            @inbounds if is_fake_2d
                out_arr[i, j, k, 1] = cx * (in_arr[i + 1, j, k, 1] - in_arr[i - 1, j, k, 1]) +
                    cy * (in_arr[i, j + 1, k, 2] - in_arr[i, j - 1, k, 2])
            else
                out_arr[i, j, k, 1] = cx * (in_arr[i + 1, j, k, 1] - in_arr[i - 1, j, k, 1]) +
                    cy * (in_arr[i, j + 1, k, 2] - in_arr[i, j - 1, k, 2]) +
                    cz * (in_arr[i, j, k + 1, 3] - in_arr[i, j, k - 1, 3])
            end
        end
    end
end

function LP._gpu_div_center_to_center!(
        in_mf::AMReX.JlMultiFab, out_mf::AMReX.JlMultiFab,
        inv_dx::NTuple{3, Float64}, is_fake_2d::Bool,
    )::Nothing
    cx = 0.5 * inv_dx[1]
    cy = 0.5 * inv_dx[2]
    cz = is_fake_2d ? 0.0 : (0.5 * inv_dx[3])
    _with_ext_stream(; sync_on_exit = true) do
        AMReX.set_val!(out_mf, 0.0)
        d_in = _get_desc(in_mf)
        d_out = _get_desc(out_mf)
        backend = KA.get_backend(d_out.entries)
        mx = Int(d_out.max_valid_dims[1]); my = Int(d_out.max_valid_dims[2]); mz = Int(d_out.max_valid_dims[3])
        _launch_3d!(
            _div_center_to_center_kernel!, backend, mx, my, mz, d_out.n_fabs,
            d_in, d_out, _FT(cx), _FT(cy), _FT(cz), is_fake_2d, mx, my, mz, d_out.n_fabs,
        )
    end
    return nothing
end

@kernel function _lap_center_to_center_kernel!(
        d_in, d_out, @Const(idx2::FT), @Const(idy2::FT), @Const(idz2::FT),
        @Const(nc::Int), @Const(is_fake_2d::Bool),
        @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    ) where {FT <: AbstractFloat}
    lin = @index(Global, Linear)
    if lin <= mx * my * mz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        ein = @inbounds d_in[fab_idx]
        eout = @inbounds d_out[fab_idx]
        if tx0 < Int(eout.valid_dims[1]) && ty0 < Int(eout.valid_dims[2]) && tz0 < Int(eout.valid_dims[3])
            i = Int(eout.valid_lo[1]) + tx0
            j = Int(eout.valid_lo[2]) + ty0
            k = Int(eout.valid_lo[3]) + tz0
            in_arr = ein.arr
            out_arr = eout.arr
            two = FT(2.0)
            @inbounds if is_fake_2d
                for n in 1:nc
                    c0 = in_arr[i, j, k, n]
                    out_arr[i, j, k, n] = idx2 * (in_arr[i + 1, j, k, n] + in_arr[i - 1, j, k, n] - two * c0) +
                        idy2 * (in_arr[i, j + 1, k, n] + in_arr[i, j - 1, k, n] - two * c0)
                end
            else
                for n in 1:nc
                    c0 = in_arr[i, j, k, n]
                    out_arr[i, j, k, n] = idx2 * (in_arr[i + 1, j, k, n] + in_arr[i - 1, j, k, n] - two * c0) +
                        idy2 * (in_arr[i, j + 1, k, n] + in_arr[i, j - 1, k, n] - two * c0) +
                        idz2 * (in_arr[i, j, k + 1, n] + in_arr[i, j, k - 1, n] - two * c0)
                end
            end
        end
    end
end

function LP._gpu_lap_center_to_center!(
        in_mf::AMReX.JlMultiFab, out_mf::AMReX.JlMultiFab,
        inv_dx::NTuple{3, Float64}, is_fake_2d::Bool,
    )::Nothing
    idx2 = inv_dx[1]^2
    idy2 = inv_dx[2]^2
    idz2 = is_fake_2d ? 0.0 : inv_dx[3]^2
    nc = Int(AMReX.n_comp(out_mf))
    _with_ext_stream(; sync_on_exit = true) do
        AMReX.set_val!(out_mf, 0.0)
        d_in = _get_desc(in_mf)
        d_out = _get_desc(out_mf)
        backend = KA.get_backend(d_out.entries)
        mx = Int(d_out.max_valid_dims[1]); my = Int(d_out.max_valid_dims[2]); mz = Int(d_out.max_valid_dims[3])
        _launch_3d!(
            _lap_center_to_center_kernel!, backend, mx, my, mz, d_out.n_fabs,
            d_in, d_out, _FT(idx2), _FT(idy2), _FT(idz2), nc, is_fake_2d, mx, my, mz, d_out.n_fabs,
        )
    end
    return nothing
end

@kernel function _lap_node_to_node_kernel!(
        d_in, d_out, @Const(idx2::FT), @Const(idy2::FT), @Const(idz2::FT),
        @Const(nc::Int), @Const(is_fake_2d::Bool),
        @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    ) where {FT <: AbstractFloat}
    lin = @index(Global, Linear)
    if lin <= mx * my * mz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        ein = @inbounds d_in[fab_idx]
        eout = @inbounds d_out[fab_idx]
        if tx0 < Int(eout.valid_dims[1]) && ty0 < Int(eout.valid_dims[2]) && tz0 < Int(eout.valid_dims[3])
            i = Int(eout.valid_lo[1]) + tx0
            j = Int(eout.valid_lo[2]) + ty0
            k = Int(eout.valid_lo[3]) + tz0
            in_arr = ein.arr
            out_arr = eout.arr
            qtr = FT(0.25)
            half = FT(0.5)
            two = FT(2.0)
            @inbounds if is_fake_2d
                for n in 1:nc
                    d2x = idx2 * (
                        qtr * (in_arr[i + 1, j - 1, 0, n] - two * in_arr[i, j - 1, 0, n] + in_arr[i - 1, j - 1, 0, n]) +
                            half * (in_arr[i + 1, j, 0, n] - two * in_arr[i, j, 0, n] + in_arr[i - 1, j, 0, n]) +
                            qtr * (in_arr[i + 1, j + 1, 0, n] - two * in_arr[i, j + 1, 0, n] + in_arr[i - 1, j + 1, 0, n])
                    )
                    d2y = idy2 * (
                        qtr * (in_arr[i - 1, j + 1, 0, n] - two * in_arr[i - 1, j, 0, n] + in_arr[i - 1, j - 1, 0, n]) +
                            half * (in_arr[i, j + 1, 0, n] - two * in_arr[i, j, 0, n] + in_arr[i, j - 1, 0, n]) +
                            qtr * (in_arr[i + 1, j + 1, 0, n] - two * in_arr[i + 1, j, 0, n] + in_arr[i + 1, j - 1, 0, n])
                    )
                    out_arr[i, j, k, n] = d2x + d2y
                end
            else
                for n in 1:nc
                    d2x = zero(FT); d2y = zero(FT); d2z = zero(FT)
                    for dk in -1:1, dj in -1:1
                        wt = (dk == 0 ? half : qtr) * (dj == 0 ? half : qtr)
                        d2x += wt * (in_arr[i + 1, j + dj, k + dk, n] - two * in_arr[i, j + dj, k + dk, n] + in_arr[i - 1, j + dj, k + dk, n])
                    end
                    for dk in -1:1, di in -1:1
                        wt = (dk == 0 ? half : qtr) * (di == 0 ? half : qtr)
                        d2y += wt * (in_arr[i + di, j + 1, k + dk, n] - two * in_arr[i + di, j, k + dk, n] + in_arr[i + di, j - 1, k + dk, n])
                    end
                    for dj in -1:1, di in -1:1
                        wt = (dj == 0 ? half : qtr) * (di == 0 ? half : qtr)
                        d2z += wt * (in_arr[i + di, j + dj, k + 1, n] - two * in_arr[i + di, j + dj, k, n] + in_arr[i + di, j + dj, k - 1, n])
                    end
                    out_arr[i, j, k, n] = idx2 * d2x + idy2 * d2y + idz2 * d2z
                end
            end
        end
    end
end

function LP._gpu_lap_node_to_node!(
        node_in_mf::AMReX.JlMultiFab, node_out_mf::AMReX.JlMultiFab,
        inv_dx::NTuple{3, Float64}, is_fake_2d::Bool,
    )::Nothing
    idx2 = inv_dx[1]^2
    idy2 = inv_dx[2]^2
    idz2 = is_fake_2d ? 0.0 : inv_dx[3]^2
    nc = Int(AMReX.n_comp(node_out_mf))
    _with_ext_stream(; sync_on_exit = true) do
        AMReX.set_val!(node_out_mf, 0.0)
        d_in = _get_desc(node_in_mf)
        d_out = _get_desc(node_out_mf)
        backend = KA.get_backend(d_out.entries)
        mx = Int(d_out.max_valid_dims[1]); my = Int(d_out.max_valid_dims[2]); mz = Int(d_out.max_valid_dims[3])
        _launch_3d!(
            _lap_node_to_node_kernel!, backend, mx, my, mz, d_out.n_fabs,
            d_in, d_out, _FT(idx2), _FT(idy2), _FT(idz2), nc, is_fake_2d, mx, my, mz, d_out.n_fabs,
        )
    end
    return nothing
end

@kernel function _average_center_to_node_kernel!(
        d_c, d_n, @Const(nc::Int), @Const(is_fake_2d::Bool),
        @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    )
    lin = @index(Global, Linear)
    if lin <= mx * my * mz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        ec = @inbounds d_c[fab_idx]
        en = @inbounds d_n[fab_idx]
        if tx0 < Int(en.valid_dims[1]) && ty0 < Int(en.valid_dims[2]) && tz0 < Int(en.valid_dims[3])
            i = Int(en.valid_lo[1]) + tx0
            j = Int(en.valid_lo[2]) + ty0
            k = Int(en.valid_lo[3]) + tz0
            c_arr = ec.arr
            n_arr = en.arr
            FT = eltype(c_arr)
            @inbounds if is_fake_2d
                for n in 1:nc
                    n_arr[i, j, k, n] = FT(0.25) * (
                        c_arr[i, j, 0, n] + c_arr[i - 1, j, 0, n] +
                            c_arr[i, j - 1, 0, n] + c_arr[i - 1, j - 1, 0, n]
                    )
                end
            else
                for n in 1:nc
                    n_arr[i, j, k, n] = FT(0.125) * (
                        c_arr[i, j, k, n] + c_arr[i - 1, j, k, n] +
                            c_arr[i, j - 1, k, n] + c_arr[i - 1, j - 1, k, n] +
                            c_arr[i, j, k - 1, n] + c_arr[i - 1, j, k - 1, n] +
                            c_arr[i, j - 1, k - 1, n] + c_arr[i - 1, j - 1, k - 1, n]
                    )
                end
            end
        end
    end
end

function LP._gpu_average_center_to_node!(
        center_mf::AMReX.JlMultiFab, node_mf::AMReX.JlMultiFab, is_fake_2d::Bool,
    )::Nothing
    nc = min(Int(AMReX.n_comp(center_mf)), Int(AMReX.n_comp(node_mf)))
    _with_ext_stream(; sync_on_exit = true) do
        AMReX.set_val!(node_mf, 0.0)
        d_c = _get_desc(center_mf)
        d_n = _get_desc(node_mf)
        backend = KA.get_backend(d_n.entries)
        mx = Int(d_n.max_valid_dims[1]); my = Int(d_n.max_valid_dims[2]); mz = Int(d_n.max_valid_dims[3])
        _launch_3d!(
            _average_center_to_node_kernel!, backend, mx, my, mz, d_n.n_fabs,
            d_c, d_n, nc, is_fake_2d, mx, my, mz, d_n.n_fabs,
        )
    end
    return nothing
end

@kernel function _average_node_to_center_kernel!(
        d_n, d_c, @Const(nc::Int), @Const(nghost::Int), @Const(is_fake_2d::Bool),
        @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    )
    lin = @index(Global, Linear)
    if lin <= mx * my * mz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        en = @inbounds d_n[fab_idx]
        ec = @inbounds d_c[fab_idx]
        vx = Int(ec.valid_dims[1]) + 2 * nghost
        vy = Int(ec.valid_dims[2]) + 2 * nghost
        vz = is_fake_2d ? Int(ec.valid_dims[3]) : (Int(ec.valid_dims[3]) + 2 * nghost)
        if tx0 < vx && ty0 < vy && tz0 < vz
            i = Int(ec.valid_lo[1]) - nghost + tx0
            j = Int(ec.valid_lo[2]) - nghost + ty0
            k = Int(ec.valid_lo[3]) - (is_fake_2d ? 0 : nghost) + tz0
            n_arr = en.arr
            c_arr = ec.arr
            FT = eltype(n_arr)
            @inbounds if is_fake_2d
                for n in 1:nc
                    c_arr[i, j, k, n] = FT(0.25) * (
                        n_arr[i, j, 0, n] + n_arr[i + 1, j, 0, n] +
                            n_arr[i, j + 1, 0, n] + n_arr[i + 1, j + 1, 0, n]
                    )
                end
            else
                for n in 1:nc
                    c_arr[i, j, k, n] = FT(0.125) * (
                        n_arr[i, j, k, n] + n_arr[i + 1, j, k, n] +
                            n_arr[i, j + 1, k, n] + n_arr[i + 1, j + 1, k, n] +
                            n_arr[i, j, k + 1, n] + n_arr[i + 1, j, k + 1, n] +
                            n_arr[i, j + 1, k + 1, n] + n_arr[i + 1, j + 1, k + 1, n]
                    )
                end
            end
        end
    end
end

function LP._gpu_average_node_to_center!(
        node_mf::AMReX.JlMultiFab, center_mf::AMReX.JlMultiFab, is_fake_2d::Bool, nghost::Int,
    )::Nothing
    nc = min(Int(AMReX.n_comp(node_mf)), Int(AMReX.n_comp(center_mf)))
    _with_ext_stream(; sync_on_exit = true) do
        AMReX.set_val!(center_mf, 0.0)
        d_n = _get_desc(node_mf)
        d_c = _get_desc(center_mf)
        backend = KA.get_backend(d_c.entries)
        mx = Int(d_c.max_valid_dims[1]) + 2 * nghost
        my = Int(d_c.max_valid_dims[2]) + 2 * nghost
        mz = is_fake_2d ? Int(d_c.max_valid_dims[3]) : (Int(d_c.max_valid_dims[3]) + 2 * nghost)
        _launch_3d!(
            _average_node_to_center_kernel!, backend, mx, my, mz, d_c.n_fabs,
            d_n, d_c, nc, nghost, is_fake_2d, mx, my, mz, d_c.n_fabs,
        )
    end
    return nothing
end

@kernel function _smooth_dir_kernel!(
        d_mf, d_sc, @Const(nc::Int), @Const(ox::Int), @Const(oy::Int), @Const(oz::Int),
        @Const(w_self::FT), @Const(w_nei::FT),
        @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    ) where {FT <: AbstractFloat}
    lin = @index(Global, Linear)
    if lin <= mx * my * mz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        em = @inbounds d_mf[fab_idx]
        es = @inbounds d_sc[fab_idx]
        if tx0 < Int(em.valid_dims[1]) && ty0 < Int(em.valid_dims[2]) && tz0 < Int(em.valid_dims[3])
            i = Int(em.valid_lo[1]) + tx0
            j = Int(em.valid_lo[2]) + ty0
            k = Int(em.valid_lo[3]) + tz0
            arr = em.arr
            tmp = es.arr
            @inbounds for n in 1:nc
                arr[i, j, k, n] = w_self * tmp[i, j, k, n] +
                    w_nei * (tmp[i - ox, j - oy, k - oz, n] + tmp[i + ox, j + oy, k + oz, n])
            end
        end
    end
end

function LP._gpu_smooth_multifab!(
        mf::AMReX.JlMultiFab, scratch_mf::AMReX.JlMultiFab, geom::AMReX.JlGeometry,
        di::Int, coef::Float64, is_fake_2d::Bool, ndim::Int,
    )::Nothing
    nc = Int(AMReX.n_comp(mf))
    ng = Int(AMReX.n_grow(mf))
    w_self = 1.0 - coef
    w_nei = 0.5 * coef
    max_d = is_fake_2d ? min(ndim, 2) : ndim
    _with_ext_stream(; sync_on_exit = true) do
        d_mf = _get_desc(mf)
        d_sc = _get_desc(scratch_mf)
        backend = KA.get_backend(d_mf.entries)
        mx = Int(d_mf.max_valid_dims[1]); my = Int(d_mf.max_valid_dims[2]); mz = Int(d_mf.max_valid_dims[3])
        for dir in 1:max_d
            AMReX.copy!(scratch_mf, mf, 0, 0, nc, ng)
            ox = dir == 1 ? di : 0
            oy = dir == 2 ? di : 0
            oz = dir == 3 ? di : 0
            _launch_3d!(
                _smooth_dir_kernel!, backend, mx, my, mz, d_mf.n_fabs,
                d_mf, d_sc, nc, ox, oy, oz, _FT(w_self), _FT(w_nei), mx, my, mz, d_mf.n_fabs,
            )
            AMReX.fill_boundary!(mf, geom)
        end
    end
    return nothing
end

@inline function _gpu_in_smooth_dom(
        i::Int, j::Int, k::Int,
        dlo::NTuple{3, Int}, dhi::NTuple{3, Int}, check_dom::NTuple{3, Bool},
    )::Bool
    return (!check_dom[1] || (dlo[1] <= i <= dhi[1])) &&
        (!check_dom[2] || (dlo[2] <= j <= dhi[2])) &&
        (!check_dom[3] || (dlo[3] <= k <= dhi[3]))
end

@kernel function _smooth_node_masked_kernel!(
        d_mf, d_sc, d_ns, @Const(nc::Int), @Const(use_y::Bool), @Const(use_z::Bool),
        @Const(w_nei::FT), @Const(dlo::NTuple{3, Int}), @Const(dhi::NTuple{3, Int}),
        @Const(check_dom::NTuple{3, Bool}), @Const(use_body::Bool),
        @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    ) where {FT <: AbstractFloat}
    lin = @index(Global, Linear)
    if lin <= mx * my * mz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        em = @inbounds d_mf[fab_idx]
        es = @inbounds d_sc[fab_idx]
        en = @inbounds d_ns[fab_idx]
        if tx0 < Int(em.valid_dims[1]) && ty0 < Int(em.valid_dims[2]) && tz0 < Int(em.valid_dims[3])
            i = Int(em.valid_lo[1]) + tx0
            j = Int(em.valid_lo[2]) + ty0
            k = Int(em.valid_lo[3]) + tz0
            arr = em.arr
            tmp = es.arr
            ns_arr = en.arr
            @inbounds begin
                valid_c = (!use_body || !Bit.is_body(ns_arr[i, j, k, 1])) &&
                    _gpu_in_smooth_dom(i, j, k, dlo, dhi, check_dom)
                if !valid_c
                    for n in 1:nc
                        arr[i, j, k, n] = tmp[i, j, k, n]
                    end
                else
                    vx_m = (!use_body || !Bit.is_body(ns_arr[i - 1, j, k, 1])) &&
                        _gpu_in_smooth_dom(i - 1, j, k, dlo, dhi, check_dom)
                    vx_p = (!use_body || !Bit.is_body(ns_arr[i + 1, j, k, 1])) &&
                        _gpu_in_smooth_dom(i + 1, j, k, dlo, dhi, check_dom)
                    vy_m = use_y && (!use_body || !Bit.is_body(ns_arr[i, j - 1, k, 1])) &&
                        _gpu_in_smooth_dom(i, j - 1, k, dlo, dhi, check_dom)
                    vy_p = use_y && (!use_body || !Bit.is_body(ns_arr[i, j + 1, k, 1])) &&
                        _gpu_in_smooth_dom(i, j + 1, k, dlo, dhi, check_dom)
                    vz_m = use_z && (!use_body || !Bit.is_body(ns_arr[i, j, k - 1, 1])) &&
                        _gpu_in_smooth_dom(i, j, k - 1, dlo, dhi, check_dom)
                    vz_p = use_z && (!use_body || !Bit.is_body(ns_arr[i, j, k + 1, 1])) &&
                        _gpu_in_smooth_dom(i, j, k + 1, dlo, dhi, check_dom)
                    n_valid = Int(vx_m) + Int(vx_p) + Int(vy_m) + Int(vy_p) + Int(vz_m) + Int(vz_p)
                    w_self = FT(1.0) - FT(n_valid) * w_nei
                    for n in 1:nc
                        s_nei = (vx_m ? tmp[i - 1, j, k, n] : FT(0.0)) +
                            (vx_p ? tmp[i + 1, j, k, n] : FT(0.0))
                        if use_y
                            s_nei += (vy_m ? tmp[i, j - 1, k, n] : FT(0.0)) +
                                (vy_p ? tmp[i, j + 1, k, n] : FT(0.0))
                        end
                        if use_z
                            s_nei += (vz_m ? tmp[i, j, k - 1, n] : FT(0.0)) +
                                (vz_p ? tmp[i, j, k + 1, n] : FT(0.0))
                        end
                        arr[i, j, k, n] = w_self * tmp[i, j, k, n] + w_nei * s_nei
                    end
                end
            end
        end
    end
end

function LP._gpu_smooth_node_masked!(
        mf::AMReX.JlMultiFab, scratch_mf::AMReX.JlMultiFab, ns_mf::AMReX.JliMultiFab,
        geom::AMReX.JlGeometry, coef::Float64, is_fake_2d::Bool, ndim::Int,
        dlo::NTuple{3, Int}, dhi::NTuple{3, Int}, check_dom::NTuple{3, Bool}, use_body::Bool,
    )::Nothing
    nc = Int(AMReX.n_comp(mf))
    ng = Int(AMReX.n_grow(mf))
    max_d = max(1, is_fake_2d ? min(ndim, 2) : ndim)
    use_y = max_d >= 2
    use_z = max_d >= 3
    w_nei = 0.5 * coef / max_d
    _with_ext_stream(; sync_on_exit = true) do
        d_mf = _get_desc(mf)
        d_sc = _get_desc(scratch_mf)
        d_ns = _get_desc(ns_mf)
        backend = KA.get_backend(d_mf.entries)
        mx = Int(d_mf.max_valid_dims[1]); my = Int(d_mf.max_valid_dims[2]); mz = Int(d_mf.max_valid_dims[3])
        AMReX.copy!(scratch_mf, mf, 0, 0, nc, ng)
        _launch_3d!(
            _smooth_node_masked_kernel!, backend, mx, my, mz, d_mf.n_fabs,
            d_mf, d_sc, d_ns, nc, use_y, use_z, _FT(w_nei),
            dlo, dhi, check_dom, use_body, mx, my, mz, d_mf.n_fabs,
        )
        AMReX.fill_boundary!(mf, geom)
    end
    return nothing
end

# ---------------------------------------------------------------------------
# 3. Boundary Conditions
# ---------------------------------------------------------------------------

@kernel function _apply_fake2d_k_clamp_kernel!(
        d_mf, @Const(nc::Int), @Const(fx::Int), @Const(fy::Int), @Const(fz::Int), @Const(nf::Int),
    )
    lin = @index(Global, Linear)
    if lin <= fx * fy * fz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, fx, fy, fz)
        e = @inbounds d_mf[fab_idx]
        arr = e.arr
        dims = size(arr.data)
        if tx0 < dims[1] && ty0 < dims[2] && tz0 < dims[3]
            i = Int(arr.lo[1]) + tx0
            j = Int(arr.lo[2]) + ty0
            k = Int(arr.lo[3]) + tz0
            klo = Int(e.valid_lo[3])
            khi = klo + Int(e.valid_dims[3]) - 1
            k_src = clamp(k, klo, khi)
            if k != k_src
                @inbounds for n in 1:nc
                    arr[i, j, k, n] = arr[i, j, k_src, n]
                end
            end
        end
    end
end

function LP._gpu_apply_fake2d_k_clamp!(mf::AMReX.JlMultiFab)::Nothing
    nc = Int(AMReX.n_comp(mf))
    _with_ext_stream(; sync_on_exit = true) do
        d_mf, fdims = _get_desc_and_fabdims(mf)
        backend = KA.get_backend(d_mf.entries)
        fx = Int(fdims[1]); fy = Int(fdims[2]); fz = Int(fdims[3])
        _launch_3d!(
            _apply_fake2d_k_clamp_kernel!, backend, fx, fy, fz, d_mf.n_fabs,
            d_mf, nc, fx, fy, fz, d_mf.n_fabs,
        )
    end
    return nothing
end

@kernel function _lev_boundary_3c_kernel!(
        d_mf, d_st, @Const(fx::Int), @Const(fy::Int), @Const(fz::Int), @Const(nf::Int),
    )
    lin = @index(Global, Linear)
    if lin <= fx * fy * fz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, fx, fy, fz)
        em = @inbounds d_mf[fab_idx]
        es = @inbounds d_st[fab_idx]
        arr = em.arr
        st_arr = es.arr
        dims = size(arr.data)
        if tx0 < dims[1] && ty0 < dims[2] && tz0 < dims[3]
            i = Int(arr.lo[1]) + tx0
            j = Int(arr.lo[2]) + ty0
            k = Int(arr.lo[3]) + tz0
            @inbounds if Bit.is_lev_boundary(st_arr[i, j, k, 1])
                vlo1 = Int(em.valid_lo[1]); vhi1 = vlo1 + Int(em.valid_dims[1]) - 1
                vlo2 = Int(em.valid_lo[2]); vhi2 = vlo2 + Int(em.valid_dims[2]) - 1
                vlo3 = Int(em.valid_lo[3]); vhi3 = vlo3 + Int(em.valid_dims[3]) - 1
                ic = clamp(i, vlo1, vhi1)
                jc = clamp(j, vlo2, vhi2)
                kc = clamp(k, vlo3, vhi3)
                arr[i, j, k, 1] = arr[ic, jc, kc, 1]
                arr[i, j, k, 2] = arr[ic, jc, kc, 2]
                arr[i, j, k, 3] = arr[ic, jc, kc, 3]
            end
        end
    end
end

const _DUMMY_DISC_PARAMS = LP._DiscFieldParams(
    LP.DISC_TD, (1.0, 0.0, 0.0), 0.0, 0.0, 1.0, 0.0,
    (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0),
    0.0, (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), 0.0, 0.0, 0.0, 0.0, 1.0, 0.0,
    false,
)

@kernel function _center_B_outer_axis_kernel!(
        d_mf, d_b0, @Const(has_b0::Bool), @Const(pass::Int),
        @Const(d::Int), @Const(dlo_d::Int), @Const(dhi_d::Int),
        @Const(btype_lo::LP.FieldBCType), @Const(btype_hi::LP.FieldBCType),
        @Const(fixed_lo::NTuple{3, FT}), @Const(fixed_hi::NTuple{3, FT}),
        @Const(wave_amp::NTuple{3, FT}), @Const(wave_freq::FT), @Const(wave_pol::Int),
        @Const(plo::NTuple{3, Float64}), @Const(dx::NTuple{3, Float64}),
        @Const(is_fake_2d::Bool), @Const(has_disc::Bool),
        @Const(disc_p::LP._DiscFieldParams), @Const(time_f64::Float64),
        @Const(fx::Int), @Const(fy::Int), @Const(fz::Int), @Const(nf::Int),
    ) where {FT <: AbstractFloat}
    lin = @index(Global, Linear)
    if lin <= fx * fy * fz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, fx, fy, fz)
        em = @inbounds d_mf[fab_idx]
        arr = em.arr
        dims = size(arr.data)
        if tx0 < dims[1] && ty0 < dims[2] && tz0 < dims[3]
            i = Int(arr.lo[1]) + tx0
            j = Int(arr.lo[2]) + ty0
            k = Int(arr.lo[3]) + tz0
            coord_d = d == 1 ? i : (d == 2 ? j : k)
            @inbounds if btype_lo != LP.BC_PERIODIC && coord_d < dlo_d
                if pass == 1
                    if btype_lo == LP.BC_CONDUCTING
                        i_mir = d == 1 ? (2 * dlo_d - 1 - i) : i
                        j_mir = d == 2 ? (2 * dlo_d - 1 - j) : j
                        k_mir = d == 3 ? (2 * dlo_d - 1 - k) : k
                        for c in 1:3
                            sgn = (c == d) ? -one(FT) : one(FT)
                            arr[i, j, k, c] = sgn * arr[i_mir, j_mir, k_mir, c]
                        end
                    elseif btype_lo == LP.BC_FIXED
                        arr[i, j, k, 1] = fixed_lo[1]
                        arr[i, j, k, 2] = fixed_lo[2]
                        arr[i, j, k, 3] = fixed_lo[3]
                    elseif btype_lo == LP.BC_INFLOW
                        b0x = has_b0 ? d_b0[fab_idx].arr[i, j, k, 1] : zero(FT)
                        b0y = has_b0 ? d_b0[fab_idx].arr[i, j, k, 2] : zero(FT)
                        b0z = has_b0 ? d_b0[fab_idx].arr[i, j, k, 3] : zero(FT)
                        if has_disc
                            pos = (plo[1] + (i + 0.5) * dx[1], plo[2] + (j + 0.5) * dx[2], is_fake_2d ? 0.0 : plo[3] + (k + 0.5) * dx[3])
                            bd = LP._eval_disc_B_params(disc_p, pos, time_f64)
                            arr[i, j, k, 1] = FT(bd[1]) - b0x
                            arr[i, j, k, 2] = FT(bd[2]) - b0y
                            arr[i, j, k, 3] = FT(bd[3]) - b0z
                        else
                            arr[i, j, k, 1] = fixed_lo[1] - b0x
                            arr[i, j, k, 2] = fixed_lo[2] - b0y
                            arr[i, j, k, 3] = fixed_lo[3] - b0z
                        end
                    elseif btype_lo == LP.BC_WAVE
                        b0x = has_b0 ? d_b0[fab_idx].arr[i, j, k, 1] : zero(FT)
                        b0y = has_b0 ? d_b0[fab_idx].arr[i, j, k, 2] : zero(FT)
                        b0z = has_b0 ? d_b0[fab_idx].arr[i, j, k, 3] : zero(FT)
                        ph = wave_freq * FT(time_f64)
                        arr[i, j, k, 1] = fixed_lo[1] + wave_amp[1] * cos(ph) - b0x
                        arr[i, j, k, 2] = fixed_lo[2] + wave_amp[2] * cos(ph) - b0y
                        arr[i, j, k, 3] = fixed_lo[3] + wave_amp[3] * wave_pol * sin(ph) - b0z
                    end
                elseif pass == 2
                    if LP._is_extrap_bc(btype_lo)
                        i_edge = d == 1 ? dlo_d : i
                        j_edge = d == 2 ? dlo_d : j
                        k_edge = d == 3 ? dlo_d : k
                        for c in 1:3
                            arr[i, j, k, c] = arr[i_edge, j_edge, k_edge, c]
                        end
                    end
                elseif pass == 3 && has_b0 && (btype_lo == LP.BC_INFLOW || btype_lo == LP.BC_WAVE)
                    a0 = d_b0[fab_idx].arr
                    arr[i, j, k, 1] -= a0[i, j, k, 1]
                    arr[i, j, k, 2] -= a0[i, j, k, 2]
                    arr[i, j, k, 3] -= a0[i, j, k, 3]
                end
            elseif btype_hi != LP.BC_PERIODIC && coord_d > dhi_d
                if pass == 1
                    if btype_hi == LP.BC_CONDUCTING
                        i_mir = d == 1 ? (2 * dhi_d + 1 - i) : i
                        j_mir = d == 2 ? (2 * dhi_d + 1 - j) : j
                        k_mir = d == 3 ? (2 * dhi_d + 1 - k) : k
                        for c in 1:3
                            sgn = (c == d) ? -one(FT) : one(FT)
                            arr[i, j, k, c] = sgn * arr[i_mir, j_mir, k_mir, c]
                        end
                    elseif btype_hi == LP.BC_FIXED
                        arr[i, j, k, 1] = fixed_hi[1]
                        arr[i, j, k, 2] = fixed_hi[2]
                        arr[i, j, k, 3] = fixed_hi[3]
                    elseif btype_hi == LP.BC_INFLOW
                        b0x = has_b0 ? d_b0[fab_idx].arr[i, j, k, 1] : zero(FT)
                        b0y = has_b0 ? d_b0[fab_idx].arr[i, j, k, 2] : zero(FT)
                        b0z = has_b0 ? d_b0[fab_idx].arr[i, j, k, 3] : zero(FT)
                        if has_disc
                            pos = (plo[1] + (i + 0.5) * dx[1], plo[2] + (j + 0.5) * dx[2], is_fake_2d ? 0.0 : plo[3] + (k + 0.5) * dx[3])
                            bd = LP._eval_disc_B_params(disc_p, pos, time_f64)
                            arr[i, j, k, 1] = FT(bd[1]) - b0x
                            arr[i, j, k, 2] = FT(bd[2]) - b0y
                            arr[i, j, k, 3] = FT(bd[3]) - b0z
                        else
                            arr[i, j, k, 1] = fixed_hi[1] - b0x
                            arr[i, j, k, 2] = fixed_hi[2] - b0y
                            arr[i, j, k, 3] = fixed_hi[3] - b0z
                        end
                    elseif btype_hi == LP.BC_WAVE
                        b0x = has_b0 ? d_b0[fab_idx].arr[i, j, k, 1] : zero(FT)
                        b0y = has_b0 ? d_b0[fab_idx].arr[i, j, k, 2] : zero(FT)
                        b0z = has_b0 ? d_b0[fab_idx].arr[i, j, k, 3] : zero(FT)
                        ph = wave_freq * FT(time_f64)
                        arr[i, j, k, 1] = fixed_hi[1] + wave_amp[1] * cos(ph) - b0x
                        arr[i, j, k, 2] = fixed_hi[2] + wave_amp[2] * cos(ph) - b0y
                        arr[i, j, k, 3] = fixed_hi[3] + wave_amp[3] * wave_pol * sin(ph) - b0z
                    end
                elseif pass == 2
                    if LP._is_extrap_bc(btype_hi)
                        i_edge = d == 1 ? dhi_d : i
                        j_edge = d == 2 ? dhi_d : j
                        k_edge = d == 3 ? dhi_d : k
                        for c in 1:3
                            arr[i, j, k, c] = arr[i_edge, j_edge, k_edge, c]
                        end
                    end
                elseif pass == 3 && has_b0 && (btype_hi == LP.BC_INFLOW || btype_hi == LP.BC_WAVE)
                    a0 = d_b0[fab_idx].arr
                    arr[i, j, k, 1] -= a0[i, j, k, 1]
                    arr[i, j, k, 2] -= a0[i, j, k, 2]
                    arr[i, j, k, 3] -= a0[i, j, k, 3]
                end
            end
        end
    end
end

@kernel function _apply_body_B_bc_kernel!(
        d_mf, d_cs, @Const(b_body::NTuple{3, FT}),
        @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    ) where {FT <: AbstractFloat}
    lin = @index(Global, Linear)
    if lin <= mx * my * mz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        em = @inbounds d_mf[fab_idx]
        ecs = @inbounds d_cs[fab_idx]
        if tx0 < Int(em.valid_dims[1]) && ty0 < Int(em.valid_dims[2]) && tz0 < Int(em.valid_dims[3])
            i = Int(em.valid_lo[1]) + tx0
            j = Int(em.valid_lo[2]) + ty0
            k = Int(em.valid_lo[3]) + tz0
            @inbounds if Bit.is_body(ecs.arr[i, j, k, 1])
                em.arr[i, j, k, 1] = b_body[1]
                em.arr[i, j, k, 2] = b_body[2]
                em.arr[i, j, k, 3] = b_body[3]
            end
        end
    end
end

function LP._gpu_apply_center_B_bc!(
        grid::LP.PICGrid, lev::Int, center_B, bc::LP.FieldBCConfig,
        time::Float64, wave_bc, disc_bc, center_B0, clamp_lev_boundary::Bool,
    )::Nothing
    geom = LP.geometry(grid, lev)
    _with_ext_stream(; sync_on_exit = true) do
        AMReX.fill_boundary!(center_B, geom)
        d_mf, fdims = _get_desc_and_fabdims(center_B)
        backend = KA.get_backend(d_mf.entries)
        fx = Int(fdims[1]); fy = Int(fdims[2]); fz = Int(fdims[3])

        if lev == 0 && !all(grid.config.is_periodic)
            rx_dom, ry_dom, rz_dom = grid.domain_bounds[1]
            dlo = (first(rx_dom), first(ry_dom), first(rz_dom))
            dhi = (last(rx_dom), last(ry_dom), last(rz_dom))
            max_d = grid.is_fake_2d ? 2 : 3
            has_b0 = center_B0 !== nothing
            d_b0 = has_b0 ? _get_desc(center_B0) : d_mf
            plo = AMReX.prob_lo_tuple(geom)
            dx = AMReX.cell_sizes(geom)
            has_disc = disc_bc !== nothing
            disc_p = has_disc ? LP._disc_field_params(disc_bc) : _DUMMY_DISC_PARAMS

            if wave_bc === nothing
                has_extrap, has_dir_cond = LP._outer_bc_passes(grid, bc)
                if has_extrap
                    for d in 1:max_d
                        grid.config.is_periodic[d] && continue
                        (LP._is_extrap_bc(bc.lo[d]) || LP._is_extrap_bc(bc.hi[d])) || continue
                        _launch_3d!(
                            _center_B_outer_axis_kernel!, backend, fx, fy, fz, d_mf.n_fabs,
                            d_mf, d_b0, false, 2, d, dlo[d], dhi[d], bc.lo[d], bc.hi[d],
                            _FT.(bc.fixed_B_lo[d]), _FT.(bc.fixed_B_hi[d]),
                            _FT.(bc.wave_amp), _FT(bc.wave_freq), bc.wave_pol,
                            plo, dx, grid.is_fake_2d, false, _DUMMY_DISC_PARAMS, time,
                            fx, fy, fz, d_mf.n_fabs,
                        )
                    end
                end
                if has_dir_cond
                    for d in 1:max_d
                        grid.config.is_periodic[d] && continue
                        (LP._is_dirichlet_or_cond_bc(bc.lo[d]) || LP._is_dirichlet_or_cond_bc(bc.hi[d])) || continue
                        _launch_3d!(
                            _center_B_outer_axis_kernel!, backend, fx, fy, fz, d_mf.n_fabs,
                            d_mf, d_b0, has_b0, 1, d, dlo[d], dhi[d], bc.lo[d], bc.hi[d],
                            _FT.(bc.fixed_B_lo[d]), _FT.(bc.fixed_B_hi[d]),
                            _FT.(bc.wave_amp), _FT(bc.wave_freq), bc.wave_pol,
                            plo, dx, grid.is_fake_2d, has_disc, disc_p, time,
                            fx, fy, fz, d_mf.n_fabs,
                        )
                    end
                end
            else
                pinned = AMReX.pinned_multifab(center_B)
                AMReX.copy_mf_to_host!(pinned, center_B; nghost = -1, sync = true)
                LP._apply_center_B_outer_bc!(grid, geom, pinned, bc, time, wave_bc, disc_bc, nothing)
                AMReX.copy_mf_to_device!(center_B, pinned; nghost = -1, sync = true)
                if has_b0
                    for d in 1:max_d
                        grid.config.is_periodic[d] && continue
                        (bc.lo[d] == LP.BC_INFLOW || bc.lo[d] == LP.BC_WAVE || bc.hi[d] == LP.BC_INFLOW || bc.hi[d] == LP.BC_WAVE) || continue
                        _launch_3d!(
                            _center_B_outer_axis_kernel!, backend, fx, fy, fz, d_mf.n_fabs,
                            d_mf, d_b0, true, 3, d, dlo[d], dhi[d], bc.lo[d], bc.hi[d],
                            _FT.(bc.fixed_B_lo[d]), _FT.(bc.fixed_B_hi[d]),
                            _FT.(bc.wave_amp), _FT(bc.wave_freq), bc.wave_pol,
                            plo, dx, grid.is_fake_2d, false, _DUMMY_DISC_PARAMS, time,
                            fx, fy, fz, d_mf.n_fabs,
                        )
                    end
                end
            end
        elseif lev > 0 && clamp_lev_boundary
            d_cs = _get_desc(grid.cell_status[lev + 1])
            _launch_3d!(
                _lev_boundary_3c_kernel!, backend, fx, fy, fz, d_mf.n_fabs,
                d_mf, d_cs, fx, fy, fz, d_mf.n_fabs,
            )
        end

        bmode = bc.body_mode != LP.BODY_NONE ? bc.body_mode : grid.config.body_field_bc
        if grid.config.use_body && bmode == LP.BODY_LINETIED
            d_cs = _get_desc(grid.cell_status[lev + 1])
            mx = Int(d_mf.max_valid_dims[1]); my = Int(d_mf.max_valid_dims[2]); mz = Int(d_mf.max_valid_dims[3])
            _launch_3d!(
                _apply_body_B_bc_kernel!, backend, mx, my, mz, d_mf.n_fabs,
                d_mf, d_cs, _FT.(bc.B_body), mx, my, mz, d_mf.n_fabs,
            )
            AMReX.fill_boundary!(center_B, geom)
        end

        LP.apply_fake2d_k_clamp!(center_B, grid.is_fake_2d)
    end
    return nothing
end

@kernel function _node_B_outer_axis_kernel!(
        d_mf, d_b0, @Const(has_b0::Bool), @Const(pass::Int),
        @Const(d::Int), @Const(dlo_d::Int), @Const(dhi_d::Int),
        @Const(btype_lo::LP.FieldBCType), @Const(btype_hi::LP.FieldBCType),
        @Const(fixed_lo::NTuple{3, FT}), @Const(fixed_hi::NTuple{3, FT}),
        @Const(wave_amp::NTuple{3, FT}), @Const(wave_freq::FT), @Const(wave_pol::Int),
        @Const(plo::NTuple{3, Float64}), @Const(dx::NTuple{3, Float64}),
        @Const(is_fake_2d::Bool), @Const(has_disc::Bool),
        @Const(disc_p::LP._DiscFieldParams), @Const(time_f64::Float64),
        @Const(fx::Int), @Const(fy::Int), @Const(fz::Int), @Const(nf::Int),
    ) where {FT <: AbstractFloat}
    lin = @index(Global, Linear)
    if lin <= fx * fy * fz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, fx, fy, fz)
        em = @inbounds d_mf[fab_idx]
        arr = em.arr
        dims = size(arr.data)
        if tx0 < dims[1] && ty0 < dims[2] && tz0 < dims[3]
            i = Int(arr.lo[1]) + tx0
            j = Int(arr.lo[2]) + ty0
            k = Int(arr.lo[3]) + tz0
            coord_d = d == 1 ? i : (d == 2 ? j : k)
            @inbounds if btype_lo != LP.BC_PERIODIC && coord_d <= dlo_d
                if pass == 1
                    if btype_lo == LP.BC_CONDUCTING
                        if coord_d == dlo_d
                            arr[i, j, k, d] = zero(FT)
                        else
                            i_mir = d == 1 ? clamp(2 * dlo_d - i, Int(arr.lo[1]), Int(arr.lo[1]) + dims[1] - 1) : i
                            j_mir = d == 2 ? clamp(2 * dlo_d - j, Int(arr.lo[2]), Int(arr.lo[2]) + dims[2] - 1) : j
                            k_mir = d == 3 ? clamp(2 * dlo_d - k, Int(arr.lo[3]), Int(arr.lo[3]) + dims[3] - 1) : k
                            for c in 1:3
                                sgn = (c == d) ? -one(FT) : one(FT)
                                arr[i, j, k, c] = sgn * arr[i_mir, j_mir, k_mir, c]
                            end
                        end
                    elseif btype_lo == LP.BC_FIXED
                        arr[i, j, k, 1] = fixed_lo[1]
                        arr[i, j, k, 2] = fixed_lo[2]
                        arr[i, j, k, 3] = fixed_lo[3]
                    elseif btype_lo == LP.BC_INFLOW
                        b0x = has_b0 ? d_b0[fab_idx].arr[i, j, k, 1] : zero(FT)
                        b0y = has_b0 ? d_b0[fab_idx].arr[i, j, k, 2] : zero(FT)
                        b0z = has_b0 ? d_b0[fab_idx].arr[i, j, k, 3] : zero(FT)
                        if has_disc
                            pos = (plo[1] + i * dx[1], plo[2] + j * dx[2], is_fake_2d ? 0.0 : plo[3] + k * dx[3])
                            bd = LP._eval_disc_B_params(disc_p, pos, time_f64)
                            arr[i, j, k, 1] = FT(bd[1]) - b0x
                            arr[i, j, k, 2] = FT(bd[2]) - b0y
                            arr[i, j, k, 3] = FT(bd[3]) - b0z
                        else
                            arr[i, j, k, 1] = fixed_lo[1] - b0x
                            arr[i, j, k, 2] = fixed_lo[2] - b0y
                            arr[i, j, k, 3] = fixed_lo[3] - b0z
                        end
                    elseif btype_lo == LP.BC_WAVE
                        b0x = has_b0 ? d_b0[fab_idx].arr[i, j, k, 1] : zero(FT)
                        b0y = has_b0 ? d_b0[fab_idx].arr[i, j, k, 2] : zero(FT)
                        b0z = has_b0 ? d_b0[fab_idx].arr[i, j, k, 3] : zero(FT)
                        ph = wave_freq * FT(time_f64)
                        arr[i, j, k, 1] = fixed_lo[1] + wave_amp[1] * cos(ph) - b0x
                        arr[i, j, k, 2] = fixed_lo[2] + wave_amp[2] * cos(ph) - b0y
                        arr[i, j, k, 3] = fixed_lo[3] + wave_amp[3] * wave_pol * sin(ph) - b0z
                    end
                elseif pass == 2
                    if LP._is_extrap_bc(btype_lo) && coord_d < dlo_d
                        i_edge = d == 1 ? dlo_d : i; j_edge = d == 2 ? dlo_d : j; k_edge = d == 3 ? dlo_d : k
                        for c in 1:3
                            arr[i, j, k, c] = arr[i_edge, j_edge, k_edge, c]
                        end
                    end
                elseif pass == 3 && has_b0 && (btype_lo == LP.BC_INFLOW || btype_lo == LP.BC_WAVE)
                    a0 = d_b0[fab_idx].arr
                    arr[i, j, k, 1] -= a0[i, j, k, 1]
                    arr[i, j, k, 2] -= a0[i, j, k, 2]
                    arr[i, j, k, 3] -= a0[i, j, k, 3]
                end
            elseif btype_hi != LP.BC_PERIODIC && coord_d >= dhi_d
                if pass == 1
                    if btype_hi == LP.BC_CONDUCTING
                        if coord_d == dhi_d
                            arr[i, j, k, d] = zero(FT)
                        else
                            i_mir = d == 1 ? clamp(2 * dhi_d - i, Int(arr.lo[1]), Int(arr.lo[1]) + dims[1] - 1) : i
                            j_mir = d == 2 ? clamp(2 * dhi_d - j, Int(arr.lo[2]), Int(arr.lo[2]) + dims[2] - 1) : j
                            k_mir = d == 3 ? clamp(2 * dhi_d - k, Int(arr.lo[3]), Int(arr.lo[3]) + dims[3] - 1) : k
                            for c in 1:3
                                sgn = (c == d) ? -one(FT) : one(FT)
                                arr[i, j, k, c] = sgn * arr[i_mir, j_mir, k_mir, c]
                            end
                        end
                    elseif btype_hi == LP.BC_FIXED
                        arr[i, j, k, 1] = fixed_hi[1]
                        arr[i, j, k, 2] = fixed_hi[2]
                        arr[i, j, k, 3] = fixed_hi[3]
                    elseif btype_hi == LP.BC_INFLOW
                        b0x = has_b0 ? d_b0[fab_idx].arr[i, j, k, 1] : zero(FT)
                        b0y = has_b0 ? d_b0[fab_idx].arr[i, j, k, 2] : zero(FT)
                        b0z = has_b0 ? d_b0[fab_idx].arr[i, j, k, 3] : zero(FT)
                        if has_disc
                            pos = (plo[1] + i * dx[1], plo[2] + j * dx[2], is_fake_2d ? 0.0 : plo[3] + k * dx[3])
                            bd = LP._eval_disc_B_params(disc_p, pos, time_f64)
                            arr[i, j, k, 1] = FT(bd[1]) - b0x
                            arr[i, j, k, 2] = FT(bd[2]) - b0y
                            arr[i, j, k, 3] = FT(bd[3]) - b0z
                        else
                            arr[i, j, k, 1] = fixed_hi[1] - b0x
                            arr[i, j, k, 2] = fixed_hi[2] - b0y
                            arr[i, j, k, 3] = fixed_hi[3] - b0z
                        end
                    elseif btype_hi == LP.BC_WAVE
                        b0x = has_b0 ? d_b0[fab_idx].arr[i, j, k, 1] : zero(FT)
                        b0y = has_b0 ? d_b0[fab_idx].arr[i, j, k, 2] : zero(FT)
                        b0z = has_b0 ? d_b0[fab_idx].arr[i, j, k, 3] : zero(FT)
                        ph = wave_freq * FT(time_f64)
                        arr[i, j, k, 1] = fixed_hi[1] + wave_amp[1] * cos(ph) - b0x
                        arr[i, j, k, 2] = fixed_hi[2] + wave_amp[2] * cos(ph) - b0y
                        arr[i, j, k, 3] = fixed_hi[3] + wave_amp[3] * wave_pol * sin(ph) - b0z
                    end
                elseif pass == 2
                    if LP._is_extrap_bc(btype_hi) && coord_d > dhi_d
                        i_edge = d == 1 ? dhi_d : i; j_edge = d == 2 ? dhi_d : j; k_edge = d == 3 ? dhi_d : k
                        for c in 1:3
                            arr[i, j, k, c] = arr[i_edge, j_edge, k_edge, c]
                        end
                    end
                elseif pass == 3 && has_b0 && (btype_hi == LP.BC_INFLOW || btype_hi == LP.BC_WAVE)
                    a0 = d_b0[fab_idx].arr
                    arr[i, j, k, 1] -= a0[i, j, k, 1]
                    arr[i, j, k, 2] -= a0[i, j, k, 2]
                    arr[i, j, k, 3] -= a0[i, j, k, 3]
                end
            end
        end
    end
end

@kernel function _project_conducting_body_B_kernel!(
        d_nb, d_ns, d_nbn, d_b0, @Const(has_b0::Bool),
        @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    )
    lin = @index(Global, Linear)
    if lin <= mx * my * mz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        eb = @inbounds d_nb[fab_idx]
        ens = @inbounds d_ns[fab_idx]
        if tx0 < Int(eb.valid_dims[1]) && ty0 < Int(eb.valid_dims[2]) && tz0 < Int(eb.valid_dims[3])
            i = Int(eb.valid_lo[1]) + tx0
            j = Int(eb.valid_lo[2]) + ty0
            k = Int(eb.valid_lo[3]) + tz0
            @inbounds st = ens.arr[i, j, k, 1]
            if Bit.is_body(st) && !Bit.is_body_interior(st)
                nbn = @inbounds d_nbn[fab_idx].arr
                arr = eb.arr
                FT = eltype(arr)
                @inbounds begin
                    nx = nbn[i, j, k, 1]
                    ny = nbn[i, j, k, 2]
                    nz = nbn[i, j, k, 3]
                end
                if (nx * nx + ny * ny + nz * nz) > zero(FT)
                    b0x = zero(FT); b0y = zero(FT); b0z = zero(FT)
                    @inbounds if has_b0
                        a0 = d_b0[fab_idx].arr
                        b0x = a0[i, j, k, 1]
                        b0y = a0[i, j, k, 2]
                        b0z = a0[i, j, k, 3]
                    end
                    @inbounds begin
                        bn = (arr[i, j, k, 1] + b0x) * nx +
                            (arr[i, j, k, 2] + b0y) * ny +
                            (arr[i, j, k, 3] + b0z) * nz
                        arr[i, j, k, 1] -= bn * nx
                        arr[i, j, k, 2] -= bn * ny
                        arr[i, j, k, 3] -= bn * nz
                    end
                end
            end
        end
    end
end

function LP._gpu_project_conducting_body_B!(grid::LP.PICGrid, lev::Int, node_B, node_B0)::Nothing
    (!grid.config.use_body || isempty(grid.node_body_normal)) && return nothing
    has_b0 = node_B0 !== nothing
    _with_ext_stream(; sync_on_exit = true) do
        d_nb = _get_desc(node_B)
        d_ns = _get_desc(grid.node_status[lev + 1])
        d_nbn = _get_desc(grid.node_body_normal[lev + 1])
        d_b0 = has_b0 ? _get_desc(node_B0) : d_nb
        backend = KA.get_backend(d_nb.entries)
        mx = Int(d_nb.max_valid_dims[1]); my = Int(d_nb.max_valid_dims[2]); mz = Int(d_nb.max_valid_dims[3])
        _launch_3d!(
            _project_conducting_body_B_kernel!, backend, mx, my, mz, d_nb.n_fabs,
            d_nb, d_ns, d_nbn, d_b0, has_b0, mx, my, mz, d_nb.n_fabs,
        )
        AMReX.fill_boundary!(node_B, LP.geometry(grid, lev))
    end
    return nothing
end

function LP._gpu_apply_node_B_bc_core!(
        grid::LP.PICGrid, lev::Int, node_B, bc::LP.FieldBCConfig,
        node_B0, time::Float64, wave_bc, disc_bc, clamp_lev_boundary::Bool,
    )::Nothing
    geom = LP.geometry(grid, lev)
    _with_ext_stream(; sync_on_exit = true) do
        AMReX.fill_boundary!(node_B, geom)
        d_mf, fdims = _get_desc_and_fabdims(node_B)
        backend = KA.get_backend(d_mf.entries)
        fx = Int(fdims[1]); fy = Int(fdims[2]); fz = Int(fdims[3])

        if lev == 0 && !all(grid.config.is_periodic)
            rx_dom, ry_dom, rz_dom = grid.domain_bounds[1]
            dlo = (first(rx_dom), first(ry_dom), first(rz_dom))
            dhi = (last(rx_dom) + 1, last(ry_dom) + 1, last(rz_dom) + 1)
            max_d = grid.is_fake_2d ? 2 : 3
            has_b0 = node_B0 !== nothing
            d_b0 = has_b0 ? _get_desc(node_B0) : d_mf
            plo = AMReX.prob_lo_tuple(geom)
            dx = AMReX.cell_sizes(geom)
            has_disc = disc_bc !== nothing
            disc_p = has_disc ? LP._disc_field_params(disc_bc) : _DUMMY_DISC_PARAMS

            if wave_bc === nothing
                has_extrap, has_dir_cond = LP._outer_bc_passes(grid, bc)
                if has_extrap
                    for d in 1:max_d
                        grid.config.is_periodic[d] && continue
                        (LP._is_extrap_bc(bc.lo[d]) || LP._is_extrap_bc(bc.hi[d])) || continue
                        _launch_3d!(
                            _node_B_outer_axis_kernel!, backend, fx, fy, fz, d_mf.n_fabs,
                            d_mf, d_b0, false, 2, d, dlo[d], dhi[d], bc.lo[d], bc.hi[d],
                            _FT.(bc.fixed_B_lo[d]), _FT.(bc.fixed_B_hi[d]),
                            _FT.(bc.wave_amp), _FT(bc.wave_freq), bc.wave_pol,
                            plo, dx, grid.is_fake_2d, false, _DUMMY_DISC_PARAMS, time,
                            fx, fy, fz, d_mf.n_fabs,
                        )
                    end
                end
                if has_dir_cond
                    for d in 1:max_d
                        grid.config.is_periodic[d] && continue
                        (LP._is_dirichlet_or_cond_bc(bc.lo[d]) || LP._is_dirichlet_or_cond_bc(bc.hi[d])) || continue
                        _launch_3d!(
                            _node_B_outer_axis_kernel!, backend, fx, fy, fz, d_mf.n_fabs,
                            d_mf, d_b0, has_b0, 1, d, dlo[d], dhi[d], bc.lo[d], bc.hi[d],
                            _FT.(bc.fixed_B_lo[d]), _FT.(bc.fixed_B_hi[d]),
                            _FT.(bc.wave_amp), _FT(bc.wave_freq), bc.wave_pol,
                            plo, dx, grid.is_fake_2d, has_disc, disc_p, time,
                            fx, fy, fz, d_mf.n_fabs,
                        )
                    end
                end
            else
                pinned = AMReX.pinned_multifab(node_B)
                AMReX.copy_mf_to_host!(pinned, node_B; nghost = -1, sync = true)
                LP._apply_node_B_outer_bc!(grid, geom, pinned, bc, time, wave_bc, disc_bc, nothing)
                AMReX.copy_mf_to_device!(node_B, pinned; nghost = -1, sync = true)
                if has_b0
                    for d in 1:max_d
                        grid.config.is_periodic[d] && continue
                        (bc.lo[d] == LP.BC_INFLOW || bc.lo[d] == LP.BC_WAVE || bc.hi[d] == LP.BC_INFLOW || bc.hi[d] == LP.BC_WAVE) || continue
                        _launch_3d!(
                            _node_B_outer_axis_kernel!, backend, fx, fy, fz, d_mf.n_fabs,
                            d_mf, d_b0, true, 3, d, dlo[d], dhi[d], bc.lo[d], bc.hi[d],
                            _FT.(bc.fixed_B_lo[d]), _FT.(bc.fixed_B_hi[d]),
                            _FT.(bc.wave_amp), _FT(bc.wave_freq), bc.wave_pol,
                            plo, dx, grid.is_fake_2d, false, _DUMMY_DISC_PARAMS, time,
                            fx, fy, fz, d_mf.n_fabs,
                        )
                    end
                end
            end
        elseif lev > 0 && clamp_lev_boundary
            d_ns = _get_desc(grid.node_status[lev + 1])
            _launch_3d!(
                _lev_boundary_3c_kernel!, backend, fx, fy, fz, d_mf.n_fabs,
                d_mf, d_ns, fx, fy, fz, d_mf.n_fabs,
            )
        end

        bmode = bc.body_mode != LP.BODY_NONE ? bc.body_mode : grid.config.body_field_bc
        if grid.config.use_body && bmode == LP.BODY_CONDUCTING
            LP.project_conducting_body_B!(grid, lev, node_B, node_B0)
        end

        LP.apply_fake2d_k_clamp!(node_B, grid.is_fake_2d)
    end
    return nothing
end

@kernel function _node_E_outer_axis_kernel!(
        d_mf, @Const(pass::Int),
        @Const(d::Int), @Const(dlo_d::Int), @Const(dhi_d::Int),
        @Const(btype_lo::LP.FieldBCType), @Const(btype_hi::LP.FieldBCType),
        @Const(fixed_lo::NTuple{3, FT}), @Const(fixed_hi::NTuple{3, FT}),
        @Const(plo::NTuple{3, Float64}), @Const(dx::NTuple{3, Float64}),
        @Const(is_fake_2d::Bool), @Const(has_disc::Bool),
        @Const(disc_p::LP._DiscFieldParams), @Const(time_f64::Float64),
        @Const(homogeneous::Bool),
        @Const(fx::Int), @Const(fy::Int), @Const(fz::Int), @Const(nf::Int),
    ) where {FT <: AbstractFloat}
    lin = @index(Global, Linear)
    if lin <= fx * fy * fz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, fx, fy, fz)
        em = @inbounds d_mf[fab_idx]
        arr = em.arr
        dims = size(arr.data)
        if tx0 < dims[1] && ty0 < dims[2] && tz0 < dims[3]
            i = Int(arr.lo[1]) + tx0
            j = Int(arr.lo[2]) + ty0
            k = Int(arr.lo[3]) + tz0
            coord_d = d == 1 ? i : (d == 2 ? j : k)
            @inbounds if btype_lo != LP.BC_PERIODIC && coord_d <= dlo_d
                if pass == 1
                    if btype_lo == LP.BC_CONDUCTING
                        if coord_d == dlo_d
                            for c in 1:3
                                if c != d
                                    arr[i, j, k, c] = zero(FT)
                                end
                            end
                        else
                            i_mir = d == 1 ? clamp(2 * dlo_d - i, Int(arr.lo[1]), Int(arr.lo[1]) + dims[1] - 1) : i
                            j_mir = d == 2 ? clamp(2 * dlo_d - j, Int(arr.lo[2]), Int(arr.lo[2]) + dims[2] - 1) : j
                            k_mir = d == 3 ? clamp(2 * dlo_d - k, Int(arr.lo[3]), Int(arr.lo[3]) + dims[3] - 1) : k
                            for c in 1:3
                                sgn = (c != d) ? -one(FT) : one(FT)
                                arr[i, j, k, c] = sgn * arr[i_mir, j_mir, k_mir, c]
                            end
                        end
                    elseif LP._is_dirichlet_bc(btype_lo)
                        if homogeneous
                            arr[i, j, k, 1] = zero(FT)
                            arr[i, j, k, 2] = zero(FT)
                            arr[i, j, k, 3] = zero(FT)
                        elseif btype_lo == LP.BC_INFLOW && has_disc
                            pos = (plo[1] + i * dx[1], plo[2] + j * dx[2], is_fake_2d ? 0.0 : plo[3] + k * dx[3])
                            ed = LP._eval_disc_E_params(disc_p, pos, time_f64)
                            arr[i, j, k, 1] = FT(ed[1])
                            arr[i, j, k, 2] = FT(ed[2])
                            arr[i, j, k, 3] = FT(ed[3])
                        else
                            arr[i, j, k, 1] = fixed_lo[1]
                            arr[i, j, k, 2] = fixed_lo[2]
                            arr[i, j, k, 3] = fixed_lo[3]
                        end
                    end
                elseif pass == 2
                    if LP._is_extrap_bc(btype_lo) && coord_d < dlo_d
                        i_edge = d == 1 ? dlo_d : i; j_edge = d == 2 ? dlo_d : j; k_edge = d == 3 ? dlo_d : k
                        for c in 1:3
                            arr[i, j, k, c] = arr[i_edge, j_edge, k_edge, c]
                        end
                    end
                end
            elseif btype_hi != LP.BC_PERIODIC && coord_d >= dhi_d
                if pass == 1
                    if btype_hi == LP.BC_CONDUCTING
                        if coord_d == dhi_d
                            for c in 1:3
                                if c != d
                                    arr[i, j, k, c] = zero(FT)
                                end
                            end
                        else
                            i_mir = d == 1 ? clamp(2 * dhi_d - i, Int(arr.lo[1]), Int(arr.lo[1]) + dims[1] - 1) : i
                            j_mir = d == 2 ? clamp(2 * dhi_d - j, Int(arr.lo[2]), Int(arr.lo[2]) + dims[2] - 1) : j
                            k_mir = d == 3 ? clamp(2 * dhi_d - k, Int(arr.lo[3]), Int(arr.lo[3]) + dims[3] - 1) : k
                            for c in 1:3
                                sgn = (c != d) ? -one(FT) : one(FT)
                                arr[i, j, k, c] = sgn * arr[i_mir, j_mir, k_mir, c]
                            end
                        end
                    elseif LP._is_dirichlet_bc(btype_hi)
                        if homogeneous
                            arr[i, j, k, 1] = zero(FT)
                            arr[i, j, k, 2] = zero(FT)
                            arr[i, j, k, 3] = zero(FT)
                        elseif btype_hi == LP.BC_INFLOW && has_disc
                            pos = (plo[1] + i * dx[1], plo[2] + j * dx[2], is_fake_2d ? 0.0 : plo[3] + k * dx[3])
                            ed = LP._eval_disc_E_params(disc_p, pos, time_f64)
                            arr[i, j, k, 1] = FT(ed[1])
                            arr[i, j, k, 2] = FT(ed[2])
                            arr[i, j, k, 3] = FT(ed[3])
                        else
                            arr[i, j, k, 1] = fixed_hi[1]
                            arr[i, j, k, 2] = fixed_hi[2]
                            arr[i, j, k, 3] = fixed_hi[3]
                        end
                    end
                elseif pass == 2
                    if LP._is_extrap_bc(btype_hi) && coord_d > dhi_d
                        i_edge = d == 1 ? dhi_d : i; j_edge = d == 2 ? dhi_d : j; k_edge = d == 3 ? dhi_d : k
                        for c in 1:3
                            arr[i, j, k, c] = arr[i_edge, j_edge, k_edge, c]
                        end
                    end
                end
            end
        end
    end
end

@kernel function _apply_body_E_bc_kernel!(
        d_mf, d_ns, @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    )
    lin = @index(Global, Linear)
    if lin <= mx * my * mz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        em = @inbounds d_mf[fab_idx]
        ens = @inbounds d_ns[fab_idx]
        if tx0 < Int(em.valid_dims[1]) && ty0 < Int(em.valid_dims[2]) && tz0 < Int(em.valid_dims[3])
            i = Int(em.valid_lo[1]) + tx0
            j = Int(em.valid_lo[2]) + ty0
            k = Int(em.valid_lo[3]) + tz0
            z0 = zero(eltype(em.arr))
            @inbounds if Bit.is_body(ens.arr[i, j, k, 1])
                em.arr[i, j, k, 1] = z0
                em.arr[i, j, k, 2] = z0
                em.arr[i, j, k, 3] = z0
            end
        end
    end
end

@kernel function _apply_conducting_body_E_bc_kernel!(
        d_mf, d_ns, d_nbn,
        @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    )
    lin = @index(Global, Linear)
    if lin <= mx * my * mz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        em = @inbounds d_mf[fab_idx]
        ens = @inbounds d_ns[fab_idx]
        if tx0 < Int(em.valid_dims[1]) && ty0 < Int(em.valid_dims[2]) && tz0 < Int(em.valid_dims[3])
            i = Int(em.valid_lo[1]) + tx0
            j = Int(em.valid_lo[2]) + ty0
            k = Int(em.valid_lo[3]) + tz0
            @inbounds st = ens.arr[i, j, k, 1]
            if Bit.is_body(st)
                arr = em.arr
                z0 = zero(eltype(arr))
                if Bit.is_body_interior(st)
                    @inbounds begin
                        arr[i, j, k, 1] = z0
                        arr[i, j, k, 2] = z0
                        arr[i, j, k, 3] = z0
                    end
                else
                    nbn = @inbounds d_nbn[fab_idx].arr
                    @inbounds begin
                        nx = nbn[i, j, k, 1]
                        ny = nbn[i, j, k, 2]
                        nz = nbn[i, j, k, 3]
                    end
                    if (nx * nx + ny * ny + nz * nz) > z0
                        @inbounds begin
                            en = arr[i, j, k, 1] * nx + arr[i, j, k, 2] * ny + arr[i, j, k, 3] * nz
                            arr[i, j, k, 1] = en * nx
                            arr[i, j, k, 2] = en * ny
                            arr[i, j, k, 3] = en * nz
                        end
                    else
                        @inbounds begin
                            arr[i, j, k, 1] = z0
                            arr[i, j, k, 2] = z0
                            arr[i, j, k, 3] = z0
                        end
                    end
                end
            end
        end
    end
end

function LP._gpu_apply_node_E_bc!(
        grid::LP.PICGrid, lev::Int, node_E, bc::LP.FieldBCConfig,
        time::Float64, wave_bc, disc_bc, clamp_lev_boundary::Bool,
        ionosphere, b0, homogeneous::Bool, is_hybrid::Bool,
    )::Nothing
    geom = LP.geometry(grid, lev)
    _with_ext_stream(; sync_on_exit = true) do
        AMReX.fill_boundary!(node_E, geom)
        d_mf, fdims = _get_desc_and_fabdims(node_E)
        backend = KA.get_backend(d_mf.entries)
        fx = Int(fdims[1]); fy = Int(fdims[2]); fz = Int(fdims[3])

        if lev == 0 && !all(grid.config.is_periodic)
            if wave_bc === nothing || homogeneous
                rx_dom, ry_dom, rz_dom = grid.domain_bounds[1]
                dlo = (first(rx_dom), first(ry_dom), first(rz_dom))
                dhi = (last(rx_dom) + 1, last(ry_dom) + 1, last(rz_dom) + 1)
                max_d = grid.is_fake_2d ? 2 : 3
                plo = AMReX.prob_lo_tuple(geom)
                dx = AMReX.cell_sizes(geom)
                has_disc = !homogeneous && disc_bc !== nothing
                disc_p = has_disc ? LP._disc_field_params(disc_bc) : _DUMMY_DISC_PARAMS
                has_extrap, has_dir_cond = LP._outer_bc_passes(grid, bc)
                if has_extrap
                    for d in 1:max_d
                        grid.config.is_periodic[d] && continue
                        (LP._is_extrap_bc(bc.lo[d]) || LP._is_extrap_bc(bc.hi[d])) || continue
                        _launch_3d!(
                            _node_E_outer_axis_kernel!, backend, fx, fy, fz, d_mf.n_fabs,
                            d_mf, 2, d, dlo[d], dhi[d], bc.lo[d], bc.hi[d],
                            _FT.(bc.fixed_E_lo[d]), _FT.(bc.fixed_E_hi[d]),
                            plo, dx, grid.is_fake_2d, false, _DUMMY_DISC_PARAMS, time, homogeneous,
                            fx, fy, fz, d_mf.n_fabs,
                        )
                    end
                end
                if has_dir_cond
                    for d in 1:max_d
                        grid.config.is_periodic[d] && continue
                        (LP._is_dirichlet_or_cond_bc(bc.lo[d]) || LP._is_dirichlet_or_cond_bc(bc.hi[d])) || continue
                        _launch_3d!(
                            _node_E_outer_axis_kernel!, backend, fx, fy, fz, d_mf.n_fabs,
                            d_mf, 1, d, dlo[d], dhi[d], bc.lo[d], bc.hi[d],
                            _FT.(bc.fixed_E_lo[d]), _FT.(bc.fixed_E_hi[d]),
                            plo, dx, grid.is_fake_2d, has_disc, disc_p, time, homogeneous,
                            fx, fy, fz, d_mf.n_fabs,
                        )
                    end
                end
            else
                pinned = AMReX.pinned_multifab(node_E)
                AMReX.copy_mf_to_host!(pinned, node_E; nghost = -1, sync = true)
                LP._apply_node_E_outer_bc!(grid, geom, pinned, bc, time, wave_bc, disc_bc, homogeneous)
                AMReX.copy_mf_to_device!(node_E, pinned; nghost = -1, sync = true)
            end
        elseif lev > 0 && clamp_lev_boundary
            d_ns = _get_desc(grid.node_status[lev + 1])
            _launch_3d!(
                _lev_boundary_3c_kernel!, backend, fx, fy, fz, d_mf.n_fabs,
                d_mf, d_ns, fx, fy, fz, d_mf.n_fabs,
            )
        end

        bmode = bc.body_mode != LP.BODY_NONE ? bc.body_mode : grid.config.body_field_bc
        if grid.config.use_body
            if bmode == LP.BODY_LINETIED || (bmode == LP.BODY_INSULATING && is_hybrid)
                d_ns = _get_desc(grid.node_status[lev + 1])
                mx = Int(d_mf.max_valid_dims[1]); my = Int(d_mf.max_valid_dims[2]); mz = Int(d_mf.max_valid_dims[3])
                _launch_3d!(
                    _apply_body_E_bc_kernel!, backend, mx, my, mz, d_mf.n_fabs,
                    d_mf, d_ns, mx, my, mz, d_mf.n_fabs,
                )
                AMReX.fill_boundary!(node_E, geom)
            elseif bmode == LP.BODY_CONDUCTING && !isempty(grid.node_body_normal)
                d_ns = _get_desc(grid.node_status[lev + 1])
                d_nbn = _get_desc(grid.node_body_normal[lev + 1])
                mx = Int(d_mf.max_valid_dims[1]); my = Int(d_mf.max_valid_dims[2]); mz = Int(d_mf.max_valid_dims[3])
                _launch_3d!(
                    _apply_conducting_body_E_bc_kernel!, backend, mx, my, mz, d_mf.n_fabs,
                    d_mf, d_ns, d_nbn, mx, my, mz, d_mf.n_fabs,
                )
                AMReX.fill_boundary!(node_E, geom)
            elseif bmode == LP.BODY_IONOSPHERE
                LP._require_spherical_body(grid, "BODY_IONOSPHERE")
                if !homogeneous && ionosphere !== nothing
                    pinned = AMReX.pinned_multifab(node_E)
                    AMReX.copy_mf_to_host!(pinned, node_E; nghost = -1, sync = true)
                    LP.apply_ionosphere_E_bc!(pinned, grid, lev, ionosphere; b0 = b0)
                    AMReX.copy_mf_to_device!(node_E, pinned; nghost = -1, sync = true)
                else
                    d_ns = _get_desc(grid.node_status[lev + 1])
                    mx = Int(d_mf.max_valid_dims[1]); my = Int(d_mf.max_valid_dims[2]); mz = Int(d_mf.max_valid_dims[3])
                    _launch_3d!(
                        _apply_body_E_bc_kernel!, backend, mx, my, mz, d_mf.n_fabs,
                        d_mf, d_ns, mx, my, mz, d_mf.n_fabs,
                    )
                    AMReX.fill_boundary!(node_E, geom)
                end
            end
        end

        LP.apply_fake2d_k_clamp!(node_E, grid.is_fake_2d)
    end
    return nothing
end

@kernel function _ambipolar_E_cond_axis_kernel!(
        d_mf, @Const(d::Int), @Const(dlo_d::Int), @Const(dhi_d::Int),
        @Const(cond_lo::Bool), @Const(cond_hi::Bool),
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
            coord_d = d == 1 ? i : (d == 2 ? j : k)
            z0 = zero(eltype(em.arr))
            @inbounds if (cond_lo && coord_d == dlo_d) || (cond_hi && coord_d == dhi_d)
                em.arr[i, j, k, d] = z0
            end
        end
    end
end

function LP._gpu_apply_ambipolar_E_bc!(
        grid::LP.PICGrid, lev::Int, nE_ambi, bc::LP.FieldBCConfig,
    )::Nothing
    geom = LP.geometry(grid, lev)
    _with_ext_stream(; sync_on_exit = true) do
        AMReX.fill_boundary!(nE_ambi, geom)
        d_mf = _get_desc(nE_ambi)
        backend = KA.get_backend(d_mf.entries)
        mx = Int(d_mf.max_valid_dims[1]); my = Int(d_mf.max_valid_dims[2]); mz = Int(d_mf.max_valid_dims[3])

        if lev == 0 && !all(grid.config.is_periodic)
            rx_dom, ry_dom, rz_dom = grid.domain_bounds[1]
            dlo = (first(rx_dom), first(ry_dom), first(rz_dom))
            dhi = (last(rx_dom) + 1, last(ry_dom) + 1, last(rz_dom) + 1)
            max_d = grid.is_fake_2d ? 2 : 3
            for d in 1:max_d
                grid.config.is_periodic[d] && continue
                cond_lo = bc.lo[d] == LP.BC_CONDUCTING
                cond_hi = bc.hi[d] == LP.BC_CONDUCTING
                (cond_lo || cond_hi) || continue
                _launch_3d!(
                    _ambipolar_E_cond_axis_kernel!, backend, mx, my, mz, d_mf.n_fabs,
                    d_mf, d, dlo[d], dhi[d], cond_lo, cond_hi, mx, my, mz, d_mf.n_fabs,
                )
            end
        end

        if grid.config.use_body && (bc.body_mode != LP.BODY_NONE || grid.config.body_field_bc != LP.BODY_NONE)
            d_ns = _get_desc(grid.node_status[lev + 1])
            _launch_3d!(
                _apply_body_E_bc_kernel!, backend, mx, my, mz, d_mf.n_fabs,
                d_mf, d_ns, mx, my, mz, d_mf.n_fabs,
            )
            AMReX.fill_boundary!(nE_ambi, geom)
        end

        LP.apply_fake2d_k_clamp!(nE_ambi, grid.is_fake_2d)
    end
    return nothing
end

@kernel function _pe_zero_grad_axis_kernel!(
        d_mf, @Const(nc::Int), @Const(d::Int), @Const(dlo_d::Int), @Const(dhi_d::Int),
        @Const(fx::Int), @Const(fy::Int), @Const(fz::Int), @Const(nf::Int),
    )
    lin = @index(Global, Linear)
    if lin <= fx * fy * fz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, fx, fy, fz)
        em = @inbounds d_mf[fab_idx]
        arr = em.arr
        dims = size(arr.data)
        if tx0 < dims[1] && ty0 < dims[2] && tz0 < dims[3]
            i = Int(arr.lo[1]) + tx0
            j = Int(arr.lo[2]) + ty0
            k = Int(arr.lo[3]) + tz0
            coord_d = d == 1 ? i : (d == 2 ? j : k)
            @inbounds if coord_d < dlo_d
                ie = d == 1 ? dlo_d : i; je = d == 2 ? dlo_d : j; ke = d == 3 ? dlo_d : k
                for n in 1:nc
                    arr[i, j, k, n] = arr[ie, je, ke, n]
                end
            elseif coord_d > dhi_d
                ie = d == 1 ? dhi_d : i; je = d == 2 ? dhi_d : j; ke = d == 3 ? dhi_d : k
                for n in 1:nc
                    arr[i, j, k, n] = arr[ie, je, ke, n]
                end
            end
        end
    end
end

function LP._gpu_apply_pe_zero_gradient_bc!(grid::LP.PICGrid, lev::Int, pe_mf)::Nothing
    geom = LP.geometry(grid, lev)
    _with_ext_stream(; sync_on_exit = true) do
        AMReX.fill_boundary!(pe_mf, geom)
        if !all(grid.config.is_periodic)
            rx_dom, ry_dom, rz_dom = grid.domain_bounds[lev + 1]
            dlo = (first(rx_dom), first(ry_dom), first(rz_dom))
            dhi = (last(rx_dom), last(ry_dom), last(rz_dom))
            max_d = grid.is_fake_2d ? 2 : 3
            nc = Int(AMReX.n_comp(pe_mf))
            d_mf, fdims = _get_desc_and_fabdims(pe_mf)
            backend = KA.get_backend(d_mf.entries)
            fx = Int(fdims[1]); fy = Int(fdims[2]); fz = Int(fdims[3])
            for d in 1:max_d
                grid.config.is_periodic[d] && continue
                _launch_3d!(
                    _pe_zero_grad_axis_kernel!, backend, fx, fy, fz, d_mf.n_fabs,
                    d_mf, nc, d, dlo[d], dhi[d], fx, fy, fz, d_mf.n_fabs,
                )
            end
            AMReX.fill_boundary!(pe_mf, geom)
        end
        LP.apply_fake2d_k_clamp!(pe_mf, grid.is_fake_2d)
    end
    return nothing
end

@kernel function _fold_wall_face_kernel!(
        d_mf, @Const(nc::Int), @Const(d::Int), @Const(face_idx::Int),
        @Const(g_idx::Int), @Const(in_idx::Int), @Const(is_lo::Bool),
        @Const(is_ref::Bool), @Const(is_vector::Bool), @Const(zero_normal::Bool),
        @Const(fx::Int), @Const(fy::Int), @Const(fz::Int), @Const(nf::Int),
    )
    lin = @index(Global, Linear)
    if lin <= fx * fy * fz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, fx, fy, fz)
        em = @inbounds d_mf[fab_idx]
        arr = em.arr
        dims = size(arr.data)
        if tx0 < dims[1] && ty0 < dims[2] && tz0 < dims[3]
            vlo_d = Int(em.valid_lo[d])
            vhi_d = vlo_d + Int(em.valid_dims[d]) - 1
            if (is_lo && vlo_d == face_idx) || (!is_lo && vhi_d == face_idx)
                i = Int(arr.lo[1]) + tx0
                j = Int(arr.lo[2]) + ty0
                k = Int(arr.lo[3]) + tz0
                coord_d = d == 1 ? i : (d == 2 ? j : k)
                if coord_d == face_idx
                    ig = d == 1 ? g_idx : i; jg = d == 2 ? g_idx : j; kg = d == 3 ? g_idx : k
                    ii = d == 1 ? in_idx : i; ji = d == 2 ? in_idx : j; ki = d == 3 ? in_idx : k
                    FT = eltype(arr)
                    z0 = zero(FT)
                    two_t = FT(2)
                    @inbounds for n in 1:nc
                        is_odd = is_ref && zero_normal && LP._is_odd_wall_comp(n, d, nc, is_vector)
                        if is_odd
                            arr[i, j, k, n] = z0
                        else
                            arr[i, j, k, n] *= two_t
                        end
                        if is_ref
                            gval = arr[ig, jg, kg, n]
                            arr[ii, ji, ki, n] += is_odd ? -gval : gval
                        end
                        arr[ig, jg, kg, n] = z0
                    end
                end
            end
        end
    end
end

function LP._gpu_fold_wall_ghost_nodes!(
        grid::LP.PICGrid, lev::Int, node_mf, pbc::LP.ParticleBCConfig, is_vector::Bool,
        zero_normal::Bool = true,
    )::Nothing
    (all(grid.config.is_periodic) || Int(AMReX.n_grow(node_mf)) == 0) && return nothing
    rx_dom, ry_dom, rz_dom = grid.domain_bounds[lev + 1]
    dlo = (first(rx_dom), first(ry_dom), first(rz_dom))
    dhi = (last(rx_dom) + 1, last(ry_dom) + 1, last(rz_dom) + 1)
    max_d = grid.is_fake_2d ? 2 : 3
    nc = Int(AMReX.n_comp(node_mf))
    _with_ext_stream(; sync_on_exit = true) do
        d_mf, fdims = _get_desc_and_fabdims(node_mf)
        backend = KA.get_backend(d_mf.entries)
        fx = Int(fdims[1]); fy = Int(fdims[2]); fz = Int(fdims[3])
        for d in 1:max_d
            grid.config.is_periodic[d] && continue
            btype_lo = pbc.lo[d]
            if LP._is_uncoupled_wall_pbc(btype_lo)
                _launch_3d!(
                    _fold_wall_face_kernel!, backend, fx, fy, fz, d_mf.n_fabs,
                    d_mf, nc, d, dlo[d], dlo[d] - 1, dlo[d] + 1, true,
                    (btype_lo == LP.PBC_REFLECT), is_vector, zero_normal, fx, fy, fz, d_mf.n_fabs,
                )
            end
            btype_hi = pbc.hi[d]
            if LP._is_uncoupled_wall_pbc(btype_hi)
                _launch_3d!(
                    _fold_wall_face_kernel!, backend, fx, fy, fz, d_mf.n_fabs,
                    d_mf, nc, d, dhi[d], dhi[d] + 1, dhi[d] - 1, false,
                    (btype_hi == LP.PBC_REFLECT), is_vector, zero_normal, fx, fy, fz, d_mf.n_fabs,
                )
            end
        end
    end
    return nothing
end

@kernel function _apply_mass_matrix_mirror_kernel!(
        d_mf, @Const(n_blocks::Int), @Const(d::Int), @Const(face_idx::Int),
        @Const(g_idx::Int), @Const(is_lo::Bool), @Const(is_ref::Bool),
        @Const(fx::Int), @Const(fy::Int), @Const(fz::Int), @Const(nf::Int),
    )
    lin = @index(Global, Linear)
    if lin <= fx * fy * fz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, fx, fy, fz)
        em = @inbounds d_mf[fab_idx]
        arr = em.arr
        dims = size(arr.data)
        if tx0 < dims[1] && ty0 < dims[2] && tz0 < dims[3]
            vlo_d = Int(em.valid_lo[d])
            vhi_d = vlo_d + Int(em.valid_dims[d]) - 1
            if (is_lo && vlo_d == face_idx) || (!is_lo && vhi_d == face_idx)
                i = Int(arr.lo[1]) + tx0
                j = Int(arr.lo[2]) + ty0
                k = Int(arr.lo[3]) + tz0
                coord_d = d == 1 ? i : (d == 2 ? j : k)
                if coord_d == face_idx
                    ig = d == 1 ? g_idx : i; jg = d == 2 ? g_idx : j; kg = d == 3 ? g_idx : k
                    FT = eltype(arr)
                    z0 = zero(FT)
                    two_t = FT(2)
                    @inbounds for b in 0:(n_blocks - 1), col in 1:3, row in 1:3
                        comp = 9 * b + 3 * (col - 1) + row
                        coef = (is_ref && row == d) ? z0 : two_t
                        arr[i, j, k, comp] *= coef
                        arr[ig, jg, kg, comp] = z0
                    end
                end
            end
        end
    end
end

function LP._gpu_apply_mass_matrix_mirror!(
        grid::LP.PICGrid, lev::Int, mm_mf, pbc::LP.ParticleBCConfig, zero_normal::Bool,
    )::Nothing
    (all(grid.config.is_periodic) || Int(AMReX.n_grow(mm_mf)) == 0) && return nothing
    rx_dom, ry_dom, rz_dom = grid.domain_bounds[lev + 1]
    dlo = (first(rx_dom), first(ry_dom), first(rz_dom))
    dhi = (last(rx_dom) + 1, last(ry_dom) + 1, last(rz_dom) + 1)
    max_d = grid.is_fake_2d ? 2 : 3
    n_blocks = Int(AMReX.n_comp(mm_mf)) ÷ 9
    _with_ext_stream(; sync_on_exit = true) do
        d_mf, fdims = _get_desc_and_fabdims(mm_mf)
        backend = KA.get_backend(d_mf.entries)
        fx = Int(fdims[1]); fy = Int(fdims[2]); fz = Int(fdims[3])
        for d in 1:max_d
            grid.config.is_periodic[d] && continue
            btype_lo = pbc.lo[d]
            if LP._is_uncoupled_wall_pbc(btype_lo)
                _launch_3d!(
                    _apply_mass_matrix_mirror_kernel!, backend, fx, fy, fz, d_mf.n_fabs,
                    d_mf, n_blocks, d, dlo[d], dlo[d] - 1, true,
                    (zero_normal && btype_lo == LP.PBC_REFLECT), fx, fy, fz, d_mf.n_fabs,
                )
            end
            btype_hi = pbc.hi[d]
            if LP._is_uncoupled_wall_pbc(btype_hi)
                _launch_3d!(
                    _apply_mass_matrix_mirror_kernel!, backend, fx, fy, fz, d_mf.n_fabs,
                    d_mf, n_blocks, d, dhi[d], dhi[d] + 1, false,
                    (zero_normal && btype_hi == LP.PBC_REFLECT), fx, fy, fz, d_mf.n_fabs,
                )
            end
        end
    end
    return nothing
end

@kernel function _absorb_layer_kernel!(
        d_mf, @Const(off::FT), @Const(ref_val::NTuple{3, FT}),
        @Const(plo::NTuple{3, FT}), @Const(phi::NTuple{3, FT}), @Const(dx::NTuple{3, FT}),
        @Const(bc::LP.FieldBCConfig), @Const(cfg::LP.AbsorbLayerConfig),
        @Const(dt::FT), @Const(is_fake_2d::Bool),
        @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    ) where {FT <: AbstractFloat}
    lin = @index(Global, Linear)
    if lin <= mx * my * mz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        em = @inbounds d_mf[fab_idx]
        if tx0 < Int(em.valid_dims[1]) && ty0 < Int(em.valid_dims[2]) && tz0 < Int(em.valid_dims[3])
            i = Int(em.valid_lo[1]) + tx0
            j = Int(em.valid_lo[2]) + ty0
            k = Int(em.valid_lo[3]) + tz0
            pos = (plo[1] + (i + off) * dx[1], plo[2] + (j + off) * dx[2], is_fake_2d ? zero(FT) : plo[3] + (k + off) * dx[3])
            sig = LP._absorb_sigma(pos, plo, phi, bc, cfg, is_fake_2d)
            if sig > zero(FT)
                fac = exp(-sig * dt)
                arr = em.arr
                @inbounds begin
                    arr[i, j, k, 1] = ref_val[1] + (arr[i, j, k, 1] - ref_val[1]) * fac
                    arr[i, j, k, 2] = ref_val[2] + (arr[i, j, k, 2] - ref_val[2]) * fac
                    arr[i, j, k, 3] = ref_val[3] + (arr[i, j, k, 3] - ref_val[3]) * fac
                end
            end
        end
    end
end

function LP._gpu_apply_absorbing_layer!(
        grid::LP.PICGrid, lev::Int, center_B, node_E,
        bc::LP.FieldBCConfig, cfg::LP.AbsorbLayerConfig, dt::Float64,
    )::Nothing
    cfg.sigma_max <= 0.0 && return nothing
    plo = LP.prob_lo(grid, lev)
    phi = LP.prob_hi(grid, lev)
    dx = LP.cell_size(grid, lev)
    is_fake_2d = grid.is_fake_2d
    _with_ext_stream(; sync_on_exit = true) do
        d_b = _get_desc(center_B)
        d_e = _get_desc(node_E)
        backend = KA.get_backend(d_b.entries)
        mx = Int(d_b.max_valid_dims[1]); my = Int(d_b.max_valid_dims[2]); mz = Int(d_b.max_valid_dims[3])
        _launch_3d!(
            _absorb_layer_kernel!, backend, mx, my, mz, d_b.n_fabs,
            d_b, _FT(0.5), _FT.(cfg.B_ref), _FT.(plo), _FT.(phi), _FT.(dx), bc, cfg, _FT(dt), is_fake_2d, mx, my, mz, d_b.n_fabs,
        )
        mxe = Int(d_e.max_valid_dims[1]); mye = Int(d_e.max_valid_dims[2]); mze = Int(d_e.max_valid_dims[3])
        _launch_3d!(
            _absorb_layer_kernel!, backend, mxe, mye, mze, d_e.n_fabs,
            d_e, zero(_FT), _FT.(cfg.E_ref), _FT.(plo), _FT.(phi), _FT.(dx), bc, cfg, _FT(dt), is_fake_2d, mxe, mye, mze, d_e.n_fabs,
        )
    end
    return nothing
end

@kernel function _silver_muller_old_face_kernel!(
        d_e, d_b, d_eo, @Const(d::Int), @Const(s::FT),
        @Const(idx_f::Int), @Const(icell::Int),
        @Const(drx::UnitRange{Int}), @Const(dry::UnitRange{Int}), @Const(drz::UnitRange{Int}),
        @Const(c_old::FT), @Const(c_b::FT), @Const(is_fake_2d::Bool),
        @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    ) where {FT <: AbstractFloat}
    lin = @index(Global, Linear)
    if lin <= mx * my * mz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        ee = @inbounds d_e[fab_idx]
        if tx0 < Int(ee.valid_dims[1]) && ty0 < Int(ee.valid_dims[2]) && tz0 < Int(ee.valid_dims[3])
            i = Int(ee.valid_lo[1]) + tx0
            j = Int(ee.valid_lo[2]) + ty0
            k = Int(ee.valid_lo[3]) + tz0
            coord_d = d == 1 ? i : (d == 2 ? j : k)
            if coord_d == idx_f
                eo_arr = @inbounds d_eo[fab_idx].arr
                b_arr = @inbounds d_b[fab_idx].arr
                e_arr = ee.arr
                @inbounds LP._apply_silver_muller_face_node!(
                    e_arr, b_arr, i, j, k, d, s, icell, drx, dry, drz,
                    eo_arr[i, j, k, 1], eo_arr[i, j, k, 2], eo_arr[i, j, k, 3],
                    c_old, c_b, is_fake_2d,
                )
            end
        end
    end
end

function LP._gpu_apply_silver_muller_bc_old!(
        grid::LP.PICGrid, lev::Int, center_B, node_E, node_E_old,
        bc::LP.FieldBCConfig, dt::Float64, c::Float64,
    )::Nothing
    lev == 0 || return nothing
    has_sm = any(==(LP.BC_SILVER_MULLER), bc.lo) || any(==(LP.BC_SILVER_MULLER), bc.hi)
    has_sm || return nothing
    is_fake_2d = grid.is_fake_2d
    max_d = is_fake_2d ? 2 : 3
    drx, dry, drz = grid.domain_bounds[1]
    dlo = (first(drx), first(dry), first(drz))
    dhi = (last(drx) + 1, last(dry) + 1, last(drz) + 1)
    inv_dx = LP.inv_cell_size(grid, 0)
    _with_ext_stream(; sync_on_exit = true) do
        d_e = _get_desc(node_E); d_b = _get_desc(center_B); d_eo = _get_desc(node_E_old)
        backend = KA.get_backend(d_e.entries)
        mx = Int(d_e.max_valid_dims[1]); my = Int(d_e.max_valid_dims[2]); mz = Int(d_e.max_valid_dims[3])
        for d in 1:max_d
            grid.config.is_periodic[d] && continue
            alpha = c * dt * inv_dx[d]
            c_old = (1.0 - alpha) / (1.0 + alpha)
            c_b = 2.0 * alpha / (1.0 + alpha)
            if bc.lo[d] == LP.BC_SILVER_MULLER
                idx_f = dlo[d]
                _launch_3d!(
                    _silver_muller_old_face_kernel!, backend, mx, my, mz, d_e.n_fabs,
                    d_e, d_b, d_eo, d, -one(_FT), idx_f, idx_f, drx, dry, drz, _FT(c_old), _FT(c_b), is_fake_2d,
                    mx, my, mz, d_e.n_fabs,
                )
            end
            if bc.hi[d] == LP.BC_SILVER_MULLER
                idx_f = dhi[d]
                icell = last((d == 1 ? drx : (d == 2 ? dry : drz)))
                _launch_3d!(
                    _silver_muller_old_face_kernel!, backend, mx, my, mz, d_e.n_fabs,
                    d_e, d_b, d_eo, d, one(_FT), idx_f, icell, drx, dry, drz, _FT(c_old), _FT(c_b), is_fake_2d,
                    mx, my, mz, d_e.n_fabs,
                )
            end
        end
        LP.apply_node_E_bc!(grid, lev, node_E, bc; clamp_lev_boundary = true)
    end
    return nothing
end

@kernel function _silver_muller_rhs_face_kernel!(
        d_e, d_b, d_cb, d_j, @Const(d::Int), @Const(s::FT),
        @Const(idx_f::Int), @Const(icell::Int),
        @Const(drx::UnitRange{Int}), @Const(dry::UnitRange{Int}), @Const(drz::UnitRange{Int}),
        @Const(dt::FT), @Const(four_pi_dt::FT), @Const(c_old::FT), @Const(c_b::FT),
        @Const(is_fake_2d::Bool), @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    ) where {FT <: AbstractFloat}
    lin = @index(Global, Linear)
    if lin <= mx * my * mz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        ee = @inbounds d_e[fab_idx]
        if tx0 < Int(ee.valid_dims[1]) && ty0 < Int(ee.valid_dims[2]) && tz0 < Int(ee.valid_dims[3])
            i = Int(ee.valid_lo[1]) + tx0
            j = Int(ee.valid_lo[2]) + ty0
            k = Int(ee.valid_lo[3]) + tz0
            coord_d = d == 1 ? i : (d == 2 ? j : k)
            if coord_d == idx_f
                e_arr = ee.arr
                b_arr = @inbounds d_b[fab_idx].arr
                cb_arr = @inbounds d_cb[fab_idx].arr
                j_arr = @inbounds d_j[fab_idx].arr
                @inbounds begin
                    eo1 = e_arr[i, j, k, 1] - dt * cb_arr[i, j, k, 1] + four_pi_dt * j_arr[i, j, k, 1]
                    eo2 = e_arr[i, j, k, 2] - dt * cb_arr[i, j, k, 2] + four_pi_dt * j_arr[i, j, k, 2]
                    eo3 = e_arr[i, j, k, 3] - dt * cb_arr[i, j, k, 3] + four_pi_dt * j_arr[i, j, k, 3]
                    LP._apply_silver_muller_face_node!(
                        e_arr, b_arr, i, j, k, d, s, icell, drx, dry, drz,
                        eo1, eo2, eo3, c_old, c_b, is_fake_2d,
                    )
                end
            end
        end
    end
end

function LP._gpu_apply_silver_muller_bc_rhs!(
        grid::LP.PICGrid, lev::Int, center_B, node_E, node_curl_B, node_J,
        bc::LP.FieldBCConfig, dt::Float64, c::Float64,
    )::Nothing
    lev == 0 || return nothing
    has_sm = any(==(LP.BC_SILVER_MULLER), bc.lo) || any(==(LP.BC_SILVER_MULLER), bc.hi)
    has_sm || return nothing
    is_fake_2d = grid.is_fake_2d
    max_d = is_fake_2d ? 2 : 3
    drx, dry, drz = grid.domain_bounds[1]
    dlo = (first(drx), first(dry), first(drz))
    dhi = (last(drx) + 1, last(dry) + 1, last(drz) + 1)
    inv_dx = LP.inv_cell_size(grid, 0)
    four_pi_dt = 4.0 * π * dt
    _with_ext_stream(; sync_on_exit = true) do
        d_e = _get_desc(node_E); d_b = _get_desc(center_B)
        d_cb = _get_desc(node_curl_B); d_j = _get_desc(node_J)
        backend = KA.get_backend(d_e.entries)
        mx = Int(d_e.max_valid_dims[1]); my = Int(d_e.max_valid_dims[2]); mz = Int(d_e.max_valid_dims[3])
        for d in 1:max_d
            grid.config.is_periodic[d] && continue
            alpha = c * dt * inv_dx[d]
            c_old = (1.0 - alpha) / (1.0 + alpha)
            c_b = 2.0 * alpha / (1.0 + alpha)
            if bc.lo[d] == LP.BC_SILVER_MULLER
                idx_f = dlo[d]
                _launch_3d!(
                    _silver_muller_rhs_face_kernel!, backend, mx, my, mz, d_e.n_fabs,
                    d_e, d_b, d_cb, d_j, d, -one(_FT), idx_f, idx_f, drx, dry, drz,
                    _FT(dt), _FT(four_pi_dt), _FT(c_old), _FT(c_b), is_fake_2d, mx, my, mz, d_e.n_fabs,
                )
            end
            if bc.hi[d] == LP.BC_SILVER_MULLER
                idx_f = dhi[d]
                icell = last((d == 1 ? drx : (d == 2 ? dry : drz)))
                _launch_3d!(
                    _silver_muller_rhs_face_kernel!, backend, mx, my, mz, d_e.n_fabs,
                    d_e, d_b, d_cb, d_j, d, one(_FT), idx_f, icell, drx, dry, drz,
                    _FT(dt), _FT(four_pi_dt), _FT(c_old), _FT(c_b), is_fake_2d, mx, my, mz, d_e.n_fabs,
                )
            end
        end
        LP.apply_node_E_bc!(grid, lev, node_E, bc; clamp_lev_boundary = true)
    end
    return nothing
end

@kernel function _cpml_curl_E_kernel!(
        d_n, d_c, d_p,
        @Const(plo::NTuple{3, FT}), @Const(phi::NTuple{3, FT}),
        @Const(lev_plo::NTuple{3, FT}), @Const(dx_lev::NTuple{3, FT}),
        @Const(idx::FT), @Const(idy::FT), @Const(idz::FT),
        @Const(cfg::LP.CPMLConfig), @Const(dt::FT), @Const(is_fake_2d::Bool),
        @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    ) where {FT <: AbstractFloat}
    lin = @index(Global, Linear)
    if lin <= mx * my * mz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        ec = @inbounds d_c[fab_idx]
        if tx0 < Int(ec.valid_dims[1]) && ty0 < Int(ec.valid_dims[2]) && tz0 < Int(ec.valid_dims[3])
            i = Int(ec.valid_lo[1]) + tx0
            j = Int(ec.valid_lo[2]) + ty0
            k = Int(ec.valid_lo[3]) + tz0
            n_arr = @inbounds d_n[fab_idx].arr
            p_arr = @inbounds d_p[fab_idx].arr
            c_arr = ec.arr
            half = FT(0.5)
            qtr = FT(0.25)
            one_t = one(FT)
            xc = lev_plo[1] + (i + half) * dx_lev[1]
            yc = lev_plo[2] + (j + half) * dx_lev[2]
            ikx, bx, cx_m = LP._cpml_axis_coeffs(xc, plo[1], phi[1], dx_lev[1], cfg.n_cells_lo[1], cfg.n_cells_hi[1], cfg, dt)
            iky, by, cy_m = LP._cpml_axis_coeffs(yc, plo[2], phi[2], dx_lev[2], cfg.n_cells_lo[2], cfg.n_cells_hi[2], cfg, dt)
            @inbounds if is_fake_2d
                cx = half * idx; cy = half * idy
                if bx != one_t || ikx != one_t
                    dEy_dx = cx * (n_arr[i + 1, j, 0, 2] + n_arr[i + 1, j + 1, 0, 2] - n_arr[i, j, 0, 2] - n_arr[i, j + 1, 0, 2])
                    dEz_dx = cx * (n_arr[i + 1, j, 0, 3] + n_arr[i + 1, j + 1, 0, 3] - n_arr[i, j, 0, 3] - n_arr[i, j + 1, 0, 3])
                    p3 = bx * p_arr[i, j, k, 3] + cx_m * dEy_dx
                    p5 = bx * p_arr[i, j, k, 5] + cx_m * dEz_dx
                    p_arr[i, j, k, 3] = p3; p_arr[i, j, k, 5] = p5
                    c_arr[i, j, k, 2] -= (ikx - one_t) * dEz_dx + p5
                    c_arr[i, j, k, 3] += (ikx - one_t) * dEy_dx + p3
                end
                if by != one_t || iky != one_t
                    dEx_dy = cy * (n_arr[i, j + 1, 0, 1] + n_arr[i + 1, j + 1, 0, 1] - n_arr[i, j, 0, 1] - n_arr[i + 1, j, 0, 1])
                    dEz_dy = cy * (n_arr[i, j + 1, 0, 3] + n_arr[i + 1, j + 1, 0, 3] - n_arr[i, j, 0, 3] - n_arr[i + 1, j, 0, 3])
                    p1 = by * p_arr[i, j, k, 1] + cy_m * dEx_dy
                    p6 = by * p_arr[i, j, k, 6] + cy_m * dEz_dy
                    p_arr[i, j, k, 1] = p1; p_arr[i, j, k, 6] = p6
                    c_arr[i, j, k, 1] += (iky - one_t) * dEz_dy + p6
                    c_arr[i, j, k, 3] -= (iky - one_t) * dEx_dy + p1
                end
            else
                zc = lev_plo[3] + (k + half) * dx_lev[3]
                ikz, bz, cz_m = LP._cpml_axis_coeffs(zc, plo[3], phi[3], dx_lev[3], cfg.n_cells_lo[3], cfg.n_cells_hi[3], cfg, dt)
                cx = qtr * idx; cy = qtr * idy; cz = qtr * idz
                if bx != one_t || ikx != one_t
                    dEy_dx = cx * (
                        (n_arr[i + 1, j, k, 2] + n_arr[i + 1, j + 1, k, 2] + n_arr[i + 1, j, k + 1, 2] + n_arr[i + 1, j + 1, k + 1, 2]) -
                            (n_arr[i, j, k, 2] + n_arr[i, j + 1, k, 2] + n_arr[i, j, k + 1, 2] + n_arr[i, j + 1, k + 1, 2])
                    )
                    dEz_dx = cx * (
                        (n_arr[i + 1, j, k, 3] + n_arr[i + 1, j + 1, k, 3] + n_arr[i + 1, j, k + 1, 3] + n_arr[i + 1, j + 1, k + 1, 3]) -
                            (n_arr[i, j, k, 3] + n_arr[i, j + 1, k, 3] + n_arr[i, j, k + 1, 3] + n_arr[i, j + 1, k + 1, 3])
                    )
                    p3 = bx * p_arr[i, j, k, 3] + cx_m * dEy_dx
                    p5 = bx * p_arr[i, j, k, 5] + cx_m * dEz_dx
                    p_arr[i, j, k, 3] = p3; p_arr[i, j, k, 5] = p5
                    c_arr[i, j, k, 2] -= (ikx - one_t) * dEz_dx + p5
                    c_arr[i, j, k, 3] += (ikx - one_t) * dEy_dx + p3
                end
                if by != one_t || iky != one_t
                    dEx_dy = cy * (
                        (n_arr[i, j + 1, k, 1] + n_arr[i + 1, j + 1, k, 1] + n_arr[i, j + 1, k + 1, 1] + n_arr[i + 1, j + 1, k + 1, 1]) -
                            (n_arr[i, j, k, 1] + n_arr[i + 1, j, k, 1] + n_arr[i, j, k + 1, 1] + n_arr[i + 1, j, k + 1, 1])
                    )
                    dEz_dy = cy * (
                        (n_arr[i, j + 1, k, 3] + n_arr[i + 1, j + 1, k, 3] + n_arr[i, j + 1, k + 1, 3] + n_arr[i + 1, j + 1, k + 1, 3]) -
                            (n_arr[i, j, k, 3] + n_arr[i + 1, j, k, 3] + n_arr[i, j, k + 1, 3] + n_arr[i + 1, j, k + 1, 3])
                    )
                    p1 = by * p_arr[i, j, k, 1] + cy_m * dEx_dy
                    p6 = by * p_arr[i, j, k, 6] + cy_m * dEz_dy
                    p_arr[i, j, k, 1] = p1; p_arr[i, j, k, 6] = p6
                    c_arr[i, j, k, 1] += (iky - one_t) * dEz_dy + p6
                    c_arr[i, j, k, 3] -= (iky - one_t) * dEx_dy + p1
                end
                if bz != one_t || ikz != one_t
                    dEx_dz = cz * (
                        (n_arr[i, j, k + 1, 1] + n_arr[i + 1, j, k + 1, 1] + n_arr[i, j + 1, k + 1, 1] + n_arr[i + 1, j + 1, k + 1, 1]) -
                            (n_arr[i, j, k, 1] + n_arr[i + 1, j, k, 1] + n_arr[i, j + 1, k, 1] + n_arr[i + 1, j + 1, k, 1])
                    )
                    dEy_dz = cz * (
                        (n_arr[i, j, k + 1, 2] + n_arr[i + 1, j, k + 1, 2] + n_arr[i, j + 1, k + 1, 2] + n_arr[i + 1, j + 1, k + 1, 2]) -
                            (n_arr[i, j, k, 2] + n_arr[i + 1, j, k, 2] + n_arr[i, j + 1, k, 2] + n_arr[i + 1, j + 1, k, 2])
                    )
                    p2 = bz * p_arr[i, j, k, 2] + cz_m * dEx_dz
                    p4 = bz * p_arr[i, j, k, 4] + cz_m * dEy_dz
                    p_arr[i, j, k, 2] = p2; p_arr[i, j, k, 4] = p4
                    c_arr[i, j, k, 1] -= (ikz - one_t) * dEy_dz + p4
                    c_arr[i, j, k, 2] += (ikz - one_t) * dEx_dz + p2
                end
            end
        end
    end
end

function LP._gpu_apply_cpml_curl_E!(
        cpml::LP.CPMLState, grid::LP.PICGrid, lev::Int,
        node_E, center_curl_E, dt::Float64,
    )::Nothing
    cfg = cpml.cfg
    (any(>(0), cfg.n_cells_lo) || any(>(0), cfg.n_cells_hi)) || return nothing
    plo = LP.prob_lo(grid, 0); phi = LP.prob_hi(grid, 0)
    dx_lev = LP.cell_size(grid, lev)
    idx, idy, idz = LP.inv_cell_size(grid, lev)
    lev_plo = LP.prob_lo(grid, lev)
    _with_ext_stream(; sync_on_exit = true) do
        d_n = _get_desc(node_E); d_c = _get_desc(center_curl_E); d_p = _get_desc(cpml.psi_E[lev + 1])
        backend = KA.get_backend(d_c.entries)
        mx = Int(d_c.max_valid_dims[1]); my = Int(d_c.max_valid_dims[2]); mz = Int(d_c.max_valid_dims[3])
        _launch_3d!(
            _cpml_curl_E_kernel!, backend, mx, my, mz, d_c.n_fabs,
            d_n, d_c, d_p, _FT.(plo), _FT.(phi), _FT.(lev_plo), _FT.(dx_lev),
            _FT(idx), _FT(idy), _FT(idz), cfg, _FT(dt), grid.is_fake_2d,
            mx, my, mz, d_c.n_fabs,
        )
    end
    return nothing
end

@kernel function _cpml_curl_B_kernel!(
        d_b, d_n, d_p,
        @Const(plo::NTuple{3, FT}), @Const(phi::NTuple{3, FT}),
        @Const(lev_plo::NTuple{3, FT}), @Const(dx_lev::NTuple{3, FT}),
        @Const(idx::FT), @Const(idy::FT), @Const(idz::FT),
        @Const(cfg::LP.CPMLConfig), @Const(dt::FT), @Const(is_fake_2d::Bool),
        @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    ) where {FT <: AbstractFloat}
    lin = @index(Global, Linear)
    if lin <= mx * my * mz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        en = @inbounds d_n[fab_idx]
        if tx0 < Int(en.valid_dims[1]) && ty0 < Int(en.valid_dims[2]) && tz0 < Int(en.valid_dims[3])
            i = Int(en.valid_lo[1]) + tx0
            j = Int(en.valid_lo[2]) + ty0
            k = Int(en.valid_lo[3]) + tz0
            b_arr = @inbounds d_b[fab_idx].arr
            p_arr = @inbounds d_p[fab_idx].arr
            n_arr = en.arr
            half = FT(0.5)
            qtr = FT(0.25)
            one_t = one(FT)
            xn = lev_plo[1] + i * dx_lev[1]
            yn = lev_plo[2] + j * dx_lev[2]
            ikx, bx, cx_m = LP._cpml_axis_coeffs(xn, plo[1], phi[1], dx_lev[1], cfg.n_cells_lo[1], cfg.n_cells_hi[1], cfg, dt)
            iky, by, cy_m = LP._cpml_axis_coeffs(yn, plo[2], phi[2], dx_lev[2], cfg.n_cells_lo[2], cfg.n_cells_hi[2], cfg, dt)
            @inbounds if is_fake_2d
                cx = half * idx; cy = half * idy
                if bx != one_t || ikx != one_t
                    dBy_dx = cx * (b_arr[i, j, 0, 2] + b_arr[i, j - 1, 0, 2] - b_arr[i - 1, j, 0, 2] - b_arr[i - 1, j - 1, 0, 2])
                    dBz_dx = cx * (b_arr[i, j, 0, 3] + b_arr[i, j - 1, 0, 3] - b_arr[i - 1, j, 0, 3] - b_arr[i - 1, j - 1, 0, 3])
                    p3 = bx * p_arr[i, j, k, 3] + cx_m * dBy_dx
                    p5 = bx * p_arr[i, j, k, 5] + cx_m * dBz_dx
                    p_arr[i, j, k, 3] = p3; p_arr[i, j, k, 5] = p5
                    n_arr[i, j, k, 2] -= (ikx - one_t) * dBz_dx + p5
                    n_arr[i, j, k, 3] += (ikx - one_t) * dBy_dx + p3
                end
                if by != one_t || iky != one_t
                    dBx_dy = cy * (b_arr[i, j, 0, 1] + b_arr[i - 1, j, 0, 1] - b_arr[i, j - 1, 0, 1] - b_arr[i - 1, j - 1, 0, 1])
                    dBz_dy = cy * (b_arr[i, j, 0, 3] + b_arr[i - 1, j, 0, 3] - b_arr[i, j - 1, 0, 3] - b_arr[i - 1, j - 1, 0, 3])
                    p1 = by * p_arr[i, j, k, 1] + cy_m * dBx_dy
                    p6 = by * p_arr[i, j, k, 6] + cy_m * dBz_dy
                    p_arr[i, j, k, 1] = p1; p_arr[i, j, k, 6] = p6
                    n_arr[i, j, k, 1] += (iky - one_t) * dBz_dy + p6
                    n_arr[i, j, k, 3] -= (iky - one_t) * dBx_dy + p1
                end
            else
                zn = lev_plo[3] + k * dx_lev[3]
                ikz, bz, cz_m = LP._cpml_axis_coeffs(zn, plo[3], phi[3], dx_lev[3], cfg.n_cells_lo[3], cfg.n_cells_hi[3], cfg, dt)
                cx = qtr * idx; cy = qtr * idy; cz = qtr * idz
                if bx != one_t || ikx != one_t
                    dBy_dx = cx * (
                        (b_arr[i, j, k, 2] + b_arr[i, j - 1, k, 2] + b_arr[i, j, k - 1, 2] + b_arr[i, j - 1, k - 1, 2]) -
                            (b_arr[i - 1, j, k, 2] + b_arr[i - 1, j - 1, k, 2] + b_arr[i - 1, j, k - 1, 2] + b_arr[i - 1, j - 1, k - 1, 2])
                    )
                    dBz_dx = cx * (
                        (b_arr[i, j, k, 3] + b_arr[i, j - 1, k, 3] + b_arr[i, j, k - 1, 3] + b_arr[i, j - 1, k - 1, 3]) -
                            (b_arr[i - 1, j, k, 3] + b_arr[i - 1, j - 1, k, 3] + b_arr[i - 1, j, k - 1, 3] + b_arr[i - 1, j - 1, k - 1, 3])
                    )
                    p3 = bx * p_arr[i, j, k, 3] + cx_m * dBy_dx
                    p5 = bx * p_arr[i, j, k, 5] + cx_m * dBz_dx
                    p_arr[i, j, k, 3] = p3; p_arr[i, j, k, 5] = p5
                    n_arr[i, j, k, 2] -= (ikx - one_t) * dBz_dx + p5
                    n_arr[i, j, k, 3] += (ikx - one_t) * dBy_dx + p3
                end
                if by != one_t || iky != one_t
                    dBx_dy = cy * (
                        (b_arr[i, j, k, 1] + b_arr[i - 1, j, k, 1] + b_arr[i, j, k - 1, 1] + b_arr[i - 1, j, k - 1, 1]) -
                            (b_arr[i, j - 1, k, 1] + b_arr[i - 1, j - 1, k, 1] + b_arr[i, j - 1, k - 1, 1] + b_arr[i - 1, j - 1, k - 1, 1])
                    )
                    dBz_dy = cy * (
                        (b_arr[i, j, k, 3] + b_arr[i - 1, j, k, 3] + b_arr[i, j, k - 1, 3] + b_arr[i - 1, j, k - 1, 3]) -
                            (b_arr[i, j - 1, k, 3] + b_arr[i - 1, j - 1, k, 3] + b_arr[i, j - 1, k - 1, 3] + b_arr[i - 1, j - 1, k - 1, 3])
                    )
                    p1 = by * p_arr[i, j, k, 1] + cy_m * dBx_dy
                    p6 = by * p_arr[i, j, k, 6] + cy_m * dBz_dy
                    p_arr[i, j, k, 1] = p1; p_arr[i, j, k, 6] = p6
                    n_arr[i, j, k, 1] += (iky - one_t) * dBz_dy + p6
                    n_arr[i, j, k, 3] -= (iky - one_t) * dBx_dy + p1
                end
                if bz != one_t || ikz != one_t
                    dBx_dz = cz * (
                        (b_arr[i, j, k, 1] + b_arr[i - 1, j, k, 1] + b_arr[i, j - 1, k, 1] + b_arr[i - 1, j - 1, k, 1]) -
                            (b_arr[i, j, k - 1, 1] + b_arr[i - 1, j, k - 1, 1] + b_arr[i, j - 1, k - 1, 1] + b_arr[i - 1, j - 1, k - 1, 1])
                    )
                    dBy_dz = cz * (
                        (b_arr[i, j, k, 2] + b_arr[i - 1, j, k, 2] + b_arr[i, j - 1, k, 2] + b_arr[i - 1, j - 1, k, 2]) -
                            (b_arr[i, j, k - 1, 2] + b_arr[i - 1, j, k - 1, 2] + b_arr[i, j - 1, k - 1, 2] + b_arr[i - 1, j - 1, k - 1, 2])
                    )
                    p2 = bz * p_arr[i, j, k, 2] + cz_m * dBx_dz
                    p4 = bz * p_arr[i, j, k, 4] + cz_m * dBy_dz
                    p_arr[i, j, k, 2] = p2; p_arr[i, j, k, 4] = p4
                    n_arr[i, j, k, 1] -= (ikz - one_t) * dBy_dz + p4
                    n_arr[i, j, k, 2] += (ikz - one_t) * dBx_dz + p2
                end
            end
        end
    end
end

function LP._gpu_apply_cpml_curl_B!(
        cpml::LP.CPMLState, grid::LP.PICGrid, lev::Int,
        center_B, node_curl_B, dt::Float64,
    )::Nothing
    cfg = cpml.cfg
    (any(>(0), cfg.n_cells_lo) || any(>(0), cfg.n_cells_hi)) || return nothing
    plo = LP.prob_lo(grid, 0); phi = LP.prob_hi(grid, 0)
    dx_lev = LP.cell_size(grid, lev)
    idx, idy, idz = LP.inv_cell_size(grid, lev)
    lev_plo = LP.prob_lo(grid, lev)
    _with_ext_stream(; sync_on_exit = true) do
        d_b = _get_desc(center_B); d_n = _get_desc(node_curl_B); d_p = _get_desc(cpml.psi_B[lev + 1])
        backend = KA.get_backend(d_n.entries)
        mx = Int(d_n.max_valid_dims[1]); my = Int(d_n.max_valid_dims[2]); mz = Int(d_n.max_valid_dims[3])
        _launch_3d!(
            _cpml_curl_B_kernel!, backend, mx, my, mz, d_n.n_fabs,
            d_b, d_n, d_p, _FT.(plo), _FT.(phi), _FT.(lev_plo), _FT.(dx_lev),
            _FT(idx), _FT(idy), _FT(idz), cfg, _FT(dt), grid.is_fake_2d,
            mx, my, mz, d_n.n_fabs,
        )
    end
    return nothing
end

# ---------------------------------------------------------------------------
# 4. Inflow & Open-Boundary Particle Injection (Host RNG + GPU Scatter)
# ---------------------------------------------------------------------------

function LP._gpu_inject_inflow_particles!(
        sp, grid::LP.PICGrid, pbc::LP.ParticleBCConfig,
        inflow_cfg::Union{Nothing, LP.InflowBCConfig}, dt::Float64,
        time::Float64, disc_bc, wave_bc, rng,
    )::Int
    dt <= 0.0 && return 0
    LP._has_inflow_pbc(pbc, grid.is_fake_2d) || return 0
    nlev = LP.n_levels(grid)
    is_fake_2d = grid.is_fake_2d
    max_d = is_fake_2d ? 2 : 3
    my_rank = Int(AMReX.mpi_rank())
    ppc_tot = max(1, sp.config.ppc[1] * sp.config.ppc[2] * (is_fake_2d ? 1 : sp.config.ppc[3]))
    q_sign = sp.config.charge >= 0.0 ? 1.0 : -1.0
    q_abs = abs(sp.config.charge == 0.0 ? 1.0 : sp.config.charge)
    sp_idx = sp.species_id
    sc = sp.sm_scratch
    acc_dict = sp.inject_flux_acc
    n_default = sp.mass > 0.0 ? (sp.config.density / sp.mass) : 0.0
    n_added_total = 0

    _with_ext_stream(; sync_on_exit = true) do
        backend = _grid_backend(grid)
        idcpu_h = UInt64[]
        sup_h = Int32[]
        for lev in 0:(nlev - 1)
            rx_dom, ry_dom, rz_dom = grid.domain_bounds[lev + 1]
            dlo = (first(rx_dom), first(ry_dom), first(rz_dom))
            dhi = (last(rx_dom), last(ry_dom), last(rz_dom))
            plo = LP.prob_lo(grid, lev)
            phi = LP.prob_hi(grid, lev)
            dx = LP.cell_size(grid, lev)
            vol_cell = LP.cell_volume(grid, lev)
            h_cs = if nlev > 1
                hc = AMReX.pinned_imultifab(grid.cell_status[lev + 1]; nghost = 0)
                AMReX.copy_mf_to_host!(hc, grid.cell_status[lev + 1]; nghost = 0, sync = true)
                hc
            else
                nothing
            end
            AMReX.each_fab(grid.cell_status[lev + 1]; tiling = false) do mfi, vbx, _
                rx, ry, rz = AMReX.bounds(vbx)
                gidx = Int(AMReX.grid_index(mfi))
                tidx = Int(AMReX.local_tile_index(mfi))
                cs_arr = h_cs === nothing ? nothing : AMReX.iarray4(h_cs, mfi)
                empty!(sc.new_px); empty!(sc.new_py); empty!(sc.new_pz); empty!(sc.new_qp)
                empty!(sc.new_up); empty!(sc.new_vp); empty!(sc.new_wp)

                for d in 1:max_d, side in 1:2
                    btype = side == 1 ? pbc.lo[d] : pbc.hi[d]
                    btype == LP.PBC_INFLOW || continue

                    has_disc_sp = disc_bc !== nothing && sp_idx <= length(disc_bc.state1)
                    st = nothing
                    if !has_disc_sp && inflow_cfg !== nothing
                        states = side == 1 ? inflow_cfg.lo[d] : inflow_cfg.hi[d]
                        (states === nothing || sp_idx > length(states)) && continue
                        st = states[sp_idx]
                    end

                    face_idx = side == 1 ? dlo[d] : dhi[d]
                    r_d = d == 1 ? rx : (d == 2 ? ry : rz)
                    (face_idx in r_d) || continue
                    area_face = vol_cell / dx[d]
                    sgn_in = side == 1 ? 1.0 : -1.0
                    face_coord = side == 1 ? plo[d] : phi[d]
                    ir = d == 1 ? (face_idx:face_idx) : rx
                    jr = d == 2 ? (face_idx:face_idx) : ry
                    kr = d == 3 ? (face_idx:face_idx) : rz
                    for k in kr, j in jr, i in ir
                        if cs_arr !== nothing && Bit.is_refined(cs_arr[i, j, k, 1])
                            continue
                        end
                        xc = d == 1 ? face_coord : plo[1] + (i + 0.5) * dx[1]
                        yc = d == 2 ? face_coord : plo[2] + (j + 0.5) * dx[2]
                        zc = is_fake_2d ? 0.0 : (d == 3 ? face_coord : plo[3] + (k + 0.5) * dx[3])
                        pos = (xc, yc, zc)
                        if has_disc_sp
                            n_d, u_d, vt_d = LP.eval_disc_species(disc_bc, sp_idx, pos, time)
                            n_loc = n_d; u_loc = u_d; vth_loc = (vt_d, vt_d, vt_d)
                        elseif st !== nothing
                            n_loc = st.density; u_loc = st.u_bulk; vth_loc = st.u_th
                        else
                            n_loc = n_default; u_loc = sp.config.u_bulk; vth_loc = sp.config.u_th
                        end
                        if wave_bc !== nothing
                            dv = LP.eval_wave_velocity_kick(wave_bc, d, side, sp_idx, pos, time)
                            u_loc = (u_loc[1] + dv[1], u_loc[2] + dv[2], u_loc[3] + dv[3])
                        end
                        u_in = sgn_in * u_loc[d]
                        flux = LP.drifting_maxwellian_inward_flux(n_loc, u_in, vth_loc[d])
                        flux <= 0.0 && continue
                        w_macro = (n_loc * vol_cell) / ppc_tot
                        w_macro <= 0.0 && continue
                        expected_np = (flux * area_face * dt) / w_macro

                        ckey = LP._inflow_cell_key(d, side, i, j, k, dlo, is_fake_2d, lev)
                        acc = get(acc_dict, ckey, NaN)
                        if isnan(acc)
                            acc = rand(rng)
                        end
                        acc += expected_np
                        np_inject = floor(Int, acc)
                        if np_inject <= 0
                            acc_dict[ckey] = max(0.0, acc)
                            continue
                        end
                        acc_dict[ckey] = acc - np_inject
                        qp_val = q_sign * q_abs * w_macro
                        for _ in 1:np_inject
                            vn = LP.sample_drifting_maxwellian_flux(u_in, vth_loc[d], rng)
                            dist = vn > 0.0 ? min(1.0e-3 * dx[d] + vn * rand(rng) * dt, 0.5 * (phi[d] - plo[d])) : 1.0e-3 * dx[d]
                            px = d == 1 ? clamp(face_coord + sgn_in * dist, plo[1], prevfloat(phi[1])) : (plo[1] + (i + rand(rng)) * dx[1])
                            py = d == 2 ? clamp(face_coord + sgn_in * dist, plo[2], prevfloat(phi[2])) : (plo[2] + (j + rand(rng)) * dx[2])
                            pz = is_fake_2d ? 0.0 : (d == 3 ? clamp(face_coord + sgn_in * dist, plo[3], prevfloat(phi[3])) : (plo[3] + (k + rand(rng)) * dx[3]))
                            ux = d == 1 ? (sgn_in * vn) : (u_loc[1] + vth_loc[1] * randn(rng))
                            uy = d == 2 ? (sgn_in * vn) : (u_loc[2] + vth_loc[2] * randn(rng))
                            uz = d == 3 ? (sgn_in * vn) : (u_loc[3] + vth_loc[3] * randn(rng))
                            push!(sc.new_px, px); push!(sc.new_py, py); push!(sc.new_pz, pz)
                            push!(sc.new_up, ux); push!(sc.new_vp, uy); push!(sc.new_wp, uz)
                            push!(sc.new_qp, qp_val)
                        end
                    end
                end

                n_add = length(sc.new_px)
                if n_add > 0
                    resize!(idcpu_h, n_add); resize!(sup_h, n_add)
                    sid = Int32(sp_idx)
                    for m in 1:n_add
                        idcpu_h[m] = AMReX.pack_idcpu(sp.next_id, my_rank)
                        sp.next_id += 1
                        sup_h[m] = sid
                    end
                    n_added_total += _upload_and_scatter_particles!(
                        sp, backend, lev, gidx, tidx, idcpu_h,
                        sc.new_px, sc.new_py, sc.new_pz, sc.new_qp,
                        sc.new_up, sc.new_vp, sc.new_wp, sup_h,
                    )
                end
            end
        end
        any_added = AMReX.parallel_nprocs() > 1 ?
            (AMReX.parallel_reduce_sum_long(Int64(n_added_total)) > 0) :
            (n_added_total > 0)
        if any_added
            AMReX.redistribute!(sp.pc)
        end
    end
    return n_added_total
end

@inline function _gpu_scatter_scratch_pairs!(
        sp, backend, lev::Int, gidx::Int, tidx::Int, my_rank::Int, sc,
    )::Int
    n_add = length(sc.new_px)
    n_add == 0 && return 0
    idcpu_h = Vector{UInt64}(undef, n_add)
    sup_h = fill(Int32(sp.species_id), n_add)
    for m in 1:n_add
        idcpu_h[m] = AMReX.pack_idcpu(sp.next_id, my_rank)
        sp.next_id += 1
    end
    return _upload_and_scatter_particles!(
        sp, backend, lev, gidx, tidx, idcpu_h,
        sc.new_px, sc.new_py, sc.new_pz, sc.new_qp,
        sc.new_up, sc.new_vp, sc.new_wp, sup_h,
    )
end

function LP._gpu_inject_inflow_pairs!(
        sp_ion, sp_elec, grid::LP.PICGrid, pbc::LP.ParticleBCConfig,
        inflow_cfg, dt::Float64, time::Float64, disc_bc, wave_bc, rng,
        replenish_thermal_electrons::Bool = true,
    )::Int
    dt <= 0.0 && return 0
    LP._has_inflow_pbc(pbc, grid.is_fake_2d) || return 0
    nlev = LP.n_levels(grid)
    is_fake_2d = grid.is_fake_2d
    max_d = is_fake_2d ? 2 : 3
    my_rank = Int(AMReX.mpi_rank())
    ppc_tot = max(1, sp_ion.config.ppc[1] * sp_ion.config.ppc[2] * (is_fake_2d ? 1 : sp_ion.config.ppc[3]))
    ppc_tot_e = max(1, sp_elec.config.ppc[1] * sp_elec.config.ppc[2] * (is_fake_2d ? 1 : sp_elec.config.ppc[3]))
    q_sign_i = sp_ion.config.charge >= 0.0 ? 1.0 : -1.0
    q_abs_i = abs(sp_ion.config.charge == 0.0 ? 1.0 : sp_ion.config.charge)
    q_sign_e = sp_elec.config.charge >= 0.0 ? 1.0 : -1.0
    q_abs_e = abs(sp_elec.config.charge == 0.0 ? 1.0 : sp_elec.config.charge)
    sc_i = sp_ion.sm_scratch
    sc_e = sp_elec.sm_scratch
    acc_dict = sp_ion.inject_flux_acc
    acc_dict_e = sp_elec.inject_flux_acc
    ni_default = sp_ion.mass > 0.0 ? (sp_ion.config.density / sp_ion.mass) : 0.0
    ne_default = sp_elec.mass > 0.0 ? (sp_elec.config.density / sp_elec.mass) : 0.0
    n_added_i = 0
    n_added_e = 0

    _with_ext_stream(; sync_on_exit = true) do
        backend = _grid_backend(grid)
        for lev in 0:(nlev - 1)
            rx_dom, ry_dom, rz_dom = grid.domain_bounds[lev + 1]
            dlo = (first(rx_dom), first(ry_dom), first(rz_dom))
            dhi = (last(rx_dom), last(ry_dom), last(rz_dom))
            plo = LP.prob_lo(grid, lev)
            phi = LP.prob_hi(grid, lev)
            dx = LP.cell_size(grid, lev)
            vol_cell = LP.cell_volume(grid, lev)
            h_cs = if nlev > 1
                hc = AMReX.pinned_imultifab(grid.cell_status[lev + 1]; nghost = 0)
                AMReX.copy_mf_to_host!(hc, grid.cell_status[lev + 1]; nghost = 0, sync = true)
                hc
            else
                nothing
            end
            AMReX.each_fab(grid.cell_status[lev + 1]; tiling = false) do mfi, vbx, _
                rx, ry, rz = AMReX.bounds(vbx)
                gidx = Int(AMReX.grid_index(mfi))
                tidx = Int(AMReX.local_tile_index(mfi))
                cs_arr = h_cs === nothing ? nothing : AMReX.iarray4(h_cs, mfi)
                empty!(sc_i.new_px); empty!(sc_i.new_py); empty!(sc_i.new_pz); empty!(sc_i.new_qp)
                empty!(sc_i.new_up); empty!(sc_i.new_vp); empty!(sc_i.new_wp)
                empty!(sc_e.new_px); empty!(sc_e.new_py); empty!(sc_e.new_pz); empty!(sc_e.new_qp)
                empty!(sc_e.new_up); empty!(sc_e.new_vp); empty!(sc_e.new_wp)

                for d in 1:max_d, side in 1:2
                    btype = side == 1 ? pbc.lo[d] : pbc.hi[d]
                    btype == LP.PBC_INFLOW || continue
                    has_disc_i = disc_bc !== nothing && sp_ion.species_id <= length(disc_bc.state1)
                    if !has_disc_i && inflow_cfg !== nothing
                        states = side == 1 ? inflow_cfg.lo[d] : inflow_cfg.hi[d]
                        (states === nothing || sp_ion.species_id > length(states)) && continue
                    end
                    face_idx = side == 1 ? dlo[d] : dhi[d]
                    r_d = d == 1 ? rx : (d == 2 ? ry : rz)
                    (face_idx in r_d) || continue
                    area_face = vol_cell / dx[d]
                    sgn_in = side == 1 ? 1.0 : -1.0
                    face_coord = side == 1 ? plo[d] : phi[d]
                    max_dist = 0.5 * (phi[d] - plo[d])
                    ir = d == 1 ? (face_idx:face_idx) : rx
                    jr = d == 2 ? (face_idx:face_idx) : ry
                    kr = d == 3 ? (face_idx:face_idx) : rz
                    for k in kr, j in jr, i in ir
                        if cs_arr !== nothing && Bit.is_refined(cs_arr[i, j, k, 1])
                            continue
                        end
                        xc = d == 1 ? face_coord : plo[1] + (i + 0.5) * dx[1]
                        yc = d == 2 ? face_coord : plo[2] + (j + 0.5) * dx[2]
                        zc = is_fake_2d ? 0.0 : (d == 3 ? face_coord : plo[3] + (k + 0.5) * dx[3])
                        pos = (xc, yc, zc)
                        ni_loc, ui_loc, vthi_loc = LP._resolve_inflow_state_at(
                            sp_ion, d, side, pos, time, inflow_cfg, disc_bc, wave_bc, ni_default,
                        )
                        ni_loc > 0.0 || continue
                        u_in_i = sgn_in * ui_loc[d]
                        flux_i = LP.drifting_maxwellian_inward_flux(ni_loc, u_in_i, vthi_loc[d])
                        (!replenish_thermal_electrons && flux_i <= 0.0) && continue

                        _, ue_loc, vthe_loc = LP._resolve_inflow_state_at(
                            sp_elec, d, side, pos, time, inflow_cfg, disc_bc, wave_bc, ne_default,
                        )
                        u_in_e = sgn_in * ue_loc[d]
                        ckey = LP._inflow_cell_key(d, side, i, j, k, dlo, is_fake_2d, lev)

                        if flux_i > 0.0
                            w_macro = (ni_loc * vol_cell) / ppc_tot
                            if w_macro > 0.0
                                expected_np = (flux_i * area_face * dt) / w_macro
                                acc = get(acc_dict, ckey, NaN)
                                if isnan(acc)
                                    acc = rand(rng)
                                end
                                acc += expected_np
                                np_inject = floor(Int, acc)
                                acc_dict[ckey] = acc - np_inject
                                if np_inject > 0
                                    qp_i = q_sign_i * q_abs_i * w_macro
                                    qp_e = -qp_i
                                    for _ in 1:np_inject
                                        vn_i = LP.sample_drifting_maxwellian_flux(u_in_i, vthi_loc[d], rng)
                                        dist = vn_i > 0.0 ? min(1.0e-3 * dx[d] + vn_i * rand(rng) * dt, max_dist) : 1.0e-3 * dx[d]
                                        px = d == 1 ? clamp(face_coord + sgn_in * dist, plo[1], prevfloat(phi[1])) : (plo[1] + (i + rand(rng)) * dx[1])
                                        py = d == 2 ? clamp(face_coord + sgn_in * dist, plo[2], prevfloat(phi[2])) : (plo[2] + (j + rand(rng)) * dx[2])
                                        pz = is_fake_2d ? 0.0 : (d == 3 ? clamp(face_coord + sgn_in * dist, plo[3], prevfloat(phi[3])) : (plo[3] + (k + rand(rng)) * dx[3]))
                                        uxi = d == 1 ? (sgn_in * vn_i) : (ui_loc[1] + vthi_loc[1] * randn(rng))
                                        uyi = d == 2 ? (sgn_in * vn_i) : (ui_loc[2] + vthi_loc[2] * randn(rng))
                                        uzi = d == 3 ? (sgn_in * vn_i) : (ui_loc[3] + vthi_loc[3] * randn(rng))
                                        push!(sc_i.new_px, px); push!(sc_i.new_py, py); push!(sc_i.new_pz, pz)
                                        push!(sc_i.new_up, uxi); push!(sc_i.new_vp, uyi); push!(sc_i.new_wp, uzi)
                                        push!(sc_i.new_qp, qp_i)
                                        vn_e = LP.sample_drifting_maxwellian_flux(u_in_e, vthe_loc[d], rng)
                                        uxe = d == 1 ? (sgn_in * vn_e) : (ue_loc[1] + vthe_loc[1] * randn(rng))
                                        uye = d == 2 ? (sgn_in * vn_e) : (ue_loc[2] + vthe_loc[2] * randn(rng))
                                        uze = d == 3 ? (sgn_in * vn_e) : (ue_loc[3] + vthe_loc[3] * randn(rng))
                                        push!(sc_e.new_px, px); push!(sc_e.new_py, py); push!(sc_e.new_pz, pz)
                                        push!(sc_e.new_up, uxe); push!(sc_e.new_vp, uye); push!(sc_e.new_wp, uze)
                                        push!(sc_e.new_qp, qp_e)
                                    end
                                end
                            end
                        end

                        if replenish_thermal_electrons
                            charge_ratio = q_abs_i / q_abs_e
                            ne_match = charge_ratio * ni_loc
                            flux_e_eq = LP.drifting_maxwellian_inward_flux(ne_match, u_in_e, vthe_loc[d])
                            excess_flux_e = max(0.0, flux_e_eq - charge_ratio * max(flux_i, 0.0))
                            if excess_flux_e > 0.0
                                w_macro_e = (ne_match * vol_cell) / ppc_tot_e
                                if w_macro_e > 0.0
                                    expected_ex = (excess_flux_e * area_face * dt) / w_macro_e
                                    acc_e = get(acc_dict_e, ckey, NaN)
                                    if isnan(acc_e)
                                        acc_e = rand(rng)
                                    end
                                    acc_e += expected_ex
                                    np_ex = floor(Int, acc_e)
                                    acc_dict_e[ckey] = acc_e - np_ex
                                    if np_ex > 0
                                        qp_ex = q_sign_e * q_abs_e * w_macro_e
                                        for _ in 1:np_ex
                                            vn_e = LP.sample_drifting_maxwellian_flux(u_in_e, vthe_loc[d], rng)
                                            dist_e = vn_e > 0.0 ? min(1.0e-3 * dx[d] + vn_e * rand(rng) * dt, max_dist) : 1.0e-3 * dx[d]
                                            px = d == 1 ? clamp(face_coord + sgn_in * dist_e, plo[1], prevfloat(phi[1])) : (plo[1] + (i + rand(rng)) * dx[1])
                                            py = d == 2 ? clamp(face_coord + sgn_in * dist_e, plo[2], prevfloat(phi[2])) : (plo[2] + (j + rand(rng)) * dx[2])
                                            pz = is_fake_2d ? 0.0 : (d == 3 ? clamp(face_coord + sgn_in * dist_e, plo[3], prevfloat(phi[3])) : (plo[3] + (k + rand(rng)) * dx[3]))
                                            uxe = d == 1 ? (sgn_in * vn_e) : (ue_loc[1] + vthe_loc[1] * randn(rng))
                                            uye = d == 2 ? (sgn_in * vn_e) : (ue_loc[2] + vthe_loc[2] * randn(rng))
                                            uze = d == 3 ? (sgn_in * vn_e) : (ue_loc[3] + vthe_loc[3] * randn(rng))
                                            push!(sc_e.new_px, px); push!(sc_e.new_py, py); push!(sc_e.new_pz, pz)
                                            push!(sc_e.new_up, uxe); push!(sc_e.new_vp, uye); push!(sc_e.new_wp, uze)
                                            push!(sc_e.new_qp, qp_ex)
                                        end
                                    end
                                end
                            end
                        end
                    end
                end

                n_added_i += _gpu_scatter_scratch_pairs!(sp_ion, backend, lev, gidx, tidx, my_rank, sc_i)
                n_added_e += _gpu_scatter_scratch_pairs!(sp_elec, backend, lev, gidx, tidx, my_rank, sc_e)
            end
        end
        is_mpi = AMReX.parallel_nprocs() > 1
        any_i = is_mpi ? (AMReX.parallel_reduce_sum_long(Int64(n_added_i)) > 0) : (n_added_i > 0)
        any_e = is_mpi ? (AMReX.parallel_reduce_sum_long(Int64(n_added_e)) > 0) : (n_added_e > 0)
        any_i && AMReX.redistribute!(sp_ion.pc)
        any_e && AMReX.redistribute!(sp_elec.pc)
    end
    return n_added_i + n_added_e
end

function LP._gpu_inject_open_particles!(
        sp, grid::LP.PICGrid, pbc::LP.ParticleBCConfig,
        node_plasma_sp, dt::Float64, rng,
        vacuum_density::Float64 = 1.0e-12,
        clamp_inward_drift::Bool = false,
    )::Int
    dt <= 0.0 && return 0
    lev = 0
    rx_dom, ry_dom, rz_dom = grid.domain_bounds[lev + 1]
    dlo = (first(rx_dom), first(ry_dom), first(rz_dom))
    dhi = (last(rx_dom), last(ry_dom), last(rz_dom))
    plo = LP.prob_lo(grid, lev)
    phi = LP.prob_hi(grid, lev)
    dx = LP.cell_size(grid, lev)
    vol_cell = LP.cell_volume(grid, lev)
    is_fake_2d = grid.is_fake_2d
    max_d = is_fake_2d ? 2 : 3
    my_rank = Int(AMReX.mpi_rank())
    ppc_tot = max(1, sp.config.ppc[1] * sp.config.ppc[2] * (is_fake_2d ? 1 : sp.config.ppc[3]))
    q_sign = sp.config.charge >= 0.0 ? 1.0 : -1.0
    q_abs = abs(sp.config.charge == 0.0 ? 1.0 : sp.config.charge)
    sp_idx = sp.species_id
    sc = sp.sm_scratch
    n_added_total = 0

    _with_ext_stream(; sync_on_exit = true) do
        backend = _grid_backend(grid)
        pinned_m = AMReX.pinned_multifab(node_plasma_sp)
        AMReX.copy_mf_to_host!(pinned_m, node_plasma_sp; nghost = -1, sync = true)
        idcpu_h = UInt64[]
        sup_h = Int32[]

        AMReX.each_fab(grid.cell_status[lev + 1]; tiling = false) do mfi, vbx, _
            rx, ry, rz = AMReX.bounds(vbx)
            gidx = Int(AMReX.grid_index(mfi))
            tidx = Int(AMReX.local_tile_index(mfi))
            arr_m = AMReX.array4(pinned_m, mfi)
            empty!(sc.new_px); empty!(sc.new_py); empty!(sc.new_pz); empty!(sc.new_qp)
            empty!(sc.new_up); empty!(sc.new_vp); empty!(sc.new_wp)

            for d in 1:max_d, side in 1:2
                btype = side == 1 ? pbc.lo[d] : pbc.hi[d]
                btype == LP.PBC_OPEN || continue
                face_idx = side == 1 ? dlo[d] : dhi[d]
                r_d = d == 1 ? rx : (d == 2 ? ry : rz)
                (face_idx in r_d) || continue
                area_face = vol_cell / dx[d]
                sgn_in = side == 1 ? 1.0 : -1.0
                face_coord = side == 1 ? plo[d] : phi[d]
                ir = d == 1 ? (face_idx:face_idx) : rx
                jr = d == 2 ? (face_idx:face_idx) : ry
                kr = d == 3 ? (face_idx:face_idx) : rz
                for k in kr, j in jr, i in ir
                    rho_raw, mx_a, my_a, mz_a, pxx_a, pyy_a, pzz_a =
                        LP._sample_open_face_moments(arr_m, d, side, i, j, k, is_fake_2d)
                    rho = abs(rho_raw)
                    rho <= vacuum_density && continue
                    n_loc = rho / max(sp.config.mass, 1.0e-30)
                    inv_rho = 1.0 / rho
                    ux0 = mx_a * inv_rho
                    uy0 = my_a * inv_rho
                    uz0 = mz_a * inv_rho
                    vtx = sqrt(max(1.0e-12, pxx_a * inv_rho))
                    vty = sqrt(max(1.0e-12, pyy_a * inv_rho))
                    vtz = sqrt(max(1.0e-12, pzz_a * inv_rho))
                    u_loc = (ux0, uy0, uz0); vth_loc = (vtx, vty, vtz)
                    u_in_raw = sgn_in * u_loc[d]
                    u_in = clamp_inward_drift ? min(0.0, u_in_raw) : u_in_raw
                    flux = LP.drifting_maxwellian_inward_flux(n_loc, u_in, vth_loc[d])
                    flux <= 0.0 && continue
                    w_macro = (n_loc * vol_cell) / ppc_tot
                    expected_np = (flux * area_face * dt) / w_macro
                    np_inject = floor(Int, expected_np) + (rand(rng) < (expected_np - floor(expected_np)) ? 1 : 0)
                    qp_val = q_sign * q_abs * w_macro
                    for _ in 1:np_inject
                        vn = LP.sample_drifting_maxwellian_flux(u_in, vth_loc[d], rng)
                        dist = min(vn * rand(rng) * dt, 0.5 * (phi[d] - plo[d]))
                        px = d == 1 ? clamp(face_coord + sgn_in * dist, plo[1], prevfloat(phi[1])) : (plo[1] + (i + rand(rng)) * dx[1])
                        py = d == 2 ? clamp(face_coord + sgn_in * dist, plo[2], prevfloat(phi[2])) : (plo[2] + (j + rand(rng)) * dx[2])
                        pz = is_fake_2d ? 0.0 : (d == 3 ? clamp(face_coord + sgn_in * dist, plo[3], prevfloat(phi[3])) : (plo[3] + (k + rand(rng)) * dx[3]))
                        ux = d == 1 ? (sgn_in * vn) : (u_loc[1] + vth_loc[1] * randn(rng))
                        uy = d == 2 ? (sgn_in * vn) : (u_loc[2] + vth_loc[2] * randn(rng))
                        uz = d == 3 ? (sgn_in * vn) : (u_loc[3] + vth_loc[3] * randn(rng))
                        push!(sc.new_px, px); push!(sc.new_py, py); push!(sc.new_pz, pz)
                        push!(sc.new_up, ux); push!(sc.new_vp, uy); push!(sc.new_wp, uz)
                        push!(sc.new_qp, qp_val)
                    end
                end
            end

            n_add = length(sc.new_px)
            if n_add > 0
                resize!(idcpu_h, n_add); resize!(sup_h, n_add)
                sid = Int32(sp_idx)
                for m in 1:n_add
                    idcpu_h[m] = AMReX.pack_idcpu(sp.next_id, my_rank)
                    sp.next_id += 1
                    sup_h[m] = sid
                end
                n_added_total += _upload_and_scatter_particles!(
                    sp, backend, lev, gidx, tidx, idcpu_h,
                    sc.new_px, sc.new_py, sc.new_pz, sc.new_qp,
                    sc.new_up, sc.new_vp, sc.new_wp, sup_h,
                )
            end
        end
        any_added = AMReX.parallel_nprocs() > 1 ?
            (AMReX.parallel_reduce_sum_long(Int64(n_added_total)) > 0) :
            (n_added_total > 0)
        if any_added
            AMReX.redistribute!(sp.pc)
        end
    end
    return n_added_total
end

function LP._gpu_inject_open_pairs!(
        sp_ion, sp_elec, grid::LP.PICGrid, pbc::LP.ParticleBCConfig,
        node_plasma_ion, node_plasma_elec, dt::Float64, rng,
        vacuum_density::Float64 = 1.0e-12,
        clamp_inward_drift::Bool = false,
        replenish_thermal_electrons::Bool = true,
    )::Int
    dt <= 0.0 && return 0
    LP._has_open_pbc(pbc, grid.is_fake_2d) || return 0
    lev = 0
    rx_dom, ry_dom, rz_dom = grid.domain_bounds[lev + 1]
    dlo = (first(rx_dom), first(ry_dom), first(rz_dom))
    dhi = (last(rx_dom), last(ry_dom), last(rz_dom))
    plo = LP.prob_lo(grid, lev)
    phi = LP.prob_hi(grid, lev)
    dx = LP.cell_size(grid, lev)
    vol_cell = LP.cell_volume(grid, lev)
    is_fake_2d = grid.is_fake_2d
    max_d = is_fake_2d ? 2 : 3
    my_rank = Int(AMReX.mpi_rank())
    ppc_tot = max(1, sp_ion.config.ppc[1] * sp_ion.config.ppc[2] * (is_fake_2d ? 1 : sp_ion.config.ppc[3]))
    ppc_tot_e = max(1, sp_elec.config.ppc[1] * sp_elec.config.ppc[2] * (is_fake_2d ? 1 : sp_elec.config.ppc[3]))
    q_sign_i = sp_ion.config.charge >= 0.0 ? 1.0 : -1.0
    q_abs_i = abs(sp_ion.config.charge == 0.0 ? 1.0 : sp_ion.config.charge)
    q_sign_e = sp_elec.config.charge >= 0.0 ? 1.0 : -1.0
    q_abs_e = abs(sp_elec.config.charge == 0.0 ? 1.0 : sp_elec.config.charge)
    vth_mass_ratio = sqrt(sp_ion.mass / max(sp_elec.mass, 1.0e-30))
    sc_i = sp_ion.sm_scratch
    sc_e = sp_elec.sm_scratch
    pinned_mi = AMReX.pinned_multifab(node_plasma_ion; nghost = 1)
    AMReX.copy_mf_to_host!(pinned_mi, node_plasma_ion; nghost = 1, sync = true)
    pinned_me = AMReX.pinned_multifab(node_plasma_elec; nghost = 1)
    AMReX.copy_mf_to_host!(pinned_me, node_plasma_elec; nghost = 1, sync = true)
    n_added_i = 0
    n_added_e = 0

    _with_ext_stream(; sync_on_exit = true) do
        backend = _grid_backend(grid)
        AMReX.each_fab(grid.cell_status[lev + 1]; tiling = false) do mfi, vbx, _
            rx, ry, rz = AMReX.bounds(vbx)
            gidx = Int(AMReX.grid_index(mfi))
            tidx = Int(AMReX.local_tile_index(mfi))
            arr_mi = AMReX.array4(pinned_mi, mfi)
            arr_me = AMReX.array4(pinned_me, mfi)
            empty!(sc_i.new_px); empty!(sc_i.new_py); empty!(sc_i.new_pz); empty!(sc_i.new_qp)
            empty!(sc_i.new_up); empty!(sc_i.new_vp); empty!(sc_i.new_wp)
            empty!(sc_e.new_px); empty!(sc_e.new_py); empty!(sc_e.new_pz); empty!(sc_e.new_qp)
            empty!(sc_e.new_up); empty!(sc_e.new_vp); empty!(sc_e.new_wp)

            for d in 1:max_d, side in 1:2
                btype = side == 1 ? pbc.lo[d] : pbc.hi[d]
                btype == LP.PBC_OPEN || continue
                face_idx = side == 1 ? dlo[d] : dhi[d]
                r_d = d == 1 ? rx : (d == 2 ? ry : rz)
                (face_idx in r_d) || continue
                area_face = vol_cell / dx[d]
                sgn_in = side == 1 ? 1.0 : -1.0
                face_coord = side == 1 ? plo[d] : phi[d]
                max_dist = 0.5 * (phi[d] - plo[d])
                ir = d == 1 ? (face_idx:face_idx) : rx
                jr = d == 2 ? (face_idx:face_idx) : ry
                kr = d == 3 ? (face_idx:face_idx) : rz
                for k in kr, j in jr, i in ir
                    rho_raw, mxi, myi, mzi, pxxi, pyyi, pzzi =
                        LP._sample_open_face_moments(arr_mi, d, side, i, j, k, is_fake_2d)
                    rho = abs(rho_raw)
                    rho <= vacuum_density && continue
                    n_loc = rho / max(sp_ion.config.mass, 1.0e-30)
                    n_loc > 0.0 || continue
                    inv_rho = 1.0 / rho
                    ui_loc = (mxi * inv_rho, myi * inv_rho, mzi * inv_rho)
                    vthi_loc = (
                        sqrt(max(1.0e-12, pxxi * inv_rho)),
                        sqrt(max(1.0e-12, pyyi * inv_rho)),
                        sqrt(max(1.0e-12, pzzi * inv_rho)),
                    )
                    u_in_raw = sgn_in * ui_loc[d]
                    u_in_i = clamp_inward_drift ? min(0.0, u_in_raw) : u_in_raw
                    flux_i = LP.drifting_maxwellian_inward_flux(n_loc, u_in_i, vthi_loc[d])
                    (!replenish_thermal_electrons && flux_i <= 0.0) && continue
                    rho_e_raw, mxe, mye, mze, pxxe, pyye, pzze =
                        LP._sample_open_face_moments(arr_me, d, side, i, j, k, is_fake_2d)
                    rho_e = abs(rho_e_raw)
                    if rho_e > vacuum_density
                        inv_re = 1.0 / rho_e
                        ue_loc = (mxe * inv_re, mye * inv_re, mze * inv_re)
                        vthe_loc = (
                            sqrt(max(1.0e-12, pxxe * inv_re)),
                            sqrt(max(1.0e-12, pyye * inv_re)),
                            sqrt(max(1.0e-12, pzze * inv_re)),
                        )
                    else
                        ue_loc = ui_loc
                        vthe_loc = (
                            vthi_loc[1] * vth_mass_ratio,
                            vthi_loc[2] * vth_mass_ratio,
                            vthi_loc[3] * vth_mass_ratio,
                        )
                    end
                    u_in_e_raw = sgn_in * ue_loc[d]
                    u_in_e = clamp_inward_drift ? min(0.0, u_in_e_raw) : u_in_e_raw

                    if flux_i > 0.0
                        w_macro = (n_loc * vol_cell) / ppc_tot
                        if w_macro > 0.0
                            expected_np = (flux_i * area_face * dt) / w_macro
                            np_inject = floor(Int, expected_np) + (rand(rng) < (expected_np - floor(expected_np)) ? 1 : 0)
                            if np_inject > 0
                                qp_i = q_sign_i * q_abs_i * w_macro
                                qp_e = -qp_i
                                for _ in 1:np_inject
                                    vn_i = LP.sample_drifting_maxwellian_flux(u_in_i, vthi_loc[d], rng)
                                    dist = min(vn_i * rand(rng) * dt, max_dist)
                                    px = d == 1 ? clamp(face_coord + sgn_in * dist, plo[1], prevfloat(phi[1])) : (plo[1] + (i + rand(rng)) * dx[1])
                                    py = d == 2 ? clamp(face_coord + sgn_in * dist, plo[2], prevfloat(phi[2])) : (plo[2] + (j + rand(rng)) * dx[2])
                                    pz = is_fake_2d ? 0.0 : (d == 3 ? clamp(face_coord + sgn_in * dist, plo[3], prevfloat(phi[3])) : (plo[3] + (k + rand(rng)) * dx[3]))
                                    uxi = d == 1 ? (sgn_in * vn_i) : (ui_loc[1] + vthi_loc[1] * randn(rng))
                                    uyi = d == 2 ? (sgn_in * vn_i) : (ui_loc[2] + vthi_loc[2] * randn(rng))
                                    uzi = d == 3 ? (sgn_in * vn_i) : (ui_loc[3] + vthi_loc[3] * randn(rng))
                                    push!(sc_i.new_px, px); push!(sc_i.new_py, py); push!(sc_i.new_pz, pz)
                                    push!(sc_i.new_up, uxi); push!(sc_i.new_vp, uyi); push!(sc_i.new_wp, uzi)
                                    push!(sc_i.new_qp, qp_i)
                                    vn_e = LP.sample_drifting_maxwellian_flux(u_in_e, vthe_loc[d], rng)
                                    uxe = d == 1 ? (sgn_in * vn_e) : (ue_loc[1] + vthe_loc[1] * randn(rng))
                                    uye = d == 2 ? (sgn_in * vn_e) : (ue_loc[2] + vthe_loc[2] * randn(rng))
                                    uze = d == 3 ? (sgn_in * vn_e) : (ue_loc[3] + vthe_loc[3] * randn(rng))
                                    push!(sc_e.new_px, px); push!(sc_e.new_py, py); push!(sc_e.new_pz, pz)
                                    push!(sc_e.new_up, uxe); push!(sc_e.new_vp, uye); push!(sc_e.new_wp, uze)
                                    push!(sc_e.new_qp, qp_e)
                                end
                            end
                        end
                    end

                    if replenish_thermal_electrons
                        charge_ratio = q_abs_i / q_abs_e
                        ne_match = charge_ratio * n_loc
                        flux_e_eq = LP.drifting_maxwellian_inward_flux(ne_match, u_in_e, vthe_loc[d])
                        excess_flux_e = max(0.0, flux_e_eq - charge_ratio * max(flux_i, 0.0))
                        if excess_flux_e > 0.0
                            w_macro_e = (ne_match * vol_cell) / ppc_tot_e
                            if w_macro_e > 0.0
                                expected_ex = (excess_flux_e * area_face * dt) / w_macro_e
                                np_ex = floor(Int, expected_ex) + (rand(rng) < (expected_ex - floor(expected_ex)) ? 1 : 0)
                                if np_ex > 0
                                    qp_ex = q_sign_e * q_abs_e * w_macro_e
                                    for _ in 1:np_ex
                                        vn_e = LP.sample_drifting_maxwellian_flux(u_in_e, vthe_loc[d], rng)
                                        dist_e = min(vn_e * rand(rng) * dt, max_dist)
                                        px = d == 1 ? clamp(face_coord + sgn_in * dist_e, plo[1], prevfloat(phi[1])) : (plo[1] + (i + rand(rng)) * dx[1])
                                        py = d == 2 ? clamp(face_coord + sgn_in * dist_e, plo[2], prevfloat(phi[2])) : (plo[2] + (j + rand(rng)) * dx[2])
                                        pz = is_fake_2d ? 0.0 : (d == 3 ? clamp(face_coord + sgn_in * dist_e, plo[3], prevfloat(phi[3])) : (plo[3] + (k + rand(rng)) * dx[3]))
                                        uxe = d == 1 ? (sgn_in * vn_e) : (ue_loc[1] + vthe_loc[1] * randn(rng))
                                        uye = d == 2 ? (sgn_in * vn_e) : (ue_loc[2] + vthe_loc[2] * randn(rng))
                                        uze = d == 3 ? (sgn_in * vn_e) : (ue_loc[3] + vthe_loc[3] * randn(rng))
                                        push!(sc_e.new_px, px); push!(sc_e.new_py, py); push!(sc_e.new_pz, pz)
                                        push!(sc_e.new_up, uxe); push!(sc_e.new_vp, uye); push!(sc_e.new_wp, uze)
                                        push!(sc_e.new_qp, qp_ex)
                                    end
                                end
                            end
                        end
                    end
                end
            end

            n_added_i += _gpu_scatter_scratch_pairs!(sp_ion, backend, lev, gidx, tidx, my_rank, sc_i)
            n_added_e += _gpu_scatter_scratch_pairs!(sp_elec, backend, lev, gidx, tidx, my_rank, sc_e)
        end
        is_mpi = AMReX.parallel_nprocs() > 1
        any_i = is_mpi ? (AMReX.parallel_reduce_sum_long(Int64(n_added_i)) > 0) : (n_added_i > 0)
        any_e = is_mpi ? (AMReX.parallel_reduce_sum_long(Int64(n_added_e)) > 0) : (n_added_e > 0)
        any_i && AMReX.redistribute!(sp_ion.pc)
        any_e && AMReX.redistribute!(sp_elec.pc)
    end
    return n_added_i + n_added_e
end

# ---------------------------------------------------------------------------
# 5. Intrinsic B0 & External Coils
# ---------------------------------------------------------------------------

@kernel function _populate_b0_kernel!(
        d_mf, f, @Const(off::Float64), @Const(zfix::Float64),
        @Const(plo::NTuple{3, Float64}), @Const(dx::NTuple{3, Float64}),
        @Const(is_fake_2d::Bool), @Const(fx::Int), @Const(fy::Int), @Const(fz::Int), @Const(nf::Int),
    )
    lin = @index(Global, Linear)
    if lin <= fx * fy * fz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, fx, fy, fz)
        em = @inbounds d_mf[fab_idx]
        arr = em.arr
        dims = size(arr.data)
        if tx0 < dims[1] && ty0 < dims[2] && tz0 < dims[3]
            i = Int(arr.lo[1]) + tx0
            j = Int(arr.lo[2]) + ty0
            k = Int(arr.lo[3]) + tz0
            x = plo[1] + (i + off) * dx[1]
            y = plo[2] + (j + off) * dx[2]
            z = is_fake_2d ? zfix : (plo[3] + (k + off) * dx[3])
            b = LP.eval_b0(f, x, y, z)
            @inbounds begin
                arr[i, j, k, 1] = b[1]
                arr[i, j, k, 2] = b[2]
                arr[i, j, k, 3] = b[3]
            end
        end
    end
end

function LP._gpu_populate_b0!(b0::LP.IntrinsicB0Fields, grid::LP.PICGrid)::Nothing
    f = b0.field
    zfix = LP._b0_center_z(f)
    is_bits = isbitstype(typeof(f))
    _with_ext_stream(; sync_on_exit = true) do
        backend = _grid_backend(grid)
        for lev in 0:(LP.n_levels(grid) - 1)
            plo = LP.prob_lo(grid, lev)
            dx = LP.cell_size(grid, lev)
            for (mf, off) in ((b0.node_B0[lev + 1], 0.0), (b0.center_B0[lev + 1], 0.5))
                if is_bits
                    d_mf, fdims = _get_desc_and_fabdims(mf)
                    fx = Int(fdims[1]); fy = Int(fdims[2]); fz = Int(fdims[3])
                    _launch_3d!(
                        _populate_b0_kernel!, backend, fx, fy, fz, d_mf.n_fabs,
                        d_mf, f, off, zfix, plo, dx, grid.is_fake_2d, fx, fy, fz, d_mf.n_fabs,
                    )
                else
                    pinned = AMReX.pinned_multifab(mf)
                    AMReX.each_fab(pinned; tiling = false) do _, _, arr
                        rx, ry, rz = axes(arr, 1), axes(arr, 2), axes(arr, 3)
                        @inbounds for k in rz, j in ry, i in rx
                            x = plo[1] + (i + off) * dx[1]
                            y = plo[2] + (j + off) * dx[2]
                            z = grid.is_fake_2d ? zfix : (plo[3] + (k + off) * dx[3])
                            b = LP.eval_b0(f, x, y, z)
                            arr[i, j, k, 1] = b[1]
                            arr[i, j, k, 2] = b[2]
                            arr[i, j, k, 3] = b[3]
                        end
                    end
                    AMReX.copy_mf_to_device!(mf, pinned; nghost = -1, sync = true)
                end
            end
        end
    end
    return nothing
end

@kernel function _total_node_B_kernel!(
        d_dst, d_a, d_b, @Const(fx::Int), @Const(fy::Int), @Const(fz::Int), @Const(nf::Int),
    )
    lin = @index(Global, Linear)
    if lin <= fx * fy * fz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, fx, fy, fz)
        ed = @inbounds d_dst[fab_idx]
        out = ed.arr
        dims = size(out.data)
        if tx0 < dims[1] && ty0 < dims[2] && tz0 < dims[3]
            i = Int(out.lo[1]) + tx0
            j = Int(out.lo[2]) + ty0
            k = Int(out.lo[3]) + tz0
            a = @inbounds d_a[fab_idx].arr
            b = @inbounds d_b[fab_idx].arr
            @inbounds for c in 1:3
                out[i, j, k, c] = a[i, j, k, c] + b[i, j, k, c]
            end
        end
    end
end

function LP._gpu_total_node_B!(b0::LP.IntrinsicB0Fields, node_B)::Nothing
    _with_ext_stream(; sync_on_exit = true) do
        for lev in eachindex(node_B)
            dst = b0.node_B_tot[lev]
            d_dst, fdims = _get_desc_and_fabdims(dst)
            d_a = _get_desc(node_B[lev])
            d_b = _get_desc(b0.node_B0[lev])
            backend = KA.get_backend(d_dst.entries)
            fx = Int(fdims[1]); fy = Int(fdims[2]); fz = Int(fdims[3])
            _launch_3d!(
                _total_node_B_kernel!, backend, fx, fy, fz, d_dst.n_fabs,
                d_dst, d_a, d_b, fx, fy, fz, d_dst.n_fabs,
            )
        end
    end
    return nothing
end

function LP._gpu_populate_coil_fields!(
        grid::LP.PICGrid, field::LP.ExternalCoilField,
        center_B_ext, node_B_ext, node_E_ext, t::Float64,
    )::Nothing
    is_fake_2d = grid.is_fake_2d
    scales = Tuple{Float64, Float64}[LP.eval_waveform(wf, t) for wf in field.waveforms]
    _with_ext_stream(; sync_on_exit = true) do
        for lev in 0:(LP.n_levels(grid) - 1)
            plo = LP.prob_lo(grid, lev)
            dx = LP.cell_size(grid, lev)
            pcB = AMReX.pinned_multifab(center_B_ext[lev + 1])
            AMReX.each_fab(pcB; tiling = false) do _, _, arr
                frx, fry, frz = axes(arr)[1:3]
                @inbounds for k in frz, j in fry, i in frx
                    xc = plo[1] + (i + 0.5) * dx[1]
                    yc = plo[2] + (j + 0.5) * dx[2]
                    zc = is_fake_2d ? 0.0 : (plo[3] + (k + 0.5) * dx[3])
                    b, _ = LP.eval_coil_BE(field, scales, xc, yc, zc)
                    arr[i, j, k, 1] = b[1]; arr[i, j, k, 2] = b[2]; arr[i, j, k, 3] = b[3]
                end
            end
            AMReX.copy_mf_to_device!(center_B_ext[lev + 1], pcB; nghost = -1, sync = true)

            pnB = AMReX.pinned_multifab(node_B_ext[lev + 1])
            pnE = AMReX.pinned_multifab(node_E_ext[lev + 1])
            AMReX.each_fab(pnB; tiling = false) do mfi, _, arr_b
                arr_e = AMReX.array4(pnE, mfi)
                frx, fry, frz = axes(arr_b)[1:3]
                @inbounds for k in frz, j in fry, i in frx
                    xn = plo[1] + i * dx[1]
                    yn = plo[2] + j * dx[2]
                    zn = is_fake_2d ? 0.0 : (plo[3] + k * dx[3])
                    b, e = LP.eval_coil_BE(field, scales, xn, yn, zn)
                    arr_b[i, j, k, 1] = b[1]; arr_b[i, j, k, 2] = b[2]; arr_b[i, j, k, 3] = b[3]
                    arr_e[i, j, k, 1] = e[1]; arr_e[i, j, k, 2] = e[2]; arr_e[i, j, k, 3] = e[3]
                end
            end
            AMReX.copy_mf_to_device!(node_B_ext[lev + 1], pnB; nghost = -1, sync = true)
            AMReX.copy_mf_to_device!(node_E_ext[lev + 1], pnE; nghost = -1, sync = true)
        end
    end
    return nothing
end

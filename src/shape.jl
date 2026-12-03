# B-spline interpolation weights matching GridUtility.h
# (Geometric shapes including ParaboloidShape are imported from LingXiaoBase.)

# ---------------------------------------------------------------------------
# Node & Cell B-Spline Interpolation (CIC order=1, TSC order=2, PCS order=3)
# ---------------------------------------------------------------------------

"""
    find_node_interpolation_cic(x, y, z, plo, inv_dx, is_fake_2d)

Compute lower-left node index `(i0, j0, k0)`, fractional shift `(sx, sy, sz)`,
and `2x2x2` trilinear CIC weights `W[ii, jj, kk]` (1-indexed: `ii, jj, kk in 1:2`).
When `is_fake_2d == true`, `k0 = 0`, `sz = 0.0`, and `W[:, :, 2] = 0.0`.
"""
@inline function find_node_interpolation_cic(
        x::T, y::T, z::T,
        plo::NTuple{3, T}, inv_dx::NTuple{3, T},
        is_fake_2d::Bool,
    ) where {T <: AbstractFloat}
    z0 = zero(T)
    o1 = one(T)
    lx = (x - plo[1]) * inv_dx[1]
    ly = (y - plo[2]) * inv_dx[2]
    i0 = unsafe_trunc(Int, floor(lx))
    j0 = unsafe_trunc(Int, floor(ly))
    sx = lx - i0
    sy = ly - j0

    if is_fake_2d
        k0 = 0
        sz = z0
    else
        lz = (z - plo[3]) * inv_dx[3]
        k0 = unsafe_trunc(Int, floor(lz))
        sz = lz - k0
    end

    wx0 = o1 - sx
    wx1 = sx
    wy0 = o1 - sy
    wy1 = sy

    if is_fake_2d
        return (i0, j0, k0), (sx, sy, sz), (
            (wx0 * wy0, wx1 * wy0, wx0 * wy1, wx1 * wy1),
            (z0, z0, z0, z0),
        )
    end

    wz0 = o1 - sz
    wz1 = sz

    w000 = wx0 * wy0 * wz0
    w100 = wx1 * wy0 * wz0
    w010 = wx0 * wy1 * wz0
    w110 = wx1 * wy1 * wz0
    w001 = wx0 * wy0 * wz1
    w101 = wx1 * wy0 * wz1
    w011 = wx0 * wy1 * wz1
    w111 = wx1 * wy1 * wz1

    return (i0, j0, k0), (sx, sy, sz), (
        (w000, w100, w010, w110),
        (w001, w101, w011, w111),
    )
end

"""
    bspline_weights_1d(pos_norm, ::Val{Order})

1D B-spline weights for Order 1 (CIC, 2 pts), Order 2 (TSC, 3 pts), Order 3 (PCS, 4 pts).
Returns `(base_idx, weights_tuple)`.
"""
@inline function bspline_weights_1d(pos_norm::T, ::Val{1}) where {T <: AbstractFloat}
    i0 = unsafe_trunc(Int, floor(pos_norm))
    s = pos_norm - i0
    return i0, (one(T) - s, s)
end

@inline function bspline_weights_1d(pos_norm::T, ::Val{2}) where {T <: AbstractFloat}
    # Nearest node index i_near = round(pos_norm)
    half = T(0.5)
    i_near = unsafe_trunc(Int, floor(pos_norm + half))
    d = pos_norm - i_near # in [-0.5, 0.5)
    w_m1 = half * (half - d)^2
    w_0 = T(0.75) - d^2
    w_p1 = half * (half + d)^2
    return i_near - 1, (w_m1, w_0, w_p1)
end

@inline function bspline_weights_1d(pos_norm::T, ::Val{3}) where {T <: AbstractFloat}
    i0 = unsafe_trunc(Int, floor(pos_norm))
    s = pos_norm - i0 # in [0, 1)
    inv6 = one(T) / T(6)
    w_m1 = (one(T) - s)^3 * inv6
    w_0 = (T(4) - T(6) * s^2 + T(3) * s^3) * inv6
    w_p1 = (one(T) + T(3) * s + T(3) * s^2 - T(3) * s^3) * inv6
    w_p2 = s^3 * inv6
    return i0 - 1, (w_m1, w_0, w_p1, w_p2)
end

"""
    interpolate_node_vector_cic(arr, i0, j0, k0, weights, is_fake_2d, comp_offset=1)

Interpolate a 3-component vector field `(fx, fy, fz)` from a node-centered `OffsetArray`
using the `weights` returned by `find_node_interpolation_cic`.
"""
@inline Base.@propagate_inbounds function interpolate_node_vector_cic(
        arr, i0::Int, j0::Int, k0::Int,
        weights, is_fake_2d::Bool, comp_offset::Int = 1
    )
    w_lo, w_hi = weights
    w000, w100, w010, w110 = w_lo
    cx = comp_offset
    cy = comp_offset + 1
    cz = comp_offset + 2

    fx = w000 * arr[i0, j0, k0, cx] +
        w100 * arr[i0 + 1, j0, k0, cx] +
        w010 * arr[i0, j0 + 1, k0, cx] +
        w110 * arr[i0 + 1, j0 + 1, k0, cx]
    fy = w000 * arr[i0, j0, k0, cy] +
        w100 * arr[i0 + 1, j0, k0, cy] +
        w010 * arr[i0, j0 + 1, k0, cy] +
        w110 * arr[i0 + 1, j0 + 1, k0, cy]
    fz = w000 * arr[i0, j0, k0, cz] +
        w100 * arr[i0 + 1, j0, k0, cz] +
        w010 * arr[i0, j0 + 1, k0, cz] +
        w110 * arr[i0 + 1, j0 + 1, k0, cz]

    if !is_fake_2d
        w001, w101, w011, w111 = w_hi
        k1 = k0 + 1
        fx += w001 * arr[i0, j0, k1, cx] +
            w101 * arr[i0 + 1, j0, k1, cx] +
            w011 * arr[i0, j0 + 1, k1, cx] +
            w111 * arr[i0 + 1, j0 + 1, k1, cx]
        fy += w001 * arr[i0, j0, k1, cy] +
            w101 * arr[i0 + 1, j0, k1, cy] +
            w011 * arr[i0, j0 + 1, k1, cy] +
            w111 * arr[i0 + 1, j0 + 1, k1, cy]
        fz += w001 * arr[i0, j0, k1, cz] +
            w101 * arr[i0 + 1, j0, k1, cz] +
            w011 * arr[i0, j0 + 1, k1, cz] +
            w111 * arr[i0 + 1, j0 + 1, k1, cz]
    end

    return (fx, fy, fz)
end

"""
    deposit_node_vector_cic!(arr, i0, j0, k0, weights, val::NTuple{3,Float64}, is_fake_2d, comp_offset=1)

Deposit a 3-component vector `(vx, vy, vz)` onto a node-centered `OffsetArray`.
"""
@inline Base.@propagate_inbounds function deposit_node_vector_cic!(
        arr, i0::Int, j0::Int, k0::Int,
        weights, val::NTuple{3, T}, is_fake_2d::Bool, comp_offset::Int = 1,
    ) where {T <: AbstractFloat}
    w_lo, w_hi = weights
    w000, w100, w010, w110 = w_lo
    vx, vy, vz = val
    cx = comp_offset
    cy = comp_offset + 1
    cz = comp_offset + 2

    arr[i0, j0, k0, cx] += w000 * vx
    arr[i0 + 1, j0, k0, cx] += w100 * vx
    arr[i0, j0 + 1, k0, cx] += w010 * vx
    arr[i0 + 1, j0 + 1, k0, cx] += w110 * vx

    arr[i0, j0, k0, cy] += w000 * vy
    arr[i0 + 1, j0, k0, cy] += w100 * vy
    arr[i0, j0 + 1, k0, cy] += w010 * vy
    arr[i0 + 1, j0 + 1, k0, cy] += w110 * vy

    arr[i0, j0, k0, cz] += w000 * vz
    arr[i0 + 1, j0, k0, cz] += w100 * vz
    arr[i0, j0 + 1, k0, cz] += w010 * vz
    arr[i0 + 1, j0 + 1, k0, cz] += w110 * vz

    if !is_fake_2d
        w001, w101, w011, w111 = w_hi
        k1 = k0 + 1
        arr[i0, j0, k1, cx] += w001 * vx
        arr[i0 + 1, j0, k1, cx] += w101 * vx
        arr[i0, j0 + 1, k1, cx] += w011 * vx
        arr[i0 + 1, j0 + 1, k1, cx] += w111 * vx

        arr[i0, j0, k1, cy] += w001 * vy
        arr[i0 + 1, j0, k1, cy] += w101 * vy
        arr[i0, j0 + 1, k1, cy] += w011 * vy
        arr[i0 + 1, j0 + 1, k1, cy] += w111 * vy

        arr[i0, j0, k1, cz] += w001 * vz
        arr[i0 + 1, j0, k1, cz] += w101 * vz
        arr[i0, j0 + 1, k1, cz] += w011 * vz
        arr[i0 + 1, j0 + 1, k1, cz] += w111 * vz
    end
    return nothing
end

"""
    deposit_node_scalar_cic!(arr, i0, j0, k0, weights, val::Float64, is_fake_2d, comp=1)
"""
@inline Base.@propagate_inbounds function deposit_node_scalar_cic!(
        arr, i0::Int, j0::Int, k0::Int,
        weights, val::T, is_fake_2d::Bool, comp::Int = 1,
    ) where {T <: AbstractFloat}
    w_lo, w_hi = weights
    w000, w100, w010, w110 = w_lo
    arr[i0, j0, k0, comp] += w000 * val
    arr[i0 + 1, j0, k0, comp] += w100 * val
    arr[i0, j0 + 1, k0, comp] += w010 * val
    arr[i0 + 1, j0 + 1, k0, comp] += w110 * val

    if !is_fake_2d
        w001, w101, w011, w111 = w_hi
        k1 = k0 + 1
        arr[i0, j0, k1, comp] += w001 * val
        arr[i0 + 1, j0, k1, comp] += w101 * val
        arr[i0, j0 + 1, k1, comp] += w011 * val
        arr[i0 + 1, j0 + 1, k1, comp] += w111 * val
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Generic Order B-Spline Gather & Deposit Helpers (Val(1)=CIC, Val(2)=TSC, Val(3)=PCS)
# ---------------------------------------------------------------------------

"""
    interpolate_node_vector_bspline(arr, x, y, z, plo, inv_dx, is_fake_2d, ::Val{Order}, comp_offset=1)

Interpolate a 3-component nodal field `(fx, fy, fz)` at `(x, y, z)` using B-spline shape
weights of order `Order` (`Val(1)` CIC, `Val(2)` TSC, `Val(3)` PCS). Zero heap allocations.
"""
@inline Base.@propagate_inbounds function interpolate_node_vector_bspline(
        arr, x::T, y::T, z::T,
        plo::NTuple{3, T}, inv_dx::NTuple{3, T},
        is_fake_2d::Bool, ::Val{1}, comp_offset::Int = 1,
    )::NTuple{3, T} where {T <: AbstractFloat}
    (i0, j0, k0), _, w = find_node_interpolation_cic(x, y, z, plo, inv_dx, is_fake_2d)
    return interpolate_node_vector_cic(arr, i0, j0, k0, w, is_fake_2d, comp_offset)
end

@inline Base.@propagate_inbounds function interpolate_node_vector_bspline(
        arr, x::T, y::T, z::T,
        plo::NTuple{3, T}, inv_dx::NTuple{3, T},
        is_fake_2d::Bool, ::Val{Order}, comp_offset::Int = 1,
    )::NTuple{3, T} where {T <: AbstractFloat, Order}
    bx, wx = bspline_weights_1d((x - plo[1]) * inv_dx[1], Val(Order))
    by, wy = bspline_weights_1d((y - plo[2]) * inv_dx[2], Val(Order))
    cx = comp_offset
    cy = comp_offset + 1
    cz = comp_offset + 2
    fx = zero(T)
    fy = zero(T)
    fz = zero(T)
    n_pts = Order + 1
    if is_fake_2d
        for jj in 1:n_pts
            wyj = wy[jj]
            j = by + jj - 1
            for ii in 1:n_pts
                wijk = wx[ii] * wyj
                i = bx + ii - 1
                fx += wijk * arr[i, j, 0, cx]
                fy += wijk * arr[i, j, 0, cy]
                fz += wijk * arr[i, j, 0, cz]
            end
        end
    else
        bz, wz = bspline_weights_1d((z - plo[3]) * inv_dx[3], Val(Order))
        for kk in 1:n_pts
            wzk = wz[kk]
            k = bz + kk - 1
            for jj in 1:n_pts
                wyjk = wy[jj] * wzk
                j = by + jj - 1
                for ii in 1:n_pts
                    wijk = wx[ii] * wyjk
                    i = bx + ii - 1
                    fx += wijk * arr[i, j, k, cx]
                    fy += wijk * arr[i, j, k, cy]
                    fz += wijk * arr[i, j, k, cz]
                end
            end
        end
    end
    return (fx, fy, fz)
end

"""
    deposit_node_vector_bspline!(arr, x, y, z, plo, inv_dx, val::NTuple{3, Float64}, is_fake_2d, ::Val{Order}, comp_offset=1)

Deposit a 3-component vector `val` at `(x, y, z)` onto nodal `arr` with B-spline order `Order`.
"""
@inline Base.@propagate_inbounds function deposit_node_vector_bspline!(
        arr, x::T, y::T, z::T,
        plo::NTuple{3, T}, inv_dx::NTuple{3, T},
        val::NTuple{3, T}, is_fake_2d::Bool, ::Val{1}, comp_offset::Int = 1,
    ) where {T <: AbstractFloat}
    (i0, j0, k0), _, w = find_node_interpolation_cic(x, y, z, plo, inv_dx, is_fake_2d)
    return deposit_node_vector_cic!(arr, i0, j0, k0, w, val, is_fake_2d, comp_offset)
end

@inline Base.@propagate_inbounds function deposit_node_vector_bspline!(
        arr, x::T, y::T, z::T,
        plo::NTuple{3, T}, inv_dx::NTuple{3, T},
        val::NTuple{3, T}, is_fake_2d::Bool, ::Val{Order}, comp_offset::Int = 1,
    ) where {T <: AbstractFloat, Order}
    bx, wx = bspline_weights_1d((x - plo[1]) * inv_dx[1], Val(Order))
    by, wy = bspline_weights_1d((y - plo[2]) * inv_dx[2], Val(Order))
    vx, vy, vz = val
    cx = comp_offset
    cy = comp_offset + 1
    cz = comp_offset + 2
    n_pts = Order + 1
    if is_fake_2d
        for jj in 1:n_pts
            wyj = wy[jj]
            j = by + jj - 1
            for ii in 1:n_pts
                wijk = wx[ii] * wyj
                i = bx + ii - 1
                arr[i, j, 0, cx] += wijk * vx
                arr[i, j, 0, cy] += wijk * vy
                arr[i, j, 0, cz] += wijk * vz
            end
        end
    else
        bz, wz = bspline_weights_1d((z - plo[3]) * inv_dx[3], Val(Order))
        for kk in 1:n_pts
            wzk = wz[kk]
            k = bz + kk - 1
            for jj in 1:n_pts
                wyjk = wy[jj] * wzk
                j = by + jj - 1
                for ii in 1:n_pts
                    wijk = wx[ii] * wyjk
                    i = bx + ii - 1
                    arr[i, j, k, cx] += wijk * vx
                    arr[i, j, k, cy] += wijk * vy
                    arr[i, j, k, cz] += wijk * vz
                end
            end
        end
    end
    return nothing
end

"""
    deposit_node_scalar_bspline!(arr, x, y, z, plo, inv_dx, val::Float64, is_fake_2d, ::Val{Order}, comp=1)

Deposit a scalar `val` at `(x, y, z)` onto nodal `arr` component `comp` with B-spline order `Order`.
"""
@inline Base.@propagate_inbounds function deposit_node_scalar_bspline!(
        arr, x::T, y::T, z::T,
        plo::NTuple{3, T}, inv_dx::NTuple{3, T},
        val::T, is_fake_2d::Bool, ::Val{1}, comp::Int = 1,
    ) where {T <: AbstractFloat}
    (i0, j0, k0), _, w = find_node_interpolation_cic(x, y, z, plo, inv_dx, is_fake_2d)
    return deposit_node_scalar_cic!(arr, i0, j0, k0, w, val, is_fake_2d, comp)
end

@inline Base.@propagate_inbounds function deposit_node_scalar_bspline!(
        arr, x::T, y::T, z::T,
        plo::NTuple{3, T}, inv_dx::NTuple{3, T},
        val::T, is_fake_2d::Bool, ::Val{Order}, comp::Int = 1,
    ) where {T <: AbstractFloat, Order}
    bx, wx = bspline_weights_1d((x - plo[1]) * inv_dx[1], Val(Order))
    by, wy = bspline_weights_1d((y - plo[2]) * inv_dx[2], Val(Order))
    n_pts = Order + 1
    if is_fake_2d
        for jj in 1:n_pts
            wyj = wy[jj]
            j = by + jj - 1
            for ii in 1:n_pts
                arr[bx + ii - 1, j, 0, comp] += (wx[ii] * wyj) * val
            end
        end
    else
        bz, wz = bspline_weights_1d((z - plo[3]) * inv_dx[3], Val(Order))
        for kk in 1:n_pts
            wzk = wz[kk]
            k = bz + kk - 1
            for jj in 1:n_pts
                wyjk = wy[jj] * wzk
                j = by + jj - 1
                for ii in 1:n_pts
                    arr[bx + ii - 1, j, k, comp] += (wx[ii] * wyjk) * val
                end
            end
        end
    end
    return nothing
end

"""
    deposit_node_moments_bspline!(mom_arr, x, y, z, plo, inv_dx, vals::NTuple{N, Float64}, is_fake_2d, ::Val{Order})

Deposit all `N` particle moment values in `vals` onto nodal `mom_arr` using B-spline order `Order`.
"""
@inline Base.@propagate_inbounds function deposit_node_moments_bspline!(
        mom_arr, x::T, y::T, z::T,
        plo::NTuple{3, T}, inv_dx::NTuple{3, T},
        vals::NTuple{N, T}, is_fake_2d::Bool, ::Val{1},
    ) where {T <: AbstractFloat, N}
    (i0, j0, k0), _, weights = find_node_interpolation_cic(x, y, z, plo, inv_dx, is_fake_2d)
    w_lo, w_hi = weights
    w000, w100, w010, w110 = w_lo
    for c in 1:N
        vc = vals[c]
        mom_arr[i0, j0, k0, c] += w000 * vc
        mom_arr[i0 + 1, j0, k0, c] += w100 * vc
        mom_arr[i0, j0 + 1, k0, c] += w010 * vc
        mom_arr[i0 + 1, j0 + 1, k0, c] += w110 * vc
    end
    if !is_fake_2d
        w001, w101, w011, w111 = w_hi
        k1 = k0 + 1
        for c in 1:N
            vc = vals[c]
            mom_arr[i0, j0, k1, c] += w001 * vc
            mom_arr[i0 + 1, j0, k1, c] += w101 * vc
            mom_arr[i0, j0 + 1, k1, c] += w011 * vc
            mom_arr[i0 + 1, j0 + 1, k1, c] += w111 * vc
        end
    end
    return nothing
end

@inline Base.@propagate_inbounds function deposit_node_moments_bspline!(
        mom_arr, x::T, y::T, z::T,
        plo::NTuple{3, T}, inv_dx::NTuple{3, T},
        vals::NTuple{N, T}, is_fake_2d::Bool, ::Val{Order},
    ) where {T <: AbstractFloat, N, Order}
    bx, wx = bspline_weights_1d((x - plo[1]) * inv_dx[1], Val(Order))
    by, wy = bspline_weights_1d((y - plo[2]) * inv_dx[2], Val(Order))
    n_pts = Order + 1
    if is_fake_2d
        for jj in 1:n_pts
            wyj = wy[jj]
            j = by + jj - 1
            for ii in 1:n_pts
                wijk = wx[ii] * wyj
                i = bx + ii - 1
                for c in 1:N
                    mom_arr[i, j, 0, c] += wijk * vals[c]
                end
            end
        end
    else
        bz, wz = bspline_weights_1d((z - plo[3]) * inv_dx[3], Val(Order))
        for kk in 1:n_pts
            wzk = wz[kk]
            k = bz + kk - 1
            for jj in 1:n_pts
                wyjk = wy[jj] * wzk
                j = by + jj - 1
                for ii in 1:n_pts
                    wijk = wx[ii] * wyjk
                    i = bx + ii - 1
                    for c in 1:N
                        mom_arr[i, j, k, c] += wijk * vals[c]
                    end
                end
            end
        end
    end
    return nothing
end

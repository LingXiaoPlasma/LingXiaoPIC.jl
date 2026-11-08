# Geometric shapes and B-spline particle-grid interpolation weights matching Shape.h / GridUtility.h

abstract type AbstractGeoShape end

struct BoxShape <: AbstractGeoShape
    lo::NTuple{3, Float64}
    hi::NTuple{3, Float64}
end

struct SphereShape <: AbstractGeoShape
    center::NTuple{3, Float64}
    radius::Float64
end

struct ShellShape <: AbstractGeoShape
    center::NTuple{3, Float64}
    r_inner::Float64
    r_outer::Float64
end

struct ParaboloidShape <: AbstractGeoShape
    nose::NTuple{3, Float64}
    axis::NTuple{3, Float64}   # unit vector pointing from nose toward tail
    flare_y::Float64
    flare_z::Float64
    height::Float64
end

@inline function contains_point(s::BoxShape, x::Float64, y::Float64, z::Float64, ndim::Int = 3)::Bool
    in_x = (x >= s.lo[1]) && (x <= s.hi[1])
    in_y = ndim < 2 || ((y >= s.lo[2]) && (y <= s.hi[2]))
    in_z = ndim < 3 || ((z >= s.lo[3]) && (z <= s.hi[3]))
    return in_x && in_y && in_z
end

@inline function contains_point(s::SphereShape, x::Float64, y::Float64, z::Float64, ndim::Int = 3)::Bool
    dx = x - s.center[1]
    dy = ndim >= 2 ? (y - s.center[2]) : 0.0
    dz = ndim >= 3 ? (z - s.center[3]) : 0.0
    return (dx * dx + dy * dy + dz * dz) <= s.radius * s.radius
end

@inline function contains_point(s::ShellShape, x::Float64, y::Float64, z::Float64, ndim::Int = 3)::Bool
    dx = x - s.center[1]
    dy = ndim >= 2 ? (y - s.center[2]) : 0.0
    dz = ndim >= 3 ? (z - s.center[3]) : 0.0
    r2 = dx * dx + dy * dy + dz * dz
    return (r2 >= s.r_inner * s.r_inner) && (r2 <= s.r_outer * s.r_outer)
end

@inline function contains_point(s::ParaboloidShape, x::Float64, y::Float64, z::Float64, ndim::Int = 3)::Bool
    rx = x - s.nose[1]
    ry = ndim >= 2 ? (y - s.nose[2]) : 0.0
    rz = ndim >= 3 ? (z - s.nose[3]) : 0.0
    proj = rx * s.axis[1] + ry * s.axis[2] + rz * s.axis[3]
    if proj < 0.0 || proj > s.height
        return false
    end
    px = rx - proj * s.axis[1]
    py = ry - proj * s.axis[2]
    pz = rz - proj * s.axis[3]
    r_perp2 = px * px + py * py + pz * pz
    r_allow = s.flare_y * sqrt(max(0.0, proj))
    return r_perp2 <= r_allow * r_allow
end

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
        x::Float64, y::Float64, z::Float64,
        plo::NTuple{3, Float64}, inv_dx::NTuple{3, Float64},
        is_fake_2d::Bool
    )
    lx = (x - plo[1]) * inv_dx[1]
    ly = (y - plo[2]) * inv_dx[2]
    i0 = unsafe_trunc(Int, floor(lx))
    j0 = unsafe_trunc(Int, floor(ly))
    sx = lx - i0
    sy = ly - j0

    if is_fake_2d
        k0 = 0
        sz = 0.0
    else
        lz = (z - plo[3]) * inv_dx[3]
        k0 = unsafe_trunc(Int, floor(lz))
        sz = lz - k0
    end

    wx0 = 1.0 - sx
    wx1 = sx
    wy0 = 1.0 - sy
    wy1 = sy
    wz0 = 1.0 - sz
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
    bspline_weights_1d(pos_norm::Float64, ::Val{Order})

1D B-spline weights for Order 1 (CIC, 2 pts), Order 2 (TSC, 3 pts), Order 3 (PCS, 4 pts).
Returns `(base_idx, weights_tuple)`.
"""
@inline function bspline_weights_1d(pos_norm::Float64, ::Val{1})
    i0 = unsafe_trunc(Int, floor(pos_norm))
    s = pos_norm - i0
    return i0, (1.0 - s, s)
end

@inline function bspline_weights_1d(pos_norm::Float64, ::Val{2})
    # Nearest node index i_near = round(pos_norm)
    i_near = unsafe_trunc(Int, floor(pos_norm + 0.5))
    d = pos_norm - i_near # in [-0.5, 0.5)
    w_m1 = 0.5 * (0.5 - d)^2
    w_0 = 0.75 - d^2
    w_p1 = 0.5 * (0.5 + d)^2
    return i_near - 1, (w_m1, w_0, w_p1)
end

@inline function bspline_weights_1d(pos_norm::Float64, ::Val{3})
    i0 = unsafe_trunc(Int, floor(pos_norm))
    s = pos_norm - i0 # in [0, 1)
    w_m1 = (1.0 - s)^3 / 6.0
    w_0 = (4.0 - 6.0 * s^2 + 3.0 * s^3) / 6.0
    w_p1 = (1.0 + 3.0 * s + 3.0 * s^2 - 3.0 * s^3) / 6.0
    w_p2 = s^3 / 6.0
    return i0 - 1, (w_m1, w_0, w_p1, w_p2)
end

"""
    interpolate_node_vector_cic(arr, i0, j0, k0, weights, is_fake_2d, comp_offset=1)

Interpolate a 3-component vector field `(fx, fy, fz)` from a node-centered `OffsetArray`
using the `weights` returned by `find_node_interpolation_cic`.
"""
@inline function interpolate_node_vector_cic(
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
@inline function deposit_node_vector_cic!(
        arr, i0::Int, j0::Int, k0::Int,
        weights, val::NTuple{3, Float64}, is_fake_2d::Bool, comp_offset::Int = 1
    )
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
@inline function deposit_node_scalar_cic!(
        arr, i0::Int, j0::Int, k0::Int,
        weights, val::Float64, is_fake_2d::Bool, comp::Int = 1
    )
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

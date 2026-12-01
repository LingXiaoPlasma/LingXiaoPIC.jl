# High-Order Zero-Allocation Gridded Field Interpolation & Analytical Derivatives via FastInterpolations.jl

"""
    extract_level_grid_data(grid::PICGrid, mf::AMReX.JlMultiFab;
                            lev::Int=0, comp::Int=1, nodal::Union{Nothing, Bool}=nothing)

Extract the physical coordinate ranges and a dense array for component `comp` (`1`-based)
of `mf` on level `lev`. Returns `(axes_tuple, data_array)` suitable for `FastInterpolations`.
"""
function extract_level_grid_data(
        grid::PICGrid, mf::AMReX.JlMultiFab;
        lev::Int = 0, comp::Int = 1, nodal::Union{Nothing, Bool} = nothing
    )
    geom = AMReX.geometry(grid, lev)
    dom = AMReX.domain(geom)
    rx_d, ry_d, rz_d = AMReX.bounds(dom)
    plo = AMReX.prob_lo(grid, lev)
    phi = AMReX.prob_hi(grid, lev)
    dx = AMReX.cell_size(grid, lev)

    ba = AMReX.box_array(mf)
    b0 = AMReX.get_box(ba, Int32(0))
    is_nod = nodal === nothing ? AMReX.is_nodal(b0, Int32(0)) : nodal

    nx_c = length(rx_d)
    ny_c = length(ry_d)
    nz_c = length(rz_d)

    if is_nod
        xr = range(plo[1], phi[1]; length = nx_c + 1)
        yr = range(plo[2], phi[2]; length = ny_c + 1)
        zr = range(plo[3], phi[3]; length = nz_c + 1)
        i_off, j_off, k_off = first(rx_d), first(ry_d), first(rz_d)
    else
        xr = range(plo[1] + 0.5 * dx[1], phi[1] - 0.5 * dx[1]; length = nx_c)
        yr = range(plo[2] + 0.5 * dx[2], phi[2] - 0.5 * dx[2]; length = ny_c)
        zr = range(plo[3] + 0.5 * dx[3], phi[3] - 0.5 * dx[3]; length = nz_c)
        i_off, j_off, k_off = first(rx_d), first(ry_d), first(rz_d)
    end

    src_mf = mf
    src_comp = comp
    if !AMReX.is_host_accessible(mf)
        pinned = AMReX.pinned_multifab(mf; ncomp = 1, nghost = 0)
        AMReX.copy_mf_to_host!(pinned, mf; scomp = comp - 1, dcomp = 0, ncomp = 1, nghost = 0, sync = true)
        src_mf = pinned
        src_comp = 1
    end

    if grid.is_fake_2d
        data = zeros(Float64, length(xr), length(yr))
        AMReX.each_fab(src_mf) do mfi, vbx, arr
            rx, ry, _ = AMReX.bounds(vbx)
            @inbounds for j in ry, i in rx
                ii = i - i_off + 1
                jj = j - j_off + 1
                if (1 <= ii <= size(data, 1)) && (1 <= jj <= size(data, 2))
                    data[ii, jj] = arr[i, j, 0, src_comp]
                end
            end
        end
        return ((xr, yr), data)
    else
        data = zeros(Float64, length(xr), length(yr), length(zr))
        AMReX.each_fab(src_mf) do mfi, vbx, arr
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for k in rz, j in ry, i in rx
                ii = i - i_off + 1
                jj = j - j_off + 1
                kk = k - k_off + 1
                if (1 <= ii <= size(data, 1)) && (1 <= jj <= size(data, 2)) && (1 <= kk <= size(data, 3))
                    data[ii, jj, kk] = arr[i, j, k, src_comp]
                end
            end
        end
        return ((xr, yr, zr), data)
    end
end

"""
    build_scalar_interpolant(grid::PICGrid, mf::AMReX.JlMultiFab;
                             lev::Int=0, comp::Int=1, method::Symbol=:cubic,
                             nodal::Union{Nothing, Bool}=nothing)

Construct a zero-allocation `FastInterpolations` 2D or 3D interpolant (`:linear`, `:quadratic`,
or `:cubic`) from component `comp` of `mf` on level `lev`.
"""
function build_scalar_interpolant(
        grid::PICGrid, mf::AMReX.JlMultiFab;
        lev::Int = 0, comp::Int = 1, method::Symbol = :cubic,
        nodal::Union{Nothing, Bool} = nothing
    )
    axes_tuple, data = extract_level_grid_data(grid, mf; lev = lev, comp = comp, nodal = nodal)
    is_per = grid.config.is_periodic
    if grid.is_fake_2d
        extrap = (
            is_per[1] ? FastInterpolations.WrapExtrap() : FastInterpolations.ClampExtrap(),
            is_per[2] ? FastInterpolations.WrapExtrap() : FastInterpolations.ClampExtrap(),
        )
    else
        extrap = (
            is_per[1] ? FastInterpolations.WrapExtrap() : FastInterpolations.ClampExtrap(),
            is_per[2] ? FastInterpolations.WrapExtrap() : FastInterpolations.ClampExtrap(),
            is_per[3] ? FastInterpolations.WrapExtrap() : FastInterpolations.ClampExtrap(),
        )
    end

    if method === :linear
        return FastInterpolations.linear_interp(axes_tuple, data; extrap = extrap)
    elseif method === :quadratic
        return FastInterpolations.quadratic_interp(axes_tuple, data; extrap = extrap)
    elseif method === :cubic
        return FastInterpolations.cubic_interp(axes_tuple, data; extrap = extrap)
    else
        throw(ArgumentError("Unsupported interpolation method: $method (expected :linear, :quadratic, or :cubic)"))
    end
end

"""
    VectorFieldInterpolant{IT}

Zero-allocation 3-component vector field interpolant backed by `FastInterpolations.jl`.
Callable as `vfi(x, y, z)` or `vfi(x, y, z, t)` returning `(fx, fy, fz)::NTuple{3, Float64}`.
"""
struct VectorFieldInterpolant{IT}
    itp_x::IT
    itp_y::IT
    itp_z::IT
    is_fake_2d::Bool
end

"""
    build_vector_field_interpolant(grid::PICGrid, mf::AMReX.JlMultiFab;
                                   lev::Int=0, method::Symbol=:cubic,
                                   nodal::Union{Nothing, Bool}=nothing) -> VectorFieldInterpolant

Build a 3-component `VectorFieldInterpolant` from a 3-component `MultiFab` (`node_B`, `center_B`, or `node_E`).
"""
function build_vector_field_interpolant(
        grid::PICGrid, mf::AMReX.JlMultiFab;
        lev::Int = 0, method::Symbol = :cubic,
        nodal::Union{Nothing, Bool} = nothing
    )
    itp_x = build_scalar_interpolant(grid, mf; lev = lev, comp = 1, method = method, nodal = nodal)
    itp_y = build_scalar_interpolant(grid, mf; lev = lev, comp = 2, method = method, nodal = nodal)
    itp_z = build_scalar_interpolant(grid, mf; lev = lev, comp = 3, method = method, nodal = nodal)
    return VectorFieldInterpolant(itp_x, itp_y, itp_z, grid.is_fake_2d)
end

function build_vector_field_interpolant(
        grid::PICGrid, mf::AMReX.JlMultiFab, lev::Int;
        method::Symbol = :cubic,
        is_node::Union{Nothing, Bool} = nothing,
        nodal::Union{Nothing, Bool} = is_node
    )
    return build_vector_field_interpolant(grid, mf; lev = lev, method = method, nodal = nodal)
end

@inline function (vfi::VectorFieldInterpolant)(x::Float64, y::Float64, z::Float64 = 0.0)::NTuple{3, Float64}
    if vfi.is_fake_2d
        pt = (x, y)
        return (vfi.itp_x(pt), vfi.itp_y(pt), vfi.itp_z(pt))
    else
        pt = (x, y, z)
        return (vfi.itp_x(pt), vfi.itp_y(pt), vfi.itp_z(pt))
    end
end

@inline function (vfi::VectorFieldInterpolant)(x::Float64, y::Float64, z::Float64, _t::Float64)::NTuple{3, Float64}
    return vfi(x, y, z)
end

"""
    field_jacobian(vfi::VectorFieldInterpolant, x::Float64, y::Float64, z::Float64=0.0) -> SMatrix{3, 3, Float64, 9}

Compute the exact analytical 3×3 Jacobian matrix `J_{ij} = ∂F_i / ∂x_j` at `(x, y, z)` using
`FastInterpolations.gradient` with zero heap allocations.
"""
@inline function field_jacobian(
        vfi::VectorFieldInterpolant, x::Float64, y::Float64, z::Float64 = 0.0
    )::SMatrix{3, 3, Float64, 9}
    if vfi.is_fake_2d
        pt = (x, y)
        gx1, gy1 = FastInterpolations.gradient(vfi.itp_x, pt)
        gx2, gy2 = FastInterpolations.gradient(vfi.itp_y, pt)
        gx3, gy3 = FastInterpolations.gradient(vfi.itp_z, pt)
        return SMatrix{3, 3, Float64, 9}(
            gx1, gx2, gx3,
            gy1, gy2, gy3,
            0.0, 0.0, 0.0
        )
    else
        pt = (x, y, z)
        gx1, gy1, gz1 = FastInterpolations.gradient(vfi.itp_x, pt)
        gx2, gy2, gz2 = FastInterpolations.gradient(vfi.itp_y, pt)
        gx3, gy3, gz3 = FastInterpolations.gradient(vfi.itp_z, pt)
        return SMatrix{3, 3, Float64, 9}(
            gx1, gx2, gx3,
            gy1, gy2, gy3,
            gz1, gz2, gz3
        )
    end
end

"""
    grad_field_magnitude(vfi::VectorFieldInterpolant, x::Float64, y::Float64, z::Float64=0.0) -> NTuple{3, Float64}

Compute the exact analytical gradient of the field magnitude `∇|B| = (∇B)ᵀ B / |B|` at `(x, y, z)`
for guiding-center drift diagnostics (`calc_guiding_center_drifts`).
"""
@inline function grad_field_magnitude(
        vfi::VectorFieldInterpolant, x::Float64, y::Float64, z::Float64 = 0.0
    )::NTuple{3, Float64}
    bx, by, bz = vfi(x, y, z)
    b_abs = sqrt(bx * bx + by * by + bz * bz)
    if b_abs <= 1.0e-30
        return (0.0, 0.0, 0.0)
    end
    inv_b = 1.0 / b_abs
    J = field_jacobian(vfi, x, y, z)
    db_dx = (bx * J[1, 1] + by * J[2, 1] + bz * J[3, 1]) * inv_b
    db_dy = (bx * J[1, 2] + by * J[2, 2] + bz * J[3, 2]) * inv_b
    db_dz = (bx * J[1, 3] + by * J[2, 3] + bz * J[3, 3]) * inv_b
    return (db_dx, db_dy, db_dz)
end

"""
    interpolate_along_line!(out::AbstractVector{Float64}, itp,
                            p_start::NTuple{3, Float64}, p_end::NTuple{3, Float64};
                            is_fake_2d::Bool=false)

Evaluate a 2D or 3D `FastInterpolations` scalar interpolant `itp` along `length(out)` uniformly
spaced points from `p_start` to `p_end` with zero heap allocations.
"""
function interpolate_along_line!(
        out::AbstractVector{Float64}, itp::IT,
        p_start::NTuple{3, Float64}, p_end::NTuple{3, Float64};
        is_fake_2d::Bool = false
    ) where {IT}
    n = length(out)
    if n == 0
        return out
    elseif n == 1
        out[1] = is_fake_2d ? itp((p_start[1], p_start[2])) : itp(p_start)
        return out
    end
    inv_nm1 = 1.0 / (n - 1)
    @inbounds for i in 1:n
        s = (i - 1) * inv_nm1
        x = p_start[1] + s * (p_end[1] - p_start[1])
        y = p_start[2] + s * (p_end[2] - p_start[2])
        if is_fake_2d
            out[i] = itp((x, y))
        else
            z = p_start[3] + s * (p_end[3] - p_start[3])
            out[i] = itp((x, y, z))
        end
    end
    return out
end

function interpolate_along_line!(
        out::AbstractMatrix{Float64}, vfi::VectorFieldInterpolant,
        p_start::NTuple{3, Float64}, p_end::NTuple{3, Float64}
    )
    size(out, 1) >= 3 || throw(DimensionMismatch("out must have at least 3 rows for VectorFieldInterpolant"))
    n = size(out, 2)
    if n == 0
        return out
    elseif n == 1
        vx, vy, vz = vfi(p_start[1], p_start[2], p_start[3])
        @inbounds begin
            out[1, 1] = vx
            out[2, 1] = vy
            out[3, 1] = vz
        end
        return out
    end
    inv_nm1 = 1.0 / (n - 1)
    @inbounds for i in 1:n
        s = (i - 1) * inv_nm1
        x = p_start[1] + s * (p_end[1] - p_start[1])
        y = p_start[2] + s * (p_end[2] - p_start[2])
        z = p_start[3] + s * (p_end[3] - p_start[3])
        vx, vy, vz = vfi(x, y, z)
        out[1, i] = vx
        out[2, i] = vy
        out[3, i] = vz
    end
    return out
end

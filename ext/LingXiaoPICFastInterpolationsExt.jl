module LingXiaoPICFastInterpolationsExt

using AMReX
using FastInterpolations: FastInterpolations
using LingXiaoPIC: LingXiaoPIC, PICGrid, VectorFieldInterpolant, extract_level_grid_data
using StaticArrays: SMatrix

function LingXiaoPIC.build_scalar_interpolant(
        grid::PICGrid,
        mf::AMReX.JlMultiFab;
        lev::Int = 0,
        comp::Int = 1,
        method::Symbol = :cubic,
        nodal::Union{Nothing, Bool} = nothing,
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
        throw(
            ArgumentError(
                "Unsupported interpolation method: $method (expected :linear, :quadratic, or :cubic)",
            ),
        )
    end
end

function LingXiaoPIC.build_vector_field_interpolant(
        grid::PICGrid,
        mf::AMReX.JlMultiFab;
        lev::Int = 0,
        method::Symbol = :cubic,
        nodal::Union{Nothing, Bool} = nothing,
    )
    itp_x = LingXiaoPIC.build_scalar_interpolant(
        grid, mf; lev = lev, comp = 1, method = method, nodal = nodal,
    )
    itp_y = LingXiaoPIC.build_scalar_interpolant(
        grid, mf; lev = lev, comp = 2, method = method, nodal = nodal,
    )
    itp_z = LingXiaoPIC.build_scalar_interpolant(
        grid, mf; lev = lev, comp = 3, method = method, nodal = nodal,
    )
    return VectorFieldInterpolant(itp_x, itp_y, itp_z, grid.is_fake_2d)
end

function LingXiaoPIC.build_vector_field_interpolant(
        grid::PICGrid,
        mf::AMReX.JlMultiFab,
        lev::Int;
        method::Symbol = :cubic,
        is_node::Union{Nothing, Bool} = nothing,
        nodal::Union{Nothing, Bool} = is_node,
    )
    return LingXiaoPIC.build_vector_field_interpolant(
        grid, mf; lev = lev, method = method, nodal = nodal,
    )
end

@inline function LingXiaoPIC.field_jacobian(
        vfi::VectorFieldInterpolant, x::Float64, y::Float64, z::Float64 = 0.0,
    )::SMatrix{3, 3, Float64, 9}
    if vfi.is_fake_2d
        pt = (x, y)
        gx1, gy1 = FastInterpolations.gradient(vfi.itp_x, pt)
        gx2, gy2 = FastInterpolations.gradient(vfi.itp_y, pt)
        gx3, gy3 = FastInterpolations.gradient(vfi.itp_z, pt)
        return SMatrix{3, 3, Float64, 9}(
            gx1, gx2, gx3,
            gy1, gy2, gy3,
            0.0, 0.0, 0.0,
        )
    else
        pt = (x, y, z)
        gx1, gy1, gz1 = FastInterpolations.gradient(vfi.itp_x, pt)
        gx2, gy2, gz2 = FastInterpolations.gradient(vfi.itp_y, pt)
        gx3, gy3, gz3 = FastInterpolations.gradient(vfi.itp_z, pt)
        return SMatrix{3, 3, Float64, 9}(
            gx1, gx2, gx3,
            gy1, gy2, gy3,
            gz1, gz2, gz3,
        )
    end
end

@inline function LingXiaoPIC.grad_field_magnitude(
        vfi::VectorFieldInterpolant, x::Float64, y::Float64, z::Float64 = 0.0,
    )::NTuple{3, Float64}
    bx, by, bz = vfi(x, y, z)
    b_abs = sqrt(bx * bx + by * by + bz * bz)
    if b_abs <= 1.0e-30
        return (0.0, 0.0, 0.0)
    end
    inv_b = 1.0 / b_abs
    J = LingXiaoPIC.field_jacobian(vfi, x, y, z)
    db_dx = (bx * J[1, 1] + by * J[2, 1] + bz * J[3, 1]) * inv_b
    db_dy = (bx * J[1, 2] + by * J[2, 2] + bz * J[3, 2]) * inv_b
    db_dz = (bx * J[1, 3] + by * J[2, 3] + bz * J[3, 3]) * inv_b
    return (db_dx, db_dy, db_dz)
end

end # module LingXiaoPICFastInterpolationsExt

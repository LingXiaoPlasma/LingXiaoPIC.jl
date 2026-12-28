# Arbitrary Inner Body Support (analytic shapes, CSG expressions, and closed triangle meshes)
# Mirrors FLEKS InnerBody.h / InnerBody.cpp and Grid.cpp normal precomputation.

"""
    load_body_mesh(path; units=NormalizedUnits(), scale=1.0, center=(0,0,0),
                   rot_deg=(0,0,0), z_slice=nothing) -> TriangleMeshShape{Float64}

Load a closed Wavefront `.obj` or ASCII/binary `.stl` surface mesh for use as
`GridConfig(; body_shape = ...)` or `Domain(; body_shape = ...)`.

Under MPI (`AMReX.parallel_nprocs() > 1`), rank 0 reads, transforms, and validates the mesh
and broadcasts the vertex/triangle buffers to all ranks before each rank builds its BVH and
2D slice locally. `center` and `z_slice` are converted with `to_code(units, :length, ...)`;
`scale` is a dimensionless factor (or a length quantity converted to code units).
"""
_mesh_scale_to_code(::AbstractUnitSystem, scale::Real)::Float64 = Float64(scale)

function load_body_mesh(
        path::AbstractString;
        units::AbstractUnitSystem = NormalizedUnits(),
        scale::Real = 1.0,
        center = (0.0, 0.0, 0.0),
        rot_deg = (0.0, 0.0, 0.0),
        z_slice::Union{Nothing, Real} = nothing,
    )::TriangleMeshShape{Float64}
    sc = _mesh_scale_to_code(units, scale)
    ctr = to_code(units, :length, _vec3(center))
    rot = _vec3(rot_deg)
    rot_f64 = (Float64(rot[1]), Float64(rot[2]), Float64(rot[3]))
    zs = z_slice === nothing ? nothing : Float64(to_code(units, :length, z_slice))

    if !(AMReX.amrex_initialized() && AMReX.parallel_nprocs() > 1)
        return load_triangle_mesh(
            path; scale = sc, center = ctr, rot_deg = rot_f64, z_slice = zs, FT = Float64,
        )
    end

    nprocs = Int(AMReX.parallel_nprocs())
    my_rank = Int(AMReX.mpi_rank())
    is_io = AMReX.parallel_ioprocessor()
    io_rank = Int(AMReX.parallel_reduce_sum_long(is_io ? Int64(my_rank) : Int64(0)))

    local verts::Vector{SVector{3, Float64}}
    local tris::Vector{SVector{3, Int32}}
    if is_io
        verts, tris, _ = LingXiaoBase._load_raw_triangle_mesh(
            path; scale = sc, center = ctr, rot_deg = rot_f64, FT = Float64,
        )
    else
        verts = SVector{3, Float64}[]
        tris = SVector{3, Int32}[]
    end

    n_verts = Int(AMReX.parallel_reduce_sum_long(is_io ? Int64(length(verts)) : Int64(0)))
    n_tris = Int(AMReX.parallel_reduce_sum_long(is_io ? Int64(length(tris)) : Int64(0)))

    if is_io
        n_peers = nprocs - 1
        reqs = AMReX.MPIRequestBuffer(2 * n_peers)
        slot = 0
        for r in 0:(nprocs - 1)
            r == my_rank && continue
            slot += 1
            AMReX.parallel_isend!(verts, r, 7101, reqs, slot)
            slot += 1
            AMReX.parallel_isend!(tris, r, 7102, reqs, slot)
        end
        AMReX.parallel_waitall!(reqs, slot)
    else
        resize!(verts, n_verts)
        resize!(tris, n_tris)
        reqs = AMReX.MPIRequestBuffer(2)
        AMReX.parallel_irecv!(verts, io_rank, 7101, reqs, 1)
        AMReX.parallel_irecv!(tris, io_rank, 7102, reqs, 2)
        AMReX.parallel_waitall!(reqs, 2)
    end

    return TriangleMeshShape(
        verts, tris;
        center = SVector{3, Float64}(ctr[1], ctr[2], ctr[3]),
        z_slice = zs,
    )
end

# ---------------------------------------------------------------------------
# High-Level Grid Inner-Body Queries & Validation Guards
# ---------------------------------------------------------------------------

"""
    is_body_sphere(grid::PICGrid) -> Bool

Return `true` when `grid` has an active spherical inner body (configured via
`body_radius` or `SphereShape`).
"""
@inline is_body_sphere(grid::PICGrid)::Bool = grid.body_is_sphere

"""
    body_bounds(grid::PICGrid) -> Tuple{NTuple{3, Float64}, NTuple{3, Float64}}

Return the axis-aligned bounding box `(lo, hi)` of the inner body in code units.
"""
@inline body_bounds(grid::PICGrid)::Tuple{NTuple{3, Float64}, NTuple{3, Float64}} =
    (grid.body_aabb_lo, grid.body_aabb_hi)

"""
    body_bounding_radius(grid::PICGrid) -> Float64

Return the bounding radius of the inner body around `grid.config.body_center` over active
finite dimensions.
"""
@inline body_bounding_radius(grid::PICGrid)::Float64 = grid.body_bounding_radius

@inline function _require_spherical_body(grid::PICGrid, feature::AbstractString)::Nothing
    if grid.config.use_body && !grid.body_is_sphere
        throw(
            ArgumentError(
                "$feature requires a spherical inner body (configure via `body_radius` or `SphereShape`).",
            ),
        )
    end
    return nothing
end

function _resolve_body_field_bc(grid::PICGrid, field_bc::FieldBCConfig)::BodyFieldBCType
    grid_mode = grid.config.body_field_bc
    mode = field_bc.body_mode
    mode == BODY_NONE && return grid_mode
    (grid_mode == BODY_NONE || grid_mode == mode) || throw(
        ArgumentError(
            "conflicting body field BCs: GridConfig.body_field_bc = $grid_mode but " *
                "FieldBCConfig.body_mode = $mode; set only one, or set both to the same value.",
        ),
    )
    return mode
end

"""
    is_inside_body(grid::PICGrid, x, y, z) -> Bool

Return `true` if point `(x, y, z)` (code units) lies strictly inside `grid`'s inner body
over its active dimensions (ignoring `z` in Fake-2D runs).
"""
function is_inside_body(grid::PICGrid, x::Real, y::Real, z::Real)::Bool
    grid.config.use_body || return false
    bcenter = grid.config.body_center
    brad2 = grid.config.body_radius^2
    return _point_inside_body(
        Float64(x), Float64(y), Float64(z),
        bcenter, brad2, grid.body_shape_eff,
        grid.body_aabb_lo, grid.body_aabb_hi, grid.is_fake_2d,
    )
end

"""
    query_body(grid::PICGrid, x, y, z) -> ShapeQuery{Float64}

Evaluate the signed distance (`< 0` inside, `> 0` outside), outward unit normal, and
closest exposed surface point on `grid`'s inner body at `(x, y, z)` (code units).
"""
function query_body(grid::PICGrid, x::Real, y::Real, z::Real)::ShapeQuery{Float64}
    grid.config.use_body || return ShapeQuery{Float64}(
        1.0, SVector(0.0, 0.0, 0.0), SVector(0.0, 0.0, 0.0),
    )
    dim = grid.is_fake_2d ? 2 : 3
    bshape = grid.body_shape_eff
    if bshape === nothing
        bc = grid.config.body_center
        return shape_query(
            SphereShape(bc, grid.config.body_radius), Float64(x), Float64(y), Float64(z), dim,
        )
    end
    return _query_body_concrete(bshape, Float64(x), Float64(y), Float64(z), dim)
end

@noinline function _query_body_concrete(
        bshape::BS, x::Float64, y::Float64, z::Float64, dim::Int,
    )::ShapeQuery{Float64} where {BS <: AbstractGeoShape}
    q = shape_query(bshape, x, y, z, dim)
    return ShapeQuery{Float64}(
        Float64(q.signed_dist),
        SVector{3, Float64}(Float64(q.normal[1]), Float64(q.normal[2]), Float64(q.normal[3])),
        SVector{3, Float64}(Float64(q.closest[1]), Float64(q.closest[2]), Float64(q.closest[3])),
    )
end

# ---------------------------------------------------------------------------
# Zero-Allocation Hot-Path Body SDF & Reflection Helpers (CPU + GPU)
# ---------------------------------------------------------------------------

@inline function _point_inside_body(
        x::FT, y::FT, z::FT,
        bcenter::NTuple{3, FT}, brad2::FT, ::Nothing,
        ::NTuple{3, FT}, ::NTuple{3, FT}, is_fake_2d::Bool,
    )::Bool where {FT <: AbstractFloat}
    dx = x - bcenter[1]
    dy = y - bcenter[2]
    dz = is_fake_2d ? zero(FT) : (z - bcenter[3])
    return (dx * dx + dy * dy + dz * dz) < brad2
end

@inline function _point_inside_body(
        x::FT, y::FT, z::FT,
        ::NTuple{3, FT}, ::FT, bshape::BS,
        bblo::NTuple{3, FT}, bbhi::NTuple{3, FT}, is_fake_2d::Bool,
    )::Bool where {FT <: AbstractFloat, BS <: AbstractGeoShape}
    if x < bblo[1] || x > bbhi[1] || y < bblo[2] || y > bbhi[2] ||
            (!is_fake_2d && (z < bblo[3] || z > bbhi[3]))
        return false
    end
    return signed_distance(bshape, x, y, z, is_fake_2d ? 2 : 3) < zero(FT)
end

@inline function _cell_overlaps_body(
        xlo::Float64, ylo::Float64, zlo::Float64,
        dx::NTuple{3, Float64},
        bcenter::NTuple{3, Float64}, brad2::Float64, ::Nothing,
        ::NTuple{3, Float64}, ::NTuple{3, Float64}, is_fake_2d::Bool,
    )::Bool
    cx = xlo - bcenter[1]
    cy = ylo - bcenter[2]
    min_x = (cx <= 0.0 <= cx + dx[1]) ? 0.0 : min(abs(cx), abs(cx + dx[1]))
    min_y = (cy <= 0.0 <= cy + dx[2]) ? 0.0 : min(abs(cy), abs(cy + dx[2]))
    min_z = if is_fake_2d
        0.0
    else
        cz = zlo - bcenter[3]
        (cz <= 0.0 <= cz + dx[3]) ? 0.0 : min(abs(cz), abs(cz + dx[3]))
    end
    return (min_x * min_x + min_y * min_y + min_z * min_z) < brad2
end

@inline function _cell_overlaps_body(
        xlo::Float64, ylo::Float64, zlo::Float64,
        dx::NTuple{3, Float64},
        ::NTuple{3, Float64}, ::Float64, ::BS,
        bblo::NTuple{3, Float64}, bbhi::NTuple{3, Float64}, is_fake_2d::Bool,
    )::Bool where {BS <: AbstractGeoShape}
    (xlo + dx[1] < bblo[1] || xlo > bbhi[1]) && return false
    (ylo + dx[2] < bblo[2] || ylo > bbhi[2]) && return false
    if !is_fake_2d
        (zlo + dx[3] < bblo[3] || zlo > bbhi[3]) && return false
    end
    return true
end

@inline function _reflect_at_body_shape(
        x::FT, y::FT, z::FT, u::FT, v::FT, w::FT,
        bshape::BS, bblo::NTuple{3, FT}, bbhi::NTuple{3, FT},
        dx_min::FT, is_fake_2d::Bool,
    )::Tuple{FT, FT, FT, FT, FT, FT} where {FT <: AbstractFloat, BS <: AbstractGeoShape}
    dim = is_fake_2d ? 2 : 3
    q = shape_query(bshape, x, y, z, dim)
    nx = FT(q.normal[1])
    ny = FT(q.normal[2])
    nz = is_fake_2d ? zero(FT) : FT(q.normal[3])
    (nx * nx + ny * ny + nz * nz) <= zero(FT) && return (x, y, z, u, v, w)

    two = FT(2)
    x_new = two * FT(q.closest[1]) - x
    y_new = two * FT(q.closest[2]) - y
    z_new = is_fake_2d ? z : (two * FT(q.closest[3]) - z)
    n_refl_x = nx
    n_refl_y = ny
    n_refl_z = nz

    # Concave-corner / composed-body guard: iterate projection until outside.
    bzero = (zero(FT), zero(FT), zero(FT))
    eps_base = (FT === Float32 ? FT(1.0e-4) : FT(1.0e-5)) * dx_min
    for iter in 1:8
        _point_inside_body(
            x_new, y_new, z_new, bzero, zero(FT), bshape, bblo, bbhi, is_fake_2d,
        ) || break
        q_cur = iter == 1 ? q : shape_query(bshape, x_new, y_new, z_new, dim)
        cnx = FT(q_cur.normal[1])
        cny = FT(q_cur.normal[2])
        cnz = is_fake_2d ? zero(FT) : FT(q_cur.normal[3])
        (cnx * cnx + cny * cny + cnz * cnz) <= zero(FT) && break
        eps = eps_base * FT(iter)
        x_new = FT(q_cur.closest[1]) + eps * cnx
        y_new = FT(q_cur.closest[2]) + eps * cny
        z_new = is_fake_2d ? z : (FT(q_cur.closest[3]) + eps * cnz)
        n_refl_x = cnx
        n_refl_y = cny
        n_refl_z = cnz
    end

    vn = u * n_refl_x + v * n_refl_y + w * n_refl_z
    if vn < zero(FT)
        u -= two * vn * n_refl_x
        v -= two * vn * n_refl_y
        if !is_fake_2d
            w -= two * vn * n_refl_z
        end
    end
    return (x_new, y_new, z_new, u, v, w)
end

@inline function _project_outside_body_shape(
        x::FT, y::FT, z::FT,
        bshape::BS, bblo::NTuple{3, FT}, bbhi::NTuple{3, FT},
        dx_min::FT, is_fake_2d::Bool,
        plo::NTuple{3, FT}, xhi_safe::NTuple{3, FT},
    )::NTuple{3, FT} where {FT <: AbstractFloat, BS <: AbstractGeoShape}
    bzero = (zero(FT), zero(FT), zero(FT))
    if !_point_inside_body(x, y, z, bzero, zero(FT), bshape, bblo, bbhi, is_fake_2d)
        return (x, y, is_fake_2d ? zero(FT) : z)
    end
    dim = is_fake_2d ? 2 : 3
    eps_base = (FT === Float32 ? FT(1.0e-4) : FT(1.0e-5)) * max(dx_min, FT(1.0e-6))
    xn = x
    yn = y
    zn = is_fake_2d ? zero(FT) : z
    for iter in 1:8
        q = shape_query(bshape, xn, yn, zn, dim)
        nx = FT(q.normal[1])
        ny = FT(q.normal[2])
        nz = is_fake_2d ? zero(FT) : FT(q.normal[3])
        (nx * nx + ny * ny + nz * nz) <= zero(FT) && break
        eps = eps_base * FT(iter)
        xn = FT(q.closest[1]) + eps * nx
        yn = FT(q.closest[2]) + eps * ny
        zn = is_fake_2d ? zero(FT) : (FT(q.closest[3]) + eps * nz)
        _point_inside_body(
            xn, yn, zn, bzero, zero(FT), bshape, bblo, bbhi, is_fake_2d,
        ) || break
    end
    xn = clamp(xn, plo[1], xhi_safe[1])
    yn = clamp(yn, plo[2], xhi_safe[2])
    zn = is_fake_2d ? zero(FT) : clamp(zn, plo[3], xhi_safe[3])
    return (xn, yn, zn)
end

# ---------------------------------------------------------------------------
# Precomputed Smooth Outward Surface Normals (cell_body_normal, node_body_normal)
# ---------------------------------------------------------------------------

function _fill_body_normals_mf!(
        norm_mf::AMReX.JlMultiFab,
        status_mf::AMReX.JliMultiFab,
        plo::NTuple{3, Float64},
        dx::NTuple{3, Float64},
        shift::Float64,
        bcenter::NTuple{3, Float64},
        bshape::BS,
        is_fake_2d::Bool,
    ) where {BS <: Union{Nothing, AbstractGeoShape}}
    dim = is_fake_2d ? 2 : 3
    AMReX.each_fab(norm_mf) do mfi, vbx, n_arr
        st_arr = AMReX.iarray4(status_mf, mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        @inbounds for k in rz, j in ry, i in rx
            st = st_arr[i, j, k, 1]
            if !Bit.is_body(st) || Bit.is_body_interior(st)
                n_arr[i, j, k, 1] = 0.0
                n_arr[i, j, k, 2] = 0.0
                n_arr[i, j, k, 3] = 0.0
                continue
            end
            x = plo[1] + (i + shift) * dx[1]
            y = plo[2] + (j + shift) * dx[2]
            z = is_fake_2d ? bcenter[3] : (plo[3] + (k + shift) * dx[3])
            if bshape === nothing
                nx = x - bcenter[1]
                ny = y - bcenter[2]
                nz = is_fake_2d ? 0.0 : (z - bcenter[3])
                r = sqrt(nx * nx + ny * ny + nz * nz)
                if r > 0.0
                    inv_r = 1.0 / r
                    n_arr[i, j, k, 1] = nx * inv_r
                    n_arr[i, j, k, 2] = ny * inv_r
                    n_arr[i, j, k, 3] = nz * inv_r
                else
                    n_arr[i, j, k, 1] = 0.0
                    n_arr[i, j, k, 2] = 0.0
                    n_arr[i, j, k, 3] = 0.0
                end
            else
                q = shape_query(bshape, x, y, z, dim)
                nx = Float64(q.normal[1])
                ny = Float64(q.normal[2])
                nz = is_fake_2d ? 0.0 : Float64(q.normal[3])
                n2 = nx * nx + ny * ny + nz * nz
                if n2 > 1.0e-24
                    inv_n = 1.0 / sqrt(n2)
                    n_arr[i, j, k, 1] = nx * inv_n
                    n_arr[i, j, k, 2] = ny * inv_n
                    n_arr[i, j, k, 3] = nz * inv_n
                else
                    n_arr[i, j, k, 1] = 0.0
                    n_arr[i, j, k, 2] = 0.0
                    n_arr[i, j, k, 3] = 0.0
                end
            end
        end
    end
    return nothing
end

function _build_body_normals!(g::PICGrid, lev::Int)
    plo = prob_lo(g, lev)
    dx = cell_size(g, lev)
    geom = geometry(g, lev)
    bcenter = g.config.body_center
    bshape = g.body_shape_eff
    is_f2d = g.is_fake_2d

    for (norm_mf, st_mf, shift) in (
            (g.cell_body_normal[lev + 1], g.cell_status[lev + 1], 0.5),
            (g.node_body_normal[lev + 1], g.node_status[lev + 1], 0.0),
        )
        AMReX.set_val!(norm_mf, 0.0)
        if AMReX.is_host_accessible(norm_mf) && AMReX.is_host_accessible(st_mf)
            _fill_body_normals_mf!(norm_mf, st_mf, plo, dx, shift, bcenter, bshape, is_f2d)
        else
            host_norm = AMReX.pinned_multifab(norm_mf; nghost = 0)
            AMReX.set_val!(host_norm, 0.0)
            host_st = AMReX.is_host_accessible(st_mf) ? st_mf : begin
                    tmp_st = AMReX.pinned_imultifab(st_mf; nghost = 0)
                    AMReX.copy_mf_to_host!(tmp_st, st_mf; nghost = 0, sync = true)
                    tmp_st
                end
            _fill_body_normals_mf!(host_norm, host_st, plo, dx, shift, bcenter, bshape, is_f2d)
            AMReX.copy_mf_to_device!(norm_mf, host_norm; nghost = 0, sync = true)
        end
        AMReX.fill_boundary!(norm_mf, geom)
        apply_fake2d_k_clamp!(norm_mf, is_f2d)
    end
    return nothing
end

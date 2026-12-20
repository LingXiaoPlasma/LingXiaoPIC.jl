# PICGrid wrapping AMReX.JlAmrCore and managing cell_status / node_status bitmasks

"""
    PICGrid(cfg::GridConfig; refine_shapes=AbstractGeoShape[])
    PICGrid(amr::AMReX.JlAmrCoreAllocated, cfg::GridConfig; refine_shapes=AbstractGeoShape[])

Multi-level block-structured grid manager wrapping `AMReX.JlAmrCoreAllocated` and maintaining
cell-centered (`cell_status`) and node-centered (`node_status`) `iMultiFab` bitmasks across
all AMR levels `0:finest_level(grid)`.
"""
mutable struct PICGrid <: AbstractAMReXGrid{3}
    const config::GridConfig
    const amr::AMReX.JlAmrCoreAllocated
    const geoms::Vector{AMReX.JlGeometryAllocated}
    const cell_status::Vector{AMReX.JliMultiFabAllocated}
    const node_status::Vector{AMReX.JliMultiFabAllocated}
    const cell_body_normal::Vector{AMReX.JlMultiFabAllocated}
    const node_body_normal::Vector{AMReX.JlMultiFabAllocated}
    const domain_bounds::Vector{NTuple{3, UnitRange{Int}}}
    const is_fake_2d::Bool
    const ndim::Int
    const refine_shapes::Vector{AbstractGeoShape}
    const is_gpu::Bool
    const body_is_sphere::Bool
    const body_aabb_lo::NTuple{3, Float64}
    const body_aabb_hi::NTuple{3, Float64}
    const body_bounding_radius::Float64
    const body_shape_eff::Union{Nothing, AbstractGeoShape}
end

function _normalize_body_config(cfg::GridConfig, ndim::Int)
    eff_use_body = cfg.use_body || (cfg.body_shape !== nothing)
    if !eff_use_body
        cfg_out = cfg.use_body == false && cfg.body_shape === nothing ? cfg : GridConfig(
                ;
                n_cells = cfg.n_cells, prob_lo = cfg.prob_lo, prob_hi = cfg.prob_hi,
                is_periodic = cfg.is_periodic, max_level = cfg.max_level,
                ref_ratio = cfg.ref_ratio, max_grid_size = cfg.max_grid_size,
                n_ghost = cfg.n_ghost, body_shape = nothing, use_body = false,
                body_center = cfg.body_center, body_radius = cfg.body_radius,
                body_field_bc = cfg.body_field_bc,
            )
        return (cfg_out, false, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 0.0, nothing)
    end

    if cfg.body_shape isa SphereShape
        sc = (
            Float64(cfg.body_shape.center[1]),
            Float64(cfg.body_shape.center[2]),
            Float64(cfg.body_shape.center[3]),
        )
        sr = Float64(cfg.body_shape.radius)
        sr > 0.0 || throw(ArgumentError("PICGrid: SphereShape radius must be positive (got $sr)."))
        cfg_out = GridConfig(
            ;
            n_cells = cfg.n_cells, prob_lo = cfg.prob_lo, prob_hi = cfg.prob_hi,
            is_periodic = cfg.is_periodic, max_level = cfg.max_level,
            ref_ratio = cfg.ref_ratio, max_grid_size = cfg.max_grid_size,
            n_ghost = cfg.n_ghost, body_shape = cfg.body_shape, use_body = true,
            body_center = sc, body_radius = sr, body_field_bc = cfg.body_field_bc,
        )
        bblo = (sc[1] - sr, sc[2] - sr, sc[3] - sr)
        bbhi = (sc[1] + sr, sc[2] + sr, sc[3] + sr)
        return (cfg_out, true, bblo, bbhi, sr, nothing)
    elseif cfg.body_shape !== nothing
        sh = cfg.body_shape
        bb = bounding_box(sh)
        bblo, bbhi = if bb === nothing
            ((-Inf, -Inf, -Inf), (Inf, Inf, Inf))
        else
            (
                (Float64(bb[1][1]), Float64(bb[1][2]), Float64(bb[1][3])),
                (Float64(bb[2][1]), Float64(bb[2][2]), Float64(bb[2][3])),
            )
        end
        bcenter = if cfg.body_center != (0.0, 0.0, 0.0)
            cfg.body_center
        elseif hasproperty(sh, :center)
            sc = getproperty(sh, :center)
            (Float64(sc[1]), Float64(sc[2]), length(sc) >= 3 ? Float64(sc[3]) : 0.0)
        elseif bb !== nothing
            ntuple(
                d -> (isfinite(bblo[d]) && isfinite(bbhi[d])) ? 0.5 * (bblo[d] + bbhi[d]) : 0.0,
                3,
            )
        else
            (0.0, 0.0, 0.0)
        end
        br_bound = bounding_radius(sh, bcenter, ndim)
        cfg_out = GridConfig(
            ;
            n_cells = cfg.n_cells, prob_lo = cfg.prob_lo, prob_hi = cfg.prob_hi,
            is_periodic = cfg.is_periodic, max_level = cfg.max_level,
            ref_ratio = cfg.ref_ratio, max_grid_size = cfg.max_grid_size,
            n_ghost = cfg.n_ghost, body_shape = sh, use_body = true,
            body_center = bcenter, body_radius = 0.0, body_field_bc = cfg.body_field_bc,
        )
        if cfg_out.body_field_bc == BODY_IONOSPHERE
            throw(
                ArgumentError(
                    "BODY_IONOSPHERE requires a spherical inner body (configure via `body_radius` or `SphereShape`).",
                ),
            )
        end
        return (cfg_out, false, bblo, bbhi, br_bound, sh)
    else
        sc = cfg.body_center
        sr = cfg.body_radius
        bblo = (sc[1] - sr, sc[2] - sr, sc[3] - sr)
        bbhi = (sc[1] + sr, sc[2] + sr, sc[3] + sr)
        return (cfg, true, bblo, bbhi, sr, nothing)
    end
end

function PICGrid(cfg::GridConfig; refine_shapes::Vector{AbstractGeoShape} = AbstractGeoShape[])
    nx, ny, nz = cfg.n_cells
    is_fake_2d = (nz == 1)
    ndim = is_fake_2d ? (ny == 1 ? 1 : 2) : 3
    cfg_eff, is_sph, bblo, bbhi, br_bound, sh_eff = _normalize_body_config(cfg, ndim)

    rb = AMReX.RealBox(
        cfg_eff.prob_lo[1], cfg_eff.prob_lo[2], cfg_eff.prob_lo[3],
        cfg_eff.prob_hi[1], cfg_eff.prob_hi[2], cfg_eff.prob_hi[3],
    )
    mgs = (cfg_eff.max_grid_size, cfg_eff.max_grid_size, is_fake_2d ? 1 : cfg_eff.max_grid_size)
    bfx = min(4, max(1, nx ÷ 2 == 0 ? 1 : gcd(nx, 4)))
    bfy = min(4, max(1, ny ÷ 2 == 0 ? 1 : gcd(ny, 4)))
    bfz = is_fake_2d ? 1 : min(4, max(1, gcd(nz, 4)))

    amr = AMReX.AmrCore(
        rb, cfg_eff.n_cells;
        max_level = cfg_eff.max_level,
        coord = 0,
        is_periodic = cfg_eff.is_periodic,
        max_grid_size = mgs,
        blocking_factor = (bfx, bfy, bfz),
    )

    for s in refine_shapes
        register_refine_shape!(amr, s)
    end
    AMReX.init_from_scratch!(amr, 0.0)

    nlev = Int(AMReX.finest_level(amr)) + 1
    geoms = cache_level_geometries(amr)
    cell_status = Vector{AMReX.JliMultiFabAllocated}(undef, nlev)
    node_status = Vector{AMReX.JliMultiFabAllocated}(undef, nlev)
    cell_body_normal = AMReX.JlMultiFabAllocated[]
    node_body_normal = AMReX.JlMultiFabAllocated[]
    domain_bounds = Vector{NTuple{3, UnitRange{Int}}}(undef, nlev)

    grid = PICGrid(
        cfg_eff, amr, geoms, cell_status, node_status, cell_body_normal, node_body_normal,
        domain_bounds, is_fake_2d, ndim, copy(refine_shapes), AMReX.is_gpu_build(),
        is_sph, bblo, bbhi, br_bound, sh_eff,
    )
    rebuild_status_masks!(grid)
    return grid
end

function PICGrid(amr::AMReX.JlAmrCoreAllocated, cfg::GridConfig; refine_shapes::Vector{AbstractGeoShape} = AbstractGeoShape[])
    nx, ny, nz = cfg.n_cells
    is_fake_2d = (nz == 1)
    ndim = is_fake_2d ? (ny == 1 ? 1 : 2) : 3
    cfg_eff, is_sph, bblo, bbhi, br_bound, sh_eff = _normalize_body_config(cfg, ndim)

    nlev = Int(AMReX.finest_level(amr)) + 1
    geoms = cache_level_geometries(amr)
    cell_status = Vector{AMReX.JliMultiFabAllocated}(undef, nlev)
    node_status = Vector{AMReX.JliMultiFabAllocated}(undef, nlev)
    cell_body_normal = AMReX.JlMultiFabAllocated[]
    node_body_normal = AMReX.JlMultiFabAllocated[]
    domain_bounds = Vector{NTuple{3, UnitRange{Int}}}(undef, nlev)

    grid = PICGrid(
        cfg_eff, amr, geoms, cell_status, node_status, cell_body_normal, node_body_normal,
        domain_bounds, is_fake_2d, ndim, copy(refine_shapes), AMReX.is_gpu_build(),
        is_sph, bblo, bbhi, br_bound, sh_eff,
    )
    rebuild_status_masks!(grid)
    return grid
end

@inline LingXiaoBase.is_fake_1d(::PICGrid) = false
@inline LingXiaoBase.is_fake_2d(g::PICGrid) = g.is_fake_2d
@inline LingXiaoBase.ndim_spatial(g::PICGrid) = g.ndim

function allocate_cell_mf(
        g::PICGrid, lev::Integer, ncomp::Integer,
        nghost::Union{Integer, NTuple{3, Integer}} = g.config.n_ghost;
        init_val::Float64 = 0.0,
    )::AMReX.JlMultiFabAllocated
    return AMReX.allocate_cell_mf(g.amr, lev, ncomp, nghost; init_val = init_val)
end

function allocate_node_mf(
        g::PICGrid, lev::Integer, ncomp::Integer,
        nghost::Union{Integer, NTuple{3, Integer}} = g.config.n_ghost;
        init_val::Float64 = 0.0,
    )::AMReX.JlMultiFabAllocated
    return AMReX.allocate_node_mf(g.amr, lev, ncomp, nghost; init_val = init_val)
end

function allocate_cell_imf(
        g::PICGrid, lev::Integer, ncomp::Integer,
        nghost::Union{Integer, NTuple{3, Integer}} = g.config.n_ghost;
        init_val::Int32 = Int32(0),
    )::AMReX.JliMultiFabAllocated
    return AMReX.allocate_cell_imf(g.amr, lev, ncomp, nghost; init_val = init_val)
end

function allocate_node_imf(
        g::PICGrid, lev::Integer, ncomp::Integer,
        nghost::Union{Integer, NTuple{3, Integer}} = g.config.n_ghost;
        init_val::Int32 = Int32(0),
    )::AMReX.JliMultiFabAllocated
    return AMReX.allocate_node_imf(g.amr, lev, ncomp, nghost; init_val = init_val)
end

function rebuild_status_masks!(g::PICGrid)
    empty!(g.geoms)
    append!(g.geoms, AMReX.cache_level_geometries(g.amr))
    nlev = n_levels(g)
    resize!(g.cell_status, nlev)
    resize!(g.node_status, nlev)
    resize!(g.domain_bounds, nlev)
    use_body = g.config.use_body
    if use_body
        resize!(g.cell_body_normal, nlev)
        resize!(g.node_body_normal, nlev)
    else
        empty!(g.cell_body_normal)
        empty!(g.node_body_normal)
    end
    ng = g.config.n_ghost

    for lev in 0:(nlev - 1)
        g.cell_status[lev + 1] = allocate_cell_imf(g, lev, 1, ng)
        g.node_status[lev + 1] = allocate_node_imf(g, lev, 1, ng)
        g.domain_bounds[lev + 1] = AMReX.bounds(AMReX.domain(geometry(g, lev)))
        update_cell_status!(g, lev)
        update_node_status!(g, lev)
        if use_body
            g.cell_body_normal[lev + 1] = allocate_cell_mf(g, lev, 3, ng; init_val = 0.0)
            g.node_body_normal[lev + 1] = allocate_node_mf(g, lev, 3, ng; init_val = 0.0)
        end
    end

    if nlev > 1
        mark_refined_cells!(g)
    end
    if use_body
        for lev in 0:(nlev - 1)
            _build_body_normals!(g, lev)
        end
    end
    return nothing
end

function update_cell_status!(g::PICGrid, lev::Int)
    LingXiaoBase.update_cell_status!(
        g.cell_status[lev + 1],
        geometry(g, lev),
        g.config.is_periodic;
        is_fake_2d = g.is_fake_2d,
        use_body = g.config.use_body,
        body_center = g.config.body_center,
        body_radius = g.config.body_radius,
        body_shape = g.body_shape_eff,
        mark_edges_and_new = true,
    )
    return nothing
end

function update_node_status!(g::PICGrid, lev::Int)
    LingXiaoBase.update_node_status!(
        g.node_status[lev + 1],
        geometry(g, lev),
        g.config.is_periodic;
        is_fake_2d = g.is_fake_2d,
        use_body = g.config.use_body,
        body_center = g.config.body_center,
        body_radius = g.config.body_radius,
        body_shape = g.body_shape_eff,
    )
    return nothing
end

function mark_refined_cells!(g::PICGrid)
    LingXiaoBase.mark_refined_cells!(g.cell_status, g; mark_neighbours = true)
    return nothing
end

"""
    mark_node_region_bits!(grid::PICGrid, in_active_fn, in_buffer_fn)

Evaluate `in_active_fn(x, y, z)` and `in_buffer_fn(x, y, z)` directly at each node
coordinate of `grid.node_status[lev + 1]` across all AMR levels and update
`Bit.iKineticActive_` / `Bit.iKineticBuffer_` (plus legacy `Bit.iPicActive_` /
`Bit.iPicBuffer_`), then synchronize ghost nodes via `AMReX.fill_boundary!`.
"""
function mark_node_region_bits!(
        g::PICGrid, in_active_fn::FA, in_buffer_fn::FB
    ) where {FA, FB}
    g.is_gpu && return _gpu_mark_node_region_bits!(g, in_active_fn, in_buffer_fn)
    nlev = n_levels(g)
    is_f2d = g.is_fake_2d
    for lev in 0:(nlev - 1)
        ns = g.node_status[lev + 1]
        geom = geometry(g, lev)
        plo = prob_lo(g, lev)
        phi = prob_hi(g, lev)
        dx = cell_size(g, lev)
        z_mid = 0.5 * (plo[3] + phi[3])
        AMReX.each_fab(ns) do _, vbx, arr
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
        AMReX.fill_boundary!(ns, geom)
    end
    return nothing
end

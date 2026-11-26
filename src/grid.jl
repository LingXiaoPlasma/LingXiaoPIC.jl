# PICGrid wrapping AMReX.JlAmrCore and managing cell_status / node_status bitmasks

"""
    PICGrid(cfg::GridConfig; refine_shapes=AbstractGeoShape[])
    PICGrid(amr::AMReX.JlAmrCoreAllocated, cfg::GridConfig; refine_shapes=AbstractGeoShape[])

Multi-level block-structured grid manager wrapping `AMReX.JlAmrCoreAllocated` and maintaining
cell-centered (`cell_status`) and node-centered (`node_status`) `iMultiFab` bitmasks across
all AMR levels `0:finest_level(grid)`.
"""
mutable struct PICGrid <: AbstractAMReXGrid{3}
    config::GridConfig
    amr::AMReX.JlAmrCoreAllocated
    geoms::Vector{AMReX.JlGeometryAllocated}
    cell_status::Vector{AMReX.JliMultiFabAllocated}
    node_status::Vector{AMReX.JliMultiFabAllocated}
    is_fake_2d::Bool
    ndim::Int
    refine_shapes::Vector{AbstractGeoShape}
end

function PICGrid(cfg::GridConfig; refine_shapes::Vector{AbstractGeoShape} = AbstractGeoShape[])
    nx, ny, nz = cfg.n_cells
    is_fake_2d = (nz == 1)
    ndim = is_fake_2d ? (ny == 1 ? 1 : 2) : 3

    rb = AMReX.RealBox(
        cfg.prob_lo[1], cfg.prob_lo[2], cfg.prob_lo[3],
        cfg.prob_hi[1], cfg.prob_hi[2], cfg.prob_hi[3]
    )
    mgs = (cfg.max_grid_size, cfg.max_grid_size, is_fake_2d ? 1 : cfg.max_grid_size)
    bfx = min(4, max(1, nx ÷ 2 == 0 ? 1 : gcd(nx, 4)))
    bfy = min(4, max(1, ny ÷ 2 == 0 ? 1 : gcd(ny, 4)))
    bfz = is_fake_2d ? 1 : min(4, max(1, gcd(nz, 4)))

    amr = AMReX.AmrCore(
        rb, cfg.n_cells;
        max_level = cfg.max_level,
        coord = 0,
        is_periodic = cfg.is_periodic,
        max_grid_size = mgs,
        blocking_factor = (bfx, bfy, bfz)
    )

    for s in refine_shapes
        register_refine_shape!(amr, s)
    end
    AMReX.init_from_scratch!(amr, 0.0)

    nlev = Int(AMReX.finest_level(amr)) + 1
    geoms = cache_level_geometries(amr)
    cell_status = Vector{AMReX.JliMultiFabAllocated}(undef, nlev)
    node_status = Vector{AMReX.JliMultiFabAllocated}(undef, nlev)

    grid = PICGrid(cfg, amr, geoms, cell_status, node_status, is_fake_2d, ndim, copy(refine_shapes))
    rebuild_status_masks!(grid)
    return grid
end

function PICGrid(amr::AMReX.JlAmrCoreAllocated, cfg::GridConfig; refine_shapes::Vector{AbstractGeoShape} = AbstractGeoShape[])
    nx, ny, nz = cfg.n_cells
    is_fake_2d = (nz == 1)
    ndim = is_fake_2d ? (ny == 1 ? 1 : 2) : 3

    nlev = Int(AMReX.finest_level(amr)) + 1
    geoms = cache_level_geometries(amr)
    cell_status = Vector{AMReX.JliMultiFabAllocated}(undef, nlev)
    node_status = Vector{AMReX.JliMultiFabAllocated}(undef, nlev)

    grid = PICGrid(cfg, amr, geoms, cell_status, node_status, is_fake_2d, ndim, copy(refine_shapes))
    rebuild_status_masks!(grid)
    return grid
end

@inline AMReX.finest_level(g::PICGrid)::Int = Int(AMReX.finest_level(g.amr))
@inline AMReX.geometry(g::PICGrid, lev::Int = 0) = g.geoms[lev + 1]
@inline AMReX.box_array(g::PICGrid, lev::Int = 0) = AMReX.box_array(g.amr, Int32(lev))
@inline AMReX.node_box_array(g::PICGrid, lev::Int = 0) = AMReX.nodal_box_array(AMReX.box_array(g, lev))
@inline AMReX.dist_map(g::PICGrid, lev::Int = 0) = AMReX.dist_map(g.amr, Int32(lev))
@inline AMReX.cell_size(g::PICGrid, lev::Int = 0) = AMReX.cell_sizes(AMReX.geometry(g, lev))
@inline AMReX.inv_cell_size(g::PICGrid, lev::Int = 0) = AMReX.inv_cell_sizes(AMReX.geometry(g, lev))
@inline AMReX.prob_lo(g::PICGrid, lev::Int = 0) = AMReX.prob_lo_tuple(AMReX.geometry(g, lev))
@inline AMReX.prob_hi(g::PICGrid, lev::Int = 0) = AMReX.prob_hi_tuple(AMReX.geometry(g, lev))

@inline function cell_volume(g::PICGrid, lev::Int = 0)::Float64
    dx = cell_size(g, lev)
    return g.is_fake_2d ? (dx[1] * dx[2]) : (dx[1] * dx[2] * dx[3])
end

@inline function inv_cell_volume(g::PICGrid, lev::Int = 0)::Float64
    return 1.0 / cell_volume(g, lev)
end

function allocate_cell_mf(g::PICGrid, lev::Int, ncomp::Int, nghost::Int = g.config.n_ghost; init_val::Float64 = 0.0)::AMReX.JlMultiFabAllocated
    mf = AMReX.MultiFab(box_array(g, lev), dist_map(g, lev), ncomp, nghost)
    AMReX.set_val!(mf, init_val)
    return mf
end

function allocate_node_mf(g::PICGrid, lev::Int, ncomp::Int, nghost::Int = g.config.n_ghost; init_val::Float64 = 0.0)::AMReX.JlMultiFabAllocated
    mf = AMReX.MultiFab(node_box_array(g, lev), dist_map(g, lev), ncomp, nghost)
    AMReX.set_val!(mf, init_val)
    return mf
end

function allocate_cell_imf(g::PICGrid, lev::Int, ncomp::Int, nghost::Int = g.config.n_ghost; init_val::Int32 = Int32(0))::AMReX.JliMultiFabAllocated
    imf = AMReX.iMultiFab(box_array(g, lev), dist_map(g, lev), ncomp, nghost)
    AMReX.set_val!(imf, init_val)
    return imf
end

function allocate_node_imf(g::PICGrid, lev::Int, ncomp::Int, nghost::Int = g.config.n_ghost; init_val::Int32 = Int32(0))::AMReX.JliMultiFabAllocated
    imf = AMReX.iMultiFab(node_box_array(g, lev), dist_map(g, lev), ncomp, nghost)
    AMReX.set_val!(imf, init_val)
    return imf
end

function rebuild_status_masks!(g::PICGrid)
    nlev = n_levels(g)
    resize!(g.cell_status, nlev)
    resize!(g.node_status, nlev)
    ng = g.config.n_ghost

    for lev in 0:(nlev - 1)
        g.cell_status[lev + 1] = allocate_cell_imf(g, lev, 1, ng)
        g.node_status[lev + 1] = allocate_node_imf(g, lev, 1, ng)
        update_cell_status!(g, lev)
        update_node_status!(g, lev)
    end

    if nlev > 1
        mark_refined_cells!(g)
    end
    return nothing
end

function update_cell_status!(g::PICGrid, lev::Int)
    cs = g.cell_status[lev + 1]
    geom = geometry(g, lev)
    dom = AMReX.domain(geom)
    rx_dom, ry_dom, rz_dom = AMReX.bounds(dom)
    dlo = (first(rx_dom), first(ry_dom), first(rz_dom))
    dhi = (last(rx_dom), last(ry_dom), last(rz_dom))
    is_per = g.config.is_periodic
    plo = prob_lo(g, lev)
    dx = cell_size(g, lev)
    use_body = g.config.use_body
    bcenter = g.config.body_center
    brad = g.config.body_radius

    init_ghost = Bit.set_new(Bit.set_lev_boundary(Int32(0)))
    AMReX.set_val!(cs, init_ghost)

    init_valid = Bit.set_owner(Bit.set_new(Int32(0)))
    AMReX.each_fab(cs) do mfi, vbx, arr
        rx, ry, rz = AMReX.bounds(vbx)
        for k in rz, j in ry, i in rx
            arr[i, j, k, 1] = init_valid
        end
    end

    AMReX.fill_boundary!(cs, geom)

    AMReX.each_fab(cs) do mfi, vbx, arr
        rx, ry, rz = AMReX.bounds(vbx)
        vlo = (first(rx), first(ry), first(rz))
        vhi = (last(rx), last(ry), last(rz))
        frx, fry, frz = axes(arr)[1:3]

        for k in frz, j in fry, i in frx
            st = arr[i, j, k, 1]
            in_valid = (i >= vlo[1] && i <= vhi[1]) &&
                (j >= vlo[2] && j <= vhi[2]) &&
                (k >= vlo[3] && k <= vhi[3])
            if !in_valid
                st = Bit.remove_owner(st)
            end

            is_dom_bny = (!is_per[1] && (i < dlo[1] || i > dhi[1])) ||
                (!is_per[2] && (j < dlo[2] || j > dhi[2])) ||
                (!g.is_fake_2d && !is_per[3] && (k < dlo[3] || k > dhi[3]))
            if is_dom_bny
                st = Bit.set_domain_boundary(st)
                st = Bit.set_lev_boundary(st)
            else
                is_dom_edge = (!is_per[1] && (i == dlo[1] || i == dhi[1])) ||
                    (!is_per[2] && (j == dlo[2] || j == dhi[2])) ||
                    (!g.is_fake_2d && !is_per[3] && (k == dlo[3] || k == dhi[3]))
                if is_dom_edge
                    st = Bit.set_domain_edge(st)
                end
            end

            if use_body
                xc = plo[1] + (i + 0.5) * dx[1]
                yc = plo[2] + (j + 0.5) * dx[2]
                zc = g.is_fake_2d ? bcenter[3] : (plo[3] + (k + 0.5) * dx[3])
                r2 = (xc - bcenter[1])^2 + (yc - bcenter[2])^2 + (zc - bcenter[3])^2
                if r2 < brad * brad
                    st = Bit.set_body(st)
                end
            end
            arr[i, j, k, 1] = st
        end

        k_off = g.is_fake_2d ? 0 : 1
        for k in rz, j in ry, i in rx
            st = arr[i, j, k, 1]
            has_lev_bny_nbr = false
            all_body_nbr = Bit.is_body(st)
            for dk in (-k_off):k_off, dj in -1:1, di in -1:1
                nst = arr[i + di, j + dj, k + dk, 1]
                if Bit.is_lev_boundary(nst)
                    has_lev_bny_nbr = true
                end
                if !Bit.is_body(nst)
                    all_body_nbr = false
                end
            end
            if has_lev_bny_nbr
                st = Bit.set_lev_edge(st)
            end
            if all_body_nbr
                st = Bit.set_body_interior(st)
            end
            arr[i, j, k, 1] = st
        end
    end
    return nothing
end

function update_node_status!(g::PICGrid, lev::Int)
    ns = g.node_status[lev + 1]
    geom = geometry(g, lev)
    dom = AMReX.domain(geom)
    rx_dom, ry_dom, rz_dom = AMReX.bounds(dom)
    dlo = (first(rx_dom), first(ry_dom), first(rz_dom))
    dhi = (last(rx_dom) + 1, last(ry_dom) + 1, last(rz_dom) + 1)
    is_per = g.config.is_periodic
    plo = prob_lo(g, lev)
    dx = cell_size(g, lev)
    use_body = g.config.use_body
    bcenter = g.config.body_center
    brad = g.config.body_radius

    init_ghost = Bit.set_new(Bit.set_lev_boundary(Int32(0)))
    AMReX.set_val!(ns, init_ghost)

    init_valid = Bit.set_owner(Bit.set_new(Int32(0)))
    AMReX.each_fab(ns) do mfi, vbx, arr
        rx, ry, rz = AMReX.bounds(vbx)
        for k in rz, j in ry, i in rx
            arr[i, j, k, 1] = init_valid
        end
    end

    AMReX.fill_boundary!(ns, geom)

    AMReX.each_fab(ns) do mfi, vbx, arr
        rx, ry, rz = AMReX.bounds(vbx)
        vlo = (first(rx), first(ry), first(rz))
        vhi = (last(rx), last(ry), last(rz))
        frx, fry, frz = axes(arr)[1:3]

        for k in frz, j in fry, i in frx
            st = arr[i, j, k, 1]
            in_valid = (i >= vlo[1] && i <= vhi[1]) &&
                (j >= vlo[2] && j <= vhi[2]) &&
                (k >= vlo[3] && k <= vhi[3])
            # Globally consistent MPI-rank-independent unique nodal ownership:
            # a shared interior FAB face (coord == vhi[d]) is owned by the neighbor FAB
            # starting at vlo_next[d] == vhi[d] whenever the +1 neighbor is not a level boundary.
            owned_x = !in_valid ? false : ((i < vhi[1]) || (!is_per[1] && i == dhi[1]) || Bit.is_lev_boundary(arr[i + 1, j, k, 1]))
            owned_y = !in_valid ? false : ((j < vhi[2]) || (!is_per[2] && j == dhi[2]) || Bit.is_lev_boundary(arr[i, j + 1, k, 1]))
            owned_z = !in_valid ? false : (g.is_fake_2d ? (k == dlo[3]) : ((k < vhi[3]) || (!is_per[3] && k == dhi[3]) || Bit.is_lev_boundary(arr[i, j, k + 1, 1])))
            is_unique_owner = in_valid && owned_x && owned_y && owned_z &&
                !(is_per[1] && i == dhi[1]) &&
                !(is_per[2] && j == dhi[2]) &&
                !(g.is_fake_2d && k > dlo[3]) &&
                !(!g.is_fake_2d && is_per[3] && k == dhi[3])
            if !is_unique_owner
                st = Bit.remove_owner(st)
            end

            is_dom_bny = (!is_per[1] && (i < dlo[1] || i > dhi[1])) ||
                (!is_per[2] && (j < dlo[2] || j > dhi[2])) ||
                (!g.is_fake_2d && !is_per[3] && (k < dlo[3] || k > dhi[3]))
            if is_dom_bny
                st = Bit.set_domain_boundary(st)
                st = Bit.set_lev_boundary(st)
            else
                is_dom_edge = (!is_per[1] && (i == dlo[1] || i == dhi[1])) ||
                    (!is_per[2] && (j == dlo[2] || j == dhi[2])) ||
                    (!g.is_fake_2d && !is_per[3] && (k == dlo[3] || k == dhi[3]))
                if is_dom_edge
                    st = Bit.set_domain_edge(st)
                end
            end

            if use_body
                xn = plo[1] + i * dx[1]
                yn = plo[2] + j * dx[2]
                zn = g.is_fake_2d ? bcenter[3] : (plo[3] + k * dx[3])
                r2 = (xn - bcenter[1])^2 + (yn - bcenter[2])^2 + (zn - bcenter[3])^2
                if r2 < brad * brad
                    st = Bit.set_body(st)
                end
            end
            arr[i, j, k, 1] = st
        end

        k_off = g.is_fake_2d ? 0 : 1
        for k in rz, j in ry, i in rx
            st = arr[i, j, k, 1]
            if !Bit.is_lev_boundary(st)
                has_lev_bny_nbr = false
                all_body_nbr = Bit.is_body(st)
                for dk in (-k_off):k_off, dj in -1:1, di in -1:1
                    nst = arr[i + di, j + dj, k + dk, 1]
                    if Bit.is_lev_boundary(nst)
                        has_lev_bny_nbr = true
                    end
                    if !Bit.is_body(nst)
                        all_body_nbr = false
                    end
                end
                if has_lev_bny_nbr
                    st = Bit.set_lev_edge(st)
                end
                if all_body_nbr
                    st = Bit.set_body_interior(st)
                end
                arr[i, j, k, 1] = st
            end
        end
    end
    return nothing
end

function mark_refined_cells!(g::PICGrid)
    nlev = n_levels(g)
    rr = g.config.ref_ratio
    for clev in 0:(nlev - 2)
        flev = clev + 1
        fba = box_array(g, flev)
        nb = Int(AMReX.size(fba))
        fine_boxes = [AMReX.bounds(AMReX.get_box(fba, Int32(b))) for b in 0:(nb - 1)]

        cs = g.cell_status[clev + 1]
        geom = geometry(g, clev)
        AMReX.each_fab(cs) do mfi, vbx, arr
            rx, ry, rz = AMReX.bounds(vbx)
            for k in rz, j in ry, i in rx
                fi = i * rr
                fj = j * rr
                fk = g.is_fake_2d ? 0 : (k * rr)
                for (frx, fry, frz) in fine_boxes
                    if (fi in frx) && (fj in fry) && (fk in frz)
                        arr[i, j, k, 1] = Bit.set_refined(arr[i, j, k, 1])
                        break
                    end
                end
            end
        end
        AMReX.fill_boundary!(cs, geom)

        k_off = g.is_fake_2d ? 0 : 1
        AMReX.each_fab(cs) do mfi, vbx, arr
            rx, ry, rz = AMReX.bounds(vbx)
            for k in rz, j in ry, i in rx
                st = arr[i, j, k, 1]
                if !Bit.is_refined(st)
                    has_ref = false
                    for dk in (-k_off):k_off, dj in -1:1, di in -1:1
                        if Bit.is_refined(arr[i + di, j + dj, k + dk, 1])
                            has_ref = true
                            break
                        end
                    end
                    if has_ref
                        arr[i, j, k, 1] = Bit.set_refined_neighbour(st)
                    end
                end
            end
        end
        AMReX.fill_boundary!(cs, geom)
    end
    return nothing
end

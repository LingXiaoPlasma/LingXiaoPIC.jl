# ============================================================================
# Composite AMR Prolongation, Adjoint Folding, Nodal EMF Sync, and
# Divergence-Free Covered-B CGLS Relaxation
#
# Ports FLEKS:
#   - src/PicDivESingleSolve.cpp (dive_extend, dive_fold)
#   - src/PicComposite.cpp (composite_prolong, composite_fold)
#   - src/PicHybrid.cpp (sync_emf_at_interface, fill_interface_and_ghost_emf_from_coarse,
#                        relax_covered_B_to_fine)
#   - include/GridUtility.h (sum_fine_to_coarse_lev_bny_node, fill_fine_lev_*_from_coarse)
# ============================================================================

@inline function _coarse_cell_parent(i::Int, r::Int)::Tuple{Int, Float64}
    x = (i + 0.5) / r - 0.5
    ic = floor(Int, x)
    return (ic, x - ic)
end

@inline function _coarse_node_parent(i::Int, r::Int)::Tuple{Int, Float64}
    ic = fld(i, r)
    w1 = Float64(i - ic * r) / r
    return (ic, w1)
end

@inline _is_outer_ghost(st::Integer)::Bool =
    Bit.is_lev_boundary(st) && !Bit.is_domain_boundary(st)

@inline function _is_coarse_fine_edge(
        cs_arr, i::Int, j::Int, k::Int, is_fake_2d::Bool,
    )::Bool
    dk_lo = is_fake_2d ? 0 : -1
    @inbounds for dk in dk_lo:0, dj in -1:0, di in -1:0
        if _is_outer_ghost(cs_arr[i + di, j + dj, k + dk, 1])
            return true
        end
    end
    return false
end

@inline function _coarse_cell_matches(
        mf::AMReX.JlMultiFab, cba::AMReX.JlBoxArray, fdm::AMReX.JlDistributionMapping,
        ncomp::Int, ng::Int,
    )::Bool
    Int(AMReX.n_comp(mf)) == ncomp || return false
    Int(AMReX.n_grow(mf)) == ng || return false
    ba = AMReX.box_array(mf)
    Int(AMReX.size(ba)) == Int(AMReX.size(cba)) || return false
    n = Int(AMReX.size(ba))
    for b in 0:(n - 1)
        AMReX.bounds(AMReX.get_box(ba, Int32(b))) == AMReX.bounds(AMReX.get_box(cba, Int32(b))) || return false
    end
    dm = AMReX.dmap(mf)
    Int(AMReX.size(dm)) == Int(AMReX.size(fdm)) || return false
    for b in 0:(n - 1)
        AMReX.get_rank(dm, Int64(b)) == AMReX.get_rank(fdm, Int64(b)) || return false
    end
    return true
end

# ----------------------------------------------------------------------------
# Cell-Centered Single-Solve div(E) Transfer Cache: T = P R and T^T = R^T P^T
# ----------------------------------------------------------------------------

mutable struct _DivEShellCache
    extend_crse::Vector{Union{Nothing, AMReX.JlMultiFabAllocated}}
    fold_ghost_crse::Vector{Union{Nothing, AMReX.JlMultiFabAllocated}}
    fold_avg_crse::Vector{Union{Nothing, AMReX.JlMultiFabAllocated}}
    fold_ghost_plans::Vector{Union{Nothing, AMReX.ParallelAddPlan}}
    nlev_built::Int
end

function _DivEShellCache(nlev::Int)
    n = max(0, nlev - 1)
    return _DivEShellCache(
        Union{Nothing, AMReX.JlMultiFabAllocated}[nothing for _ in 1:n],
        Union{Nothing, AMReX.JlMultiFabAllocated}[nothing for _ in 1:n],
        Union{Nothing, AMReX.JlMultiFabAllocated}[nothing for _ in 1:n],
        Union{Nothing, AMReX.ParallelAddPlan}[nothing for _ in 1:n],
        nlev,
    )
end

function _ensure_dive_shell_level!(cache::_DivEShellCache, grid::PICGrid, flev::Int)
    nlev = n_levels(grid)
    if cache.nlev_built != nlev
        cache.extend_crse = Union{Nothing, AMReX.JlMultiFabAllocated}[nothing for _ in 1:max(0, nlev - 1)]
        cache.fold_ghost_crse = Union{Nothing, AMReX.JlMultiFabAllocated}[nothing for _ in 1:max(0, nlev - 1)]
        cache.fold_avg_crse = Union{Nothing, AMReX.JlMultiFabAllocated}[nothing for _ in 1:max(0, nlev - 1)]
        cache.fold_ghost_plans = Union{Nothing, AMReX.ParallelAddPlan}[nothing for _ in 1:max(0, nlev - 1)]
        cache.nlev_built = nlev
    end
    idx = flev # 1-based slot for fine level flev >= 1
    if cache.extend_crse[idx] !== nothing
        return nothing
    end
    clev = flev - 1
    rr = Int32.(AMReX.ref_ratio_tuple(grid.amr, clev))
    fba = AMReX.box_array(grid, flev)
    fdm = AMReX.dist_map(grid, flev)
    cba_on_fine = AMReX.coarsen_box_array(fba, rr)
    c_ba = AMReX.box_array(grid, clev)
    c_dm = AMReX.dist_map(grid, clev)
    cgeom = geometry(grid, clev)
    cache.extend_crse[idx] = AMReX.MultiFab(cba_on_fine, fdm, 1, 2)
    cache.fold_ghost_crse[idx] = AMReX.MultiFab(cba_on_fine, fdm, 1, 2)
    cache.fold_avg_crse[idx] = AMReX.MultiFab(cba_on_fine, fdm, 1, 0)
    cache.fold_ghost_plans[idx] = AMReX.build_parallel_add_plan(
        c_ba, c_dm, cba_on_fine, fdm, cgeom; snghost = 2, dnghost = 0,
    )
    return nothing
end

"""
    dive_extend!(mfs, grid, cache)

Apply the cell-centered AMR extension operator `T = P R` in place on single-component
cell-centered MultiFabs `mfs[1:nlev]`:
- `R` (finest -> coarsest): covered coarse cells = volume average of fine children.
- `P` (coarsest -> finest): fine outer ghost cells = bilinear/trilinear interpolation of coarse centers.
"""
function dive_extend!(
        mfs::AbstractVector{<:AMReX.JlMultiFab},
        grid::PICGrid,
        cache::_DivEShellCache,
    )
    grid.is_gpu && return _gpu_dive_extend!(mfs, grid, cache)
    nlev = n_levels(grid)
    is_fake_2d = grid.is_fake_2d
    dk_max = is_fake_2d ? 0 : 1
    g_z = is_fake_2d ? 0 : 1

    # 1. R: finest to coarsest average_down!
    for flev in (nlev - 1):-1:1
        clev = flev - 1
        rx, ry, rz = Int32.(AMReX.ref_ratio_tuple(grid.amr, clev))
        AMReX.average_down!(
            mfs[flev + 1], mfs[clev + 1],
            geometry(grid, flev), geometry(grid, clev),
            Int32(0), Int32(1), rx, ry, rz,
        )
    end

    # 2. P: coarsest to finest fill_boundary! + outer ghost interpolation
    for lev in 0:(nlev - 1)
        geom = geometry(grid, lev)
        AMReX.fill_boundary!(mfs[lev + 1], geom)
        lev == 0 && continue

        _ensure_dive_shell_level!(cache, grid, lev)
        clev = lev - 1
        rx, ry, rz = Int.(AMReX.ref_ratio_tuple(grid.amr, clev))
        ctmp = cache.extend_crse[lev]::AMReX.JlMultiFabAllocated
        AMReX.set_val!(ctmp, 0.0)
        AMReX.parallel_copy!(
            ctmp, mfs[lev], geometry(grid, clev);
            ncomp = 1, snghost = 0, dnghost = 2,
        )
        cs_mf = grid.cell_status[lev + 1]

        AMReX.each_fab(mfs[lev + 1]) do mfi, vbx, fine_arr
            crse_arr = AMReX.array4(ctmp, mfi)
            st_arr = AMReX.iarray4(cs_mf, mfi)
            rx0, ry0, rz0 = AMReX.bounds(vbx)
            gx = (first(rx0) - 1):(last(rx0) + 1)
            gy = (first(ry0) - 1):(last(ry0) + 1)
            gz = (first(rz0) - g_z):(last(rz0) + g_z)
            @inbounds for k in gz, j in gy, i in gx
                _is_outer_ghost(st_arr[i, j, k, 1]) || continue
                ic, wx = _coarse_cell_parent(i, rx)
                jc, wy = _coarse_cell_parent(j, ry)
                kc, wz = is_fake_2d ? (k, 0.0) : _coarse_cell_parent(k, rz)
                val = 0.0
                for dk in 0:dk_max
                    wk = dk == 0 ? (1.0 - wz) : wz
                    for dj in 0:1
                        wj = dj == 0 ? (1.0 - wy) : wy
                        wjk = wj * wk
                        for di in 0:1
                            wi = di == 0 ? (1.0 - wx) : wx
                            val += wi * wjk * crse_arr[ic + di, jc + dj, kc + dk, 1]
                        end
                    end
                end
                fine_arr[i, j, k, 1] = val
            end
        end
    end
    return nothing
end

"""
    dive_fold!(mfs, grid, cache)

Apply the exact transpose `T^T = R^T P^T` in place on extensive cell-centered quantities
(e.g., charge = density * cell_volume, or volume-weighted mass-matrix action):
- `P^T` (finest -> coarsest): scatter fine outer ghost values to coarse cells via `parallel_add!`.
- `R^T` (coarsest -> finest): distribute covered coarse cells equally onto their fine children.
Folded fine ghost cells and covered coarse cells are set to zero.
"""
function dive_fold!(
        mfs::AbstractVector{<:AMReX.JlMultiFab},
        grid::PICGrid,
        cache::_DivEShellCache,
    )
    grid.is_gpu && return _gpu_dive_fold!(mfs, grid, cache)
    nlev = n_levels(grid)
    is_fake_2d = grid.is_fake_2d
    dk_max = is_fake_2d ? 0 : 1
    g_z = is_fake_2d ? 0 : 1

    # 1. P^T: finest to coarsest
    for flev in (nlev - 1):-1:1
        _ensure_dive_shell_level!(cache, grid, flev)
        clev = flev - 1
        rx, ry, rz = Int.(AMReX.ref_ratio_tuple(grid.amr, clev))
        ctmp = cache.fold_ghost_crse[flev]::AMReX.JlMultiFabAllocated
        plan = cache.fold_ghost_plans[flev]::AMReX.ParallelAddPlan
        AMReX.set_val!(ctmp, 0.0)
        cs_mf = grid.cell_status[flev + 1]

        AMReX.each_fab(mfs[flev + 1]) do mfi, vbx, fine_arr
            crse_arr = AMReX.array4(ctmp, mfi)
            st_arr = AMReX.iarray4(cs_mf, mfi)
            rx0, ry0, rz0 = AMReX.bounds(vbx)
            gx = (first(rx0) - 1):(last(rx0) + 1)
            gy = (first(ry0) - 1):(last(ry0) + 1)
            gz = (first(rz0) - g_z):(last(rz0) + g_z)
            @inbounds for k in gz, j in gy, i in gx
                _is_outer_ghost(st_arr[i, j, k, 1]) || continue
                val = fine_arr[i, j, k, 1]
                fine_arr[i, j, k, 1] = 0.0
                val == 0.0 && continue
                ic, wx = _coarse_cell_parent(i, rx)
                jc, wy = _coarse_cell_parent(j, ry)
                kc, wz = is_fake_2d ? (k, 0.0) : _coarse_cell_parent(k, rz)
                for dk in 0:dk_max
                    wk = dk == 0 ? (1.0 - wz) : wz
                    for dj in 0:1
                        wj = dj == 0 ? (1.0 - wy) : wy
                        wjk = wj * wk
                        for di in 0:1
                            wi = di == 0 ? (1.0 - wx) : wx
                            crse_arr[ic + di, jc + dj, kc + dk, 1] += wi * wjk * val
                        end
                    end
                end
            end
        end
        AMReX.parallel_add!(mfs[clev + 1], ctmp, plan; ncomp = 1, tag = 9101 + flev)
    end

    # 2. R^T: coarsest to finest
    for clev in 0:(nlev - 2)
        flev = clev + 1
        _ensure_dive_shell_level!(cache, grid, flev)
        rx, ry, rz = Int.(AMReX.ref_ratio_tuple(grid.amr, clev))
        share = 1.0 / Float64(rx * ry * (is_fake_2d ? 1 : rz))
        ctmp = cache.fold_avg_crse[flev]::AMReX.JlMultiFabAllocated
        AMReX.set_val!(ctmp, 0.0)
        AMReX.parallel_copy!(
            ctmp, mfs[clev + 1], geometry(grid, clev);
            ncomp = 1, snghost = 0, dnghost = 0,
        )

        AMReX.each_fab(mfs[flev + 1]) do mfi, vbx, fine_arr
            crse_arr = AMReX.array4(ctmp, mfi)
            rx0, ry0, rz0 = AMReX.bounds(vbx)
            @inbounds for k in rz0, j in ry0, i in rx0
                ic = fld(i, rx)
                jc = fld(j, ry)
                kc = is_fake_2d ? k : fld(k, rz)
                fine_arr[i, j, k, 1] += share * crse_arr[ic, jc, kc, 1]
            end
        end

        cs_crse = grid.cell_status[clev + 1]
        AMReX.each_fab(mfs[clev + 1]) do mfi, vbx, arr
            st_arr = AMReX.iarray4(cs_crse, mfi)
            rx0, ry0, rz0 = AMReX.bounds(vbx)
            @inbounds for k in rz0, j in ry0, i in rx0
                if Bit.is_refined(st_arr[i, j, k, 1])
                    arr[i, j, k, 1] = 0.0
                end
            end
        end
    end
    return nothing
end

# ----------------------------------------------------------------------------
# Nodal Coarse-Fine Prolongation, Folding, and Interface Synchronization
# ----------------------------------------------------------------------------

mutable struct _NodalShellCache
    crse_ng0_1::Vector{Union{Nothing, AMReX.JlMultiFabAllocated}}
    crse_ng2_1::Vector{Union{Nothing, AMReX.JlMultiFabAllocated}}
    crse_ng0_3::Vector{Union{Nothing, AMReX.JlMultiFabAllocated}}
    crse_ng2_3::Vector{Union{Nothing, AMReX.JlMultiFabAllocated}}
    fold_plans::Vector{Union{Nothing, AMReX.ParallelAddPlan}}
    nlev_built::Int
end

function _NodalShellCache(nlev::Int)
    n = max(0, nlev - 1)
    return _NodalShellCache(
        Union{Nothing, AMReX.JlMultiFabAllocated}[nothing for _ in 1:n],
        Union{Nothing, AMReX.JlMultiFabAllocated}[nothing for _ in 1:n],
        Union{Nothing, AMReX.JlMultiFabAllocated}[nothing for _ in 1:n],
        Union{Nothing, AMReX.JlMultiFabAllocated}[nothing for _ in 1:n],
        Union{Nothing, AMReX.ParallelAddPlan}[nothing for _ in 1:n],
        nlev,
    )
end

function _ensure_nodal_shell_level!(cache::_NodalShellCache, grid::PICGrid, flev::Int, ncomp::Int)
    nlev = n_levels(grid)
    if cache.nlev_built != nlev
        n = max(0, nlev - 1)
        cache.crse_ng0_1 = Union{Nothing, AMReX.JlMultiFabAllocated}[nothing for _ in 1:n]
        cache.crse_ng2_1 = Union{Nothing, AMReX.JlMultiFabAllocated}[nothing for _ in 1:n]
        cache.crse_ng0_3 = Union{Nothing, AMReX.JlMultiFabAllocated}[nothing for _ in 1:n]
        cache.crse_ng2_3 = Union{Nothing, AMReX.JlMultiFabAllocated}[nothing for _ in 1:n]
        cache.fold_plans = Union{Nothing, AMReX.ParallelAddPlan}[nothing for _ in 1:n]
        cache.nlev_built = nlev
    end
    clev = flev - 1
    rr = Int32.(AMReX.ref_ratio_tuple(grid.amr, clev))
    fnba = AMReX.node_box_array(grid, flev)
    fdm = AMReX.dist_map(grid, flev)
    cnba_on_fine = AMReX.coarsen_box_array(fnba, rr)
    if cache.fold_plans[flev] === nothing
        cache.fold_plans[flev] = AMReX.build_parallel_add_plan(
            AMReX.node_box_array(grid, clev), AMReX.dist_map(grid, clev),
            cnba_on_fine, fdm, geometry(grid, clev); snghost = 0, dnghost = 0,
        )
    end
    if ncomp == 1
        if cache.crse_ng0_1[flev] === nothing
            cache.crse_ng0_1[flev] = AMReX.MultiFab(cnba_on_fine, fdm, 1, 0)
            cache.crse_ng2_1[flev] = AMReX.MultiFab(cnba_on_fine, fdm, 1, 2)
        end
        return (cache.crse_ng0_1[flev]::AMReX.JlMultiFabAllocated, cache.crse_ng2_1[flev]::AMReX.JlMultiFabAllocated, cache.fold_plans[flev]::AMReX.ParallelAddPlan)
    else
        if cache.crse_ng0_3[flev] === nothing
            cache.crse_ng0_3[flev] = AMReX.MultiFab(cnba_on_fine, fdm, 3, 0)
            cache.crse_ng2_3[flev] = AMReX.MultiFab(cnba_on_fine, fdm, 3, 2)
        end
        return (cache.crse_ng0_3[flev]::AMReX.JlMultiFabAllocated, cache.crse_ng2_3[flev]::AMReX.JlMultiFabAllocated, cache.fold_plans[flev]::AMReX.ParallelAddPlan)
    end
end

"""
    fill_fine_lev_edge_from_coarse!(crse, fine, grid, flev, ncomp, cache)

Interpolate fine nodal coarse-fine interface nodes (`_is_coarse_fine_edge`) from the next
coarser level via bilinear (fake-2D) or trilinear (3D) interpolation.
"""
function fill_fine_lev_edge_from_coarse!(
        crse::AMReX.JlMultiFab,
        fine::AMReX.JlMultiFab,
        grid::PICGrid,
        flev::Int,
        ncomp::Int,
        cache::_NodalShellCache,
    )
    grid.is_gpu && return _gpu_fill_fine_lev_edge_from_coarse!(crse, fine, grid, flev, ncomp, cache)
    clev = flev - 1
    rx, ry, rz = Int.(AMReX.ref_ratio_tuple(grid.amr, clev))
    is_fake_2d = grid.is_fake_2d
    ctmp, _, _ = _ensure_nodal_shell_level!(cache, grid, flev, ncomp)
    AMReX.set_val!(ctmp, 0.0)
    AMReX.parallel_copy!(
        ctmp, crse, geometry(grid, clev);
        ncomp = ncomp, snghost = 0, dnghost = 0,
    )
    cs_mf = grid.cell_status[flev + 1]
    AMReX.each_fab(fine) do mfi, vbx, f_arr
        c_arr = AMReX.array4(ctmp, mfi)
        cs_arr = AMReX.iarray4(cs_mf, mfi)
        rx0, ry0, rz0 = AMReX.bounds(vbx)
        @inbounds for k in rz0, j in ry0, i in rx0
            _is_coarse_fine_edge(cs_arr, i, j, k, is_fake_2d) || continue
            ic, wx = _coarse_node_parent(i, rx)
            jc, wy = _coarse_node_parent(j, ry)
            kc, wz = is_fake_2d ? (k, 0.0) : _coarse_node_parent(k, rz)
            for c in 1:ncomp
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
                            val += wi * wjk * c_arr[ic + di, jc + dj, kc + dk, c]
                        end
                    end
                end
                f_arr[i, j, k, c] = val
            end
        end
    end
    return nothing
end

"""
    fill_fine_lev_bny_from_coarse!(crse, fine, grid, flev, ncomp, cache)

Interpolate fine level-boundary ghost nodes (`is_lev_boundary && !is_domain_boundary`)
from the next coarser level via bilinear (fake-2D) or trilinear (3D) interpolation.
"""
function fill_fine_lev_bny_from_coarse!(
        crse::AMReX.JlMultiFab,
        fine::AMReX.JlMultiFab,
        grid::PICGrid,
        flev::Int,
        ncomp::Int,
        cache::_NodalShellCache,
    )
    grid.is_gpu && return _gpu_fill_fine_lev_bny_from_coarse!(crse, fine, grid, flev, ncomp, cache)
    clev = flev - 1
    rx, ry, rz = Int.(AMReX.ref_ratio_tuple(grid.amr, clev))
    is_fake_2d = grid.is_fake_2d
    _, ctmp, _ = _ensure_nodal_shell_level!(cache, grid, flev, ncomp)
    AMReX.set_val!(ctmp, 0.0)
    AMReX.parallel_copy!(
        ctmp, crse, geometry(grid, clev);
        ncomp = ncomp, snghost = 0, dnghost = 2,
    )
    ns_mf = grid.node_status[flev + 1]
    ng_f = Int(AMReX.n_grow(fine))
    g_z = is_fake_2d ? 0 : ng_f
    AMReX.each_fab(fine) do mfi, vbx, f_arr
        c_arr = AMReX.array4(ctmp, mfi)
        ns_arr = AMReX.iarray4(ns_mf, mfi)
        rx0, ry0, rz0 = AMReX.bounds(vbx)
        gx = (first(rx0) - ng_f):(last(rx0) + ng_f)
        gy = (first(ry0) - ng_f):(last(ry0) + ng_f)
        gz = (first(rz0) - g_z):(last(rz0) + g_z)
        @inbounds for k in gz, j in gy, i in gx
            _is_outer_ghost(ns_arr[i, j, k, 1]) || continue
            ic, wx = _coarse_node_parent(i, rx)
            jc, wy = _coarse_node_parent(j, ry)
            kc, wz = is_fake_2d ? (k, 0.0) : _coarse_node_parent(k, rz)
            for c in 1:ncomp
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
                            val += wi * wjk * c_arr[ic + di, jc + dj, kc + dk, c]
                        end
                    end
                end
                f_arr[i, j, k, c] = val
            end
        end
    end
    return nothing
end

"""
    composite_prolong!(mfs, ncomp, grid, cache)

Prolongate nodal values from coarse levels onto fine coarse-fine interface edge nodes
(coarsest to finest so multi-level prolongations compose).
"""
function composite_prolong!(
        mfs::AbstractVector{<:AMReX.JlMultiFab},
        ncomp::Int,
        grid::PICGrid,
        cache::_NodalShellCache,
    )
    nlev = n_levels(grid)
    for flev in 1:(nlev - 1)
        fill_fine_lev_edge_from_coarse!(mfs[flev], mfs[flev + 1], grid, flev, ncomp, cache)
        AMReX.fill_boundary!(mfs[flev + 1], geometry(grid, flev))
        apply_fake2d_k_clamp!(mfs[flev + 1], grid.is_fake_2d)
    end
    return nothing
end

"""
    composite_fold!(mfs, ncomp, grid, cache; do_wall_image=true)

Exact transpose `P^T` of [`composite_prolong!`](@ref): adds owned fine coarse-fine edge
nodes onto coarse parent nodes with the prolongation weights (finest to coarsest).
When `do_wall_image = true` on a non-periodic domain, weights of boundary parents for
hanging edge nodes adjacent to physical walls are doubled (matching `PicComposite.cpp`).
"""
function composite_fold!(
        mfs::AbstractVector{<:AMReX.JlMultiFab},
        ncomp::Int,
        grid::PICGrid,
        cache::_NodalShellCache;
        do_wall_image::Bool = true,
    )
    grid.is_gpu && return _gpu_composite_fold!(mfs, ncomp, grid, cache, do_wall_image)
    nlev = n_levels(grid)
    is_fake_2d = grid.is_fake_2d
    is_per = grid.config.is_periodic
    is_bounded = !all(d -> is_per[d] || (is_fake_2d && d == 3), 1:3)

    for flev in (nlev - 1):-1:1
        clev = flev - 1
        rx, ry, rz = Int.(AMReX.ref_ratio_tuple(grid.amr, clev))
        ctmp, _, plan = _ensure_nodal_shell_level!(cache, grid, flev, ncomp)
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
        use_wi = is_bounded && do_wall_image

        cs_mf = grid.cell_status[flev + 1]
        ns_mf = grid.node_status[flev + 1]
        AMReX.each_fab(mfs[flev + 1]) do mfi, vbx, f_arr
            c_arr = AMReX.array4(ctmp, mfi)
            cs_arr = AMReX.iarray4(cs_mf, mfi)
            ns_arr = AMReX.iarray4(ns_mf, mfi)
            rx0, ry0, rz0 = AMReX.bounds(vbx)
            @inbounds for k in rz0, j in ry0, i in rx0
                (_is_coarse_fine_edge(cs_arr, i, j, k, is_fake_2d) && Bit.is_owner(ns_arr[i, j, k, 1])) || continue
                ic, wx = _coarse_node_parent(i, rx)
                jc, wy = _coarse_node_parent(j, ry)
                kc, wz = is_fake_2d ? (k, 0.0) : _coarse_node_parent(k, rz)
                for dk in 0:1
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
                                c_arr[ic + di, jc + dj, kc + dk, c] += w * f_arr[i, j, k, c]
                            end
                        end
                    end
                end
            end
        end
        AMReX.parallel_add!(mfs[clev + 1], ctmp, plan; ncomp = ncomp, tag = 9201 + flev)
    end
    return nothing
end

"""
    sum_two_lev_interface_node!(crse_mf, fine_mf, grid, clev, cache)

Restrict single-component nodal `fine_mf` onto covered and interface nodes of `crse_mf`
(summing fine contributions onto shared interface nodes) and prolongate back onto fine edge
nodes, matching FLEKS `sum_two_lev_interface_node` (used by `prepare_node_chi_p!`).
"""
function sum_two_lev_interface_node!(
        crse_mf::AMReX.JlMultiFab,
        fine_mf::AMReX.JlMultiFab,
        grid::PICGrid,
        clev::Int,
        cache::_NodalShellCache,
    )
    grid.is_gpu && return _gpu_sum_two_lev_interface_node!(crse_mf, fine_mf, grid, clev, cache)
    flev = clev + 1
    rx, ry, rz = Int32.(AMReX.ref_ratio_tuple(grid.amr, clev))
    cgeom = geometry(grid, clev)
    fgeom = geometry(grid, flev)
    is_fake_2d = grid.is_fake_2d
    dk_lo = is_fake_2d ? 0 : -1

    crse_of_fine, _, _ = _ensure_nodal_shell_level!(cache, grid, flev, 1)
    AMReX.set_val!(crse_of_fine, 0.0)
    AMReX.average_down_nodal!(fine_mf, crse_of_fine, rx, ry, rz, Int32(0))
    from_fine = allocate_node_mf(grid, clev, 1, 0; init_val = 0.0)
    AMReX.parallel_copy!(from_fine, crse_of_fine, cgeom; ncomp = 1, snghost = 0, dnghost = 0)

    cs_crse = grid.cell_status[clev + 1]
    AMReX.each_fab(crse_mf) do mfi, vbx, c_arr
        f_arr = AMReX.array4(from_fine, mfi)
        cs_arr = AMReX.iarray4(cs_crse, mfi)
        rx0, ry0, rz0 = AMReX.bounds(vbx)
        @inbounds for k in rz0, j in ry0, i in rx0
            has_cov = false
            for dk in dk_lo:0, dj in -1:0, di in -1:0
                if Bit.is_refined(cs_arr[i + di, j + dj, k + dk, 1])
                    has_cov = true
                    break
                end
            end
            if has_cov
                c_arr[i, j, k, 1] += f_arr[i, j, k, 1]
            end
        end
    end
    AMReX.override_sync!(crse_mf, grid.node_status[clev + 1], Bit.is_owner, cgeom; ncomp = 1)
    apply_fake2d_k_clamp!(crse_mf, is_fake_2d)

    # Copy summed coarse values back onto fine edge nodes
    fill_fine_lev_edge_from_coarse!(crse_mf, fine_mf, grid, flev, 1, cache)
    AMReX.override_sync!(fine_mf, grid.node_status[flev + 1], Bit.is_owner, fgeom; ncomp = 1)
    apply_fake2d_k_clamp!(fine_mf, is_fake_2d)
    return nothing
end

# ----------------------------------------------------------------------------
# Nodal EMF Interface Synchronization (PicHybrid.cpp:2965-3066)
# ----------------------------------------------------------------------------

"""
    sync_emf_at_interface!(node_emf, grid, cache; apply_bc_cb = nothing)

Synchronize nodal electric field `node_emf` across AMR coarse-fine interfaces so coarse and
fine Faraday updates see a consistent EMF: averages owned fine nodes down to covered coarse
nodes, enforces fine-to-coarse interface consistency, and optionally invokes `apply_bc_cb`
before synchronizing nodal values across boxes.
"""
function sync_emf_at_interface!(
        node_emf::AbstractVector{<:AMReX.JlMultiFab},
        grid::PICGrid,
        cache::_NodalShellCache;
        apply_bc_cb = nothing,
    )
    grid.is_gpu && return _gpu_sync_emf_at_interface!(node_emf, grid, cache, apply_bc_cb)
    nlev = n_levels(grid)
    nlev <= 1 && return nothing
    is_fake_2d = grid.is_fake_2d
    dk_lo = is_fake_2d ? 0 : -1

    for flev in (nlev - 1):-1:1
        clev = flev - 1
        rx, ry, rz = Int32.(AMReX.ref_ratio_tuple(grid.amr, clev))
        cgeom = geometry(grid, clev)
        fgeom = geometry(grid, flev)

        AMReX.override_sync!(node_emf[flev + 1], grid.node_status[flev + 1], Bit.is_owner, fgeom; ncomp = 3)
        crse_of_fine, _, _ = _ensure_nodal_shell_level!(cache, grid, flev, 3)
        AMReX.set_val!(crse_of_fine, 0.0)
        AMReX.average_down_nodal!(node_emf[flev + 1], crse_of_fine, rx, ry, rz, Int32(0))
        from_fine = allocate_node_mf(grid, clev, 3, 0; init_val = 0.0)
        AMReX.parallel_copy!(from_fine, crse_of_fine, cgeom; ncomp = 3, snghost = 0, dnghost = 0)

        cs_crse = grid.cell_status[clev + 1]
        AMReX.each_fab(node_emf[clev + 1]) do mfi, vbx, e_arr
            ef_arr = AMReX.array4(from_fine, mfi)
            cs_arr = AMReX.iarray4(cs_crse, mfi)
            rx0, ry0, rz0 = AMReX.bounds(vbx)
            @inbounds for k in rz0, j in ry0, i in rx0
                has_cov = false
                has_uncov = false
                for dk in dk_lo:0, dj in -1:0, di in -1:0
                    st = cs_arr[i + di, j + dj, k + dk, 1]
                    if Bit.is_refined(st)
                        has_cov = true
                    elseif !Bit.is_domain_boundary(st)
                        has_uncov = true
                    end
                end
                if has_cov && has_uncov
                    e_arr[i, j, k, 1] = ef_arr[i, j, k, 1]
                    e_arr[i, j, k, 2] = ef_arr[i, j, k, 2]
                    e_arr[i, j, k, 3] = ef_arr[i, j, k, 3]
                end
            end
        end
        AMReX.override_sync!(node_emf[clev + 1], grid.node_status[clev + 1], Bit.is_owner, cgeom; ncomp = 3)
        apply_fake2d_k_clamp!(node_emf[clev + 1], is_fake_2d)
    end

    for flev in 1:(nlev - 1)
        fgeom = geometry(grid, flev)
        fill_fine_lev_edge_from_coarse!(node_emf[flev], node_emf[flev + 1], grid, flev, 3, cache)
        AMReX.override_sync!(node_emf[flev + 1], grid.node_status[flev + 1], Bit.is_owner, fgeom; ncomp = 3)
        apply_fake2d_k_clamp!(node_emf[flev + 1], is_fake_2d)
        if apply_bc_cb !== nothing
            apply_bc_cb(node_emf[flev + 1], flev)
        end
    end
    return nothing
end

function fill_interface_and_ghost_emf_from_coarse!(
        node_emf::AbstractVector{<:AMReX.JlMultiFab},
        grid::PICGrid,
        cache::_NodalShellCache;
        apply_bc_cb = nothing,
    )
    nlev = n_levels(grid)
    nlev <= 1 && return nothing
    is_fake_2d = grid.is_fake_2d

    for flev in 1:(nlev - 1)
        fgeom = geometry(grid, flev)
        fill_fine_lev_edge_from_coarse!(node_emf[flev], node_emf[flev + 1], grid, flev, 3, cache)
        fill_fine_lev_bny_from_coarse!(node_emf[flev], node_emf[flev + 1], grid, flev, 3, cache)
        grid.is_gpu && AMReX.sync_julia_stream!()
        AMReX.override_sync!(node_emf[flev + 1], grid.node_status[flev + 1], Bit.is_owner, fgeom; ncomp = 3)
        apply_fake2d_k_clamp!(node_emf[flev + 1], is_fake_2d)
        if apply_bc_cb !== nothing
            apply_bc_cb(node_emf[flev + 1], flev)
        end
    end
    return nothing
end

# ----------------------------------------------------------------------------
# Divergence-Free CGLS Covered-B Relaxation (PicHybrid.cpp:3180-3420)
# ----------------------------------------------------------------------------

mutable struct _CoveredBRelaxState
    target::Vector{AMReX.JlMultiFabAllocated}
    residual::Vector{AMReX.JlMultiFabAllocated}
    curl_p::Vector{AMReX.JlMultiFabAllocated}
    curlT_r::Vector{AMReX.JlMultiFabAllocated}
    dir_p::Vector{AMReX.JlMultiFabAllocated}
    inner_mask::Vector{AMReX.JliMultiFabAllocated}
end

function _CoveredBRelaxState(grid::PICGrid)
    nlev = n_levels(grid)
    nc = max(0, nlev - 1)
    return _CoveredBRelaxState(
        [allocate_cell_mf(grid, l, 3, 0) for l in 0:(nc - 1)],
        [allocate_cell_mf(grid, l, 3, 1) for l in 0:(nc - 1)],
        [allocate_cell_mf(grid, l, 3, 0) for l in 0:(nc - 1)],
        [allocate_node_mf(grid, l, 3, 0) for l in 0:(nc - 1)],
        [allocate_node_mf(grid, l, 3, 1) for l in 0:(nc - 1)],
        [allocate_node_imf(grid, l, 1, 0) for l in 0:(nc - 1)],
    )
end

@inline function _nodal_owner_dot(
        a::AMReX.JlMultiFab, b::AMReX.JlMultiFab, ns_mf::AMReX.JliMultiFab, ncomp::Int,
    )::Float64
    s_ref = Ref(0.0)
    AMReX.each_fab(a) do mfi, vbx, aa
        ba = AMReX.array4(b, mfi)
        ns_arr = AMReX.iarray4(ns_mf, mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        loc = 0.0
        @inbounds for c in 1:ncomp, k in rz, j in ry, i in rx
            if Bit.is_owner(ns_arr[i, j, k, 1])
                loc += aa[i, j, k, c] * ba[i, j, k, c]
            end
        end
        s_ref[] += loc
    end
    return AMReX.parallel_nprocs() > 1 ? Float64(AMReX.parallel_reduce_sum_real(s_ref[])) : s_ref[]
end

"""
    relax_covered_B_to_fine!(center_B, grid, clev, state;
                             relax_weight=1.0, vac_relax_weight=-1.0, node_chi_p=nothing)

Relax covered coarse `center_B[clev + 1]` toward the cell-average of `center_B[clev + 2]`
via divergence-free nodal curl corrections `B += curl(A)` solved by CGLS (preserving coarse
`div(B)` to machine precision).

When `0 <= vac_relax_weight < relax_weight` and `node_chi_p !== nothing`, smoothly attenuates
the relaxation weight from `relax_weight` (dense plasma) down to `vac_relax_weight` (evacuated
wake, `chi_p << 1`) using the minimum corner susceptibility of each covered coarse cell.
"""
function relax_covered_B_to_fine!(
        center_B::AbstractVector{<:AMReX.JlMultiFab},
        grid::PICGrid,
        clev::Int,
        state::_CoveredBRelaxState;
        relax_weight::Float64 = 1.0,
        vac_relax_weight::Float64 = -1.0,
        node_chi_p::Union{Nothing, AbstractVector{<:AMReX.JlMultiFab}} = nothing,
    )
    grid.is_gpu && return _gpu_relax_covered_B_to_fine!(
        center_B, grid, clev, state, relax_weight, vac_relax_weight, node_chi_p,
    )
    relax_weight <= 0.0 && return nothing
    flev = clev + 1
    flev >= n_levels(grid) && return nothing

    B = center_B[clev + 1]
    Bf = center_B[flev + 1]
    cgeom = geometry(grid, clev)
    fgeom = geometry(grid, flev)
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

    AMReX.copy!(target, B, 0, 0, 3, 0)
    AMReX.average_down!(Bf, target, fgeom, cgeom, Int32(0), Int32(3), rx_r, ry_r, rz_r)

    use_chi_p = (vac_relax_weight >= 0.0) && (vac_relax_weight < relax_weight) &&
        (node_chi_p !== nothing) && (idx <= length(node_chi_p))

    if is_fake_2d && !use_chi_p
        AMReX.lincomb!(B, 1.0 - relax_weight, B, 2, relax_weight, target, 2, 2, 1, 0)
    end

    cs_mf = grid.cell_status[idx]
    ns_mf = grid.node_status[idx]

    # Build inner-node mask: nodes surrounded by all-refined coarse cells
    AMReX.each_fab(inner_mask) do mfi, vbx, m_arr
        st_arr = AMReX.iarray4(cs_mf, mfi)
        rx0, ry0, rz0 = AMReX.bounds(vbx)
        @inbounds for k in rz0, j in ry0, i in rx0
            inner = true
            for kk in 0:k_off
                inner || break
                for jj in 0:1
                    inner || break
                    for ii in 0:1
                        if !Bit.is_refined(st_arr[i - ii, j - jj, k - kk, 1])
                            inner = false
                            break
                        end
                    end
                end
            end
            m_arr[i, j, k, 1] = inner ? Int32(1) : Int32(0)
        end
    end

    inv_dx = inv_cell_size(grid, clev)
    c_fac = use_z ? 0.25 : 0.5
    c_idx = c_fac * inv_dx[1]
    c_idy = c_fac * inv_dx[2]
    c_idz = use_z ? (c_fac * inv_dx[3]) : 0.0

    function _apply_curlT!()
        AMReX.fill_boundary!(r, cgeom)
        AMReX.each_fab(s) do mfi, vbx, sa
            da = AMReX.array4(r, mfi)
            ma = AMReX.iarray4(inner_mask, mfi)
            rx0, ry0, rz0 = AMReX.bounds(vbx)
            @inbounds for k in rz0, j in ry0, i in rx0
                if ma[i, j, k, 1] == 0
                    sa[i, j, k, 1] = 0.0
                    sa[i, j, k, 2] = 0.0
                    sa[i, j, k, 3] = 0.0
                    continue
                end
                pzT_y = 0.0; pzT_x = 0.0
                if use_z
                    for jj in 0:1, ii in 0:1
                        pzT_y += da[i - ii, j - jj, k - 1, 2] - da[i - ii, j - jj, k, 2]
                        pzT_x += da[i - ii, j - jj, k - 1, 1] - da[i - ii, j - jj, k, 1]
                    end
                    pzT_y *= c_idz
                    pzT_x *= c_idz
                end
                pyT_x = 0.0; pyT_z = 0.0
                for kk in 0:k_off, ii in 0:1
                    pyT_x += da[i - ii, j - 1, k - kk, 1] - da[i - ii, j, k - kk, 1]
                    pyT_z += da[i - ii, j - 1, k - kk, 3] - da[i - ii, j, k - kk, 3]
                end
                pyT_x *= c_idy
                pyT_z *= c_idy
                pxT_z = 0.0; pxT_y = 0.0
                for kk in 0:k_off, jj in 0:1
                    pxT_z += da[i - 1, j - jj, k - kk, 3] - da[i, j - jj, k - kk, 3]
                    pxT_y += da[i - 1, j - jj, k - kk, 2] - da[i, j - jj, k - kk, 2]
                end
                pxT_z *= c_idx
                pxT_y *= c_idx

                sa[i, j, k, 1] = pzT_y - pyT_z
                sa[i, j, k, 2] = pxT_z - pzT_x
                sa[i, j, k, 3] = pyT_x - pxT_y
            end
        end
        return nothing
    end

    function _apply_curl!()
        if use_z
            curl_node_to_center!(p, q, inv_dx; is_fake_2d = false)
            return nothing
        end
        AMReX.each_fab(q) do mfi, vbx, qa
            pa = AMReX.array4(p, mfi)
            rx0, ry0, rz0 = AMReX.bounds(vbx)
            @inbounds for k in rz0, j in ry0, i in rx0
                pyAz = c_idy * (pa[i, j + 1, 0, 3] + pa[i + 1, j + 1, 0, 3] - pa[i, j, 0, 3] - pa[i + 1, j, 0, 3])
                pxAz = c_idx * (pa[i + 1, j, 0, 3] + pa[i + 1, j + 1, 0, 3] - pa[i, j, 0, 3] - pa[i, j + 1, 0, 3])
                qa[i, j, k, 1] = pyAz
                qa[i, j, k, 2] = -pxAz
                qa[i, j, k, 3] = 0.0
            end
        end
        return nothing
    end

    AMReX.set_val!(r, 0.0)
    chi_mf = use_chi_p ? node_chi_p[idx] : nothing
    AMReX.each_fab(B) do mfi, vbx, b_arr
        d_arr = AMReX.array4(r, mfi)
        t_arr = AMReX.array4(target, mfi)
        st_arr = AMReX.iarray4(cs_mf, mfi)
        chi_arr = use_chi_p ? AMReX.array4(chi_mf, mfi) : nothing
        rx0, ry0, rz0 = AMReX.bounds(vbx)
        @inbounds for k in rz0, j in ry0, i in rx0
            Bit.is_refined(st_arr[i, j, k, 1]) || continue
            w_cell = relax_weight
            if use_chi_p
                min_chi = 1.0e4
                for ok in 0:k_off, oj in 0:1, oi in 0:1
                    cv = chi_arr[i + oi, j + oj, k + ok, 1]
                    cv < min_chi && (min_chi = cv)
                end
                chi2 = min_chi * min_chi
                w_cell = vac_relax_weight + (relax_weight - vac_relax_weight) * (chi2 / (1.0 + chi2))
                if is_fake_2d
                    b_arr[i, j, k, 3] += w_cell * (t_arr[i, j, k, 3] - b_arr[i, j, k, 3])
                end
            end
            for c in 1:n_relax
                d_arr[i, j, k, c] = w_cell * (t_arr[i, j, k, c] - b_arr[i, j, k, c])
            end
        end
    end

    _apply_curlT!()
    AMReX.set_val!(p, 0.0)
    AMReX.copy!(p, s, 0, 0, 3, 0)
    AMReX.fill_boundary!(p, cgeom)
    gamma = _nodal_owner_dot(s, s, ns_mf, 3)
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
        gamma_new = _nodal_owner_dot(s, s, ns_mf, 3)
        beta = gamma_new / gamma
        AMReX.lincomb!(p, 1.0, s, 0, beta, p, 0, 0, 3, 0)
        AMReX.fill_boundary!(p, cgeom)
        gamma = gamma_new
    end
    return nothing
end

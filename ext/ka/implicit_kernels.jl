# GPU KernelAbstractions ports for ImplicitPICSimulation (Mode 1 linear ECsim,
# block preconditioners Diag/BJ/DILU/MBILU/BILU, GL-ECSIM GMRES & MLMG divE cleaning,
# and Mode 2 charge-conserving segment-split Esirkepov + AA/JFNK nonlinear solver).

const _IMPLICIT_GPU_CACHE = WeakKeyDict{Any, Any}()

@inline _vec_data(v::AMReX.GenericMPIDistVector) = v.data
@inline _vec_data(v::AbstractVector) = v

# ---------------------------------------------------------------------------
# DOF Mapping, Per-Simulation GPU Workspaces & Cache
# ---------------------------------------------------------------------------

struct _GpuLevelDofMap{VI32 <: AbstractVector{Int32}}
    d_fab::VI32
    d_i::VI32
    d_j::VI32
    d_k::VI32
    offset::Int
    count::Int
end

mutable struct _GpuNodeDofCache{VI32 <: AbstractVector{Int32}}
    epoch::Int
    status_ptrs::Vector{Ptr{Cvoid}}
    levels::Vector{_GpuLevelDofMap{VI32}}
    n_nodes::Int
    host_coords::Vector{NTuple{4, Int}}
end

mutable struct _GpuCellDofCache{VI32 <: AbstractVector{Int32}}
    epoch::Int
    exclude_body::Bool
    status_ptrs::Vector{Ptr{Cvoid}}
    levels::Vector{_GpuLevelDofMap{VI32}}
    n_cells::Int
end

mutable struct _GpuCCWorkspace{GV <: AbstractVector{Float64}, GM <: AbstractMatrix{Float64}, MDV}
    b_field::GV
    x_curr::GV
    res::GV
    neg_res::GV
    delta::GV
    x_best::GV
    g_curr::GV
    dF_buf::GM
    dG_buf::GM
    f_prev::GV
    g_prev::GV
    x_next::GV
    A_aa_buf::Matrix{Float64}
    b_aa_buf::Vector{Float64}
    x_pert::GV
    res_pert::GV
    res0::GV
    jfnk_ws::Any
end

function _create_gpu_cc_ws(backend, ndof::Int, m_aa::Int, ::Type{MDV}) where {MDV}
    alloc() = KA.zeros(backend, Float64, ndof)
    return _GpuCCWorkspace{typeof(alloc()), typeof(KA.zeros(backend, Float64, ndof, max(m_aa, 1))), MDV}(
        alloc(), alloc(), alloc(), alloc(), alloc(), alloc(),
        alloc(),
        KA.zeros(backend, Float64, ndof, max(m_aa, 1)),
        KA.zeros(backend, Float64, ndof, max(m_aa, 1)),
        alloc(), alloc(), alloc(),
        Matrix{Float64}(undef, max(m_aa, 1), max(m_aa, 1)),
        Vector{Float64}(undef, max(m_aa, 1)),
        alloc(), alloc(), alloc(),
        nothing,
    )
end

struct _GpuDivEEllCache{
        VI32 <: AbstractVector{Int32},
        MI32 <: AbstractMatrix{Int32},
        GV <: AbstractVector{Float64},
        GM <: AbstractMatrix{Float64},
    }
    cell_map::_GpuCellDofCache{VI32}
    nbr::MI32
    A_val::GM
    x::GV
    v0::GV
    v1::GV
    q::GV
    w0::GV
    w1::GV
    part::GV
    sc::GV
    hsc::Vector{Float64}
    nst::Int
    n::Int
end

mutable struct _ImplicitGpuCache{
        GV <: AbstractVector{Float64},
        GM <: AbstractMatrix{Float64},
        VI32 <: AbstractVector{Int32},
        MI32 <: AbstractMatrix{Int32},
        VB3 <: AbstractVector{SMatrix{3, 3, Float64, 9}},
        MDV,
    }
    node_map_all::Union{Nothing, _GpuNodeDofCache{VI32}}
    node_map_active::Union{Nothing, _GpuNodeDofCache{VI32}}
    cell_map_all::Union{Nothing, _GpuCellDofCache{VI32}}
    cell_map_active::Union{Nothing, _GpuCellDofCache{VI32}}
    b_vec::GV
    x0_vec::GV
    divE_b_vec::GV
    invB::VB3
    gmres_ws::Any
    bicgstab_ws::Any
    divE_gmres_ws::Any
    divE_minres_ws::Any
    divE_ell_all::Union{Nothing, _GpuDivEEllCache{VI32, MI32, GV, GM}}
    divE_ell_active::Union{Nothing, _GpuDivEEllCache{VI32, MI32, GV, GM}}
    cc_ws::Union{Nothing, _GpuCCWorkspace{GV, GM, MDV}}
end

function _get_implicit_cache(sim::LP.ImplicitPICSimulation, backend)
    c = get(_IMPLICIT_GPU_CACHE, sim, nothing)
    if c !== nothing
        return c::_ImplicitGpuCache
    end
    b0 = KA.zeros(backend, Float64, 0)
    x0 = KA.zeros(backend, Float64, 0)
    db0 = KA.zeros(backend, Float64, 0)
    invB0 = KA.allocate(backend, SMatrix{3, 3, Float64, 9}, 0)
    vi0 = KA.zeros(backend, Int32, 0)
    mi0 = KA.zeros(backend, Int32, 0, 0)
    gm0 = KA.zeros(backend, Float64, 0, 0)
    MDV = AMReX.GenericMPIDistVector{Float64, typeof(b0)}
    c = _ImplicitGpuCache{typeof(b0), typeof(gm0), typeof(vi0), typeof(mi0), typeof(invB0), MDV}(
        nothing, nothing, nothing, nothing,
        b0, x0, db0, invB0,
        nothing, nothing, nothing, nothing, nothing, nothing, nothing,
    )
    _IMPLICIT_GPU_CACHE[sim] = c
    return c
end

function _status_ptrs(mfs)
    return Ptr{Cvoid}[mf.cpp_object for mf in mfs]
end

function _build_node_dof_cache(grid::LP.PICGrid, backend, active_only::Bool)
    nlev = LP.n_levels(grid)
    levels = Vector{_GpuLevelDofMap{typeof(KA.zeros(backend, Int32, 0))}}(undef, nlev)
    host_coords = NTuple{4, Int}[]
    offset = 0

    for lev in 0:(nlev - 1)
        ns = grid.node_status[lev + 1]
        h_ns = AMReX.pinned_imultifab(ns; nghost = 0)
        AMReX.copy_mf_to_host!(h_ns, ns; nghost = 0, sync = true)

        h_fab = Int32[]
        h_i = Int32[]
        h_j = Int32[]
        h_k = Int32[]
        fab_idx = Int32(0)
        AMReX.each_fab(h_ns; tiling = false) do _, vbx, ns_arr
            fab_idx += Int32(1)
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for k in rz, j in ry, i in rx
                st = ns_arr[i, j, k, 1]
                if Bit.is_owner(st) && (!active_only || Bit.is_kinetic_active(st))
                    push!(h_fab, fab_idx)
                    push!(h_i, Int32(i))
                    push!(h_j, Int32(j))
                    push!(h_k, Int32(k))
                    push!(host_coords, (lev, i, j, k))
                end
            end
        end

        cnt = length(h_i)
        d_fab = KA.allocate(backend, Int32, cnt)
        d_i = KA.allocate(backend, Int32, cnt)
        d_j = KA.allocate(backend, Int32, cnt)
        d_k = KA.allocate(backend, Int32, cnt)
        if cnt > 0
            copyto!(d_fab, 1, h_fab, 1, cnt)
            copyto!(d_i, 1, h_i, 1, cnt)
            copyto!(d_j, 1, h_j, 1, cnt)
            copyto!(d_k, 1, h_k, 1, cnt)
        end
        levels[lev + 1] = _GpuLevelDofMap(d_fab, d_i, d_j, d_k, offset, cnt)
        offset += cnt
    end

    return _GpuNodeDofCache(
        active_only ? _MARK_REGION_EPOCH[] : 0,
        _status_ptrs(grid.node_status),
        levels,
        offset,
        host_coords,
    )
end

function _get_node_dof_cache(cache::_ImplicitGpuCache, grid::LP.PICGrid, backend, active_only::Bool)
    cur_ptrs = _status_ptrs(grid.node_status)
    existing = active_only ? cache.node_map_active : cache.node_map_all
    cur_epoch = active_only ? _MARK_REGION_EPOCH[] : 0
    if existing !== nothing && existing.status_ptrs == cur_ptrs && existing.epoch == cur_epoch
        return existing
    end
    built = _build_node_dof_cache(grid, backend, active_only)
    if active_only
        cache.node_map_active = built
    else
        cache.node_map_all = built
    end
    return built
end

function _build_cell_dof_cache(grid::LP.PICGrid, backend, active_only::Bool, exclude_body::Bool)
    nlev = LP.n_levels(grid)
    levels = Vector{_GpuLevelDofMap{typeof(KA.zeros(backend, Int32, 0))}}(undef, nlev)
    offset = 0

    for lev in 0:(nlev - 1)
        cs = grid.cell_status[lev + 1]
        h_cs = AMReX.pinned_imultifab(cs; nghost = 0)
        AMReX.copy_mf_to_host!(h_cs, cs; nghost = 0, sync = true)

        h_fab = Int32[]
        h_i = Int32[]
        h_j = Int32[]
        h_k = Int32[]
        fab_idx = Int32(0)
        AMReX.each_fab(h_cs; tiling = false) do _, vbx, st_arr
            fab_idx += Int32(1)
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for k in rz, j in ry, i in rx
                st = st_arr[i, j, k, 1]
                if Bit.is_owner(st) && !Bit.is_refined(st) &&
                        (!active_only || Bit.is_kinetic_active(st)) &&
                        (!exclude_body || !Bit.is_body(st))
                    push!(h_fab, fab_idx)
                    push!(h_i, Int32(i))
                    push!(h_j, Int32(j))
                    push!(h_k, Int32(k))
                end
            end
        end

        cnt = length(h_i)
        d_fab = KA.allocate(backend, Int32, cnt)
        d_i = KA.allocate(backend, Int32, cnt)
        d_j = KA.allocate(backend, Int32, cnt)
        d_k = KA.allocate(backend, Int32, cnt)
        if cnt > 0
            copyto!(d_fab, 1, h_fab, 1, cnt)
            copyto!(d_i, 1, h_i, 1, cnt)
            copyto!(d_j, 1, h_j, 1, cnt)
            copyto!(d_k, 1, h_k, 1, cnt)
        end
        levels[lev + 1] = _GpuLevelDofMap(d_fab, d_i, d_j, d_k, offset, cnt)
        offset += cnt
    end

    return _GpuCellDofCache(
        _MARK_REGION_EPOCH[],
        exclude_body,
        _status_ptrs(grid.cell_status),
        levels,
        offset,
    )
end

function _get_cell_dof_cache(
        cache::_ImplicitGpuCache, grid::LP.PICGrid, backend,
        active_only::Bool, exclude_body::Bool = false,
    )
    cur_ptrs = _status_ptrs(grid.cell_status)
    existing = active_only ? cache.cell_map_active : cache.cell_map_all
    cur_epoch = _MARK_REGION_EPOCH[]
    if existing !== nothing && existing.status_ptrs == cur_ptrs &&
            existing.epoch == cur_epoch && existing.exclude_body == exclude_body
        return existing
    end
    built = _build_cell_dof_cache(grid, backend, active_only, exclude_body)
    if active_only
        cache.cell_map_active = built
    else
        cache.cell_map_all = built
    end
    return built
end

# ---------------------------------------------------------------------------
# Pack / Unpack & Active-Region Masking Kernels
# ---------------------------------------------------------------------------

@kernel function _pack_node_mf_kernel!(
        vec, d_mf,
        @Const(d_fab), @Const(d_i), @Const(d_j), @Const(d_k),
        @Const(offset::Int), @Const(cnt::Int),
    )
    m = @index(Global, Linear)
    @inbounds if m <= cnt
        arr = d_mf[Int(d_fab[m])].arr
        i = Int(d_i[m]); j = Int(d_j[m]); k = Int(d_k[m])
        base = 3 * (offset + m - 1)
        vec[base + 1] = arr[i, j, k, 1]
        vec[base + 2] = arr[i, j, k, 2]
        vec[base + 3] = arr[i, j, k, 3]
    end
end

@kernel function _unpack_node_mf_kernel!(
        d_mf, @Const(vec),
        @Const(d_fab), @Const(d_i), @Const(d_j), @Const(d_k),
        @Const(offset::Int), @Const(cnt::Int),
    )
    m = @index(Global, Linear)
    @inbounds if m <= cnt
        arr = d_mf[Int(d_fab[m])].arr
        i = Int(d_i[m]); j = Int(d_j[m]); k = Int(d_k[m])
        base = 3 * (offset + m - 1)
        arr[i, j, k, 1] = vec[base + 1]
        arr[i, j, k, 2] = vec[base + 2]
        arr[i, j, k, 3] = vec[base + 3]
    end
end

function _gpu_pack_node_mf_to_vec!(
        vec, mf_vec, node_map::_GpuNodeDofCache, backend,
    )
    vdata = _vec_data(vec)
    for lev_idx in eachindex(node_map.levels)
        lm = node_map.levels[lev_idx]
        lm.count == 0 && continue
        d_mf = _get_desc(mf_vec[lev_idx])
        _pack_node_mf_kernel!(backend, 256)(
            vdata, d_mf.entries, lm.d_fab, lm.d_i, lm.d_j, lm.d_k,
            lm.offset, lm.count; ndrange = lm.count,
        )
    end
    return vec
end

function _gpu_unpack_vec_to_node_mf!(
        mf_vec, vec, grid::LP.PICGrid, field_bc::LP.FieldBCConfig,
        node_map::_GpuNodeDofCache, backend; apply_bc::Bool = true,
    )
    vdata = _vec_data(vec)
    nlev = LP.n_levels(grid)
    for lev in 0:(nlev - 1)
        mf = mf_vec[lev + 1]
        AMReX.set_val!(mf, 0.0)
        lm = node_map.levels[lev + 1]
        if lm.count > 0
            d_mf = _get_desc(mf)
            _unpack_node_mf_kernel!(backend, 256)(
                d_mf.entries, vdata, lm.d_fab, lm.d_i, lm.d_j, lm.d_k,
                lm.offset, lm.count; ndrange = lm.count,
            )
        end
        AMReX.sum_boundary!(mf, LP.geometry(grid, lev))
        if apply_bc
            LP.apply_node_E_bc!(grid, lev, mf, field_bc; clamp_lev_boundary = (lev == 0))
        end
    end
    return nothing
end

@kernel function _pack_cell_mf_kernel!(
        vec, d_mf,
        @Const(d_fab), @Const(d_i), @Const(d_j), @Const(d_k),
        @Const(offset::Int), @Const(cnt::Int), @Const(scale::Float64),
    )
    m = @index(Global, Linear)
    @inbounds if m <= cnt
        arr = d_mf[Int(d_fab[m])].arr
        i = Int(d_i[m]); j = Int(d_j[m]); k = Int(d_k[m])
        vec[offset + m] = scale * arr[i, j, k, 1]
    end
end

@kernel function _unpack_cell_mf_kernel!(
        d_mf, @Const(vec),
        @Const(d_fab), @Const(d_i), @Const(d_j), @Const(d_k),
        @Const(offset::Int), @Const(cnt::Int),
    )
    m = @index(Global, Linear)
    @inbounds if m <= cnt
        arr = d_mf[Int(d_fab[m])].arr
        i = Int(d_i[m]); j = Int(d_j[m]); k = Int(d_k[m])
        arr[i, j, k, 1] = vec[offset + m]
    end
end

@kernel function _zero_active_nodes_kernel!(
        d_mf, d_ns, @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    )
    lin = @index(Global, Linear)
    if lin <= mx * my * mz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        arr = @inbounds d_mf[fab_idx].arr
        ns_arr = @inbounds d_ns[fab_idx].arr
        dims = size(arr.data)
        if tx0 < dims[1] && ty0 < dims[2] && tz0 < dims[3]
            i = Int(arr.lo[1]) + tx0
            j = Int(arr.lo[2]) + ty0
            k = Int(arr.lo[3]) + tz0
            z0 = zero(eltype(arr))
            @inbounds if Bit.is_kinetic_active(ns_arr[i, j, k, 1])
                arr[i, j, k, 1] = z0
                arr[i, j, k, 2] = z0
                arr[i, j, k, 3] = z0
            end
        end
    end
end

@kernel function _mask_non_active_nodes_kernel!(
        d_mf, d_b, d_ns, @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    )
    lin = @index(Global, Linear)
    if lin <= mx * my * mz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        arr = @inbounds d_mf[fab_idx].arr
        b_arr = @inbounds d_b[fab_idx].arr
        ns_arr = @inbounds d_ns[fab_idx].arr
        dims = size(arr.data)
        if tx0 < dims[1] && ty0 < dims[2] && tz0 < dims[3]
            i = Int(arr.lo[1]) + tx0
            j = Int(arr.lo[2]) + ty0
            k = Int(arr.lo[3]) + tz0
            @inbounds if !Bit.is_kinetic_active(ns_arr[i, j, k, 1])
                arr[i, j, k, 1] = b_arr[i, j, k, 1]
                arr[i, j, k, 2] = b_arr[i, j, k, 2]
                arr[i, j, k, 3] = b_arr[i, j, k, 3]
            end
        end
    end
end

function LP._gpu_mask_non_active_nodes!(
        mf::AMReX.JlMultiFab, b_mf::AMReX.JlMultiFab, ns_mf::AMReX.JliMultiFab,
    )::Nothing
    _with_ext_stream(; sync_on_exit = true) do
        d_mf, fdims = _get_desc_and_fabdims(mf)
        d_b = _get_desc(b_mf)
        d_ns = _get_desc(ns_mf)
        backend = KA.get_backend(d_mf.entries)
        mx = Int(fdims[1]); my = Int(fdims[2]); mz = Int(fdims[3])
        _launch_3d!(
            _mask_non_active_nodes_kernel!, backend, mx, my, mz, d_mf.n_fabs,
            d_mf, d_b, d_ns, mx, my, mz, d_mf.n_fabs,
        )
    end
    return nothing
end

@kernel function _dirichlet_E_nodes_kernel!(
        d_dst, d_src, d_ns, d_nbn, @Const(has_src::Bool),
        @Const(check_dom::Bool), @Const(do_full_body::Bool), @Const(do_cond_body::Bool), @Const(max_d::Int),
        @Const(dir_lo::NTuple{3, Bool}), @Const(dir_hi::NTuple{3, Bool}),
        @Const(dlo::NTuple{3, Int}), @Const(dhi::NTuple{3, Int}),
        @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    )
    lin = @index(Global, Linear)
    if lin <= mx * my * mz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        ed = @inbounds d_dst[fab_idx]
        if tx0 < Int(ed.valid_dims[1]) && ty0 < Int(ed.valid_dims[2]) && tz0 < Int(ed.valid_dims[3])
            i = Int(ed.valid_lo[1]) + tx0
            j = Int(ed.valid_lo[2]) + ty0
            k = Int(ed.valid_lo[3]) + tz0
            is_dir = false
            if check_dom
                ((dir_lo[1] && i == dlo[1]) || (dir_hi[1] && i == dhi[1])) && (is_dir = true)
                if !is_dir && max_d >= 2
                    ((dir_lo[2] && j == dlo[2]) || (dir_hi[2] && j == dhi[2])) && (is_dir = true)
                end
                if !is_dir && max_d >= 3
                    ((dir_lo[3] && k == dlo[3]) || (dir_hi[3] && k == dhi[3])) && (is_dir = true)
                end
            end
            st = @inbounds d_ns[fab_idx].arr[i, j, k, 1]
            if !is_dir && do_full_body
                Bit.is_body(st) && (is_dir = true)
            elseif !is_dir && do_cond_body && Bit.is_body(st)
                if Bit.is_body_interior(st)
                    is_dir = true
                else
                    d_arr = ed.arr
                    FT = eltype(d_arr)
                    z0 = zero(FT)
                    nbn = @inbounds d_nbn[fab_idx].arr
                    @inbounds begin
                        nx = nbn[i, j, k, 1]
                        ny = nbn[i, j, k, 2]
                        nz = nbn[i, j, k, 3]
                    end
                    if (nx * nx + ny * ny + nz * nz) > z0
                        @inbounds if has_src
                            s_arr = d_src[fab_idx].arr
                            dn = d_arr[i, j, k, 1] * nx + d_arr[i, j, k, 2] * ny + d_arr[i, j, k, 3] * nz
                            sx = s_arr[i, j, k, 1]; sy = s_arr[i, j, k, 2]; sz = s_arr[i, j, k, 3]
                            sn = sx * nx + sy * ny + sz * nz
                            d_arr[i, j, k, 1] = dn * nx + (sx - sn * nx)
                            d_arr[i, j, k, 2] = dn * ny + (sy - sn * ny)
                            d_arr[i, j, k, 3] = dn * nz + (sz - sn * nz)
                        else
                            en = d_arr[i, j, k, 1] * nx + d_arr[i, j, k, 2] * ny + d_arr[i, j, k, 3] * nz
                            d_arr[i, j, k, 1] = en * nx
                            d_arr[i, j, k, 2] = en * ny
                            d_arr[i, j, k, 3] = en * nz
                        end
                    else
                        is_dir = true
                    end
                end
            end
            if is_dir
                d_arr = ed.arr
                @inbounds if has_src
                    s_arr = d_src[fab_idx].arr
                    d_arr[i, j, k, 1] = s_arr[i, j, k, 1]
                    d_arr[i, j, k, 2] = s_arr[i, j, k, 2]
                    d_arr[i, j, k, 3] = s_arr[i, j, k, 3]
                else
                    z0 = zero(eltype(d_arr))
                    d_arr[i, j, k, 1] = z0
                    d_arr[i, j, k, 2] = z0
                    d_arr[i, j, k, 3] = z0
                end
            end
        end
    end
end

function _launch_dirichlet_E_nodes!(
        dst::AMReX.JlMultiFab, src, grid::LP.PICGrid, lev::Int, bc::LP.FieldBCConfig,
    )::Nothing
    max_d = grid.is_fake_2d ? 2 : 3
    bmode = bc.body_mode != LP.BODY_NONE ? bc.body_mode : grid.config.body_field_bc
    do_full_body = grid.config.use_body && (bmode == LP.BODY_IONOSPHERE || bmode == LP.BODY_LINETIED)
    do_cond_body = grid.config.use_body && bmode == LP.BODY_CONDUCTING && !isempty(grid.node_body_normal)
    check_dom = lev == 0 && !all(grid.config.is_periodic)
    (!check_dom && !do_full_body && !do_cond_body) && return nothing
    dir_lo = ntuple(d -> !grid.config.is_periodic[d] && LP._is_dirichlet_bc(bc.lo[d]), 3)
    dir_hi = ntuple(d -> !grid.config.is_periodic[d] && LP._is_dirichlet_bc(bc.hi[d]), 3)
    (!any(dir_lo) && !any(dir_hi) && !do_full_body && !do_cond_body) && return nothing
    rx_dom, ry_dom, rz_dom = grid.domain_bounds[1]
    dlo = (first(rx_dom), first(ry_dom), first(rz_dom))
    dhi = (last(rx_dom) + 1, last(ry_dom) + 1, last(rz_dom) + 1)
    has_src = src !== nothing
    _with_ext_stream(; sync_on_exit = true) do
        d_dst = _get_desc(dst)
        d_src = has_src ? _get_desc(src) : d_dst
        d_ns = _get_desc(grid.node_status[lev + 1])
        d_nbn = do_cond_body ? _get_desc(grid.node_body_normal[lev + 1]) : d_dst
        backend = KA.get_backend(d_dst.entries)
        mx = Int(d_dst.max_valid_dims[1]); my = Int(d_dst.max_valid_dims[2]); mz = Int(d_dst.max_valid_dims[3])
        _launch_3d!(
            _dirichlet_E_nodes_kernel!, backend, mx, my, mz, d_dst.n_fabs,
            d_dst, d_src, d_ns, d_nbn, has_src, check_dom, do_full_body, do_cond_body, max_d,
            dir_lo, dir_hi, dlo, dhi, mx, my, mz, d_dst.n_fabs,
        )
    end
    return nothing
end

function LP._gpu_zero_dirichlet_E_nodes!(
        mf::AMReX.JlMultiFab, grid::LP.PICGrid, lev::Int, bc::LP.FieldBCConfig,
    )::Nothing
    return _launch_dirichlet_E_nodes!(mf, nothing, grid, lev, bc)
end

function LP._gpu_copy_dirichlet_E_nodes!(
        dst::AMReX.JlMultiFab, src::AMReX.JlMultiFab, grid::LP.PICGrid, lev::Int, bc::LP.FieldBCConfig,
    )::Nothing
    return _launch_dirichlet_E_nodes!(dst, src, grid, lev, bc)
end

@kernel function _copy_conducting_wall_Et_kernel!(
        d_dst, d_src,
        @Const(cond_lo::NTuple{3, Bool}), @Const(cond_hi::NTuple{3, Bool}),
        @Const(dlo::NTuple{3, Int}), @Const(dhi::NTuple{3, Int}),
        @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    )
    lin = @index(Global, Linear)
    if lin <= mx * my * mz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        ed = @inbounds d_dst[fab_idx]
        if tx0 < Int(ed.valid_dims[1]) && ty0 < Int(ed.valid_dims[2]) && tz0 < Int(ed.valid_dims[3])
            i = Int(ed.valid_lo[1]) + tx0
            j = Int(ed.valid_lo[2]) + ty0
            k = Int(ed.valid_lo[3]) + tz0
            on_x = (cond_lo[1] && i == dlo[1]) || (cond_hi[1] && i == dhi[1])
            on_y = (cond_lo[2] && j == dlo[2]) || (cond_hi[2] && j == dhi[2])
            on_z = (cond_lo[3] && k == dlo[3]) || (cond_hi[3] && k == dhi[3])
            if on_x || on_y || on_z
                d_arr = ed.arr
                s_arr = @inbounds d_src[fab_idx].arr
                @inbounds begin
                    (on_y || on_z) && (d_arr[i, j, k, 1] = s_arr[i, j, k, 1])
                    (on_x || on_z) && (d_arr[i, j, k, 2] = s_arr[i, j, k, 2])
                    (on_x || on_y) && (d_arr[i, j, k, 3] = s_arr[i, j, k, 3])
                end
            end
        end
    end
end

function LP._gpu_copy_conducting_wall_Et!(
        dst::AMReX.JlMultiFab, src::AMReX.JlMultiFab, grid::LP.PICGrid, lev::Int, bc::LP.FieldBCConfig,
    )::Nothing
    lev == 0 || return nothing
    max_d = grid.is_fake_2d ? 2 : 3
    is_per = grid.config.is_periodic
    cond_lo = ntuple(d -> (d <= max_d) && !is_per[d] && bc.lo[d] == LP.BC_CONDUCTING, 3)
    cond_hi = ntuple(d -> (d <= max_d) && !is_per[d] && bc.hi[d] == LP.BC_CONDUCTING, 3)
    (!any(cond_lo) && !any(cond_hi)) && return nothing
    rx_dom, ry_dom, rz_dom = grid.domain_bounds[1]
    dlo = (first(rx_dom), first(ry_dom), first(rz_dom))
    dhi = (last(rx_dom) + 1, last(ry_dom) + 1, last(rz_dom) + 1)
    _with_ext_stream(; sync_on_exit = true) do
        d_dst = _get_desc(dst)
        d_src = _get_desc(src)
        backend = KA.get_backend(d_dst.entries)
        mx = Int(d_dst.max_valid_dims[1]); my = Int(d_dst.max_valid_dims[2]); mz = Int(d_dst.max_valid_dims[3])
        _launch_3d!(
            _copy_conducting_wall_Et_kernel!, backend, mx, my, mz, d_dst.n_fabs,
            d_dst, d_src, cond_lo, cond_hi, dlo, dhi, mx, my, mz, d_dst.n_fabs,
        )
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Mass Matrix Deposition (81 / 243 components) + J_hat
# ---------------------------------------------------------------------------

@inline function _atomic_add_mm_block!(
        m_arr::AMReX.OffsetDeviceArray4{FT},
        ig::Int, jg::Int, kg::Int, base_comp::Int, w_gh::FT,
        r1::FT, r2::FT, r3::FT,
        r4::FT, r5::FT, r6::FT,
        r7::FT, r8::FT, r9::FT,
    ) where {FT <: AbstractFloat}
    _atomic_add_od4!(m_arr, ig, jg, kg, base_comp + 1, w_gh * r1)
    _atomic_add_od4!(m_arr, ig, jg, kg, base_comp + 2, w_gh * r2)
    _atomic_add_od4!(m_arr, ig, jg, kg, base_comp + 3, w_gh * r3)
    _atomic_add_od4!(m_arr, ig, jg, kg, base_comp + 4, w_gh * r4)
    _atomic_add_od4!(m_arr, ig, jg, kg, base_comp + 5, w_gh * r5)
    _atomic_add_od4!(m_arr, ig, jg, kg, base_comp + 6, w_gh * r6)
    _atomic_add_od4!(m_arr, ig, jg, kg, base_comp + 7, w_gh * r7)
    _atomic_add_od4!(m_arr, ig, jg, kg, base_comp + 8, w_gh * r8)
    _atomic_add_od4!(m_arr, ig, jg, kg, base_comp + 9, w_gh * r9)
    return nothing
end

@kernel function _calc_mass_matrix_tile_kernel!(
        j_arr::AMReX.OffsetDeviceArray4{FT},
        B_arr::AMReX.OffsetDeviceArray4{FT},
        E_arr::AMReX.OffsetDeviceArray4{FT},
        m_arr::AMReX.OffsetDeviceArray4{FT},
        u_arr::AMReX.OffsetDeviceArray4{FT},
        @Const(soa), @Const(np::Int),
        @Const(plo::NTuple{3, FT}), @Const(inv_dx::NTuple{3, FT}), @Const(inv_vol::FT),
        @Const(qdto2mc::FT), @Const(q_factor::FT),
        @Const(is_fake_2d::Bool), @Const(relativistic::Bool), @Const(pusher::LP.PusherType),
        @Const(use_E_pred::Bool), @Const(use_comov::Bool),
    ) where {FT <: AbstractFloat}
    p = @index(Global, Linear)
    @inbounds if p <= np
        if AMReX.is_valid_idcpu(soa.idcpu[p])
            z0 = zero(FT)
            one_t = one(FT)
            two_t = FT(2.0)
            up = soa.real[2][p]
            vp = soa.real[3][p]
            wp = soa.real[4][p]
            x_bar = soa.px[p]
            y_bar = soa.py[p]
            z_bar = is_fake_2d ? z0 : soa.pz[p]

            (i0, j0, k0), _, weights = LP.find_node_interpolation_cic(
                x_bar, y_bar, z_bar, plo, inv_dx, is_fake_2d,
            )
            bx, by, bz = LP.interpolate_node_vector_cic(B_arr, i0, j0, k0, weights, is_fake_2d)
            if use_comov
                u0x, u0y, u0z = LP.interpolate_node_vector_cic(u_arr, i0, j0, k0, weights, is_fake_2d)
            else
                u0x = z0; u0y = z0; u0z = z0
            end

            if relativistic
                g0 = sqrt(one_t + up * up + vp * vp + wp * wp)
                if use_E_pred
                    ex_n, ey_n, ez_n = LP.interpolate_node_vector_cic(E_arr, i0, j0, k0, weights, is_fake_2d)
                    up_p, vp_p, wp_p = LP.push_velocity_4vel(
                        pusher, up, vp, wp, ex_n, ey_n, ez_n, bx, by, bz, qdto2mc,
                    )
                    g1 = sqrt(one_t + up_p * up_p + vp_p * vp_p + wp_p * wp_p)
                    inv_gbar = two_t / (g0 + g1)
                else
                    inv_gbar = one_t / g0
                end
                qdto2mc_eff = qdto2mc * inv_gbar
                vx = (up - u0x) * inv_gbar
                vy = (vp - u0y) * inv_gbar
                vz = (wp - u0z) * inv_gbar
            else
                qdto2mc_eff = qdto2mc
                vx = up - u0x
                vy = vp - u0y
                vz = wp - u0z
            end

            R = LP.rotation_tensor(qdto2mc_eff * bx, qdto2mc_eff * by, qdto2mc_eff * bz)
            r1 = R[1]; r2 = R[2]; r3 = R[3]
            r4 = R[4]; r5 = R[5]; r6 = R[6]
            r7 = R[7]; r8 = R[8]; r9 = R[9]
            u_rot_x = r1 * vx + r4 * vy + r7 * vz
            u_rot_y = r2 * vx + r5 * vy + r8 * vz
            u_rot_z = r3 * vx + r6 * vy + r9 * vz

            q_dens = q_factor * soa.real[1][p] * inv_vol
            mm_scale = q_dens * qdto2mc_eff
            w_lo, w_hi = weights

            if is_fake_2d
                w_tuple4 = w_lo
                for g in 1:4
                    wg = w_tuple4[g]
                    if wg != z0
                        agx = (g - 1) & 1
                        agy = ((g - 1) >> 1) & 1
                        ig = i0 + agx; jg = j0 + agy; kg = k0
                        jg_w = q_dens * wg
                        _atomic_add_od4!(j_arr, ig, jg, kg, 1, jg_w * u_rot_x)
                        _atomic_add_od4!(j_arr, ig, jg, kg, 2, jg_w * u_rot_y)
                        _atomic_add_od4!(j_arr, ig, jg, kg, 3, jg_w * u_rot_z)

                        mm_wg = mm_scale * wg
                        for h in 1:4
                            wh = w_tuple4[h]
                            if wh != z0
                                ahx = (h - 1) & 1
                                ahy = ((h - 1) >> 1) & 1
                                base_comp = ((ahy - agy + 1) * 3 + (ahx - agx + 1)) * 9
                                _atomic_add_mm_block!(
                                    m_arr, ig, jg, kg, base_comp, mm_wg * wh,
                                    r1, r2, r3, r4, r5, r6, r7, r8, r9,
                                )
                            end
                        end
                    end
                end
            else
                w_tuple = (
                    w_lo[1], w_lo[2], w_lo[3], w_lo[4],
                    w_hi[1], w_hi[2], w_hi[3], w_hi[4],
                )
                for g in 1:8
                    wg = w_tuple[g]
                    if wg != z0
                        agx = (g - 1) & 1
                        agy = ((g - 1) >> 1) & 1
                        agz = (g - 1) >> 2
                        ig = i0 + agx; jg = j0 + agy; kg = k0 + agz
                        jg_w = q_dens * wg
                        _atomic_add_od4!(j_arr, ig, jg, kg, 1, jg_w * u_rot_x)
                        _atomic_add_od4!(j_arr, ig, jg, kg, 2, jg_w * u_rot_y)
                        _atomic_add_od4!(j_arr, ig, jg, kg, 3, jg_w * u_rot_z)

                        mm_wg = mm_scale * wg
                        for h in 1:8
                            wh = w_tuple[h]
                            if wh != z0
                                ahx = (h - 1) & 1
                                ahy = ((h - 1) >> 1) & 1
                                ahz = (h - 1) >> 2
                                base_comp = ((ahz - agz + 1) * 9 + (ahy - agy + 1) * 3 + (ahx - agx + 1)) * 9
                                _atomic_add_mm_block!(
                                    m_arr, ig, jg, kg, base_comp, mm_wg * wh,
                                    r1, r2, r3, r4, r5, r6, r7, r8, r9,
                                )
                            end
                        end
                    end
                end
            end
        end
    end
end

@kernel function _add_body_collar_mm_kernel!(
        d_m, d_B, @Const(base0::Int),
        @Const(plo::NTuple{3, Float64}), @Const(dx::NTuple{3, Float64}), @Const(z_mid::Float64),
        @Const(bcenter::NTuple{3, Float64}), @Const(is_fake_2d::Bool),
        @Const(theta_base::Float64), @Const(dt::Float64), @Const(bc::LP.BodyCollarConfig),
        @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    )
    lin = @index(Global, Linear)
    if lin <= mx * my * mz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        em = @inbounds d_m[fab_idx]
        if tx0 < Int(em.valid_dims[1]) && ty0 < Int(em.valid_dims[2]) && tz0 < Int(em.valid_dims[3])
            i = Int(em.valid_lo[1]) + tx0
            j = Int(em.valid_lo[2]) + ty0
            k = Int(em.valid_lo[3]) + tz0
            x = plo[1] + i * dx[1]
            y = plo[2] + j * dx[2]
            z = is_fake_2d ? z_mid : (plo[3] + k * dx[3])
            B_arr = @inbounds d_B[fab_idx].arr
            w, _, s11, s21, s31, s12, s22, s32, s13, s23, s33 = @inbounds LP._collar_tensor_at(
                Float64(B_arr[i, j, k, 1]), Float64(B_arr[i, j, k, 2]), Float64(B_arr[i, j, k, 3]),
                x, y, z, bcenter, is_fake_2d, theta_base, dt, bc,
            )
            if w > 0.0
                m_arr = em.arr
                FT = eltype(m_arr)
                @inbounds begin
                    m_arr[i, j, k, base0 + 1] += FT(s11)
                    m_arr[i, j, k, base0 + 2] += FT(s21)
                    m_arr[i, j, k, base0 + 3] += FT(s31)
                    m_arr[i, j, k, base0 + 4] += FT(s12)
                    m_arr[i, j, k, base0 + 5] += FT(s22)
                    m_arr[i, j, k, base0 + 6] += FT(s32)
                    m_arr[i, j, k, base0 + 7] += FT(s13)
                    m_arr[i, j, k, base0 + 8] += FT(s23)
                    m_arr[i, j, k, base0 + 9] += FT(s33)
                end
            end
        end
    end
end

function LP._gpu_calc_mass_matrix!(sim::LP.ImplicitPICSimulation, dt::Float64, E_pred = nothing)::Nothing
    grid = sim.grid
    nlev = LP.n_levels(grid)
    is_fake_2d = grid.is_fake_2d
    relativistic = sim.solver_cfg.relativistic
    pusher = sim.solver_cfg.pusher
    use_E_pred = (E_pred !== nothing)

    _with_ext_stream(; sync_on_exit = true) do
        backend = _grid_backend(grid)
        for lev in 0:(nlev - 1)
            AMReX.set_val!(sim.node_J_hat[lev + 1], 0.0)
            AMReX.set_val!(sim.node_mm[lev + 1], 0.0)
            if relativistic && use_E_pred
                AMReX.fill_boundary!(E_pred[lev + 1], LP.geometry(grid, lev))
                LP.apply_fake2d_k_clamp!(E_pred[lev + 1], is_fake_2d)
            end
        end

        node_B_lorentz = LP.lorentz_node_B(sim)
        has_particles_lev = sim.has_particles_lev
        length(has_particles_lev) == nlev || resize!(has_particles_lev, nlev)
        fill!(has_particles_lev, false)

        for sp in sim.species
            sp.config.is_neutral && continue
            qdto2mc = sp.qom * 0.5 * dt
            # `qp` already stores signed `sp.charge * n * vol / npcel`.
            q_factor = 1.0

            for lev in 0:(nlev - 1)
                plo = LP.prob_lo(grid, lev)
                inv_dx = LP.inv_cell_size(grid, lev)
                inv_vol = LP.inv_cell_volume(grid, lev)
                B_mf = node_B_lorentz[lev + 1]
                E_mf = use_E_pred ? E_pred[lev + 1] : sim.node_E[lev + 1]
                J_mf = sim.node_J_hat[lev + 1]
                M_mf = sim.node_mm[lev + 1]
                use_comov = sim.solver_cfg.solve_in_comoving && sim.u_bg !== nothing && lev < length(sim.u_bg)
                u_bg_mf = use_comov ? sim.u_bg[lev + 1] : B_mf

                AMReX.each_fab(J_mf; tiling = false) do mfi, _, _
                    gidx = Int(AMReX.grid_index(mfi))
                    tidx = Int(AMReX.local_tile_index(mfi))
                    np = Int(AMReX.tile_num_particles(sp.pc, Int32(lev), Int32(gidx), Int32(tidx)))
                    np == 0 && return nothing
                    has_particles_lev[lev + 1] = true
                    j_arr = AMReX.device_array4(J_mf, mfi)
                    B_arr = AMReX.device_array4(B_mf, mfi)
                    E_arr = AMReX.device_array4(E_mf, mfi)
                    m_arr = AMReX.device_array4(M_mf, mfi)
                    u_arr = AMReX.device_array4(u_bg_mf, mfi)
                    soa = AMReX.device_soa_views(sp.pc, lev, gidx, tidx, Val(4), Val(0))
                    _calc_mass_matrix_tile_kernel!(backend, 256)(
                        j_arr, B_arr, E_arr, m_arr, u_arr, soa, np,
                        _FT.(plo), _FT.(inv_dx), _FT(inv_vol), _FT(qdto2mc), _FT(q_factor),
                        is_fake_2d, relativistic, pusher, use_E_pred, use_comov; ndrange = np,
                    )
                end
            end
        end

        for lev in 0:(nlev - 1)
            has_global_p = AMReX.parallel_nprocs() > 1 ?
                (AMReX.parallel_reduce_sum_long(Int64(has_particles_lev[lev + 1])) > 0) :
                has_particles_lev[lev + 1]
            has_global_p || continue
            geom = LP.geometry(grid, lev)
            LP.fold_wall_ghost_nodes!(grid, lev, sim.node_J_hat[lev + 1], sim.part_bc; is_vector = true, zero_normal = false)
            AMReX.sum_boundary!(sim.node_J_hat[lev + 1], geom)
            AMReX.fill_boundary!(sim.node_J_hat[lev + 1], geom)
            LP.apply_fake2d_k_clamp!(sim.node_J_hat[lev + 1], is_fake_2d)

            if sim.solver_cfg.smooth_E && sim.solver_cfg.n_smooth_E > 0
                LP.apply_ec_smooth!(
                    sim.node_J_hat[lev + 1], sim.smooth_scratch3[lev + 1],
                    grid, lev, sim.solver_cfg.n_smooth_E, sim.solver_cfg.coef_smooth_E,
                )
            end

            LP.apply_mass_matrix_mirror!(grid, lev, sim.node_mm[lev + 1], sim.part_bc; zero_normal = false)
            AMReX.sum_boundary!(sim.node_mm[lev + 1], geom)
            LP.apply_fake2d_k_clamp!(sim.node_mm[lev + 1], is_fake_2d)
        end

        bc = sim.body_collar
        if LP._has_collar_sigma(bc)
            base0 = LP.stencil_offset_to_idx(0, 0, 0, is_fake_2d) * 9
            bcenter = grid.config.body_center
            theta_base = sim.solver_cfg.theta
            for lev in 0:(nlev - 1)
                plo = LP.prob_lo(grid, lev)
                dx = LP.cell_size(grid, lev)
                z_mid = plo[3] + 0.5 * dx[3]
                d_m = _get_desc(sim.node_mm[lev + 1])
                d_B = _get_desc(node_B_lorentz[lev + 1])
                mx = Int(d_m.max_valid_dims[1]); my = Int(d_m.max_valid_dims[2]); mz = Int(d_m.max_valid_dims[3])
                _launch_3d!(
                    _add_body_collar_mm_kernel!, backend, mx, my, mz, d_m.n_fabs,
                    d_m, d_B, base0, plo, dx, z_mid, bcenter, is_fake_2d,
                    theta_base, dt, bc, mx, my, mz, d_m.n_fabs,
                )
            end
        end
    end
    return nothing
end

# ---------------------------------------------------------------------------
# RHS Assembly & Matrix-Free Maxwell Operator
# ---------------------------------------------------------------------------

@kernel function _assemble_implicit_rhs_kernel!(
        d_rhs, d_E, d_curlB, d_J, @Const(th_dt::FT),
        @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    ) where {FT <: AbstractFloat}
    lin = @index(Global, Linear)
    if lin <= mx * my * mz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        er = @inbounds d_rhs[fab_idx]
        if tx0 < Int(er.valid_dims[1]) && ty0 < Int(er.valid_dims[2]) && tz0 < Int(er.valid_dims[3])
            i = Int(er.valid_lo[1]) + tx0
            j = Int(er.valid_lo[2]) + ty0
            k = Int(er.valid_lo[3]) + tz0
            r_arr = er.arr
            e_arr = @inbounds d_E[fab_idx].arr
            cb_arr = @inbounds d_curlB[fab_idx].arr
            j_arr = @inbounds d_J[fab_idx].arr
            fpi = FT(LP.fourPI)
            @inbounds for c in 1:3
                r_arr[i, j, k, c] = e_arr[i, j, k, c] + th_dt * (cb_arr[i, j, k, c] - fpi * j_arr[i, j, k, c])
            end
        end
    end
end

@kernel function _assemble_implicit_rhs_tapered_kernel!(
        d_rhs, d_E, d_curlB, d_J,
        @Const(plo::NTuple{3, Float64}), @Const(dx::NTuple{3, Float64}), @Const(z_mid::Float64),
        @Const(bcenter::NTuple{3, Float64}), @Const(is_fake_2d::Bool),
        @Const(theta::Float64), @Const(dt::Float64), @Const(bc::LP.BodyCollarConfig),
        @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    )
    lin = @index(Global, Linear)
    if lin <= mx * my * mz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        er = @inbounds d_rhs[fab_idx]
        if tx0 < Int(er.valid_dims[1]) && ty0 < Int(er.valid_dims[2]) && tz0 < Int(er.valid_dims[3])
            i = Int(er.valid_lo[1]) + tx0
            j = Int(er.valid_lo[2]) + ty0
            k = Int(er.valid_lo[3]) + tz0
            r_arr = er.arr
            FT = eltype(r_arr)
            e_arr = @inbounds d_E[fab_idx].arr
            cb_arr = @inbounds d_curlB[fab_idx].arr
            j_arr = @inbounds d_J[fab_idx].arr
            x = plo[1] + i * dx[1]
            y = plo[2] + j * dx[2]
            z = is_fake_2d ? z_mid : (plo[3] + k * dx[3])
            w = LP._collar_weight_at(x, y, z, bcenter, is_fake_2d, bc)
            th_dt_loc = FT(LP._collar_theta(w, theta, bc) * dt)
            fpi = FT(LP.fourPI)
            @inbounds for c in 1:3
                r_arr[i, j, k, c] = e_arr[i, j, k, c] + th_dt_loc * (cb_arr[i, j, k, c] - fpi * j_arr[i, j, k, c])
            end
        end
    end
end

function LP._gpu_assemble_implicit_rhs!(sim::LP.ImplicitPICSimulation, dt::Float64)::Nothing
    grid = sim.grid
    nlev = LP.n_levels(grid)
    theta = sim.solver_cfg.theta
    th_dt = theta * dt
    t_theta = sim.time + th_dt
    bc = sim.body_collar
    has_taper_th = LP._has_tapered_theta(bc)
    is_fake_2d = grid.is_fake_2d
    bcenter = grid.config.body_center

    _with_ext_stream(; sync_on_exit = true) do
        backend = _grid_backend(grid)
        for lev in 0:(nlev - 1)
            inv_dx = LP.inv_cell_size(grid, lev)
            cB = sim.center_B[lev + 1]
            nCurlB = sim.node_curl_B[lev + 1]
            nE = sim.node_E[lev + 1]
            nJ = sim.node_J_hat[lev + 1]
            rhs = sim.node_rhs[lev + 1]

            LP._apply_sim_center_B_bc!(sim, lev, cB; time = sim.time, clamp_lev_boundary = (lev == 0))
            LP.curl_center_to_node!(cB, nCurlB, inv_dx; is_fake_2d = is_fake_2d)

            d_rhs = _get_desc(rhs)
            d_E = _get_desc(nE)
            d_cb = _get_desc(nCurlB)
            d_J = _get_desc(nJ)
            mx = Int(d_rhs.max_valid_dims[1]); my = Int(d_rhs.max_valid_dims[2]); mz = Int(d_rhs.max_valid_dims[3])
            if has_taper_th
                plo = LP.prob_lo(grid, lev)
                dx = LP.cell_size(grid, lev)
                z_mid = plo[3] + 0.5 * dx[3]
                _launch_3d!(
                    _assemble_implicit_rhs_tapered_kernel!, backend, mx, my, mz, d_rhs.n_fabs,
                    d_rhs, d_E, d_cb, d_J, plo, dx, z_mid, bcenter, is_fake_2d,
                    theta, dt, bc, mx, my, mz, d_rhs.n_fabs,
                )
            else
                _launch_3d!(
                    _assemble_implicit_rhs_kernel!, backend, mx, my, mz, d_rhs.n_fabs,
                    d_rhs, d_E, d_cb, d_J, _FT(th_dt), mx, my, mz, d_rhs.n_fabs,
                )
            end

            if sim.solver_cfg.solve_in_comoving && sim.e_bg !== nothing && lev < length(sim.e_bg)
                d_ebg = _get_desc(sim.e_bg[lev + 1])
                d_m = _get_desc(sim.node_mm[lev + 1])
                _launch_3d!(
                    _add_comoving_mm_ebg_kernel!, backend, mx, my, mz, d_rhs.n_fabs,
                    d_rhs, d_ebg, d_m, _FT(LP.fourPI * th_dt), is_fake_2d, mx, my, mz, d_rhs.n_fabs,
                )
            end

            LP._apply_sim_node_E_bc!(
                sim, lev, rhs;
                time = t_theta, clamp_lev_boundary = (lev == 0), homogeneous = sim.has_dirichlet_E_bc,
            )
        end
    end
    return nothing
end

@inline function _mm_node_mul_dev(
        m_arr::AMReX.OffsetDeviceArray4{FT},
        e_arr::AMReX.OffsetDeviceArray4{FT},
        i::Int, j::Int, k::Int, is_fake_2d::Bool,
    )::NTuple{3, FT} where {FT <: AbstractFloat}
    z0 = zero(FT)
    mx = z0; my = z0; mz = z0
    base = 0
    if is_fake_2d
        @inbounds for dj in -1:1, di in -1:1
            ex_n = e_arr[i + di, j + dj, k, 1]
            ey_n = e_arr[i + di, j + dj, k, 2]
            ez_n = e_arr[i + di, j + dj, k, 3]
            m11 = m_arr[i, j, k, base + 1]; m21 = m_arr[i, j, k, base + 2]; m31 = m_arr[i, j, k, base + 3]
            m12 = m_arr[i, j, k, base + 4]; m22 = m_arr[i, j, k, base + 5]; m32 = m_arr[i, j, k, base + 6]
            m13 = m_arr[i, j, k, base + 7]; m23 = m_arr[i, j, k, base + 8]; m33 = m_arr[i, j, k, base + 9]
            mx += m11 * ex_n + m12 * ey_n + m13 * ez_n
            my += m21 * ex_n + m22 * ey_n + m23 * ez_n
            mz += m31 * ex_n + m32 * ey_n + m33 * ez_n
            base += 9
        end
    else
        @inbounds for dk in -1:1, dj in -1:1, di in -1:1
            ex_n = e_arr[i + di, j + dj, k + dk, 1]
            ey_n = e_arr[i + di, j + dj, k + dk, 2]
            ez_n = e_arr[i + di, j + dj, k + dk, 3]
            m11 = m_arr[i, j, k, base + 1]; m21 = m_arr[i, j, k, base + 2]; m31 = m_arr[i, j, k, base + 3]
            m12 = m_arr[i, j, k, base + 4]; m22 = m_arr[i, j, k, base + 5]; m32 = m_arr[i, j, k, base + 6]
            m13 = m_arr[i, j, k, base + 7]; m23 = m_arr[i, j, k, base + 8]; m33 = m_arr[i, j, k, base + 9]
            mx += m11 * ex_n + m12 * ey_n + m13 * ez_n
            my += m21 * ex_n + m22 * ey_n + m23 * ez_n
            mz += m31 * ex_n + m32 * ey_n + m33 * ez_n
            base += 9
        end
    end
    return (mx, my, mz)
end

@kernel function _mm_apply_only_kernel!(
        d_out, d_sm, d_m, @Const(is_fake_2d::Bool),
        @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    )
    lin = @index(Global, Linear)
    if lin <= mx * my * mz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        eo = @inbounds d_out[fab_idx]
        if tx0 < Int(eo.valid_dims[1]) && ty0 < Int(eo.valid_dims[2]) && tz0 < Int(eo.valid_dims[3])
            i = Int(eo.valid_lo[1]) + tx0
            j = Int(eo.valid_lo[2]) + ty0
            k = Int(eo.valid_lo[3]) + tz0
            out_arr = eo.arr
            sm_arr = @inbounds d_sm[fab_idx].arr
            m_arr = @inbounds d_m[fab_idx].arr
            vmx, vmy, vmz = _mm_node_mul_dev(m_arr, sm_arr, i, j, k, is_fake_2d)
            @inbounds begin
                out_arr[i, j, k, 1] = vmx
                out_arr[i, j, k, 2] = vmy
                out_arr[i, j, k, 3] = vmz
            end
        end
    end
end

@kernel function _mm_combine_smooth_kernel!(
        d_out, d_in, d_cc, @Const(c_curl2::FT), @Const(c_mm::FT),
        @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    ) where {FT <: AbstractFloat}
    lin = @index(Global, Linear)
    if lin <= mx * my * mz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        eo = @inbounds d_out[fab_idx]
        if tx0 < Int(eo.valid_dims[1]) && ty0 < Int(eo.valid_dims[2]) && tz0 < Int(eo.valid_dims[3])
            i = Int(eo.valid_lo[1]) + tx0
            j = Int(eo.valid_lo[2]) + ty0
            k = Int(eo.valid_lo[3]) + tz0
            out_arr = eo.arr
            in_arr = @inbounds d_in[fab_idx].arr
            cc_arr = @inbounds d_cc[fab_idx].arr
            @inbounds for c in 1:3
                out_arr[i, j, k, c] = in_arr[i, j, k, c] + c_curl2 * cc_arr[i, j, k, c] + c_mm * out_arr[i, j, k, c]
            end
        end
    end
end

@kernel function _mm_apply_fused_kernel!(
        d_out, d_in, d_cc, d_m,
        @Const(c_curl2::FT), @Const(c_mm::FT), @Const(is_fake_2d::Bool),
        @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    ) where {FT <: AbstractFloat}
    lin = @index(Global, Linear)
    if lin <= mx * my * mz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        eo = @inbounds d_out[fab_idx]
        if tx0 < Int(eo.valid_dims[1]) && ty0 < Int(eo.valid_dims[2]) && tz0 < Int(eo.valid_dims[3])
            i = Int(eo.valid_lo[1]) + tx0
            j = Int(eo.valid_lo[2]) + ty0
            k = Int(eo.valid_lo[3]) + tz0
            out_arr = eo.arr
            in_arr = @inbounds d_in[fab_idx].arr
            cc_arr = @inbounds d_cc[fab_idx].arr
            m_arr = @inbounds d_m[fab_idx].arr
            vmx, vmy, vmz = _mm_node_mul_dev(m_arr, in_arr, i, j, k, is_fake_2d)
            @inbounds begin
                out_arr[i, j, k, 1] = in_arr[i, j, k, 1] + c_curl2 * cc_arr[i, j, k, 1] + c_mm * vmx
                out_arr[i, j, k, 2] = in_arr[i, j, k, 2] + c_curl2 * cc_arr[i, j, k, 2] + c_mm * vmy
                out_arr[i, j, k, 3] = in_arr[i, j, k, 3] + c_curl2 * cc_arr[i, j, k, 3] + c_mm * vmz
            end
        end
    end
end

@kernel function _add_checkerboard_stab_kernel!(
        d_cc, d_in,
        @Const(ratio::FT), @Const(idx2::FT), @Const(idy2::FT), @Const(idz2::FT),
        @Const(is_fake_2d::Bool),
        @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    ) where {FT <: AbstractFloat}
    lin = @index(Global, Linear)
    if lin <= mx * my * mz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        ec = @inbounds d_cc[fab_idx]
        if tx0 < Int(ec.valid_dims[1]) && ty0 < Int(ec.valid_dims[2]) && tz0 < Int(ec.valid_dims[3])
            i = Int(ec.valid_lo[1]) + tx0
            j = Int(ec.valid_lo[2]) + ty0
            k = Int(ec.valid_lo[3]) + tz0
            cc_arr = ec.arr
            in_arr = @inbounds d_in[fab_idx].arr
            two = FT(2.0)
            half = FT(0.5)
            qtr = FT(0.25)
            if is_fake_2d
                @inbounds for c in 1:3
                    l1x_0 = in_arr[i + 1, j, 0, c] - two * in_arr[i, j, 0, c] + in_arr[i - 1, j, 0, c]
                    l1x_m = in_arr[i + 1, j - 1, 0, c] - two * in_arr[i, j - 1, 0, c] + in_arr[i - 1, j - 1, 0, c]
                    l1x_p = in_arr[i + 1, j + 1, 0, c] - two * in_arr[i, j + 1, 0, c] + in_arr[i - 1, j + 1, 0, c]
                    l1y_0 = in_arr[i, j + 1, 0, c] - two * in_arr[i, j, 0, c] + in_arr[i, j - 1, 0, c]
                    l1y_m = in_arr[i - 1, j + 1, 0, c] - two * in_arr[i - 1, j, 0, c] + in_arr[i - 1, j - 1, 0, c]
                    l1y_p = in_arr[i + 1, j + 1, 0, c] - two * in_arr[i + 1, j, 0, c] + in_arr[i + 1, j - 1, 0, c]
                    dcb_x = idx2 * (-half * l1x_0 + qtr * (l1x_m + l1x_p))
                    dcb_y = idy2 * (-half * l1y_0 + qtr * (l1y_m + l1y_p))
                    cc_arr[i, j, k, c] += ratio * (dcb_x + dcb_y)
                end
            else
                @inbounds for c in 1:3
                    l1x_0 = in_arr[i + 1, j, k, c] - two * in_arr[i, j, k, c] + in_arr[i - 1, j, k, c]
                    l1y_0 = in_arr[i, j + 1, k, c] - two * in_arr[i, j, k, c] + in_arr[i, j - 1, k, c]
                    l1z_0 = in_arr[i, j, k + 1, c] - two * in_arr[i, j, k, c] + in_arr[i, j, k - 1, c]
                    stag_x = zero(FT)
                    stag_y = zero(FT)
                    stag_z = zero(FT)
                    for b in -1:1, a in -1:1
                        wt = (a == 0 ? half : qtr) * (b == 0 ? half : qtr)
                        stag_x += wt * (in_arr[i + 1, j + a, k + b, c] - two * in_arr[i, j + a, k + b, c] + in_arr[i - 1, j + a, k + b, c])
                        stag_y += wt * (in_arr[i + a, j + 1, k + b, c] - two * in_arr[i + a, j, k + b, c] + in_arr[i + a, j - 1, k + b, c])
                        stag_z += wt * (in_arr[i + a, j + b, k + 1, c] - two * in_arr[i + a, j + b, k, c] + in_arr[i + a, j + b, k - 1, c])
                    end
                    cc_arr[i, j, k, c] += ratio * (idx2 * (stag_x - l1x_0) + idy2 * (stag_y - l1y_0) + idz2 * (stag_z - l1z_0))
                end
            end
        end
    end
end

@kernel function _mm_combine_smooth_tapered_kernel!(
        d_out, d_in, d_cc,
        @Const(plo::NTuple{3, Float64}), @Const(dx::NTuple{3, Float64}), @Const(z_mid::Float64),
        @Const(bcenter::NTuple{3, Float64}), @Const(is_fake_2d::Bool),
        @Const(theta::Float64), @Const(dt::Float64), @Const(bc::LP.BodyCollarConfig),
        @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    )
    lin = @index(Global, Linear)
    if lin <= mx * my * mz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        eo = @inbounds d_out[fab_idx]
        if tx0 < Int(eo.valid_dims[1]) && ty0 < Int(eo.valid_dims[2]) && tz0 < Int(eo.valid_dims[3])
            i = Int(eo.valid_lo[1]) + tx0
            j = Int(eo.valid_lo[2]) + ty0
            k = Int(eo.valid_lo[3]) + tz0
            out_arr = eo.arr
            FT = eltype(out_arr)
            in_arr = @inbounds d_in[fab_idx].arr
            cc_arr = @inbounds d_cc[fab_idx].arr
            x = plo[1] + i * dx[1]
            y = plo[2] + j * dx[2]
            z = is_fake_2d ? z_mid : (plo[3] + k * dx[3])
            th_dt_loc = LP._collar_theta(LP._collar_weight_at(x, y, z, bcenter, is_fake_2d, bc), theta, bc) * dt
            c_curl2_loc = FT(th_dt_loc * th_dt_loc)
            c_mm_loc = FT(LP.fourPI * th_dt_loc)
            @inbounds for c in 1:3
                out_arr[i, j, k, c] = in_arr[i, j, k, c] + c_curl2_loc * cc_arr[i, j, k, c] + c_mm_loc * out_arr[i, j, k, c]
            end
        end
    end
end

@kernel function _mm_apply_fused_tapered_kernel!(
        d_out, d_in, d_cc, d_m,
        @Const(plo::NTuple{3, Float64}), @Const(dx::NTuple{3, Float64}), @Const(z_mid::Float64),
        @Const(bcenter::NTuple{3, Float64}), @Const(is_fake_2d::Bool),
        @Const(theta::Float64), @Const(dt::Float64), @Const(bc::LP.BodyCollarConfig),
        @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    )
    lin = @index(Global, Linear)
    if lin <= mx * my * mz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        eo = @inbounds d_out[fab_idx]
        if tx0 < Int(eo.valid_dims[1]) && ty0 < Int(eo.valid_dims[2]) && tz0 < Int(eo.valid_dims[3])
            i = Int(eo.valid_lo[1]) + tx0
            j = Int(eo.valid_lo[2]) + ty0
            k = Int(eo.valid_lo[3]) + tz0
            out_arr = eo.arr
            FT = eltype(out_arr)
            in_arr = @inbounds d_in[fab_idx].arr
            cc_arr = @inbounds d_cc[fab_idx].arr
            m_arr = @inbounds d_m[fab_idx].arr
            vmx, vmy, vmz = _mm_node_mul_dev(m_arr, in_arr, i, j, k, is_fake_2d)
            x = plo[1] + i * dx[1]
            y = plo[2] + j * dx[2]
            z = is_fake_2d ? z_mid : (plo[3] + k * dx[3])
            th_dt_loc = LP._collar_theta(LP._collar_weight_at(x, y, z, bcenter, is_fake_2d, bc), theta, bc) * dt
            c_curl2_loc = FT(th_dt_loc * th_dt_loc)
            c_mm_loc = FT(LP.fourPI * th_dt_loc)
            @inbounds begin
                out_arr[i, j, k, 1] = in_arr[i, j, k, 1] + c_curl2_loc * cc_arr[i, j, k, 1] + c_mm_loc * vmx
                out_arr[i, j, k, 2] = in_arr[i, j, k, 2] + c_curl2_loc * cc_arr[i, j, k, 2] + c_mm_loc * vmy
                out_arr[i, j, k, 3] = in_arr[i, j, k, 3] + c_curl2_loc * cc_arr[i, j, k, 3] + c_mm_loc * vmz
            end
        end
    end
end

function LP._gpu_apply_maxwell_matvec!(
        sim::LP.ImplicitPICSimulation, dt::Float64,
        raw_input::Bool = false,
        t_eval::Float64 = sim.time + sim.solver_cfg.theta * dt,
    )::Nothing
    grid = sim.grid
    cfg = sim.solver_cfg
    nlev = LP.n_levels(grid)
    is_fake_2d = grid.is_fake_2d
    theta = cfg.theta
    th_dt = theta * dt
    c_curl2 = th_dt * th_dt
    c_mm = LP.fourPI * th_dt
    do_smooth = cfg.smooth_E && cfg.n_smooth_E > 0
    has_dir = sim.has_dirichlet_E_bc
    has_cond = LP._has_conducting_wall_bc(grid, sim.field_bc)
    ratio_cb = cfg.ratio_div_c2c
    bc = sim.body_collar
    has_taper_th = LP._has_tapered_theta(bc)
    bcenter = grid.config.body_center

    _with_ext_stream(; sync_on_exit = true) do
        backend = _grid_backend(grid)
        for lev in 0:(nlev - 1)
            geom = LP.geometry(grid, lev)
            inv_dx = LP.inv_cell_size(grid, lev)
            E_in = sim.node_matvec_in[lev + 1]
            E_out = sim.node_matvec_out[lev + 1]
            cCurlE = sim.center_curl_E[lev + 1]
            nCC_E = sim.node_curl_curl_E[lev + 1]
            M_mf = sim.node_mm[lev + 1]

            if !raw_input
                if cfg.use_upwind_E
                    LP._gpu_add_upwind_E_matvec!(sim, E_in, E_out, lev, dt)
                end

                if has_dir || has_cond
                    AMReX.copy!(sim.node_B_half[lev + 1], E_in, 0, 0, 3, 0)
                end
                if cfg.use_upwind_E
                    LP._gpu_add_upwind_E_matvec!(sim, E_in, E_out, lev, dt)
                end

                if has_dir
                    LP._apply_sim_node_E_bc!(
                        sim, lev, E_in;
                        time = t_eval, clamp_lev_boundary = (lev == 0), homogeneous = true,
                    )
                else
                    LP.apply_node_E_bc!(grid, lev, E_in, sim.field_bc; clamp_lev_boundary = (lev == 0))
                end
            end

            LP.curl_node_to_center!(E_in, cCurlE, inv_dx; is_fake_2d = is_fake_2d)
            AMReX.fill_boundary!(cCurlE, geom)
            LP.apply_fake2d_k_clamp!(cCurlE, is_fake_2d)
            LP.curl_center_to_node!(cCurlE, nCC_E, inv_dx; is_fake_2d = is_fake_2d)

            d_out = _get_desc(E_out)
            d_in = _get_desc(E_in)
            d_cc = _get_desc(nCC_E)
            d_m = _get_desc(M_mf)
            mx = Int(d_out.max_valid_dims[1]); my = Int(d_out.max_valid_dims[2]); mz = Int(d_out.max_valid_dims[3])

            if ratio_cb > 0.0
                AMReX.fill_boundary!(E_in, geom)
                LP.apply_fake2d_k_clamp!(E_in, is_fake_2d)
                idx2 = _FT(inv_dx[1]^2)
                idy2 = _FT(inv_dx[2]^2)
                idz2 = is_fake_2d ? zero(_FT) : _FT(inv_dx[3]^2)
                _launch_3d!(
                    _add_checkerboard_stab_kernel!, backend, mx, my, mz, d_cc.n_fabs,
                    d_cc, d_in, _FT(ratio_cb), idx2, idy2, idz2, is_fake_2d, mx, my, mz, d_cc.n_fabs,
                )
            end

            if do_smooth
                E_sm = sim.node_smooth_E[lev + 1]
                AMReX.copy!(E_sm, E_in, 0, 0, 3, Int(AMReX.n_grow(E_in)))
                LP.apply_ec_smooth!(E_sm, sim.smooth_scratch3[lev + 1], grid, lev, cfg.n_smooth_E, cfg.coef_smooth_E)
                if cfg.use_upwind_E
                    LP._gpu_add_upwind_E_matvec!(sim, E_in, E_out, lev, dt)
                end

                if has_dir
                    LP._apply_sim_node_E_bc!(
                        sim, lev, E_sm;
                        time = t_eval, clamp_lev_boundary = (lev == 0), homogeneous = !raw_input,
                    )
                else
                    LP.apply_node_E_bc!(grid, lev, E_sm, sim.field_bc; clamp_lev_boundary = (lev == 0))
                end
                d_sm = _get_desc(E_sm)
                _launch_3d!(
                    _mm_apply_only_kernel!, backend, mx, my, mz, d_out.n_fabs,
                    d_out, d_sm, d_m, is_fake_2d, mx, my, mz, d_out.n_fabs,
                )
                LP.apply_ec_smooth!(E_out, sim.smooth_scratch3[lev + 1], grid, lev, cfg.n_smooth_E, cfg.coef_smooth_E)
                if has_taper_th
                    plo = LP.prob_lo(grid, lev)
                    dx = LP.cell_size(grid, lev)
                    z_mid = plo[3] + 0.5 * dx[3]
                    _launch_3d!(
                        _mm_combine_smooth_tapered_kernel!, backend, mx, my, mz, d_out.n_fabs,
                        d_out, d_in, d_cc, plo, dx, z_mid, bcenter, is_fake_2d,
                        theta, dt, bc, mx, my, mz, d_out.n_fabs,
                    )
                else
                    _launch_3d!(
                        _mm_combine_smooth_kernel!, backend, mx, my, mz, d_out.n_fabs,
                        d_out, d_in, d_cc, _FT(c_curl2), _FT(c_mm), mx, my, mz, d_out.n_fabs,
                    )
                end
            else
                if has_taper_th
                    plo = LP.prob_lo(grid, lev)
                    dx = LP.cell_size(grid, lev)
                    z_mid = plo[3] + 0.5 * dx[3]
                    _launch_3d!(
                        _mm_apply_fused_tapered_kernel!, backend, mx, my, mz, d_out.n_fabs,
                        d_out, d_in, d_cc, d_m, plo, dx, z_mid, bcenter, is_fake_2d,
                        theta, dt, bc, mx, my, mz, d_out.n_fabs,
                    )
                else
                    _launch_3d!(
                        _mm_apply_fused_kernel!, backend, mx, my, mz, d_out.n_fabs,
                        d_out, d_in, d_cc, d_m, _FT(c_curl2), _FT(c_mm), is_fake_2d, mx, my, mz, d_out.n_fabs,
                    )
                end
            end

            if cfg.use_upwind_E
                LP._gpu_add_upwind_E_matvec!(sim, E_in, E_out, lev, dt)
            end

            if has_dir
                LP._apply_sim_node_E_bc!(
                    sim, lev, E_out;
                    time = t_eval, clamp_lev_boundary = (lev == 0), homogeneous = true,
                )
                if !raw_input
                    LP._gpu_copy_dirichlet_E_nodes!(E_out, sim.node_B_half[lev + 1], grid, lev, sim.field_bc)
                    if has_cond
                        LP._gpu_copy_conducting_wall_Et!(E_out, sim.node_B_half[lev + 1], grid, lev, sim.field_bc)
                    end
                end
            else
                LP.apply_node_E_bc!(grid, lev, E_out, sim.field_bc; clamp_lev_boundary = (lev == 0))
                if !raw_input && has_cond
                    LP._gpu_copy_conducting_wall_Et!(E_out, sim.node_B_half[lev + 1], grid, lev, sim.field_bc)
                end
            end
        end
    end
    return nothing
end

# ---------------------------------------------------------------------------
# GPU Preconditioners (Diag, Block-Jacobi, Wavefront DILU/MBILU/BILU) & Solve
# ---------------------------------------------------------------------------

@kernel function _build_diag_invB_kernel!(
        invB, d_m, d_ns,
        @Const(d_fab), @Const(d_i), @Const(d_j), @Const(d_k),
        @Const(offset::Int), @Const(cnt::Int),
        @Const(base0::Int), @Const(c_curl2::Float64), @Const(c_mm::Float64),
        @Const(d_cc_x::Float64), @Const(d_cc_y::Float64), @Const(d_cc_z::Float64),
        @Const(is_diag::Bool), @Const(use_body::Bool), @Const(bmode::LP.BodyFieldBCType),
        @Const(has_taper_th::Bool), @Const(plo::NTuple{3, Float64}), @Const(dx::NTuple{3, Float64}),
        @Const(z_mid::Float64), @Const(bcenter::NTuple{3, Float64}), @Const(is_fake_2d::Bool),
        @Const(theta::Float64), @Const(dt::Float64), @Const(bc::LP.BodyCollarConfig),
        @Const(has_cond_lev::Bool), @Const(cond_lo::NTuple{3, Bool}), @Const(cond_hi::NTuple{3, Bool}),
        @Const(dlo_w::NTuple{3, Int}), @Const(dhi_w::NTuple{3, Int}),
        @Const(use_upw_E::Bool), @Const(has_cs::Bool), d_cs, @Const(has_ub::Bool), d_ub,
        @Const(has_le::Bool), d_le, @Const(upw_coe::Float64), @Const(upw_cmax::Float64),
        @Const(upw_floor::Float64), @Const(upw_lim_th::Float64),
    )
    m = @index(Global, Linear)
    @inbounds if m <= cnt
        fab = Int(d_fab[m])
        m_arr = d_m[fab].arr
        i = Int(d_i[m]); j = Int(d_j[m]); k = Int(d_k[m])
        st = d_ns[fab].arr[i, j, k, 1]
        if has_taper_th
            x = plo[1] + i * dx[1]
            y = plo[2] + j * dx[2]
            z = is_fake_2d ? z_mid : (plo[3] + k * dx[3])
            th_dt_loc = LP._collar_theta(LP._collar_weight_at(x, y, z, bcenter, is_fake_2d, bc), theta, bc) * dt
            c_curl2_loc = th_dt_loc * th_dt_loc
            c_mm_loc = LP.fourPI * th_dt_loc
        else
            c_curl2_loc = c_curl2
            c_mm_loc = c_mm
        end
        if LP._is_full_dirichlet_body(st, use_body, bmode)
            invB[offset + m] = SMatrix{3, 3, Float64, 9}(
                1.0, 0.0, 0.0,
                0.0, 1.0, 0.0,
                0.0, 0.0, 1.0,
            )
        elseif is_diag
            u1 = 0.0; u2 = 0.0; u3 = 0.0
            if use_upw_E
                u1, u2, u3 = _gpu_upwind_E_diag_at(
                    i, j, k, has_cs, d_cs[fab].arr, has_ub, d_ub[fab].arr, has_le, d_le[fab].arr,
                    upw_coe, upw_cmax, upw_floor, upw_lim_th, is_fake_2d,
                )
            end
            d1 = 1.0 + c_curl2_loc * d_cc_x + c_mm_loc * m_arr[i, j, k, base0 + 1] + u1
            d2 = 1.0 + c_curl2_loc * d_cc_y + c_mm_loc * m_arr[i, j, k, base0 + 5] + u2
            d3 = 1.0 + c_curl2_loc * d_cc_z + c_mm_loc * m_arr[i, j, k, base0 + 9] + u3
            if has_cond_lev
                on_x = (cond_lo[1] && i == dlo_w[1]) || (cond_hi[1] && i == dhi_w[1])
                on_y = (cond_lo[2] && j == dlo_w[2]) || (cond_hi[2] && j == dhi_w[2])
                on_z = (cond_lo[3] && k == dlo_w[3]) || (cond_hi[3] && k == dhi_w[3])
                (on_y || on_z) && (d1 = 1.0)
                (on_x || on_z) && (d2 = 1.0)
                (on_x || on_y) && (d3 = 1.0)
            end
            invB[offset + m] = SMatrix{3, 3, Float64, 9}(
                1.0 / d1, 0.0, 0.0,
                0.0, 1.0 / d2, 0.0,
                0.0, 0.0, 1.0 / d3,
            )
        else
            u1 = 0.0; u2 = 0.0; u3 = 0.0
            if use_upw_E
                u1, u2, u3 = _gpu_upwind_E_diag_at(
                    i, j, k, has_cs, d_cs[fab].arr, has_ub, d_ub[fab].arr, has_le, d_le[fab].arr,
                    upw_coe, upw_cmax, upw_floor, upw_lim_th, is_fake_2d,
                )
            end
            a11 = 1.0 + c_curl2_loc * d_cc_x + c_mm_loc * m_arr[i, j, k, base0 + 1] + u1
            a21 = c_mm_loc * m_arr[i, j, k, base0 + 2]
            a31 = c_mm_loc * m_arr[i, j, k, base0 + 3]
            a12 = c_mm_loc * m_arr[i, j, k, base0 + 4]
            a22 = 1.0 + c_curl2_loc * d_cc_y + c_mm_loc * m_arr[i, j, k, base0 + 5] + u2
            a32 = c_mm_loc * m_arr[i, j, k, base0 + 6]
            a13 = c_mm_loc * m_arr[i, j, k, base0 + 7]
            a23 = c_mm_loc * m_arr[i, j, k, base0 + 8]
            a33 = 1.0 + c_curl2_loc * d_cc_z + c_mm_loc * m_arr[i, j, k, base0 + 9] + u3
            if has_cond_lev
                on_x = (cond_lo[1] && i == dlo_w[1]) || (cond_hi[1] && i == dhi_w[1])
                on_y = (cond_lo[2] && j == dlo_w[2]) || (cond_hi[2] && j == dhi_w[2])
                on_z = (cond_lo[3] && k == dlo_w[3]) || (cond_hi[3] && k == dhi_w[3])
                blk = LP._decouple_cond_wall_3x3(
                    a11, a21, a31, a12, a22, a32, a13, a23, a33,
                    on_y || on_z, on_x || on_z, on_x || on_y,
                )
            else
                blk = SMatrix{3, 3, Float64, 9}(a11, a21, a31, a12, a22, a32, a13, a23, a33)
            end
            invB[offset + m] = inv(blk)
        end
    end
end

@kernel function _apply_invB_kernel!(
        y, @Const(invB), @Const(x), @Const(n_nodes::Int),
    )
    n = @index(Global, Linear)
    @inbounds if n <= n_nodes
        B = invB[n]
        base = 3 * (n - 1)
        x1 = x[base + 1]; x2 = x[base + 2]; x3 = x[base + 3]
        y[base + 1] = B[1, 1] * x1 + B[1, 2] * x2 + B[1, 3] * x3
        y[base + 2] = B[2, 1] * x1 + B[2, 2] * x2 + B[2, 3] * x3
        y[base + 3] = B[3, 1] * x1 + B[3, 2] * x2 + B[3, 3] * x3
    end
end

struct _GpuBlockILU{
        VB <: AbstractVector{SMatrix{3, 3, Float64, 9}},
        VI <: AbstractVector{Int32},
        VF <: AbstractVector{Float64},
    }
    invD::VB
    L_ptr::VI
    L_col::VI
    L_val::VB
    U_ptr::VI
    U_col::VI
    U_val::VB
    tmp::VF
    fwd_nodes::VI
    fwd_ptr::Vector{Int}
    bwd_nodes::VI
    bwd_ptr::Vector{Int}
    is_dilu::Bool
end

function _build_gpu_block_ilu(
        sim::LP.ImplicitPICSimulation, dt::Float64,
        node_map::_GpuNodeDofCache, ptype::LP.PrecondType, backend;
        active_only::Bool = false,
    )::Union{Nothing, _GpuBlockILU}
    (ptype == LP.PRECOND_DILU || ptype == LP.PRECOND_MBILU || ptype == LP.PRECOND_BILU) || return nothing
    n_nodes = node_map.n_nodes
    n_nodes == 0 && return nothing

    grid = sim.grid
    nlev = LP.n_levels(grid)
    is_fake_2d = grid.is_fake_2d
    theta = sim.solver_cfg.theta
    th_dt = theta * dt
    c_curl2 = th_dt * th_dt
    c_mm = LP.fourPI * th_dt
    is_per = grid.config.is_periodic
    ratio_cb = sim.solver_cfg.ratio_div_c2c
    bc = sim.body_collar
    has_taper_th = LP._has_tapered_theta(bc)
    bcenter = grid.config.body_center

    coords = node_map.host_coords
    dof_map = Dict{NTuple{4, Int}, Int}()
    sizehint!(dof_map, n_nodes)
    @inbounds for u in 1:n_nodes
        dof_map[coords[u]] = u
    end

    dom_lo = Vector{NTuple{3, Int}}(undef, nlev)
    dom_n = Vector{NTuple{3, Int}}(undef, nlev)
    lev_inv_dx = Vector{NTuple{3, Float64}}(undef, nlev)
    for lev in 0:(nlev - 1)
        drx, dry, drz = grid.domain_bounds[lev + 1]
        dom_lo[lev + 1] = (first(drx), first(dry), first(drz))
        dom_n[lev + 1] = (length(drx), length(dry), length(drz))
        lev_inv_dx[lev + 1] = LP.inv_cell_size(grid, lev)
    end

    D_orig = Vector{SMatrix{3, 3, Float64, 9}}(undef, n_nodes)
    D_tilde = Vector{SMatrix{3, 3, Float64, 9}}(undef, n_nodes)
    L_ptr = Vector{Int}(undef, n_nodes + 1)
    U_ptr = Vector{Int}(undef, n_nodes + 1)
    L_col = Int[]
    U_col = Int[]
    L_val = SMatrix{3, 3, Float64, 9}[]
    U_val = SMatrix{3, 3, Float64, 9}[]
    sizehint!(L_col, 6 * n_nodes)
    sizehint!(U_col, 6 * n_nodes)
    sizehint!(L_val, 6 * n_nodes)
    sizehint!(U_val, 6 * n_nodes)

    nbr_l = Vector{Tuple{Int, SMatrix{3, 3, Float64, 9}}}()
    nbr_u = Vector{Tuple{Int, SMatrix{3, 3, Float64, 9}}}()
    I3 = SMatrix{3, 3, Float64, 9}(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    k_range = is_fake_2d ? (0:0) : (-1:1)
    use_body = grid.config.use_body
    bmode = sim.field_bc.body_mode != LP.BODY_NONE ? sim.field_bc.body_mode : grid.config.body_field_bc
    check_dir_body = use_body && (bmode == LP.BODY_LINETIED || bmode == LP.BODY_IONOSPHERE || bmode == LP.BODY_CONDUCTING)
    is_dir_body = falses(n_nodes)

    for lev in 0:(nlev - 1)
        m_dev = sim.node_mm[lev + 1]
        h_mm = AMReX.pinned_multifab(m_dev; nghost = 0)
        AMReX.copy_mf_to_host!(h_mm, m_dev; nghost = 0, sync = true)

        ns_dev = grid.node_status[lev + 1]
        h_ns = AMReX.pinned_imultifab(ns_dev; nghost = 0)
        AMReX.copy_mf_to_host!(h_ns, ns_dev; nghost = 0, sync = true)

        if check_dir_body
            AMReX.each_fab(h_ns; tiling = false) do _, vbx, ns_arr
                rx, ry, rz = AMReX.bounds(vbx)
                @inbounds for k in rz, j in ry, i in rx
                    st = ns_arr[i, j, k, 1]
                    if Bit.is_owner(st) && (!active_only || Bit.is_kinetic_active(st)) &&
                            LP._is_full_dirichlet_body(st, true, bmode)
                        is_dir_body[dof_map[(lev, i, j, k)]] = true
                    end
                end
            end
        end

        plo = LP.prob_lo(grid, lev)
        dx = LP.cell_size(grid, lev)
        z_mid = plo[3] + 0.5 * dx[3]
        idx, idy, idz = lev_inv_dx[lev + 1]
        idx2 = idx * idx; idy2 = idy * idy; idz2 = is_fake_2d ? 0.0 : (idz * idz)
        xlo_d, ylo_d, zlo_d = dom_lo[lev + 1]
        nx_d, ny_d, nz_d = dom_n[lev + 1]
        has_cond_lev = (lev == 0) && LP._has_conducting_wall_bc(grid, sim.field_bc)
        dlo_w = (xlo_d, ylo_d, zlo_d)
        dhi_w = (xlo_d + nx_d, ylo_d + ny_d, zlo_d + nz_d)
        fbc_w = sim.field_bc
        max_d_w = is_fake_2d ? 2 : 3

        AMReX.each_fab(h_mm; tiling = false) do mfi, vbx, m_arr
            ns_arr = AMReX.iarray4(h_ns, mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for k in rz, j in ry, i in rx
                st = ns_arr[i, j, k, 1]
                (Bit.is_owner(st) && (!active_only || Bit.is_kinetic_active(st))) || continue
                u = dof_map[(lev, i, j, k)]
                L_ptr[u] = length(L_col) + 1
                U_ptr[u] = length(U_col) + 1
                empty!(nbr_l); empty!(nbr_u)
                if is_dir_body[u]
                    D_orig[u] = I3
                    D_tilde[u] = I3
                    continue
                end
                if has_taper_th
                    x = plo[1] + i * dx[1]
                    y = plo[2] + j * dx[2]
                    z = is_fake_2d ? z_mid : (plo[3] + k * dx[3])
                    th_dt_loc = LP._collar_theta(LP._collar_weight_at(x, y, z, bcenter, is_fake_2d, bc), theta, bc) * dt
                    c_curl2_loc = th_dt_loc * th_dt_loc
                    c_mm_loc = LP.fourPI * th_dt_loc
                else
                    c_curl2_loc = c_curl2
                    c_mm_loc = c_mm
                end
                t1, t2, t3 = has_cond_lev ?
                    LP._cond_wall_tangential_mask(i, j, k, dlo_w, dhi_w, is_per, fbc_w, max_d_w) :
                    (false, false, false)
                is_cond_row = t1 || t2 || t3

                for dk in k_range, dj in -1:1, di in -1:1
                    base = LP.stencil_offset_to_idx(di, dj, dk, is_fake_2d) * 9
                    M_blk = SMatrix{3, 3, Float64, 9}(
                        m_arr[i, j, k, base + 1], m_arr[i, j, k, base + 2], m_arr[i, j, k, base + 3],
                        m_arr[i, j, k, base + 4], m_arr[i, j, k, base + 5], m_arr[i, j, k, base + 6],
                        m_arr[i, j, k, base + 7], m_arr[i, j, k, base + 8], m_arr[i, j, k, base + 9],
                    )
                    C_blk = LP._curl_curl_block(di, dj, dk, idx2, idy2, idz2, idx, idy, idz, is_fake_2d)
                    if ratio_cb > 0.0
                        dcb = ratio_cb * LP._cb_stab_coeff(di, dj, dk, idx2, idy2, idz2, is_fake_2d)
                        C_blk = C_blk + dcb * I3
                    end
                    A_blk = c_curl2_loc * C_blk + c_mm_loc * M_blk
                    if di == 0 && dj == 0 && dk == 0
                        D_blk = I3 + A_blk
                        if is_cond_row
                            D_blk = LP._decouple_cond_wall_3x3(
                                D_blk[1, 1], D_blk[2, 1], D_blk[3, 1],
                                D_blk[1, 2], D_blk[2, 2], D_blk[3, 2],
                                D_blk[1, 3], D_blk[2, 3], D_blk[3, 3],
                                t1, t2, t3,
                            )
                        end
                        D_orig[u] = D_blk
                        D_tilde[u] = D_blk
                    else
                        if is_cond_row
                            A_blk = LP._mask_cond_wall_offdiag_3x3(A_blk, t1, t2, t3)
                        end
                        ni = (lev == 0 && is_per[1]) ? (xlo_d + mod(i + di - xlo_d, nx_d)) : (i + di)
                        nj = (lev == 0 && is_per[2]) ? (ylo_d + mod(j + dj - ylo_d, ny_d)) : (j + dj)
                        nk = is_fake_2d ? k : ((lev == 0 && is_per[3]) ? (zlo_d + mod(k + dk - zlo_d, nz_d)) : (k + dk))
                        v = get(dof_map, (lev, ni, nj, nk), 0)
                        if v > 0 && v != u && !is_dir_body[v]
                            if v < u
                                push!(nbr_l, (v, A_blk))
                            else
                                push!(nbr_u, (v, A_blk))
                            end
                        end
                    end
                end

                length(nbr_l) > 1 && sort!(nbr_l; by = first)
                for (col_l, val_l) in nbr_l
                    if !isempty(L_col) && length(L_col) >= L_ptr[u] && L_col[end] == col_l
                        L_val[end] = L_val[end] + val_l
                    else
                        push!(L_col, col_l); push!(L_val, val_l)
                    end
                end
                length(nbr_u) > 1 && sort!(nbr_u; by = first)
                for (col_u, val_u) in nbr_u
                    if !isempty(U_col) && length(U_col) >= U_ptr[u] && U_col[end] == col_u
                        U_val[end] = U_val[end] + val_u
                    else
                        push!(U_col, col_u); push!(U_val, val_u)
                    end
                end
            end
        end
    end
    L_ptr[n_nodes + 1] = length(L_col) + 1
    U_ptr[n_nodes + 1] = length(U_col) + 1

    invD = Vector{SMatrix{3, 3, Float64, 9}}(undef, n_nodes)
    is_dilu = (ptype == LP.PRECOND_DILU)
    omega_mbilu = ptype == LP.PRECOND_MBILU ? 0.5 : 0.0

    @inbounds if is_dilu
        for u in 1:n_nodes
            invD_u = LP._safe_inv_3x3(D_tilde[u], D_orig[u])
            invD[u] = invD_u
            for pu in U_ptr[u]:(U_ptr[u + 1] - 1)
                v = U_col[pu]
                pl = LP._find_sorted_col(L_col, L_ptr[v], L_ptr[v + 1] - 1, u)
                if pl != 0
                    D_tilde[v] = D_tilde[v] - L_val[pl] * invD_u * U_val[pu]
                end
            end
        end
    else
        for u in 1:n_nodes
            for pk in L_ptr[u]:(L_ptr[u + 1] - 1)
                k = L_col[pk]
                Lk = L_val[pk] * invD[k]
                L_val[pk] = Lk
                for pj in U_ptr[k]:(U_ptr[k + 1] - 1)
                    j = U_col[pj]
                    prod = Lk * U_val[pj]
                    if j == u
                        D_tilde[u] = D_tilde[u] - prod
                    elseif j < u
                        pl = LP._find_sorted_col(L_col, L_ptr[u], L_ptr[u + 1] - 1, j)
                        if pl != 0
                            L_val[pl] = L_val[pl] - prod
                        elseif omega_mbilu > 0.0
                            D_tilde[u] = D_tilde[u] - omega_mbilu * prod
                        end
                    else
                        pu = LP._find_sorted_col(U_col, U_ptr[u], U_ptr[u + 1] - 1, j)
                        if pu != 0
                            U_val[pu] = U_val[pu] - prod
                        elseif omega_mbilu > 0.0
                            D_tilde[u] = D_tilde[u] - omega_mbilu * prod
                        end
                    end
                end
            end
            invD[u] = LP._safe_inv_3x3(D_tilde[u], D_orig[u])
        end
    end

    # Wavefront DAG scheduling for exact GPU triangular solves
    fwd_lvl = fill(1, n_nodes)
    max_flvl = 1
    @inbounds for u in 1:n_nodes
        lv = 1
        for pl in L_ptr[u]:(L_ptr[u + 1] - 1)
            c = L_col[pl]
            lv = max(lv, fwd_lvl[c] + 1)
        end
        fwd_lvl[u] = lv
        lv > max_flvl && (max_flvl = lv)
    end
    fwd_counts = zeros(Int, max_flvl)
    @inbounds for u in 1:n_nodes
        fwd_counts[fwd_lvl[u]] += 1
    end
    fwd_ptr = Vector{Int}(undef, max_flvl + 1)
    fwd_ptr[1] = 1
    @inbounds for l in 1:max_flvl
        fwd_ptr[l + 1] = fwd_ptr[l] + fwd_counts[l]
    end
    fwd_fill = copy(fwd_ptr)
    fwd_nodes_h = Vector{Int32}(undef, n_nodes)
    @inbounds for u in 1:n_nodes
        l = fwd_lvl[u]
        fwd_nodes_h[fwd_fill[l]] = Int32(u)
        fwd_fill[l] += 1
    end

    bwd_lvl = fill(1, n_nodes)
    max_blvl = 1
    @inbounds for u in n_nodes:-1:1
        lv = 1
        for pu in U_ptr[u]:(U_ptr[u + 1] - 1)
            j = U_col[pu]
            lv = max(lv, bwd_lvl[j] + 1)
        end
        bwd_lvl[u] = lv
        lv > max_blvl && (max_blvl = lv)
    end
    bwd_counts = zeros(Int, max_blvl)
    @inbounds for u in 1:n_nodes
        bwd_counts[bwd_lvl[u]] += 1
    end
    bwd_ptr = Vector{Int}(undef, max_blvl + 1)
    bwd_ptr[1] = 1
    @inbounds for l in 1:max_blvl
        bwd_ptr[l + 1] = bwd_ptr[l] + bwd_counts[l]
    end
    bwd_fill = copy(bwd_ptr)
    bwd_nodes_h = Vector{Int32}(undef, n_nodes)
    @inbounds for u in 1:n_nodes
        l = bwd_lvl[u]
        bwd_nodes_h[bwd_fill[l]] = Int32(u)
        bwd_fill[l] += 1
    end

    to_d_i32(v) = begin
        len = length(v)
        h = Int32.(v)
        d = KA.allocate(backend, Int32, len)
        len > 0 && copyto!(d, 1, h, 1, len)
        d
    end
    to_d_b3(v) = begin
        len = length(v)
        d = KA.allocate(backend, SMatrix{3, 3, Float64, 9}, len)
        len > 0 && copyto!(d, 1, v, 1, len)
        d
    end

    return _GpuBlockILU(
        to_d_b3(invD),
        to_d_i32(L_ptr), to_d_i32(L_col), to_d_b3(L_val),
        to_d_i32(U_ptr), to_d_i32(U_col), to_d_b3(U_val),
        KA.zeros(backend, Float64, 3 * n_nodes),
        to_d_i32(fwd_nodes_h), fwd_ptr,
        to_d_i32(bwd_nodes_h), bwd_ptr,
        is_dilu,
    )
end

@kernel function _ilu_fwd_level_kernel!(
        tmp, @Const(x), @Const(invD),
        @Const(L_ptr), @Const(L_col), @Const(L_val),
        @Const(nodes), @Const(l_start::Int), @Const(l_count::Int), @Const(is_dilu::Bool),
    )
    idx = @index(Global, Linear)
    @inbounds if idx <= l_count
        u = Int(nodes[l_start + idx - 1])
        bu = 3 * (u - 1)
        r1 = x[bu + 1]; r2 = x[bu + 2]; r3 = x[bu + 3]
        for pl in Int(L_ptr[u]):(Int(L_ptr[u + 1]) - 1)
            c = Int(L_col[pl])
            off = 3 * (c - 1)
            B = L_val[pl]
            z1 = tmp[off + 1]; z2 = tmp[off + 2]; z3 = tmp[off + 3]
            r1 -= B[1, 1] * z1 + B[1, 2] * z2 + B[1, 3] * z3
            r2 -= B[2, 1] * z1 + B[2, 2] * z2 + B[2, 3] * z3
            r3 -= B[3, 1] * z1 + B[3, 2] * z2 + B[3, 3] * z3
        end
        if is_dilu
            D = invD[u]
            tmp[bu + 1] = D[1, 1] * r1 + D[1, 2] * r2 + D[1, 3] * r3
            tmp[bu + 2] = D[2, 1] * r1 + D[2, 2] * r2 + D[2, 3] * r3
            tmp[bu + 3] = D[3, 1] * r1 + D[3, 2] * r2 + D[3, 3] * r3
        else
            tmp[bu + 1] = r1
            tmp[bu + 2] = r2
            tmp[bu + 3] = r3
        end
    end
end

@kernel function _ilu_bwd_level_kernel!(
        y, @Const(tmp), @Const(invD),
        @Const(U_ptr), @Const(U_col), @Const(U_val),
        @Const(nodes), @Const(l_start::Int), @Const(l_count::Int), @Const(is_dilu::Bool),
    )
    idx = @index(Global, Linear)
    @inbounds if idx <= l_count
        u = Int(nodes[l_start + idx - 1])
        bu = 3 * (u - 1)
        r1 = is_dilu ? 0.0 : tmp[bu + 1]
        r2 = is_dilu ? 0.0 : tmp[bu + 2]
        r3 = is_dilu ? 0.0 : tmp[bu + 3]
        for pu in Int(U_ptr[u]):(Int(U_ptr[u + 1]) - 1)
            j = Int(U_col[pu])
            off = 3 * (j - 1)
            B = U_val[pu]
            z1 = y[off + 1]; z2 = y[off + 2]; z3 = y[off + 3]
            r1 -= B[1, 1] * z1 + B[1, 2] * z2 + B[1, 3] * z3
            r2 -= B[2, 1] * z1 + B[2, 2] * z2 + B[2, 3] * z3
            r3 -= B[3, 1] * z1 + B[3, 2] * z2 + B[3, 3] * z3
        end
        D = invD[u]
        d1 = D[1, 1] * r1 + D[1, 2] * r2 + D[1, 3] * r3
        d2 = D[2, 1] * r1 + D[2, 2] * r2 + D[2, 3] * r3
        d3 = D[3, 1] * r1 + D[3, 2] * r2 + D[3, 3] * r3
        if is_dilu
            y[bu + 1] = tmp[bu + 1] + d1
            y[bu + 2] = tmp[bu + 2] + d2
            y[bu + 3] = tmp[bu + 3] + d3
        else
            y[bu + 1] = d1
            y[bu + 2] = d2
            y[bu + 3] = d3
        end
    end
end

struct _GpuMaxwellLinearOp{NM <: _GpuNodeDofCache, B}
    sim::LP.ImplicitPICSimulation
    node_map::NM
    backend::B
    dt::Float64
    ndof::Int
end
Base.eltype(::Type{<:_GpuMaxwellLinearOp}) = Float64
Base.eltype(::_GpuMaxwellLinearOp) = Float64
Base.size(op::_GpuMaxwellLinearOp) = (op.ndof, op.ndof)
Base.size(op::_GpuMaxwellLinearOp, ::Integer) = op.ndof
function LinearAlgebra.mul!(y::AbstractVector{Float64}, op::_GpuMaxwellLinearOp, x::AbstractVector{Float64})
    sim = op.sim
    @LP.timeit sim.timer "apply_maxwell_matvec!" begin
        _gpu_unpack_vec_to_node_mf!(
            sim.node_matvec_in, x, sim.grid, sim.field_bc,
            op.node_map, op.backend; apply_bc = false,
        )
        LP._gpu_apply_maxwell_matvec!(sim, op.dt)
        _gpu_pack_node_mf_to_vec!(y, sim.node_matvec_out, op.node_map, op.backend)
    end
    return y
end

struct _GpuImplicitPrecondOp{VB3 <: AbstractVector{SMatrix{3, 3, Float64, 9}}, ILU, B}
    invB::VB3
    n_nodes::Int
    precond_type::LP.PrecondType
    ndof::Int
    ilu::ILU
    backend::B
end
Base.eltype(::Type{<:_GpuImplicitPrecondOp}) = Float64
Base.eltype(::_GpuImplicitPrecondOp) = Float64
Base.size(op::_GpuImplicitPrecondOp) = (op.ndof, op.ndof)
Base.size(op::_GpuImplicitPrecondOp, ::Integer) = op.ndof
function LinearAlgebra.mul!(y::AbstractVector{Float64}, op::_GpuImplicitPrecondOp, x::AbstractVector{Float64})
    ydata = _vec_data(y)
    xdata = _vec_data(x)
    ptype = op.precond_type
    if ptype == LP.PRECOND_NONE
        copyto!(ydata, xdata)
        return y
    end
    ilu = op.ilu
    if ilu === nothing
        op.n_nodes > 0 && _apply_invB_kernel!(op.backend, 256)(ydata, op.invB, xdata, op.n_nodes; ndrange = op.n_nodes)
        return y
    end
    fwd_ptr = ilu.fwd_ptr
    for l in 1:(length(fwd_ptr) - 1)
        ls = fwd_ptr[l]
        lc = fwd_ptr[l + 1] - ls
        lc == 0 && continue
        _ilu_fwd_level_kernel!(op.backend, 256)(
            ilu.tmp, xdata, ilu.invD, ilu.L_ptr, ilu.L_col, ilu.L_val,
            ilu.fwd_nodes, ls, lc, ilu.is_dilu; ndrange = lc,
        )
    end
    bwd_ptr = ilu.bwd_ptr
    for l in 1:(length(bwd_ptr) - 1)
        ls = bwd_ptr[l]
        lc = bwd_ptr[l + 1] - ls
        lc == 0 && continue
        _ilu_bwd_level_kernel!(op.backend, 256)(
            ydata, ilu.tmp, ilu.invD, ilu.U_ptr, ilu.U_col, ilu.U_val,
            ilu.bwd_nodes, ls, lc, ilu.is_dilu; ndrange = lc,
        )
    end
    return y
end

function _build_gpu_diag_invB!(
        cache::_ImplicitGpuCache, sim::LP.ImplicitPICSimulation,
        node_map::_GpuNodeDofCache, dt::Float64, ptype::LP.PrecondType, backend,
    )
    n_nodes = node_map.n_nodes
    length(cache.invB) < n_nodes && (cache.invB = KA.allocate(backend, SMatrix{3, 3, Float64, 9}, max(n_nodes, 1)))
    if ptype == LP.PRECOND_NONE || ptype == LP.PRECOND_DILU || ptype == LP.PRECOND_MBILU || ptype == LP.PRECOND_BILU
        return nothing
    end
    grid = sim.grid
    is_fake_2d = grid.is_fake_2d
    theta = sim.solver_cfg.theta
    th_dt = theta * dt
    c_curl2 = th_dt * th_dt
    c_mm = LP.fourPI * th_dt
    base0 = LP.stencil_offset_to_idx(0, 0, 0, is_fake_2d) * 9
    c_wt = is_fake_2d ? 1.0 : 0.5
    is_diag = (ptype == LP.PRECOND_DIAG)
    use_body = grid.config.use_body
    bmode = sim.field_bc.body_mode != LP.BODY_NONE ? sim.field_bc.body_mode : grid.config.body_field_bc
    ratio_cb = sim.solver_cfg.ratio_div_c2c
    has_taper_th = LP._has_tapered_theta(sim.body_collar)
    bc_val = has_taper_th ? sim.body_collar : LP.BodyCollarConfig()
    bcenter = grid.config.body_center

    max_d_w = is_fake_2d ? 2 : 3
    is_per_w = grid.config.is_periodic
    cond_lo_w = ntuple(d -> (d <= max_d_w) && !is_per_w[d] && sim.field_bc.lo[d] == LP.BC_CONDUCTING, 3)
    cond_hi_w = ntuple(d -> (d <= max_d_w) && !is_per_w[d] && sim.field_bc.hi[d] == LP.BC_CONDUCTING, 3)
    has_cond_dom = any(cond_lo_w) || any(cond_hi_w)
    rx_dom, ry_dom, rz_dom = grid.domain_bounds[1]
    dlo_w = (first(rx_dom), first(ry_dom), first(rz_dom))
    dhi_w = (last(rx_dom) + 1, last(ry_dom) + 1, last(rz_dom) + 1)

    cfg = sim.solver_cfg
    use_upw_E = cfg.use_upwind_E
    upw_cmax = cfg.c_max_E
    upw_floor = (cfg.use_upwind_B && cfg.fixed_upwind_vel > 0.0) ? cfg.fixed_upwind_vel : 0.0
    upw_lim_th = cfg.limiter_theta_E

    for lev in 0:(LP.n_levels(grid) - 1)
        lm = node_map.levels[lev + 1]
        lm.count == 0 && continue
        plo = LP.prob_lo(grid, lev)
        dx = LP.cell_size(grid, lev)
        z_mid = plo[3] + 0.5 * dx[3]
        inv_dx = LP.inv_cell_size(grid, lev)
        idx2 = inv_dx[1]^2
        idy2 = inv_dx[2]^2
        idz2 = is_fake_2d ? 0.0 : inv_dx[3]^2
        d_cb_0 = ratio_cb * LP._cb_stab_coeff(0, 0, 0, idx2, idy2, idz2, is_fake_2d)
        d_cc_x = c_wt * (idy2 + idz2) + d_cb_0
        d_cc_y = c_wt * (idx2 + idz2) + d_cb_0
        d_cc_z = c_wt * (idx2 + idy2) + d_cb_0
        d_m = _get_desc(sim.node_mm[lev + 1])
        d_ns = _get_desc(grid.node_status[lev + 1])
        upw_coe = use_upw_E ? (0.5 * th_dt / dx[1]) : 0.0
        has_cs = use_upw_E && upw_cmax <= 0.0 && sim.u_upwind_E !== nothing && lev < length(sim.u_upwind_E)
        has_ub = use_upw_E && !has_cs && upw_cmax <= 0.0 && sim.u_bg !== nothing && lev < length(sim.u_bg)
        has_le = use_upw_E && cfg.use_lagged_limiter
        d_cs = has_cs ? _get_desc(sim.u_upwind_E[lev + 1]) : d_m
        d_ub = has_ub ? _get_desc(sim.u_bg[lev + 1]) : d_m
        d_le = has_le ? _get_desc(sim.node_E[lev + 1]) : d_m
        _build_diag_invB_kernel!(backend, 256)(
            cache.invB, d_m.entries, d_ns.entries,
            lm.d_fab, lm.d_i, lm.d_j, lm.d_k,
            lm.offset, lm.count, base0, c_curl2, c_mm,
            d_cc_x, d_cc_y, d_cc_z, is_diag, use_body, bmode,
            has_taper_th, plo, dx, z_mid, bcenter, is_fake_2d,
            theta, dt, bc_val, (lev == 0) && has_cond_dom, cond_lo_w, cond_hi_w, dlo_w, dhi_w,
            use_upw_E, has_cs, d_cs.entries, has_ub, d_ub.entries, has_le, d_le.entries,
            upw_coe, upw_cmax, upw_floor, upw_lim_th;
            ndrange = lm.count,
        )
    end
    return nothing
end

function LP._gpu_solve_implicit_E!(
        sim::LP.ImplicitPICSimulation, dt::Float64,
        active_only::Bool, boundary_E_theta,
    )::Nothing
    grid = sim.grid
    cfg = sim.solver_cfg
    nlev = LP.n_levels(grid)
    t_theta = sim.time + cfg.theta * dt

    _with_ext_stream(; sync_on_exit = true) do
        backend = _grid_backend(grid)
        LP._gpu_assemble_implicit_rhs!(sim, dt)
        if active_only && boundary_E_theta !== nothing
            for lev in 0:(nlev - 1)
                n_in = sim.node_matvec_in[lev + 1]
                AMReX.copy!(
                    n_in, boundary_E_theta[lev + 1],
                    0, 0, 3, Int(AMReX.n_grow(n_in)),
                )
                d_in, fdims = _get_desc_and_fabdims(n_in)
                d_ns = _get_desc(grid.node_status[lev + 1])
                mx = Int(fdims[1]); my = Int(fdims[2]); mz = Int(fdims[3])
                _launch_3d!(
                    _zero_active_nodes_kernel!, backend, mx, my, mz, d_in.n_fabs,
                    d_in, d_ns, mx, my, mz, d_in.n_fabs,
                )
            end
            LP._gpu_apply_maxwell_matvec!(sim, dt, true, t_theta)
            for lev in 0:(nlev - 1)
                AMReX.saxpy!(sim.node_rhs[lev + 1], -1.0, sim.node_matvec_out[lev + 1], 0, 0, 3, 0)
            end
        elseif sim.has_dirichlet_E_bc
            for lev in 0:(nlev - 1)
                AMReX.set_val!(sim.node_matvec_in[lev + 1], 0.0)
                LP._apply_sim_node_E_bc!(
                    sim, lev, sim.node_matvec_in[lev + 1];
                    time = t_theta, clamp_lev_boundary = (lev == 0),
                )
            end
            LP._gpu_apply_maxwell_matvec!(sim, dt, true, t_theta)
            for lev in 0:(nlev - 1)
                AMReX.saxpy!(sim.node_rhs[lev + 1], -1.0, sim.node_matvec_out[lev + 1], 0, 0, 3, 0)
                LP._gpu_zero_dirichlet_E_nodes!(sim.node_rhs[lev + 1], grid, lev, sim.field_bc)
            end
        end

        cache = _get_implicit_cache(sim, backend)
        node_map = _get_node_dof_cache(cache, grid, backend, active_only)
        n_nodes = node_map.n_nodes
        ndof = 3 * n_nodes
        total_ndof = AMReX.parallel_nprocs() > 1 ? AMReX.parallel_reduce_sum_long(Int64(ndof)) : Int64(ndof)
        if total_ndof == 0
            if active_only && boundary_E_theta !== nothing
                for lev in 0:(nlev - 1)
                    AMReX.copy!(
                        sim.node_E_theta[lev + 1], boundary_E_theta[lev + 1],
                        0, 0, 3, Int(AMReX.n_grow(sim.node_E_theta[lev + 1])),
                    )
                end
            end
            return nothing
        end

        if length(cache.b_vec) != ndof
            cache.b_vec = KA.zeros(backend, Float64, ndof)
            cache.x0_vec = KA.zeros(backend, Float64, ndof)
        end
        b_vec = cache.b_vec
        x0_vec = cache.x0_vec
        _gpu_pack_node_mf_to_vec!(b_vec, sim.node_rhs, node_map, backend)
        if sim.has_dirichlet_E_bc && !(active_only && boundary_E_theta !== nothing)
            for lev in 0:(nlev - 1)
                AMReX.copy!(sim.node_matvec_in[lev + 1], sim.node_E[lev + 1], 0, 0, 3, 0)
                LP._gpu_zero_dirichlet_E_nodes!(sim.node_matvec_in[lev + 1], grid, lev, sim.field_bc)
            end
            _gpu_pack_node_mf_to_vec!(x0_vec, sim.node_matvec_in, node_map, backend)
        else
            _gpu_pack_node_mf_to_vec!(x0_vec, sim.node_E, node_map, backend)
        end

        _build_gpu_diag_invB!(cache, sim, node_map, dt, cfg.precond_type, backend)
        ilu_factors = _build_gpu_block_ilu(sim, dt, node_map, cfg.precond_type, backend; active_only = active_only)
        A_op = _GpuMaxwellLinearOp(sim, node_map, backend, dt, ndof)
        P_op = _GpuImplicitPrecondOp(cache.invB, n_nodes, cfg.precond_type, ndof, ilu_factors, backend)

        MDV = AMReX.GenericMPIDistVector{Float64, typeof(b_vec)}
        b_dist = MDV(b_vec)
        x0_dist = MDV(x0_vec)

        tol_eff = _FT === Float32 ? max(cfg.tol, 1.0e-5) : cfg.tol
        use_bicgstab = cfg.krylov_type == LP.SOLVER_BICGSTAB
        niter, rnorm = LP._krylov_maxwell_solve!(
            cache, A_op, b_dist, x0_dist, P_op, use_bicgstab, tol_eff, cfg.max_iter, nothing,
            cfg.gmres_restart,
        )
        sol = use_bicgstab ? cache.bicgstab_ws.x : cache.gmres_ws.x
        sim.last_krylov_iters = niter
        sim.last_krylov_rnorm = rnorm
        _gpu_unpack_vec_to_node_mf!(
            sim.node_E_theta, sol, grid, sim.field_bc, node_map, backend;
            apply_bc = false,
        )
        if active_only && boundary_E_theta !== nothing
            for lev in 0:(nlev - 1)
                nEth = sim.node_E_theta[lev + 1]
                LP._gpu_mask_non_active_nodes!(nEth, boundary_E_theta[lev + 1], grid.node_status[lev + 1])
                LP._apply_sim_node_E_bc!(sim, lev, nEth; time = t_theta, clamp_lev_boundary = (lev == 0))
            end
        else
            for lev in 0:(nlev - 1)
                LP._apply_sim_node_E_bc!(sim, lev, sim.node_E_theta[lev + 1]; time = t_theta, clamp_lev_boundary = (lev == 0))
            end
        end
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Implicit Midpoint Particle Pusher, Curl-Upwind E, Hyp divB & Implicit dt
# ---------------------------------------------------------------------------

@inline function _gpu_implicit_pc_step(
        E_arr::AMReX.OffsetDeviceArray4{FT},
        B_arr::AMReX.OffsetDeviceArray4{FT},
        xp::FT, yp::FT, zp::FT, u0::FT, v0::FT, w0::FT,
        dt::FT, qdto2mc::FT, plo::NTuple{3, FT}, inv_dx::NTuple{3, FT},
        n_pc_iter::Int, is_fake_2d::Bool, relativistic::Bool, pusher::LP.PusherType,
        ex_lo::Int, ex_hi::Int, ey_lo::Int, ey_hi::Int, ez_lo::Int, ez_hi::Int,
    ) where {FT <: AbstractFloat}
    z0 = zero(FT)
    one_t = one(FT)
    half = FT(0.5)
    if relativistic
        inv_g0 = one_t / sqrt(one_t + u0 * u0 + v0 * v0 + w0 * w0)
        vx0 = u0 * inv_g0; vy0 = v0 * inv_g0; vz0 = w0 * inv_g0
        u_bar = vx0; v_bar = vy0; w_bar = vz0
        unp1 = u0; vnp1 = v0; wnp1 = w0
        for iter in 1:n_pc_iter
            x_eval = iter == 1 ? xp : (xp + half * u_bar * dt)
            y_eval = iter == 1 ? yp : (yp + half * v_bar * dt)
            z_eval = is_fake_2d ? z0 : (iter == 1 ? zp : (zp + half * w_bar * dt))
            (i0, j0, k0), _, weights = LP.find_node_interpolation_cic(
                x_eval, y_eval, z_eval, plo, inv_dx, is_fake_2d,
            )
            i0 = clamp(i0, ex_lo, ex_hi); j0 = clamp(j0, ey_lo, ey_hi)
            k0 = is_fake_2d ? k0 : clamp(k0, ez_lo, ez_hi)
            ex, ey, ez = LP.interpolate_node_vector_cic(E_arr, i0, j0, k0, weights, is_fake_2d)
            bx, by, bz = LP.interpolate_node_vector_cic(B_arr, i0, j0, k0, weights, is_fake_2d)
            unp1, vnp1, wnp1 = LP.push_velocity_4vel(pusher, u0, v0, w0, ex, ey, ez, bx, by, bz, qdto2mc)
            inv_g1 = one_t / sqrt(one_t + unp1 * unp1 + vnp1 * vnp1 + wnp1 * wnp1)
            u_bar = half * (vx0 + unp1 * inv_g1)
            v_bar = half * (vy0 + vnp1 * inv_g1)
            w_bar = half * (vz0 + wnp1 * inv_g1)
        end
        return (unp1, vnp1, wnp1, u_bar, v_bar, w_bar)
    else
        u_bar = u0; v_bar = v0; w_bar = w0
        unp1 = u0; vnp1 = v0; wnp1 = w0
        for iter in 1:n_pc_iter
            x_eval = iter == 1 ? xp : (xp + half * u_bar * dt)
            y_eval = iter == 1 ? yp : (yp + half * v_bar * dt)
            z_eval = is_fake_2d ? z0 : (iter == 1 ? zp : (zp + half * w_bar * dt))
            (i0, j0, k0), _, weights = LP.find_node_interpolation_cic(
                x_eval, y_eval, z_eval, plo, inv_dx, is_fake_2d,
            )
            i0 = clamp(i0, ex_lo, ex_hi); j0 = clamp(j0, ey_lo, ey_hi)
            k0 = is_fake_2d ? k0 : clamp(k0, ez_lo, ez_hi)
            ex, ey, ez = LP.interpolate_node_vector_cic(E_arr, i0, j0, k0, weights, is_fake_2d)
            bx, by, bz = LP.interpolate_node_vector_cic(B_arr, i0, j0, k0, weights, is_fake_2d)
            unp1, vnp1, wnp1 = LP.boris_push_nonrelativistic(u0, v0, w0, ex, ey, ez, bx, by, bz, qdto2mc)
            u_bar = half * (u0 + unp1)
            v_bar = half * (v0 + vnp1)
            w_bar = half * (w0 + wnp1)
        end
        return (unp1, vnp1, wnp1, u_bar, v_bar, w_bar)
    end
end

@kernel function _push_particles_implicit_tile_kernel!(
        E_arr::AMReX.OffsetDeviceArray4{FT},
        B_arr::AMReX.OffsetDeviceArray4{FT},
        j_arr::AMReX.OffsetDeviceArray4{FT},
        @Const(has_current::Bool), soa, @Const(np::Int),
        @Const(plo::NTuple{3, FT}), @Const(phi::NTuple{3, FT}),
        @Const(dx::NTuple{3, FT}), @Const(inv_dx::NTuple{3, FT}), @Const(inv_vol::FT),
        @Const(dt::FT), @Const(inv_dt::FT), @Const(qdto2mc::FT), @Const(q_factor::FT),
        @Const(n_pc_iter::Int), @Const(is_neutral::Bool), @Const(is_fake_2d::Bool),
        @Const(is_per::NTuple{3, Bool}), @Const(use_body::Bool),
        @Const(bcenter::NTuple{3, FT}), @Const(body_radius::FT), @Const(brad2::FT),
        @Const(bshape::BS), @Const(bblo::NTuple{3, FT}), @Const(bbhi::NTuple{3, FT}), @Const(dx_min::FT),
        @Const(pbc::LP.ParticleBCConfig), @Const(relativistic::Bool), @Const(pusher::LP.PusherType),
        @Const(defer_body_bc::Bool),
        @Const(max_subcycles::Int), @Const(wc_dt_max::FT),
    ) where {FT <: AbstractFloat, BS <: Union{Nothing, LP.AbstractGeoShape}}
    p = @index(Global, Linear)
    @inbounds if p <= np
        id = soa.idcpu[p]
        if AMReX.is_valid_idcpu(id)
            z0 = zero(FT)
            one_t = one(FT)
            two_t = FT(2.0)
            ex_lo = Int(E_arr.lo[1]); ex_hi = ex_lo + size(E_arr.data, 1) - 2
            ey_lo = Int(E_arr.lo[2]); ey_hi = ey_lo + size(E_arr.data, 2) - 2
            ez_lo = Int(E_arr.lo[3]); ez_hi = ez_lo + size(E_arr.data, 3) - 2
            xp = soa.px[p]
            yp = soa.py[p]
            zp = is_fake_2d ? z0 : soa.pz[p]
            u0 = soa.real[2][p]
            v0 = soa.real[3][p]
            w0 = soa.real[4][p]

            if is_neutral
                if relativistic
                    inv_g0 = one_t / sqrt(one_t + u0 * u0 + v0 * v0 + w0 * w0)
                    soa.px[p] = xp + (u0 * inv_g0) * dt
                    soa.py[p] = yp + (v0 * inv_g0) * dt
                    if !is_fake_2d
                        soa.pz[p] = zp + (w0 * inv_g0) * dt
                    end
                else
                    soa.px[p] = xp + u0 * dt
                    soa.py[p] = yp + v0 * dt
                    if !is_fake_2d
                        soa.pz[p] = zp + w0 * dt
                    end
                end
                LP.apply_particle_domain_bc!(
                    soa.px, soa.py, soa.pz, soa.real[2], soa.real[3], soa.real[4], soa.idcpu, p,
                    plo, phi, is_per, pbc, is_fake_2d,
                )
            else
                n_sub = 1
                if max_subcycles > 1
                    (i0_b, j0_b, k0_b), _, w_b = LP.find_node_interpolation_cic(xp, yp, zp, plo, inv_dx, is_fake_2d)
                    i0_b = clamp(i0_b, ex_lo, ex_hi); j0_b = clamp(j0_b, ey_lo, ey_hi)
                    k0_b = is_fake_2d ? k0_b : clamp(k0_b, ez_lo, ez_hi)
                    bx0, by0, bz0 = LP.interpolate_node_vector_cic(B_arr, i0_b, j0_b, k0_b, w_b, is_fake_2d)
                    bmag = sqrt(bx0 * bx0 + by0 * by0 + bz0 * bz0)
                    wcdt = abs(two_t * qdto2mc) * bmag
                    if relativistic
                        wcdt /= sqrt(one_t + u0 * u0 + v0 * v0 + w0 * w0)
                    end
                    n_sub = clamp(ceil(Int, wcdt / max(wc_dt_max, FT(0.05))), 1, max_subcycles)
                end

                absorbed = false
                if n_sub == 1
                    unp1, vnp1, wnp1, u_bar, v_bar, w_bar = _gpu_implicit_pc_step(
                        E_arr, B_arr, xp, yp, zp, u0, v0, w0, dt, qdto2mc, plo, inv_dx,
                        n_pc_iter, is_fake_2d, relativistic, pusher,
                        ex_lo, ex_hi, ey_lo, ey_hi, ez_lo, ez_hi,
                    )
                    if n_pc_iter == 1
                        if relativistic
                            inv_g1 = one_t / sqrt(one_t + unp1 * unp1 + vnp1 * vnp1 + wnp1 * wnp1)
                            u_drift = unp1 * inv_g1; v_drift = vnp1 * inv_g1; w_drift = wnp1 * inv_g1
                        else
                            u_drift = unp1; v_drift = vnp1; w_drift = wnp1
                        end
                    else
                        u_drift = u_bar; v_drift = v_bar; w_drift = w_bar
                    end
                    x_new = xp + u_drift * dt
                    y_new = yp + v_drift * dt
                    z_new = is_fake_2d ? z0 : (zp + w_drift * dt)
                    if has_current
                        _deposit_esirkepov_atomic!(
                            j_arr, (xp, yp, zp), (x_new, y_new, z_new),
                            q_factor * soa.real[1][p], w_drift,
                            plo, inv_dx, dx, inv_dt, inv_vol, is_fake_2d, Val(1),
                        )
                    end
                    u_fin = unp1; v_fin = vnp1; w_fin = wnp1
                else
                    inv_nsub = one_t / FT(n_sub)
                    dt_sub = dt * inv_nsub
                    qdto2mc_sub = qdto2mc * inv_nsub
                    x_cur = xp; y_cur = yp; z_cur = zp
                    u_cur = u0; v_cur = v0; w_cur = w0
                    qp_p = q_factor * soa.real[1][p]
                    for _sub in 1:n_sub
                        unp1, vnp1, wnp1, u_bar, v_bar, w_bar = _gpu_implicit_pc_step(
                            E_arr, B_arr, x_cur, y_cur, z_cur, u_cur, v_cur, w_cur, dt_sub, qdto2mc_sub,
                            plo, inv_dx, n_pc_iter, is_fake_2d, relativistic, pusher,
                            ex_lo, ex_hi, ey_lo, ey_hi, ez_lo, ez_hi,
                        )
                        if n_pc_iter == 1
                            if relativistic
                                inv_g1 = one_t / sqrt(one_t + unp1 * unp1 + vnp1 * vnp1 + wnp1 * wnp1)
                                u_drift = unp1 * inv_g1; v_drift = vnp1 * inv_g1; w_drift = wnp1 * inv_g1
                            else
                                u_drift = unp1; v_drift = vnp1; w_drift = wnp1
                            end
                        else
                            u_drift = u_bar; v_drift = v_bar; w_drift = w_bar
                        end
                        x_s = x_cur + u_drift * dt_sub
                        y_s = y_cur + v_drift * dt_sub
                        z_s = is_fake_2d ? z0 : (z_cur + w_drift * dt_sub)
                        if has_current
                            _deposit_esirkepov_atomic!(
                                j_arr, (x_cur, y_cur, z_cur), (x_s, y_s, z_s),
                                qp_p, w_drift * inv_nsub,
                                plo, inv_dx, dx, inv_dt, inv_vol, is_fake_2d, Val(1),
                            )
                        end
                        x_cur = x_s; y_cur = y_s; z_cur = z_s
                        u_cur = unp1; v_cur = vnp1; w_cur = wnp1
                        if use_body && !(defer_body_bc && !is_neutral)
                            absorbed, xb, yb, zb, ub, vb, wb = LP._apply_particle_body_bc(
                                x_cur, y_cur, z_cur, u_cur, v_cur, w_cur,
                                bcenter, body_radius, brad2, bshape, bblo, bbhi, dx_min,
                                LP._body_pbc_absorbs(pbc), is_fake_2d,
                            )
                            if absorbed
                                soa.idcpu[p] = AMReX.make_invalid_idcpu(id)
                                break
                            end
                            x_cur = xb; y_cur = yb; z_cur = zb
                            u_cur = ub; v_cur = vb; w_cur = wb
                        end
                    end
                    x_new = x_cur; y_new = y_cur; z_new = z_cur
                    u_fin = u_cur; v_fin = v_cur; w_fin = w_cur
                end

                if !absorbed
                    soa.real[2][p] = u_fin
                    soa.real[3][p] = v_fin
                    soa.real[4][p] = w_fin
                    soa.px[p] = x_new
                    soa.py[p] = y_new
                    if !is_fake_2d
                        soa.pz[p] = z_new
                    end

                    if n_sub == 1 && use_body && !(defer_body_bc && !is_neutral)
                        absorbed, xb, yb, zb, ub, vb, wb = LP._apply_particle_body_bc(
                            x_new, y_new, z_new, u_fin, v_fin, w_fin,
                            bcenter, body_radius, brad2, bshape, bblo, bbhi, dx_min,
                            LP._body_pbc_absorbs(pbc), is_fake_2d,
                        )
                        if absorbed
                            soa.idcpu[p] = AMReX.make_invalid_idcpu(id)
                        else
                            soa.px[p] = xb
                            soa.py[p] = yb
                            if !is_fake_2d
                                soa.pz[p] = zb
                            end
                            soa.real[2][p] = ub
                            soa.real[3][p] = vb
                            soa.real[4][p] = wb
                        end
                    end

                    if !absorbed
                        LP.apply_particle_domain_bc!(
                            soa.px, soa.py, soa.pz, soa.real[2], soa.real[3], soa.real[4], soa.idcpu, p,
                            plo, phi, is_per, pbc, is_fake_2d,
                        )
                    end
                end
            end
        end
    end
end

function LP._gpu_push_particles_implicit_pc!(
        sp::LP.PicParticles, grid::LP.PICGrid,
        node_E_theta, node_B,
        dt::Float64, n_pc_iter::Int, pbc::LP.ParticleBCConfig,
        current_mf, relativistic::Bool, pusher::LP.PusherType,
        defer_body_bc::Bool, do_redistribute::Bool,
        max_subcycles::Int = 1, wc_dt_max::Float64 = 0.25,
    )::Nothing
    nlev = LP.n_levels(grid)
    qdto2mc = sp.qom * 0.5 * dt
    inv_dt = 1.0 / dt
    # `qp` already stores signed `sp.charge * n * vol / npcel`.
    q_factor = sp.config.is_neutral ? 0.0 : 1.0
    is_neutral = sp.config.is_neutral
    is_fake_2d = grid.is_fake_2d
    is_per = grid.config.is_periodic
    use_body = grid.config.use_body
    bcenter = grid.config.body_center
    body_radius = grid.config.body_radius
    brad2 = body_radius^2
    bblo = grid.body_aabb_lo
    bbhi = grid.body_aabb_hi
    has_current = current_mf !== nothing

    _with_ext_stream(; sync_on_exit = true) do
        backend = _grid_backend(grid)
        bshape_dev = use_body ? _adapt_body_shape(backend, grid.body_shape_eff) : nothing
        for lev in 0:(nlev - 1)
            plo = LP.prob_lo(grid, lev)
            phi = LP.prob_hi(grid, lev)
            dx = LP.cell_size(grid, lev)
            dx_min = is_fake_2d ? min(dx[1], dx[2]) : min(dx[1], dx[2], dx[3])
            inv_dx = LP.inv_cell_size(grid, lev)
            inv_vol = LP.inv_cell_volume(grid, lev)
            E_mf = node_E_theta[lev + 1]
            B_mf = node_B[lev + 1]

            AMReX.each_fab(E_mf; tiling = false) do mfi, _, _
                gidx = Int(AMReX.grid_index(mfi))
                tidx = Int(AMReX.local_tile_index(mfi))
                np = Int(AMReX.tile_num_particles(sp.pc, Int32(lev), Int32(gidx), Int32(tidx)))
                np == 0 && return nothing
                E_arr = AMReX.device_array4(E_mf, mfi)
                B_arr = AMReX.device_array4(B_mf, mfi)
                j_arr = has_current ? AMReX.device_array4(current_mf[lev + 1], mfi) : E_arr
                soa = AMReX.device_soa_views(sp.pc, lev, gidx, tidx, Val(4), Val(0))
                _push_particles_implicit_tile_kernel!(backend, 256)(
                    E_arr, B_arr, j_arr, has_current, soa, np,
                    _FT.(plo), _FT.(phi), _FT.(dx), _FT.(inv_dx), _FT(inv_vol),
                    _FT(dt), _FT(inv_dt), _FT(qdto2mc), _FT(q_factor),
                    n_pc_iter, is_neutral, is_fake_2d, is_per,
                    use_body, _FT.(bcenter), _FT(body_radius), _FT(brad2),
                    bshape_dev, _FT.(bblo), _FT.(bbhi), _FT(dx_min),
                    pbc, relativistic, pusher,
                    defer_body_bc, max_subcycles, _FT(wc_dt_max);
                    ndrange = np,
                )
            end
        end
        do_redistribute && AMReX.redistribute!(sp.pc)
    end
    return nothing
end

@kernel function _update_E_tapered_theta_kernel!(
        d_E, d_Eth,
        @Const(plo::NTuple{3, Float64}), @Const(dx::NTuple{3, Float64}), @Const(z_mid::Float64),
        @Const(bcenter::NTuple{3, Float64}), @Const(is_fake_2d::Bool),
        @Const(theta::Float64), @Const(bc::LP.BodyCollarConfig),
        @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    )
    lin = @index(Global, Linear)
    if lin <= mx * my * mz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        ee = @inbounds d_E[fab_idx]
        if tx0 < Int(ee.valid_dims[1]) && ty0 < Int(ee.valid_dims[2]) && tz0 < Int(ee.valid_dims[3])
            i = Int(ee.valid_lo[1]) + tx0
            j = Int(ee.valid_lo[2]) + ty0
            k = Int(ee.valid_lo[3]) + tz0
            e_arr = ee.arr
            FT = eltype(e_arr)
            eth_arr = @inbounds d_Eth[fab_idx].arr
            x = plo[1] + i * dx[1]
            y = plo[2] + j * dx[2]
            z = is_fake_2d ? z_mid : (plo[3] + k * dx[3])
            th_loc = LP._collar_theta(LP._collar_weight_at(x, y, z, bcenter, is_fake_2d, bc), theta, bc)
            inv_th_loc = FT(1.0 / th_loc)
            c_old_loc = FT(1.0 - 1.0 / th_loc)
            @inbounds for c in 1:3
                e_arr[i, j, k, c] = inv_th_loc * eth_arr[i, j, k, c] + c_old_loc * e_arr[i, j, k, c]
            end
        end
    end
end

function LP._gpu_update_E_tapered_theta!(
        nE::AMReX.JlMultiFab, nEth::AMReX.JlMultiFab,
        grid::LP.PICGrid, lev::Int, theta::Float64, bc::LP.BodyCollarConfig,
    )::Nothing
    _with_ext_stream(; sync_on_exit = true) do
        backend = _grid_backend(grid)
        plo = LP.prob_lo(grid, lev)
        dx = LP.cell_size(grid, lev)
        z_mid = plo[3] + 0.5 * dx[3]
        d_E = _get_desc(nE)
        d_Eth = _get_desc(nEth)
        mx = Int(d_E.max_valid_dims[1]); my = Int(d_E.max_valid_dims[2]); mz = Int(d_E.max_valid_dims[3])
        _launch_3d!(
            _update_E_tapered_theta_kernel!, backend, mx, my, mz, d_E.n_fabs,
            d_E, d_Eth, plo, dx, z_mid, grid.config.body_center, grid.is_fake_2d,
            theta, bc, mx, my, mz, d_E.n_fabs,
        )
    end
    return nothing
end

@kernel function _add_curl_upwind_E_kernel!(
        d_e, d_b, d_cs, @Const(a_up::FT), @Const(is_f2d::Bool), @Const(use_body::Bool),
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
            arr_e = ee.arr
            arr_b = @inbounds d_b[fab_idx].arr
            cs_arr = @inbounds d_cs[fab_idx].arr
            half_a = FT(0.5) * a_up
            @inbounds begin
                body_c = use_body && Bit.is_body(cs_arr[i, j, k, 1])
                mx_ok = !(body_c || (use_body && Bit.is_body(cs_arr[i - 1, j, k, 1])))
                my_ok = !(body_c || (use_body && Bit.is_body(cs_arr[i, j - 1, k, 1])))
                db_x_y = mx_ok ? (arr_b[i, j, k, 2] - arr_b[i - 1, j, k, 2]) : FT(0.0)
                db_x_z = mx_ok ? (arr_b[i, j, k, 3] - arr_b[i - 1, j, k, 3]) : FT(0.0)
                db_y_x = my_ok ? (arr_b[i, j, k, 1] - arr_b[i, j - 1, k, 1]) : FT(0.0)
                db_y_z = my_ok ? (arr_b[i, j, k, 3] - arr_b[i, j - 1, k, 3]) : FT(0.0)
                if !is_f2d
                    mz_ok = !(body_c || (use_body && Bit.is_body(cs_arr[i, j, k - 1, 1])))
                    db_z_x = mz_ok ? (arr_b[i, j, k, 1] - arr_b[i, j, k - 1, 1]) : FT(0.0)
                    db_z_y = mz_ok ? (arr_b[i, j, k, 2] - arr_b[i, j, k - 1, 2]) : FT(0.0)
                    arr_e[i, j, k, 1] += half_a * (db_y_z - db_z_y)
                    arr_e[i, j, k, 2] += half_a * (db_z_x - db_x_z)
                else
                    arr_e[i, j, k, 1] += half_a * db_y_z
                    arr_e[i, j, k, 2] += -half_a * db_x_z
                end
                arr_e[i, j, k, 3] += half_a * (db_x_y - db_y_x)
            end
        end
    end
end

function LP._gpu_add_curl_upwind_E!(
        E_mf::AMReX.JlMultiFab, cB::AMReX.JlMultiFab, cs_mf::AMReX.JliMultiFab,
        a_up::Float64, is_f2d::Bool, use_body::Bool,
    )::Nothing
    _with_ext_stream(; sync_on_exit = true) do
        d_e = _get_desc(E_mf)
        d_b = _get_desc(cB)
        d_cs = _get_desc(cs_mf)
        backend = KA.get_backend(d_e.entries)
        mx = Int(d_e.max_valid_dims[1]); my = Int(d_e.max_valid_dims[2]); mz = Int(d_e.max_valid_dims[3])
        _launch_3d!(
            _add_curl_upwind_E_kernel!, backend, mx, my, mz, d_e.n_fabs,
            d_e, d_b, d_cs, _FT(a_up), is_f2d, use_body, mx, my, mz, d_e.n_fabs,
        )
    end
    return nothing
end

function LP._gpu_solve_hyp_divB!(sim::LP.ImplicitPICSimulation, dt::Float64, time::Float64)::Nothing
    dt <= 0.0 && return nothing
    grid = sim.grid
    decay = 1.0 - clamp(sim.solver_cfg.hyp_decay, 0.0, 1.0)
    is_fake_2d = grid.is_fake_2d
    _with_ext_stream(; sync_on_exit = true) do
        backend = _grid_backend(grid)
        for lev in 0:(LP.n_levels(grid) - 1)
            dx = LP.cell_size(grid, lev)
            inv_dx = LP.inv_cell_size(grid, lev)
            ch = 0.8 * min(dx[1], dx[2]) / dt
            coef = -dt * ch * ch
            cB = sim.center_B[lev + 1]
            cDivB = sim.center_div_E[lev + 1]
            cPhi = sim.center_hyp_phi[lev + 1]

            LP.div_center_to_center!(cB, cDivB, inv_dx; is_fake_2d = is_fake_2d)
            d_phi = _get_desc(cPhi); d_db = _get_desc(cDivB); d_b = _get_desc(cB)
            mx = Int(d_phi.max_valid_dims[1]); my = Int(d_phi.max_valid_dims[2]); mz = Int(d_phi.max_valid_dims[3])
            _launch_3d!(
                _hyp_update_phi_kernel!, backend, mx, my, mz, d_phi.n_fabs,
                d_phi, d_db, _FT(coef), _FT(decay), mx, my, mz, d_phi.n_fabs,
            )
            LP.apply_pe_zero_gradient_bc!(grid, lev, cPhi)
            _launch_3d!(
                _hyp_correct_B_kernel!, backend, mx, my, mz, d_b.n_fabs,
                d_b, d_phi, _FT(0.5 * dt * inv_dx[1]), _FT(0.5 * dt * inv_dx[2]), _FT(0.5 * dt * inv_dx[3]),
                is_fake_2d, mx, my, mz, d_b.n_fabs,
            )
            LP._apply_sim_center_B_bc!(sim, lev, cB; time = time)
            LP.average_center_to_node!(cB, sim.node_B[lev + 1]; is_fake_2d = is_fake_2d)
            LP._apply_sim_node_B_bc!(sim, lev, sim.node_B[lev + 1]; time = time)
        end
    end
    return nothing
end

@kernel function _implicit_umax_pass1_kernel!(
        d_m, d_ns, @Const(use_body::Bool), @Const(vac_rho::Float64),
        @Const(relativistic::Bool), @Const(umax_cap::Float64),
        buf, @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    )
    gid = @index(Group, Linear)
    lid = @index(Local, Linear)
    smem = @localmem Float64 (256,)
    um_loc = 0.0
    total = mx * my * mz * nf
    lin = (gid - 1) * 256 + lid
    stride = _RED_MAX_GROUPS * 256
    @inbounds while lin <= total
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        em = d_m[fab_idx]
        en = d_ns[fab_idx]
        if tx0 < Int(em.valid_dims[1]) && ty0 < Int(em.valid_dims[2]) && tz0 < Int(em.valid_dims[3])
            i = Int(em.valid_lo[1]) + tx0
            j = Int(em.valid_lo[2]) + ty0
            k = Int(em.valid_lo[3]) + tz0
            if !(use_body && Bit.is_body(en.arr[i, j, k, 1]))
                arr = em.arr
                rho = abs(Float64(arr[i, j, k, LP.iRho_]))
                if rho > vac_rho
                    inv_r = 1.0 / rho
                    ux = Float64(arr[i, j, k, LP.iMx_]) * inv_r
                    uy = Float64(arr[i, j, k, LP.iMy_]) * inv_r
                    uz = Float64(arr[i, j, k, LP.iMz_]) * inv_r
                    vth = sqrt(max(0.0, Float64(arr[i, j, k, LP.iPxx_] + arr[i, j, k, LP.iPyy_] + arr[i, j, k, LP.iPzz_]) * inv_r / 3.0))
                    um = sqrt(ux * ux + uy * uy + uz * uz) + 3.0 * vth
                    relativistic && (um = min(um, 1.0))
                    umax_cap > 0.0 && (um = min(um, umax_cap))
                    um > um_loc && (um_loc = um)
                end
            end
        end
        lin += stride
    end
    @inbounds smem[lid] = um_loc
    @synchronize()
    s = 128
    @inbounds while s >= 1
        if lid <= s
            other = smem[lid + s]
            other > smem[lid] && (smem[lid] = other)
        end
        @synchronize()
        s >>= 1
    end
    @inbounds if lid == 1
        buf[gid] = smem[1]
    end
end

@kernel function _red_max_slot1_pass2_kernel!(buf, @Const(ngroups::Int))
    lid = @index(Local, Linear)
    smem = @localmem Float64 (256,)
    mv = 0.0
    idx = lid
    @inbounds while idx <= ngroups
        val = buf[idx]
        val > mv && (mv = val)
        idx += 256
    end
    @inbounds smem[lid] = mv
    @synchronize()
    s = 128
    @inbounds while s >= 1
        if lid <= s
            other = smem[lid + s]
            other > smem[lid] && (smem[lid] = other)
        end
        @synchronize()
        s >>= 1
    end
    @inbounds if lid == 1
        buf[1] = smem[1]
    end
end

function LP._gpu_calc_implicit_dt(sim::LP.ImplicitPICSimulation, prev_dt::Float64 = 0.0)::Float64
    grid = sim.grid
    cfg = sim.solver_cfg
    use_body = grid.config.use_body
    vac_rho = max(0.0, cfg.vacuum_density)
    relativistic = cfg.relativistic
    umax_cap = cfg.umax_cap
    is_mpi = AMReX.parallel_nprocs() > 1
    dt_min = Inf
    _with_ext_stream(; sync_on_exit = true) do
        backend = _grid_backend(grid)
        sc = _get_red_scratch(backend)
        for lev in 0:(LP.n_levels(grid) - 1)
            dx = LP.cell_size(grid, lev)
            dx_min = grid.is_fake_2d ? min(dx[1], dx[2]) : min(dx[1], dx[2], dx[3])
            if cfg.fixed_umax > 0.0
                u_max = cfg.fixed_umax
            else
                u_loc = 0.0
                d_ns = _get_desc(grid.node_status[lev + 1])
                for s in 1:length(sim.species)
                    d_m = _get_desc(sim.node_plasma[s][lev + 1])
                    mx = Int(d_m.max_valid_dims[1]); my = Int(d_m.max_valid_dims[2]); mz = Int(d_m.max_valid_dims[3])
                    total = mx * my * mz * d_m.n_fabs
                    if total > 0
                        ngroups = min(_RED_MAX_GROUPS, max(1, cld(total, 256)))
                        _implicit_umax_pass1_kernel!(backend, 256)(
                            d_m.entries, d_ns.entries, use_body, vac_rho, relativistic, umax_cap,
                            sc.d_buf, mx, my, mz, d_m.n_fabs; ndrange = ngroups * 256,
                        )
                        _red_max_slot1_pass2_kernel!(backend, 256)(sc.d_buf, ngroups; ndrange = 256)
                        AMReX.sync_julia_stream!()
                        copyto!(sc.h_buf, 1, sc.d_buf, 1, 1)
                        sc.h_buf[1] > u_loc && (u_loc = sc.h_buf[1])
                    end
                end
                u_max = is_mpi ? Float64(AMReX.parallel_reduce_max_real(u_loc)) : u_loc
            end
            if u_max > 1.0e-12
                dt_min = min(dt_min, cfg.cfl * dx_min / u_max)
            end
        end
    end
    dt_glob = is_mpi ? Float64(AMReX.parallel_reduce_min_real(dt_min)) : dt_min
    dt_out = isfinite(dt_glob) ? dt_glob : 0.05
    if prev_dt > 0.0 && cfg.dt_growth_max > 0.0
        dt_out = min(dt_out, cfg.dt_growth_max * prev_dt)
    end
    return dt_out
end

# ---------------------------------------------------------------------------
# GL-ECSIM Energy-Conserving div(E) Cleaning (GMRES & AMReX GPU MLMG)
# ---------------------------------------------------------------------------

@kernel function _deposit_divE_charge_chi_kernel!(
        rho_arr::AMReX.OffsetDeviceArray4{FT},
        chi_arr::AMReX.OffsetDeviceArray4{FT},
        idcpu, px, py, pz, qp, @Const(np::Int),
        @Const(qom::FT), @Const(plo::NTuple{3, FT}),
        @Const(inv_dx::NTuple{3, FT}), @Const(inv_vol::FT), @Const(is_fake_2d::Bool),
    ) where {FT <: AbstractFloat}
    p = @index(Global, Linear)
    @inbounds if p <= np
        if AMReX.is_valid_idcpu(idcpu[p])
            xp = px[p]; yp = py[p]; zp = is_fake_2d ? zero(FT) : pz[p]
            q = qp[p] * inv_vol
            chi_p = qom * q
            (i0, j0, k0), _, weights = LP.find_node_interpolation_cic(
                xp, yp, zp, plo, inv_dx, is_fake_2d,
            )
            w_lo, w_hi = weights
            w000, w100, w010, w110 = w_lo
            _atomic_add_od4!(rho_arr, i0, j0, k0, 1, w000 * q)
            _atomic_add_od4!(rho_arr, i0 + 1, j0, k0, 1, w100 * q)
            _atomic_add_od4!(rho_arr, i0, j0 + 1, k0, 1, w010 * q)
            _atomic_add_od4!(rho_arr, i0 + 1, j0 + 1, k0, 1, w110 * q)

            _atomic_add_od4!(chi_arr, i0, j0, k0, 1, w000 * chi_p)
            _atomic_add_od4!(chi_arr, i0 + 1, j0, k0, 1, w100 * chi_p)
            _atomic_add_od4!(chi_arr, i0, j0 + 1, k0, 1, w010 * chi_p)
            _atomic_add_od4!(chi_arr, i0 + 1, j0 + 1, k0, 1, w110 * chi_p)

            if !is_fake_2d
                w001, w101, w011, w111 = w_hi
                k1 = k0 + 1
                _atomic_add_od4!(rho_arr, i0, j0, k1, 1, w001 * q)
                _atomic_add_od4!(rho_arr, i0 + 1, j0, k1, 1, w101 * q)
                _atomic_add_od4!(rho_arr, i0, j0 + 1, k1, 1, w011 * q)
                _atomic_add_od4!(rho_arr, i0 + 1, j0 + 1, k1, 1, w111 * q)

                _atomic_add_od4!(chi_arr, i0, j0, k1, 1, w001 * chi_p)
                _atomic_add_od4!(chi_arr, i0 + 1, j0, k1, 1, w101 * chi_p)
                _atomic_add_od4!(chi_arr, i0, j0 + 1, k1, 1, w011 * chi_p)
                _atomic_add_od4!(chi_arr, i0 + 1, j0 + 1, k1, 1, w111 * chi_p)
            end
        end
    end
end

@kernel function _mask_chi_collar_kernel!(
        d_chi, @Const(plo::NTuple{3, Float64}), @Const(dx::NTuple{3, Float64}), @Const(z_mid::Float64),
        @Const(bcenter::NTuple{3, Float64}), @Const(is_fake_2d::Bool),
        @Const(bc::LP.BodyCollarConfig), @Const(mask_thresh::Float64),
        @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    )
    lin = @index(Global, Linear)
    if lin <= mx * my * mz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        chi_arr = @inbounds d_chi[fab_idx].arr
        dims = size(chi_arr.data)
        if tx0 < dims[1] && ty0 < dims[2] && tz0 < dims[3]
            i = Int(chi_arr.lo[1]) + tx0
            j = Int(chi_arr.lo[2]) + ty0
            k = Int(chi_arr.lo[3]) + tz0
            xn = plo[1] + i * dx[1]
            yn = plo[2] + j * dx[2]
            zn = is_fake_2d ? z_mid : (plo[3] + k * dx[3])
            w = LP._collar_divE_mask(xn, yn, zn, bcenter, is_fake_2d, bc, mask_thresh)
            @inbounds chi_arr[i, j, k, 1] *= oftype(chi_arr[i, j, k, 1], w)
        end
    end
end

@kernel function _zero_divE_outer_normal_kernel!(
        d_g, @Const(dlo_n::NTuple{3, Int}), @Const(dhi_n::NTuple{3, Int}),
        @Const(outer_ax::NTuple{3, Bool}),
        @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    )
    lin = @index(Global, Linear)
    if lin <= mx * my * mz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        g_arr = @inbounds d_g[fab_idx].arr
        dims = size(g_arr.data)
        if tx0 < dims[1] && ty0 < dims[2] && tz0 < dims[3]
            i = Int(g_arr.lo[1]) + tx0
            j = Int(g_arr.lo[2]) + ty0
            k = Int(g_arr.lo[3]) + tz0
            z0 = zero(eltype(g_arr))
            @inbounds begin
                if outer_ax[1] && (i <= dlo_n[1] + 1 || i >= dhi_n[1] - 1)
                    g_arr[i, j, k, 1] = z0
                end
                if outer_ax[2] && (j <= dlo_n[2] + 1 || j >= dhi_n[2] - 1)
                    g_arr[i, j, k, 2] = z0
                end
                if outer_ax[3] && (k <= dlo_n[3] + 1 || k >= dhi_n[3] - 1)
                    g_arr[i, j, k, 3] = z0
                end
            end
        end
    end
end

function _gpu_zero_divE_outer_normal!(gphi_mf, grid::LP.PICGrid, lev::Int, backend)
    lev == 0 || return nothing
    outer_ax = LP._divE_outer_axes_active(grid)
    (outer_ax[1] || outer_ax[2] || outer_ax[3]) || return nothing
    rx_c, ry_c, rz_c = grid.domain_bounds[1]
    dlo_n = (first(rx_c), first(ry_c), first(rz_c))
    dhi_n = (last(rx_c) + 1, last(ry_c) + 1, last(rz_c) + 1)
    d_g, fdims = _get_desc_and_fabdims(gphi_mf)
    mx = Int(fdims[1]); my = Int(fdims[2]); mz = Int(fdims[3])
    _launch_3d!(
        _zero_divE_outer_normal_kernel!, backend, mx, my, mz, d_g.n_fabs,
        d_g, dlo_n, dhi_n, outer_ax, mx, my, mz, d_g.n_fabs,
    )
    return nothing
end

function _gpu_deposit_divE_charge_and_chi!(sim::LP.ImplicitPICSimulation, backend)::Float64
    grid = sim.grid
    nlev = LP.n_levels(grid)
    is_fake_2d = grid.is_fake_2d
    use_sign_shift = sim.solver_cfg.divE_shift_mode === :sign

    for lev in 0:(nlev - 1)
        AMReX.set_val!(sim.node_net_charge[lev + 1], 0.0)
        AMReX.set_val!(sim.node_chi[lev + 1], 0.0)
    end

    for sp in sim.species
        sp.config.is_neutral && continue
        shift_coef = use_sign_shift ? Float64(sp.qom_sign) : sp.qom
        for lev in 0:(nlev - 1)
            plo = LP.prob_lo(grid, lev)
            inv_dx = LP.inv_cell_size(grid, lev)
            inv_vol = LP.inv_cell_volume(grid, lev)
            rho_mf = sim.node_net_charge[lev + 1]
            chi_mf = sim.node_chi[lev + 1]

            AMReX.each_fab(rho_mf; tiling = false) do mfi, _, _
                gidx = Int(AMReX.grid_index(mfi))
                tidx = Int(AMReX.local_tile_index(mfi))
                np = Int(AMReX.tile_num_particles(sp.pc, Int32(lev), Int32(gidx), Int32(tidx)))
                np == 0 && return nothing
                rho_arr = AMReX.device_array4(rho_mf, mfi)
                chi_arr = AMReX.device_array4(chi_mf, mfi)
                soa = AMReX.device_soa_views(sp.pc, lev, gidx, tidx, Val(1), Val(0))
                _deposit_divE_charge_chi_kernel!(backend, 256)(
                    rho_arr, chi_arr, soa.idcpu, soa.px, soa.py, soa.pz, soa.real[1], np,
                    _FT(shift_coef), _FT.(plo), _FT.(inv_dx), _FT(inv_vol), is_fake_2d; ndrange = np,
                )
            end
        end
    end

    bc_div = sim.body_collar
    mask_collar = LP._has_active_collar(bc_div) && bc_div.mask_divE
    mask_thresh = mask_collar ? bc_div.mask_divE_threshold : 1.0
    bc_val_div = mask_collar ? bc_div : LP.BodyCollarConfig()
    bcenter = grid.config.body_center

    chi_max = 0.0
    for lev in 0:(nlev - 1)
        geom = LP.geometry(grid, lev)
        for mf in (sim.node_net_charge[lev + 1], sim.node_chi[lev + 1])
            LP.fold_wall_ghost_nodes!(grid, lev, mf, sim.part_bc)
            AMReX.sum_boundary!(mf, geom)
            AMReX.fill_boundary!(mf, geom)
            LP.apply_fake2d_k_clamp!(mf, is_fake_2d)
        end
        if mask_collar
            plo = LP.prob_lo(grid, lev)
            dx = LP.cell_size(grid, lev)
            z_mid = plo[3]
            d_chi, fdims = _get_desc_and_fabdims(sim.node_chi[lev + 1])
            mx = Int(fdims[1]); my = Int(fdims[2]); mz = Int(fdims[3])
            _launch_3d!(
                _mask_chi_collar_kernel!, backend, mx, my, mz, d_chi.n_fabs,
                d_chi, plo, dx, z_mid, bcenter, is_fake_2d, bc_val_div, mask_thresh,
                mx, my, mz, d_chi.n_fabs,
            )
        end
        chi_max = max(chi_max, AMReX.norm0(sim.node_chi[lev + 1], Int32(0), Int32(0)))
    end
    return chi_max
end

@kernel function _shift_particles_divE_kernel!(
        gphi_arr::AMReX.OffsetDeviceArray4{FT},
        idcpu, px, py, pz, @Const(np::Int),
        @Const(shift_coef::FT), @Const(plo::NTuple{3, FT}), @Const(phi::NTuple{3, FT}),
        @Const(dx::NTuple{3, FT}), @Const(inv_dx::NTuple{3, FT}), @Const(max_shift::FT),
        @Const(lev::Int), @Const(dlo::NTuple{3, Int}), @Const(dhi::NTuple{3, Int}),
        @Const(outer_ax::NTuple{3, Bool}),
        @Const(is_fake_2d::Bool), @Const(is_per::NTuple{3, Bool}),
        @Const(use_body::Bool), @Const(bcenter::NTuple{3, FT}), @Const(brad2::FT),
        @Const(bshape::BS), @Const(bblo::NTuple{3, FT}), @Const(bbhi::NTuple{3, FT}),
        @Const(mask_collar::Bool), @Const(mask_thresh::Float64),
        @Const(bcenter64::NTuple{3, Float64}), @Const(bc::LP.BodyCollarConfig),
    ) where {FT <: AbstractFloat, BS <: Union{Nothing, LP.AbstractGeoShape}}
    p = @index(Global, Linear)
    @inbounds if p <= np
        if AMReX.is_valid_idcpu(idcpu[p])
            z0 = zero(FT)
            xp = px[p]; yp = py[p]; zp = is_fake_2d ? z0 : pz[p]
            m_p = one(FT)
            skip_collar = false
            if mask_collar
                m_f = LP._collar_divE_mask(Float64(xp), Float64(yp), Float64(zp), bcenter64, is_fake_2d, bc, mask_thresh)
                m_p = FT(m_f)
                skip_collar = (m_f == 0.0)
            end
            if !skip_collar
                (i0, j0, k0), _, weights = LP.find_node_interpolation_cic(
                    xp, yp, zp, plo, inv_dx, is_fake_2d,
                )
                gx, gy, gz = LP.interpolate_node_vector_cic(gphi_arr, i0, j0, k0, weights, is_fake_2d)
                sx = -shift_coef * m_p * gx
                sy = -shift_coef * m_p * gy
                sz = is_fake_2d ? z0 : (-shift_coef * m_p * gz)

                if lev == 0
                    !is_per[1] && (i0 <= dlo[1] || i0 + 1 >= dhi[1]) && (sx = z0)
                    !is_per[2] && (j0 <= dlo[2] || j0 + 1 >= dhi[2]) && (sy = z0)
                    !is_fake_2d && !is_per[3] && (k0 <= dlo[3] || k0 + 1 >= dhi[3]) && (sz = z0)
                end

                r_max = max(abs(sx) * inv_dx[1], abs(sy) * inv_dx[2], is_fake_2d ? z0 : abs(sz) * inv_dx[3])
                if r_max > max_shift
                    sc = max_shift / r_max
                    sx *= sc
                    sy *= sc
                    sz *= sc
                end

                x_new, y_new, z_new = LP._wrap_or_clamp_pos(
                    xp + sx, yp + sy, is_fake_2d ? zp : (zp + sz),
                    plo, phi, is_per, is_fake_2d,
                )
                if lev == 0
                    if outer_ax[1]
                        x_lo_g = plo[1] + dx[1]
                        x_hi_g = phi[1] - dx[1]
                        (xp >= x_lo_g && x_new < x_lo_g) && (x_new = x_lo_g)
                        (xp <= x_hi_g && x_new > x_hi_g) && (x_new = x_hi_g)
                    end
                    if outer_ax[2]
                        y_lo_g = plo[2] + dx[2]
                        y_hi_g = phi[2] - dx[2]
                        (yp >= y_lo_g && y_new < y_lo_g) && (y_new = y_lo_g)
                        (yp <= y_hi_g && y_new > y_hi_g) && (y_new = y_hi_g)
                    end
                    if outer_ax[3]
                        z_lo_g = plo[3] + dx[3]
                        z_hi_g = phi[3] - dx[3]
                        (zp >= z_lo_g && z_new < z_lo_g) && (z_new = z_lo_g)
                        (zp <= z_hi_g && z_new > z_hi_g) && (z_new = z_hi_g)
                    end
                end

                keep = true
                if use_body
                    keep, x_new, y_new, z_new = LP._divE_project_shift_body(
                        xp, yp, zp, x_new, y_new, z_new, sx, sy, sz,
                        bcenter, brad2, bshape, bblo, bbhi, plo, phi, is_per, is_fake_2d,
                    )
                end
                if keep && mask_collar && LP._collar_weight_at(
                        Float64(x_new), Float64(y_new), Float64(z_new), bcenter64, is_fake_2d, bc,
                    ) >= mask_thresh
                    rx_p = xp - bcenter[1]
                    ry_p = yp - bcenter[2]
                    rz_p = is_fake_2d ? z0 : (zp - bcenter[3])
                    r_p = sqrt(rx_p * rx_p + ry_p * ry_p + rz_p * rz_p)
                    if r_p > FT(1.0e-15)
                        inv_rp = one(FT) / r_p
                        nx = rx_p * inv_rp
                        ny = ry_p * inv_rp
                        nz = is_fake_2d ? z0 : rz_p * inv_rp
                        sn = sx * nx + sy * ny + sz * nz
                        if sn < z0
                            x_t, y_t, z_t = LP._wrap_or_clamp_pos(
                                xp + (sx - sn * nx), yp + (sy - sn * ny),
                                is_fake_2d ? zp : (zp + (sz - sn * nz)),
                                plo, phi, is_per, is_fake_2d,
                            )
                            if LP._collar_weight_at(
                                    Float64(x_t), Float64(y_t), Float64(z_t), bcenter64, is_fake_2d, bc,
                                ) >= mask_thresh
                                keep = false
                            else
                                x_new = x_t; y_new = y_t; z_new = z_t
                            end
                        else
                            keep = false
                        end
                    else
                        keep = false
                    end
                end

                if keep
                    px[p] = x_new
                    py[p] = y_new
                    if !is_fake_2d
                        pz[p] = z_new
                    end
                end
            end
        end
    end
end

function _gpu_shift_particles_divE!(
        sp::LP.PicParticles, grid::LP.PICGrid, node_grad_phi,
        shift_mode::Symbol, max_shift::Float64, backend;
        body_collar::Union{Nothing, LP.BodyCollarConfig} = nothing,
    )
    sp.config.is_neutral && return nothing
    nlev = LP.n_levels(grid)
    shift_coef = shift_mode === :sign ? Float64(sp.qom_sign) : sp.qom
    is_fake_2d = grid.is_fake_2d
    is_per = grid.config.is_periodic
    use_body = grid.config.use_body
    bcenter = grid.config.body_center
    body_radius = grid.config.body_radius
    brad2 = body_radius^2
    bblo = grid.body_aabb_lo
    bbhi = grid.body_aabb_hi
    bshape_dev = use_body ? _adapt_body_shape(backend, grid.body_shape_eff) : nothing
    mask_collar = LP._has_active_collar(body_collar) && body_collar.mask_divE
    mask_thresh = mask_collar ? body_collar.mask_divE_threshold : 1.0
    bc_val = mask_collar ? body_collar : LP.BodyCollarConfig()
    drx, dry, drz = grid.domain_bounds[1]
    dlo = (first(drx), first(dry), first(drz))
    dhi = (last(drx) + 1, last(dry) + 1, last(drz) + 1)
    outer_ax = LP._divE_outer_axes_active(grid)

    for lev in 0:(nlev - 1)
        plo = LP.prob_lo(grid, lev)
        phi = LP.prob_hi(grid, lev)
        dx = LP.cell_size(grid, lev)
        inv_dx = LP.inv_cell_size(grid, lev)
        gphi_mf = node_grad_phi[lev + 1]

        AMReX.each_fab(gphi_mf; tiling = false) do mfi, _, _
            gidx = Int(AMReX.grid_index(mfi))
            tidx = Int(AMReX.local_tile_index(mfi))
            np = Int(AMReX.tile_num_particles(sp.pc, Int32(lev), Int32(gidx), Int32(tidx)))
            np == 0 && return nothing
            gphi_arr = AMReX.device_array4(gphi_mf, mfi)
            soa = AMReX.device_soa_views(sp.pc, lev, gidx, tidx, Val(0), Val(0))
            _shift_particles_divE_kernel!(backend, 256)(
                gphi_arr, soa.idcpu, soa.px, soa.py, soa.pz, np,
                _FT(shift_coef), _FT.(plo), _FT.(phi), _FT.(dx), _FT.(inv_dx), _FT(max_shift),
                lev, dlo, dhi, outer_ax,
                is_fake_2d, is_per, use_body, _FT.(bcenter), _FT(brad2),
                bshape_dev, _FT.(bblo), _FT.(bbhi),
                mask_collar, mask_thresh, bcenter, bc_val; ndrange = np,
            )
        end
    end
    AMReX.redistribute!(sp.pc)
    return nothing
end

@kernel function _weight_grad_phi_kernel!(
        d_g, d_chi, @Const(chi_floor::FT),
        @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    ) where {FT <: AbstractFloat}
    lin = @index(Global, Linear)
    if lin <= mx * my * mz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        g_arr = @inbounds d_g[fab_idx].arr
        chi_arr = @inbounds d_chi[fab_idx].arr
        dims = size(g_arr.data)
        if tx0 < dims[1] && ty0 < dims[2] && tz0 < dims[3]
            i = Int(g_arr.lo[1]) + tx0
            j = Int(g_arr.lo[2]) + ty0
            k = Int(g_arr.lo[3]) + tz0
            fpi = FT(LP.fourPI)
            @inbounds begin
                w = fpi * max(chi_arr[i, j, k, 1], chi_floor)
                g_arr[i, j, k, 1] *= w
                g_arr[i, j, k, 2] *= w
                g_arr[i, j, k, 3] *= w
            end
        end
    end
end

@kernel function _divE_rhs_kernel!(
        d_r, d_de, d_cs, @Const(exclude_body::Bool),
        @Const(is_lev0_outer::Bool), @Const(dlo_c::NTuple{3, Int}), @Const(dhi_c::NTuple{3, Int}),
        @Const(outer_ax::NTuple{3, Bool}),
        @Const(mask_collar::Bool), @Const(mask_thresh::Float64),
        @Const(plo::NTuple{3, Float64}), @Const(dx::NTuple{3, Float64}), @Const(z_mid::Float64),
        @Const(bcenter::NTuple{3, Float64}), @Const(is_fake_2d::Bool), @Const(bc::LP.BodyCollarConfig),
        @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    )
    lin = @index(Global, Linear)
    if lin <= mx * my * mz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        er = @inbounds d_r[fab_idx]
        if tx0 < Int(er.valid_dims[1]) && ty0 < Int(er.valid_dims[2]) && tz0 < Int(er.valid_dims[3])
            i = Int(er.valid_lo[1]) + tx0
            j = Int(er.valid_lo[2]) + ty0
            k = Int(er.valid_lo[3]) + tz0
            r_arr = er.arr
            zero_cell = @inbounds (exclude_body && Bit.is_body(d_cs[fab_idx].arr[i, j, k, 1])) ||
                (is_lev0_outer && LP._is_divE_outer_zero_cell(i, j, k, dlo_c, dhi_c, outer_ax))
            m_c = 1.0
            if !zero_cell && mask_collar
                xc = plo[1] + (i + 0.5) * dx[1]
                yc = plo[2] + (j + 0.5) * dx[2]
                zc = is_fake_2d ? z_mid : (plo[3] + (k + 0.5) * dx[3])
                m_c = LP._collar_divE_mask(xc, yc, zc, bcenter, is_fake_2d, bc, mask_thresh)
            end
            @inbounds if zero_cell || m_c == 0.0
                r_arr[i, j, k, 1] = zero(eltype(r_arr))
            else
                de_arr = @inbounds d_de[fab_idx].arr
                fpi = oftype(r_arr[i, j, k, 1], LP.fourPI)
                r_arr[i, j, k, 1] = oftype(r_arr[i, j, k, 1], m_c) * (fpi * r_arr[i, j, k, 1] - de_arr[i, j, k, 1])
            end
        end
    end
end

@kernel function _pack_divE_rhs_and_act_kernel!(
        b_vec, d_act, @Const(d_r), @Const(d_fab), @Const(d_i), @Const(d_j), @Const(d_k),
        @Const(offset::Int), @Const(cnt::Int),
        @Const(is_lev0_outer::Bool), @Const(dlo_c::NTuple{3, Int}), @Const(dhi_c::NTuple{3, Int}),
        @Const(outer_ax::NTuple{3, Bool}),
        @Const(mask_collar::Bool), @Const(mask_thresh::Float64),
        @Const(plo::NTuple{3, Float64}), @Const(dx::NTuple{3, Float64}), @Const(z_mid::Float64),
        @Const(bcenter::NTuple{3, Float64}), @Const(is_fake_2d::Bool), @Const(bc::LP.BodyCollarConfig),
    )
    m = @index(Global, Linear)
    @inbounds if m <= cnt
        i = Int(d_i[m]); j = Int(d_j[m]); k = Int(d_k[m])
        idx = offset + m
        b_vec[idx] = Float64(d_r[Int(d_fab[m])].arr[i, j, k, 1])
        is_act = !(is_lev0_outer && LP._is_divE_outer_zero_cell(i, j, k, dlo_c, dhi_c, outer_ax))
        if is_act && mask_collar
            xc = plo[1] + (i + 0.5) * dx[1]
            yc = plo[2] + (j + 0.5) * dx[2]
            zc = is_fake_2d ? z_mid : (plo[3] + (k + 0.5) * dx[3])
            is_act = LP._collar_divE_mask(xc, yc, zc, bcenter, is_fake_2d, bc, mask_thresh) > 0.0
        end
        d_act[idx] = is_act ? 1.0 : 0.0
    end
end

@kernel function _apply_divE_outer_identity_kernel!(
        ydata, @Const(xdata), @Const(d_i), @Const(d_j), @Const(d_k),
        @Const(offset::Int), @Const(cnt::Int),
        @Const(dlo_c::NTuple{3, Int}), @Const(dhi_c::NTuple{3, Int}), @Const(outer_ax::NTuple{3, Bool}),
    )
    m = @index(Global, Linear)
    @inbounds if m <= cnt
        i = Int(d_i[m]); j = Int(d_j[m]); k = Int(d_k[m])
        if LP._is_divE_outer_zero_cell(i, j, k, dlo_c, dhi_c, outer_ax)
            idx = offset + m
            ydata[idx] = xdata[idx]
        end
    end
end

@kernel function _sub_scalar_kernel!(
        d_r, d_cs, @Const(val::FT), @Const(exclude_body::Bool),
        @Const(is_lev0_outer::Bool), @Const(dlo_c::NTuple{3, Int}), @Const(dhi_c::NTuple{3, Int}),
        @Const(outer_ax::NTuple{3, Bool}),
        @Const(mask_collar::Bool), @Const(mask_thresh::Float64),
        @Const(plo::NTuple{3, Float64}), @Const(dx::NTuple{3, Float64}), @Const(z_mid::Float64),
        @Const(bcenter::NTuple{3, Float64}), @Const(is_fake_2d::Bool), @Const(bc::LP.BodyCollarConfig),
        @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    ) where {FT <: AbstractFloat}
    lin = @index(Global, Linear)
    if lin <= mx * my * mz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        er = @inbounds d_r[fab_idx]
        if tx0 < Int(er.valid_dims[1]) && ty0 < Int(er.valid_dims[2]) && tz0 < Int(er.valid_dims[3])
            i = Int(er.valid_lo[1]) + tx0
            j = Int(er.valid_lo[2]) + ty0
            k = Int(er.valid_lo[3]) + tz0
            r_arr = er.arr
            zero_cell = @inbounds (exclude_body && Bit.is_body(d_cs[fab_idx].arr[i, j, k, 1])) ||
                (is_lev0_outer && LP._is_divE_outer_zero_cell(i, j, k, dlo_c, dhi_c, outer_ax))
            if zero_cell
                @inbounds r_arr[i, j, k, 1] = zero(FT)
            elseif mask_collar
                xc = plo[1] + (i + 0.5) * dx[1]
                yc = plo[2] + (j + 0.5) * dx[2]
                zc = is_fake_2d ? z_mid : (plo[3] + (k + 0.5) * dx[3])
                if LP._collar_divE_mask(xc, yc, zc, bcenter, is_fake_2d, bc, mask_thresh) == 0.0
                    @inbounds r_arr[i, j, k, 1] = zero(FT)
                else
                    @inbounds r_arr[i, j, k, 1] -= val
                end
            else
                @inbounds r_arr[i, j, k, 1] -= val
            end
        end
    end
end

@kernel function _mlmg_face_b_kernel!(
        d_f, d_chi, @Const(axis::Int), @Const(chi_floor::FT), @Const(is_fake_2d::Bool),
        @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    ) where {FT <: AbstractFloat}
    lin = @index(Global, Linear)
    if lin <= mx * my * mz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        ef = @inbounds d_f[fab_idx]
        if tx0 < Int(ef.valid_dims[1]) && ty0 < Int(ef.valid_dims[2]) && tz0 < Int(ef.valid_dims[3])
            i = Int(ef.valid_lo[1]) + tx0
            j = Int(ef.valid_lo[2]) + ty0
            k = Int(ef.valid_lo[3]) + tz0
            f_arr = ef.arr
            chi_arr = @inbounds d_chi[fab_idx].arr
            fpi_half = FT(LP.fourPI * 0.5)
            fpi_qtr = FT(LP.fourPI * 0.25)
            @inbounds if axis == 1
                if is_fake_2d
                    c1 = max(chi_arr[i, j, 0, 1], chi_floor)
                    c2 = max(chi_arr[i, j + 1, 0, 1], chi_floor)
                    f_arr[i, j, k, 1] = fpi_half * (c1 + c2)
                else
                    c1 = max(chi_arr[i, j, k, 1], chi_floor)
                    c2 = max(chi_arr[i, j + 1, k, 1], chi_floor)
                    c3 = max(chi_arr[i, j, k + 1, 1], chi_floor)
                    c4 = max(chi_arr[i, j + 1, k + 1, 1], chi_floor)
                    f_arr[i, j, k, 1] = fpi_qtr * (c1 + c2 + c3 + c4)
                end
            elseif axis == 2
                if is_fake_2d
                    c1 = max(chi_arr[i, j, 0, 1], chi_floor)
                    c2 = max(chi_arr[i + 1, j, 0, 1], chi_floor)
                    f_arr[i, j, k, 1] = fpi_half * (c1 + c2)
                else
                    c1 = max(chi_arr[i, j, k, 1], chi_floor)
                    c2 = max(chi_arr[i + 1, j, k, 1], chi_floor)
                    c3 = max(chi_arr[i, j, k + 1, 1], chi_floor)
                    c4 = max(chi_arr[i + 1, j, k + 1, 1], chi_floor)
                    f_arr[i, j, k, 1] = fpi_qtr * (c1 + c2 + c3 + c4)
                end
            else
                c1 = max(chi_arr[i, j, k, 1], chi_floor)
                c2 = max(chi_arr[i + 1, j, k, 1], chi_floor)
                c3 = max(chi_arr[i, j + 1, k, 1], chi_floor)
                c4 = max(chi_arr[i + 1, j + 1, k, 1], chi_floor)
                f_arr[i, j, k, 1] = fpi_qtr * (c1 + c2 + c3 + c4)
            end
        end
    end
end

function _gpu_solve_divE_mlmg!(sim::LP.ImplicitPICSimulation, backend)
    grid = sim.grid
    cfg = sim.solver_cfg
    nlev = LP.n_levels(grid)
    is_fake_2d = grid.is_fake_2d
    chi_floor = sim.chi_floor_ref[]
    cache = LP._get_divE_mlmg_cache!(sim)
    op = cache.op
    mlmg = cache.mlmg

    for lev in 0:(nlev - 1)
        chi_mf = sim.node_chi[lev + 1]
        d_chi = _get_desc(chi_mf)
        bfx, bfy, bfz = cache.face_b[lev + 1]

        dfx = _get_desc(bfx)
        _launch_3d!(
            _mlmg_face_b_kernel!, backend, Int(dfx.max_valid_dims[1]), Int(dfx.max_valid_dims[2]), Int(dfx.max_valid_dims[3]), dfx.n_fabs,
            dfx, d_chi, 1, _FT(chi_floor), is_fake_2d,
            Int(dfx.max_valid_dims[1]), Int(dfx.max_valid_dims[2]), Int(dfx.max_valid_dims[3]), dfx.n_fabs,
        )
        dfy = _get_desc(bfy)
        _launch_3d!(
            _mlmg_face_b_kernel!, backend, Int(dfy.max_valid_dims[1]), Int(dfy.max_valid_dims[2]), Int(dfy.max_valid_dims[3]), dfy.n_fabs,
            dfy, d_chi, 2, _FT(chi_floor), is_fake_2d,
            Int(dfy.max_valid_dims[1]), Int(dfy.max_valid_dims[2]), Int(dfy.max_valid_dims[3]), dfy.n_fabs,
        )
        if !is_fake_2d
            dfz = _get_desc(bfz)
            _launch_3d!(
                _mlmg_face_b_kernel!, backend, Int(dfz.max_valid_dims[1]), Int(dfz.max_valid_dims[2]), Int(dfz.max_valid_dims[3]), dfz.n_fabs,
                dfz, d_chi, 3, _FT(chi_floor), is_fake_2d,
                Int(dfz.max_valid_dims[1]), Int(dfz.max_valid_dims[2]), Int(dfz.max_valid_dims[3]), dfz.n_fabs,
            )
        elseif cache.chi_floor != chi_floor
            AMReX.set_val!(bfz, LP.fourPI * chi_floor)
        end

        AMReX.set_b_coeffs!(op, lev, (bfx, bfy, bfz))
        AMReX.set_val!(sim.center_phi[lev + 1], 0.0)
    end
    cache.chi_floor = chi_floor

    divE_tol_eff = _FT === Float32 ? max(cfg.divE_tol, 1.0e-4) : cfg.divE_tol
    AMReX.solve!(mlmg, sim.center_phi, sim.center_divE_rhs; reltol = divE_tol_eff, abstol = 0.0)
    return nothing
end

# ---------------------------------------------------------------------------
# GPU FLEKS-Exact Cell-Centered centerMM div(E) Cleaning
# ---------------------------------------------------------------------------

@kernel function _zero_outer_cell_ghosts_kernel!(
        d_mf, @Const(nc::Int), @Const(is_per::NTuple{3, Bool}),
        @Const(dlo::NTuple{3, Int}), @Const(dhi::NTuple{3, Int}), @Const(max_d::Int),
        @Const(fx::Int), @Const(fy::Int), @Const(fz::Int), @Const(nf::Int),
    )
    lin = @index(Global, Linear)
    if lin <= fx * fy * fz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, fx, fy, fz)
        arr = @inbounds d_mf[fab_idx].arr
        dims = size(arr.data)
        if tx0 < dims[1] && ty0 < dims[2] && tz0 < dims[3]
            i = Int(arr.lo[1]) + tx0
            j = Int(arr.lo[2]) + ty0
            k = Int(arr.lo[3]) + tz0
            out = (!is_per[1] && (i < dlo[1] || i > dhi[1])) ||
                (max_d >= 2 && !is_per[2] && (j < dlo[2] || j > dhi[2])) ||
                (max_d >= 3 && !is_per[3] && (k < dlo[3] || k > dhi[3]))
            if out
                z0 = zero(eltype(arr))
                @inbounds for n in 1:nc
                    arr[i, j, k, n] = z0
                end
            end
        end
    end
end

function _gpu_zero_outer_cell_ghosts!(mf::AMReX.JlMultiFab, grid::LP.PICGrid, lev::Int, backend)
    lev == 0 || return nothing
    all(grid.config.is_periodic) && return nothing
    rx_dom, ry_dom, rz_dom = grid.domain_bounds[1]
    dlo = (first(rx_dom), first(ry_dom), first(rz_dom))
    dhi = (last(rx_dom), last(ry_dom), last(rz_dom))
    max_d = grid.is_fake_2d ? 2 : 3
    nc = Int(AMReX.n_comp(mf))
    d_mf, fdims = _get_desc_and_fabdims(mf)
    fx = Int(fdims[1]); fy = Int(fdims[2]); fz = Int(fdims[3])
    _launch_3d!(
        _zero_outer_cell_ghosts_kernel!, backend, fx, fy, fz, d_mf.n_fabs,
        d_mf, nc, grid.config.is_periodic, dlo, dhi, max_d,
        fx, fy, fz, d_mf.n_fabs,
    )
    return nothing
end

@kernel function _deposit_divE_center_mm_kernel!(
        q_arr::AMReX.OffsetDeviceArray4{FT},
        mm_arr::AMReX.OffsetDeviceArray4{FT},
        idcpu, px, py, pz, qp_vec, @Const(np::Int),
        @Const(shift_abs_fac::FT), @Const(plo::NTuple{3, FT}),
        @Const(dx::NTuple{3, FT}), @Const(inv_dx::NTuple{3, FT}), @Const(inv_vol::FT),
        @Const(is_fake_2d::Bool), @Const(charge_only::Bool),
    ) where {FT <: AbstractFloat}
    p = @index(Global, Linear)
    @inbounds if p <= np && AMReX.is_valid_idcpu(idcpu[p])
        o1 = one(FT)
        xp = px[p]; yp = py[p]; zp = is_fake_2d ? zero(FT) : pz[p]
        qp = qp_vec[p]
        (i0, j0, k0), (fx, fy, fz) = LP._find_cell_cic(xp, yp, zp, plo, inv_dx, is_fake_2d)
        q_v = qp * inv_vol
        wx1 = o1 - fx; wx2 = fx
        wy1 = o1 - fy; wy2 = fy
        if is_fake_2d
            _atomic_add_od4!(q_arr, i0, j0, 0, 1, wx1 * wy1 * q_v)
            _atomic_add_od4!(q_arr, i0, j0 + 1, 0, 1, wx1 * wy2 * q_v)
            _atomic_add_od4!(q_arr, i0 + 1, j0, 0, 1, wx2 * wy1 * q_v)
            _atomic_add_od4!(q_arr, i0 + 1, j0 + 1, 0, 1, wx2 * wy2 * q_v)
            if !charge_only
                xi0 = fx * dx[1]; xi1 = dx[1] - xi0
                eta0 = fy * dx[2]; eta1 = dx[2] - eta0
                wx = (-eta1 * inv_vol, -eta0 * inv_vol, eta1 * inv_vol, eta0 * inv_vol)
                wy = (-xi1 * inv_vol, xi1 * inv_vol, -xi0 * inv_vol, xi0 * inv_vol)
                off2 = (0, 1, 3, 4)
                coef = abs(qp) * shift_abs_fac * inv_vol
                for n1 in 1:4
                    di1 = (n1 - 1) >> 1
                    dj1 = (n1 - 1) & 1
                    ci = i0 + di1; cj = j0 + dj1
                    wx1c = coef * wx[n1]; wy1c = coef * wy[n1]
                    base = 5 - off2[n1]
                    for n2 in 1:4
                        gp = base + off2[n2]
                        _atomic_add_od4!(mm_arr, ci, cj, 0, gp, wx1c * wx[n2] + wy1c * wy[n2])
                    end
                end
            end
        else
            wz1 = o1 - fz; wz2 = fz
            _atomic_add_od4!(q_arr, i0, j0, k0, 1, wx1 * wy1 * wz1 * q_v)
            _atomic_add_od4!(q_arr, i0, j0, k0 + 1, 1, wx1 * wy1 * wz2 * q_v)
            _atomic_add_od4!(q_arr, i0, j0 + 1, k0, 1, wx1 * wy2 * wz1 * q_v)
            _atomic_add_od4!(q_arr, i0, j0 + 1, k0 + 1, 1, wx1 * wy2 * wz2 * q_v)
            _atomic_add_od4!(q_arr, i0 + 1, j0, k0, 1, wx2 * wy1 * wz1 * q_v)
            _atomic_add_od4!(q_arr, i0 + 1, j0, k0 + 1, 1, wx2 * wy1 * wz2 * q_v)
            _atomic_add_od4!(q_arr, i0 + 1, j0 + 1, k0, 1, wx2 * wy2 * wz1 * q_v)
            _atomic_add_od4!(q_arr, i0 + 1, j0 + 1, k0 + 1, 1, wx2 * wy2 * wz2 * q_v)
            if !charge_only
                xi0 = fx * dx[1]; xi1 = dx[1] - xi0
                eta0 = fy * dx[2]; eta1 = dx[2] - eta0
                zeta0 = fz * dx[3]; zeta1 = dx[3] - zeta0
                z0V = zeta0 * inv_vol; z1V = zeta1 * inv_vol
                wxg = (
                    -eta1 * z1V, -eta1 * z0V, -eta0 * z1V, -eta0 * z0V,
                    eta1 * z1V, eta1 * z0V, eta0 * z1V, eta0 * z0V,
                )
                wyg = (
                    -xi1 * z1V, -xi1 * z0V, xi1 * z1V, xi1 * z0V,
                    -xi0 * z1V, -xi0 * z0V, xi0 * z1V, xi0 * z0V,
                )
                wzg = (
                    -xi1 * eta1 * inv_vol, xi1 * eta1 * inv_vol, -xi1 * eta0 * inv_vol, xi1 * eta0 * inv_vol,
                    -xi0 * eta1 * inv_vol, xi0 * eta1 * inv_vol, -xi0 * eta0 * inv_vol, xi0 * eta0 * inv_vol,
                )
                coef = abs(qp) * shift_abs_fac * inv_vol
                for n1 in 1:8
                    m1 = n1 - 1
                    di1 = (m1 >> 2) & 1; dj1 = (m1 >> 1) & 1; dk1 = m1 & 1
                    ci = i0 + di1; cj = j0 + dj1; ck = k0 + dk1
                    wx1c = coef * wxg[n1]; wy1c = coef * wyg[n1]; wz1c = coef * wzg[n1]
                    for n2 in 1:8
                        m2 = n2 - 1
                        di2 = (m2 >> 2) & 1; dj2 = (m2 >> 1) & 1; dk2 = m2 & 1
                        gp = (di2 - di1 + 1) * 9 + (dj2 - dj1 + 1) * 3 + (dk2 - dk1 + 1) + 1
                        _atomic_add_od4!(mm_arr, ci, cj, ck, gp, wx1c * wxg[n2] + wy1c * wyg[n2] + wz1c * wzg[n2])
                    end
                end
            end
        end
    end
end

@kernel function _scale_center_charge_ghosts_kernel!(
        d_mf, @Const(scale::Float64), @Const(g_z::Int),
        @Const(fx::Int), @Const(fy::Int), @Const(fz::Int), @Const(nf::Int),
    )
    lin = @index(Global, Linear)
    if lin <= fx * fy * fz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, fx, fy, fz)
        em = @inbounds d_mf[fab_idx]
        arr = em.arr
        ilo = Int(em.valid_lo[1]); jlo = Int(em.valid_lo[2]); klo = Int(em.valid_lo[3])
        nx = Int(em.valid_dims[1]) + 2
        ny = Int(em.valid_dims[2]) + 2
        nz = Int(em.valid_dims[3]) + 2 * g_z
        if tx0 < nx && ty0 < ny && tz0 < nz
            i = ilo - 1 + tx0
            j = jlo - 1 + ty0
            k = klo - g_z + tz0
            @inbounds arr[i, j, k, 1] = _FT(Float64(arr[i, j, k, 1]) * scale)
        end
    end
end

@kernel function _scale_center_charge_valid_kernel!(
        d_mf, @Const(scale::Float64),
        @Const(fx::Int), @Const(fy::Int), @Const(fz::Int), @Const(nf::Int),
    )
    lin = @index(Global, Linear)
    if lin <= fx * fy * fz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, fx, fy, fz)
        em = @inbounds d_mf[fab_idx]
        arr = em.arr
        nx = Int(em.valid_dims[1])
        ny = Int(em.valid_dims[2])
        nz = Int(em.valid_dims[3])
        if tx0 < nx && ty0 < ny && tz0 < nz
            i = Int(em.valid_lo[1]) + tx0
            j = Int(em.valid_lo[2]) + ty0
            k = Int(em.valid_lo[3]) + tz0
            @inbounds arr[i, j, k, 1] = _FT(Float64(arr[i, j, k, 1]) * scale)
        end
    end
end

function _gpu_deposit_divE_center_mm_impl!(
        sim::LP.ImplicitPICSimulation, cmm::LP._DivECenterMMState, charge_only::Bool, backend,
    )
    grid = sim.grid
    nlev = LP.n_levels(grid)
    is_fake_2d = grid.is_fake_2d
    g_z = is_fake_2d ? 0 : 1
    use_sign_shift = sim.solver_cfg.divE_shift_mode === :sign
    rho_theta = sim.solver_cfg.divE_rho_theta

    for lev in 0:(nlev - 1)
        AMReX.set_val!(cmm.center_charge_new[lev + 1], 0.0)
        charge_only || AMReX.set_val!(cmm.center_mm[lev + 1], 0.0)
    end

    for sp in sim.species
        sp.config.is_neutral && continue
        shift_abs_fac = use_sign_shift ? 1.0 : abs(sp.qom)
        for lev in 0:(nlev - 1)
            plo = LP.prob_lo(grid, lev)
            dx = LP.cell_size(grid, lev)
            inv_dx = LP.inv_cell_size(grid, lev)
            inv_vol = LP.inv_cell_volume(grid, lev)
            q_mf = cmm.center_charge_new[lev + 1]
            mm_mf = cmm.center_mm[lev + 1]
            AMReX.each_fab(q_mf; tiling = false) do mfi, _, _
                gidx = Int(AMReX.grid_index(mfi))
                tidx = Int(AMReX.local_tile_index(mfi))
                np = Int(AMReX.tile_num_particles(sp.pc, Int32(lev), Int32(gidx), Int32(tidx)))
                np == 0 && return nothing
                q_arr = AMReX.device_array4(q_mf, mfi)
                mm_arr = AMReX.device_array4(mm_mf, mfi)
                soa = AMReX.device_soa_views(sp.pc, lev, gidx, tidx, Val(1), Val(0))
                _deposit_divE_center_mm_kernel!(backend, 256)(
                    q_arr, mm_arr, soa.idcpu, soa.px, soa.py, soa.pz, soa.real[1], np,
                    _FT(shift_abs_fac), _FT.(plo), _FT.(dx), _FT.(inv_dx), _FT(inv_vol),
                    is_fake_2d, charge_only; ndrange = np,
                )
            end
        end
    end

    for lev in 0:(nlev - 1)
        geom = LP.geometry(grid, lev)
        if !charge_only
            AMReX.sum_boundary!(cmm.center_mm[lev + 1], geom)
        end
        AMReX.sum_boundary!(cmm.center_charge_new[lev + 1], geom)
    end
    if nlev > 1
        for lev in 0:(nlev - 1)
            vol = LP.cell_volume(grid, lev)
            d_q = _get_desc(cmm.center_charge_new[lev + 1])
            fx = Int(d_q.max_valid_dims[1]) + 2
            fy = Int(d_q.max_valid_dims[2]) + 2
            fz = Int(d_q.max_valid_dims[3]) + 2 * g_z
            _launch_3d!(
                _scale_center_charge_ghosts_kernel!, backend, fx, fy, fz, d_q.n_fabs,
                d_q, vol, g_z, fx, fy, fz, d_q.n_fabs,
            )
        end
        LP.dive_fold!(cmm.center_charge_new, grid, cmm.shell_cache)
        for lev in 0:(nlev - 1)
            inv_vol = LP.inv_cell_volume(grid, lev)
            d_q = _get_desc(cmm.center_charge_new[lev + 1])
            fx = Int(d_q.max_valid_dims[1])
            fy = Int(d_q.max_valid_dims[2])
            fz = Int(d_q.max_valid_dims[3])
            _launch_3d!(
                _scale_center_charge_valid_kernel!, backend, fx, fy, fz, d_q.n_fabs,
                d_q, inv_vol, fx, fy, fz, d_q.n_fabs,
            )
        end
    end
    for lev in 0:(nlev - 1)
        _gpu_zero_outer_cell_ghosts!(cmm.center_charge_new[lev + 1], grid, lev, backend)
        if !cmm.initialized_old
            AMReX.copy!(cmm.center_charge_old[lev + 1], cmm.center_charge_new[lev + 1], 0, 0, 1, 0)
        end
        AMReX.lincomb!(
            cmm.center_charge_n[lev + 1],
            1.0 - rho_theta, cmm.center_charge_old[lev + 1], 0,
            rho_theta, cmm.center_charge_new[lev + 1], 0,
            0, 1, 0,
        )
        if charge_only
            AMReX.copy!(cmm.center_charge_old[lev + 1], cmm.center_charge_new[lev + 1], 0, 0, 1, 0)
        end
    end
    cmm.initialized_old = true
    return nothing
end

function LP._gpu_deposit_divE_center_mm!(sim::LP.ImplicitPICSimulation, cmm, charge_only::Bool)::Nothing
    _with_ext_stream(; sync_on_exit = true) do
        backend = _grid_backend(sim.grid)
        _gpu_deposit_divE_center_mm_impl!(sim, cmm, charge_only, backend)
    end
    return nothing
end

@kernel function _dive_diag_work_kernel!(
        d_work, @Const(d_mm), @Const(d_cs),
        @Const(coef::Float64), @Const(center_gp::Int), @Const(g_z::Int),
        @Const(exclude_body::Bool),
        @Const(fx::Int), @Const(fy::Int), @Const(fz::Int), @Const(nf::Int),
    )
    lin = @index(Global, Linear)
    if lin <= fx * fy * fz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, fx, fy, fz)
        ew = @inbounds d_work[fab_idx]
        out_arr = ew.arr
        mm_arr = @inbounds d_mm[fab_idx].arr
        st_arr = @inbounds d_cs[fab_idx].arr
        ilo = Int(ew.valid_lo[1]); ihi = ilo + Int(ew.valid_dims[1]) - 1
        jlo = Int(ew.valid_lo[2]); jhi = jlo + Int(ew.valid_dims[2]) - 1
        klo = Int(ew.valid_lo[3]); khi = klo + Int(ew.valid_dims[3]) - 1
        nx = Int(ew.valid_dims[1]) + 2
        ny = Int(ew.valid_dims[2]) + 2
        nz = Int(ew.valid_dims[3]) + 2 * g_z
        if tx0 < nx && ty0 < ny && tz0 < nz
            i = ilo - 1 + tx0
            j = jlo - 1 + ty0
            k = klo - g_z + tz0
            st = @inbounds st_arr[i, j, k, 1]
            in_vbox = (ilo <= i <= ihi) && (jlo <= j <= jhi) && (klo <= k <= khi)
            if (in_vbox || LP._is_outer_ghost(st)) &&
                    !(in_vbox && !Bit.is_refined(st) && exclude_body && Bit.is_body(st))
                diag = @inbounds Float64(mm_arr[i, j, k, center_gp])
                @inbounds out_arr[i, j, k, 1] = diag > 0.0 ? _FT(diag * coef) : zero(_FT)
            end
        end
    end
end

@kernel function _dive_build_mask_kernel!(
        d_mask, @Const(d_diag), @Const(d_cs),
        @Const(active_only::Bool), @Const(exclude_body::Bool),
        @Const(fx::Int), @Const(fy::Int), @Const(fz::Int), @Const(nf::Int),
    )
    lin = @index(Global, Linear)
    if lin <= fx * fy * fz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, fx, fy, fz)
        em = @inbounds d_mask[fab_idx]
        m_arr = em.arr
        d_arr = @inbounds d_diag[fab_idx].arr
        st_arr = @inbounds d_cs[fab_idx].arr
        nx = Int(em.valid_dims[1])
        ny = Int(em.valid_dims[2])
        nz = Int(em.valid_dims[3])
        if tx0 < nx && ty0 < ny && tz0 < nz
            i = Int(em.valid_lo[1]) + tx0
            j = Int(em.valid_lo[2]) + ty0
            k = Int(em.valid_lo[3]) + tz0
            st = @inbounds st_arr[i, j, k, 1]
            active = Bit.is_owner(st) && !Bit.is_refined(st) &&
                (!active_only || Bit.is_kinetic_active(st)) &&
                (!exclude_body || !Bit.is_body(st)) &&
                (@inbounds Float64(d_arr[i, j, k, 1]) > 0.0)
            @inbounds m_arr[i, j, k, 1] = active ? Int32(1) : Int32(0)
        end
    end
end

function _gpu_build_single_solve_divE_mask_and_diag!(
        sim::LP.ImplicitPICSimulation, cmm::LP._DivECenterMMState,
        active_only::Bool, exclude_body::Bool, backend,
    )
    grid = sim.grid
    nlev = LP.n_levels(grid)
    is_fake_2d = grid.is_fake_2d
    g_z = is_fake_2d ? 0 : 1
    center_gp = is_fake_2d ? 5 : 14
    factor = LP.fourPI * LP.fourPI

    for lev in 0:(nlev - 1)
        coef = factor * LP.cell_volume(grid, lev)
        work_mf = cmm.dive_work[lev + 1]
        AMReX.set_val!(work_mf, 0.0)
        d_work = _get_desc(work_mf)
        d_mm = _get_desc(cmm.center_mm[lev + 1])
        d_cs = _get_desc(grid.cell_status[lev + 1])
        fx = Int(d_work.max_valid_dims[1]) + 2
        fy = Int(d_work.max_valid_dims[2]) + 2
        fz = Int(d_work.max_valid_dims[3]) + 2 * g_z
        _launch_3d!(
            _dive_diag_work_kernel!, backend, fx, fy, fz, d_work.n_fabs,
            d_work, d_mm, d_cs, coef, center_gp, g_z, exclude_body,
            fx, fy, fz, d_work.n_fabs,
        )
    end

    if nlev > 1
        LP.dive_fold!(cmm.dive_work, grid, cmm.shell_cache)
    end

    levels = Vector{_GpuLevelDofMap{typeof(KA.zeros(backend, Int32, 0))}}(undef, nlev)
    offset = 0
    for lev in 0:(nlev - 1)
        AMReX.copy!(cmm.dive_diag[lev + 1], cmm.dive_work[lev + 1], 0, 0, 1, 0)
        d_mask = _get_desc(cmm.dive_mask[lev + 1])
        d_diag = _get_desc(cmm.dive_diag[lev + 1])
        d_cs = _get_desc(grid.cell_status[lev + 1])
        fx = Int(d_mask.max_valid_dims[1])
        fy = Int(d_mask.max_valid_dims[2])
        fz = Int(d_mask.max_valid_dims[3])
        _launch_3d!(
            _dive_build_mask_kernel!, backend, fx, fy, fz, d_mask.n_fabs,
            d_mask, d_diag, d_cs, active_only, exclude_body,
            fx, fy, fz, d_mask.n_fabs,
        )
        AMReX.sync_julia_stream!()
        h_msk = AMReX.pinned_imultifab(cmm.dive_mask[lev + 1]; nghost = 0)
        AMReX.copy_mf_to_host!(h_msk, cmm.dive_mask[lev + 1]; nghost = 0, sync = true)

        h_fab = Int32[]
        h_i = Int32[]
        h_j = Int32[]
        h_k = Int32[]
        fab_idx = Int32(0)
        AMReX.each_fab(h_msk; tiling = false) do _, vbx, m_arr
            fab_idx += Int32(1)
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for k in rz, j in ry, i in rx
                if m_arr[i, j, k, 1] != 0
                    push!(h_fab, fab_idx)
                    push!(h_i, Int32(i))
                    push!(h_j, Int32(j))
                    push!(h_k, Int32(k))
                end
            end
        end
        cnt = length(h_i)
        d_fab = KA.allocate(backend, Int32, cnt)
        d_i = KA.allocate(backend, Int32, cnt)
        d_j = KA.allocate(backend, Int32, cnt)
        d_k = KA.allocate(backend, Int32, cnt)
        if cnt > 0
            copyto!(d_fab, 1, h_fab, 1, cnt)
            copyto!(d_i, 1, h_i, 1, cnt)
            copyto!(d_j, 1, h_j, 1, cnt)
            copyto!(d_k, 1, h_k, 1, cnt)
        end
        levels[lev + 1] = _GpuLevelDofMap(d_fab, d_i, d_j, d_k, offset, cnt)
        offset += cnt
    end

    return _GpuCellDofCache(
        _MARK_REGION_EPOCH[],
        exclude_body,
        _status_ptrs(grid.cell_status),
        levels,
        offset,
    )
end

@kernel function _single_solve_center_mm_matvec_kernel!(
        d_work, @Const(d_phi), @Const(d_mm), @Const(d_cs),
        @Const(coef::Float64), @Const(is_fake_2d::Bool), @Const(g_z::Int),
        @Const(dk_max::Int), @Const(exclude_body::Bool),
        @Const(fx::Int), @Const(fy::Int), @Const(fz::Int), @Const(nf::Int),
    )
    lin = @index(Global, Linear)
    if lin <= fx * fy * fz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, fx, fy, fz)
        ew = @inbounds d_work[fab_idx]
        out_arr = ew.arr
        p_arr = @inbounds d_phi[fab_idx].arr
        mm_arr = @inbounds d_mm[fab_idx].arr
        st_arr = @inbounds d_cs[fab_idx].arr
        ilo = Int(ew.valid_lo[1]); ihi = ilo + Int(ew.valid_dims[1]) - 1
        jlo = Int(ew.valid_lo[2]); jhi = jlo + Int(ew.valid_dims[2]) - 1
        klo = Int(ew.valid_lo[3]); khi = klo + Int(ew.valid_dims[3]) - 1
        nx = Int(ew.valid_dims[1]) + 2
        ny = Int(ew.valid_dims[2]) + 2
        nz = Int(ew.valid_dims[3]) + 2 * g_z
        if tx0 < nx && ty0 < ny && tz0 < nz
            i = ilo - 1 + tx0
            j = jlo - 1 + ty0
            k = klo - g_z + tz0
            st = @inbounds st_arr[i, j, k, 1]
            in_vbox = (ilo <= i <= ihi) && (jlo <= j <= jhi) && (klo <= k <= khi)
            if (in_vbox || LP._is_outer_ghost(st)) &&
                    !(in_vbox && !Bit.is_refined(st) && exclude_body && Bit.is_body(st))
                pdims = size(p_arr.data)
                filo = Int(p_arr.lo[1]); fihi = filo + pdims[1] - 1
                fjlo = Int(p_arr.lo[2]); fjhi = fjlo + pdims[2] - 1
                fklo = Int(p_arr.lo[3]); fkhi = fklo + pdims[3] - 1
                s = 0.0
                if is_fake_2d
                    @inbounds for di in -1:1
                        ii = i + di
                        (filo <= ii <= fihi) || continue
                        for dj in -1:1
                            jj = j + dj
                            (fjlo <= jj <= fjhi) || continue
                            gp = (di + 1) * 3 + (dj + 1) + 1
                            s += Float64(p_arr[ii, jj, 0, 1]) * Float64(mm_arr[i, j, 0, gp])
                        end
                    end
                else
                    @inbounds for di in -1:1
                        ii = i + di
                        (filo <= ii <= fihi) || continue
                        for dj in -1:1
                            jj = j + dj
                            (fjlo <= jj <= fjhi) || continue
                            for dk in -dk_max:dk_max
                                kk = k + dk
                                (fklo <= kk <= fkhi) || continue
                                gp = (di + 1) * 9 + (dj + 1) * 3 + (dk + 1) + 1
                                s += Float64(p_arr[ii, jj, kk, 1]) * Float64(mm_arr[i, j, k, gp])
                            end
                        end
                    end
                end
                @inbounds out_arr[i, j, k, 1] = _FT(s * coef)
            end
        end
    end
end

@kernel function _center_mm_rhs_diag_kernel!(
        b_vec, d_inv, @Const(d_de), @Const(d_rho), @Const(d_diag),
        @Const(d_fab), @Const(d_i), @Const(d_j), @Const(d_k),
        @Const(offset::Int), @Const(cnt::Int),
        @Const(vol::Float64), @Const(inv_rho_th::Float64),
        @Const(mask_collar::Bool), @Const(mask_thresh::Float64),
        @Const(plo::NTuple{3, Float64}), @Const(dx::NTuple{3, Float64}), @Const(z_mid::Float64),
        @Const(bcenter::NTuple{3, Float64}), @Const(is_fake_2d::Bool), @Const(bc::LP.BodyCollarConfig),
    )
    m = @index(Global, Linear)
    @inbounds if m <= cnt
        f = Int(d_fab[m])
        i = Int(d_i[m]); j = Int(d_j[m]); k = Int(d_k[m])
        m_c = 1.0
        if mask_collar
            xc = plo[1] + (i + 0.5) * dx[1]
            yc = plo[2] + (j + 0.5) * dx[2]
            zc = is_fake_2d ? z_mid : (plo[3] + (k + 0.5) * dx[3])
            m_c = LP._collar_divE_mask(xc, yc, zc, bcenter, is_fake_2d, bc, mask_thresh)
        end
        fpi = LP.fourPI
        idx = offset + m
        b_vec[idx] = vol * m_c * inv_rho_th * (Float64(d_de[f].arr[i, j, k, 1]) - fpi * Float64(d_rho[f].arr[i, j, k, 1]))
        diag = Float64(d_diag[f].arr[i, j, k, 1])
        d_inv[idx] = diag > 0.0 ? (1.0 / diag) : 1.0
    end
end

struct _GpuDivECenterMMLinearOp{C, B}
    sim::LP.ImplicitPICSimulation
    cmm::LP._DivECenterMMState
    cell_map::C
    backend::B
    ncells::Int
    exclude_body::Bool
end
Base.eltype(::Type{<:_GpuDivECenterMMLinearOp}) = Float64
Base.eltype(::_GpuDivECenterMMLinearOp) = Float64
Base.size(op::_GpuDivECenterMMLinearOp) = (op.ncells, op.ncells)
Base.size(op::_GpuDivECenterMMLinearOp, ::Integer) = op.ncells

function LinearAlgebra.mul!(y::AMReX.GenericMPIDistVector, op::_GpuDivECenterMMLinearOp, x::AMReX.GenericMPIDistVector)
    sim = op.sim
    cmm = op.cmm
    grid = sim.grid
    cell_map = op.cell_map
    backend = op.backend
    nlev = LP.n_levels(grid)
    is_fake_2d = grid.is_fake_2d
    g_z = is_fake_2d ? 0 : 1
    dk_max = is_fake_2d ? 0 : 1
    factor = LP.fourPI * LP.fourPI
    xdata = x.data
    ydata = y.data

    _with_ext_stream(; sync_on_exit = false) do
        for lev in 0:(nlev - 1)
            phi_mf = sim.center_divE_in[lev + 1]
            AMReX.set_val!(phi_mf, 0.0)
            lm = cell_map.levels[lev + 1]
            if lm.count > 0
                d_phi = _get_desc(phi_mf)
                _unpack_cell_mf_kernel!(backend, 256)(
                    d_phi.entries, xdata, lm.d_fab, lm.d_i, lm.d_j, lm.d_k,
                    lm.offset, lm.count; ndrange = lm.count,
                )
            end
        end
        if nlev > 1
            LP.dive_extend!(sim.center_divE_in, grid, cmm.shell_cache)
            _gpu_zero_outer_cell_ghosts!(sim.center_divE_in[1], grid, 0, backend)
        else
            AMReX.fill_boundary!(sim.center_divE_in[1], LP.geometry(grid, 0))
            _gpu_zero_outer_cell_ghosts!(sim.center_divE_in[1], grid, 0, backend)
        end
        for lev in 0:(nlev - 1)
            coef = factor * LP.cell_volume(grid, lev)
            work_mf = cmm.dive_work[lev + 1]
            AMReX.set_val!(work_mf, 0.0)
            d_work = _get_desc(work_mf)
            d_phi = _get_desc(sim.center_divE_in[lev + 1])
            d_mm = _get_desc(cmm.center_mm[lev + 1])
            d_cs = _get_desc(grid.cell_status[lev + 1])
            fx = Int(d_work.max_valid_dims[1]) + 2
            fy = Int(d_work.max_valid_dims[2]) + 2
            fz = Int(d_work.max_valid_dims[3]) + 2 * g_z
            _launch_3d!(
                _single_solve_center_mm_matvec_kernel!, backend, fx, fy, fz, d_work.n_fabs,
                d_work, d_phi, d_mm, d_cs, coef, is_fake_2d, g_z, dk_max, op.exclude_body,
                fx, fy, fz, d_work.n_fabs,
            )
        end
        if nlev > 1
            LP.dive_fold!(cmm.dive_work, grid, cmm.shell_cache)
        end
        for lev in 0:(nlev - 1)
            lm = cell_map.levels[lev + 1]
            lm.count == 0 && continue
            d_work = _get_desc(cmm.dive_work[lev + 1])
            _pack_cell_mf_kernel!(backend, 256)(
                ydata, d_work.entries, lm.d_fab, lm.d_i, lm.d_j, lm.d_k,
                lm.offset, lm.count, 1.0; ndrange = lm.count,
            )
        end
    end
    return y
end

@kernel function _shift_particles_divE_center_mm_kernel!(
        phi_arr::AMReX.OffsetDeviceArray4{FT},
        idcpu, px, py, pz, @Const(np::Int),
        @Const(shift_coef::FT), @Const(plo::NTuple{3, FT}), @Const(phi_hi::NTuple{3, FT}),
        @Const(dx::NTuple{3, FT}), @Const(inv_dx::NTuple{3, FT}), @Const(inv_vol::FT), @Const(max_shift::FT),
        @Const(lev::Int), @Const(dlo_c::NTuple{3, Int}), @Const(dhi_c::NTuple{3, Int}),
        @Const(is_fake_2d::Bool), @Const(is_per::NTuple{3, Bool}),
        @Const(use_body::Bool), @Const(bcenter::NTuple{3, FT}), @Const(brad2::FT),
        @Const(bshape::BS), @Const(bblo::NTuple{3, FT}), @Const(bbhi::NTuple{3, FT}),
        @Const(mask_collar::Bool), @Const(mask_thresh::Float64),
        @Const(bcenter64::NTuple{3, Float64}), @Const(bc::LP.BodyCollarConfig),
    ) where {FT <: AbstractFloat, BS <: Union{Nothing, LP.AbstractGeoShape}}
    p = @index(Global, Linear)
    @inbounds if p <= np
        if AMReX.is_valid_idcpu(idcpu[p])
            z0 = zero(FT)
            xp = px[p]; yp = py[p]; zp = is_fake_2d ? z0 : pz[p]
            m_p = one(FT)
            skip = false
            if mask_collar
                m_f = LP._collar_divE_mask(Float64(xp), Float64(yp), Float64(zp), bcenter64, is_fake_2d, bc, mask_thresh)
                m_p = FT(m_f)
                skip = (m_f == 0.0)
            end
            if !skip
                (i0, j0, k0), (fx, fy, fz) = LP._find_cell_cic(xp, yp, zp, plo, inv_dx, is_fake_2d)
                if lev == 0
                    (!is_per[1] && (i0 < dlo_c[1] || i0 + 1 > dhi_c[1])) && (skip = true)
                    (!skip && !is_per[2] && (j0 < dlo_c[2] || j0 + 1 > dhi_c[2])) && (skip = true)
                    (!skip && !is_fake_2d && !is_per[3] && (k0 < dlo_c[3] || k0 + 1 > dhi_c[3])) && (skip = true)
                end
                if !skip
                    xi0 = fx * dx[1]; xi1 = dx[1] - xi0
                    eta0 = fy * dx[2]; eta1 = dx[2] - eta0
                    ex = z0; ey = z0; ez = z0
                    if is_fake_2d
                        p00 = phi_arr[i0, j0, 0, 1]
                        p01 = phi_arr[i0, j0 + 1, 0, 1]
                        p10 = phi_arr[i0 + 1, j0, 0, 1]
                        p11 = phi_arr[i0 + 1, j0 + 1, 0, 1]
                        ex = ((-eta1) * p00 + (-eta0) * p01 + eta1 * p10 + eta0 * p11) * inv_vol
                        ey = ((-xi1) * p00 + xi1 * p01 + (-xi0) * p10 + xi0 * p11) * inv_vol
                    else
                        zeta0 = fz * dx[3]; zeta1 = dx[3] - zeta0
                        z1V = zeta1 * inv_vol; z0V = zeta0 * inv_vol
                        p000 = phi_arr[i0, j0, k0, 1]; p001 = phi_arr[i0, j0, k0 + 1, 1]
                        p010 = phi_arr[i0, j0 + 1, k0, 1]; p011 = phi_arr[i0, j0 + 1, k0 + 1, 1]
                        p100 = phi_arr[i0 + 1, j0, k0, 1]; p101 = phi_arr[i0 + 1, j0, k0 + 1, 1]
                        p110 = phi_arr[i0 + 1, j0 + 1, k0, 1]; p111 = phi_arr[i0 + 1, j0 + 1, k0 + 1, 1]
                        ex = (-eta1 * z1V) * p000 + (-eta1 * z0V) * p001 + (-eta0 * z1V) * p010 + (-eta0 * z0V) * p011 +
                            (eta1 * z1V) * p100 + (eta1 * z0V) * p101 + (eta0 * z1V) * p110 + (eta0 * z0V) * p111
                        ey = (-xi1 * z1V) * p000 + (-xi1 * z0V) * p001 + (xi1 * z1V) * p010 + (xi1 * z0V) * p011 +
                            (-xi0 * z1V) * p100 + (-xi0 * z0V) * p101 + (xi0 * z1V) * p110 + (xi0 * z0V) * p111
                        e1V = eta1 * inv_vol; e0V = eta0 * inv_vol
                        ez = (-xi1 * e1V) * p000 + (xi1 * e1V) * p001 + (-xi1 * e0V) * p010 + (xi1 * e0V) * p011 +
                            (-xi0 * e1V) * p100 + (xi0 * e1V) * p101 + (-xi0 * e0V) * p110 + (xi0 * e0V) * p111
                    end
                    sc_p = shift_coef * FT(LP.fourPI) * m_p
                    sx = sc_p * ex; sy = sc_p * ey; sz = is_fake_2d ? z0 : (sc_p * ez)
                    r_max = max(abs(sx) * inv_dx[1], abs(sy) * inv_dx[2], is_fake_2d ? z0 : abs(sz) * inv_dx[3])
                    if r_max > max_shift
                        dl = sqrt(sx * sx + sy * sy + sz * sz)
                        if dl > z0
                            sc = max_shift * dx[1] / dl
                            sx *= sc; sy *= sc; sz *= sc
                        end
                    end
                    x_cand = xp + sx; y_cand = yp + sy; z_cand = is_fake_2d ? zp : (zp + sz)
                    out_dom = (!is_per[1] && (x_cand < plo[1] || x_cand >= phi_hi[1])) ||
                        (!is_per[2] && (y_cand < plo[2] || y_cand >= phi_hi[2])) ||
                        (!is_fake_2d && !is_per[3] && (z_cand < plo[3] || z_cand >= phi_hi[3]))
                    if !out_dom
                        x_new, y_new, z_new = LP._wrap_or_clamp_pos(x_cand, y_cand, z_cand, plo, phi_hi, is_per, is_fake_2d)
                        ok = true
                        if use_body
                            ok, x_new, y_new, z_new = LP._divE_project_shift_body(
                                xp, yp, zp, x_new, y_new, z_new, sx, sy, sz,
                                bcenter, brad2, bshape, bblo, bbhi, plo, phi_hi, is_per, is_fake_2d,
                            )
                        end
                        if ok && mask_collar && LP._collar_weight_at(Float64(x_new), Float64(y_new), Float64(z_new), bcenter64, is_fake_2d, bc) >= mask_thresh
                            ok = false
                        end
                        if ok
                            px[p] = x_new; py[p] = y_new
                            if !is_fake_2d
                                pz[p] = z_new
                            end
                        end
                    end
                end
            end
        end
    end
end

function _gpu_shift_particles_divE_center_mm_impl!(
        sp::LP.PicParticles, grid::LP.PICGrid, phi_mfs,
        shift_mode::Symbol, max_shift::Float64, body_collar, backend,
    )
    sp.config.is_neutral && return nothing
    nlev = LP.n_levels(grid)
    shift_coef = shift_mode === :sign ? Float64(sp.qom_sign) : sp.qom
    is_fake_2d = grid.is_fake_2d
    is_per = grid.config.is_periodic
    use_body = grid.config.use_body
    bcenter = grid.config.body_center
    brad2 = grid.config.body_radius^2
    bblo = grid.body_aabb_lo
    bbhi = grid.body_aabb_hi
    bshape_dev = use_body ? _adapt_body_shape(backend, grid.body_shape_eff) : nothing
    mask_collar = LP._has_active_collar(body_collar) && body_collar.mask_divE
    mask_thresh = mask_collar ? body_collar.mask_divE_threshold : 1.0
    bc_val = mask_collar ? body_collar : LP.BodyCollarConfig()
    drx, dry, drz = grid.domain_bounds[1]
    dlo_c = (first(drx), first(dry), first(drz))
    dhi_c = (last(drx), last(dry), last(drz))

    for lev in 0:(nlev - 1)
        plo = LP.prob_lo(grid, lev)
        phi_hi = LP.prob_hi(grid, lev)
        dx = LP.cell_size(grid, lev)
        inv_dx = LP.inv_cell_size(grid, lev)
        inv_vol = LP.inv_cell_volume(grid, lev)
        phi_mf = phi_mfs[lev + 1]
        AMReX.each_fab(phi_mf; tiling = false) do mfi, _, _
            gidx = Int(AMReX.grid_index(mfi))
            tidx = Int(AMReX.local_tile_index(mfi))
            np = Int(AMReX.tile_num_particles(sp.pc, Int32(lev), Int32(gidx), Int32(tidx)))
            np == 0 && return nothing
            phi_arr = AMReX.device_array4(phi_mf, mfi)
            soa = AMReX.device_soa_views(sp.pc, lev, gidx, tidx, Val(0), Val(0))
            _shift_particles_divE_center_mm_kernel!(backend, 256)(
                phi_arr, soa.idcpu, soa.px, soa.py, soa.pz, np,
                _FT(shift_coef), _FT.(plo), _FT.(phi_hi), _FT.(dx), _FT.(inv_dx), _FT(inv_vol), _FT(max_shift),
                lev, dlo_c, dhi_c, is_fake_2d, is_per,
                use_body, _FT.(bcenter), _FT(brad2), bshape_dev, _FT.(bblo), _FT.(bbhi),
                mask_collar, mask_thresh, bcenter, bc_val; ndrange = np,
            )
        end
    end
    AMReX.redistribute!(sp.pc)
    return nothing
end

function LP._gpu_shift_particles_divE_center_mm!(
        sp::LP.PicParticles, grid::LP.PICGrid, phi_mfs, body_collar, shift_mode::Symbol, max_shift::Float64,
    )::Nothing
    _with_ext_stream(; sync_on_exit = true) do
        backend = _grid_backend(grid)
        _gpu_shift_particles_divE_center_mm_impl!(sp, grid, phi_mfs, shift_mode, max_shift, body_collar, backend)
    end
    return nothing
end

@kernel function _dive_verify_fill_xy_kernel!(
        d_x, d_y, @Const(d_mask), @Const(d_cs),
        @Const(lev::Int), @Const(g_z::Int),
        @Const(fx::Int), @Const(fy::Int), @Const(fz::Int), @Const(nf::Int),
    )
    lin = @index(Global, Linear)
    if lin <= fx * fy * fz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, fx, fy, fz)
        ex = @inbounds d_x[fab_idx]
        xa = ex.arr
        ya = @inbounds d_y[fab_idx].arr
        ma = @inbounds d_mask[fab_idx].arr
        sa = @inbounds d_cs[fab_idx].arr
        ilo = Int(ex.valid_lo[1]); ihi = ilo + Int(ex.valid_dims[1]) - 1
        jlo = Int(ex.valid_lo[2]); jhi = jlo + Int(ex.valid_dims[2]) - 1
        klo = Int(ex.valid_lo[3]); khi = klo + Int(ex.valid_dims[3]) - 1
        nx = Int(ex.valid_dims[1]) + 2
        ny = Int(ex.valid_dims[2]) + 2
        nz = Int(ex.valid_dims[3]) + 2 * g_z
        if tx0 < nx && ty0 < ny && tz0 < nz
            i = ilo - 1 + tx0
            j = jlo - 1 + ty0
            k = klo - g_z + tz0
            in_vbox = (ilo <= i <= ihi) && (jlo <= j <= jhi) && (klo <= k <= khi)
            if in_vbox && (@inbounds ma[i, j, k, 1] != 0)
                v = sin(12.9898 * (i + 1) + 78.233 * (j + 1) + 37.719 * (k + 1) + 93.173 * (lev + 1) + 51.317 * 1.0)
                @inbounds xa[i, j, k, 1] = _FT(v)
            end
            if in_vbox || (@inbounds LP._is_outer_ghost(sa[i, j, k, 1]))
                v = sin(12.9898 * (i + 1) + 78.233 * (j + 1) + 37.719 * (k + 1) + 93.173 * (lev + 1) + 51.317 * 2.0)
                @inbounds ya[i, j, k, 1] = _FT(v)
            end
        end
    end
end

@kernel function _dive_verify_dots_pass1_kernel!(
        buf, @Const(d_y), @Const(d_tx), @Const(d_tty), @Const(d_x),
        @Const(d_mask), @Const(d_cs), @Const(g_z::Int),
        @Const(fx::Int), @Const(fy::Int), @Const(fz::Int), @Const(nf::Int), @Const(ng::Int),
    )
    tid = @index(Local, Linear)
    gid = @index(Group, Linear)
    sm1 = @localmem Float64 (256,)
    sm2 = @localmem Float64 (256,)
    total = fx * fy * fz * nf
    l1 = 0.0; l2 = 0.0
    lin = (gid - 1) * 256 + tid
    stride = ng * 256
    while lin <= total
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, fx, fy, fz)
        ey = @inbounds d_y[fab_idx]
        ya = ey.arr
        txa = @inbounds d_tx[fab_idx].arr
        ttya = @inbounds d_tty[fab_idx].arr
        xa = @inbounds d_x[fab_idx].arr
        ma = @inbounds d_mask[fab_idx].arr
        sa = @inbounds d_cs[fab_idx].arr
        ilo = Int(ey.valid_lo[1]); ihi = ilo + Int(ey.valid_dims[1]) - 1
        jlo = Int(ey.valid_lo[2]); jhi = jlo + Int(ey.valid_dims[2]) - 1
        klo = Int(ey.valid_lo[3]); khi = klo + Int(ey.valid_dims[3]) - 1
        nx = Int(ey.valid_dims[1]) + 2
        ny = Int(ey.valid_dims[2]) + 2
        nz = Int(ey.valid_dims[3]) + 2 * g_z
        if tx0 < nx && ty0 < ny && tz0 < nz
            i = ilo - 1 + tx0
            j = jlo - 1 + ty0
            k = klo - g_z + tz0
            in_vbox = (ilo <= i <= ihi) && (jlo <= j <= jhi) && (klo <= k <= khi)
            if in_vbox || (@inbounds LP._is_outer_ghost(sa[i, j, k, 1]))
                @inbounds l1 += Float64(ya[i, j, k, 1]) * Float64(txa[i, j, k, 1])
            end
            if in_vbox && (@inbounds ma[i, j, k, 1] != 0)
                @inbounds l2 += Float64(ttya[i, j, k, 1]) * Float64(xa[i, j, k, 1])
            end
        end
        lin += stride
    end
    @inbounds sm1[tid] = l1
    @inbounds sm2[tid] = l2
    @synchronize()
    s = 128
    @inbounds while s >= 1
        if tid <= s
            sm1[tid] += sm1[tid + s]
            sm2[tid] += sm2[tid + s]
        end
        @synchronize()
        s >>= 1
    end
    if tid == 1
        @inbounds buf[(gid - 1) * 2 + 1] = sm1[1]
        @inbounds buf[(gid - 1) * 2 + 2] = sm2[1]
    end
end

@kernel function _dive_verify_fill_uv_kernel!(
        u, v, @Const(d_i), @Const(d_j), @Const(d_k),
        @Const(lev::Int), @Const(offset::Int), @Const(cnt::Int),
    )
    m = @index(Global, Linear)
    @inbounds if m <= cnt
        i = Int(d_i[m]); j = Int(d_j[m]); k = Int(d_k[m])
        idx = offset + m
        u[idx] = sin(12.9898 * (i + 1) + 78.233 * (j + 1) + 37.719 * (k + 1) + 93.173 * (lev + 1) + 51.317 * 3.0)
        v[idx] = sin(12.9898 * (i + 1) + 78.233 * (j + 1) + 37.719 * (k + 1) + 93.173 * (lev + 1) + 51.317 * 4.0)
    end
end

function LP._gpu_verify_single_solve_divE_operators(sim::LP.ImplicitPICSimulation, active_only::Bool)
    grid = sim.grid
    nlev = LP.n_levels(grid)
    is_fake_2d = grid.is_fake_2d
    g_z = is_fake_2d ? 0 : 1
    cmm = LP._ensure_divE_cmm!(sim)
    bmode = sim.field_bc.body_mode != LP.BODY_NONE ? sim.field_bc.body_mode : grid.config.body_field_bc
    exclude_body = grid.config.use_body && bmode != LP.BODY_INSULATING && bmode != LP.BODY_NONE

    return _with_ext_stream(; sync_on_exit = true) do
        backend = _grid_backend(grid)
        _gpu_deposit_divE_center_mm_impl!(sim, cmm, false, backend)
        cell_map = _gpu_build_single_solve_divE_mask_and_diag!(sim, cmm, active_only, exclude_body, backend)
        ncells = cell_map.n_cells

        x_mf = [LP.allocate_cell_mf(grid, l, 1, 1) for l in 0:(nlev - 1)]
        y_mf = [LP.allocate_cell_mf(grid, l, 1, 1) for l in 0:(nlev - 1)]
        tx_mf = [LP.allocate_cell_mf(grid, l, 1, 1) for l in 0:(nlev - 1)]
        tty_mf = [LP.allocate_cell_mf(grid, l, 1, 1) for l in 0:(nlev - 1)]

        for lev in 0:(nlev - 1)
            AMReX.set_val!(x_mf[lev + 1], 0.0)
            AMReX.set_val!(y_mf[lev + 1], 0.0)
            d_x = _get_desc(x_mf[lev + 1])
            d_y = _get_desc(y_mf[lev + 1])
            d_m = _get_desc(cmm.dive_mask[lev + 1])
            d_cs = _get_desc(grid.cell_status[lev + 1])
            fx = Int(d_x.max_valid_dims[1]) + 2
            fy = Int(d_x.max_valid_dims[2]) + 2
            fz = Int(d_x.max_valid_dims[3]) + 2 * g_z
            _launch_3d!(
                _dive_verify_fill_xy_kernel!, backend, fx, fy, fz, d_x.n_fabs,
                d_x, d_y, d_m, d_cs, lev, g_z, fx, fy, fz, d_x.n_fabs,
            )
            AMReX.copy!(tx_mf[lev + 1], x_mf[lev + 1], 0, 0, 1, 1)
            AMReX.copy!(tty_mf[lev + 1], y_mf[lev + 1], 0, 0, 1, 1)
        end

        if nlev > 1
            LP.dive_extend!(tx_mf, grid, cmm.shell_cache)
            LP.dive_fold!(tty_mf, grid, cmm.shell_cache)
        else
            AMReX.fill_boundary!(tx_mf[1], LP.geometry(grid, 0))
        end

        sc = _get_red_scratch(backend)
        dot_yTx = 0.0
        dot_TTyx = 0.0
        for lev in 0:(nlev - 1)
            d_y = _get_desc(y_mf[lev + 1])
            d_tx = _get_desc(tx_mf[lev + 1])
            d_tty = _get_desc(tty_mf[lev + 1])
            d_x = _get_desc(x_mf[lev + 1])
            d_m = _get_desc(cmm.dive_mask[lev + 1])
            d_cs = _get_desc(grid.cell_status[lev + 1])
            fx = Int(d_y.max_valid_dims[1]) + 2
            fy = Int(d_y.max_valid_dims[2]) + 2
            fz = Int(d_y.max_valid_dims[3]) + 2 * g_z
            total = fx * fy * fz * d_y.n_fabs
            if total > 0
                ng = min(_RED_MAX_GROUPS, cld(total, 256))
                _dive_verify_dots_pass1_kernel!(backend, 256)(
                    sc.d_buf, d_y.entries, d_tx.entries, d_tty.entries, d_x.entries,
                    d_m.entries, d_cs.entries, g_z, fx, fy, fz, d_y.n_fabs, ng; ndrange = ng * 256,
                )
                _red_sum_pass2_kernel!(backend, 256)(sc.d_buf, ng, 2; ndrange = 2 * 256)
                AMReX.sync_julia_stream!()
                copyto!(sc.h_buf, 1, sc.d_buf, 1, 2)
                dot_yTx += sc.h_buf[1]
                dot_TTyx += sc.h_buf[2]
            end
        end
        dot_yTx = LP._mpi_sum(dot_yTx)
        dot_TTyx = LP._mpi_sum(dot_TTyx)
        adj_denom = max(abs(dot_yTx), abs(dot_TTyx), 1.0e-30)
        adjoint_rel = abs(dot_yTx - dot_TTyx) / adj_denom

        u = KA.zeros(backend, Float64, ncells)
        v = KA.zeros(backend, Float64, ncells)
        Au = KA.zeros(backend, Float64, ncells)
        Av = KA.zeros(backend, Float64, ncells)
        for lev in 0:(nlev - 1)
            lm = cell_map.levels[lev + 1]
            lm.count == 0 && continue
            _dive_verify_fill_uv_kernel!(backend, 256)(
                u, v, lm.d_i, lm.d_j, lm.d_k, lev, lm.offset, lm.count; ndrange = lm.count,
            )
        end
        MDV = AMReX.GenericMPIDistVector{Float64, typeof(u)}
        op = _GpuDivECenterMMLinearOp(sim, cmm, cell_map, backend, ncells, exclude_body)
        mul!(MDV(Au), op, MDV(u))
        mul!(MDV(Av), op, MDV(v))
        AMReX.sync_julia_stream!()
        uAv = LP._mpi_sum(dot(u, Av))
        vAu = LP._mpi_sum(dot(v, Au))
        uAu = LP._mpi_sum(dot(u, Au))
        vAv = LP._mpi_sum(dot(v, Av))
        sym_denom = max(abs(uAv), abs(vAu), 1.0e-30)
        sym_rel = abs(uAv - vAu) / sym_denom
        return (; adjoint_rel, sym_rel, uAu, vAv)
    end
end

function _gpu_divE_cleaning_center_mm!(sim::LP.ImplicitPICSimulation, dt::Float64, active_only::Bool)::Nothing
    grid = sim.grid
    cfg = sim.solver_cfg
    nlev = LP.n_levels(grid)
    is_fake_2d = grid.is_fake_2d
    cmm = LP._ensure_divE_cmm!(sim)

    _with_ext_stream(; sync_on_exit = true) do
        backend = _grid_backend(grid)
        for lev in 0:(nlev - 1)
            inv_dx = LP.inv_cell_size(grid, lev)
            LP.div_node_to_center!(sim.node_E[lev + 1], sim.center_div_E[lev + 1], inv_dx; is_fake_2d = is_fake_2d)
        end

        cache = _get_implicit_cache(sim, backend)
        bmode = sim.field_bc.body_mode != LP.BODY_NONE ? sim.field_bc.body_mode : grid.config.body_field_bc
        exclude_body = grid.config.use_body && bmode != LP.BODY_INSULATING && bmode != LP.BODY_NONE
        inv_rho_th = 1.0 / cfg.divE_rho_theta
        divE_tol_eff = _FT === Float32 ? max(cfg.divE_tol, 1.0e-4) : cfg.divE_tol
        bc_div = sim.body_collar
        mask_collar = LP._has_active_collar(bc_div) && bc_div.mask_divE
        mask_thresh = mask_collar ? bc_div.mask_divE_threshold : 1.0
        bc_val_div = mask_collar ? bc_div : LP.BodyCollarConfig()
        bcenter = grid.config.body_center

        for _ in 1:cfg.n_divE_iter
            _gpu_deposit_divE_center_mm_impl!(sim, cmm, false, backend)
            cell_map = _gpu_build_single_solve_divE_mask_and_diag!(sim, cmm, active_only, exclude_body, backend)
            ncells = cell_map.n_cells
            total_ncells = AMReX.parallel_nprocs() > 1 ? AMReX.parallel_reduce_sum_long(Int64(ncells)) : Int64(ncells)
            total_ncells == 0 && break

            if length(cache.divE_b_vec) != ncells
                cache.divE_b_vec = KA.zeros(backend, Float64, ncells)
            end
            b_vec = cache.divE_b_vec
            d_inv_vec = KA.allocate(backend, Float64, ncells)
            MDV = AMReX.GenericMPIDistVector{Float64, typeof(b_vec)}

            for lev in 0:(nlev - 1)
                lm = cell_map.levels[lev + 1]
                lm.count == 0 && continue
                vol = LP.cell_volume(grid, lev)
                d_de = _get_desc(sim.center_div_E[lev + 1])
                d_rho = _get_desc(cmm.center_charge_n[lev + 1])
                d_diag = _get_desc(cmm.dive_diag[lev + 1])
                plo_d = LP.prob_lo(grid, lev)
                dx_d = LP.cell_size(grid, lev)
                z_mid = plo_d[3] + 0.5 * dx_d[3]
                _center_mm_rhs_diag_kernel!(backend, 256)(
                    b_vec, d_inv_vec, d_de.entries, d_rho.entries, d_diag.entries,
                    lm.d_fab, lm.d_i, lm.d_j, lm.d_k,
                    lm.offset, lm.count, vol, inv_rho_th,
                    mask_collar, mask_thresh, plo_d, dx_d, z_mid, bcenter, is_fake_2d, bc_val_div;
                    ndrange = lm.count,
                )
            end

            b_norm = sqrt(LP._mpi_sum(dot(b_vec, b_vec)))
            if b_norm <= divE_tol_eff
                break
            end

            A_div = _GpuDivECenterMMLinearOp(sim, cmm, cell_map, backend, ncells, exclude_body)
            P_div = _GpuDivEDiagPrecondOp(d_inv_vec, ncells)
            phi_sol = LP._krylov_divE_solve!(
                cache, A_div, MDV(b_vec), P_div,
                true, divE_tol_eff, cfg.divE_max_iter, min(20, max(1, cfg.divE_max_iter)), true,
            ).data

            for lev in 0:(nlev - 1)
                phi_mf = sim.center_phi[lev + 1]
                AMReX.set_val!(phi_mf, 0.0)
                lm = cell_map.levels[lev + 1]
                if lm.count > 0
                    d_phi = _get_desc(phi_mf)
                    _unpack_cell_mf_kernel!(backend, 256)(
                        d_phi.entries, phi_sol, lm.d_fab, lm.d_i, lm.d_j, lm.d_k,
                        lm.offset, lm.count; ndrange = lm.count,
                    )
                end
            end
            if nlev > 1
                LP.dive_extend!(sim.center_phi, grid, cmm.shell_cache)
                _gpu_zero_outer_cell_ghosts!(sim.center_phi[1], grid, 0, backend)
            else
                AMReX.fill_boundary!(sim.center_phi[1], LP.geometry(grid, 0))
                _gpu_zero_outer_cell_ghosts!(sim.center_phi[1], grid, 0, backend)
            end

            for sp in sim.species
                _gpu_shift_particles_divE_center_mm_impl!(
                    sp, grid, sim.center_phi, cfg.divE_shift_mode, cfg.divE_max_shift, sim.body_collar, backend,
                )
            end
        end

        _gpu_deposit_divE_center_mm_impl!(sim, cmm, true, backend)
    end
    return nothing
end

@kernel function _fused_divE_matvec_kernel!(
        y, @Const(d_phi), @Const(d_chi),
        @Const(d_fab), @Const(d_i), @Const(d_j), @Const(d_k),
        @Const(offset::Int), @Const(cnt::Int),
        @Const(idx::Float64), @Const(idy::Float64), @Const(idz::Float64),
        @Const(chi_floor::Float64), @Const(is_fake_2d::Bool),
    )
    m = @index(Global, Linear)
    @inbounds if m <= cnt
        f = Int(d_fab[m])
        i = Int(d_i[m])
        j = Int(d_j[m])
        k = Int(d_k[m])
        p = d_phi[f].arr
        chi = d_chi[f].arr
        if is_fake_2d
            cx = 0.5 * idx
            cy = 0.5 * idy
            p_mm = p[i - 1, j - 1, 0, 1]
            p_0m = p[i, j - 1, 0, 1]
            p_pm = p[i + 1, j - 1, 0, 1]
            p_m0 = p[i - 1, j, 0, 1]
            p_00 = p[i, j, 0, 1]
            p_p0 = p[i + 1, j, 0, 1]
            p_mp = p[i - 1, j + 1, 0, 1]
            p_0p = p[i, j + 1, 0, 1]
            p_pp = p[i + 1, j + 1, 0, 1]
            w00 = LP.fourPI * max(chi[i, j, 0, 1], chi_floor)
            w10 = LP.fourPI * max(chi[i + 1, j, 0, 1], chi_floor)
            w01 = LP.fourPI * max(chi[i, j + 1, 0, 1], chi_floor)
            w11 = LP.fourPI * max(chi[i + 1, j + 1, 0, 1], chi_floor)

            gx00 = w00 * cx * (p_00 + p_0m - p_m0 - p_mm)
            gy00 = w00 * cy * (p_00 + p_m0 - p_0m - p_mm)
            gx10 = w10 * cx * (p_p0 + p_pm - p_00 - p_0m)
            gy10 = w10 * cy * (p_p0 + p_00 - p_pm - p_0m)
            gx01 = w01 * cx * (p_0p + p_00 - p_mp - p_m0)
            gy01 = w01 * cy * (p_0p + p_mp - p_00 - p_m0)
            gx11 = w11 * cx * (p_pp + p_p0 - p_0p - p_00)
            gy11 = w11 * cy * (p_pp + p_0p - p_p0 - p_00)

            div_v = cx * (gx10 + gx11 - gx00 - gx01) + cy * (gy01 + gy11 - gy00 - gy10)
            y[offset + m] = -div_v
        else
            cx = 0.25 * idx
            cy = 0.25 * idy
            cz = 0.25 * idz
            div_v = 0.0
            for dk in 0:1, dj in 0:1, di in 0:1
                ni = i + di
                nj = j + dj
                nk = k + dk
                w = LP.fourPI * max(chi[ni, nj, nk, 1], chi_floor)
                p000 = p[ni - 1, nj - 1, nk - 1, 1]
                p100 = p[ni, nj - 1, nk - 1, 1]
                p010 = p[ni - 1, nj, nk - 1, 1]
                p110 = p[ni, nj, nk - 1, 1]
                p001 = p[ni - 1, nj - 1, nk, 1]
                p101 = p[ni, nj - 1, nk, 1]
                p011 = p[ni - 1, nj, nk, 1]
                p111 = p[ni, nj, nk, 1]
                gx = w * cx * ((p100 + p110 + p101 + p111) - (p000 + p010 + p001 + p011))
                gy = w * cy * ((p010 + p110 + p011 + p111) - (p000 + p100 + p001 + p101))
                gz = w * cz * ((p001 + p101 + p011 + p111) - (p000 + p100 + p010 + p110))
                sx = di == 1 ? 1.0 : -1.0
                sy = dj == 1 ? 1.0 : -1.0
                sz = dk == 1 ? 1.0 : -1.0
                div_v += cx * sx * gx + cy * sy * gy + cz * sz * gz
            end
            y[offset + m] = -div_v
        end
    end
end

function _divE_ell_eligible(grid::LP.PICGrid, bc::LP.FieldBCConfig, do_smooth::Bool)::Bool
    do_smooth && return false
    AMReX.parallel_nprocs() > 1 && return false
    LP.n_levels(grid) == 1 || return false
    grid.config.use_body && return false
    outer_ax = LP._divE_outer_axes_active(grid)
    (outer_ax[1] || outer_ax[2] || outer_ax[3]) && return false
    max_d = grid.is_fake_2d ? 2 : 3
    @inbounds for d in 1:max_d
        grid.config.is_periodic[d] && continue
        for b in (bc.lo[d], bc.hi[d])
            ok = b == LP.BC_PERIODIC || b == LP.BC_OUTFLOW || b == LP.BC_ABSORB ||
                b == LP.BC_VACUUM || b == LP.BC_SILVER_MULLER || b == LP.BC_CONDUCTING
            ok || return false
        end
    end
    return true
end

function _build_divE_ell_cache(
        grid::LP.PICGrid, cell_map::_GpuCellDofCache, backend,
    )
    is_fake_2d = grid.is_fake_2d
    is_per = grid.config.is_periodic
    rx_d, ry_d, rz_d = grid.domain_bounds[1]
    xlo, xhi = first(rx_d), last(rx_d)
    ylo, yhi = first(ry_d), last(ry_d)
    zlo, zhi = first(rz_d), last(rz_d)
    nx = xhi - xlo + 1
    ny = yhi - ylo + 1
    nz = zhi - zlo + 1

    lm = cell_map.levels[1]
    n = lm.count
    hi = Array(lm.d_i)
    hj = Array(lm.d_j)
    hk = Array(lm.d_k)
    dof_of = Dict{NTuple{3, Int}, Int32}()
    sizehint!(dof_of, n)
    @inbounds for m in 1:n
        dof_of[(Int(hi[m]), Int(hj[m]), Int(hk[m]))] = Int32(m)
    end

    nst = is_fake_2d ? 9 : 27
    nbr_h = zeros(Int32, nst, n)
    kr = is_fake_2d ? (0:0) : (-1:1)
    @inbounds for m in 1:n
        ci = Int(hi[m])
        cj = Int(hj[m])
        ck = Int(hk[m])
        s = 0
        for dk in kr, dj in -1:1, di in -1:1
            s += 1
            ni = ci + di
            if ni < xlo
                ni = is_per[1] ? (ni + nx) : xlo
            elseif ni > xhi
                ni = is_per[1] ? (ni - nx) : xhi
            end
            nj = cj + dj
            if nj < ylo
                nj = is_per[2] ? (nj + ny) : ylo
            elseif nj > yhi
                nj = is_per[2] ? (nj - ny) : yhi
            end
            nk = ck
            if !is_fake_2d
                nk = ck + dk
                if nk < zlo
                    nk = is_per[3] ? (nk + nz) : zlo
                elseif nk > zhi
                    nk = is_per[3] ? (nk - nz) : zhi
                end
            end
            nbr_h[s, m] = get(dof_of, (ni, nj, nk), Int32(0))
        end
    end

    nbr_d = KA.allocate(backend, Int32, nst, n)
    n > 0 && copyto!(nbr_d, nbr_h)
    nb = min(256, max(1, cld(n, 256)))
    return _GpuDivEEllCache(
        cell_map,
        nbr_d,
        KA.zeros(backend, Float64, nst, n),
        KA.zeros(backend, Float64, n),
        KA.zeros(backend, Float64, n),
        KA.zeros(backend, Float64, n),
        KA.zeros(backend, Float64, n),
        KA.zeros(backend, Float64, n),
        KA.zeros(backend, Float64, n),
        KA.zeros(backend, Float64, nb),
        KA.zeros(backend, Float64, 15),
        Vector{Float64}(undef, 15),
        nst,
        n,
    )
end

function _get_divE_ell_cache(
        cache::_ImplicitGpuCache, grid::LP.PICGrid,
        cell_map::_GpuCellDofCache, backend, active_only::Bool,
    )
    existing = active_only ? cache.divE_ell_active : cache.divE_ell_all
    if existing !== nothing && existing.cell_map === cell_map
        return existing
    end
    built = _build_divE_ell_cache(grid, cell_map, backend)
    if active_only
        cache.divE_ell_active = built
    else
        cache.divE_ell_all = built
    end
    return built
end

@kernel function _assemble_divE_ell_2d_kernel!(
        A_val, @Const(d_chi),
        @Const(d_fab), @Const(d_i), @Const(d_j),
        @Const(cnt::Int), @Const(idx::Float64), @Const(idy::Float64),
        @Const(chi_floor::Float64),
        @Const(xlo::Int), @Const(xhi_n::Int), @Const(ylo::Int), @Const(yhi_n::Int),
        @Const(pec_xlo::Bool), @Const(pec_xhi::Bool),
        @Const(pec_ylo::Bool), @Const(pec_yhi::Bool),
    )
    m = @index(Global, Linear)
    @inbounds if m <= cnt
        f = Int(d_fab[m])
        i = Int(d_i[m])
        j = Int(d_j[m])
        chi = d_chi[f].arr
        cx2 = 0.25 * idx * idx
        cy2 = 0.25 * idy * idy
        for s in 1:9
            A_val[s, m] = 0.0
        end
        for dj in 0:1, di in 0:1
            ni = i + di
            nj = j + dj
            w = LP.fourPI * max(chi[ni, nj, 0, 1], chi_floor)
            zero_gy = (pec_xlo && ni == xlo) || (pec_xhi && ni == xhi_n)
            zero_gx = (pec_ylo && nj == ylo) || (pec_yhi && nj == yhi_n)
            wx2 = zero_gx ? 0.0 : (w * cx2)
            wy2 = zero_gy ? 0.0 : (w * cy2)
            sx0 = di == 0 ? 1.0 : -1.0
            sy0 = dj == 0 ? 1.0 : -1.0
            for oy in 0:1, ox in 0:1
                rx = di - 1 + ox
                ry = dj - 1 + oy
                s_idx = (rx + 1) + 3 * (ry + 1) + 1
                sx1 = ox == 1 ? 1.0 : -1.0
                sy1 = oy == 1 ? 1.0 : -1.0
                A_val[s_idx, m] += wx2 * sx0 * sx1 + wy2 * sy0 * sy1
            end
        end
    end
end

@kernel function _assemble_divE_ell_3d_kernel!(
        A_val, @Const(d_chi),
        @Const(d_fab), @Const(d_i), @Const(d_j), @Const(d_k),
        @Const(cnt::Int),
        @Const(idx::Float64), @Const(idy::Float64), @Const(idz::Float64),
        @Const(chi_floor::Float64),
        @Const(xlo::Int), @Const(xhi_n::Int),
        @Const(ylo::Int), @Const(yhi_n::Int),
        @Const(zlo::Int), @Const(zhi_n::Int),
        @Const(pec_xlo::Bool), @Const(pec_xhi::Bool),
        @Const(pec_ylo::Bool), @Const(pec_yhi::Bool),
        @Const(pec_zlo::Bool), @Const(pec_zhi::Bool),
    )
    m = @index(Global, Linear)
    @inbounds if m <= cnt
        f = Int(d_fab[m])
        i = Int(d_i[m])
        j = Int(d_j[m])
        k = Int(d_k[m])
        chi = d_chi[f].arr
        cx2 = 0.0625 * idx * idx
        cy2 = 0.0625 * idy * idy
        cz2 = 0.0625 * idz * idz
        for s in 1:27
            A_val[s, m] = 0.0
        end
        for dk in 0:1, dj in 0:1, di in 0:1
            ni = i + di
            nj = j + dj
            nk = k + dk
            w = LP.fourPI * max(chi[ni, nj, nk, 1], chi_floor)
            on_x = (pec_xlo && ni == xlo) || (pec_xhi && ni == xhi_n)
            on_y = (pec_ylo && nj == ylo) || (pec_yhi && nj == yhi_n)
            on_z = (pec_zlo && nk == zlo) || (pec_zhi && nk == zhi_n)
            wx2 = (on_y || on_z) ? 0.0 : (w * cx2)
            wy2 = (on_x || on_z) ? 0.0 : (w * cy2)
            wz2 = (on_x || on_y) ? 0.0 : (w * cz2)
            sx0 = di == 0 ? 1.0 : -1.0
            sy0 = dj == 0 ? 1.0 : -1.0
            sz0 = dk == 0 ? 1.0 : -1.0
            for oz in 0:1, oy in 0:1, ox in 0:1
                rx = di - 1 + ox
                ry = dj - 1 + oy
                rz = dk - 1 + oz
                s_idx = (rx + 1) + 3 * (ry + 1) + 9 * (rz + 1) + 1
                sx1 = ox == 1 ? 1.0 : -1.0
                sy1 = oy == 1 ? 1.0 : -1.0
                sz1 = oz == 1 ? 1.0 : -1.0
                A_val[s_idx, m] += wx2 * sx0 * sx1 + wy2 * sy0 * sy1 + wz2 * sz0 * sz1
            end
        end
    end
end

@kernel function _ell_minres_singleblock_kernel!(
        x, v_prev, v_curr, q_vec, w0, w1,
        @Const(b), @Const(A_val), @Const(nbr),
        @Const(nst::Int), @Const(n::Int), @Const(tol::Float64), @Const(itmax::Int),
    )
    tid = @index(Local, Linear)
    bs = @uniform @groupsize()[1]
    sh1 = @localmem Float64 256

    ab = 0.0
    i = tid
    @inbounds while i <= n
        bi = b[i]
        x[i] = 0.0
        v_prev[i] = 0.0
        w0[i] = 0.0
        w1[i] = 0.0
        v_curr[i] = bi
        ab += bi * bi
        i += bs
    end
    @inbounds sh1[tid] = ab
    @synchronize()
    s = bs ÷ 2
    while s > 0
        if tid <= s
            @inbounds sh1[tid] += sh1[tid + s]
        end
        @synchronize()
        s ÷= 2
    end
    beta1 = sqrt(@inbounds sh1[1])
    @synchronize()

    phi_bar = beta1
    tol_abs = tol * beta1
    if beta1 > 1.0e-300 && beta1 > tol_abs
        inv_b1 = 1.0 / beta1
        i = tid
        @inbounds while i <= n
            v_curr[i] *= inv_b1
            i += bs
        end
        @synchronize()

        beta_prev = 0.0
        c0 = 1.0
        s0 = 0.0
        c1 = 1.0
        s1 = 0.0

        for _ in 1:itmax
            acc_a = 0.0
            m = tid
            @inbounds while m <= n
                acc = 0.0
                for st in 1:nst
                    col = Int(nbr[st, m])
                    col > 0 && (acc += A_val[st, m] * v_curr[col])
                end
                q_vec[m] = acc
                acc_a += v_curr[m] * acc
                m += bs
            end
            @inbounds sh1[tid] = acc_a
            @synchronize()
            s = bs ÷ 2
            while s > 0
                if tid <= s
                    @inbounds sh1[tid] += sh1[tid + s]
                end
                @synchronize()
                s ÷= 2
            end
            alpha = @inbounds sh1[1]
            @synchronize()

            acc_b = 0.0
            m = tid
            @inbounds while m <= n
                qi = q_vec[m] - alpha * v_curr[m] - beta_prev * v_prev[m]
                q_vec[m] = qi
                acc_b += qi * qi
                m += bs
            end
            @inbounds sh1[tid] = acc_b
            @synchronize()
            s = bs ÷ 2
            while s > 0
                if tid <= s
                    @inbounds sh1[tid] += sh1[tid + s]
                end
                @synchronize()
                s ÷= 2
            end
            beta_next = sqrt(@inbounds sh1[1])
            @synchronize()

            eps_k = s0 * beta_prev
            delta_bar = c0 * beta_prev
            delta_k = c1 * delta_bar + s1 * alpha
            gamma_bar = -s1 * delta_bar + c1 * alpha
            gamma_k = hypot(gamma_bar, beta_next)
            gamma_k <= 1.0e-300 && break

            c2 = gamma_bar / gamma_k
            s2 = beta_next / gamma_k
            tau = c2 * phi_bar
            phi_bar = -s2 * phi_bar
            inv_gamma = 1.0 / gamma_k
            inv_bn = beta_next > 1.0e-300 ? (1.0 / beta_next) : 0.0

            m = tid
            @inbounds while m <= n
                vc = v_curr[m]
                w0m = w0[m]
                w1m = w1[m]
                wn = (vc - delta_k * w1m - eps_k * w0m) * inv_gamma
                x[m] += tau * wn
                w0[m] = w1m
                w1[m] = wn
                v_prev[m] = vc
                v_curr[m] = q_vec[m] * inv_bn
                m += bs
            end
            @synchronize()

            c0 = c1
            s0 = s1
            c1 = c2
            s1 = s2
            beta_prev = beta_next
            (abs(phi_bar) <= tol_abs || beta_next <= 1.0e-15 * beta1) && break
        end
    end
end

@kernel function _mb_minres_init_kernel!(
        x, v0, v1, w0, w1, part, @Const(b), @Const(n::Int),
    )
    tid = @index(Local, Linear)
    gid = @index(Group, Linear)
    bs = @uniform @groupsize()[1]
    nb = @uniform @ndrange()[1] ÷ bs
    sh = @localmem Float64 256
    acc = 0.0
    i = (gid - 1) * bs + tid
    stride = nb * bs
    @inbounds while i <= n
        bi = b[i]
        x[i] = 0.0
        v0[i] = 0.0
        w0[i] = 0.0
        w1[i] = 0.0
        v1[i] = bi
        acc += bi * bi
        i += stride
    end
    @inbounds sh[tid] = acc
    @synchronize()
    s = bs ÷ 2
    while s > 0
        if tid <= s
            @inbounds sh[tid] += sh[tid + s]
        end
        @synchronize()
        s ÷= 2
    end
    if tid == 1
        @inbounds part[gid] = sh[1]
    end
end

@kernel function _mb_minres_init_sc_kernel!(sc, @Const(part), @Const(nb::Int))
    tid = @index(Local, Linear)
    sh = @localmem Float64 256
    acc = 0.0
    i = tid
    @inbounds while i <= nb
        acc += part[i]
        i += 256
    end
    @inbounds sh[tid] = acc
    @synchronize()
    s = 128
    while s > 0
        if tid <= s
            @inbounds sh[tid] += sh[tid + s]
        end
        @synchronize()
        s ÷= 2
    end
    if tid == 1
        b1 = sqrt(sh[1])
        @inbounds begin
            sc[1] = 0.0
            sc[2] = 0.0
            sc[3] = 0.0
            sc[4] = 1.0
            sc[5] = 0.0
            sc[6] = 1.0
            sc[7] = 0.0
            sc[8] = b1
            sc[9] = 0.0
            sc[10] = 0.0
            sc[11] = 0.0
            sc[12] = 0.0
            sc[13] = 0.0
            sc[14] = b1
            sc[15] = 0.0
        end
    end
end

@kernel function _mb_minres_scale_v1_kernel!(v1, @Const(sc), @Const(n::Int))
    i = @index(Global, Linear)
    @inbounds if i <= n
        b1 = sc[14]
        b1 > 1.0e-300 && (v1[i] /= b1)
    end
end

@kernel function _mb_minres_spmv_alpha_s1_kernel!(
        q, part, @Const(A_val), @Const(nbr), @Const(v1), @Const(nst::Int), @Const(n::Int),
    )
    tid = @index(Local, Linear)
    gid = @index(Group, Linear)
    bs = @uniform @groupsize()[1]
    nb = @uniform @ndrange()[1] ÷ bs
    sh = @localmem Float64 256
    acc_a = 0.0
    m = (gid - 1) * bs + tid
    stride = nb * bs
    @inbounds while m <= n
        acc = 0.0
        for st in 1:nst
            col = Int(nbr[st, m])
            col > 0 && (acc += A_val[st, m] * v1[col])
        end
        q[m] = acc
        acc_a += v1[m] * acc
        m += stride
    end
    @inbounds sh[tid] = acc_a
    @synchronize()
    s = bs ÷ 2
    while s > 0
        if tid <= s
            @inbounds sh[tid] += sh[tid + s]
        end
        @synchronize()
        s ÷= 2
    end
    if tid == 1
        @inbounds part[gid] = sh[1]
    end
end

@kernel function _mb_minres_red_slot_kernel!(sc, @Const(slot::Int), @Const(part), @Const(nb::Int))
    tid = @index(Local, Linear)
    sh = @localmem Float64 256
    acc = 0.0
    i = tid
    @inbounds while i <= nb
        acc += part[i]
        i += 256
    end
    @inbounds sh[tid] = acc
    @synchronize()
    s = 128
    while s > 0
        if tid <= s
            @inbounds sh[tid] += sh[tid + s]
        end
        @synchronize()
        s ÷= 2
    end
    if tid == 1
        @inbounds sc[slot] = sh[1]
    end
end

@kernel function _mb_minres_orth_beta_s1_kernel!(
        q, part, @Const(v0), @Const(v1), @Const(sc), @Const(n::Int),
    )
    tid = @index(Local, Linear)
    gid = @index(Group, Linear)
    bs = @uniform @groupsize()[1]
    nb = @uniform @ndrange()[1] ÷ bs
    sh = @localmem Float64 256
    @inbounds begin
        bp = sc[1]
        al = sc[2]
    end
    acc_b = 0.0
    m = (gid - 1) * bs + tid
    stride = nb * bs
    @inbounds while m <= n
        qi = q[m] - al * v1[m] - bp * v0[m]
        q[m] = qi
        acc_b += qi * qi
        m += stride
    end
    @inbounds sh[tid] = acc_b
    @synchronize()
    s = bs ÷ 2
    while s > 0
        if tid <= s
            @inbounds sh[tid] += sh[tid + s]
        end
        @synchronize()
        s ÷= 2
    end
    if tid == 1
        @inbounds part[gid] = sh[1]
    end
end

@kernel function _mb_minres_qr_step_kernel!(sc, @Const(part), @Const(nb::Int), @Const(tol_abs::Float64))
    tid = @index(Local, Linear)
    sh = @localmem Float64 256
    acc = 0.0
    i = tid
    @inbounds while i <= nb
        acc += part[i]
        i += 256
    end
    @inbounds sh[tid] = acc
    @synchronize()
    s = 128
    while s > 0
        if tid <= s
            @inbounds sh[tid] += sh[tid + s]
        end
        @synchronize()
        s ÷= 2
    end
    if tid == 1
        @inbounds if sc[13] > 0.5
            sc[15] = 0.0
        else
            bn = sqrt(sh[1])
            bp = sc[1]
            al = sc[2]
            c0 = sc[4]
            s0 = sc[5]
            c1 = sc[6]
            s1 = sc[7]
            pb = sc[8]
            eps_k = s0 * bp
            dbar = c0 * bp
            dk = c1 * dbar + s1 * al
            gbar = -s1 * dbar + c1 * al
            gk = hypot(gbar, bn)
            if gk <= 1.0e-300
                sc[13] = 1.0
                sc[15] = 0.0
            else
                c2 = gbar / gk
                s2 = bn / gk
                tau = c2 * pb
                pb_new = -s2 * pb
                inv_g = 1.0 / gk
                sc[1] = bn
                sc[3] = bn > 1.0e-300 ? (1.0 / bn) : 0.0
                sc[4] = c1
                sc[5] = s1
                sc[6] = c2
                sc[7] = s2
                sc[8] = pb_new
                sc[9] = dk
                sc[10] = eps_k
                sc[11] = inv_g
                sc[12] = tau
                sc[15] = 1.0
                if abs(pb_new) <= tol_abs || bn <= 1.0e-15 * sc[14]
                    sc[13] = 1.0
                end
            end
        end
    end
end

@kernel function _mb_minres_update_xw_kernel!(x, v0, v1, w0, w1, @Const(q), @Const(sc), @Const(n::Int))
    m = @index(Global, Linear)
    @inbounds if m <= n && sc[15] > 0.5
        dk = sc[9]
        ek = sc[10]
        inv_g = sc[11]
        tau = sc[12]
        inv_bn = sc[3]
        vc = v1[m]
        w0m = w0[m]
        w1m = w1[m]
        wn = (vc - dk * w1m - ek * w0m) * inv_g
        x[m] += tau * wn
        w0[m] = w1m
        w1[m] = wn
        v0[m] = vc
        v1[m] = q[m] * inv_bn
    end
end

function _solve_divE_ell_minres!(
        ell::_GpuDivEEllCache, b_vec, grid::LP.PICGrid,
        cell_map::_GpuCellDofCache, d_chi, bc::LP.FieldBCConfig,
        chi_floor::Float64, tol::Float64, itmax::Int, backend,
    )
    n = ell.n
    lm = cell_map.levels[1]
    inv_dx = LP.inv_cell_size(grid, 0)
    rx_d, ry_d, rz_d = grid.domain_bounds[1]
    is_per = grid.config.is_periodic
    pec_xlo = !is_per[1] && bc.lo[1] == LP.BC_CONDUCTING
    pec_xhi = !is_per[1] && bc.hi[1] == LP.BC_CONDUCTING
    pec_ylo = !is_per[2] && bc.lo[2] == LP.BC_CONDUCTING
    pec_yhi = !is_per[2] && bc.hi[2] == LP.BC_CONDUCTING
    pec_zlo = !is_per[3] && bc.lo[3] == LP.BC_CONDUCTING
    pec_zhi = !is_per[3] && bc.hi[3] == LP.BC_CONDUCTING

    if grid.is_fake_2d
        _assemble_divE_ell_2d_kernel!(backend, 256)(
            ell.A_val, d_chi.entries, lm.d_fab, lm.d_i, lm.d_j,
            n, inv_dx[1], inv_dx[2], chi_floor,
            first(rx_d), last(rx_d) + 1, first(ry_d), last(ry_d) + 1,
            pec_xlo, pec_xhi, pec_ylo, pec_yhi; ndrange = n,
        )
    else
        _assemble_divE_ell_3d_kernel!(backend, 256)(
            ell.A_val, d_chi.entries, lm.d_fab, lm.d_i, lm.d_j, lm.d_k,
            n, inv_dx[1], inv_dx[2], inv_dx[3], chi_floor,
            first(rx_d), last(rx_d) + 1, first(ry_d), last(ry_d) + 1,
            first(rz_d), last(rz_d) + 1,
            pec_xlo, pec_xhi, pec_ylo, pec_yhi, pec_zlo, pec_zhi; ndrange = n,
        )
    end

    if n <= 8192
        _ell_minres_singleblock_kernel!(backend, 256)(
            ell.x, ell.v0, ell.v1, ell.q, ell.w0, ell.w1,
            b_vec, ell.A_val, ell.nbr, ell.nst, n, tol, itmax; ndrange = 256,
        )
        return ell.x
    end

    nb = length(ell.part)
    _mb_minres_init_kernel!(backend, 256)(
        ell.x, ell.v0, ell.v1, ell.w0, ell.w1, ell.part, b_vec, n; ndrange = nb * 256,
    )
    _mb_minres_init_sc_kernel!(backend, 256)(ell.sc, ell.part, nb; ndrange = 256)
    copyto!(ell.hsc, ell.sc)
    b1 = ell.hsc[14]
    tol_abs = tol * b1
    if b1 <= 1.0e-300 || b1 <= tol_abs
        return ell.x
    end
    _mb_minres_scale_v1_kernel!(backend, 256)(ell.v1, ell.sc, n; ndrange = n)

    check_every = 8
    for k in 1:itmax
        _mb_minres_spmv_alpha_s1_kernel!(backend, 256)(
            ell.q, ell.part, ell.A_val, ell.nbr, ell.v1, ell.nst, n; ndrange = nb * 256,
        )
        _mb_minres_red_slot_kernel!(backend, 256)(ell.sc, 2, ell.part, nb; ndrange = 256)
        _mb_minres_orth_beta_s1_kernel!(backend, 256)(
            ell.q, ell.part, ell.v0, ell.v1, ell.sc, n; ndrange = nb * 256,
        )
        _mb_minres_qr_step_kernel!(backend, 256)(ell.sc, ell.part, nb, tol_abs; ndrange = 256)
        _mb_minres_update_xw_kernel!(backend, 256)(
            ell.x, ell.v0, ell.v1, ell.w0, ell.w1, ell.q, ell.sc, n; ndrange = n,
        )
        if (k % check_every == 0) || (k == itmax)
            copyto!(ell.hsc, ell.sc)
            ell.hsc[13] > 0.5 && break
        end
    end
    return ell.x
end

@kernel function _build_divE_diag_inv_kernel!(
        d_inv, @Const(d_chi),
        @Const(d_fab), @Const(d_i), @Const(d_j), @Const(d_k),
        @Const(offset::Int), @Const(cnt::Int),
        @Const(inv_dx2_sum::Float64), @Const(c_wt::Float64),
        @Const(chi_floor::Float64), @Const(is_fake_2d::Bool),
        @Const(is_lev0_outer::Bool), @Const(dlo_c::NTuple{3, Int}), @Const(dhi_c::NTuple{3, Int}),
        @Const(outer_ax::NTuple{3, Bool}),
    )
    m = @index(Global, Linear)
    @inbounds if m <= cnt
        i = Int(d_i[m]); j = Int(d_j[m]); k = Int(d_k[m])
        if is_lev0_outer && LP._is_divE_outer_zero_cell(i, j, k, dlo_c, dhi_c, outer_ax)
            d_inv[offset + m] = 1.0
        else
            chi = d_chi[Int(d_fab[m])].arr
            if is_fake_2d
                chi_avg = 0.25 * (
                    max(Float64(chi[i, j, 0, 1]), chi_floor) +
                        max(Float64(chi[i + 1, j, 0, 1]), chi_floor) +
                        max(Float64(chi[i, j + 1, 0, 1]), chi_floor) +
                        max(Float64(chi[i + 1, j + 1, 0, 1]), chi_floor)
                )
            else
                chi_avg = 0.125 * (
                    max(Float64(chi[i, j, k, 1]), chi_floor) +
                        max(Float64(chi[i + 1, j, k, 1]), chi_floor) +
                        max(Float64(chi[i, j + 1, k, 1]), chi_floor) +
                        max(Float64(chi[i + 1, j + 1, k, 1]), chi_floor) +
                        max(Float64(chi[i, j, k + 1, 1]), chi_floor) +
                        max(Float64(chi[i + 1, j, k + 1, 1]), chi_floor) +
                        max(Float64(chi[i, j + 1, k + 1, 1]), chi_floor) +
                        max(Float64(chi[i + 1, j + 1, k + 1, 1]), chi_floor)
                )
            end
            d_inv[offset + m] = 1.0 / max(LP.fourPI * c_wt * chi_avg * inv_dx2_sum, 1.0e-30)
        end
    end
end

struct _GpuDivEDiagPrecondOp{GV <: AbstractVector{Float64}}
    d_inv::GV
    ncells::Int
end
Base.eltype(::Type{<:_GpuDivEDiagPrecondOp}) = Float64
Base.eltype(::_GpuDivEDiagPrecondOp) = Float64
Base.size(op::_GpuDivEDiagPrecondOp) = (op.ncells, op.ncells)
Base.size(op::_GpuDivEDiagPrecondOp, ::Integer) = op.ncells
function LinearAlgebra.mul!(y::AbstractVector{Float64}, op::_GpuDivEDiagPrecondOp, x::AbstractVector{Float64})
    ydata = _vec_data(y)
    xdata = _vec_data(x)
    @. ydata = op.d_inv * xdata
    return y
end

struct _GpuDivELinearOp{CM <: _GpuCellDofCache, B}
    sim::LP.ImplicitPICSimulation
    cell_map::CM
    backend::B
    ncells::Int
end
Base.eltype(::Type{<:_GpuDivELinearOp}) = Float64
Base.eltype(::_GpuDivELinearOp) = Float64
Base.size(op::_GpuDivELinearOp) = (op.ncells, op.ncells)
Base.size(op::_GpuDivELinearOp, ::Integer) = op.ncells
function LinearAlgebra.mul!(y::AbstractVector{Float64}, op::_GpuDivELinearOp, x::AbstractVector{Float64})
    sim = op.sim
    grid = sim.grid
    cfg = sim.solver_cfg
    nlev = LP.n_levels(grid)
    is_fake_2d = grid.is_fake_2d
    do_smooth = cfg.smooth_E && cfg.n_smooth_E > 0
    chi_floor = sim.chi_floor_ref[]
    xdata = _vec_data(x)
    ydata = _vec_data(y)
    cell_map = op.cell_map
    backend = op.backend
    use_fused = !do_smooth && !grid.config.use_body && all(grid.config.is_periodic)
    outer_ax = LP._divE_outer_axes_active(grid)
    has_outer = outer_ax[1] || outer_ax[2] || outer_ax[3]
    rx_dom, ry_dom, rz_dom = grid.domain_bounds[1]
    dlo_c = (first(rx_dom), first(ry_dom), first(rz_dom))
    dhi_c = (last(rx_dom), last(ry_dom), last(rz_dom))

    for lev in 0:(nlev - 1)
        phi_mf = sim.center_divE_in[lev + 1]
        lm = cell_map.levels[lev + 1]
        if lm.count > 0
            d_phi = _get_desc(phi_mf)
            _unpack_cell_mf_kernel!(backend, 256)(
                d_phi.entries, xdata, lm.d_fab, lm.d_i, lm.d_j, lm.d_k,
                lm.offset, lm.count; ndrange = lm.count,
            )
        end
        LP.apply_pe_zero_gradient_bc!(grid, lev, phi_mf)
        inv_dx = LP.inv_cell_size(grid, lev)
        chi_mf = sim.node_chi[lev + 1]

        if use_fused
            if lm.count > 0
                d_phi = _get_desc(phi_mf)
                d_chi = _get_desc(chi_mf)
                _fused_divE_matvec_kernel!(backend, 256)(
                    ydata, d_phi.entries, d_chi.entries,
                    lm.d_fab, lm.d_i, lm.d_j, lm.d_k,
                    lm.offset, lm.count, inv_dx[1], inv_dx[2], inv_dx[3],
                    chi_floor, is_fake_2d; ndrange = lm.count,
                )
            end
        else
            gphi_mf = sim.node_grad_phi[lev + 1]
            LP.grad_center_to_node!(phi_mf, gphi_mf, inv_dx; is_fake_2d = is_fake_2d)
            LP.apply_node_E_bc!(grid, lev, gphi_mf, sim.field_bc; clamp_lev_boundary = (lev == 0), homogeneous = true)
            _gpu_zero_divE_outer_normal!(gphi_mf, grid, lev, backend)

            if do_smooth
                g_reg = sim.node_matvec_in[lev + 1]
                ng = Int(AMReX.n_grow(gphi_mf))
                AMReX.copy!(g_reg, gphi_mf, 0, 0, 3, ng)
                LP.apply_ec_smooth!(
                    gphi_mf, sim.smooth_scratch3[lev + 1],
                    grid, lev, cfg.n_smooth_E, cfg.coef_smooth_E,
                )
                LP.apply_node_E_bc!(grid, lev, gphi_mf, sim.field_bc; clamp_lev_boundary = (lev == 0), homogeneous = true)
                _gpu_zero_divE_outer_normal!(gphi_mf, grid, lev, backend)

                d_g, fdims = _get_desc_and_fabdims(gphi_mf)
                d_reg = _get_desc(g_reg)
                d_chi = _get_desc(chi_mf)
                mx = Int(fdims[1])
                my = Int(fdims[2])
                mz = Int(fdims[3])
                _launch_3d!(
                    _weight_grad_phi_kernel!, backend, mx, my, mz, d_g.n_fabs,
                    d_g, d_chi, _FT(chi_floor), mx, my, mz, d_g.n_fabs,
                )
                _launch_3d!(
                    _weight_grad_phi_kernel!, backend, mx, my, mz, d_reg.n_fabs,
                    d_reg, d_chi, _FT(chi_floor), mx, my, mz, d_reg.n_fabs,
                )

                reg = LP._divE_smooth_reg(cfg)
                LP.apply_ec_smooth!(
                    gphi_mf, sim.smooth_scratch3[lev + 1],
                    grid, lev, cfg.n_smooth_E, cfg.coef_smooth_E,
                )
                LP.apply_node_E_bc!(grid, lev, gphi_mf, sim.field_bc; clamp_lev_boundary = (lev == 0), homogeneous = true)
                AMReX.lincomb!(
                    gphi_mf, 1.0 - reg, gphi_mf, 0,
                    reg, g_reg, 0, 0, 3, ng,
                )
                LP.apply_node_E_bc!(grid, lev, gphi_mf, sim.field_bc; clamp_lev_boundary = (lev == 0), homogeneous = true)
                _gpu_zero_divE_outer_normal!(gphi_mf, grid, lev, backend)
            else
                d_g, fdims = _get_desc_and_fabdims(gphi_mf)
                d_chi = _get_desc(chi_mf)
                mx = Int(fdims[1])
                my = Int(fdims[2])
                mz = Int(fdims[3])
                _launch_3d!(
                    _weight_grad_phi_kernel!, backend, mx, my, mz, d_g.n_fabs,
                    d_g, d_chi, _FT(chi_floor), mx, my, mz, d_g.n_fabs,
                )
            end

            LP.div_node_to_center!(gphi_mf, sim.center_divE_out[lev + 1], inv_dx; is_fake_2d = is_fake_2d)

            if lm.count > 0
                d_out = _get_desc(sim.center_divE_out[lev + 1])
                _pack_cell_mf_kernel!(backend, 256)(
                    ydata, d_out.entries, lm.d_fab, lm.d_i, lm.d_j, lm.d_k,
                    lm.offset, lm.count, -1.0; ndrange = lm.count,
                )
                if lev == 0 && has_outer
                    _apply_divE_outer_identity_kernel!(backend, 256)(
                        ydata, xdata, lm.d_i, lm.d_j, lm.d_k,
                        lm.offset, lm.count, dlo_c, dhi_c, outer_ax; ndrange = lm.count,
                    )
                end
            end
        end
    end
    return y
end

function LP._gpu_divE_cleaning!(sim::LP.ImplicitPICSimulation, dt::Float64, active_only::Bool)::Nothing
    grid = sim.grid
    cfg = sim.solver_cfg
    if cfg.divE_method === :center_mm
        return _gpu_divE_cleaning_center_mm!(sim, dt, active_only)
    end
    nlev = LP.n_levels(grid)
    is_fake_2d = grid.is_fake_2d
    do_smooth = cfg.smooth_E && cfg.n_smooth_E > 0

    _with_ext_stream(; sync_on_exit = true) do
        backend = _grid_backend(grid)
        for lev in 0:(nlev - 1)
            inv_dx = LP.inv_cell_size(grid, lev)
            LP.div_node_to_center!(sim.node_E[lev + 1], sim.center_div_E[lev + 1], inv_dx; is_fake_2d = is_fake_2d)
        end

        cache = _get_implicit_cache(sim, backend)
        bmode = sim.field_bc.body_mode != LP.BODY_NONE ? sim.field_bc.body_mode : grid.config.body_field_bc
        exclude_body = grid.config.use_body && bmode != LP.BODY_INSULATING && bmode != LP.BODY_NONE
        cell_map = _get_cell_dof_cache(cache, grid, backend, active_only, exclude_body)
        ncells = cell_map.n_cells
        total_ncells = AMReX.parallel_nprocs() > 1 ? AMReX.parallel_reduce_sum_long(Int64(ncells)) : Int64(ncells)
        total_ncells == 0 && return nothing

        if length(cache.divE_b_vec) != ncells
            cache.divE_b_vec = KA.zeros(backend, Float64, ncells)
        end
        b_vec = cache.divE_b_vec
        d_inv_vec = KA.allocate(backend, Float64, ncells)
        MDV = AMReX.GenericMPIDistVector{Float64, typeof(b_vec)}

        use_mlmg = (cfg.divE_solver === :mlmg && !active_only)
        use_ell = !use_mlmg && _divE_ell_eligible(grid, sim.field_bc, do_smooth)
        is_sym = !use_mlmg && !use_ell && LP._divE_is_symmetric(grid, sim.field_bc, do_smooth)

        divE_tol_eff = _FT === Float32 ? max(cfg.divE_tol, 1.0e-4) : cfg.divE_tol
        did_shift = false
        outer_ax = LP._divE_outer_axes_active(grid)
        has_outer = outer_ax[1] || outer_ax[2] || outer_ax[3]
        rx_dom, ry_dom, rz_dom = grid.domain_bounds[1]
        dlo_c = (first(rx_dom), first(ry_dom), first(rz_dom))
        dhi_c = (last(rx_dom), last(ry_dom), last(rz_dom))
        bc_div = sim.body_collar
        mask_collar = LP._has_active_collar(bc_div) && bc_div.mask_divE
        mask_thresh = mask_collar ? bc_div.mask_divE_threshold : 1.0
        bc_val_div = mask_collar ? bc_div : LP.BodyCollarConfig()
        bcenter = grid.config.body_center

        for _ in 1:cfg.n_divE_iter
            chi_max = _gpu_deposit_divE_charge_and_chi!(sim, backend)
            chi_max <= 0.0 && return nothing
            sim.chi_floor_ref[] = 1.0e-12 * chi_max

            for lev in 0:(nlev - 1)
                cDivE = sim.center_div_E[lev + 1]
                cRhs = sim.center_divE_rhs[lev + 1]
                is_lev0_outer = (lev == 0) && has_outer
                if do_smooth
                    n_sm = sim.node_smooth_E[lev + 1]
                    AMReX.set_val!(n_sm, 0.0)
                    AMReX.copy!(n_sm, sim.node_net_charge[lev + 1], 0, 0, 1, Int(AMReX.n_grow(n_sm)))
                    LP.apply_ec_smooth!(n_sm, sim.smooth_scratch3[lev + 1], grid, lev, cfg.n_smooth_E, cfg.coef_smooth_E)
                    LP.average_node_to_center!(n_sm, cRhs; is_fake_2d = is_fake_2d)
                else
                    LP.average_node_to_center!(sim.node_net_charge[lev + 1], cRhs; is_fake_2d = is_fake_2d)
                end

                d_r = _get_desc(cRhs)
                d_de = _get_desc(cDivE)
                d_cs = _get_desc(grid.cell_status[lev + 1])
                plo_d = LP.prob_lo(grid, lev)
                dx_d = LP.cell_size(grid, lev)
                z_mid = plo_d[3] + 0.5 * dx_d[3]
                mx = Int(d_r.max_valid_dims[1])
                my = Int(d_r.max_valid_dims[2])
                mz = Int(d_r.max_valid_dims[3])
                _launch_3d!(
                    _divE_rhs_kernel!, backend, mx, my, mz, d_r.n_fabs,
                    d_r, d_de, d_cs, exclude_body,
                    is_lev0_outer, dlo_c, dhi_c, outer_ax,
                    mask_collar, mask_thresh, plo_d, dx_d, z_mid, bcenter, is_fake_2d, bc_val_div,
                    mx, my, mz, d_r.n_fabs,
                )
                lm = cell_map.levels[lev + 1]
                if lm.count > 0
                    _pack_divE_rhs_and_act_kernel!(backend, 256)(
                        b_vec, d_inv_vec, d_r.entries, lm.d_fab, lm.d_i, lm.d_j, lm.d_k,
                        lm.offset, lm.count,
                        is_lev0_outer, dlo_c, dhi_c, outer_ax,
                        mask_collar, mask_thresh, plo_d, dx_d, z_mid, bcenter, is_fake_2d, bc_val_div;
                        ndrange = lm.count,
                    )
                end
            end

            if !active_only && (all(grid.config.is_periodic) || use_mlmg || has_outer || mask_collar)
                glob_act = LP._mpi_sum(sum(d_inv_vec))
                if glob_act > 0.0
                    b_mean = LP._mpi_sum(dot(b_vec, d_inv_vec)) / glob_act
                    @. b_vec -= b_mean * d_inv_vec
                    if use_mlmg
                        for lev in 0:(nlev - 1)
                            d_r = _get_desc(sim.center_divE_rhs[lev + 1])
                            d_cs = _get_desc(grid.cell_status[lev + 1])
                            plo_d = LP.prob_lo(grid, lev)
                            dx_d = LP.cell_size(grid, lev)
                            z_mid = plo_d[3] + 0.5 * dx_d[3]
                            is_lev0_outer = (lev == 0) && has_outer
                            mx = Int(d_r.max_valid_dims[1])
                            my = Int(d_r.max_valid_dims[2])
                            mz = Int(d_r.max_valid_dims[3])
                            _launch_3d!(
                                _sub_scalar_kernel!, backend, mx, my, mz, d_r.n_fabs,
                                d_r, d_cs, _FT(b_mean), exclude_body,
                                is_lev0_outer, dlo_c, dhi_c, outer_ax,
                                mask_collar, mask_thresh, plo_d, dx_d, z_mid, bcenter, is_fake_2d, bc_val_div,
                                mx, my, mz, d_r.n_fabs,
                            )
                        end
                    end
                end
            end

            b_norm = sqrt(LP._mpi_sum(dot(b_vec, b_vec)))
            if b_norm <= divE_tol_eff
                did_shift = false
                break
            end

            if use_mlmg
                _gpu_solve_divE_mlmg!(sim, backend)
                for lev in 0:(nlev - 1)
                    phi_mf = sim.center_phi[lev + 1]
                    LP.apply_pe_zero_gradient_bc!(grid, lev, phi_mf)
                    inv_dx = LP.inv_cell_size(grid, lev)
                    LP.grad_center_to_node!(phi_mf, sim.node_grad_phi[lev + 1], inv_dx; is_fake_2d = is_fake_2d)
                    LP.apply_node_E_bc!(grid, lev, sim.node_grad_phi[lev + 1], sim.field_bc; clamp_lev_boundary = (lev == 0), homogeneous = true)
                    _gpu_zero_divE_outer_normal!(sim.node_grad_phi[lev + 1], grid, lev, backend)
                    if do_smooth
                        LP.apply_ec_smooth!(
                            sim.node_grad_phi[lev + 1], sim.smooth_scratch3[lev + 1],
                            grid, lev, cfg.n_smooth_E, cfg.coef_smooth_E,
                        )
                        LP.apply_node_E_bc!(grid, lev, sim.node_grad_phi[lev + 1], sim.field_bc; clamp_lev_boundary = (lev == 0), homogeneous = true)
                        _gpu_zero_divE_outer_normal!(sim.node_grad_phi[lev + 1], grid, lev, backend)
                    end
                end
            else
                if use_ell
                    ell = _get_divE_ell_cache(cache, grid, cell_map, backend, active_only)
                    d_chi = _get_desc(sim.node_chi[1])
                    phi_sol = _solve_divE_ell_minres!(
                        ell, b_vec, grid, cell_map, d_chi, sim.field_bc,
                        sim.chi_floor_ref[], divE_tol_eff, cfg.divE_max_iter, backend,
                    )
                else
                    for lev in 0:(nlev - 1)
                        AMReX.set_val!(sim.center_divE_in[lev + 1], 0.0)
                    end
                    c_wt_div = is_fake_2d ? 1.0 : 0.5
                    chi_floor = sim.chi_floor_ref[]
                    for lev in 0:(nlev - 1)
                        lm = cell_map.levels[lev + 1]
                        lm.count == 0 && continue
                        inv_dx = LP.inv_cell_size(grid, lev)
                        inv_dx2_sum = inv_dx[1]^2 + inv_dx[2]^2 + (is_fake_2d ? 0.0 : inv_dx[3]^2)
                        d_chi_l = _get_desc(sim.node_chi[lev + 1])
                        _build_divE_diag_inv_kernel!(backend, 256)(
                            d_inv_vec, d_chi_l.entries,
                            lm.d_fab, lm.d_i, lm.d_j, lm.d_k,
                            lm.offset, lm.count, inv_dx2_sum, c_wt_div, chi_floor, is_fake_2d,
                            (lev == 0) && has_outer, dlo_c, dhi_c, outer_ax;
                            ndrange = lm.count,
                        )
                    end
                    A_div = _GpuDivELinearOp(sim, cell_map, backend, ncells)
                    P_div = _GpuDivEDiagPrecondOp(d_inv_vec, ncells)
                    mem = is_sym ? 0 : (cfg.divE_max_iter > 25 ? min(20, cfg.divE_max_iter) : max(1, cfg.divE_max_iter))
                    phi_sol = LP._krylov_divE_solve!(
                        cache, A_div, MDV(b_vec), P_div,
                        is_sym, divE_tol_eff, cfg.divE_max_iter, mem, (cfg.divE_max_iter > 25),
                    ).data
                end
                for lev in 0:(nlev - 1)
                    phi_mf = sim.center_phi[lev + 1]
                    AMReX.set_val!(phi_mf, 0.0)
                    lm = cell_map.levels[lev + 1]
                    if lm.count > 0
                        d_phi = _get_desc(phi_mf)
                        _unpack_cell_mf_kernel!(backend, 256)(
                            d_phi.entries, phi_sol, lm.d_fab, lm.d_i, lm.d_j, lm.d_k,
                            lm.offset, lm.count; ndrange = lm.count,
                        )
                    end
                    LP.apply_pe_zero_gradient_bc!(grid, lev, phi_mf)
                    inv_dx = LP.inv_cell_size(grid, lev)
                    LP.grad_center_to_node!(phi_mf, sim.node_grad_phi[lev + 1], inv_dx; is_fake_2d = is_fake_2d)
                    LP.apply_node_E_bc!(grid, lev, sim.node_grad_phi[lev + 1], sim.field_bc; clamp_lev_boundary = (lev == 0), homogeneous = true)
                    _gpu_zero_divE_outer_normal!(sim.node_grad_phi[lev + 1], grid, lev, backend)
                    if do_smooth
                        LP.apply_ec_smooth!(
                            sim.node_grad_phi[lev + 1], sim.smooth_scratch3[lev + 1],
                            grid, lev, cfg.n_smooth_E, cfg.coef_smooth_E,
                        )
                        LP.apply_node_E_bc!(grid, lev, sim.node_grad_phi[lev + 1], sim.field_bc; clamp_lev_boundary = (lev == 0), homogeneous = true)
                        _gpu_zero_divE_outer_normal!(sim.node_grad_phi[lev + 1], grid, lev, backend)
                    end
                end
            end

            for sp in sim.species
                _gpu_shift_particles_divE!(
                    sp, grid, sim.node_grad_phi, cfg.divE_shift_mode, cfg.divE_max_shift, backend;
                    body_collar = sim.body_collar,
                )
            end
            did_shift = true
        end

        if did_shift
            _gpu_deposit_divE_charge_and_chi!(sim, backend)
        end
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Mode 2: Exact Energy- & Charge-Conserving Nonlinear Implicit PIC
# ---------------------------------------------------------------------------

@inline function _deposit_esirkepov_single_cell_atomic!(
        j_arr::AMReX.OffsetDeviceArray4{FT},
        i0::Int, j0::Int, k0::Int,
        f0x::FT, f1x::FT,
        f0y::FT, f1y::FT,
        f0z::FT, f1z::FT,
        q::FT, vx::FT, vy::FT, vz::FT,
        seg_weight::FT, inv_vol::FT, is_fake_2d::Bool,
    ) where {FT <: AbstractFloat}
    z0 = zero(FT)
    one_t = one(FT)
    half = FT(0.5)
    c_base = q * seg_weight * inv_vol
    @inbounds if is_fake_2d
        cx = half * c_base * vx
        if cx != z0
            fmy = half * (f0y + f1y)
            wy0 = cx * (one_t - fmy)
            wy1 = cx * fmy
            _atomic_add_od4!(j_arr, i0, j0, 0, 1, wy0)
            _atomic_add_od4!(j_arr, i0 + 1, j0, 0, 1, wy0)
            _atomic_add_od4!(j_arr, i0, j0 + 1, 0, 1, wy1)
            _atomic_add_od4!(j_arr, i0 + 1, j0 + 1, 0, 1, wy1)
        end
        cy = half * c_base * vy
        if cy != z0
            fmx = half * (f0x + f1x)
            wx0 = cy * (one_t - fmx)
            wx1 = cy * fmx
            _atomic_add_od4!(j_arr, i0, j0, 0, 2, wx0)
            _atomic_add_od4!(j_arr, i0, j0 + 1, 0, 2, wx0)
            _atomic_add_od4!(j_arr, i0 + 1, j0, 0, 2, wx1)
            _atomic_add_od4!(j_arr, i0 + 1, j0 + 1, 0, 2, wx1)
        end
        cz = c_base * vz
        if cz != z0
            w00, w10, w01, w11 = LP._single_cell_transverse_weights(f0x, f1x, f0y, f1y)
            _atomic_add_od4!(j_arr, i0, j0, 0, 3, cz * w00)
            _atomic_add_od4!(j_arr, i0 + 1, j0, 0, 3, cz * w10)
            _atomic_add_od4!(j_arr, i0, j0 + 1, 0, 3, cz * w01)
            _atomic_add_od4!(j_arr, i0 + 1, j0 + 1, 0, 3, cz * w11)
        end
    else
        cx = half * c_base * vx
        if cx != z0
            wyz00, wyz10, wyz01, wyz11 = LP._single_cell_transverse_weights(f0y, f1y, f0z, f1z)
            _atomic_add_od4!(j_arr, i0, j0, k0, 1, cx * wyz00)
            _atomic_add_od4!(j_arr, i0 + 1, j0, k0, 1, cx * wyz00)
            _atomic_add_od4!(j_arr, i0, j0 + 1, k0, 1, cx * wyz10)
            _atomic_add_od4!(j_arr, i0 + 1, j0 + 1, k0, 1, cx * wyz10)
            _atomic_add_od4!(j_arr, i0, j0, k0 + 1, 1, cx * wyz01)
            _atomic_add_od4!(j_arr, i0 + 1, j0, k0 + 1, 1, cx * wyz01)
            _atomic_add_od4!(j_arr, i0, j0 + 1, k0 + 1, 1, cx * wyz11)
            _atomic_add_od4!(j_arr, i0 + 1, j0 + 1, k0 + 1, 1, cx * wyz11)
        end
        cy = half * c_base * vy
        if cy != z0
            wzx00, wzx10, wzx01, wzx11 = LP._single_cell_transverse_weights(f0z, f1z, f0x, f1x)
            _atomic_add_od4!(j_arr, i0, j0, k0, 2, cy * wzx00)
            _atomic_add_od4!(j_arr, i0, j0 + 1, k0, 2, cy * wzx00)
            _atomic_add_od4!(j_arr, i0, j0, k0 + 1, 2, cy * wzx10)
            _atomic_add_od4!(j_arr, i0, j0 + 1, k0 + 1, 2, cy * wzx10)
            _atomic_add_od4!(j_arr, i0 + 1, j0, k0, 2, cy * wzx01)
            _atomic_add_od4!(j_arr, i0 + 1, j0 + 1, k0, 2, cy * wzx01)
            _atomic_add_od4!(j_arr, i0 + 1, j0, k0 + 1, 2, cy * wzx11)
            _atomic_add_od4!(j_arr, i0 + 1, j0 + 1, k0 + 1, 2, cy * wzx11)
        end
        cz = half * c_base * vz
        if cz != z0
            wxy00, wxy10, wxy01, wxy11 = LP._single_cell_transverse_weights(f0x, f1x, f0y, f1y)
            _atomic_add_od4!(j_arr, i0, j0, k0, 3, cz * wxy00)
            _atomic_add_od4!(j_arr, i0, j0, k0 + 1, 3, cz * wxy00)
            _atomic_add_od4!(j_arr, i0 + 1, j0, k0, 3, cz * wxy10)
            _atomic_add_od4!(j_arr, i0 + 1, j0, k0 + 1, 3, cz * wxy10)
            _atomic_add_od4!(j_arr, i0, j0 + 1, k0, 3, cz * wxy01)
            _atomic_add_od4!(j_arr, i0, j0 + 1, k0 + 1, 3, cz * wxy01)
            _atomic_add_od4!(j_arr, i0 + 1, j0 + 1, k0, 3, cz * wxy11)
            _atomic_add_od4!(j_arr, i0 + 1, j0 + 1, k0 + 1, 3, cz * wxy11)
        end
    end
    return nothing
end

@inline function _deposit_esirkepov_split_atomic!(
        j_arr::AMReX.OffsetDeviceArray4{FT},
        x0::NTuple{3, FT}, x1::NTuple{3, FT},
        q::FT, vx::FT, vy::FT, vz::FT,
        dt_frac::FT, plo::NTuple{3, FT}, inv_dx::NTuple{3, FT},
        inv_vol::FT, is_fake_2d::Bool,
    ) where {FT <: AbstractFloat}
    z0 = zero(FT)
    one_t = one(FT)
    sx0 = (x0[1] - plo[1]) * inv_dx[1]
    sy0 = (x0[2] - plo[2]) * inv_dx[2]
    sz0 = is_fake_2d ? z0 : (x0[3] - plo[3]) * inv_dx[3]

    sx1 = (x1[1] - plo[1]) * inv_dx[1]
    sy1 = (x1[2] - plo[2]) * inv_dx[2]
    sz1 = is_fake_2d ? z0 : (x1[3] - plo[3]) * inv_dx[3]

    ix = unsafe_trunc(Int, floor(sx0))
    iy = unsafe_trunc(Int, floor(sy0))
    iz = is_fake_2d ? 0 : unsafe_trunc(Int, floor(sz0))

    ix1 = unsafe_trunc(Int, floor(sx1))
    iy1 = unsafe_trunc(Int, floor(sy1))
    iz1 = is_fake_2d ? 0 : unsafe_trunc(Int, floor(sz1))

    if ix == ix1 && iy == iy1 && iz == iz1
        _deposit_esirkepov_single_cell_atomic!(
            j_arr, ix, iy, iz,
            sx0 - ix, sx1 - ix,
            sy0 - iy, sy1 - iy,
            is_fake_2d ? z0 : (sz0 - iz), is_fake_2d ? z0 : (sz1 - iz),
            q, vx, vy, vz, dt_frac, inv_vol, is_fake_2d,
        )
    else
        dsx = sx1 - sx0
        dsy = sy1 - sy0
        dsz = is_fake_2d ? z0 : (sz1 - sz0)

        (dsx < z0 && sx0 == ix) && (ix -= 1)
        (dsy < z0 && sy0 == iy) && (iy -= 1)
        (!is_fake_2d && dsz < z0 && sz0 == iz) && (iz -= 1)

        tau = z0
        eps_t = FT <: Float32 ? Float32(1.0e-6) : 1.0e-15
        eps_c = FT <: Float32 ? Float32(1.0e-6) : 1.0e-14
        two_t = FT(2.0)
        for _ in 1:64
            tx = LP._next_cell_crossing_tau(sx0, dsx, ix)
            ty = LP._next_cell_crossing_tau(sy0, dsy, iy)
            tz = is_fake_2d ? two_t : LP._next_cell_crossing_tau(sz0, dsz, iz)

            t_next = min(one_t, min(tx, min(ty, tz)))
            dtau = t_next - tau
            if dtau > z0
                f0x = clamp(sx0 + tau * dsx - ix, z0, one_t)
                f1x = clamp(sx0 + t_next * dsx - ix, z0, one_t)
                f0y = clamp(sy0 + tau * dsy - iy, z0, one_t)
                f1y = clamp(sy0 + t_next * dsy - iy, z0, one_t)
                f0z = is_fake_2d ? z0 : clamp(sz0 + tau * dsz - iz, z0, one_t)
                f1z = is_fake_2d ? z0 : clamp(sz0 + t_next * dsz - iz, z0, one_t)

                _deposit_esirkepov_single_cell_atomic!(
                    j_arr, ix, iy, iz, f0x, f1x, f0y, f1y, f0z, f1z,
                    q, vx, vy, vz, dt_frac * dtau, inv_vol, is_fake_2d,
                )
            end

            t_next >= one_t - eps_t && break
            tau = t_next
            tx <= t_next + eps_c && (ix += dsx > z0 ? 1 : -1)
            ty <= t_next + eps_c && (iy += dsy > z0 ? 1 : -1)
            (!is_fake_2d && tz <= t_next + eps_c) && (iz += dsz > z0 ? 1 : -1)
        end
    end
    return nothing
end

@kernel function _push_esirkepov_subcycled_tile_kernel!(
        E_arr::AMReX.OffsetDeviceArray4{FT},
        B_arr::AMReX.OffsetDeviceArray4{FT},
        j_arr::AMReX.OffsetDeviceArray4{FT},
        soa, @Const(np::Int), @Const(is_neutral::Bool), @Const(qom::FT), @Const(q_factor::FT),
        @Const(plo::NTuple{3, FT}), @Const(phi::NTuple{3, FT}), @Const(L::NTuple{3, FT}),
        @Const(inv_dx::NTuple{3, FT}), @Const(inv_vol::FT), @Const(dt::FT),
        @Const(fab_lo::NTuple{3, FT}), @Const(fab_hi::NTuple{3, FT}),
        @Const(safe_lo::NTuple{3, FT}), @Const(safe_hi::NTuple{3, FT}),
        @Const(safe_node::NTuple{3, Int}),
        @Const(is_fake_2d::Bool), @Const(is_per::NTuple{3, Bool}),
        @Const(use_body::Bool), @Const(bcenter::NTuple{3, FT}),
        @Const(body_radius::FT), @Const(brad2::FT),
        @Const(bshape::BS), @Const(bblo::NTuple{3, FT}), @Const(bbhi::NTuple{3, FT}), @Const(dx_min::FT),
        @Const(pbc::LP.ParticleBCConfig), @Const(commit::Bool),
        @Const(defer_body_bc::Bool), @Const(is_pos_charge::Bool),
        @Const(cfl_max::FT), @Const(wc_dt_max::FT),
        @Const(picard_tol::FT), @Const(picard_max_iter::Int), @Const(max_substeps::Int),
        @Const(relativistic::Bool), @Const(pusher::LP.PusherType),
    ) where {FT <: AbstractFloat, BS <: Union{Nothing, LP.AbstractGeoShape}}
    p = @index(Global, Linear)
    @inbounds if p <= np
        id = soa.idcpu[p]
        if AMReX.is_valid_idcpu(id)
            z0 = zero(FT)
            one_t = one(FT)
            half = FT(0.5)
            x_cur = soa.px[p]
            y_cur = soa.py[p]
            z_cur = is_fake_2d ? z0 : soa.pz[p]
            u_cur = soa.real[2][p]
            v_cur = soa.real[3][p]
            w_cur = soa.real[4][p]

            if is_neutral
                if commit
                    if relativistic
                        inv_g0 = one_t / sqrt(one_t + u_cur * u_cur + v_cur * v_cur + w_cur * w_cur)
                        soa.px[p] = x_cur + (u_cur * inv_g0) * dt
                        soa.py[p] = y_cur + (v_cur * inv_g0) * dt
                        if !is_fake_2d
                            soa.pz[p] = z_cur + (w_cur * inv_g0) * dt
                        end
                    else
                        soa.px[p] = x_cur + u_cur * dt
                        soa.py[p] = y_cur + v_cur * dt
                        if !is_fake_2d
                            soa.pz[p] = z_cur + w_cur * dt
                        end
                    end
                    LP.apply_particle_domain_bc!(
                        soa.px, soa.py, soa.pz, soa.real[2], soa.real[3], soa.real[4], soa.idcpu, p,
                        plo, phi, is_per, pbc, is_fake_2d,
                    )
                end
            else
                if !LP._in_safe_fab(x_cur, y_cur, z_cur, safe_lo[1], safe_hi[1], safe_lo[2], safe_hi[2], safe_lo[3], safe_hi[3], is_fake_2d)
                    if !commit
                        j_arr[safe_node[1], safe_node[2], safe_node[3], 1] = FT(NaN)
                    end
                else
                    q_p = q_factor * soa.real[1][p]
                    (i0_b, j0_b, k0_b), _, w_b = LP.find_node_interpolation_cic(
                        x_cur, y_cur, z_cur, plo, inv_dx, is_fake_2d,
                    )
                    bx0, by0, bz0 = LP.interpolate_node_vector_cic(B_arr, i0_b, j0_b, k0_b, w_b, is_fake_2d)
                    bmag = sqrt(bx0 * bx0 + by0 * by0 + bz0 * bz0)
                    if relativistic
                        inv_g0 = one_t / sqrt(one_t + u_cur * u_cur + v_cur * v_cur + w_cur * w_cur)
                        cfl_est = max(abs(u_cur * inv_g0) * inv_dx[1], abs(v_cur * inv_g0) * inv_dx[2]) * dt
                        if !is_fake_2d
                            cfl_est = max(cfl_est, abs(w_cur * inv_g0) * inv_dx[3] * dt)
                        end
                    else
                        cfl_est = max(abs(u_cur) * inv_dx[1], abs(v_cur) * inv_dx[2]) * dt
                        if !is_fake_2d
                            cfl_est = max(cfl_est, abs(w_cur) * inv_dx[3] * dt)
                        end
                    end
                    if !(isfinite(cfl_est) && isfinite(bmag))
                        if !commit
                            j_arr[safe_node[1], safe_node[2], safe_node[3], 1] = FT(NaN)
                        end
                    else
                        n_sub = max(
                            1,
                            ceil(Int, min(cfl_est / max(cfl_max, FT(0.1)), FT(max_substeps))),
                            ceil(Int, min(abs(qom) * bmag * dt / max(wc_dt_max, FT(0.05)), FT(max_substeps))),
                        )
                        n_sub = min(n_sub, max_substeps)

                        t_rem = dt
                        dt_sub = dt / n_sub
                        sub_count = 0
                        eps_rem = (FT <: Float32 ? Float32(1.0e-6) : 1.0e-15) * dt
                        was_absorbed = false

                        while t_rem > eps_rem && sub_count < max_substeps
                            dt_try = min(dt_sub, t_rem)
                            converged = false
                            u_bar = u_cur; v_bar = v_cur; w_bar = w_cur
                            u_new = u_cur; v_new = v_cur; w_new = w_cur
                            x_next = x_cur; y_next = y_cur; z_next = z_cur
                            step_bad = false

                            while !converged
                                qdto2m_sub = half * qom * dt_try
                                if relativistic
                                    inv_gc = one_t / sqrt(one_t + u_cur * u_cur + v_cur * v_cur + w_cur * w_cur)
                                    vx_c = u_cur * inv_gc; vy_c = v_cur * inv_gc; vz_c = w_cur * inv_gc
                                    u_bar = vx_c; v_bar = vy_c; w_bar = vz_c
                                else
                                    vx_c = u_cur; vy_c = v_cur; vz_c = w_cur
                                    u_bar = u_cur; v_bar = v_cur; w_bar = w_cur
                                end
                                step_bad = false
                                for _ in 1:picard_max_iter
                                    x_next = x_cur + u_bar * dt_try
                                    y_next = y_cur + v_bar * dt_try
                                    z_next = is_fake_2d ? z0 : (z_cur + w_bar * dt_try)
                                    if !LP._in_safe_fab(x_next, y_next, z_next, safe_lo[1], safe_hi[1], safe_lo[2], safe_hi[2], safe_lo[3], safe_hi[3], is_fake_2d)
                                        step_bad = true
                                        break
                                    end

                                    ex, ey, ez = LP.gather_esirkepov_adjoint(
                                        E_arr, (x_cur, y_cur, z_cur), (x_next, y_next, z_next),
                                        plo, inv_dx, is_fake_2d,
                                    )
                                    xm = half * (x_cur + x_next)
                                    ym = half * (y_cur + y_next)
                                    zm = is_fake_2d ? z0 : half * (z_cur + z_next)
                                    (ib, jb, kb), _, wb = LP.find_node_interpolation_cic(
                                        xm, ym, zm, plo, inv_dx, is_fake_2d,
                                    )
                                    bx, by, bz = LP.interpolate_node_vector_cic(B_arr, ib, jb, kb, wb, is_fake_2d)

                                    if relativistic
                                        u_new, v_new, w_new = LP.push_velocity_4vel(
                                            pusher, u_cur, v_cur, w_cur, ex, ey, ez, bx, by, bz, qdto2m_sub,
                                        )
                                        if !(isfinite(u_new) && isfinite(v_new) && isfinite(w_new))
                                            step_bad = true
                                            break
                                        end
                                        inv_gn = one_t / sqrt(one_t + u_new * u_new + v_new * v_new + w_new * w_new)
                                        ub_n = half * (vx_c + u_new * inv_gn)
                                        vb_n = half * (vy_c + v_new * inv_gn)
                                        wb_n = half * (vz_c + w_new * inv_gn)
                                    else
                                        u_new, v_new, w_new = LP.boris_push_nonrelativistic(
                                            u_cur, v_cur, w_cur, ex, ey, ez, bx, by, bz, qdto2m_sub,
                                        )
                                        if !(isfinite(u_new) && isfinite(v_new) && isfinite(w_new))
                                            step_bad = true
                                            break
                                        end
                                        ub_n = half * (u_cur + u_new)
                                        vb_n = half * (v_cur + v_new)
                                        wb_n = half * (w_cur + w_new)
                                    end
                                    du = max(abs(ub_n - u_bar), max(abs(vb_n - v_bar), abs(wb_n - w_bar)))
                                    u_bar = ub_n; v_bar = vb_n; w_bar = wb_n
                                    scale = one_t + max(abs(u_bar), max(abs(v_bar), abs(w_bar)))
                                    if du <= picard_tol * scale
                                        converged = true
                                        break
                                    end
                                end
                                if !converged && dt_try > dt / max_substeps
                                    dt_try *= half
                                    dt_sub = dt_try
                                else
                                    break
                                end
                            end

                            if step_bad
                                if !commit
                                    j_arr[safe_node[1], safe_node[2], safe_node[3], 1] = FT(NaN)
                                end
                                break
                            end

                            x_next = x_cur + u_bar * dt_try
                            y_next = y_cur + v_bar * dt_try
                            z_next = is_fake_2d ? z0 : (z_cur + w_bar * dt_try)
                            if !LP._in_safe_fab(x_next, y_next, z_next, safe_lo[1], safe_hi[1], safe_lo[2], safe_hi[2], safe_lo[3], safe_hi[3], is_fake_2d)
                                if !commit
                                    j_arr[safe_node[1], safe_node[2], safe_node[3], 1] = FT(NaN)
                                end
                                break
                            end

                            _deposit_esirkepov_split_atomic!(
                                j_arr, (x_cur, y_cur, z_cur), (x_next, y_next, z_next),
                                q_p, u_bar, v_bar, w_bar, dt_try / dt,
                                plo, inv_dx, inv_vol, is_fake_2d,
                            )

                            x_cur = x_next; y_cur = y_next; z_cur = z_next
                            u_cur = u_new; v_cur = v_new; w_cur = w_new
                            t_rem -= dt_try
                            sub_count += 1

                            if use_body && !(commit && defer_body_bc && !is_neutral)
                                abs_flag = (!commit && defer_body_bc && !is_neutral) ? is_pos_charge : LP._body_pbc_absorbs(pbc)
                                abs_b, xb, yb, zb, ub, vb, wb = LP._apply_particle_body_bc(
                                    x_cur, y_cur, z_cur, u_cur, v_cur, w_cur,
                                    bcenter, body_radius, brad2, bshape, bblo, bbhi, dx_min,
                                    abs_flag, is_fake_2d,
                                )
                                if abs_b
                                    was_absorbed = true
                                    break
                                end
                                x_cur = xb; y_cur = yb; z_cur = zb
                                u_cur = ub; v_cur = vb; w_cur = wb
                            end

                            if is_per[1]
                                xw = x_cur < plo[1] ? x_cur + L[1] : (x_cur >= phi[1] ? x_cur - L[1] : x_cur)
                                if xw != x_cur && fab_lo[1] <= xw <= fab_hi[1] && safe_lo[1] <= xw <= safe_hi[1]
                                    x_cur = xw
                                end
                            end
                            if is_per[2]
                                yw = y_cur < plo[2] ? y_cur + L[2] : (y_cur >= phi[2] ? y_cur - L[2] : y_cur)
                                if yw != y_cur && fab_lo[2] <= yw <= fab_hi[2] && safe_lo[2] <= yw <= safe_hi[2]
                                    y_cur = yw
                                end
                            end
                            if !is_fake_2d && is_per[3]
                                zw = z_cur < plo[3] ? z_cur + L[3] : (z_cur >= phi[3] ? z_cur - L[3] : z_cur)
                                if zw != z_cur && fab_lo[3] <= zw <= fab_hi[3] && safe_lo[3] <= zw <= safe_hi[3]
                                    z_cur = zw
                                end
                            end
                        end

                        if commit
                            if was_absorbed
                                soa.idcpu[p] = AMReX.make_invalid_idcpu(id)
                            else
                                soa.real[2][p] = u_cur
                                soa.real[3][p] = v_cur
                                soa.real[4][p] = w_cur
                                soa.px[p] = x_cur
                                soa.py[p] = y_cur
                                if !is_fake_2d
                                    soa.pz[p] = z_cur
                                end
                                LP.apply_particle_domain_bc!(
                                    soa.px, soa.py, soa.pz, soa.real[2], soa.real[3], soa.real[4], soa.idcpu, p,
                                    plo, phi, is_per, pbc, is_fake_2d,
                                )
                            end
                        end
                    end
                end
            end
        end
    end
end

function _gpu_push_particles_esirkepov_subcycled!(
        sp::LP.PicParticles, grid::LP.PICGrid,
        node_E_push, node_B_half, current_mf, dt::Float64, backend;
        commit::Bool = false, pbc::LP.ParticleBCConfig = LP.ParticleBCConfig(),
        defer_body_bc::Bool = false, do_redistribute::Bool = true,
        cfl_max::Float64 = 0.5, wc_dt_max::Float64 = 0.25,
        picard_tol::Float64 = 1.0e-13, picard_max_iter::Int = 16, max_substeps::Int = 64,
        relativistic::Bool = false, pusher::LP.PusherType = LP.PUSHER_BORIS,
    )
    nlev = LP.n_levels(grid)
    is_fake_2d = grid.is_fake_2d
    qom = sp.qom
    # `qp` already stores signed `sp.charge * n * vol / npcel`.
    q_factor = sp.config.is_neutral ? 0.0 : 1.0
    is_per = grid.config.is_periodic
    use_body = grid.config.use_body
    bcenter = grid.config.body_center
    body_radius = grid.config.body_radius
    brad2 = body_radius^2
    bblo = grid.body_aabb_lo
    bbhi = grid.body_aabb_hi
    bshape_dev = use_body ? _adapt_body_shape(backend, grid.body_shape_eff) : nothing
    is_neutral = sp.config.is_neutral

    for lev in 0:(nlev - 1)
        plo = LP.prob_lo(grid, lev)
        phi = LP.prob_hi(grid, lev)
        L = (phi[1] - plo[1], phi[2] - plo[2], phi[3] - plo[3])
        dx = LP.cell_size(grid, lev)
        dx_min = is_fake_2d ? min(dx[1], dx[2]) : min(dx[1], dx[2], dx[3])
        inv_dx = LP.inv_cell_size(grid, lev)
        inv_vol = LP.inv_cell_volume(grid, lev)
        E_mf = node_E_push[lev + 1]
        B_mf = node_B_half[lev + 1]
        J_mf = current_mf[lev + 1]
        ng = Int(AMReX.n_grow(E_mf))

        AMReX.each_fab(E_mf; tiling = false) do mfi, vbx, _
            gidx = Int(AMReX.grid_index(mfi))
            tidx = Int(AMReX.local_tile_index(mfi))
            np = Int(AMReX.tile_num_particles(sp.pc, Int32(lev), Int32(gidx), Int32(tidx)))
            np == 0 && return nothing
            rx, ry, rz = AMReX.bounds(vbx)
            mg = max(ng - 1, 0)
            fab_lo = (
                plo[1] + (first(rx) - mg) / inv_dx[1],
                plo[2] + (first(ry) - mg) / inv_dx[2],
                plo[3] + (first(rz) - mg) / inv_dx[3],
            )
            fab_hi = (
                plo[1] + (last(rx) + mg) / inv_dx[1],
                plo[2] + (last(ry) + mg) / inv_dx[2],
                plo[3] + (last(rz) + mg) / inv_dx[3],
            )
            safe_lo = (
                plo[1] + (first(rx) - ng + 1.0) / inv_dx[1],
                plo[2] + (first(ry) - ng + 1.0) / inv_dx[2],
                plo[3] + (first(rz) - ng + 1.0) / inv_dx[3],
            )
            safe_hi = (
                plo[1] + (last(rx) + ng - 0.5) / inv_dx[1],
                plo[2] + (last(ry) + ng - 0.5) / inv_dx[2],
                plo[3] + (last(rz) + ng - 0.5) / inv_dx[3],
            )
            safe_node = (first(rx), first(ry), first(rz))
            E_arr = AMReX.device_array4(E_mf, mfi)
            B_arr = AMReX.device_array4(B_mf, mfi)
            j_arr = AMReX.device_array4(J_mf, mfi)
            soa = AMReX.device_soa_views(sp.pc, lev, gidx, tidx, Val(4), Val(0))
            _push_esirkepov_subcycled_tile_kernel!(backend, 128)(
                E_arr, B_arr, j_arr, soa, np, is_neutral, _FT(qom), _FT(q_factor),
                _FT.(plo), _FT.(phi), _FT.(L), _FT.(inv_dx), _FT(inv_vol), _FT(dt),
                _FT.(fab_lo), _FT.(fab_hi), _FT.(safe_lo), _FT.(safe_hi), safe_node,
                is_fake_2d, is_per, use_body, _FT.(bcenter), _FT(body_radius), _FT(brad2),
                bshape_dev, _FT.(bblo), _FT.(bbhi), _FT(dx_min),
                pbc,
                commit, defer_body_bc, sp.charge > 0.0, _FT(cfl_max), _FT(wc_dt_max), _FT(picard_tol), picard_max_iter, max_substeps,
                relativistic, pusher;
                ndrange = np,
            )
        end
    end
    (commit && do_redistribute) && AMReX.redistribute!(sp.pc)
    return nothing
end

@kernel function _cc_lincomb_3_kernel!(
        d_out, d_a, d_b, d_c, @Const(wb::FT), @Const(wc::FT),
        @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    ) where {FT <: AbstractFloat}
    lin = @index(Global, Linear)
    if lin <= mx * my * mz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        eo = @inbounds d_out[fab_idx]
        if tx0 < Int(eo.valid_dims[1]) && ty0 < Int(eo.valid_dims[2]) && tz0 < Int(eo.valid_dims[3])
            i = Int(eo.valid_lo[1]) + tx0
            j = Int(eo.valid_lo[2]) + ty0
            k = Int(eo.valid_lo[3]) + tz0
            o_arr = eo.arr
            a_arr = @inbounds d_a[fab_idx].arr
            b_arr = @inbounds d_b[fab_idx].arr
            c_arr = @inbounds d_c[fab_idx].arr
            @inbounds for comp in 1:3
                o_arr[i, j, k, comp] = a_arr[i, j, k, comp] + wb * b_arr[i, j, k, comp] + wc * c_arr[i, j, k, comp]
            end
        end
    end
end

@kernel function _cc_bfield_kernel!(
        d_out, d_E, d_curlB, @Const(th_dt::FT),
        @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    ) where {FT <: AbstractFloat}
    lin = @index(Global, Linear)
    if lin <= mx * my * mz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        eo = @inbounds d_out[fab_idx]
        if tx0 < Int(eo.valid_dims[1]) && ty0 < Int(eo.valid_dims[2]) && tz0 < Int(eo.valid_dims[3])
            i = Int(eo.valid_lo[1]) + tx0
            j = Int(eo.valid_lo[2]) + ty0
            k = Int(eo.valid_lo[3]) + tz0
            o_arr = eo.arr
            e_arr = @inbounds d_E[fab_idx].arr
            cb_arr = @inbounds d_curlB[fab_idx].arr
            @inbounds for comp in 1:3
                o_arr[i, j, k, comp] = e_arr[i, j, k, comp] + th_dt * cb_arr[i, j, k, comp]
            end
        end
    end
end

function _gpu_eval_cc_residual!(
        res_vec, x_vec, sim::LP.ImplicitPICSimulation, b_field, dt::Float64,
        node_map::_GpuNodeDofCache, backend;
        commit::Bool = false, picard_tol::Float64 = 1.0e-13,
    )
    grid = sim.grid
    cfg = sim.solver_cfg
    nlev = LP.n_levels(grid)
    is_fake_2d = grid.is_fake_2d
    th_dt = 0.5 * dt
    t_theta = sim.time + th_dt
    c_curl2 = th_dt * th_dt
    c_j = LP.fourPI * th_dt
    do_smooth = cfg.smooth_E && cfg.n_smooth_E > 0
    has_dir = sim.has_dirichlet_E_bc
    has_cond = LP._has_conducting_wall_bc(grid, sim.field_bc)

    _gpu_unpack_vec_to_node_mf!(sim.node_E_theta, x_vec, grid, sim.field_bc, node_map, backend; apply_bc = false)
    for lev in 0:(nlev - 1)
        if (has_dir || has_cond) && !commit
            AMReX.copy!(sim.node_matvec_in[lev + 1], sim.node_E_theta[lev + 1], 0, 0, 3, 0)
        end
        LP._apply_sim_node_E_bc!(sim, lev, sim.node_E_theta[lev + 1]; time = t_theta, clamp_lev_boundary = (lev == 0))
    end

    for lev in 0:(nlev - 1)
        geom = LP.geometry(grid, lev)
        inv_dx = LP.inv_cell_size(grid, lev)
        nEth = sim.node_E_theta[lev + 1]
        cCurlE = sim.center_curl_E[lev + 1]
        cBhalf = sim.center_B_half[lev + 1]
        nBhalf = sim.node_B_half[lev + 1]

        LP.curl_node_to_center!(nEth, cCurlE, inv_dx; is_fake_2d = is_fake_2d)
        AMReX.fill_boundary!(cCurlE, geom)
        LP.apply_fake2d_k_clamp!(cCurlE, is_fake_2d)
        LP.curl_center_to_node!(cCurlE, sim.node_curl_curl_E[lev + 1], inv_dx; is_fake_2d = is_fake_2d)

        AMReX.copy!(cBhalf, sim.center_B[lev + 1], 0, 0, 3, Int(AMReX.n_grow(cBhalf)))
        AMReX.saxpy!(cBhalf, -th_dt, cCurlE, 0, 0, 3, 0)
        LP._apply_sim_center_B_bc!(sim, lev, cBhalf; time = t_theta)
        LP.average_center_to_node!(cBhalf, nBhalf; is_fake_2d = is_fake_2d)
        LP._apply_sim_node_B_bc!(sim, lev, nBhalf; time = t_theta)
        if sim.b0 !== nothing
            AMReX.plus!(nBhalf, sim.b0.node_B0[lev + 1], 0, 0, 3, Int(AMReX.n_grow(nBhalf)))
        end

        AMReX.set_val!(sim.node_J_tot[lev + 1], 0.0)
    end

    E_push = sim.node_E_theta
    if do_smooth
        for lev in 0:(nlev - 1)
            AMReX.copy!(
                sim.node_smooth_E[lev + 1], sim.node_E_theta[lev + 1],
                0, 0, 3, Int(AMReX.n_grow(sim.node_E_theta[lev + 1])),
            )
            LP.apply_ec_smooth!(
                sim.node_smooth_E[lev + 1], sim.smooth_scratch3[lev + 1],
                grid, lev, cfg.n_smooth_E, cfg.coef_smooth_E,
            )
            LP._apply_sim_node_E_bc!(
                sim, lev, sim.node_smooth_E[lev + 1];
                time = t_theta, clamp_lev_boundary = (lev == 0),
            )
        end
        E_push = sim.node_smooth_E
    end

    for sp in sim.species
        _gpu_push_particles_esirkepov_subcycled!(
            sp, grid, E_push, sim.node_B_half, sim.node_J_tot, dt, backend;
            commit = commit, pbc = sim.part_bc,
            cfl_max = cfg.subcycle_cfl, wc_dt_max = cfg.subcycle_wc_dt,
            picard_tol = picard_tol,
            relativistic = cfg.relativistic, pusher = cfg.pusher,
        )
    end

    commit && return res_vec

    for lev in 0:(nlev - 1)
        geom = LP.geometry(grid, lev)
        LP.fold_wall_ghost_nodes!(grid, lev, sim.node_J_tot[lev + 1], sim.part_bc)
        AMReX.sum_boundary!(sim.node_J_tot[lev + 1], geom)
        AMReX.fill_boundary!(sim.node_J_tot[lev + 1], geom)
        LP.apply_fake2d_k_clamp!(sim.node_J_tot[lev + 1], is_fake_2d)
        if do_smooth
            LP.apply_ec_smooth!(
                sim.node_J_tot[lev + 1], sim.smooth_scratch3[lev + 1],
                grid, lev, cfg.n_smooth_E, cfg.coef_smooth_E,
            )
        end

        d_out = _get_desc(sim.node_matvec_out[lev + 1])
        d_e = _get_desc(sim.node_E_theta[lev + 1])
        d_cc = _get_desc(sim.node_curl_curl_E[lev + 1])
        d_j = _get_desc(sim.node_J_tot[lev + 1])
        mx = Int(d_out.max_valid_dims[1]); my = Int(d_out.max_valid_dims[2]); mz = Int(d_out.max_valid_dims[3])
        _launch_3d!(
            _cc_lincomb_3_kernel!, backend, mx, my, mz, d_out.n_fabs,
            d_out, d_e, d_cc, d_j, _FT(c_curl2), _FT(c_j), mx, my, mz, d_out.n_fabs,
        )
        if has_dir
            LP._gpu_copy_dirichlet_E_nodes!(sim.node_matvec_out[lev + 1], sim.node_matvec_in[lev + 1], grid, lev, sim.field_bc)
        end
        if has_cond
            LP._gpu_copy_conducting_wall_Et!(sim.node_matvec_out[lev + 1], sim.node_matvec_in[lev + 1], grid, lev, sim.field_bc)
        end
    end

    _gpu_pack_node_mf_to_vec!(res_vec, sim.node_matvec_out, node_map, backend)
    _vec_data(res_vec) .-= _vec_data(b_field)
    return res_vec
end

function _gpu_solve_ecsim_linear_rhs!(
        sol_out, sim::LP.ImplicitPICSimulation, rhs_in, dt::Float64,
        cache::_ImplicitGpuCache, node_map::_GpuNodeDofCache, backend;
        tol::Float64 = sim.solver_cfg.tol, max_iter::Int = sim.solver_cfg.max_iter,
    )
    cfg = sim.solver_cfg
    n_nodes = node_map.n_nodes
    ndof = length(rhs_in)
    _build_gpu_diag_invB!(cache, sim, node_map, dt, cfg.precond_type, backend)
    ilu_factors = _build_gpu_block_ilu(sim, dt, node_map, cfg.precond_type, backend; active_only = false)
    A_op = _GpuMaxwellLinearOp(sim, node_map, backend, dt, ndof)
    P_op = _GpuImplicitPrecondOp(cache.invB, n_nodes, cfg.precond_type, ndof, ilu_factors, backend)

    rhs_d = _vec_data(rhs_in)
    MDV = AMReX.GenericMPIDistVector{Float64, typeof(rhs_d)}
    rhs_dist = MDV(rhs_d)
    use_bicgstab = cfg.krylov_type == LP.SOLVER_BICGSTAB
    LP._krylov_maxwell_solve!(
        cache, A_op, rhs_dist, nothing, P_op, use_bicgstab, tol, max_iter, _vec_data(sol_out),
    )
    return sol_out
end

struct _GpuECsimPrecondOp{C <: _ImplicitGpuCache, NM <: _GpuNodeDofCache, B}
    sim::LP.ImplicitPICSimulation
    cache::C
    node_map::NM
    backend::B
    dt::Float64
    ndof::Int
end
Base.eltype(::Type{<:_GpuECsimPrecondOp}) = Float64
Base.eltype(::_GpuECsimPrecondOp) = Float64
Base.size(op::_GpuECsimPrecondOp) = (op.ndof, op.ndof)
Base.size(op::_GpuECsimPrecondOp, ::Integer) = op.ndof
function LinearAlgebra.mul!(y::AbstractVector{Float64}, op::_GpuECsimPrecondOp, z::AbstractVector{Float64})
    _gpu_solve_ecsim_linear_rhs!(y, op.sim, z, op.dt, op.cache, op.node_map, op.backend; tol = 1.0e-2, max_iter = 6)
    return y
end

struct _GpuJFNKLinearOp{W <: _GpuCCWorkspace, NM <: _GpuNodeDofCache, B, GV}
    sim::LP.ImplicitPICSimulation
    ws::W
    node_map::NM
    backend::B
    x_curr::GV
    dt::Float64
    ndof::Int
    x_norm_ref::Base.RefValue{Float64}
end
Base.eltype(::Type{<:_GpuJFNKLinearOp}) = Float64
Base.eltype(::_GpuJFNKLinearOp) = Float64
Base.size(op::_GpuJFNKLinearOp) = (op.ndof, op.ndof)
Base.size(op::_GpuJFNKLinearOp, ::Integer) = op.ndof
function LinearAlgebra.mul!(y::AbstractVector{Float64}, op::_GpuJFNKLinearOp, v::AbstractVector{Float64})
    v_norm = norm(v)
    if !(v_norm > 0.0) || !isfinite(v_norm)
        fill!(y, 0.0)
        return y
    end
    ws = op.ws
    x_pert = ws.x_pert
    res_pert = ws.res_pert
    res0 = ws.res0
    v_data = _vec_data(v)
    y_data = _vec_data(y)
    jfnk_eps_eff = _FT === Float32 ? max(op.sim.solver_cfg.jfnk_eps, 1.0e-3) : op.sim.solver_cfg.jfnk_eps
    picard_tol_eff = _FT === Float32 ? 1.0e-5 : 1.0e-13
    eps_fd = jfnk_eps_eff * (op.x_norm_ref[] + 1.0) / v_norm
    @. x_pert = op.x_curr + eps_fd * v_data
    _gpu_eval_cc_residual!(res_pert, x_pert, op.sim, ws.b_field, op.dt, op.node_map, op.backend; picard_tol = picard_tol_eff)
    inv_eps = 1.0 / eps_fd
    @. y_data = (res_pert - res0) * inv_eps
    return y
end

function LP._gpu_step_implicit_pic_cc!(sim::LP.ImplicitPICSimulation, dt::Float64)::Nothing
    if sim.sheath_state !== nothing || sim.body_reservoir !== nothing || LP._has_active_collar(sim.body_collar)
        throw(ArgumentError("GPU charge-conserving Mode 2 does not yet support logical sheath, body reservoir, or body collar."))
    end
    grid = sim.grid
    cfg = sim.solver_cfg
    nlev = LP.n_levels(grid)
    th_dt = 0.5 * dt
    is_sp = _FT === Float32
    nl_tol_eff = is_sp ? max(cfg.nl_tol, 1.0e-4) : cfg.nl_tol
    picard_tol_eff = is_sp ? 1.0e-5 : 1.0e-13
    tol_eff = is_sp ? max(cfg.tol, 1.0e-5) : cfg.tol

    _with_ext_stream(; sync_on_exit = true) do
        backend = _grid_backend(grid)
        @LP.timeit sim.timer "calc_mass_matrix!" begin
            LP._gpu_calc_mass_matrix!(sim, dt)
        end
        @LP.timeit sim.timer "solve_implicit_E!" begin
            LP._gpu_solve_implicit_E!(sim, dt, false, nothing)
        end

        cache = _get_implicit_cache(sim, backend)
        node_map = _get_node_dof_cache(cache, grid, backend, false)
        ndof = 3 * node_map.n_nodes
        if ndof == 0
            LP.update_fields_from_E_theta!(sim, dt)
            LP.sum_implicit_species_moments!(sim)
            sim.time += dt
            sim.step += 1
            return nothing
        end

        for lev in 0:(nlev - 1)
            d_out = _get_desc(sim.node_matvec_out[lev + 1])
            d_e = _get_desc(sim.node_E[lev + 1])
            d_cb = _get_desc(sim.node_curl_B[lev + 1])
            mx = Int(d_out.max_valid_dims[1]); my = Int(d_out.max_valid_dims[2]); mz = Int(d_out.max_valid_dims[3])
            _launch_3d!(
                _cc_bfield_kernel!, backend, mx, my, mz, d_out.n_fabs,
                d_out, d_e, d_cb, _FT(th_dt), mx, my, mz, d_out.n_fabs,
            )
            if sim.has_dirichlet_E_bc
                LP._gpu_copy_dirichlet_E_nodes!(sim.node_matvec_out[lev + 1], sim.node_E_theta[lev + 1], grid, lev, sim.field_bc)
            end
            if LP._has_conducting_wall_bc(grid, sim.field_bc)
                LP._gpu_copy_conducting_wall_Et!(sim.node_matvec_out[lev + 1], sim.node_E_theta[lev + 1], grid, lev, sim.field_bc)
            end
        end

        m_aa = max(cfg.anderson_m, 0)
        MDV = AMReX.GenericMPIDistVector{Float64, typeof(cache.b_vec)}
        ws = cache.cc_ws
        if ws === nothing || length(ws.b_field) != ndof || size(ws.dF_buf, 2) < m_aa
            ws = _create_gpu_cc_ws(backend, ndof, m_aa, MDV)
            cache.cc_ws = ws
        end

        b_field = ws.b_field
        _gpu_pack_node_mf_to_vec!(b_field, sim.node_matvec_out, node_map, backend)
        b_norm = norm(b_field)
        abs_tol = nl_tol_eff * (1.0 + b_norm)

        x_curr = ws.x_curr
        _gpu_pack_node_mf_to_vec!(x_curr, sim.node_E_theta, node_map, backend)

        res = ws.res
        neg_res = ws.neg_res
        delta = ws.delta

        _gpu_eval_cc_residual!(res, x_curr, sim, b_field, dt, node_map, backend; picard_tol = picard_tol_eff)
        rnorm = norm(res)
        rnorm_best = rnorm
        x_best = ws.x_best
        copyto!(x_best, x_curr)
        nl_iter = 0
        need_jfnk = cfg.use_jfnk

        if !need_jfnk && rnorm > abs_tol
            g_curr = ws.g_curr
            dF_buf = ws.dF_buf
            dG_buf = ws.dG_buf
            f_prev = ws.f_prev
            g_prev = ws.g_prev
            x_next = ws.x_next
            A_aa_buf = ws.A_aa_buf
            b_aa_buf = ws.b_aa_buf

            has_prev = false
            hist_written = 0
            rnorm_m2 = rnorm
            rnorm_m1 = rnorm
            aa_max = min(cfg.nl_max_iter, 6)
            aa_lin_tol = is_sp ? max(tol_eff, 1.0e-5) : min(cfg.tol, max(1.0e-11, 0.01 * cfg.nl_tol))

            for k in 1:aa_max
                nl_iter = k
                @. neg_res = -res
                _gpu_solve_ecsim_linear_rhs!(
                    delta, sim, neg_res, dt, cache, node_map, backend;
                    tol = aa_lin_tol, max_iter = cfg.max_iter,
                )
                @. g_curr = x_curr + delta

                if m_aa > 0 && has_prev
                    hist_written += 1
                    slot = mod1(hist_written, m_aa)
                    m_cur = min(hist_written, m_aa)
                    @. @view(dF_buf[:, slot]) = delta - f_prev
                    @. @view(dG_buf[:, slot]) = g_curr - g_prev

                    A_aa = @view A_aa_buf[1:m_cur, 1:m_cur]
                    b_aa = @view b_aa_buf[1:m_cur]
                    for j in 1:m_cur
                        b_aa[j] = @views dot(dF_buf[:, j], delta)
                        for i in 1:j
                            val = @views dot(dF_buf[:, i], dF_buf[:, j])
                            A_aa[i, j] = val
                            A_aa[j, i] = val
                        end
                        A_aa[j, j] += 1.0e-14 * (A_aa[j, j] + 1.0)
                    end
                    F_chol = cholesky!(Symmetric(A_aa); check = false)
                    if issuccess(F_chol)
                        ldiv!(F_chol, b_aa)
                    else
                        copyto!(b_aa, A_aa \ b_aa)
                    end
                    copyto!(x_next, g_curr)
                    for j in 1:m_cur
                        gj = b_aa[j]
                        @views x_next .-= gj .* dG_buf[:, j]
                    end
                    copyto!(f_prev, delta)
                    copyto!(g_prev, g_curr)
                    copyto!(x_curr, x_next)
                else
                    if m_aa > 0
                        copyto!(f_prev, delta)
                        copyto!(g_prev, g_curr)
                        has_prev = true
                    end
                    copyto!(x_curr, g_curr)
                end

                _gpu_eval_cc_residual!(res, x_curr, sim, b_field, dt, node_map, backend; picard_tol = picard_tol_eff)
                rnorm_m2 = rnorm_m1
                rnorm_m1 = rnorm
                rnorm = norm(res)
                if rnorm < rnorm_best
                    rnorm_best = rnorm
                    copyto!(x_best, x_curr)
                end
                rnorm <= abs_tol && break
                if (k >= 4 && rnorm > 0.5 * rnorm_m2) || k == aa_max
                    need_jfnk = true
                    copyto!(x_curr, x_best)
                    _gpu_eval_cc_residual!(res, x_curr, sim, b_field, dt, node_map, backend; picard_tol = picard_tol_eff)
                    rnorm = norm(res)
                    break
                end
            end
        end

        if need_jfnk && rnorm > abs_tol
            x_pert = ws.x_pert
            res_pert = ws.res_pert
            res0 = ws.res0
            rnorm0 = rnorm

            N_op = _GpuECsimPrecondOp(sim, cache, node_map, backend, dt, ndof)
            x_norm_ref = Ref(0.0)
            J_op = _GpuJFNKLinearOp(sim, ws, node_map, backend, x_curr, dt, ndof, x_norm_ref)

            for _ in 1:cfg.nl_max_iter
                nl_iter += 1
                x_norm_ref[] = norm(x_curr)
                copyto!(res0, res)
                @. neg_res = -res0
                eta = clamp(0.05 * (rnorm / max(rnorm0, 1.0e-30)), max(1.0e-12, 0.1 * nl_tol_eff), 0.1)
                LP._krylov_fgmres_solve!(
                    ws, J_op, MDV(neg_res), N_op, eta * rnorm, eta, 20, delta,
                )
                if !all(isfinite, delta)
                    copyto!(x_curr, x_best)
                    _gpu_eval_cc_residual!(res, x_curr, sim, b_field, dt, node_map, backend; picard_tol = picard_tol_eff)
                    rnorm = norm(res)
                    break
                end

                alpha = 1.0
                accepted = false
                for _ in 1:6
                    @. x_pert = x_curr + alpha * delta
                    _gpu_eval_cc_residual!(res_pert, x_pert, sim, b_field, dt, node_map, backend; picard_tol = picard_tol_eff)
                    rn_try = norm(res_pert)
                    if isfinite(rn_try) && (rn_try < (1.0 - 1.0e-4 * alpha) * rnorm || rn_try <= abs_tol)
                        copyto!(x_curr, x_pert)
                        copyto!(res, res_pert)
                        rnorm = rn_try
                        accepted = true
                        break
                    end
                    alpha *= 0.5
                end
                if !accepted
                    rn_try = norm(res_pert)
                    if isfinite(rn_try) && rn_try < rnorm
                        copyto!(x_curr, x_pert)
                        copyto!(res, res_pert)
                        rnorm = rn_try
                    else
                        copyto!(x_curr, x_best)
                        _gpu_eval_cc_residual!(res, x_curr, sim, b_field, dt, node_map, backend; picard_tol = picard_tol_eff)
                        rnorm = norm(res)
                        break
                    end
                end
                if rnorm < rnorm_best
                    rnorm_best = rnorm
                    copyto!(x_best, x_curr)
                end
                rnorm <= abs_tol && break
            end
        end

        sim.last_nl_iters = nl_iter
        sim.last_nl_rnorm = rnorm

        _gpu_eval_cc_residual!(res, x_best, sim, b_field, dt, node_map, backend; commit = true, picard_tol = picard_tol_eff)
        if sim.has_inflow_injection
            LP._inject_sim_inflow_particles!(sim, dt, sim.time + th_dt)
        end
        if sim.has_open_injection
            LP._inject_sim_open_particles!(
                sim, dt;
                vacuum_density = max(1.0e-12, sim.solver_cfg.vacuum_density),
            )
        end

        @LP.timeit sim.timer "update_fields_from_E_theta!" begin
            LP.update_fields_from_E_theta!(sim, dt)
        end
        if nlev > 1
            LP.sync_amr_fields!(
                grid, sim.center_B, sim.node_B, sim.node_E, sim.field_bc;
                time = sim.time + dt, disc_bc = sim.disc_bc, wave_bc = sim.wave_bc, b0 = sim.b0,
                ionosphere = sim.ionosphere,
            )
        end
        @LP.timeit sim.timer "sum_implicit_species_moments!" begin
            LP.sum_implicit_species_moments!(sim)
        end

        sim.time += dt
        sim.step += 1
    end
    return nothing
end

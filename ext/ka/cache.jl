# GPU descriptor cache, stream synchronization helper, atomic accumulator,
# reduction buffers, and D2D particle backup / host-upload staging utilities.

const _FT = AMReX.AMREX_REAL_TYPE
const _PT = AMReX.AMREX_PARTICLE_REAL_TYPE

const _MF_DESC_CACHE = WeakKeyDict{Any, Any}()
const _RED_CACHE = Dict{Any, Any}()
const _PC_BACKUP_CACHE = WeakKeyDict{Any, Any}()
const _PC_UPLOAD_CACHE = Dict{Any, Any}()
const _MARK_REGION_EPOCH = Ref(0)

const _RED_MAX_GROUPS = 512
const _RED_SLOTS = 4

function _compute_max_fab_dims(mf)::NTuple{3, Int32}
    raw = AMReX._collect_raw_fab_batch(mf)
    mx = Int32(0)
    my = Int32(0)
    mz = Int32(0)
    @inbounds for e in raw
        e.fab_nx > mx && (mx = e.fab_nx)
        e.fab_ny > my && (my = e.fab_ny)
        e.fab_nz > mz && (mz = e.fab_nz)
    end
    return (mx, my, mz)
end

function _get_desc_and_fabdims(mf)
    if mf isa AMReX.JlMultiFabAllocated || mf isa AMReX.JliMultiFabAllocated
        cached = get(_MF_DESC_CACHE, mf, nothing)
        if cached !== nothing
            return cached::Tuple{AMReX.BatchedMFDescriptor, NTuple{3, Int32}}
        end
        desc = AMReX.batched_mf_descriptor(mf)
        fdims = _compute_max_fab_dims(mf)
        pair = (desc, fdims)
        _MF_DESC_CACHE[mf] = pair
        return pair
    end
    desc = AMReX.batched_mf_descriptor(mf)
    return (desc, _compute_max_fab_dims(mf))
end

function _get_desc(mf)
    if mf isa AMReX.JlMultiFabAllocated || mf isa AMReX.JliMultiFabAllocated
        desc, _ = _get_desc_and_fabdims(mf)
        return desc
    end
    return AMReX.batched_mf_descriptor(mf)
end

@inline function _grid_backend(grid::LP.PICGrid)
    d = _get_desc(grid.cell_status[1])
    return KA.get_backend(d.entries)
end

@inline function _with_ext_stream(f::F; sync_on_exit::Bool = true) where {F}
    if LP._IN_GPU_STREAM[]
        return f()
    end
    LP._IN_GPU_STREAM[] = true
    try
        return AMReX.with_julia_stream(f; sync_on_exit = sync_on_exit)
    finally
        LP._IN_GPU_STREAM[] = false
    end
end

@inline function _choose_wg(mx::Int, my::Int, mzf::Int; max_threads::Int = 128)::NTuple{3, Int}
    nx = clamp(mx, 1, 32)
    rem_y = max(1, max_threads ÷ nx)
    ny = clamp(my, 1, min(8, rem_y))
    nz = clamp(mzf, 1, max(1, max_threads ÷ (nx * ny)))
    return (nx, ny, nz)
end

@inline function _decode_linear_cell(idx0::Int, max_nx::Int, max_ny::Int, max_nz::Int)
    tx0 = idx0 % max_nx
    rem1 = idx0 ÷ max_nx
    ty0 = rem1 % max_ny
    rem2 = rem1 ÷ max_ny
    tz0 = rem2 % max_nz
    fab_idx = rem2 ÷ max_nz + 1
    return (tx0, ty0, tz0, fab_idx)
end

@inline function _atomic_add_od4!(
        arr::AMReX.OffsetDeviceArray4{T}, i::Int, j::Int, k::Int, c::Int, val::T,
    ) where {T <: AbstractFloat}
    @inbounds Atomix.@atomic arr.data[
        i - Int(arr.lo[1]) + 1,
        j - Int(arr.lo[2]) + 1,
        k - Int(arr.lo[3]) + 1,
        c,
    ] += val
    return nothing
end

# ---------------------------------------------------------------------------
# Reusable Reduction Scratch & Generic 2-Pass Reducers
# ---------------------------------------------------------------------------

struct _RedGpuScratch{VT <: AbstractVector{Float64}}
    d_buf::VT
    h_buf::Vector{Float64}
end

function _get_red_scratch(backend)
    sc = get(_RED_CACHE, backend, nothing)
    if sc !== nothing
        return sc::_RedGpuScratch
    end
    d_buf = KA.zeros(backend, Float64, _RED_MAX_GROUPS * _RED_SLOTS)
    h_buf = Vector{Float64}(undef, _RED_SLOTS)
    sc = _RedGpuScratch(d_buf, h_buf)
    _RED_CACHE[backend] = sc
    return sc
end

@kernel function _red_sum_pass2_kernel!(
        buf, @Const(ngroups::Int), @Const(nslots::Int),
    )
    lid = @index(Local, Linear)
    slot = @index(Group, Linear)
    smem = @localmem Float64 (256,)
    acc = 0.0
    idx = lid
    @inbounds while idx <= ngroups
        acc += buf[(idx - 1) * nslots + slot]
        idx += 256
    end
    @inbounds smem[lid] = acc
    @synchronize()
    s = 128
    @inbounds while s >= 1
        if lid <= s
            smem[lid] += smem[lid + s]
        end
        @synchronize()
        s >>= 1
    end
    @inbounds if lid == 1
        buf[slot] = smem[1]
    end
end

@kernel function _red_max2_min1_pass2_kernel!(
        buf, @Const(ngroups::Int),
    )
    lid = @index(Local, Linear)
    slot = @index(Group, Linear)
    smem = @localmem Float64 (256,)
    if slot <= 2
        mv = 0.0
        idx = lid
        @inbounds while idx <= ngroups
            val = buf[(idx - 1) * 3 + slot]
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
            buf[slot] = smem[1]
        end
    else
        mv = Inf
        idx = lid
        @inbounds while idx <= ngroups
            val = buf[(idx - 1) * 3 + 3]
            val < mv && (mv = val)
            idx += 256
        end
        @inbounds smem[lid] = mv
        @synchronize()
        s = 128
        @inbounds while s >= 1
            if lid <= s
                other = smem[lid + s]
                other < smem[lid] && (smem[lid] = other)
            end
            @synchronize()
            s >>= 1
        end
        @inbounds if lid == 1
            buf[3] = smem[1]
        end
    end
end

# ---------------------------------------------------------------------------
# D2D Predictor-Corrector Particle Tile Backup & Host Upload Staging
# ---------------------------------------------------------------------------

mutable struct _GpuParticleTileBackup{VI64 <: AbstractVector{UInt64}, VP <: AbstractVector{_PT}}
    np::Int
    idcpu::VI64
    px::VP
    py::VP
    pz::VP
    qp::VP
    up::VP
    vp::VP
    wp::VP
end

mutable struct _SpeciesGpuBackupCache{B}
    backend::B
    tiles::Dict{NTuple{3, Int}, _GpuParticleTileBackup}
    active_keys::Vector{NTuple{3, Int}}
end

function _get_pc_backup_cache(sp::LP.PicParticles, backend)
    c = get(_PC_BACKUP_CACHE, sp, nothing)
    if c !== nothing
        return c::_SpeciesGpuBackupCache
    end
    c = _SpeciesGpuBackupCache(backend, Dict{NTuple{3, Int}, _GpuParticleTileBackup}(), NTuple{3, Int}[])
    _PC_BACKUP_CACHE[sp] = c
    return c
end

function _ensure_tile_backup(cache::_SpeciesGpuBackupCache, key::NTuple{3, Int}, np::Int)
    b = get(cache.tiles, key, nothing)
    if b === nothing
        cap = max(np, 1)
        b = _GpuParticleTileBackup(
            np,
            KA.allocate(cache.backend, UInt64, cap),
            KA.allocate(cache.backend, _PT, cap),
            KA.allocate(cache.backend, _PT, cap),
            KA.allocate(cache.backend, _PT, cap),
            KA.allocate(cache.backend, _PT, cap),
            KA.allocate(cache.backend, _PT, cap),
            KA.allocate(cache.backend, _PT, cap),
            KA.allocate(cache.backend, _PT, cap),
        )
        cache.tiles[key] = b
        return b
    end
    if length(b.idcpu) < np
        b.idcpu = KA.allocate(cache.backend, UInt64, np)
        b.px = KA.allocate(cache.backend, _PT, np)
        b.py = KA.allocate(cache.backend, _PT, np)
        b.pz = KA.allocate(cache.backend, _PT, np)
        b.qp = KA.allocate(cache.backend, _PT, np)
        b.up = KA.allocate(cache.backend, _PT, np)
        b.vp = KA.allocate(cache.backend, _PT, np)
        b.wp = KA.allocate(cache.backend, _PT, np)
    end
    b.np = np
    return b
end

@kernel function _copy_soa_to_backup_kernel!(
        d_id, d_px, d_py, d_pz, d_qp, d_up, d_vp, d_wp,
        @Const(soa), @Const(np::Int),
    )
    p = @index(Global, Linear)
    @inbounds if p <= np
        d_id[p] = soa.idcpu[p]
        d_px[p] = soa.px[p]
        d_py[p] = soa.py[p]
        d_pz[p] = soa.pz[p]
        d_qp[p] = soa.real[1][p]
        d_up[p] = soa.real[2][p]
        d_vp[p] = soa.real[3][p]
        d_wp[p] = soa.real[4][p]
    end
end

@kernel function _copy_backup_to_soa_kernel!(
        soa,
        @Const(d_id), @Const(d_px), @Const(d_py), @Const(d_pz),
        @Const(d_qp), @Const(d_up), @Const(d_vp), @Const(d_wp),
        @Const(np::Int),
    )
    p = @index(Global, Linear)
    @inbounds if p <= np
        soa.idcpu[p] = d_id[p]
        soa.px[p] = d_px[p]
        soa.py[p] = d_py[p]
        soa.pz[p] = d_pz[p]
        soa.real[1][p] = d_qp[p]
        soa.real[2][p] = d_up[p]
        soa.real[3][p] = d_vp[p]
        soa.real[4][p] = d_wp[p]
    end
end

mutable struct _GpuTileUploadScratch{
        VI64 <: AbstractVector{UInt64},
        VF64 <: AbstractVector{Float64},
        VI32 <: AbstractVector{Int32},
    }
    idcpu::VI64
    px::VF64
    py::VF64
    pz::VF64
    qp::VF64
    up::VF64
    vp::VF64
    wp::VF64
    sup::VI32
end

function _get_upload_scratch(backend, n::Int)
    sc = get(_PC_UPLOAD_CACHE, backend, nothing)
    if sc === nothing || length(sc.idcpu) < n
        cap = max(n, 64)
        sc = _GpuTileUploadScratch(
            KA.allocate(backend, UInt64, cap),
            KA.allocate(backend, Float64, cap),
            KA.allocate(backend, Float64, cap),
            KA.allocate(backend, Float64, cap),
            KA.allocate(backend, Float64, cap),
            KA.allocate(backend, Float64, cap),
            KA.allocate(backend, Float64, cap),
            KA.allocate(backend, Float64, cap),
            KA.allocate(backend, Int32, cap),
        )
        _PC_UPLOAD_CACHE[backend] = sc
    end
    return sc::_GpuTileUploadScratch
end

@kernel function _scatter_new_particles_kernel!(
        soa, @Const(offset::Int), @Const(n_add::Int),
        @Const(s_id), @Const(s_px), @Const(s_py), @Const(s_pz),
        @Const(s_qp), @Const(s_up), @Const(s_vp), @Const(s_wp), @Const(s_sup),
    )
    idx = @index(Global, Linear)
    @inbounds if idx <= n_add
        dst = offset + idx
        soa.idcpu[dst] = s_id[idx]
        soa.px[dst] = s_px[idx]
        soa.py[dst] = s_py[idx]
        soa.pz[dst] = s_pz[idx]
        soa.real[1][dst] = s_qp[idx]
        soa.real[2][dst] = s_up[idx]
        soa.real[3][dst] = s_vp[idx]
        soa.real[4][dst] = s_wp[idx]
        soa.int[1][dst] = s_sup[idx]
    end
end

function _upload_and_scatter_pc!(
        pc, backend,
        lev::Int, gidx::Int, tidx::Int,
        idcpu_h::Vector{UInt64},
        px_h::Vector{Float64}, py_h::Vector{Float64}, pz_h::Vector{Float64},
        qp_h::Vector{Float64}, up_h::Vector{Float64}, vp_h::Vector{Float64}, wp_h::Vector{Float64},
        sup_h::Vector{Int32},
    )::Int
    n_add = length(idcpu_h)
    n_add == 0 && return 0
    AMReX.ensure_tile!(pc, Int32(lev), Int32(gidx), Int32(tidx))
    old_np = Int(AMReX.tile_num_particles(pc, Int32(lev), Int32(gidx), Int32(tidx)))
    AMReX.resize_tile!(pc, Int32(lev), Int32(gidx), Int32(tidx), old_np + n_add)

    sc = _get_upload_scratch(backend, n_add)
    copyto!(sc.idcpu, 1, idcpu_h, 1, n_add)
    copyto!(sc.px, 1, px_h, 1, n_add)
    copyto!(sc.py, 1, py_h, 1, n_add)
    copyto!(sc.pz, 1, pz_h, 1, n_add)
    copyto!(sc.qp, 1, qp_h, 1, n_add)
    copyto!(sc.up, 1, up_h, 1, n_add)
    copyto!(sc.vp, 1, vp_h, 1, n_add)
    copyto!(sc.wp, 1, wp_h, 1, n_add)
    copyto!(sc.sup, 1, sup_h, 1, n_add)

    soa = AMReX.device_soa_views(pc, lev, gidx, tidx, Val(4), Val(1))
    _scatter_new_particles_kernel!(backend, 256)(
        soa, old_np, n_add,
        sc.idcpu, sc.px, sc.py, sc.pz, sc.qp, sc.up, sc.vp, sc.wp, sc.sup;
        ndrange = n_add,
    )
    return n_add
end

function _download_tile_soa!(
        idv::AbstractVector{UInt64},
        pxv::AbstractVector{Float64}, pyv::AbstractVector{Float64}, pzv::AbstractVector{Float64},
        qpv::AbstractVector{Float64}, upv::AbstractVector{Float64}, vpv::AbstractVector{Float64}, wpv::AbstractVector{Float64},
        pc, backend, lev::Int, gidx::Int, tidx::Int, np::Int,
    )
    np == 0 && return nothing
    sc = _get_upload_scratch(backend, np)
    soa = AMReX.device_soa_views(pc, lev, gidx, tidx, Val(4), Val(0))
    _copy_soa_to_backup_kernel!(backend, 256)(
        sc.idcpu, sc.px, sc.py, sc.pz, sc.qp, sc.up, sc.vp, sc.wp, soa, np; ndrange = np,
    )
    AMReX.sync_julia_stream!()
    copyto!(idv, 1, sc.idcpu, 1, np)
    copyto!(pxv, 1, sc.px, 1, np); copyto!(pyv, 1, sc.py, 1, np); copyto!(pzv, 1, sc.pz, 1, np)
    copyto!(qpv, 1, sc.qp, 1, np)
    copyto!(upv, 1, sc.up, 1, np); copyto!(vpv, 1, sc.vp, 1, np); copyto!(wpv, 1, sc.wp, 1, np)
    return nothing
end

function _upload_tile_soa!(
        pc, backend, lev::Int, gidx::Int, tidx::Int, np::Int,
        idv::AbstractVector{UInt64},
        pxv::AbstractVector{Float64}, pyv::AbstractVector{Float64}, pzv::AbstractVector{Float64},
        qpv::AbstractVector{Float64}, upv::AbstractVector{Float64}, vpv::AbstractVector{Float64}, wpv::AbstractVector{Float64},
    )
    np == 0 && return nothing
    sc = _get_upload_scratch(backend, np)
    copyto!(sc.idcpu, 1, idv, 1, np)
    copyto!(sc.px, 1, pxv, 1, np); copyto!(sc.py, 1, pyv, 1, np); copyto!(sc.pz, 1, pzv, 1, np)
    copyto!(sc.qp, 1, qpv, 1, np)
    copyto!(sc.up, 1, upv, 1, np); copyto!(sc.vp, 1, vpv, 1, np); copyto!(sc.wp, 1, wpv, 1, np)
    soa = AMReX.device_soa_views(pc, lev, gidx, tidx, Val(4), Val(0))
    _copy_backup_to_soa_kernel!(backend, 256)(
        soa, sc.idcpu, sc.px, sc.py, sc.pz, sc.qp, sc.up, sc.vp, sc.wp, np; ndrange = np,
    )
    return nothing
end

function _upload_and_scatter_particles!(
        sp::LP.PicParticles, backend,
        lev::Int, gidx::Int, tidx::Int,
        idcpu_h::Vector{UInt64},
        px_h::Vector{Float64}, py_h::Vector{Float64}, pz_h::Vector{Float64},
        qp_h::Vector{Float64}, up_h::Vector{Float64}, vp_h::Vector{Float64}, wp_h::Vector{Float64},
        sup_h::Vector{Int32},
    )::Int
    return _upload_and_scatter_pc!(
        sp.pc, backend, lev, gidx, tidx,
        idcpu_h, px_h, py_h, pz_h, qp_h, up_h, vp_h, wp_h, sup_h,
    )
end

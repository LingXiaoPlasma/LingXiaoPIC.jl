# GPU KernelAbstractions ports for split_merge.jl (split_particles!, merge_particles!)
# and reactions.jl (set_source!, apply_particle_loss!, add_particles_source!,
# emission_shell_weights, emit_ionosphere_particles!).

const _SPLIT_GPU_CACHE = Dict{Any, Any}()
const _SRC_GPU_CACHE = Dict{Any, Any}()

# ---------------------------------------------------------------------------
# Shared Cell Compaction + Growable Split/Source Spawn Helper
# ---------------------------------------------------------------------------

@inline function _compact_cell_indices!(perm, idcpu, off0::Int, off1::Int)::Int
    write = off0
    @inbounds for idx in (off0 + 1):off1
        p0 = perm[idx]
        if AMReX.is_valid_idcpu(idcpu[Int(p0) + 1])
            write += 1
            perm[write] = p0
        end
    end
    return write - off0
end

struct _SplitGpuBuf{VF <: AbstractVector{Float64}, VI <: AbstractVector{Int32}}
    px::VF
    py::VF
    pz::VF
    qp::VF
    up::VF
    vp::VF
    wp::VF
    sup::VI
end
Adapt.@adapt_structure _SplitGpuBuf

function _alloc_split_buf(backend, cap::Int)
    return _SplitGpuBuf(
        KA.allocate(backend, Float64, cap),
        KA.allocate(backend, Float64, cap),
        KA.allocate(backend, Float64, cap),
        KA.allocate(backend, Float64, cap),
        KA.allocate(backend, Float64, cap),
        KA.allocate(backend, Float64, cap),
        KA.allocate(backend, Float64, cap),
        KA.allocate(backend, Int32, cap),
    )
end

mutable struct _SplitGpuScratch{VI32 <: AbstractVector{Int32}, VF <: AbstractVector{Float64}}
    bins::AMReX.JlDenseBinsAllocated
    d_count::VI32
    h_count::Vector{Int32}
    buf::_SplitGpuBuf{VF, VI32}
    cap::Int
end

function _get_split_scratch(backend, n_needed::Int)
    sc = get(_SPLIT_GPU_CACHE, backend, nothing)
    if sc === nothing
        cap = max(n_needed, 128)
        sc = _SplitGpuScratch(
            AMReX.DenseBins(),
            KA.zeros(backend, Int32, 1),
            Vector{Int32}(undef, 1),
            _alloc_split_buf(backend, cap),
            cap,
        )
        _SPLIT_GPU_CACHE[backend] = sc
        return sc
    end
    sc = sc::_SplitGpuScratch
    if sc.cap < n_needed
        sc.buf = _alloc_split_buf(backend, n_needed)
        sc.cap = n_needed
    end
    return sc
end

@kernel function _append_split_to_soa_kernel!(
        soa, @Const(old_np::Int), @Const(n_add::Int), @Const(buf),
        @Const(base_id::Int), @Const(my_rank::Int),
    )
    n = @index(Global, Linear)
    @inbounds if n <= n_add
        dst = old_np + n
        soa.idcpu[dst] = AMReX.pack_idcpu(base_id + (n - 1), my_rank)
        soa.px[dst] = buf.px[n]
        soa.py[dst] = buf.py[n]
        soa.pz[dst] = buf.pz[n]
        soa.real[LP.iqp_][dst] = buf.qp[n]
        soa.real[LP.iup_][dst] = buf.up[n]
        soa.real[LP.ivp_][dst] = buf.vp[n]
        soa.real[LP.iwp_][dst] = buf.wp[n]
        soa.int[LP.isupID_][dst] = buf.sup[n]
    end
end

# ---------------------------------------------------------------------------
# 1. Split & Merge Particles (DenseBins per tile)
# ---------------------------------------------------------------------------

@kernel function _split_cells_kernel!(
        soa, @Const(offsets), perm, buf, d_count,
        @Const(nx::Int), @Const(ny::Int), @Const(xlo::Int), @Const(ylo::Int), @Const(zlo::Int),
        @Const(ncells::Int), @Const(plo::NTuple{3, Float64}), @Const(xhi_safe::NTuple{3, Float64}),
        @Const(dx::NTuple{3, Float64}),
        @Const(ppc_target::Int), @Const(split_limit::Float64), @Const(q_vac_cell::Float64),
        @Const(use_body::Bool), @Const(bcenter::NTuple{3, Float64}), @Const(brad::Float64),
        @Const(bshape::BS), @Const(bblo::NTuple{3, Float64}), @Const(bbhi::NTuple{3, Float64}), @Const(dx_min::Float64),
        @Const(is_fake_2d::Bool),
        @Const(base_seed::UInt64), @Const(lev::Int), @Const(gidx::Int),
    ) where {BS <: Union{Nothing, LP.AbstractGeoShape}}
    cid = @index(Global, Linear)
    @inbounds if cid <= ncells
        off0 = Int(offsets[cid])
        off1 = Int(offsets[cid + 1])
        ncell = _compact_cell_indices!(perm, soa.idcpu, off0, off1)
        if ncell > 0
            c0 = cid - 1
            ci = xlo + (c0 % nx)
            rem1 = div(c0, nx)
            cj = ylo + (rem1 % ny)
            ck = zlo + div(rem1, ny)

            qpv = soa.real[LP.iqp_]
            total_abs_q = 0.0
            max_abs_q = 0.0
            for idx in 1:ncell
                p = Int(perm[off0 + idx]) + 1
                aq = abs(qpv[p])
                total_abs_q += aq
                aq > max_abs_q && (max_abs_q = aq)
            end
            if !(q_vac_cell > 0.0 && total_abs_q <= q_vac_cell)
                target_q = total_abs_q / max(1, ppc_target)
                q_thresh = split_limit * target_q
                if max_abs_q >= q_thresh || ncell < ppc_target
                    # Insertion sort perm[off0+1:off0+ncell] descending by |qp|
                    for a in 2:ncell
                        key0 = perm[off0 + a]
                        key_q = abs(qpv[Int(key0) + 1])
                        b = a - 1
                        while b >= 1 && abs(qpv[Int(perm[off0 + b]) + 1]) < key_q
                            perm[off0 + b + 1] = perm[off0 + b]
                            b -= 1
                        end
                        perm[off0 + b + 1] = key0
                    end

                    cell_xlo = plo[1] + (ci + 0.05) * dx[1]
                    cell_xhi = plo[1] + (ci + 0.95) * dx[1]
                    cell_ylo = plo[2] + (cj + 0.05) * dx[2]
                    cell_yhi = plo[2] + (cj + 0.95) * dx[2]
                    cell_zlo = is_fake_2d ? 0.0 : (plo[3] + (ck + 0.05) * dx[3])
                    cell_zhi = is_fake_2d ? 0.0 : (plo[3] + (ck + 0.95) * dx[3])
                    brad2 = brad * brad

                    s = _sm64_seed(base_seed, lev, gidx, cid, 71)
                    n_cur = ncell
                    for idx in 1:ncell
                        p = Int(perm[off0 + idx]) + 1
                        if abs(qpv[p]) >= q_thresh || n_cur < ppc_target
                            half_q = 0.5 * qpv[p]
                            qpv[p] = half_q
                            xp = Float64(soa.px[p]); yp = Float64(soa.py[p]); zp = is_fake_2d ? 0.0 : Float64(soa.pz[p])
                            if use_body
                                xp, yp, zp = LP._project_outside_body(
                                    xp, yp, zp, bcenter, brad, bshape, bblo, bbhi, dx_min,
                                    is_fake_2d, plo, xhi_safe,
                                )
                            end

                            rx1, s = _sm64_rand(s); jx = 0.1 * (rx1 - 0.5) * dx[1]
                            ry1, s = _sm64_rand(s); jy = 0.1 * (ry1 - 0.5) * dx[2]
                            jz = 0.0
                            if !is_fake_2d
                                rz1, s = _sm64_rand(s); jz = 0.1 * (rz1 - 0.5) * dx[3]
                            end

                            x1 = clamp(xp - jx, cell_xlo, cell_xhi)
                            y1 = clamp(yp - jy, cell_ylo, cell_yhi)
                            z1 = is_fake_2d ? 0.0 : clamp(zp - jz, cell_zlo, cell_zhi)
                            x2 = clamp(xp + jx, cell_xlo, cell_xhi)
                            y2 = clamp(yp + jy, cell_ylo, cell_yhi)
                            z2 = is_fake_2d ? 0.0 : clamp(zp + jz, cell_zlo, cell_zhi)
                            if use_body && (
                                    !LP._outside_body_sq(x1, y1, z1, bcenter, brad2, bshape, bblo, bbhi, is_fake_2d) ||
                                        !LP._outside_body_sq(x2, y2, z2, bcenter, brad2, bshape, bblo, bbhi, is_fake_2d)
                                )
                                x1 = xp; y1 = yp; z1 = zp
                                x2 = xp; y2 = yp; z2 = zp
                            end

                            soa.px[p] = x1
                            soa.py[p] = y1
                            if !is_fake_2d
                                soa.pz[p] = z1
                            end

                            slot = Int(Atomix.@atomic d_count[1] += Int32(1))
                            buf.px[slot] = x2
                            buf.py[slot] = y2
                            buf.pz[slot] = z2
                            buf.qp[slot] = half_q
                            buf.up[slot] = soa.real[LP.iup_][p]
                            buf.vp[slot] = soa.real[LP.ivp_][p]
                            buf.wp[slot] = soa.real[LP.iwp_][p]
                            buf.sup[slot] = soa.int[LP.isupID_][p]

                            n_cur += 1
                        end
                    end
                end
            end
        end
    end
end

function LP._gpu_split_particles!(
        sp::LP.PicParticles, grid::LP.PICGrid, cfg, rng::LP.AbstractRNG,
    )::Int
    backend = _grid_backend(grid)
    nlev = LP.n_levels(grid)
    is_fake_2d = grid.is_fake_2d
    my_rank = Int(AMReX.mpi_rank())
    ppc_target = sp.config.ppc[1] * sp.config.ppc[2] * (is_fake_2d ? 1 : sp.config.ppc[3])
    m_over_abs_q = sp.config.is_neutral ? sp.mass : (sp.mass / abs(sp.charge))
    use_body = grid.config.use_body && (grid.body_shape_eff !== nothing || grid.config.body_radius > 0.0)
    bcenter = grid.config.body_center
    brad = grid.config.body_radius
    bblo = grid.body_aabb_lo
    bbhi = grid.body_aabb_hi
    bshape_dev = use_body ? _adapt_body_shape(backend, grid.body_shape_eff) : nothing
    base_seed = rand(rng, UInt64)
    n_split_total = 0

    _with_ext_stream(; sync_on_exit = true) do
        for lev in 0:(nlev - 1)
            plo = LP.prob_lo(grid, lev)
            phi_lim = LP.prob_hi(grid, lev)
            xhi_safe = (prevfloat(phi_lim[1]), prevfloat(phi_lim[2]), prevfloat(phi_lim[3]))
            dx = LP.cell_size(grid, lev)
            dx_min = is_fake_2d ? min(dx[1], dx[2]) : min(dx[1], dx[2], dx[3])
            inv_dx = LP.inv_cell_size(grid, lev)
            vol_cell = LP.cell_volume(grid, lev)
            q_vac_cell = cfg.vacuum_density > 0.0 ? (cfg.vacuum_density * vol_cell / max(m_over_abs_q, 1.0e-300)) : 0.0
            inv_dx_bin = is_fake_2d ? (inv_dx[1], inv_dx[2], 0.0) : inv_dx
            cs = grid.cell_status[lev + 1]
            AMReX.each_fab(cs) do mfi, vbx, _
                gidx = Int(AMReX.grid_index(mfi))
                tidx = Int(AMReX.local_tile_index(mfi))
                np = Int(AMReX.tile_num_particles(sp.pc, Int32(lev), Int32(gidx), Int32(tidx)))
                np == 0 && return nothing
                sc = _get_split_scratch(backend, np)
                rx, ry, rz = AMReX.bounds(vbx)
                nx = length(rx); ny = length(ry)
                ncells = nx * ny * (is_fake_2d ? 1 : length(rz))
                xlo, ylo, zlo = first(rx), first(ry), first(rz)

                AMReX.build_particle_bins!(sc.bins, sp.pc, lev, gidx, tidx, vbx, plo, inv_dx_bin)
                offsets, perm = AMReX.device_bin_views(sc.bins)
                soa = AMReX.device_soa_views(sp.pc, lev, gidx, tidx, Val(4), Val(1))
                fill!(sc.d_count, Int32(0))
                _split_cells_kernel!(backend, 128)(
                    soa, offsets, perm, sc.buf, sc.d_count,
                    nx, ny, xlo, ylo, zlo, ncells, plo, xhi_safe, dx,
                    ppc_target, cfg.split_limit, q_vac_cell,
                    use_body, bcenter, brad, bshape_dev, bblo, bbhi, dx_min, is_fake_2d,
                    base_seed, lev, gidx; ndrange = ncells,
                )
                AMReX.sync_julia_stream!()
                copyto!(sc.h_count, 1, sc.d_count, 1, 1)
                n_add = Int(sc.h_count[1])
                if n_add > 0
                    AMReX.resize_tile!(sp.pc, Int32(lev), Int32(gidx), Int32(tidx), np + n_add)
                    base_id = sp.next_id
                    sp.next_id += n_add
                    soa2 = AMReX.device_soa_views(sp.pc, lev, gidx, tidx, Val(4), Val(1))
                    _append_split_to_soa_kernel!(backend, 256)(
                        soa2, np, n_add, sc.buf, base_id, my_rank; ndrange = n_add,
                    )
                    n_split_total += n_add
                end
            end
        end
    end

    any_split = AMReX.parallel_nprocs() > 1 ?
        (AMReX.parallel_reduce_sum_long(Int64(n_split_total)) > 0) :
        (n_split_total > 0)
    any_split && AMReX.redistribute!(sp.pc)
    return n_split_total
end

@kernel function _merge_cells_kernel!(
        soa, @Const(offsets), perm, d_removed,
        @Const(ncells::Int), @Const(max_cell_p::Int), @Const(k_elem::Int),
        @Const(q_vac_cell::Float64), @Const(max_w_ratio::Float64),
        @Const(use_body::Bool), @Const(bcenter::NTuple{3, Float64}), @Const(brad::Float64),
        @Const(bshape::BS), @Const(bblo::NTuple{3, Float64}), @Const(bbhi::NTuple{3, Float64}), @Const(dx_min::Float64),
        @Const(plo::NTuple{3, Float64}), @Const(xhi_safe::NTuple{3, Float64}),
        @Const(is_fake_2d::Bool), @Const(base_seed::UInt64), @Const(lev::Int), @Const(gidx::Int),
    ) where {BS <: Union{Nothing, LP.AbstractGeoShape}}
    cid = @index(Global, Linear)
    @inbounds if cid <= ncells
        off0 = Int(offsets[cid])
        off1 = Int(offsets[cid + 1])
        ncell = _compact_cell_indices!(perm, soa.idcpu, off0, off1)
        if ncell > max_cell_p
            qpv = soa.real[LP.iqp_]
            vac_skip = false
            if q_vac_cell > 0.0
                total_abs_q = 0.0
                for j in 1:ncell
                    total_abs_q += abs(Float64(qpv[Int(perm[off0 + j]) + 1]))
                end
                vac_skip = total_abs_q <= q_vac_cell
            end
            if !vac_skip
                upv = soa.real[LP.iup_]
                vpv = soa.real[LP.ivp_]
                wpv = soa.real[LP.iwp_]

                # Insertion sort perm[off0+1:off0+ncell] ascending by (abs(qp), up+vp+wp)
                for a in 2:ncell
                    key0 = perm[off0 + a]
                    pk = Int(key0) + 1
                    kq = abs(qpv[pk])
                    ks = upv[pk] + vpv[pk] + wpv[pk]
                    b = a - 1
                    while b >= 1
                        pb = Int(perm[off0 + b]) + 1
                        bq = abs(qpv[pb])
                        bs = upv[pb] + vpv[pb] + wpv[pb]
                        if (bq > kq) || (bq == kq && bs > ks)
                            perm[off0 + b + 1] = perm[off0 + b]
                            b -= 1
                        else
                            break
                        end
                    end
                    perm[off0 + b + 1] = key0
                end

                s = _sm64_seed(base_seed, lev, gidx, cid, 89)
                idx_start = 1
                n_cur = ncell
                removed_cell = 0
                brad2 = brad * brad
                while n_cur > max_cell_p && (idx_start + k_elem - 1) <= ncell
                    Q = 0.0
                    x_bar = 0.0; y_bar = 0.0; z_bar = 0.0
                    u_bar = 0.0; v_bar = 0.0; w_bar = 0.0
                    min_w = Inf; max_w = 0.0
                    for j in 0:(k_elem - 1)
                        p = Int(perm[off0 + idx_start + j]) + 1
                        q = Float64(qpv[p])
                        aq = abs(q)
                        aq < min_w && (min_w = aq)
                        aq > max_w && (max_w = aq)
                        Q += q
                        x_bar += q * Float64(soa.px[p])
                        y_bar += q * Float64(soa.py[p])
                        z_bar += q * Float64(soa.pz[p])
                        u_bar += q * Float64(upv[p])
                        v_bar += q * Float64(vpv[p])
                        w_bar += q * Float64(wpv[p])
                    end
                    ratio_ok = !(max_w_ratio > 0.0 && (max_w / max(min_w, 1.0e-300)) > max_w_ratio)
                    if abs(Q) > 1.0e-30 && ratio_ok
                        inv_Q = 1.0 / Q
                        x_bar *= inv_Q; y_bar *= inv_Q; z_bar *= inv_Q
                        u_bar *= inv_Q; v_bar *= inv_Q; w_bar *= inv_Q
                        if use_body && !LP._outside_body_sq(x_bar, y_bar, z_bar, bcenter, brad2, bshape, bblo, bbhi, is_fake_2d)
                            fx = 1.0; fy = 0.0; fz = 0.0
                            best_r2 = 0.0
                            for j in 0:(k_elem - 1)
                                p = Int(perm[off0 + idx_start + j]) + 1
                                dxp = Float64(soa.px[p]) - bcenter[1]
                                dyp = Float64(soa.py[p]) - bcenter[2]
                                dzp = is_fake_2d ? 0.0 : (Float64(soa.pz[p]) - bcenter[3])
                                rp2 = dxp * dxp + dyp * dyp + dzp * dzp
                                if rp2 > best_r2
                                    best_r2 = rp2; fx = dxp; fy = dyp; fz = dzp
                                end
                            end
                            x_bar, y_bar, z_bar = LP._project_outside_body(
                                x_bar, y_bar, z_bar, bcenter, brad, bshape, bblo, bbhi, dx_min,
                                is_fake_2d, plo, xhi_safe, fx, fy, fz,
                            )
                        end

                        p1 = Int(perm[off0 + idx_start]) + 1
                        du1 = Float64(upv[p1]) - u_bar
                        dv1 = Float64(vpv[p1]) - v_bar
                        dw1 = Float64(wpv[p1]) - w_bar

                        sig2 = 0.0
                        nx_v = 0.0; ny_v = 0.0; nz_v = 0.0
                        for j in 0:(k_elem - 1)
                            p = Int(perm[off0 + idx_start + j]) + 1
                            q = Float64(qpv[p])
                            du = Float64(upv[p]) - u_bar
                            dv = Float64(vpv[p]) - v_bar
                            dw = Float64(wpv[p]) - w_bar
                            sig2 += q * (du * du + dv * dv + dw * dw)
                            sgn = (du * du1 + dv * dv1 + dw * dw1) >= 0.0 ? 1.0 : -1.0
                            nx_v += sgn * q * du
                            ny_v += sgn * q * dv
                            nz_v += sgn * q * dw
                        end
                        sigma = sqrt(max(0.0, sig2 * inv_Q))
                        n_norm = sqrt(nx_v * nx_v + ny_v * ny_v + nz_v * nz_v)
                        if n_norm > 1.0e-15
                            nx_v /= n_norm; ny_v /= n_norm; nz_v /= n_norm
                        else
                            u_phi, s = _sm64_rand(s)
                            s_p, c_p = sincos(2π * u_phi)
                            nx_v = c_p; ny_v = s_p; nz_v = 0.0
                        end

                        pa = Int(perm[off0 + idx_start]) + 1
                        pb = Int(perm[off0 + idx_start + 1]) + 1
                        half_Q = 0.5 * Q
                        qpv[pa] = half_Q; qpv[pb] = half_Q
                        soa.px[pa] = x_bar; soa.py[pa] = y_bar; soa.pz[pa] = is_fake_2d ? 0.0 : z_bar
                        soa.px[pb] = x_bar; soa.py[pb] = y_bar; soa.pz[pb] = is_fake_2d ? 0.0 : z_bar
                        upv[pa] = u_bar + sigma * nx_v
                        vpv[pa] = v_bar + sigma * ny_v
                        wpv[pa] = w_bar + sigma * nz_v
                        upv[pb] = u_bar - sigma * nx_v
                        vpv[pb] = v_bar - sigma * ny_v
                        wpv[pb] = w_bar - sigma * nz_v

                        for j in 2:(k_elem - 1)
                            p = Int(perm[off0 + idx_start + j]) + 1
                            soa.idcpu[p] = AMReX.make_invalid_idcpu(soa.idcpu[p])
                        end
                        removed = k_elem - 2
                        removed_cell += removed
                        n_cur -= removed
                    end
                    idx_start += k_elem
                end
                removed_cell > 0 && (Atomix.@atomic d_removed[1] += Int32(removed_cell))
            end
        end
    end
end

function LP._gpu_merge_particles!(
        sp::LP.PicParticles, grid::LP.PICGrid, cfg, rng::LP.AbstractRNG,
    )::Int
    backend = _grid_backend(grid)
    nlev = LP.n_levels(grid)
    is_fake_2d = grid.is_fake_2d
    ppc_target = sp.config.ppc[1] * sp.config.ppc[2] * (is_fake_2d ? 1 : sp.config.ppc[3])
    max_cell_p = max(cfg.n_part_combine, ceil(Int, cfg.merge_limit * ppc_target))
    n_reduce_step = max(1, cfg.n_part_combine - cfg.n_part_new)
    k_elem = n_reduce_step + 2
    m_over_abs_q = sp.config.is_neutral ? sp.mass : (sp.mass / abs(sp.charge))
    use_body = grid.config.use_body && (grid.body_shape_eff !== nothing || grid.config.body_radius > 0.0)
    bcenter = grid.config.body_center
    brad = grid.config.body_radius
    bblo = grid.body_aabb_lo
    bbhi = grid.body_aabb_hi
    bshape_dev = use_body ? _adapt_body_shape(backend, grid.body_shape_eff) : nothing
    max_w_ratio = cfg.max_weight_ratio
    base_seed = rand(rng, UInt64)
    n_removed_total = 0

    _with_ext_stream(; sync_on_exit = true) do
        sc = _get_split_scratch(backend, 1)
        for lev in 0:(nlev - 1)
            plo = LP.prob_lo(grid, lev)
            phi_lim = LP.prob_hi(grid, lev)
            xhi_safe = (prevfloat(phi_lim[1]), prevfloat(phi_lim[2]), prevfloat(phi_lim[3]))
            dx = LP.cell_size(grid, lev)
            dx_min = is_fake_2d ? min(dx[1], dx[2]) : min(dx[1], dx[2], dx[3])
            inv_dx = LP.inv_cell_size(grid, lev)
            vol_cell = LP.cell_volume(grid, lev)
            q_vac_cell = cfg.vacuum_density > 0.0 ? (cfg.vacuum_density * vol_cell / max(m_over_abs_q, 1.0e-300)) : 0.0
            inv_dx_bin = is_fake_2d ? (inv_dx[1], inv_dx[2], 0.0) : inv_dx
            cs = grid.cell_status[lev + 1]
            AMReX.each_fab(cs) do mfi, vbx, _
                gidx = Int(AMReX.grid_index(mfi))
                tidx = Int(AMReX.local_tile_index(mfi))
                np = Int(AMReX.tile_num_particles(sp.pc, Int32(lev), Int32(gidx), Int32(tidx)))
                np < k_elem && return nothing
                rx, ry, rz = AMReX.bounds(vbx)
                ncells = length(rx) * length(ry) * (is_fake_2d ? 1 : length(rz))
                AMReX.build_particle_bins!(sc.bins, sp.pc, lev, gidx, tidx, vbx, plo, inv_dx_bin)
                offsets, perm = AMReX.device_bin_views(sc.bins)
                soa = AMReX.device_soa_views(sp.pc, lev, gidx, tidx, Val(4), Val(0))
                fill!(sc.d_count, Int32(0))
                _merge_cells_kernel!(backend, 128)(
                    soa, offsets, perm, sc.d_count,
                    ncells, max_cell_p, k_elem,
                    q_vac_cell, max_w_ratio, use_body, bcenter, brad, bshape_dev, bblo, bbhi, dx_min,
                    plo, xhi_safe, is_fake_2d, base_seed, lev, gidx; ndrange = ncells,
                )
                AMReX.sync_julia_stream!()
                copyto!(sc.h_count, 1, sc.d_count, 1, 1)
                n_removed_total += Int(sc.h_count[1])
            end
        end
    end

    any_removed = AMReX.parallel_nprocs() > 1 ?
        (AMReX.parallel_reduce_sum_long(Int64(n_removed_total)) > 0) :
        (n_removed_total > 0)
    any_removed && AMReX.redistribute!(sp.pc)
    return n_removed_total
end

# ---------------------------------------------------------------------------
# 2. Reactions: set_source! (zero-MVector 3-pass) & particle loss / source / emission
# ---------------------------------------------------------------------------

mutable struct _SrcGpuScratch{
        VA <: AbstractVector,
        VF <: AbstractVector{Float64},
        VI <: AbstractVector{Int32},
        VEI, VR, VC,
    }
    d_mom::VA
    d_src::VA
    d_lss::VA
    d_neu::VA
    d_nkin::VA
    d_mass::VF
    d_Z::VI
    d_T0::VF
    d_cx::VF
    d_photo::VF
    d_impact::VEI
    d_comp_sp::VI
    d_recomb::VR
    d_chem::VC
end

function _ensure_src_arr_vec!(v, backend, h_vec::Vector{T}) where {T}
    n = length(h_vec)
    if length(v) < n
        v = KA.allocate(backend, T, n)
    end
    copyto!(v, 1, h_vec, 1, n)
    return v
end

function _get_src_scratch(backend, ::Type{ArrT}) where {ArrT}
    sc = get(_SRC_GPU_CACHE, backend, nothing)
    if sc === nothing
        sc = _SrcGpuScratch(
            KA.allocate(backend, ArrT, 1),
            KA.allocate(backend, ArrT, 1),
            KA.allocate(backend, ArrT, 1),
            KA.allocate(backend, ArrT, 1),
            KA.allocate(backend, ArrT, 1),
            KA.zeros(backend, Float64, 1),
            KA.zeros(backend, Int32, 1),
            KA.zeros(backend, Float64, 1),
            KA.zeros(backend, Float64, 1),
            KA.zeros(backend, Float64, 1),
            KA.allocate(backend, LP.ElectronImpact, 1),
            KA.zeros(backend, Int32, 1),
            KA.allocate(backend, LP.Recombination, 1),
            KA.allocate(backend, LP.ChemistryReaction, 1),
        )
        _SRC_GPU_CACHE[backend] = sc
    end
    return sc::_SrcGpuScratch
end

@inline function _src_ne_Te(
        d_mom, fab_idx::Int, nf::Int, i::Int, j::Int, k::Int,
        nS::Int, eS::Int, hybrid_Te::Float64, d_mass, d_Z,
    )::Tuple{Float64, Float64}
    @inbounds if eS > 0
        ms = d_mom[(eS - 1) * nf + fab_idx]
        rho_e = ms[i, j, k, LP.iRho_]
        ne = rho_e > 0.0 ? rho_e / d_mass[eS] : 0.0
        Te = 0.0
        if ne > 0.0
            p = (ms[i, j, k, LP.iPxx_] + ms[i, j, k, LP.iPyy_] + ms[i, j, k, LP.iPzz_]) / 3.0
            Te = max(p, 0.0) / ne
        end
        return (ne, Te)
    else
        ne = 0.0
        for s in 1:nS
            if d_Z[s] > Int32(0)
                rho_s = d_mom[(s - 1) * nf + fab_idx][i, j, k, LP.iRho_]
                rho_s > 0.0 && (ne += Float64(d_Z[s]) * (rho_s / d_mass[s]))
            end
        end
        return (ne, hybrid_Te)
    end
end

@kernel function _set_source_loss_kernel!(
        @Const(d_ref), @Const(d_mom), @Const(d_lss),
        @Const(d_neu), @Const(nC::Int),
        @Const(nS::Int), @Const(nf::Int), @Const(eS::Int), @Const(hybrid_Te::Float64),
        @Const(d_mass), @Const(d_Z),
        @Const(d_cx), @Const(has_cx::Bool),
        @Const(d_recomb), @Const(n_recomb::Int),
        @Const(d_chem), @Const(n_chem::Int),
        @Const(mx::Int), @Const(my::Int), @Const(mz::Int),
    )
    lin = @index(Global, Linear)
    total = mx * my * mz * nf
    @inbounds if lin <= total
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        e = d_ref[fab_idx]
        vx = Int(e.valid_dims[1]); vy = Int(e.valid_dims[2]); vz = Int(e.valid_dims[3])
        if tx0 < vx && ty0 < vy && tz0 < vz
            i = Int(e.valid_lo[1]) + tx0
            j = Int(e.valid_lo[2]) + ty0
            k = Int(e.valid_lo[3]) + tz0

            ne, Te = _src_ne_Te(d_mom, fab_idx, nf, i, j, k, nS, eS, hybrid_Te, d_mass, d_Z)
            neu = d_neu[fab_idx]
            frac = nC > 0 ? neu[i, j, k, 3nC + 1] : 1.0
            inv_frac = frac > 0.0 ? 1.0 / frac : 0.0

            for s in 1:nS
                ms = d_mom[(s - 1) * nf + fab_idx]
                rho = ms[i, j, k, LP.iRho_]
                umag = 0.0
                if rho > 0.0
                    inv_r = 1.0 / rho
                    ux = ms[i, j, k, LP.iMx_] * inv_r
                    uy = ms[i, j, k, LP.iMy_] * inv_r
                    uz = ms[i, j, k, LP.iMz_] * inv_r
                    umag = sqrt(ux * ux + uy * uy + uz * uz)
                end

                nuL_s = 0.0
                if has_cx && d_Z[s] > Int32(0)
                    for c in 1:nC
                        nn = frac > 0.0 ? neu[i, j, k, c] * inv_frac : 0.0
                        nn > 0.0 && (nuL_s += nn * d_cx[c + (s - 1) * nC] * umag)
                    end
                end
                for ir in 1:n_recomb
                    r = d_recomb[ir]
                    if r.species == s
                        nuL_s += LP._recomb_k(r, Te) * ne
                    end
                end
                for ir in 1:n_chem
                    rx_item = d_chem[ir]
                    if rx_item.reactant == s
                        c = rx_item.neutral
                        v = if rx_item.is_photo
                            ep = neu[i, j, k, 2nC + c]
                            rx_item.rate * (ep > 0.0 ? neu[i, j, k, nC + c] / ep : 0.0)
                        else
                            LP._chem_k(rx_item, Te) * (c > 0 ? (frac > 0.0 ? neu[i, j, k, c] * inv_frac : 0.0) : ne)
                        end
                        v > 0.0 && (nuL_s += v)
                    end
                end
                d_lss[(s - 1) * nf + fab_idx][i, j, k, 1] = nuL_s
            end
        end
    end
end

@kernel function _set_source_prod_kernel!(
        @Const(d_ref), @Const(d_mom), @Const(d_src), @Const(d_lss),
        @Const(d_neu), @Const(d_nkin), @Const(nC::Int),
        @Const(nS::Int), @Const(nf::Int), @Const(eS::Int), @Const(hybrid_Te::Float64),
        @Const(dt::Float64), @Const(d_mass), @Const(d_Z), @Const(d_T0),
        @Const(d_cx), @Const(has_cx::Bool),
        @Const(d_photo), @Const(has_photo::Bool),
        @Const(d_impact), @Const(has_impact::Bool),
        @Const(d_comp_sp), @Const(has_comp::Bool),
        @Const(d_chem), @Const(n_chem::Int),
        @Const(mx::Int), @Const(my::Int), @Const(mz::Int),
    )
    lin = @index(Global, Linear)
    total = mx * my * mz * nf
    @inbounds if lin <= total
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        e = d_ref[fab_idx]
        vx = Int(e.valid_dims[1]); vy = Int(e.valid_dims[2]); vz = Int(e.valid_dims[3])
        if tx0 < vx && ty0 < vy && tz0 < vz
            i = Int(e.valid_lo[1]) + tx0
            j = Int(e.valid_lo[2]) + ty0
            k = Int(e.valid_lo[3]) + tz0

            ne, Te = _src_ne_Te(d_mom, fab_idx, nf, i, j, k, nS, eS, hybrid_Te, d_mass, d_Z)
            neu = d_neu[fab_idx]
            nkin = d_nkin[fab_idx]
            frac = nC > 0 ? neu[i, j, k, 3nC + 1] : 1.0
            inv_frac = frac > 0.0 ? 1.0 / frac : 0.0

            if has_comp
                for c in 1:nC
                    p = Int(d_comp_sp[c])
                    dens = neu[i, j, k, c]
                    if dens > 0.0
                        Sion = 0.0
                        has_photo && (Sion += d_photo[c] * neu[i, j, k, nC + c])
                        has_impact && (Sion += LP._impact_rate(d_impact[c], ne, Te) * neu[i, j, k, 2nC + c])
                        Scx = 0.0
                        if has_cx
                            for s in 1:nS
                                if d_Z[s] > Int32(0)
                                    ms = d_mom[(s - 1) * nf + fab_idx]
                                    rho = ms[i, j, k, LP.iRho_]
                                    if rho > 0.0
                                        inv_r = 1.0 / rho
                                        ns = rho / d_mass[s]
                                        ux = ms[i, j, k, LP.iMx_] * inv_r
                                        uy = ms[i, j, k, LP.iMy_] * inv_r
                                        uz = ms[i, j, k, LP.iMz_] * inv_r
                                        um = sqrt(ux * ux + uy * uy + uz * uz)
                                        stf_s = LP.stiff_factor(d_lss[(s - 1) * nf + fab_idx][i, j, k, 1] * dt)
                                        Scx += dens * ns * stf_s * d_cx[c + (s - 1) * nC] * um
                                    end
                                end
                            end
                        end
                        S = Sion + Scx
                        bk = 4 * (c - 1)
                        unx = nkin[i, j, k, bk + 1]
                        uny = nkin[i, j, k, bk + 2]
                        unz = nkin[i, j, k, bk + 3]
                        Tn = nkin[i, j, k, bk + 4]

                        sr_p = d_src[(p - 1) * nf + fab_idx]
                        sr_p[i, j, k, 1] += S
                        sr_p[i, j, k, 2] += S * unx
                        sr_p[i, j, k, 3] += S * uny
                        sr_p[i, j, k, 4] += S * unz
                        sr_p[i, j, k, 5] += S * Tn

                        if Sion > 0.0 && eS > 0
                            sr_e = d_src[(eS - 1) * nf + fab_idx]
                            sr_e[i, j, k, 1] += Sion
                            sr_e[i, j, k, 2] += Sion * unx
                            sr_e[i, j, k, 3] += Sion * uny
                            sr_e[i, j, k, 4] += Sion * unz
                            sr_e[i, j, k, 5] += Sion * Tn
                        end
                    end
                end
            end

            for ir in 1:n_chem
                rx_item = d_chem[ir]
                if rx_item.product > 0
                    c = rx_item.neutral
                    sR = 0.0
                    if rx_item.reactant > 0
                        r = rx_item.reactant
                        v = if rx_item.is_photo
                            ep = neu[i, j, k, 2nC + c]
                            rx_item.rate * (ep > 0.0 ? neu[i, j, k, nC + c] / ep : 0.0)
                        else
                            LP._chem_k(rx_item, Te) * (c > 0 ? (frac > 0.0 ? neu[i, j, k, c] * inv_frac : 0.0) : ne)
                        end
                        if v > 0.0
                            mr = d_mom[(r - 1) * nf + fab_idx]
                            rho_r = mr[i, j, k, LP.iRho_]
                            nr = rho_r > 0.0 ? rho_r / d_mass[r] : 0.0
                            stf_r = LP.stiff_factor(d_lss[(r - 1) * nf + fab_idx][i, j, k, 1] * dt)
                            sR = v * stf_r * nr * frac
                        end
                    elseif c > 0
                        sR = rx_item.is_photo ?
                            rx_item.rate * neu[i, j, k, nC + c] :
                            LP._chem_k(rx_item, Te) * ne * neu[i, j, k, 2nC + c]
                    end

                    if sR > 0.0
                        p = rx_item.product
                        sr_p = d_src[(p - 1) * nf + fab_idx]
                        sr_p[i, j, k, 1] += sR
                        if rx_item.reactant > 0
                            r = rx_item.reactant
                            mr = d_mom[(r - 1) * nf + fab_idx]
                            rho_r = mr[i, j, k, LP.iRho_]
                            if rho_r > 0.0
                                inv_rr = 1.0 / rho_r
                                nr = rho_r / d_mass[r]
                                p_r = (mr[i, j, k, LP.iPxx_] + mr[i, j, k, LP.iPyy_] + mr[i, j, k, LP.iPzz_]) / 3.0
                                T_r = max(p_r, 0.0) / nr
                                sr_p[i, j, k, 2] += sR * (mr[i, j, k, LP.iMx_] * inv_rr)
                                sr_p[i, j, k, 3] += sR * (mr[i, j, k, LP.iMy_] * inv_rr)
                                sr_p[i, j, k, 4] += sR * (mr[i, j, k, LP.iMz_] * inv_rr)
                                sr_p[i, j, k, 5] += sR * T_r
                            end
                        else
                            kT = c > 0 ? d_T0[c] : 0.0
                            sr_p[i, j, k, 5] += sR * kT
                            if eS > 0
                                sr_e = d_src[(eS - 1) * nf + fab_idx]
                                sr_e[i, j, k, 1] += sR
                                sr_e[i, j, k, 5] += sR * kT
                            end
                        end
                    end
                end
            end
        end
    end
end

@kernel function _set_source_ele_recomb_kernel!(
        @Const(d_ref), @Const(d_mom), @Const(d_lss),
        @Const(d_neu), @Const(nC::Int),
        @Const(nS::Int), @Const(nf::Int), @Const(eS::Int), @Const(hybrid_Te::Float64),
        @Const(dt::Float64), @Const(d_mass), @Const(d_Z),
        @Const(d_recomb), @Const(n_recomb::Int),
        @Const(d_chem), @Const(n_chem::Int),
        @Const(mx::Int), @Const(my::Int), @Const(mz::Int),
    )
    lin = @index(Global, Linear)
    total = mx * my * mz * nf
    @inbounds if lin <= total
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        e = d_ref[fab_idx]
        vx = Int(e.valid_dims[1]); vy = Int(e.valid_dims[2]); vz = Int(e.valid_dims[3])
        if tx0 < vx && ty0 < vy && tz0 < vz
            i = Int(e.valid_lo[1]) + tx0
            j = Int(e.valid_lo[2]) + ty0
            k = Int(e.valid_lo[3]) + tz0

            ne, Te = _src_ne_Te(d_mom, fab_idx, nf, i, j, k, nS, eS, hybrid_Te, d_mass, d_Z)
            if ne > 0.0
                neu = d_neu[fab_idx]
                frac = nC > 0 ? neu[i, j, k, 3nC + 1] : 1.0
                inv_frac = frac > 0.0 ? 1.0 / frac : 0.0
                recomb = 0.0
                for s in 1:nS
                    rho_s = d_mom[(s - 1) * nf + fab_idx][i, j, k, LP.iRho_]
                    if rho_s > 0.0
                        ns = rho_s / d_mass[s]
                        nuR_s = 0.0
                        for ir in 1:n_recomb
                            r = d_recomb[ir]
                            r.species == s && (nuR_s += LP._recomb_k(r, Te) * ne)
                        end
                        for ir in 1:n_chem
                            rx_item = d_chem[ir]
                            if rx_item.reactant == s && rx_item.product == 0
                                c = rx_item.neutral
                                v = if rx_item.is_photo
                                    ep = neu[i, j, k, 2nC + c]
                                    rx_item.rate * (ep > 0.0 ? neu[i, j, k, nC + c] / ep : 0.0)
                                else
                                    LP._chem_k(rx_item, Te) * (c > 0 ? (frac > 0.0 ? neu[i, j, k, c] * inv_frac : 0.0) : ne)
                                end
                                v > 0.0 && (nuR_s += v)
                            end
                        end
                        if nuR_s > 0.0
                            stf_s = LP.stiff_factor(d_lss[(s - 1) * nf + fab_idx][i, j, k, 1] * dt)
                            recomb += ns * nuR_s * stf_s
                        end
                    end
                end
                if recomb > 0.0
                    d_lss[(eS - 1) * nf + fab_idx][i, j, k, 1] =
                        dt > 0.0 ? -log1p(-min(recomb * dt / ne, 1.0 - 1.0e-12)) / dt : recomb / ne
                end
            end
        end
    end
end

function _copy_vec_to_dev(v_dev, backend, h_vec)
    n = max(1, length(h_vec))
    T = eltype(h_vec)
    if length(v_dev) < n
        v_dev = KA.allocate(backend, T, n)
    end
    isempty(h_vec) || copyto!(v_dev, 1, h_vec, 1, length(h_vec))
    return v_dev
end

function LP._gpu_set_source!(rs::LP.ReactionSet, sim, dt::Float64)::Nothing
    grid = sim.grid
    backend = _grid_backend(grid)
    species = LP._species_of(sim)
    nS = length(species)
    nC = rs.exo === nothing ? 0 : LP.n_components(rs.exo)
    eS = rs.electron_species
    sc_h = rs.scratch
    desc_init = _get_desc(rs.node_source[1][1])
    desc_init.n_fabs == 0 && return nothing
    ArrT = fieldtype(eltype(desc_init.entries), :arr)
    sc = _get_src_scratch(backend, ArrT)

    has_cx = !isempty(rs.cx)
    has_photo = !isempty(rs.photo)
    has_impact = !isempty(rs.impact)
    has_comp = !isempty(rs.comp_species)
    n_recomb = length(rs.recomb)
    n_chem = length(rs.chem)

    sc.d_mass = _copy_vec_to_dev(sc.d_mass, backend, sc_h.mass)
    sc.d_Z = _copy_vec_to_dev(sc.d_Z, backend, Int32.(sc_h.Z))
    sc.d_T0 = _copy_vec_to_dev(sc.d_T0, backend, sc_h.T0)
    has_cx && (sc.d_cx = _copy_vec_to_dev(sc.d_cx, backend, vec(rs.cx)))
    has_photo && (sc.d_photo = _copy_vec_to_dev(sc.d_photo, backend, rs.photo))
    has_impact && (sc.d_impact = _copy_vec_to_dev(sc.d_impact, backend, rs.impact))
    has_comp && (sc.d_comp_sp = _copy_vec_to_dev(sc.d_comp_sp, backend, Int32.(rs.comp_species)))
    n_recomb > 0 && (sc.d_recomb = _copy_vec_to_dev(sc.d_recomb, backend, rs.recomb))
    n_chem > 0 && (sc.d_chem = _copy_vec_to_dev(sc.d_chem, backend, rs.chem))

    _with_ext_stream(; sync_on_exit = true) do
        for lev in 0:(LP.n_levels(grid) - 1)
            for s in 1:nS
                AMReX.set_val!(rs.node_source[s][lev + 1], 0.0)
                AMReX.set_val!(rs.node_loss[s][lev + 1], 0.0)
            end
            desc_ref = _get_desc(rs.node_source[1][lev + 1])
            nf = desc_ref.n_fabs
            nf == 0 && continue

            h_mom = Vector{ArrT}(undef, nS * nf)
            h_src = Vector{ArrT}(undef, nS * nf)
            h_lss = Vector{ArrT}(undef, nS * nf)
            for s in 1:nS
                base = (s - 1) * nf
                _fill_mf_device_arrs!(h_mom, sim.node_plasma[s][lev + 1], base)
                _fill_mf_device_arrs!(h_src, rs.node_source[s][lev + 1], base)
                _fill_mf_device_arrs!(h_lss, rs.node_loss[s][lev + 1], base)
            end
            sc.d_mom = _ensure_src_arr_vec!(sc.d_mom, backend, h_mom)
            sc.d_src = _ensure_src_arr_vec!(sc.d_src, backend, h_src)
            sc.d_lss = _ensure_src_arr_vec!(sc.d_lss, backend, h_lss)

            if nC > 0
                h_neu = Vector{ArrT}(undef, nf)
                h_nkin = Vector{ArrT}(undef, nf)
                _fill_mf_device_arrs!(h_neu, rs.neu[lev + 1], 0)
                _fill_mf_device_arrs!(h_nkin, rs.neu_kin[lev + 1], 0)
                sc.d_neu = _ensure_src_arr_vec!(sc.d_neu, backend, h_neu)
                sc.d_nkin = _ensure_src_arr_vec!(sc.d_nkin, backend, h_nkin)
            else
                sc.d_neu = _ensure_src_arr_vec!(sc.d_neu, backend, h_src[1:nf])
                sc.d_nkin = _ensure_src_arr_vec!(sc.d_nkin, backend, h_src[1:nf])
            end

            mx, my, mz = Int(desc_ref.max_valid_dims[1]), Int(desc_ref.max_valid_dims[2]), Int(desc_ref.max_valid_dims[3])
            _launch_3d!(
                _set_source_loss_kernel!, backend, mx, my, mz, nf,
                desc_ref, sc.d_mom, sc.d_lss, sc.d_neu, nC, nS, nf, eS, rs.hybrid_Te,
                sc.d_mass, sc.d_Z, sc.d_cx, has_cx, sc.d_recomb, n_recomb,
                sc.d_chem, n_chem, mx, my, mz,
            )
            _launch_3d!(
                _set_source_prod_kernel!, backend, mx, my, mz, nf,
                desc_ref, sc.d_mom, sc.d_src, sc.d_lss, sc.d_neu, sc.d_nkin, nC,
                nS, nf, eS, rs.hybrid_Te, dt, sc.d_mass, sc.d_Z, sc.d_T0,
                sc.d_cx, has_cx, sc.d_photo, has_photo, sc.d_impact, has_impact,
                sc.d_comp_sp, has_comp, sc.d_chem, n_chem, mx, my, mz,
            )
            if eS > 0 && (n_recomb > 0 || n_chem > 0)
                _launch_3d!(
                    _set_source_ele_recomb_kernel!, backend, mx, my, mz, nf,
                    desc_ref, sc.d_mom, sc.d_lss, sc.d_neu, nC, nS, nf, eS, rs.hybrid_Te,
                    dt, sc.d_mass, sc.d_Z, sc.d_recomb, n_recomb, sc.d_chem, n_chem,
                    mx, my, mz,
                )
            end

            for s in 1:nS
                AMReX.fill_boundary!(rs.node_source[s][lev + 1], LP.geometry(grid, lev))
                AMReX.fill_boundary!(rs.node_loss[s][lev + 1], LP.geometry(grid, lev))
            end
        end
    end

    if rs.exo !== nothing && LP.Exosphere.coupling_mode(rs.exo) === LP.Exosphere.TwoWayCoupling()
        LP._deposit_pic_neutral_feedback!(rs, sim, dt)
    end
    return nothing
end

# ---------------------------------------------------------------------------
# 3. Particle Loss, Volume Source Injection, Ionosphere Emission
# ---------------------------------------------------------------------------

@kernel function _apply_particle_loss_kernel!(
        soa, @Const(np::Int), @Const(L_arr), @Const(cs_arr), @Const(active_only::Bool),
        @Const(rx0::Int), @Const(rx1::Int), @Const(ry0::Int), @Const(ry1::Int),
        @Const(rz0::Int), @Const(rz1::Int),
        @Const(plo::NTuple{3, Float64}), @Const(inv_dx::NTuple{3, Float64}),
        @Const(dt::Float64), @Const(wmin::Float64), @Const(is_fake_2d::Bool),
        @Const(base_seed::UInt64), @Const(lev::Int), @Const(gidx::Int), @Const(tidx::Int),
    )
    p = @index(Global, Linear)
    @inbounds if p <= np
        if AMReX.is_valid_idcpu(soa.idcpu[p])
            xp = Float64(soa.px[p]); yp = Float64(soa.py[p]); zp = Float64(soa.pz[p])
            active = true
            if active_only
                ic = clamp(floor(Int, (xp - plo[1]) * inv_dx[1]), rx0, rx1)
                jc = clamp(floor(Int, (yp - plo[2]) * inv_dx[2]), ry0, ry1)
                kc = is_fake_2d ? rz0 : clamp(floor(Int, (zp - plo[3]) * inv_dx[3]), rz0, rz1)
                active = Bit.is_kinetic_active(cs_arr[ic, jc, kc, 1])
            end
            if active
                z_eval = is_fake_2d ? 0.0 : zp
                (i0, j0, k0), _, w = LP.find_node_interpolation_cic(xp, yp, z_eval, plo, inv_dx, is_fake_2d)
                ν = LP._cic_scalar(L_arr, i0, j0, k0, w, 1, is_fake_2d)
                if ν > 0.0
                    νdt = ν * dt
                    if νdt > 50.0
                        soa.idcpu[p] = AMReX.make_invalid_idcpu(soa.idcpu[p])
                    else
                        soa.real[LP.iqp_][p] *= exp(-νdt)
                        a = abs(soa.real[LP.iqp_][p])
                        if a < wmin
                            s = _sm64_seed(base_seed, lev, gidx, tidx, p)
                            u_rr, _ = _sm64_rand(s)
                            if u_rr * wmin < a
                                soa.real[LP.iqp_][p] *= wmin / a
                            else
                                soa.idcpu[p] = AMReX.make_invalid_idcpu(soa.idcpu[p])
                            end
                        end
                    end
                end
            end
        end
    end
end

function LP._gpu_apply_particle_loss!(
        sp::LP.PicParticles, grid::LP.PICGrid, node_loss, dt::Float64,
        step::Int, min_loss_weight_ratio::Float64, active_only::Bool, rng::LP.AbstractRNG,
    )::Nothing
    backend = _grid_backend(grid)
    is_fake_2d = grid.is_fake_2d
    ppc = sp.config.ppc
    npc = ppc[1] * ppc[2] * (is_fake_2d ? 1 : ppc[3])
    abs_qom = sp.config.is_neutral ? 1.0 : abs(sp.charge) / sp.mass
    base_seed = _sm64_seed(rand(rng, UInt64), step, 313, 0, 0)

    _with_ext_stream(; sync_on_exit = true) do
        for lev in 0:(LP.n_levels(grid) - 1)
            plo = LP.prob_lo(grid, lev)
            inv_dx = LP.inv_cell_size(grid, lev)
            vol = LP.cell_volume(grid, lev)
            wmin = min_loss_weight_ratio * abs_qom * sp.config.density * vol / max(npc, 1)
            cs = grid.cell_status[lev + 1]
            AMReX.each_fab(node_loss[lev + 1]) do mfi, vbx, _
                gidx = Int(AMReX.grid_index(mfi))
                tidx = Int(AMReX.local_tile_index(mfi))
                np = Int(AMReX.tile_num_particles(sp.pc, Int32(lev), Int32(gidx), Int32(tidx)))
                np == 0 && return nothing
                soa = AMReX.device_soa_views(sp.pc, lev, gidx, tidx, Val(1), Val(0))
                L_arr = AMReX.device_array4(node_loss[lev + 1], mfi)
                cs_arr = AMReX.device_iarray4(cs, mfi)
                rx, ry, rz = AMReX.bounds(vbx)
                _apply_particle_loss_kernel!(backend, 256)(
                    soa, np, L_arr, cs_arr, active_only,
                    first(rx), last(rx) - 1, first(ry), last(ry) - 1, first(rz), last(rz) - 1,
                    plo, inv_dx, dt, wmin, is_fake_2d, base_seed, lev, gidx, tidx;
                    ndrange = np,
                )
            end
        end
    end
    AMReX.redistribute!(sp.pc)
    return nothing
end

@kernel function _add_particles_source_kernel!(
        @Const(S_arr), @Const(st_arr), buf::_MccSpawnGpuBuf, d_count,
        @Const(nx::Int), @Const(ny::Int), @Const(xlo::Int), @Const(ylo::Int), @Const(zlo::Int),
        @Const(ncells::Int), @Const(plo::NTuple{3, Float64}), @Const(dx::NTuple{3, Float64}),
        @Const(inv_dx::NTuple{3, Float64}), @Const(vol::Float64), @Const(dt::Float64),
        @Const(m::Float64), @Const(abs_qom::Float64), @Const(qom_sign::Int),
        @Const(sp_dens::Float64), @Const(init_ppc::Int), @Const(ndim::Int), @Const(is_fake_2d::Bool),
        @Const(opts_ppc::NTuple{3, Int}), @Const(opts_npc::Int),
        @Const(adaptive_ppc::Bool), @Const(min_weight_ratio::Float64), @Const(n_ref::Float64),
        @Const(use_body::Bool), @Const(bc::NTuple{3, Float64}), @Const(br2::Float64),
        @Const(bshape::BS), @Const(bblo::NTuple{3, Float64}), @Const(bbhi::NTuple{3, Float64}),
        @Const(active_only::Bool), @Const(lev::Int), @Const(step::Int),
    ) where {BS <: Union{Nothing, LP.AbstractGeoShape}}
    cid = @index(Global, Linear)
    @inbounds if cid <= ncells
        c0 = cid - 1
        i = xlo + (c0 % nx)
        rem1 = div(c0, nx)
        j = ylo + (rem1 % ny)
        k = zlo + div(rem1, ny)

        st = st_arr[i, j, k, 1]
        if !Bit.is_refined(st) && (!active_only || Bit.is_kinetic_active(st))
            xc = plo[1] + (i + 0.5) * dx[1]
            yc = plo[2] + (j + 0.5) * dx[2]
            zc = is_fake_2d ? bc[3] : plo[3] + (k + 0.5) * dx[3]
            in_body = use_body && LP._point_inside_body(xc, yc, zc, bc, br2, bshape, bblo, bbhi, is_fake_2d)
            if !in_body
                (ic0, jc0, kc0), _, wc = LP.find_node_interpolation_cic(xc, yc, zc, plo, inv_dx, is_fake_2d)
                nsrc = LP._cic_scalar(S_arr, ic0, jc0, kc0, wc, 1, is_fake_2d) * dt
                if nsrc > 0.0
                    ppc1, ppc2, ppc3 = opts_ppc[1], opts_ppc[2], opts_ppc[3]
                    if adaptive_ppc
                        avg_init = (sp_dens / m) / init_ppc
                        avg_src = nsrc / opts_npc
                        target = 0.1 * avg_init
                        if avg_src < target
                            ratio = (avg_src / target)^(1 / ndim)
                            ppc1 = max(1, floor(Int, ppc1 * ratio))
                            ppc2 = max(1, floor(Int, ppc2 * ratio))
                            ppc3 = is_fake_2d ? 1 : max(1, floor(Int, ppc3 * ratio))
                        end
                    end
                    npc = is_fake_2d ? (ppc1 * ppc2) : (ppc1 * ppc2 * ppc3)
                    wscale = 1.0
                    s = _sm64_seed(UInt64(919 + step * 1000003), lev, i, j, k)
                    skip_cell = false
                    if min_weight_ratio > 0.0
                        wmin = min_weight_ratio * n_ref / init_ppc
                        if nsrc / npc < wmin
                            npc = 1
                            if nsrc < wmin
                                u_rr, s = _sm64_rand(s)
                                if u_rr * wmin >= nsrc
                                    skip_cell = true
                                else
                                    wscale = wmin / nsrc
                                end
                            end
                        end
                    end
                    if !skip_cell
                        q_coef = qom_sign * abs_qom * vol * m * dt / npc * wscale
                        for _ in 1:npc
                            rx1, s = _sm64_rand(s); ry1, s = _sm64_rand(s)
                            xp = plo[1] + (i + rx1) * dx[1]
                            yp = plo[2] + (j + ry1) * dx[2]
                            zp = 0.0
                            if !is_fake_2d
                                rz1, s = _sm64_rand(s)
                                zp = plo[3] + (k + rz1) * dx[3]
                            end
                            (i0, j0, k0), _, w = LP.find_node_interpolation_cic(xp, yp, zp, plo, inv_dx, is_fake_2d)
                            sn = LP._cic_scalar(S_arr, i0, j0, k0, w, 1, is_fake_2d)
                            if sn > 0.0
                                inv_sn = 1.0 / sn
                                ux = LP._cic_scalar(S_arr, i0, j0, k0, w, 2, is_fake_2d) * inv_sn
                                uy = LP._cic_scalar(S_arr, i0, j0, k0, w, 3, is_fake_2d) * inv_sn
                                uz = LP._cic_scalar(S_arr, i0, j0, k0, w, 4, is_fake_2d) * inv_sn
                                T = max(LP._cic_scalar(S_arr, i0, j0, k0, w, 5, is_fake_2d) * inv_sn, 0.0)
                                uth = sqrt(T / m)
                                g1, g2, s = _sm64_randn2(s)
                                g3, _, s = _sm64_randn2(s)
                                slot = Int(Atomix.@atomic d_count[1] += Int32(1))
                                buf.px[slot] = xp
                                buf.py[slot] = yp
                                buf.pz[slot] = zp
                                buf.qp[slot] = q_coef * sn
                                buf.up[slot] = ux + uth * g1
                                buf.vp[slot] = uy + uth * g2
                                buf.wp[slot] = uz + uth * g3
                            end
                        end
                    end
                end
            end
        end
    end
end

function LP._gpu_add_particles_source!(
        sp::LP.PicParticles, grid::LP.PICGrid, node_source, dt::Float64,
        opts::LP.SourceParticles, n_ref::Float64, step::Int, active_only::Bool, rng::LP.AbstractRNG,
    )::Int
    backend = _grid_backend(grid)
    is_fake_2d = grid.is_fake_2d
    my_rank = Int(AMReX.mpi_rank())
    abs_qom = abs(sp.charge) / sp.mass
    m = sp.mass
    init_ppc = sp.config.ppc[1] * sp.config.ppc[2] * (is_fake_2d ? 1 : sp.config.ppc[3])
    ndim = is_fake_2d ? 2 : 3
    opts_npc = is_fake_2d ? (opts.ppc[1] * opts.ppc[2]) : (opts.ppc[1] * opts.ppc[2] * opts.ppc[3])
    use_body = grid.config.use_body
    bc = grid.config.body_center
    br2 = grid.config.body_radius^2
    bblo = grid.body_aabb_lo
    bbhi = grid.body_aabb_hi
    bshape_dev = use_body ? _adapt_body_shape(backend, grid.body_shape_eff) : nothing
    total_added = 0

    _with_ext_stream(; sync_on_exit = true) do
        for lev in 0:(LP.n_levels(grid) - 1)
            plo = LP.prob_lo(grid, lev)
            dx = LP.cell_size(grid, lev)
            inv_dx = LP.inv_cell_size(grid, lev)
            vol = LP.cell_volume(grid, lev)
            cs = grid.cell_status[lev + 1]
            AMReX.each_fab(cs) do mfi, vbx, _
                gidx = Int(AMReX.grid_index(mfi))
                tidx = Int(AMReX.local_tile_index(mfi))
                rx, ry, rz = AMReX.bounds(vbx)
                nx = length(rx); ny = length(ry); nz = is_fake_2d ? 1 : length(rz)
                ncells = nx * ny * nz
                ncells == 0 && return nothing
                sc = _get_mcc_scratch(backend, ncells * opts_npc)
                fill!(sc.d_counts, Int32(0))
                S_arr = AMReX.device_array4(node_source[lev + 1], mfi)
                st_arr = AMReX.device_iarray4(cs, mfi)
                _add_particles_source_kernel!(backend, 128)(
                    S_arr, st_arr, sc.i_buf, sc.d_counts,
                    nx, ny, first(rx), first(ry), first(rz), ncells,
                    plo, dx, inv_dx, vol, dt, m, abs_qom, Int(sp.qom_sign),
                    sp.config.density, init_ppc, ndim, is_fake_2d,
                    opts.ppc, opts_npc, opts.adaptive_ppc, opts.min_weight_ratio, n_ref,
                    use_body, bc, br2, bshape_dev, bblo, bbhi, active_only, lev, step; ndrange = ncells,
                )
                AMReX.sync_julia_stream!()
                copyto!(sc.h_counts, 1, sc.d_counts, 1, 1)
                n_add = Int(sc.h_counts[1])
                total_added += _append_gpu_spawn!(sp, lev, gidx, tidx, sc.i_buf, n_add, my_rank, backend)
            end
        end
    end
    AMReX.redistribute!(sp.pc)
    return total_added
end

@kernel function _emission_shell_weights_kernel!(
        d_W, @Const(d_cs),
        @Const(plo::NTuple{3, Float64}), @Const(dx::NTuple{3, Float64}),
        @Const(vol::Float64), @Const(dmax::Float64), @Const(center::NTuple{3, Float64}),
        @Const(em_dir::NTuple{3, Float64}), @Const(radius::Float64),
        @Const(noon::Float64), @Const(night::Float64), @Const(is_fake_2d::Bool),
        @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    )
    lin = @index(Global, Linear)
    total = mx * my * mz * nf
    @inbounds if lin <= total
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        e_W = d_W[fab_idx]
        vx = Int(e_W.valid_dims[1]); vy = Int(e_W.valid_dims[2]); vz = Int(e_W.valid_dims[3])
        if tx0 < vx && ty0 < vy && tz0 < vz
            i = Int(e_W.valid_lo[1]) + tx0
            j = Int(e_W.valid_lo[2]) + ty0
            k = Int(e_W.valid_lo[3]) + tz0
            st = d_cs[fab_idx].arr[i, j, k, 1]
            fv = 0.0
            if !Bit.is_refined(st)
                x1 = plo[1] + (i + 0.5) * dx[1] - center[1]
                x2 = plo[2] + (j + 0.5) * dx[2] - center[2]
                x3 = is_fake_2d ? 0.0 : (plo[3] + (k + 0.5) * dx[3] - center[3])
                r = sqrt(x1 * x1 + x2 * x2 + x3 * x3)
                if radius <= r < radius + dmax
                    cos_chi = r > 0.0 ? (x1 * em_dir[1] + x2 * em_dir[2] + x3 * em_dir[3]) / r : 1.0
                    f = cos_chi > 0.0 ? noon + (night - noon) * (1.0 - cos_chi) : night
                    fv = f * vol
                end
            end
            e_W.arr[i, j, k, 1] = fv
        end
    end
end

function LP._gpu_emission_shell_weights(
        grid::LP.PICGrid, em::LP.IonosphereEmission, center,
    )::Vector{AMReX.JlMultiFabAllocated}
    nlev = LP.n_levels(grid)
    backend = _grid_backend(grid)
    is_fake_2d = grid.is_fake_2d
    W = [LP.allocate_cell_mf(grid, l, 1) for l in 0:(nlev - 1)]
    ctr = (Float64(center[1]), Float64(center[2]), Float64(center[3]))
    em_dir = (Float64(em.dir[1]), Float64(em.dir[2]), Float64(em.dir[3]))

    total = 0.0
    _with_ext_stream(; sync_on_exit = true) do
        for lev in 0:(nlev - 1)
            plo = LP.prob_lo(grid, lev)
            dx = LP.cell_size(grid, lev)
            vol = LP.cell_volume(grid, lev)
            dmax = is_fake_2d ? max(dx[1], dx[2]) : max(dx[1], dx[2], dx[3])
            desc_W = _get_desc(W[lev + 1])
            desc_cs = _get_desc(grid.cell_status[lev + 1])
            mx = Int(desc_W.max_valid_dims[1]); my = Int(desc_W.max_valid_dims[2]); mz = Int(desc_W.max_valid_dims[3])
            nf_W = Int(desc_W.n_fabs)
            nf_W > 0 && _launch_3d!(
                _emission_shell_weights_kernel!, backend,
                mx, my, mz, nf_W,
                desc_W, desc_cs, plo, dx, vol, dmax, ctr, em_dir,
                em.radius, em.noon, em.night, is_fake_2d,
                mx, my, mz, nf_W,
            )
            total += Float64(AMReX.sum_val(W[lev + 1], Int32(0), false))
        end
        total > 0 || throw(ArgumentError("IonosphereEmission: no grid cell lies in the emission shell"))
        inv_tot = 1.0 / total
        for mf in W
            AMReX.scale!(mf, inv_tot)
        end
    end
    return W
end

@kernel function _emit_ionosphere_cell_kernel!(
        @Const(W_arr), buf::_MccSpawnGpuBuf, d_count,
        @Const(nx::Int), @Const(ny::Int), @Const(xlo::Int), @Const(ylo::Int), @Const(zlo::Int),
        @Const(ncells::Int), @Const(plo::NTuple{3, Float64}), @Const(dx::NTuple{3, Float64}),
        @Const(center::NTuple{3, Float64}), @Const(vth::Float64), @Const(q_coef::Float64),
        @Const(em_ppc::Int), @Const(is_fake_2d::Bool),
        @Const(v_mode::Int), @Const(v_out::Float64),
        @Const(lev::Int), @Const(s::Int), @Const(step::Int),
    )
    cid = @index(Global, Linear)
    @inbounds if cid <= ncells
        c0 = cid - 1
        i = xlo + (c0 % nx)
        rem1 = div(c0, nx)
        j = ylo + (rem1 % ny)
        k = zlo + div(rem1, ny)
        w = W_arr[i, j, k, 1]
        if w > 0.0
            rng_s = _sm64_seed(UInt64(271 + s + step * 1000003), lev, i, j, k)
            q = q_coef * w
            for _ in 1:em_ppc
                rx1, rng_s = _sm64_rand(rng_s); ry1, rng_s = _sm64_rand(rng_s)
                xp = plo[1] + (i + rx1) * dx[1]
                yp = plo[2] + (j + ry1) * dx[2]
                zp = 0.0
                if !is_fake_2d
                    rz1, rng_s = _sm64_rand(rng_s)
                    zp = plo[3] + (k + rz1) * dx[3]
                end
                rx_c = xp - center[1]; ry_c = yp - center[2]
                rz_c = is_fake_2d ? 0.0 : (zp - center[3])
                rmag = sqrt(rx_c * rx_c + ry_c * ry_c + rz_c * rz_c)
                inv_rm = rmag > 1.0e-30 ? (1.0 / rmag) : 0.0
                g1, g2, rng_s = _sm64_randn2(rng_s)
                g3, _, rng_s = _sm64_randn2(rng_s)
                vx = vth * g1; vy = vth * g2; vz = vth * g3
                if v_mode == 0 && (vx * rx_c + vy * ry_c + vz * rz_c < 0.0)
                    vx = -vx; vy = -vy; vz = -vz
                end
                vx += v_out * rx_c * inv_rm
                vy += v_out * ry_c * inv_rm
                vz += v_out * rz_c * inv_rm
                slot = Int(Atomix.@atomic d_count[1] += Int32(1))
                buf.px[slot] = xp; buf.py[slot] = yp; buf.pz[slot] = zp
                buf.qp[slot] = q
                buf.up[slot] = vx; buf.vp[slot] = vy; buf.wp[slot] = vz
            end
        end
    end
end

@kernel function _emit_ionosphere_electron_kernel!(
        @Const(i_buf::_MccSpawnGpuBuf), @Const(n_ions::Int),
        e_buf::_MccSpawnGpuBuf, @Const(center::NTuple{3, Float64}),
        @Const(vte::Float64), @Const(neg_efrac::Float64), @Const(is_fake_2d::Bool),
        @Const(v_mode::Int), @Const(v_out::Float64),
        @Const(seed_tag::UInt64),
    )
    idx = @index(Global, Linear)
    @inbounds if idx <= n_ions
        xp = i_buf.px[idx]; yp = i_buf.py[idx]; zp = i_buf.pz[idx]
        rx_c = xp - center[1]; ry_c = yp - center[2]
        rz_c = is_fake_2d ? 0.0 : (zp - center[3])
        rmag = sqrt(rx_c * rx_c + ry_c * ry_c + rz_c * rz_c)
        inv_rm = rmag > 1.0e-30 ? (1.0 / rmag) : 0.0
        rng_s = _sm64_seed(seed_tag, idx, 17, 0, 0)
        g1, g2, rng_s = _sm64_randn2(rng_s)
        g3, _, rng_s = _sm64_randn2(rng_s)
        vex = vte * g1; vey = vte * g2; vez = vte * g3
        if v_mode == 0 && (vex * rx_c + vey * ry_c + vez * rz_c < 0.0)
            vex = -vex; vey = -vey; vez = -vez
        end
        vex += v_out * rx_c * inv_rm
        vey += v_out * ry_c * inv_rm
        vez += v_out * rz_c * inv_rm
        e_buf.px[idx] = xp; e_buf.py[idx] = yp; e_buf.pz[idx] = zp
        e_buf.qp[idx] = neg_efrac * i_buf.qp[idx]
        e_buf.up[idx] = vex; e_buf.vp[idx] = vey; e_buf.wp[idx] = vez
    end
end

function LP._gpu_emit_ionosphere_particles!(
        species, grid::LP.PICGrid, em::LP.IonosphereEmission,
        dt::Float64, center, step::Int, weights, rng::LP.AbstractRNG,
    )::Vector{Int}
    nS = length(species)
    backend = _grid_backend(grid)
    is_fake_2d = grid.is_fake_2d
    my_rank = Int(AMReX.mpi_rank())
    ctr = (Float64(center[1]), Float64(center[2]), Float64(center[3]))

    ions = [s for s in 1:nS if species[s].charge > 0 && em.rates[s] > 0]
    eles = [s for s in 1:nS if species[s].charge < 0]
    erate = sum((em.rates[e] * abs(species[e].charge) for e in eles if em.rates[e] > 0); init = 0.0)
    efrac = Float64[erate > 0 ? em.rates[e] * abs(species[e].charge) / erate : 1 / max(length(eles), 1) for e in eles]
    vte_vec = Float64[sqrt(em.temperatures[e] / species[e].mass) for e in eles]
    v_mode = em.velocity_mode == :half_maxwellian ? 0 : (em.velocity_mode == :isotropic ? 1 : 2)
    v_out = if v_mode == 2
        if em.u_out > 0.0
            em.u_out
        elseif !isempty(ions)
            i0 = ions[1]
            Te_0 = isempty(eles) ? 0.0 : em.temperatures[eles[1]]
            Ti_0 = em.temperatures[i0]
            sqrt(max(0.0, Te_0 + Ti_0) / species[i0].mass)
        else
            0.0
        end
    else
        em.u_out
    end
    counts = zeros(Int, nS)

    _with_ext_stream(; sync_on_exit = true) do
        for s in ions
            sp = species[s]
            vth = sqrt(em.temperatures[s] / sp.mass)
            q_coef = sp.qom_sign * abs(sp.charge) * em.rates[s] * dt / em.ppc
            for lev in 0:(LP.n_levels(grid) - 1)
                plo = LP.prob_lo(grid, lev)
                dx = LP.cell_size(grid, lev)
                AMReX.each_fab(weights[lev + 1]) do mfi, vbx, _
                    gidx = Int(AMReX.grid_index(mfi))
                    tidx = Int(AMReX.local_tile_index(mfi))
                    rx, ry, rz = AMReX.bounds(vbx)
                    nx = length(rx); ny = length(ry); nz = is_fake_2d ? 1 : length(rz)
                    ncells = nx * ny * nz
                    ncells == 0 && return nothing
                    sc = _get_mcc_scratch(backend, ncells * em.ppc)
                    fill!(sc.d_counts, Int32(0))
                    W_arr = AMReX.device_array4(weights[lev + 1], mfi)
                    _emit_ionosphere_cell_kernel!(backend, 128)(
                        W_arr, sc.i_buf, sc.d_counts,
                        nx, ny, first(rx), first(ry), first(rz), ncells,
                        plo, dx, ctr, vth, q_coef, em.ppc, is_fake_2d, v_mode, v_out, lev, s, step;
                        ndrange = ncells,
                    )
                    AMReX.sync_julia_stream!()
                    copyto!(sc.h_counts, 1, sc.d_counts, 1, 1)
                    n_add = Int(sc.h_counts[1])
                    if n_add > 0
                        counts[s] += _append_gpu_spawn!(sp, lev, gidx, tidx, sc.i_buf, n_add, my_rank, backend)
                        for ie in eachindex(eles)
                            e_idx = eles[ie]
                            seed_tag = UInt64(997 * s + 131 * ie + step * 1000003)
                            _emit_ionosphere_electron_kernel!(backend, 256)(
                                sc.i_buf, n_add, sc.e_buf, ctr, vte_vec[ie], -efrac[ie], is_fake_2d, v_mode, v_out, seed_tag;
                                ndrange = n_add,
                            )
                            counts[e_idx] += _append_gpu_spawn!(species[e_idx], lev, gidx, tidx, sc.e_buf, n_add, my_rank, backend)
                        end
                    end
                end
            end
        end
    end

    for sp in species
        AMReX.redistribute!(sp.pc)
    end
    return counts
end

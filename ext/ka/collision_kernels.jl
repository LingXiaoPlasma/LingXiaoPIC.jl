# GPU KernelAbstractions ports for collisions.jl:
# 1. Binary Coulomb Collisions (Takizuka-Abe 1977 / Nanbu 1997 / Nanbu-Yonemura 1998)
#    via AMReX DenseBins + deterministic SplitMix64 counter PRNG
# 2. Monte Carlo Collisions (MCC) with device-native isbits path + host-staged fallback

const _COULOMB_BINS_CACHE = Dict{Any, Any}()
const _MCC_GPU_CACHE = Dict{Any, Any}()

# ---------------------------------------------------------------------------
# Deterministic Device SplitMix64 PRNG
# ---------------------------------------------------------------------------

@inline function _sm64_next(x::UInt64)::Tuple{UInt64, UInt64}
    s = x + 0x9e3779b97f4a7c15
    z = s
    z = (z ⊻ (z >> 30)) * 0xbf58476d1ce4e5b9
    z = (z ⊻ (z >> 27)) * 0x94d049bb133111eb
    z = z ⊻ (z >> 31)
    return (z, s)
end

@inline function _sm64_rand(state::UInt64)::Tuple{Float64, UInt64}
    z, s = _sm64_next(state)
    return (Float64(z >> 11) * 0x1.0p-53, s)
end

@inline function _sm64_randn2(state::UInt64)::Tuple{Float64, Float64, UInt64}
    u1, s1 = _sm64_rand(state)
    u2, s2 = _sm64_rand(s1)
    r = sqrt(-2.0 * log(max(u1, 1.0e-300)))
    s_p, c_p = sincos(2π * u2)
    return (r * c_p, r * s_p, s2)
end

@inline function _sm64_seed(base::UInt64, a::Int, b::Int, c::Int, d::Int)::UInt64
    s = base ⊻ reinterpret(UInt64, Int64(a))
    _, s = _sm64_next(s)
    s ⊻= reinterpret(UInt64, Int64(b))
    _, s = _sm64_next(s)
    s ⊻= reinterpret(UInt64, Int64(c))
    _, s = _sm64_next(s)
    s ⊻= reinterpret(UInt64, Int64(d))
    z, s2 = _sm64_next(s)
    return z ⊻ s2
end

# ---------------------------------------------------------------------------
# 1. Binary Coulomb Collisions (GPU DenseBins)
# ---------------------------------------------------------------------------

mutable struct _CoulombGpuScratch{V64 <: AbstractVector{Int64}}
    bins_a::AMReX.JlDenseBinsAllocated
    bins_b::AMReX.JlDenseBinsAllocated
    d_pairs::V64
    h_pairs::Vector{Int64}
end

function _get_coulomb_scratch(backend)
    sc = get(_COULOMB_BINS_CACHE, backend, nothing)
    if sc !== nothing
        return sc::_CoulombGpuScratch
    end
    d_pairs = KA.zeros(backend, Int64, 1)
    sc = _CoulombGpuScratch(AMReX.DenseBins(), AMReX.DenseBins(), d_pairs, Vector{Int64}(undef, 1))
    _COULOMB_BINS_CACHE[backend] = sc
    return sc
end

@inline function _rotate_rel_vel_dev(
        ux::Float64, uy::Float64, uz::Float64,
        s2::Float64, nanbu_cutoff::Float64, rng_state::UInt64,
    )::Tuple{Float64, Float64, Float64, UInt64}
    u = sqrt(ux * ux + uy * uy + uz * uz)
    u <= 1.0e-30 && return (0.0, 0.0, 0.0, rng_state)

    if s2 < nanbu_cutoff
        z_norm, _, s1 = _sm64_randn2(rng_state)
        delta = sqrt(max(0.0, s2)) * z_norm
        d2 = delta * delta
        inv_1pd2 = 1.0 / (1.0 + d2)
        sin_th = 2.0 * delta * inv_1pd2
        one_m_cos = 2.0 * d2 * inv_1pd2
    else
        u_cos, s1 = _sm64_rand(rng_state)
        cos_th = LP._nanbu_cos_theta(s2, u_cos)
        one_m_cos = 1.0 - cos_th
        sin_th = sqrt(max(0.0, 1.0 - cos_th * cos_th))
    end

    u_phi, s2_out = _sm64_rand(s1)
    phi = 2π * u_phi
    sin_phi, cos_phi = sincos(phi)
    u_perp = sqrt(ux * ux + uy * uy)
    if u_perp > 1.0e-12 * u
        inv_up = 1.0 / u_perp
        s_cp = sin_th * cos_phi
        s_sp = sin_th * sin_phi
        dux = (ux * inv_up) * uz * s_cp - (uy * inv_up) * u * s_sp - ux * one_m_cos
        duy = (uy * inv_up) * uz * s_cp + (ux * inv_up) * u * s_sp - uy * one_m_cos
        duz = -u_perp * s_cp - uz * one_m_cos
        return (dux, duy, duz, s2_out)
    else
        dux = u * sin_th * cos_phi
        duy = u * sin_th * sin_phi
        duz = -uz * one_m_cos
        return (dux, duy, duz, s2_out)
    end
end

@inline function _scatter_coulomb_pair_dev!(
        soa_a, p::Int, w_p::Float64, fac_a::Float64,
        soa_b, q::Int, w_q::Float64, fac_b::Float64,
        c_pref::Float64, n_eff::Float64, dt_eff::Float64,
        v_min::Float64, nanbu_cutoff::Float64, rng_state::UInt64,
    )::Tuple{Int, UInt64}
    @inbounds begin
        ux_a = Float64(soa_a.real[2][p]); uy_a = Float64(soa_a.real[3][p]); uz_a = Float64(soa_a.real[4][p])
        ux_b = Float64(soa_b.real[2][q]); uy_b = Float64(soa_b.real[3][q]); uz_b = Float64(soa_b.real[4][q])
    end
    dux_r = ux_a - ux_b; duy_r = uy_a - uy_b; duz_r = uz_a - uz_b
    u2 = dux_r * dux_r + duy_r * duy_r + duz_r * duz_r
    u_eff = max(sqrt(u2), v_min)
    s2 = c_pref * n_eff * dt_eff / (u_eff * u_eff * u_eff)
    s2 <= 0.0 && return (0, rng_state)

    dux, duy, duz, s1 = _rotate_rel_vel_dev(dux_r, duy_r, duz_r, s2, nanbu_cutoff, rng_state)
    w_max = max(w_p, w_q)
    w_max <= 0.0 && return (0, s1)

    if abs(w_p - w_q) <= 1.0e-12 * w_max
        @inbounds begin
            soa_a.real[2][p] = ux_a + fac_a * dux
            soa_a.real[3][p] = uy_a + fac_a * duy
            soa_a.real[4][p] = uz_a + fac_a * duz
            soa_b.real[2][q] = ux_b - fac_b * dux
            soa_b.real[3][q] = uy_b - fac_b * duy
            soa_b.real[4][q] = uz_b - fac_b * duz
        end
    else
        r1, s2_r = _sm64_rand(s1)
        if r1 * w_max < w_q
            @inbounds begin
                soa_a.real[2][p] = ux_a + fac_a * dux
                soa_a.real[3][p] = uy_a + fac_a * duy
                soa_a.real[4][p] = uz_a + fac_a * duz
            end
        end
        r2, s3_r = _sm64_rand(s2_r)
        if r2 * w_max < w_p
            @inbounds begin
                soa_b.real[2][q] = ux_b - fac_b * dux
                soa_b.real[3][q] = uy_b - fac_b * duy
                soa_b.real[4][q] = uz_b - fac_b * duz
            end
        end
        s1 = s3_r
    end
    return (1, s1)
end

@inline function _compact_and_shuffle_cell!(
        perm, idcpu, off0::Int, off1::Int, rng_state::UInt64,
    )::Tuple{Int, UInt64}
    write = off0
    @inbounds for idx in (off0 + 1):off1
        p0 = perm[idx]
        if AMReX.is_valid_idcpu(idcpu[Int(p0) + 1])
            write += 1
            perm[write] = p0
        end
    end
    n_val = write - off0
    s = rng_state
    @inbounds for k in n_val:-1:2
        u, s = _sm64_rand(s)
        j = 1 + min(k - 1, unsafe_trunc(Int, floor(u * k)))
        a = perm[off0 + k]
        perm[off0 + k] = perm[off0 + j]
        perm[off0 + j] = a
    end
    return (n_val, s)
end

@kernel function _coulomb_intra_cells_kernel!(
        soa, st_arr::AMReX.OffsetDeviceArray4{Int32},
        @Const(offsets), perm, d_pairs,
        @Const(nx::Int), @Const(ny::Int), @Const(xlo::Int), @Const(ylo::Int), @Const(zlo::Int),
        @Const(ncells::Int), @Const(inv_vol::Float64), @Const(inv_qa::Float64),
        @Const(fac_a::Float64), @Const(c_pref::Float64), @Const(dt::Float64),
        @Const(v_min::Float64), @Const(nanbu_cutoff::Float64),
        @Const(base_seed::UInt64), @Const(lev::Int), @Const(gidx::Int),
    )
    cid = @index(Global, Linear)
    @inbounds if cid <= ncells
        off0 = Int(offsets[cid])
        off1 = Int(offsets[cid + 1])
        if off1 - off0 >= 2
            c0 = cid - 1
            ix = xlo + (c0 % nx)
            rem1 = div(c0, nx)
            iy = ylo + (rem1 % ny)
            iz = zlo + div(rem1, ny)
            if !Bit.is_refined(st_arr[ix, iy, iz, 1])
                s = _sm64_seed(base_seed, lev, gidx, cid, 0)
                na, s = _compact_and_shuffle_cell!(perm, soa.idcpu, off0, off1, s)
                if na >= 2
                    w_tot = 0.0
                    for m in 1:na
                        p = Int(perm[off0 + m]) + 1
                        w_tot += abs(soa.real[1][p]) * inv_qa
                    end
                    n_cell = w_tot * inv_vol
                    is_odd = isodd(na)
                    n_even_end = is_odd ? (na - 3) : na
                    cell_pairs = 0
                    idx = 1
                    while idx <= n_even_end
                        p = Int(perm[off0 + idx]) + 1
                        q = Int(perm[off0 + idx + 1]) + 1
                        wp_val = Float64(abs(soa.real[1][p])) * inv_qa
                        wq_val = Float64(abs(soa.real[1][q])) * inv_qa
                        dp, s = _scatter_coulomb_pair_dev!(
                            soa, p, wp_val, fac_a, soa, q, wq_val, fac_a,
                            c_pref, n_cell, dt, v_min, nanbu_cutoff, s,
                        )
                        cell_pairs += dp
                        idx += 2
                    end
                    if is_odd
                        i1 = Int(perm[off0 + na - 2]) + 1
                        i2 = Int(perm[off0 + na - 1]) + 1
                        i3 = Int(perm[off0 + na]) + 1
                        for (p, q) in ((i1, i2), (i2, i3), (i3, i1))
                            wp_val = Float64(abs(soa.real[1][p])) * inv_qa
                            wq_val = Float64(abs(soa.real[1][q])) * inv_qa
                            dp, s = _scatter_coulomb_pair_dev!(
                                soa, p, wp_val, fac_a, soa, q, wq_val, fac_a,
                                c_pref, n_cell, 0.5 * dt, v_min, nanbu_cutoff, s,
                            )
                            cell_pairs += dp
                        end
                    end
                    cell_pairs > 0 && Atomix.@atomic d_pairs[1] += Int64(cell_pairs)
                end
            end
        end
    end
end

@kernel function _coulomb_inter_cells_kernel!(
        soa_a, soa_b, st_arr::AMReX.OffsetDeviceArray4{Int32},
        @Const(offsets_a), perm_a, @Const(offsets_b), perm_b, d_pairs,
        @Const(nx::Int), @Const(ny::Int), @Const(xlo::Int), @Const(ylo::Int), @Const(zlo::Int),
        @Const(ncells::Int), @Const(inv_vol::Float64), @Const(inv_qa::Float64), @Const(inv_qb::Float64),
        @Const(fac_a::Float64), @Const(fac_b::Float64),
        @Const(c_pref::Float64), @Const(dt::Float64),
        @Const(v_min::Float64), @Const(nanbu_cutoff::Float64),
        @Const(base_seed::UInt64), @Const(lev::Int), @Const(gidx::Int),
    )
    cid = @index(Global, Linear)
    @inbounds if cid <= ncells
        off0_a = Int(offsets_a[cid]); off1_a = Int(offsets_a[cid + 1])
        off0_b = Int(offsets_b[cid]); off1_b = Int(offsets_b[cid + 1])
        if off1_a > off0_a && off1_b > off0_b
            c0 = cid - 1
            ix = xlo + (c0 % nx)
            rem1 = div(c0, nx)
            iy = ylo + (rem1 % ny)
            iz = zlo + div(rem1, ny)
            if !Bit.is_refined(st_arr[ix, iy, iz, 1])
                s = _sm64_seed(base_seed, lev, gidx, cid, 1)
                na, s = _compact_and_shuffle_cell!(perm_a, soa_a.idcpu, off0_a, off1_a, s)
                nb, s = _compact_and_shuffle_cell!(perm_b, soa_b.idcpu, off0_b, off1_b, s)
                if na > 0 && nb > 0
                    npairs = max(na, nb)
                    nmin = min(na, nb)
                    cell_pairs = 0
                    for m in 1:npairs
                        p = Int(perm_a[off0_a + mod1(m, na)]) + 1
                        q = Int(perm_b[off0_b + mod1(m, nb)]) + 1
                        wp_val = Float64(abs(soa_a.real[1][p])) * inv_qa
                        wq_val = Float64(abs(soa_b.real[1][q])) * inv_qb
                        n_pair = max(wp_val, wq_val) * nmin * inv_vol
                        dp, s = _scatter_coulomb_pair_dev!(
                            soa_a, p, wp_val, fac_a, soa_b, q, wq_val, fac_b,
                            c_pref, n_pair, dt, v_min, nanbu_cutoff, s,
                        )
                        cell_pairs += dp
                    end
                    cell_pairs > 0 && Atomix.@atomic d_pairs[1] += Int64(cell_pairs)
                end
            end
        end
    end
end

function LP._gpu_apply_coulomb_collisions!(
        sp_a::LP.PicParticles,
        sp_b::LP.PicParticles,
        grid::LP.PICGrid,
        dt::Float64,
        cfg::LP.CoulombCollisionConfig,
        rng::AbstractRNG,
    )::Int
    intra = (sp_a === sp_b)
    m_ab = (sp_a.mass * sp_b.mass) / (sp_a.mass + sp_b.mass)
    fac_a = m_ab / sp_a.mass
    fac_b = m_ab / sp_b.mass
    inv_qa = 1.0 / abs(sp_a.charge)
    inv_qb = 1.0 / abs(sp_b.charge)
    c_pref = cfg.nu0 * (sp_a.charge * sp_b.charge)^2 * cfg.coulomb_log / (2.0 * π * m_ab * m_ab)
    base_seed = rand(rng, UInt64)
    nlev = LP.n_levels(grid)
    is_fake_2d = grid.is_fake_2d

    local_pairs = 0
    _with_ext_stream(; sync_on_exit = true) do
        backend = _grid_backend(grid)
        sc = _get_coulomb_scratch(backend)
        fill!(sc.d_pairs, Int64(0))

        for lev in 0:(nlev - 1)
            plo = LP.prob_lo(grid, lev)
            inv_dx = LP.inv_cell_size(grid, lev)
            inv_dx_bin = is_fake_2d ? (inv_dx[1], inv_dx[2], 0.0) : inv_dx
            inv_vol = LP.inv_cell_volume(grid, lev)
            cs = grid.cell_status[lev + 1]

            AMReX.each_fab(cs; tiling = false) do mfi, vbx, _
                gidx = Int(AMReX.grid_index(mfi))
                tidx = Int(AMReX.local_tile_index(mfi))
                np_a = Int(AMReX.tile_num_particles(sp_a.pc, Int32(lev), Int32(gidx), Int32(tidx)))
                np_a == 0 && return nothing
                np_b = intra ? np_a : Int(AMReX.tile_num_particles(sp_b.pc, Int32(lev), Int32(gidx), Int32(tidx)))
                (intra ? np_a < 2 : np_b == 0) && return nothing

                rx, ry, rz = AMReX.bounds(vbx)
                nx = length(rx); ny = length(ry)
                ncells = nx * ny * (is_fake_2d ? 1 : length(rz))
                xlo, ylo, zlo = first(rx), first(ry), first(rz)
                st_arr = AMReX.device_iarray4(cs, mfi)

                AMReX.build_particle_bins!(sc.bins_a, sp_a.pc, lev, gidx, tidx, vbx, plo, inv_dx_bin)
                offsets_a, perm_a = AMReX.device_bin_views(sc.bins_a)
                soa_a = AMReX.device_soa_views(sp_a.pc, lev, gidx, tidx, Val(4), Val(0))

                if intra
                    _coulomb_intra_cells_kernel!(backend, 128)(
                        soa_a, st_arr, offsets_a, perm_a, sc.d_pairs,
                        nx, ny, xlo, ylo, zlo, ncells, inv_vol, inv_qa,
                        fac_a, c_pref, dt, cfg.v_min, cfg.nanbu_cutoff,
                        base_seed, lev, gidx; ndrange = ncells,
                    )
                else
                    AMReX.build_particle_bins!(sc.bins_b, sp_b.pc, lev, gidx, tidx, vbx, plo, inv_dx_bin)
                    offsets_b, perm_b = AMReX.device_bin_views(sc.bins_b)
                    soa_b = AMReX.device_soa_views(sp_b.pc, lev, gidx, tidx, Val(4), Val(0))
                    _coulomb_inter_cells_kernel!(backend, 128)(
                        soa_a, soa_b, st_arr,
                        offsets_a, perm_a, offsets_b, perm_b, sc.d_pairs,
                        nx, ny, xlo, ylo, zlo, ncells, inv_vol, inv_qa, inv_qb,
                        fac_a, fac_b, c_pref, dt, cfg.v_min, cfg.nanbu_cutoff,
                        base_seed, lev, gidx; ndrange = ncells,
                    )
                end
            end
        end

        AMReX.sync_julia_stream!()
        copyto!(sc.h_pairs, 1, sc.d_pairs, 1, 1)
        local_pairs = Int(sc.h_pairs[1])
    end

    return AMReX.parallel_nprocs() > 1 ? Int(AMReX.parallel_reduce_sum_long(Int64(local_pairs))) : local_pairs
end

# ---------------------------------------------------------------------------
# 2. Null-Collision / Exact-Rate Monte Carlo Collisions (MCC)
# ---------------------------------------------------------------------------

struct _MccSpawnGpuBuf{VF <: AbstractVector{Float64}}
    px::VF
    py::VF
    pz::VF
    qp::VF
    up::VF
    vp::VF
    wp::VF
end
Adapt.@adapt_structure _MccSpawnGpuBuf

function _alloc_mcc_spawn_buf(backend, cap::Int)
    return _MccSpawnGpuBuf(
        KA.allocate(backend, Float64, cap),
        KA.allocate(backend, Float64, cap),
        KA.allocate(backend, Float64, cap),
        KA.allocate(backend, Float64, cap),
        KA.allocate(backend, Float64, cap),
        KA.allocate(backend, Float64, cap),
        KA.allocate(backend, Float64, cap),
    )
end

mutable struct _MccGpuScratch{VI32 <: AbstractVector{Int32}, VF <: AbstractVector{Float64}}
    d_counts::VI32
    h_counts::Vector{Int32}
    e_buf::_MccSpawnGpuBuf{VF}
    i_buf::_MccSpawnGpuBuf{VF}
    cap::Int
end

function _get_mcc_scratch(backend, n_needed::Int)
    sc = get(_MCC_GPU_CACHE, backend, nothing)
    if sc === nothing
        cap = max(n_needed, 128)
        d_counts = KA.zeros(backend, Int32, 4)
        sc = _MccGpuScratch(
            d_counts, Vector{Int32}(undef, 4),
            _alloc_mcc_spawn_buf(backend, cap),
            _alloc_mcc_spawn_buf(backend, cap),
            cap,
        )
        _MCC_GPU_CACHE[backend] = sc
        return sc
    end
    sc = sc::_MccGpuScratch
    if sc.cap < n_needed
        sc.e_buf = _alloc_mcc_spawn_buf(backend, n_needed)
        sc.i_buf = _alloc_mcc_spawn_buf(backend, n_needed)
        sc.cap = n_needed
    end
    return sc
end

@inline function _random_unit_vector_dev(rng_state::UInt64)::Tuple{Float64, Float64, Float64, UInt64}
    u1, s1 = _sm64_rand(rng_state)
    u2, s2 = _sm64_rand(s1)
    cos_th = 2.0 * u1 - 1.0
    sin_th = sqrt(max(0.0, 1.0 - cos_th * cos_th))
    s_p, c_p = sincos(2π * u2)
    return (sin_th * c_p, sin_th * s_p, cos_th, s2)
end

@inline _mcc_total_rate(::Tuple{}, ::Float64, ::Float64, ::Float64)::Float64 = 0.0
@inline function _mcc_total_rate(procs::Tuple, nn::Float64, u_rel::Float64, e_rel::Float64)::Float64
    proc = procs[1]
    r = if (proc.kind === LP.MCC_EXCITATION || proc.kind === LP.MCC_IONIZATION) && e_rel < proc.threshold_energy
        0.0
    else
        nn * max(0.0, Float64(proc.cross_section(e_rel))) * u_rel
    end
    return r + _mcc_total_rate(Base.tail(procs), nn, u_rel, e_rel)
end

@inline function _apply_mcc_proc_dev!(
        proc::LP.MCCProcess,
        soa, p::Int, sp_idx::Int, m_p::Float64, q_scale_p::Float64,
        xp::Float64, yp::Float64, zp::Float64,
        vx::Float64, vy::Float64, vz::Float64,
        vnx::Float64, vny::Float64, vnz::Float64,
        u2::Float64, u_rel::Float64, e_rel::Float64,
        has_e_spawn::Bool, m_e::Float64, q_e_signed::Float64, e_buf,
        has_i_spawn::Bool, q_i_signed::Float64, i_buf,
        d_counts, rng_state::UInt64,
    )::UInt64
    s = rng_state
    @inbounds if proc.kind === LP.MCC_ELASTIC
        mn = proc.target_mass
        inv_mtot = 1.0 / (m_p + mn)
        vcx = (m_p * vx + mn * vnx) * inv_mtot
        vcy = (m_p * vy + mn * vny) * inv_mtot
        vcz = (m_p * vz + mn * vnz) * inv_mtot
        u_cm = (mn * inv_mtot) * u_rel
        nx_u, ny_u, nz_u, s = _random_unit_vector_dev(s)
        soa.real[2][p] = vcx + u_cm * nx_u
        soa.real[3][p] = vcy + u_cm * ny_u
        soa.real[4][p] = vcz + u_cm * nz_u
    elseif proc.kind === LP.MCC_EXCITATION
        mn = proc.target_mass
        inv_mtot = 1.0 / (m_p + mn)
        vcx = (m_p * vx + mn * vnx) * inv_mtot
        vcy = (m_p * vy + mn * vny) * inv_mtot
        vcz = (m_p * vz + mn * vnz) * inv_mtot
        m_red = m_p * mn * inv_mtot
        e_cm_rem = max(0.0, 0.5 * m_red * u2 - proc.threshold_energy)
        u_cm_new = (mn * inv_mtot) * sqrt(2.0 * e_cm_rem / m_red)
        nx_u, ny_u, nz_u, s = _random_unit_vector_dev(s)
        soa.real[2][p] = vcx + u_cm_new * nx_u
        soa.real[3][p] = vcy + u_cm_new * ny_u
        soa.real[4][p] = vcz + u_cm_new * nz_u
    elseif proc.kind === LP.MCC_IONIZATION
        e_rem = max(0.0, e_rel - proc.threshold_energy)
        u_split, s = _sm64_rand(s)
        e1 = u_split * e_rem
        e2 = e_rem - e1
        u1 = sqrt(2.0 * e1 / m_p)
        nx_u, ny_u, nz_u, s = _random_unit_vector_dev(s)
        soa.real[2][p] = vnx + u1 * nx_u
        soa.real[3][p] = vny + u1 * ny_u
        soa.real[4][p] = vnz + u1 * nz_u

        n_real = abs(soa.real[1][p]) / q_scale_p
        if has_e_spawn && proc.electron_species_idx > 0
            ue = sqrt(2.0 * e2 / m_e)
            nxe, nye, nze, s = _random_unit_vector_dev(s)
            slot = Int(Atomix.@atomic d_counts[2] += Int32(1))
            e_buf.px[slot] = xp; e_buf.py[slot] = yp; e_buf.pz[slot] = zp
            e_buf.qp[slot] = q_e_signed * n_real
            e_buf.up[slot] = vnx + ue * nxe
            e_buf.vp[slot] = vny + ue * nye
            e_buf.wp[slot] = vnz + ue * nze
        end
        if has_i_spawn && proc.ion_species_idx > 0
            slot = Int(Atomix.@atomic d_counts[3] += Int32(1))
            i_buf.px[slot] = xp; i_buf.py[slot] = yp; i_buf.pz[slot] = zp
            i_buf.qp[slot] = q_i_signed * n_real
            i_buf.up[slot] = vnx
            i_buf.vp[slot] = vny
            i_buf.wp[slot] = vnz
        end
    else # MCC_CHARGE_EXCHANGE
        if proc.ion_species_idx == 0 || proc.ion_species_idx == sp_idx
            soa.real[2][p] = vnx
            soa.real[3][p] = vny
            soa.real[4][p] = vnz
        elseif has_i_spawn
            n_real = abs(soa.real[1][p]) / q_scale_p
            soa.idcpu[p] = AMReX.make_invalid_idcpu(soa.idcpu[p])
            d_counts[4] = Int32(1)
            slot = Int(Atomix.@atomic d_counts[3] += Int32(1))
            i_buf.px[slot] = xp; i_buf.py[slot] = yp; i_buf.pz[slot] = zp
            i_buf.qp[slot] = q_i_signed * n_real
            i_buf.up[slot] = vnx
            i_buf.vp[slot] = vny
            i_buf.wp[slot] = vnz
        end
    end
    return s
end

@inline function _mcc_dispatch!(
        ::Tuple{}, ::Float64, ::Float64, ::Float64, ::Float64,
        soa, p::Int, sp_idx::Int, m_p::Float64, q_scale_p::Float64,
        xp::Float64, yp::Float64, zp::Float64,
        vx::Float64, vy::Float64, vz::Float64,
        vnx::Float64, vny::Float64, vnz::Float64,
        u2::Float64, u_rel::Float64, e_rel::Float64,
        has_e_spawn::Bool, m_e::Float64, q_e_signed::Float64, e_buf,
        has_i_spawn::Bool, q_i_signed::Float64, i_buf,
        d_counts, rng_state::UInt64,
    )::UInt64
    return rng_state
end

@inline function _mcc_dispatch!(
        procs::Tuple, r_draw::Float64, nn::Float64, u_rel::Float64, e_rel::Float64,
        soa, p::Int, sp_idx::Int, m_p::Float64, q_scale_p::Float64,
        xp::Float64, yp::Float64, zp::Float64,
        vx::Float64, vy::Float64, vz::Float64,
        vnx::Float64, vny::Float64, vnz::Float64,
        u2::Float64, u_rel_arg::Float64, e_rel_arg::Float64,
        has_e_spawn::Bool, m_e::Float64, q_e_signed::Float64, e_buf,
        has_i_spawn::Bool, q_i_signed::Float64, i_buf,
        d_counts, rng_state::UInt64,
    )::UInt64
    proc = procs[1]
    rate = if (proc.kind === LP.MCC_EXCITATION || proc.kind === LP.MCC_IONIZATION) && e_rel < proc.threshold_energy
        0.0
    else
        nn * max(0.0, Float64(proc.cross_section(e_rel))) * u_rel
    end
    if r_draw < rate
        return _apply_mcc_proc_dev!(
            proc, soa, p, sp_idx, m_p, q_scale_p, xp, yp, zp, vx, vy, vz,
            vnx, vny, vnz, u2, u_rel_arg, e_rel_arg,
            has_e_spawn, m_e, q_e_signed, e_buf, has_i_spawn, q_i_signed, i_buf,
            d_counts, rng_state,
        )
    else
        return _mcc_dispatch!(
            Base.tail(procs), r_draw - rate, nn, u_rel, e_rel,
            soa, p, sp_idx, m_p, q_scale_p, xp, yp, zp, vx, vy, vz,
            vnx, vny, vnz, u2, u_rel_arg, e_rel_arg,
            has_e_spawn, m_e, q_e_signed, e_buf, has_i_spawn, q_i_signed, i_buf,
            d_counts, rng_state,
        )
    end
end

@kernel function _mcc_tile_kernel!(
        soa, @Const(np::Int), @Const(sp_idx::Int), @Const(m_p::Float64), @Const(q_scale_p::Float64),
        @Const(bg), @Const(procs), @Const(dt::Float64), @Const(is_fake_2d::Bool),
        @Const(has_e_spawn::Bool), @Const(m_e::Float64), @Const(q_e_signed::Float64), e_buf,
        @Const(has_i_spawn::Bool), @Const(q_i_signed::Float64), i_buf,
        d_counts, @Const(base_seed::UInt64), @Const(lev::Int), @Const(gidx::Int),
    )
    p = @index(Global, Linear)
    @inbounds if p <= np
        if AMReX.is_valid_idcpu(soa.idcpu[p])
            xp = Float64(soa.px[p]); yp = Float64(soa.py[p]); zp = is_fake_2d ? 0.0 : Float64(soa.pz[p])
            nn = max(0.0, Float64(bg.density_fn(xp, yp, zp)))
            if nn > 0.0
                s = _sm64_seed(base_seed, lev, gidx, p, 2)
                g1, g2, s = _sm64_randn2(s)
                g3, _, s = _sm64_randn2(s)
                vth = bg.v_th
                vnx = bg.u_bulk[1] + vth * g1
                vny = bg.u_bulk[2] + vth * g2
                vnz = bg.u_bulk[3] + vth * g3

                vx = Float64(soa.real[2][p]); vy = Float64(soa.real[3][p]); vz = Float64(soa.real[4][p])
                rx_v = vx - vnx; ry_v = vy - vny; rz_v = vz - vnz
                u2 = rx_v * rx_v + ry_v * ry_v + rz_v * rz_v
                u_rel = sqrt(u2)
                e_rel = 0.5 * m_p * u2

                nu_tot = _mcc_total_rate(procs, nn, u_rel, e_rel)
                if nu_tot > 0.0
                    p_coll = 1.0 - exp(-nu_tot * dt)
                    u_acc, s = _sm64_rand(s)
                    if u_acc < p_coll
                        Atomix.@atomic d_counts[1] += Int32(1)
                        u_chan, s = _sm64_rand(s)
                        r_draw = u_chan * nu_tot
                        _mcc_dispatch!(
                            procs, r_draw, nn, u_rel, e_rel,
                            soa, p, sp_idx, m_p, q_scale_p, xp, yp, zp, vx, vy, vz,
                            vnx, vny, vnz, u2, u_rel, e_rel,
                            has_e_spawn, m_e, q_e_signed, e_buf,
                            has_i_spawn, q_i_signed, i_buf,
                            d_counts, s,
                        )
                    end
                end
            end
        end
    end
end

@kernel function _append_spawn_to_soa_kernel!(
        soa, @Const(old_np::Int), @Const(n_add::Int), @Const(buf),
        @Const(base_id::Int), @Const(my_rank::Int), @Const(sid::Int32),
    )
    n = @index(Global, Linear)
    @inbounds if n <= n_add
        dst = old_np + n
        soa.idcpu[dst] = AMReX.pack_idcpu(base_id + (n - 1), my_rank)
        soa.px[dst] = buf.px[n]
        soa.py[dst] = buf.py[n]
        soa.pz[dst] = buf.pz[n]
        soa.real[1][dst] = buf.qp[n]
        soa.real[2][dst] = buf.up[n]
        soa.real[3][dst] = buf.vp[n]
        soa.real[4][dst] = buf.wp[n]
        soa.int[1][dst] = sid
    end
end

function _append_gpu_spawn!(
        sp_t::LP.PicParticles, lev::Int, gidx::Int, tidx::Int,
        buf::_MccSpawnGpuBuf, n_add::Int, my_rank::Int, backend,
    )
    n_add <= 0 && return 0
    AMReX.ensure_tile!(sp_t.pc, Int32(lev), Int32(gidx), Int32(tidx))
    old_np = Int(AMReX.tile_num_particles(sp_t.pc, Int32(lev), Int32(gidx), Int32(tidx)))
    AMReX.resize_tile!(sp_t.pc, Int32(lev), Int32(gidx), Int32(tidx), old_np + n_add)
    base_id = sp_t.next_id
    sp_t.next_id += n_add
    soa_t = AMReX.device_soa_views(sp_t.pc, lev, gidx, tidx, Val(4), Val(1))
    _append_spawn_to_soa_kernel!(backend, 256)(
        soa_t, old_np, n_add, buf, base_id, my_rank, Int32(sp_t.species_id); ndrange = n_add,
    )
    return n_add
end

function _mcc_check_targets(processes)
    e_tgt = 0
    i_tgt = 0
    for proc in processes
        if proc.electron_species_idx > 0
            e_tgt == 0 && (e_tgt = proc.electron_species_idx)
            e_tgt != proc.electron_species_idx && return (-1, -1, false)
        end
        if proc.ion_species_idx > 0
            i_tgt == 0 && (i_tgt = proc.ion_species_idx)
            i_tgt != proc.ion_species_idx && return (-1, -1, false)
        end
    end
    return (e_tgt, i_tgt, true)
end

@kernel function _upload_modified_soa_kernel!(
        soa, @Const(d_id), @Const(d_up), @Const(d_vp), @Const(d_wp), @Const(np::Int),
    )
    p = @index(Global, Linear)
    @inbounds if p <= np
        soa.idcpu[p] = d_id[p]
        soa.real[2][p] = d_up[p]
        soa.real[3][p] = d_vp[p]
        soa.real[4][p] = d_wp[p]
    end
end

function _mcc_host_staged_fallback!(
        species::AbstractVector{LP.PicParticles}, sp_idx::Int, grid::LP.PICGrid,
        bg::LP.MCCBackground, processes, dt::Float64, rng::AbstractRNG, backend,
    )
    sp = species[sp_idx]
    m_p = sp.mass
    q_scale_p = sp.config.is_neutral ? 1.0 : abs(sp.charge)
    nlev = LP.n_levels(grid)
    is_fake_2d = grid.is_fake_2d
    my_rank = Int(AMReX.mpi_rank())
    ubx, uby, ubz = bg.u_bulk
    vth_n = bg.v_th
    needs_redist = falses(length(species))
    local_collided = 0
    local_created = 0

    h_id = UInt64[]; h_px = Float64[]; h_py = Float64[]; h_pz = Float64[]
    h_qp = Float64[]; h_up = Float64[]; h_vp = Float64[]; h_wp = Float64[]
    id_add = UInt64[]; sup_add = Int32[]
    valid_idx = sp.sm_scratch.p_indices

    for lev in 0:(nlev - 1)
        cs = grid.cell_status[lev + 1]
        AMReX.each_fab(cs; tiling = false) do mfi, _, _
            gidx = Int(AMReX.grid_index(mfi))
            tidx = Int(AMReX.local_tile_index(mfi))
            np = Int(AMReX.tile_num_particles(sp.pc, Int32(lev), Int32(gidx), Int32(tidx)))
            np == 0 && return nothing

            resize!(h_id, np); resize!(h_px, np); resize!(h_py, np); resize!(h_pz, np)
            resize!(h_qp, np); resize!(h_up, np); resize!(h_vp, np); resize!(h_wp, np)

            soa = AMReX.device_soa_views(sp.pc, lev, gidx, tidx, Val(4), Val(0))
            d_id = KA.allocate(backend, UInt64, np)
            d_px = KA.allocate(backend, Float64, np)
            d_py = KA.allocate(backend, Float64, np)
            d_pz = KA.allocate(backend, Float64, np)
            d_qp = KA.allocate(backend, Float64, np)
            d_up = KA.allocate(backend, Float64, np)
            d_vp = KA.allocate(backend, Float64, np)
            d_wp = KA.allocate(backend, Float64, np)
            _copy_soa_to_backup_kernel!(backend, 256)(
                d_id, d_px, d_py, d_pz, d_qp, d_up, d_vp, d_wp, soa, np; ndrange = np,
            )
            AMReX.sync_julia_stream!()
            copyto!(h_id, 1, d_id, 1, np)
            copyto!(h_px, 1, d_px, 1, np)
            copyto!(h_py, 1, d_py, 1, np)
            copyto!(h_pz, 1, d_pz, 1, np)
            copyto!(h_qp, 1, d_qp, 1, np)
            copyto!(h_up, 1, d_up, 1, np)
            copyto!(h_vp, 1, d_vp, 1, np)
            copyto!(h_wp, 1, d_wp, 1, np)

            empty!(valid_idx)
            nu_max = 0.0
            @inbounds for p in 1:np
                AMReX.is_valid_idcpu(h_id[p]) || continue
                push!(valid_idx, p)
                xp = h_px[p]; yp = h_py[p]; zp = is_fake_2d ? 0.0 : h_pz[p]
                nn = max(0.0, Float64(bg.density_fn(xp, yp, zp)))
                nn <= 0.0 && continue
                dvx = h_up[p] - ubx; dvy = h_vp[p] - uby; dvz = h_wp[p] - ubz
                v_rel_est = sqrt(dvx * dvx + dvy * dvy + dvz * dvz) + 3.0 * vth_n
                sv_sum = 0.0
                for proc in processes
                    if proc.sigma_v_max > 0.0
                        sv_sum += proc.sigma_v_max
                    else
                        e_est = 0.5 * m_p * v_rel_est * v_rel_est
                        sig = max(0.0, Float64(proc.cross_section(e_est)))
                        sv_sum += 1.05 * sig * max(v_rel_est, 1.0e-12)
                    end
                end
                nu_p = nn * sv_sum
                nu_p > nu_max && (nu_max = nu_p)
            end

            np_val = length(valid_idx)
            (np_val == 0 || nu_max <= 0.0) && return nothing

            p_null = 1.0 - exp(-nu_max * dt)
            n_exp = p_null * np_val
            n_cand = min(np_val, unsafe_trunc(Int, floor(n_exp)) + (rand(rng) < (n_exp - floor(n_exp)) ? 1 : 0))
            n_cand == 0 && return nothing

            @inbounds for k in 1:n_cand
                j = k + unsafe_trunc(Int, floor(rand(rng) * (np_val - k + 1)))
                j = min(np_val, j)
                valid_idx[k], valid_idx[j] = valid_idx[j], valid_idx[k]
            end

            for proc in processes
                proc.ion_species_idx > 0 && LP._clear_sm_scratch!(species[proc.ion_species_idx].sm_scratch)
                proc.electron_species_idx > 0 && LP._clear_sm_scratch!(species[proc.electron_species_idx].sm_scratch)
            end

            modified = false
            @inbounds for k in 1:n_cand
                p = valid_idx[k]
                xp = h_px[p]; yp = h_py[p]; zp = is_fake_2d ? 0.0 : h_pz[p]
                vx = h_up[p]; vy = h_vp[p]; vz = h_wp[p]

                vnx = ubx + vth_n * randn(rng)
                vny = uby + vth_n * randn(rng)
                vnz = ubz + vth_n * randn(rng)
                rx_v = vx - vnx; ry_v = vy - vny; rz_v = vz - vnz
                u2 = rx_v * rx_v + ry_v * ry_v + rz_v * rz_v
                u_rel = sqrt(u2)
                e_rel = 0.5 * m_p * u2

                nn = max(0.0, Float64(bg.density_fn(xp, yp, zp)))
                r_draw = rand(rng) * nu_max

                for proc in processes
                    if (proc.kind === LP.MCC_EXCITATION || proc.kind === LP.MCC_IONIZATION) && e_rel < proc.threshold_energy
                        continue
                    end
                    rate = nn * max(0.0, Float64(proc.cross_section(e_rel))) * u_rel
                    if r_draw < rate
                        local_collided += 1
                        modified = true
                        if proc.kind === LP.MCC_ELASTIC
                            mn = proc.target_mass
                            inv_mtot = 1.0 / (m_p + mn)
                            vcx = (m_p * vx + mn * vnx) * inv_mtot
                            vcy = (m_p * vy + mn * vny) * inv_mtot
                            vcz = (m_p * vz + mn * vnz) * inv_mtot
                            u_cm = (mn * inv_mtot) * u_rel
                            nx_u, ny_u, nz_u = LP._random_unit_vector(rng)
                            h_up[p] = vcx + u_cm * nx_u
                            h_vp[p] = vcy + u_cm * ny_u
                            h_wp[p] = vcz + u_cm * nz_u
                        elseif proc.kind === LP.MCC_EXCITATION
                            mn = proc.target_mass
                            inv_mtot = 1.0 / (m_p + mn)
                            vcx = (m_p * vx + mn * vnx) * inv_mtot
                            vcy = (m_p * vy + mn * vny) * inv_mtot
                            vcz = (m_p * vz + mn * vnz) * inv_mtot
                            m_red = m_p * mn * inv_mtot
                            e_cm_rem = max(0.0, 0.5 * m_red * u2 - proc.threshold_energy)
                            u_cm_new = (mn * inv_mtot) * sqrt(2.0 * e_cm_rem / m_red)
                            nx_u, ny_u, nz_u = LP._random_unit_vector(rng)
                            h_up[p] = vcx + u_cm_new * nx_u
                            h_vp[p] = vcy + u_cm_new * ny_u
                            h_wp[p] = vcz + u_cm_new * nz_u
                        elseif proc.kind === LP.MCC_IONIZATION
                            e_rem = max(0.0, e_rel - proc.threshold_energy)
                            e1 = rand(rng) * e_rem
                            e2 = e_rem - e1
                            u1 = sqrt(2.0 * e1 / m_p)
                            nx_u, ny_u, nz_u = LP._random_unit_vector(rng)
                            h_up[p] = vnx + u1 * nx_u
                            h_vp[p] = vny + u1 * ny_u
                            h_wp[p] = vnz + u1 * nz_u

                            n_real = abs(h_qp[p]) / q_scale_p
                            if proc.electron_species_idx > 0
                                sp_e = species[proc.electron_species_idx]
                                sc_e = sp_e.sm_scratch
                                ue = sqrt(2.0 * e2 / sp_e.mass)
                                nxe, nye, nze = LP._random_unit_vector(rng)
                                qe = sp_e.qom_sign * (sp_e.config.is_neutral ? 1.0 : abs(sp_e.charge)) * n_real
                                push!(sc_e.new_px, xp); push!(sc_e.new_py, yp); push!(sc_e.new_pz, zp)
                                push!(sc_e.new_qp, qe)
                                push!(sc_e.new_up, vnx + ue * nxe); push!(sc_e.new_vp, vny + ue * nye); push!(sc_e.new_wp, vnz + ue * nze)
                            end
                            if proc.ion_species_idx > 0
                                sp_i = species[proc.ion_species_idx]
                                sc_i = sp_i.sm_scratch
                                qi = sp_i.qom_sign * (sp_i.config.is_neutral ? 1.0 : abs(sp_i.charge)) * n_real
                                push!(sc_i.new_px, xp); push!(sc_i.new_py, yp); push!(sc_i.new_pz, zp)
                                push!(sc_i.new_qp, qi)
                                push!(sc_i.new_up, vnx); push!(sc_i.new_vp, vny); push!(sc_i.new_wp, vnz)
                            end
                        else
                            if proc.ion_species_idx == 0 || proc.ion_species_idx == sp_idx
                                h_up[p] = vnx; h_vp[p] = vny; h_wp[p] = vnz
                            else
                                n_real = abs(h_qp[p]) / q_scale_p
                                h_id[p] = AMReX.make_invalid_idcpu(h_id[p])
                                needs_redist[sp_idx] = true
                                sp_i = species[proc.ion_species_idx]
                                sc_i = sp_i.sm_scratch
                                qi = sp_i.qom_sign * (sp_i.config.is_neutral ? 1.0 : abs(sp_i.charge)) * n_real
                                push!(sc_i.new_px, xp); push!(sc_i.new_py, yp); push!(sc_i.new_pz, zp)
                                push!(sc_i.new_qp, qi)
                                push!(sc_i.new_up, vnx); push!(sc_i.new_vp, vny); push!(sc_i.new_wp, vnz)
                            end
                        end
                        break
                    else
                        r_draw -= rate
                    end
                end
            end

            if modified
                copyto!(d_id, 1, h_id, 1, np)
                copyto!(d_up, 1, h_up, 1, np)
                copyto!(d_vp, 1, h_vp, 1, np)
                copyto!(d_wp, 1, h_wp, 1, np)
                _upload_modified_soa_kernel!(backend, 256)(
                    soa, d_id, d_up, d_vp, d_wp, np; ndrange = np,
                )
            end

            for s_target in eachindex(species)
                sp_t = species[s_target]
                sc_t = sp_t.sm_scratch
                n_add = length(sc_t.new_px)
                if n_add > 0
                    resize!(id_add, n_add); resize!(sup_add, n_add)
                    sid_t = Int32(sp_t.species_id)
                    @inbounds for n in 1:n_add
                        id_add[n] = AMReX.pack_idcpu(sp_t.next_id, my_rank)
                        sp_t.next_id += 1
                        sup_add[n] = sid_t
                    end
                    _upload_and_scatter_particles!(
                        sp_t, backend, lev, gidx, tidx,
                        id_add, sc_t.new_px, sc_t.new_py, sc_t.new_pz,
                        sc_t.new_qp, sc_t.new_up, sc_t.new_vp, sc_t.new_wp, sup_add,
                    )
                    local_created += n_add
                    needs_redist[s_target] = true
                    LP._clear_sm_scratch!(sc_t)
                end
            end
        end
    end
    return (local_collided, local_created, needs_redist)
end

function LP._gpu_apply_mcc_collisions!(
        species, sp_idx::Int, grid::LP.PICGrid,
        bg::LP.MCCBackground, processes, dt::Float64, rng::AbstractRNG,
    )::NamedTuple{(:collided, :created), Tuple{Int, Int}}
    sp = species[sp_idx]
    m_p = sp.mass
    q_scale_p = sp.config.is_neutral ? 1.0 : abs(sp.charge)
    nlev = LP.n_levels(grid)
    is_fake_2d = grid.is_fake_2d
    my_rank = Int(AMReX.mpi_rank())

    e_tgt, i_tgt, single_targets = _mcc_check_targets(processes)
    procs_tup = length(processes) <= 8 ? Tuple(processes) : nothing
    use_device = procs_tup !== nothing && isbitstype(typeof(bg)) && isbitstype(typeof(procs_tup)) && single_targets

    local_collided = 0
    local_created = 0
    needs_redist = falses(length(species))

    _with_ext_stream(; sync_on_exit = true) do
        backend = _grid_backend(grid)
        if use_device
            base_seed = rand(rng, UInt64)
            has_e = e_tgt > 0
            has_i = i_tgt > 0
            m_e = has_e ? species[e_tgt].mass : 1.0
            q_e_signed = has_e ? (species[e_tgt].qom_sign * (species[e_tgt].config.is_neutral ? 1.0 : abs(species[e_tgt].charge))) : 0.0
            q_i_signed = has_i ? (species[i_tgt].qom_sign * (species[i_tgt].config.is_neutral ? 1.0 : abs(species[i_tgt].charge))) : 0.0

            for lev in 0:(nlev - 1)
                cs = grid.cell_status[lev + 1]
                AMReX.each_fab(cs; tiling = false) do mfi, _, _
                    gidx = Int(AMReX.grid_index(mfi))
                    tidx = Int(AMReX.local_tile_index(mfi))
                    np = Int(AMReX.tile_num_particles(sp.pc, Int32(lev), Int32(gidx), Int32(tidx)))
                    np == 0 && return nothing

                    sc = _get_mcc_scratch(backend, np)
                    fill!(sc.d_counts, Int32(0))
                    soa = AMReX.device_soa_views(sp.pc, lev, gidx, tidx, Val(4), Val(0))
                    _mcc_tile_kernel!(backend, 256)(
                        soa, np, sp_idx, m_p, q_scale_p, bg, procs_tup, dt, is_fake_2d,
                        has_e, m_e, q_e_signed, sc.e_buf,
                        has_i, q_i_signed, sc.i_buf,
                        sc.d_counts, base_seed, lev, gidx; ndrange = np,
                    )
                    AMReX.sync_julia_stream!()
                    copyto!(sc.h_counts, 1, sc.d_counts, 1, 4)
                    n_coll = Int(sc.h_counts[1])
                    n_se = Int(sc.h_counts[2])
                    n_si = Int(sc.h_counts[3])
                    flag_rd = Int(sc.h_counts[4])

                    local_collided += n_coll
                    flag_rd != 0 && (needs_redist[sp_idx] = true)
                    if has_e && n_se > 0
                        _append_gpu_spawn!(species[e_tgt], lev, gidx, tidx, sc.e_buf, n_se, my_rank, backend)
                        local_created += n_se
                        needs_redist[e_tgt] = true
                    end
                    if has_i && n_si > 0
                        _append_gpu_spawn!(species[i_tgt], lev, gidx, tidx, sc.i_buf, n_si, my_rank, backend)
                        local_created += n_si
                        needs_redist[i_tgt] = true
                    end
                end
            end
        else
            local_collided, local_created, needs_redist = _mcc_host_staged_fallback!(
                species, sp_idx, grid, bg, processes, dt, rng, backend,
            )
        end

        for s_target in eachindex(species)
            if needs_redist[s_target]
                AMReX.redistribute!(species[s_target].pc)
            end
        end
    end

    if AMReX.parallel_nprocs() > 1
        local_collided = Int(AMReX.parallel_reduce_sum_long(Int64(local_collided)))
        local_created = Int(AMReX.parallel_reduce_sum_long(Int64(local_created)))
    end
    return (collided = local_collided, created = local_created)
end

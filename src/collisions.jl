# Collisional Kinetic Physics:
# 1. Binary Coulomb Collisions (Takizuka–Abe 1977 / Nanbu 1997 / Nanbu–Yonemura 1998)
# 2. Null-Collision Monte Carlo Collisions (MCC: elastic, excitation, ionization, charge exchange)

"""
    CoulombCollisionConfig(; coulomb_log=10.0, nu0=1.0, nanbu_cutoff=0.1, v_min=1e-8)

Parameters for binary Coulomb small/large-angle collisions via the Takizuka–Abe / Nanbu solver:
- `coulomb_log`: Coulomb logarithm `ln Λ`.
- `nu0`: Dimensionless prefactor scaling `e^4 ln Λ / (2π ε_0² m_ab²)` in code units (`1.0` in CGS/normalized).
- `nanbu_cutoff`: Transition threshold in variance `s²` below which the small-angle
  Takizuka–Abe δ = sqrt(s²) * N(0,1) approximation is used instead of exact Nanbu cosine sampling.
- `v_min`: Floor for relative speed `|v_a - v_b|` preventing division-by-zero divergence.
"""
Base.@kwdef struct CoulombCollisionConfig
    coulomb_log::Float64 = 10.0
    nu0::Float64 = 1.0
    nanbu_cutoff::Float64 = 0.1
    v_min::Float64 = 1.0e-8
end

@inline function _nanbu_cos_theta(s2::Float64, u_rand::Float64)::Float64
    s2 <= 0.0 && return 1.0
    s2 >= 6.0 && return 2.0 * u_rand - 1.0

    target = exp(-s2)
    A = s2 < 1.0 ? (1.0 / max(s2, 1.0e-6)) : (3.0 * target)
    A = max(A, 1.0e-5)
    @inbounds for _ in 1:6
        if A > 20.0
            f = 1.0 - 1.0 / A - target
            df = 1.0 / (A * A)
        else
            sa = sinh(A)
            ca = cosh(A)
            f = ca / sa - 1.0 / A - target
            df = 1.0 / (A * A) - 1.0 / (sa * sa)
        end
        df > 1.0e-24 && (A = max(1.0e-6, A - f / df))
    end

    if A > 20.0
        return clamp(1.0 + log(max(1.0e-30, u_rand)) / A, -1.0, 1.0)
    elseif A < 1.0e-4
        return 2.0 * u_rand - 1.0
    else
        return clamp(log(exp(-A) + 2.0 * u_rand * sinh(A)) / A, -1.0, 1.0)
    end
end

@inline function _rotate_relative_velocity(
        ux::Float64, uy::Float64, uz::Float64,
        s2::Float64, nanbu_cutoff::Float64, rng::AbstractRNG
    )::NTuple{3, Float64}
    u = sqrt(ux * ux + uy * uy + uz * uz)
    u <= 1.0e-30 && return (0.0, 0.0, 0.0)

    if s2 < nanbu_cutoff
        delta = sqrt(max(0.0, s2)) * randn(rng)
        d2 = delta * delta
        inv_1pd2 = 1.0 / (1.0 + d2)
        sin_th = 2.0 * delta * inv_1pd2
        one_m_cos = 2.0 * d2 * inv_1pd2
    else
        cos_th = _nanbu_cos_theta(s2, rand(rng))
        one_m_cos = 1.0 - cos_th
        sin_th = sqrt(max(0.0, 1.0 - cos_th * cos_th))
    end

    phi = 2π * rand(rng)
    sin_phi, cos_phi = sincos(phi)
    u_perp = sqrt(ux * ux + uy * uy)
    if u_perp > 1.0e-12 * u
        inv_up = 1.0 / u_perp
        s_cp = sin_th * cos_phi
        s_sp = sin_th * sin_phi
        dux = (ux * inv_up) * uz * s_cp - (uy * inv_up) * u * s_sp - ux * one_m_cos
        duy = (uy * inv_up) * uz * s_cp + (ux * inv_up) * u * s_sp - uy * one_m_cos
        duz = -u_perp * s_cp - uz * one_m_cos
        return (dux, duy, duz)
    else
        dux = u * sin_th * cos_phi
        duy = u * sin_th * sin_phi
        duz = -uz * one_m_cos
        return (dux, duy, duz)
    end
end

function _bin_particles_to_fab_cells!(
        cell_head::Vector{Int}, p_next::Vector{Int},
        idv, pxv, pyv, pzv, np::Int,
        plo::NTuple{3, Float64}, inv_dx::NTuple{3, Float64},
        rx::UnitRange{Int}, ry::UnitRange{Int}, rz::UnitRange{Int},
        is_fake_2d::Bool
    )
    nx = length(rx)
    ny = length(ry)
    nz = is_fake_2d ? 1 : length(rz)
    ncells = nx * ny * nz
    length(cell_head) < ncells && resize!(cell_head, ncells)
    fill!(view(cell_head, 1:ncells), 0)
    length(p_next) < np && resize!(p_next, np)
    xlo, ylo, zlo = first(rx), first(ry), first(rz)

    @inbounds for p in 1:np
        AMReX.is_valid_idcpu(idv[p]) || continue
        ix = unsafe_trunc(Int, floor((pxv[p] - plo[1]) * inv_dx[1]))
        iy = unsafe_trunc(Int, floor((pyv[p] - plo[2]) * inv_dx[2]))
        iz = is_fake_2d ? zlo : unsafe_trunc(Int, floor((pzv[p] - plo[3]) * inv_dx[3]))
        if (ix in rx) && (iy in ry) && (is_fake_2d || (iz in rz))
            cid = 1 + (ix - xlo) + nx * ((iy - ylo) + ny * (iz - zlo))
            p_next[p] = cell_head[cid]
            cell_head[cid] = p
        end
    end
    return ncells
end

@inline function _scatter_coulomb_pair!(
        up_a, vp_a, wp_a, qp_a, p::Int, w_p::Float64, fac_a::Float64,
        up_b, vp_b, wp_b, qp_b, q::Int, w_q::Float64, fac_b::Float64,
        c_pref::Float64, n_eff::Float64, dt_eff::Float64,
        v_min::Float64, nanbu_cutoff::Float64, rng::AbstractRNG
    )::Int
    @inbounds begin
        ux_a = up_a[p]; uy_a = vp_a[p]; uz_a = wp_a[p]
        ux_b = up_b[q]; uy_b = vp_b[q]; uz_b = wp_b[q]
    end
    dux_r = ux_a - ux_b
    duy_r = uy_a - uy_b
    duz_r = uz_a - uz_b
    u2 = dux_r * dux_r + duy_r * duy_r + duz_r * duz_r
    u_eff = max(sqrt(u2), v_min)
    s2 = c_pref * n_eff * dt_eff / (u_eff * u_eff * u_eff)
    s2 <= 0.0 && return 0

    dux, duy, duz = _rotate_relative_velocity(dux_r, duy_r, duz_r, s2, nanbu_cutoff, rng)
    w_max = max(w_p, w_q)
    w_max <= 0.0 && return 0

    if abs(w_p - w_q) <= 1.0e-12 * w_max
        @inbounds begin
            up_a[p] = ux_a + fac_a * dux
            vp_a[p] = uy_a + fac_a * duy
            wp_a[p] = uz_a + fac_a * duz
            up_b[q] = ux_b - fac_b * dux
            vp_b[q] = uy_b - fac_b * duy
            wp_b[q] = uz_b - fac_b * duz
        end
    else
        # Nanbu–Yonemura (1998) weighted acceptance
        if rand(rng) * w_max < w_q
            @inbounds begin
                up_a[p] = ux_a + fac_a * dux
                vp_a[p] = uy_a + fac_a * duy
                wp_a[p] = uz_a + fac_a * duz
            end
        end
        if rand(rng) * w_max < w_p
            @inbounds begin
                up_b[q] = ux_b - fac_b * dux
                vp_b[q] = uy_b - fac_b * duy
                wp_b[q] = uz_b - fac_b * duz
            end
        end
    end
    return 1
end

"""
    apply_coulomb_collisions!(sp_a::PicParticles, sp_b::PicParticles, grid::PICGrid, dt::Float64,
                              cfg::CoulombCollisionConfig=CoulombCollisionConfig(); rng=Random.default_rng()) -> Int

Apply binary small/large-angle Coulomb collisions between `sp_a` and `sp_b` (intra-species
when `sp_a === sp_b`) cell-by-cell across all non-refined cells using the Takizuka–Abe (1977)
and Nanbu (1997) / Nanbu–Yonemura (1998) Monte Carlo pairing algorithm. Strictly conserves
3-momentum and kinetic energy for equal-weight macro-particles. Returns the total number
of collided pairs processed across all MPI ranks.
"""
function apply_coulomb_collisions!(
        sp_a::PicParticles,
        sp_b::PicParticles,
        grid::PICGrid,
        dt::Float64,
        cfg::CoulombCollisionConfig = CoulombCollisionConfig();
        rng::AbstractRNG = Random.default_rng(),
    )::Int
    dt >= 0.0 || throw(ArgumentError("apply_coulomb_collisions!: dt must be >= 0 (got $dt)"))
    if dt == 0.0 || cfg.nu0 <= 0.0 || cfg.coulomb_log <= 0.0 || sp_a.config.is_neutral || sp_b.config.is_neutral
        return 0
    end
    grid.is_gpu && return _gpu_apply_coulomb_collisions!(sp_a, sp_b, grid, dt, cfg, rng)

    intra = (sp_a === sp_b)
    m_ab = (sp_a.mass * sp_b.mass) / (sp_a.mass + sp_b.mass)
    fac_a = m_ab / sp_a.mass
    fac_b = m_ab / sp_b.mass
    inv_qa = 1.0 / abs(sp_a.charge)
    inv_qb = 1.0 / abs(sp_b.charge)
    c_pref = cfg.nu0 * (sp_a.charge * sp_b.charge)^2 * cfg.coulomb_log / (2.0 * π * m_ab * m_ab)

    nlev = n_levels(grid)
    is_fake_2d = grid.is_fake_2d
    sc_a = sp_a.sm_scratch
    idx_a = sc_a.p_indices
    idx_b = intra ? sc_a.p_indices : sp_b.sm_scratch.p_indices
    head_b = intra ? sc_a.cell_head_buf : Int[]
    next_b = intra ? sc_a.p_next : Int[]

    local_pairs = 0
    for lev in 0:(nlev - 1)
        plo = prob_lo(grid, lev)
        inv_dx = inv_cell_size(grid, lev)
        inv_vol = inv_cell_volume(grid, lev)
        cs = grid.cell_status[lev + 1]

        AMReX.each_fab(cs) do mfi, vbx, st_arr
            gidx = Int(AMReX.grid_index(mfi))
            tidx = Int(AMReX.local_tile_index(mfi))
            np_a = Int(AMReX.tile_num_particles(sp_a.pc, Int32(lev), Int32(gidx), Int32(tidx)))
            np_a == 0 && return
            np_b = intra ? np_a : Int(AMReX.tile_num_particles(sp_b.pc, Int32(lev), Int32(gidx), Int32(tidx)))
            (intra ? np_a < 2 : np_b == 0) && return

            sv_a = AMReX.tile_soa_views(sp_a.pc, lev, gidx, tidx, Val(4), Val(0))
            rx, ry, rz = AMReX.bounds(vbx)
            nx = length(rx); ny = length(ry)
            ncells = _bin_particles_to_fab_cells!(
                sc_a.cell_head_buf, sc_a.p_next,
                sv_a.idcpu, sv_a.px, sv_a.py, sv_a.pz, np_a,
                plo, inv_dx, rx, ry, rz, is_fake_2d
            )
            qp_a = sv_a.real[iqp_]; up_a = sv_a.real[iup_]; vp_a = sv_a.real[ivp_]; wp_a = sv_a.real[iwp_]

            if !intra
                sv_b = AMReX.tile_soa_views(sp_b.pc, lev, gidx, tidx, Val(4), Val(0))
                _bin_particles_to_fab_cells!(
                    head_b, next_b,
                    sv_b.idcpu, sv_b.px, sv_b.py, sv_b.pz, np_b,
                    plo, inv_dx, rx, ry, rz, is_fake_2d
                )
                qp_b = sv_b.real[iqp_]; up_b = sv_b.real[iup_]; vp_b = sv_b.real[ivp_]; wp_b = sv_b.real[iwp_]
            else
                qp_b = qp_a; up_b = up_a; vp_b = vp_a; wp_b = wp_a
            end

            xlo, ylo, zlo = first(rx), first(ry), first(rz)
            for cid in 1:ncells
                h_a = sc_a.cell_head_buf[cid]
                h_a == 0 && continue

                # Decode cell index to check Bit.is_refined
                c0 = cid - 1
                ix = xlo + (c0 % nx)
                rem1 = div(c0, nx)
                iy = ylo + (rem1 % ny)
                iz = zlo + div(rem1, ny)
                Bit.is_refined(st_arr[ix, iy, iz, 1]) && continue

                empty!(idx_a)
                p_cur = h_a
                while p_cur != 0
                    push!(idx_a, p_cur)
                    p_cur = sc_a.p_next[p_cur]
                end
                na = length(idx_a)

                if intra
                    na < 2 && continue
                    Random.shuffle!(rng, idx_a)
                    w_tot = 0.0
                    @inbounds for m in 1:na
                        w_tot += abs(qp_a[idx_a[m]]) * inv_qa
                    end
                    n_cell = w_tot * inv_vol
                    is_odd = isodd(na)
                    n_even_end = is_odd ? (na - 3) : na

                    idx = 1
                    while idx <= n_even_end
                        p = idx_a[idx]
                        q = idx_a[idx + 1]
                        wp_val = abs(qp_a[p]) * inv_qa
                        wq_val = abs(qp_a[q]) * inv_qa
                        local_pairs += _scatter_coulomb_pair!(
                            up_a, vp_a, wp_a, qp_a, p, wp_val, fac_a,
                            up_a, vp_a, wp_a, qp_a, q, wq_val, fac_a,
                            c_pref, n_cell, dt, cfg.v_min, cfg.nanbu_cutoff, rng
                        )
                        idx += 2
                    end
                    if is_odd
                        # Takizuka–Abe 3-body sub-grouping with 0.5*dt per pair
                        i1, i2, i3 = idx_a[na - 2], idx_a[na - 1], idx_a[na]
                        for (p, q) in ((i1, i2), (i2, i3), (i3, i1))
                            wp_val = abs(qp_a[p]) * inv_qa
                            wq_val = abs(qp_a[q]) * inv_qa
                            local_pairs += _scatter_coulomb_pair!(
                                up_a, vp_a, wp_a, qp_a, p, wp_val, fac_a,
                                up_a, vp_a, wp_a, qp_a, q, wq_val, fac_a,
                                c_pref, n_cell, 0.5 * dt, cfg.v_min, cfg.nanbu_cutoff, rng
                            )
                        end
                    end
                else
                    h_b = head_b[cid]
                    h_b == 0 && continue
                    empty!(idx_b)
                    q_cur = h_b
                    while q_cur != 0
                        push!(idx_b, q_cur)
                        q_cur = next_b[q_cur]
                    end
                    nb = length(idx_b)
                    nb == 0 && continue

                    Random.shuffle!(rng, idx_a)
                    Random.shuffle!(rng, idx_b)
                    npairs = max(na, nb)
                    nmin = min(na, nb)
                    @inbounds for m in 1:npairs
                        p = idx_a[mod1(m, na)]
                        q = idx_b[mod1(m, nb)]
                        wp_val = abs(qp_a[p]) * inv_qa
                        wq_val = abs(qp_b[q]) * inv_qb
                        n_pair = max(wp_val, wq_val) * nmin * inv_vol
                        local_pairs += _scatter_coulomb_pair!(
                            up_a, vp_a, wp_a, qp_a, p, wp_val, fac_a,
                            up_b, vp_b, wp_b, qp_b, q, wq_val, fac_b,
                            c_pref, n_pair, dt, cfg.v_min, cfg.nanbu_cutoff, rng
                        )
                    end
                end
            end
        end
    end
    return AMReX.parallel_nprocs() > 1 ? Int(AMReX.parallel_reduce_sum_long(Int64(local_pairs))) : local_pairs
end

# ---------------------------------------------------------------------------
# 2. Null-Collision Monte Carlo Collisions (MCC, Vahedi & Surendra 1995)
# ---------------------------------------------------------------------------

"""
    MCCProcessType

Reaction channels supported by [`MCCProcess`](@ref) and [`apply_mcc_collisions!`](@ref):
- `MCC_ELASTIC`: Isotropic center-of-mass elastic scattering with a neutral target of mass `target_mass`.
- `MCC_EXCITATION`: Inelastic scattering reducing kinetic energy by `threshold_energy`.
- `MCC_IONIZATION`: Impact ionization removing `threshold_energy` and spawning secondary electron + ion macro-particles.
- `MCC_CHARGE_EXCHANGE`: Charge exchange replacing fast ion velocity with a freshly sampled neutral target velocity.
"""
@enum MCCProcessType begin
    MCC_ELASTIC
    MCC_EXCITATION
    MCC_IONIZATION
    MCC_CHARGE_EXCHANGE
end

"""
    MCCProcess(kind::MCCProcessType, cross_section;
               threshold_energy=0.0, target_mass=1.0,
               ion_species_idx=0, electron_species_idx=0, sigma_v_max=0.0)

Definition of a single Monte Carlo collision channel with neutral background particles.
`cross_section(E)` returns the cross section σ(E) given relative collision energy `E = 0.5 * m * |v - v_n|²`.
When `sigma_v_max > 0`, it is used as a fixed upper bound on `σ * v_rel` for the null-collision
method; otherwise a tight dynamic per-tile bound is evaluated automatically.
"""
struct MCCProcess{FC}
    kind::MCCProcessType
    cross_section::FC
    threshold_energy::Float64
    target_mass::Float64
    ion_species_idx::Int
    electron_species_idx::Int
    sigma_v_max::Float64
end

function MCCProcess(
        kind::MCCProcessType,
        cross_section::FC;
        threshold_energy::Real = 0.0,
        target_mass::Real = 1.0,
        ion_species_idx::Int = 0,
        electron_species_idx::Int = 0,
        sigma_v_max::Real = 0.0,
    ) where {FC}
    return MCCProcess{FC}(
        kind, cross_section, Float64(threshold_energy), Float64(target_mass),
        ion_species_idx, electron_species_idx, Float64(sigma_v_max),
    )
end

"""
    MCCBackground(density_fn; u_bulk=(0.0, 0.0, 0.0), v_th=0.0)

Neutral background gas specification for [`apply_mcc_collisions!`](@ref):
`density_fn(x, y, z)` gives local neutral number density, moving with bulk velocity `u_bulk`
and 1D Maxwellian thermal velocity spread `v_th`.
"""
struct MCCBackground{FN}
    density_fn::FN
    u_bulk::NTuple{3, Float64}
    v_th::Float64
end

function MCCBackground(
        density_fn::FN;
        u_bulk::NTuple{3, Real} = (0.0, 0.0, 0.0),
        v_th::Real = 0.0,
    ) where {FN}
    return MCCBackground{FN}(
        density_fn,
        (Float64(u_bulk[1]), Float64(u_bulk[2]), Float64(u_bulk[3])),
        Float64(v_th),
    )
end

@inline function _random_unit_vector(rng::AbstractRNG)::NTuple{3, Float64}
    cos_th = 2.0 * rand(rng) - 1.0
    sin_th = sqrt(max(0.0, 1.0 - cos_th * cos_th))
    phi = 2π * rand(rng)
    s_p, c_p = sincos(phi)
    return (sin_th * c_p, sin_th * s_p, cos_th)
end

function _clear_sm_scratch!(sc::SplitMergeScratch)
    empty!(sc.new_px)
    empty!(sc.new_py)
    empty!(sc.new_pz)
    empty!(sc.new_qp)
    empty!(sc.new_up)
    empty!(sc.new_vp)
    empty!(sc.new_wp)
    return nothing
end

"""
    apply_mcc_collisions!(sim_or_species, sp_idx::Int, grid::PICGrid,
                          bg::MCCBackground, processes::AbstractVector{<:MCCProcess},
                          dt::Float64; rng=Random.default_rng()) -> (; collided, created)

Advance Monte Carlo collisions for projectile species `sp_idx` against neutral background `bg`
over timestep `dt` using Vahedi & Surendra's (1995) null-collision method across all AMR levels
and MPI ranks. Returns global `(collided = ..., created = ...)` counts.
"""
function apply_mcc_collisions!(
        species::AbstractVector{PicParticles},
        sp_idx::Int,
        grid::PICGrid,
        bg::MCCBackground,
        processes::AbstractVector{<:MCCProcess},
        dt::Float64;
        rng::AbstractRNG = Random.default_rng(),
    )
    dt >= 0.0 || throw(ArgumentError("apply_mcc_collisions!: dt must be >= 0 (got $dt)"))
    if dt == 0.0 || isempty(processes)
        return (collided = 0, created = 0)
    end
    1 <= sp_idx <= length(species) || throw(ArgumentError("Invalid sp_idx = $sp_idx"))
    grid.is_gpu && return _gpu_apply_mcc_collisions!(species, sp_idx, grid, bg, processes, dt, rng)

    sp = species[sp_idx]
    m_p = sp.mass
    q_scale_p = sp.config.is_neutral ? 1.0 : abs(sp.charge)
    nlev = n_levels(grid)
    is_fake_2d = grid.is_fake_2d
    my_rank = Int(AMReX.mpi_rank())
    ubx, uby, ubz = bg.u_bulk
    vth_n = bg.v_th
    needs_redist = falses(length(species))

    local_collided = 0
    local_created = 0
    valid_idx = sp.sm_scratch.p_indices

    for lev in 0:(nlev - 1)
        cs = grid.cell_status[lev + 1]
        AMReX.each_fab(cs) do mfi, _, _
            gidx = Int(AMReX.grid_index(mfi))
            tidx = Int(AMReX.local_tile_index(mfi))
            np = Int(AMReX.tile_num_particles(sp.pc, Int32(lev), Int32(gidx), Int32(tidx)))
            np == 0 && return

            sv = AMReX.tile_soa_views(sp.pc, lev, gidx, tidx, Val(4), Val(0))
            idv = sv.idcpu
            pxv, pyv, pzv = sv.px, sv.py, sv.pz
            qpv = sv.real[iqp_]; upv = sv.real[iup_]; vpv = sv.real[ivp_]; wpv = sv.real[iwp_]

            empty!(valid_idx)
            nu_max = 0.0
            @inbounds for p in 1:np
                AMReX.is_valid_idcpu(idv[p]) || continue
                push!(valid_idx, p)
                xp = pxv[p]; yp = pyv[p]; zp = is_fake_2d ? 0.0 : pzv[p]
                nn = max(0.0, Float64(bg.density_fn(xp, yp, zp)))
                nn <= 0.0 && continue
                dvx = upv[p] - ubx; dvy = vpv[p] - uby; dvz = wpv[p] - ubz
                v_rel_est = sqrt(dvx * dvx + dvy * dvy + dvz * dvz) + 3.0 * vth_n
                sv_sum = 0.0
                for proc in processes
                    if proc.sigma_v_max > 0.0
                        sv_sum += proc.sigma_v_max
                    else
                        e_est = 0.5 * m_p * v_rel_est * v_rel_est
                        sig = max(0.0, Float64(proc.cross_section(e_est)))
                        # Sample characteristic thermal energy and threshold margin safely
                        sv_sum += 1.05 * sig * max(v_rel_est, 1.0e-12)
                    end
                end
                nu_p = nn * sv_sum
                nu_p > nu_max && (nu_max = nu_p)
            end

            np_val = length(valid_idx)
            (np_val == 0 || nu_max <= 0.0) && return

            p_null = 1.0 - exp(-nu_max * dt)
            n_exp = p_null * np_val
            n_cand = min(np_val, unsafe_trunc(Int, floor(n_exp)) + (rand(rng) < (n_exp - floor(n_exp)) ? 1 : 0))
            n_cand == 0 && return

            # Fisher-Yates partial shuffle for distinct candidate indices (if nu_max bound is strict)
            @inbounds for k in 1:n_cand
                j = k + unsafe_trunc(Int, floor(rand(rng) * (np_val - k + 1)))
                j = min(np_val, j)
                valid_idx[k], valid_idx[j] = valid_idx[j], valid_idx[k]
            end

            # Clear spawn buffers on target species
            for proc in processes
                proc.ion_species_idx > 0 && _clear_sm_scratch!(species[proc.ion_species_idx].sm_scratch)
                proc.electron_species_idx > 0 && _clear_sm_scratch!(species[proc.electron_species_idx].sm_scratch)
            end

            @inbounds for k in 1:n_cand
                p = valid_idx[k]
                xp = pxv[p]; yp = pyv[p]; zp = is_fake_2d ? 0.0 : pzv[p]
                vx = upv[p]; vy = vpv[p]; vz = wpv[p]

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
                    if (proc.kind === MCC_EXCITATION || proc.kind === MCC_IONIZATION) && e_rel < proc.threshold_energy
                        continue
                    end
                    rate = nn * max(0.0, Float64(proc.cross_section(e_rel))) * u_rel
                    if r_draw < rate
                        local_collided += 1
                        if proc.kind === MCC_ELASTIC
                            mn = proc.target_mass
                            inv_mtot = 1.0 / (m_p + mn)
                            vcx = (m_p * vx + mn * vnx) * inv_mtot
                            vcy = (m_p * vy + mn * vny) * inv_mtot
                            vcz = (m_p * vz + mn * vnz) * inv_mtot
                            u_cm = (mn * inv_mtot) * u_rel
                            nx_u, ny_u, nz_u = _random_unit_vector(rng)
                            upv[p] = vcx + u_cm * nx_u
                            vpv[p] = vcy + u_cm * ny_u
                            wpv[p] = vcz + u_cm * nz_u
                        elseif proc.kind === MCC_EXCITATION
                            mn = proc.target_mass
                            inv_mtot = 1.0 / (m_p + mn)
                            vcx = (m_p * vx + mn * vnx) * inv_mtot
                            vcy = (m_p * vy + mn * vny) * inv_mtot
                            vcz = (m_p * vz + mn * vnz) * inv_mtot
                            # Target assumed heavy (or reduce relative energy in COM frame)
                            e_cm_rem = max(0.0, 0.5 * (m_p * mn * inv_mtot) * u2 - proc.threshold_energy)
                            m_red = m_p * mn * inv_mtot
                            u_cm_new = (mn * inv_mtot) * sqrt(2.0 * e_cm_rem / m_red)
                            nx_u, ny_u, nz_u = _random_unit_vector(rng)
                            upv[p] = vcx + u_cm_new * nx_u
                            vpv[p] = vcy + u_cm_new * ny_u
                            wpv[p] = vcz + u_cm_new * nz_u
                        elseif proc.kind === MCC_IONIZATION
                            e_rem = max(0.0, e_rel - proc.threshold_energy)
                            e1 = rand(rng) * e_rem
                            e2 = e_rem - e1
                            u1 = sqrt(2.0 * e1 / m_p)
                            nx_u, ny_u, nz_u = _random_unit_vector(rng)
                            upv[p] = vnx + u1 * nx_u
                            vpv[p] = vny + u1 * ny_u
                            wpv[p] = vnz + u1 * nz_u

                            n_real = abs(qpv[p]) / q_scale_p
                            if proc.electron_species_idx > 0
                                sp_e = species[proc.electron_species_idx]
                                sc_e = sp_e.sm_scratch
                                ue = sqrt(2.0 * e2 / sp_e.mass)
                                nxe, nye, nze = _random_unit_vector(rng)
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
                        else # MCC_CHARGE_EXCHANGE
                            if proc.ion_species_idx == 0 || proc.ion_species_idx == sp_idx
                                upv[p] = vnx
                                vpv[p] = vny
                                wpv[p] = vnz
                            else
                                n_real = abs(qpv[p]) / q_scale_p
                                idv[p] = AMReX.make_invalid_idcpu(idv[p])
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

            # Append any spawned secondary electrons / ions into this tile
            for s_target in eachindex(species)
                sc_t = species[s_target].sm_scratch
                if !isempty(sc_t.new_px)
                    n_add = _append_particles!(species[s_target], lev, gidx, tidx, sc_t, my_rank)
                    if n_add > 0
                        local_created += n_add
                        needs_redist[s_target] = true
                    end
                    _clear_sm_scratch!(sc_t)
                end
            end
        end
    end

    for s_target in eachindex(species)
        if needs_redist[s_target]
            AMReX.redistribute!(species[s_target].pc)
        end
    end

    if AMReX.parallel_nprocs() > 1
        local_collided = Int(AMReX.parallel_reduce_sum_long(Int64(local_collided)))
        local_created = Int(AMReX.parallel_reduce_sum_long(Int64(local_created)))
    end
    return (collided = local_collided, created = local_created)
end

function apply_mcc_collisions!(
        sim::Union{HybridSimulation, ImplicitPICSimulation, ExplicitPICSimulation},
        sp_idx::Int,
        bg::MCCBackground,
        processes::AbstractVector{<:MCCProcess},
        dt::Float64;
        rng::AbstractRNG = Random.default_rng(),
    )
    return apply_mcc_collisions!(sim.species, sp_idx, sim.grid, bg, processes, dt; rng = rng)
end

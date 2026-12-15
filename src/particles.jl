# PicParticles: Pure-SoA Particle Container, Maxwellian Init, Boris Pusher & Moment Deposition

# Moment component indices (1-based for Julia OffsetArray 4th index)
const iRho_ = 1
const iUx_ = 2
const iUy_ = 3
const iUz_ = 4
const iMx_ = 2
const iMy_ = 3
const iMz_ = 4
const iPxx_ = 5
const iPyy_ = 6
const iPzz_ = 7
const iPxy_ = 8
const iPxz_ = 9
const iPyz_ = 10
const iPpar_ = 11
const iPperp_ = 12
const iNum_ = 13
const iWeight_ = 14
const nMoments = 14
const nHybridMomentsComps = 4

# Particle SoA runtime component indices (1-based for AMReX.real_vec / int_vec)
const iqp_ = 1
const iup_ = 2
const ivp_ = 3
const iwp_ = 4
const isupID_ = 1

struct ParticleTileBackup
    idcpu::Vector{UInt64}
    px::Vector{Float64}
    py::Vector{Float64}
    pz::Vector{Float64}
    qp::Vector{Float64}
    up::Vector{Float64}
    vp::Vector{Float64}
    wp::Vector{Float64}
end

struct SplitMergeScratch
    cell_head_buf::Vector{Int}
    p_next::Vector{Int}
    p_indices::Vector{Int}
    new_idcpu::Vector{UInt64}
    new_px::Vector{Float64}
    new_py::Vector{Float64}
    new_pz::Vector{Float64}
    new_qp::Vector{Float64}
    new_up::Vector{Float64}
    new_vp::Vector{Float64}
    new_wp::Vector{Float64}
    new_sup::Vector{Int32}
end

SplitMergeScratch() = SplitMergeScratch(
    Int[], Int[], Int[],
    UInt64[], Float64[], Float64[], Float64[], Float64[],
    Float64[], Float64[], Float64[], Int32[]
)

"""
    PicParticles(grid::PICGrid, cfg::SpeciesConfig, species_id::Int=1)

Pure-SoA kinetic particle species container backed by `AMReX.ParticleContainer`, storing
3D coordinates `(x, y, z)`, 64-bit `idcpu`, particle charge weight `qp`, velocity `(up, vp, wp)`,
and integer `supID`.
"""
mutable struct PicParticles
    const config::SpeciesConfig
    const species_id::Int
    const charge::Float64
    const mass::Float64
    const qom::Float64
    const qom_sign::Float64
    const pc::AMReX.JlParticleContainerAllocated
    next_id::Int64
    const backups::Dict{Tuple{Int, Int, Int}, ParticleTileBackup}
    const active_backup_keys::Vector{Tuple{Int, Int, Int}}
    const tile_energies::Vector{Float64}
    const energy_ref::Base.RefValue{Float64}
    const sm_scratch::SplitMergeScratch
    const inject_flux_acc::Dict{Int64, Float64}
    const inject_flux_acc_backup::Dict{Int64, Float64}
end

function PicParticles(grid::PICGrid, cfg::SpeciesConfig, species_id::Int = 1)
    pc = AMReX.ParticleContainer(grid.amr; n_real = 4, n_int = 1)
    qom = cfg.is_neutral ? 0.0 : (cfg.charge / cfg.mass)
    qom_sign = qom >= 0.0 ? 1.0 : -1.0
    return PicParticles(
        cfg, species_id, cfg.charge, cfg.mass, qom, qom_sign,
        pc, Int64(1), Dict{Tuple{Int, Int, Int}, ParticleTileBackup}(),
        Tuple{Int, Int, Int}[], Float64[], Ref(0.0), SplitMergeScratch(),
        Dict{Int64, Float64}(), Dict{Int64, Float64}(),
    )
end

"""
    boris_push_nonrelativistic(ux, uy, uz, ex, ey, ez, bx, by, bz, qdto2mc)

Standard non-relativistic Boris velocity update matching FLEKS `boris_push_nonrelativistic`.
"""
@inline function boris_push_nonrelativistic(
        ux::T, uy::T, uz::T,
        ex::T, ey::T, ez::T,
        bx::T, by::T, bz::T,
        qdto2mc::T,
    ) where {T <: AbstractFloat}
    v = update_velocity_boris(
        SVector{3, T}(ux, uy, uz),
        SVector{3, T}(ex, ey, ez),
        SVector{3, T}(bx, by, bz),
        qdto2mc,
    )
    return (v[1], v[2], v[3])
end

"""
    boris_push_relativistic(ux, uy, uz, ex, ey, ez, bx, by, bz, qdto2mc)

Relativistic Boris velocity update on 3-velocities (`c = 1` in normalized CGS units) matching
`TestParticles.cpp`, delegating the 4-velocity step to `BorisPushers.update_velocity_boris`.
"""
@inline function boris_push_relativistic(
        ux::T, uy::T, uz::T,
        ex::T, ey::T, ez::T,
        bx::T, by::T, bz::T,
        qdto2mc::T,
    ) where {T <: AbstractFloat}
    o1 = one(T)
    eps_g = T === Float64 ? 1.0e-20 : T(1.0e-12)
    v2 = ux * ux + uy * uy + uz * uz
    inv_gamma0 = sqrt(max(eps_g, o1 - v2))
    gamma0 = o1 / inv_gamma0
    u_new = update_velocity_boris(
        SVector{3, T}(ux * gamma0, uy * gamma0, uz * gamma0),
        SVector{3, T}(ex, ey, ez),
        SVector{3, T}(bx, by, bz),
        qdto2mc,
        o1,
    )
    inv_gamma_final = o1 / sqrt(o1 + sum(abs2, u_new))
    return (u_new[1] * inv_gamma_final, u_new[2] * inv_gamma_final, u_new[3] * inv_gamma_final)
end

"""
    boris_push_4vel(ux, uy, uz, ex, ey, ez, bx, by, bz, qdto2mc) -> NTuple{3, T}

Relativistic Boris update directly on 4-velocity `u = γ v` (`c = 1`, `inv_c2 = 1.0`).
"""
@inline function boris_push_4vel(
        ux::T, uy::T, uz::T,
        ex::T, ey::T, ez::T,
        bx::T, by::T, bz::T,
        qdto2mc::T,
    )::NTuple{3, T} where {T <: AbstractFloat}
    u_new = update_velocity_boris(
        SVector{3, T}(ux, uy, uz),
        SVector{3, T}(ex, ey, ez),
        SVector{3, T}(bx, by, bz),
        qdto2mc,
        one(T),
    )
    return (u_new[1], u_new[2], u_new[3])
end

"""
    vay_push_4vel(ux, uy, uz, ex, ey, ez, bx, by, bz, qdto2mc) -> NTuple{3, T}

Vay (2008) relativistic pusher directly on 4-velocity `u = γ v` (`c = 1`, `inv_c2 = 1.0`),
preserving exact `E × B` drift equilibrium cancellation.
"""
@inline function vay_push_4vel(
        ux::T, uy::T, uz::T,
        ex::T, ey::T, ez::T,
        bx::T, by::T, bz::T,
        qdto2mc::T,
    )::NTuple{3, T} where {T <: AbstractFloat}
    u_new = update_velocity_vay(
        SVector{3, T}(ux, uy, uz),
        SVector{3, T}(ex, ey, ez),
        SVector{3, T}(bx, by, bz),
        qdto2mc,
        one(T),
    )
    return (u_new[1], u_new[2], u_new[3])
end

"""
    higuera_cary_push_4vel(ux, uy, uz, ex, ey, ez, bx, by, bz, qdto2mc) -> NTuple{3, T}

Higuera & Cary (2017) relativistic pusher directly on 4-velocity `u = γ v` (`c = 1`, `inv_c2 = 1.0`),
preserving exact phase-space volume and `E × B` cancellation.
"""
@inline function higuera_cary_push_4vel(
        ux::T, uy::T, uz::T,
        ex::T, ey::T, ez::T,
        bx::T, by::T, bz::T,
        qdto2mc::T,
    )::NTuple{3, T} where {T <: AbstractFloat}
    u_new = update_velocity_higuera_cary(
        SVector{3, T}(ux, uy, uz),
        SVector{3, T}(ex, ey, ez),
        SVector{3, T}(bx, by, bz),
        qdto2mc,
        one(T),
    )
    return (u_new[1], u_new[2], u_new[3])
end

"""
    push_velocity_4vel(pusher::PusherType, ux, uy, uz, ex, ey, ez, bx, by, bz, qdto2mc) -> NTuple{3, T}

Dispatch a relativistic 4-velocity `u = γ v` push to Boris, Vay, or Higuera–Cary (`c = 1`).
"""
@inline function push_velocity_4vel(
        pusher::PusherType,
        ux::T, uy::T, uz::T,
        ex::T, ey::T, ez::T,
        bx::T, by::T, bz::T,
        qdto2mc::T,
    )::NTuple{3, T} where {T <: AbstractFloat}
    if pusher === PUSHER_VAY
        return vay_push_4vel(ux, uy, uz, ex, ey, ez, bx, by, bz, qdto2mc)
    elseif pusher === PUSHER_HIGUERA_CARY
        return higuera_cary_push_4vel(ux, uy, uz, ex, ey, ez, bx, by, bz, qdto2mc)
    else
        return boris_push_4vel(ux, uy, uz, ex, ey, ez, bx, by, bz, qdto2mc)
    end
end

@inline _draw_vdf_velocity(rng::AbstractRNG, d::AbstractVDF) = SVector{3, Float64}(rand(rng, d))
@inline _draw_vdf_velocity(rng::AbstractRNG, pop::Population) = SVector{3, Float64}(rand(rng, pop.vdf))

function _populate_particles_cells!(
        sp::PicParticles, grid::PICGrid, sample_vel!::SV;
        density_fn::FD = nothing, weight_mod_fn::FW = nothing,
        rng::AbstractRNG = Random.default_rng(), random_pos::Bool = false,
        allow_quiet_start::Bool = false
    ) where {SV, FD, FW}
    grid.is_gpu && return _gpu_populate_particles_cells!(
        sp, grid, sample_vel!, density_fn, weight_mod_fn, rng, random_pos, allow_quiet_start,
    )
    return _populate_particles_cells_typed!(
        sp, grid, sample_vel!, density_fn, weight_mod_fn, rng, random_pos, allow_quiet_start,
        grid.body_shape_eff,
    )
end

@noinline function _populate_particles_cells_typed!(
        sp::PicParticles, grid::PICGrid, sample_vel!::SV,
        density_fn::FD, weight_mod_fn::FW,
        rng::AbstractRNG, random_pos::Bool, allow_quiet_start::Bool,
        bshape::BS,
    )::Int where {SV, FD, FW, BS <: Union{Nothing, AbstractGeoShape}}
    nlev = n_levels(grid)
    ppc = sp.config.ppc
    nx_p = ppc[1]
    ny_p = ppc[2]
    nz_p = grid.is_fake_2d ? 1 : ppc[3]
    npcel = nx_p * ny_p * nz_p
    npcel <= 0 && return 0

    my_rank = Int(AMReX.mpi_rank())
    abs_q_over_m = sp.config.is_neutral ? 1.0 : (abs(sp.charge) / sp.mass)
    use_body = grid.config.use_body
    bcenter = grid.config.body_center
    brad2 = grid.config.body_radius^2
    bblo = grid.body_aabb_lo
    bbhi = grid.body_aabb_hi
    total_ref = Ref(0)

    for lev in 0:(nlev - 1)
        cs = grid.cell_status[lev + 1]
        plo = prob_lo(grid, lev)
        dx = cell_size(grid, lev)
        vol = cell_volume(grid, lev)
        vol_per_part = sp.qom_sign * abs_q_over_m * vol / npcel

        AMReX.each_fab(cs) do mfi, vbx, status_arr
            grid_idx = Int(AMReX.grid_index(mfi))
            tile_idx = Int(AMReX.local_tile_index(mfi))
            rx, ry, rz = AMReX.bounds(vbx)

            px_new = Float64[]
            py_new = Float64[]
            pz_new = Float64[]
            qp_new = Float64[]
            up_new = Float64[]
            vp_new = Float64[]
            wp_new = Float64[]
            idcpu_new = UInt64[]
            sup_new = Int32[]

            for k in rz, j in ry, i in rx
                Bit.is_refined(status_arr[i, j, k, 1]) && continue
                if use_body
                    if bshape === nothing
                        cx0 = plo[1] + i * dx[1] - bcenter[1]
                        cy0 = plo[2] + j * dx[2] - bcenter[2]
                        max_rx = max(abs(cx0), abs(cx0 + dx[1]))
                        max_ry = max(abs(cy0), abs(cy0 + dx[2]))
                        max_rz = if grid.is_fake_2d
                            0.0
                        else
                            cz0 = plo[3] + k * dx[3] - bcenter[3]
                            max(abs(cz0), abs(cz0 + dx[3]))
                        end
                        (max_rx * max_rx + max_ry * max_ry + max_rz * max_rz) < brad2 && continue
                    elseif Bit.is_body(status_arr[i, j, k, 1]) && Bit.is_body_interior(status_arr[i, j, k, 1])
                        continue
                    end
                end

                use_quiet_pair = allow_quiet_start && sp.config.quiet_start && !random_pos && (nx_p % 2 == 0)
                has_pair = false
                skip_pair = false
                ut_cached = (0.0, 0.0, 0.0)
                pos_cached = (0.0, 0.0, 0.0)

                for kk in 0:(nz_p - 1), jj in 0:(ny_p - 1), ii in 0:(nx_p - 1)
                    if use_quiet_pair && has_pair && skip_pair
                        skip_pair = false
                        has_pair = false
                        continue
                    end

                    fx = random_pos ? rand(rng) : 0.5
                    fy = random_pos ? rand(rng) : 0.5
                    fz = grid.is_fake_2d ? 0.5 : (random_pos ? rand(rng) : 0.5)

                    xp = plo[1] + (i + (ii + fx) / nx_p) * dx[1]
                    yp = plo[2] + (j + (jj + fy) / ny_p) * dx[2]
                    zp = grid.is_fake_2d ? 0.0 : (plo[3] + (k + (kk + fz) / nz_p) * dx[3])

                    # Sample density at deterministic subcell center xyz0
                    x0 = plo[1] + (i + (ii + 0.5) / nx_p) * dx[1]
                    y0 = plo[2] + (j + (jj + 0.5) / ny_p) * dx[2]
                    z0 = grid.is_fake_2d ? 0.0 : (plo[3] + (k + (kk + 0.5) / nz_p) * dx[3])

                    if use_quiet_pair
                        if !has_pair
                            # Co-locate the quiet-start pair at the midpoint between ii and ii+1
                            xp = plo[1] + (i + (ii + 1.0) / nx_p) * dx[1]
                            x0 = xp
                            pos_cached = (xp, yp, zp)
                        else
                            xp, yp, zp = pos_cached
                            x0, y0, z0 = pos_cached
                        end
                    end

                    if use_body
                        zb = grid.is_fake_2d ? bcenter[3] : zp
                        if _point_inside_body(xp, yp, zb, bcenter, brad2, bshape, bblo, bbhi, grid.is_fake_2d)
                            if use_quiet_pair && !has_pair
                                skip_pair = true
                                has_pair = true
                            end
                            continue
                        end
                    end

                    rho_val = density_fn === nothing ? sp.config.density : density_fn(x0, y0, z0)
                    rho_val <= 0.0 && continue
                    qp = vol_per_part * rho_val
                    if weight_mod_fn !== nothing
                        qp = weight_mod_fn(xp, yp, zp, qp)
                    end
                    qp == 0.0 && continue

                    vx, vy, vz, has_pair, ut_cached = sample_vel!(xp, yp, zp, has_pair, ut_cached, rng)

                    push!(px_new, xp)
                    push!(py_new, yp)
                    push!(pz_new, zp)
                    push!(qp_new, qp)
                    push!(up_new, vx)
                    push!(vp_new, vy)
                    push!(wp_new, vz)
                    push!(idcpu_new, AMReX.pack_idcpu(sp.next_id, my_rank))
                    push!(sup_new, Int32(sp.species_id))
                    sp.next_id += 1
                end
            end

            n_add = length(idcpu_new)
            if n_add > 0
                old_np = Int(AMReX.tile_num_particles(sp.pc, Int32(lev), Int32(grid_idx), Int32(tile_idx)))
                AMReX.resize_tile!(sp.pc, Int32(lev), Int32(grid_idx), Int32(tile_idx), old_np + n_add)

                sv = AMReX.tile_soa_views(sp.pc, lev, grid_idx, tile_idx, Val(4), Val(1))
                idv = sv.idcpu
                pxv, pyv, pzv = sv.px, sv.py, sv.pz
                qpv, upv, vpv, wpv = sv.real[1], sv.real[2], sv.real[3], sv.real[4]
                supv = sv.int[1]

                @inbounds for idx in 1:n_add
                    dst = old_np + idx
                    idv[dst] = idcpu_new[idx]
                    pxv[dst] = px_new[idx]
                    pyv[dst] = py_new[idx]
                    pzv[dst] = pz_new[idx]
                    qpv[dst] = qp_new[idx]
                    upv[dst] = up_new[idx]
                    vpv[dst] = vp_new[idx]
                    wpv[dst] = wp_new[idx]
                    supv[dst] = sup_new[idx]
                end
                total_ref[] += n_add
            end
        end
    end

    AMReX.redistribute!(sp.pc)
    return total_ref[]
end

"""
    init_particles_maxwellian!(sp::PicParticles, grid::PICGrid;
                               density_fn=nothing, u_bulk_fn=nothing, u_th_fn=nothing,
                               weight_mod_fn=nothing, rng=Random.default_rng(), random_pos::Bool=false)

Populate `sp` across all unrefined cells on all AMR levels.
- `density_fn(x, y, z)` returns mass density `rho` (defaults to `sp.config.density`).
- `u_bulk_fn(x, y, z)` returns `(ux, uy, uz)` (defaults to `sp.config.u_bulk`).
- `u_th_fn(x, y, z)` returns `(uth_x, uth_y, uth_z)` (defaults to `sp.config.u_th`).
- If `sp.config.quiet_start == true`, particles are initialized in opposite-thermal-velocity pairs
  at identical sub-cell positions so initial net thermal momentum is identically zero.
"""
function init_particles_maxwellian!(
        sp::PicParticles, grid::PICGrid;
        density_fn::FD = nothing, u_bulk_fn::FU = nothing, u_th_fn::FT = nothing,
        weight_mod_fn::FW = nothing, rng::AbstractRNG = Random.default_rng(),
        random_pos::Bool = false
    ) where {FD, FU, FT, FW}
    sample_vel! = (xp, yp, zp, has_pair, ut_cached, local_rng) -> begin
        ub = u_bulk_fn === nothing ? sp.config.u_bulk : u_bulk_fn(xp, yp, zp)
        uth = u_th_fn === nothing ? sp.config.u_th : u_th_fn(xp, yp, zp)
        if sp.config.quiet_start
            if !has_pair
                ut = (uth[1] * randn(local_rng), uth[2] * randn(local_rng), uth[3] * randn(local_rng))
                return (ub[1] + ut[1], ub[2] + ut[2], ub[3] + ut[3], true, ut)
            else
                ut = (-ut_cached[1], -ut_cached[2], -ut_cached[3])
                return (ub[1] + ut[1], ub[2] + ut[2], ub[3] + ut[3], false, ut_cached)
            end
        end
        ut = (uth[1] * randn(local_rng), uth[2] * randn(local_rng), uth[3] * randn(local_rng))
        return (ub[1] + ut[1], ub[2] + ut[2], ub[3] + ut[3], has_pair, ut_cached)
    end
    return _populate_particles_cells!(
        sp, grid, sample_vel!;
        density_fn = density_fn, weight_mod_fn = weight_mod_fn,
        rng = rng, random_pos = random_pos, allow_quiet_start = true,
    )
end

"""
    init_particles_vdf!(sp::PicParticles, grid::PICGrid, vdf;
                        density_fn=nothing, u_bulk_fn=nothing, weight_mod_fn=nothing,
                        velocity_scale::Float64=1.0, rng=Random.default_rng(), random_pos::Bool=false)

Populate `sp` across all unrefined cells on all AMR levels by sampling velocities from a
`PlasmaPopulations` distribution (`AbstractVDF`, `Oriented`, or `Population`), or a spatially
varying callable `vdf(x, y, z)`. Drawn velocities are multiplied by `velocity_scale` and
optionally shifted by `u_bulk_fn(xp, yp, zp)`.
"""
function init_particles_vdf!(
        sp::PicParticles, grid::PICGrid, vdf;
        density_fn::FD = nothing, u_bulk_fn::FU = nothing,
        weight_mod_fn::FW = nothing, velocity_scale::Float64 = 1.0,
        rng::AbstractRNG = Random.default_rng(), random_pos::Bool = false
    ) where {FD, FU, FW}
    sample_vel! = (xp, yp, zp, has_pair, ut_cached, local_rng) -> begin
        local_vdf = vdf isa Function ? vdf(xp, yp, zp) : vdf
        v = _draw_vdf_velocity(local_rng, local_vdf)
        vx = velocity_scale * Float64(v[1])
        vy = velocity_scale * Float64(v[2])
        vz = velocity_scale * Float64(v[3])
        if u_bulk_fn !== nothing
            ub = u_bulk_fn(xp, yp, zp)
            vx += ub[1]
            vy += ub[2]
            vz += ub[3]
        end
        return (vx, vy, vz, false, ut_cached)
    end
    return _populate_particles_cells!(
        sp, grid, sample_vel!;
        density_fn = density_fn, weight_mod_fn = weight_mod_fn,
        rng = rng, random_pos = random_pos, allow_quiet_start = false,
    )
end

"""
    save_particles_for_pc!(sp::PicParticles, grid::PICGrid)

Save particle positions, velocities, weights, and IDs across all tiles for predictor-corrector steps,
reusing preallocated `ParticleTileBackup` buffers in `sp.backups`.
"""
function save_particles_for_pc!(sp::PicParticles, grid::PICGrid)
    grid.is_gpu && return _gpu_save_particles_for_pc!(sp, grid)
    empty!(sp.active_backup_keys)
    nlev = n_levels(grid)
    for lev in 0:(nlev - 1)
        AMReX.each_particle_tile(sp.pc, lev) do pti
            gidx = Int(AMReX.grid_index(pti))
            tidx = Int(AMReX.local_tile_index(pti))
            key = (lev, gidx, tidx)
            sv = AMReX.soa_views(pti, Val(4), Val(0))
            np = sv.np
            b = get!(sp.backups, key) do
                ParticleTileBackup(
                    Vector{UInt64}(undef, np),
                    Vector{Float64}(undef, np),
                    Vector{Float64}(undef, np),
                    Vector{Float64}(undef, np),
                    Vector{Float64}(undef, np),
                    Vector{Float64}(undef, np),
                    Vector{Float64}(undef, np),
                    Vector{Float64}(undef, np),
                )
            end
            if length(b.idcpu) != np
                resize!(b.idcpu, np)
                resize!(b.px, np)
                resize!(b.py, np)
                resize!(b.pz, np)
                resize!(b.qp, np)
                resize!(b.up, np)
                resize!(b.vp, np)
                resize!(b.wp, np)
            end
            copyto!(b.idcpu, sv.idcpu)
            copyto!(b.px, sv.px)
            copyto!(b.py, sv.py)
            copyto!(b.pz, sv.pz)
            copyto!(b.qp, sv.real[1])
            copyto!(b.up, sv.real[2])
            copyto!(b.vp, sv.real[3])
            copyto!(b.wp, sv.real[4])
            push!(sp.active_backup_keys, key)
        end
    end
    if !isempty(sp.inject_flux_acc) || !isempty(sp.inject_flux_acc_backup)
        Base.copy!(sp.inject_flux_acc_backup, sp.inject_flux_acc)
    end
    return nothing
end

"""
    restore_particles_from_pc!(sp::PicParticles, grid::PICGrid)

Restore particle state from `sp.backups` before the corrector push.
"""
function restore_particles_from_pc!(sp::PicParticles, grid::PICGrid)
    grid.is_gpu && return _gpu_restore_particles_from_pc!(sp, grid)
    for key in sp.active_backup_keys
        lev, gidx, tidx = key
        b = sp.backups[key]
        np = length(b.idcpu)
        AMReX.resize_tile!(sp.pc, Int32(lev), Int32(gidx), Int32(tidx), np)
        sv = AMReX.tile_soa_views(sp.pc, lev, gidx, tidx, Val(4), Val(0))
        copyto!(sv.idcpu, b.idcpu)
        copyto!(sv.px, b.px)
        copyto!(sv.py, b.py)
        copyto!(sv.pz, b.pz)
        copyto!(sv.real[1], b.qp)
        copyto!(sv.real[2], b.up)
        copyto!(sv.real[3], b.vp)
        copyto!(sv.real[4], b.wp)
    end
    if !isempty(sp.inject_flux_acc) || !isempty(sp.inject_flux_acc_backup)
        Base.copy!(sp.inject_flux_acc, sp.inject_flux_acc_backup)
        AMReX.each_particle_tile(sp.pc, 0) do pti
            gidx = Int(AMReX.grid_index(pti))
            tidx = Int(AMReX.local_tile_index(pti))
            if !((0, gidx, tidx) in sp.active_backup_keys)
                AMReX.resize_tile!(sp.pc, Int32(0), Int32(gidx), Int32(tidx), 0)
            end
        end
    end
    return nothing
end

@inline function _esirkepov_1d(x0_d::T, x1_d::T, plo_d::T, inv_dx_d::T) where {T <: AbstractFloat}
    z0 = zero(T)
    o1 = one(T)
    s0 = (x0_d - plo_d) * inv_dx_d
    s1 = (x1_d - plo_d) * inv_dx_d
    i0 = unsafe_trunc(Int, floor(s0))
    i1 = unsafe_trunc(Int, floor(s1))
    di = i1 - i0
    if abs(di) > 1
        return (false, 0, 0, (z0, z0, z0), (z0, z0, z0))
    end
    b = min(i0, i1)
    nd = 2 + abs(di)
    f0 = s0 - i0
    f1 = s1 - i1
    s0_t = i0 == b ? (o1 - f0, f0, z0) : (z0, o1 - f0, f0)
    s1_t = i1 == b ? (o1 - f1, f1, z0) : (z0, o1 - f1, f1)
    ds_t = (s1_t[1] - s0_t[1], s1_t[2] - s0_t[2], s1_t[3] - s0_t[3])
    return (true, b, nd, s0_t, ds_t)
end

"""
    deposit_esirkepov!(j_arr, x0, x1, q, v_out, plo, inv_dx, dx, inv_dt, inv_vol, is_fake_2d)

Charge-conserving Esirkepov current deposition matching `ParticlesMover.cpp` (zero-allocation).
"""
@inline function deposit_esirkepov!(
        j_arr, x0::NTuple{3, Float64}, x1::NTuple{3, Float64},
        q::Float64, v_out::Float64,
        plo::NTuple{3, Float64}, inv_dx::NTuple{3, Float64}, dx::NTuple{3, Float64},
        inv_dt::Float64, inv_vol::Float64, is_fake_2d::Bool
    )::Bool
    ok1, base1, n1, S0_1, DS_1 = _esirkepov_1d(x0[1], x1[1], plo[1], inv_dx[1])
    ok1 || return false
    ok2, base2, n2, S0_2, DS_2 = _esirkepov_1d(x0[2], x1[2], plo[2], inv_dx[2])
    ok2 || return false

    if is_fake_2d
        coef1 = -q * dx[1] * inv_dt * inv_vol
        @inbounds for ie in 1:n2
            wt = S0_2[ie] + 0.5 * DS_2[ie]
            f_prev = 0.0
            f_cum = 0.0
            idx2 = base2 + ie - 1
            for a in 1:n1
                f_cum += coef1 * DS_1[a] * wt
                j_node = 0.5 * (f_cum + f_prev)
                f_prev = f_cum
                j_node == 0.0 && continue
                j_arr[base1 + a - 1, idx2, 0, 1] += j_node
            end
        end

        coef2 = -q * dx[2] * inv_dt * inv_vol
        @inbounds for jf in 1:n1
            wt = S0_1[jf] + 0.5 * DS_1[jf]
            f_prev = 0.0
            f_cum = 0.0
            idx1 = base1 + jf - 1
            for a in 1:n2
                f_cum += coef2 * DS_2[a] * wt
                j_node = 0.5 * (f_cum + f_prev)
                f_prev = f_cum
                j_node == 0.0 && continue
                j_arr[idx1, base2 + a - 1, 0, 2] += j_node
            end
        end

        coef3 = q * v_out * inv_vol
        @inbounds for a in 1:n1
            s01 = S0_1[a]
            ds1 = DS_1[a]
            idx1 = base1 + a - 1
            for b in 1:n2
                s02 = S0_2[b]
                ds2 = DS_2[b]
                w = s01 * s02 + 0.5 * ds1 * s02 + 0.5 * s01 * ds2 + ds1 * ds2 / 3.0
                w != 0.0 && (j_arr[idx1, base2 + b - 1, 0, 3] += coef3 * w)
            end
        end
        return true
    end

    ok3, base3, n3, S0_3, DS_3 = _esirkepov_1d(x0[3], x1[3], plo[3], inv_dx[3])
    ok3 || return false

    bases = (base1, base2, base3)
    ns = (n1, n2, n3)
    S0 = (S0_1, S0_2, S0_3)
    DS = (DS_1, DS_2, DS_3)

    @inline function transverse(e::Int, f::Int, ie::Int, jf::Int)
        @inbounds begin
            s0e = S0[e][ie]
            s0f = S0[f][jf]
            dse = DS[e][ie]
            dsf = DS[f][jf]
            return s0e * s0f + 0.5 * dse * s0f + 0.5 * s0e * dsf + dse * dsf / 3.0
        end
    end

    @inbounds for d in 1:3
        e = mod1(d + 1, 3)
        f = mod1(d + 2, 3)
        coef = -q * dx[d] * inv_dt * inv_vol
        DS_d = DS[d]
        for ie in 1:ns[e], jf in 1:ns[f]
            wt = transverse(e, f, ie, jf)
            f_prev = 0.0
            f_cum = 0.0
            for a in 1:ns[d]
                f_cum += coef * DS_d[a] * wt
                j_node = 0.5 * (f_cum + f_prev)
                f_prev = f_cum
                if j_node == 0.0
                    continue
                end
                idx1 = d == 1 ? (bases[1] + a - 1) : (e == 1 ? (bases[1] + ie - 1) : (bases[1] + jf - 1))
                idx2 = d == 2 ? (bases[2] + a - 1) : (e == 2 ? (bases[2] + ie - 1) : (bases[2] + jf - 1))
                idx3 = d == 3 ? (bases[3] + a - 1) : (e == 3 ? (bases[3] + ie - 1) : (bases[3] + jf - 1))
                j_arr[idx1, idx2, idx3, d] += j_node
            end
        end
    end
    return true
end

@inline function _shift_bspline_weights(w::NTuple{M, AbstractFloat}, shifted::Bool) where {M}
    z0 = zero(eltype(w))
    return ntuple(Val(M + 1)) do idx
        @inbounds if !shifted
            idx <= M ? w[idx] : z0
        else
            idx == 1 ? z0 : w[idx - 1]
        end
    end
end

@inline function _esirkepov_1d_bspline(
        x0_d::T, x1_d::T, plo_d::T, inv_dx_d::T, ::Val{Order},
    ) where {T <: AbstractFloat, Order}
    s0 = (x0_d - plo_d) * inv_dx_d
    s1 = (x1_d - plo_d) * inv_dx_d
    b0, w0 = bspline_weights_1d(s0, Val(Order))
    b1, w1 = bspline_weights_1d(s1, Val(Order))
    db = b1 - b0
    if abs(db) > 1
        z0 = zero(T)
        z = ntuple(_ -> z0, Val(Order + 2))
        return (false, 0, 0, z, z)
    end
    b = min(b0, b1)
    nd = (Order + 1) + abs(db)
    s0_t = _shift_bspline_weights(w0, b0 > b)
    s1_t = _shift_bspline_weights(w1, b1 > b)
    ds_t = s1_t .- s0_t
    return (true, b, nd, s0_t, ds_t)
end

"""
    deposit_esirkepov!(j_arr, x0, x1, q, v_out, plo, inv_dx, dx, inv_dt, inv_vol, is_fake_2d, ::Val{Order})

Charge-conserving Esirkepov current deposition for B-spline order `Order` (`Val(1)` CIC,
`Val(2)` TSC, `Val(3)` PCS). Zero heap allocations.
"""
@inline function deposit_esirkepov!(
        j_arr, x0::NTuple{3, Float64}, x1::NTuple{3, Float64},
        q::Float64, v_out::Float64,
        plo::NTuple{3, Float64}, inv_dx::NTuple{3, Float64}, dx::NTuple{3, Float64},
        inv_dt::Float64, inv_vol::Float64, is_fake_2d::Bool, ::Val{1}
    )::Bool
    return deposit_esirkepov!(j_arr, x0, x1, q, v_out, plo, inv_dx, dx, inv_dt, inv_vol, is_fake_2d)
end

@inline function deposit_esirkepov!(
        j_arr, x0::NTuple{3, Float64}, x1::NTuple{3, Float64},
        q::Float64, v_out::Float64,
        plo::NTuple{3, Float64}, inv_dx::NTuple{3, Float64}, dx::NTuple{3, Float64},
        inv_dt::Float64, inv_vol::Float64, is_fake_2d::Bool, ::Val{Order}
    )::Bool where {Order}
    ok1, base1, n1, S0_1, DS_1 = _esirkepov_1d_bspline(x0[1], x1[1], plo[1], inv_dx[1], Val(Order))
    ok1 || return false
    ok2, base2, n2, S0_2, DS_2 = _esirkepov_1d_bspline(x0[2], x1[2], plo[2], inv_dx[2], Val(Order))
    ok2 || return false

    if is_fake_2d
        coef1 = -q * dx[1] * inv_dt * inv_vol
        @inbounds for ie in 1:n2
            wt = S0_2[ie] + 0.5 * DS_2[ie]
            f_prev = 0.0
            f_cum = 0.0
            idx2 = base2 + ie - 1
            for a in 1:n1
                f_cum += coef1 * DS_1[a] * wt
                j_node = 0.5 * (f_cum + f_prev)
                f_prev = f_cum
                j_node == 0.0 && continue
                j_arr[base1 + a - 1, idx2, 0, 1] += j_node
            end
        end

        coef2 = -q * dx[2] * inv_dt * inv_vol
        @inbounds for jf in 1:n1
            wt = S0_1[jf] + 0.5 * DS_1[jf]
            f_prev = 0.0
            f_cum = 0.0
            idx1 = base1 + jf - 1
            for a in 1:n2
                f_cum += coef2 * DS_2[a] * wt
                j_node = 0.5 * (f_cum + f_prev)
                f_prev = f_cum
                j_node == 0.0 && continue
                j_arr[idx1, base2 + a - 1, 0, 2] += j_node
            end
        end

        coef3 = q * v_out * inv_vol
        @inbounds for a in 1:n1
            s01 = S0_1[a]
            ds1 = DS_1[a]
            idx1 = base1 + a - 1
            for b in 1:n2
                s02 = S0_2[b]
                ds2 = DS_2[b]
                w = s01 * s02 + 0.5 * ds1 * s02 + 0.5 * s01 * ds2 + ds1 * ds2 / 3.0
                w != 0.0 && (j_arr[idx1, base2 + b - 1, 0, 3] += coef3 * w)
            end
        end
        return true
    end

    ok3, base3, n3, S0_3, DS_3 = _esirkepov_1d_bspline(x0[3], x1[3], plo[3], inv_dx[3], Val(Order))
    ok3 || return false

    bases = (base1, base2, base3)
    ns = (n1, n2, n3)
    S0 = (S0_1, S0_2, S0_3)
    DS = (DS_1, DS_2, DS_3)

    @inline function transverse_ho(e::Int, f::Int, ie::Int, jf::Int)
        @inbounds begin
            s0e = S0[e][ie]
            s0f = S0[f][jf]
            dse = DS[e][ie]
            dsf = DS[f][jf]
            return s0e * s0f + 0.5 * dse * s0f + 0.5 * s0e * dsf + dse * dsf / 3.0
        end
    end

    @inbounds for d in 1:3
        e = mod1(d + 1, 3)
        f = mod1(d + 2, 3)
        coef = -q * dx[d] * inv_dt * inv_vol
        DS_d = DS[d]
        for ie in 1:ns[e], jf in 1:ns[f]
            wt = transverse_ho(e, f, ie, jf)
            f_prev = 0.0
            f_cum = 0.0
            for a in 1:ns[d]
                f_cum += coef * DS_d[a] * wt
                j_node = 0.5 * (f_cum + f_prev)
                f_prev = f_cum
                if j_node == 0.0
                    continue
                end
                idx1 = d == 1 ? (bases[1] + a - 1) : (e == 1 ? (bases[1] + ie - 1) : (bases[1] + jf - 1))
                idx2 = d == 2 ? (bases[2] + a - 1) : (e == 2 ? (bases[2] + ie - 1) : (bases[2] + jf - 1))
                idx3 = d == 3 ? (bases[3] + a - 1) : (e == 3 ? (bases[3] + ie - 1) : (bases[3] + jf - 1))
                j_arr[idx1, idx2, idx3, d] += j_node
            end
        end
    end
    return true
end

# ---------------------------------------------------------------------------
# Segment-Split Nodal Esirkepov Deposition & Exact Adjoint Electric-Field Gather
# ---------------------------------------------------------------------------

@inline function _single_cell_transverse_weights(f0::T, f1::T, g0::T, g1::T) where {T <: AbstractFloat}
    # 2x2 Esirkepov transverse integral weights W_{a,b} for a,b in {0,1} inside a single cell:
    # W_{a,b} = S0_e[a]*S0_f[b] + 0.5*dS_e[a]*S0_f[b] + 0.5*S0_e[a]*dS_f[b] + dS_e[a]*dS_f[b]/3
    o1 = one(T)
    half = T(0.5)
    inv3 = one(T) / T(3)
    s0e0 = o1 - f0
    s0e1 = f0
    dse0 = f0 - f1
    dse1 = -dse0

    s0f0 = o1 - g0
    s0f1 = g0
    dsf0 = g0 - g1
    dsf1 = -dsf0

    w00 = s0e0 * s0f0 + half * (dse0 * s0f0 + s0e0 * dsf0) + (dse0 * dsf0) * inv3
    w10 = s0e1 * s0f0 + half * (dse1 * s0f0 + s0e1 * dsf0) + (dse1 * dsf0) * inv3
    w01 = s0e0 * s0f1 + half * (dse0 * s0f1 + s0e0 * dsf1) + (dse0 * dsf1) * inv3
    w11 = s0e1 * s0f1 + half * (dse1 * s0f1 + s0e1 * dsf1) + (dse1 * dsf1) * inv3
    return (w00, w10, w01, w11)
end

@inline function _gather_esirkepov_single_cell(
        E_arr, i0::Int, j0::Int, k0::Int,
        f0x::T, f1x::T,
        f0y::T, f1y::T,
        f0z::T, f1z::T,
        is_fake_2d::Bool,
    )::NTuple{3, T} where {T <: AbstractFloat}
    o1 = one(T)
    half = T(0.5)
    @inbounds if is_fake_2d
        # Along x: 0.5 on x-nodes, midpoint linear weight on y-nodes
        fmy = half * (f0y + f1y)
        wy0 = o1 - fmy
        wy1 = fmy
        ex = half * (
            wy0 * (E_arr[i0, j0, 0, 1] + E_arr[i0 + 1, j0, 0, 1]) +
                wy1 * (E_arr[i0, j0 + 1, 0, 1] + E_arr[i0 + 1, j0 + 1, 0, 1])
        )
        # Along y: 0.5 on y-nodes, midpoint linear weight on x-nodes
        fmx = half * (f0x + f1x)
        wx0 = o1 - fmx
        wx1 = fmx
        ey = half * (
            wx0 * (E_arr[i0, j0, 0, 2] + E_arr[i0, j0 + 1, 0, 2]) +
                wx1 * (E_arr[i0 + 1, j0, 0, 2] + E_arr[i0 + 1, j0 + 1, 0, 2])
        )
        # Out-of-plane z: exact 2D Esirkepov transverse weight W_{a,b}^{(1,2)} (no 0.5 factor)
        w00, w10, w01, w11 = _single_cell_transverse_weights(f0x, f1x, f0y, f1y)
        ez = w00 * E_arr[i0, j0, 0, 3] +
            w10 * E_arr[i0 + 1, j0, 0, 3] +
            w01 * E_arr[i0, j0 + 1, 0, 3] +
            w11 * E_arr[i0 + 1, j0 + 1, 0, 3]
        return (ex, ey, ez)
    else
        # 3D: for each d, 0.5 along d and W^{(e,f)} transversely
        wyz00, wyz10, wyz01, wyz11 = _single_cell_transverse_weights(f0y, f1y, f0z, f1z)
        ex = half * (
            wyz00 * (E_arr[i0, j0, k0, 1] + E_arr[i0 + 1, j0, k0, 1]) +
                wyz10 * (E_arr[i0, j0 + 1, k0, 1] + E_arr[i0 + 1, j0 + 1, k0, 1]) +
                wyz01 * (E_arr[i0, j0, k0 + 1, 1] + E_arr[i0 + 1, j0, k0 + 1, 1]) +
                wyz11 * (E_arr[i0, j0 + 1, k0 + 1, 1] + E_arr[i0 + 1, j0 + 1, k0 + 1, 1])
        )
        wzx00, wzx10, wzx01, wzx11 = _single_cell_transverse_weights(f0z, f1z, f0x, f1x)
        ey = half * (
            wzx00 * (E_arr[i0, j0, k0, 2] + E_arr[i0, j0 + 1, k0, 2]) +
                wzx10 * (E_arr[i0, j0, k0 + 1, 2] + E_arr[i0, j0 + 1, k0 + 1, 2]) +
                wzx01 * (E_arr[i0 + 1, j0, k0, 2] + E_arr[i0 + 1, j0 + 1, k0, 2]) +
                wzx11 * (E_arr[i0 + 1, j0, k0 + 1, 2] + E_arr[i0 + 1, j0 + 1, k0 + 1, 2])
        )
        wxy00, wxy10, wxy01, wxy11 = _single_cell_transverse_weights(f0x, f1x, f0y, f1y)
        ez = half * (
            wxy00 * (E_arr[i0, j0, k0, 3] + E_arr[i0, j0, k0 + 1, 3]) +
                wxy10 * (E_arr[i0 + 1, j0, k0, 3] + E_arr[i0 + 1, j0, k0 + 1, 3]) +
                wxy01 * (E_arr[i0, j0 + 1, k0, 3] + E_arr[i0, j0 + 1, k0 + 1, 3]) +
                wxy11 * (E_arr[i0 + 1, j0 + 1, k0, 3] + E_arr[i0 + 1, j0 + 1, k0 + 1, 3])
        )
        return (ex, ey, ez)
    end
end

@inline function _deposit_esirkepov_single_cell!(
        j_arr, i0::Int, j0::Int, k0::Int,
        f0x::Float64, f1x::Float64,
        f0y::Float64, f1y::Float64,
        f0z::Float64, f1z::Float64,
        q::Float64, vx::Float64, vy::Float64, vz::Float64,
        seg_weight::Float64, inv_vol::Float64, is_fake_2d::Bool
    )
    # Exact nodal Esirkepov current for a single-cell straight segment covering fraction `seg_weight`
    # of the full timestep: j_node_d = 0.5 * q * v_d * seg_weight * inv_vol * W_transverse.
    # Note: (f1d - f0d) * dx_d / dt = v_d * seg_weight identically!
    c_base = q * seg_weight * inv_vol
    @inbounds if is_fake_2d
        cx = 0.5 * c_base * vx
        if cx != 0.0
            fmy = 0.5 * (f0y + f1y)
            wy0 = cx * (1.0 - fmy)
            wy1 = cx * fmy
            j_arr[i0, j0, 0, 1] += wy0
            j_arr[i0 + 1, j0, 0, 1] += wy0
            j_arr[i0, j0 + 1, 0, 1] += wy1
            j_arr[i0 + 1, j0 + 1, 0, 1] += wy1
        end
        cy = 0.5 * c_base * vy
        if cy != 0.0
            fmx = 0.5 * (f0x + f1x)
            wx0 = cy * (1.0 - fmx)
            wx1 = cy * fmx
            j_arr[i0, j0, 0, 2] += wx0
            j_arr[i0, j0 + 1, 0, 2] += wx0
            j_arr[i0 + 1, j0, 0, 2] += wx1
            j_arr[i0 + 1, j0 + 1, 0, 2] += wx1
        end
        cz = c_base * vz
        if cz != 0.0
            w00, w10, w01, w11 = _single_cell_transverse_weights(f0x, f1x, f0y, f1y)
            j_arr[i0, j0, 0, 3] += cz * w00
            j_arr[i0 + 1, j0, 0, 3] += cz * w10
            j_arr[i0, j0 + 1, 0, 3] += cz * w01
            j_arr[i0 + 1, j0 + 1, 0, 3] += cz * w11
        end
    else
        cx = 0.5 * c_base * vx
        if cx != 0.0
            wyz00, wyz10, wyz01, wyz11 = _single_cell_transverse_weights(f0y, f1y, f0z, f1z)
            j_arr[i0, j0, k0, 1] += cx * wyz00
            j_arr[i0 + 1, j0, k0, 1] += cx * wyz00
            j_arr[i0, j0 + 1, k0, 1] += cx * wyz10
            j_arr[i0 + 1, j0 + 1, k0, 1] += cx * wyz10
            j_arr[i0, j0, k0 + 1, 1] += cx * wyz01
            j_arr[i0 + 1, j0, k0 + 1, 1] += cx * wyz01
            j_arr[i0, j0 + 1, k0 + 1, 1] += cx * wyz11
            j_arr[i0 + 1, j0 + 1, k0 + 1, 1] += cx * wyz11
        end
        cy = 0.5 * c_base * vy
        if cy != 0.0
            wzx00, wzx10, wzx01, wzx11 = _single_cell_transverse_weights(f0z, f1z, f0x, f1x)
            j_arr[i0, j0, k0, 2] += cy * wzx00
            j_arr[i0, j0 + 1, k0, 2] += cy * wzx00
            j_arr[i0, j0, k0 + 1, 2] += cy * wzx10
            j_arr[i0, j0 + 1, k0 + 1, 2] += cy * wzx10
            j_arr[i0 + 1, j0, k0, 2] += cy * wzx01
            j_arr[i0 + 1, j0 + 1, k0, 2] += cy * wzx01
            j_arr[i0 + 1, j0, k0 + 1, 2] += cy * wzx11
            j_arr[i0 + 1, j0 + 1, k0 + 1, 2] += cy * wzx11
        end
        cz = 0.5 * c_base * vz
        if cz != 0.0
            wxy00, wxy10, wxy01, wxy11 = _single_cell_transverse_weights(f0x, f1x, f0y, f1y)
            j_arr[i0, j0, k0, 3] += cz * wxy00
            j_arr[i0, j0, k0 + 1, 3] += cz * wxy00
            j_arr[i0 + 1, j0, k0, 3] += cz * wxy10
            j_arr[i0 + 1, j0, k0 + 1, 3] += cz * wxy10
            j_arr[i0, j0 + 1, k0, 3] += cz * wxy01
            j_arr[i0, j0 + 1, k0 + 1, 3] += cz * wxy01
            j_arr[i0 + 1, j0 + 1, k0, 3] += cz * wxy11
            j_arr[i0 + 1, j0 + 1, k0 + 1, 3] += cz * wxy11
        end
    end
    return nothing
end

@inline function _next_cell_crossing_tau(s0::T, ds::T, ic::Int)::T where {T <: AbstractFloat}
    eps_ds = T === Float64 ? 1.0e-15 : T(1.0e-7)
    if ds > eps_ds
        return (ic + one(T) - s0) / ds
    elseif ds < -eps_ds
        return (ic - s0) / ds
    else
        return T(2)
    end
end

"""
    gather_esirkepov_adjoint(E_arr, x0, x1, plo, inv_dx, is_fake_2d) -> NTuple{3, T}

Compute the exact discrete adjoint of segment-split nodal Esirkepov current deposition
along the straight particle segment `x0 -> x1`. Splits at every cell-face crossing so that
each sub-segment lies within a single cell.
"""
@inline function gather_esirkepov_adjoint(
        E_arr, x0::NTuple{3, T}, x1::NTuple{3, T},
        plo::NTuple{3, T}, inv_dx::NTuple{3, T}, is_fake_2d::Bool,
    )::NTuple{3, T} where {T <: AbstractFloat}
    z0 = zero(T)
    o1 = one(T)
    eps_t1 = T === Float64 ? 1.0e-15 : T(1.0e-7)
    eps_t2 = T === Float64 ? 1.0e-14 : T(1.0e-6)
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

    # Fast path: single-cell segment (avoids ray-marching loop for most substeps)
    if ix == ix1 && iy == iy1 && iz == iz1
        return _gather_esirkepov_single_cell(
            E_arr, ix, iy, iz,
            sx0 - ix, sx1 - ix,
            sy0 - iy, sy1 - iy,
            is_fake_2d ? z0 : (sz0 - iz), is_fake_2d ? z0 : (sz1 - iz),
            is_fake_2d,
        )
    end

    dsx = sx1 - sx0
    dsy = sy1 - sy0
    dsz = is_fake_2d ? z0 : (sz1 - sz0)

    # Handle exact boundary start moving in negative direction
    if dsx < z0 && sx0 == ix
        ix -= 1
    end
    if dsy < z0 && sy0 == iy
        iy -= 1
    end
    if !is_fake_2d && dsz < z0 && sz0 == iz
        iz -= 1
    end

    ex_acc = z0
    ey_acc = z0
    ez_acc = z0
    tau = z0

    for _ in 1:64
        tx = _next_cell_crossing_tau(sx0, dsx, ix)
        ty = _next_cell_crossing_tau(sy0, dsy, iy)
        tz = is_fake_2d ? T(2) : _next_cell_crossing_tau(sz0, dsz, iz)

        t_next = min(o1, min(tx, min(ty, tz)))
        dtau = t_next - tau
        if dtau > z0
            f0x = clamp(sx0 + tau * dsx - ix, z0, o1)
            f1x = clamp(sx0 + t_next * dsx - ix, z0, o1)
            f0y = clamp(sy0 + tau * dsy - iy, z0, o1)
            f1y = clamp(sy0 + t_next * dsy - iy, z0, o1)
            f0z = is_fake_2d ? z0 : clamp(sz0 + tau * dsz - iz, z0, o1)
            f1z = is_fake_2d ? z0 : clamp(sz0 + t_next * dsz - iz, z0, o1)

            ex_s, ey_s, ez_s = _gather_esirkepov_single_cell(
                E_arr, ix, iy, iz, f0x, f1x, f0y, f1y, f0z, f1z, is_fake_2d,
            )
            ex_acc += dtau * ex_s
            ey_acc += dtau * ey_s
            ez_acc += dtau * ez_s
        end

        if t_next >= o1 - eps_t1
            break
        end
        tau = t_next
        if tx <= t_next + eps_t2
            ix += dsx > z0 ? 1 : -1
        end
        if ty <= t_next + eps_t2
            iy += dsy > z0 ? 1 : -1
        end
        if !is_fake_2d && tz <= t_next + eps_t2
            iz += dsz > z0 ? 1 : -1
        end
    end

    return (ex_acc, ey_acc, ez_acc)
end

"""
    deposit_esirkepov_split!(j_arr, x0, x1, q, vx, vy, vz, dt_frac, plo, inv_dx, inv_vol, is_fake_2d)

Segment-split nodal Esirkepov current deposition along the straight particle segment `x0 -> x1`
covering fraction `dt_frac = dt_sub / dt` of the full timestep. Exact discrete adjoint of
[`gather_esirkepov_adjoint`](@ref) and satisfies exact nodal discrete continuity for arbitrary
cell crossings.
"""
@inline function deposit_esirkepov_split!(
        j_arr, x0::NTuple{3, Float64}, x1::NTuple{3, Float64},
        q::Float64, vx::Float64, vy::Float64, vz::Float64,
        dt_frac::Float64,
        plo::NTuple{3, Float64}, inv_dx::NTuple{3, Float64},
        inv_vol::Float64, is_fake_2d::Bool
    )
    sx0 = (x0[1] - plo[1]) * inv_dx[1]
    sy0 = (x0[2] - plo[2]) * inv_dx[2]
    sz0 = is_fake_2d ? 0.0 : (x0[3] - plo[3]) * inv_dx[3]

    sx1 = (x1[1] - plo[1]) * inv_dx[1]
    sy1 = (x1[2] - plo[2]) * inv_dx[2]
    sz1 = is_fake_2d ? 0.0 : (x1[3] - plo[3]) * inv_dx[3]

    ix = unsafe_trunc(Int, floor(sx0))
    iy = unsafe_trunc(Int, floor(sy0))
    iz = is_fake_2d ? 0 : unsafe_trunc(Int, floor(sz0))

    ix1 = unsafe_trunc(Int, floor(sx1))
    iy1 = unsafe_trunc(Int, floor(sy1))
    iz1 = is_fake_2d ? 0 : unsafe_trunc(Int, floor(sz1))

    # Fast path: single-cell segment
    if ix == ix1 && iy == iy1 && iz == iz1
        _deposit_esirkepov_single_cell!(
            j_arr, ix, iy, iz,
            sx0 - ix, sx1 - ix,
            sy0 - iy, sy1 - iy,
            is_fake_2d ? 0.0 : (sz0 - iz), is_fake_2d ? 0.0 : (sz1 - iz),
            q, vx, vy, vz, dt_frac, inv_vol, is_fake_2d
        )
        return nothing
    end

    dsx = sx1 - sx0
    dsy = sy1 - sy0
    dsz = is_fake_2d ? 0.0 : (sz1 - sz0)

    if dsx < 0.0 && sx0 == ix
        ix -= 1
    end
    if dsy < 0.0 && sy0 == iy
        iy -= 1
    end
    if !is_fake_2d && dsz < 0.0 && sz0 == iz
        iz -= 1
    end

    tau = 0.0
    for _ in 1:64
        tx = _next_cell_crossing_tau(sx0, dsx, ix)
        ty = _next_cell_crossing_tau(sy0, dsy, iy)
        tz = is_fake_2d ? 2.0 : _next_cell_crossing_tau(sz0, dsz, iz)

        t_next = min(1.0, min(tx, min(ty, tz)))
        dtau = t_next - tau
        if dtau > 0.0
            f0x = clamp(sx0 + tau * dsx - ix, 0.0, 1.0)
            f1x = clamp(sx0 + t_next * dsx - ix, 0.0, 1.0)
            f0y = clamp(sy0 + tau * dsy - iy, 0.0, 1.0)
            f1y = clamp(sy0 + t_next * dsy - iy, 0.0, 1.0)
            f0z = is_fake_2d ? 0.0 : clamp(sz0 + tau * dsz - iz, 0.0, 1.0)
            f1z = is_fake_2d ? 0.0 : clamp(sz0 + t_next * dsz - iz, 0.0, 1.0)

            _deposit_esirkepov_single_cell!(
                j_arr, ix, iy, iz, f0x, f1x, f0y, f1y, f0z, f1z,
                q, vx, vy, vz, dt_frac * dtau, inv_vol, is_fake_2d
            )
        end

        if t_next >= 1.0 - 1.0e-15
            break
        end
        tau = t_next
        if tx <= t_next + 1.0e-14
            ix += dsx > 0.0 ? 1 : -1
        end
        if ty <= t_next + 1.0e-14
            iy += dsy > 0.0 ? 1 : -1
        end
        if !is_fake_2d && tz <= t_next + 1.0e-14
            iz += dsz > 0.0 ? 1 : -1
        end
    end
    return nothing
end

"""
    push_particles!(sp::PicParticles, grid::PICGrid,
                    node_E::Vector{AMReX.JlMultiFab}, node_B::Vector{AMReX.JlMultiFab},
                    dt::Float64; dt_next::Float64=dt, push_stage::Int=0,
                    pbc::ParticleBCConfig=ParticleBCConfig(),
                    current_mf=nothing, trial_only::Bool=false,
                    relativistic::Bool=false, pusher::PusherType=PUSHER_BORIS,
                    shape_order::Int=1)

Advance particle velocities and positions via the selected pusher (`PUSHER_BORIS`, `PUSHER_VAY`,
or `PUSHER_HIGUERA_CARY`) and B-spline shape order (`1`: CIC, `2`: TSC, `3`: PCS).
- `push_stage == 0`: leapfrog (`x^{n+1} = x^n + v^{n+1/2} * dt_loc`, gather at `x^n`).
- `push_stage == 1`: predictor-corrector (`x^{n+1} = x^n + 0.5*(v^n + v^{n+1}) * dt_loc`, gather at `x^n`).
- `push_stage == 2`: implicit midpoint (`x^{n+1} = x^n + 0.5*(v^n + v^{n+1}) * dt_loc`, gather at `x^n + 0.5*v^n*dt`).
- `relativistic = true`: stores proper 4-velocity `u = γ v` (`c = 1`), advances `u` via [`push_velocity_4vel`](@ref),
  and moves positions with `v = u / sqrt(1 + |u|²)`.
- With `current_mf`, the charge-conserving Esirkepov current of the move is deposited
  (summed across ranks/periodic images); `trial_only = true` deposits without moving.
"""
@inline function _apply_particle_body_bc(
        x::FT, y::FT, z::FT, u::FT, v::FT, w::FT,
        bcenter::NTuple{3, FT}, body_radius::FT, brad2::FT,
        absorb::Bool, is_fake_2d::Bool,
    ) where {FT <: AbstractFloat}
    z0 = zero(FT)
    one_t = one(FT)
    two = FT(2)
    zb = is_fake_2d ? bcenter[3] : z
    rx = x - bcenter[1]
    ry = y - bcenter[2]
    rz = zb - bcenter[3]
    r2 = rx * rx + ry * ry + rz * rz
    if r2 >= brad2
        return (false, x, y, z, u, v, w)
    elseif absorb
        return (true, x, y, z, u, v, w)
    end
    r = sqrt(r2)
    if r > FT(1.0e-15)
        inv_r = one_t / r
        nx = rx * inv_r
        ny = ry * inv_r
        nz = is_fake_2d ? z0 : rz * inv_r
        eps_r = FT === Float32 ? FT(1.0e-5) : FT(1.0e-12)
        rad = max(two * body_radius - r, body_radius * (one_t + eps_r))
    else
        nx = one_t
        ny = z0
        nz = z0
        rad = body_radius * FT(1.0001)
    end
    vn = u * nx + v * ny + w * nz
    if vn < z0
        u -= two * vn * nx
        v -= two * vn * ny
        w -= two * vn * nz
    end
    x_out = bcenter[1] + rad * nx
    y_out = bcenter[2] + rad * ny
    z_out = is_fake_2d ? z : (bcenter[3] + rad * nz)
    return (false, x_out, y_out, z_out, u, v, w)
end

@inline function _apply_particle_body_bc(
        x::FT, y::FT, z::FT, u::FT, v::FT, w::FT,
        bcenter::NTuple{3, FT}, body_radius::FT, brad2::FT,
        ::Nothing, ::NTuple{3, FT}, ::NTuple{3, FT}, ::FT,
        absorb::Bool, is_fake_2d::Bool,
    ) where {FT <: AbstractFloat}
    return _apply_particle_body_bc(
        x, y, z, u, v, w, bcenter, body_radius, brad2, absorb, is_fake_2d,
    )
end

@inline function _apply_particle_body_bc(
        x::FT, y::FT, z::FT, u::FT, v::FT, w::FT,
        bcenter::NTuple{3, FT}, ::FT, brad2::FT,
        bshape::BS, bblo::NTuple{3, FT}, bbhi::NTuple{3, FT}, dx_min::FT,
        absorb::Bool, is_fake_2d::Bool,
    ) where {FT <: AbstractFloat, BS <: AbstractGeoShape}
    if !_point_inside_body(x, y, z, bcenter, brad2, bshape, bblo, bbhi, is_fake_2d)
        return (false, x, y, z, u, v, w)
    elseif absorb
        return (true, x, y, z, u, v, w)
    end
    xn, yn, zn, un, vn, wn = _reflect_at_body_shape(
        x, y, z, u, v, w, bshape, bblo, bbhi, dx_min, is_fake_2d,
    )
    return (false, xn, yn, zn, un, vn, wn)
end

@inline function _push_particles_tile!(
        E_arr, B_arr, j_arr, has_current::Bool,
        idv, pxv, pyv, pzv, qpv, upv, vpv, wpv, np::Int,
        plo::NTuple{3, Float64}, phi::NTuple{3, Float64},
        dx::NTuple{3, Float64}, inv_dx::NTuple{3, Float64}, inv_vol::Float64,
        dt::Float64, dt_loc::Float64, inv_dt::Float64, qdto2mc::Float64, q_factor::Float64,
        push_stage::Int, is_neutral::Bool, is_fake_2d::Bool, is_per::NTuple{3, Bool},
        use_body::Bool, bcenter::NTuple{3, Float64}, body_radius::Float64, brad2::Float64,
        bshape::BS, bblo::NTuple{3, Float64}, bbhi::NTuple{3, Float64}, dx_min::Float64,
        pbc::ParticleBCConfig, trial_only::Bool, relativistic::Bool,
        pusher::PusherType, shape_val::Val{Order}, defer_body_bc::Bool = false
    ) where {Order, BS <: Union{Nothing, AbstractGeoShape}}
    @inbounds for p in 1:np
        if !AMReX.is_valid_idcpu(idv[p])
            continue
        end

        xp = pxv[p]
        yp = pyv[p]
        zp = is_fake_2d ? 0.0 : pzv[p]
        u_start = upv[p]
        v_start = vpv[p]
        w_start = wpv[p]

        if is_neutral
            if !trial_only
                if relativistic
                    inv_g0 = 1.0 / sqrt(1.0 + u_start * u_start + v_start * v_start + w_start * w_start)
                    pxv[p] = xp + (u_start * inv_g0) * dt
                    pyv[p] = yp + (v_start * inv_g0) * dt
                    if !is_fake_2d
                        pzv[p] = zp + (w_start * inv_g0) * dt
                    end
                else
                    pxv[p] = xp + u_start * dt
                    pyv[p] = yp + v_start * dt
                    if !is_fake_2d
                        pzv[p] = zp + w_start * dt
                    end
                end
                apply_particle_domain_bc!(
                    pxv, pyv, pzv, upv, vpv, wpv, idv, p,
                    plo, phi, is_per, pbc, is_fake_2d
                )
            end
            continue
        end

        if relativistic
            inv_g0 = 1.0 / sqrt(1.0 + u_start * u_start + v_start * v_start + w_start * w_start)
            vx0 = u_start * inv_g0
            vy0 = v_start * inv_g0
            vz0 = w_start * inv_g0

            x_eval = push_stage == 2 ? (xp + 0.5 * vx0 * dt) : xp
            y_eval = push_stage == 2 ? (yp + 0.5 * vy0 * dt) : yp
            z_eval = (!is_fake_2d && push_stage == 2) ? (zp + 0.5 * vz0 * dt) : zp

            ex, ey, ez = interpolate_node_vector_bspline(E_arr, x_eval, y_eval, z_eval, plo, inv_dx, is_fake_2d, shape_val)
            bx, by, bz = interpolate_node_vector_bspline(B_arr, x_eval, y_eval, z_eval, plo, inv_dx, is_fake_2d, shape_val)

            unp1, vnp1, wnp1 = push_velocity_4vel(
                pusher, u_start, v_start, w_start, ex, ey, ez, bx, by, bz, qdto2mc
            )
            inv_g1 = 1.0 / sqrt(1.0 + unp1 * unp1 + vnp1 * vnp1 + wnp1 * wnp1)
            vx1 = unp1 * inv_g1
            vy1 = vnp1 * inv_g1
            vz1 = wnp1 * inv_g1

            u_drift = push_stage > 0 ? 0.5 * (vx0 + vx1) : vx1
            v_drift = push_stage > 0 ? 0.5 * (vy0 + vy1) : vy1
            w_drift = push_stage > 0 ? 0.5 * (vz0 + vz1) : vz1
        else
            x_eval = push_stage == 2 ? (xp + 0.5 * u_start * dt) : xp
            y_eval = push_stage == 2 ? (yp + 0.5 * v_start * dt) : yp
            z_eval = (!is_fake_2d && push_stage == 2) ? (zp + 0.5 * w_start * dt) : zp

            ex, ey, ez = interpolate_node_vector_bspline(E_arr, x_eval, y_eval, z_eval, plo, inv_dx, is_fake_2d, shape_val)
            bx, by, bz = interpolate_node_vector_bspline(B_arr, x_eval, y_eval, z_eval, plo, inv_dx, is_fake_2d, shape_val)

            unp1, vnp1, wnp1 = boris_push_nonrelativistic(
                u_start, v_start, w_start, ex, ey, ez, bx, by, bz, qdto2mc
            )

            u_drift = push_stage > 0 ? 0.5 * (u_start + unp1) : unp1
            v_drift = push_stage > 0 ? 0.5 * (v_start + vnp1) : vnp1
            w_drift = push_stage > 0 ? 0.5 * (w_start + wnp1) : wnp1
        end

        x_new = xp + u_drift * dt_loc
        y_new = yp + v_drift * dt_loc
        z_new = is_fake_2d ? 0.0 : (zp + w_drift * dt_loc)

        if has_current
            deposit_esirkepov!(
                j_arr, (xp, yp, zp), (x_new, y_new, z_new),
                q_factor * qpv[p], w_drift * dt_loc * inv_dt,
                plo, inv_dx, dx, inv_dt, inv_vol, is_fake_2d, shape_val
            )
        end

        if trial_only
            continue
        end

        upv[p] = unp1
        vpv[p] = vnp1
        wpv[p] = wnp1
        pxv[p] = x_new
        pyv[p] = y_new
        if !is_fake_2d
            pzv[p] = z_new
        end

        if use_body && !(defer_body_bc && !is_neutral)
            absorbed_b, xb, yb, zb, ub, vb, wb = _apply_particle_body_bc(
                x_new, y_new, z_new, unp1, vnp1, wnp1,
                bcenter, body_radius, brad2, bshape, bblo, bbhi, dx_min,
                _body_pbc_absorbs(pbc), is_fake_2d,
            )
            if absorbed_b
                idv[p] = AMReX.make_invalid_idcpu(idv[p])
                continue
            end
            pxv[p] = xb
            pyv[p] = yb
            if !is_fake_2d
                pzv[p] = zb
            end
            upv[p] = ub
            vpv[p] = vb
            wpv[p] = wb
        end

        apply_particle_domain_bc!(
            pxv, pyv, pzv, upv, vpv, wpv, idv, p,
            plo, phi, is_per, pbc, is_fake_2d
        )
    end
    return nothing
end

function _push_particles_impl!(
        sp::PicParticles, grid::PICGrid,
        node_E::AbstractVector{<:AMReX.JlMultiFab}, node_B::AbstractVector{<:AMReX.JlMultiFab},
        dt::Float64, dt_next::Float64, push_stage::Int,
        pbc::ParticleBCConfig,
        current_mf::Union{Nothing, AbstractVector{<:AMReX.JlMultiFab}},
        trial_only::Bool, relativistic::Bool, pusher::PusherType, shape_val::Val{Order},
        defer_body_bc::Bool = false, do_redistribute::Bool = true
    ) where {Order}
    grid.is_gpu && return _gpu_push_particles_impl!(
        sp, grid, node_E, node_B, dt, dt_next, push_stage, pbc,
        current_mf, trial_only, relativistic, pusher, shape_val, defer_body_bc, do_redistribute,
    )
    return _push_particles_impl_typed!(
        sp, grid, node_E, node_B, dt, dt_next, push_stage, pbc,
        current_mf, trial_only, relativistic, pusher, shape_val, defer_body_bc, do_redistribute,
        grid.body_shape_eff,
    )
end

@noinline function _push_particles_impl_typed!(
        sp::PicParticles, grid::PICGrid,
        node_E::AbstractVector{<:AMReX.JlMultiFab}, node_B::AbstractVector{<:AMReX.JlMultiFab},
        dt::Float64, dt_next::Float64, push_stage::Int,
        pbc::ParticleBCConfig,
        current_mf::Union{Nothing, AbstractVector{<:AMReX.JlMultiFab}},
        trial_only::Bool, relativistic::Bool, pusher::PusherType, shape_val::Val{Order},
        defer_body_bc::Bool, do_redistribute::Bool,
        bshape::BS,
    ) where {Order, BS <: Union{Nothing, AbstractGeoShape}}
    nlev = n_levels(grid)
    qdto2mc = sp.qom * 0.5 * dt
    dt_loc = 0.5 * (dt + dt_next)
    inv_dt = 1.0 / dt
    # `qp` already stores signed `sp.charge * n * vol / npcel`.
    is_neutral = sp.config.is_neutral
    q_factor = is_neutral ? 0.0 : 1.0
    is_fake_2d = grid.is_fake_2d
    is_per = grid.config.is_periodic
    use_body = grid.config.use_body
    bcenter = grid.config.body_center
    body_radius = grid.config.body_radius
    brad2 = body_radius^2
    bblo = grid.body_aabb_lo
    bbhi = grid.body_aabb_hi
    has_current = current_mf !== nothing
    use_threads = Threads.nthreads() > 1

    for lev in 0:(nlev - 1)
        plo = prob_lo(grid, lev)
        phi = prob_hi(grid, lev)
        dx = cell_size(grid, lev)
        dx_min = is_fake_2d ? min(dx[1], dx[2]) : min(dx[1], dx[2], dx[3])
        inv_dx = inv_cell_size(grid, lev)
        inv_vol = inv_cell_volume(grid, lev)
        E_mf = node_E[lev + 1]
        B_mf = node_B[lev + 1]

        if has_current
            AMReX.set_val!(current_mf[lev + 1], 0.0)
        end

        if !use_threads
            AMReX.each_fab(E_mf) do mfi, vbx, E_arr
                gidx = Int(AMReX.grid_index(mfi))
                tidx = Int(AMReX.local_tile_index(mfi))
                sv = AMReX.tile_soa_views(sp.pc, lev, gidx, tidx, Val(4), Val(0))
                np = sv.np
                np == 0 && return
                B_arr = AMReX.array4(B_mf, mfi)
                j_arr = has_current ? AMReX.array4(current_mf[lev + 1], mfi) : E_arr
                @inbounds _push_particles_tile!(
                    E_arr, B_arr, j_arr, has_current,
                    sv.idcpu, sv.px, sv.py, sv.pz,
                    sv.real[iqp_], sv.real[iup_], sv.real[ivp_], sv.real[iwp_], np,
                    plo, phi, dx, inv_dx, inv_vol,
                    dt, dt_loc, inv_dt, qdto2mc, q_factor,
                    push_stage, is_neutral, is_fake_2d, is_per,
                    use_body, bcenter, body_radius, brad2, bshape, bblo, bbhi, dx_min,
                    pbc, trial_only, relativistic, pusher, shape_val, defer_body_bc
                )
            end
        else
            Arr4 = AMReX.Array4View{AMReX.AMREX_REAL_TYPE}
            TileDesc = Tuple{
                Arr4, Arr4, Arr4,
                AMReX.PtrVector{UInt64}, AMReX.PtrVector{Float64}, AMReX.PtrVector{Float64}, AMReX.PtrVector{Float64},
                AMReX.PtrVector{Float64}, AMReX.PtrVector{Float64}, AMReX.PtrVector{Float64}, AMReX.PtrVector{Float64}, Int,
            }
            tiles = TileDesc[]
            AMReX.each_fab(E_mf) do mfi, vbx, E_arr
                gidx = Int(AMReX.grid_index(mfi))
                tidx = Int(AMReX.local_tile_index(mfi))
                sv = AMReX.tile_soa_views(sp.pc, lev, gidx, tidx, Val(4), Val(0))
                np = sv.np
                np == 0 && return
                B_arr = AMReX.array4(B_mf, mfi)
                j_arr = has_current ? AMReX.array4(current_mf[lev + 1], mfi) : E_arr
                @inbounds push!(
                    tiles, (
                        E_arr, B_arr, j_arr, sv.idcpu, sv.px, sv.py, sv.pz,
                        sv.real[iqp_], sv.real[iup_], sv.real[ivp_], sv.real[iwp_], np,
                    )
                )
            end
            if Threads.nthreads() > 1 && length(tiles) > 1
                Threads.@threads :static for t in eachindex(tiles)
                    E_arr, B_arr, j_arr, idv, pxv, pyv, pzv, qpv, upv, vpv, wpv, np = tiles[t]
                    _push_particles_tile!(
                        E_arr, B_arr, j_arr, has_current,
                        idv, pxv, pyv, pzv, qpv, upv, vpv, wpv, np,
                        plo, phi, dx, inv_dx, inv_vol,
                        dt, dt_loc, inv_dt, qdto2mc, q_factor,
                        push_stage, is_neutral, is_fake_2d, is_per,
                        use_body, bcenter, body_radius, brad2, bshape, bblo, bbhi, dx_min,
                        pbc, trial_only, relativistic, pusher, shape_val, defer_body_bc
                    )
                end
            else
                for t in eachindex(tiles)
                    E_arr, B_arr, j_arr, idv, pxv, pyv, pzv, qpv, upv, vpv, wpv, np = tiles[t]
                    _push_particles_tile!(
                        E_arr, B_arr, j_arr, has_current,
                        idv, pxv, pyv, pzv, qpv, upv, vpv, wpv, np,
                        plo, phi, dx, inv_dx, inv_vol,
                        dt, dt_loc, inv_dt, qdto2mc, q_factor,
                        push_stage, is_neutral, is_fake_2d, is_per,
                        use_body, bcenter, body_radius, brad2, bshape, bblo, bbhi, dx_min,
                        pbc, trial_only, relativistic, pusher, shape_val, defer_body_bc
                    )
                end
            end
        end

        if has_current
            geom = geometry(grid, lev)
            fold_wall_ghost_nodes!(grid, lev, current_mf[lev + 1], pbc)
            AMReX.sum_boundary!(current_mf[lev + 1], geom)
            AMReX.fill_boundary!(current_mf[lev + 1], geom)
        end
    end

    if !trial_only && do_redistribute
        AMReX.redistribute!(sp.pc)
    end
    return nothing
end

function push_particles!(
        sp::PicParticles, grid::PICGrid,
        node_E::AbstractVector{<:AMReX.JlMultiFab}, node_B::AbstractVector{<:AMReX.JlMultiFab},
        dt::Float64; dt_next::Float64 = dt, push_stage::Int = 0,
        pbc::ParticleBCConfig = ParticleBCConfig(),
        current_mf::Union{Nothing, AbstractVector{<:AMReX.JlMultiFab}} = nothing,
        trial_only::Bool = false, relativistic::Bool = false,
        pusher::PusherType = PUSHER_BORIS, shape_order::Int = 1,
        defer_body_bc::Bool = false, do_redistribute::Bool = true
    )
    if shape_order == 1
        return _push_particles_impl!(
            sp, grid, node_E, node_B, dt, dt_next, push_stage, pbc,
            current_mf, trial_only, relativistic, pusher, Val(1),
            defer_body_bc, do_redistribute
        )
    elseif shape_order == 2
        return _push_particles_impl!(
            sp, grid, node_E, node_B, dt, dt_next, push_stage, pbc,
            current_mf, trial_only, relativistic, pusher, Val(2),
            defer_body_bc, do_redistribute
        )
    elseif shape_order == 3
        return _push_particles_impl!(
            sp, grid, node_E, node_B, dt, dt_next, push_stage, pbc,
            current_mf, trial_only, relativistic, pusher, Val(3),
            defer_body_bc, do_redistribute
        )
    else
        throw(ArgumentError("push_particles!: shape_order must be 1, 2, or 3 (got $shape_order)"))
    end
end

"""
    update_position_to_half_stage!(sp::PicParticles, grid::PICGrid, dt::Float64; pbc=ParticleBCConfig())

Advance particle positions by a half step `0.5 * dt * v` and redistribute.
"""
function update_position_to_half_stage!(
        sp::PicParticles, grid::PICGrid, dt::Float64; pbc::ParticleBCConfig = ParticleBCConfig()
    )
    grid.is_gpu && return _gpu_update_position_to_half_stage!(sp, grid, dt, pbc)
    dt_loc = 0.5 * dt
    nlev = n_levels(grid)
    is_per = grid.config.is_periodic

    for lev in 0:(nlev - 1)
        plo = prob_lo(grid, lev)
        phi = prob_hi(grid, lev)
        AMReX.each_particle_tile(sp.pc, lev) do pti
            np = Int(AMReX.num_particles(pti))
            idv = AMReX.idcpu_vec(pti)
            pxv, pyv, pzv = AMReX.pos_vecs(pti)
            upv = AMReX.real_vec(pti, iup_)
            vpv = AMReX.real_vec(pti, ivp_)
            wpv = AMReX.real_vec(pti, iwp_)

            @inbounds for p in 1:np
                if !AMReX.is_valid_idcpu(idv[p])
                    continue
                end
                pxv[p] += upv[p] * dt_loc
                pyv[p] += vpv[p] * dt_loc
                if !grid.is_fake_2d
                    pzv[p] += wpv[p] * dt_loc
                end
                apply_particle_domain_bc!(
                    pxv, pyv, pzv, upv, vpv, wpv, idv, p,
                    plo, phi, is_per, pbc, grid.is_fake_2d
                )
            end
        end
    end
    AMReX.redistribute!(sp.pc)
    return nothing
end

"""
    sum_moments!(sp::PicParticles, grid::PICGrid, node_moments::Vector{AMReX.JlMultiFab},
                 node_B::Vector{AMReX.JlMultiFab}; pbc::ParticleBCConfig=ParticleBCConfig(),
                 convert_to_fluid::Bool=true, relativistic::Bool=false,
                 shape_order::Int=1) -> Float64

Deposit the 14 moment components of species `sp` onto `node_moments` using B-spline shape order
`shape_order` (`1`: CIC, `2`: TSC, `3`: PCS), sum across processor/periodic boundaries,
optionally convert raw charge-weighted moments to fluid moments, and return total kinetic energy.
When `relativistic = true`, particle velocities are treated as 4-velocity `u = γ v` (`c = 1`).
"""
@inline function _sum_moments_tile!(
        mom_arr, B_arr, idv, pxv, pyv, pzv, qpv, upv, vpv, wpv, np::Int,
        plo::NTuple{3, Float64}, inv_dx::NTuple{3, Float64}, inv_vol::Float64,
        m_over_abs_q::Float64, is_fake_2d::Bool, relativistic::Bool, shape_val::Val{Order}
    )::Float64 where {Order}
    tile_energy = 0.0
    @inbounds for p in 1:np
        if !AMReX.is_valid_idcpu(idv[p])
            continue
        end
        xp = pxv[p]
        yp = pyv[p]
        zp = is_fake_2d ? 0.0 : pzv[p]
        qp = qpv[p]
        up = upv[p]
        vp = vpv[p]
        wp = wpv[p]

        bx, by, bz = interpolate_node_vector_bspline(
            B_arr, xp, yp, zp, plo, inv_dx, is_fake_2d, shape_val
        )
        b2 = bx * bx + by * by + bz * bz
        q = qp * inv_vol

        if relativistic
            u2 = up * up + vp * vp + wp * wp
            gamma = sqrt(1.0 + u2)
            inv_g = 1.0 / gamma
            vx = up * inv_g
            vy = vp * inv_g
            vz = wp * inv_g
            tile_energy += (u2 / (gamma + 1.0)) * abs(qp) * m_over_abs_q

            if b2 > 1.0e-30
                inv_b2 = 1.0 / b2
                u_par_v_par = ((up * bx + vp * by + wp * bz) * (vx * bx + vy * by + vz * bz)) * inv_b2
            else
                u_par_v_par = 0.0
            end
            u_perp_v_perp = max(0.0, (up * vx + vp * vy + wp * vz) - u_par_v_par)

            vals = (
                q,                          # 1: iRho_
                q * vx,                     # 2: iUx_
                q * vy,                     # 3: iUy_
                q * vz,                     # 4: iUz_
                q * up * vx,                # 5: iPxx_
                q * vp * vy,                # 6: iPyy_
                q * wp * vz,                # 7: iPzz_
                q * up * vy,                # 8: iPxy_
                q * up * vz,                # 9: iPxz_
                q * vp * vz,                # 10: iPyz_
                q * u_par_v_par,            # 11: iPpar_
                0.5 * q * u_perp_v_perp,    # 12: iPperp_
                1.0,                        # 13: iNum_
                abs(qp),                    # 14: iWeight_
            )
        else
            v2 = up * up + vp * vp + wp * wp
            tile_energy += 0.5 * abs(qp) * m_over_abs_q * v2
            u_par2 = b2 > 1.0e-30 ? ((up * bx + vp * by + wp * bz)^2 / b2) : 0.0
            u_perp2 = max(0.0, v2 - u_par2)

            vals = (
                q,                  # 1: iRho_
                q * up,             # 2: iUx_
                q * vp,             # 3: iUy_
                q * wp,             # 4: iUz_
                q * up * up,        # 5: iPxx_
                q * vp * vp,        # 6: iPyy_
                q * wp * wp,        # 7: iPzz_
                q * up * vp,        # 8: iPxy_
                q * up * wp,        # 9: iPxz_
                q * vp * wp,        # 10: iPyz_
                q * u_par2,         # 11: iPpar_
                0.5 * q * u_perp2,  # 12: iPperp_
                1.0,                # 13: iNum_
                abs(qp),            # 14: iWeight_
            )
        end

        deposit_node_moments_bspline!(
            mom_arr, xp, yp, zp, plo, inv_dx, vals, is_fake_2d, shape_val
        )
    end
    return tile_energy
end

function _sum_moments_tiles_threaded!(
        energies, tiles, plo, inv_dx, inv_vol, m_over_abs_q, is_fake_2d,
        relativistic::Bool, shape_val::Val{Order}
    ) where {Order}
    ntiles = length(tiles)
    if Threads.nthreads() > 1 && ntiles > 1
        Threads.@threads :static for t in 1:ntiles
            mom_arr, B_arr, idv, pxv, pyv, pzv, qpv, upv, vpv, wpv, np = tiles[t]
            energies[t] = _sum_moments_tile!(
                mom_arr, B_arr, idv, pxv, pyv, pzv, qpv, upv, vpv, wpv, np,
                plo, inv_dx, inv_vol, m_over_abs_q, is_fake_2d, relativistic, shape_val
            )
        end
    else
        for t in 1:ntiles
            mom_arr, B_arr, idv, pxv, pyv, pzv, qpv, upv, vpv, wpv, np = tiles[t]
            energies[t] = _sum_moments_tile!(
                mom_arr, B_arr, idv, pxv, pyv, pzv, qpv, upv, vpv, wpv, np,
                plo, inv_dx, inv_vol, m_over_abs_q, is_fake_2d, relativistic, shape_val
            )
        end
    end
    s = 0.0
    @inbounds for t in 1:ntiles
        s += energies[t]
    end
    return s
end

function _sum_moments_impl!(
        sp::PicParticles, grid::PICGrid,
        node_moments::AbstractVector{<:AMReX.JlMultiFab},
        node_B::AbstractVector{<:AMReX.JlMultiFab},
        pbc::ParticleBCConfig, convert_to_fluid::Bool,
        relativistic::Bool, shape_val::Val{Order}
    )::Float64 where {Order}
    grid.is_gpu && return _gpu_sum_moments_impl!(
        sp, grid, node_moments, node_B, pbc, convert_to_fluid, relativistic, shape_val,
    )
    nlev = n_levels(grid)
    is_fake_2d = grid.is_fake_2d
    total_energy_ref = sp.energy_ref
    total_energy_ref[] = 0.0
    m_over_abs_q = sp.config.is_neutral ? sp.mass : (sp.mass / abs(sp.charge))
    use_threads = Threads.nthreads() > 1

    for lev in 0:(nlev - 1)
        mom_mf = node_moments[lev + 1]
        B_mf = node_B[lev + 1]
        AMReX.set_val!(mom_mf, 0.0)
        plo = prob_lo(grid, lev)
        inv_dx = inv_cell_size(grid, lev)
        inv_vol = inv_cell_volume(grid, lev)

        if !use_threads
            AMReX.each_fab(mom_mf) do mfi, vbx, mom_arr
                gidx = Int(AMReX.grid_index(mfi))
                tidx = Int(AMReX.local_tile_index(mfi))
                sv = AMReX.tile_soa_views(sp.pc, lev, gidx, tidx, Val(4), Val(0))
                np = sv.np
                np == 0 && return
                B_arr = AMReX.array4(B_mf, mfi)
                @inbounds total_energy_ref[] += _sum_moments_tile!(
                    mom_arr, B_arr, sv.idcpu, sv.px, sv.py, sv.pz,
                    sv.real[iqp_], sv.real[iup_], sv.real[ivp_], sv.real[iwp_], np,
                    plo, inv_dx, inv_vol, m_over_abs_q, is_fake_2d, relativistic, shape_val
                )
            end
        else
            Arr4 = AMReX.Array4View{AMReX.AMREX_REAL_TYPE}
            TileDesc = Tuple{
                Arr4, Arr4,
                AMReX.PtrVector{UInt64}, AMReX.PtrVector{Float64}, AMReX.PtrVector{Float64}, AMReX.PtrVector{Float64},
                AMReX.PtrVector{Float64}, AMReX.PtrVector{Float64}, AMReX.PtrVector{Float64}, AMReX.PtrVector{Float64}, Int,
            }
            tiles = TileDesc[]
            AMReX.each_fab(mom_mf) do mfi, vbx, mom_arr
                gidx = Int(AMReX.grid_index(mfi))
                tidx = Int(AMReX.local_tile_index(mfi))
                sv = AMReX.tile_soa_views(sp.pc, lev, gidx, tidx, Val(4), Val(0))
                np = sv.np
                np == 0 && return
                B_arr = AMReX.array4(B_mf, mfi)
                @inbounds push!(
                    tiles, (
                        mom_arr, B_arr, sv.idcpu, sv.px, sv.py, sv.pz,
                        sv.real[iqp_], sv.real[iup_], sv.real[ivp_], sv.real[iwp_], np,
                    )
                )
            end
            ntiles = length(tiles)
            if ntiles > 0
                energies = sp.tile_energies
                length(energies) < ntiles && resize!(energies, ntiles)
                total_energy_ref[] += _sum_moments_tiles_threaded!(
                    energies, tiles, plo, inv_dx, inv_vol, m_over_abs_q, is_fake_2d, relativistic, shape_val
                )
            end
        end

        geom = geometry(grid, lev)
        fold_wall_ghost_nodes!(grid, lev, mom_mf, pbc)
        AMReX.sum_boundary!(mom_mf, geom)
        AMReX.fill_boundary!(mom_mf, geom)
        apply_fake2d_k_clamp!(mom_mf, is_fake_2d)

        if convert_to_fluid
            convert_to_fluid_moments!(sp, mom_mf; relativistic = relativistic)
            AMReX.fill_boundary!(mom_mf, geom)
            apply_fake2d_k_clamp!(mom_mf, is_fake_2d)
        end
    end

    return AMReX.parallel_reduce_sum(total_energy_ref[])
end

function sum_moments!(
        sp::PicParticles, grid::PICGrid,
        node_moments::AbstractVector{<:AMReX.JlMultiFab},
        node_B::AbstractVector{<:AMReX.JlMultiFab};
        pbc::ParticleBCConfig = ParticleBCConfig(),
        convert_to_fluid::Bool = true,
        relativistic::Bool = false,
        shape_order::Int = 1
    )::Float64
    if shape_order == 1
        return _sum_moments_impl!(sp, grid, node_moments, node_B, pbc, convert_to_fluid, relativistic, Val(1))
    elseif shape_order == 2
        return _sum_moments_impl!(sp, grid, node_moments, node_B, pbc, convert_to_fluid, relativistic, Val(2))
    elseif shape_order == 3
        return _sum_moments_impl!(sp, grid, node_moments, node_B, pbc, convert_to_fluid, relativistic, Val(3))
    else
        throw(ArgumentError("sum_moments!: shape_order must be 1, 2, or 3 (got $shape_order)"))
    end
end

"""
    convert_to_fluid_moments!(sp::PicParticles, mom_mf::AMReX.JlMultiFab; relativistic=false)

Convert raw charge-weighted moments into fluid mass density `rho`, momentum density `rho*u`,
and pressure tensor components `P_ij` matching `ParticlesMoments.cpp`. When
`relativistic=true`, subtracts `gamma_bulk * u_i * u_j * rho_raw` so a cold relativistic
beam has zero spurious thermal pressure.
"""
function convert_to_fluid_moments!(
        sp::PicParticles, mom_mf::AMReX.JlMultiFab;
        relativistic::Bool = false,
    )
    AMReX.is_device_accessible(mom_mf) && return _gpu_convert_to_fluid_moments!(sp, mom_mf, relativistic)
    factor = sp.qom_sign * (sp.config.is_neutral ? sp.mass : (sp.mass / abs(sp.charge)))
    AMReX.each_fab(mom_mf) do mfi, vbx, arr
        rx, ry, rz = AMReX.bounds(vbx)
        @inbounds for k in rz, j in ry, i in rx
            rho_raw = arr[i, j, k, iRho_]
            if rho_raw == 0.0
                continue
            end
            u = arr[i, j, k, iUx_] / rho_raw
            v = arr[i, j, k, iUy_] / rho_raw
            w = arr[i, j, k, iUz_] / rho_raw
            gamma_bulk = relativistic ? (1.0 / sqrt(max(1.0e-12, 1.0 - (u * u + v * v + w * w)))) : 1.0
            g_rho = gamma_bulk * rho_raw

            arr[i, j, k, iPxx_] = (arr[i, j, k, iPxx_] - u * u * g_rho) * factor
            arr[i, j, k, iPyy_] = (arr[i, j, k, iPyy_] - v * v * g_rho) * factor
            arr[i, j, k, iPzz_] = (arr[i, j, k, iPzz_] - w * w * g_rho) * factor
            arr[i, j, k, iPxy_] = (arr[i, j, k, iPxy_] - u * v * g_rho) * factor
            arr[i, j, k, iPxz_] = (arr[i, j, k, iPxz_] - u * w * g_rho) * factor
            arr[i, j, k, iPyz_] = (arr[i, j, k, iPyz_] - v * w * g_rho) * factor
            arr[i, j, k, iPpar_] *= factor
            arr[i, j, k, iPperp_] *= factor

            arr[i, j, k, iRho_] = rho_raw * factor
            arr[i, j, k, iMx_] *= factor
            arr[i, j, k, iMy_] *= factor
            arr[i, j, k, iMz_] *= factor
        end
    end
    return nothing
end

"""
    populate_cells_from_arrays!(sp::PicParticles, grid::PICGrid, rho_mfs, u_mfs, uth_mfs,
                                cell_pred; weight_scale = 1.0, rng = Random.default_rng(),
                                random_pos = false, redistribute = true) -> Int

Seed Maxwellian particles for species `sp` inside unrefined, non-body cells satisfying
`cell_pred(status)::Bool` using local cell-centered `rho_mfs`, `u_mfs`, and `uth_mfs`
per-level `MultiFab`s. Respects `sp.config.ppc` and `sp.config.quiet_start`.
"""
function populate_cells_from_arrays!(
        sp::PicParticles, grid::PICGrid,
        rho_mfs::AbstractVector{<:AMReX.JlMultiFab},
        u_mfs::AbstractVector{<:AMReX.JlMultiFab},
        uth_mfs::AbstractVector{<:AMReX.JlMultiFab},
        cell_pred::F;
        weight_scale::Float64 = 1.0,
        rng::AbstractRNG = Random.default_rng(),
        random_pos::Bool = false,
        redistribute::Bool = true,
    ) where {F}
    grid.is_gpu && return _gpu_populate_cells_from_arrays!(
        sp, grid, rho_mfs, u_mfs, uth_mfs, cell_pred, weight_scale, rng, random_pos, redistribute,
    )
    nlev = n_levels(grid)
    ppc = sp.config.ppc
    nx_p = ppc[1]
    ny_p = ppc[2]
    nz_p = grid.is_fake_2d ? 1 : ppc[3]
    npcel = nx_p * ny_p * nz_p
    npcel <= 0 && return 0

    my_rank = Int(AMReX.mpi_rank())
    abs_q_over_m = sp.config.is_neutral ? 1.0 : (abs(sp.charge) / sp.mass)
    total_ref = Ref(0)

    for lev in 0:(nlev - 1)
        cs = grid.cell_status[lev + 1]
        rho_mf = rho_mfs[lev + 1]
        u_mf = u_mfs[lev + 1]
        uth_mf = uth_mfs[lev + 1]
        plo = prob_lo(grid, lev)
        dx = cell_size(grid, lev)
        vol = cell_volume(grid, lev)
        vol_per_part = sp.qom_sign * abs_q_over_m * vol / npcel

        AMReX.each_fab(cs) do mfi, vbx, status_arr
            grid_idx = Int(AMReX.grid_index(mfi))
            tile_idx = Int(AMReX.local_tile_index(mfi))
            rx, ry, rz = AMReX.bounds(vbx)
            rho_arr = AMReX.array4(rho_mf, mfi)
            u_arr = AMReX.array4(u_mf, mfi)
            uth_arr = AMReX.array4(uth_mf, mfi)

            px_new = Float64[]
            py_new = Float64[]
            pz_new = Float64[]
            qp_new = Float64[]
            up_new = Float64[]
            vp_new = Float64[]
            wp_new = Float64[]
            idcpu_new = UInt64[]
            sup_new = Int32[]

            for k in rz, j in ry, i in rx
                st = status_arr[i, j, k, 1]
                (!Bit.is_refined(st) && !Bit.is_body(st) && cell_pred(st)) || continue
                rho_val = rho_arr[i, j, k, 1]
                rho_val > 0.0 || continue
                ub = (u_arr[i, j, k, 1], u_arr[i, j, k, 2], u_arr[i, j, k, 3])
                uth = (uth_arr[i, j, k, 1], uth_arr[i, j, k, 2], uth_arr[i, j, k, 3])
                qp = vol_per_part * rho_val * weight_scale
                qp == 0.0 && continue

                has_pair = false
                ut_cached = (0.0, 0.0, 0.0)
                pos_cached = (0.0, 0.0, 0.0)

                for kk in 0:(nz_p - 1), jj in 0:(ny_p - 1), ii in 0:(nx_p - 1)
                    fx = random_pos ? rand(rng) : 0.5
                    fy = random_pos ? rand(rng) : 0.5
                    fz = grid.is_fake_2d ? 0.5 : (random_pos ? rand(rng) : 0.5)

                    xp = plo[1] + (i + (ii + fx) / nx_p) * dx[1]
                    yp = plo[2] + (j + (jj + fy) / ny_p) * dx[2]
                    zp = grid.is_fake_2d ? 0.0 : (plo[3] + (k + (kk + fz) / nz_p) * dx[3])

                    if sp.config.quiet_start && !random_pos && (nx_p % 2 == 0)
                        if !has_pair
                            xp = plo[1] + (i + (ii + 1.0) / nx_p) * dx[1]
                            pos_cached = (xp, yp, zp)
                        else
                            xp, yp, zp = pos_cached
                        end
                    end

                    if sp.config.quiet_start
                        if !has_pair
                            ut_cached = (
                                uth[1] * randn(rng),
                                uth[2] * randn(rng),
                                uth[3] * randn(rng),
                            )
                            ut = ut_cached
                            has_pair = true
                        else
                            ut = (-ut_cached[1], -ut_cached[2], -ut_cached[3])
                            has_pair = false
                        end
                    else
                        ut = (
                            uth[1] * randn(rng),
                            uth[2] * randn(rng),
                            uth[3] * randn(rng),
                        )
                    end

                    push!(px_new, xp)
                    push!(py_new, yp)
                    push!(pz_new, zp)
                    push!(qp_new, qp)
                    push!(up_new, ub[1] + ut[1])
                    push!(vp_new, ub[2] + ut[2])
                    push!(wp_new, ub[3] + ut[3])
                    push!(idcpu_new, AMReX.pack_idcpu(sp.next_id, my_rank))
                    push!(sup_new, Int32(sp.species_id))
                    sp.next_id += 1
                end
            end

            n_add = length(idcpu_new)
            if n_add > 0
                old_np = Int(AMReX.tile_num_particles(sp.pc, Int32(lev), Int32(grid_idx), Int32(tile_idx)))
                AMReX.resize_tile!(sp.pc, Int32(lev), Int32(grid_idx), Int32(tile_idx), old_np + n_add)

                sv = AMReX.tile_soa_views(sp.pc, lev, grid_idx, tile_idx, Val(4), Val(1))
                idv = sv.idcpu
                pxv, pyv, pzv = sv.px, sv.py, sv.pz
                qpv, upv, vpv, wpv = sv.real[1], sv.real[2], sv.real[3], sv.real[4]
                supv = sv.int[1]

                @inbounds for idx in 1:n_add
                    dst = old_np + idx
                    idv[dst] = idcpu_new[idx]
                    pxv[dst] = px_new[idx]
                    pyv[dst] = py_new[idx]
                    pzv[dst] = pz_new[idx]
                    qpv[dst] = qp_new[idx]
                    upv[dst] = up_new[idx]
                    vpv[dst] = vp_new[idx]
                    wpv[dst] = wp_new[idx]
                    supv[dst] = sup_new[idx]
                end
                total_ref[] += n_add
            end
        end
    end

    if redistribute
        AMReX.redistribute!(sp.pc)
    end
    return total_ref[]
end

"""
    prune_and_refresh_buffer_particles!(sp::PicParticles, grid::PICGrid, rho_mfs, u_mfs, uth_mfs;
                                        prune_exterior = true, refresh_buffer = true,
                                        weight_scale = 1.0, rng = Random.default_rng(),
                                        random_pos = false) -> Int

Invalidate particles that exited `is_kinetic_active | is_kinetic_buffer` (when `prune_exterior`)
and/or reside in `is_kinetic_buffer && !is_kinetic_active` (when `refresh_buffer`), call
`AMReX.redistribute!(sp.pc)` once, and resample buffer cells from `rho_mfs, u_mfs, uth_mfs`.
"""
function prune_and_refresh_buffer_particles!(
        sp::PicParticles, grid::PICGrid,
        rho_mfs::AbstractVector{<:AMReX.JlMultiFab},
        u_mfs::AbstractVector{<:AMReX.JlMultiFab},
        uth_mfs::AbstractVector{<:AMReX.JlMultiFab};
        prune_exterior::Bool = true,
        refresh_buffer::Bool = true,
        weight_scale::Float64 = 1.0,
        rng::AbstractRNG = Random.default_rng(),
        random_pos::Bool = false,
    )
    grid.is_gpu && return _gpu_prune_and_refresh_buffer_particles!(
        sp, grid, rho_mfs, u_mfs, uth_mfs, prune_exterior, refresh_buffer, weight_scale, rng, random_pos,
    )
    if prune_exterior || refresh_buffer
        nlev = n_levels(grid)
        for lev in 0:(nlev - 1)
            cs = grid.cell_status[lev + 1]
            plo = prob_lo(grid, lev)
            inv_dx = inv_cell_size(grid, lev)
            AMReX.each_fab(cs) do mfi, vbx, status_arr
                gidx = Int(AMReX.grid_index(mfi))
                tidx = Int(AMReX.local_tile_index(mfi))
                np = Int(AMReX.tile_num_particles(sp.pc, Int32(lev), Int32(gidx), Int32(tidx)))
                np == 0 && return nothing
                rx, ry, rz = AMReX.bounds(vbx)
                sv = AMReX.tile_soa_views(sp.pc, lev, gidx, tidx, Val(4), Val(1))
                idv = sv.idcpu
                pxv, pyv, pzv = sv.px, sv.py, sv.pz
                @inbounds for p in 1:np
                    AMReX.is_valid_idcpu(idv[p]) || continue
                    ic = clamp(floor(Int, (pxv[p] - plo[1]) * inv_dx[1]), first(rx), last(rx))
                    jc = clamp(floor(Int, (pyv[p] - plo[2]) * inv_dx[2]), first(ry), last(ry))
                    kc = grid.is_fake_2d ? first(rz) : clamp(floor(Int, (pzv[p] - plo[3]) * inv_dx[3]), first(rz), last(rz))
                    st = status_arr[ic, jc, kc, 1]
                    in_act = Bit.is_kinetic_active(st)
                    in_buf = Bit.is_kinetic_buffer(st)
                    drop = (prune_exterior && !(in_act || in_buf)) ||
                        (refresh_buffer && in_buf && !in_act) ||
                        Bit.is_refined(st) || Bit.is_body(st)
                    if drop
                        idv[p] = AMReX.make_invalid_idcpu(idv[p])
                    end
                end
            end
        end
        AMReX.redistribute!(sp.pc)
    end

    if refresh_buffer
        return populate_cells_from_arrays!(
            sp, grid, rho_mfs, u_mfs, uth_mfs,
            st -> Bit.is_kinetic_buffer(st) && !Bit.is_kinetic_active(st);
            weight_scale = weight_scale, rng = rng, random_pos = random_pos, redistribute = true,
        )
    end
    return 0
end

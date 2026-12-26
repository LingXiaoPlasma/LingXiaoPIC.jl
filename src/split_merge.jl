# Particle Splitting, Conservative Merging (M -> N_new, e.g. 6-to-5) & Multi-Level AMR Synchronization
# Matching FLEKS ParticlesResample.cpp and Grid.cpp

@inline function _outside_body_sq(
        x::Float64, y::Float64, z::Float64,
        bc::NTuple{3, Float64}, r2_body::Float64, is_fake_2d::Bool,
    )::Bool
    dx = x - bc[1]
    dy = y - bc[2]
    dz = is_fake_2d ? 0.0 : (z - bc[3])
    return dx * dx + dy * dy + dz * dz >= r2_body
end

@inline function _project_outside_body(
        x::Float64, y::Float64, z::Float64,
        bc::NTuple{3, Float64}, r_body::Float64, is_fake_2d::Bool,
        plo::NTuple{3, Float64}, xhi_safe::NTuple{3, Float64},
        fx::Float64 = 1.0, fy::Float64 = 0.0, fz::Float64 = 0.0,
    )::NTuple{3, Float64}
    dx = x - bc[1]
    dy = y - bc[2]
    dz = is_fake_2d ? 0.0 : (z - bc[3])
    r2 = dx * dx + dy * dy + dz * dz
    r2_body = r_body * r_body
    r2 >= r2_body && return (x, y, is_fake_2d ? 0.0 : z)
    r_target = r_body * (1.0 + 1.0e-12)
    if r2 > 0.0
        scale = r_target / sqrt(r2)
        nx = bc[1] + dx * scale
        ny = bc[2] + dy * scale
        nz = is_fake_2d ? 0.0 : (bc[3] + dz * scale)
    else
        fn2 = fx * fx + fy * fy + (is_fake_2d ? 0.0 : fz * fz)
        if fn2 > 0.0
            scale = r_target / sqrt(fn2)
            nx = bc[1] + fx * scale
            ny = bc[2] + fy * scale
            nz = is_fake_2d ? 0.0 : (bc[3] + fz * scale)
        else
            nx = bc[1] + r_target
            ny = bc[2]
            nz = is_fake_2d ? 0.0 : bc[3]
        end
    end
    nx = clamp(nx, plo[1], xhi_safe[1])
    ny = clamp(ny, plo[2], xhi_safe[2])
    nz = is_fake_2d ? 0.0 : clamp(nz, plo[3], xhi_safe[3])
    return (nx, ny, nz)
end

"""
    split_particles!(sp::PicParticles, grid::PICGrid, cfg::SplitMergeConfig; rng=Random.default_rng()) -> Int

Split overweight particles cell-by-cell when a particle's weight `|qp|` exceeds `cfg.split_limit` times
the target per-particle weight in that cell (or when cell particle count is below target).
Respects `cfg.vacuum_density` and keeps daughter positions outside `body_radius` when `use_body=true`.
Returns the number of newly created child particles.
"""
@inline function _outside_body_sq(
        x::Float64, y::Float64, z::Float64,
        bc::NTuple{3, Float64}, r2_body::Float64,
        ::Nothing, ::NTuple{3, Float64}, ::NTuple{3, Float64}, is_fake_2d::Bool,
    )::Bool
    return _outside_body_sq(x, y, z, bc, r2_body, is_fake_2d)
end

@inline function _outside_body_sq(
        x::Float64, y::Float64, z::Float64,
        bc::NTuple{3, Float64}, r2_body::Float64,
        bshape::BS, bblo::NTuple{3, Float64}, bbhi::NTuple{3, Float64}, is_fake_2d::Bool,
    )::Bool where {BS <: AbstractGeoShape}
    return !_point_inside_body(x, y, z, bc, r2_body, bshape, bblo, bbhi, is_fake_2d)
end

@inline function _project_outside_body(
        x::Float64, y::Float64, z::Float64,
        bc::NTuple{3, Float64}, r_body::Float64,
        ::Nothing, ::NTuple{3, Float64}, ::NTuple{3, Float64}, ::Float64,
        is_fake_2d::Bool, plo::NTuple{3, Float64}, xhi_safe::NTuple{3, Float64},
        fx::Float64 = 1.0, fy::Float64 = 0.0, fz::Float64 = 0.0,
    )::NTuple{3, Float64}
    return _project_outside_body(x, y, z, bc, r_body, is_fake_2d, plo, xhi_safe, fx, fy, fz)
end

@inline function _project_outside_body(
        x::Float64, y::Float64, z::Float64,
        ::NTuple{3, Float64}, ::Float64,
        bshape::BS, bblo::NTuple{3, Float64}, bbhi::NTuple{3, Float64}, dx_min::Float64,
        is_fake_2d::Bool, plo::NTuple{3, Float64}, xhi_safe::NTuple{3, Float64},
        fx::Float64 = 1.0, fy::Float64 = 0.0, fz::Float64 = 0.0,
    )::NTuple{3, Float64} where {BS <: AbstractGeoShape}
    return _project_outside_body_shape(x, y, z, bshape, bblo, bbhi, dx_min, is_fake_2d, plo, xhi_safe)
end

function split_particles!(
        sp::PicParticles, grid::PICGrid, cfg::SplitMergeConfig;
        rng::AbstractRNG = Random.default_rng()
    )::Int
    if !cfg.enable_split
        return 0
    end
    grid.is_gpu && return _gpu_split_particles!(sp, grid, cfg, rng)
    return _split_particles_typed!(sp, grid, cfg, rng, grid.body_shape_eff)
end

@noinline function _split_particles_typed!(
        sp::PicParticles, grid::PICGrid, cfg::SplitMergeConfig, rng::AbstractRNG, bshape::BS,
    )::Int where {BS <: Union{Nothing, AbstractGeoShape}}
    nlev = n_levels(grid)
    is_fake_2d = grid.is_fake_2d
    my_rank = Int(AMReX.mpi_rank())
    ppc_target = sp.config.ppc[1] * sp.config.ppc[2] * (is_fake_2d ? 1 : sp.config.ppc[3])
    m_over_abs_q = sp.config.is_neutral ? sp.mass : (sp.mass / abs(sp.charge))
    use_body = grid.config.use_body && (bshape !== nothing || grid.config.body_radius > 0.0)
    bcenter = grid.config.body_center
    brad = grid.config.body_radius
    brad2 = brad * brad
    bblo = grid.body_aabb_lo
    bbhi = grid.body_aabb_hi
    n_split_ref = Ref(0)

    for lev in 0:(nlev - 1)
        plo = prob_lo(grid, lev)
        phi_lim = prob_hi(grid, lev)
        xhi_safe = (prevfloat(phi_lim[1]), prevfloat(phi_lim[2]), prevfloat(phi_lim[3]))
        dx = cell_size(grid, lev)
        dx_min = is_fake_2d ? min(dx[1], dx[2]) : min(dx[1], dx[2], dx[3])
        inv_dx = inv_cell_size(grid, lev)
        vol_cell = cell_volume(grid, lev)
        q_vac_cell = cfg.vacuum_density > 0.0 ? (cfg.vacuum_density * vol_cell / max(m_over_abs_q, 1.0e-300)) : 0.0
        cs = grid.cell_status[lev + 1]

        AMReX.each_fab(cs) do mfi, vbx, st_arr
            gidx = Int(AMReX.grid_index(mfi))
            tidx = Int(AMReX.local_tile_index(mfi))
            np = Int(AMReX.tile_num_particles(sp.pc, Int32(lev), Int32(gidx), Int32(tidx)))
            if np == 0
                return
            end

            idv = AMReX.tile_idcpu_vec(sp.pc, lev, gidx, tidx)
            pxv, pyv, pzv = AMReX.tile_pos_vecs(sp.pc, lev, gidx, tidx)
            qpv = AMReX.tile_real_vec(sp.pc, lev, gidx, tidx, iqp_)
            upv = AMReX.tile_real_vec(sp.pc, lev, gidx, tidx, iup_)
            vpv = AMReX.tile_real_vec(sp.pc, lev, gidx, tidx, ivp_)
            wpv = AMReX.tile_real_vec(sp.pc, lev, gidx, tidx, iwp_)
            supv = AMReX.tile_int_vec(sp.pc, lev, gidx, tidx, isupID_)

            # Bin active particle indices by cell (i, j, k) using a flat cell-linked-list
            rx, ry, rz = AMReX.bounds(vbx)
            rx0 = first(rx) - 1
            ry0 = first(ry) - 1
            rz0 = first(rz) - 1
            sc = sp.sm_scratch
            ncells = length(rx) * length(ry) * length(rz)
            length(sc.cell_head_buf) < ncells && resize!(sc.cell_head_buf, ncells)
            cell_head = reshape(view(sc.cell_head_buf, 1:ncells), length(rx), length(ry), length(rz))
            fill!(cell_head, 0)
            p_next = sc.p_next
            length(p_next) < np && resize!(p_next, np)
            fill!(view(p_next, 1:np), 0)
            @inbounds for p in 1:np
                if !AMReX.is_valid_idcpu(idv[p])
                    continue
                end
                ci = clamp(unsafe_trunc(Int, floor((pxv[p] - plo[1]) * inv_dx[1])), first(rx), last(rx))
                cj = clamp(unsafe_trunc(Int, floor((pyv[p] - plo[2]) * inv_dx[2])), first(ry), last(ry))
                ck = is_fake_2d ? 0 : clamp(unsafe_trunc(Int, floor((pzv[p] - plo[3]) * inv_dx[3])), first(rz), last(rz))
                cx, cy, cz = ci - rx0, cj - ry0, ck - rz0
                p_next[p] = cell_head[cx, cy, cz]
                cell_head[cx, cy, cz] = p
            end

            p_indices = sc.p_indices
            length(p_indices) < np && resize!(p_indices, np)
            new_idcpu = empty!(sc.new_idcpu)
            new_px = empty!(sc.new_px)
            new_py = empty!(sc.new_py)
            new_pz = empty!(sc.new_pz)
            new_qp = empty!(sc.new_qp)
            new_up = empty!(sc.new_up)
            new_vp = empty!(sc.new_vp)
            new_wp = empty!(sc.new_wp)
            new_sup = empty!(sc.new_sup)

            for ck in rz, cj in ry, ci in rx
                head = cell_head[ci - rx0, cj - ry0, ck - rz0]
                if head == 0
                    continue
                end
                ncell = 0
                curr = head
                @inbounds while curr != 0
                    ncell += 1
                    p_indices[ncell] = curr
                    curr = p_next[curr]
                end
                cell_p = @view p_indices[1:ncell]
                total_abs_q = 0.0
                max_abs_q = 0.0
                @inbounds for idx in 1:ncell
                    aq = abs(qpv[cell_p[idx]])
                    total_abs_q += aq
                    aq > max_abs_q && (max_abs_q = aq)
                end
                (q_vac_cell > 0.0 && total_abs_q <= q_vac_cell) && continue
                target_q = total_abs_q / max(1, ppc_target)
                q_thresh = cfg.split_limit * target_q
                if max_abs_q < q_thresh && ncell >= ppc_target
                    continue
                end

                # Sort descending by |qp| so heaviest particles are split first
                sort!(cell_p; by = p -> abs(qpv[p]), rev = true, alg = InsertionSort)

                cell_xlo = plo[1] + (ci + 0.05) * dx[1]
                cell_xhi = plo[1] + (ci + 0.95) * dx[1]
                cell_ylo = plo[2] + (cj + 0.05) * dx[2]
                cell_yhi = plo[2] + (cj + 0.95) * dx[2]
                cell_zlo = is_fake_2d ? 0.0 : (plo[3] + (ck + 0.05) * dx[3])
                cell_zhi = is_fake_2d ? 0.0 : (plo[3] + (ck + 0.95) * dx[3])

                for p in cell_p
                    if abs(qpv[p]) >= q_thresh || ncell < ppc_target
                        half_q = 0.5 * qpv[p]
                        qpv[p] = half_q

                        xp = pxv[p]
                        yp = pyv[p]
                        zp = is_fake_2d ? 0.0 : pzv[p]
                        if use_body
                            xp, yp, zp = _project_outside_body(
                                xp, yp, zp, bcenter, brad, bshape, bblo, bbhi, dx_min,
                                is_fake_2d, plo, xhi_safe,
                            )
                        end

                        # Small symmetric spatial displacement within the cell
                        jx = 0.1 * (rand(rng) - 0.5) * dx[1]
                        jy = 0.1 * (rand(rng) - 0.5) * dx[2]
                        jz = is_fake_2d ? 0.0 : (0.1 * (rand(rng) - 0.5) * dx[3])

                        x1 = clamp(xp - jx, cell_xlo, cell_xhi)
                        y1 = clamp(yp - jy, cell_ylo, cell_yhi)
                        z1 = is_fake_2d ? 0.0 : clamp(zp - jz, cell_zlo, cell_zhi)
                        x2 = clamp(xp + jx, cell_xlo, cell_xhi)
                        y2 = clamp(yp + jy, cell_ylo, cell_yhi)
                        z2 = is_fake_2d ? 0.0 : clamp(zp + jz, cell_zlo, cell_zhi)
                        if use_body && (
                                !_outside_body_sq(x1, y1, z1, bcenter, brad2, bshape, bblo, bbhi, is_fake_2d) ||
                                    !_outside_body_sq(x2, y2, z2, bcenter, brad2, bshape, bblo, bbhi, is_fake_2d)
                            )
                            x1 = xp; y1 = yp; z1 = zp
                            x2 = xp; y2 = yp; z2 = zp
                        end

                        pxv[p] = x1
                        pyv[p] = y1
                        if !is_fake_2d
                            pzv[p] = z1
                        end

                        push!(new_idcpu, AMReX.pack_idcpu(sp.next_id, my_rank))
                        sp.next_id += 1
                        push!(new_px, x2)
                        push!(new_py, y2)
                        push!(new_pz, z2)
                        push!(new_qp, half_q)
                        push!(new_up, upv[p])
                        push!(new_vp, vpv[p])
                        push!(new_wp, wpv[p])
                        push!(new_sup, supv[p])

                        ncell += 1
                        n_split_ref[] += 1
                    end
                end
            end

            n_add = length(new_idcpu)
            if n_add > 0
                AMReX.resize_tile!(sp.pc, Int32(lev), Int32(gidx), Int32(tidx), np + n_add)
                idv2 = AMReX.tile_idcpu_vec(sp.pc, lev, gidx, tidx)
                pxv2, pyv2, pzv2 = AMReX.tile_pos_vecs(sp.pc, lev, gidx, tidx)
                qpv2 = AMReX.tile_real_vec(sp.pc, lev, gidx, tidx, iqp_)
                upv2 = AMReX.tile_real_vec(sp.pc, lev, gidx, tidx, iup_)
                vpv2 = AMReX.tile_real_vec(sp.pc, lev, gidx, tidx, ivp_)
                wpv2 = AMReX.tile_real_vec(sp.pc, lev, gidx, tidx, iwp_)
                supv2 = AMReX.tile_int_vec(sp.pc, lev, gidx, tidx, isupID_)

                @inbounds for k in 1:n_add
                    dst = np + k
                    idv2[dst] = new_idcpu[k]
                    pxv2[dst] = new_px[k]
                    pyv2[dst] = new_py[k]
                    pzv2[dst] = new_pz[k]
                    qpv2[dst] = new_qp[k]
                    upv2[dst] = new_up[k]
                    vpv2[dst] = new_vp[k]
                    wpv2[dst] = new_wp[k]
                    supv2[dst] = new_sup[k]
                end
            end
        end
    end

    n_split_total = n_split_ref[]
    any_split = AMReX.parallel_nprocs() > 1 ?
        (AMReX.parallel_reduce_sum_long(Int64(n_split_total)) > 0) :
        (n_split_total > 0)
    if any_split
        AMReX.redistribute!(sp.pc)
    end
    return n_split_total
end

"""
    merge_cluster_exact!(p_cluster, pxv, pyv, pzv, qpv, upv, vpv, wpv, idv, is_fake_2d, rng; kwargs...)

Merge `m = length(p_cluster) >= 3` particles of matching charge sign into 2 particles
at indices `p_cluster[1]` and `p_cluster[2]` while marking `p_cluster[3:end]` invalid,
conserving total weight `Q`, center-of-mass position, 3-momentum `P`, and kinetic energy `K`
to machine precision. Optional keyword arguments enforce `max_weight_ratio` and
project the merged centroid outside `body_radius` when `use_body=true`.
"""
function merge_cluster_exact!(
        p_cluster::AbstractVector{Int},
        pxv::AbstractVector{Float64}, pyv::AbstractVector{Float64}, pzv::AbstractVector{Float64},
        qpv::AbstractVector{Float64}, upv::AbstractVector{Float64}, vpv::AbstractVector{Float64}, wpv::AbstractVector{Float64},
        idv::AbstractVector{UInt64}, is_fake_2d::Bool, rng::AbstractRNG;
        max_weight_ratio::Float64 = 0.0,
        use_body::Bool = false,
        body_center::NTuple{3, Float64} = (0.0, 0.0, 0.0),
        body_radius::Float64 = 0.0,
        body_shape::BS = nothing,
        body_aabb_lo::NTuple{3, Float64} = (0.0, 0.0, 0.0),
        body_aabb_hi::NTuple{3, Float64} = (0.0, 0.0, 0.0),
        dx_min::Float64 = 0.0,
        plo::NTuple{3, Float64} = (-Inf, -Inf, -Inf),
        xhi_safe::NTuple{3, Float64} = (Inf, Inf, Inf),
    ) where {BS <: Union{Nothing, AbstractGeoShape}}
    m = length(p_cluster)
    @assert m >= 3 "Cluster merge requires at least 3 particles"

    Q = 0.0
    x_bar, y_bar, z_bar = 0.0, 0.0, 0.0
    u_bar, v_bar, w_bar = 0.0, 0.0, 0.0
    min_w = Inf
    max_w = 0.0

    @inbounds for p in p_cluster
        q = qpv[p]
        aq = abs(q)
        aq < min_w && (min_w = aq)
        aq > max_w && (max_w = aq)
        Q += q
        x_bar += q * pxv[p]
        y_bar += q * pyv[p]
        z_bar += q * pzv[p]
        u_bar += q * upv[p]
        v_bar += q * vpv[p]
        w_bar += q * wpv[p]
    end
    if abs(Q) <= 1.0e-30
        return 0
    end
    if max_weight_ratio > 0.0 && (max_w / max(min_w, 1.0e-300)) > max_weight_ratio
        return 0
    end
    inv_Q = 1.0 / Q
    x_bar *= inv_Q
    y_bar *= inv_Q
    z_bar *= inv_Q
    u_bar *= inv_Q
    v_bar *= inv_Q
    w_bar *= inv_Q
    if use_body && (body_shape !== nothing || body_radius > 0.0) &&
            !_outside_body_sq(x_bar, y_bar, z_bar, body_center, body_radius * body_radius, body_shape, body_aabb_lo, body_aabb_hi, is_fake_2d)
        # Fallback outward direction from furthest particle if centroid sits on body_center
        fx, fy, fz = 1.0, 0.0, 0.0
        best_r2 = 0.0
        @inbounds for p in p_cluster
            dxp = pxv[p] - body_center[1]
            dyp = pyv[p] - body_center[2]
            dzp = is_fake_2d ? 0.0 : (pzv[p] - body_center[3])
            rp2 = dxp * dxp + dyp * dyp + dzp * dzp
            if rp2 > best_r2
                best_r2 = rp2; fx = dxp; fy = dyp; fz = dzp
            end
        end
        x_bar, y_bar, z_bar = _project_outside_body(
            x_bar, y_bar, z_bar, body_center, body_radius, body_shape, body_aabb_lo, body_aabb_hi, dx_min,
            is_fake_2d, plo, xhi_safe, fx, fy, fz,
        )
    end

    # Compute velocity dispersion sigma^2 = (1/Q) sum q_a ||u_a - u_bar||^2
    # and principal dispersion axis n_hat
    sig2 = 0.0
    nx, ny, nz = 0.0, 0.0, 0.0
    @inbounds begin
        p1 = p_cluster[1]
        du1 = upv[p1] - u_bar
        dv1 = vpv[p1] - v_bar
        dw1 = wpv[p1] - w_bar

        for p in p_cluster
            q = qpv[p]
            du = upv[p] - u_bar
            dv = vpv[p] - v_bar
            dw = wpv[p] - w_bar
            sig2 += q * (du * du + dv * dv + dw * dw)
            sgn = (du * du1 + dv * dv1 + dw * dw1) >= 0.0 ? 1.0 : -1.0
            nx += sgn * q * du
            ny += sgn * q * dv
            nz += sgn * q * dw
        end
    end
    sig2 = max(0.0, sig2 * inv_Q)
    sigma = sqrt(sig2)

    n_norm = sqrt(nx * nx + ny * ny + nz * nz)
    if n_norm > 1.0e-15
        nx /= n_norm
        ny /= n_norm
        nz /= n_norm
    else
        # Arbitrary unit vector
        phi_ang = 2π * rand(rng)
        nx, ny, nz = cos(phi_ang), sin(phi_ang), 0.0
    end

    # Assign merged pair to p_cluster[1] and p_cluster[2]
    pa = p_cluster[1]
    pb = p_cluster[2]
    half_Q = 0.5 * Q

    qpv[pa] = half_Q
    qpv[pb] = half_Q

    pxv[pa] = x_bar
    pyv[pa] = y_bar
    pzv[pa] = is_fake_2d ? 0.0 : z_bar

    pxv[pb] = x_bar
    pyv[pb] = y_bar
    pzv[pb] = is_fake_2d ? 0.0 : z_bar

    upv[pa] = u_bar + sigma * nx
    vpv[pa] = v_bar + sigma * ny
    wpv[pa] = w_bar + sigma * nz

    upv[pb] = u_bar - sigma * nx
    vpv[pb] = v_bar - sigma * ny
    wpv[pb] = w_bar - sigma * nz

    # Invalidate remaining particles in the cluster
    @inbounds for idx in 3:m
        idv[p_cluster[idx]] = AMReX.make_invalid_idcpu(idv[p_cluster[idx]])
    end
    return m - 2
end

"""
    merge_particles!(sp::PicParticles, grid::PICGrid, cfg::SplitMergeConfig; rng=Random.default_rng()) -> Int

Merge particles in cells where `N_cell > cfg.merge_limit * N_ppc` (e.g., 6-to-5 merging or general
`n_part_combine -> n_part_new` merging) while strictly conserving cell mass/charge, 3-momentum, and
kinetic energy. Returns the number of removed particles.
"""
function merge_particles!(
        sp::PicParticles, grid::PICGrid, cfg::SplitMergeConfig;
        rng::AbstractRNG = Random.default_rng()
    )::Int
    if !cfg.enable_merge
        return 0
    end
    grid.is_gpu && return _gpu_merge_particles!(sp, grid, cfg, rng)

    return _merge_particles_typed!(sp, grid, cfg, rng, grid.body_shape_eff)
end

@noinline function _merge_particles_typed!(
        sp::PicParticles, grid::PICGrid, cfg::SplitMergeConfig, rng::AbstractRNG, bshape::BS,
    )::Int where {BS <: Union{Nothing, AbstractGeoShape}}
    nlev = n_levels(grid)
    is_fake_2d = grid.is_fake_2d
    ppc_target = sp.config.ppc[1] * sp.config.ppc[2] * (is_fake_2d ? 1 : sp.config.ppc[3])
    max_cell_p = max(cfg.n_part_combine, ceil(Int, cfg.merge_limit * ppc_target))
    # Each elementary merge combines k_ elementary particles into 2 particles, reducing count by (n_part_combine - n_part_new)
    n_reduce_step = max(1, cfg.n_part_combine - cfg.n_part_new)
    k_elem = n_reduce_step + 2
    m_over_abs_q = sp.config.is_neutral ? sp.mass : (sp.mass / abs(sp.charge))
    use_body = grid.config.use_body && (bshape !== nothing || grid.config.body_radius > 0.0)
    bcenter = grid.config.body_center
    brad = grid.config.body_radius
    bblo = grid.body_aabb_lo
    bbhi = grid.body_aabb_hi
    max_w_ratio = cfg.max_weight_ratio
    n_removed_ref = Ref(0)

    for lev in 0:(nlev - 1)
        plo = prob_lo(grid, lev)
        phi_lim = prob_hi(grid, lev)
        xhi_safe = (prevfloat(phi_lim[1]), prevfloat(phi_lim[2]), prevfloat(phi_lim[3]))
        dx = cell_size(grid, lev)
        dx_min = is_fake_2d ? min(dx[1], dx[2]) : min(dx[1], dx[2], dx[3])
        inv_dx = inv_cell_size(grid, lev)
        vol_cell = cell_volume(grid, lev)
        q_vac_cell = cfg.vacuum_density > 0.0 ? (cfg.vacuum_density * vol_cell / max(m_over_abs_q, 1.0e-300)) : 0.0
        cs = grid.cell_status[lev + 1]

        AMReX.each_fab(cs) do mfi, vbx, _
            gidx = Int(AMReX.grid_index(mfi))
            tidx = Int(AMReX.local_tile_index(mfi))
            np = Int(AMReX.tile_num_particles(sp.pc, Int32(lev), Int32(gidx), Int32(tidx)))
            if np < k_elem
                return
            end

            idv = AMReX.tile_idcpu_vec(sp.pc, lev, gidx, tidx)
            pxv, pyv, pzv = AMReX.tile_pos_vecs(sp.pc, lev, gidx, tidx)
            qpv = AMReX.tile_real_vec(sp.pc, lev, gidx, tidx, iqp_)
            upv = AMReX.tile_real_vec(sp.pc, lev, gidx, tidx, iup_)
            vpv = AMReX.tile_real_vec(sp.pc, lev, gidx, tidx, ivp_)
            wpv = AMReX.tile_real_vec(sp.pc, lev, gidx, tidx, iwp_)

            rx, ry, rz = AMReX.bounds(vbx)
            rx0 = first(rx) - 1
            ry0 = first(ry) - 1
            rz0 = first(rz) - 1
            sc = sp.sm_scratch
            ncells = length(rx) * length(ry) * length(rz)
            length(sc.cell_head_buf) < ncells && resize!(sc.cell_head_buf, ncells)
            cell_head = reshape(view(sc.cell_head_buf, 1:ncells), length(rx), length(ry), length(rz))
            fill!(cell_head, 0)
            p_next = sc.p_next
            length(p_next) < np && resize!(p_next, np)
            fill!(view(p_next, 1:np), 0)
            @inbounds for p in 1:np
                if !AMReX.is_valid_idcpu(idv[p])
                    continue
                end
                ci = clamp(unsafe_trunc(Int, floor((pxv[p] - plo[1]) * inv_dx[1])), first(rx), last(rx))
                cj = clamp(unsafe_trunc(Int, floor((pyv[p] - plo[2]) * inv_dx[2])), first(ry), last(ry))
                ck = is_fake_2d ? 0 : clamp(unsafe_trunc(Int, floor((pzv[p] - plo[3]) * inv_dx[3])), first(rz), last(rz))
                cx, cy, cz = ci - rx0, cj - ry0, ck - rz0
                p_next[p] = cell_head[cx, cy, cz]
                cell_head[cx, cy, cz] = p
            end

            p_indices = sc.p_indices
            length(p_indices) < np && resize!(p_indices, np)
            n_removed_tile = 0
            for ck in rz, cj in ry, ci in rx
                head = cell_head[ci - rx0, cj - ry0, ck - rz0]
                if head == 0
                    continue
                end
                ncell = 0
                curr = head
                @inbounds while curr != 0
                    ncell += 1
                    p_indices[ncell] = curr
                    curr = p_next[curr]
                end
                if ncell <= max_cell_p
                    continue
                end
                cell_p = @view p_indices[1:ncell]
                if q_vac_cell > 0.0
                    total_abs_q = 0.0
                    @inbounds for p in cell_p
                        total_abs_q += abs(qpv[p])
                    end
                    total_abs_q <= q_vac_cell && continue
                end
                # Sort by ascending |qp| and velocity proximity so lightest/closest particles merge first
                sort!(cell_p; by = p -> (abs(qpv[p]), upv[p] + vpv[p] + wpv[p]), alg = QuickSort)

                idx_start = 1
                n_cur = ncell
                while n_cur > max_cell_p && (idx_start + k_elem - 1) <= ncell
                    cluster = @view cell_p[idx_start:(idx_start + k_elem - 1)]
                    removed = merge_cluster_exact!(
                        cluster, pxv, pyv, pzv, qpv, upv, vpv, wpv, idv, is_fake_2d, rng;
                        max_weight_ratio = max_w_ratio,
                        use_body = use_body,
                        body_center = bcenter,
                        body_radius = brad,
                        body_shape = bshape,
                        body_aabb_lo = bblo,
                        body_aabb_hi = bbhi,
                        dx_min = dx_min,
                        plo = plo,
                        xhi_safe = xhi_safe,
                    )
                    n_removed_tile += removed
                    n_cur -= removed
                    idx_start += k_elem
                end
            end
            n_removed_ref[] += n_removed_tile
        end
    end

    n_removed_total = n_removed_ref[]
    any_removed = AMReX.parallel_nprocs() > 1 ?
        (AMReX.parallel_reduce_sum_long(Int64(n_removed_total)) > 0) :
        (n_removed_total > 0)
    if any_removed
        AMReX.redistribute!(sp.pc)
    end
    return n_removed_total
end

# ---------------------------------------------------------------------------
# Multi-Level AMR Coarse-Fine Field & Particle Synchronization
# ---------------------------------------------------------------------------

"""
    sync_amr_fields!(grid::PICGrid, center_B::Vector{AMReX.JlMultiFab},
                     node_B::Vector{AMReX.JlMultiFab}, node_E::Vector{AMReX.JlMultiFab},
                     field_bc::FieldBCConfig)

Synchronize multi-level electromagnetic fields across coarse-fine AMR interfaces:
1. Fine-to-coarse restriction (`average_down!` for `center_B`, `average_down_nodal!` for `node_B` and `node_E`).
2. Coarse-to-fine ghost patch prolongation (`interp_from_coarse_to_fine!` with `CellConservativeLinear`
   and `NodeBilinear`).
"""
function sync_amr_fields!(
        grid::PICGrid,
        center_B::AbstractVector{<:AMReX.JlMultiFab},
        node_B::AbstractVector{<:AMReX.JlMultiFab},
        node_E::AbstractVector{<:AMReX.JlMultiFab},
        field_bc::FieldBCConfig;
        time::Float64 = 0.0,
        disc_bc::Union{Nothing, DiscontinuityBC} = nothing,
        wave_bc::Union{Nothing, WaveBoundaryManager} = nothing,
        b0::Union{Nothing, IntrinsicB0Fields} = nothing,
        ionosphere = nothing,
        is_hybrid::Bool = false,
        sync_center_B::Bool = true,
    )
    _with_gpu_stream(grid; sync_on_exit = true) do
        nlev = n_levels(grid)
        if nlev <= 1
            apply_center_B_bc!(grid, 0, center_B[1], field_bc; time = time, wave_bc = wave_bc, disc_bc = disc_bc, b0 = b0)
            apply_node_B_bc!(grid, 0, node_B[1], field_bc; time = time, wave_bc = wave_bc, disc_bc = disc_bc, b0 = b0)
            apply_node_E_bc!(
                grid, 0, node_E[1], field_bc;
                time = time, wave_bc = wave_bc, disc_bc = disc_bc,
                ionosphere = ionosphere, b0 = b0, is_hybrid = is_hybrid,
            )
            return nothing
        end

        # 1. Fine-to-coarse average down from finest level to level 0
        for flev in (nlev - 1):-1:1
            clev = flev - 1
            rx, ry, rz = Int32.(AMReX.ref_ratio_tuple(grid.amr, clev))
            cgeom = AMReX.geometry(grid, clev)
            fgeom = AMReX.geometry(grid, flev)
            if sync_center_B
                AMReX.average_down!(
                    center_B[flev + 1], center_B[clev + 1],
                    fgeom, cgeom,
                    Int32(0), Int32(3), rx, ry, rz
                )
            end
            AMReX.average_down_nodal!(
                node_B[flev + 1], node_B[clev + 1],
                rx, ry, rz, Int32(0)
            )
            AMReX.average_down_nodal!(
                node_E[flev + 1], node_E[clev + 1],
                rx, ry, rz, Int32(0)
            )
        end

        # 2. Coarse-to-fine ghost prolongation (preserving fine interiors) and boundary fill
        for lev in 0:(nlev - 1)
            if lev > 0
                clev = lev - 1
                rr = Int32.(AMReX.ref_ratio_tuple(grid.amr, clev))
                cgeom = AMReX.geometry(grid, clev)
                fgeom = AMReX.geometry(grid, lev)
                if sync_center_B
                    AMReX.fill_patch_two_levels!(
                        center_B[lev + 1], 0.0,
                        center_B[lev], center_B[lev + 1],
                        0, 0, 3,
                        cgeom, fgeom, rr, AMReX.CellConservativeLinear,
                    )
                end
                AMReX.fill_patch_two_levels!(
                    node_B[lev + 1], 0.0,
                    node_B[lev], node_B[lev + 1],
                    0, 0, 3,
                    cgeom, fgeom, rr, AMReX.NodeBilinear,
                )
                AMReX.fill_patch_two_levels!(
                    node_E[lev + 1], 0.0,
                    node_E[lev], node_E[lev + 1],
                    0, 0, 3,
                    cgeom, fgeom, rr, AMReX.NodeBilinear,
                )
            end
            if sync_center_B || lev == 0
                apply_center_B_bc!(
                    grid, lev, center_B[lev + 1], field_bc;
                    time = time, wave_bc = wave_bc, disc_bc = disc_bc, b0 = b0, clamp_lev_boundary = (lev == 0),
                )
            end
            apply_node_B_bc!(
                grid, lev, node_B[lev + 1], field_bc;
                time = time, wave_bc = wave_bc, disc_bc = disc_bc, b0 = b0, clamp_lev_boundary = (lev == 0),
            )
            apply_node_E_bc!(
                grid, lev, node_E[lev + 1], field_bc;
                time = time, wave_bc = wave_bc, disc_bc = disc_bc,
                clamp_lev_boundary = (lev == 0), ionosphere = ionosphere,
                b0 = b0, is_hybrid = is_hybrid,
            )
        end
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Dynamic AMR Regridding & Particle-Weighted Load Balancing
# ---------------------------------------------------------------------------

const _PICSim = Union{HybridSimulation, ImplicitPICSimulation, ExplicitPICSimulation}

@inline _sim_ionosphere(sim::HybridSimulation) = sim.ionosphere
@inline _sim_ionosphere(sim::ImplicitPICSimulation) = sim.ionosphere
@inline _sim_ionosphere(::ExplicitPICSimulation) = nothing
@inline _sim_is_hybrid(::HybridSimulation) = true
@inline _sim_is_hybrid(::Union{ImplicitPICSimulation, ExplicitPICSimulation}) = false

@inline function _refresh_pic_moments!(sim::HybridSimulation)
    sum_all_species_moments!(sim)
    save_current_moments_to_prev!(sim)
    return nothing
end
@inline _refresh_pic_moments!(sim::ImplicitPICSimulation) = (sum_implicit_species_moments!(sim); nothing)
@inline _refresh_pic_moments!(sim::ExplicitPICSimulation) = (sum_explicit_species_moments!(sim); nothing)

function _redistribute_all_species!(sim::_PICSim)
    for sp in sim.species
        empty!(sp.backups)
        empty!(sp.active_backup_keys)
        AMReX.redistribute!(sp.pc)
        AMReX.reserve_and_resize_data!(sp.pc)
    end
    return nothing
end

function _transfer_level_field!(
        new_vec::AbstractVector{<:AMReX.JlMultiFab},
        old_vec::AbstractVector{<:AMReX.JlMultiFab},
        grid::PICGrid,
        ncomp::Int,
        interp_type::AMReX.InterpType,
    )
    new_nlev = length(new_vec)
    old_nlev = length(old_vec)
    for lev in 0:(new_nlev - 1)
        fgeom = geometry(grid, lev)
        if lev == 0
            ng = min(Int(AMReX.n_grow(new_vec[1])), Int(AMReX.n_grow(old_vec[1])))
            AMReX.parallel_copy!(
                new_vec[1], old_vec[1], fgeom;
                ncomp = ncomp, snghost = ng, dnghost = ng, outer_to_inner = true,
            )
        else
            clev = lev - 1
            rr = Int32.(AMReX.ref_ratio_tuple(grid.amr, clev))
            AMReX.interp_from_coarse_to_fine!(
                new_vec[lev], new_vec[lev + 1],
                0, ncomp, rr,
                geometry(grid, clev), fgeom,
                interp_type, 0,
            )
            if lev < old_nlev
                ng = min(Int(AMReX.n_grow(new_vec[lev + 1])), Int(AMReX.n_grow(old_vec[lev + 1])))
                AMReX.parallel_copy!(
                    new_vec[lev + 1], old_vec[lev + 1], fgeom;
                    ncomp = ncomp, snghost = ng, dnghost = ng, outer_to_inner = true,
                )
            end
        end
        AMReX.fill_boundary!(new_vec[lev + 1], fgeom)
    end
    return nothing
end

function _copy_existing_level_field!(
        new_vec::AbstractVector{<:AMReX.JlMultiFab},
        old_vec::AbstractVector{<:AMReX.JlMultiFab},
        grid::PICGrid,
        ncomp::Int,
    )
    for lev in 0:(length(new_vec) - 1)
        geom = geometry(grid, lev)
        ng = min(Int(AMReX.n_grow(new_vec[lev + 1])), Int(AMReX.n_grow(old_vec[lev + 1])))
        AMReX.parallel_copy!(
            new_vec[lev + 1], old_vec[lev + 1], geom;
            ncomp = ncomp, snghost = ng, dnghost = ng, outer_to_inner = true,
        )
        AMReX.fill_boundary!(new_vec[lev + 1], geom)
    end
    return nothing
end

"""
    regrid_pic!(sim, tag_cb=nothing; base_lev=0, load_balance=false,
                particle_weight=1.0, strategy=:knapsack)

Dynamically rebuild the AMR mesh hierarchy above `base_lev` using optional tagging callback
`tag_cb(lev, tags, time)` (plus any registered static refinement shapes on `sim.grid.amr`),
reallocate and transfer all electromagnetic/fluid fields across the new grid hierarchy,
redistribute all particle species, and refresh moments. Optionally invokes
[`load_balance_pic!`](@ref) immediately after regridding.
"""
function regrid_pic!(
        sim::_PICSim,
        tag_cb::Union{Nothing, Function} = nothing;
        base_lev::Int = 0,
        load_balance::Bool = false,
        particle_weight::Float64 = 1.0,
        strategy::Symbol = :knapsack,
    )
    grid = sim.grid
    if grid.config.max_level <= 0
        if load_balance
            load_balance_pic!(sim; particle_weight = particle_weight, strategy = strategy)
        end
        return sim
    end

    _with_gpu_stream(grid; sync_on_exit = true) do
        if n_levels(grid) > 1
            sync_amr_fields!(
                grid, sim.center_B, sim.node_B, sim.node_E, sim.field_bc;
                time = sim.time, disc_bc = sim.disc_bc, wave_bc = sim.wave_bc, b0 = sim.b0,
                ionosphere = _sim_ionosphere(sim), is_hybrid = _sim_is_hybrid(sim),
            )
        end

        old_cB = sim.center_B
        old_nB = sim.node_B
        old_nE = sim.node_E
        old_cPe = sim isa HybridSimulation ? sim.center_Pe_state : nothing
        old_cHyp = sim isa ExplicitPICSimulation ? nothing : sim.center_hyp_phi

        if tag_cb !== nothing
            AMReX.on_error_est!(tag_cb, grid.amr)
        end
        try
            AMReX.regrid_levels!(grid.amr, base_lev, sim.time)
        finally
            if tag_cb !== nothing
                AMReX.on_error_est!(nothing, grid.amr)
            end
        end

        new_geoms = AMReX.cache_level_geometries(grid.amr)
        resize!(grid.geoms, length(new_geoms))
        Base.copy!(grid.geoms, new_geoms)
        rebuild_status_masks!(grid)
        reallocate_fields!(sim)

        _transfer_level_field!(sim.center_B, old_cB, grid, 3, AMReX.CellConservativeLinear)
        _transfer_level_field!(sim.node_B, old_nB, grid, 3, AMReX.NodeBilinear)
        _transfer_level_field!(sim.node_E, old_nE, grid, 3, AMReX.NodeBilinear)
        if old_cPe !== nothing && !isempty(old_cPe) && !isempty(sim.center_Pe_state)
            _transfer_level_field!(sim.center_Pe_state, old_cPe, grid, 1, AMReX.CellConservativeLinear)
        end
        if old_cHyp !== nothing && !isempty(old_cHyp) && !isempty(sim.center_hyp_phi)
            _transfer_level_field!(sim.center_hyp_phi, old_cHyp, grid, 1, AMReX.CellConservativeLinear)
        end

        sync_amr_fields!(
            grid, sim.center_B, sim.node_B, sim.node_E, sim.field_bc;
            time = sim.time, disc_bc = sim.disc_bc, wave_bc = sim.wave_bc, b0 = sim.b0,
            ionosphere = _sim_ionosphere(sim), is_hybrid = _sim_is_hybrid(sim),
        )
        if old_cPe !== nothing && !isempty(old_cPe) && !isempty(sim.center_Pe_state)
            for lev in 0:(n_levels(grid) - 1)
                apply_pe_zero_gradient_bc!(grid, lev, sim.center_Pe_state[lev + 1])
            end
        end

        _redistribute_all_species!(sim)
        _refresh_pic_moments!(sim)
    end

    if load_balance
        load_balance_pic!(sim; particle_weight = particle_weight, strategy = strategy)
    end
    return sim
end

"""
    load_balance_pic!(sim; particle_weight=1.0, strategy=:knapsack)

Compute particle-weighted per-box computational costs `n_cells + particle_weight * n_particles`
across all AMR levels, reassign `DistributionMapping` using `:knapsack` (`make_knapsack_dmap`)
or `:sfc` (`make_sfc_dmap`), redistribute all fields and particles across MPI ranks, and
refresh moments.
"""
function load_balance_pic!(
        sim::_PICSim;
        particle_weight::Float64 = 1.0,
        strategy::Symbol = :knapsack,
    )
    (strategy === :knapsack || strategy === :sfc) || throw(
        ArgumentError("load_balance_pic!: strategy must be :knapsack or :sfc (got :$strategy)")
    )
    particle_weight >= 0.0 || throw(
        ArgumentError("load_balance_pic!: particle_weight must be >= 0 (got $particle_weight)")
    )

    grid = sim.grid
    nlev = n_levels(grid)
    _with_gpu_stream(grid; sync_on_exit = true) do
        old_cB = sim.center_B
        old_nB = sim.node_B
        old_nE = sim.node_E
        old_cPe = sim isa HybridSimulation ? sim.center_Pe_state : nothing
        old_cHyp = sim isa ExplicitPICSimulation ? nothing : sim.center_hyp_phi
        old_prev = sim isa HybridSimulation ? sim.node_plasma_prev : nothing
        old_cmm_old = (sim isa ImplicitPICSimulation && sim.divE_cmm !== nothing && sim.divE_cmm.initialized_old) ?
            sim.divE_cmm.center_charge_old : nothing

        for lev in 0:(nlev - 1)
            ba = AMReX.box_array(grid.amr, Int32(lev))
            nboxes = Int(AMReX.size(ba))
            part_counts = zeros(Float64, nboxes)
            for sp in sim.species
                AMReX.each_particle_tile(sp.pc, lev) do pti
                    bidx = Int(AMReX.grid_index(pti)) + 1
                    if 1 <= bidx <= nboxes
                        part_counts[bidx] += Float64(AMReX.num_particles(pti))
                    end
                end
            end
            if AMReX.parallel_nprocs() > 1
                AMReX.parallel_reduce_sum_real_vec!(part_counts)
            end

            costs = Vector{Float64}(undef, nboxes)
            @inbounds for b in 1:nboxes
                bx = AMReX.get_box(ba, Int32(b - 1))
                rx, ry, rz = AMReX.bounds(bx)
                ncells = length(rx) * length(ry) * length(rz)
                costs[b] = max(1.0, Float64(ncells) + particle_weight * part_counts[b])
            end

            dm = strategy === :sfc ? AMReX.make_sfc_dmap(costs, ba) : AMReX.make_knapsack_dmap(costs)
            AMReX.set_dmap!(grid.amr, Int32(lev), dm)
        end

        rebuild_status_masks!(grid)
        reallocate_fields!(sim)

        _copy_existing_level_field!(sim.center_B, old_cB, grid, 3)
        _copy_existing_level_field!(sim.node_B, old_nB, grid, 3)
        _copy_existing_level_field!(sim.node_E, old_nE, grid, 3)
        if old_cPe !== nothing && !isempty(old_cPe) && !isempty(sim.center_Pe_state)
            _copy_existing_level_field!(sim.center_Pe_state, old_cPe, grid, 1)
        end
        if old_cHyp !== nothing && !isempty(old_cHyp) && !isempty(sim.center_hyp_phi)
            _copy_existing_level_field!(sim.center_hyp_phi, old_cHyp, grid, 1)
        end
        # Preserve previous-step moments across load-balance migration (#277)
        if old_prev !== nothing && sim isa HybridSimulation
            for s in eachindex(old_prev)
                if !isempty(old_prev[s]) && s <= length(sim.node_plasma_prev) && !isempty(sim.node_plasma_prev[s])
                    _copy_existing_level_field!(sim.node_plasma_prev[s], old_prev[s], grid, nHybridMomentsComps)
                end
            end
        end
        if old_cmm_old !== nothing && sim isa ImplicitPICSimulation
            cmm_new = _ensure_divE_cmm!(sim)
            _copy_existing_level_field!(cmm_new.center_charge_old, old_cmm_old, grid, 1)
            cmm_new.initialized_old = true
        end

        use_divfree_faraday = (sim isa ImplicitPICSimulation) && nlev > 1 &&
            (sim.solver_cfg.use_curl_upwind_B || sim.solver_cfg.composite_amr)
        if !use_divfree_faraday
            sync_amr_fields!(
                grid, sim.center_B, sim.node_B, sim.node_E, sim.field_bc;
                time = sim.time, disc_bc = sim.disc_bc, wave_bc = sim.wave_bc, b0 = sim.b0,
                ionosphere = _sim_ionosphere(sim), is_hybrid = _sim_is_hybrid(sim),
            )
        end
        if old_cPe !== nothing && !isempty(old_cPe) && !isempty(sim.center_Pe_state)
            for lev in 0:(nlev - 1)
                apply_pe_zero_gradient_bc!(grid, lev, sim.center_Pe_state[lev + 1])
            end
        end

        _redistribute_all_species!(sim)
        if sim isa HybridSimulation
            sum_all_species_moments!(sim)
        else
            _refresh_pic_moments!(sim)
        end
    end
    return sim
end

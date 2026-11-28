# Particle Splitting, Conservative Merging (M -> N_new, e.g. 6-to-5) & Multi-Level AMR Synchronization
# Matching FLEKS ParticlesResample.cpp and Grid.cpp

"""
    split_particles!(sp::PicParticles, grid::PICGrid, cfg::SplitMergeConfig; rng=Random.default_rng()) -> Int

Split overweight particles cell-by-cell when a particle's weight `|qp|` exceeds `cfg.split_limit` times
the target per-particle weight in that cell (or when cell particle count is below target).
Strictly conserves total mass/charge, 3-momentum, and kinetic energy.
Returns the number of newly created child particles.
"""
function split_particles!(
        sp::PicParticles, grid::PICGrid, cfg::SplitMergeConfig;
        rng::AbstractRNG = Random.default_rng()
    )::Int
    if !cfg.enable_split
        return 0
    end

    nlev = n_levels(grid)
    is_fake_2d = grid.is_fake_2d
    my_rank = Int(AMReX.mpi_rank())
    ppc_target = sp.config.ppc[1] * sp.config.ppc[2] * (is_fake_2d ? 1 : sp.config.ppc[3])
    n_split_ref = Ref(0)

    for lev in 0:(nlev - 1)
        plo = prob_lo(grid, lev)
        dx = cell_size(grid, lev)
        inv_dx = inv_cell_size(grid, lev)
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
                        zp = pzv[p]

                        # Small symmetric spatial displacement within the cell
                        jx = 0.1 * (rand(rng) - 0.5) * dx[1]
                        jy = 0.1 * (rand(rng) - 0.5) * dx[2]
                        jz = is_fake_2d ? 0.0 : (0.1 * (rand(rng) - 0.5) * dx[3])

                        pxv[p] = clamp(xp - jx, cell_xlo, cell_xhi)
                        pyv[p] = clamp(yp - jy, cell_ylo, cell_yhi)
                        if !is_fake_2d
                            pzv[p] = clamp(zp - jz, cell_zlo, cell_zhi)
                        end

                        push!(new_idcpu, AMReX.pack_idcpu(sp.next_id, my_rank))
                        sp.next_id += 1
                        push!(new_px, clamp(xp + jx, cell_xlo, cell_xhi))
                        push!(new_py, clamp(yp + jy, cell_ylo, cell_yhi))
                        push!(new_pz, is_fake_2d ? 0.0 : clamp(zp + jz, cell_zlo, cell_zhi))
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
    if n_split_total > 0
        AMReX.redistribute!(sp.pc)
    end
    return n_split_total
end

"""
    merge_cluster_exact!(p_cluster, pxv, pyv, pzv, qpv, upv, vpv, wpv, idv, is_fake_2d, rng)

Merge `m = length(p_cluster) >= 3` particles of matching charge sign into 2 particles
at indices `p_cluster[1]` and `p_cluster[2]` while marking `p_cluster[3:end]` invalid,
conserving total weight `Q`, center-of-mass position, 3-momentum `P`, and kinetic energy `K`
to machine precision.
"""
function merge_cluster_exact!(
        p_cluster::AbstractVector{Int},
        pxv::AbstractVector{Float64}, pyv::AbstractVector{Float64}, pzv::AbstractVector{Float64},
        qpv::AbstractVector{Float64}, upv::AbstractVector{Float64}, vpv::AbstractVector{Float64}, wpv::AbstractVector{Float64},
        idv::AbstractVector{UInt64}, is_fake_2d::Bool, rng::AbstractRNG
    )
    m = length(p_cluster)
    @assert m >= 3 "Cluster merge requires at least 3 particles"

    Q = 0.0
    x_bar, y_bar, z_bar = 0.0, 0.0, 0.0
    u_bar, v_bar, w_bar = 0.0, 0.0, 0.0

    @inbounds for p in p_cluster
        q = qpv[p]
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
    inv_Q = 1.0 / Q
    x_bar *= inv_Q
    y_bar *= inv_Q
    z_bar *= inv_Q
    u_bar *= inv_Q
    v_bar *= inv_Q
    w_bar *= inv_Q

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
        phi = 2π * rand(rng)
        nx, ny, nz = cos(phi), sin(phi), 0.0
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

    nlev = n_levels(grid)
    is_fake_2d = grid.is_fake_2d
    ppc_target = sp.config.ppc[1] * sp.config.ppc[2] * (is_fake_2d ? 1 : sp.config.ppc[3])
    max_cell_p = max(cfg.n_part_combine, ceil(Int, cfg.merge_limit * ppc_target))
    # Each elementary merge combines k_ elementary particles into 2 particles, reducing count by (n_part_combine - n_part_new)
    n_reduce_step = max(1, cfg.n_part_combine - cfg.n_part_new)
    k_elem = n_reduce_step + 2
    n_removed_ref = Ref(0)

    for lev in 0:(nlev - 1)
        plo = prob_lo(grid, lev)
        inv_dx = inv_cell_size(grid, lev)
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
                # Sort by ascending |qp| and velocity proximity so lightest/closest particles merge first
                sort!(cell_p; by = p -> (abs(qpv[p]), upv[p] + vpv[p] + wpv[p]), alg = QuickSort)

                idx_start = 1
                n_cur = ncell
                while n_cur > max_cell_p && (idx_start + k_elem - 1) <= ncell
                    cluster = @view cell_p[idx_start:(idx_start + k_elem - 1)]
                    removed = merge_cluster_exact!(
                        cluster, pxv, pyv, pzv, qpv, upv, vpv, wpv, idv, is_fake_2d, rng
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
    if n_removed_total > 0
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
        field_bc::FieldBCConfig
    )
    nlev = n_levels(grid)
    if nlev <= 1
        apply_center_B_bc!(grid, 0, center_B[1], field_bc)
        apply_node_B_bc!(grid, 0, node_B[1], field_bc)
        apply_node_E_bc!(grid, 0, node_E[1], field_bc)
        return nothing
    end

    # 1. Fine-to-coarse average down from finest level to level 0
    for flev in (nlev - 1):-1:1
        clev = flev - 1
        rx, ry, rz = Int32.(AMReX.ref_ratio_tuple(grid.amr, clev))
        cgeom = AMReX.geometry(grid, clev)
        fgeom = AMReX.geometry(grid, flev)
        AMReX.average_down!(
            center_B[flev + 1], center_B[clev + 1],
            fgeom, cgeom,
            Int32(0), Int32(3), rx, ry, rz
        )
        AMReX.average_down_nodal!(
            node_B[flev + 1], node_B[clev + 1],
            rx, ry, rz, Int32(0)
        )
        AMReX.average_down_nodal!(
            node_E[flev + 1], node_E[clev + 1],
            rx, ry, rz, Int32(0)
        )
    end

    # 2. Coarse-to-fine prolongation and boundary fill from level 0 to finest level
    for lev in 0:(nlev - 1)
        apply_center_B_bc!(grid, lev, center_B[lev + 1], field_bc)
        apply_node_B_bc!(grid, lev, node_B[lev + 1], field_bc)
        apply_node_E_bc!(grid, lev, node_E[lev + 1], field_bc)

        if lev > 0
            clev = lev - 1
            rx, ry, rz = Int32.(AMReX.ref_ratio_tuple(grid.amr, clev))
            cgeom = AMReX.geometry(grid, clev)
            fgeom = AMReX.geometry(grid, lev)
            ng_c = Int32(AMReX.n_grow(center_B[lev + 1]))
            ng_n = Int32(AMReX.n_grow(node_B[lev + 1]))
            AMReX.interp_from_coarse_to_fine!(
                center_B[lev], center_B[lev + 1],
                Int32(0), Int32(3),
                rx, ry, rz,
                cgeom, fgeom,
                Int32(AMReX.CellConservativeLinear), ng_c
            )
            AMReX.interp_from_coarse_to_fine!(
                node_B[lev], node_B[lev + 1],
                Int32(0), Int32(3),
                rx, ry, rz,
                cgeom, fgeom,
                Int32(AMReX.NodeBilinear), ng_n
            )
            AMReX.interp_from_coarse_to_fine!(
                node_E[lev], node_E[lev + 1],
                Int32(0), Int32(3),
                rx, ry, rz,
                cgeom, fgeom,
                Int32(AMReX.NodeBilinear), ng_n
            )
            apply_center_B_bc!(grid, lev, center_B[lev + 1], field_bc)
            apply_node_B_bc!(grid, lev, node_B[lev + 1], field_bc)
            apply_node_E_bc!(grid, lev, node_E[lev + 1], field_bc)
        end
    end
    return nothing
end

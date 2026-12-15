# GPU KernelAbstractions ports for particle initialization, pushers,
# atomic Esirkepov current deposition, atomic 14-moment deposition,
# predictor-corrector D2D backups, half-stage advance, and buffer pruning.

# ---------------------------------------------------------------------------
# Atomic Current & Moment Deposition Helpers
# ---------------------------------------------------------------------------

@inline function _deposit_esirkepov_atomic!(
        j_arr::AMReX.OffsetDeviceArray4{FT},
        x0::NTuple{3, FT}, x1::NTuple{3, FT},
        q::FT, v_out::FT,
        plo::NTuple{3, FT}, inv_dx::NTuple{3, FT}, dx::NTuple{3, FT},
        inv_dt::FT, inv_vol::FT, is_fake_2d::Bool, ::Val{1},
    )::Bool where {FT <: AbstractFloat}
    ok1, base1, n1, S0_1, DS_1 = LP._esirkepov_1d(x0[1], x1[1], plo[1], inv_dx[1])
    ok1 || return false
    ok2, base2, n2, S0_2, DS_2 = LP._esirkepov_1d(x0[2], x1[2], plo[2], inv_dx[2])
    ok2 || return false

    z0 = zero(FT)
    half = FT(0.5)
    three = FT(3.0)

    if is_fake_2d
        coef1 = -q * dx[1] * inv_dt * inv_vol
        @inbounds for ie in 1:n2
            wt = S0_2[ie] + half * DS_2[ie]
            f_prev = z0
            f_cum = z0
            idx2 = base2 + ie - 1
            for a in 1:n1
                f_cum += coef1 * DS_1[a] * wt
                j_node = half * (f_cum + f_prev)
                f_prev = f_cum
                j_node == z0 && continue
                _atomic_add_od4!(j_arr, base1 + a - 1, idx2, 0, 1, j_node)
            end
        end

        coef2 = -q * dx[2] * inv_dt * inv_vol
        @inbounds for jf in 1:n1
            wt = S0_1[jf] + half * DS_1[jf]
            f_prev = z0
            f_cum = z0
            idx1 = base1 + jf - 1
            for a in 1:n2
                f_cum += coef2 * DS_2[a] * wt
                j_node = half * (f_cum + f_prev)
                f_prev = f_cum
                j_node == z0 && continue
                _atomic_add_od4!(j_arr, idx1, base2 + a - 1, 0, 2, j_node)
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
                w = s01 * s02 + half * ds1 * s02 + half * s01 * ds2 + ds1 * ds2 / three
                w != z0 && _atomic_add_od4!(j_arr, idx1, base2 + b - 1, 0, 3, coef3 * w)
            end
        end
        return true
    end

    ok3, base3, n3, S0_3, DS_3 = LP._esirkepov_1d(x0[3], x1[3], plo[3], inv_dx[3])
    ok3 || return false

    bases = (base1, base2, base3)
    ns = (n1, n2, n3)
    S0 = (S0_1, S0_2, S0_3)
    DS = (DS_1, DS_2, DS_3)

    @inbounds for d in 1:3
        e = mod1(d + 1, 3)
        f = mod1(d + 2, 3)
        coef = -q * dx[d] * inv_dt * inv_vol
        DS_d = DS[d]
        S0_e = S0[e]; S0_f = S0[f]
        DS_e = DS[e]; DS_f = DS[f]
        for ie in 1:ns[e], jf in 1:ns[f]
            s0e = S0_e[ie]; s0f = S0_f[jf]; dse = DS_e[ie]; dsf = DS_f[jf]
            wt = s0e * s0f + half * dse * s0f + half * s0e * dsf + dse * dsf / three
            f_prev = z0
            f_cum = z0
            for a in 1:ns[d]
                f_cum += coef * DS_d[a] * wt
                j_node = half * (f_cum + f_prev)
                f_prev = f_cum
                j_node == z0 && continue
                idx1 = d == 1 ? (bases[1] + a - 1) : (e == 1 ? (bases[1] + ie - 1) : (bases[1] + jf - 1))
                idx2 = d == 2 ? (bases[2] + a - 1) : (e == 2 ? (bases[2] + ie - 1) : (bases[2] + jf - 1))
                idx3 = d == 3 ? (bases[3] + a - 1) : (e == 3 ? (bases[3] + ie - 1) : (bases[3] + jf - 1))
                _atomic_add_od4!(j_arr, idx1, idx2, idx3, d, j_node)
            end
        end
    end
    return true
end

@inline function _deposit_esirkepov_atomic!(
        j_arr::AMReX.OffsetDeviceArray4{FT},
        x0::NTuple{3, FT}, x1::NTuple{3, FT},
        q::FT, v_out::FT,
        plo::NTuple{3, FT}, inv_dx::NTuple{3, FT}, dx::NTuple{3, FT},
        inv_dt::FT, inv_vol::FT, is_fake_2d::Bool, ::Val{Order},
    )::Bool where {FT <: AbstractFloat, Order}
    ok1, base1, n1, S0_1, DS_1 = LP._esirkepov_1d_bspline(x0[1], x1[1], plo[1], inv_dx[1], Val(Order))
    ok1 || return false
    ok2, base2, n2, S0_2, DS_2 = LP._esirkepov_1d_bspline(x0[2], x1[2], plo[2], inv_dx[2], Val(Order))
    ok2 || return false

    z0 = zero(FT)
    half = FT(0.5)
    three = FT(3.0)

    if is_fake_2d
        coef1 = -q * dx[1] * inv_dt * inv_vol
        @inbounds for ie in 1:n2
            wt = S0_2[ie] + half * DS_2[ie]
            f_prev = z0
            f_cum = z0
            idx2 = base2 + ie - 1
            for a in 1:n1
                f_cum += coef1 * DS_1[a] * wt
                j_node = half * (f_cum + f_prev)
                f_prev = f_cum
                j_node == z0 && continue
                _atomic_add_od4!(j_arr, base1 + a - 1, idx2, 0, 1, j_node)
            end
        end

        coef2 = -q * dx[2] * inv_dt * inv_vol
        @inbounds for jf in 1:n1
            wt = S0_1[jf] + half * DS_1[jf]
            f_prev = z0
            f_cum = z0
            idx1 = base1 + jf - 1
            for a in 1:n2
                f_cum += coef2 * DS_2[a] * wt
                j_node = half * (f_cum + f_prev)
                f_prev = f_cum
                j_node == z0 && continue
                _atomic_add_od4!(j_arr, idx1, base2 + a - 1, 0, 2, j_node)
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
                w = s01 * s02 + half * ds1 * s02 + half * s01 * ds2 + ds1 * ds2 / three
                w != z0 && _atomic_add_od4!(j_arr, idx1, base2 + b - 1, 0, 3, coef3 * w)
            end
        end
        return true
    end

    ok3, base3, n3, S0_3, DS_3 = LP._esirkepov_1d_bspline(x0[3], x1[3], plo[3], inv_dx[3], Val(Order))
    ok3 || return false

    bases = (base1, base2, base3)
    ns = (n1, n2, n3)
    S0 = (S0_1, S0_2, S0_3)
    DS = (DS_1, DS_2, DS_3)

    @inbounds for d in 1:3
        e = mod1(d + 1, 3)
        f = mod1(d + 2, 3)
        coef = -q * dx[d] * inv_dt * inv_vol
        DS_d = DS[d]
        S0_e = S0[e]; S0_f = S0[f]
        DS_e = DS[e]; DS_f = DS[f]
        for ie in 1:ns[e], jf in 1:ns[f]
            s0e = S0_e[ie]; s0f = S0_f[jf]; dse = DS_e[ie]; dsf = DS_f[jf]
            wt = s0e * s0f + half * dse * s0f + half * s0e * dsf + dse * dsf / three
            f_prev = z0
            f_cum = z0
            for a in 1:ns[d]
                f_cum += coef * DS_d[a] * wt
                j_node = half * (f_cum + f_prev)
                f_prev = f_cum
                j_node == z0 && continue
                idx1 = d == 1 ? (bases[1] + a - 1) : (e == 1 ? (bases[1] + ie - 1) : (bases[1] + jf - 1))
                idx2 = d == 2 ? (bases[2] + a - 1) : (e == 2 ? (bases[2] + ie - 1) : (bases[2] + jf - 1))
                idx3 = d == 3 ? (bases[3] + a - 1) : (e == 3 ? (bases[3] + ie - 1) : (bases[3] + jf - 1))
                _atomic_add_od4!(j_arr, idx1, idx2, idx3, d, j_node)
            end
        end
    end
    return true
end

@inline function _deposit_node_moments_atomic!(
        mom_arr::AMReX.OffsetDeviceArray4{FT},
        x::FT, y::FT, z::FT,
        plo::NTuple{3, FT}, inv_dx::NTuple{3, FT},
        vals::NTuple{N, FT}, is_fake_2d::Bool, ::Val{1},
    ) where {FT <: AbstractFloat, N}
    (i0, j0, k0), _, weights = LP.find_node_interpolation_cic(x, y, z, plo, inv_dx, is_fake_2d)
    w_lo, w_hi = weights
    w000, w100, w010, w110 = w_lo
    z0 = zero(FT)
    @inbounds for c in 1:N
        vc = vals[c]
        vc == z0 && continue
        w000 != z0 && _atomic_add_od4!(mom_arr, i0, j0, k0, c, w000 * vc)
        w100 != z0 && _atomic_add_od4!(mom_arr, i0 + 1, j0, k0, c, w100 * vc)
        w010 != z0 && _atomic_add_od4!(mom_arr, i0, j0 + 1, k0, c, w010 * vc)
        w110 != z0 && _atomic_add_od4!(mom_arr, i0 + 1, j0 + 1, k0, c, w110 * vc)
    end
    if !is_fake_2d
        w001, w101, w011, w111 = w_hi
        k1 = k0 + 1
        @inbounds for c in 1:N
            vc = vals[c]
            vc == z0 && continue
            w001 != z0 && _atomic_add_od4!(mom_arr, i0, j0, k1, c, w001 * vc)
            w101 != z0 && _atomic_add_od4!(mom_arr, i0 + 1, j0, k1, c, w101 * vc)
            w011 != z0 && _atomic_add_od4!(mom_arr, i0, j0 + 1, k1, c, w011 * vc)
            w111 != z0 && _atomic_add_od4!(mom_arr, i0 + 1, j0 + 1, k1, c, w111 * vc)
        end
    end
    return nothing
end

@inline function _deposit_node_moments_atomic!(
        mom_arr::AMReX.OffsetDeviceArray4{FT},
        x::FT, y::FT, z::FT,
        plo::NTuple{3, FT}, inv_dx::NTuple{3, FT},
        vals::NTuple{N, FT}, is_fake_2d::Bool, ::Val{Order},
    ) where {FT <: AbstractFloat, N, Order}
    bx, wx = LP.bspline_weights_1d((x - plo[1]) * inv_dx[1], Val(Order))
    by, wy = LP.bspline_weights_1d((y - plo[2]) * inv_dx[2], Val(Order))
    n_pts = Order + 1
    z0 = zero(FT)
    if is_fake_2d
        @inbounds for jj in 1:n_pts
            wyj = wy[jj]
            j = by + jj - 1
            for ii in 1:n_pts
                wijk = wx[ii] * wyj
                wijk == z0 && continue
                i = bx + ii - 1
                for c in 1:N
                    vc = vals[c]
                    vc != z0 && _atomic_add_od4!(mom_arr, i, j, 0, c, wijk * vc)
                end
            end
        end
    else
        bz, wz = LP.bspline_weights_1d((z - plo[3]) * inv_dx[3], Val(Order))
        @inbounds for kk in 1:n_pts
            wzk = wz[kk]
            k = bz + kk - 1
            for jj in 1:n_pts
                wyjk = wy[jj] * wzk
                j = by + jj - 1
                for ii in 1:n_pts
                    wijk = wx[ii] * wyjk
                    wijk == z0 && continue
                    i = bx + ii - 1
                    for c in 1:N
                        vc = vals[c]
                        vc != z0 && _atomic_add_od4!(mom_arr, i, j, k, c, wijk * vc)
                    end
                end
            end
        end
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Particle Population & Buffer Refresh
# ---------------------------------------------------------------------------

function LP._gpu_populate_particles_cells!(
        sp::LP.PicParticles, grid::LP.PICGrid, sample_vel!::SV,
        density_fn::FD, weight_mod_fn::FW, rng, random_pos::Bool, allow_quiet_start::Bool,
    )::Int where {SV, FD, FW}
    return _gpu_populate_particles_cells_typed!(
        sp, grid, sample_vel!, density_fn, weight_mod_fn, rng, random_pos, allow_quiet_start,
        grid.body_shape_eff,
    )
end

@noinline function _gpu_populate_particles_cells_typed!(
        sp::LP.PicParticles, grid::LP.PICGrid, sample_vel!::SV,
        density_fn::FD, weight_mod_fn::FW, rng, random_pos::Bool, allow_quiet_start::Bool,
        bshape::BS,
    )::Int where {SV, FD, FW, BS <: Union{Nothing, LP.AbstractGeoShape}}
    nlev = LP.n_levels(grid)
    ppc = sp.config.ppc
    nx_p = ppc[1]; ny_p = ppc[2]; nz_p = grid.is_fake_2d ? 1 : ppc[3]
    npcel = nx_p * ny_p * nz_p
    npcel <= 0 && return 0

    my_rank = Int(AMReX.mpi_rank())
    abs_q_over_m = sp.config.is_neutral ? 1.0 : (abs(sp.charge) / sp.mass)
    use_body = grid.config.use_body
    bcenter = grid.config.body_center
    brad2 = grid.config.body_radius^2
    bblo = grid.body_aabb_lo
    bbhi = grid.body_aabb_hi
    total = 0

    _with_ext_stream(; sync_on_exit = true) do
        backend = _grid_backend(grid)
        for lev in 0:(nlev - 1)
            cs = grid.cell_status[lev + 1]
            pinned_cs = AMReX.pinned_imultifab(cs)
            AMReX.copy_mf_to_host!(pinned_cs, cs; nghost = 0, sync = true)
            plo = LP.prob_lo(grid, lev)
            dx = LP.cell_size(grid, lev)
            vol = LP.cell_volume(grid, lev)
            vol_per_part = sp.qom_sign * abs_q_over_m * vol / npcel

            AMReX.each_fab(pinned_cs; tiling = false) do mfi, vbx, status_arr
                grid_idx = Int(AMReX.grid_index(mfi))
                tile_idx = Int(AMReX.local_tile_index(mfi))
                rx, ry, rz = AMReX.bounds(vbx)

                px_new = Float64[]; py_new = Float64[]; pz_new = Float64[]
                qp_new = Float64[]; up_new = Float64[]; vp_new = Float64[]; wp_new = Float64[]
                idcpu_new = UInt64[]; sup_new = Int32[]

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
                        x0 = plo[1] + (i + (ii + 0.5) / nx_p) * dx[1]
                        y0 = plo[2] + (j + (jj + 0.5) / ny_p) * dx[2]
                        z0 = grid.is_fake_2d ? 0.0 : (plo[3] + (k + (kk + 0.5) / nz_p) * dx[3])

                        if use_quiet_pair
                            if !has_pair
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
                            if LP._point_inside_body(xp, yp, zb, bcenter, brad2, bshape, bblo, bbhi, grid.is_fake_2d)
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

                        push!(px_new, xp); push!(py_new, yp); push!(pz_new, zp)
                        push!(qp_new, qp); push!(up_new, vx); push!(vp_new, vy); push!(wp_new, vz)
                        push!(idcpu_new, AMReX.pack_idcpu(sp.next_id, my_rank))
                        push!(sup_new, Int32(sp.species_id))
                        sp.next_id += 1
                    end
                end

                total += _upload_and_scatter_particles!(
                    sp, backend, lev, grid_idx, tile_idx, idcpu_new,
                    px_new, py_new, pz_new, qp_new, up_new, vp_new, wp_new, sup_new,
                )
            end
        end
        AMReX.redistribute!(sp.pc)
    end
    return total
end

function LP._gpu_populate_cells_from_arrays!(
        sp::LP.PicParticles, grid::LP.PICGrid, rho_mfs, u_mfs, uth_mfs, cell_pred::F,
        weight_scale::Float64, rng, random_pos::Bool, redistribute::Bool,
    )::Int where {F}
    nlev = LP.n_levels(grid)
    ppc = sp.config.ppc
    nx_p = ppc[1]; ny_p = ppc[2]; nz_p = grid.is_fake_2d ? 1 : ppc[3]
    npcel = nx_p * ny_p * nz_p
    npcel <= 0 && return 0

    my_rank = Int(AMReX.mpi_rank())
    abs_q_over_m = sp.config.is_neutral ? 1.0 : (abs(sp.charge) / sp.mass)
    total = 0

    _with_ext_stream(; sync_on_exit = true) do
        backend = _grid_backend(grid)
        for lev in 0:(nlev - 1)
            cs = grid.cell_status[lev + 1]
            pinned_cs = AMReX.pinned_imultifab(cs)
            pinned_rho = AMReX.pinned_multifab(rho_mfs[lev + 1])
            pinned_u = AMReX.pinned_multifab(u_mfs[lev + 1])
            pinned_uth = AMReX.pinned_multifab(uth_mfs[lev + 1])
            AMReX.copy_mf_to_host!(pinned_cs, cs; nghost = 0, sync = false)
            AMReX.copy_mf_to_host!(pinned_rho, rho_mfs[lev + 1]; nghost = 0, sync = false)
            AMReX.copy_mf_to_host!(pinned_u, u_mfs[lev + 1]; nghost = 0, sync = false)
            AMReX.copy_mf_to_host!(pinned_uth, uth_mfs[lev + 1]; nghost = 0, sync = true)

            plo = LP.prob_lo(grid, lev)
            dx = LP.cell_size(grid, lev)
            vol = LP.cell_volume(grid, lev)
            vol_per_part = sp.qom_sign * abs_q_over_m * vol / npcel

            AMReX.each_fab(pinned_cs; tiling = false) do mfi, vbx, status_arr
                grid_idx = Int(AMReX.grid_index(mfi))
                tile_idx = Int(AMReX.local_tile_index(mfi))
                rx, ry, rz = AMReX.bounds(vbx)
                rho_arr = AMReX.array4(pinned_rho, mfi)
                u_arr = AMReX.array4(pinned_u, mfi)
                uth_arr = AMReX.array4(pinned_uth, mfi)

                px_new = Float64[]; py_new = Float64[]; pz_new = Float64[]
                qp_new = Float64[]; up_new = Float64[]; vp_new = Float64[]; wp_new = Float64[]
                idcpu_new = UInt64[]; sup_new = Int32[]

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
                                ut_cached = (uth[1] * randn(rng), uth[2] * randn(rng), uth[3] * randn(rng))
                                ut = ut_cached
                                has_pair = true
                            else
                                ut = (-ut_cached[1], -ut_cached[2], -ut_cached[3])
                                has_pair = false
                            end
                        else
                            ut = (uth[1] * randn(rng), uth[2] * randn(rng), uth[3] * randn(rng))
                        end
                        push!(px_new, xp); push!(py_new, yp); push!(pz_new, zp)
                        push!(qp_new, qp)
                        push!(up_new, ub[1] + ut[1]); push!(vp_new, ub[2] + ut[2]); push!(wp_new, ub[3] + ut[3])
                        push!(idcpu_new, AMReX.pack_idcpu(sp.next_id, my_rank))
                        push!(sup_new, Int32(sp.species_id))
                        sp.next_id += 1
                    end
                end

                total += _upload_and_scatter_particles!(
                    sp, backend, lev, grid_idx, tile_idx, idcpu_new,
                    px_new, py_new, pz_new, qp_new, up_new, vp_new, wp_new, sup_new,
                )
            end
        end
        if redistribute
            AMReX.redistribute!(sp.pc)
        end
    end
    return total
end

@kernel function _prune_buffer_tile_kernel!(
        soa, status_arr, @Const(np::Int),
        @Const(rx_lo::Int), @Const(rx_hi::Int),
        @Const(ry_lo::Int), @Const(ry_hi::Int),
        @Const(rz_lo::Int), @Const(rz_hi::Int),
        @Const(plo::NTuple{3, FT}), @Const(inv_dx::NTuple{3, FT}),
        @Const(is_fake_2d::Bool), @Const(prune_exterior::Bool), @Const(refresh_buffer::Bool),
    ) where {FT <: AbstractFloat}
    p = @index(Global, Linear)
    @inbounds if p <= np
        id = soa.idcpu[p]
        if AMReX.is_valid_idcpu(id)
            ic = clamp(floor(Int, (soa.px[p] - plo[1]) * inv_dx[1]), rx_lo, rx_hi)
            jc = clamp(floor(Int, (soa.py[p] - plo[2]) * inv_dx[2]), ry_lo, ry_hi)
            kc = is_fake_2d ? rz_lo : clamp(floor(Int, (soa.pz[p] - plo[3]) * inv_dx[3]), rz_lo, rz_hi)
            st = status_arr[ic, jc, kc, 1]
            in_act = Bit.is_kinetic_active(st)
            in_buf = Bit.is_kinetic_buffer(st)
            drop = (prune_exterior && !(in_act || in_buf)) ||
                (refresh_buffer && in_buf && !in_act) ||
                Bit.is_refined(st) || Bit.is_body(st)
            if drop
                soa.idcpu[p] = AMReX.make_invalid_idcpu(id)
            end
        end
    end
end

function LP._gpu_prune_and_refresh_buffer_particles!(
        sp::LP.PicParticles, grid::LP.PICGrid, rho_mfs, u_mfs, uth_mfs,
        prune_exterior::Bool, refresh_buffer::Bool, weight_scale::Float64, rng, random_pos::Bool,
    )::Int
    _with_ext_stream(; sync_on_exit = true) do
        backend = _grid_backend(grid)
        if prune_exterior || refresh_buffer
            nlev = LP.n_levels(grid)
            for lev in 0:(nlev - 1)
                cs = grid.cell_status[lev + 1]
                plo = LP.prob_lo(grid, lev)
                inv_dx = LP.inv_cell_size(grid, lev)
                AMReX.each_fab(cs; tiling = false) do mfi, vbx, _
                    gidx = Int(AMReX.grid_index(mfi))
                    tidx = Int(AMReX.local_tile_index(mfi))
                    np = Int(AMReX.tile_num_particles(sp.pc, Int32(lev), Int32(gidx), Int32(tidx)))
                    np == 0 && return nothing
                    rx, ry, rz = AMReX.bounds(vbx)
                    status_arr = AMReX.device_iarray4(cs, mfi)
                    soa = AMReX.device_soa_views(sp.pc, lev, gidx, tidx, Val(4), Val(1))
                    _prune_buffer_tile_kernel!(backend, 256)(
                        soa, status_arr, np,
                        first(rx), last(rx), first(ry), last(ry), first(rz), last(rz),
                        _PT.(plo), _PT.(inv_dx), grid.is_fake_2d, prune_exterior, refresh_buffer;
                        ndrange = np,
                    )
                end
            end
            AMReX.redistribute!(sp.pc)
        end
    end
    if refresh_buffer
        return LP.populate_cells_from_arrays!(
            sp, grid, rho_mfs, u_mfs, uth_mfs,
            st -> Bit.is_kinetic_buffer(st) && !Bit.is_kinetic_active(st);
            weight_scale = weight_scale, rng = rng, random_pos = random_pos, redistribute = true,
        )
    end
    return 0
end

# ---------------------------------------------------------------------------
# Predictor-Corrector D2D Particle Backups & BeamIC Split
# ---------------------------------------------------------------------------

function LP._gpu_save_particles_for_pc!(sp::LP.PicParticles, grid::LP.PICGrid)::Nothing
    _with_ext_stream(; sync_on_exit = true) do
        backend = _grid_backend(grid)
        cache = _get_pc_backup_cache(sp, backend)
        empty!(cache.active_keys)
        nlev = LP.n_levels(grid)
        for lev in 0:(nlev - 1)
            AMReX.each_particle_tile(sp.pc, lev) do pti
                gidx = Int(AMReX.grid_index(pti))
                tidx = Int(AMReX.local_tile_index(pti))
                key = (lev, gidx, tidx)
                soa = AMReX.device_soa_views(pti, Val(4), Val(0))
                np = soa.np
                b = _ensure_tile_backup(cache, key, np)
                if np > 0
                    _copy_soa_to_backup_kernel!(backend, 256)(
                        b.idcpu, b.px, b.py, b.pz, b.qp, b.up, b.vp, b.wp,
                        soa, np; ndrange = np,
                    )
                end
                push!(cache.active_keys, key)
            end
        end
        if !isempty(sp.inject_flux_acc) || !isempty(sp.inject_flux_acc_backup)
            Base.copy!(sp.inject_flux_acc_backup, sp.inject_flux_acc)
        end
    end
    return nothing
end

function LP._gpu_restore_particles_from_pc!(sp::LP.PicParticles, grid::LP.PICGrid)::Nothing
    _with_ext_stream(; sync_on_exit = true) do
        backend = _grid_backend(grid)
        cache = _get_pc_backup_cache(sp, backend)
        for key in cache.active_keys
            lev, gidx, tidx = key
            b = cache.tiles[key]
            np = b.np
            AMReX.resize_tile!(sp.pc, Int32(lev), Int32(gidx), Int32(tidx), np)
            if np > 0
                soa = AMReX.device_soa_views(sp.pc, lev, gidx, tidx, Val(4), Val(0))
                _copy_backup_to_soa_kernel!(backend, 256)(
                    soa, b.idcpu, b.px, b.py, b.pz, b.qp, b.up, b.vp, b.wp, np;
                    ndrange = np,
                )
            end
        end
        if !isempty(sp.inject_flux_acc) || !isempty(sp.inject_flux_acc_backup)
            Base.copy!(sp.inject_flux_acc, sp.inject_flux_acc_backup)
            AMReX.each_particle_tile(sp.pc, 0) do pti
                gidx = Int(AMReX.grid_index(pti))
                tidx = Int(AMReX.local_tile_index(pti))
                if !((0, gidx, tidx) in cache.active_keys)
                    AMReX.resize_tile!(sp.pc, Int32(0), Int32(gidx), Int32(tidx), 0)
                end
            end
        end
    end
    return nothing
end

@kernel function _beam_split_kernel!(
        soa, @Const(np::Int), @Const(npc::Int), @Const(nbeam::Int),
        @Const(wb::FT), @Const(wr::FT),
        @Const(dvx::FT), @Const(dvy::FT), @Const(dvz::FT),
    ) where {FT <: AbstractFloat}
    p = @index(Global, Linear)
    @inbounds if p <= np
        if (p - 1) % npc < nbeam
            soa.real[2][p] += dvx
            soa.real[3][p] += dvy
            soa.real[4][p] += dvz
            soa.real[1][p] *= wb
        else
            soa.real[1][p] *= wr
        end
    end
end

function LP._gpu_apply_beam_split!(sp::LP.PicParticles, grid::LP.PICGrid, ic)::Nothing
    ppc = sp.config.ppc
    npc = ppc[1] * ppc[2] * (grid.is_fake_2d ? 1 : ppc[3])
    nbeam = floor(Int, npc * ic.ratio)
    (nbeam < 1 || nbeam >= npc) && throw(
        ArgumentError("BeamIC: ratio * particles-per-cell must give between 1 and npc-1 beam particles"),
    )
    wb = ic.ratio * npc / nbeam
    wr = (1 - ic.ratio) * npc / (npc - nbeam)
    ub = sp.config.u_bulk
    dvx = ic.velocity[1] - ub[1]
    dvy = ic.velocity[2] - ub[2]
    dvz = ic.velocity[3] - ub[3]
    _with_ext_stream(; sync_on_exit = true) do
        backend = _grid_backend(grid)
        for lev in 0:(LP.n_levels(grid) - 1)
            AMReX.each_particle_tile(sp.pc, lev) do pti
                soa = AMReX.device_soa_views(pti, Val(4), Val(0))
                np = soa.np
                np == 0 && return nothing
                _beam_split_kernel!(backend, 256)(
                    soa, np, npc, nbeam, _PT(wb), _PT(wr), _PT(dvx), _PT(dvy), _PT(dvz); ndrange = np,
                )
            end
        end
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Push Particles + Esirkepov Current Deposition + Half-Stage Position Update
# ---------------------------------------------------------------------------

@kernel function _push_particles_tile_kernel!(
        E_arr, B_arr, j_arr, @Const(has_current::Bool),
        soa, @Const(np::Int),
        @Const(plo::NTuple{3, FT}), @Const(phi::NTuple{3, FT}),
        @Const(dx::NTuple{3, FT}), @Const(inv_dx::NTuple{3, FT}), @Const(inv_vol::FT),
        @Const(dt::FT), @Const(dt_loc::FT), @Const(inv_dt::FT),
        @Const(qdto2mc::FT), @Const(q_factor::FT),
        @Const(push_stage::Int), @Const(is_neutral::Bool), @Const(is_fake_2d::Bool),
        @Const(is_per::NTuple{3, Bool}),
        @Const(use_body::Bool), @Const(bcenter::NTuple{3, FT}),
        @Const(body_radius::FT), @Const(brad2::FT),
        @Const(bshape::BS), @Const(bblo::NTuple{3, FT}), @Const(bbhi::NTuple{3, FT}), @Const(dx_min::FT),
        @Const(pbc::LP.ParticleBCConfig), @Const(trial_only::Bool),
        @Const(relativistic::Bool), @Const(pusher::LP.PusherType),
        shape_val::Val{Order}, @Const(defer_body_bc::Bool),
    ) where {FT <: AbstractFloat, Order, BS <: Union{Nothing, LP.AbstractGeoShape}}
    p = @index(Global, Linear)
    @inbounds if p <= np
        id = soa.idcpu[p]
        if AMReX.is_valid_idcpu(id)
            z0 = zero(FT)
            one_t = one(FT)
            half = FT(0.5)
            two = FT(2.0)
            xp = soa.px[p]
            yp = soa.py[p]
            zp = is_fake_2d ? z0 : soa.pz[p]
            u_start = soa.real[2][p]
            v_start = soa.real[3][p]
            w_start = soa.real[4][p]

            if is_neutral
                if !trial_only
                    if relativistic
                        inv_g0 = one_t / sqrt(one_t + u_start * u_start + v_start * v_start + w_start * w_start)
                        soa.px[p] = xp + (u_start * inv_g0) * dt
                        soa.py[p] = yp + (v_start * inv_g0) * dt
                        if !is_fake_2d
                            soa.pz[p] = zp + (w_start * inv_g0) * dt
                        end
                    else
                        soa.px[p] = xp + u_start * dt
                        soa.py[p] = yp + v_start * dt
                        if !is_fake_2d
                            soa.pz[p] = zp + w_start * dt
                        end
                    end
                    LP.apply_particle_domain_bc!(
                        soa.px, soa.py, soa.pz, soa.real[2], soa.real[3], soa.real[4], soa.idcpu, p,
                        plo, phi, is_per, pbc, is_fake_2d,
                    )
                end
            else
                if relativistic
                    inv_g0 = one_t / sqrt(one_t + u_start * u_start + v_start * v_start + w_start * w_start)
                    vx0 = u_start * inv_g0
                    vy0 = v_start * inv_g0
                    vz0 = w_start * inv_g0

                    x_eval = push_stage == 2 ? (xp + half * vx0 * dt) : xp
                    y_eval = push_stage == 2 ? (yp + half * vy0 * dt) : yp
                    z_eval = (!is_fake_2d && push_stage == 2) ? (zp + half * vz0 * dt) : zp

                    ex, ey, ez = LP.interpolate_node_vector_bspline(E_arr, x_eval, y_eval, z_eval, plo, inv_dx, is_fake_2d, shape_val)
                    bx, by, bz = LP.interpolate_node_vector_bspline(B_arr, x_eval, y_eval, z_eval, plo, inv_dx, is_fake_2d, shape_val)

                    unp1, vnp1, wnp1 = LP.push_velocity_4vel(
                        pusher, u_start, v_start, w_start, ex, ey, ez, bx, by, bz, qdto2mc,
                    )
                    inv_g1 = one_t / sqrt(one_t + unp1 * unp1 + vnp1 * vnp1 + wnp1 * wnp1)
                    vx1 = unp1 * inv_g1
                    vy1 = vnp1 * inv_g1
                    vz1 = wnp1 * inv_g1

                    u_drift = push_stage > 0 ? half * (vx0 + vx1) : vx1
                    v_drift = push_stage > 0 ? half * (vy0 + vy1) : vy1
                    w_drift = push_stage > 0 ? half * (vz0 + vz1) : vz1
                else
                    x_eval = push_stage == 2 ? (xp + half * u_start * dt) : xp
                    y_eval = push_stage == 2 ? (yp + half * v_start * dt) : yp
                    z_eval = (!is_fake_2d && push_stage == 2) ? (zp + half * w_start * dt) : zp

                    ex, ey, ez = LP.interpolate_node_vector_bspline(E_arr, x_eval, y_eval, z_eval, plo, inv_dx, is_fake_2d, shape_val)
                    bx, by, bz = LP.interpolate_node_vector_bspline(B_arr, x_eval, y_eval, z_eval, plo, inv_dx, is_fake_2d, shape_val)

                    unp1, vnp1, wnp1 = LP.boris_push_nonrelativistic(
                        u_start, v_start, w_start, ex, ey, ez, bx, by, bz, qdto2mc,
                    )

                    u_drift = push_stage > 0 ? half * (u_start + unp1) : unp1
                    v_drift = push_stage > 0 ? half * (v_start + vnp1) : vnp1
                    w_drift = push_stage > 0 ? half * (w_start + wnp1) : wnp1
                end

                x_new = xp + u_drift * dt_loc
                y_new = yp + v_drift * dt_loc
                z_new = is_fake_2d ? z0 : (zp + w_drift * dt_loc)

                if has_current
                    _deposit_esirkepov_atomic!(
                        j_arr, (xp, yp, zp), (x_new, y_new, z_new),
                        q_factor * soa.real[1][p], w_drift * dt_loc * inv_dt,
                        plo, inv_dx, dx, inv_dt, inv_vol, is_fake_2d, shape_val,
                    )
                end

                if !trial_only
                    soa.real[2][p] = unp1
                    soa.real[3][p] = vnp1
                    soa.real[4][p] = wnp1
                    soa.px[p] = x_new
                    soa.py[p] = y_new
                    if !is_fake_2d
                        soa.pz[p] = z_new
                    end

                    absorbed = false
                    if use_body && !(defer_body_bc && !is_neutral)
                        absorbed, xb, yb, zb, ub, vb, wb = LP._apply_particle_body_bc(
                            x_new, y_new, z_new, unp1, vnp1, wnp1,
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

function LP._gpu_push_particles_impl!(
        sp::LP.PicParticles, grid::LP.PICGrid,
        node_E, node_B,
        dt::Float64, dt_next::Float64, push_stage::Int,
        pbc::LP.ParticleBCConfig, current_mf,
        trial_only::Bool, relativistic::Bool, pusher::LP.PusherType, shape_val::Val{Order},
        defer_body_bc::Bool, do_redistribute::Bool,
    )::Nothing where {Order}
    nlev = LP.n_levels(grid)
    qdto2mc = sp.qom * 0.5 * dt
    dt_loc = 0.5 * (dt + dt_next)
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
            E_mf = node_E[lev + 1]
            B_mf = node_B[lev + 1]

            if has_current
                AMReX.set_val!(current_mf[lev + 1], 0.0)
            end

            AMReX.each_fab(E_mf; tiling = false) do mfi, _, _
                gidx = Int(AMReX.grid_index(mfi))
                tidx = Int(AMReX.local_tile_index(mfi))
                np = Int(AMReX.tile_num_particles(sp.pc, Int32(lev), Int32(gidx), Int32(tidx)))
                np == 0 && return nothing
                E_arr = AMReX.device_array4(E_mf, mfi)
                B_arr = AMReX.device_array4(B_mf, mfi)
                j_arr = has_current ? AMReX.device_array4(current_mf[lev + 1], mfi) : E_arr
                soa = AMReX.device_soa_views(sp.pc, lev, gidx, tidx, Val(4), Val(0))
                _push_particles_tile_kernel!(backend, 256)(
                    E_arr, B_arr, j_arr, has_current, soa, np,
                    _FT.(plo), _FT.(phi), _FT.(dx), _FT.(inv_dx), _FT(inv_vol),
                    _FT(dt), _FT(dt_loc), _FT(inv_dt), _FT(qdto2mc), _FT(q_factor),
                    push_stage, is_neutral, is_fake_2d, is_per,
                    use_body, _FT.(bcenter), _FT(body_radius), _FT(brad2),
                    bshape_dev, _FT.(bblo), _FT.(bbhi), _FT(dx_min),
                    pbc, trial_only,
                    relativistic, pusher, shape_val, defer_body_bc;
                    ndrange = np,
                )
            end

            if has_current
                geom = LP.geometry(grid, lev)
                LP.fold_wall_ghost_nodes!(grid, lev, current_mf[lev + 1], pbc)
                AMReX.sum_boundary!(current_mf[lev + 1], geom)
                AMReX.fill_boundary!(current_mf[lev + 1], geom)
            end
        end

        if !trial_only && do_redistribute
            AMReX.redistribute!(sp.pc)
        end
    end
    return nothing
end

@kernel function _half_stage_pos_kernel!(
        soa, @Const(np::Int), @Const(dt_loc::FT),
        @Const(plo::NTuple{3, FT}), @Const(phi::NTuple{3, FT}),
        @Const(is_per::NTuple{3, Bool}), @Const(pbc::LP.ParticleBCConfig), @Const(is_fake_2d::Bool),
    ) where {FT <: AbstractFloat}
    p = @index(Global, Linear)
    @inbounds if p <= np
        id = soa.idcpu[p]
        if AMReX.is_valid_idcpu(id)
            soa.px[p] += soa.real[2][p] * dt_loc
            soa.py[p] += soa.real[3][p] * dt_loc
            if !is_fake_2d
                soa.pz[p] += soa.real[4][p] * dt_loc
            end
            LP.apply_particle_domain_bc!(
                soa.px, soa.py, soa.pz, soa.real[2], soa.real[3], soa.real[4], soa.idcpu, p,
                plo, phi, is_per, pbc, is_fake_2d,
            )
        end
    end
end

function LP._gpu_update_position_to_half_stage!(
        sp::LP.PicParticles, grid::LP.PICGrid, dt::Float64, pbc::LP.ParticleBCConfig,
    )::Nothing
    dt_loc = 0.5 * dt
    nlev = LP.n_levels(grid)
    is_per = grid.config.is_periodic
    is_fake_2d = grid.is_fake_2d
    _with_ext_stream(; sync_on_exit = true) do
        backend = _grid_backend(grid)
        for lev in 0:(nlev - 1)
            plo = LP.prob_lo(grid, lev)
            phi = LP.prob_hi(grid, lev)
            AMReX.each_particle_tile(sp.pc, lev) do pti
                soa = AMReX.device_soa_views(pti, Val(4), Val(0))
                np = soa.np
                np == 0 && return nothing
                _half_stage_pos_kernel!(backend, 256)(
                    soa, np, _PT(dt_loc), _PT.(plo), _PT.(phi), is_per, pbc, is_fake_2d; ndrange = np,
                )
            end
        end
        AMReX.redistribute!(sp.pc)
    end
    return nothing
end

# ---------------------------------------------------------------------------
# 14-Moment Atomic Deposition + Workgroup Energy Reduction + Fluid Conversion
# ---------------------------------------------------------------------------

@kernel function _sum_moments_tile_kernel!(
        mom_arr, B_arr, soa, d_energy, @Const(np::Int),
        @Const(plo::NTuple{3, FT}), @Const(inv_dx::NTuple{3, FT}),
        @Const(inv_vol::FT), @Const(m_over_abs_q::Float64),
        @Const(is_fake_2d::Bool), @Const(relativistic::Bool),
        shape_val::Val{Order},
    ) where {FT <: AbstractFloat, Order}
    p = @index(Global, Linear)
    lid = @index(Local, Linear)
    smem = @localmem Float64 (256,)
    pe = 0.0

    @inbounds if p <= np
        if AMReX.is_valid_idcpu(soa.idcpu[p])
            z0 = zero(FT)
            one_t = one(FT)
            half = FT(0.5)
            eps_b2 = FT(1.0e-30)
            xp = soa.px[p]
            yp = soa.py[p]
            zp = is_fake_2d ? z0 : soa.pz[p]
            qp = soa.real[1][p]
            up = soa.real[2][p]
            vp = soa.real[3][p]
            wp = soa.real[4][p]

            bx, by, bz = LP.interpolate_node_vector_bspline(
                B_arr, xp, yp, zp, plo, inv_dx, is_fake_2d, shape_val,
            )
            b2 = bx * bx + by * by + bz * bz
            q = qp * inv_vol

            if relativistic
                u2 = up * up + vp * vp + wp * wp
                gamma = sqrt(one_t + u2)
                inv_g = one_t / gamma
                vx = up * inv_g; vy = vp * inv_g; vz = wp * inv_g
                pe = Float64(u2 / (gamma + one_t)) * abs(Float64(qp)) * m_over_abs_q
                u_par_v_par = b2 > eps_b2 ? (((up * bx + vp * by + wp * bz) * (vx * bx + vy * by + vz * bz)) / b2) : z0
                u_perp_v_perp = max(z0, (up * vx + vp * vy + wp * vz) - u_par_v_par)
                vals = (
                    q, q * vx, q * vy, q * vz,
                    q * up * vx, q * vp * vy, q * wp * vz,
                    q * up * vy, q * up * vz, q * vp * vz,
                    q * u_par_v_par, half * q * u_perp_v_perp,
                    one_t, abs(qp),
                )
            else
                v2 = up * up + vp * vp + wp * wp
                pe = 0.5 * abs(Float64(qp)) * m_over_abs_q * Float64(v2)
                u_par2 = b2 > eps_b2 ? ((up * bx + vp * by + wp * bz)^2 / b2) : z0
                u_perp2 = max(z0, v2 - u_par2)
                vals = (
                    q, q * up, q * vp, q * wp,
                    q * up * up, q * vp * vp, q * wp * wp,
                    q * up * vp, q * up * wp, q * vp * wp,
                    q * u_par2, half * q * u_perp2,
                    one_t, abs(qp),
                )
            end

            _deposit_node_moments_atomic!(
                mom_arr, xp, yp, zp, plo, inv_dx, vals, is_fake_2d, shape_val,
            )
        end
    end

    @inbounds smem[lid] = pe
    @synchronize()
    s = 128
    @inbounds while s >= 1
        if lid <= s
            smem[lid] += smem[lid + s]
        end
        @synchronize()
        s >>= 1
    end
    @inbounds if lid == 1 && smem[1] != 0.0
        Atomix.@atomic d_energy[1] += smem[1]
    end
end

function LP._gpu_sum_moments_impl!(
        sp::LP.PicParticles, grid::LP.PICGrid,
        node_moments, node_B,
        pbc::LP.ParticleBCConfig, convert_to_fluid::Bool,
        relativistic::Bool, shape_val::Val{Order},
    )::Float64 where {Order}
    nlev = LP.n_levels(grid)
    is_fake_2d = grid.is_fake_2d
    m_over_abs_q = sp.config.is_neutral ? sp.mass : (sp.mass / abs(sp.charge))
    e_loc = _with_ext_stream(; sync_on_exit = true) do
        backend = _grid_backend(grid)
        red = _get_red_scratch(backend)
        fill!(view(red.d_buf, 1:1), 0.0)

        for lev in 0:(nlev - 1)
            mom_mf = node_moments[lev + 1]
            B_mf = node_B[lev + 1]
            AMReX.set_val!(mom_mf, 0.0)
            plo = LP.prob_lo(grid, lev)
            inv_dx = LP.inv_cell_size(grid, lev)
            inv_vol = LP.inv_cell_volume(grid, lev)

            AMReX.each_fab(mom_mf; tiling = false) do mfi, _, _
                gidx = Int(AMReX.grid_index(mfi))
                tidx = Int(AMReX.local_tile_index(mfi))
                np = Int(AMReX.tile_num_particles(sp.pc, Int32(lev), Int32(gidx), Int32(tidx)))
                np == 0 && return nothing
                mom_arr = AMReX.device_array4(mom_mf, mfi)
                B_arr = AMReX.device_array4(B_mf, mfi)
                soa = AMReX.device_soa_views(sp.pc, lev, gidx, tidx, Val(4), Val(0))
                nd = cld(np, 256) * 256
                _sum_moments_tile_kernel!(backend, 256)(
                    mom_arr, B_arr, soa, red.d_buf, np,
                    _FT.(plo), _FT.(inv_dx), _FT(inv_vol), m_over_abs_q, is_fake_2d, relativistic, shape_val;
                    ndrange = nd,
                )
            end

            geom = LP.geometry(grid, lev)
            LP.fold_wall_ghost_nodes!(grid, lev, mom_mf, pbc)
            AMReX.sum_boundary!(mom_mf, geom)
            AMReX.fill_boundary!(mom_mf, geom)
            LP.apply_fake2d_k_clamp!(mom_mf, is_fake_2d)

            if convert_to_fluid
                LP.convert_to_fluid_moments!(sp, mom_mf; relativistic = relativistic)
                AMReX.fill_boundary!(mom_mf, geom)
                LP.apply_fake2d_k_clamp!(mom_mf, is_fake_2d)
            end
        end
        KA.synchronize(backend)
        copyto!(red.h_buf, 1, red.d_buf, 1, 1)
        return red.h_buf[1]
    end
    sp.energy_ref[] = e_loc
    return AMReX.parallel_reduce_sum(e_loc)
end

@kernel function _convert_to_fluid_moments_kernel!(
        d_m, @Const(factor::FT), @Const(relativistic::Bool),
        @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    ) where {FT <: AbstractFloat}
    lin = @index(Global, Linear)
    if lin <= mx * my * mz * nf
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        em = @inbounds d_m[fab_idx]
        if tx0 < Int(em.valid_dims[1]) && ty0 < Int(em.valid_dims[2]) && tz0 < Int(em.valid_dims[3])
            i = Int(em.valid_lo[1]) + tx0
            j = Int(em.valid_lo[2]) + ty0
            k = Int(em.valid_lo[3]) + tz0
            arr = em.arr
            z0 = zero(FT)
            @inbounds begin
                rho_raw = arr[i, j, k, LP.iRho_]
                if rho_raw != z0
                    u = arr[i, j, k, LP.iUx_] / rho_raw
                    v = arr[i, j, k, LP.iUy_] / rho_raw
                    w = arr[i, j, k, LP.iUz_] / rho_raw
                    gamma_bulk = relativistic ? (one(FT) / sqrt(max(FT(1.0e-12), one(FT) - (u * u + v * v + w * w)))) : one(FT)
                    g_rho = gamma_bulk * rho_raw

                    arr[i, j, k, LP.iPxx_] = (arr[i, j, k, LP.iPxx_] - u * u * g_rho) * factor
                    arr[i, j, k, LP.iPyy_] = (arr[i, j, k, LP.iPyy_] - v * v * g_rho) * factor
                    arr[i, j, k, LP.iPzz_] = (arr[i, j, k, LP.iPzz_] - w * w * g_rho) * factor
                    arr[i, j, k, LP.iPxy_] = (arr[i, j, k, LP.iPxy_] - u * v * g_rho) * factor
                    arr[i, j, k, LP.iPxz_] = (arr[i, j, k, LP.iPxz_] - u * w * g_rho) * factor
                    arr[i, j, k, LP.iPyz_] = (arr[i, j, k, LP.iPyz_] - v * w * g_rho) * factor
                    arr[i, j, k, LP.iPpar_] *= factor
                    arr[i, j, k, LP.iPperp_] *= factor

                    arr[i, j, k, LP.iRho_] = rho_raw * factor
                    arr[i, j, k, LP.iMx_] *= factor
                    arr[i, j, k, LP.iMy_] *= factor
                    arr[i, j, k, LP.iMz_] *= factor
                end
            end
        end
    end
end

function LP._gpu_convert_to_fluid_moments!(sp::LP.PicParticles, mom_mf, relativistic::Bool = false)::Nothing
    factor = sp.qom_sign * (sp.config.is_neutral ? sp.mass : (sp.mass / abs(sp.charge)))
    _with_ext_stream(; sync_on_exit = true) do
        d_m = _get_desc(mom_mf)
        backend = KA.get_backend(d_m.entries)
        mx = Int(d_m.max_valid_dims[1]); my = Int(d_m.max_valid_dims[2]); mz = Int(d_m.max_valid_dims[3])
        _launch_3d!(
            _convert_to_fluid_moments_kernel!, backend, mx, my, mz, d_m.n_fabs,
            d_m, _FT(factor), relativistic, mx, my, mz, d_m.n_fabs,
        )
    end
    return nothing
end

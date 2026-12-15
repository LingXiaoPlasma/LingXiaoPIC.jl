# Sub-grid Debye Inner-Boundary Models:
# 1. Parallel energy-sorted logical sheath (Parker et al. 1993) + FAC-aware ionospheric sheath
# 2. Charge-neutralizing thermalizing plasma reservoir shell

# ---------------------------------------------------------------------------
# Geometry, Patch Indexing, Ray-Sphere & Relativistic Barrier Helpers
# ---------------------------------------------------------------------------

"""
    _ray_sphere_hit_back(x0, y0, z0, x1, y1, z1, bcenter, R, is_fake_2d)
        -> (xh, yh, zh, nx, ny, nz)

Find the backward ray-sphere intersection on the sphere of radius `R` centered at `bcenter`
along segment `(x0, y0, z0) -> (x1, y1, z1)`, together with the outward unit normal
`(nx, ny, nz)` at the hit point (`nz = 0` in Fake-2D).
"""
@inline function _ray_sphere_hit_back(
        x0::Float64, y0::Float64, z0::Float64,
        x1::Float64, y1::Float64, z1::Float64,
        bcenter::NTuple{3, Float64}, R::Float64, is_fake_2d::Bool,
    )::NTuple{6, Float64}
    rx0 = x0 - bcenter[1]
    ry0 = y0 - bcenter[2]
    rz0 = is_fake_2d ? 0.0 : (z0 - bcenter[3])
    dx = x1 - x0
    dy = y1 - y0
    dz = is_fake_2d ? 0.0 : (z1 - z0)

    a = dx * dx + dy * dy + dz * dz
    b = rx0 * dx + ry0 * dy + rz0 * dz
    c = rx0 * rx0 + ry0 * ry0 + rz0 * rz0 - R * R

    if c >= 0.0 && a > 1.0e-30
        disc = b * b - a * c
        if disc >= 0.0
            t = clamp((-b - sqrt(disc)) / a, 0.0, 1.0)
            xh = x0 + t * dx
            yh = y0 + t * dy
            zh = is_fake_2d ? z1 : (z0 + t * dz)
            rx_h = xh - bcenter[1]
            ry_h = yh - bcenter[2]
            rz_h = is_fake_2d ? 0.0 : (zh - bcenter[3])
            r_h = sqrt(rx_h * rx_h + ry_h * ry_h + rz_h * rz_h)
            if r_h > 1.0e-30
                inv_r = 1.0 / r_h
                return (xh, yh, zh, rx_h * inv_r, ry_h * inv_r, is_fake_2d ? 0.0 : rz_h * inv_r)
            end
        end
    end

    # Radial fallback if starting already inside or tangent
    rx1 = x1 - bcenter[1]
    ry1 = y1 - bcenter[2]
    rz1 = is_fake_2d ? 0.0 : (z1 - bcenter[3])
    r1 = sqrt(rx1 * rx1 + ry1 * ry1 + rz1 * rz1)
    if r1 > 1.0e-30
        inv_r = 1.0 / r1
        nx = rx1 * inv_r
        ny = ry1 * inv_r
        nz = is_fake_2d ? 0.0 : rz1 * inv_r
    elseif a > 1.0e-30
        inv_d = 1.0 / sqrt(a)
        nx = -dx * inv_d
        ny = -dy * inv_d
        nz = is_fake_2d ? 0.0 : (-dz * inv_d)
    else
        nx = 1.0
        ny = 0.0
        nz = 0.0
    end
    xh = bcenter[1] + R * nx
    yh = bcenter[2] + R * ny
    zh = is_fake_2d ? z1 : (bcenter[3] + R * nz)
    return (xh, yh, zh, nx, ny, nz)
end

@inline function _body_patch_index(
        nx::Float64, ny::Float64, nz::Float64,
        n_theta_eff::Int, n_phi::Int, is_fake_2d::Bool,
    )::Int
    phi = atan(ny, nx)
    iphi = clamp(floor(Int, (phi + π) / (2.0 * π) * n_phi) + 1, 1, n_phi)
    is_fake_2d && return iphi
    cos_th = clamp(nz, -1.0, 1.0)
    itheta = clamp(floor(Int, 0.5 * (cos_th + 1.0) * n_theta_eff) + 1, 1, n_theta_eff)
    return (itheta - 1) * n_phi + iphi
end

@inline function _body_patch_area(
        grid::PICGrid, R::Float64, n_theta_eff::Int, n_phi::Int,
    )::Float64
    if grid.is_fake_2d
        plo = prob_lo(grid, 0)
        phi = prob_hi(grid, 0)
        dz = phi[3] - plo[3]
        return (2.0 * π * R * dz) / n_phi
    end
    return (4.0 * π * R * R) / (n_theta_eff * n_phi)
end

@inline function _sample_patch_normal(
        ipatch::Int, n_theta_eff::Int, n_phi::Int, is_fake_2d::Bool, rng::AbstractRNG,
    )::NTuple{3, Float64}
    if is_fake_2d
        iphi = ipatch
        phi = -π + 2.0 * π * ((iphi - 1 + rand(rng)) / n_phi)
        return (cos(phi), sin(phi), 0.0)
    end
    itheta = fld(ipatch - 1, n_phi) + 1
    iphi = mod1(ipatch, n_phi)
    cos_th = clamp(-1.0 + 2.0 * ((itheta - 1 + rand(rng)) / n_theta_eff), -1.0, 1.0)
    sin_th = sqrt(max(0.0, 1.0 - cos_th * cos_th))
    phi = -π + 2.0 * π * ((iphi - 1 + rand(rng)) / n_phi)
    return (sin_th * cos(phi), sin_th * sin(phi), cos_th)
end

@inline function _patch_center_normal(
        ipatch::Int, n_theta_eff::Int, n_phi::Int, is_fake_2d::Bool,
    )::NTuple{3, Float64}
    if is_fake_2d
        iphi = ipatch
        phi = -π + 2.0 * π * ((iphi - 0.5) / n_phi)
        return (cos(phi), sin(phi), 0.0)
    end
    itheta = fld(ipatch - 1, n_phi) + 1
    iphi = mod1(ipatch, n_phi)
    cos_th = clamp(-1.0 + 2.0 * ((itheta - 0.5) / n_theta_eff), -1.0, 1.0)
    sin_th = sqrt(max(0.0, 1.0 - cos_th * cos_th))
    phi = -π + 2.0 * π * ((iphi - 0.5) / n_phi)
    return (sin_th * cos(phi), sin_th * sin(phi), cos_th)
end

@inline function _ortho_tangent_basis(
        nx::Float64, ny::Float64, nz::Float64,
    )::Tuple{NTuple{3, Float64}, NTuple{3, Float64}}
    if abs(nx) < 0.8
        ax, ay, az = 1.0, 0.0, 0.0
    else
        ax, ay, az = 0.0, 1.0, 0.0
    end
    t1x = ny * az - nz * ay
    t1y = nz * ax - nx * az
    t1z = nx * ay - ny * ax
    inv_t1 = 1.0 / sqrt(max(1.0e-30, t1x * t1x + t1y * t1y + t1z * t1z))
    t1x *= inv_t1; t1y *= inv_t1; t1z *= inv_t1
    t2x = ny * t1z - nz * t1y
    t2y = nz * t1x - nx * t1z
    t2z = nx * t1y - ny * t1x
    return ((t1x, t1y, t1z), (t2x, t2y, t2z))
end

@inline function _normal_barrier_energy(
        u::Float64, v::Float64, w::Float64,
        nx::Float64, ny::Float64, nz::Float64,
        abs_qom::Float64, relativistic::Bool,
    )::Float64
    un = u * nx + v * ny + w * nz
    un >= 0.0 && return 0.0
    if !relativistic
        return 0.5 * un * un / abs_qom
    end
    u2 = u * u + v * v + w * w
    gamma = sqrt(1.0 + u2)
    gamma_perp = sqrt(1.0 + max(0.0, u2 - un * un))
    return (gamma - gamma_perp) / abs_qom
end

# ---------------------------------------------------------------------------
# Logical Sheath State & Floating / FAC-Aware Sheath Application
# ---------------------------------------------------------------------------

const _SheathJSeg = Tuple{
    Int, Int, Float64, Float64, Float64, Float64, Float64, Float64, Float64, Float64,
}

@doc raw"""
    BodySheathState

Persistent patch-wise state and scratch buffers for [`apply_body_logical_sheath!`](@ref).

Stores per-patch diagnosed sheath potential `phi_sheath` ($\Delta\Phi_k$), absorbed ion and
electron charges (`Q_i_abs`, `Q_e_abs`, `Q_e_inc`), persistent sub-macroparticle remainder
accumulator `Q_e_rem`, emitted cold charge `Q_e_emit`, diagnosed outward FAC `J_r_target`,
and exterior cut-shell net charge `Q_net_ext`.
"""
mutable struct BodySheathState
    const cfg::LogicalSheathConfig
    const n_theta_eff::Int
    const n_patches::Int
    const phi_sheath::Vector{Float64}
    const Q_i_abs::Vector{Float64}
    const Q_e_abs::Vector{Float64}
    const Q_e_inc::Vector{Float64}
    const Q_e_rem::Vector{Float64}
    const Q_e_emit::Vector{Float64}
    const J_r_target::Vector{Float64}
    const Q_net_ext::Vector{Float64}
    const _Q_e_target::Vector{Float64}
    const _E_cut::Vector{Float64}
    const _E_lo::Vector{Float64}
    const _E_hi::Vector{Float64}
    const _cnt_inc::Vector{Float64}
    const _w_sum_inc::Vector{Float64}
    const _Jr_sum::Vector{Float64}
    const _Jr_cnt::Vector{Float64}
    const _Jr_sum_fb::Vector{Float64}
    const _Jr_cnt_fb::Vector{Float64}
    const _red_np::Vector{Float64}
    const _e_E::Vector{Float64}
    const _e_w::Vector{Float64}
    const _e_patch::Vector{Int}
    const _e_sp::Vector{Int}
    const _e_lev::Vector{Int32}
    const _e_gidx::Vector{Int32}
    const _e_tidx::Vector{Int32}
    const _e_p::Vector{Int32}
    const _e_hit::Vector{NTuple{3, Float64}}
    const _e_norm::Vector{NTuple{3, Float64}}
    const _e_order::Vector{Int}
    const _e_abs::Vector{Bool}
    const _j_segs::Vector{_SheathJSeg}
end

function BodySheathState(cfg::LogicalSheathConfig, grid::PICGrid)
    (cfg.n_theta >= 1 && cfg.n_phi >= 1) ||
        throw(ArgumentError("LogicalSheathConfig: n_theta and n_phi must be >= 1"))
    n_theta_eff = grid.is_fake_2d ? 1 : cfg.n_theta
    n_patches = n_theta_eff * cfg.n_phi
    return BodySheathState(
        cfg, n_theta_eff, n_patches,
        zeros(Float64, n_patches), zeros(Float64, n_patches), zeros(Float64, n_patches),
        zeros(Float64, n_patches), zeros(Float64, n_patches), zeros(Float64, n_patches),
        zeros(Float64, n_patches), zeros(Float64, n_patches), zeros(Float64, n_patches),
        zeros(Float64, n_patches), zeros(Float64, n_patches), zeros(Float64, n_patches),
        zeros(Float64, n_patches), zeros(Float64, n_patches), zeros(Float64, n_patches),
        zeros(Float64, n_patches), zeros(Float64, n_patches), zeros(Float64, n_patches),
        zeros(Float64, n_patches),
        Float64[], Float64[], Int[], Int[], Int32[], Int32[], Int32[], Int32[],
        NTuple{3, Float64}[], NTuple{3, Float64}[], Int[], Bool[], _SheathJSeg[],
    )
end

function _clear_crossing_buffers!(sh::BodySheathState)
    empty!(sh._e_E)
    empty!(sh._e_w)
    empty!(sh._e_patch)
    empty!(sh._e_sp)
    empty!(sh._e_lev)
    empty!(sh._e_gidx)
    empty!(sh._e_tidx)
    empty!(sh._e_p)
    empty!(sh._e_hit)
    empty!(sh._e_norm)
    empty!(sh._e_order)
    empty!(sh._e_abs)
    empty!(sh._j_segs)
    return nothing
end

@inline function _safe_j_deposit!(
        j_arr, x0::NTuple{3, Float64}, x1::NTuple{3, Float64}, q::Float64,
        v_out::Float64, plo::NTuple{3, Float64}, inv_dx::NTuple{3, Float64},
        dx::NTuple{3, Float64}, inv_dt::Float64, inv_vol::Float64, is_fake_2d::Bool,
    )::Bool
    ax1, ax2, ax3 = axes(j_arr, 1), axes(j_arr, 2), axes(j_arr, 3)
    xlo = plo[1] + (first(ax1) + 0.5) / inv_dx[1]
    xhi = plo[1] + (last(ax1) - 0.5) / inv_dx[1]
    ylo = plo[2] + (first(ax2) + 0.5) / inv_dx[2]
    yhi = plo[2] + (last(ax2) - 0.5) / inv_dx[2]
    (xlo <= x0[1] <= xhi && xlo <= x1[1] <= xhi) || return false
    (ylo <= x0[2] <= yhi && ylo <= x1[2] <= yhi) || return false
    if !is_fake_2d
        zlo = plo[3] + (first(ax3) + 0.5) / inv_dx[3]
        zhi = plo[3] + (last(ax3) - 0.5) / inv_dx[3]
        (zlo <= x0[3] <= zhi && zlo <= x1[3] <= zhi) || return false
    end
    return deposit_esirkepov!(
        j_arr, x0, x1, q, v_out, plo, inv_dx, dx, inv_dt, inv_vol, is_fake_2d, Val(1),
    )
end

function _measure_shell_fac!(
        sh::BodySheathState, grid::PICGrid,
        center_B::AbstractVector{<:AMReX.JlMultiFab},
        bcenter::NTuple{3, Float64}, R_eff::Float64,
    )
    fill!(sh._Jr_sum, 0.0)
    fill!(sh._Jr_cnt, 0.0)
    fill!(sh._Jr_sum_fb, 0.0)
    fill!(sh._Jr_cnt_fb, 0.0)
    nlev = n_levels(grid)
    is_f2d = grid.is_fake_2d
    inv_4pi = 1.0 / (4.0 * π)

    for lev in 0:(nlev - 1)
        cB = center_B[lev + 1]
        dx = cell_size(grid, lev)
        inv_dx = inv_cell_size(grid, lev)
        plo = prob_lo(grid, lev)
        ns_mf = grid.node_status[lev + 1]
        h_max = is_f2d ? max(dx[1], dx[2]) : max(dx[1], dx[2], dx[3])
        r_pri_lo = R_eff + 0.5 * h_max
        r_pri_hi = R_eff + 2.0 * h_max
        r_fb_lo = max(0.0, R_eff - 0.25 * h_max)
        r_fb_hi = R_eff + 3.0 * h_max

        idx, idy, idz = inv_dx
        cx_f = is_f2d ? 0.5 * idx : 0.25 * idx
        cy_f = is_f2d ? 0.5 * idy : 0.25 * idy
        cz_f = 0.25 * idz

        # Iterate nodal status MultiFab directly so `vbx` gives exact nodal bounds
        AMReX.each_fab(ns_mf) do mfi, vbx, ns_arr
            c_arr = AMReX.array4(cB, mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            k_iter = is_f2d ? (first(rz):first(rz)) : rz
            @inbounds for k in k_iter, j in ry, i in rx
                bits = ns_arr[i, j, k, 1]
                (Bit.is_owner(bits) && !Bit.is_refined(bits) && !Bit.is_body_interior(bits)) ||
                    continue
                xn = plo[1] + i * dx[1]
                yn = plo[2] + j * dx[2]
                zn = is_f2d ? bcenter[3] : (plo[3] + k * dx[3])
                rx_n = xn - bcenter[1]
                ry_n = yn - bcenter[2]
                rz_n = is_f2d ? 0.0 : (zn - bcenter[3])
                r = sqrt(rx_n * rx_n + ry_n * ry_n + rz_n * rz_n)
                (r >= r_fb_lo && r <= r_fb_hi && r > 1.0e-30) || continue

                if is_f2d
                    dBz_dx = cx_f * (
                        c_arr[i, j, 0, 3] + c_arr[i, j - 1, 0, 3] -
                            c_arr[i - 1, j, 0, 3] - c_arr[i - 1, j - 1, 0, 3]
                    )
                    dBz_dy = cy_f * (
                        c_arr[i, j, 0, 3] + c_arr[i - 1, j, 0, 3] -
                            c_arr[i, j - 1, 0, 3] - c_arr[i - 1, j - 1, 0, 3]
                    )
                    cbx = dBz_dy
                    cby = -dBz_dx
                    cbz = 0.0
                else
                    dBx_dy = cy_f * (
                        (c_arr[i, j, k, 1] + c_arr[i - 1, j, k, 1] + c_arr[i, j, k - 1, 1] + c_arr[i - 1, j, k - 1, 1]) -
                            (c_arr[i, j - 1, k, 1] + c_arr[i - 1, j - 1, k, 1] + c_arr[i, j - 1, k - 1, 1] + c_arr[i - 1, j - 1, k - 1, 1])
                    )
                    dBx_dz = cz_f * (
                        (c_arr[i, j, k, 1] + c_arr[i - 1, j, k, 1] + c_arr[i, j - 1, k, 1] + c_arr[i - 1, j - 1, k, 1]) -
                            (c_arr[i, j, k - 1, 1] + c_arr[i - 1, j, k - 1, 1] + c_arr[i, j - 1, k - 1, 1] + c_arr[i - 1, j - 1, k - 1, 1])
                    )
                    dBy_dx = cx_f * (
                        (c_arr[i, j, k, 2] + c_arr[i, j - 1, k, 2] + c_arr[i, j, k - 1, 2] + c_arr[i, j - 1, k - 1, 2]) -
                            (c_arr[i - 1, j, k, 2] + c_arr[i - 1, j - 1, k, 2] + c_arr[i - 1, j, k - 1, 2] + c_arr[i - 1, j - 1, k - 1, 2])
                    )
                    dBy_dz = cz_f * (
                        (c_arr[i, j, k, 2] + c_arr[i - 1, j, k, 2] + c_arr[i, j - 1, k, 2] + c_arr[i - 1, j - 1, k, 2]) -
                            (c_arr[i, j, k - 1, 2] + c_arr[i - 1, j, k - 1, 2] + c_arr[i, j - 1, k - 1, 2] + c_arr[i - 1, j - 1, k - 1, 2])
                    )
                    dBz_dx = cx_f * (
                        (c_arr[i, j, k, 3] + c_arr[i, j - 1, k, 3] + c_arr[i, j, k - 1, 3] + c_arr[i, j - 1, k - 1, 3]) -
                            (c_arr[i - 1, j, k, 3] + c_arr[i - 1, j - 1, k, 3] + c_arr[i - 1, j, k - 1, 3] + c_arr[i - 1, j - 1, k - 1, 3])
                    )
                    dBz_dy = cy_f * (
                        (c_arr[i, j, k, 3] + c_arr[i - 1, j, k, 3] + c_arr[i, j, k - 1, 3] + c_arr[i - 1, j, k - 1, 3]) -
                            (c_arr[i, j - 1, k, 3] + c_arr[i - 1, j - 1, k, 3] + c_arr[i, j - 1, k - 1, 3] + c_arr[i - 1, j - 1, k - 1, 3])
                    )
                    cbx = dBz_dy - dBy_dz
                    cby = dBx_dz - dBz_dx
                    cbz = dBy_dx - dBx_dy
                end

                inv_r = 1.0 / r
                nx = rx_n * inv_r; ny = ry_n * inv_r; nz = rz_n * inv_r
                jr = inv_4pi * (cbx * nx + cby * ny + cbz * nz)
                ip = _body_patch_index(nx, ny, nz, sh.n_theta_eff, sh.cfg.n_phi, is_f2d)
                sh._Jr_sum_fb[ip] += jr
                sh._Jr_cnt_fb[ip] += 1.0
                if r >= r_pri_lo && r <= r_pri_hi
                    sh._Jr_sum[ip] += jr
                    sh._Jr_cnt[ip] += 1.0
                end
            end
        end
    end

    if AMReX.parallel_nprocs() > 1
        AMReX.parallel_reduce_sum_real_vec!(sh._Jr_sum)
        AMReX.parallel_reduce_sum_real_vec!(sh._Jr_cnt)
        AMReX.parallel_reduce_sum_real_vec!(sh._Jr_sum_fb)
        AMReX.parallel_reduce_sum_real_vec!(sh._Jr_cnt_fb)
    end
    @inbounds for k in 1:sh.n_patches
        if sh._Jr_cnt[k] > 0.0
            sh.J_r_target[k] = sh._Jr_sum[k] / sh._Jr_cnt[k]
        elseif sh._Jr_cnt_fb[k] > 0.0
            sh.J_r_target[k] = sh._Jr_sum_fb[k] / sh._Jr_cnt_fb[k]
        else
            sh.J_r_target[k] = 0.0
        end
    end
    return nothing
end

function _find_patch_emission_owner(
        grid::PICGrid, nx::Float64, ny::Float64, nz::Float64,
        bcenter::NTuple{3, Float64}, rad_emit::Float64, is_f2d::Bool,
    )::Tuple{Bool, Int, Int, Int, Float64, Float64, Float64}
    xe = bcenter[1] + rad_emit * nx
    ye = bcenter[2] + rad_emit * ny
    plo0 = prob_lo(grid, 0)
    phi0 = prob_hi(grid, 0)
    ze = is_f2d ? 0.5 * (plo0[3] + phi0[3]) : (bcenter[3] + rad_emit * nz)
    nlev = n_levels(grid)
    found_ref = Ref(false)
    best_g_ref = Ref(0)
    best_t_ref = Ref(0)

    for lev in (nlev - 1):-1:0
        plo = prob_lo(grid, lev)
        phi = prob_hi(grid, lev)
        dx = cell_size(grid, lev)
        inv_dx = inv_cell_size(grid, lev)
        cs_mf = grid.cell_status[lev + 1]
        found_ref[] = false
        AMReX.each_fab(cs_mf) do mfi, vbx, cs_arr
            found_ref[] && return
            rx, ry, rz = AMReX.bounds(vbx)
            xlo = plo[1] + first(rx) * dx[1]
            xhi = plo[1] + (last(rx) + 1) * dx[1]
            ylo = plo[2] + first(ry) * dx[2]
            yhi = plo[2] + (last(ry) + 1) * dx[2]
            (xe >= xlo && (xe < xhi || (xhi >= phi[1] - 1.0e-12 && xe <= phi[1]))) || return
            (ye >= ylo && (ye < yhi || (yhi >= phi[2] - 1.0e-12 && ye <= phi[2]))) || return
            if !is_f2d
                zlo = plo[3] + first(rz) * dx[3]
                zhi = plo[3] + (last(rz) + 1) * dx[3]
                (ze >= zlo && (ze < zhi || (zhi >= phi[3] - 1.0e-12 && ze <= phi[3]))) || return
            end
            ic = clamp(floor(Int, (xe - plo[1]) * inv_dx[1]), first(rx), last(rx))
            jc = clamp(floor(Int, (ye - plo[2]) * inv_dx[2]), first(ry), last(ry))
            kc = is_f2d ? first(rz) : clamp(floor(Int, (ze - plo[3]) * inv_dx[3]), first(rz), last(rz))
            !Bit.is_refined(cs_arr[ic, jc, kc, 1]) || return
            best_g_ref[] = Int(AMReX.grid_index(mfi))
            best_t_ref[] = Int(AMReX.local_tile_index(mfi))
            found_ref[] = true
        end
        if found_ref[]
            return (true, lev, best_g_ref[], best_t_ref[], xe, ye, ze)
        end
    end
    return (false, 0, 0, 0, xe, ye, ze)
end

function _append_emitted_particle!(
        sp::PicParticles, lev::Int, gidx::Int, tidx::Int,
        x::Float64, y::Float64, z::Float64,
        u::Float64, v::Float64, w::Float64, qp::Float64, my_rank::Int,
    )
    AMReX.ensure_tile!(sp.pc, Int32(lev), Int32(gidx), Int32(tidx))
    old_np = Int(AMReX.tile_num_particles(sp.pc, Int32(lev), Int32(gidx), Int32(tidx)))
    AMReX.resize_tile!(sp.pc, Int32(lev), Int32(gidx), Int32(tidx), old_np + 1)
    sv = AMReX.tile_soa_views(sp.pc, lev, gidx, tidx, Val(4), Val(1))
    dst = old_np + 1
    @inbounds begin
        sv.idcpu[dst] = AMReX.pack_idcpu(sp.next_id, my_rank)
        sv.px[dst] = x
        sv.py[dst] = y
        sv.pz[dst] = z
        sv.real[iqp_][dst] = qp
        sv.real[iup_][dst] = u
        sv.real[ivp_][dst] = v
        sv.real[iwp_][dst] = w
        sv.int[isupID_][dst] = Int32(sp.species_id)
    end
    sp.next_id += 1
    return nothing
end

function _solve_logical_sheath_cuts!(sh::BodySheathState, cfg::LogicalSheathConfig)
    np = sh.n_patches
    n_cross = length(sh._e_E)
    is_mpi = AMReX.parallel_nprocs() > 1

    # Single-rank exact rank-order selection avoids absorbing all tied monoenergetic particles
    if !is_mpi
        resize!(sh._e_order, n_cross)
        @inbounds for idx in 1:n_cross
            sh._e_order[idx] = idx
        end
        sort!(sh._e_order; by = i -> (sh._e_patch[i], -sh._e_E[i]))

        fill!(sh._E_cut, Inf)
        fill!(sh.Q_e_abs, 0.0)
        resize!(sh._e_abs, n_cross)
        fill!(sh._e_abs, false)
        cursor = 1
        while cursor <= n_cross
            kp = sh._e_patch[sh._e_order[cursor]]
            kend = cursor
            while kend < n_cross && sh._e_patch[sh._e_order[kend + 1]] == kp
                kend += 1
            end
            cnt_k = kend - cursor + 1
            targ = sh._Q_e_target[kp]
            if targ <= 0.0
                sh._E_cut[kp] = Inf
            elseif targ >= sh.Q_e_inc[kp]
                sh._E_cut[kp] = -1.0
                @inbounds for j in cursor:kend
                    idx = sh._e_order[j]
                    sh._e_abs[idx] = true
                    sh.Q_e_abs[kp] += sh._e_w[idx]
                end
            elseif cnt_k >= cfg.min_electrons_per_patch
                acc = 0.0
                e_last_abs = Inf
                e_first_refl = 0.0
                split_idx = cursor - 1
                @inbounds for j in cursor:kend
                    idx = sh._e_order[j]
                    wj = sh._e_w[idx]
                    if acc + 0.5 * wj < targ
                        acc += wj
                        e_last_abs = sh._e_E[idx]
                        split_idx = j
                        sh._e_abs[idx] = true
                        sh.Q_e_abs[kp] += wj
                    else
                        e_first_refl = sh._e_E[idx]
                        break
                    end
                end
                if split_idx < cursor
                    sh._E_cut[kp] = e_first_refl * (1.0 + 1.0e-12) + 1.0e-30
                elseif split_idx >= kend
                    sh._E_cut[kp] = max(0.0, 0.5 * e_last_abs)
                else
                    sh._E_cut[kp] = 0.5 * (e_last_abs + e_first_refl)
                end
            else
                sh._E_cut[kp] = Inf
            end
            cursor = kend + 1
        end
        @inbounds for k in 1:np
            ec = sh._E_cut[k]
            sh.phi_sheath[k] = ec < 0.0 ? 0.0 : ec
        end
        return nothing
    end

    # Parallel MPI batched 30-step bisection across all patches needing an interior cut
    e_hi_loc = 0.0
    @inbounds for idx in 1:n_cross
        sh._e_E[idx] > e_hi_loc && (e_hi_loc = sh._e_E[idx])
    end
    e_hi_glob = Float64(AMReX.parallel_reduce_max_real(e_hi_loc)) * (1.0 + 1.0e-9) + 1.0e-12
    @inbounds for k in 1:np
        sh._E_lo[k] = 0.0
        sh._E_hi[k] = e_hi_glob
    end

    buf = sh._red_np
    for _ in 1:30
        fill!(buf, 0.0)
        @inbounds for idx in 1:n_cross
            k = sh._e_patch[idx]
            targ = sh._Q_e_target[k]
            if 0.0 < targ < sh.Q_e_inc[k] && sh._cnt_inc[k] >= cfg.min_electrons_per_patch
                emid = 0.5 * (sh._E_lo[k] + sh._E_hi[k])
                if sh._e_E[idx] >= emid
                    buf[k] += sh._e_w[idx]
                end
            end
        end
        AMReX.parallel_reduce_sum_real_vec!(buf)
        @inbounds for k in 1:np
            targ = sh._Q_e_target[k]
            if 0.0 < targ < sh.Q_e_inc[k] && sh._cnt_inc[k] >= cfg.min_electrons_per_patch
                emid = 0.5 * (sh._E_lo[k] + sh._E_hi[k])
                if buf[k] > targ
                    sh._E_lo[k] = emid
                else
                    sh._E_hi[k] = emid
                end
            end
        end
    end

    @inbounds for k in 1:np
        targ = sh._Q_e_target[k]
        if targ <= 0.0
            sh._E_cut[k] = Inf
            sh.phi_sheath[k] = Inf
        elseif targ >= sh.Q_e_inc[k]
            sh._E_cut[k] = -1.0
            sh.phi_sheath[k] = 0.0
        elseif sh._cnt_inc[k] >= cfg.min_electrons_per_patch
            ecut = 0.5 * (sh._E_lo[k] + sh._E_hi[k])
            sh._E_cut[k] = ecut
            sh.phi_sheath[k] = ecut
        else
            sh._E_cut[k] = Inf
            sh.phi_sheath[k] = Inf
        end
    end

    fill!(sh.Q_e_abs, 0.0)
    resize!(sh._e_abs, n_cross)
    @inbounds for idx in 1:n_cross
        k = sh._e_patch[idx]
        targ = sh._Q_e_target[k]
        ecut = sh._E_cut[k]
        abs_p = if targ <= 0.0
            false
        elseif targ >= sh.Q_e_inc[k]
            true
        else
            isfinite(ecut) && sh._e_E[idx] >= ecut
        end
        sh._e_abs[idx] = abs_p
        if abs_p
            sh.Q_e_abs[k] += sh._e_w[idx]
        end
    end
    AMReX.parallel_reduce_sum_real_vec!(sh.Q_e_abs)
    return nothing
end

@doc raw"""
    apply_body_logical_sheath!(
        sheath::BodySheathState, species, grid::PICGrid, dt::Float64;
        current_mf=nothing, center_B=nothing, pbc=ParticleBCConfig(),
        relativistic=false, sum_current_boundary=true, prev_pos_fn=nothing,
        rng=Random.default_rng(),
    )

Apply sub-grid Debye logical sheath inner boundary conditions around `R_eff`:
- `BODY_PBC_LOGICAL_SHEATH`: Parker et al. (1993) floating energy-sorted logical sheath
  setting $Q_{e,\text{abs},k}^{\text{target}} = Q_{i,\text{abs},k}$ per angular patch.
- `BODY_PBC_IONO_SHEATH`: FAC-aware ionospheric logical sheath matching outward Birkeland
  current $J_{r,\text{target},k} = \frac{1}{4\pi}(\nabla\times\mathbf{B}_1)\cdot\hat{\mathbf{r}}$
  with charge-error regulation:
  $$Q_{e,\text{abs},k}^{\text{target}} = Q_{i,\text{abs},k} + J_{r,\text{target},k} A_k \Delta t + \text{rem}_k - \alpha_q Q_{\text{net,ext},k}.$$
"""
function apply_body_logical_sheath!(
        sheath::BodySheathState,
        species::AbstractVector{PicParticles},
        grid::PICGrid,
        dt::Float64;
        current_mf::Union{Nothing, AbstractVector{<:AMReX.JlMultiFab}} = nothing,
        center_B::Union{Nothing, AbstractVector{<:AMReX.JlMultiFab}} = nothing,
        pbc::ParticleBCConfig = ParticleBCConfig(),
        relativistic::Bool = false,
        sum_current_boundary::Bool = true,
        prev_pos_fn::F = nothing,
        rng::AbstractRNG = Random.default_rng(),
    )::Nothing where {F}
    grid.is_gpu && return _gpu_apply_body_logical_sheath!(
        sheath, species, grid, dt, current_mf, center_B, pbc, relativistic, rng,
    )
    !grid.config.use_body && return nothing
    _is_sheath_body_pbc(pbc) || return nothing
    _require_spherical_body(grid, "BODY_PBC_LOGICAL_SHEATH / BODY_PBC_IONO_SHEATH")

    cfg = sheath.cfg
    R_eff = cfg.sheath_radius > 0.0 ? cfg.sheath_radius : grid.config.body_radius
    R_eff > 0.0 || return nothing
    R_eff2 = R_eff * R_eff
    is_f2d = grid.is_fake_2d
    bcenter = grid.config.body_center
    nlev = n_levels(grid)
    inv_dt = dt > 0.0 ? 1.0 / dt : 0.0
    is_iono = (pbc.body_mode == BODY_PBC_IONO_SHEATH)
    np_patch = sheath.n_patches
    patch_area = _body_patch_area(grid, R_eff, sheath.n_theta_eff, cfg.n_phi)
    nprocs = AMReX.parallel_nprocs()
    my_rank = AMReX.mpi_rank()

    fill!(sheath.Q_i_abs, 0.0)
    fill!(sheath.Q_e_abs, 0.0)
    fill!(sheath.Q_e_inc, 0.0)
    fill!(sheath.Q_e_emit, 0.0)
    fill!(sheath.J_r_target, 0.0)
    fill!(sheath.Q_net_ext, 0.0)
    fill!(sheath._cnt_inc, 0.0)
    fill!(sheath._w_sum_inc, 0.0)
    _clear_crossing_buffers!(sheath)

    dx0 = cell_size(grid, 0)
    h0 = is_f2d ? max(dx0[1], dx0[2]) : max(dx0[1], dx0[2], dx0[3])
    r_shell_max2 = (R_eff + 1.5 * h0)^2

    # 1. Scan all charged species: absorb crossing ions, record crossing electrons & cut-shell net charge
    primary_elec = 0
    primary_ion = 0
    global_e_wsum_ref = Ref(0.0)
    global_e_wcnt_ref = Ref(0.0)

    for (s_idx, sp) in pairs(species)
        sp.config.is_neutral && continue
        is_elec = (sp.charge < 0.0)
        is_elec && primary_elec == 0 && (primary_elec = s_idx)
        !is_elec && primary_ion == 0 && (primary_ion = s_idx)
        abs_qom = abs(sp.qom)

        for lev in 0:(nlev - 1)
            AMReX.each_particle_tile(sp.pc, lev) do pti
                gidx = Int(AMReX.grid_index(pti))
                tidx = Int(AMReX.local_tile_index(pti))
                sv = AMReX.tile_soa_views(sp.pc, lev, gidx, tidx, Val(4), Val(0))
                np = sv.np
                np == 0 && return
                idv = sv.idcpu
                pxv, pyv, pzv = sv.px, sv.py, sv.pz
                qpv = sv.real[iqp_]
                upv, vpv, wpv = sv.real[iup_], sv.real[ivp_], sv.real[iwp_]

                @inbounds for p in 1:np
                    AMReX.is_valid_idcpu(idv[p]) || continue
                    x1 = pxv[p]
                    y1 = pyv[p]
                    z1 = is_f2d ? bcenter[3] : pzv[p]
                    rx = x1 - bcenter[1]
                    ry = y1 - bcenter[2]
                    rz = is_f2d ? 0.0 : (z1 - bcenter[3])
                    r2 = rx * rx + ry * ry + rz * rz

                    if r2 < R_eff2
                        u = upv[p]; v = vpv[p]; w = wpv[p]
                        if prev_pos_fn !== nothing
                            x0, y0, z0 = prev_pos_fn(s_idx, lev, gidx, tidx, p, x1, y1, z1, u, v, w, dt)
                        elseif relativistic
                            inv_g = 1.0 / sqrt(1.0 + u * u + v * v + w * w)
                            x0 = x1 - (u * inv_g) * dt
                            y0 = y1 - (v * inv_g) * dt
                            z0 = is_f2d ? z1 : (z1 - (w * inv_g) * dt)
                        else
                            x0 = x1 - u * dt
                            y0 = y1 - v * dt
                            z0 = is_f2d ? z1 : (z1 - w * dt)
                        end
                        xh, yh, zh, nx, ny, nz = _ray_sphere_hit_back(
                            x0, y0, z0, x1, y1, z1, bcenter, R_eff, is_f2d,
                        )
                        ip = _body_patch_index(nx, ny, nz, sheath.n_theta_eff, cfg.n_phi, is_f2d)
                        wq = abs(qpv[p])
                        if !is_elec
                            sheath.Q_i_abs[ip] += wq
                            idv[p] = AMReX.make_invalid_idcpu(idv[p])
                        else
                            En = _normal_barrier_energy(u, v, w, nx, ny, nz, abs_qom, relativistic)
                            sheath.Q_e_inc[ip] += wq
                            sheath._cnt_inc[ip] += 1.0
                            sheath._w_sum_inc[ip] += wq
                            global_e_wsum_ref[] += wq
                            global_e_wcnt_ref[] += 1.0
                            push!(sheath._e_E, En)
                            push!(sheath._e_w, wq)
                            push!(sheath._e_patch, ip)
                            push!(sheath._e_sp, s_idx)
                            push!(sheath._e_lev, Int32(lev))
                            push!(sheath._e_gidx, Int32(gidx))
                            push!(sheath._e_tidx, Int32(tidx))
                            push!(sheath._e_p, Int32(p))
                            push!(sheath._e_hit, (xh, yh, zh))
                            push!(sheath._e_norm, (nx, ny, nz))
                        end
                    elseif is_iono && r2 <= r_shell_max2 && r2 > 1.0e-30
                        inv_r = 1.0 / sqrt(r2)
                        ip = _body_patch_index(
                            rx * inv_r, ry * inv_r, rz * inv_r,
                            sheath.n_theta_eff, cfg.n_phi, is_f2d,
                        )
                        sheath.Q_net_ext[ip] += qpv[p]
                    elseif is_elec && global_e_wcnt_ref[] < 64.0
                        global_e_wsum_ref[] += abs(qpv[p])
                        global_e_wcnt_ref[] += 1.0
                    end
                end
            end
        end
    end

    global_e_wsum = global_e_wsum_ref[]
    global_e_wcnt = global_e_wcnt_ref[]
    if nprocs > 1
        AMReX.parallel_reduce_sum_real_vec!(sheath.Q_i_abs)
        AMReX.parallel_reduce_sum_real_vec!(sheath.Q_e_inc)
        AMReX.parallel_reduce_sum_real_vec!(sheath._cnt_inc)
        AMReX.parallel_reduce_sum_real_vec!(sheath._w_sum_inc)
        if is_iono
            AMReX.parallel_reduce_sum_real_vec!(sheath.Q_net_ext)
        end
        global_e_wsum = Float64(AMReX.parallel_reduce_sum_real(global_e_wsum))
        global_e_wcnt = Float64(AMReX.parallel_reduce_sum_real(global_e_wcnt))
    end
    default_e_w = global_e_wcnt > 0.0 ? (global_e_wsum / global_e_wcnt) : 0.0

    # 2. Target absorbed electron charge per patch (floating vs FAC-aware)
    if is_iono
        if center_B !== nothing
            _measure_shell_fac!(sheath, grid, center_B, bcenter, R_eff)
        end
        @inbounds for k in 1:np_patch
            sheath._Q_e_target[k] = (
                sheath.Q_i_abs[k] +
                    sheath.J_r_target[k] * patch_area * dt +
                    sheath.Q_e_rem[k] -
                    cfg.alpha_q * sheath.Q_net_ext[k]
            )
        end
    else
        @inbounds for k in 1:np_patch
            sheath._Q_e_target[k] = sheath.Q_i_abs[k]
        end
    end

    # 3. Energy-sorted threshold solve & classification
    _solve_logical_sheath_cuts!(sheath, cfg)

    # 4. Apply absorption or reflection to each crossing electron (queue reflection current segments)
    sp_prev = 0
    lev_prev = -1
    gidx_prev = -1
    tidx_prev = -1
    local sv_cur
    has_J = (current_mf !== nothing && cfg.deposit_current && dt > 0.0)
    eps_refl = R_eff * 1.0e-9

    for idx in eachindex(sheath._e_E)
        s_idx = sheath._e_sp[idx]
        lev = Int(sheath._e_lev[idx])
        gidx = Int(sheath._e_gidx[idx])
        tidx = Int(sheath._e_tidx[idx])
        p = Int(sheath._e_p[idx])

        if s_idx != sp_prev || lev != lev_prev || gidx != gidx_prev || tidx != tidx_prev
            sv_cur = AMReX.tile_soa_views(species[s_idx].pc, lev, gidx, tidx, Val(4), Val(0))
            sp_prev = s_idx; lev_prev = lev; gidx_prev = gidx; tidx_prev = tidx
        end

        @inbounds begin
            if sheath._e_abs[idx]
                sv_cur.idcpu[p] = AMReX.make_invalid_idcpu(sv_cur.idcpu[p])
            else
                x1 = sv_cur.px[p]
                y1 = sv_cur.py[p]
                z1 = is_f2d ? bcenter[3] : sv_cur.pz[p]
                xh, yh, zh = sheath._e_hit[idx]
                nx, ny, nz = sheath._e_norm[idx]
                u = sv_cur.real[iup_][p]
                v = sv_cur.real[ivp_][p]
                w = sv_cur.real[iwp_][p]

                if cfg.reflected_bc == :thermal && cfg.T_reflect_e > 0.0
                    vth_r = sqrt(cfg.T_reflect_e / species[s_idx].mass)
                    vn_r = vth_r * sqrt(-2.0 * log(max(1.0e-30, rand(rng))))
                    t1, t2 = _ortho_tangent_basis(nx, ny, nz)
                    vt1 = vth_r * randn(rng)
                    vt2 = is_f2d ? 0.0 : vth_r * randn(rng)
                    un = vn_r * nx + vt1 * t1[1] + vt2 * t2[1]
                    vn = vn_r * ny + vt1 * t1[2] + vt2 * t2[2]
                    wn = is_f2d ? w : (vn_r * nz + vt1 * t1[3] + vt2 * t2[3])
                else
                    vn_in = u * nx + v * ny + w * nz
                    if vn_in < 0.0
                        un = u - 2.0 * vn_in * nx
                        vn = v - 2.0 * vn_in * ny
                        wn = is_f2d ? w : (w - 2.0 * vn_in * nz)
                    else
                        un, vn, wn = u, v, w
                    end
                end

                dx_in = (x1 - xh) * nx + (y1 - yh) * ny + (is_f2d ? 0.0 : (z1 - zh) * nz)
                dist_out = max(-dx_in, eps_refl)
                xrefl = xh + dist_out * nx
                yrefl = yh + dist_out * ny
                zrefl = is_f2d ? sv_cur.pz[p] : (zh + dist_out * nz)

                if has_J
                    v_out = is_f2d ? wn : ((zrefl - z1) * inv_dt)
                    push!(
                        sheath._j_segs,
                        (lev, gidx, x1, y1, is_f2d ? 0.0 : z1, xrefl, yrefl, is_f2d ? 0.0 : zrefl, sv_cur.real[iqp_][p], v_out),
                    )
                end

                sv_cur.px[p] = xrefl
                sv_cur.py[p] = yrefl
                if !is_f2d
                    sv_cur.pz[p] = zrefl
                end
                sv_cur.real[iup_][p] = un
                sv_cur.real[ivp_][p] = vn
                sv_cur.real[iwp_][p] = wn
            end
        end
    end

    # 5. Update remainder accumulator & perform deterministic single-owner cold FAC emission
    if is_iono && primary_elec > 0
        sp_e = species[primary_elec]
        vth_cold_e = cfg.T_cold_e > 0.0 ? sqrt(cfg.T_cold_e / sp_e.mass) : 0.0
        sp_i = primary_ion > 0 ? species[primary_ion] : sp_e
        vth_cold_i = cfg.T_cold_i > 0.0 ? sqrt(cfg.T_cold_i / sp_i.mass) : 0.0
        rad_emit = R_eff * (1.0 + 1.0e-5)

        for k in 1:np_patch
            targ = sheath._Q_e_target[k]
            if targ < 0.0
                need_q = -targ
                w_base = if cfg.weight_cold_e > 0.0
                    cfg.weight_cold_e
                elseif sheath._cnt_inc[k] > 0.0
                    sheath._w_sum_inc[k] / sheath._cnt_inc[k]
                else
                    default_e_w
                end

                n_emit = 0
                q_per_emit = 0.0
                if w_base > 0.0
                    n_emit = floor(Int, need_q / w_base)
                    q_per_emit = w_base
                elseif need_q > 0.0
                    n_emit = 1
                    q_per_emit = need_q
                end

                any_emit = nprocs > 1 ? (Float64(AMReX.parallel_reduce_max_real(n_emit > 0 ? 1.0 : 0.0)) > 0.5) : (n_emit > 0)
                if any_emit && n_emit > 0
                    nc_x, nc_y, nc_z = _patch_center_normal(k, sheath.n_theta_eff, cfg.n_phi, is_f2d)
                    found, lev_o, g_o, t_o, _, _, _ = _find_patch_emission_owner(
                        grid, nc_x, nc_y, nc_z, bcenter, rad_emit, is_f2d,
                    )
                    owner = nprocs > 1 ? round(Int, Float64(AMReX.parallel_reduce_max_real(found ? Float64(my_rank) : -1.0))) : (found ? my_rank : -1)
                    if owner >= 0
                        if owner == my_rank && found
                            plo_o = prob_lo(grid, lev_o)
                            dx_o = cell_size(grid, lev_o)
                            z_mid = plo_o[3] + 0.5 * dx_o[3]
                            for _ in 1:n_emit
                                nx, ny, nz = _sample_patch_normal(k, sheath.n_theta_eff, cfg.n_phi, is_f2d, rng)
                                t1, t2 = _ortho_tangent_basis(nx, ny, nz)
                                vn_e = sample_drifting_maxwellian_flux(0.0, vth_cold_e, rng)
                                vt1 = vth_cold_e * randn(rng)
                                vt2 = is_f2d ? 0.0 : vth_cold_e * randn(rng)
                                u_e = vn_e * nx + vt1 * t1[1] + vt2 * t2[1]
                                v_e = vn_e * ny + vt1 * t1[2] + vt2 * t2[2]
                                w_e = is_f2d ? 0.0 : (vn_e * nz + vt1 * t1[3] + vt2 * t2[3])
                                xh = bcenter[1] + rad_emit * nx
                                yh = bcenter[2] + rad_emit * ny
                                zh = is_f2d ? z_mid : (bcenter[3] + rad_emit * nz)
                                frac = 0.5 + 0.5 * rand(rng)
                                xe = xh + frac * dt * u_e
                                ye = yh + frac * dt * v_e
                                ze = is_f2d ? z_mid : (zh + frac * dt * w_e)
                                qp_e = -q_per_emit
                                _append_emitted_particle!(sp_e, lev_o, g_o, t_o, xe, ye, ze, u_e, v_e, w_e, qp_e, my_rank)
                                if has_J
                                    push!(
                                        sheath._j_segs,
                                        (lev_o, g_o, xh, yh, is_f2d ? 0.0 : zh, xe, ye, is_f2d ? 0.0 : ze, qp_e, is_f2d ? w_e : ((ze - zh) * inv_dt)),
                                    )
                                end
                            end
                        end
                        q_emitted = n_emit * q_per_emit
                        sheath.Q_e_emit[k] = q_emitted
                        sheath.Q_e_rem[k] = -(need_q - q_emitted)
                    else
                        sheath.Q_e_emit[k] = 0.0
                        sheath.Q_e_rem[k] = -need_q
                    end
                else
                    sheath.Q_e_rem[k] = -need_q
                end
            elseif targ >= sheath.Q_e_inc[k]
                def_q = targ - sheath.Q_e_inc[k]
                if cfg.emit_upward_ions_on_saturation && primary_ion > 0 && def_q > 0.0
                    ppc_i = sp_i.config.ppc[1] * sp_i.config.ppc[2] * (is_f2d ? 1 : sp_i.config.ppc[3])
                    w_i = sp_i.qom * sp_i.config.density * cell_volume(grid, 0) / max(1, ppc_i)
                    w_use = cfg.weight_cold_e > 0.0 ? cfg.weight_cold_e : (w_i > 0.0 ? w_i : def_q)
                    n_emit = floor(Int, def_q / max(1.0e-30, w_use))
                    any_emit = nprocs > 1 ? (Float64(AMReX.parallel_reduce_max_real(n_emit > 0 ? 1.0 : 0.0)) > 0.5) : (n_emit > 0)
                    if any_emit && n_emit > 0
                        nc_x, nc_y, nc_z = _patch_center_normal(k, sheath.n_theta_eff, cfg.n_phi, is_f2d)
                        found, lev_o, g_o, t_o, _, _, _ = _find_patch_emission_owner(
                            grid, nc_x, nc_y, nc_z, bcenter, rad_emit, is_f2d,
                        )
                        owner = nprocs > 1 ? round(Int, Float64(AMReX.parallel_reduce_max_real(found ? Float64(my_rank) : -1.0))) : (found ? my_rank : -1)
                        if owner >= 0
                            if owner == my_rank && found
                                plo_o = prob_lo(grid, lev_o)
                                dx_o = cell_size(grid, lev_o)
                                z_mid = plo_o[3] + 0.5 * dx_o[3]
                                for _ in 1:n_emit
                                    nx, ny, nz = _sample_patch_normal(k, sheath.n_theta_eff, cfg.n_phi, is_f2d, rng)
                                    t1, t2 = _ortho_tangent_basis(nx, ny, nz)
                                    vn_i = sample_drifting_maxwellian_flux(0.0, vth_cold_i, rng)
                                    vt1 = vth_cold_i * randn(rng)
                                    vt2 = is_f2d ? 0.0 : vth_cold_i * randn(rng)
                                    u_i = vn_i * nx + vt1 * t1[1] + vt2 * t2[1]
                                    v_i = vn_i * ny + vt1 * t1[2] + vt2 * t2[2]
                                    w_i_v = is_f2d ? 0.0 : (vn_i * nz + vt1 * t1[3] + vt2 * t2[3])
                                    xh = bcenter[1] + rad_emit * nx
                                    yh = bcenter[2] + rad_emit * ny
                                    zh = is_f2d ? z_mid : (bcenter[3] + rad_emit * nz)
                                    frac = 0.5 + 0.5 * rand(rng)
                                    xe = xh + frac * dt * u_i
                                    ye = yh + frac * dt * v_i
                                    ze = is_f2d ? z_mid : (zh + frac * dt * w_i_v)
                                    _append_emitted_particle!(sp_i, lev_o, g_o, t_o, xe, ye, ze, u_i, v_i, w_i_v, w_use, my_rank)
                                    if has_J
                                        push!(
                                            sheath._j_segs,
                                            (lev_o, g_o, xh, yh, is_f2d ? 0.0 : zh, xe, ye, is_f2d ? 0.0 : ze, w_use, is_f2d ? w_i_v : ((ze - zh) * inv_dt)),
                                        )
                                    end
                                end
                            end
                            sheath.Q_e_rem[k] = def_q - n_emit * w_use
                        else
                            sheath.Q_e_rem[k] = def_q
                        end
                    else
                        sheath.Q_e_rem[k] = def_q
                    end
                else
                    sheath.Q_e_rem[k] = 0.0
                end
            else
                sheath.Q_e_rem[k] = targ - sheath.Q_e_abs[k]
            end
        end
    end

    # 6. Deposit queued reflection/emission current segments safely inside AMReX each_fab
    if has_J && !isempty(sheath._j_segs)
        for lev in 0:(nlev - 1)
            plo_l = prob_lo(grid, lev)
            dx_l = cell_size(grid, lev)
            inv_dx_l = inv_cell_size(grid, lev)
            inv_vol_l = inv_cell_volume(grid, lev)
            AMReX.each_fab(current_mf[lev + 1]; tiling = false) do mfi, _, j_arr
                gidx = Int(AMReX.grid_index(mfi))
                @inbounds for seg in sheath._j_segs
                    (seg[1] == lev && seg[2] == gidx) || continue
                    _safe_j_deposit!(
                        j_arr, (seg[3], seg[4], seg[5]), (seg[6], seg[7], seg[8]),
                        seg[9], seg[10], plo_l, inv_dx_l, dx_l, inv_dt, inv_vol_l, is_f2d,
                    )
                end
            end
        end
    end

    if has_J && sum_current_boundary
        for lev in 0:(nlev - 1)
            geom = geometry(grid, lev)
            fold_wall_ghost_nodes!(grid, lev, current_mf[lev + 1], pbc)
            AMReX.sum_boundary!(current_mf[lev + 1], geom)
            AMReX.fill_boundary!(current_mf[lev + 1], geom)
            apply_fake2d_k_clamp!(current_mf[lev + 1], is_f2d)
        end
    end

    for sp in species
        sp.config.is_neutral && continue
        AMReX.redistribute!(sp.pc)
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Charge-Neutralizing Thermalizing Inner-Boundary Reservoir
# ---------------------------------------------------------------------------

@inline function _reservoir_taper(
        r::Float64, r_min::Float64, r_max::Float64, taper_width::Float64,
    )::Float64
    (r < r_min || r >= r_max) && return 0.0
    taper_width <= 0.0 && return 1.0
    r_flat = max(r_min, r_max - taper_width)
    r <= r_flat && return 1.0
    s = (r - r_flat) / (r_max - r_flat)
    return 0.5 * (1.0 + cos(π * s))
end

@inline function _cell_exterior_fraction(
        cx::Float64, cy::Float64, cz::Float64,
        dx::NTuple{3, Float64}, bcenter::NTuple{3, Float64},
        R::Float64, is_fake_2d::Bool,
    )::Float64
    rx = cx - bcenter[1]
    ry = cy - bcenter[2]
    rz = is_fake_2d ? 0.0 : (cz - bcenter[3])
    rc = sqrt(rx * rx + ry * ry + rz * rz)
    half_diag = 0.5 * (is_fake_2d ? sqrt(dx[1]^2 + dx[2]^2) : sqrt(dx[1]^2 + dx[2]^2 + dx[3]^2))
    rc - half_diag >= R && return 1.0
    rc + half_diag <= R && return 0.0

    R2 = R * R
    ns = 4
    inv_ns = 1.0 / ns
    x_lo = cx - 0.5 * dx[1]
    y_lo = cy - 0.5 * dx[2]
    z_lo = cz - 0.5 * dx[3]
    out = 0
    if is_fake_2d
        for sj in 0:(ns - 1), si in 0:(ns - 1)
            px = x_lo + (si + 0.5) * inv_ns * dx[1]
            py = y_lo + (sj + 0.5) * inv_ns * dx[2]
            (px - bcenter[1])^2 + (py - bcenter[2])^2 > R2 && (out += 1)
        end
        return out / (ns * ns)
    else
        for sk in 0:(ns - 1), sj in 0:(ns - 1), si in 0:(ns - 1)
            px = x_lo + (si + 0.5) * inv_ns * dx[1]
            py = y_lo + (sj + 0.5) * inv_ns * dx[2]
            pz = z_lo + (sk + 0.5) * inv_ns * dx[3]
            (px - bcenter[1])^2 + (py - bcenter[2])^2 + (pz - bcenter[3])^2 > R2 && (out += 1)
        end
        return out / (ns * ns * ns)
    end
end

@inline function _sample_exterior_point_in_cell(
        xlo::Float64, ylo::Float64, zlo::Float64,
        dx::NTuple{3, Float64}, bcenter::NTuple{3, Float64},
        R_body::Float64, is_fake_2d::Bool, rng::AbstractRNG,
    )::NTuple{3, Float64}
    R2 = R_body * R_body
    z_mid = zlo + 0.5 * dx[3]
    for _ in 1:32
        px = xlo + rand(rng) * dx[1]
        py = ylo + rand(rng) * dx[2]
        pz = is_fake_2d ? z_mid : (zlo + rand(rng) * dx[3])
        d2 = (px - bcenter[1])^2 + (py - bcenter[2])^2 + (is_fake_2d ? 0.0 : (pz - bcenter[3])^2)
        d2 > R2 && return (px, py, pz)
    end
    # Fallback: sample uniformly from exterior sub-cell centers so point stays in [xlo, xlo+dx)
    ns = 4
    inv_ns = 1.0 / ns
    cnt = 0
    bx = xlo + 0.5 * dx[1]
    by = ylo + 0.5 * dx[2]
    bz = z_mid
    if is_fake_2d
        for sj in 0:(ns - 1), si in 0:(ns - 1)
            px = xlo + (si + 0.5) * inv_ns * dx[1]
            py = ylo + (sj + 0.5) * inv_ns * dx[2]
            if (px - bcenter[1])^2 + (py - bcenter[2])^2 > R2
                cnt += 1
                if cnt == 1 || rand(rng) * cnt < 1.0
                    bx = px; by = py
                end
            end
        end
    else
        for sk in 0:(ns - 1), sj in 0:(ns - 1), si in 0:(ns - 1)
            px = xlo + (si + 0.5) * inv_ns * dx[1]
            py = ylo + (sj + 0.5) * inv_ns * dx[2]
            pz = zlo + (sk + 0.5) * inv_ns * dx[3]
            if (px - bcenter[1])^2 + (py - bcenter[2])^2 + (pz - bcenter[3])^2 > R2
                cnt += 1
                if cnt == 1 || rand(rng) * cnt < 1.0
                    bx = px; by = py; bz = pz
                end
            end
        end
    end
    return (bx, by, bz)
end

@inline function _cell_exterior_fraction(
        cx::Float64, cy::Float64, cz::Float64,
        dx::NTuple{3, Float64}, bcenter::NTuple{3, Float64},
        R::Float64, ::Nothing, ::NTuple{3, Float64}, ::NTuple{3, Float64}, is_fake_2d::Bool,
    )::Float64
    return _cell_exterior_fraction(cx, cy, cz, dx, bcenter, R, is_fake_2d)
end

@inline function _cell_exterior_fraction(
        cx::Float64, cy::Float64, cz::Float64,
        dx::NTuple{3, Float64}, bcenter::NTuple{3, Float64},
        R::Float64, bshape::BS, bblo::NTuple{3, Float64}, bbhi::NTuple{3, Float64}, is_fake_2d::Bool,
    )::Float64 where {BS <: AbstractGeoShape}
    ns = 4
    inv_ns = 1.0 / ns
    x_lo = cx - 0.5 * dx[1]
    y_lo = cy - 0.5 * dx[2]
    z_lo = cz - 0.5 * dx[3]
    r2 = R * R
    out = 0
    if is_fake_2d
        for sj in 0:(ns - 1), si in 0:(ns - 1)
            px = x_lo + (si + 0.5) * inv_ns * dx[1]
            py = y_lo + (sj + 0.5) * inv_ns * dx[2]
            _point_inside_body(px, py, bcenter[3], bcenter, r2, bshape, bblo, bbhi, true) || (out += 1)
        end
        return out / (ns * ns)
    else
        for sk in 0:(ns - 1), sj in 0:(ns - 1), si in 0:(ns - 1)
            px = x_lo + (si + 0.5) * inv_ns * dx[1]
            py = y_lo + (sj + 0.5) * inv_ns * dx[2]
            pz = z_lo + (sk + 0.5) * inv_ns * dx[3]
            _point_inside_body(px, py, pz, bcenter, r2, bshape, bblo, bbhi, false) || (out += 1)
        end
        return out / (ns * ns * ns)
    end
end

@inline function _sample_exterior_point_in_cell(
        xlo::Float64, ylo::Float64, zlo::Float64,
        dx::NTuple{3, Float64}, bcenter::NTuple{3, Float64},
        R_body::Float64, ::Nothing, ::NTuple{3, Float64}, ::NTuple{3, Float64},
        is_fake_2d::Bool, rng::AbstractRNG,
    )::NTuple{3, Float64}
    return _sample_exterior_point_in_cell(xlo, ylo, zlo, dx, bcenter, R_body, is_fake_2d, rng)
end

@inline function _sample_exterior_point_in_cell(
        xlo::Float64, ylo::Float64, zlo::Float64,
        dx::NTuple{3, Float64}, bcenter::NTuple{3, Float64},
        R_body::Float64, bshape::BS, bblo::NTuple{3, Float64}, bbhi::NTuple{3, Float64},
        is_fake_2d::Bool, rng::AbstractRNG,
    )::NTuple{3, Float64} where {BS <: AbstractGeoShape}
    R2 = R_body * R_body
    z_mid = zlo + 0.5 * dx[3]
    for _ in 1:32
        px = xlo + rand(rng) * dx[1]
        py = ylo + rand(rng) * dx[2]
        pz = is_fake_2d ? z_mid : (zlo + rand(rng) * dx[3])
        _point_inside_body(px, py, is_fake_2d ? bcenter[3] : pz, bcenter, R2, bshape, bblo, bbhi, is_fake_2d) ||
            return (px, py, pz)
    end
    ns = 4
    inv_ns = 1.0 / ns
    cnt = 0
    bx = xlo + 0.5 * dx[1]
    by = ylo + 0.5 * dx[2]
    bz = z_mid
    if is_fake_2d
        for sj in 0:(ns - 1), si in 0:(ns - 1)
            px = xlo + (si + 0.5) * inv_ns * dx[1]
            py = ylo + (sj + 0.5) * inv_ns * dx[2]
            if !_point_inside_body(px, py, bcenter[3], bcenter, R2, bshape, bblo, bbhi, true)
                cnt += 1
                if cnt == 1 || rand(rng) * cnt < 1.0
                    bx = px; by = py
                end
            end
        end
    else
        for sk in 0:(ns - 1), sj in 0:(ns - 1), si in 0:(ns - 1)
            px = xlo + (si + 0.5) * inv_ns * dx[1]
            py = ylo + (sj + 0.5) * inv_ns * dx[2]
            pz = zlo + (sk + 0.5) * inv_ns * dx[3]
            if !_point_inside_body(px, py, pz, bcenter, R2, bshape, bblo, bbhi, false)
                cnt += 1
                if cnt == 1 || rand(rng) * cnt < 1.0
                    bx = px; by = py; bz = pz
                end
            end
        end
    end
    return (bx, by, bz)
end

@inline function _sample_ExB_velocity(
        E_arr, B_arr, x::Float64, y::Float64, z::Float64,
        plo::NTuple{3, Float64}, inv_dx::NTuple{3, Float64}, is_fake_2d::Bool,
    )::NTuple{3, Float64}
    (i0, j0, k0), _, w = find_node_interpolation_cic(x, y, z, plo, inv_dx, is_fake_2d)
    ex, ey, ez = interpolate_node_vector_cic(E_arr, i0, j0, k0, w, is_fake_2d)
    bx, by, bz = interpolate_node_vector_cic(B_arr, i0, j0, k0, w, is_fake_2d)
    b2 = bx * bx + by * by + bz * bz
    b2 <= 1.0e-30 && return (0.0, 0.0, 0.0)
    inv_b2 = 1.0 / b2
    vx = (ey * bz - ez * by) * inv_b2
    vy = (ez * bx - ex * bz) * inv_b2
    vz = (ex * by - ey * bx) * inv_b2
    return (vx, vy, vz)
end

@doc raw"""
    apply_body_reservoir!(
        cfg::BodyReservoirConfig, species, grid::PICGrid, dt_eff::Float64;
        node_E=nothing, node_B=nothing, rng=Random.default_rng(),
    )

Apply a charge-neutralizing thermalizing plasma reservoir shell in $r \in [r_{\min}, r_{\max}]$:
1. Refills positive ions up to `n_floor * frac_ext * alpha_taper` at `T_ion` when deficient.
2. Independently neutralizes electron charge deficit/surplus (`tau_neutralize > 0`) at
   `T_elec` without injecting artificial positive ions (eliminating density ratchets).
3. Relaxes particle velocities via conservative Ornstein–Uhlenbeck / Krook cooling
   (`tau_cool > 0`) toward local $\mathbf{E}\times\mathbf{B}/B^2$ drift plus thermal spread.
"""
function apply_body_reservoir!(
        cfg::BodyReservoirConfig,
        species::AbstractVector{PicParticles},
        grid::PICGrid,
        dt_eff::Float64;
        node_E::Union{Nothing, AbstractVector{<:AMReX.JlMultiFab}} = nothing,
        node_B::Union{Nothing, AbstractVector{<:AMReX.JlMultiFab}} = nothing,
        rng::AbstractRNG = Random.default_rng(),
    )::Nothing
    grid.is_gpu && return _gpu_apply_body_reservoir!(cfg, species, grid, dt_eff, node_E, node_B, rng)
    !grid.config.use_body && return nothing
    return _apply_body_reservoir_typed!(cfg, species, grid, dt_eff, node_E, node_B, rng, grid.body_shape_eff)
end

@noinline function _apply_body_reservoir_typed!(
        cfg::BodyReservoirConfig,
        species::AbstractVector{PicParticles},
        grid::PICGrid,
        dt_eff::Float64,
        node_E::Union{Nothing, AbstractVector{<:AMReX.JlMultiFab}},
        node_B::Union{Nothing, AbstractVector{<:AMReX.JlMultiFab}},
        rng::AbstractRNG,
        bshape::BS,
    )::Nothing where {BS <: Union{Nothing, AbstractGeoShape}}
    R_body = bshape === nothing ? grid.config.body_radius : grid.body_bounding_radius
    r_min = cfg.r_min > 0.0 ? cfg.r_min : (bshape === nothing ? R_body : 0.0)
    r_max = cfg.r_max
    r_max > r_min || return nothing
    bblo = grid.body_aabb_lo
    bbhi = grid.body_aabb_hi

    primary_ion = 0
    primary_elec = 0
    for (s_idx, sp) in pairs(species)
        sp.config.is_neutral && continue
        sp.charge > 0.0 && primary_ion == 0 && (primary_ion = s_idx)
        sp.charge < 0.0 && primary_elec == 0 && (primary_elec = s_idx)
    end
    nlev = n_levels(grid)
    is_f2d = grid.is_fake_2d
    bcenter = grid.config.body_center
    my_rank = AMReX.mpi_rank()
    use_ExB = cfg.use_ExB_drift && node_E !== nothing && node_B !== nothing
    cool_e = cfg.tau_cool > 0.0 && (cfg.cool_species == :electrons || cfg.cool_species == :both)
    cool_i = cfg.tau_cool > 0.0 && (cfg.cool_species == :ions || cfg.cool_species == :both)

    for lev in 0:(nlev - 1)
        plo = prob_lo(grid, lev)
        dx = cell_size(grid, lev)
        inv_dx = inv_cell_size(grid, lev)
        V_cell = cell_volume(grid, lev)
        cs_mf = grid.cell_status[lev + 1]
        E_mf = use_ExB ? node_E[lev + 1] : nothing
        B_mf = use_ExB ? node_B[lev + 1] : nothing

        AMReX.each_fab(cs_mf) do mfi, vbx, cs_arr
            gidx = Int(AMReX.grid_index(mfi))
            tidx = Int(AMReX.local_tile_index(mfi))
            rx, ry, rz = AMReX.bounds(vbx)
            i0 = first(rx); j0 = first(ry); k0 = first(rz)
            nx_c = length(rx); ny_c = length(ry); nz_c = is_f2d ? 1 : length(rz)
            ncells = nx_c * ny_c * nz_c

            q_ion = zeros(Float64, ncells)
            q_elec = zeros(Float64, ncells)
            E_arr = use_ExB ? AMReX.array4(E_mf, mfi) : nothing
            B_arr = use_ExB ? AMReX.array4(B_mf, mfi) : nothing

            # 1. Gather per-cell ion and electron charge + apply OU velocity cooling
            for sp in species
                sp.config.is_neutral && continue
                is_elec = sp.charge < 0.0
                do_cool = is_elec ? cool_e : cool_i
                T_sp = is_elec ? cfg.T_elec : cfg.T_ion
                vth_sp = T_sp > 0.0 ? sqrt(T_sp / sp.mass) : 0.0

                np = Int(AMReX.tile_num_particles(sp.pc, Int32(lev), Int32(gidx), Int32(tidx)))
                np == 0 && continue
                sv = AMReX.tile_soa_views(sp.pc, lev, gidx, tidx, Val(4), Val(0))
                idv = sv.idcpu
                pxv, pyv, pzv = sv.px, sv.py, sv.pz
                qpv = sv.real[iqp_]
                upv, vpv, wpv = sv.real[iup_], sv.real[ivp_], sv.real[iwp_]

                @inbounds for p in 1:np
                    AMReX.is_valid_idcpu(idv[p]) || continue
                    xp = pxv[p]; yp = pyv[p]
                    zp = is_f2d ? bcenter[3] : pzv[p]
                    ic = floor(Int, (xp - plo[1]) * inv_dx[1])
                    jc = floor(Int, (yp - plo[2]) * inv_dx[2])
                    kc = is_f2d ? k0 : floor(Int, (zp - plo[3]) * inv_dx[3])
                    (i0 <= ic <= last(rx) && j0 <= jc <= last(ry) && (is_f2d || k0 <= kc <= last(rz))) || continue

                    cidx = 1 + (ic - i0) + nx_c * ((jc - j0) + ny_c * (kc - k0))
                    if is_elec
                        q_elec[cidx] += qpv[p]
                    else
                        q_ion[cidx] += qpv[p]
                    end

                    if do_cool
                        rxp = xp - bcenter[1]
                        ryp = yp - bcenter[2]
                        rzp = is_f2d ? 0.0 : (zp - bcenter[3])
                        rp = sqrt(rxp * rxp + ryp * ryp + rzp * rzp)
                        alpha = _reservoir_taper(rp, r_min, r_max, cfg.taper_width)
                        if alpha > 0.0
                            r_ou = alpha * (dt_eff / cfg.tau_cool)
                            c_dec = exp(-r_ou)
                            sig_ou = vth_sp * sqrt(max(0.0, 1.0 - c_dec * c_dec))
                            if use_ExB
                                vdx, vdy, vdz = _sample_ExB_velocity(
                                    E_arr, B_arr, xp, yp, is_f2d ? 0.0 : zp, plo, inv_dx, is_f2d,
                                )
                            else
                                vdx = 0.0; vdy = 0.0; vdz = 0.0
                            end
                            upv[p] = vdx + c_dec * (upv[p] - vdx) + sig_ou * randn(rng)
                            vpv[p] = vdy + c_dec * (vpv[p] - vdy) + sig_ou * randn(rng)
                            wpv[p] = vdz + c_dec * (wpv[p] - vdz) + sig_ou * randn(rng)
                        end
                    end
                end
            end

            need_trim = cfg.tau_neutralize > 0.0 && primary_elec > 0
            trim_factor = need_trim ? ones(Float64, ncells) : Float64[]
            add_i_x = Float64[]; add_i_y = Float64[]; add_i_z = Float64[]
            add_i_u = Float64[]; add_i_v = Float64[]; add_i_w = Float64[]; add_i_q = Float64[]
            add_e_x = Float64[]; add_e_y = Float64[]; add_e_z = Float64[]
            add_e_u = Float64[]; add_e_v = Float64[]; add_e_w = Float64[]; add_e_q = Float64[]

            vth_i = (primary_ion > 0 && cfg.T_ion > 0.0) ? sqrt(cfg.T_ion / species[primary_ion].mass) : 0.0
            vth_e = (primary_elec > 0 && cfg.T_elec > 0.0) ? sqrt(cfg.T_elec / species[primary_elec].mass) : 0.0
            k_iter = is_f2d ? (k0:k0) : rz

            @inbounds for kc in k_iter, jc in ry, ic in rx
                bits = cs_arr[ic, jc, kc, 1]
                (Bit.is_refined(bits) || Bit.is_body_interior(bits)) && continue
                cx = plo[1] + (ic + 0.5) * dx[1]
                cy = plo[2] + (jc + 0.5) * dx[2]
                cz = is_f2d ? bcenter[3] : (plo[3] + (kc + 0.5) * dx[3])
                rx_c = cx - bcenter[1]
                ry_c = cy - bcenter[2]
                rz_c = is_f2d ? 0.0 : (cz - bcenter[3])
                rc = sqrt(rx_c * rx_c + ry_c * ry_c + rz_c * rz_c)
                h_half = 0.5 * (is_f2d ? sqrt(dx[1]^2 + dx[2]^2) : sqrt(dx[1]^2 + dx[2]^2 + dx[3]^2))
                (rc + h_half >= r_min && rc - h_half < r_max) || continue

                frac_ext = _cell_exterior_fraction(cx, cy, cz, dx, bcenter, R_body, bshape, bblo, bbhi, is_f2d)
                frac_ext <= 0.0 && continue
                r_eval = max(rc, r_min + 1.0e-12)
                alpha = _reservoir_taper(r_eval, r_min, r_max, cfg.taper_width)
                alpha <= 0.0 && continue

                cidx = 1 + (ic - i0) + nx_c * ((jc - j0) + ny_c * (kc - k0))
                xlo_c = plo[1] + ic * dx[1]
                ylo_c = plo[2] + jc * dx[2]
                zlo_c = plo[3] + kc * dx[3]
                if use_ExB
                    vdx, vdy, vdz = _sample_ExB_velocity(
                        E_arr, B_arr, cx, cy, is_f2d ? 0.0 : cz, plo, inv_dx, is_f2d,
                    )
                else
                    vdx = 0.0; vdy = 0.0; vdz = 0.0
                end

                # 2a. Ion density-floor refill (positive ions only; zero ratchet)
                if cfg.n_floor > 0.0 && primary_ion > 0
                    sp_i = species[primary_ion]
                    q_floor = sp_i.charge * cfg.n_floor * V_cell * frac_ext
                    deficit_i = alpha * (q_floor - q_ion[cidx])
                    if deficit_i > 1.0e-30
                        n_add = clamp(round(Int, cfg.ppc_target * (deficit_i / max(1.0e-30, q_floor))), 1, max(1, cfg.ppc_target))
                        qp_add = deficit_i / n_add
                        for _ in 1:n_add
                            px, py, pz = _sample_exterior_point_in_cell(
                                xlo_c, ylo_c, zlo_c, dx, bcenter, R_body, bshape, bblo, bbhi, is_f2d, rng,
                            )
                            push!(add_i_x, px); push!(add_i_y, py); push!(add_i_z, pz)
                            push!(add_i_u, vdx + vth_i * randn(rng))
                            push!(add_i_v, vdy + vth_i * randn(rng))
                            push!(add_i_w, vdz + vth_i * randn(rng))
                            push!(add_i_q, qp_add)
                        end
                        q_ion[cidx] += deficit_i
                    end
                end

                # 2b. Independent electron-only charge neutralization
                if need_trim
                    q_err = q_ion[cidx] + q_elec[cidx]
                    f_neut = clamp(alpha * (dt_eff / cfg.tau_neutralize), 0.0, 1.0)
                    if q_err > 1.0e-30 && f_neut > 0.0
                        q_inj_mag = f_neut * q_err
                        sp_e = species[primary_elec]
                        q_ref_e = max(1.0e-30, max(abs(sp_e.charge) * cfg.n_floor * V_cell * frac_ext, q_ion[cidx]) / max(1, cfg.ppc_target))
                        n_add = clamp(ceil(Int, q_inj_mag / q_ref_e), 1, max(1, 2 * cfg.ppc_target))
                        qp_e = -q_inj_mag / n_add
                        for _ in 1:n_add
                            px, py, pz = _sample_exterior_point_in_cell(
                                xlo_c, ylo_c, zlo_c, dx, bcenter, R_body, bshape, bblo, bbhi, is_f2d, rng,
                            )
                            push!(add_e_x, px); push!(add_e_y, py); push!(add_e_z, pz)
                            push!(add_e_u, vdx + vth_e * randn(rng))
                            push!(add_e_v, vdy + vth_e * randn(rng))
                            push!(add_e_w, vdz + vth_e * randn(rng))
                            push!(add_e_q, qp_e)
                        end
                    elseif q_err < -1.0e-30 && f_neut > 0.0 && abs(q_elec[cidx]) > 1.0e-30
                        q_trim = f_neut * (-q_err)
                        trim_factor[cidx] = max(0.0, 1.0 - q_trim / abs(q_elec[cidx]))
                    end
                end
            end

            if need_trim
                for sp in species
                    (sp.config.is_neutral || sp.charge >= 0.0) && continue
                    np = Int(AMReX.tile_num_particles(sp.pc, Int32(lev), Int32(gidx), Int32(tidx)))
                    np == 0 && continue
                    sv = AMReX.tile_soa_views(sp.pc, lev, gidx, tidx, Val(4), Val(0))
                    idv = sv.idcpu
                    pxv, pyv, pzv = sv.px, sv.py, sv.pz
                    qpv = sv.real[iqp_]
                    @inbounds for p in 1:np
                        AMReX.is_valid_idcpu(idv[p]) || continue
                        ic = floor(Int, (pxv[p] - plo[1]) * inv_dx[1])
                        jc = floor(Int, (pyv[p] - plo[2]) * inv_dx[2])
                        kc = is_f2d ? k0 : floor(Int, (pzv[p] - plo[3]) * inv_dx[3])
                        (i0 <= ic <= last(rx) && j0 <= jc <= last(ry) && (is_f2d || k0 <= kc <= last(rz))) || continue
                        cidx = 1 + (ic - i0) + nx_c * ((jc - j0) + ny_c * (kc - k0))
                        tf = trim_factor[cidx]
                        if tf < 1.0
                            if tf <= 1.0e-12
                                idv[p] = AMReX.make_invalid_idcpu(idv[p])
                            else
                                qpv[p] *= tf
                            end
                        end
                    end
                end
            end

            if !isempty(add_i_x) && primary_ion > 0
                sp_i = species[primary_ion]
                n_add = length(add_i_x)
                AMReX.ensure_tile!(sp_i.pc, Int32(lev), Int32(gidx), Int32(tidx))
                old_np = Int(AMReX.tile_num_particles(sp_i.pc, Int32(lev), Int32(gidx), Int32(tidx)))
                AMReX.resize_tile!(sp_i.pc, Int32(lev), Int32(gidx), Int32(tidx), old_np + n_add)
                sv = AMReX.tile_soa_views(sp_i.pc, lev, gidx, tidx, Val(4), Val(1))
                @inbounds for m in 1:n_add
                    dst = old_np + m
                    sv.idcpu[dst] = AMReX.pack_idcpu(sp_i.next_id, my_rank)
                    sv.px[dst] = add_i_x[m]; sv.py[dst] = add_i_y[m]; sv.pz[dst] = add_i_z[m]
                    sv.real[iqp_][dst] = add_i_q[m]
                    sv.real[iup_][dst] = add_i_u[m]; sv.real[ivp_][dst] = add_i_v[m]; sv.real[iwp_][dst] = add_i_w[m]
                    sv.int[isupID_][dst] = Int32(sp_i.species_id)
                    sp_i.next_id += 1
                end
            end

            if !isempty(add_e_x) && primary_elec > 0
                sp_e = species[primary_elec]
                n_add = length(add_e_x)
                AMReX.ensure_tile!(sp_e.pc, Int32(lev), Int32(gidx), Int32(tidx))
                old_np = Int(AMReX.tile_num_particles(sp_e.pc, Int32(lev), Int32(gidx), Int32(tidx)))
                AMReX.resize_tile!(sp_e.pc, Int32(lev), Int32(gidx), Int32(tidx), old_np + n_add)
                sv = AMReX.tile_soa_views(sp_e.pc, lev, gidx, tidx, Val(4), Val(1))
                @inbounds for m in 1:n_add
                    dst = old_np + m
                    sv.idcpu[dst] = AMReX.pack_idcpu(sp_e.next_id, my_rank)
                    sv.px[dst] = add_e_x[m]; sv.py[dst] = add_e_y[m]; sv.pz[dst] = add_e_z[m]
                    sv.real[iqp_][dst] = add_e_q[m]
                    sv.real[iup_][dst] = add_e_u[m]; sv.real[ivp_][dst] = add_e_v[m]; sv.real[iwp_][dst] = add_e_w[m]
                    sv.int[isupID_][dst] = Int32(sp_e.species_id)
                    sp_e.next_id += 1
                end
            end
        end
    end

    for sp in species
        sp.config.is_neutral && continue
        AMReX.redistribute!(sp.pc)
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Tier 2: Implicit Tapered Parallel-Conductivity Collar (BodyCollarConfig)
# ---------------------------------------------------------------------------

@inline _has_active_collar(::Nothing) = false
@inline _has_active_collar(bc::BodyCollarConfig) =
    bc.r_max > bc.r_min && (bc.sigma_par > 0.0 || bc.sigma_perp > 0.0 || bc.taper_theta)

@inline _has_collar_sigma(::Nothing) = false
@inline _has_collar_sigma(bc::BodyCollarConfig) =
    bc.r_max > bc.r_min && (bc.sigma_par > 0.0 || bc.sigma_perp > 0.0)

@inline _has_tapered_theta(::Nothing) = false
@inline _has_tapered_theta(bc::BodyCollarConfig) =
    bc.r_max > bc.r_min && bc.taper_theta

@inline function _collar_weight(r::Float64, bc::BodyCollarConfig)::Float64
    (r < bc.r_min || r >= bc.r_max || bc.r_max <= bc.r_min) && return 0.0
    bc.taper_width <= 0.0 && return 1.0
    r_flat = max(bc.r_min, bc.r_max - bc.taper_width)
    r <= r_flat && return 1.0
    s = (r - r_flat) / (bc.r_max - r_flat)
    return 0.5 * (1.0 + cos(π * s))
end

@inline function _collar_weight_at(
        x::Float64, y::Float64, z::Float64,
        bcenter::NTuple{3, Float64}, is_fake_2d::Bool, bc::BodyCollarConfig,
    )::Float64
    rx = x - bcenter[1]
    ry = y - bcenter[2]
    rz = is_fake_2d ? 0.0 : (z - bcenter[3])
    return _collar_weight(sqrt(rx * rx + ry * ry + rz * rz), bc)
end

@inline function _collar_theta(w::Float64, theta_base::Float64, bc::BodyCollarConfig)::Float64
    (!bc.taper_theta || w <= 0.0) && return theta_base
    return theta_base + w * (bc.theta_inner - theta_base)
end

@inline function _cap_collar_sigma(
        sigma::Float64, theta_eff::Float64, dt::Float64, bc::BodyCollarConfig,
    )::Float64
    (sigma <= 0.0 || dt <= 0.0) && return 0.0
    if bc.deadbeat_cap && theta_eff < 1.0
        sig_max = bc.max_damping / (fourPI * (1.0 - theta_eff) * dt)
        return min(sigma, sig_max)
    end
    return sigma
end

"""
    _collar_tensor_at(b1, b2, b3, x, y, z, bcenter, is_fake_2d, theta_base, dt, bc)
        -> (w, theta_eff, S11, S21, S31, S12, S22, S32, S13, S23, S33)

Evaluate the collar weight `w`, local implicitness `theta_eff`, and the symmetric
3x3 conductivity tensor ``\\boldsymbol{\\sigma}(r)`` at node `(x, y, z)` using the local
magnetic field `(b1, b2, b3)`.
"""
@inline function _collar_tensor_at(
        b1::Float64, b2::Float64, b3::Float64,
        x::Float64, y::Float64, z::Float64,
        bcenter::NTuple{3, Float64}, is_fake_2d::Bool,
        theta_base::Float64, dt::Float64, bc::BodyCollarConfig,
    )::NTuple{11, Float64}
    w = _collar_weight_at(x, y, z, bcenter, is_fake_2d, bc)
    w <= 0.0 && return (0.0, theta_base, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    theta_eff = _collar_theta(w, theta_base, bc)
    sig_par = _cap_collar_sigma(w * bc.sigma_par, theta_eff, dt, bc)
    sig_perp = _cap_collar_sigma(w * bc.sigma_perp, theta_eff, dt, bc)
    B2 = b1 * b1 + b2 * b2 + b3 * b3
    if B2 > 1.0e-30
        invB = 1.0 / sqrt(B2)
        bx = b1 * invB
        by = b2 * invB
        bz = b3 * invB
        diff = sig_par - sig_perp
        s11 = sig_perp + diff * bx * bx
        s22 = sig_perp + diff * by * by
        s33 = sig_perp + diff * bz * bz
        s12 = diff * bx * by
        s13 = diff * bx * bz
        s23 = diff * by * bz
        return (w, theta_eff, s11, s12, s13, s12, s22, s23, s13, s23, s33)
    end
    return (w, theta_eff, sig_perp, 0.0, 0.0, 0.0, sig_perp, 0.0, 0.0, 0.0, sig_perp)
end

function _add_body_collar_mm!(sim, dt::Float64)
    bc = sim.body_collar
    _has_collar_sigma(bc) || return nothing
    grid = sim.grid
    nlev = n_levels(grid)
    is_fake_2d = grid.is_fake_2d
    bcenter = grid.config.body_center
    theta_base = sim.solver_cfg.theta
    base0 = stencil_offset_to_idx(0, 0, 0, is_fake_2d) * 9
    node_B_lorentz = lorentz_node_B(sim)

    for lev in 0:(nlev - 1)
        plo = prob_lo(grid, lev)
        dx = cell_size(grid, lev)
        M_mf = sim.node_mm[lev + 1]
        B_mf = node_B_lorentz[lev + 1]
        z_mid = plo[3] + 0.5 * dx[3]
        AMReX.each_fab(M_mf) do mfi, vbx, m_arr
            B_arr = AMReX.array4(B_mf, mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for k in rz, j in ry, i in rx
                x = plo[1] + i * dx[1]
                y = plo[2] + j * dx[2]
                z = is_fake_2d ? z_mid : (plo[3] + k * dx[3])
                w, _, s11, s21, s31, s12, s22, s32, s13, s23, s33 = _collar_tensor_at(
                    Float64(B_arr[i, j, k, 1]), Float64(B_arr[i, j, k, 2]), Float64(B_arr[i, j, k, 3]),
                    x, y, z, bcenter, is_fake_2d, theta_base, dt, bc,
                )
                w <= 0.0 && continue
                m_arr[i, j, k, base0 + 1] += s11
                m_arr[i, j, k, base0 + 2] += s21
                m_arr[i, j, k, base0 + 3] += s31
                m_arr[i, j, k, base0 + 4] += s12
                m_arr[i, j, k, base0 + 5] += s22
                m_arr[i, j, k, base0 + 6] += s32
                m_arr[i, j, k, base0 + 7] += s13
                m_arr[i, j, k, base0 + 8] += s23
                m_arr[i, j, k, base0 + 9] += s33
            end
        end
    end
    return nothing
end

function _add_body_collar_J_level!(sim, lev::Int, E_mf::AMReX.JlMultiFab, J_mf::AMReX.JlMultiFab, dt::Float64)
    bc = sim.body_collar
    _has_collar_sigma(bc) || return nothing
    grid = sim.grid
    is_fake_2d = grid.is_fake_2d
    bcenter = grid.config.body_center
    theta_base = sim.solver_cfg.theta
    B_mf = lorentz_node_B(sim)[lev + 1]
    plo = prob_lo(grid, lev)
    dx = cell_size(grid, lev)
    z_mid = plo[3] + 0.5 * dx[3]

    AMReX.each_fab(J_mf) do mfi, vbx, j_arr
        e_arr = AMReX.array4(E_mf, mfi)
        B_arr = AMReX.array4(B_mf, mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        @inbounds for k in rz, j in ry, i in rx
            x = plo[1] + i * dx[1]
            y = plo[2] + j * dx[2]
            z = is_fake_2d ? z_mid : (plo[3] + k * dx[3])
            w, _, s11, s21, s31, s12, s22, s32, s13, s23, s33 = _collar_tensor_at(
                Float64(B_arr[i, j, k, 1]), Float64(B_arr[i, j, k, 2]), Float64(B_arr[i, j, k, 3]),
                x, y, z, bcenter, is_fake_2d, theta_base, dt, bc,
            )
            w <= 0.0 && continue
            ex = Float64(e_arr[i, j, k, 1])
            ey = Float64(e_arr[i, j, k, 2])
            ez = Float64(e_arr[i, j, k, 3])
            j_arr[i, j, k, 1] += s11 * ex + s12 * ey + s13 * ez
            j_arr[i, j, k, 2] += s21 * ex + s22 * ey + s23 * ez
            j_arr[i, j, k, 3] += s31 * ex + s32 * ey + s33 * ez
        end
    end
    return nothing
end

function _add_body_collar_J!(sim, E_mf_vec, J_mf_vec, dt::Float64)
    _has_collar_sigma(sim.body_collar) || return nothing
    for lev in 0:(n_levels(sim.grid) - 1)
        _add_body_collar_J_level!(sim, lev, E_mf_vec[lev + 1], J_mf_vec[lev + 1], dt)
    end
    return nothing
end

# Magnetosphere-Ionosphere (MI) coupling via IonosphereElectrodynamics.jl
#
# Extracts field-aligned currents J_parallel = (J ⋅ B) / |B| from `center_B` + optional
# `IntrinsicB0Fields` on a shell at radius `r_fac`, maps to the ionospheric grid via batched
# `AMReX.parallel_reduce_sum_real_vec!`, solves for electrostatic potential Φ, and prescribes
# `E = -∇Φ + E_corot` inside planetary body nodes under `BODY_IONOSPHERE`.

"""
    PICIonosphereCoupler(solver::IonosphereSolver; r_fac, field_model = DipoleFieldModel(solver.frame),
                         cadence_steps = 1, cadence_dt = 0.0, fac_scale = 1.0,
                         e_scale = 1.0, active = true)

Coupler connecting a `HybridSimulation` or `ImplicitPICSimulation` to an
`IonosphereElectrodynamics.IonosphereSolver`.
"""
mutable struct PICIonosphereCoupler{FT <: AbstractFloat, FM <: AbstractIonosphereFieldModel}
    solver::IonosphereSolver{FT}
    field_model::FM
    r_fac::Float64
    cadence_steps::Int
    cadence_dt::Float64
    last_solve_step::Int
    last_solve_time::Float64
    fac_scale::Float64
    e_scale::Float64
    active::Bool
    jr_buf::Matrix{FT}
    flat_buf::Vector{Float64}
    found_mask::BitVector
    sample_pts::Vector{NTuple{3, Float64}}
    br_over_b::Vector{Float64}
    b_iono_mag::Vector{Float64}
    pt_valid::BitVector
end

function PICIonosphereCoupler(
        solver::IonosphereSolver{FT};
        r_fac::Real = 1.5 * Float64(solver.frame.r_iono),
        field_model::AbstractIonosphereFieldModel = DipoleFieldModel(solver.frame),
        cadence_steps::Int = 1,
        cadence_dt::Real = 0.0,
        fac_scale::Real = 1.0,
        e_scale::Real = 1.0,
        active::Bool = true,
    ) where {FT <: AbstractFloat}
    rf = Float64(r_fac)
    rf > Float64(solver.frame.r_iono) || throw(
        ArgumentError("r_fac ($rf) must exceed solver.frame.r_iono ($(solver.frame.r_iono))"),
    )
    nt = solver.n_theta
    np = solver.n_phi
    npts = nt * np
    jr_buf = zeros(FT, nt, np)
    flat_buf = zeros(Float64, 2 * npts)
    found_mask = falses(npts)
    sample_pts = Vector{NTuple{3, Float64}}(undef, npts)
    br_over_b = Vector{Float64}(undef, npts)
    b_iono_mag = Vector{Float64}(undef, npts)
    pt_valid = falses(npts)

    idx = 0
    for j in 1:np, i in 1:nt
        idx += 1
        ok, x_fac, _, _, b_mag, br_b = map_fac_sample_point(
            field_model, Float64(solver.theta[i]), Float64(solver.phi[j]), rf,
        )
        pt_valid[idx] = ok
        if ok
            sample_pts[idx] = (Float64(x_fac[1]), Float64(x_fac[2]), Float64(x_fac[3]))
            b_iono_mag[idx] = Float64(b_mag)
            br_over_b[idx] = Float64(br_b)
        else
            sample_pts[idx] = (0.0, 0.0, 0.0)
            b_iono_mag[idx] = 0.0
            br_over_b[idx] = 0.0
        end
    end

    return PICIonosphereCoupler{FT, typeof(field_model)}(
        solver,
        field_model,
        rf,
        max(1, cadence_steps),
        Float64(cadence_dt),
        -1,
        -Inf,
        Float64(fac_scale),
        Float64(e_scale),
        active,
        jr_buf,
        flat_buf,
        found_mask,
        sample_pts,
        br_over_b,
        b_iono_mag,
        pt_valid,
    )
end

@inline function _pic_cell_curl_b1(
        arr, i::Int, j::Int, k::Int, inv_dx::NTuple{3, Float64}, active::NTuple{3, Bool},
    )::NTuple{3, Float64}
    ax = axes(arr, 1); ay = axes(arr, 2); az = axes(arr, 3)
    dBx_dy = 0.0; dBx_dz = 0.0
    dBy_dx = 0.0; dBy_dz = 0.0
    dBz_dx = 0.0; dBz_dy = 0.0
    @inbounds begin
        if active[1]
            im = max(first(ax), i - 1); ip = min(last(ax), i + 1)
            span = Float64(ip - im)
            if span > 0.0
                s = inv_dx[1] / span
                dBy_dx = (arr[ip, j, k, 2] - arr[im, j, k, 2]) * s
                dBz_dx = (arr[ip, j, k, 3] - arr[im, j, k, 3]) * s
            end
        end
        if active[2]
            jm = max(first(ay), j - 1); jp = min(last(ay), j + 1)
            span = Float64(jp - jm)
            if span > 0.0
                s = inv_dx[2] / span
                dBx_dy = (arr[i, jp, k, 1] - arr[i, jm, k, 1]) * s
                dBz_dy = (arr[i, jp, k, 3] - arr[i, jm, k, 3]) * s
            end
        end
        if active[3]
            km = max(first(az), k - 1); kp = min(last(az), k + 1)
            span = Float64(kp - km)
            if span > 0.0
                s = inv_dx[3] / span
                dBx_dz = (arr[i, j, kp, 1] - arr[i, j, km, 1]) * s
                dBy_dz = (arr[i, j, kp, 2] - arr[i, j, km, 2]) * s
            end
        end
    end
    return (dBz_dy - dBy_dz, dBx_dz - dBz_dx, dBy_dx - dBx_dy)
end

@inline function _pic_trilin(
        arr, i0::Int, j0::Int, k0::Int, i1::Int, j1::Int, k1::Int,
        wx::Float64, wy::Float64, wz::Float64, c::Int,
    )::Float64
    ax = axes(arr, 1); ay = axes(arr, 2); az = axes(arr, 3)
    xa = clamp(i0, first(ax), last(ax)); xb = clamp(i1, first(ax), last(ax))
    ya = clamp(j0, first(ay), last(ay)); yb = clamp(j1, first(ay), last(ay))
    za = clamp(k0, first(az), last(az)); zb = clamp(k1, first(az), last(az))
    @inbounds begin
        c00 = (1.0 - wx) * arr[xa, ya, za, c] + wx * arr[xb, ya, za, c]
        c10 = (1.0 - wx) * arr[xa, yb, za, c] + wx * arr[xb, yb, za, c]
        c01 = (1.0 - wx) * arr[xa, ya, zb, c] + wx * arr[xb, ya, zb, c]
        c11 = (1.0 - wx) * arr[xa, yb, zb, c] + wx * arr[xb, yb, zb, c]
        c0 = (1.0 - wy) * c00 + wy * c10
        c1 = (1.0 - wy) * c01 + wy * c11
        return (1.0 - wz) * c0 + wz * c1
    end
end

@inline function _pic_trilin_curl(
        arr, i0::Int, j0::Int, k0::Int, i1::Int, j1::Int, k1::Int,
        wx::Float64, wy::Float64, wz::Float64,
        inv_dx::NTuple{3, Float64}, active::NTuple{3, Bool},
    )::NTuple{3, Float64}
    ax = axes(arr, 1); ay = axes(arr, 2); az = axes(arr, 3)
    xa = clamp(i0, first(ax), last(ax)); xb = clamp(i1, first(ax), last(ax))
    ya = clamp(j0, first(ay), last(ay)); yb = clamp(j1, first(ay), last(ay))
    za = clamp(k0, first(az), last(az)); zb = clamp(k1, first(az), last(az))
    j000 = _pic_cell_curl_b1(arr, xa, ya, za, inv_dx, active)
    j100 = _pic_cell_curl_b1(arr, xb, ya, za, inv_dx, active)
    j010 = _pic_cell_curl_b1(arr, xa, yb, za, inv_dx, active)
    j110 = _pic_cell_curl_b1(arr, xb, yb, za, inv_dx, active)
    j001 = _pic_cell_curl_b1(arr, xa, ya, zb, inv_dx, active)
    j101 = _pic_cell_curl_b1(arr, xb, ya, zb, inv_dx, active)
    j011 = _pic_cell_curl_b1(arr, xa, yb, zb, inv_dx, active)
    j111 = _pic_cell_curl_b1(arr, xb, yb, zb, inv_dx, active)
    return ntuple(3) do d
        c00 = (1.0 - wx) * j000[d] + wx * j100[d]
        c10 = (1.0 - wx) * j010[d] + wx * j110[d]
        c01 = (1.0 - wx) * j001[d] + wx * j101[d]
        c11 = (1.0 - wx) * j011[d] + wx * j111[d]
        c0 = (1.0 - wy) * c00 + wy * c10
        c1 = (1.0 - wy) * c01 + wy * c11
        (1.0 - wz) * c0 + wz * c1
    end
end

"""
    extract_fac!(coupler::PICIonosphereCoupler, sim; center_B = sim.center_B, b0 = sim.b0) -> Matrix

Extract field-aligned currents `Jr` onto `coupler.jr_buf` from a `HybridSimulation` or
`ImplicitPICSimulation` using batched `AMReX.parallel_reduce_sum_real_vec!` reductions.
"""
function extract_fac!(
        coupler::PICIonosphereCoupler{FT},
        sim;
        center_B = sim.center_B,
        b0 = sim.b0,
    ) where {FT}
    nt = coupler.solver.n_theta
    np = coupler.solver.n_phi
    npts = nt * np
    fill!(coupler.jr_buf, zero(FT))
    fill!(coupler.found_mask, false)

    grid = sim.grid
    nx_c, ny_c, nz_c = grid.config.n_cells
    active = (nx_c > 1, ny_c > 1, !grid.is_fake_2d && nz_c > 1)
    nlev = n_levels(grid)
    flat = coupler.flat_buf

    for lev in (nlev - 1):-1:0
        fill!(flat, 0.0)
        plo = prob_lo(grid, lev)
        dx = cell_size(grid, lev)
        phi_hi = (plo[1] + grid.config.n_cells[1] * (2^lev == 1 ? dx[1] : dx[1]))
        # Use Geometry domain bounds directly to get exact level cell counts
        dom = AMReX.domain(geometry(grid, lev))
        rxd, ryd, rzd = AMReX.bounds(dom)
        nx_dom = last(rxd) + 1
        ny_dom = last(ryd) + 1
        nz_dom = last(rzd) + 1
        phi_hi = (plo[1] + nx_dom * dx[1], plo[2] + ny_dom * dx[2], plo[3] + nz_dom * dx[3])
        inv_dx = (
            active[1] ? 1.0 / dx[1] : 0.0,
            active[2] ? 1.0 / dx[2] : 0.0,
            active[3] ? 1.0 / dx[3] : 0.0,
        )
        bmf = center_B[lev + 1]
        AMReX.fill_boundary!(bmf, geometry(grid, lev))
        host_bmf = bmf
        if !AMReX.is_host_accessible(bmf)
            host_bmf = AMReX.pinned_multifab(bmf)
            AMReX.copy_mf_to_host!(host_bmf, bmf; nghost = -1, sync = true)
        end

        AMReX.each_fab(host_bmf) do _, vbx, arr
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for idx in 1:npts
                coupler.found_mask[idx] && continue
                coupler.pt_valid[idx] || continue
                x, y, z = coupler.sample_pts[idx]

                rx_rel = active[1] ? (x - plo[1]) * inv_dx[1] : 0.0
                ry_rel = active[2] ? (y - plo[2]) * inv_dx[2] : 0.0
                rz_rel = active[3] ? (z - plo[3]) * inv_dx[3] : 0.0

                ic = active[1] ? (x == phi_hi[1] ? min(floor(Int, rx_rel), nx_dom - 1) : floor(Int, rx_rel)) : 0
                jc = active[2] ? (y == phi_hi[2] ? min(floor(Int, ry_rel), ny_dom - 1) : floor(Int, ry_rel)) : 0
                kc = active[3] ? (z == phi_hi[3] ? min(floor(Int, rz_rel), nz_dom - 1) : floor(Int, rz_rel)) : 0

                if (ic in rx) && (jc in ry) && (kc in rz)
                    fi = active[1] ? (rx_rel - 0.5) : 0.0
                    fj = active[2] ? (ry_rel - 0.5) : 0.0
                    fk = active[3] ? (rz_rel - 0.5) : 0.0
                    i0 = floor(Int, fi); j0 = floor(Int, fj); k0 = floor(Int, fk)
                    wx = fi - i0; wy = fj - j0; wz = fk - k0
                    i1 = active[1] ? (i0 + 1) : i0
                    j1 = active[2] ? (j0 + 1) : j0
                    k1 = active[3] ? (k0 + 1) : k0

                    bx1 = _pic_trilin(arr, i0, j0, k0, i1, j1, k1, wx, wy, wz, 1)
                    by1 = _pic_trilin(arr, i0, j0, k0, i1, j1, k1, wx, wy, wz, 2)
                    bz1 = _pic_trilin(arr, i0, j0, k0, i1, j1, k1, wx, wy, wz, 3)
                    b0_s = b0 !== nothing ? eval_b0(b0.field, x, y, z) : eval_B0(coupler.field_model, (x, y, z))
                    bx = bx1 + Float64(b0_s[1])
                    by = by1 + Float64(b0_s[2])
                    bz = bz1 + Float64(b0_s[3])
                    bmag2 = bx * bx + by * by + bz * bz
                    if bmag2 > 1.0e-30
                        bmag = sqrt(bmag2)
                        jx, jy, jz = _pic_trilin_curl(arr, i0, j0, k0, i1, j1, k1, wx, wy, wz, inv_dx, active)
                        jpar = (jx * bx + jy * by + jz * bz) / bmag
                        flat[idx] = coupler.fac_scale * jpar * (coupler.b_iono_mag[idx] / bmag) * coupler.br_over_b[idx]
                    else
                        flat[idx] = 0.0
                    end
                    flat[npts + idx] = 1.0
                end
            end
        end

        AMReX.parallel_reduce_sum_real_vec!(flat)

        all_done = true
        @inbounds for idx in 1:npts
            if !coupler.found_mask[idx]
                cnt = flat[npts + idx]
                if cnt > 0.0
                    i = mod1(idx, nt)
                    j = fld1(idx, nt)
                    coupler.jr_buf[i, j] = FT(flat[idx] / cnt)
                    coupler.found_mask[idx] = true
                elseif coupler.pt_valid[idx]
                    all_done = false
                end
            end
        end
        all_done && break
    end
    return coupler.jr_buf
end

"""
    update_ionosphere!(coupler::PICIonosphereCoupler, sim; force = false) -> Bool

Extract FACs when due and solve the ionospheric potential on `coupler.solver`.
"""
function update_ionosphere!(coupler::PICIonosphereCoupler, sim; force::Bool = false)::Bool
    coupler.active || return false
    due_step = coupler.last_solve_step < 0 || (sim.step - coupler.last_solve_step) >= coupler.cadence_steps
    due_dt = coupler.cadence_dt <= 0.0 || (sim.time - coupler.last_solve_time) >= coupler.cadence_dt - 1.0e-15
    (force || (due_step && due_dt)) || return false

    extract_fac!(coupler, sim)
    ok = solve_ionosphere!(coupler.solver, coupler.jr_buf)
    coupler.last_solve_step = sim.step
    coupler.last_solve_time = sim.time
    return ok
end

"""
    apply_ionosphere_E_bc!(node_E::AMReX.JlMultiFab, grid::PICGrid, lev::Int,
                           coupler::PICIonosphereCoupler; b0 = nothing)

Set electric field on nodal body points (`Bit.is_body`) to the mapped ionospheric
`E = -∇Φ + E_corot` from `coupler.solver` (with `E ⋅ B0 == 0`).
"""
function apply_ionosphere_E_bc!(
        node_E::AMReX.JlMultiFab,
        grid::PICGrid,
        lev::Int,
        coupler::PICIonosphereCoupler;
        b0::Union{Nothing, IntrinsicB0Fields} = nothing,
    )
    grid.config.use_body || return nothing
    _require_spherical_body(grid, "BODY_IONOSPHERE")
    ns_mf = grid.node_status[lev + 1]
    plo = prob_lo(grid, lev)
    dx = cell_size(grid, lev)
    iview = ionosphere_field_view(coupler.solver)
    fm = coupler.field_model
    e_scl = coupler.e_scale
    is_f2d = grid.is_fake_2d

    e_host = AMReX.is_host_accessible(node_E)
    ns_host = AMReX.is_host_accessible(ns_mf)
    work_E = e_host ? node_E : AMReX.pinned_multifab(node_E; nghost = 0)
    work_ns = ns_host ? ns_mf : AMReX.pinned_imultifab(ns_mf; nghost = 0)
    if !e_host
        AMReX.copy_mf_to_host!(work_E, node_E; nghost = 0, sync = true)
    end
    if !ns_host
        AMReX.copy_mf_to_host!(work_ns, ns_mf; nghost = 0, sync = true)
    end

    AMReX.each_fab(work_E) do mfi, vbx, arr
        ns_arr = AMReX.iarray4(work_ns, mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        @inbounds for k in rz, j in ry, i in rx
            if Bit.is_body(ns_arr[i, j, k, 1])
                xn = plo[1] + i * dx[1]
                yn = plo[2] + j * dx[2]
                zn = is_f2d ? 0.0 : (plo[3] + k * dx[3])
                pos = SVector{3, Float64}(xn, yn, zn)
                b_val = b0 !== nothing ? eval_b0(b0.field, xn, yn, zn) : eval_B0(fm, pos)
                e_val = eval_ionosphere_E(iview, pos; B0 = b_val, field_model = fm)
                arr[i, j, k, 1] = e_scl * Float64(e_val[1])
                arr[i, j, k, 2] = e_scl * Float64(e_val[2])
                arr[i, j, k, 3] = e_scl * Float64(e_val[3])
            end
        end
    end
    if !e_host
        AMReX.copy_mf_to_device!(node_E, work_E; nghost = 0, sync = true)
    end
    AMReX.fill_boundary!(node_E, geometry(grid, lev))
    return nothing
end

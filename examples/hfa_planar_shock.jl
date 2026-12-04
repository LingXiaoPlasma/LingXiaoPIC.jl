# # 2D Hot Flow Anomaly: Moving Thick TD + Planar Reflecting Shock
#
# This tutorial reproduces the **Option B** self-consistent 2D Hybrid-PIC Hot Flow Anomaly
# (HFA) experiment from Vu et al. (2022, *JGR Space Physics*, 127, e2021JA029973, Fig. 8):
# a downward-sweeping thick tangential discontinuity (TD, $V_n = +1.0\,v_A$) separating a
# quasi-parallel sector ($\theta_{Bn} = 5^\circ$ below the TD) and a quasi-perpendicular
# sector ($\theta_{Bn} = 95^\circ$ above the TD) interacts with a leftward-propagating
# planar bow shock formed by specular reflection (`PBC_REFLECT`) at a magnetized piston wall.
#
# Key capabilities demonstrated:
# - **Sweeping Thick TD ([`DiscontinuityBC`](@ref))**: `interior = true`, explicit `d_min`,
#   and `td_balance = :density` advect the discontinuity downward in $-y$ across open
#   inflow/outflow faces with planar $B_y \equiv 0$ ($\mathbf{B}\cdot\hat{\mathbf{n}} = 0$).
# - **Magnetized Reflecting Piston Wall**: Combines `PBC_REFLECT` particles and `BC_OUTFLOW`
#   fields at $x_{\mathrm{hi}}$ with pinned tangential $\mathbf{E}_\parallel = \mathbf{0}$ and
#   zeroed normal momentum $M_x = 0$ via `boundary_pin_cb` on [`step_hybrid!`](@ref).
# - **Pure Upwind Hall Hybrid Solver**: Uses 2nd-order MUSCL-Rusanov upwind
#   (`use_upwind = true`, `eta_resistivity = 0.0`, `eta_hyper = 0.0`, `smooth_E = false`).
#
# Right-handed coordinate mapping from Vu et al. $(X, Y, Z)_{\mathrm{Vu}}$ to LingXiaoPIC
# Fake-2D $(x, y, z)_{\mathrm{LXP}}$:
# ```math
# (x, y, z)_{\mathrm{LXP}} = (x, z, -y)_{\mathrm{Vu}}, \qquad
# (F_x, F_y, F_z)_{\mathrm{Vu}} = (F_x, -F_z, F_y)_{\mathrm{LXP}}.
# ```
#
# Run standalone via (fast `"demo"` scale runs in under 1 minute on 1 core):
# ```bash
# julia --project=docs examples/hfa_planar_shock.jl
# # Higher-resolution prototype scale across 8 MPI ranks:
# mpiexec -n 8 julia --project=docs examples/hfa_planar_shock.jl --scale prototype
# ```

using AMReX
using CairoMakie
using LingXiaoPIC
using Printf
using Random
using Unitful

!AMReX.amrex_initialized() && AMReX.amrex_init(false)

# ## 1. CLI Options & MPI Grid/Particle Helpers

function parse_cli_optb(args::Vector{String})
    scale = "demo"
    t_start_td = 0.0
    out_prefix = ""
    save_fig = ""
    max_grid_size = 0
    i = 1
    while i <= length(args)
        a = args[i]
        if a == "--scale" && i < length(args)
            scale = lowercase(args[i + 1])
            i += 2
        elseif a == "--t-start-td" && i < length(args)
            t_start_td = parse(Float64, args[i + 1])
            i += 2
        elseif a == "--out" && i < length(args)
            out_prefix = args[i + 1]
            i += 2
        elseif a == "--save-fig" && i < length(args)
            save_fig = args[i + 1]
            i += 2
        elseif a == "--max-grid-size" && i < length(args)
            max_grid_size = parse(Int, args[i + 1])
            i += 2
        else
            error("Unknown CLI argument: $a")
        end
    end
    return (; scale, t_start_td, out_prefix, save_fig, max_grid_size)
end

function gather_cell_2d(grid::PICGrid, mf::AMReX.JlMultiFab, comp::Int, nx::Int, ny::Int)
    dom = AMReX.domain(AMReX.geometry(grid, 0))
    rx_d, ry_d, rz_d = AMReX.bounds(dom)
    i0 = first(rx_d)
    j0 = first(ry_d)
    k0 = first(rz_d)
    buf = zeros(Float64, nx * ny)
    AMReX.each_fab(mf) do _, vbx, arr
        rx, ry, _ = AMReX.bounds(vbx)
        ir = max(first(rx), i0):min(last(rx), i0 + nx - 1)
        jr = max(first(ry), j0):min(last(ry), j0 + ny - 1)
        @inbounds for j in jr, i in ir
            buf[(i - i0) + (j - j0) * nx + 1] += arr[i, j, k0, comp]
        end
    end
    AMReX.parallel_nprocs() > 1 && AMReX.parallel_reduce_sum_real_vec!(buf)
    return reshape(buf, nx, ny)
end

function compute_node_ownership_counts(
        grid::PICGrid, ref_node_mf::AMReX.JlMultiFab, nx::Int, ny::Int,
    )
    dom = AMReX.domain(AMReX.geometry(grid, 0))
    rx_d, ry_d, _ = AMReX.bounds(dom)
    i0 = first(rx_d)
    j0 = first(ry_d)
    nxn = nx + 1
    nyn = ny + 1
    cnt = zeros(Float64, nxn * nyn)
    AMReX.each_fab(ref_node_mf) do _, vbx, _
        rx, ry, _ = AMReX.bounds(vbx)
        ir = max(first(rx), i0):min(last(rx), i0 + nx)
        jr = max(first(ry), j0):min(last(ry), j0 + ny)
        @inbounds for j in jr, i in ir
            cnt[(i - i0) + (j - j0) * nxn + 1] += 1.0
        end
    end
    AMReX.parallel_nprocs() > 1 && AMReX.parallel_reduce_sum_real_vec!(cnt)
    return 1.0 ./ max.(cnt, 1.0)
end

function gather_node_2d(
        grid::PICGrid, mf::AMReX.JlMultiFab, comp::Int, nx::Int, ny::Int,
        inv_cnt::Vector{Float64},
    )
    dom = AMReX.domain(AMReX.geometry(grid, 0))
    rx_d, ry_d, rz_d = AMReX.bounds(dom)
    i0 = first(rx_d)
    j0 = first(ry_d)
    k0 = first(rz_d)
    nxn = nx + 1
    nyn = ny + 1
    buf = zeros(Float64, nxn * nyn)
    AMReX.each_fab(mf) do _, vbx, arr
        rx, ry, _ = AMReX.bounds(vbx)
        ir = max(first(rx), i0):min(last(rx), i0 + nx)
        jr = max(first(ry), j0):min(last(ry), j0 + ny)
        @inbounds for j in jr, i in ir
            buf[(i - i0) + (j - j0) * nxn + 1] += arr[i, j, k0, comp]
        end
    end
    AMReX.parallel_nprocs() > 1 && AMReX.parallel_reduce_sum_real_vec!(buf)
    @inbounds for idx in eachindex(buf)
        buf[idx] *= inv_cnt[idx]
    end
    return reshape(buf, nxn, nyn)
end

function node_to_cell(arr::Matrix{Float64})
    nx = size(arr, 1) - 1
    ny = size(arr, 2) - 1
    out = Matrix{Float64}(undef, nx, ny)
    @inbounds for j in 1:ny, i in 1:nx
        out[i, j] = 0.25 * (arr[i, j] + arr[i + 1, j] + arr[i, j + 1] + arr[i + 1, j + 1])
    end
    return out
end

# Classify reflected / foreshock ions (`vx < 0` or `|v - u_sw| > 4 v_A`) onto cell centers via CIC:
function gather_foreshock_density_2d(
        sp::PicParticles, grid::PICGrid, nx::Int, ny::Int,
        u_sw_x::Float64, u_sw_y::Float64, vA_c::Float64,
    )
    plo = prob_lo(grid, 0)
    dx = cell_size(grid, 0)
    inv_dx = 1.0 / dx[1]
    inv_dy = 1.0 / dx[2]
    inv_vol = 1.0 / cell_volume(grid, 0)
    dv2_thresh = (4.0 * vA_c)^2
    buf = zeros(Float64, nx * ny)

    AMReX.each_particle_tile(sp.pc, 0) do pti
        np = Int(AMReX.num_particles(pti))
        idv = AMReX.idcpu_vec(pti)
        pxv, pyv, _ = AMReX.pos_vecs(pti)
        qpv = AMReX.real_vec(pti, LingXiaoPIC.iqp_)
        upv = AMReX.real_vec(pti, LingXiaoPIC.iup_)
        vpv = AMReX.real_vec(pti, LingXiaoPIC.ivp_)
        wpv = AMReX.real_vec(pti, LingXiaoPIC.iwp_)
        @inbounds for p in 1:np
            AMReX.is_valid_idcpu(idv[p]) || continue
            vx = upv[p]; vy = vpv[p]; vz = wpv[p]
            dv2 = (vx - u_sw_x)^2 + (vy - u_sw_y)^2 + vz^2
            (vx < 0.0 || dv2 > dv2_thresh) || continue

            fx = (pxv[p] - plo[1]) * inv_dx - 0.5
            fy = (pyv[p] - plo[2]) * inv_dy - 0.5
            i0 = clamp(floor(Int, fx), 0, nx - 2)
            j0 = clamp(floor(Int, fy), 0, ny - 2)
            wx = clamp(fx - i0, 0.0, 1.0)
            wy = clamp(fy - j0, 0.0, 1.0)
            dens = abs(qpv[p]) * inv_vol
            buf[i0 + j0 * nx + 1] += dens * (1.0 - wx) * (1.0 - wy)
            buf[(i0 + 1) + j0 * nx + 1] += dens * wx * (1.0 - wy)
            buf[i0 + (j0 + 1) * nx + 1] += dens * (1.0 - wx) * wy
            buf[(i0 + 1) + (j0 + 1) * nx + 1] += dens * wx * wy
        end
    end
    AMReX.parallel_nprocs() > 1 && AMReX.parallel_reduce_sum_real_vec!(buf)
    return reshape(buf, nx, ny)
end

function capture_snapshot_optb(
        sim::HybridSimulation, nx::Int, ny::Int, inv_cnt::Vector{Float64},
        dx_di::Float64, dy_di::Float64, y_TD_inst_di::Float64, t_wci::Float64,
        B0_c::Float64, n0_c::Float64, vA_c::Float64, T0_c::Float64, E0_c::Float64,
        u_sw_x::Float64, u_sw_y::Float64;
        bin_path::String = "", Lx_di::Float64 = 0.0, Ly_di::Float64 = 0.0,
        w_td_di::Float64 = 0.0, t_start_td::Float64 = 0.0,
        di_c::Float64 = 1.0, wci_c::Float64 = 1.0, J0_c::Float64 = 1.0,
    )
    grid = sim.grid
    rank = Int(AMReX.parallel_myproc())
    bx_raw = gather_cell_2d(grid, sim.center_B[1], 1, nx, ny)
    by_raw = gather_cell_2d(grid, sim.center_B[1], 2, nx, ny)
    bz_raw = gather_cell_2d(grid, sim.center_B[1], 3, nx, ny)
    nfs_raw = gather_foreshock_density_2d(sim.species[1], grid, nx, ny, u_sw_x, u_sw_y, vA_c)

    ex_n = gather_node_2d(grid, sim.node_E[1], 1, nx, ny, inv_cnt)
    ey_n = gather_node_2d(grid, sim.node_E[1], 2, nx, ny, inv_cnt)
    ez_n = gather_node_2d(grid, sim.node_E[1], 3, nx, ny, inv_cnt)

    itot = length(sim.species) + 1
    moms = Matrix{Float64}[]
    for comp in (
            LingXiaoPIC.iRho_, LingXiaoPIC.iMx_, LingXiaoPIC.iMy_, LingXiaoPIC.iMz_,
            LingXiaoPIC.iPxx_, LingXiaoPIC.iPyy_, LingXiaoPIC.iPzz_,
        )
        push!(moms, gather_node_2d(grid, sim.node_plasma[itot][1], comp, nx, ny, inv_cnt))
    end

    if rank == 0 && !isempty(bin_path)
        mkpath(dirname(bin_path))
        open(bin_path, "w") do io
            write(io, Int64(nx), Int64(ny))
            write(
                io,
                Float64(Lx_di), Float64(Ly_di), Float64(dx_di), Float64(dy_di),
                Float64(y_TD_inst_di), Float64(w_td_di), Float64(t_wci), Float64(t_start_td),
                B0_c, n0_c, vA_c, di_c, wci_c, T0_c, E0_c, J0_c,
            )
            for mat in (bx_raw, by_raw, bz_raw, nfs_raw, ex_n, ey_n, ez_n)
                write(io, mat)
            end
            for mat in moms
                write(io, mat)
            end
        end
    end
    AMReX.parallel_barrier()

    rank == 0 || return nothing

    bx = bx_raw ./ B0_c
    by = by_raw ./ B0_c
    bz = bz_raw ./ B0_c
    bmag = sqrt.(bx .^ 2 .+ by .^ 2 .+ bz .^ 2)
    n_fs = nfs_raw ./ n0_c

    rho = node_to_cell(moms[1]) ./ n0_c
    mx = node_to_cell(moms[2])
    my = node_to_cell(moms[3])
    mz = node_to_cell(moms[4])
    pxx = node_to_cell(moms[5])
    pyy = node_to_cell(moms[6])
    pzz = node_to_cell(moms[7])
    rho_code = max.(rho .* n0_c, 1.0e-12 * n0_c)
    vx = (mx ./ rho_code) ./ vA_c
    vy = (my ./ rho_code) ./ vA_c
    vz = (mz ./ rho_code) ./ vA_c
    T = max.((pxx .+ pyy .+ pzz) ./ (3.0 .* rho_code), 0.0) ./ T0_c

    return (; t_wci, y_TD = y_TD_inst_di, bx, by, bz, bmag, n_fs, n = rho, vx, vy, vz, T)
end

# Magnetized quasi-parallel / quasi-perpendicular piston wall at `x_hi`:
# - Particles reflect specularly (`PBC_REFLECT`) while `B` uses `BC_OUTFLOW` (zero-gradient).
# - Tangential `E_y = E_z = 0` is pinned on `i >= dhi_x` so normal `B_x` stays preserved.
# - Wall moments extrapolate `rho/P/My/Mz` and set normal `M_x = 0`; open/inflow faces copy interior nodes.
function pin_piston_moments_and_E!(
        sim::HybridSimulation, mf::AMReX.JlMultiFab, lev::Int, _t::Float64, kind::Symbol,
    )
    grid = sim.grid
    rx_d, ry_d, _ = grid.domain_bounds[lev + 1]
    dlo_x, dhi_x = first(rx_d), last(rx_d) + 1
    dlo_y, dhi_y = first(ry_d), last(ry_d) + 1
    nc = Int(AMReX.n_comp(mf))

    if kind == :moments
        AMReX.each_fab(mf) do _, vbx, arr
            rx, ry, _ = AMReX.bounds(vbx)
            frx, fry, frz = axes(arr)[1:3]
            if first(rx) == dlo_x
                i_in = dlo_x + 1
                for c in 1:nc, k in frz, j in fry, i in first(frx):dlo_x
                    @inbounds arr[i, j, k, c] = arr[i_in, j, k, c]
                end
            end
            if last(rx) == dhi_x
                i_in = dhi_x - 1
                for c in 1:nc, k in frz, j in fry, i in dhi_x:last(frx)
                    @inbounds arr[i, j, k, c] = (c == LingXiaoPIC.iMx_) ? 0.0 : arr[i_in, j, k, c]
                end
            end
            if first(ry) == dlo_y
                j_in = dlo_y + 1
                for c in 1:nc, k in frz, j in first(fry):dlo_y, i in frx
                    @inbounds arr[i, j, k, c] = arr[i, j_in, k, c]
                end
            end
            if last(ry) == dhi_y
                j_in = dhi_y - 1
                for c in 1:nc, k in frz, j in dhi_y:last(fry), i in frx
                    @inbounds arr[i, j, k, c] = arr[i, j_in, k, c]
                end
            end
        end
        AMReX.fill_boundary!(mf, AMReX.geometry(grid, lev))
    elseif kind == :E
        AMReX.each_fab(mf) do _, vbx, arr
            rx, _, _ = AMReX.bounds(vbx)
            frx, fry, frz = axes(arr)[1:3]
            if last(rx) == dhi_x
                i_in = dhi_x - 1
                for k in frz, j in fry, i in dhi_x:last(frx)
                    @inbounds begin
                        arr[i, j, k, 1] = arr[i_in, j, k, 1]
                        arr[i, j, k, 2] = 0.0
                        arr[i, j, k, 3] = 0.0
                    end
                end
            end
        end
        AMReX.fill_boundary!(mf, AMReX.geometry(grid, lev))
    end
    return nothing
end

function diag_option_b(
        grid::PICGrid, mf_B::AMReX.JlMultiFab, mf_mom::AMReX.JlMultiFab,
        dx_c::Float64, B0_c::Float64, rho0_c::Float64,
    )
    rx_d, ry_d, rz_d = grid.domain_bounds[1]
    dhi_x_c = last(rx_d)
    k0 = first(rz_d)
    inv_2dx = 0.5 / dx_c
    max_div = 0.0
    max_rho = 0.0
    min_bx_wall = Inf
    max_bx_wall = -Inf
    AMReX.each_fab(mf_B) do _, vbx, arr
        rx, ry, _ = AMReX.bounds(vbx)
        ir = (first(rx) + 1):(last(rx) - 1)
        jr = (first(ry) + 1):(last(ry) - 1)
        @inbounds for j in jr, i in ir
            divb = (arr[i + 1, j, k0, 1] - arr[i - 1, j, k0, 1]) * inv_2dx +
                (arr[i, j + 1, k0, 2] - arr[i, j - 1, k0, 2]) * inv_2dx
            v = abs(divb) * dx_c / B0_c
            v > max_div && (max_div = v)
        end
        if dhi_x_c in rx
            @inbounds for j in ry
                bxw = arr[dhi_x_c, j, k0, 1] / B0_c
                bxw < min_bx_wall && (min_bx_wall = bxw)
                bxw > max_bx_wall && (max_bx_wall = bxw)
            end
        end
    end
    AMReX.each_fab(mf_mom) do _, vbx, arr
        rx, ry, _ = AMReX.bounds(vbx)
        @inbounds for j in ry, i in rx
            r = arr[i, j, k0, LingXiaoPIC.iRho_] / rho0_c
            r > max_rho && (max_rho = r)
        end
    end
    if AMReX.parallel_nprocs() > 1
        max_div = Float64(AMReX.parallel_reduce_max_real(max_div))
        max_rho = Float64(AMReX.parallel_reduce_max_real(max_rho))
        min_bx_wall = Float64(AMReX.parallel_reduce_min_real(min_bx_wall))
        max_bx_wall = Float64(AMReX.parallel_reduce_max_real(max_bx_wall))
    end
    return (; max_div, max_rho, min_bx_wall, max_bx_wall)
end

# ## 2. Moving Thick TD & Planar Piston Shock Setup

cli = if abspath(PROGRAM_FILE) == @__FILE__
    parse_cli_optb(ARGS)
else
    (; scale = "demo", t_start_td = 0.0, out_prefix = "", save_fig = "", max_grid_size = 0)
end

rank = Int(AMReX.parallel_myproc())
nprocs = Int(AMReX.parallel_nprocs())

us = PhysicalUnits(; L = 100.0u"km")
B0_c = to_code(us, :magnetic_field, 5.0u"nT")
n0_c = to_code(us, :number_density, 5.0u"cm^-3")
m_p = 1.0
q_p = 1.0
rho0_c = n0_c * m_p
vA_c = B0_c / sqrt(4.0 * π * rho0_c)
wci_c = (q_p / m_p) * B0_c
di_c = vA_c / wci_c
E0_c = vA_c * B0_c
J0_c = B0_c / (4.0 * π * di_c)
u_th_sw_c = vA_c / sqrt(2.0)
T0_c = m_p * u_th_sw_c^2

if cli.scale == "demo"
    Lx_di, Ly_di, y_TD0_di, w_td_di = 120.0, 200.0, 120.0, 24.0
    nx, ny = 60, 100
    ppc_sw = (3, 3, 1)
    dt_wci, n_sub, t_end_wci, t_mid_wci = 0.05, 4, 16.0, 10.0
elseif cli.scale == "prototype"
    Lx_di, Ly_di, y_TD0_di, w_td_di = 180.0, 360.0, 210.0, 50.0
    nx, ny = 180, 360
    ppc_sw = (5, 5, 1)
    dt_wci, n_sub, t_end_wci, t_mid_wci = 0.025, 6, 23.0, 16.0
elseif cli.scale == "medium"
    Lx_di, Ly_di, y_TD0_di, w_td_di = 240.0, 400.0, 240.0, 50.0
    nx, ny = 480, 800
    ppc_sw = (8, 8, 1)
    dt_wci, n_sub, t_end_wci, t_mid_wci = 0.0125, 8, 23.0, 16.0
elseif cli.scale == "full"
    Lx_di, Ly_di, y_TD0_di, w_td_di = 480.0, 450.0, 300.0, 50.0
    nx, ny = 960, 900
    ppc_sw = (10, 10, 1)
    dt_wci, n_sub, t_end_wci, t_mid_wci = 0.0125, 10, 23.0, 16.0
else
    error("Unsupported --scale $(cli.scale)")
end

dx_di = Lx_di / nx
dy_di = Ly_di / ny
Lx_c = Lx_di * di_c
Ly_c = Ly_di * di_c
y_TD0_c = y_TD0_di * di_c
w_td_c = w_td_di * di_c
dx_c = Lx_c / nx
t_start_c = cli.t_start_td / wci_c
mgs = cli.max_grid_size > 0 ? cli.max_grid_size : (nprocs == 1 ? max(nx, ny) : 60)

if rank == 0
    @printf(
        "=== HFA Moving TD + Reflecting Planar Shock (%s, MPI ranks = %d) ===\n",
        cli.scale, nprocs,
    )
    @printf(
        "Grid: %d x %d (dx = %.2f d_i), Lx=%.0f, Ly=%.0f, y_TD0=%.0f d_i, w_TD=%.0f d_i, ppc=%d\n",
        nx, ny, dx_di, Lx_di, Ly_di, y_TD0_di, w_td_di, prod(ppc_sw),
    )
end

grid = PICGrid(
    GridConfig(
        n_cells = (nx, ny, 1),
        prob_lo = (0.0, 0.0, 0.0),
        prob_hi = (Lx_c, Ly_c, dx_c),
        is_periodic = (false, false, true),
        max_grid_size = mgs,
        n_ghost = 2,
    ),
)

u_sw = (10.0 * vA_c, -1.0 * vA_c, 0.0)
b1 = (B0_c * cosd(5.0), 0.0, -B0_c * sind(5.0))
b2 = (B0_c * cosd(95.0), 0.0, -B0_c * sind(95.0))

sp_sw = SpeciesConfig(
    name = "sw_p", charge = q_p, mass = m_p, ppc = ppc_sw,
    density = rho0_c, u_bulk = u_sw, u_th = (u_th_sw_c, u_th_sw_c, u_th_sw_c),
)
st1 = [DiscontinuitySpeciesState(n0_c, u_sw, u_th_sw_c, m_p, q_p)]
st2 = [DiscontinuitySpeciesState(n0_c, u_sw, u_th_sw_c, m_p, q_p)]

disc_bc = DiscontinuityBC(
    type = DISC_TD,
    normal = (0.0, -1.0, 0.0),
    width = w_td_c,
    t_start = t_start_c,
    d_min = -y_TD0_c,
    grid = grid,
    b1 = b1,
    b2 = b2,
    state1 = st1,
    state2 = st2,
    is_hybrid_pic = true,
    interior = true,
    td_balance = :density,
)

fbc = FieldBCConfig(
    lo = (BC_INFLOW, BC_OUTFLOW, BC_PERIODIC),
    hi = (BC_OUTFLOW, BC_INFLOW, BC_PERIODIC),
)
pbc = ParticleBCConfig(
    lo = (PBC_INFLOW, PBC_OUTFLOW, PBC_PERIODIC),
    hi = (PBC_REFLECT, PBC_INFLOW, PBC_PERIODIC),
)

hcfg = HybridSolverConfig(
    use_rk4 = true,
    n_subcycle = n_sub,
    use_predictor_corrector = true,
    use_hall = true,
    eta_resistivity = 0.0,
    eta_hyper = 0.0,
    rho_min_ohm = 0.05 * rho0_c,
    use_upwind = true,
    upwind_limiter_theta = 1.5,
    smooth_moments = true,
    n_smooth_moments = 1,
    coef_smooth_moments = 0.3,
    smooth_E = false,
)

sim = HybridSimulation(
    grid, [sp_sw];
    solver_cfg = hcfg, field_bc = fbc, part_bc = pbc,
    disc_bc = disc_bc, bc_rng = MersenneTwister(3026 + rank),
)

init_particles_maxwellian!(
    sim.species[1], grid;
    density_fn = (x, y, z) -> begin
        n_loc, _, _ = LingXiaoPIC.eval_disc_species(disc_bc, 1, (x, y, z), 0.0)
        n_loc * m_p
    end,
    u_bulk_fn = (x, y, z) -> begin
        _, u_loc, _ = LingXiaoPIC.eval_disc_species(disc_bc, 1, (x, y, z), 0.0)
        u_loc
    end,
    u_th_fn = (x, y, z) -> begin
        _, _, vt_loc = LingXiaoPIC.eval_disc_species(disc_bc, 1, (x, y, z), 0.0)
        (vt_loc, vt_loc, vt_loc)
    end,
    rng = MersenneTwister(2001 + rank),
    random_pos = true,
)

init_hybrid_fields!(sim; B_fn = (x, y, z) -> LingXiaoPIC.eval_disc_B(disc_bc, (x, y, z), 0.0))
pin_piston_moments_and_E!(sim, sim.node_plasma[end][1], 0, 0.0, :moments)
save_current_moments_to_prev!(sim)
LingXiaoPIC.assemble_ohm_E!(sim, sim.center_B[1], sim.node_E[1], 0, 0.0, true; time = 0.0)
pin_piston_moments_and_E!(sim, sim.node_E[1], 0, 0.0, :E)

# ## 3. Time Integration & Snapshot Diagnostics

inv_cnt = compute_node_ownership_counts(grid, sim.node_E[1], nx, ny)
dt_c = dt_wci / wci_c
n_steps = round(Int, t_end_wci / dt_wci)
step_mid = round(Int, t_mid_wci / dt_wci)
diag_every = max(1, round(Int, 4.0 / dt_wci))
y_td_at(tw::Float64) = y_TD0_di - max(0.0, tw - cli.t_start_td)
bin_path(tag::String) = isempty(cli.out_prefix) ? "" : "$(cli.out_prefix)_$(tag).bin"

snap0 = capture_snapshot_optb(
    sim, nx, ny, inv_cnt, dx_di, dy_di, y_td_at(0.0), 0.0,
    B0_c, n0_c, vA_c, T0_c, E0_c, u_sw[1], u_sw[2];
    bin_path = bin_path("t000"), Lx_di, Ly_di, w_td_di, t_start_td = cli.t_start_td,
    di_c, wci_c, J0_c,
)

t_wall0 = time()
for step in 1:n_steps
    step_hybrid!(sim, dt_c; boundary_pin_cb = pin_piston_moments_and_E!)
    tw = step * dt_wci

    if !isempty(cli.out_prefix) && step == step_mid
        capture_snapshot_optb(
            sim, nx, ny, inv_cnt, dx_di, dy_di, y_td_at(tw), tw,
            B0_c, n0_c, vA_c, T0_c, E0_c, u_sw[1], u_sw[2];
            bin_path = bin_path(@sprintf("t%03d", round(Int, 10 * t_mid_wci))),
            Lx_di, Ly_di, w_td_di, t_start_td = cli.t_start_td, di_c, wci_c, J0_c,
        )
    end
    if step % diag_every == 0 || step == n_steps
        np_tot = Int(AMReX.total_number_of_particles(sim.species[1].pc))
        st = diag_option_b(grid, sim.center_B[1], sim.node_plasma[end][1], dx_c, B0_c, rho0_c)
        b_energy = calc_B_energy(grid, sim.center_B)
        e_energy = calc_E_energy(grid, sim.node_E)
        (!isfinite(b_energy) || !isfinite(e_energy)) && error("Non-finite energy at step $step!")
        if rank == 0
            @printf(
                "[t = %5.2f wci^-1, step %4d/%4d, %.1fs] Np=%d, y_TD=%.1f, max_n=%.2f, max|divB|dx/B0=%.3e\n",
                tw, step, n_steps, time() - t_wall0, np_tot, y_td_at(tw), st.max_rho, st.max_div,
            )
            flush(stdout)
        end
    end
end
wall_compute = time() - t_wall0

t_final_wci = n_steps * dt_wci
snap_end = capture_snapshot_optb(
    sim, nx, ny, inv_cnt, dx_di, dy_di, y_td_at(t_final_wci), t_final_wci,
    B0_c, n0_c, vA_c, T0_c, E0_c, u_sw[1], u_sw[2];
    bin_path = isempty(cli.out_prefix) ? "" : bin_path(@sprintf("t%03d", round(Int, 10 * t_end_wci))),
    Lx_di, Ly_di, w_td_di, t_start_td = cli.t_start_td, di_c, wci_c, J0_c,
)

# ## 4. Physical Diagnostics & Visualization

x_window_mean(mat::Matrix{Float64}, xmask::BitVector) =
    vec(sum(@view(mat[xmask, :]); dims = 1)) ./ count(xmask)

fig = nothing
if rank == 0 && snap0 !== nothing && snap_end !== nothing
    xv = collect((0.5:1.0:(nx - 0.5)) .* dx_di)
    yv = collect((0.5:1.0:(ny - 0.5)) .* dy_di)

    y_qperp = min(Ly_di - 15.0, y_TD0_di + 2.5 * w_td_di)
    y_qpara = max(15.0, 0.25 * y_TD0_di)
    qp_band = abs.(yv .- y_qperp) .<= 6.0
    n_qp_x = vec(sum(@view(snap_end.n[:, qp_band]); dims = 2)) ./ count(qp_band)
    idx_sh = findfirst(>(2.0), n_qp_x)
    shock_x = idx_sh === nothing ? 0.65 * Lx_di : xv[idx_sh]
    v_sh = (Lx_di - shock_x) / snap_end.t_wci

    down_xmask = (xv .>= shock_x + 5.0) .& (xv .<= Lx_di - 6.0)
    mean_down_qp = any(down_xmask) ?
        sum(n_qp_x[down_xmask]) / count(down_xmask) : maximum(n_qp_x)
    overshoot_qp = maximum(n_qp_x)

    j_qperp = argmin(abs.(yv .- y_qperp))
    j_qpara = argmin(abs.(yv .- y_qpara))
    j_band_qpara = (yv .>= 0.1 * Ly_di) .& (yv .<= max(0.3 * Ly_di, y_TD0_di - 2.0 * w_td_di))
    bx_wall_band = snap_end.bx[end, j_band_qpara]
    bx_wall_mean = sum(bx_wall_band) / length(bx_wall_band)
    bx_wall_std = sqrt(sum((bx_wall_band .- bx_wall_mean) .^ 2) / length(bx_wall_band))

    x_cut = max(0.15 * Lx_di, shock_x - 20.0)
    half_win = max(3.0, 2.0 * dx_di)
    xmask = (xv .>= x_cut - half_win) .& (xv .<= x_cut + half_win)

    @printf("Summary (t = %.1f wci^-1, wall = %.1f s):\n", snap_end.t_wci, wall_compute)
    @printf("  shock_x = %.1f d_i, estimated v_sh = %.2f v_A\n", shock_x, v_sh)
    @printf("  q-perp downstream mean n/n0 = %.2f, overshoot peak = %.2f\n", mean_down_qp, overshoot_qp)
    @printf(
        "  q-para wall Bx/B0 mean +/- std = %.3f +/- %.3f (target cos5 = %.3f)\n",
        bx_wall_mean, bx_wall_std, cosd(5.0),
    )

    t_str = @sprintf("%.1f", snap_end.t_wci)
    xcut_str = @sprintf("%.1f", x_cut)
    ytd_str = @sprintf("%.1f", snap_end.y_TD)
    dBx_2d = snap_end.bx .- snap0.bx
    y_win_lo = max(0.0, snap_end.y_TD - 2.6 * w_td_di)
    y_win_hi = min(Ly_di, y_TD0_di + 2.2 * w_td_di)
    td_lines = (snap_end.y_TD - 1.1 * w_td_di, snap_end.y_TD + 1.1 * w_td_di)

    fig = Figure(size = (1180, 1180), fontsize = 15, figure_padding = 18)
    Label(
        fig[0, 1:4],
        L"\mathrm{2D\ Hot\ Flow\ Anomaly:\ Moving\ TD\ +\ Planar\ Shock}\ (t = %$(t_str)\,\omega_{ci}^{-1},\ y_{\mathrm{TD}} = %$(ytd_str)\,d_i)";
        fontsize = 18, font = :bold, padding = (0, 0, 6, 4), tellwidth = false,
    )

    hm_specs = (
        (1, 1, L"\mathrm{(a)}\ n/n_0", snap_end.n, :viridis, (0.5, 4.0), L"n/n_0"),
        (1, 3, L"\mathrm{(b)}\ T/T_0", snap_end.T, :coolwarm, (0.0, 60.0), L"T/T_0"),
        (2, 1, L"\mathrm{(c)}\ n_{\mathrm{fs}}/n_0", snap_end.n_fs, :inferno, (0.0, 0.18), L"n_{\mathrm{fs}}/n_0"),
        (2, 3, L"\mathrm{(d)}\ \Delta B_x/B_0", dBx_2d, :balance, (-0.5, 0.5), L"\Delta B_x/B_0"),
    )
    for (r, c, ttl, field, cmap, crng, clbl) in hm_specs
        ax = Axis(
            fig[r, c];
            title = ttl,
            titlesize = 16,
            xlabel = r == 2 ? L"x\ [d_i]" : "",
            ylabel = c == 1 ? L"z_{\mathrm{Vu}}\ (y)\ [d_i]" : "",
        )
        hm = heatmap!(ax, xv, yv, field; colormap = cmap, colorrange = crng)
        for yline in td_lines
            hlines!(ax, [yline]; color = (:black, 0.8), linestyle = :dot, linewidth = 1.4)
        end
        hlines!(ax, [snap_end.y_TD]; color = (:black, 0.65), linestyle = :dash, linewidth = 1.1)
        vlines!(ax, [x_cut]; color = (:cyan, 0.85), linestyle = :dash, linewidth = 1.3)
        Colorbar(fig[r, c + 1], hm; label = clbl)
        r == 1 && hidexdecorations!(ax; ticks = false, minorticks = false, grid = false)
        c == 3 && hideydecorations!(ax; ticks = false, minorticks = false, grid = false)
    end

    axe = Axis(
        fig[3, 1:2];
        title = L"\mathrm{(e)}\ \mathrm{Upstream\ }\mathbf{B}/B_0\ (x \approx %$(xcut_str)\,d_i)",
        titlesize = 16,
        ylabel = L"\mathbf{B}/B_0",
    )
    lines!(axe, yv, x_window_mean(snap0.bmag, xmask); color = :gray45, linestyle = :dot, linewidth = 1.8, label = L"|\mathbf{B}|_0\ (t=0)")
    lines!(axe, yv, x_window_mean(snap_end.bmag, xmask); color = :black, linewidth = 2.2, label = L"|\mathbf{B}|")
    lines!(axe, yv, x_window_mean(snap_end.bx, xmask); color = :royalblue, linewidth = 2.0, label = L"B_x")
    lines!(axe, yv, .-x_window_mean(snap_end.bz, xmask); color = :forestgreen, linewidth = 2.0, label = L"B_{y,\mathrm{Vu}}")
    ylims!(axe, -0.3, 1.45)
    axislegend(axe; position = :lb, nbanks = 2, labelsize = 13)

    axf = Axis(
        fig[3, 3:4];
        title = L"\mathrm{(f)}\ \mathrm{Upstream\ Density\ \&\ Reflected\ Ions}",
        titlesize = 16,
        ylabel = L"n/n_0",
    )
    axf_r = Axis(
        fig[3, 3:4];
        yaxisposition = :right, ylabel = L"n_{\mathrm{fs}}/n_0",
        ylabelcolor = :crimson, yticklabelcolor = :crimson,
    )
    hidespines!(axf_r); hidexdecorations!(axf_r)
    lf1 = lines!(axf, yv, x_window_mean(snap_end.n, xmask); color = :royalblue, linewidth = 2.2)
    lf2 = lines!(axf, yv, x_window_mean(snap0.n, xmask); color = :black, linestyle = :dot, linewidth = 1.8)
    lf3 = lines!(axf_r, yv, x_window_mean(snap_end.n_fs, xmask); color = :crimson, linewidth = 2.0)
    ylims!(axf, 0.85, 3.0)
    ylims!(axf_r, -0.01, 0.34)
    linkxaxes!(axf, axf_r)
    xlims!(axf_r, y_win_lo, y_win_hi)
    axislegend(
        axf, [lf1, lf2, lf3],
        [L"n/n_0\ \mathrm{(left)}", L"n_0/n_0\ (t=0)", L"n_{\mathrm{fs}}/n_0\ \mathrm{(right)}"];
        position = :rt, labelsize = 13,
    )

    axg = Axis(
        fig[4, 1:2];
        title = L"\mathrm{(g)}\ \mathrm{HFA\ Core\ Heating\ \&\ Flow\ Deflection}",
        titlesize = 16,
        xlabel = L"z_{\mathrm{Vu}}\ (y)\ [d_i]",
        ylabel = L"T/T_0", ylabelcolor = :crimson, yticklabelcolor = :crimson,
    )
    axg_r = Axis(
        fig[4, 1:2];
        yaxisposition = :right, ylabel = L"v_x/v_A",
        ylabelcolor = :royalblue, yticklabelcolor = :royalblue,
    )
    hidespines!(axg_r); hidexdecorations!(axg_r)
    lg1 = lines!(axg, yv, x_window_mean(snap_end.T, xmask); color = :crimson, linewidth = 2.3)
    lg2 = lines!(axg_r, yv, x_window_mean(snap_end.vx, xmask); color = :royalblue, linestyle = :dash, linewidth = 2.1)
    ylims!(axg, -2.0, 90.0)
    ylims!(axg_r, 5.0, 10.6)
    linkxaxes!(axg, axg_r)
    xlims!(axg_r, y_win_lo, y_win_hi)
    axislegend(
        axg, [lg1, lg2], [L"T/T_0\ \mathrm{(left)}", L"v_x/v_A\ \mathrm{(right)}"];
        position = :rt, labelsize = 13,
    )

    qp_str = @sprintf("%.0f", y_qperp)
    qa_str = @sprintf("%.0f", y_qpara)
    axh = Axis(
        fig[4, 3:4];
        title = L"\mathrm{(h)}\ \mathrm{Shock\ Profiles}\ (q-\perp\ y \approx %$(qp_str),\ q-\parallel\ y \approx %$(qa_str)\,d_i)",
        titlesize = 15,
        xlabel = L"x\ [d_i]",
        ylabel = L"n/n_0,\ |\mathbf{B}|/B_0",
    )
    lines!(axh, xv, snap_end.n[:, j_qperp]; color = :royalblue, linewidth = 2.2, label = L"n/n_0\ (q-\perp)")
    lines!(axh, xv, snap_end.n[:, j_qpara]; color = :crimson, linewidth = 1.9, label = L"n/n_0\ (q-\parallel)")
    lines!(axh, xv, snap_end.bmag[:, j_qperp]; color = :royalblue, linestyle = :dash, linewidth = 1.7, label = L"|\mathbf{B}|/B_0\ (q-\perp)")
    lines!(axh, xv, snap_end.bmag[:, j_qpara]; color = :crimson, linestyle = :dash, linewidth = 1.7, label = L"|\mathbf{B}|/B_0\ (q-\parallel)")
    xlims!(axh, 0.0, Lx_di)
    ylims!(axh, 0.0, 10.5)
    axislegend(axh; position = :lt, nbanks = 2, labelsize = 12.5)

    for (ax_idx, ax) in enumerate((axe, axf, axg))
        for yline in td_lines
            vlines!(ax, [yline]; color = (:black, 0.8), linestyle = :dot, linewidth = 1.3)
        end
        vlines!(ax, [snap_end.y_TD]; color = (:black, 0.75), linestyle = :dash, linewidth = 1.1)
        xlims!(ax, y_win_lo, y_win_hi)
        ax_idx <= 2 && hidexdecorations!(ax; ticks = false, minorticks = false, grid = false)
    end

    rowgap!(fig.layout, 14)
    colgap!(fig.layout, 12)
    colgap!(fig.layout, 2, 26)
    if !isempty(cli.save_fig)
        mkpath(dirname(abspath(cli.save_fig)))
        save(cli.save_fig, fig; px_per_unit = 2)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    AMReX.parallel_barrier()
    GC.gc()
    AMReX.amrex_finalize()
end

fig

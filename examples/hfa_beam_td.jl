# # 2D Hot Flow Anomaly: Foreshock Proton Beam + Stationary Thick TD
#
# This tutorial reproduces the **Option A** 2D Hybrid-PIC Hot Flow Anomaly (HFA)
# experiment from Vu et al. (2022, *JGR Space Physics*, 127, e2021JA029973, Figs. 9–13):
# a warm foreshock proton beam is injected against a stationary thick tangential
# discontinuity (TD) under a converging motional electric field
# ($\mathbf{E}_2 \cdot \hat{\mathbf{n}} > 0$), driving magnetic core depletion,
# strong plasma heating, and two bounding compressional fronts.
#
# Key capabilities demonstrated:
# - **Interior Density-Balanced TD ([`DiscontinuityBC`](@ref))**: `interior = true` with
#   explicit `d_min` and `td_balance = :density` maintains $t = 0$ total pressure balance
#   across the finite-width current sheet while keeping the beam species at zero initial density.
# - **Predictor–Corrector Injection Callback**: `inflow_inject_cb` on [`step_hybrid!`](@ref)
#   injects drifting-Maxwellian foreshock protons selectively on the quasi-parallel side
#   ($y \le y_{\mathrm{TD}}$) at the $x_{\mathrm{hi}}$ boundary with `bc_rng` rollback safety.
# - **Pure Upwind Hall Hybrid Solver**: Uses 2nd-order MUSCL-Rusanov upwind
#   (`use_upwind = true`) with zero explicit resistivity or hyper-resistivity
#   (`eta_resistivity = 0.0`, `eta_hyper = 0.0`, `smooth_E = false`).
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
# julia --project=docs examples/hfa_beam_td.jl
# # Higher-resolution prototype scale or diverging-E negative control (--b2-sign 1):
# julia --project=docs examples/hfa_beam_td.jl --scale prototype --b2-sign 1
# ```

using AMReX
using CairoMakie
using LingXiaoPIC
using Printf
using Random
using Unitful

!AMReX.amrex_initialized() && AMReX.amrex_init(false)

# ## 1. CLI Options & MPI Grid/Moment Helpers

function parse_cli_opta(args::Vector{String})
    scale = "demo"
    b2_sign = -1
    out_prefix = ""
    save_fig = ""
    max_grid_size = 0
    i = 1
    while i <= length(args)
        a = args[i]
        if a == "--scale" && i < length(args)
            scale = lowercase(args[i + 1])
            i += 2
        elseif a == "--b2-sign" && i < length(args)
            b2_sign = parse(Int, args[i + 1])
            (b2_sign == -1 || b2_sign == 1) || error("--b2-sign must be -1 or 1")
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
    return (; scale, b2_sign, out_prefix, save_fig, max_grid_size)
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

function compute_j_curl(
        bx::Matrix{Float64}, by::Matrix{Float64}, bz::Matrix{Float64},
        dx_di::Float64, dy_di::Float64,
    )
    nx, ny = size(bx)
    inv_dx = 1.0 / dx_di
    inv_dy = 1.0 / dy_di
    inv_2dx = 0.5 / dx_di
    inv_2dy = 0.5 / dy_di
    dBx_dy = similar(bx)
    dBy_dx = similar(bx)
    dBz_dx = similar(bx)
    dBz_dy = similar(bx)

    @inbounds for j in 1:ny
        dBy_dx[1, j] = (by[2, j] - by[1, j]) * inv_dx
        dBz_dx[1, j] = (bz[2, j] - bz[1, j]) * inv_dx
        for i in 2:(nx - 1)
            dBy_dx[i, j] = (by[i + 1, j] - by[i - 1, j]) * inv_2dx
            dBz_dx[i, j] = (bz[i + 1, j] - bz[i - 1, j]) * inv_2dx
        end
        dBy_dx[nx, j] = (by[nx, j] - by[nx - 1, j]) * inv_dx
        dBz_dx[nx, j] = (bz[nx, j] - bz[nx - 1, j]) * inv_dx
    end
    @inbounds for i in 1:nx
        dBx_dy[i, 1] = (bx[i, 2] - bx[i, 1]) * inv_dy
        dBz_dy[i, 1] = (bz[i, 2] - bz[i, 1]) * inv_dy
        for j in 2:(ny - 1)
            dBx_dy[i, j] = (bx[i, j + 1] - bx[i, j - 1]) * inv_2dy
            dBz_dy[i, j] = (bz[i, j + 1] - bz[i, j - 1]) * inv_2dy
        end
        dBx_dy[i, ny] = (bx[i, ny] - bx[i, ny - 1]) * inv_dy
        dBz_dy[i, ny] = (bz[i, ny] - bz[i, ny - 1]) * inv_dy
    end
    return dBz_dy, .-dBz_dx, dBy_dx .- dBx_dy
end

function extract_species_block(
        raw::Vector{Matrix{Float64}}, offset::Int, n0_c::Float64, vA_c::Float64, T0_c::Float64,
    )
    rho = node_to_cell(raw[offset]) ./ n0_c
    mx = node_to_cell(raw[offset + 1])
    my = node_to_cell(raw[offset + 2])
    mz = node_to_cell(raw[offset + 3])
    pxx = node_to_cell(raw[offset + 4])
    pyy = node_to_cell(raw[offset + 5])
    pzz = node_to_cell(raw[offset + 6])
    rho_code = max.(rho .* n0_c, 1.0e-12 * n0_c)
    vx = (mx ./ rho_code) ./ vA_c
    vy = (my ./ rho_code) ./ vA_c
    vz = (mz ./ rho_code) ./ vA_c
    T = max.((pxx .+ pyy .+ pzz) ./ (3.0 .* rho_code), 0.0) ./ T0_c
    return (; n = rho, vx, vy, vz, T)
end

function capture_snapshot_opta(
        sim::HybridSimulation, nx::Int, ny::Int, inv_cnt::Vector{Float64},
        dx_di::Float64, dy_di::Float64, t_wci::Float64,
        B0_c::Float64, n0_c::Float64, vA_c::Float64, T0_c::Float64, E0_c::Float64;
        bin_path::String = "", Lx_di::Float64 = 0.0, Ly_di::Float64 = 0.0,
        y_TD_di::Float64 = 0.0, w_td_di::Float64 = 0.0, b2_sign::Int = -1,
        di_c::Float64 = 1.0, wci_c::Float64 = 1.0, J0_c::Float64 = 1.0,
    )
    grid = sim.grid
    rank = Int(AMReX.parallel_myproc())
    bx_raw = gather_cell_2d(grid, sim.center_B[1], 1, nx, ny)
    by_raw = gather_cell_2d(grid, sim.center_B[1], 2, nx, ny)
    bz_raw = gather_cell_2d(grid, sim.center_B[1], 3, nx, ny)

    ex_n = gather_node_2d(grid, sim.node_E[1], 1, nx, ny, inv_cnt)
    ey_n = gather_node_2d(grid, sim.node_E[1], 2, nx, ny, inv_cnt)
    ez_n = gather_node_2d(grid, sim.node_E[1], 3, nx, ny, inv_cnt)

    itot = length(sim.species) + 1
    moms = Matrix{Float64}[]
    for mf_slot in (sim.node_plasma[itot][1], sim.node_plasma[1][1], sim.node_plasma[2][1])
        for comp in (
                LingXiaoPIC.iRho_, LingXiaoPIC.iMx_, LingXiaoPIC.iMy_, LingXiaoPIC.iMz_,
                LingXiaoPIC.iPxx_, LingXiaoPIC.iPyy_, LingXiaoPIC.iPzz_,
            )
            push!(moms, gather_node_2d(grid, mf_slot, comp, nx, ny, inv_cnt))
        end
    end

    if rank == 0 && !isempty(bin_path)
        mkpath(dirname(bin_path))
        open(bin_path, "w") do io
            write(io, Int64(nx), Int64(ny))
            write(
                io,
                Float64(Lx_di), Float64(Ly_di), Float64(dx_di), Float64(dy_di),
                Float64(y_TD_di), Float64(w_td_di), Float64(t_wci), Float64(b2_sign),
                B0_c, n0_c, vA_c, di_c, wci_c, T0_c, E0_c, J0_c,
            )
            for mat in (bx_raw, by_raw, bz_raw, ex_n, ey_n, ez_n)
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
    ex = node_to_cell(ex_n) ./ E0_c
    ey = node_to_cell(ey_n) ./ E0_c
    ez = node_to_cell(ez_n) ./ E0_c

    tot = extract_species_block(moms, 1, n0_c, vA_c, T0_c)
    sw = extract_species_block(moms, 8, n0_c, vA_c, T0_c)
    fs = extract_species_block(moms, 15, n0_c, vA_c, T0_c)

    ntot_safe = max.(tot.n, 1.0e-12)
    du2_sw = (sw.vx .- tot.vx) .^ 2 .+ (sw.vy .- tot.vy) .^ 2 .+ (sw.vz .- tot.vz) .^ 2
    du2_fs = (fs.vx .- tot.vx) .^ 2 .+ (fs.vy .- tot.vy) .^ 2 .+ (fs.vz .- tot.vz) .^ 2
    T_tot_true = (
        sw.n .* sw.T .+ fs.n .* fs.T .+ (2.0 / 3.0) .* (sw.n .* du2_sw .+ fs.n .* du2_fs)
    ) ./ ntot_safe

    jx, jy, jz = compute_j_curl(bx, by, bz, dx_di, dy_di)
    bmag = sqrt.(bx .^ 2 .+ by .^ 2 .+ bz .^ 2)
    return (; t_wci, bx, by, bz, bmag, ex, ey, ez, jx, jy, jz, tot, sw, fs, T_tot_true)
end

# Copy interior node moments to non-periodic domain faces & ghost layers to eliminate the
# half-cell CIC density drop in the Hall term `1 / rho` on open outflow/inflow faces.
function pin_open_moments!(
        sim::HybridSimulation, mf::AMReX.JlMultiFab, lev::Int, _t::Float64, kind::Symbol,
    )
    kind == :moments || return nothing
    grid = sim.grid
    rx_d, ry_d, _ = grid.domain_bounds[lev + 1]
    dlo_x, dhi_x = first(rx_d), last(rx_d) + 1
    dlo_y, dhi_y = first(ry_d), last(ry_d) + 1
    nc = Int(AMReX.n_comp(mf))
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
                @inbounds arr[i, j, k, c] = arr[i_in, j, k, c]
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
    return nothing
end

function max_divB_cell(grid::PICGrid, mf::AMReX.JlMultiFab, dx_c::Float64, B0_c::Float64)
    rx_d, ry_d, rz_d = grid.domain_bounds[1]
    k0 = first(rz_d)
    inv_2dx = 0.5 / dx_c
    max_loc = 0.0
    AMReX.each_fab(mf) do _, vbx, arr
        rx, ry, _ = AMReX.bounds(vbx)
        ir = (first(rx) + 1):(last(rx) - 1)
        jr = (first(ry) + 1):(last(ry) - 1)
        @inbounds for j in jr, i in ir
            divb = (arr[i + 1, j, k0, 1] - arr[i - 1, j, k0, 1]) * inv_2dx +
                (arr[i, j + 1, k0, 2] - arr[i, j - 1, k0, 2]) * inv_2dx
            v = abs(divb) * dx_c / B0_c
            v > max_loc && (max_loc = v)
        end
    end
    return AMReX.parallel_nprocs() > 1 ? Float64(AMReX.parallel_reduce_max_real(max_loc)) : max_loc
end

# ## 2. Solar-Wind TD Equilibrium & Beam Injection Setup

cli = if abspath(PROGRAM_FILE) == @__FILE__
    parse_cli_opta(ARGS)
else
    (; scale = "demo", b2_sign = -1, out_prefix = "", save_fig = "", max_grid_size = 0)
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
u_th_sw_c = vA_c / sqrt(2.0) # beta_i = 1.0 -> r_gi = d_i
T0_c = m_p * u_th_sw_c^2
u_th_fs_c = 8.0 * u_th_sw_c

if cli.scale == "demo"
    Lx_di, Ly_di, w_td_di = 80.0, 160.0, 20.0
    nx, ny = 40, 80
    ppc_sw, ppc_fs = (4, 4, 1), (4, 4, 1)
    dt_wci, n_sub, t_end_wci, t_mid_wci = 0.04, 4, 14.0, 8.0
elseif cli.scale == "prototype"
    Lx_di, Ly_di, w_td_di = 100.0, 260.0, 32.0
    nx, ny = 100, 260
    ppc_sw, ppc_fs = (5, 5, 1), (6, 6, 1)
    dt_wci, n_sub, t_end_wci, t_mid_wci = 0.02, 6, 16.0, 9.5
elseif cli.scale == "medium"
    Lx_di, Ly_di, w_td_di = 100.0, 260.0, 32.0
    nx, ny = 200, 520
    ppc_sw, ppc_fs = (8, 8, 1), (12, 12, 1)
    dt_wci, n_sub, t_end_wci, t_mid_wci = 0.01, 8, 16.0, 9.5
elseif cli.scale == "full"
    Lx_di, Ly_di, w_td_di = 101.0, 401.0, 32.0
    nx, ny = 202, 802
    ppc_sw, ppc_fs = (8, 8, 1), (18, 20, 1)
    dt_wci, n_sub, t_end_wci, t_mid_wci = 0.01, 10, 16.0, 9.5
else
    error("Unsupported --scale $(cli.scale)")
end

y_TD_di = 0.5 * Ly_di
dx_di = Lx_di / nx
dy_di = Ly_di / ny
Lx_c = Lx_di * di_c
Ly_c = Ly_di * di_c
y_TD_c = y_TD_di * di_c
w_td_c = w_td_di * di_c
dx_c = Lx_c / nx
mgs = cli.max_grid_size > 0 ? cli.max_grid_size : (nprocs == 1 ? max(nx, ny) : 50)

if rank == 0
    @printf(
        "=== HFA Beam + Stationary TD (%s, b2_sign = %+d, MPI ranks = %d) ===\n",
        cli.scale, cli.b2_sign, nprocs,
    )
    @printf(
        "Grid: %d x %d (dx = %.2f d_i), y_TD = %.1f d_i, w_TD = %.1f d_i, ppc_sw=%d, ppc_fs=%d\n",
        nx, ny, dx_di, y_TD_di, w_td_di, prod(ppc_sw), prod(ppc_fs),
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

u_sw = (10.0 * vA_c, 0.0, 0.0)
b1 = (B0_c, 0.0, 0.0)
b2 = (0.0, 0.0, Float64(cli.b2_sign) * B0_c)

sp_sw = SpeciesConfig(
    name = "sw_p", charge = q_p, mass = m_p, ppc = ppc_sw,
    density = rho0_c, u_bulk = u_sw, u_th = (u_th_sw_c, u_th_sw_c, u_th_sw_c),
)
sp_fs = SpeciesConfig(
    name = "fs_p", charge = q_p, mass = m_p, ppc = ppc_fs,
    density = 0.0, u_bulk = (-20.0 * vA_c, 0.0, 0.0), u_th = (u_th_fs_c, u_th_fs_c, u_th_fs_c),
)

st1 = [
    DiscontinuitySpeciesState(n0_c, u_sw, u_th_sw_c, m_p, q_p),
    DiscontinuitySpeciesState(0.0, (-20.0 * vA_c, 0.0, 0.0), u_th_fs_c, m_p, q_p),
]
st2 = [
    DiscontinuitySpeciesState(n0_c, u_sw, u_th_sw_c, m_p, q_p),
    DiscontinuitySpeciesState(0.0, (-20.0 * vA_c, 0.0, 0.0), u_th_fs_c, m_p, q_p),
]

disc_bc = DiscontinuityBC(
    type = DISC_TD,
    normal = (0.0, -1.0, 0.0),
    width = w_td_c,
    t_start = 0.0,
    d_min = -y_TD_c,
    grid = grid,
    b1 = b1,
    b2 = b2,
    state1 = st1,
    state2 = st2,
    is_hybrid_pic = true,
    interior = true,
    td_balance = :density,
)

e_conv = LingXiaoPIC.discontinuity_convection_E_normal(disc_bc)
if rank == 0
    @printf(
        "Convection E2*n = %.2f E0 (converging_side2 = %s)\n",
        e_conv.E2_dot_n / E0_c, string(e_conv.converging_side2),
    )
end

fbc = FieldBCConfig(
    lo = (BC_INFLOW, BC_OUTFLOW, BC_PERIODIC),
    hi = (BC_OUTFLOW, BC_OUTFLOW, BC_PERIODIC),
)
pbc = ParticleBCConfig(
    lo = (PBC_INFLOW, PBC_INFLOW, PBC_PERIODIC),
    hi = (PBC_OUTFLOW, PBC_INFLOW, PBC_PERIODIC),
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
    upwind_limiter_theta = 1.0,
    smooth_moments = true,
    n_smooth_moments = 1,
    coef_smooth_moments = 0.25,
    smooth_E = false,
)

sim = HybridSimulation(
    grid, [sp_sw, sp_fs];
    solver_cfg = hcfg, field_bc = fbc, part_bc = pbc,
    disc_bc = disc_bc, bc_rng = MersenneTwister(2026 + rank),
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
    rng = MersenneTwister(1001 + rank),
    random_pos = true,
)

init_hybrid_fields!(sim; B_fn = (x, y, z) -> LingXiaoPIC.eval_disc_B(disc_bc, (x, y, z), 0.0))
pin_open_moments!(sim, sim.node_plasma[end][1], 0, 0.0, :moments)
save_current_moments_to_prev!(sim)
LingXiaoPIC.assemble_ohm_E!(sim, sim.center_B[1], sim.node_E[1], 0, 0.0, true; time = 0.0)
pin_open_moments!(sim, sim.node_E[1], 0, 0.0, :E)

# Selective foreshock beam injection at `x_hi` for `y <= y_TD`:
const _N_FS_INJ = 0.12 * n0_c
const _V_BEAM_MAG = 20.0 * vA_c

function inject_fs_beam!(s::HybridSimulation, dt_s::Float64, t_mid::Float64)
    dt_s <= 0.0 && return 0
    spb = s.species[2]
    g = s.grid
    lev = 0
    rx_dom, ry_dom, rz_dom = g.domain_bounds[1]
    dlo = (first(rx_dom), first(ry_dom), first(rz_dom))
    dhi_x = last(rx_dom)
    plo_s = prob_lo(g, lev)
    phi_s = prob_hi(g, lev)
    dx_s = cell_size(g, lev)
    vol_cell = cell_volume(g, lev)
    area_face = vol_cell / dx_s[1]
    ppc_tot = spb.config.ppc[1] * spb.config.ppc[2]
    w_macro = (_N_FS_INJ * vol_cell) / ppc_tot
    qp_val = q_p * w_macro
    sc = spb.sm_scratch
    acc_dict = spb.inject_flux_acc
    rng = s.bc_rng
    face_coord = phi_s[1]
    n_added = 0

    AMReX.each_fab(g.cell_status[1]) do mfi, vbx, _
        rx, ry, rz = AMReX.bounds(vbx)
        (dhi_x in rx) || return
        gidx = Int(AMReX.grid_index(mfi))
        tidx = Int(AMReX.local_tile_index(mfi))
        empty!(sc.new_px); empty!(sc.new_py); empty!(sc.new_pz); empty!(sc.new_qp)
        empty!(sc.new_up); empty!(sc.new_vp); empty!(sc.new_wp)

        for k in rz, j in ry
            yc = plo_s[2] + (j + 0.5) * dx_s[2]
            yc <= y_TD_c || continue

            b_loc = LingXiaoPIC.eval_disc_B(disc_bc, (face_coord, yc, 0.0), t_mid)
            b_mag = sqrt(b_loc[1]^2 + b_loc[2]^2 + b_loc[3]^2)
            b_mag > 0.0 || continue
            bhx, bhy, bhz = b_loc[1] / b_mag, b_loc[2] / b_mag, b_loc[3] / b_mag
            u_par = u_sw[1] * bhx + u_sw[2] * bhy + u_sw[3] * bhz
            vex = u_sw[1] - u_par * bhx
            vey = u_sw[2] - u_par * bhy
            vez = u_sw[3] - u_par * bhz
            uloc1 = -_V_BEAM_MAG * bhx + vex
            uloc2 = -_V_BEAM_MAG * bhy + vey
            uloc3 = -_V_BEAM_MAG * bhz + vez

            u_in = -uloc1
            flux = LingXiaoPIC.drifting_maxwellian_inward_flux(_N_FS_INJ, u_in, u_th_fs_c)
            flux <= 0.0 && continue
            expected_np = (flux * area_face * dt_s) / w_macro

            ckey = LingXiaoPIC._inflow_cell_key(1, 2, dhi_x, j, k, dlo, true)
            acc = get(acc_dict, ckey, NaN)
            isnan(acc) && (acc = rand(rng))
            acc += expected_np
            np_inj = floor(Int, acc)
            if np_inj <= 0
                acc_dict[ckey] = max(0.0, acc)
                continue
            end
            acc_dict[ckey] = acc - np_inj

            for _ in 1:np_inj
                vn = LingXiaoPIC.sample_drifting_maxwellian_flux(u_in, u_th_fs_c, rng)
                dist = vn > 0.0 ?
                    min(1.0e-3 * dx_s[1] + vn * rand(rng) * dt_s, 0.999 * dx_s[1]) :
                    1.0e-3 * dx_s[1]
                push!(sc.new_px, clamp(face_coord - dist, plo_s[1], prevfloat(phi_s[1])))
                push!(sc.new_py, plo_s[2] + (j + rand(rng)) * dx_s[2])
                push!(sc.new_pz, 0.0)
                push!(sc.new_up, -vn)
                push!(sc.new_vp, uloc2 + u_th_fs_c * randn(rng))
                push!(sc.new_wp, uloc3 + u_th_fs_c * randn(rng))
                push!(sc.new_qp, qp_val)
            end
        end

        na = length(sc.new_px)
        if na > 0
            AMReX.ensure_tile!(spb.pc, Int32(lev), Int32(gidx), Int32(tidx))
            old_np = Int(AMReX.tile_num_particles(spb.pc, Int32(lev), Int32(gidx), Int32(tidx)))
            AMReX.resize_tile!(spb.pc, Int32(lev), Int32(gidx), Int32(tidx), old_np + na)
            sv = AMReX.tile_soa_views(spb.pc, lev, gidx, tidx, Val(4), Val(1))
            sid = Int32(spb.species_id)
            @inbounds for m in 1:na
                dst = old_np + m
                sv.idcpu[dst] = AMReX.pack_idcpu(spb.next_id, rank)
                spb.next_id += 1
                sv.px[dst] = sc.new_px[m]
                sv.py[dst] = sc.new_py[m]
                sv.pz[dst] = sc.new_pz[m]
                sv.real[LingXiaoPIC.iqp_][dst] = sc.new_qp[m]
                sv.real[LingXiaoPIC.iup_][dst] = sc.new_up[m]
                sv.real[LingXiaoPIC.ivp_][dst] = sc.new_vp[m]
                sv.real[LingXiaoPIC.iwp_][dst] = sc.new_wp[m]
                sv.int[LingXiaoPIC.isupID_][dst] = sid
            end
            n_added += na
        end
    end

    any_added = nprocs > 1 ?
        (AMReX.parallel_reduce_sum_long(Int64(n_added)) > 0) : (n_added > 0)
    any_added && AMReX.redistribute!(spb.pc)
    return n_added
end

# ## 3. Time Integration & Snapshot Diagnostics

inv_cnt = compute_node_ownership_counts(grid, sim.node_E[1], nx, ny)
dt_c = dt_wci / wci_c
n_steps = round(Int, t_end_wci / dt_wci)
step_mid = round(Int, t_mid_wci / dt_wci)
diag_every = max(1, round(Int, 4.0 / dt_wci))
bin_path(tag::String) = isempty(cli.out_prefix) ? "" : "$(cli.out_prefix)_$(tag).bin"

snap0 = capture_snapshot_opta(
    sim, nx, ny, inv_cnt, dx_di, dy_di, 0.0, B0_c, n0_c, vA_c, T0_c, E0_c;
    bin_path = bin_path("t000"), Lx_di, Ly_di, y_TD_di, w_td_di, b2_sign = cli.b2_sign,
    di_c, wci_c, J0_c,
)

t_wall0 = time()
for step in 1:n_steps
    step_hybrid!(
        sim, dt_c; boundary_pin_cb = pin_open_moments!, inflow_inject_cb = inject_fs_beam!,
    )

    if !isempty(cli.out_prefix) && step == step_mid
        capture_snapshot_opta(
            sim, nx, ny, inv_cnt, dx_di, dy_di, step * dt_wci, B0_c, n0_c, vA_c, T0_c, E0_c;
            bin_path = bin_path(@sprintf("t%03d", round(Int, 10 * t_mid_wci))),
            Lx_di, Ly_di, y_TD_di, w_td_di, b2_sign = cli.b2_sign, di_c, wci_c, J0_c,
        )
    end
    if step % diag_every == 0 || step == n_steps
        n_sw = Int(AMReX.total_number_of_particles(sim.species[1].pc))
        n_fs = Int(AMReX.total_number_of_particles(sim.species[2].pc))
        divb_max = max_divB_cell(grid, sim.center_B[1], dx_c, B0_c)
        b_energy = calc_B_energy(grid, sim.center_B)
        e_energy = calc_E_energy(grid, sim.node_E)
        (!isfinite(b_energy) || !isfinite(e_energy)) && error("Non-finite energy at step $step!")
        if rank == 0
            @printf(
                "[t = %5.2f wci^-1, step %4d/%4d, %.1fs] Nsw=%d, Nfs=%d, max|divB|dx/B0=%.3e\n",
                step * dt_wci, step, n_steps, time() - t_wall0, n_sw, n_fs, divb_max,
            )
            flush(stdout)
        end
    end
end
wall_compute = time() - t_wall0

snap_end = capture_snapshot_opta(
    sim, nx, ny, inv_cnt, dx_di, dy_di, n_steps * dt_wci, B0_c, n0_c, vA_c, T0_c, E0_c;
    bin_path = isempty(cli.out_prefix) ? "" : bin_path(@sprintf("t%03d", round(Int, 10 * t_end_wci))),
    Lx_di, Ly_di, y_TD_di, w_td_di, b2_sign = cli.b2_sign, di_c, wci_c, J0_c,
)

# ## 4. Physical Diagnostics & Visualization

x_window_mean(mat::Matrix{Float64}, xmask::BitVector) =
    vec(sum(@view(mat[xmask, :]); dims = 1)) ./ count(xmask)

function perp_current_x(d, xmask::BitVector)
    bx = d.bx[xmask, :]; by = d.by[xmask, :]; bz = d.bz[xmask, :]
    bm = max.(d.bmag[xmask, :], 1.0e-12)
    bhx = bx ./ bm; bhy = by ./ bm; bhz = bz ./ bm
    ntot = max.(d.tot.n[xmask, :], 1.0e-12)
    jcx = d.jx[xmask, :]; jcy = d.jy[xmask, :]; jcz = d.jz[xmask, :]
    uex = d.tot.vx[xmask, :] .- jcx ./ ntot
    uey = d.tot.vy[xmask, :] .- jcy ./ ntot
    uez = d.tot.vz[xmask, :] .- jcz ./ ntot

    function sp_perpx(sp)
        jx_s = sp.n[xmask, :] .* (sp.vx[xmask, :] .- uex)
        jy_s = sp.n[xmask, :] .* (sp.vy[xmask, :] .- uey)
        jz_s = sp.n[xmask, :] .* (sp.vz[xmask, :] .- uez)
        jpar = jx_s .* bhx .+ jy_s .* bhy .+ jz_s .* bhz
        return vec(sum(jx_s .- jpar .* bhx; dims = 1)) ./ count(xmask)
    end

    jcpar = jcx .* bhx .+ jcy .* bhy .+ jcz .* bhz
    jcxp = vec(sum(jcx .- jcpar .* bhx; dims = 1)) ./ count(xmask)
    return sp_perpx(d.sw), sp_perpx(d.fs), jcxp
end

fig = nothing
if rank == 0 && snap0 !== nothing && snap_end !== nothing
    xv = collect((0.5:1.0:(nx - 0.5)) .* dx_di)
    yv = collect((0.5:1.0:(ny - 0.5)) .* dy_di)
    x_cut = 0.6 * Lx_di
    half_win = max(3.0, 2.0 * dx_di)
    xmask = (xv .>= x_cut - half_win) .& (xv .<= x_cut + half_win)

    top_mask = yv .> y_TD_di + 1.75 * w_td_di
    core_mask = abs.(yv .- y_TD_di) .<= 0.4 * w_td_di
    down_mask = (yv .>= y_TD_di + 0.4 * w_td_di) .& (yv .<= y_TD_di + 1.5 * w_td_di)
    up_mask = (yv .>= y_TD_di - 1.5 * w_td_di) .& (yv .<= y_TD_di - 0.4 * w_td_di)

    dB2_top = (snap_end.bx .- snap0.bx) .^ 2 .+ (snap_end.by .- snap0.by) .^ 2 .+
        (snap_end.bz .- snap0.bz) .^ 2
    n_top_cells = size(dB2_top, 1) * count(top_mask)
    rms_top_dB = sqrt(sum(dB2_top[:, top_mask]) / n_top_cells)

    bm_cut = x_window_mean(snap_end.bmag, xmask)
    dn_tot_1d = 1.0 .+ x_window_mean(snap_end.tot.n .- snap0.tot.n, xmask)
    n_sw_1d = x_window_mean(snap_end.sw.n, xmask)
    n_fs_1d = x_window_mean(snap_end.fs.n, xmask)
    T_tot_1d = x_window_mean(snap_end.T_tot_true, xmask)
    vx_1d = x_window_mean(snap_end.tot.vx, xmask)
    bx_1d = x_window_mean(snap_end.bx, xmask)
    byvu_1d = .-x_window_mean(snap_end.bz, xmask)
    b0_1d = x_window_mean(snap0.bmag, xmask)

    jsw2, jfs2, jcurl2 = perp_current_x(snap_end, xmask)
    jsw0, jfs0, jcurl0 = perp_current_x(snap0, xmask)
    djsw = jsw2 .- jsw0
    djfs = jfs2 .- jfs0
    djcurl = jcurl2 .- jcurl0
    amp_rms = sqrt(sum((djsw .+ djfs .- djcurl) .^ 2) / length(djcurl))

    @printf(
        "Summary (t = %.1f wci^-1, wall = %.1f s):\n",
        snap_end.t_wci, wall_compute,
    )
    @printf("  Top half (y > %.1f d_i) RMS |dB|/B0: %.4f\n", y_TD_di + 1.75 * w_td_di, rms_top_dB)
    @printf(
        "  Core min |B|/B0: %.3f (init %.3f), max T_tot/T0: %.1f\n",
        minimum(bm_cut[core_mask]), minimum(b0_1d[core_mask]), maximum(T_tot_1d),
    )
    @printf(
        "  Upstream / downstream max (1 + dn_tot/n0): %.3f / %.3f\n",
        maximum(dn_tot_1d[up_mask]), maximum(dn_tot_1d[down_mask]),
    )
    @printf("  Ampere closure RMS |(dJ_sw + dJ_fs) - dJ_curl|_perp,x / J0: %.4e\n", amp_rms)

    t_str = @sprintf("%.1f", snap_end.t_wci)
    xcut_str = @sprintf("%.1f", x_cut)
    dn_2d = snap_end.tot.n .- snap0.tot.n
    dBx_2d = snap_end.bx .- snap0.bx
    y_cut_lo = max(0.0, y_TD_di - 2.0 * w_td_di)
    y_cut_hi = min(Ly_di, y_TD_di + 2.0 * w_td_di)
    td_lines = (y_TD_di - 1.1 * w_td_di, y_TD_di + 1.1 * w_td_di)

    fig = Figure(size = (1180, 1180), fontsize = 15, figure_padding = 18)
    Label(
        fig[0, 1:4],
        L"\mathrm{2D\ Hot\ Flow\ Anomaly:\ Foreshock\ Beam\ +\ Stationary\ TD}\ (t = %$(t_str)\,\omega_{ci}^{-1})";
        fontsize = 19, font = :bold, padding = (0, 0, 6, 4), tellwidth = false,
    )

    hm_specs = (
        (1, 1, L"\mathrm{(a)}\ \Delta n_{\mathrm{tot}}/n_0", dn_2d, :balance, (-0.4, 0.4), L"\Delta n_{\mathrm{tot}}/n_0"),
        (1, 3, L"\mathrm{(b)}\ n_{\mathrm{fs}}/n_0", snap_end.fs.n, :inferno, (0.0, 0.18), L"n_{\mathrm{fs}}/n_0"),
        (2, 1, L"\mathrm{(c)}\ T_{\mathrm{tot}}/T_0", snap_end.T_tot_true, :coolwarm, (0.0, 80.0), L"T_{\mathrm{tot}}/T_0"),
        (2, 3, L"\mathrm{(d)}\ \Delta B_x/B_0", dBx_2d, :balance, (-0.3, 0.3), L"\Delta B_x/B_0"),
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
        vlines!(ax, [x_cut]; color = (:black, 0.65), linestyle = :dash, linewidth = 1.2)
        Colorbar(fig[r, c + 1], hm; label = clbl)
        r == 1 && hidexdecorations!(ax; ticks = false, minorticks = false, grid = false)
        c == 3 && hideydecorations!(ax; ticks = false, minorticks = false, grid = false)
    end

    axe = Axis(
        fig[3, 1:2];
        title = L"\mathrm{(e)}\ \mathbf{B}/B_0\ \mathrm{at}\ x \approx %$(xcut_str)\,d_i",
        titlesize = 16,
        ylabel = L"\mathbf{B}/B_0",
    )
    lines!(axe, yv, b0_1d; color = :gray45, linestyle = :dot, linewidth = 2.0, label = L"|\mathbf{B}|_0")
    lines!(axe, yv, bm_cut; color = :black, linestyle = :dash, linewidth = 2.2, label = L"|\mathbf{B}|")
    lines!(axe, yv, bx_1d; color = :royalblue, linewidth = 2.2, label = L"B_x")
    lines!(axe, yv, byvu_1d; color = :forestgreen, linewidth = 2.0, label = L"B_{y,\mathrm{Vu}}")
    ylims!(axe, -0.1, 1.35)
    axislegend(axe; position = :lb, nbanks = 2, labelsize = 13)

    axf = Axis(
        fig[3, 3:4];
        title = L"\mathrm{(f)}\ \mathrm{Density\ Compression\ \&\ Beam}",
        titlesize = 16,
        ylabel = L"n_{\mathrm{sw}}/n_0,\ 1+\Delta n_{\mathrm{tot}}/n_0",
    )
    axf_r = Axis(
        fig[3, 3:4];
        yaxisposition = :right, ylabel = L"n_{\mathrm{fs}}/n_0",
        ylabelcolor = :crimson, yticklabelcolor = :crimson,
    )
    hidespines!(axf_r); hidexdecorations!(axf_r)
    lf1 = lines!(axf, yv, dn_tot_1d; color = :black, linestyle = :dash, linewidth = 2.2)
    lf2 = lines!(axf, yv, n_sw_1d; color = :royalblue, linewidth = 2.0)
    lf3 = lines!(axf_r, yv, n_fs_1d; color = :crimson, linewidth = 2.2)
    ylims!(axf, 0.8, 2.0)
    ylims!(axf_r, -0.01, 0.22)
    linkxaxes!(axf, axf_r)
    xlims!(axf_r, y_cut_lo, y_cut_hi)
    axislegend(
        axf, [lf1, lf2, lf3],
        [L"1+\Delta n_{\mathrm{tot}}/n_0", L"n_{\mathrm{sw}}/n_0", L"n_{\mathrm{fs}}/n_0\ \mathrm{(right)}"];
        position = :rt, labelsize = 13,
    )

    axg = Axis(
        fig[4, 1:2];
        title = L"\mathrm{(g)}\ \mathrm{HFA\ Heating\ \&\ Flow\ Deflection}",
        titlesize = 16,
        xlabel = L"z_{\mathrm{Vu}}\ (y)\ [d_i]",
        ylabel = L"T_{\mathrm{tot}}/T_0", ylabelcolor = :crimson, yticklabelcolor = :crimson,
    )
    axg_r = Axis(
        fig[4, 1:2];
        yaxisposition = :right, ylabel = L"v_x/v_A",
        ylabelcolor = :royalblue, yticklabelcolor = :royalblue,
    )
    hidespines!(axg_r); hidexdecorations!(axg_r)
    lg1 = lines!(axg, yv, T_tot_1d; color = :crimson, linewidth = 2.4)
    lg2 = lines!(axg_r, yv, vx_1d; color = :royalblue, linestyle = :dash, linewidth = 2.2)
    ylims!(axg, -2.0, 90.0)
    ylims!(axg_r, 5.5, 10.6)
    linkxaxes!(axg, axg_r)
    xlims!(axg_r, y_cut_lo, y_cut_hi)
    axislegend(
        axg, [lg1, lg2], [L"T_{\mathrm{tot}}/T_0\ \mathrm{(left)}", L"v_x/v_A\ \mathrm{(right)}"];
        position = :rt, labelsize = 13,
    )

    axh = Axis(
        fig[4, 3:4];
        title = L"\mathrm{(h)}\ \mathrm{Perp.\ Current\ Closure}\ \Delta J_{\perp x}/J_0",
        titlesize = 16,
        xlabel = L"z_{\mathrm{Vu}}\ (y)\ [d_i]",
        ylabel = L"\Delta J_{\perp x}/J_0",
    )
    lines!(axh, yv, djcurl; color = :black, linewidth = 2.4, label = L"(\nabla\times\mathbf{B})/(4\pi)")
    lines!(axh, yv, djsw .+ djfs; color = :purple, linestyle = :dash, linewidth = 2.0, label = L"\Delta J_{\mathrm{sw}}+\Delta J_{\mathrm{fs}}")
    lines!(axh, yv, djsw; color = :royalblue, linewidth = 1.6, label = L"\Delta J_{\mathrm{sw}}")
    lines!(axh, yv, djfs; color = :crimson, linewidth = 1.6, label = L"\Delta J_{\mathrm{fs}}")
    axislegend(axh; position = :rb, nbanks = 2, labelsize = 12.5)

    for (ax_idx, ax) in enumerate((axe, axf, axg, axh))
        for yline in td_lines
            vlines!(ax, [yline]; color = (:black, 0.8), linestyle = :dot, linewidth = 1.3)
        end
        xlims!(ax, y_cut_lo, y_cut_hi)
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

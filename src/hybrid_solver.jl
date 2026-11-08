# Hybrid-PIC Solver: Generalized Ohm's Law, RK4/SSPRK3 Faraday Advance & Subcycling

const fourPI = 4.0 * π
const invFourPI = 1.0 / (4.0 * π)

"""
    HybridSimulation(grid::FLEKSGrid, species_cfgs::Vector{SpeciesConfig};
                     solver_cfg=HybridSolverConfig(), field_bc=FieldBCConfig(), part_bc=ParticleBCConfig())

Self-contained Hybrid-PIC simulation state holding kinetic ion species (`PicParticles`),
staggered cell-centered magnetic field `center_B`, node-centered `node_B`, `node_E`, `node_J`,
electron pressure `center_Pe`, species/total 14-component moment `MultiFab`s, preallocated
RK4/SSPRK3 sub-cycling buffers, and a `TimerOutput` profiler.
"""
mutable struct HybridSimulation
    grid::FLEKSGrid
    solver_cfg::HybridSolverConfig
    field_bc::FieldBCConfig
    part_bc::ParticleBCConfig
    units::AbstractUnitSystem
    b0::Union{Nothing, IntrinsicB0Fields}
    species::Vector{PicParticles}

    # Electromagnetic fields per level
    center_B::Vector{AMReX.JlMultiFabAllocated}
    node_B::Vector{AMReX.JlMultiFabAllocated}
    node_E::Vector{AMReX.JlMultiFabAllocated}
    node_J::Vector{AMReX.JlMultiFabAllocated}
    node_E_ambi::Vector{AMReX.JlMultiFabAllocated}
    center_Pe::Vector{AMReX.JlMultiFabAllocated}
    center_Pe_state::Vector{AMReX.JlMultiFabAllocated}
    node_rho_temp::Vector{AMReX.JlMultiFabAllocated}

    # RK4 / SSPRK3 scratch arrays per level
    center_B_stage::Vector{AMReX.JlMultiFabAllocated}
    center_B_start::Vector{AMReX.JlMultiFabAllocated}
    center_B_star::Vector{AMReX.JlMultiFabAllocated}
    node_E_stage::Vector{AMReX.JlMultiFabAllocated}
    node_B_stage::Vector{AMReX.JlMultiFabAllocated}
    k_stages::Vector{NTuple{4, AMReX.JlMultiFabAllocated}}
    center_lap_B::Vector{AMReX.JlMultiFabAllocated}
    node_hyper_E::Vector{AMReX.JlMultiFabAllocated}
    smooth_scratch::Vector{AMReX.JlMultiFabAllocated}

    # Moments: species[1..S] and total (S+1)
    node_plasma::Vector{Vector{AMReX.JlMultiFabAllocated}}
    node_plasma_prev::Vector{Vector{AMReX.JlMultiFabAllocated}}
    species_energy::Vector{Float64}
    total_plasma_energy::Float64

    time::Float64
    step::Int
    timer::TimerOutput
end

function HybridSimulation(
        grid::FLEKSGrid,
        species_cfgs::Vector{SpeciesConfig};
        solver_cfg::HybridSolverConfig = HybridSolverConfig(),
        field_bc::FieldBCConfig = FieldBCConfig(),
        part_bc::ParticleBCConfig = ParticleBCConfig(),
        units::AbstractUnitSystem = NormalizedUnits(),
        intrinsic_field::Union{Nothing, IntrinsicBField} = nothing
    )
    nlev = n_levels(grid)
    nspec = length(species_cfgs)
    species = [PicParticles(grid, species_cfgs[s], s) for s in 1:nspec]

    center_B = [allocate_cell_mf(grid, l, 3) for l in 0:(nlev - 1)]
    node_B = [allocate_node_mf(grid, l, 3) for l in 0:(nlev - 1)]
    node_E = [allocate_node_mf(grid, l, 3) for l in 0:(nlev - 1)]
    node_J = [allocate_node_mf(grid, l, 3) for l in 0:(nlev - 1)]
    node_E_ambi = [allocate_node_mf(grid, l, 3) for l in 0:(nlev - 1)]
    center_Pe = [allocate_cell_mf(grid, l, 1) for l in 0:(nlev - 1)]
    center_Pe_state = [allocate_cell_mf(grid, l, 1) for l in 0:(nlev - 1)]
    node_rho_temp = [allocate_node_mf(grid, l, 1) for l in 0:(nlev - 1)]

    center_B_stage = [allocate_cell_mf(grid, l, 3) for l in 0:(nlev - 1)]
    center_B_start = [allocate_cell_mf(grid, l, 3) for l in 0:(nlev - 1)]
    center_B_star = [allocate_cell_mf(grid, l, 3) for l in 0:(nlev - 1)]
    node_E_stage = [allocate_node_mf(grid, l, 3) for l in 0:(nlev - 1)]
    node_B_stage = [allocate_node_mf(grid, l, 3) for l in 0:(nlev - 1)]
    k_stages = [ntuple(_ -> allocate_cell_mf(grid, l, 3), 4) for l in 0:(nlev - 1)]
    center_lap_B = [allocate_cell_mf(grid, l, 3) for l in 0:(nlev - 1)]
    node_hyper_E = [allocate_node_mf(grid, l, 3) for l in 0:(nlev - 1)]
    smooth_scratch = [allocate_node_mf(grid, l, nMoments) for l in 0:(nlev - 1)]

    node_plasma = [
        [allocate_node_mf(grid, l, nMoments) for l in 0:(nlev - 1)]
            for _ in 1:(nspec + 1)
    ]
    node_plasma_prev = [
        [allocate_node_mf(grid, l, nHybridMomentsComps) for l in 0:(nlev - 1)]
            for _ in 1:(nspec + 1)
    ]

    return HybridSimulation(
        grid, solver_cfg, field_bc, part_bc, units,
        intrinsic_field === nothing ? nothing : IntrinsicB0Fields(grid, intrinsic_field), species,
        center_B, node_B, node_E, node_J, node_E_ambi,
        center_Pe, center_Pe_state, node_rho_temp,
        center_B_stage, center_B_start, center_B_star,
        node_E_stage, node_B_stage, k_stages,
        center_lap_B, node_hyper_E, smooth_scratch,
        node_plasma, node_plasma_prev,
        zeros(Float64, nspec), 0.0, 0.0, 0,
        TimerOutput("FLEKS Hybrid-PIC")
    )
end

"""
    polytropic_closure(rho, p0, inv_rho0, gamma, Te)

Evaluate electron pressure `Pe` from density `rho` matching `PicHybrid.cpp`.
"""
@inline function polytropic_closure(
        rho::Float64, p0::Float64, inv_rho0::Float64, gamma::Float64, Te::Float64
    )::Float64
    if rho <= 0.0
        return 0.0
    elseif abs(gamma - 1.0) <= 1.0e-6 || inv_rho0 <= 0.0
        return rho * Te
    else
        return p0 * (rho * inv_rho0)^gamma
    end
end

"""
    init_hybrid_fields!(sim::HybridSimulation; B_fn, E_fn=nothing)

Initialize cell-centered `center_B` and node-centered `node_B`, `node_E`, deposit initial particle
moments, seed `node_plasma_prev`, and assemble initial Ohm's law electric field `node_E`.
"""
function init_hybrid_fields!(
        sim::HybridSimulation;
        B_fn::FB,
        E_fn::FE = nothing
    ) where {FB, FE}
    grid = sim.grid
    nlev = n_levels(grid)

    for lev in 0:(nlev - 1)
        plo = prob_lo(grid, lev)
        dx = cell_size(grid, lev)
        cB = sim.center_B[lev + 1]

        AMReX.each_fab(cB) do mfi, vbx, arr
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for k in rz, j in ry, i in rx
                xc = plo[1] + (i + 0.5) * dx[1]
                yc = plo[2] + (j + 0.5) * dx[2]
                zc = grid.is_fake_2d ? 0.0 : (plo[3] + (k + 0.5) * dx[3])
                bx, by, bz = B_fn(xc, yc, zc)
                arr[i, j, k, 1] = bx
                arr[i, j, k, 2] = by
                arr[i, j, k, 3] = bz
            end
        end
        apply_center_B_bc!(grid, lev, cB, sim.field_bc)
        average_center_to_node!(cB, sim.node_B[lev + 1]; is_fake_2d = grid.is_fake_2d)
        apply_node_B_bc!(grid, lev, sim.node_B[lev + 1], sim.field_bc; b0 = sim.b0)
    end

    # Deposit initial particle moments and seed previous-step moments
    sum_all_species_moments!(sim)
    save_current_moments_to_prev!(sim)

    if sim.solver_cfg.use_electron_pressure_eq
        init_electron_pressure!(sim)
    end

    compute_ambipolar_E!(sim)

    for lev in 0:(nlev - 1)
        if E_fn !== nothing
            plo = prob_lo(grid, lev)
            dx = cell_size(grid, lev)
            nE = sim.node_E[lev + 1]
            AMReX.each_fab(nE) do mfi, vbx, arr
                rx, ry, rz = AMReX.bounds(vbx)
                @inbounds for k in rz, j in ry, i in rx
                    xn = plo[1] + i * dx[1]
                    yn = plo[2] + j * dx[2]
                    zn = grid.is_fake_2d ? 0.0 : (plo[3] + k * dx[3])
                    ex, ey, ez = E_fn(xn, yn, zn)
                    arr[i, j, k, 1] = ex
                    arr[i, j, k, 2] = ey
                    arr[i, j, k, 3] = ez
                end
            end
            apply_node_E_bc!(grid, lev, nE, sim.field_bc)
        else
            assemble_ohm_E!(sim, sim.center_B[lev + 1], sim.node_E[lev + 1], lev, 0.0, true)
        end
    end
    return nothing
end

"""
    sum_all_species_moments!(sim::HybridSimulation)

Deposit moments for all species and accumulate into `sim.node_plasma[end]`.
"""
function sum_all_species_moments!(sim::HybridSimulation)
    grid = sim.grid
    nlev = n_levels(grid)
    nspec = length(sim.species)
    itot = nspec + 1

    for lev in 0:(nlev - 1)
        AMReX.set_val!(sim.node_plasma[itot][lev + 1], 0.0)
    end

    sim.total_plasma_energy = 0.0
    for s in 1:nspec
        e_s = sum_moments!(
            sim.species[s], grid, sim.node_plasma[s], lorentz_node_B(sim);
            pbc = sim.part_bc, convert_to_fluid = true
        )
        sim.species_energy[s] = e_s
        sim.total_plasma_energy += e_s

        if !sim.species[s].config.is_neutral
            for lev in 0:(nlev - 1)
                ng = Int(AMReX.n_grow(sim.node_plasma[itot][lev + 1]))
                AMReX.plus!(sim.node_plasma[itot][lev + 1], sim.node_plasma[s][lev + 1], 0, 0, nMoments, ng)
            end
        end
    end

    for lev in 0:(nlev - 1)
        geom = geometry(grid, lev)
        AMReX.fill_boundary!(sim.node_plasma[itot][lev + 1], geom)
        if sim.solver_cfg.smooth_moments && sim.solver_cfg.n_smooth_moments > 0
            for _ in 1:sim.solver_cfg.n_smooth_moments
                smooth_multifab!(
                    sim.node_plasma[itot][lev + 1], sim.smooth_scratch[lev + 1], geom;
                    di = 1, coef = sim.solver_cfg.coef_smooth_moments,
                    is_fake_2d = grid.is_fake_2d, ndim = grid.ndim
                )
            end
        end
    end
    return sim.total_plasma_energy
end

function save_current_moments_to_prev!(sim::HybridSimulation)
    nspec = length(sim.species)
    itot = nspec + 1
    nlev = n_levels(sim.grid)
    for lev in 0:(nlev - 1)
        geom = geometry(sim.grid, lev)
        ng = Int(AMReX.n_grow(sim.node_plasma[itot][lev + 1]))
        AMReX.copy!(
            sim.node_plasma_prev[itot][lev + 1],
            sim.node_plasma[itot][lev + 1],
            0, 0, nHybridMomentsComps, ng
        )
        AMReX.fill_boundary!(sim.node_plasma_prev[itot][lev + 1], geom)
    end
    return nothing
end

function init_electron_pressure!(sim::HybridSimulation)
    grid = sim.grid
    cfg = sim.solver_cfg
    nlev = n_levels(grid)
    itot = length(sim.species) + 1
    p0 = cfg.electron_density0 * cfg.electron_temperature
    inv_rho0 = cfg.electron_density0 > 0.0 ? (1.0 / cfg.electron_density0) : 0.0

    for lev in 0:(nlev - 1)
        AMReX.copy!(sim.node_rho_temp[lev + 1], sim.node_plasma[itot][lev + 1], 0, 0, 1, Int(AMReX.n_grow(sim.node_rho_temp[lev + 1])))
        average_node_to_center!(sim.node_rho_temp[lev + 1], sim.center_Pe_state[lev + 1]; is_fake_2d = grid.is_fake_2d)
        AMReX.each_fab(sim.center_Pe_state[lev + 1]) do mfi, vbx, arr
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for k in rz, j in ry, i in rx
                arr[i, j, k, 1] = polytropic_closure(arr[i, j, k, 1], p0, inv_rho0, cfg.electron_gamma, cfg.electron_temperature)
            end
        end
        apply_pe_zero_gradient_bc!(grid, lev, sim.center_Pe_state[lev + 1])
    end
    return nothing
end

"""
    compute_ambipolar_E!(sim::HybridSimulation)

Compute `node_E_ambi = -grad(Pe) / max(rho, rho_min_ohm)` matching `Pic::compute_ambipolar_E`.
"""
function compute_ambipolar_E!(sim::HybridSimulation)
    cfg = sim.solver_cfg
    grid = sim.grid
    nlev = n_levels(grid)

    if cfg.electron_temperature <= 0.0
        for lev in 0:(nlev - 1)
            AMReX.set_val!(sim.node_E_ambi[lev + 1], 0.0)
        end
        return nothing
    end

    itot = length(sim.species) + 1
    p0 = cfg.electron_density0 * cfg.electron_temperature
    inv_rho0 = cfg.electron_density0 > 0.0 ? (1.0 / cfg.electron_density0) : 0.0
    rho_min = cfg.rho_min_ohm

    for lev in 0:(nlev - 1)
        cPe = sim.center_Pe[lev + 1]
        if cfg.use_electron_pressure_eq
            AMReX.copy!(cPe, sim.center_Pe_state[lev + 1], 0, 0, 1, Int(AMReX.n_grow(cPe)))
        else
            AMReX.copy!(sim.node_rho_temp[lev + 1], sim.node_plasma[itot][lev + 1], 0, 0, 1, Int(AMReX.n_grow(sim.node_rho_temp[lev + 1])))
            average_node_to_center!(sim.node_rho_temp[lev + 1], cPe; is_fake_2d = grid.is_fake_2d)
            AMReX.each_fab(cPe) do mfi, vbx, arr
                rx, ry, rz = AMReX.bounds(vbx)
                @inbounds for k in rz, j in ry, i in rx
                    arr[i, j, k, 1] = polytropic_closure(arr[i, j, k, 1], p0, inv_rho0, cfg.electron_gamma, cfg.electron_temperature)
                end
            end
        end

        apply_pe_zero_gradient_bc!(grid, lev, cPe)

        nE_ambi = sim.node_E_ambi[lev + 1]
        grad_center_to_node!(cPe, nE_ambi, inv_cell_size(grid, lev); is_fake_2d = grid.is_fake_2d)

        mom_mf = sim.node_plasma[itot][lev + 1]
        AMReX.each_fab(nE_ambi) do mfi, vbx, arr_e
            arr_m = AMReX.array4(mom_mf, mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for k in rz, j in ry, i in rx
                rho = arr_m[i, j, k, iRho_]
                if rho > 0.0
                    inv_rho_eff = -1.0 / max(rho, rho_min)
                    arr_e[i, j, k, 1] *= inv_rho_eff
                    arr_e[i, j, k, 2] *= inv_rho_eff
                    arr_e[i, j, k, 3] *= inv_rho_eff
                else
                    arr_e[i, j, k, 1] = 0.0
                    arr_e[i, j, k, 2] = 0.0
                    arr_e[i, j, k, 3] = 0.0
                end
            end
        end

        apply_node_E_bc!(grid, lev, nE_ambi, sim.field_bc)
    end
    return nothing
end

"""
    assemble_ohm_E!(sim::HybridSimulation, B_in::AMReX.JlMultiFab, E_out::AMReX.JlMultiFab,
                    lev::Int, hstep::Float64, include_ambi::Bool=true)

Evaluate the Generalized Ohm's Law at node centers:
`E = -u_i × B + (J × B) / rho_eff - grad(Pe) / rho_eff + eta * J + E_upwind - (eta_h / 4π) * curl(∇²B)`
matching `Pic::assemble_ohm_E` in `PicHybrid.cpp`.
"""
function assemble_ohm_E!(
        sim::HybridSimulation, B_in::AMReX.JlMultiFab, E_out::AMReX.JlMultiFab,
        lev::Int, hstep::Float64, include_ambi::Bool = true
    )
    grid = sim.grid
    cfg = sim.solver_cfg
    geom = geometry(grid, lev)
    inv_dx = inv_cell_size(grid, lev)
    is_fake_2d = grid.is_fake_2d
    itot = length(sim.species) + 1

    # 1. Node-centered current J = (1 / 4π) * curl(B)
    nJ = sim.node_J[lev + 1]
    curl_center_to_node!(B_in, nJ, inv_dx; is_fake_2d = is_fake_2d)
    AMReX.scale!(nJ, invFourPI)
    AMReX.fill_boundary!(nJ, geom)

    # 2. Node-centered B = average_center_to_node(B_in)
    nB = sim.node_B_stage[lev + 1]
    average_center_to_node!(B_in, nB; is_fake_2d = is_fake_2d)
    apply_node_B_bc!(grid, lev, nB, sim.field_bc; b0 = sim.b0)
    # Lorentz-force terms (u x B, J x B) use the total field B1 + B0
    if sim.b0 !== nothing
        AMReX.plus!(nB, sim.b0.node_B0[lev + 1], 0, 0, 3, Int(AMReX.n_grow(nB)))
    end

    # 3. Time-interpolation weights between previous and current moments
    w_prev = clamp(1.0 - hstep, 0.0, 1.0)
    w_cur = 1.0 - w_prev

    mom_cur_mf = sim.node_plasma[itot][lev + 1]
    mom_prev_mf = sim.node_plasma_prev[itot][lev + 1]
    ambi_mf = sim.node_E_ambi[lev + 1]

    rho_min = cfg.rho_min_ohm
    eta = cfg.eta_resistivity
    use_hall = cfg.use_hall
    do_ambi = include_ambi && (cfg.electron_temperature > 0.0)
    do_upwind = cfg.use_upwind
    lim_type = cfg.upwind_limiter_theta <= 0.0 ? 0 : (cfg.upwind_limiter_theta <= 1.0 ? 1 : 3)
    cs2_up = cfg.electron_temperature > 0.0 ? (cfg.electron_gamma * cfg.electron_temperature) : 0.0
    dom_nx, dom_ny, dom_nz = grid.config.n_cells
    upwind_dirs = (dom_nx > 1, dom_ny > 1, !is_fake_2d && dom_nz > 1)

    AMReX.each_fab(E_out) do mfi, vbx, arr_E
        arr_J = AMReX.array4(nJ, mfi)
        arr_B = AMReX.array4(nB, mfi)
        arr_Bin = AMReX.array4(B_in, mfi)
        arr_cur = AMReX.array4(mom_cur_mf, mfi)
        arr_prev = AMReX.array4(mom_prev_mf, mfi)
        arr_ambi = AMReX.array4(ambi_mf, mfi)
        rx, ry, rz = AMReX.bounds(vbx)

        @inbounds for k in rz, j in ry, i in rx
            rho_cur = arr_cur[i, j, k, iRho_]
            rho_prev = arr_prev[i, j, k, iRho_]
            rho = w_cur * rho_cur + w_prev * rho_prev
            inv_rho_eff = rho > 0.0 ? (1.0 / max(rho, rho_min)) : 0.0

            if cfg.use_predictor_corrector
                ui = (w_cur * arr_cur[i, j, k, iMx_] + w_prev * arr_prev[i, j, k, iMx_]) * inv_rho_eff
                vi = (w_cur * arr_cur[i, j, k, iMy_] + w_prev * arr_prev[i, j, k, iMy_]) * inv_rho_eff
                wi = (w_cur * arr_cur[i, j, k, iMz_] + w_prev * arr_prev[i, j, k, iMz_]) * inv_rho_eff
            else
                inv_rc = rho_cur > 0.0 ? (1.0 / max(rho_cur, rho_min)) : 0.0
                inv_rp = rho_prev > 0.0 ? (1.0 / max(rho_prev, rho_min)) : 0.0
                ui = w_cur * (arr_cur[i, j, k, iMx_] * inv_rc) + w_prev * (arr_prev[i, j, k, iMx_] * inv_rp)
                vi = w_cur * (arr_cur[i, j, k, iMy_] * inv_rc) + w_prev * (arr_prev[i, j, k, iMy_] * inv_rp)
                wi = w_cur * (arr_cur[i, j, k, iMz_] * inv_rc) + w_prev * (arr_prev[i, j, k, iMz_] * inv_rp)
            end

            bx = arr_B[i, j, k, 1]
            by = arr_B[i, j, k, 2]
            bz = arr_B[i, j, k, 3]

            jx = arr_J[i, j, k, 1]
            jy = arr_J[i, j, k, 2]
            jz = arr_J[i, j, k, 3]

            # Motional electric field: E = -u_i × B
            ex = -(vi * bz - wi * by)
            ey = -(wi * bx - ui * bz)
            ez = -(ui * by - vi * bx)

            # Resistive term: +eta * J
            if eta > 0.0
                ex += eta * jx
                ey += eta * jy
                ez += eta * jz
            end

            # Ambipolar electric field: -grad(Pe) / rho_eff
            if do_ambi
                ex += arr_ambi[i, j, k, 1]
                ey += arr_ambi[i, j, k, 2]
                ez += arr_ambi[i, j, k, 3]
            end

            # Hall term: (J × B) / rho_eff
            if rho > 0.0 && use_hall
                ex += (jy * bz - jz * by) * inv_rho_eff
                ey += (jz * bx - jx * bz) * inv_rho_eff
                ez += (jx * by - jy * bx) * inv_rho_eff
            end

            # Rusanov upwind dissipation: E += sum_d (a_d/2) e_d × (B^R - B^L)
            if do_upwind && (rho > 0.0 || cfg.upwind_fixed_speed > 0.0)
                uex = use_hall ? (ui - jx * inv_rho_eff) : ui
                uey = use_hall ? (vi - jy * inv_rho_eff) : vi
                uez = use_hall ? (wi - jz * inv_rho_eff) : wi
                b2 = bx * bx + by * by + bz * bz
                b_abs = sqrt(b2)
                c_fast = sqrt(b2 * inv_rho_eff * invFourPI + cs2_up)

                # X-direction jump across node i (between i-1 and i)
                if upwind_dirs[1]
                    a_x = cfg.upwind_fixed_speed > 0.0 ? cfg.upwind_fixed_speed :
                        (abs(uex) + c_fast + cfg.upwind_whistler_coef * 0.25 * b_abs * inv_rho_eff * inv_dx[1])
                    half_ax = 0.5 * a_x
                    # Average face jump over transverse cells (j-1, j) and (k-1, k)
                    jy_sum = 0.0
                    jz_sum = 0.0
                    k_min_off = is_fake_2d ? 0 : -1
                    n_trans = 0
                    for dk in k_min_off:0, dj in -1:0
                        jj = j + dj
                        kk = k + dk
                        for c in (2, 3)
                            bm2 = arr_Bin[i - 2, jj, kk, c]
                            bm1 = arr_Bin[i - 1, jj, kk, c]
                            b0 = arr_Bin[i, jj, kk, c]
                            bp1 = arr_Bin[i + 1, jj, kk, c]
                            sL = muscl_slope(lim_type, bm1 - bm2, b0 - bm1)
                            sR = muscl_slope(lim_type, b0 - bm1, bp1 - b0)
                            jmp = (b0 - 0.5 * sR) - (bm1 + 0.5 * sL)
                            if c == 2
                                jy_sum += jmp
                            else
                                jz_sum += jmp
                            end
                        end
                        n_trans += 1
                    end
                    inv_nt = 1.0 / n_trans
                    ey -= half_ax * (jz_sum * inv_nt)
                    ez += half_ax * (jy_sum * inv_nt)
                end

                # Y-direction jump across node j (between j-1 and j)
                if upwind_dirs[2]
                    a_y = cfg.upwind_fixed_speed > 0.0 ? cfg.upwind_fixed_speed :
                        (abs(uey) + c_fast + cfg.upwind_whistler_coef * 0.25 * b_abs * inv_rho_eff * inv_dx[2])
                    half_ay = 0.5 * a_y
                    jx_sum = 0.0
                    jz_sum = 0.0
                    k_min_off = is_fake_2d ? 0 : -1
                    n_trans = 0
                    for dk in k_min_off:0, di in -1:0
                        ii = i + di
                        kk = k + dk
                        for c in (1, 3)
                            bm2 = arr_Bin[ii, j - 2, kk, c]
                            bm1 = arr_Bin[ii, j - 1, kk, c]
                            b0 = arr_Bin[ii, j, kk, c]
                            bp1 = arr_Bin[ii, j + 1, kk, c]
                            sL = muscl_slope(lim_type, bm1 - bm2, b0 - bm1)
                            sR = muscl_slope(lim_type, b0 - bm1, bp1 - b0)
                            jmp = (b0 - 0.5 * sR) - (bm1 + 0.5 * sL)
                            if c == 1
                                jx_sum += jmp
                            else
                                jz_sum += jmp
                            end
                        end
                        n_trans += 1
                    end
                    inv_nt = 1.0 / n_trans
                    ex += half_ay * (jz_sum * inv_nt)
                    ez -= half_ay * (jx_sum * inv_nt)
                end
            end

            arr_E[i, j, k, 1] = ex
            arr_E[i, j, k, 2] = ey
            arr_E[i, j, k, 3] = ez
        end
    end

    # 4. Hyper-resistivity: E -= (eta_hyper / 4π) * curl(∇²B)
    if cfg.eta_hyper > 0.0
        lap_B = sim.center_lap_B[lev + 1]
        hyp_E = sim.node_hyper_E[lev + 1]
        lap_center_to_center!(B_in, lap_B, inv_dx; is_fake_2d = is_fake_2d)
        AMReX.fill_boundary!(lap_B, geom)
        apply_fake2d_k_clamp!(lap_B, is_fake_2d)

        curl_center_to_node!(lap_B, hyp_E, inv_dx; is_fake_2d = is_fake_2d)
        AMReX.fill_boundary!(hyp_E, geom)
        f_global = cfg.eta_hyper * invFourPI
        AMReX.saxpy!(E_out, -f_global, hyp_E, 0, 0, 3, 0)
    end

    apply_node_E_bc!(grid, lev, E_out, sim.field_bc)
    return nothing
end

"""
    faraday_stage_rhs!(sim::HybridSimulation, B_in::Vector{AMReX.JlMultiFab}, stage_idx::Int,
                       hstep::Float64, include_ambi::Bool)

Assemble `node_E_stage` from `B_in` on all levels and compute `k_stages[lev+1][stage_idx] = curl(node_E_stage)`.
"""
function faraday_stage_rhs!(
        sim::HybridSimulation, B_in::AbstractVector{<:AMReX.JlMultiFab},
        stage_idx::Int, hstep::Float64, include_ambi::Bool
    )
    grid = sim.grid
    nlev = n_levels(grid)
    for lev in 0:(nlev - 1)
        assemble_ohm_E!(sim, B_in[lev + 1], sim.node_E_stage[lev + 1], lev, hstep, include_ambi)
    end
    for lev in 0:(nlev - 1)
        curl_node_to_center!(
            sim.node_E_stage[lev + 1],
            sim.k_stages[lev + 1][stage_idx],
            inv_cell_size(grid, lev);
            is_fake_2d = grid.is_fake_2d
        )
    end
    return nothing
end

"""
    update_B_hybrid!(sim::HybridSimulation, dt::Float64)

Advance cell-centered `center_B` over `[t^n, t^{n+1}]` using subcycled RK4 or SSPRK3
Faraday integration `dB/dt = -curl(E_Ohm(B))`, update `node_B`, and assemble `node_E`.
"""
function update_B_hybrid!(sim::HybridSimulation, dt::Float64)
    if dt <= 0.0
        return nothing
    end
    grid = sim.grid
    cfg = sim.solver_cfg
    nlev = n_levels(grid)
    n_sub = max(1, cfg.n_subcycle)
    sub_dt = dt / n_sub
    inv_sub = 1.0 / n_sub
    use_pc = cfg.use_predictor_corrector
    ambi_in_stages = cfg.electron_temperature > 0.0

    for lev in 0:(nlev - 1)
        apply_center_B_bc!(grid, lev, sim.center_B[lev + 1], sim.field_bc; time = sim.time)
    end

    compute_ambipolar_E!(sim)

    for sub in 0:(n_sub - 1)
        g = sub * inv_sub
        t_sub = sim.time + sub * sub_dt
        h_start = use_pc ? g : 0.5
        h_half = use_pc ? (g + 0.5 * inv_sub) : 0.5
        h_end = use_pc ? (g + inv_sub) : 0.5

        if cfg.use_rk4
            c_stage = (0.5, 0.5, 1.0)
            h_stage = (h_start, h_half, h_half, h_end)

            for s in 1:3
                B_src = s == 1 ? sim.center_B : sim.center_B_stage
                faraday_stage_rhs!(sim, B_src, s, h_stage[s], ambi_in_stages)
                t_st = t_sub + c_stage[s] * sub_dt
                for lev in 0:(nlev - 1)
                    AMReX.lincomb!(
                        sim.center_B_stage[lev + 1],
                        1.0, sim.center_B[lev + 1], 0,
                        -c_stage[s] * sub_dt, sim.k_stages[lev + 1][s], 0,
                        0, 3, 0
                    )
                    apply_center_B_bc!(grid, lev, sim.center_B_stage[lev + 1], sim.field_bc; time = t_st)
                end
            end

            # Stage 4 and final RK4 combination
            faraday_stage_rhs!(sim, sim.center_B_stage, 4, h_stage[4], ambi_in_stages)
            dt_sixth = -sub_dt / 6.0
            dt_third = -sub_dt / 3.0
            t_end = t_sub + sub_dt
            for lev in 0:(nlev - 1)
                cB = sim.center_B[lev + 1]
                ks = sim.k_stages[lev + 1]
                AMReX.saxpy!(cB, dt_sixth, ks[1], 0, 0, 3, 0)
                AMReX.saxpy!(cB, dt_third, ks[2], 0, 0, 3, 0)
                AMReX.saxpy!(cB, dt_third, ks[3], 0, 0, 3, 0)
                AMReX.saxpy!(cB, dt_sixth, ks[4], 0, 0, 3, 0)
                apply_center_B_bc!(grid, lev, cB, sim.field_bc; time = t_end)
            end
        else
            # 3-stage Shu-Osher SSPRK3
            for lev in 0:(nlev - 1)
                AMReX.copy!(sim.center_B_start[lev + 1], sim.center_B[lev + 1], 0, 0, 3, Int(AMReX.n_grow(sim.center_B[lev + 1])))
            end

            # Stage 1: B1 = B_n - sub_dt * curl(E(B_n))
            faraday_stage_rhs!(sim, sim.center_B, 1, h_start, ambi_in_stages)
            for lev in 0:(nlev - 1)
                AMReX.lincomb!(
                    sim.center_B_stage[lev + 1],
                    1.0, sim.center_B[lev + 1], 0,
                    -sub_dt, sim.k_stages[lev + 1][1], 0,
                    0, 3, 0
                )
                apply_center_B_bc!(grid, lev, sim.center_B_stage[lev + 1], sim.field_bc; time = (t_sub + sub_dt))
            end

            # Stage 2: B2 = 3/4 B_n + 1/4 (B1 - sub_dt * curl(E(B1)))
            faraday_stage_rhs!(sim, sim.center_B_stage, 2, h_end, ambi_in_stages)
            for lev in 0:(nlev - 1)
                AMReX.lincomb!(
                    sim.center_B_stage[lev + 1],
                    0.25, sim.center_B_stage[lev + 1], 0,
                    0.75, sim.center_B_start[lev + 1], 0,
                    0, 3, 0
                )
                AMReX.saxpy!(sim.center_B_stage[lev + 1], -0.25 * sub_dt, sim.k_stages[lev + 1][2], 0, 0, 3, 0)
                apply_center_B_bc!(grid, lev, sim.center_B_stage[lev + 1], sim.field_bc; time = (t_sub + 0.5 * sub_dt))
            end

            # Stage 3: B^{n+1} = 1/3 B_n + 2/3 (B2 - sub_dt * curl(E(B2)))
            faraday_stage_rhs!(sim, sim.center_B_stage, 3, h_half, ambi_in_stages)
            for lev in 0:(nlev - 1)
                AMReX.lincomb!(
                    sim.center_B[lev + 1],
                    2.0 / 3.0, sim.center_B_stage[lev + 1], 0,
                    1.0 / 3.0, sim.center_B_start[lev + 1], 0,
                    0, 3, 0
                )
                AMReX.saxpy!(sim.center_B[lev + 1], (-2.0 / 3.0) * sub_dt, sim.k_stages[lev + 1][3], 0, 0, 3, 0)
                apply_center_B_bc!(grid, lev, sim.center_B[lev + 1], sim.field_bc; time = (t_sub + sub_dt))
            end
        end
    end

    # Sync node_B and assemble E^{n+1}
    for lev in 0:(nlev - 1)
        average_center_to_node!(sim.center_B[lev + 1], sim.node_B[lev + 1]; is_fake_2d = grid.is_fake_2d)
        apply_node_B_bc!(grid, lev, sim.node_B[lev + 1], sim.field_bc; b0 = sim.b0)
        assemble_ohm_E!(sim, sim.center_B[lev + 1], sim.node_E[lev + 1], lev, 1.0, true)

        if cfg.smooth_E && cfg.n_smooth_E > 0
            geom = geometry(grid, lev)
            for ic in 1:cfg.n_smooth_E
                smooth_multifab!(
                    sim.node_E[lev + 1], sim.node_E_stage[lev + 1], geom;
                    di = (ic % 2 + 1), coef = 0.5, is_fake_2d = grid.is_fake_2d, ndim = grid.ndim
                )
            end
            apply_node_E_bc!(grid, lev, sim.node_E[lev + 1], sim.field_bc)
        end
    end
    return nothing
end

"""
    step_hybrid!(sim::HybridSimulation, dt::Float64)

Execute a complete Hybrid-PIC timestep of size `dt` (supporting both standard leapfrog
and predictor-corrector time integration).
"""
function step_hybrid!(sim::HybridSimulation, dt::Float64)
    @timeit sim.timer "step_hybrid!" begin
        grid = sim.grid
        cfg = sim.solver_cfg
        nlev = n_levels(grid)

        if !cfg.use_predictor_corrector
            # Standard Leapfrog Hybrid-PIC step:
            # 1. Push particles (v^{n-1/2} -> v^{n+1/2}, x^n -> x^{n+1}) using E^n, B^n
            @timeit sim.timer "push_particles!" begin
                for sp in sim.species
                    push_particles!(sp, grid, sim.node_E, lorentz_node_B(sim), dt; push_stage = 0, pbc = sim.part_bc)
                end
            end

            # 2. Save J^{n-1/2} moments to prev and deposit fresh J^{n+1/2} moments at x^{n+1}
            @timeit sim.timer "sum_all_species_moments!" begin
                save_current_moments_to_prev!(sim)
                sum_all_species_moments!(sim)
            end

            # 3. Subcycle Faraday's law B^n -> B^{n+1} and assemble E^{n+1}
            @timeit sim.timer "update_B_hybrid!" begin
                update_B_hybrid!(sim, dt)
            end
        else
            # Predictor-Corrector Hybrid-PIC step:
            # 1. Save particle state at t^n and B^n
            for sp in sim.species
                save_particles_for_pc!(sp, grid)
            end
            for lev in 0:(nlev - 1)
                AMReX.copy!(sim.center_B_star[lev + 1], sim.center_B[lev + 1], 0, 0, 3, Int(AMReX.n_grow(sim.center_B[lev + 1])))
            end
            save_current_moments_to_prev!(sim)

            # 2. Predictor particle push with (E^n, B^n)
            @timeit sim.timer "push_particles!" begin
                for sp in sim.species
                    push_particles!(sp, grid, sim.node_E, lorentz_node_B(sim), dt; push_stage = 1, pbc = sim.part_bc)
                end
            end
            @timeit sim.timer "sum_all_species_moments!" begin
                sum_all_species_moments!(sim)
            end

            # 3. Predictor field advance B^n -> B^*_{n+1} and E^*_{n+1}
            @timeit sim.timer "update_B_hybrid!" begin
                update_B_hybrid!(sim, dt)
            end

            # 4. Form midpoint fields E^{n+1/2} = 0.5*(E^n + E^*_{n+1}), B^{n+1/2} = 0.5*(B^n + B^*_{n+1})
            for lev in 0:(nlev - 1)
                # Restore center_B to B^n while keeping B^*_{n+1} in center_B_stage
                AMReX.copy!(sim.center_B_stage[lev + 1], sim.center_B[lev + 1], 0, 0, 3, Int(AMReX.n_grow(sim.center_B[lev + 1])))
                AMReX.lincomb!(
                    sim.center_B[lev + 1],
                    0.5, sim.center_B_star[lev + 1], 0,
                    0.5, sim.center_B_stage[lev + 1], 0,
                    0, 3, Int(AMReX.n_grow(sim.center_B[lev + 1]))
                )
                average_center_to_node!(sim.center_B[lev + 1], sim.node_B[lev + 1]; is_fake_2d = grid.is_fake_2d)
                apply_node_B_bc!(grid, lev, sim.node_B[lev + 1], sim.field_bc; b0 = sim.b0)
            end

            # 5. Restore particles to t^n and execute corrector push with midpoint fields
            @timeit sim.timer "push_particles!" begin
                for sp in sim.species
                    restore_particles_from_pc!(sp, grid)
                    push_particles!(sp, grid, sim.node_E, lorentz_node_B(sim), dt; push_stage = 1, pbc = sim.part_bc)
                end
            end
            @timeit sim.timer "sum_all_species_moments!" begin
                sum_all_species_moments!(sim)
            end

            # 6. Restore B^n and execute final Faraday advance B^n -> B^{n+1}
            for lev in 0:(nlev - 1)
                AMReX.copy!(sim.center_B[lev + 1], sim.center_B_star[lev + 1], 0, 0, 3, Int(AMReX.n_grow(sim.center_B[lev + 1])))
            end
            @timeit sim.timer "update_B_hybrid!" begin
                update_B_hybrid!(sim, dt)
            end
        end

        sim.time += dt
        sim.step += 1
    end
    return nothing
end

"""
    calc_B_energy(grid::FLEKSGrid, center_B::Vector{AMReX.JlMultiFab}) -> Float64

Compute total magnetic field energy `∫ B² / (8π) dV` over all unrefined cells.
"""
function calc_B_energy(grid::FLEKSGrid, center_B::AbstractVector{<:AMReX.JlMultiFab})::Float64
    total = 0.0
    nlev = n_levels(grid)
    for lev in 0:(nlev - 1)
        vol = cell_volume(grid, lev)
        cs = grid.cell_status[lev + 1]
        cB = center_B[lev + 1]
        sum_lev = 0.0
        AMReX.each_fab(cB) do mfi, vbx, arr
            st_arr = AMReX.iarray4(cs, mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for k in rz, j in ry, i in rx
                if !Bit.is_refined(st_arr[i, j, k, 1])
                    sum_lev += arr[i, j, k, 1]^2 + arr[i, j, k, 2]^2 + arr[i, j, k, 3]^2
                end
            end
        end
        total += sum_lev * vol * 0.5 * invFourPI
    end
    return AMReX.parallel_reduce_sum(total)
end

"""
    calc_E_energy(grid::FLEKSGrid, node_E::Vector{AMReX.JlMultiFab}) -> Float64

Compute total electric field energy `∫ E² / (8π) dV` matching `Pic::calc_E_field_energy`.
"""
function calc_E_energy(grid::FLEKSGrid, node_E::AbstractVector{<:AMReX.JlMultiFab})::Float64
    total = 0.0
    nlev = n_levels(grid)
    avg_w = grid.is_fake_2d ? 0.25 : 0.125
    k_off = grid.is_fake_2d ? 0 : 1

    for lev in 0:(nlev - 1)
        vol = cell_volume(grid, lev)
        cs = grid.cell_status[lev + 1]
        nE = node_E[lev + 1]
        sum_lev = 0.0
        AMReX.each_fab(cs) do mfi, vbx, st_arr
            arr = AMReX.array4(nE, mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for k in rz, j in ry, i in rx
                if !Bit.is_refined(st_arr[i, j, k, 1])
                    for dk in 0:k_off, dj in 0:1, di in 0:1
                        ii = i + di
                        jj = j + dj
                        kk = k + dk
                        sum_lev += arr[ii, jj, kk, 1]^2 + arr[ii, jj, kk, 2]^2 + arr[ii, jj, kk, 3]^2
                    end
                end
            end
        end
        total += sum_lev * 0.5 * avg_w * vol * invFourPI
    end
    return AMReX.parallel_reduce_sum(total)
end

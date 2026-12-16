# Hybrid-PIC Solver: Generalized Ohm's Law, RK4/SSPRK3 Faraday Advance & Subcycling

const fourPI = 4.0 * π
const invFourPI = 1.0 / (4.0 * π)

"""
    HybridSimulation(grid::PICGrid, species_cfgs::Vector{SpeciesConfig};
                     solver_cfg=HybridSolverConfig(), field_bc=FieldBCConfig(), part_bc=ParticleBCConfig())

Self-contained Hybrid-PIC simulation state holding kinetic ion species (`PicParticles`),
staggered cell-centered magnetic field `center_B`, node-centered `node_B`, `node_E`, `node_J`,
electron pressure `center_Pe`, species/total 14-component moment `MultiFab`s, preallocated
RK4/SSPRK3 sub-cycling buffers, and a `TimerOutput` profiler.
"""
mutable struct HybridSimulation <: AbstractTimedObject
    const grid::PICGrid
    const solver_cfg::HybridSolverConfig
    const field_bc::FieldBCConfig
    const part_bc::ParticleBCConfig
    const units::AbstractUnitSystem
    b0::Union{Nothing, IntrinsicB0Fields}
    const species::Vector{PicParticles}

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
    node_E_star::Vector{AMReX.JlMultiFabAllocated}
    node_E_stage::Vector{AMReX.JlMultiFabAllocated}
    node_B_stage::Vector{AMReX.JlMultiFabAllocated}
    k_stages::Vector{Vector{AMReX.JlMultiFabAllocated}}
    center_lap_B::Vector{AMReX.JlMultiFabAllocated}
    node_hyper_E::Vector{AMReX.JlMultiFabAllocated}
    smooth_scratch::Vector{AMReX.JlMultiFabAllocated}
    center_hyp_phi::Vector{AMReX.JlMultiFabAllocated}
    center_div_B::Vector{AMReX.JlMultiFabAllocated}
    node_eta_map::Vector{AMReX.JlMultiFabAllocated}
    node_eta_hyper_map::Vector{AMReX.JlMultiFabAllocated}
    node_ue::Vector{AMReX.JlMultiFabAllocated}
    center_Pe_Te::Vector{AMReX.JlMultiFabAllocated}
    center_Pe_rho::Vector{AMReX.JlMultiFabAllocated}

    # Moments: species[1..S] and total (S+1)
    node_plasma::Vector{Vector{AMReX.JlMultiFabAllocated}}
    node_plasma_prev::Vector{Vector{AMReX.JlMultiFabAllocated}}
    const species_energy::Vector{Float64}
    total_plasma_energy::Float64

    time::Float64
    step::Int
    ionosphere::Any
    inflow_cfg::Union{Nothing, InflowBCConfig}
    disc_bc::Union{Nothing, DiscontinuityBC}
    wave_bc::Union{Nothing, WaveBoundaryManager}
    const has_inflow_injection::Bool
    const has_open_injection::Bool
    const bc_rng::MersenneTwister
    const bc_rng_backup::MersenneTwister
    const body_reservoir::Union{Nothing, BodyReservoirConfig}
    const timer::TimerOutput
end

function _add_regional_dissipation_mf!(
        eta_mf::Union{Nothing, AMReX.JlMultiFab},
        etah_mf::Union{Nothing, AMReX.JlMultiFab},
        plo::NTuple{3, Float64}, dx::NTuple{3, Float64}, is_fake_2d::Bool,
        shape::S, eta::Float64, eta_hyper::Float64,
    ) where {S}
    ref_mf = eta_mf !== nothing ? eta_mf : etah_mf
    ref_mf === nothing && return nothing
    AMReX.each_fab(ref_mf) do mfi, _, _
        arr_eta = eta_mf === nothing ? nothing : AMReX.array4(eta_mf, mfi)
        arr_etah = etah_mf === nothing ? nothing : AMReX.array4(etah_mf, mfi)
        frx, fry, frz = axes(arr_eta !== nothing ? arr_eta : arr_etah)[1:3]
        @inbounds for k in frz, j in fry, i in frx
            xn = plo[1] + i * dx[1]
            yn = plo[2] + j * dx[2]
            zn = is_fake_2d ? 0.0 : (plo[3] + k * dx[3])
            if contains_point(shape, xn, yn, zn)
                arr_eta !== nothing && (arr_eta[i, j, k, 1] += eta)
                arr_etah !== nothing && (arr_etah[i, j, k, 1] += eta_hyper)
            end
        end
    end
    return nothing
end

function _populate_regional_dissipation!(
        node_eta_map::Vector{AMReX.JlMultiFabAllocated},
        node_eta_hyper_map::Vector{AMReX.JlMultiFabAllocated},
        grid::PICGrid,
        regional_dissipation::Vector{RegionalDissipation},
    )
    grid.is_gpu && return _gpu_populate_regional_dissipation!(node_eta_map, node_eta_hyper_map, grid, regional_dissipation)
    isempty(regional_dissipation) && return nothing
    has_eta = !isempty(node_eta_map)
    has_etah = !isempty(node_eta_hyper_map)
    (has_eta || has_etah) || return nothing
    for lev in 0:(n_levels(grid) - 1)
        plo = prob_lo(grid, lev)
        dx = cell_size(grid, lev)
        eta_mf = has_eta ? node_eta_map[lev + 1] : nothing
        etah_mf = has_etah ? node_eta_hyper_map[lev + 1] : nothing
        for rd in regional_dissipation
            _add_regional_dissipation_mf!(
                eta_mf, etah_mf, plo, dx, grid.is_fake_2d,
                rd.shape, rd.eta, rd.eta_hyper,
            )
        end
    end
    return nothing
end

function _make_bc_rng(bc_rng::Union{Nothing, AbstractRNG})::MersenneTwister
    if bc_rng === nothing
        return MersenneTwister(0x005f_bc10 + UInt64(AMReX.mpi_rank()))
    elseif bc_rng isa MersenneTwister
        return bc_rng
    else
        return MersenneTwister(rand(bc_rng, UInt64))
    end
end

function _allocate_hybrid_field_arrays(grid::PICGrid, nspec::Int, cfg::HybridSolverConfig)
    nlev = n_levels(grid)
    empty_mfs() = AMReX.JlMultiFabAllocated[]

    has_reg_eta = any(rd -> rd.eta > 0.0, cfg.regional_dissipation)
    has_reg_hyper = any(rd -> rd.eta_hyper > 0.0, cfg.regional_dissipation)
    has_hyper = cfg.eta_hyper > 0.0 || has_reg_hyper
    has_pe_eq = cfg.use_electron_pressure_eq
    has_divb = cfg.use_hyperbolic_divB_cleaning
    has_smooth = (cfg.smooth_moments && cfg.n_smooth_moments > 0) || (cfg.smooth_E && cfg.n_smooth_E > 0)

    center_B = [allocate_cell_mf(grid, l, 3) for l in 0:(nlev - 1)]
    node_B = [allocate_node_mf(grid, l, 3) for l in 0:(nlev - 1)]
    node_E = [allocate_node_mf(grid, l, 3) for l in 0:(nlev - 1)]
    node_J = [allocate_node_mf(grid, l, 3) for l in 0:(nlev - 1)]
    node_E_ambi = [allocate_node_mf(grid, l, 3) for l in 0:(nlev - 1)]
    center_Pe = [allocate_cell_mf(grid, l, 1) for l in 0:(nlev - 1)]
    center_Pe_state = has_pe_eq ? [allocate_cell_mf(grid, l, 1) for l in 0:(nlev - 1)] : empty_mfs()
    node_rho_temp = [allocate_node_mf(grid, l, 1) for l in 0:(nlev - 1)]

    center_B_stage = [allocate_cell_mf(grid, l, 3) for l in 0:(nlev - 1)]
    center_B_start = cfg.use_rk4 ? empty_mfs() : [allocate_cell_mf(grid, l, 3) for l in 0:(nlev - 1)]
    center_B_star = cfg.use_predictor_corrector ? [allocate_cell_mf(grid, l, 3) for l in 0:(nlev - 1)] : empty_mfs()
    node_E_star = cfg.use_predictor_corrector ? [allocate_node_mf(grid, l, 3) for l in 0:(nlev - 1)] : empty_mfs()
    node_E_stage = [allocate_node_mf(grid, l, 3) for l in 0:(nlev - 1)]
    node_B_stage = [allocate_node_mf(grid, l, 3) for l in 0:(nlev - 1)]
    k_stages = cfg.use_rk4 ?
        [AMReX.JlMultiFabAllocated[allocate_cell_mf(grid, l, 3) for _ in 1:4] for l in 0:(nlev - 1)] :
        [AMReX.JlMultiFabAllocated[allocate_cell_mf(grid, l, 3)] for l in 0:(nlev - 1)]
    center_lap_B = has_hyper ? [allocate_cell_mf(grid, l, 3) for l in 0:(nlev - 1)] : empty_mfs()
    node_hyper_E = has_hyper ? [allocate_node_mf(grid, l, 3) for l in 0:(nlev - 1)] : empty_mfs()
    smooth_scratch = has_smooth ? [allocate_node_mf(grid, l, nMoments) for l in 0:(nlev - 1)] : empty_mfs()
    center_hyp_phi = has_divb ? [allocate_cell_mf(grid, l, 1) for l in 0:(nlev - 1)] : empty_mfs()
    center_div_B = has_divb ? [allocate_cell_mf(grid, l, 1) for l in 0:(nlev - 1)] : empty_mfs()
    node_eta_map = has_reg_eta ?
        [allocate_node_mf(grid, l, 1; init_val = cfg.eta_resistivity) for l in 0:(nlev - 1)] :
        empty_mfs()
    node_eta_hyper_map = has_reg_hyper ?
        [allocate_node_mf(grid, l, 1; init_val = cfg.eta_hyper) for l in 0:(nlev - 1)] :
        empty_mfs()
    node_ue = has_pe_eq ? [allocate_node_mf(grid, l, 3) for l in 0:(nlev - 1)] : empty_mfs()
    center_Pe_Te = has_pe_eq ? [allocate_cell_mf(grid, l, 1) for l in 0:(nlev - 1)] : empty_mfs()
    center_Pe_rho = has_pe_eq ? [allocate_cell_mf(grid, l, 1) for l in 0:(nlev - 1)] : empty_mfs()

    _populate_regional_dissipation!(node_eta_map, node_eta_hyper_map, grid, cfg.regional_dissipation)

    node_plasma = [
        [allocate_node_mf(grid, l, nMoments) for l in 0:(nlev - 1)]
            for _ in 1:(nspec + 1)
    ]
    node_plasma_prev = Vector{Vector{AMReX.JlMultiFabAllocated}}(undef, nspec + 1)
    for s in 1:nspec
        node_plasma_prev[s] = empty_mfs()
    end
    node_plasma_prev[nspec + 1] = [allocate_node_mf(grid, l, nHybridMomentsComps) for l in 0:(nlev - 1)]

    return (;
        center_B, node_B, node_E, node_J, node_E_ambi,
        center_Pe, center_Pe_state, node_rho_temp,
        center_B_stage, center_B_start, center_B_star, node_E_star,
        node_E_stage, node_B_stage, k_stages,
        center_lap_B, node_hyper_E, smooth_scratch,
        center_hyp_phi, center_div_B, node_eta_map, node_eta_hyper_map,
        node_ue, center_Pe_Te, center_Pe_rho,
        node_plasma, node_plasma_prev,
    )
end

function HybridSimulation(
        grid::PICGrid,
        species_cfgs::Vector{SpeciesConfig};
        solver_cfg::HybridSolverConfig = HybridSolverConfig(),
        field_bc::FieldBCConfig = FieldBCConfig(),
        part_bc::ParticleBCConfig = ParticleBCConfig(),
        units::AbstractUnitSystem = NormalizedUnits(),
        intrinsic_field::Union{Nothing, AbstractMagneticField} = nothing,
        ionosphere = nothing,
        inflow_cfg::Union{Nothing, InflowBCConfig} = nothing,
        disc_bc = nothing,
        wave_bc::Union{Nothing, WaveBoundaryManager} = nothing,
        bc_rng::Union{Nothing, AbstractRNG} = nothing,
        body_reservoir::Union{Nothing, BodyReservoirConfig} = nothing,
    )
    _is_sheath_body_pbc(part_bc) && throw(
        ArgumentError("HybridSimulation uses fluid massless electrons and does not support kinetic electron logical sheath body BCs.")
    )
    bmode_eff = field_bc.body_mode != BODY_NONE ? field_bc.body_mode : grid.config.body_field_bc
    bmode_eff == BODY_IONOSPHERE && _require_spherical_body(grid, "BODY_IONOSPHERE")
    (1 <= solver_cfg.shape_order <= 3) || throw(
        ArgumentError("HybridSolverConfig: shape_order must be 1, 2, or 3 (got $(solver_cfg.shape_order))")
    )
    grid.config.n_ghost >= solver_cfg.shape_order || throw(
        ArgumentError("GridConfig: n_ghost ($(grid.config.n_ghost)) must be >= shape_order ($(solver_cfg.shape_order))")
    )
    disc_resolved = _resolve_disc_bc(units, disc_bc, grid, species_cfgs, solver_cfg, field_bc)
    if disc_resolved !== nothing && !_has_inflow_field_bc(field_bc, grid.is_fake_2d) && !_has_inflow_pbc(part_bc, grid.is_fake_2d)
        @warn "HybridSimulation: `disc_bc` was provided without any `BC_INFLOW` or `PBC_INFLOW` boundary face."
    end
    has_inflow_inj = (disc_resolved !== nothing || inflow_cfg !== nothing) && _has_inflow_pbc(part_bc, grid.is_fake_2d)
    has_open_inj = _has_open_pbc(part_bc, grid.is_fake_2d)
    rng_main = _make_bc_rng(bc_rng)
    rng_bak = copy(rng_main)

    nspec = length(species_cfgs)
    species = [PicParticles(grid, species_cfgs[s], s) for s in 1:nspec]
    f = _allocate_hybrid_field_arrays(grid, nspec, solver_cfg)

    return HybridSimulation(
        grid, solver_cfg, field_bc, part_bc, units,
        intrinsic_field === nothing ? nothing : IntrinsicB0Fields(grid, intrinsic_field), species,
        f.center_B, f.node_B, f.node_E, f.node_J, f.node_E_ambi,
        f.center_Pe, f.center_Pe_state, f.node_rho_temp,
        f.center_B_stage, f.center_B_start, f.center_B_star, f.node_E_star,
        f.node_E_stage, f.node_B_stage, f.k_stages,
        f.center_lap_B, f.node_hyper_E, f.smooth_scratch,
        f.center_hyp_phi, f.center_div_B, f.node_eta_map, f.node_eta_hyper_map,
        f.node_ue, f.center_Pe_Te, f.center_Pe_rho,
        f.node_plasma, f.node_plasma_prev,
        zeros(Float64, nspec), 0.0, 0.0, 0,
        ionosphere,
        inflow_cfg, disc_resolved, wave_bc, has_inflow_inj, has_open_inj, rng_main, rng_bak,
        body_reservoir,
        TimerOutput("LingXiaoPIC Hybrid-PIC")
    )
end

@inline function _apply_sim_node_E_bc!(
        sim::HybridSimulation, lev::Int, node_E::AMReX.JlMultiFab;
        time::Float64 = sim.time, clamp_lev_boundary::Bool = true,
    )
    if sim.ionosphere === nothing
        _apply_node_E_bc_no_iono!(
            sim.grid, lev, node_E, sim.field_bc, time, sim.wave_bc, sim.disc_bc,
            clamp_lev_boundary, false, true,
        )
    else
        apply_node_E_bc!(
            sim.grid, lev, node_E, sim.field_bc;
            time = time, wave_bc = sim.wave_bc, disc_bc = sim.disc_bc,
            clamp_lev_boundary = clamp_lev_boundary, ionosphere = sim.ionosphere, b0 = sim.b0,
            is_hybrid = true,
        )
    end
    return nothing
end

"""
    reallocate_fields!(sim::HybridSimulation) -> HybridSimulation

Reallocate all per-level `MultiFab` field, scratch, dissipation-map, moment, and optional
intrinsic `b0` buffers on `sim` to match the current `sim.grid` AMR hierarchy.
"""
function LingXiaoBase.reallocate_fields!(sim::HybridSimulation)
    grid = sim.grid
    nspec = length(sim.species)
    f = _allocate_hybrid_field_arrays(grid, nspec, sim.solver_cfg)

    sim.center_B = f.center_B
    sim.node_B = f.node_B
    sim.node_E = f.node_E
    sim.node_J = f.node_J
    sim.node_E_ambi = f.node_E_ambi
    sim.center_Pe = f.center_Pe
    sim.center_Pe_state = f.center_Pe_state
    sim.node_rho_temp = f.node_rho_temp

    sim.center_B_stage = f.center_B_stage
    sim.center_B_start = f.center_B_start
    sim.center_B_star = f.center_B_star
    sim.node_E_star = f.node_E_star
    sim.node_E_stage = f.node_E_stage
    sim.node_B_stage = f.node_B_stage
    sim.k_stages = f.k_stages
    sim.center_lap_B = f.center_lap_B
    sim.node_hyper_E = f.node_hyper_E
    sim.smooth_scratch = f.smooth_scratch
    sim.center_hyp_phi = f.center_hyp_phi
    sim.center_div_B = f.center_div_B
    sim.node_eta_map = f.node_eta_map
    sim.node_eta_hyper_map = f.node_eta_hyper_map
    sim.node_ue = f.node_ue
    sim.center_Pe_Te = f.center_Pe_Te
    sim.center_Pe_rho = f.center_Pe_rho

    sim.node_plasma = f.node_plasma
    sim.node_plasma_prev = f.node_plasma_prev
    if sim.b0 !== nothing
        sim.b0 = IntrinsicB0Fields(grid, sim.b0.field)
    end
    return sim
end

"""
    polytropic_closure(rho, p0, inv_rho0, gamma, Te)

Evaluate electron pressure `Pe` from density `rho` matching `PicHybrid.cpp`.
"""
@inline function polytropic_closure(
        rho::T, p0::T, inv_rho0::T, gamma::T, Te::T,
    )::T where {T <: AbstractFloat}
    z0 = zero(T)
    o1 = one(T)
    if rho <= z0
        return z0
    elseif abs(gamma - o1) <= T(1.0e-6) || inv_rho0 <= z0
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
        B_fn::FB = nothing,
        E_fn::FE = nothing,
    ) where {FB, FE}
    b_init = if B_fn !== nothing
        B_fn
    elseif sim.disc_bc !== nothing
        b1 = sim.disc_bc.b1
        (x, y, z) -> b1
    else
        throw(ArgumentError("init_hybrid_fields!: provide `B_fn` or configure `disc_bc` on HybridSimulation"))
    end
    sim.grid.is_gpu && return _gpu_init_hybrid_fields!(sim, b_init, E_fn)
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
                bx, by, bz = b_init(xc, yc, zc)
                arr[i, j, k, 1] = bx
                arr[i, j, k, 2] = by
                arr[i, j, k, 3] = bz
            end
        end
        _apply_sim_center_B_bc!(sim, lev, cB; time = sim.time)
        average_center_to_node!(cB, sim.node_B[lev + 1]; is_fake_2d = grid.is_fake_2d)
        _apply_sim_node_B_bc!(sim, lev, sim.node_B[lev + 1]; time = sim.time)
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
            _apply_sim_node_E_bc!(sim, lev, nE; time = sim.time)
        else
            assemble_ohm_E!(sim, sim.center_B[lev + 1], sim.node_E[lev + 1], lev, 0.0, true; time = sim.time)
        end
    end
    return nothing
end

"""
    sum_all_species_moments!(sim::HybridSimulation)

Deposit moments for all species and accumulate into `sim.node_plasma[end]`.
"""
function sum_all_species_moments!(sim::HybridSimulation)
    if sim.grid.is_gpu && !_IN_GPU_STREAM[]
        return _with_gpu_stream(sim.grid; sync_on_exit = true) do
            sum_all_species_moments!(sim)
        end
    end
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
            pbc = sim.part_bc, convert_to_fluid = true,
            shape_order = sim.solver_cfg.shape_order,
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

"""
    save_current_moments_to_prev!(sim::HybridSimulation)

Copy the current total deposited ion moments `sim.node_plasma[end]` into
`sim.node_plasma_prev[end]` across all AMR levels and refresh ghost cells.
"""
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

"""
    init_electron_pressure!(sim::HybridSimulation)

Initialize `sim.center_Pe_state` from total ion density `sim.node_plasma[end]` via
`polytropic_closure` and apply zero-gradient boundary conditions across all AMR levels.
"""
function init_electron_pressure!(sim::HybridSimulation)
    isempty(sim.center_Pe_state) && return nothing
    sim.grid.is_gpu && return _gpu_init_electron_pressure!(sim)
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
    sim.grid.is_gpu && return _gpu_compute_ambipolar_E!(sim)
    cfg = sim.solver_cfg
    grid = sim.grid
    nlev = n_levels(grid)

    if cfg.electron_temperature <= 0.0 && !cfg.use_electron_pressure_eq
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

        _apply_ambipolar_E_bc!(grid, lev, nE_ambi, sim.field_bc)
    end
    return nothing
end

"""
    assemble_ohm_E!(sim::HybridSimulation, B_in::AMReX.JlMultiFab, E_out::AMReX.JlMultiFab,
                    lev::Int, hstep::Float64, include_ambi::Bool=true; time=sim.time)

Evaluate the Generalized Ohm's Law at node centers:
`E = -u_i × B + (J × B) / rho_eff - grad(Pe) / rho_eff + eta * J + E_upwind - (eta_h / 4π) * curl(∇²B)`
matching `Pic::assemble_ohm_E` in `PicHybrid.cpp`.
"""
function assemble_ohm_E!(
        sim::HybridSimulation, B_in::AMReX.JlMultiFab, E_out::AMReX.JlMultiFab,
        lev::Int, hstep::Float64, include_ambi::Bool = true;
        time::Float64 = sim.time,
    )
    sim.grid.is_gpu && return _gpu_assemble_ohm_E!(sim, B_in, E_out, lev, hstep, include_ambi, time)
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
    _apply_sim_node_B_bc!(sim, lev, nB; time = time)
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
    has_regional_eta = !isempty(sim.node_eta_map)
    eta_mf = has_regional_eta ? sim.node_eta_map[lev + 1] : nJ
    use_hall = cfg.use_hall
    do_ambi = include_ambi && (cfg.electron_temperature > 0.0 || cfg.use_electron_pressure_eq)
    do_upwind = cfg.use_upwind
    lim_type = cfg.upwind_limiter_theta <= 0.0 ? 0 : (cfg.upwind_limiter_theta <= 1.0 ? 1 : 3)
    cs2_up = cfg.electron_temperature > 0.0 ? (cfg.electron_gamma * cfg.electron_temperature) : 0.0
    dom_nx, dom_ny, dom_nz = grid.config.n_cells
    upwind_dirs = (dom_nx > 1, dom_ny > 1, !is_fake_2d && dom_nz > 1)
    k_min_off = is_fake_2d ? 0 : -1
    inv_nt = is_fake_2d ? 0.5 : 0.25

    AMReX.each_fab(E_out) do mfi, vbx, arr_E
        arr_J = AMReX.array4(nJ, mfi)
        arr_B = AMReX.array4(nB, mfi)
        arr_Bin = AMReX.array4(B_in, mfi)
        arr_cur = AMReX.array4(mom_cur_mf, mfi)
        arr_prev = AMReX.array4(mom_prev_mf, mfi)
        arr_ambi = AMReX.array4(ambi_mf, mfi)
        arr_eta = has_regional_eta ? AMReX.array4(eta_mf, mfi) : arr_J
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

            # Resistive term: +eta(x) * J
            eta_loc = has_regional_eta ? arr_eta[i, j, k, 1] : eta
            if eta_loc > 0.0
                ex += eta_loc * jx
                ey += eta_loc * jy
                ez += eta_loc * jz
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
                    end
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
                    end
                    ex += half_ay * (jz_sum * inv_nt)
                    ez -= half_ay * (jx_sum * inv_nt)
                end

                # Z-direction jump across node k (between k-1 and k)
                if upwind_dirs[3]
                    a_z = cfg.upwind_fixed_speed > 0.0 ? cfg.upwind_fixed_speed :
                        (abs(uez) + c_fast + cfg.upwind_whistler_coef * 0.25 * b_abs * inv_rho_eff * inv_dx[3])
                    half_az = 0.5 * a_z
                    jx_sum = 0.0
                    jy_sum = 0.0
                    for dj in -1:0, di in -1:0
                        ii = i + di
                        jj = j + dj
                        for c in (1, 2)
                            bm2 = arr_Bin[ii, jj, k - 2, c]
                            bm1 = arr_Bin[ii, jj, k - 1, c]
                            b0 = arr_Bin[ii, jj, k, c]
                            bp1 = arr_Bin[ii, jj, k + 1, c]
                            sL = muscl_slope(lim_type, bm1 - bm2, b0 - bm1)
                            sR = muscl_slope(lim_type, b0 - bm1, bp1 - b0)
                            jmp = (b0 - 0.5 * sR) - (bm1 + 0.5 * sL)
                            if c == 1
                                jx_sum += jmp
                            else
                                jy_sum += jmp
                            end
                        end
                    end
                    ex -= half_az * (jy_sum * inv_nt)
                    ey += half_az * (jx_sum * inv_nt)
                end
            end

            arr_E[i, j, k, 1] = ex
            arr_E[i, j, k, 2] = ey
            arr_E[i, j, k, 3] = ez
        end
    end

    # 4. Hyper-resistivity: E -= (eta_hyper / 4π) * curl(∇²B)
    has_regional_eta_h = !isempty(sim.node_eta_hyper_map)
    if cfg.eta_hyper > 0.0 || has_regional_eta_h
        lap_B = sim.center_lap_B[lev + 1]
        hyp_E = sim.node_hyper_E[lev + 1]
        lap_center_to_center!(B_in, lap_B, inv_dx; is_fake_2d = is_fake_2d)
        AMReX.fill_boundary!(lap_B, geom)
        apply_fake2d_k_clamp!(lap_B, is_fake_2d)

        curl_center_to_node!(lap_B, hyp_E, inv_dx; is_fake_2d = is_fake_2d)
        AMReX.fill_boundary!(hyp_E, geom)
        if has_regional_eta_h
            etah_mf = sim.node_eta_hyper_map[lev + 1]
            AMReX.each_fab(E_out) do mfi, vbx, arr_E
                arr_h = AMReX.array4(hyp_E, mfi)
                arr_eh = AMReX.array4(etah_mf, mfi)
                rx, ry, rz = AMReX.bounds(vbx)
                @inbounds for k in rz, j in ry, i in rx
                    f_loc = arr_eh[i, j, k, 1] * invFourPI
                    arr_E[i, j, k, 1] -= f_loc * arr_h[i, j, k, 1]
                    arr_E[i, j, k, 2] -= f_loc * arr_h[i, j, k, 2]
                    arr_E[i, j, k, 3] -= f_loc * arr_h[i, j, k, 3]
                end
            end
        else
            f_global = cfg.eta_hyper * invFourPI
            AMReX.saxpy!(E_out, -f_global, hyp_E, 0, 0, 3, 0)
        end
    end

    _apply_sim_node_E_bc!(sim, lev, E_out; time = time)
    return nothing
end

"""
    faraday_stage_rhs!(sim::HybridSimulation, B_in::Vector{AMReX.JlMultiFab}, stage_idx::Int,
                       hstep::Float64, include_ambi::Bool)

Assemble `node_E_stage` from `B_in` on all levels and compute `k_stages[lev+1][stage_idx] = curl(node_E_stage)`.
"""
function faraday_stage_rhs!(
        sim::HybridSimulation, B_in::AbstractVector{<:AMReX.JlMultiFab},
        stage_idx::Int, hstep::Float64, include_ambi::Bool;
        boundary_pin_cb::F = nothing, t_abs::Float64 = sim.time + hstep * 0.0,
    ) where {F}
    grid = sim.grid
    nlev = n_levels(grid)
    for lev in 0:(nlev - 1)
        assemble_ohm_E!(
            sim, B_in[lev + 1], sim.node_E_stage[lev + 1], lev, hstep, include_ambi;
            time = t_abs,
        )
        if boundary_pin_cb !== nothing
            boundary_pin_cb(sim, sim.node_E_stage[lev + 1], lev, t_abs, :E)
        end
    end
    for lev in 0:(nlev - 1)
        ks = sim.k_stages[lev + 1]
        k_mf = length(ks) == 1 ? ks[1] : ks[stage_idx]
        curl_node_to_center!(
            sim.node_E_stage[lev + 1],
            k_mf,
            inv_cell_size(grid, lev);
            is_fake_2d = grid.is_fake_2d
        )
    end
    return nothing
end

"""
    update_B_hybrid!(sim::HybridSimulation, dt::Float64; boundary_pin_cb = nothing)

Advance cell-centered `center_B` over `[t^n, t^{n+1}]` using subcycled RK4 or SSPRK3
Faraday integration `dB/dt = -curl(E_Ohm(B))`, update `node_B`, and assemble `node_E`.
"""
function update_B_hybrid!(sim::HybridSimulation, dt::Float64; boundary_pin_cb::F = nothing) where {F}
    if sim.grid.is_gpu && !_IN_GPU_STREAM[]
        return _with_gpu_stream(sim.grid; sync_on_exit = true) do
            update_B_hybrid!(sim, dt; boundary_pin_cb = boundary_pin_cb)
        end
    end
    if dt <= 0.0
        return nothing
    end
    grid = sim.grid
    cfg = sim.solver_cfg
    nlev = n_levels(grid)
    n_sub = if cfg.auto_subcycle
        _, n_auto = calc_hybrid_dt_and_subcycle(sim; dt_override = dt)
        max(cfg.n_subcycle, n_auto)
    else
        max(1, cfg.n_subcycle)
    end
    sub_dt = dt / n_sub
    inv_sub = 1.0 / n_sub
    use_pc = cfg.use_predictor_corrector
    ambi_in_stages = cfg.electron_temperature > 0.0 || cfg.use_electron_pressure_eq

    for lev in 0:(nlev - 1)
        _apply_sim_center_B_bc!(sim, lev, sim.center_B[lev + 1]; time = sim.time)
        if boundary_pin_cb !== nothing
            boundary_pin_cb(sim, sim.center_B[lev + 1], lev, sim.time, :B)
        end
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
            t_e_stage = (t_sub, t_sub + 0.5 * sub_dt, t_sub + 0.5 * sub_dt, t_sub + sub_dt)

            for s in 1:3
                B_src = s == 1 ? sim.center_B : sim.center_B_stage
                faraday_stage_rhs!(
                    sim, B_src, s, h_stage[s], ambi_in_stages;
                    boundary_pin_cb = boundary_pin_cb, t_abs = t_e_stage[s],
                )
                t_st = t_sub + c_stage[s] * sub_dt
                for lev in 0:(nlev - 1)
                    AMReX.lincomb!(
                        sim.center_B_stage[lev + 1],
                        1.0, sim.center_B[lev + 1], 0,
                        -c_stage[s] * sub_dt, sim.k_stages[lev + 1][s], 0,
                        0, 3, 0
                    )
                    _apply_sim_center_B_bc!(sim, lev, sim.center_B_stage[lev + 1]; time = t_st)
                    if boundary_pin_cb !== nothing
                        boundary_pin_cb(sim, sim.center_B_stage[lev + 1], lev, t_st, :B)
                    end
                end
            end

            # Stage 4 and final RK4 combination
            faraday_stage_rhs!(
                sim, sim.center_B_stage, 4, h_stage[4], ambi_in_stages;
                boundary_pin_cb = boundary_pin_cb, t_abs = t_e_stage[4],
            )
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
                _apply_sim_center_B_bc!(sim, lev, cB; time = t_end)
                if boundary_pin_cb !== nothing
                    boundary_pin_cb(sim, cB, lev, t_end, :B)
                end
            end
        else
            # 3-stage Shu-Osher SSPRK3
            for lev in 0:(nlev - 1)
                AMReX.copy!(sim.center_B_start[lev + 1], sim.center_B[lev + 1], 0, 0, 3, Int(AMReX.n_grow(sim.center_B[lev + 1])))
            end

            # Stage 1: B1 = B_n - sub_dt * curl(E(B_n))
            faraday_stage_rhs!(
                sim, sim.center_B, 1, h_start, ambi_in_stages;
                boundary_pin_cb = boundary_pin_cb, t_abs = t_sub,
            )
            for lev in 0:(nlev - 1)
                AMReX.lincomb!(
                    sim.center_B_stage[lev + 1],
                    1.0, sim.center_B[lev + 1], 0,
                    -sub_dt, sim.k_stages[lev + 1][1], 0,
                    0, 3, 0
                )
                _apply_sim_center_B_bc!(sim, lev, sim.center_B_stage[lev + 1]; time = (t_sub + sub_dt))
                if boundary_pin_cb !== nothing
                    boundary_pin_cb(sim, sim.center_B_stage[lev + 1], lev, t_sub + sub_dt, :B)
                end
            end

            # Stage 2: B2 = 3/4 B_n + 1/4 (B1 - sub_dt * curl(E(B1)))
            faraday_stage_rhs!(
                sim, sim.center_B_stage, 1, h_end, ambi_in_stages;
                boundary_pin_cb = boundary_pin_cb, t_abs = t_sub + sub_dt,
            )
            for lev in 0:(nlev - 1)
                AMReX.lincomb!(
                    sim.center_B_stage[lev + 1],
                    0.25, sim.center_B_stage[lev + 1], 0,
                    0.75, sim.center_B_start[lev + 1], 0,
                    0, 3, 0
                )
                AMReX.saxpy!(sim.center_B_stage[lev + 1], -0.25 * sub_dt, sim.k_stages[lev + 1][1], 0, 0, 3, 0)
                _apply_sim_center_B_bc!(sim, lev, sim.center_B_stage[lev + 1]; time = (t_sub + 0.5 * sub_dt))
                if boundary_pin_cb !== nothing
                    boundary_pin_cb(sim, sim.center_B_stage[lev + 1], lev, t_sub + 0.5 * sub_dt, :B)
                end
            end

            # Stage 3: B^{n+1} = 1/3 B_n + 2/3 (B2 - sub_dt * curl(E(B2)))
            faraday_stage_rhs!(
                sim, sim.center_B_stage, 1, h_half, ambi_in_stages;
                boundary_pin_cb = boundary_pin_cb, t_abs = t_sub + 0.5 * sub_dt,
            )
            for lev in 0:(nlev - 1)
                AMReX.lincomb!(
                    sim.center_B[lev + 1],
                    2.0 / 3.0, sim.center_B_stage[lev + 1], 0,
                    1.0 / 3.0, sim.center_B_start[lev + 1], 0,
                    0, 3, 0
                )
                AMReX.saxpy!(sim.center_B[lev + 1], (-2.0 / 3.0) * sub_dt, sim.k_stages[lev + 1][1], 0, 0, 3, 0)
                _apply_sim_center_B_bc!(sim, lev, sim.center_B[lev + 1]; time = (t_sub + sub_dt))
                if boundary_pin_cb !== nothing
                    boundary_pin_cb(sim, sim.center_B[lev + 1], lev, t_sub + sub_dt, :B)
                end
            end
        end
    end

    t_final = sim.time + dt
    # Optional hyperbolic div(B) cleaning (Dedner auxiliary scalar phi_B)
    if cfg.use_hyperbolic_divB_cleaning
        solve_hyp_divB!(sim, dt; time = t_final)
        if boundary_pin_cb !== nothing
            for lev in 0:(nlev - 1)
                boundary_pin_cb(sim, sim.center_B[lev + 1], lev, t_final, :B)
            end
        end
    end

    # Sync node_B and assemble E^{n+1}
    for lev in 0:(nlev - 1)
        average_center_to_node!(sim.center_B[lev + 1], sim.node_B[lev + 1]; is_fake_2d = grid.is_fake_2d)
        _apply_sim_node_B_bc!(sim, lev, sim.node_B[lev + 1]; time = t_final)
        assemble_ohm_E!(sim, sim.center_B[lev + 1], sim.node_E[lev + 1], lev, 1.0, true; time = t_final)
        if boundary_pin_cb !== nothing
            boundary_pin_cb(sim, sim.node_E[lev + 1], lev, t_final, :E)
        end

        if cfg.smooth_E && cfg.n_smooth_E > 0
            geom = geometry(grid, lev)
            for ic in 1:cfg.n_smooth_E
                smooth_multifab!(
                    sim.node_E[lev + 1], sim.node_E_stage[lev + 1], geom;
                    di = (ic % 2 + 1), coef = 0.5, is_fake_2d = grid.is_fake_2d, ndim = grid.ndim
                )
            end
            _apply_sim_node_E_bc!(sim, lev, sim.node_E[lev + 1]; time = t_final)
            if boundary_pin_cb !== nothing
                boundary_pin_cb(sim, sim.node_E[lev + 1], lev, t_final, :E)
            end
        end
    end
    return nothing
end

"""
    step_hybrid!(sim::HybridSimulation, dt::Float64; boundary_pin_cb = nothing, inflow_inject_cb = nothing)

Execute a complete Hybrid-PIC timestep of size `dt` (supporting both standard leapfrog
and predictor-corrector time integration). Optional `inflow_inject_cb(sim, dt, t_mid)`
runs right after standard inflow injection in leapfrog, predictor, and corrector pushes.
"""
function step_hybrid!(
        sim::HybridSimulation, dt::Float64;
        boundary_pin_cb::F = nothing, inflow_inject_cb::G = nothing,
    ) where {F, G}
    if sim.grid.is_gpu && !_IN_GPU_STREAM[]
        return _with_gpu_stream(sim.grid; sync_on_exit = true) do
            step_hybrid!(sim, dt; boundary_pin_cb = boundary_pin_cb, inflow_inject_cb = inflow_inject_cb)
        end
    end
    @timeit sim.timer "step_hybrid!" begin
        grid = sim.grid
        cfg = sim.solver_cfg
        nlev = n_levels(grid)
        t_mid = sim.time + 0.5 * dt
        if sim.ionosphere !== nothing
            update_ionosphere!(sim.ionosphere, sim)
        end

        if !cfg.use_predictor_corrector
            # Standard Leapfrog Hybrid-PIC step:
            # 1. Push particles (v^{n-1/2} -> v^{n+1/2}, x^n -> x^{n+1}) using E^n, B^n
            @timeit sim.timer "push_particles!" begin
                for sp in sim.species
                    push_particles!(
                        sp, grid, sim.node_E, lorentz_node_B(sim), dt;
                        push_stage = 0, pbc = sim.part_bc, shape_order = cfg.shape_order
                    )
                end
                if sim.has_inflow_injection
                    _inject_sim_inflow_particles!(sim, dt, t_mid)
                end
                if sim.has_open_injection
                    _inject_sim_open_particles!(sim, dt)
                end
                if inflow_inject_cb !== nothing
                    inflow_inject_cb(sim, dt, t_mid)
                end
            end

            # 2. Save J^{n-1/2} moments to prev and deposit fresh J^{n+1/2} moments at x^{n+1}
            if sim.body_reservoir !== nothing && (sim.step + 1) % max(1, sim.body_reservoir.cadence) == 0
                dt_res = max(1, sim.body_reservoir.cadence) * dt
                apply_body_reservoir!(
                    sim.body_reservoir, sim.species, grid, dt_res;
                    node_E = sim.node_E, node_B = lorentz_node_B(sim), rng = sim.bc_rng,
                )
            end
            @timeit sim.timer "sum_all_species_moments!" begin
                save_current_moments_to_prev!(sim)
                sum_all_species_moments!(sim)
                if boundary_pin_cb !== nothing
                    itot = length(sim.species) + 1
                    for lev in 0:(nlev - 1)
                        boundary_pin_cb(sim, sim.node_plasma[itot][lev + 1], lev, sim.time + dt, :moments)
                    end
                end
            end

            # 3. Subcycle Faraday's law B^n -> B^{n+1} and assemble E^{n+1}
            @timeit sim.timer "update_B_hybrid!" begin
                update_B_hybrid!(sim, dt; boundary_pin_cb = boundary_pin_cb)
            end
        else
            # Predictor-Corrector Hybrid-PIC step:
            # 1. Save particle state at t^n and B^n
            if sim.has_inflow_injection || sim.has_open_injection || inflow_inject_cb !== nothing
                Base.copy!(sim.bc_rng_backup, sim.bc_rng)
            end
            for sp in sim.species
                save_particles_for_pc!(sp, grid)
            end
            for lev in 0:(nlev - 1)
                AMReX.copy!(sim.center_B_star[lev + 1], sim.center_B[lev + 1], 0, 0, 3, Int(AMReX.n_grow(sim.center_B[lev + 1])))
                AMReX.copy!(sim.node_E_star[lev + 1], sim.node_E[lev + 1], 0, 0, 3, Int(AMReX.n_grow(sim.node_E[lev + 1])))
            end
            save_current_moments_to_prev!(sim)

            # 2. Predictor particle push with (E^n, B^n)
            @timeit sim.timer "push_particles!" begin
                for sp in sim.species
                    push_particles!(
                        sp, grid, sim.node_E, lorentz_node_B(sim), dt;
                        push_stage = 1, pbc = sim.part_bc, shape_order = cfg.shape_order
                    )
                end
                if sim.has_inflow_injection
                    _inject_sim_inflow_particles!(sim, dt, t_mid)
                end
                if sim.has_open_injection
                    _inject_sim_open_particles!(sim, dt)
                end
                if inflow_inject_cb !== nothing
                    inflow_inject_cb(sim, dt, t_mid)
                end
            end
            @timeit sim.timer "sum_all_species_moments!" begin
                sum_all_species_moments!(sim)
                if boundary_pin_cb !== nothing
                    itot = length(sim.species) + 1
                    for lev in 0:(nlev - 1)
                        boundary_pin_cb(sim, sim.node_plasma[itot][lev + 1], lev, sim.time + dt, :moments)
                    end
                end
            end

            # 3. Predictor field advance B^n -> B^*_{n+1} and E^*_{n+1}
            @timeit sim.timer "update_B_hybrid!" begin
                update_B_hybrid!(sim, dt; boundary_pin_cb = boundary_pin_cb)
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
                _apply_sim_node_B_bc!(sim, lev, sim.node_B[lev + 1]; time = t_mid)
                ng_e = Int(AMReX.n_grow(sim.node_E[lev + 1]))
                AMReX.copy!(sim.node_E_stage[lev + 1], sim.node_E[lev + 1], 0, 0, 3, ng_e)
                AMReX.lincomb!(
                    sim.node_E[lev + 1],
                    0.5, sim.node_E_star[lev + 1], 0,
                    0.5, sim.node_E_stage[lev + 1], 0,
                    0, 3, ng_e
                )
                _apply_sim_node_E_bc!(sim, lev, sim.node_E[lev + 1]; time = t_mid)
                if boundary_pin_cb !== nothing
                    boundary_pin_cb(sim, sim.center_B[lev + 1], lev, t_mid, :B)
                    boundary_pin_cb(sim, sim.node_E[lev + 1], lev, t_mid, :E)
                end
            end

            # 5. Restore particles to t^n and execute corrector push with midpoint fields
            @timeit sim.timer "push_particles!" begin
                if sim.has_inflow_injection || sim.has_open_injection || inflow_inject_cb !== nothing
                    Base.copy!(sim.bc_rng, sim.bc_rng_backup)
                end
                for sp in sim.species
                    restore_particles_from_pc!(sp, grid)
                    push_particles!(
                        sp, grid, sim.node_E, lorentz_node_B(sim), dt;
                        push_stage = 1, pbc = sim.part_bc, shape_order = cfg.shape_order
                    )
                end
                if sim.has_inflow_injection
                    _inject_sim_inflow_particles!(sim, dt, t_mid)
                end
                if sim.has_open_injection
                    _inject_sim_open_particles!(sim, dt)
                end
                if inflow_inject_cb !== nothing
                    inflow_inject_cb(sim, dt, t_mid)
                end
            end
            if sim.body_reservoir !== nothing && (sim.step + 1) % max(1, sim.body_reservoir.cadence) == 0
                dt_res = max(1, sim.body_reservoir.cadence) * dt
                apply_body_reservoir!(
                    sim.body_reservoir, sim.species, grid, dt_res;
                    node_E = sim.node_E, node_B = lorentz_node_B(sim), rng = sim.bc_rng,
                )
            end
            @timeit sim.timer "sum_all_species_moments!" begin
                sum_all_species_moments!(sim)
                if boundary_pin_cb !== nothing
                    itot = length(sim.species) + 1
                    for lev in 0:(nlev - 1)
                        boundary_pin_cb(sim, sim.node_plasma[itot][lev + 1], lev, sim.time + dt, :moments)
                    end
                end
            end

            # 6. Restore B^n and execute final Faraday advance B^n -> B^{n+1}
            for lev in 0:(nlev - 1)
                AMReX.copy!(sim.center_B[lev + 1], sim.center_B_star[lev + 1], 0, 0, 3, Int(AMReX.n_grow(sim.center_B[lev + 1])))
            end
            @timeit sim.timer "update_B_hybrid!" begin
                update_B_hybrid!(sim, dt; boundary_pin_cb = boundary_pin_cb)
            end
        end

        if nlev > 1
            sync_amr_fields!(
                grid, sim.center_B, sim.node_B, sim.node_E, sim.field_bc;
                time = sim.time + dt, disc_bc = sim.disc_bc, wave_bc = sim.wave_bc, b0 = sim.b0,
                ionosphere = sim.ionosphere, is_hybrid = true,
            )
        end

        # Optional electron pressure fluid evolution (advection, conduction, e-i heating)
        if cfg.use_electron_pressure_eq
            @timeit sim.timer "update_Pe_hybrid!" begin
                update_Pe_hybrid!(sim, dt)
            end
            if nlev > 1
                for flev in (nlev - 1):-1:1
                    clev = flev - 1
                    rx, ry, rz = Int32.(AMReX.ref_ratio_tuple(grid.amr, clev))
                    AMReX.average_down!(
                        sim.center_Pe_state[flev + 1], sim.center_Pe_state[clev + 1],
                        geometry(grid, flev), geometry(grid, clev),
                        Int32(0), Int32(1), rx, ry, rz
                    )
                end
                for lev in 0:(nlev - 1)
                    if lev > 0
                        clev = lev - 1
                        rr = Int32.(AMReX.ref_ratio_tuple(grid.amr, clev))
                        AMReX.fill_patch_two_levels!(
                            sim.center_Pe_state[lev + 1], 0.0,
                            sim.center_Pe_state[lev], sim.center_Pe_state[lev + 1],
                            0, 0, 1,
                            geometry(grid, clev), geometry(grid, lev), rr, AMReX.CellConservativeLinear
                        )
                    end
                    apply_pe_zero_gradient_bc!(grid, lev, sim.center_Pe_state[lev + 1])
                end
            end
        end

        sim.time += dt
        sim.step += 1
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Electron Pressure Fluid Equation (Advection, Heat Conduction & e-i Heating)
# Ports Pic::update_Pe_hybrid in PicHybrid.cpp
# ---------------------------------------------------------------------------

"""
    update_Pe_hybrid!(sim::HybridSimulation, dt::Float64)

Operator-split advance of the scalar electron pressure `center_Pe_state`:
`∂Pe/∂t + ∇⋅(u_e Pe) + (γ_e - 1) Pe (∇⋅u_e) = (γ_e - 1) [∇⋅(κ̂ ⋅ ∇Te) + H_ei]`.
"""
function update_Pe_hybrid!(sim::HybridSimulation, dt::Float64)
    sim.grid.is_gpu && return _gpu_update_Pe_hybrid!(sim, dt)
    cfg = sim.solver_cfg
    grid = sim.grid
    nlev = n_levels(grid)
    itot = length(sim.species) + 1
    is_fake_2d = grid.is_fake_2d
    gamma_m1 = cfg.electron_gamma - 1.0
    pe_min = cfg.pe_min
    rho_min = cfg.rho_min_ohm
    lim_type = cfg.pe_limiter_type

    for lev in 0:(nlev - 1)
        geom = geometry(grid, lev)
        inv_dx = inv_cell_size(grid, lev)
        dom_nx, dom_ny, dom_nz = grid.config.n_cells
        inv_dx_x = dom_nx > 1 ? inv_dx[1] : 0.0
        inv_dx_y = dom_ny > 1 ? inv_dx[2] : 0.0
        inv_dx_z = (!is_fake_2d && dom_nz > 1) ? inv_dx[3] : 0.0

        # 1. Electron velocity u_e = (M_i - J / 4π) / max(rho, rho_min) at nodes
        nJ = sim.node_J[lev + 1]
        curl_center_to_node!(sim.center_B[lev + 1], nJ, inv_dx; is_fake_2d = is_fake_2d)
        AMReX.fill_boundary!(nJ, geom)
        nUe = sim.node_ue[lev + 1]
        mom_mf = sim.node_plasma[itot][lev + 1]
        AMReX.each_fab(nUe) do mfi, vbx, arr_ue
            arr_m = AMReX.array4(mom_mf, mfi)
            arr_j = AMReX.array4(nJ, mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for k in rz, j in ry, i in rx
                rho = arr_m[i, j, k, iRho_]
                if rho > 0.0
                    inv_r = 1.0 / max(rho, rho_min)
                    arr_ue[i, j, k, 1] = (arr_m[i, j, k, iMx_] - arr_j[i, j, k, 1] * invFourPI) * inv_r
                    arr_ue[i, j, k, 2] = (arr_m[i, j, k, iMy_] - arr_j[i, j, k, 2] * invFourPI) * inv_r
                    arr_ue[i, j, k, 3] = (arr_m[i, j, k, iMz_] - arr_j[i, j, k, 3] * invFourPI) * inv_r
                else
                    arr_ue[i, j, k, 1] = 0.0
                    arr_ue[i, j, k, 2] = 0.0
                    arr_ue[i, j, k, 3] = 0.0
                end
            end
        end
        apply_pe_zero_gradient_bc!(grid, lev, nUe)

        # 2. MUSCL/TVD conservative advection + compression of center_Pe_state
        cPe_st = sim.center_Pe_state[lev + 1]
        cPe_new = sim.center_Pe[lev + 1]
        apply_pe_zero_gradient_bc!(grid, lev, cPe_st)
        AMReX.each_fab(cPe_st) do mfi, vbx, arr_pe
            arr_out = AMReX.array4(cPe_new, mfi)
            arr_ue = AMReX.array4(nUe, mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for k in rz, j in ry, i in rx
                div_flux = 0.0
                div_ue = 0.0
                # x-direction flux
                if inv_dx_x > 0.0
                    if is_fake_2d
                        ue_L = 0.5 * (arr_ue[i, j, k, 1] + arr_ue[i, j + 1, k, 1])
                        ue_R = 0.5 * (arr_ue[i + 1, j, k, 1] + arr_ue[i + 1, j + 1, k, 1])
                    else
                        ue_L = 0.25 * (arr_ue[i, j, k, 1] + arr_ue[i, j + 1, k, 1] + arr_ue[i, j, k + 1, 1] + arr_ue[i, j + 1, k + 1, 1])
                        ue_R = 0.25 * (arr_ue[i + 1, j, k, 1] + arr_ue[i + 1, j + 1, k, 1] + arr_ue[i + 1, j, k + 1, 1] + arr_ue[i + 1, j + 1, k + 1, 1])
                    end
                    s_c = muscl_slope(lim_type, arr_pe[i, j, k, 1] - arr_pe[i - 1, j, k, 1], arr_pe[i + 1, j, k, 1] - arr_pe[i, j, k, 1])
                    s_l = muscl_slope(lim_type, arr_pe[i - 1, j, k, 1] - arr_pe[i - 2, j, k, 1], arr_pe[i, j, k, 1] - arr_pe[i - 1, j, k, 1])
                    s_r = muscl_slope(lim_type, arr_pe[i + 1, j, k, 1] - arr_pe[i, j, k, 1], arr_pe[i + 2, j, k, 1] - arr_pe[i + 1, j, k, 1])
                    f_L = ue_L >= 0.0 ? ue_L * max(pe_min, arr_pe[i - 1, j, k, 1] + 0.5 * s_l) : ue_L * max(pe_min, arr_pe[i, j, k, 1] - 0.5 * s_c)
                    f_R = ue_R >= 0.0 ? ue_R * max(pe_min, arr_pe[i, j, k, 1] + 0.5 * s_c) : ue_R * max(pe_min, arr_pe[i + 1, j, k, 1] - 0.5 * s_r)
                    div_flux += (f_R - f_L) * inv_dx_x
                    div_ue += (ue_R - ue_L) * inv_dx_x
                end
                # y-direction flux
                if inv_dx_y > 0.0
                    if is_fake_2d
                        ue_L = 0.5 * (arr_ue[i, j, k, 2] + arr_ue[i + 1, j, k, 2])
                        ue_R = 0.5 * (arr_ue[i, j + 1, k, 2] + arr_ue[i + 1, j + 1, k, 2])
                    else
                        ue_L = 0.25 * (arr_ue[i, j, k, 2] + arr_ue[i + 1, j, k, 2] + arr_ue[i, j, k + 1, 2] + arr_ue[i + 1, j, k + 1, 2])
                        ue_R = 0.25 * (arr_ue[i, j + 1, k, 2] + arr_ue[i + 1, j + 1, k, 2] + arr_ue[i, j + 1, k + 1, 2] + arr_ue[i + 1, j + 1, k + 1, 2])
                    end
                    s_c = muscl_slope(lim_type, arr_pe[i, j, k, 1] - arr_pe[i, j - 1, k, 1], arr_pe[i, j + 1, k, 1] - arr_pe[i, j, k, 1])
                    s_l = muscl_slope(lim_type, arr_pe[i, j - 1, k, 1] - arr_pe[i, j - 2, k, 1], arr_pe[i, j, k, 1] - arr_pe[i, j - 1, k, 1])
                    s_r = muscl_slope(lim_type, arr_pe[i, j + 1, k, 1] - arr_pe[i, j, k, 1], arr_pe[i, j + 2, k, 1] - arr_pe[i, j + 1, k, 1])
                    f_L = ue_L >= 0.0 ? ue_L * max(pe_min, arr_pe[i, j - 1, k, 1] + 0.5 * s_l) : ue_L * max(pe_min, arr_pe[i, j, k, 1] - 0.5 * s_c)
                    f_R = ue_R >= 0.0 ? ue_R * max(pe_min, arr_pe[i, j, k, 1] + 0.5 * s_c) : ue_R * max(pe_min, arr_pe[i, j + 1, k, 1] - 0.5 * s_r)
                    div_flux += (f_R - f_L) * inv_dx_y
                    div_ue += (ue_R - ue_L) * inv_dx_y
                end
                # z-direction flux (3D)
                if inv_dx_z > 0.0
                    ue_L = 0.25 * (arr_ue[i, j, k, 3] + arr_ue[i + 1, j, k, 3] + arr_ue[i, j + 1, k, 3] + arr_ue[i + 1, j + 1, k, 3])
                    ue_R = 0.25 * (arr_ue[i, j, k + 1, 3] + arr_ue[i + 1, j, k + 1, 3] + arr_ue[i, j + 1, k + 1, 3] + arr_ue[i + 1, j + 1, k + 1, 3])
                    s_c = muscl_slope(lim_type, arr_pe[i, j, k, 1] - arr_pe[i, j, k - 1, 1], arr_pe[i, j, k + 1, 1] - arr_pe[i, j, k, 1])
                    s_l = muscl_slope(lim_type, arr_pe[i, j, k - 1, 1] - arr_pe[i, j, k - 2, 1], arr_pe[i, j, k, 1] - arr_pe[i, j, k - 1, 1])
                    s_r = muscl_slope(lim_type, arr_pe[i, j, k + 1, 1] - arr_pe[i, j, k, 1], arr_pe[i, j, k + 2, 1] - arr_pe[i, j, k + 1, 1])
                    f_L = ue_L >= 0.0 ? ue_L * max(pe_min, arr_pe[i, j, k - 1, 1] + 0.5 * s_l) : ue_L * max(pe_min, arr_pe[i, j, k, 1] - 0.5 * s_c)
                    f_R = ue_R >= 0.0 ? ue_R * max(pe_min, arr_pe[i, j, k, 1] + 0.5 * s_c) : ue_R * max(pe_min, arr_pe[i, j, k + 1, 1] - 0.5 * s_r)
                    div_flux += (f_R - f_L) * inv_dx_z
                    div_ue += (ue_R - ue_L) * inv_dx_z
                end

                pe = arr_pe[i, j, k, 1]
                if cfg.pe_compression_exp
                    p_adv = max(pe - dt * div_flux, pe_min)
                    arr_out[i, j, k, 1] = max(p_adv * exp(-gamma_m1 * div_ue * dt), pe_min)
                else
                    arr_out[i, j, k, 1] = max(pe - dt * (div_flux + gamma_m1 * pe * div_ue), pe_min)
                end
            end
        end
        AMReX.copy!(cPe_st, cPe_new, 0, 0, 1, 0)

        # 3. Spitzer / field-aligned electron heat conduction (if heat_cond_kappa0 > 0)
        if cfg.heat_cond_kappa0 > 0.0
            cRho = sim.center_Pe_rho[lev + 1]
            cTe = sim.center_Pe_Te[lev + 1]
            AMReX.copy!(sim.node_rho_temp[lev + 1], mom_mf, 0, 0, 1, Int(AMReX.n_grow(sim.node_rho_temp[lev + 1])))
            average_node_to_center!(sim.node_rho_temp[lev + 1], cRho; is_fake_2d = is_fake_2d)

            f_align = cfg.field_aligned_conduction ? clamp(cfg.field_aligned_fraction, 0.0, 1.0) : 0.0
            n_sub_c = cfg.heat_cond_method == :subcycle ? max(1, cfg.n_cond_subcycle_max) : max(1, cfg.n_cond_iter)
            dt_c = dt / n_sub_c

            for _ in 1:n_sub_c
                AMReX.each_fab(cTe) do mfi, vbx, arr_te
                    arr_pe = AMReX.array4(cPe_st, mfi)
                    arr_r = AMReX.array4(cRho, mfi)
                    rx, ry, rz = AMReX.bounds(vbx)
                    @inbounds for k in rz, j in ry, i in rx
                        ne = max(arr_r[i, j, k, 1], rho_min)
                        arr_te[i, j, k, 1] = max(arr_pe[i, j, k, 1], pe_min) / ne
                    end
                end
                apply_pe_zero_gradient_bc!(grid, lev, cTe)

                # Heat flux q = -κ̂ ⋅ ∇Te at nodes, then dPe/dt = -(γ-1) div(q)
                grad_center_to_node!(cTe, nUe, inv_dx; is_fake_2d = is_fake_2d)
                average_center_to_node!(cTe, sim.node_rho_temp[lev + 1]; is_fake_2d = is_fake_2d)
                AMReX.fill_boundary!(sim.node_rho_temp[lev + 1], geom)
                average_center_to_node!(sim.center_B[lev + 1], sim.node_B_stage[lev + 1]; is_fake_2d = is_fake_2d)
                AMReX.fill_boundary!(sim.node_B_stage[lev + 1], geom)
                AMReX.each_fab(nUe) do mfi, vbx, arr_q
                    arr_te = AMReX.array4(sim.node_rho_temp[lev + 1], mfi)
                    arr_b = AMReX.array4(sim.node_B_stage[lev + 1], mfi)
                    rx, ry, rz = AMReX.bounds(vbx)
                    @inbounds for k in rz, j in ry, i in rx
                        te_n = max(arr_te[i, j, k, 1], pe_min)
                        kappa = cfg.heat_cond_kappa0 * te_n^2.5
                        gx = arr_q[i, j, k, 1]; gy = arr_q[i, j, k, 2]; gz = arr_q[i, j, k, 3]
                        if f_align > 0.0
                            bx = arr_b[i, j, k, 1]; by = arr_b[i, j, k, 2]; bz = arr_b[i, j, k, 3]
                            b2 = bx * bx + by * by + bz * bz
                            if b2 > 1.0e-30
                                bdotg = (bx * gx + by * gy + bz * gz) / b2
                                gx = (1.0 - f_align) * gx + f_align * bdotg * bx
                                gy = (1.0 - f_align) * gy + f_align * bdotg * by
                                gz = (1.0 - f_align) * gz + f_align * bdotg * bz
                            end
                        end
                        arr_q[i, j, k, 1] = -kappa * gx
                        arr_q[i, j, k, 2] = -kappa * gy
                        arr_q[i, j, k, 3] = -kappa * gz
                    end
                end
                apply_pe_zero_gradient_bc!(grid, lev, nUe)
                div_node_to_center!(nUe, cPe_new, inv_dx; is_fake_2d = is_fake_2d)
                AMReX.each_fab(cPe_st) do mfi, vbx, arr_pe
                    arr_dq = AMReX.array4(cPe_new, mfi)
                    rx, ry, rz = AMReX.bounds(vbx)
                    @inbounds for k in rz, j in ry, i in rx
                        arr_pe[i, j, k, 1] = max(arr_pe[i, j, k, 1] - gamma_m1 * dt_c * arr_dq[i, j, k, 1], pe_min)
                    end
                end
            end
        end

        # 4. Ohmic / collisional electron-ion heating H_ei = eta * J^2 + nu_ei * n_e * (T_i - T_e)
        if cfg.ei_collision_rate > 0.0 || cfg.eta_resistivity > 0.0 || !isempty(sim.node_eta_map)
            AMReX.copy!(sim.node_rho_temp[lev + 1], mom_mf, 0, 0, 1, Int(AMReX.n_grow(sim.node_rho_temp[lev + 1])))
            average_node_to_center!(sim.node_rho_temp[lev + 1], sim.center_Pe_rho[lev + 1]; is_fake_2d = is_fake_2d)
            node_avg_w = is_fake_2d ? 0.25 : 0.125
            has_eta_map = !isempty(sim.node_eta_map)
            eta_scalar = cfg.eta_resistivity
            AMReX.each_fab(cPe_st) do mfi, vbx, arr_pe
                arr_j = AMReX.array4(nJ, mfi)
                arr_eta = has_eta_map ? AMReX.array4(sim.node_eta_map[lev + 1], mfi) : arr_j
                arr_m = AMReX.array4(mom_mf, mfi)
                arr_r = AMReX.array4(sim.center_Pe_rho[lev + 1], mfi)
                rx, ry, rz = AMReX.bounds(vbx)
                @inbounds for k in rz, j in ry, i in rx
                    # Average surrounding 4 (fake 2D) or 8 (3D) nodes to the cell center
                    jx = 0.0; jy = 0.0; jz = 0.0; eta_c = 0.0; p_iso_sum = 0.0
                    for dk in (is_fake_2d ? (0:0) : (0:1)), dj in 0:1, di in 0:1
                        ni = i + di
                        nj = j + dj
                        nk = is_fake_2d ? 0 : (k + dk)
                        jx += arr_j[ni, nj, nk, 1]
                        jy += arr_j[ni, nj, nk, 2]
                        jz += arr_j[ni, nj, nk, 3]
                        eta_c += has_eta_map ? arr_eta[ni, nj, nk, 1] : eta_scalar
                        if cfg.ei_collision_rate > 0.0
                            p_iso_sum += arr_m[ni, nj, nk, iPxx_] + arr_m[ni, nj, nk, iPyy_] + arr_m[ni, nj, nk, iPzz_]
                        end
                    end
                    jx *= node_avg_w * invFourPI
                    jy *= node_avg_w * invFourPI
                    jz *= node_avg_w * invFourPI
                    eta_c *= node_avg_w
                    h_ohm = eta_c * (jx * jx + jy * jy + jz * jz)
                    h_coll = 0.0
                    if cfg.ei_collision_rate > 0.0
                        ne = max(arr_r[i, j, k, 1], rho_min)
                        pi_iso = (p_iso_sum * node_avg_w) / 3.0
                        ti = pi_iso / ne
                        te = max(arr_pe[i, j, k, 1], pe_min) / ne
                        h_coll = cfg.ei_collision_rate * ne * (ti - te)
                    end
                    arr_pe[i, j, k, 1] = max(arr_pe[i, j, k, 1] + gamma_m1 * dt * (h_ohm + h_coll), pe_min)
                end
            end
        end

        apply_pe_zero_gradient_bc!(grid, lev, cPe_st)
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Hyperbolic div(B) Cleaning (Dedner auxiliary scalar phi_B, PicFieldSolver.cpp)
# ---------------------------------------------------------------------------

"""
    solve_hyp_divB!(sim::HybridSimulation, dt::Float64)

Dedner-style hyperbolic `∇⋅B` cleaning matching `Pic::solve_hyp_phi` & `Pic::correct_B`:
advances `φ^{n+1} = (φ^n - Δt c_h^2 ∇⋅B)(1 - hyp_decay)` with `c_h = 0.8 Δx / Δt` and
applies `B ← B - Δt ∇φ`.
"""
function solve_hyp_divB!(sim::HybridSimulation, dt::Float64; time::Float64 = sim.time + dt)
    sim.grid.is_gpu && return _gpu_solve_hyp_divB!(sim, dt, time)
    dt <= 0.0 && return nothing
    grid = sim.grid
    decay = 1.0 - clamp(sim.solver_cfg.hyp_decay, 0.0, 1.0)
    is_fake_2d = grid.is_fake_2d

    for lev in 0:(n_levels(grid) - 1)
        geom = geometry(grid, lev)
        dx = cell_size(grid, lev)
        inv_dx = inv_cell_size(grid, lev)
        ch = 0.8 * min(dx[1], dx[2]) / dt
        coef = -dt * ch * ch

        cB = sim.center_B[lev + 1]
        cDivB = sim.center_div_B[lev + 1]
        cPhi = sim.center_hyp_phi[lev + 1]

        div_center_to_center!(cB, cDivB, inv_dx; is_fake_2d = is_fake_2d)
        AMReX.each_fab(cPhi) do mfi, vbx, arr_phi
            arr_db = AMReX.array4(cDivB, mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for k in rz, j in ry, i in rx
                arr_phi[i, j, k, 1] = (arr_phi[i, j, k, 1] + coef * arr_db[i, j, k, 1]) * decay
            end
        end
        apply_pe_zero_gradient_bc!(grid, lev, cPhi)

        # B -= dt * grad_center_to_center(phi)
        AMReX.each_fab(cB) do mfi, vbx, arr_b
            arr_phi = AMReX.array4(cPhi, mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for k in rz, j in ry, i in rx
                arr_b[i, j, k, 1] -= dt * 0.5 * inv_dx[1] * (arr_phi[i + 1, j, k, 1] - arr_phi[i - 1, j, k, 1])
                arr_b[i, j, k, 2] -= dt * 0.5 * inv_dx[2] * (arr_phi[i, j + 1, k, 1] - arr_phi[i, j - 1, k, 1])
                if !is_fake_2d
                    arr_b[i, j, k, 3] -= dt * 0.5 * inv_dx[3] * (arr_phi[i, j, k + 1, 1] - arr_phi[i, j, k - 1, 1])
                end
            end
        end
        _apply_sim_center_B_bc!(sim, lev, cB; time = time)
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Adaptive CFL & Auto-Subcycling (mirrors Pic::calc_hybrid_dt_and_subcycle)
# ---------------------------------------------------------------------------

"""
    calc_hybrid_dt_and_subcycle(sim::HybridSimulation; dt_override=-1.0) -> (dt_macro::Float64, n_sub::Int)

Compute adaptive macro-timestep `dt_macro` from kinetic ion advection CFL and required
Faraday subcycle count `n_sub` from whistler/Hall, resistive, and hyper-resistive stability
limits (RK4 / SSPRK3 stability boundaries matching `PicHybrid.cpp`).
"""
function calc_hybrid_dt_and_subcycle(sim::HybridSimulation; dt_override::Float64 = -1.0)::Tuple{Float64, Int}
    sim.grid.is_gpu && return _gpu_calc_hybrid_dt_and_subcycle(sim, dt_override)
    grid = sim.grid
    cfg = sim.solver_cfg
    itot = length(sim.species) + 1
    cfl_real = cfg.use_rk4 ? 2.785 : 2.513
    cfl_whistler = cfg.use_rk4 ? 2.785 : 1.732
    safety = 0.85

    max_reg_eta = isempty(cfg.regional_dissipation) ? 0.0 : maximum(rd -> rd.eta, cfg.regional_dissipation)
    max_reg_etah = isempty(cfg.regional_dissipation) ? 0.0 : maximum(rd -> rd.eta_hyper, cfg.regional_dissipation)
    max_eta = cfg.eta_resistivity + max_reg_eta
    max_etah = cfg.eta_hyper + max_reg_etah

    dt_macro = Inf
    dt_sub = Inf
    u_max_ref = Ref(0.0)
    b_max_ref = Ref(0.0)
    rho_min_ref = Ref(Inf)

    for lev in 0:(n_levels(grid) - 1)
        dx = cell_size(grid, lev)
        dx_min = grid.is_fake_2d ? min(dx[1], dx[2]) : min(dx[1], dx[2], dx[3])
        inv_dx_max = 1.0 / dx_min

        # 1. Max ion velocity (bulk + thermal)
        u_max_ref[] = cfg.fixed_umax > 0.0 ? cfg.fixed_umax : 0.0
        b_max_ref[] = 0.0
        rho_min_ref[] = Inf
        AMReX.each_fab(sim.center_B[lev + 1]) do mfi, vbx, arr_b
            rx, ry, rz = AMReX.bounds(vbx)
            b_fab = 0.0
            @inbounds for k in rz, j in ry, i in rx
                bm = sqrt(arr_b[i, j, k, 1]^2 + arr_b[i, j, k, 2]^2 + arr_b[i, j, k, 3]^2)
                bm > b_fab && (b_fab = bm)
            end
            b_fab > b_max_ref[] && (b_max_ref[] = b_fab)
        end
        AMReX.each_fab(sim.node_plasma[itot][lev + 1]) do mfi, vbx, arr_m
            rx, ry, rz = AMReX.bounds(vbx)
            rho_min_fab = Inf
            u_fab = 0.0
            fixed_umax = cfg.fixed_umax > 0.0
            rho_min_ohm = cfg.rho_min_ohm
            @inbounds for k in rz, j in ry, i in rx
                rho = arr_m[i, j, k, iRho_]
                if rho > 0.0
                    rho_eff = max(rho, rho_min_ohm)
                    rho_eff < rho_min_fab && (rho_min_fab = rho_eff)
                    if !fixed_umax
                        inv_rho = 1.0 / rho
                        ux = arr_m[i, j, k, iUx_] * inv_rho
                        uy = arr_m[i, j, k, iUy_] * inv_rho
                        uz = arr_m[i, j, k, iUz_] * inv_rho
                        vth = sqrt(max(0.0, (arr_m[i, j, k, iPxx_] + arr_m[i, j, k, iPyy_] + arr_m[i, j, k, iPzz_]) / (3.0 * rho)))
                        um = sqrt(ux * ux + uy * uy + uz * uz) + 3.0 * vth
                        um > u_fab && (u_fab = um)
                    end
                end
            end
            rho_min_fab < rho_min_ref[] && (rho_min_ref[] = rho_min_fab)
            (!fixed_umax && u_fab > u_max_ref[]) && (u_max_ref[] = u_fab)
        end
        u_max = AMReX.parallel_reduce_max_real(u_max_ref[])
        b_max = AMReX.parallel_reduce_max_real(b_max_ref[])
        rho_min_loc = isfinite(rho_min_ref[]) ? rho_min_ref[] : 1.0e300
        rho_min_obs = AMReX.parallel_reduce_min_real(rho_min_loc)

        if u_max > 1.0e-12
            dt_macro = min(dt_macro, cfg.cfl * dx_min / u_max)
        end

        # 2. Whistler/Hall dispersion limit: ω_w ~ (π / dx)^2 * B / (4π ρ_eff)
        if cfg.use_hall && b_max > 0.0 && rho_min_obs < 1.0e299
            k_nyq = π * inv_dx_max
            omega_w = (b_max / (fourPI * rho_min_obs)) * k_nyq * k_nyq
            if omega_w > 1.0e-12
                dt_sub = min(dt_sub, safety * cfl_whistler / omega_w)
            end
        end

        # 3. Resistive diffusion limit: ω_η ~ (η / 4π) * (2 / dx)^2 * ndim
        if max_eta > 0.0
            omega_eta = (max_eta * invFourPI) * 4.0 * grid.ndim * inv_dx_max^2
            dt_sub = min(dt_sub, safety * cfl_real / omega_eta)
        end

        # 4. Hyper-resistive limit: ω_H ~ (η_H / 4π) * (2 / dx)^4 * ndim^2
        if max_etah > 0.0
            omega_h = (max_etah * invFourPI) * 16.0 * (grid.ndim^2) * inv_dx_max^4
            dt_sub = min(dt_sub, safety * cfl_real / omega_h)
        end
    end

    dt_use = dt_override > 0.0 ? dt_override : (isfinite(dt_macro) ? dt_macro : 0.01)
    n_sub = isfinite(dt_sub) && dt_sub > 0.0 ? max(1, ceil(Int, dt_use / dt_sub)) : max(1, cfg.n_subcycle)
    return (dt_use, n_sub)
end

"""
    calc_B_energy(grid::PICGrid, center_B::Vector{AMReX.JlMultiFab}) -> Float64

Compute total magnetic field energy `∫ B² / (8π) dV` over all unrefined cells.
"""
function calc_B_energy(grid::PICGrid, center_B::AbstractVector{<:AMReX.JlMultiFab})::Float64
    grid.is_gpu && return _gpu_calc_B_energy(grid, center_B)
    total = 0.0
    nlev = n_levels(grid)
    sum_ref = Ref(0.0)
    for lev in 0:(nlev - 1)
        vol = cell_volume(grid, lev)
        cs = grid.cell_status[lev + 1]
        cB = center_B[lev + 1]
        sum_ref[] = 0.0
        AMReX.each_fab(cB) do mfi, vbx, arr
            st_arr = AMReX.iarray4(cs, mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            s_fab = 0.0
            @inbounds for k in rz, j in ry, i in rx
                if !Bit.is_refined(st_arr[i, j, k, 1])
                    s_fab += arr[i, j, k, 1]^2 + arr[i, j, k, 2]^2 + arr[i, j, k, 3]^2
                end
            end
            sum_ref[] += s_fab
        end
        total += sum_ref[] * vol * 0.5 * invFourPI
    end
    return AMReX.parallel_reduce_sum(total)
end

"""
    calc_E_energy(grid::PICGrid, node_E::Vector{AMReX.JlMultiFab}) -> Float64

Compute total electric field energy `∫ E² / (8π) dV` matching `Pic::calc_E_field_energy`.
"""
function calc_E_energy(grid::PICGrid, node_E::AbstractVector{<:AMReX.JlMultiFab})::Float64
    grid.is_gpu && return _gpu_calc_E_energy(grid, node_E)
    total = 0.0
    nlev = n_levels(grid)
    avg_w = grid.is_fake_2d ? 0.25 : 0.125
    k_off = grid.is_fake_2d ? 0 : 1
    sum_ref = Ref(0.0)

    for lev in 0:(nlev - 1)
        vol = cell_volume(grid, lev)
        cs = grid.cell_status[lev + 1]
        nE = node_E[lev + 1]
        sum_ref[] = 0.0
        AMReX.each_fab(cs) do mfi, vbx, st_arr
            arr = AMReX.array4(nE, mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            s_fab = 0.0
            @inbounds for k in rz, j in ry, i in rx
                if !Bit.is_refined(st_arr[i, j, k, 1])
                    for dk in 0:k_off, dj in 0:1, di in 0:1
                        ii = i + di
                        jj = j + dj
                        kk = k + dk
                        s_fab += arr[ii, jj, kk, 1]^2 + arr[ii, jj, kk, 2]^2 + arr[ii, jj, kk, 3]^2
                    end
                end
            end
            sum_ref[] += s_fab
        end
        total += sum_ref[] * 0.5 * avg_w * vol * invFourPI
    end
    return AMReX.parallel_reduce_sum(total)
end

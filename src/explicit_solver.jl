# Explicit full-PIC solver (port of C++ FLEKS PicExplicit.cpp)
#
# Leapfrog:  push v^{n-1/2} -> v^{n+1/2}, x^n -> x^{n+1} with (E^n, B^n), deposit the
#            charge-conserving Esirkepov current J^{n+1/2}, then advance (E, B) with
#            n_subcycle explicit Maxwell leapfrog substeps.
# Predictor-corrector (2nd order): trial current J* at t^n (particles not moved) ->
#            trial (E*, B*) -> time-centred fields -> corrector push and J^{n+1/2} ->
#            restore (E^n, B^n) and advance with J^{n+1/2}.
#
# Maxwell (normalized Gaussian, c = 1): dB/dt = -curl E,  dE/dt = curl B - 4π J.

"""
    ExplicitPICSimulation(grid, species_cfgs; solver_cfg=ExplicitSolverConfig(), field_bc, part_bc,
                          units=NormalizedUnits(), intrinsic_field=nothing)
    ExplicitPICSimulation(grid, species::AbstractVector{<:Species}; units, options=ExplicitSolverConfig(), ...)

Explicit full-PIC simulation state: staggered `center_B` (evolved), node `node_B`, `node_E`,
Esirkepov current `node_J`, saved fields for the predictor-corrector, optional static
intrinsic field `b0`, and plasma moments.
"""
mutable struct ExplicitPICSimulation <: AbstractTimedObject
    const grid::PICGrid
    const solver_cfg::ExplicitSolverConfig
    const field_bc::FieldBCConfig
    const part_bc::ParticleBCConfig
    const units::AbstractUnitSystem
    b0::Union{Nothing, IntrinsicB0Fields}
    const species::Vector{PicParticles}

    center_B::Vector{AMReX.JlMultiFabAllocated}
    node_B::Vector{AMReX.JlMultiFabAllocated}
    node_E::Vector{AMReX.JlMultiFabAllocated}
    node_J::Vector{AMReX.JlMultiFabAllocated}

    # Predictor-corrector storage
    center_B_n::Vector{AMReX.JlMultiFabAllocated}
    node_B_n::Vector{AMReX.JlMultiFabAllocated}
    node_E_n::Vector{AMReX.JlMultiFabAllocated}

    # Scratch
    center_curl_E::Vector{AMReX.JlMultiFabAllocated}
    node_curl_B::Vector{AMReX.JlMultiFabAllocated}
    smooth_scratch3::Vector{AMReX.JlMultiFabAllocated}
    node_net_charge::Vector{AMReX.JlMultiFabAllocated}

    node_plasma::Vector{Vector{AMReX.JlMultiFabAllocated}}
    const species_energy::Vector{Float64}
    total_plasma_energy::Float64

    cpml::Union{Nothing, CPMLState}
    inflow_cfg::Union{Nothing, InflowBCConfig}
    disc_bc::Union{Nothing, DiscontinuityBC}
    wave_bc::Union{Nothing, WaveBoundaryManager}
    const has_inflow_injection::Bool
    const has_open_injection::Bool
    const bc_rng::MersenneTwister
    const sheath_state::Union{Nothing, BodySheathState}
    const body_reservoir::Union{Nothing, BodyReservoirConfig}
    time::Float64
    step::Int
    const timer::TimerOutput
end

function ExplicitPICSimulation(
        grid::PICGrid,
        species_cfgs::Vector{SpeciesConfig};
        solver_cfg::ExplicitSolverConfig = ExplicitSolverConfig(),
        field_bc::FieldBCConfig = FieldBCConfig(),
        part_bc::ParticleBCConfig = ParticleBCConfig(),
        units::AbstractUnitSystem = NormalizedUnits(),
        intrinsic_field::Union{Nothing, AbstractMagneticField} = nothing,
        cpml_cfg::Union{Nothing, CPMLConfig} = nothing,
        inflow_cfg::Union{Nothing, InflowBCConfig} = nothing,
        disc_bc = nothing,
        wave_bc::Union{Nothing, WaveBoundaryManager} = nothing,
        bc_rng::Union{Nothing, AbstractRNG} = nothing,
        sheath_cfg::Union{Nothing, LogicalSheathConfig} = nothing,
        body_reservoir::Union{Nothing, BodyReservoirConfig} = nothing,
    )
    _is_sheath_body_pbc(part_bc) && _require_spherical_body(
        grid, "BODY_PBC_LOGICAL_SHEATH / BODY_PBC_IONO_SHEATH",
    )
    bmode_eff = field_bc.body_mode != BODY_NONE ? field_bc.body_mode : grid.config.body_field_bc
    bmode_eff == BODY_IONOSPHERE && _require_spherical_body(grid, "BODY_IONOSPHERE")
    solver_cfg.n_subcycle >= 1 || throw(ArgumentError("ExplicitSolverConfig: n_subcycle must be >= 1"))
    (1 <= solver_cfg.shape_order <= 3) || throw(
        ArgumentError("ExplicitSolverConfig: shape_order must be 1, 2, or 3 (got $(solver_cfg.shape_order))")
    )
    grid.config.n_ghost >= solver_cfg.shape_order || throw(
        ArgumentError("GridConfig: n_ghost ($(grid.config.n_ghost)) must be >= shape_order ($(solver_cfg.shape_order))")
    )
    disc_resolved = _resolve_disc_bc(units, disc_bc, grid, species_cfgs, solver_cfg, field_bc)
    if disc_resolved !== nothing && !_has_inflow_field_bc(field_bc, grid.is_fake_2d) && !_has_inflow_pbc(part_bc, grid.is_fake_2d)
        @warn "ExplicitPICSimulation: `disc_bc` was provided without any `BC_INFLOW` or `PBC_INFLOW` boundary face."
    end
    has_inflow_inj = (disc_resolved !== nothing || inflow_cfg !== nothing) && _has_inflow_pbc(part_bc, grid.is_fake_2d)
    has_open_inj = _has_open_pbc(part_bc, grid.is_fake_2d)
    rng_main = _make_bc_rng(bc_rng)

    nlev = n_levels(grid)
    nspec = length(species_cfgs)
    species = [PicParticles(grid, species_cfgs[s], s) for s in 1:nspec]
    cmf(n) = [allocate_cell_mf(grid, l, n) for l in 0:(nlev - 1)]
    nmf(n) = [allocate_node_mf(grid, l, n) for l in 0:(nlev - 1)]
    node_plasma = [nmf(nMoments) for _ in 1:(nspec + 1)]
    b0 = intrinsic_field === nothing ? nothing : IntrinsicB0Fields(grid, intrinsic_field)
    cpml = cpml_cfg === nothing ? nothing : CPMLState(grid, cpml_cfg)
    return ExplicitPICSimulation(
        grid, solver_cfg, field_bc, part_bc, units, b0, species,
        cmf(3), nmf(3), nmf(3), nmf(3),
        cmf(3), nmf(3), nmf(3),
        cmf(3), nmf(3), nmf(3), nmf(1),
        node_plasma, zeros(Float64, nspec), 0.0,
        cpml, inflow_cfg, disc_resolved, wave_bc, has_inflow_inj, has_open_inj, rng_main,
        _is_sheath_body_pbc(part_bc) ? BodySheathState(something(sheath_cfg, LogicalSheathConfig()), grid) : nothing,
        body_reservoir,
        0.0, 0, TimerOutput("LingXiaoPIC Explicit-PIC")
    )
end

@inline function _apply_sim_node_E_bc!(
        sim::ExplicitPICSimulation, lev::Int, node_E::AMReX.JlMultiFab;
        time::Float64 = sim.time, clamp_lev_boundary::Bool = true,
    )
    return _apply_node_E_bc_no_iono!(
        sim.grid, lev, node_E, sim.field_bc, time, sim.wave_bc, sim.disc_bc,
        clamp_lev_boundary, false,
    )
end

"""
    init_explicit_fields!(sim::ExplicitPICSimulation; B_fn=nothing, E_fn=nothing)

Initialize `center_B` (cell centers), `node_B` (averaged), `node_E` (nodes) from analytic
functions `(x, y, z) -> (fx, fy, fz)` in code units, then deposit the initial moments.
"""
function init_explicit_fields!(
        sim::ExplicitPICSimulation;
        B_fn::FB = nothing,
        E_fn::FE = nothing,
    ) where {FB, FE}
    b_init = if B_fn !== nothing
        B_fn
    elseif sim.disc_bc !== nothing
        b1 = sim.disc_bc.b1
        (x, y, z) -> b1
    else
        (x, y, z) -> (0.0, 0.0, 0.0)
    end
    e_init = if E_fn !== nothing
        E_fn
    elseif sim.disc_bc !== nothing
        e1 = _cross3(sim.disc_bc.b1, sim.disc_bc.u_bulk1)
        (x, y, z) -> e1
    else
        (x, y, z) -> (0.0, 0.0, 0.0)
    end
    if sim.grid.is_gpu && !_IN_GPU_STREAM[]
        return _with_gpu_stream(sim.grid; sync_on_exit = true) do
            init_explicit_fields!(sim; B_fn = b_init, E_fn = e_init)
        end
    end
    grid = sim.grid
    for lev in 0:(n_levels(grid) - 1)
        plo = prob_lo(grid, lev)
        dx = cell_size(grid, lev)
        _fill_mf_fn!(sim.center_B[lev + 1], plo, dx, 0.5, grid.is_fake_2d, b_init)
        _apply_sim_center_B_bc!(sim, lev, sim.center_B[lev + 1]; time = sim.time)
        _sync_node_B!(sim, lev; time = sim.time)
        _fill_mf_fn!(sim.node_E[lev + 1], plo, dx, 0.0, grid.is_fake_2d, e_init)
        _apply_sim_node_E_bc!(sim, lev, sim.node_E[lev + 1]; time = sim.time)
    end
    sum_explicit_species_moments!(sim)
    return nothing
end

function _fill_mf_fn!(mf, plo, dx, off::Float64, is_fake_2d::Bool, fn::F) where {F}
    AMReX.is_device_accessible(mf) && return _gpu_fill_mf_fn!(mf, plo, dx, off, is_fake_2d, fn)
    AMReX.each_fab(mf) do mfi, vbx, arr
        rx, ry, rz = AMReX.bounds(vbx)
        @inbounds for k in rz, j in ry, i in rx
            x = plo[1] + (i + off) * dx[1]
            y = plo[2] + (j + off) * dx[2]
            z = is_fake_2d ? 0.0 : plo[3] + (k + off) * dx[3]
            f = fn(x, y, z)
            arr[i, j, k, 1] = f[1]
            arr[i, j, k, 2] = f[2]
            arr[i, j, k, 3] = f[3]
        end
    end
    return nothing
end

@inline function _sync_node_B!(sim, lev::Int; time::Float64 = sim.time)
    grid = sim.grid
    average_center_to_node!(sim.center_B[lev + 1], sim.node_B[lev + 1]; is_fake_2d = grid.is_fake_2d)
    _apply_sim_node_B_bc!(sim, lev, sim.node_B[lev + 1]; time = time, clamp_lev_boundary = (lev == 0))
    return nothing
end

"""
    sum_explicit_species_moments!(sim::ExplicitPICSimulation) -> Float64

Deposit per-species and total plasma moments plus the net charge density, and return the
total particle kinetic energy.
"""
function sum_explicit_species_moments!(sim::ExplicitPICSimulation)
    if sim.grid.is_gpu && !_IN_GPU_STREAM[]
        return _with_gpu_stream(sim.grid; sync_on_exit = true) do
            sum_explicit_species_moments!(sim)
        end
    end
    grid = sim.grid
    nlev = n_levels(grid)
    nspec = length(sim.species)
    itot = nspec + 1
    Bl = lorentz_node_B(sim)
    for lev in 0:(nlev - 1)
        AMReX.set_val!(sim.node_plasma[itot][lev + 1], 0.0)
        AMReX.set_val!(sim.node_net_charge[lev + 1], 0.0)
    end
    sim.total_plasma_energy = 0.0
    for s in 1:nspec
        sp = sim.species[s]
        e_s = sum_moments!(
            sp, grid, sim.node_plasma[s], Bl;
            pbc = sim.part_bc, convert_to_fluid = false,
            relativistic = sim.solver_cfg.relativistic,
            shape_order = sim.solver_cfg.shape_order,
        )
        sim.species_energy[s] = e_s
        sim.total_plasma_energy += e_s
        for lev in 0:(nlev - 1)
            if !sp.config.is_neutral
                ng = Int(AMReX.n_grow(sim.node_net_charge[lev + 1]))
                AMReX.plus!(sim.node_net_charge[lev + 1], sim.node_plasma[s][lev + 1], 0, 0, 1, ng)
            end
            convert_to_fluid_moments!(
                sp, sim.node_plasma[s][lev + 1];
                relativistic = sim.solver_cfg.relativistic,
            )
            AMReX.fill_boundary!(sim.node_plasma[s][lev + 1], geometry(grid, lev))
            apply_fake2d_k_clamp!(sim.node_plasma[s][lev + 1], grid.is_fake_2d)
            if !sp.config.is_neutral
                ng = Int(AMReX.n_grow(sim.node_plasma[itot][lev + 1]))
                AMReX.plus!(sim.node_plasma[itot][lev + 1], sim.node_plasma[s][lev + 1], 0, 0, nMoments, ng)
            end
        end
    end
    for lev in 0:(nlev - 1)
        AMReX.fill_boundary!(sim.node_net_charge[lev + 1], geometry(grid, lev))
        apply_fake2d_k_clamp!(sim.node_net_charge[lev + 1], grid.is_fake_2d)
    end
    return sim.total_plasma_energy
end

"""
    push_and_deposit_explicit!(sim, dt; node_E=sim.node_E, node_B=sim.node_B, trial_only=false)

Boris-push every charged species with the given nodal fields (plus `B0` when present) and
accumulate the charge-conserving Esirkepov current of all species into `sim.node_J`.
With `trial_only = true` particles are not moved (predictor current `J*`).
"""
function push_and_deposit_explicit!(
        sim::ExplicitPICSimulation, dt::Float64;
        node_E::AbstractVector{<:AMReX.JlMultiFab} = sim.node_E,
        node_B::AbstractVector{<:AMReX.JlMultiFab} = sim.node_B,
        trial_only::Bool = false
    )
    if sim.grid.is_gpu && !_IN_GPU_STREAM[]
        return _with_gpu_stream(sim.grid; sync_on_exit = true) do
            push_and_deposit_explicit!(sim, dt; node_E = node_E, node_B = node_B, trial_only = trial_only)
        end
    end
    grid = sim.grid
    nlev = n_levels(grid)
    cfg = sim.solver_cfg
    Bl = total_node_B!(sim.b0, node_B)
    for lev in 0:(nlev - 1)
        AMReX.set_val!(sim.node_J[lev + 1], 0.0)
    end
    defer_sheath = !trial_only && sim.sheath_state !== nothing && grid.config.use_body && _is_sheath_body_pbc(sim.part_bc)
    for sp in sim.species
        # push_particles! zeroes its current buffer, so deposit into scratch and accumulate
        push_particles!(
            sp, grid, node_E, Bl, dt; push_stage = 0, pbc = sim.part_bc,
            current_mf = sim.node_curl_B, trial_only = trial_only,
            relativistic = cfg.relativistic, pusher = cfg.pusher,
            shape_order = cfg.shape_order,
            defer_body_bc = defer_sheath, do_redistribute = !defer_sheath,
        )
        for lev in 0:(nlev - 1)
            ng = Int(AMReX.n_grow(sim.node_J[lev + 1]))
            AMReX.plus!(sim.node_J[lev + 1], sim.node_curl_B[lev + 1], 0, 0, 3, ng)
        end
    end
    if defer_sheath
        for lev in 0:(nlev - 1)
            AMReX.set_val!(sim.node_curl_B[lev + 1], 0.0)
        end
        apply_body_logical_sheath!(
            sim.sheath_state, sim.species, grid, dt;
            current_mf = sim.node_curl_B, center_B = sim.center_B,
            pbc = sim.part_bc, relativistic = cfg.relativistic,
            sum_current_boundary = true, rng = sim.bc_rng,
        )
        for lev in 0:(nlev - 1)
            ng = Int(AMReX.n_grow(sim.node_J[lev + 1]))
            AMReX.plus!(sim.node_J[lev + 1], sim.node_curl_B[lev + 1], 0, 0, 3, ng)
        end
    end
    finalize_explicit_current!(sim)
    return nothing
end

"""
    finalize_explicit_current!(sim::ExplicitPICSimulation)

Optional binomial smoothing of `node_J`, zero current inside the body, and boundary sync.
"""
function finalize_explicit_current!(sim::ExplicitPICSimulation)
    sim.grid.is_gpu && return _gpu_finalize_explicit_current!(sim)
    grid = sim.grid
    cfg = sim.solver_cfg
    for lev in 0:(n_levels(grid) - 1)
        geom = geometry(grid, lev)
        J = sim.node_J[lev + 1]
        if cfg.smooth_current
            for _ in 1:cfg.n_smooth
                smooth_multifab!(
                    J, sim.smooth_scratch3[lev + 1], geom; coef = cfg.smooth_coef,
                    is_fake_2d = grid.is_fake_2d, ndim = grid.ndim
                )
            end
        end
        if grid.config.use_body
            ns_mf = grid.node_status[lev + 1]
            AMReX.each_fab(J) do mfi, vbx, arr
                ns = AMReX.iarray4(ns_mf, mfi)
                rx, ry, rz = AMReX.bounds(vbx)
                @inbounds for k in rz, j in ry, i in rx
                    if Bit.is_body_interior(ns[i, j, k, 1])
                        arr[i, j, k, 1] = 0.0
                        arr[i, j, k, 2] = 0.0
                        arr[i, j, k, 3] = 0.0
                    end
                end
            end
        end
        AMReX.fill_boundary!(J, geom)
        apply_fake2d_k_clamp!(J, grid.is_fake_2d)
    end
    return nothing
end

@doc raw"""
    update_EB_explicit_leapfrog!(sim::ExplicitPICSimulation, dt::Float64)

Advance the fields over `dt` with `n_subcycle` explicit Maxwell leapfrog substeps
($\Delta t_s = \Delta t / n_\text{sub}$) using the current in `sim.node_J`:

1. $\mathbf B \mathrel{-}= \tfrac12\Delta t_s\,\nabla\times\mathbf E$,
2. $\mathbf E \mathrel{+}= \Delta t_s\,(\nabla\times\mathbf B - 4\pi\mathbf J)$,
3. $\mathbf B \mathrel{-}= \tfrac12\Delta t_s\,\nabla\times\mathbf E$.
"""
function update_EB_explicit_leapfrog!(
        sim::ExplicitPICSimulation, dt::Float64;
        boundary_pin_cb::F = nothing,
    ) where {F}
    if sim.grid.is_gpu && !_IN_GPU_STREAM[]
        return _with_gpu_stream(sim.grid; sync_on_exit = true) do
            update_EB_explicit_leapfrog!(sim, dt; boundary_pin_cb = boundary_pin_cb)
        end
    end
    grid = sim.grid
    nsub = sim.solver_cfg.n_subcycle
    dts = dt / nsub
    t0 = sim.time
    cpml = sim.cpml
    has_sm = any(==(BC_SILVER_MULLER), sim.field_bc.lo) || any(==(BC_SILVER_MULLER), sim.field_bc.hi)
    for lev in 0:(n_levels(grid) - 1)
        inv_dx = inv_cell_size(grid, lev)
        cB = sim.center_B[lev + 1]
        nE = sim.node_E[lev + 1]
        cCurlE = sim.center_curl_E[lev + 1]
        nCurlB = sim.node_curl_B[lev + 1]
        J = sim.node_J[lev + 1]
        clamp_dom = (lev == 0)
        for sub in 1:nsub
            t_half = t0 + (sub - 0.5) * dts
            t_full = t0 + sub * dts
            curl_node_to_center!(nE, cCurlE, inv_dx; is_fake_2d = grid.is_fake_2d)
            cpml !== nothing && apply_cpml_curl_E!(cpml, grid, lev, nE, cCurlE, 0.5 * dts)
            AMReX.saxpy!(cB, -0.5 * dts, cCurlE, 0, 0, 3, 0)
            _apply_sim_center_B_bc!(sim, lev, cB; time = t_half, clamp_lev_boundary = clamp_dom)
            if boundary_pin_cb !== nothing
                boundary_pin_cb(sim, cB, lev, t_half, :B)
            end

            curl_center_to_node!(cB, nCurlB, inv_dx; is_fake_2d = grid.is_fake_2d)
            cpml !== nothing && apply_cpml_curl_B!(cpml, grid, lev, cB, nCurlB, dts)
            AMReX.saxpy!(nE, dts, nCurlB, 0, 0, 3, 0)
            AMReX.saxpy!(nE, -4π * dts, J, 0, 0, 3, 0)
            if has_sm && lev == 0
                apply_silver_muller_bc!(grid, lev, cB, nE, nCurlB, J, sim.field_bc, dts)
            else
                _apply_sim_node_E_bc!(sim, lev, nE; time = t_full, clamp_lev_boundary = clamp_dom)
            end
            if boundary_pin_cb !== nothing
                boundary_pin_cb(sim, nE, lev, t_full, :E)
            end

            curl_node_to_center!(nE, cCurlE, inv_dx; is_fake_2d = grid.is_fake_2d)
            cpml !== nothing && apply_cpml_curl_E!(cpml, grid, lev, nE, cCurlE, 0.5 * dts)
            AMReX.saxpy!(cB, -0.5 * dts, cCurlE, 0, 0, 3, 0)
            _apply_sim_center_B_bc!(sim, lev, cB; time = t_full, clamp_lev_boundary = clamp_dom)
            if boundary_pin_cb !== nothing
                boundary_pin_cb(sim, cB, lev, t_full, :B)
            end
        end
        _sync_node_B!(sim, lev; time = t0 + dt)
        AMReX.fill_boundary!(nE, geometry(grid, lev))
    end
    return nothing
end

"""
    explicit_cfl_dt(sim::ExplicitPICSimulation) -> Float64

Largest stable step for the explicit Maxwell update on the finest level,
`cfl * n_subcycle / sqrt(Σ 1/Δx_i²)` (light speed `c = 1`).
"""
function explicit_cfl_dt(sim::ExplicitPICSimulation)
    grid = sim.grid
    inv_dx = inv_cell_size(grid, finest_level(grid))
    s = inv_dx[1]^2 + (grid.ndim >= 2 ? inv_dx[2]^2 : 0.0) + (grid.ndim >= 3 ? inv_dx[3]^2 : 0.0)
    return sim.solver_cfg.cfl * sim.solver_cfg.n_subcycle / sqrt(s)
end

function _copy_fields!(dst, src)
    for lev in eachindex(src)
        AMReX.copy!(dst[lev], src[lev], 0, 0, 3, Int(AMReX.n_grow(src[lev])))
    end
    return
end

"""
    step_explicit_pic!(sim::ExplicitPICSimulation, dt::Float64)

One explicit full-PIC step (leapfrog or 2nd-order predictor-corrector, see
[`ExplicitSolverConfig`](@ref)), followed by a moment/energy refresh.
"""
function step_explicit_pic!(
        sim::ExplicitPICSimulation, dt::Float64;
        boundary_pin_cb::F = nothing,
    ) where {F}
    if sim.grid.is_gpu && !_IN_GPU_STREAM[]
        return _with_gpu_stream(sim.grid; sync_on_exit = true) do
            step_explicit_pic!(sim, dt; boundary_pin_cb = boundary_pin_cb)
        end
    end
    @timeit sim.timer "step_explicit_pic!" begin
        if sim.solver_cfg.use_predictor_corrector
            # Predictor: trial current at t^n without moving particles
            _copy_fields!(sim.center_B_n, sim.center_B)
            _copy_fields!(sim.node_B_n, sim.node_B)
            _copy_fields!(sim.node_E_n, sim.node_E)
            @timeit sim.timer "predictor" begin
                push_and_deposit_explicit!(sim, dt; trial_only = true)
                update_EB_explicit_leapfrog!(sim, dt; boundary_pin_cb = boundary_pin_cb)
            end
            # Time-centred fields: (X^n + X*) / 2, stored in node_E / node_B
            for lev in eachindex(sim.node_E)
                ng = Int(AMReX.n_grow(sim.node_E[lev]))
                AMReX.lincomb!(sim.node_E[lev], 0.5, sim.node_E[lev], 0, 0.5, sim.node_E_n[lev], 0, 0, 3, ng)
                AMReX.lincomb!(sim.node_B[lev], 0.5, sim.node_B[lev], 0, 0.5, sim.node_B_n[lev], 0, 0, 3, ng)
            end
            @timeit sim.timer "corrector" begin
                push_and_deposit_explicit!(sim, dt; node_E = sim.node_E, node_B = sim.node_B)
                if sim.has_inflow_injection
                    _inject_sim_inflow_particles!(sim, dt, sim.time + 0.5 * dt)
                end
                if sim.has_open_injection
                    _inject_sim_open_particles!(sim, dt)
                end
                _copy_fields!(sim.center_B, sim.center_B_n)
                _copy_fields!(sim.node_B, sim.node_B_n)
                _copy_fields!(sim.node_E, sim.node_E_n)
                update_EB_explicit_leapfrog!(sim, dt; boundary_pin_cb = boundary_pin_cb)
            end
        else
            @timeit sim.timer "push_and_deposit" begin
                push_and_deposit_explicit!(sim, dt)
                if sim.has_inflow_injection
                    _inject_sim_inflow_particles!(sim, dt, sim.time + 0.5 * dt)
                end
                if sim.has_open_injection
                    _inject_sim_open_particles!(sim, dt)
                end
            end
            @timeit sim.timer "update_EB" update_EB_explicit_leapfrog!(sim, dt; boundary_pin_cb = boundary_pin_cb)
        end
        if n_levels(sim.grid) > 1
            sync_amr_fields!(
                sim.grid, sim.center_B, sim.node_B, sim.node_E, sim.field_bc;
                time = sim.time + dt, disc_bc = sim.disc_bc, wave_bc = sim.wave_bc, b0 = sim.b0,
            )
        end
        if sim.body_reservoir !== nothing && (sim.step + 1) % max(1, sim.body_reservoir.cadence) == 0
            dt_res = max(1, sim.body_reservoir.cadence) * dt
            Bl = total_node_B!(sim.b0, sim.node_B)
            apply_body_reservoir!(
                sim.body_reservoir, sim.species, sim.grid, dt_res;
                node_E = sim.node_E, node_B = Bl, rng = sim.bc_rng,
            )
        end
        @timeit sim.timer "moments" sum_explicit_species_moments!(sim)
        sim.time += dt
        sim.step += 1
    end
    return nothing
end

"""
    reallocate_fields!(sim::ExplicitPICSimulation) -> ExplicitPICSimulation

Reallocate all per-level `MultiFab` field, predictor-corrector, scratch, moment, and
optional intrinsic `b0` buffers on `sim` to match the current `sim.grid` AMR hierarchy.
"""
function LingXiaoBase.reallocate_fields!(sim::ExplicitPICSimulation)
    grid = sim.grid
    nlev = n_levels(grid)
    nspec = length(sim.species)
    cmf(n) = [allocate_cell_mf(grid, l, n) for l in 0:(nlev - 1)]
    nmf(n) = [allocate_node_mf(grid, l, n) for l in 0:(nlev - 1)]

    sim.center_B = cmf(3)
    sim.node_B = nmf(3)
    sim.node_E = nmf(3)
    sim.node_J = nmf(3)
    sim.center_B_n = cmf(3)
    sim.node_B_n = nmf(3)
    sim.node_E_n = nmf(3)
    sim.center_curl_E = cmf(3)
    sim.node_curl_B = nmf(3)
    sim.smooth_scratch3 = nmf(3)
    sim.node_net_charge = nmf(1)
    sim.node_plasma = [nmf(nMoments) for _ in 1:(nspec + 1)]
    if sim.b0 !== nothing
        sim.b0 = IntrinsicB0Fields(grid, sim.b0.field)
    end
    if sim.cpml !== nothing
        sim.cpml = CPMLState(grid, sim.cpml.cfg)
    end
    return sim
end

function apply_node_B_bc!(
        sim::Union{HybridSimulation, ImplicitPICSimulation, ExplicitPICSimulation},
        lev::Int,
        node_B::AMReX.JlMultiFab = sim.node_B[lev + 1];
        clamp_lev_boundary::Bool = true,
    )
    return _apply_sim_node_B_bc!(sim, lev, node_B; clamp_lev_boundary = clamp_lev_boundary)
end

const _AnyPICSimulation = Union{HybridSimulation, ImplicitPICSimulation, ExplicitPICSimulation}
@inline LingXiaoBase.grid(sim::_AnyPICSimulation) = sim.grid
@inline LingXiaoBase.simulation_time(sim::_AnyPICSimulation) = sim.time
@inline LingXiaoBase.simulation_step(sim::_AnyPICSimulation) = sim.step
@inline LingXiaoBase.units(sim::_AnyPICSimulation) = sim.units

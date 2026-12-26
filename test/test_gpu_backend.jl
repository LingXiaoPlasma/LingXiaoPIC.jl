using Test
using Random
using Serialization
using AMReX
using Krylov
using Exosphere: Exosphere
using FastInterpolations
using LingXiaoBase
using Exosphere: Exosphere
using FastInterpolations
using LingXiaoBase: Bit
using LingXiaoPIC
using IonosphereElectrodynamics: IonosphereElectrodynamics
if !@isdefined(EnergyLogEntry)
    include(joinpath(@__DIR__, "test_helpers.jl"))
end

if AMReX.is_gpu_build() && !haskey(ENV, "LINGXIAO_PIC_GPU_PARITY_OUT")
    const _KA_MOD = Base.require(Base.PkgId(Base.UUID("63c18a36-062a-441e-b654-da1e3ab1ce7c"), "KernelAbstractions"))
    const _ADAPT_MOD = Base.require(Base.PkgId(Base.UUID("79e6a3ab-5dfb-504d-930d-738a2a938a0e"), "Adapt"))
    const _ATOMIX_MOD = Base.require(Base.PkgId(Base.UUID("a9b6321e-bd34-4604-b9c9-b65b8de01458"), "Atomix"))
    const _CUDA_MOD = Base.require(Base.PkgId(Base.UUID("052768ef-5323-5732-b1bb-66c8b64840ba"), "CUDA"))
    _CUDA_MOD.allowscalar(false)
end

if !AMReX.amrex_initialized()
    if AMReX.is_gpu_build()
        AMReX.amrex_init(; arena_init_size = 2 * 1024^3)
    else
        AMReX.amrex_init(false)
    end
end

function _dump_mf(mf::AMReX.JlMultiFab; nghost::Int = 0)
    AMReX.is_gpu_build() && AMReX.sync_julia_stream!()
    hmf = if AMReX.is_device_accessible(mf)
        AMReX.copy_mf_to_host!(AMReX.pinned_multifab(mf; nghost = nghost), mf; nghost = nghost, sync = true)
    else
        mf
    end
    nc = Int(AMReX.n_comp(mf))
    chunks = Pair{Int, Vector{Float64}}[]
    AMReX.each_fab(hmf; tiling = false) do mfi, vbx, arr
        gid = Int(AMReX.grid_index(mfi))
        rx, ry, rz = AMReX.bounds(vbx)
        vals = Float64[]
        sizehint!(vals, length(rx) * length(ry) * length(rz) * nc)
        @inbounds for c in 1:nc, k in rz, j in ry, i in rx
            push!(vals, arr[i, j, k, c])
        end
        push!(chunks, gid => vals)
    end
    sort!(chunks; by = first)
    out = Float64[]
    for (_, v) in chunks
        append!(out, v)
    end
    return out
end

function _dump_imf(imf::AMReX.JliMultiFab)
    AMReX.is_gpu_build() && AMReX.sync_julia_stream!()
    hmf = if AMReX.is_device_accessible(imf)
        AMReX.copy_mf_to_host!(AMReX.pinned_imultifab(imf; nghost = 0), imf; nghost = 0, sync = true)
    else
        imf
    end
    nc = Int(AMReX.n_comp(imf))
    chunks = Pair{Int, Vector{Int32}}[]
    AMReX.each_fab(hmf; tiling = false) do mfi, vbx, arr
        gid = Int(AMReX.grid_index(mfi))
        rx, ry, rz = AMReX.bounds(vbx)
        vals = Int32[]
        @inbounds for c in 1:nc, k in rz, j in ry, i in rx
            push!(vals, arr[i, j, k, c])
        end
        push!(chunks, gid => vals)
    end
    sort!(chunks; by = first)
    out = Int32[]
    for (_, v) in chunks
        append!(out, v)
    end
    return out
end

function _fill_analytic!(grid::PICGrid, mf::AMReX.JlMultiFab, off::Float64, fn; nghost::Int = 0)
    plo = prob_lo(grid, 0)
    dx = cell_size(grid, 0)
    is_f2d = grid.is_fake_2d
    hmf = grid.is_gpu ? AMReX.pinned_multifab(mf; nghost = nghost) : mf
    nc = Int(AMReX.n_comp(mf))
    AMReX.each_fab(hmf; tiling = false) do _, vbx, arr
        rx0, ry0, rz0 = AMReX.bounds(vbx)
        rx = (first(rx0) - nghost):(last(rx0) + nghost)
        ry = (first(ry0) - nghost):(last(ry0) + nghost)
        rz = is_f2d ? rz0 : ((first(rz0) - nghost):(last(rz0) + nghost))
        @inbounds for k in rz, j in ry, i in rx
            x = plo[1] + (i + off) * dx[1]
            y = plo[2] + (j + off) * dx[2]
            z = is_f2d ? 0.0 : (plo[3] + (k + off) * dx[3])
            v = fn(x, y, z)
            for c in 1:nc
                arr[i, j, k, c] = v[c]
            end
        end
    end
    if grid.is_gpu
        AMReX.copy_mf_to_device!(mf, hmf; nghost = nghost, sync = true)
    end
    return nothing
end

function _dump_explicit_state(sim::ExplicitPICSimulation)
    return Dict{String, Any}(
        "cB" => _dump_mf(sim.center_B[1]),
        "nB" => _dump_mf(sim.node_B[1]),
        "nE" => _dump_mf(sim.node_E[1]),
        "nJ" => _dump_mf(sim.node_J[1]),
        "mom" => _dump_mf(sim.node_plasma[end][1]),
        "net_q" => _dump_mf(sim.node_net_charge[1]),
        "eb" => calc_B_energy(sim.grid, sim.center_B),
        "ee" => calc_E_energy(sim.grid, sim.node_E),
        "ep" => sim.total_plasma_energy,
        "np" => Int[Int(AMReX.total_number_of_particles(sp.pc)) for sp in sim.species],
    )
end

function _dump_hybrid_state(sim::HybridSimulation)
    return Dict{String, Any}(
        "cB" => _dump_mf(sim.center_B[1]),
        "nB" => _dump_mf(sim.node_B[1]),
        "nE" => _dump_mf(sim.node_E[1]),
        "nJ" => _dump_mf(sim.node_J[1]),
        "cPe" => isempty(sim.center_Pe_state) ? Float64[] : _dump_mf(sim.center_Pe_state[1]),
        "mom" => _dump_mf(sim.node_plasma[end][1]),
        "eb" => calc_B_energy(sim.grid, sim.center_B),
        "ee" => calc_E_energy(sim.grid, sim.node_E),
        "ep" => sim.total_plasma_energy,
        "np" => Int[Int(AMReX.total_number_of_particles(sp.pc)) for sp in sim.species],
    )
end

function _run_stage41_parity_suite()
    res = Dict{String, Any}()

    # -----------------------------------------------------------------------
    # 1. All 12 grid_utility.jl operators (2D & 3D, multi-FAB)
    # -----------------------------------------------------------------------
    for (tag, ncells, mgs) in (("2d", (16, 12, 1), 8), ("3d", (12, 10, 8), 6))
        g = PICGrid(
            GridConfig(
                n_cells = ncells, prob_lo = (0.0, 0.0, 0.0), prob_hi = (2.0, 2.0, 2.0),
                is_periodic = (true, true, true), max_grid_size = mgs, n_ghost = 2,
            )
        )
        geom = geometry(g, 0)
        inv_dx = inv_cell_size(g, 0)

        c3 = allocate_cell_mf(g, 0, 3)
        n3 = allocate_node_mf(g, 0, 3)
        c1 = allocate_cell_mf(g, 0, 1)
        n1 = allocate_node_mf(g, 0, 1)
        out_c3 = allocate_cell_mf(g, 0, 3)
        out_n3 = allocate_node_mf(g, 0, 3)
        out_c1 = allocate_cell_mf(g, 0, 1)
        out_n1 = allocate_node_mf(g, 0, 1)
        sc_n3 = allocate_node_mf(g, 0, 3)
        tmp_c3 = allocate_cell_mf(g, 0, 3)

        _fill_analytic!(g, c3, 0.5, (x, y, z) -> (sin(π * x) * cos(π * y), cos(π * y) * sin(π * z + 0.3), sin(π * (x + y))))
        AMReX.fill_boundary!(c3, geom)
        _fill_analytic!(g, n3, 0.0, (x, y, z) -> (cos(π * x) * sin(π * y), sin(π * y) * cos(π * z + 0.2), cos(π * (x - y))))
        AMReX.fill_boundary!(n3, geom)
        _fill_analytic!(g, c1, 0.5, (x, y, z) -> (sin(π * x) + 0.5 * cos(π * y) + 0.25 * sin(π * z),))
        AMReX.fill_boundary!(c1, geom)
        _fill_analytic!(g, n1, 0.0, (x, y, z) -> (cos(π * x) + 0.5 * sin(π * y) + 0.25 * cos(π * z),))
        AMReX.fill_boundary!(n1, geom)

        curl_center_to_node!(c3, out_n3, inv_dx; is_fake_2d = g.is_fake_2d)
        res["op_$(tag)_curl_c2n"] = _dump_mf(out_n3)

        curl_node_to_center!(n3, out_c3, inv_dx; is_fake_2d = g.is_fake_2d)
        res["op_$(tag)_curl_n2c"] = _dump_mf(out_c3; nghost = 1)

        grad_center_to_node!(c1, out_n3, inv_dx; is_fake_2d = g.is_fake_2d)
        res["op_$(tag)_grad_c2n"] = _dump_mf(out_n3)

        grad_node_to_center!(n1, out_c3, inv_dx; is_fake_2d = g.is_fake_2d)
        res["op_$(tag)_grad_n2c"] = _dump_mf(out_c3)

        div_node_to_center!(n3, out_c1, inv_dx; is_fake_2d = g.is_fake_2d)
        res["op_$(tag)_div_n2c"] = _dump_mf(out_c1)

        div_center_to_node!(c3, out_n1, inv_dx; is_fake_2d = g.is_fake_2d)
        res["op_$(tag)_div_c2n"] = _dump_mf(out_n1)

        div_center_to_center!(c3, out_c1, inv_dx; is_fake_2d = g.is_fake_2d)
        res["op_$(tag)_div_c2c"] = _dump_mf(out_c1)

        lap_center_to_center!(c3, out_c3, inv_dx; is_fake_2d = g.is_fake_2d)
        res["op_$(tag)_lap_c2c"] = _dump_mf(out_c3)

        lap_node_to_node!(tmp_c3, n3, out_n3, inv_dx, geom; is_fake_2d = g.is_fake_2d)
        res["op_$(tag)_lap_n2n"] = _dump_mf(out_n3)

        average_center_to_node!(c3, out_n3; is_fake_2d = g.is_fake_2d)
        res["op_$(tag)_avg_c2n"] = _dump_mf(out_n3)

        average_node_to_center!(n3, out_c3; is_fake_2d = g.is_fake_2d, nghost = 1)
        res["op_$(tag)_avg_n2c"] = _dump_mf(out_c3; nghost = 1)

        AMReX.copy!(out_n3, n3, 0, 0, 3, 2)
        smooth_multifab!(out_n3, sc_n3, geom; di = 1, coef = 0.5, is_fake_2d = g.is_fake_2d, ndim = g.ndim)
        res["op_$(tag)_smooth"] = _dump_mf(out_n3)
    end

    # -----------------------------------------------------------------------
    # 2. Boundary Conditions & Grid Region Markers
    # -----------------------------------------------------------------------
    g_bc = PICGrid(
        GridConfig(
            n_cells = (12, 10, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (3.0, 2.5, 1.0),
            is_periodic = (false, false, true), max_grid_size = 6, n_ghost = 2,
        )
    )
    fbc = FieldBCConfig(
        lo = (BC_FIXED, BC_CONDUCTING, BC_PERIODIC),
        hi = (BC_OUTFLOW, BC_WAVE, BC_PERIODIC),
        fixed_E_lo = ((0.1, -0.2, 0.3), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        fixed_B_lo = ((0.0, 0.5, 1.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        wave_amp = (0.0, 0.2, 0.1), wave_freq = 2.0, wave_pol = 1,
    )
    cB_bc = allocate_cell_mf(g_bc, 0, 3)
    nB_bc = allocate_node_mf(g_bc, 0, 3)
    nE_bc = allocate_node_mf(g_bc, 0, 3)
    pe_bc = allocate_cell_mf(g_bc, 0, 1)
    _fill_analytic!(g_bc, cB_bc, 0.5, (x, y, z) -> (0.3 + 0.1 * x, -0.2 * y, 1.1))
    _fill_analytic!(g_bc, nB_bc, 0.0, (x, y, z) -> (0.25 + 0.1 * x, 0.1 * y, 0.9))
    _fill_analytic!(g_bc, nE_bc, 0.0, (x, y, z) -> (0.05 * x, 0.1 * y, -0.05))
    _fill_analytic!(g_bc, pe_bc, 0.5, (x, y, z) -> (1.0 + 0.1 * x + 0.05 * y,))

    apply_center_B_bc!(g_bc, 0, cB_bc, fbc; time = 0.25)
    apply_node_B_bc!(g_bc, 0, nB_bc, fbc)
    apply_node_E_bc!(g_bc, 0, nE_bc, fbc; time = 0.25)
    apply_pe_zero_gradient_bc!(g_bc, 0, pe_bc)
    res["bc_cB"] = _dump_mf(cB_bc; nghost = 1)
    res["bc_nB"] = _dump_mf(nB_bc; nghost = 1)
    res["bc_nE"] = _dump_mf(nE_bc; nghost = 1)
    res["bc_pe"] = _dump_mf(pe_bc; nghost = 1)

    acfg = AbsorbLayerConfig(
        thickness_hi = (0.8, 0.6, 0.0), sigma_max = 3.0, power = 2.0,
        B_ref = (0.0, 0.0, 1.0), E_ref = (0.0, 0.0, 0.0),
    )
    fbc_abs = FieldBCConfig(
        lo = (BC_OUTFLOW, BC_OUTFLOW, BC_PERIODIC),
        hi = (BC_ABSORB, BC_ABSORB, BC_PERIODIC),
    )
    apply_absorbing_layer!(g_bc, 0, cB_bc, nE_bc, fbc_abs, acfg, 0.05)
    res["bc_abs_cB"] = _dump_mf(cB_bc)
    res["bc_abs_nE"] = _dump_mf(nE_bc)

    # Fold wall ghost nodes test
    nfold = allocate_node_mf(g_bc, 0, 2; init_val = 0.0)
    _fill_analytic!(g_bc, nfold, 0.0, (x, y, z) -> (1.0 + x, 2.0 + y); nghost = 1)
    pbc_refl = ParticleBCConfig(
        lo = (PBC_REFLECT, PBC_REFLECT, PBC_PERIODIC),
        hi = (PBC_REFLECT, PBC_ABSORB, PBC_PERIODIC),
    )
    fold_wall_ghost_nodes!(g_bc, 0, nfold, pbc_refl)
    res["bc_fold"] = _dump_mf(nfold)
    nfold_vec = allocate_node_mf(g_bc, 0, 3; init_val = 0.0)
    _fill_analytic!(g_bc, nfold_vec, 0.0, (x, y, z) -> (1.0 + x, 2.0 + y, 3.0 + z); nghost = 1)
    fold_wall_ghost_nodes!(g_bc, 0, nfold_vec, pbc_refl; is_vector = true, zero_normal = false)
    res["bc_fold_jhat"] = _dump_mf(nfold_vec)

    # Mark node region bits + buffer particle prune/refresh + half-stage advance
    mark_node_region_bits!(g_bc, (x, y, z) -> (x >= 0.5 && x <= 2.5), (x, y, z) -> (x < 0.5 || x > 2.5))
    res["node_status_region"] = _dump_imf(g_bc.node_status[1])

    # Inflow & Open particle injection
    pbc_in = ParticleBCConfig(lo = (PBC_INFLOW, PBC_PERIODIC, PBC_PERIODIC), hi = (PBC_OUTFLOW, PBC_PERIODIC, PBC_PERIODIC))
    icfg_in = InflowBCConfig(lo = ([InflowSpeciesState(density = 1.0, u_bulk = (0.5, 0.0, 0.0), u_th = (0.1, 0.1, 0.1))], nothing, nothing))
    sp_in = PicParticles(g_bc, SpeciesConfig(name = "i", ppc = (2, 2, 1), u_th = (0.1, 0.1, 0.1)), 1)
    n_in = inject_inflow_particles!(sp_in, g_bc, pbc_in, icfg_in, 0.1; rng = MersenneTwister(11))
    update_position_to_half_stage!(sp_in, g_bc, 0.05; pbc = pbc_in)
    mom_in = allocate_node_mf(g_bc, 0, nMoments)
    nB_dummy = allocate_node_mf(g_bc, 0, 3)
    e_in = sum_moments!(sp_in, g_bc, [mom_in], [nB_dummy]; pbc = pbc_in)
    res["inflow_n"] = n_in
    res["inflow_e"] = e_in
    res["inflow_mom"] = _dump_mf(mom_in)

    pbc_open = ParticleBCConfig(lo = (PBC_OPEN, PBC_PERIODIC, PBC_PERIODIC), hi = (PBC_OPEN, PBC_PERIODIC, PBC_PERIODIC))
    g_open = PICGrid(GridConfig(n_cells = (8, 8, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (2.0, 2.0, 1.0), is_periodic = (false, true, true), max_grid_size = 8))
    hsim_open = HybridSimulation(g_open, [SpeciesConfig(name = "i", ppc = (2, 2, 1), u_th = (0.2, 0.2, 0.2))]; part_bc = pbc_open)
    init_particles_maxwellian!(hsim_open.species[1], g_open; rng = MersenneTwister(12))
    init_hybrid_fields!(hsim_open; B_fn = (x, y, z) -> (0.0, 0.0, 1.0))
    n_op = inject_open_particles!(hsim_open.species[1], g_open, pbc_open, hsim_open.node_plasma[1][1], 0.05; rng = MersenneTwister(13))
    res["open_n"] = n_op

    # -----------------------------------------------------------------------
    # 3. Explicit PIC Tests (orders 1-3, LF/PC, relativistic Boris/Vay/HC, CPML, SM, BeamIC, body)
    # -----------------------------------------------------------------------
    el_sp = SpeciesConfig(name = "e", charge = -1.0, mass = 1.0, ppc = (2, 2, 1), density = 0.08, u_bulk = (0.05, 0.0, 0.0), u_th = (0.05, 0.05, 0.05), quiet_start = true)
    ion_sp = SpeciesConfig(name = "i", charge = 1.0, mass = 4.0, ppc = (2, 2, 1), density = 0.08, u_bulk = (0.0, 0.0, 0.0), u_th = (0.02, 0.02, 0.02), quiet_start = true)

    for so in (1, 2, 3), pc in (false, true)
        (so > 1 && pc) && continue
        g_ex = PICGrid(GridConfig(n_cells = (16, 12, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (4.0, 3.0, 1.0), is_periodic = (true, true, true), max_grid_size = 8, n_ghost = max(2, so)))
        sim_ex = ExplicitPICSimulation(
            g_ex, [el_sp, ion_sp];
            solver_cfg = ExplicitSolverConfig(n_subcycle = 1, use_predictor_corrector = pc, smooth_current = (so == 1), n_smooth = 1, shape_order = so),
        )
        init_particles_maxwellian!(sim_ex.species[1], g_ex; rng = MersenneTwister(101))
        init_particles_maxwellian!(sim_ex.species[2], g_ex; rng = MersenneTwister(102))
        init_explicit_fields!(sim_ex; B_fn = (x, y, z) -> (0.0, 0.0, 0.1 * cos(0.5 * π * x)), E_fn = (x, y, z) -> (0.0, 0.05 * sin(0.5 * π * x), 0.0))
        dt_ex = 0.4 * explicit_cfl_dt(sim_ex)
        for _ in 1:4
            step_explicit_pic!(sim_ex, dt_ex)
        end
        res["ex_2d_so$(so)_pc$(pc)"] = _dump_explicit_state(sim_ex)
    end

    # Relativistic pushers: Boris, Vay, Higuera-Cary in 3D + Silver-Muller
    for pusher in (PUSHER_BORIS, PUSHER_VAY, PUSHER_HIGUERA_CARY)
        g_rel = PICGrid(
            GridConfig(
                n_cells = (8, 8, 8), prob_lo = (0.0, 0.0, 0.0), prob_hi = (2.0, 2.0, 2.0),
                is_periodic = (false, true, true), max_grid_size = 4, n_ghost = 2,
            )
        )
        el_rel = SpeciesConfig(name = "e", charge = -1.0, mass = 1.0, ppc = (1, 1, 1), density = 0.05, u_bulk = (0.3, 0.1, -0.2), u_th = (0.1, 0.1, 0.1))
        fbc_sm = FieldBCConfig(lo = (BC_SILVER_MULLER, BC_PERIODIC, BC_PERIODIC), hi = (BC_SILVER_MULLER, BC_PERIODIC, BC_PERIODIC))
        pbc_sm = ParticleBCConfig(lo = (PBC_REFLECT, PBC_PERIODIC, PBC_PERIODIC), hi = (PBC_ABSORB, PBC_PERIODIC, PBC_PERIODIC))
        sim_rel = ExplicitPICSimulation(
            g_rel, [el_rel];
            solver_cfg = ExplicitSolverConfig(relativistic = true, pusher = pusher),
            field_bc = fbc_sm, part_bc = pbc_sm,
        )
        init_particles_maxwellian!(sim_rel.species[1], g_rel; rng = MersenneTwister(201))
        init_explicit_fields!(sim_rel; B_fn = (x, y, z) -> (0.0, 0.0, 0.2), E_fn = (x, y, z) -> (0.0, 0.05 * sin(π * x), 0.0))
        dt_r = 0.3 * explicit_cfl_dt(sim_rel)
        for _ in 1:3
            step_explicit_pic!(sim_rel, dt_r)
        end
        res["ex_3d_$(pusher)"] = _dump_explicit_state(sim_rel)
    end

    # CPML + BeamIC + conducting body
    g_cpml = PICGrid(
        GridConfig(
            n_cells = (16, 12, 1), prob_lo = (-2.0, -1.5, 0.0), prob_hi = (2.0, 1.5, 1.0),
            is_periodic = (false, false, true), max_grid_size = 8, n_ghost = 2,
            use_body = true, body_center = (0.0, 0.0, 0.0), body_radius = 0.4, body_field_bc = BODY_CONDUCTING,
        )
    )
    sim_cpml = ExplicitPICSimulation(
        g_cpml, [SpeciesConfig(name = "e", charge = -1.0, mass = 1.0, ppc = (2, 2, 1), density = 0.05, u_th = (0.05, 0.05, 0.05))];
        field_bc = FieldBCConfig(lo = (BC_OUTFLOW, BC_OUTFLOW, BC_PERIODIC), hi = (BC_OUTFLOW, BC_OUTFLOW, BC_PERIODIC), body_mode = BODY_CONDUCTING),
        part_bc = ParticleBCConfig(lo = (PBC_ABSORB, PBC_REFLECT, PBC_PERIODIC), hi = (PBC_ABSORB, PBC_REFLECT, PBC_PERIODIC), absorb_at_body = false),
        cpml_cfg = CPMLConfig(n_cells_lo = (4, 3, 0), n_cells_hi = (4, 3, 0)),
    )
    apply_initial_condition!(
        sim_cpml, BeamIC(species = 1, ratio = 0.25, velocity = (0.2, 0.0, 0.0));
        rng = MersenneTwister(301),
        B_fn = (x, y, z) -> (0.0, 0.0, 0.1), E_fn = (x, y, z) -> (0.0, 0.05 * exp(-(x^2 + y^2)), 0.0),
    )
    dt_c = 0.4 * explicit_cfl_dt(sim_cpml)
    for _ in 1:3
        step_explicit_pic!(sim_cpml, dt_c)
    end
    res["ex_cpml_beam_body"] = _dump_explicit_state(sim_cpml)

    # -----------------------------------------------------------------------
    # 4. Hybrid PIC Tests (RK4, SSPRK3, PC, Hall, Upwind, Pe eq, B0, Regional, Hyp divB, Coils)
    # -----------------------------------------------------------------------
    g_hyb = PICGrid(
        GridConfig(
            n_cells = (16, 12, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (4.0, 3.0, 1.0),
            is_periodic = (true, true, true), max_grid_size = 8, n_ghost = 2,
        )
    )
    hyb_sp = SpeciesConfig(name = "ion", charge = 1.0, mass = 1.0, ppc = (2, 2, 1), density = 1.0, u_bulk = (0.1, -0.05, 0.0), u_th = (0.15, 0.15, 0.15), quiet_start = true)

    # 4a: RK4 + Hall + Fluid Pe (advection, Spitzer + aligned conduction, e-i heating) + hyp divB + smooth
    hcfg_4a = HybridSolverConfig(
        use_rk4 = true, n_subcycle = 2, use_hall = true,
        eta_resistivity = 1.0e-3, eta_hyper = 5.0e-4,
        electron_temperature = 0.2, use_electron_pressure_eq = true,
        heat_cond_kappa0 = 0.01, field_aligned_conduction = true, field_aligned_fraction = 0.8,
        ei_collision_rate = 0.05, smooth_moments = true, smooth_E = true,
        use_hyperbolic_divB_cleaning = true,
    )
    hsim_4a = HybridSimulation(g_hyb, [hyb_sp]; solver_cfg = hcfg_4a)
    init_particles_maxwellian!(hsim_4a.species[1], g_hyb; rng = MersenneTwister(401))
    init_hybrid_fields!(hsim_4a; B_fn = (x, y, z) -> (1.0, 0.1 * sin(0.5 * π * x), 0.1 * cos(0.5 * π * y)))
    dt_4a, nsub_4a = calc_hybrid_dt_and_subcycle(hsim_4a)
    res["hyb_4a_dt_nsub"] = (dt_4a, nsub_4a)
    for _ in 1:3
        step_hybrid!(hsim_4a, 0.02)
    end
    res["hyb_4a"] = _dump_hybrid_state(hsim_4a)

    # 4b: SSPRK3 + Predictor-Corrector + MUSCL Upwind + Polytropic Pe
    hcfg_4b = HybridSolverConfig(
        use_rk4 = false, use_predictor_corrector = true, n_subcycle = 2,
        use_hall = true, electron_temperature = 0.15, use_upwind = true,
        upwind_limiter_theta = 1.0, upwind_whistler_coef = 0.5,
    )
    hsim_4b = HybridSimulation(g_hyb, [hyb_sp]; solver_cfg = hcfg_4b)
    init_particles_maxwellian!(hsim_4b.species[1], g_hyb; rng = MersenneTwister(402))
    init_hybrid_fields!(hsim_4b; B_fn = (x, y, z) -> (0.8, 0.15 * tanh(x - 2.0), 0.3))
    for _ in 1:3
        step_hybrid!(hsim_4b, 0.02)
    end
    res["hyb_4b"] = _dump_hybrid_state(hsim_4b)

    # 4c: 3D Hybrid + Dipole B0 + Conducting Body + Regional Dissipation + External Coils
    g_3d = PICGrid(
        GridConfig(
            n_cells = (8, 8, 8), prob_lo = (-2.0, -2.0, -2.0), prob_hi = (2.0, 2.0, 2.0),
            is_periodic = (false, false, false), max_grid_size = 4, n_ghost = 2,
            use_body = true, body_center = (0.0, 0.0, 0.0), body_radius = 0.6, body_field_bc = BODY_CONDUCTING,
        )
    )
    dip = DipoleB0((0.0, 0.0, 0.0), (0.0, 0.0, -1.0))
    reg = RegionalDissipation(shape = BoxShape((-1.0, -1.0, -1.0), (1.0, 1.0, 1.0)), eta = 0.01, eta_hyper = 0.002)
    hcfg_3d = HybridSolverConfig(
        use_rk4 = true, n_subcycle = 1, use_hall = true,
        regional_dissipation = [reg], electron_temperature = 0.1, shape_order = 2,
    )
    fbc_3d = FieldBCConfig(
        lo = (BC_OUTFLOW, BC_OUTFLOW, BC_OUTFLOW), hi = (BC_OUTFLOW, BC_OUTFLOW, BC_OUTFLOW),
        body_mode = BODY_CONDUCTING,
    )
    pbc_3d = ParticleBCConfig(
        lo = (PBC_REFLECT, PBC_REFLECT, PBC_REFLECT), hi = (PBC_REFLECT, PBC_REFLECT, PBC_REFLECT),
        absorb_at_body = true,
    )
    hsim_3d = HybridSimulation(
        g_3d, [SpeciesConfig(name = "i", ppc = (1, 1, 1), density = 1.0, u_th = (0.1, 0.1, 0.1))];
        solver_cfg = hcfg_3d, field_bc = fbc_3d, part_bc = pbc_3d, intrinsic_field = dip,
    )
    init_particles_maxwellian!(hsim_3d.species[1], g_3d; rng = MersenneTwister(403))
    init_hybrid_fields!(hsim_3d; B_fn = (x, y, z) -> (0.0, 0.0, 0.1))
    for _ in 1:3
        step_hybrid!(hsim_3d, 0.01)
    end
    res["hyb_3d_b0_body_reg"] = _dump_hybrid_state(hsim_3d)
    res["hyb_3d_b0_e"] = calc_B0_energy(g_3d, hsim_3d.b0)

    # External Coil Field
    coil = ExternalCoilField(
        loops = [CoilLoop(center = (0.0, 0.0, 0.0), axis = (0.0, 0.0, 1.0), radius = 1.0, kI0 = 1.0, core_radius = 0.1)],
        waveforms = [CoilWaveform()],
    )
    cB_ext = [allocate_cell_mf(g_3d, 0, 3)]
    nB_ext = [allocate_node_mf(g_3d, 0, 3)]
    nE_ext = [allocate_node_mf(g_3d, 0, 3)]
    populate_coil_fields!(g_3d, coil, cB_ext, nB_ext, nE_ext, 0.2)
    res["coil_cB"] = _dump_mf(cB_ext[1])
    res["coil_nE"] = _dump_mf(nE_ext[1])

    # Prune & refresh buffer particles
    g_buf = PICGrid(GridConfig(n_cells = (8, 8, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (2.0, 2.0, 1.0), is_periodic = (true, true, true), max_grid_size = 8))
    mark_node_region_bits!(g_buf, (x, y, z) -> x < 1.0, (x, y, z) -> x >= 1.0)
    # Mark half cells active and half buffer
    cs_buf = g_buf.cell_status[1]
    hmf_cs = g_buf.is_gpu ? AMReX.pinned_imultifab(cs_buf) : cs_buf
    g_buf.is_gpu && AMReX.copy_mf_to_host!(hmf_cs, cs_buf; nghost = 0, sync = true)
    AMReX.each_fab(hmf_cs; tiling = false) do _, vbx, arr
        rx, ry, rz = AMReX.bounds(vbx)
        for k in rz, j in ry, i in rx
            st = arr[i, j, k, 1]
            arr[i, j, k, 1] = i < 4 ? Bit.set_kinetic_active(st) : Bit.set_kinetic_buffer(st)
        end
    end
    g_buf.is_gpu && AMReX.copy_mf_to_device!(cs_buf, hmf_cs; nghost = 0, sync = true)
    sp_buf = PicParticles(g_buf, SpeciesConfig(name = "i", ppc = (2, 2, 1), density = 1.0, u_th = (0.1, 0.1, 0.1)), 1)
    rho_mf = [allocate_cell_mf(g_buf, 0, 1; init_val = 1.0)]
    u_mf = [allocate_cell_mf(g_buf, 0, 3; init_val = 0.05)]
    uth_mf = [allocate_cell_mf(g_buf, 0, 3; init_val = 0.1)]
    n_p1 = populate_cells_from_arrays!(sp_buf, g_buf, rho_mf, u_mf, uth_mf, st -> Bit.is_kinetic_active(st); rng = MersenneTwister(501))
    n_p2 = prune_and_refresh_buffer_particles!(sp_buf, g_buf, rho_mf, u_mf, uth_mf; rng = MersenneTwister(502))
    res["buf_counts"] = (n_p1, n_p2, Int(AMReX.total_number_of_particles(sp_buf.pc)))

    return res
end

function _dump_implicit_state(sim::ImplicitPICSimulation)
    return Dict{String, Any}(
        "cB" => _dump_mf(sim.center_B[1]),
        "nB" => _dump_mf(sim.node_B[1]),
        "nE" => _dump_mf(sim.node_E[1]),
        "nEth" => _dump_mf(sim.node_E_theta[1]),
        "nJhat" => _dump_mf(sim.node_J_hat[1]),
        "nJtot" => _dump_mf(sim.node_J_tot[1]),
        "mom" => _dump_mf(sim.node_plasma[end][1]),
        "net_q" => _dump_mf(sim.node_net_charge[1]),
        "eb" => calc_B_energy(sim.grid, sim.center_B),
        "ee" => calc_E_energy(sim.grid, sim.node_E),
        "ep" => sim.total_plasma_energy,
        "np" => Int[Int(AMReX.total_number_of_particles(sp.pc)) for sp in sim.species],
    )
end

function _owned_moment_totals(sp::PicParticles, g::PICGrid)
    nlev = n_levels(g)
    mom = [allocate_node_mf(g, l, nMoments) for l in 0:(nlev - 1)]
    b_zero = [allocate_node_mf(g, l, 3; init_val = 0.0) for l in 0:(nlev - 1)]
    ke = sum_moments!(sp, g, mom, b_zero; convert_to_fluid = false)
    ns_mf = g.node_status[1]
    hm_ns = g.is_gpu ? AMReX.pinned_imultifab(ns_mf; nghost = 0) : ns_mf
    g.is_gpu && AMReX.copy_mf_to_host!(hm_ns, ns_mf; nghost = 0, sync = true)
    hm_m = g.is_gpu ? AMReX.pinned_multifab(mom[1]; nghost = 0) : mom[1]
    g.is_gpu && AMReX.copy_mf_to_host!(hm_m, mom[1]; nghost = 0, sync = true)
    vol = cell_volume(g, 0)
    mass_fac = sp.qom_sign * (sp.config.is_neutral ? sp.mass : (sp.mass / abs(sp.charge)))
    mx = 0.0; my = 0.0; mz = 0.0
    pxx = 0.0; pyy = 0.0; pzz = 0.0
    rho_tot = 0.0
    AMReX.each_fab(hm_m; tiling = false) do mfi, vbx, arr
        ns_arr = AMReX.iarray4(hm_ns, mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        @inbounds for k in rz, j in ry, i in rx
            Bit.is_owner(ns_arr[i, j, k, 1]) || continue
            rho_tot += arr[i, j, k, iRho_] * vol
            mx += arr[i, j, k, iMx_] * vol * mass_fac
            my += arr[i, j, k, iMy_] * vol * mass_fac
            mz += arr[i, j, k, iMz_] * vol * mass_fac
            pxx += arr[i, j, k, iPxx_] * vol * mass_fac
            pyy += arr[i, j, k, iPyy_] * vol * mass_fac
            pzz += arr[i, j, k, iPzz_] * vol * mass_fac
        end
    end
    return (
        rho = rho_tot,
        mom = (mx, my, mz),
        ke = ke,
        pdiag = (pxx, pyy, pzz),
    )
end

function _run_stage42_parity_suite()
    res = Dict{String, Any}()

    sp2d_cfgs = [
        SpeciesConfig(name = "e", charge = -1.0, mass = 0.04, ppc = (3, 3, 1), density = 1.0, u_bulk = (0.05, 0.0, 0.02), u_th = (0.12, 0.12, 0.12)),
        SpeciesConfig(name = "i", charge = 1.0, mass = 1.0, ppc = (3, 3, 1), density = 1.0, u_bulk = (-0.01, 0.02, 0.0), u_th = (0.03, 0.03, 0.03)),
    ]

    # 1. All 6 preconditioners + BiCGSTAB + divE_cleaning (:gmres & :mlmg) on 2D multi-FAB
    for (tag, ptype, ktype, do_sm, div_sol) in (
            ("none_gmres", PRECOND_NONE, SOLVER_GMRES, false, :gmres),
            ("diag_bicg", PRECOND_DIAG, SOLVER_BICGSTAB, false, :gmres),
            ("bj_gmres", PRECOND_BLOCK_JACOBI, SOLVER_GMRES, true, :gmres),
            ("dilu_gmres", PRECOND_DILU, SOLVER_GMRES, false, :mlmg),
            ("mbilu_gmres", PRECOND_MBILU, SOLVER_GMRES, false, :gmres),
            ("bilu_gmres", PRECOND_BILU, SOLVER_GMRES, true, :mlmg),
        )
        g = PICGrid(
            GridConfig(
                n_cells = (10, 8, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (5.0, 4.0, 1.0),
                is_periodic = (true, true, true), max_grid_size = 5, n_ghost = 2,
            )
        )
        cfg = ImplicitSolverConfig(
            tol = 1.0e-12, max_iter = 200,
            krylov_type = ktype, precond_type = ptype,
            smooth_E = do_sm, n_smooth_E = 1, coef_smooth_E = 0.5,
            correct_divE = true, divE_solver = div_sol, divE_tol = 1.0e-11, n_divE_iter = 4,
            use_curl_upwind_B = (tag == "bj_gmres"),
            use_hyperbolic_divB_cleaning = (tag == "bj_gmres"),
        )
        isim = ImplicitPICSimulation(g, sp2d_cfgs; solver_cfg = cfg)
        init_particles_maxwellian!(isim.species[1], g; rng = MersenneTwister(1101))
        init_particles_maxwellian!(isim.species[2], g; rng = MersenneTwister(1102))
        init_implicit_fields!(
            isim;
            B_fn = (x, y, z) -> (0.05 * sin(2π * y / 4.0), 0.0, 0.8 + 0.08 * cos(2π * x / 5.0)),
            E_fn = (x, y, z) -> (0.02 * cos(2π * x / 5.0), 0.01 * sin(2π * y / 4.0), 0.0),
        )
        for _ in 1:2
            step_implicit_pic!(isim, 0.05)
        end
        d = _dump_implicit_state(isim)
        d["dt_cfl"] = calc_implicit_dt(isim)
        res["imp_2d_$(tag)"] = d
    end

    # 2. Relativistic Vay implicit PIC + solve_em = false + DipoleB0 + conducting body
    g_rel = PICGrid(
        GridConfig(
            n_cells = (8, 8, 1), prob_lo = (-2.0, -2.0, -1.0), prob_hi = (2.0, 2.0, 1.0),
            is_periodic = (false, false, true), max_grid_size = 8, n_ghost = 2,
            use_body = true, body_center = (0.0, 0.0, 0.0), body_radius = 0.55,
        )
    )
    cfg_rel = ImplicitSolverConfig(
        tol = 1.0e-11, relativistic = true, pusher = PUSHER_VAY, precond_type = PRECOND_BLOCK_JACOBI,
    )
    isim_rel = ImplicitPICSimulation(
        g_rel, sp2d_cfgs;
        solver_cfg = cfg_rel,
        field_bc = FieldBCConfig(
            lo = (BC_CONDUCTING, BC_CONDUCTING, BC_PERIODIC),
            hi = (BC_CONDUCTING, BC_CONDUCTING, BC_PERIODIC),
        ),
        part_bc = ParticleBCConfig(
            lo = (PBC_REFLECT, PBC_REFLECT, PBC_PERIODIC),
            hi = (PBC_REFLECT, PBC_REFLECT, PBC_PERIODIC),
            absorb_at_body = true,
        ),
        intrinsic_field = DipoleB0((0.0, 0.0, 0.0), (0.0, 0.0, -0.5)),
    )
    init_particles_maxwellian!(isim_rel.species[1], g_rel; rng = MersenneTwister(1201))
    init_particles_maxwellian!(isim_rel.species[2], g_rel; rng = MersenneTwister(1202))
    init_implicit_fields!(isim_rel; B_fn = (x, y, z) -> (0.0, 0.0, 0.1))
    for _ in 1:2
        step_implicit_pic!(isim_rel, 0.04)
    end
    res["imp_2d_rel_b0_body"] = _dump_implicit_state(isim_rel)

    # Frozen EM step (solve_em = false)
    cfg_frozen = ImplicitSolverConfig(solve_em = false)
    isim_frz = ImplicitPICSimulation(
        g_rel, sp2d_cfgs; solver_cfg = cfg_frozen,
        part_bc = ParticleBCConfig(
            lo = (PBC_REFLECT, PBC_REFLECT, PBC_PERIODIC),
            hi = (PBC_REFLECT, PBC_REFLECT, PBC_PERIODIC),
        ),
    )
    init_particles_maxwellian!(isim_frz.species[1], g_rel; rng = MersenneTwister(1203))
    init_particles_maxwellian!(isim_frz.species[2], g_rel; rng = MersenneTwister(1204))
    init_implicit_fields!(isim_frz; B_fn = (x, y, z) -> (0.0, 0.0, 0.5), E_fn = (x, y, z) -> (0.05, 0.0, 0.0))
    step_implicit_pic!(isim_frz, 0.04)
    res["imp_2d_frozen"] = _dump_implicit_state(isim_frz)

    # 3. active_only region Dirichlet lifting parity
    g_act = PICGrid(
        GridConfig(
            n_cells = (12, 8, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (6.0, 4.0, 1.0),
            is_periodic = (true, true, true), max_grid_size = 6, n_ghost = 2,
        )
    )
    mark_node_region_bits!(g_act, (x, y, z) -> (1.5 <= x <= 4.5), (x, y, z) -> false)
    isim_act = ImplicitPICSimulation(
        g_act, sp2d_cfgs;
        solver_cfg = ImplicitSolverConfig(tol = 1.0e-12, smooth_E = true, correct_divE = false),
    )
    init_particles_maxwellian!(isim_act.species[1], g_act; rng = MersenneTwister(1251))
    init_particles_maxwellian!(isim_act.species[2], g_act; rng = MersenneTwister(1252))
    init_implicit_fields!(isim_act; B_fn = (x, y, z) -> (0.0, 0.0, 0.5))
    bEth = [allocate_node_mf(g_act, 0, 3; init_val = 0.0)]
    _fill_analytic!(g_act, bEth[1], 0.0, (x, y, z) -> (0.03 * sin(2π * y / 4.0), -0.02, 0.0); nghost = 2)
    step_implicit_pic!(isim_act, 0.04; active_only = true, boundary_E_theta = bEth)
    res["imp_2d_active_only"] = _dump_implicit_state(isim_act)

    # 4. 3D Implicit PIC (243-comp mass matrix, PRECOND_BILU & :mlmg divE cleaning)
    g_3d = PICGrid(
        GridConfig(
            n_cells = (6, 6, 6), prob_lo = (0.0, 0.0, 0.0), prob_hi = (3.0, 3.0, 3.0),
            is_periodic = (true, true, true), max_grid_size = 6, n_ghost = 2,
        )
    )
    sp3d_cfgs = [
        SpeciesConfig(name = "e", charge = -1.0, mass = 0.05, ppc = (2, 2, 2), density = 1.0, u_th = (0.1, 0.1, 0.1)),
        SpeciesConfig(name = "i", charge = 1.0, mass = 1.0, ppc = (2, 2, 2), density = 1.0, u_th = (0.03, 0.03, 0.03)),
    ]
    isim_3d = ImplicitPICSimulation(
        g_3d, sp3d_cfgs;
        solver_cfg = ImplicitSolverConfig(
            tol = 1.0e-12, precond_type = PRECOND_BILU,
            correct_divE = true, divE_solver = :mlmg, divE_tol = 1.0e-11, n_divE_iter = 3,
        ),
    )
    init_particles_maxwellian!(isim_3d.species[1], g_3d; rng = MersenneTwister(1301))
    init_particles_maxwellian!(isim_3d.species[2], g_3d; rng = MersenneTwister(1302))
    init_implicit_fields!(
        isim_3d;
        B_fn = (x, y, z) -> (0.05 * sin(2π * z / 3.0), 0.0, 0.7),
        E_fn = (x, y, z) -> (0.02 * sin(2π * x / 3.0), 0.0, 0.0),
    )
    for _ in 1:2
        step_implicit_pic!(isim_3d, 0.04)
    end
    res["imp_3d_bilu_mlmg"] = _dump_implicit_state(isim_3d)

    # 5. Mode 2: Charge-conserving nonlinear implicit PIC (2D AA, 2D JFNK, 3D AA)
    for (tag, use_jfnk) in (("cc_2d_aa", false), ("cc_2d_jfnk", true))
        g_cc = PICGrid(
            GridConfig(
                n_cells = (8, 6, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (4.0, 3.0, 1.0),
                is_periodic = (true, true, true), max_grid_size = 4, n_ghost = 2,
            )
        )
        cfg_cc = ImplicitSolverConfig(
            tol = 1.0e-12, nl_tol = 1.0e-11, nl_max_iter = 12,
            charge_conserving = true, use_jfnk = use_jfnk, anderson_m = 4,
            smooth_E = true, precond_type = PRECOND_BLOCK_JACOBI,
        )
        isim_cc = ImplicitPICSimulation(g_cc, sp2d_cfgs; solver_cfg = cfg_cc)
        init_particles_maxwellian!(isim_cc.species[1], g_cc; rng = MersenneTwister(1401))
        init_particles_maxwellian!(isim_cc.species[2], g_cc; rng = MersenneTwister(1402))
        init_implicit_fields!(isim_cc; B_fn = (x, y, z) -> (0.0, 0.0, 0.6), E_fn = (x, y, z) -> (0.02 * sin(2π * x / 4.0), 0.0, 0.0))
        step_implicit_pic!(isim_cc, 0.04)
        res["imp_$(tag)"] = _dump_implicit_state(isim_cc)
    end

    g_cc3 = PICGrid(
        GridConfig(
            n_cells = (6, 6, 6), prob_lo = (0.0, 0.0, 0.0), prob_hi = (3.0, 3.0, 3.0),
            is_periodic = (true, true, true), max_grid_size = 6, n_ghost = 2,
        )
    )
    isim_cc3 = ImplicitPICSimulation(
        g_cc3, sp3d_cfgs;
        solver_cfg = ImplicitSolverConfig(
            tol = 1.0e-12, nl_tol = 1.0e-11, nl_max_iter = 10,
            charge_conserving = true, anderson_m = 4,
        ),
    )
    init_particles_maxwellian!(isim_cc3.species[1], g_cc3; rng = MersenneTwister(1411))
    init_particles_maxwellian!(isim_cc3.species[2], g_cc3; rng = MersenneTwister(1412))
    init_implicit_fields!(isim_cc3; B_fn = (x, y, z) -> (0.0, 0.0, 0.6))
    step_implicit_pic!(isim_cc3, 0.04)
    res["imp_cc_3d"] = _dump_implicit_state(isim_cc3)

    return res
end

function _compare_values(key::String, gval, rval; rtol::Float64 = 1.0e-11, atol::Float64 = 1.0e-12)
    return if rval isa AbstractArray{<:AbstractFloat}
        @test length(gval) == length(rval)
        @test isapprox(gval, rval; rtol = rtol, atol = atol)
    elseif rval isa AbstractArray
        @test gval == rval
    elseif rval isa Tuple
        @test length(gval) == length(rval)
        for (a, b) in zip(gval, rval)
            if b isa AbstractFloat
                @test isapprox(a, b; rtol = rtol, atol = atol)
            else
                @test a == b
            end
        end
    elseif rval isa Dict
        @test keys(gval) == keys(rval)
        for subk in sort!(collect(keys(rval)))
            @testset "$subk" begin
                _compare_values("$(key)/$(subk)", gval[subk], rval[subk]; rtol = rtol, atol = atol)
            end
        end
    elseif rval isa AbstractFloat
        @test isapprox(gval, rval; rtol = rtol, atol = atol)
    else
        @test gval == rval
    end
end

function _fill_level_analytic!(mf::AMReX.JlMultiFab, plo, dx, off::Float64, is_f2d::Bool, fn)
    hmf = AMReX.is_host_accessible(mf) ? mf : AMReX.pinned_multifab(mf; nghost = 0)
    nc = Int(AMReX.n_comp(mf))
    AMReX.each_fab(hmf; tiling = false) do _, vbx, arr
        rx, ry, rz = AMReX.bounds(vbx)
        @inbounds for k in rz, j in ry, i in rx
            x = plo[1] + (i + off) * dx[1]
            y = plo[2] + (j + off) * dx[2]
            z = is_f2d ? 0.0 : plo[3] + (k + off) * dx[3]
            val = fn(x, y, z)
            for c in 1:nc
                arr[i, j, k, c] = Float64(val[c])
            end
        end
    end
    if !AMReX.is_host_accessible(mf)
        AMReX.copy_mf_to_device!(mf, hmf; nghost = 0, sync = true)
    end
    return nothing
end

function _run_stage43_parity_suite()
    res = Dict{String, Any}()

    # 1. Interpolation & VectorFieldInterpolant
    g_interp = PICGrid(
        GridConfig(
            n_cells = (8, 6, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (4.0, 3.0, 1.0),
            is_periodic = (true, true, true), max_grid_size = 4, n_ghost = 1,
        )
    )
    mf_B = LingXiaoPIC.allocate_cell_mf(g_interp, 0, 3, 1)
    _fill_analytic!(g_interp, mf_B, 0.5, (x, y, z) -> (1.0 + 0.2 * x, -0.5 + 0.3 * y, 0.25))
    axes2d, data2d = extract_level_grid_data(g_interp, mf_B; lev = 0, comp = 2)
    itp = build_vector_field_interpolant(g_interp, mf_B; lev = 0)
    res["interp_data"] = data2d
    res["interp_axes_len"] = (length(axes2d[1]), length(axes2d[2]))
    res["interp_eval"] = collect(itp(1.75, 1.25, 0.0))

    # 2. Exosphere (ExosphereModel & AbstractNeutralModel kinematics)
    us = NormalizedUnits()
    exo_m = exosphere(
        us; planet_radius = 0.25,
        components = [NeutralComponent(profile = :exponential, n0 = 2.5, H = 5.0, T = 0.05)],
    )
    g_exo = PICGrid(
        GridConfig(
            n_cells = (6, 6, 1), prob_lo = (-1.5, -1.5, 0.0), prob_hi = (1.5, 1.5, 1.0),
            is_periodic = (false, false, true), max_grid_size = 6,
        )
    )
    neu_m = build_neutral_average(g_exo, exo_m)
    res["exo_model_neu"] = _dump_mf(neu_m[1])

    ng = Exosphere.CartesianNeutralGrid((-1.25, -1.25, -0.5), (0.5, 0.5, 1.0), (6, 6, 2))
    g_neu = Exosphere.GriddedNeutralField(ng, 1; masses = [1.0], two_way = false)
    g_neu.n .= 3.0
    g_neu.T .= 0.1
    g_neu.u .= Ref(LingXiaoPIC.SVector{3, Float64}(0.2, -0.1, 0.0))
    neu_g = build_neutral_average(g_exo, g_neu)
    nkin_g = build_neutral_kinematics(g_exo, g_neu)
    res["exo_grid_neu"] = _dump_mf(neu_g[1])
    res["exo_grid_nkin"] = _dump_mf(nkin_g[1])

    # 3. Reactions set_source! (ChemistryReaction + ExosphereModel) & emission_shell_weights
    g_rx = PICGrid(
        GridConfig(
            n_cells = (8, 4, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (4.0, 2.0, 1.0),
            is_periodic = (true, true, true), max_grid_size = 4,
        )
    )
    sp_A = SpeciesConfig(name = "A+", charge = 1.0, mass = 2.0, ppc = (2, 2, 1), density = 2.0, u_bulk = (0.3, 0.0, 0.0), u_th = (0.02, 0.02, 0.02))
    sp_B = SpeciesConfig(name = "B+", charge = 1.0, mass = 4.0, ppc = (1, 1, 1), density = 1.0e-3, u_th = (0.01, 0.01, 0.01))
    hsim_rx = HybridSimulation(g_rx, [sp_A, sp_B]; solver_cfg = HybridSolverConfig(electron_temperature = 0.1, use_hall = false))
    init_particles_maxwellian!(hsim_rx.species[1], g_rx; rng = MersenneTwister(4301), random_pos = false)
    init_particles_maxwellian!(hsim_rx.species[2], g_rx; rng = MersenneTwister(4302), random_pos = false)
    init_hybrid_fields!(hsim_rx; B_fn = (x, y, z) -> (0.0, 0.0, 1.0))
    sum_all_species_moments!(hsim_rx)
    rs = ReactionSet(
        us, hsim_rx;
        exosphere = exo_m,
        chemistry = [ChemistryReaction(us; reactant = 1, product = 2, neutral = 1, k = 0.05)],
        source_particles = SourceParticles(ppc = (2, 2, 1)),
    )
    set_source!(rs, hsim_rx, 0.05)
    res["rx_node_source_1"] = _dump_mf(rs.node_source[1][1])
    res["rx_node_source_2"] = _dump_mf(rs.node_source[2][1])
    res["rx_node_loss_1"] = _dump_mf(rs.node_loss[1][1])
    res["rx_node_loss_2"] = _dump_mf(rs.node_loss[2][1])

    g_em = PICGrid(
        GridConfig(
            n_cells = (12, 12, 1), prob_lo = (-3.0, -3.0, -0.25), prob_hi = (3.0, 3.0, 0.25),
            is_periodic = (false, false, true), max_grid_size = 6,
        )
    )
    em = IonosphereEmission(
        us; radius = 1.0, solar_dir = (1.0, 0.0, 0.0), noon = 1.0, night = 0.1,
        ppc = 2, rates = [1.0, 1.0], temperatures = [0.05, 0.05],
    )
    res["rx_emission_w"] = _dump_mf(emission_shell_weights(g_em, em, (0.0, 0.0, 0.0))[1])

    # 4. 3D Ionosphere Coupling (extract_fac!, update_ionosphere!, apply_ionosphere_E_bc!)
    g_iono = PICGrid(
        GridConfig(
            n_cells = (8, 8, 8), prob_lo = (-4.0, -4.0, -4.0), prob_hi = (4.0, 4.0, 4.0),
            is_periodic = (false, false, false), max_grid_size = 8,
            use_body = true, body_radius = 1.5, body_field_bc = BODY_IONOSPHERE,
        )
    )
    b_dip = IntrinsicBField(; dipole = DipoleB0((0.0, 0.0, 0.0), (0.0, 0.0, -2.0)))
    bc_iono = FieldBCConfig(lo = (BC_OUTFLOW, BC_OUTFLOW, BC_OUTFLOW), hi = (BC_INFLOW, BC_OUTFLOW, BC_OUTFLOW), body_mode = BODY_IONOSPHERE)
    pbc_iono = ParticleBCConfig(lo = (PBC_OUTFLOW, PBC_OUTFLOW, PBC_OUTFLOW), hi = (PBC_INFLOW, PBC_OUTFLOW, PBC_OUTFLOW), absorb_at_body = true)
    sp_iono = SpeciesConfig(name = "i", charge = 1.0, mass = 1.0, ppc = (1, 1, 1), density = 1.0, u_th = (0.05, 0.05, 0.05))
    _iono_mod = IonosphereElectrodynamics
    isolver = _iono_mod.IonosphereSolver(
        _iono_mod.IonosphereConfig(;
            n_theta_hem = 13, n_phi = 24,
            conductance = _iono_mod.UniformConductance(5.0, 2.0),
        );
        r_iono = 0.75, dipole_moment = (0.0, 0.0, -2.0),
    )
    coupler = PICIonosphereCoupler(isolver; r_fac = 2.0, fac_scale = 1.0, e_scale = 1.0)
    hsim_iono = HybridSimulation(
        g_iono, [sp_iono];
        solver_cfg = HybridSolverConfig(use_predictor_corrector = false, n_subcycle = 1),
        field_bc = bc_iono, part_bc = pbc_iono,
        intrinsic_field = b_dip, ionosphere = coupler,
    )
    init_particles_maxwellian!(hsim_iono.species[1], g_iono; rng = MersenneTwister(4303), random_pos = false)
    init_hybrid_fields!(
        hsim_iono; B_fn = (x, y, z) -> begin
            r2 = x * x + y * y + z * z + 1.0
            (-0.05 * y / r2, 0.05 * x / r2, 0.02 * (x * z) / r2)
        end
    )
    update_ionosphere!(coupler, hsim_iono; force = true)
    apply_ionosphere_E_bc!(hsim_iono.node_E[1], g_iono, 0, coupler; b0 = hsim_iono.b0)
    res["iono_jr"] = copy(isolver.jr_outward)
    res["iono_phi"] = copy(isolver.phi_pot)
    res["iono_node_E"] = _dump_mf(hsim_iono.node_E[1])

    # 5. Plotfile packing & diagnostics (VDF 1D/2D/par_perp, virtual satellite, power spectrum)
    vars_pack = expand_plot_vars(["{all}", "{fluid}", "divB", "divE"], hsim_rx)
    packed = LingXiaoPIC._pack_plot_multifabs(hsim_rx, vars_pack)
    res["pack_mf"] = _dump_mf(packed[1])
    ke1, cnt1 = LingXiaoPIC._species_kin_energy_and_count(hsim_rx.species[1], g_rx)
    res["species_ke"] = ke1
    res["species_cnt"] = cnt1

    vdf1 = compute_vdf_1d(hsim_rx.species[1], g_rx; component = :vx, nbins = 16, vmin = -0.2, vmax = 0.8)
    reg_box = BoxShape((0.5, 0.25, -1.0), (2.5, 1.5, 1.0))
    vdf1_reg = compute_vdf_1d(hsim_rx.species[1], g_rx; component = :v, nbins = 12, region = reg_box)
    vdf2 = compute_vdf_2d(hsim_rx.species[1], g_rx; comp1 = :vx, comp2 = :vy, nbins = (10, 10), range1 = (-0.2, 0.8), range2 = (-0.5, 0.5))
    vdfpp = compute_vdf_par_perp(hsim_rx.species[1], g_rx, hsim_rx.node_B; nbins = (10, 8))
    res["vdf1_cnt"] = vdf1[3]
    res["vdf1_w"] = vdf1[4]
    res["vdf1_reg_cnt"] = vdf1_reg[3]
    res["vdf2_hist"] = vdf2[5]
    res["vdfpp_hist"] = vdfpp[5]

    sat = VirtualSatelliteTracker((1.35, 0.85, 0.0); name = "sat", dn = 1)
    rec = sample_virtual_satellite!(sat, hsim_rx; force = true)
    res["sat_B"] = collect(rec.B)
    res["sat_rho"] = rec.rho
    res["sat_P"] = collect(rec.P_diag)
    res["spec_1d"] = compute_power_spectrum_1d(g_rx, hsim_rx.center_B[1]; comp = 3, axis = 1)[2]

    # 6. TestParticleTracker (analytic isbits + grid + VectorFieldInterpolant)
    tp_grid = PICGrid(
        GridConfig(
            n_cells = (8, 8, 8), prob_lo = (-4.0, -4.0, -4.0), prob_hi = (4.0, 4.0, 4.0),
            is_periodic = (true, true, true), max_grid_size = 4,
        )
    )
    tp_ana = TestParticleTracker(tp_grid; charge = 1.0, mass = 1.0, record_history = true)
    pids_a = add_test_particles!(tp_ana, [(0.0, 0.2, 0.0)], [(0.4, 0.0, 0.1)])
    dt_tp = 2π / (2.0 * 20.0)
    for _ in 1:5
        step_test_particles!(tp_ana, dt_tp; E_fn = (x, y, z, t) -> (0.0, 0.05, 0.0), B_fn = (x, y, z, t) -> (0.0, 0.0, 2.0))
    end
    st_a = last(tp_ana.trajectories[pids_a[1]])
    res["tp_ana_pos"] = [st_a.x, st_a.y, st_a.z]
    res["tp_ana_vel"] = [st_a.ux, st_a.uy, st_a.uz]
    res["tp_ana_mu"] = st_a.mu

    tp_itp = TestParticleTracker(g_interp; charge = 1.0, mass = 1.0, record_history = true)
    pids_i = add_test_particles!(tp_itp, [(1.2, 1.1, 0.0)], [(0.2, -0.1, 0.05)])
    for _ in 1:3
        step_test_particles!(tp_itp, 0.05; B_fn = itp)
    end
    st_i = last(tp_itp.trajectories[pids_i[1]])
    res["tp_itp_state"] = [st_i.x, st_i.y, st_i.ux, st_i.uy, st_i.uz]

    # 7. Multi-level AMR sync_amr_fields!
    patch_amr = BoxShape((0.25, 0.25, 0.0), (0.75, 0.75, 1.0))
    g_amr = PICGrid(
        GridConfig(
            n_cells = (8, 8, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (1.0, 1.0, 1.0),
            is_periodic = (true, true, true), max_level = 1, ref_ratio = 2,
        );
        refine_shapes = AbstractGeoShape[patch_amr],
    )
    cB_amr = [LingXiaoPIC.allocate_cell_mf(g_amr, l, 3, 1) for l in 0:1]
    nB_amr = [LingXiaoPIC.allocate_node_mf(g_amr, l, 3, 1) for l in 0:1]
    nE_amr = [LingXiaoPIC.allocate_node_mf(g_amr, l, 3, 1) for l in 0:1]
    for l in 0:1
        plo_l = prob_lo(g_amr, l); dx_l = cell_size(g_amr, l)
        _fill_level_analytic!(cB_amr[l + 1], plo_l, dx_l, 0.5, g_amr.is_fake_2d, (x, y, z) -> (1.0 + 0.1 * cos(2π * x), 0.2 * sin(2π * y), 0.5))
        _fill_level_analytic!(nB_amr[l + 1], plo_l, dx_l, 0.0, g_amr.is_fake_2d, (x, y, z) -> (1.0 + 0.1 * cos(2π * x), 0.2 * sin(2π * y), 0.5))
        _fill_level_analytic!(nE_amr[l + 1], plo_l, dx_l, 0.0, g_amr.is_fake_2d, (x, y, z) -> (0.01 * sin(2π * x), -0.02 * cos(2π * y), 0.0))
    end
    sync_amr_fields!(g_amr, cB_amr, nB_amr, nE_amr, FieldBCConfig())
    res["amr_cB_0"] = _dump_mf(cB_amr[1])
    res["amr_cB_1"] = _dump_mf(cB_amr[2])
    res["amr_nE_1"] = _dump_mf(nE_amr[2])

    return res
end

@testset "LingXiaoPIC Stage 4.1 + 4.2 + 4.3 GPU Backend" begin
    is_sp = AMReX.AMREX_REAL_TYPE === Float32
    if haskey(ENV, "LINGXIAO_PIC_GPU_PARITY_OUT")
        res = Dict{String, Any}(
            "stage41" => _run_stage41_parity_suite(),
            "stage42" => _run_stage42_parity_suite(),
            "stage43" => _run_stage43_parity_suite(),
        )
        open(ENV["LINGXIAO_PIC_GPU_PARITY_OUT"], "w") do io
            serialize(io, res)
        end
        @test !isempty(res)
    elseif haskey(ENV, "LINGXIAO_PIC_GPU_PARITY_IN")
        @test AMReX.is_gpu_build()
        ref = open(deserialize, ENV["LINGXIAO_PIC_GPU_PARITY_IN"], "r")
        got41 = _run_stage41_parity_suite()
        @testset "Stage 4.1 CPU/GPU Parity" begin
            ref41 = haskey(ref, "stage41") ? ref["stage41"] : ref
            for k in sort!(collect(keys(ref41)))
                @testset "$k" begin
                    _compare_values(
                        k, got41[k], ref41[k];
                        rtol = is_sp ? 1.0e-3 : 1.0e-11,
                        atol = is_sp ? 1.0e-4 : 1.0e-12,
                    )
                end
            end
        end
        if haskey(ref, "stage42")
            got42 = _run_stage42_parity_suite()
            @testset "Stage 4.2 Implicit PIC CPU/GPU Parity" begin
                ref42 = ref["stage42"]
                for k in sort!(collect(keys(ref42)))
                    is_cc = startswith(k, "imp_cc_")
                    @testset "$k" begin
                        _compare_values(
                            k, got42[k], ref42[k];
                            rtol = is_sp ? (is_cc ? 5.0e-3 : 1.0e-3) : (is_cc ? 1.0e-9 : 1.0e-10),
                            atol = is_sp ? (is_cc ? 5.0e-4 : 1.0e-4) : (is_cc ? 1.0e-10 : 1.0e-11),
                        )
                    end
                end
            end
        end
        if haskey(ref, "stage43")
            got43 = _run_stage43_parity_suite()
            @testset "Stage 4.3 Auxiliary Modules CPU/GPU Parity" begin
                ref43 = ref["stage43"]
                for k in sort!(collect(keys(ref43)))
                    @testset "$k" begin
                        _compare_values(
                            k, got43[k], ref43[k];
                            rtol = is_sp ? 1.0e-3 : 1.0e-11,
                            atol = is_sp ? 1.0e-4 : 1.0e-12,
                        )
                    end
                end
            end
        end
    else
        @test !isempty(_run_stage41_parity_suite())
        @test !isempty(_run_stage42_parity_suite())
        @test !isempty(_run_stage43_parity_suite())
    end

    @testset "Stage 4.2 Implicit PIC Physics Invariants" begin
        g_inv = PICGrid(
            GridConfig(
                n_cells = (8, 6, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (4.0, 3.0, 1.0),
                is_periodic = (true, true, true), max_grid_size = 4, n_ghost = 2,
            )
        )
        sp_inv = [
            SpeciesConfig(name = "e", charge = -1.0, mass = 0.04, ppc = (3, 3, 1), density = 1.0, u_th = (0.12, 0.12, 0.12)),
            SpeciesConfig(name = "i", charge = 1.0, mass = 1.0, ppc = (3, 3, 1), density = 1.0, u_th = (0.03, 0.03, 0.03)),
        ]
        # 1. Linear ECsim exact discrete energy conservation at theta = 0.5
        isim_ec = ImplicitPICSimulation(
            g_inv, sp_inv;
            solver_cfg = ImplicitSolverConfig(tol = 1.0e-13, precond_type = PRECOND_BILU, smooth_E = false),
        )
        init_particles_maxwellian!(isim_ec.species[1], g_inv; rng = MersenneTwister(2001))
        init_particles_maxwellian!(isim_ec.species[2], g_inv; rng = MersenneTwister(2002))
        init_implicit_fields!(
            isim_ec;
            B_fn = (x, y, z) -> (0.0, 0.0, 0.6 + 0.05 * sin(2π * x / 4.0)),
            E_fn = (x, y, z) -> (0.03 * cos(2π * x / 4.0), 0.02 * sin(2π * y / 3.0), 0.0),
        )
        e0 = calc_B_energy(g_inv, isim_ec.center_B) + calc_E_energy(g_inv, isim_ec.node_E) + isim_ec.total_plasma_energy
        for _ in 1:3
            step_implicit_pic!(isim_ec, 0.05)
        end
        e1 = calc_B_energy(g_inv, isim_ec.center_B) + calc_E_energy(g_inv, isim_ec.node_E) + isim_ec.total_plasma_energy
        @test abs(e1 - e0) / max(e0, 1.0e-30) < (is_sp ? 1.0e-4 : 1.0e-11)

        # 2. Mode 2 Charge-conserving Gauss's law preservation div(E) - 4*pi*rho_q
        isim_cc_inv = ImplicitPICSimulation(
            g_inv, sp_inv;
            solver_cfg = ImplicitSolverConfig(
                tol = 1.0e-12, nl_tol = 1.0e-11, nl_max_iter = 20,
                charge_conserving = true, precond_type = PRECOND_BLOCK_JACOBI,
            ),
        )
        init_particles_maxwellian!(isim_cc_inv.species[1], g_inv; rng = MersenneTwister(2011))
        init_particles_maxwellian!(isim_cc_inv.species[2], g_inv; rng = MersenneTwister(2012))
        init_implicit_fields!(isim_cc_inv; B_fn = (x, y, z) -> (0.0, 0.0, 0.5))
        div_node_to_center!(isim_cc_inv.node_E[1], isim_cc_inv.center_div_E[1], inv_cell_size(g_inv, 0); is_fake_2d = true)
        average_node_to_center!(isim_cc_inv.node_net_charge[1], isim_cc_inv.center_divE_rhs[1]; is_fake_2d = true)
        r_before = maximum(abs.(_dump_mf(isim_cc_inv.center_div_E[1]) .- LingXiaoPIC.fourPI .* _dump_mf(isim_cc_inv.center_divE_rhs[1])))
        e0_cc = calc_B_energy(g_inv, isim_cc_inv.center_B) + calc_E_energy(g_inv, isim_cc_inv.node_E) + isim_cc_inv.total_plasma_energy
        step_implicit_pic!(isim_cc_inv, 0.02)
        e1_cc = calc_B_energy(g_inv, isim_cc_inv.center_B) + calc_E_energy(g_inv, isim_cc_inv.node_E) + isim_cc_inv.total_plasma_energy
        div_node_to_center!(isim_cc_inv.node_E[1], isim_cc_inv.center_div_E[1], inv_cell_size(g_inv, 0); is_fake_2d = true)
        average_node_to_center!(isim_cc_inv.node_net_charge[1], isim_cc_inv.center_divE_rhs[1]; is_fake_2d = true)
        r_after = maximum(abs.(_dump_mf(isim_cc_inv.center_div_E[1]) .- LingXiaoPIC.fourPI .* _dump_mf(isim_cc_inv.center_divE_rhs[1])))
        @test isim_cc_inv.last_nl_rnorm < (is_sp ? 1.0e-3 : 1.0e-10)
        @test abs(r_after - r_before) < (is_sp ? 1.0e-3 : 1.0e-10)
        @test abs(e1_cc - e0_cc) / max(e0_cc, 1.0e-30) < (is_sp ? 1.0e-3 : 1.0e-10)
    end

    @testset "Stage 4.2 Binary Coulomb Collisions GPU Physics" begin
        # 1. Intra-species even & odd ppc conservation + isotropization (2D multi-FAB)
        g = PICGrid(
            GridConfig(
                n_cells = (8, 8, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (4.0, 4.0, 1.0),
                is_periodic = (true, true, true), max_grid_size = 4,
            )
        )
        cfg_cc = CoulombCollisionConfig(coulomb_log = 10.0, nu0 = 0.5, nanbu_cutoff = 0.1)
        for ppc_cfg in ((2, 2, 1), (3, 1, 1))
            sp = PicParticles(g, SpeciesConfig(name = "i", charge = 1.0, mass = 1.0, ppc = ppc_cfg, density = 1.0, u_th = (0.4, 0.05, 0.05)), 1)
            init_particles_maxwellian!(sp, g; rng = MersenneTwister(2101))
            st0 = _owned_moment_totals(sp, g)
            @test st0.pdiag[1] > 20.0 * st0.pdiag[2]

            rng = MersenneTwister(2202)
            n_pairs = 0
            for _ in 1:15
                n_pairs += apply_coulomb_collisions!(sp, sp, g, 0.01, cfg_cc; rng = rng)
            end
            @test n_pairs > 0
            st1 = _owned_moment_totals(sp, g)
            @test isapprox(st1.mom[1], st0.mom[1]; atol = is_sp ? 1.0e-4 : 1.0e-12)
            @test isapprox(st1.mom[2], st0.mom[2]; atol = is_sp ? 1.0e-4 : 1.0e-12)
            @test isapprox(st1.mom[3], st0.mom[3]; atol = is_sp ? 1.0e-4 : 1.0e-12)
            @test isapprox(st1.ke, st0.ke; rtol = is_sp ? 1.0e-4 : 1.0e-12)
            @test st1.pdiag[1] < st0.pdiag[1]
            @test st1.pdiag[2] > st0.pdiag[2]
            @test st1.pdiag[3] > st0.pdiag[3]
        end

        # 2. Inter-species hot/cold unequal counts + large-angle Nanbu branch (2D & 3D)
        for (nc_c, mgs_c, tag) in (((6, 6, 1), 3, "2d"), ((4, 4, 4), 4, "3d"))
            g2 = PICGrid(
                GridConfig(
                    n_cells = nc_c, prob_lo = (0.0, 0.0, 0.0), prob_hi = (3.0, 3.0, 3.0),
                    is_periodic = (true, true, true), max_grid_size = mgs_c,
                )
            )
            sp_a = PicParticles(g2, SpeciesConfig(name = "hot", charge = 1.0, mass = 1.0, ppc = (4, 1, 1), density = 4.0, u_th = (0.2, 0.2, 0.2)), 1)
            sp_b = PicParticles(g2, SpeciesConfig(name = "cold", charge = -1.0, mass = 4.0, ppc = (3, 1, 1), density = 12.0, u_th = (0.01, 0.01, 0.01)), 2)
            init_particles_maxwellian!(sp_a, g2; rng = MersenneTwister(2103))
            init_particles_maxwellian!(sp_b, g2; rng = MersenneTwister(2104))
            sa0 = _owned_moment_totals(sp_a, g2)
            sb0 = _owned_moment_totals(sp_b, g2)
            cfg_nanbu = CoulombCollisionConfig(coulomb_log = 10.0, nu0 = 0.2, nanbu_cutoff = 0.01)
            rng2 = MersenneTwister(2205)
            n_inter = 0
            for _ in 1:10
                n_inter += apply_coulomb_collisions!(sp_a, sp_b, g2, 0.01, cfg_nanbu; rng = rng2)
            end
            @test n_inter > 0
            sa1 = _owned_moment_totals(sp_a, g2)
            sb1 = _owned_moment_totals(sp_b, g2)
            for c in 1:3
                @test isapprox(sa1.mom[c] + sb1.mom[c], sa0.mom[c] + sb0.mom[c]; atol = is_sp ? 1.0e-4 : 1.0e-12)
            end
            @test isapprox(sa1.ke + sb1.ke, sa0.ke + sb0.ke; rtol = is_sp ? 1.0e-4 : 1.0e-12)
            @test sa1.ke < sa0.ke && sb1.ke > sb0.ke
        end
    end

    @testset "Stage 4.2 Monte Carlo Collisions (MCC) GPU Physics" begin
        g = PICGrid(
            GridConfig(
                n_cells = (8, 4, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (4.0, 2.0, 1.0),
                is_periodic = (true, true, true), max_grid_size = 4,
            )
        )
        bg_isbits = MCCBackground((x, y, z) -> 10.0; u_bulk = (0.0, 0.0, 0.0), v_th = 0.0)
        # Non-isbits captured density closure to test host-staged fallback path as well
        n0_ref = Ref(10.0)
        bg_nonbits = MCCBackground((x, y, z) -> n0_ref[]; u_bulk = (0.0, 0.0, 0.0), v_th = 0.0)

        for bg in (bg_isbits, bg_nonbits)
            sp_e = PicParticles(g, SpeciesConfig(name = "e", charge = -1.0, mass = 1.0, ppc = (4, 4, 1), density = 1.0, u_bulk = (1.0, 0.0, 0.0), u_th = (0.0, 0.0, 0.0)), 1)
            init_particles_maxwellian!(sp_e, g; rng = MersenneTwister(2301))
            se0 = _owned_moment_totals(sp_e, g)
            proc_el = MCCProcess(MCC_ELASTIC, E -> 0.5; target_mass = 1000.0, sigma_v_max = 0.6)
            res_el = apply_mcc_collisions!([sp_e], 1, g, bg, [proc_el], 0.02; rng = MersenneTwister(2302))
            se1 = _owned_moment_totals(sp_e, g)
            n_total = Int(AMReX.total_number_of_particles(sp_e.pc))
            expected_coll = n_total * (1.0 - exp(-10.0 * 0.5 * 1.0 * 0.02))
            @test abs(res_el.collided - expected_coll) < 4.0 * sqrt(expected_coll) + 5.0
            @test res_el.created == 0
            @test isapprox(se1.ke, se0.ke; rtol = 2.0e-2)

            sp_ion = PicParticles(g, SpeciesConfig(name = "ion", charge = 1.0, mass = 25.0, ppc = (1, 1, 1), density = 25.0, u_th = (0.0, 0.0, 0.0)), 1)
            sp_ele = PicParticles(g, SpeciesConfig(name = "ele", charge = -1.0, mass = 1.0, ppc = (2, 2, 1), density = 1.0, u_bulk = (1.2, 0.0, 0.0), u_th = (0.0, 0.0, 0.0)), 2)
            init_particles_maxwellian!(sp_ion, g; rng = MersenneTwister(2307))
            init_particles_maxwellian!(sp_ele, g; rng = MersenneTwister(2308))
            q0_net = _owned_moment_totals(sp_ion, g).rho + _owned_moment_totals(sp_ele, g).rho
            ni0 = Int(AMReX.total_number_of_particles(sp_ion.pc))
            ne0 = Int(AMReX.total_number_of_particles(sp_ele.pc))

            proc_iz = MCCProcess(MCC_IONIZATION, E -> 1.5; threshold_energy = 0.25, ion_species_idx = 1, electron_species_idx = 2, sigma_v_max = 3.0)
            res_iz = apply_mcc_collisions!([sp_ion, sp_ele], 2, g, bg, [proc_iz], 0.02; rng = MersenneTwister(2309))
            @test res_iz.collided > 0
            @test res_iz.created == 2 * res_iz.collided
            @test Int(AMReX.total_number_of_particles(sp_ion.pc)) == ni0 + res_iz.collided
            @test Int(AMReX.total_number_of_particles(sp_ele.pc)) == ne0 + res_iz.collided
            q1_net = _owned_moment_totals(sp_ion, g).rho + _owned_moment_totals(sp_ele, g).rho
            @test isapprox(q1_net, q0_net; atol = is_sp ? 1.0e-5 : 1.0e-12)
        end

        # Excitation threshold + charge exchange (same-species and cross-species)
        sp_low = PicParticles(g, SpeciesConfig(name = "low", charge = -1.0, mass = 1.0, ppc = (2, 2, 1), density = 1.0, u_bulk = (0.4, 0.0, 0.0), u_th = (0.0, 0.0, 0.0)), 1)
        init_particles_maxwellian!(sp_low, g; rng = MersenneTwister(2303))
        proc_ex = MCCProcess(MCC_EXCITATION, E -> 1.0; threshold_energy = 0.25, target_mass = 1000.0, sigma_v_max = 2.0)
        res_low = apply_mcc_collisions!([sp_low], 1, g, bg_isbits, [proc_ex], 0.05; rng = MersenneTwister(2304))
        @test res_low.collided == 0

        sp_hi = PicParticles(g, SpeciesConfig(name = "hi", charge = -1.0, mass = 1.0, ppc = (4, 4, 1), density = 1.0, u_bulk = (1.0, 0.0, 0.0), u_th = (0.0, 0.0, 0.0)), 1)
        init_particles_maxwellian!(sp_hi, g; rng = MersenneTwister(2305))
        shi0 = _owned_moment_totals(sp_hi, g)
        res_hi = apply_mcc_collisions!([sp_hi], 1, g, bg_isbits, [proc_ex], 0.02; rng = MersenneTwister(2306))
        shi1 = _owned_moment_totals(sp_hi, g)
        @test res_hi.collided > 0
        @test shi1.ke < shi0.ke

        sp_cx = PicParticles(g, SpeciesConfig(name = "cx", charge = 1.0, mass = 1.0, ppc = (4, 4, 1), density = 1.0, u_bulk = (1.0, 0.0, 0.0), u_th = (0.0, 0.0, 0.0)), 1)
        sp_cx_slow = PicParticles(g, SpeciesConfig(name = "cx_slow", charge = 1.0, mass = 1.0, ppc = (1, 1, 1), density = 1.0, u_th = (0.0, 0.0, 0.0)), 2)
        init_particles_maxwellian!(sp_cx, g; rng = MersenneTwister(2310))
        init_particles_maxwellian!(sp_cx_slow, g; rng = MersenneTwister(2311))
        scx0 = _owned_moment_totals(sp_cx, g)
        proc_cx_same = MCCProcess(MCC_CHARGE_EXCHANGE, E -> 2.0; sigma_v_max = 3.0)
        res_cx = apply_mcc_collisions!([sp_cx], 1, g, bg_isbits, [proc_cx_same], 0.03; rng = MersenneTwister(2312))
        scx1 = _owned_moment_totals(sp_cx, g)
        @test res_cx.collided > 0
        @test scx1.mom[1] < scx0.mom[1]

        proc_cx_cross = MCCProcess(MCC_CHARGE_EXCHANGE, E -> 2.0; ion_species_idx = 2, sigma_v_max = 3.0)
        n_fast0 = Int(AMReX.total_number_of_particles(sp_cx.pc))
        n_slow0 = Int(AMReX.total_number_of_particles(sp_cx_slow.pc))
        res_cxc = apply_mcc_collisions!([sp_cx, sp_cx_slow], 1, g, bg_isbits, [proc_cx_cross], 0.03; rng = MersenneTwister(2313))
        @test res_cxc.collided > 0
        @test res_cxc.created == res_cxc.collided
        @test Int(AMReX.total_number_of_particles(sp_cx.pc)) == n_fast0 - res_cxc.collided
        @test Int(AMReX.total_number_of_particles(sp_cx_slow.pc)) == n_slow0 + res_cxc.collided
    end

    function _gpu_particle_invariants(sp::PicParticles, grid::PICGrid)
        mass_tot = 0.0
        charge_tot = 0.0
        px_tot = 0.0; py_tot = 0.0; pz_tot = 0.0
        ke_tot = 0.0
        inv_qom = sp.config.is_neutral ? 1.0 : (sp.mass / abs(sp.charge))
        q_factor = sp.config.is_neutral ? 0.0 : Float64(sp.qom_sign)
        positions = NTuple{3, Float64}[]
        velocities = NTuple{3, Float64}[]
        weights = Float64[]
        LingXiaoPIC._collect_test_particles!(positions, velocities, weights, sp, grid, nothing, 1, typemax(Int))
        @inbounds for p in eachindex(weights)
            aq = abs(weights[p])
            mp = aq * inv_qom
            ux, uy, uz = velocities[p]
            mass_tot += mp
            charge_tot += q_factor * aq
            px_tot += mp * ux
            py_tot += mp * uy
            pz_tot += mp * uz
            ke_tot += 0.5 * mp * (ux * ux + uy * uy + uz * uz)
        end
        return (mass = mass_tot, charge = charge_tot, px = px_tot, py = py_tot, pz = pz_tot, ke = ke_tot)
    end

    @testset "Stage 4.3 I/O, Split/Merge, Reactions, TestParticles & AMR GPU Physics" begin
        # 1. I/O roundtrip (plotfile, IDL .out, LogWriter, save_checkpoint!/load_checkpoint!)
        mktempdir() do tmpdir
            g_io = PICGrid(
                GridConfig(
                    n_cells = (8, 4, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (4.0, 2.0, 1.0),
                    is_periodic = (true, true, true), max_grid_size = 4,
                )
            )
            sp_io = SpeciesConfig(name = "ion", charge = 1.0, mass = 1.0, ppc = (2, 2, 1), density = 1.0, u_th = (0.05, 0.05, 0.05))
            sim_io = HybridSimulation(g_io, [sp_io]; solver_cfg = HybridSolverConfig(electron_temperature = 0.01))
            init_particles_maxwellian!(sim_io.species[1], g_io; rng = MersenneTwister(4310))
            init_hybrid_fields!(sim_io; B_fn = (x, y, z) -> (1.0, 0.02 * cos(2π * x / 4.0), 0.0))
            step_hybrid!(sim_io, 0.005)

            plt_dir = joinpath(tmpdir, "plt_gpu")
            write_sim_plotfile!(sim_io, plt_dir; vars = ["{fluid}"], include_particles = true)
            @test isfile(joinpath(plt_dir, "Header"))
            @test isdir(joinpath(plt_dir, "species_0_ion"))

            out_file = joinpath(tmpdir, "hyb_gpu.out")
            write_idl_out!(sim_io, out_file; vars = ["Bx", "By", "Bz", "Ex", "Ey", "Ez", "rhoS0"], real4 = true)
            @test isfile(out_file) && filesize(out_file) > 500

            log_path = joinpath(tmpdir, "sim.log")
            lw = LogWriter(log_path; schedule = EventSchedule(; dn = 1))
            @test write_sim_log!(lw, sim_io; force = true)
            @test isfile(log_path) && countlines(log_path) >= 2

            ckpt_dir = joinpath(tmpdir, "ckpt_gpu")
            save_checkpoint!(sim_io, ckpt_dir)
            eb_orig = calc_B_energy(g_io, sim_io.center_B)
            np_orig = Int(AMReX.total_number_of_particles(sim_io.species[1].pc))

            g_io2 = PICGrid(
                GridConfig(
                    n_cells = (8, 4, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (4.0, 2.0, 1.0),
                    is_periodic = (true, true, true), max_grid_size = 4,
                )
            )
            sim_io2 = HybridSimulation(g_io2, [sp_io]; solver_cfg = HybridSolverConfig(electron_temperature = 0.01))
            load_checkpoint!(sim_io2, ckpt_dir)
            @test Int(AMReX.total_number_of_particles(sim_io2.species[1].pc)) == np_orig
            @test isapprox(calc_B_energy(g_io2, sim_io2.center_B), eb_orig; rtol = is_sp ? 1.0e-6 : 1.0e-12)
        end

        # 2. Split & Merge exact conservation (2D & 3D)
        for is_3d in (false, true)
            cfg_sm = GridConfig(
                n_cells = is_3d ? (4, 4, 4) : (4, 4, 1),
                prob_lo = (0.0, 0.0, 0.0), prob_hi = (1.0, 1.0, 1.0),
                is_periodic = (true, true, true), max_grid_size = 4,
            )
            g_sm = PICGrid(cfg_sm)
            sp_sm_cfg = SpeciesConfig(
                name = "ions", charge = 1.0, mass = 2.0,
                ppc = is_3d ? (2, 2, 2) : (4, 4, 1), density = 1.5,
                u_bulk = (0.2, -0.1, 0.05), u_th = (0.15, 0.12, 0.1), quiet_start = false,
            )
            sp_sm = PicParticles(g_sm, sp_sm_cfg, 1)
            n0 = init_particles_maxwellian!(sp_sm, g_sm; rng = MersenneTwister(4320 + Int(is_3d)), random_pos = true)
            inv0 = _gpu_particle_invariants(sp_sm, g_sm)
            n_sp = split_particles!(sp_sm, g_sm, SplitMergeConfig(enable_split = true, enable_merge = false, split_limit = 0.5); rng = MersenneTwister(4321))
            @test n_sp == n0
            @test Int(AMReX.total_number_of_particles(sp_sm.pc)) == 2 * n0
            inv1 = _gpu_particle_invariants(sp_sm, g_sm)
            @test isapprox(inv1.mass, inv0.mass; rtol = is_sp ? 1.0e-5 : 1.0e-13)
            @test isapprox(inv1.px, inv0.px; atol = is_sp ? 1.0e-5 : 1.0e-12)
            @test isapprox(inv1.py, inv0.py; atol = is_sp ? 1.0e-5 : 1.0e-12)
            @test isapprox(inv1.pz, inv0.pz; atol = is_sp ? 1.0e-5 : 1.0e-12)
            @test isapprox(inv1.ke, inv0.ke; rtol = is_sp ? 1.0e-5 : 1.0e-12)

            n_mg = merge_particles!(sp_sm, g_sm, SplitMergeConfig(enable_split = false, enable_merge = true, merge_limit = 1.0, n_part_combine = 6, n_part_new = 5); rng = MersenneTwister(4322))
            @test n_mg > 0
            @test Int(AMReX.total_number_of_particles(sp_sm.pc)) == 2 * n0 - n_mg
            inv2 = _gpu_particle_invariants(sp_sm, g_sm)
            @test isapprox(inv2.mass, inv0.mass; rtol = is_sp ? 1.0e-5 : 1.0e-12)
            @test isapprox(inv2.px, inv0.px; atol = is_sp ? 1.0e-5 : 1.0e-11)
            @test isapprox(inv2.py, inv0.py; atol = is_sp ? 1.0e-5 : 1.0e-11)
            @test isapprox(inv2.pz, inv0.pz; atol = is_sp ? 1.0e-5 : 1.0e-11)
            @test isapprox(inv2.ke, inv0.ke; rtol = is_sp ? 1.0e-5 : 1.0e-11)
        end

        # 3. Reactions (ChemistryReaction + apply_reactions! + TwoWay GriddedNeutralField + IonosphereEmission)
        us = NormalizedUnits()
        g_rx2 = PICGrid(
            GridConfig(
                n_cells = (4, 4, 4), prob_lo = (-2.0, -2.0, -2.0), prob_hi = (2.0, 2.0, 2.0),
                is_periodic = (true, true, true), max_grid_size = 4,
            )
        )
        sp_h = SpeciesConfig(name = "H+", charge = 1.0, mass = 1.0, ppc = (2, 2, 2), density = 1.0, u_th = (0.05, 0.05, 0.05))
        hsim_2w = HybridSimulation(g_rx2, [sp_h]; solver_cfg = HybridSolverConfig(electron_temperature = 0.2))
        init_particles_maxwellian!(hsim_2w.species[1], g_rx2; rng = MersenneTwister(4330))
        init_hybrid_fields!(hsim_2w; B_fn = (x, y, z) -> (0.0, 0.0, 1.0))

        ng2 = Exosphere.CartesianNeutralGrid((-1.5, -1.5, -1.5), (1.0, 1.0, 1.0), (4, 4, 4))
        g_neu2 = Exosphere.GriddedNeutralField(ng2, 1; masses = [1.0], two_way = true)
        g_neu2.n .= 5.0; g_neu2.T .= 0.2; g_neu2.u .= Ref(LingXiaoPIC.SVector{3, Float64}(0.35, -0.15, 0.0))
        rs_2w = ReactionSet(
            us, hsim_2w; exosphere = g_neu2, component_species = [1],
            photo_rates = [0.5], source_particles = SourceParticles(ppc = (1, 1, 1)), active_only = false,
        )
        np_r0 = Int(AMReX.total_number_of_particles(hsim_2w.species[1].pc))
        apply_reactions!(hsim_2w, rs_2w, 0.01)
        @test Int(AMReX.total_number_of_particles(hsim_2w.species[1].pc)) > np_r0
        @test sum(g_neu2.sources.dn) < 0.0
        @test sum(g_neu2.sources.dmom_x) < 0.0

        # IonosphereEmission mass + charge neutrality in ExplicitPICSimulation
        g_em2 = PICGrid(
            GridConfig(
                n_cells = (16, 16, 1), prob_lo = (-3.0, -3.0, -0.2), prob_hi = (3.0, 3.0, 0.2),
                is_periodic = (false, false, true), max_grid_size = 8,
            )
        )
        sp_emi = SpeciesConfig(name = "O+", charge = 1.0, mass = 16.0, ppc = (1, 1, 1), density = 1.0, u_th = (0.01, 0.01, 0.01))
        sp_eme = SpeciesConfig(name = "e-", charge = -1.0, mass = 1.0, ppc = (1, 1, 1), density = 1.0, u_th = (0.05, 0.05, 0.05))
        esim_em = ExplicitPICSimulation(g_em2, [sp_emi, sp_eme])
        em2 = IonosphereEmission(
            us; radius = 1.0, solar_dir = (1.0, 0.0, 0.0), noon = 1.0, night = 0.2,
            ppc = 3, rates = [2.0, 2.0], temperatures = [0.05, 0.05],
        )
        dt_em = 0.05
        cnt_em = emit_ionosphere_particles!(esim_em.species, g_em2, em2, dt_em)
        @test cnt_em[1] > 0 && cnt_em[1] == cnt_em[2]
        inv_ei = _gpu_particle_invariants(esim_em.species[1], g_em2)
        inv_ee = _gpu_particle_invariants(esim_em.species[2], g_em2)
        @test isapprox(inv_ei.mass, 2.0 * dt_em * 16.0; rtol = is_sp ? 1.0e-5 : 1.0e-10)
        @test isapprox(inv_ei.charge + inv_ee.charge, 0.0; atol = is_sp ? 1.0e-5 : 1.0e-10)

        # 4. TestParticleTracker init_test_particles_from_pic! & relativistic gyromotion
        tp_rel = TestParticleTracker(g_rx2; charge = 1.0, mass = 1.0, relativistic = true, record_history = true)
        pids_r = add_test_particles!(tp_rel, [(0.0, 0.0, 0.0)], [(0.8, 0.3, 0.2)])
        gamma0 = sqrt(1.0 + 0.8^2 + 0.3^2 + 0.2^2)
        for _ in 1:10
            step_test_particles!(tp_rel, 0.05; B_fn = (x, y, z, t) -> (0.0, 0.0, 3.0))
        end
        st_r = last(tp_rel.trajectories[pids_r[1]])
        gamma1 = sqrt(1.0 + st_r.ux^2 + st_r.uy^2 + st_r.uz^2)
        @test isapprox(gamma1, gamma0; rtol = is_sp ? 1.0e-5 : 1.0e-12)

        tp_from_pic = TestParticleTracker(g_rx2; charge = 1.0, mass = 1.0, record_history = false)
        ids_fp = init_test_particles_from_pic!(tp_from_pic, hsim_2w.species[1], g_rx2; stride = 4, max_particles = 16)
        @test 1 <= length(ids_fp) <= 16
        step_test_particles!(tp_from_pic, 0.01; node_E = hsim_2w.node_E, node_B = hsim_2w.node_B)
        @test tp_from_pic.step == 1

        # 5. AMR regrid_pic! & load_balance_pic!
        patch2 = BoxShape((0.25, 0.25, 0.0), (0.75, 0.75, 1.0))
        g_lb = PICGrid(
            GridConfig(
                n_cells = (8, 8, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (1.0, 1.0, 1.0),
                is_periodic = (true, true, true), max_grid_size = 4, max_level = 1, ref_ratio = 2,
            );
            refine_shapes = AbstractGeoShape[patch2],
        )
        sp_lb = SpeciesConfig(name = "i", charge = 1.0, mass = 1.0, ppc = (2, 2, 1), density = 1.0, u_th = (0.05, 0.05, 0.05))
        hsim_lb = HybridSimulation(g_lb, [sp_lb]; solver_cfg = HybridSolverConfig(electron_temperature = 0.01))
        init_particles_maxwellian!(hsim_lb.species[1], g_lb; rng = MersenneTwister(4340))
        init_hybrid_fields!(hsim_lb; B_fn = (x, y, z) -> (0.0, 0.0, 1.0))
        np_before_amr = Int(AMReX.total_number_of_particles(hsim_lb.species[1].pc))
        regrid_pic!(hsim_lb; load_balance = true, particle_weight = 2.0, strategy = :knapsack)
        @test Int(AMReX.total_number_of_particles(hsim_lb.species[1].pc)) == np_before_amr
        @test isfinite(calc_B_energy(g_lb, hsim_lb.center_B))
    end

    @testset "GPU Arbitrary Inner Body (Box, CSG, Owl Mesh)" begin
        # 1. BoxShape conducting + reflecting on GPU
        g_gbox = PICGrid(
            GridConfig(
                n_cells = (16, 16, 1),
                prob_lo = (-2.0, -2.0, 0.0),
                prob_hi = (2.0, 2.0, 1.0),
                is_periodic = (true, true, true),
                body_shape = BoxShape((-0.45, -0.45, -1.0), (0.45, 0.45, 1.0)),
            ),
        )
        sp_gb = SpeciesConfig(
            name = "i", charge = 1.0, mass = 1.0,
            ppc = (2, 2, 1), density = 1.0,
            u_bulk = (0.25, 0.0, 0.0), u_th = (0.04, 0.04, 0.04),
        )
        sim_gb = HybridSimulation(
            g_gbox, [sp_gb];
            field_bc = FieldBCConfig(body_mode = BODY_CONDUCTING),
            part_bc = ParticleBCConfig(body_mode = BODY_PBC_REFLECT),
        )
        init_particles_maxwellian!(sim_gb.species[1], g_gbox; rng = MersenneTwister(6101))
        init_hybrid_fields!(sim_gb; B_fn = (x, y, z) -> (0.2, -0.1, 1.0))
        for _ in 1:3
            step_hybrid!(sim_gb, 0.01)
        end
        positions_b = NTuple{3, Float64}[]
        velocities_b = NTuple{3, Float64}[]
        weights_b = Float64[]
        LingXiaoPIC._collect_test_particles!(
            positions_b, velocities_b, weights_b, sim_gb.species[1], g_gbox, nothing, 1, typemax(Int),
        )
        @test !isempty(positions_b)
        @test all(pt -> !is_inside_body(g_gbox, pt[1], pt[2], 0.0), positions_b)

        # Plot packing body* variables on GPU
        mktempdir() do tmp_g
            out_g = joinpath(tmp_g, "gpu_body.out")
            write_idl_out!(
                sim_gb, out_g;
                vars = ["body", "bodySurf", "bodyInt", "bodyNx", "bodyNy", "bodyNz"],
            )
            @test isfile(out_g)
        end

        # 2. CSG (+lobe1 +lobe2 -cavity) + Implicit Mode 1 with divE_cleaning on GPU
        l1 = SphereShape((-0.5, 0.0, 0.0), 0.7)
        l2 = SphereShape((0.5, 0.0, 0.0), 0.7)
        cav = BoxShape((-0.25, -0.25, -1.0), (0.25, 0.25, 1.0))
        g_gcsg = PICGrid(
            GridConfig(
                n_cells = (16, 16, 1),
                prob_lo = (-2.0, -2.0, 0.0),
                prob_hi = (2.0, 2.0, 1.0),
                is_periodic = (true, true, true),
                body_shape = DifferenceShape(UnionShape(l1, l2), cav),
            ),
        )
        sp_ge = SpeciesConfig(name = "e", charge = -1.0, mass = 0.04, ppc = (1, 1, 1), density = 1.0, u_th = (0.05, 0.05, 0.05))
        sp_gi = SpeciesConfig(name = "i", charge = 1.0, mass = 1.0, ppc = (1, 1, 1), density = 1.0, u_th = (0.02, 0.02, 0.02))
        isim_gc = ImplicitPICSimulation(
            g_gcsg, [sp_gi, sp_ge];
            solver_cfg = ImplicitSolverConfig(charge_conserving = false, tol = 1.0e-6),
            field_bc = FieldBCConfig(body_mode = BODY_CONDUCTING),
            part_bc = ParticleBCConfig(body_mode = BODY_PBC_REFLECT),
        )
        init_particles_maxwellian!(isim_gc.species[1], g_gcsg; rng = MersenneTwister(6201))
        init_particles_maxwellian!(isim_gc.species[2], g_gcsg; rng = MersenneTwister(6202))
        init_implicit_fields!(isim_gc; B_fn = (x, y, z) -> (0.0, 0.0, 1.0))
        step_implicit_pic!(isim_gc, 0.01)
        divE_cleaning!(isim_gc, 0.01)
        pos_c = NTuple{3, Float64}[]; vel_c = NTuple{3, Float64}[]; w_c = Float64[]
        LingXiaoPIC._collect_test_particles!(pos_c, vel_c, w_c, isim_gc.species[1], g_gcsg, nothing, 1, typemax(Int))
        @test all(pt -> !is_inside_body(g_gcsg, pt[1], pt[2], 0.0), pos_c)

        # 3. Closed TriangleMeshShape (owl.stl) on GPU (Explicit + Implicit Mode 1 + TestParticleTracker)
        owl_stl = joinpath(@__DIR__, "data", "owl.stl")
        mesh_g = load_body_mesh(owl_stl; scale = 1.0, center = (0.0, 0.0, 0.0), z_slice = 0.0)
        g_gowl = PICGrid(
            GridConfig(
                n_cells = (32, 32, 1),
                prob_lo = (-3.2, -3.2, -0.05),
                prob_hi = (3.2, 3.2, 0.05),
                is_periodic = (true, true, true),
                body_shape = mesh_g,
            ),
        )
        esim_go = ExplicitPICSimulation(
            g_gowl, [sp_gi, sp_ge];
            field_bc = FieldBCConfig(body_mode = BODY_CONDUCTING),
            part_bc = ParticleBCConfig(body_mode = BODY_PBC_REFLECT),
        )
        init_particles_maxwellian!(esim_go.species[1], g_gowl; rng = MersenneTwister(6301))
        init_particles_maxwellian!(esim_go.species[2], g_gowl; rng = MersenneTwister(6302))
        init_explicit_fields!(esim_go; B_fn = (x, y, z) -> (0.2, 0.1, 1.0))
        step_explicit_pic!(esim_go, 0.002)
        pos_o = NTuple{3, Float64}[]; vel_o = NTuple{3, Float64}[]; w_o = Float64[]
        LingXiaoPIC._collect_test_particles!(pos_o, vel_o, w_o, esim_go.species[1], g_gowl, nothing, 1, typemax(Int))
        @test !isempty(pos_o)
        @test all(pt -> !is_inside_body(g_gowl, pt[1], pt[2], 0.0), pos_o)

        tp_go = TestParticleTracker(g_gowl; charge = 1.0, mass = 1.0, record_history = false)
        add_test_particles!(tp_go, [(-0.95, 0.2, 0.0), (2.5, 2.5, 0.0)], [(8.0, 0.0, 0.0), (0.05, 0.0, 0.0)])
        step_test_particles!(tp_go, 0.08)
        @test Int(AMReX.total_number_of_particles(tp_go.pc)) == 1
    end

    @testset "GPU Conducting Walls, Wall Doubling, Mode-1 Leapfrog Force-Free, Mode-2 CC & divE" begin
        g_cw = PICGrid(
            GridConfig(
                n_cells = (16, 8, 1),
                prob_lo = (0.0, 0.0, 0.0),
                prob_hi = (4.0, 2.0, 1.0),
                is_periodic = (true, false, true),
                max_grid_size = 8,
            ),
        )
        fbc_cw = FieldBCConfig(
            lo = (BC_PERIODIC, BC_CONDUCTING, BC_PERIODIC),
            hi = (BC_PERIODIC, BC_CONDUCTING, BC_PERIODIC),
        )
        pbc_cw = ParticleBCConfig(
            lo = (PBC_PERIODIC, PBC_REFLECT, PBC_PERIODIC),
            hi = (PBC_PERIODIC, PBC_REFLECT, PBC_PERIODIC),
        )

        # 1. Odd/even mirror ghosts on GPU node_E and node_B
        nE_g = allocate_node_mf(g_cw, 0, 3; init_val = 0.0)
        nB_g = allocate_node_mf(g_cw, 0, 3; init_val = 0.0)
        ng_cw = Int(AMReX.n_grow(nE_g))
        hE_g = AMReX.pinned_multifab(nE_g; nghost = ng_cw)
        hB_g = AMReX.pinned_multifab(nB_g; nghost = ng_cw)
        AMReX.each_fab(hE_g; tiling = false) do mfi, vbx, e_arr
            b_arr = AMReX.array4(hB_g, mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            for k in rz, j in ry, i in rx
                e_arr[i, j, k, 1] = 0.3 + 0.1 * j
                e_arr[i, j, k, 2] = 0.7 + 0.2 * j
                e_arr[i, j, k, 3] = -0.4 + 0.05 * j
                b_arr[i, j, k, 1] = 1.0 + 0.1 * j
                b_arr[i, j, k, 2] = 0.5 + 0.1 * j
                b_arr[i, j, k, 3] = -0.2 + 0.1 * j
            end
        end
        AMReX.copy_mf_to_device!(nE_g, hE_g; nghost = ng_cw, sync = true)
        AMReX.copy_mf_to_device!(nB_g, hB_g; nghost = ng_cw, sync = true)
        apply_node_E_bc!(g_cw, 0, nE_g, fbc_cw)
        apply_node_B_bc!(g_cw, 0, nB_g, fbc_cw)
        AMReX.copy_mf_to_host!(hE_g, nE_g; nghost = ng_cw, sync = true)
        AMReX.copy_mf_to_host!(hB_g, nB_g; nghost = ng_cw, sync = true)
        AMReX.each_fab(hE_g; tiling = false) do mfi, vbx, e_arr
            b_arr = AMReX.array4(hB_g, mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            for k in rz, i in rx
                if first(ry) == 0
                    @test abs(e_arr[i, 0, k, 1]) < 1.0e-14
                    @test abs(e_arr[i, 0, k, 3]) < 1.0e-14
                    @test isapprox(e_arr[i, -1, k, 1], -e_arr[i, 1, k, 1]; atol = 1.0e-14)
                    @test isapprox(e_arr[i, -1, k, 2], e_arr[i, 1, k, 2]; atol = 1.0e-14)
                    @test isapprox(e_arr[i, -1, k, 3], -e_arr[i, 1, k, 3]; atol = 1.0e-14)
                    @test abs(b_arr[i, 0, k, 2]) < 1.0e-14
                    @test isapprox(b_arr[i, -1, k, 1], b_arr[i, 1, k, 1]; atol = 1.0e-14)
                    @test isapprox(b_arr[i, -1, k, 2], -b_arr[i, 1, k, 2]; atol = 1.0e-14)
                    @test isapprox(b_arr[i, -1, k, 3], b_arr[i, 1, k, 3]; atol = 1.0e-14)
                end
                if last(ry) == 8
                    @test abs(e_arr[i, 8, k, 1]) < 1.0e-14
                    @test abs(e_arr[i, 8, k, 3]) < 1.0e-14
                    @test isapprox(e_arr[i, 9, k, 1], -e_arr[i, 7, k, 1]; atol = 1.0e-14)
                    @test isapprox(e_arr[i, 9, k, 2], e_arr[i, 7, k, 2]; atol = 1.0e-14)
                    @test isapprox(e_arr[i, 9, k, 3], -e_arr[i, 7, k, 3]; atol = 1.0e-14)
                    @test abs(b_arr[i, 8, k, 2]) < 1.0e-14
                    @test isapprox(b_arr[i, 9, k, 1], b_arr[i, 7, k, 1]; atol = 1.0e-14)
                    @test isapprox(b_arr[i, 9, k, 2], -b_arr[i, 7, k, 2]; atol = 1.0e-14)
                    @test isapprox(b_arr[i, 9, k, 3], b_arr[i, 7, k, 3]; atol = 1.0e-14)
                end
            end
        end

        # 2. Wall-node doubling + conducting-wall preconditioners on GPU
        sp_iw = SpeciesConfig(name = "H+", charge = 1.0, mass = 25.0, ppc = (4, 4, 1), density = 25.0, u_th = (0.01, 0.01, 0.01), quiet_start = true)
        sp_ew = SpeciesConfig(name = "e-", charge = -1.0, mass = 1.0, ppc = (4, 4, 1), density = 1.0, u_th = (0.05, 0.05, 0.05), quiet_start = true)
        for ptype in (PRECOND_DIAG, PRECOND_BLOCK_JACOBI, PRECOND_BILU)
            sim_gw = ImplicitPICSimulation(
                g_cw, [sp_iw, sp_ew];
                solver_cfg = ImplicitSolverConfig(theta = 0.5, precond_type = ptype, tol = 1.0e-8, max_iter = 100),
                field_bc = fbc_cw, part_bc = pbc_cw,
            )
            init_particles_maxwellian!(sim_gw.species[1], g_cw; rng = MersenneTwister(911))
            init_particles_maxwellian!(sim_gw.species[2], g_cw; rng = MersenneTwister(912))
            init_implicit_fields!(sim_gw; B_fn = (x, y, z) -> (tanh(y - 1.0), 0.0, 0.3))
            sum_implicit_species_moments!(sim_gw)
            (_, _), rho_ig = extract_level_grid_data(g_cw, sim_gw.node_plasma[1][1]; comp = iRho_)
            @test isapprox(sum(rho_ig[:, 1]) / (size(rho_ig, 1) * 25.0), 1.0; atol = 0.05)
            @test isapprox(sum(rho_ig[:, end]) / (size(rho_ig, 1) * 25.0), 1.0; atol = 0.05)
            step_implicit_pic!(sim_gw, 0.05)
            @test sim_gw.last_krylov_iters < 30
        end

        # 3. 1D warm force-free equilibrium preservation (Mode 1 leapfrog), Mode 2 CC & divE on GPU
        mi_me = 25.0; va_c = 0.06
        B_sc = va_c * sqrt(4π); T_sc = 1.0 / (va_c * sqrt(4π)); n_sc = 1.0 / (4π); U_sc = va_c; P_sc = va_c^2
        m_i = 1.0; m_e = 1.0 / mi_me
        nx_f, ny_f = 8, 32; Lx_f, Ly_f = 4.0, 10.0; dx_f = Lx_f / nx_f
        B0 = 1.0; Bg = 0.3; lam = 1.0
        vthi = sqrt(0.5 * 0.5 * B0^2 * P_sc / (n_sc * m_i))
        vthe = sqrt(0.5 * 0.1 * B0^2 * P_sc / (n_sc * m_e))
        g_ff = PICGrid(
            GridConfig(
                n_cells = (nx_f, ny_f, 1),
                prob_lo = (-0.5 * Lx_f, -0.5 * Ly_f, -0.5 * dx_f),
                prob_hi = (0.5 * Lx_f, 0.5 * Ly_f, 0.5 * dx_f),
                is_periodic = (true, false, true),
            ),
        )
        sp_fi = SpeciesConfig(name = "H+", charge = 1.0, mass = m_i, ppc = (4, 4, 1), density = n_sc * m_i, u_th = (vthi, vthi, vthi), quiet_start = true)
        sp_fe = SpeciesConfig(name = "e-", charge = -1.0, mass = m_e, ppc = (4, 4, 1), density = n_sc * m_e, u_th = (vthe, vthe, vthe), quiet_start = true)
        ff_ubulk = (x, y, z) -> begin
            s = sech(y / lam); t = tanh(y / lam); bz = sqrt(B0^2 * s^2 + Bg^2)
            (-U_sc * (-(B0^2 / lam) * s^2 * t / bz), 0.0, -U_sc * (-(B0 / lam) * s^2))
        end
        ff_B = (x, y, z) -> begin
            s = sech(y / lam)
            (B0 * tanh(y / lam) * B_sc, 0.0, sqrt(B0^2 * s^2 + Bg^2) * B_sc)
        end
        dt_ff = 0.025 * T_sc

        sim_ff = ImplicitPICSimulation(
            g_ff, [sp_fi, sp_fe];
            solver_cfg = ImplicitSolverConfig(theta = 0.5, tol = 1.0e-6, max_iter = 200),
            field_bc = fbc_cw, part_bc = pbc_cw,
        )
        init_particles_maxwellian!(sim_ff.species[1], g_ff; density_fn = (x, y, z) -> n_sc * m_i, rng = MersenneTwister(701))
        init_particles_maxwellian!(sim_ff.species[2], g_ff; density_fn = (x, y, z) -> n_sc * m_e, u_bulk_fn = ff_ubulk, rng = MersenneTwister(702))
        init_implicit_fields!(sim_ff; B_fn = ff_B)
        Eb0 = calc_B_energy(g_ff, sim_ff.center_B)
        Et0 = Eb0 + sim_ff.total_plasma_energy + calc_E_energy(g_ff, sim_ff.node_E)
        for _ in 1:80
            step_implicit_pic!(sim_ff, dt_ff)
        end
        Eb1 = calc_B_energy(g_ff, sim_ff.center_B)
        Et1 = Eb1 + sim_ff.total_plasma_energy + calc_E_energy(g_ff, sim_ff.node_E)
        @test abs(Eb1 - Eb0) / Eb0 < 0.015
        @test abs(Et1 - Et0) / Et0 < 1.0e-4
        (_, _), ri_g = extract_level_grid_data(g_ff, sim_ff.node_plasma[1][1]; comp = iRho_)
        ni_gn = Float64.(ri_g) ./ (n_sc * m_i)
        @test isapprox(sum(ni_gn[:, 1]) / size(ni_gn, 1), 1.0; atol = 0.2)
        @test minimum(ni_gn) > 0.4

        # Mode 2 CC on GPU conducting wall
        sim_gcc = ImplicitPICSimulation(
            g_ff, [sp_fi, sp_fe];
            solver_cfg = ImplicitSolverConfig(theta = 0.5, charge_conserving = true, tol = 1.0e-6, nl_tol = 1.0e-6, nl_max_iter = 15, max_iter = 100),
            field_bc = fbc_cw, part_bc = pbc_cw,
        )
        init_particles_maxwellian!(sim_gcc.species[1], g_ff; density_fn = (x, y, z) -> n_sc * m_i, rng = MersenneTwister(711))
        init_particles_maxwellian!(sim_gcc.species[2], g_ff; density_fn = (x, y, z) -> n_sc * m_e, u_bulk_fn = ff_ubulk, rng = MersenneTwister(712))
        init_implicit_fields!(sim_gcc; B_fn = ff_B)
        for _ in 1:3
            step_implicit_pic!(sim_gcc, dt_ff)
            @test sim_gcc.last_nl_rnorm < 1.0e-5
        end

        # GPU divE (:gmres & :mlmg) on conducting wall
        for solv in (:gmres, :mlmg)
            sim_gd = ImplicitPICSimulation(
                g_ff, [sp_fi, sp_fe];
                solver_cfg = ImplicitSolverConfig(theta = 0.5, tol = 1.0e-6, max_iter = 100, correct_divE = true, divE_solver = solv, n_divE_iter = 3, divE_tol = 1.0e-6),
                field_bc = fbc_cw, part_bc = pbc_cw,
            )
            init_particles_maxwellian!(sim_gd.species[1], g_ff; density_fn = (x, y, z) -> n_sc * m_i, rng = MersenneTwister(721))
            init_particles_maxwellian!(sim_gd.species[2], g_ff; density_fn = (x, y, z) -> n_sc * m_e, u_bulk_fn = ff_ubulk, rng = MersenneTwister(722))
            init_implicit_fields!(sim_gd; B_fn = ff_B)
            for _ in 1:3
                step_implicit_pic!(sim_gd, dt_ff)
            end
            @test sim_gd.step == 3
            @test sim_gd.last_krylov_iters < 50
        end

        # 4. Cached GPU MLMG reuse equivalence & invalidation
        @testset "GPU Cached MLMG Reuse and Invalidation" begin
            ext_ka = Base.get_extension(LingXiaoPIC, :LingXiaoPICKAExt)
            sim_gmc = ImplicitPICSimulation(
                g_ff, [sp_fi, sp_fe];
                solver_cfg = ImplicitSolverConfig(
                    theta = 0.5, tol = 1.0e-6, max_iter = 100,
                    correct_divE = true, divE_solver = :mlmg, n_divE_iter = 1, divE_tol = 1.0e-10,
                ),
                field_bc = fbc_cw, part_bc = pbc_cw,
            )
            plo_gm = prob_lo(g_ff, 0); dx_gm = cell_size(g_ff, 0)
            LingXiaoPIC._gpu_fill_mf_fn!(
                sim_gmc.center_divE_rhs[1], plo_gm, dx_gm, 0.5, true,
                (x, y, z) -> (sin(2π * x / Lx_f) * cos(π * y / Ly_f),),
            )
            AMReX.set_val!(sim_gmc.node_chi[1], 0.5)
            backend_gm = ext_ka._grid_backend(g_ff)
            ext_ka._with_ext_stream(; sync_on_exit = true) do
                ext_ka._gpu_solve_divE_mlmg!(sim_gmc, backend_gm)
            end
            cref = sim_gmc.divE_mlmg_cache
            @test cref !== nothing
            (_, _), phi_g0 = extract_level_grid_data(g_ff, sim_gmc.center_phi[1]; comp = 1)
            phi_g0 = Float64.(phi_g0)

            AMReX.set_val!(sim_gmc.node_chi[1], 1.2)
            ext_ka._with_ext_stream(; sync_on_exit = true) do
                ext_ka._gpu_solve_divE_mlmg!(sim_gmc, backend_gm)
            end
            @test sim_gmc.divE_mlmg_cache === cref
            (_, _), phi_gc = extract_level_grid_data(g_ff, sim_gmc.center_phi[1]; comp = 1)
            phi_gc = Float64.(phi_gc)

            sim_gmc.divE_mlmg_cache = nothing
            ext_ka._with_ext_stream(; sync_on_exit = true) do
                ext_ka._gpu_solve_divE_mlmg!(sim_gmc, backend_gm)
            end
            (_, _), phi_gf = extract_level_grid_data(g_ff, sim_gmc.center_phi[1]; comp = 1)
            phi_gf = Float64.(phi_gf)
            @test maximum(abs.(phi_gc .- phi_gf)) / max(maximum(abs.(phi_gf)), 1.0e-12) < 1.0e-9
            @test maximum(abs.(phi_gc .- phi_g0)) > 1.0e-4

            reallocate_fields!(sim_gmc)
            @test sim_gmc.divE_mlmg_cache === nothing
            @test sim_gmc.divE_cmm === nothing
        end

        # 5. GPU multi-FAB :center_mm divE_cleaning! convergence & exact energy invariance
        @testset "GPU Multi-FAB center_mm divE Cleaning" begin
            for is_per_y in (true, false)
                g_gmm = PICGrid(
                    GridConfig(
                        n_cells = (16, 8, 1),
                        prob_lo = (-2.0, -1.0, -0.25),
                        prob_hi = (2.0, 1.0, 0.25),
                        is_periodic = (true, is_per_y, true),
                        max_grid_size = 8,
                    ),
                )
                bybc = is_per_y ? BC_PERIODIC : BC_CONDUCTING
                pybc = is_per_y ? PBC_PERIODIC : PBC_REFLECT
                fbc_gmm = FieldBCConfig(lo = (BC_PERIODIC, bybc, BC_PERIODIC), hi = (BC_PERIODIC, bybc, BC_PERIODIC))
                pbc_gmm = ParticleBCConfig(lo = (PBC_PERIODIC, pybc, PBC_PERIODIC), hi = (PBC_PERIODIC, pybc, PBC_PERIODIC))
                sp_gmm = [
                    SpeciesConfig(name = "H+", charge = 1.0, mass = 1.0, ppc = (4, 4, 1), density = 1.0, u_th = (0.1, 0.1, 0.1)),
                    SpeciesConfig(name = "e-", charge = -1.0, mass = 0.04, ppc = (4, 4, 1), density = 0.04, u_th = (0.5, 0.5, 0.5)),
                ]
                sim_gmm = ImplicitPICSimulation(
                    g_gmm, sp_gmm;
                    solver_cfg = ImplicitSolverConfig(
                        theta = 0.51, correct_divE = true, divE_method = :center_mm,
                        divE_rho_theta = 1.0, n_divE_iter = 10, divE_tol = 1.0e-8,
                    ),
                    field_bc = fbc_gmm, part_bc = pbc_gmm,
                )
                init_particles_maxwellian!(sim_gmm.species[1], g_gmm; rng = MersenneTwister(811), random_pos = true)
                init_particles_maxwellian!(sim_gmm.species[2], g_gmm; rng = MersenneTwister(812), random_pos = true)
                efn_gmm = is_per_y ?
                    ((x, y, z) -> (0.05 * sin(2π * x / 4.0), 0.05 * sin(2π * y / 2.0), 0.0)) :
                    ((x, y, z) -> (0.05 * sin(2π * x / 4.0), 0.0, 0.0))
                init_implicit_fields!(
                    sim_gmm;
                    B_fn = (x, y, z) -> (tanh(y), 0.0, 0.3),
                    E_fn = efn_gmm,
                )
                cmm_g = LingXiaoPIC._ensure_divE_cmm!(sim_gmm)
                inv_dx_g = LingXiaoPIC.inv_cell_size(g_gmm, 0)
                LingXiaoPIC.div_node_to_center!(sim_gmm.node_E[1], sim_gmm.center_div_E[1], inv_dx_g; is_fake_2d = true)
                LingXiaoPIC._gpu_deposit_divE_center_mm!(sim_gmm, cmm_g, false)
                (_, _), de_ga = extract_level_grid_data(g_gmm, sim_gmm.center_div_E[1]; comp = 1)
                (_, _), rh_ga = extract_level_grid_data(g_gmm, cmm_g.center_charge_n[1]; comp = 1)
                rga = Float64.(de_ga) .- 4π .* Float64.(rh_ga)
                rga_in = is_per_y ? rga : rga[:, 2:(end - 1)]
                res_ga = sqrt(sum(abs2, rga_in) / length(rga_in))

                eb0 = calc_B_energy(g_gmm, sim_gmm.center_B)
                ee0 = calc_E_energy(g_gmm, sim_gmm.node_E)
                ep0 = sim_gmm.total_plasma_energy
                divE_cleaning!(sim_gmm, 0.05)
                @test calc_B_energy(g_gmm, sim_gmm.center_B) == eb0
                @test calc_E_energy(g_gmm, sim_gmm.node_E) == ee0
                @test sim_gmm.total_plasma_energy == ep0

                LingXiaoPIC._gpu_deposit_divE_center_mm!(sim_gmm, cmm_g, false)
                (_, _), de_gb = extract_level_grid_data(g_gmm, sim_gmm.center_div_E[1]; comp = 1)
                (_, _), rh_gb = extract_level_grid_data(g_gmm, cmm_g.center_charge_n[1]; comp = 1)
                rgb = Float64.(de_gb) .- 4π .* Float64.(rh_gb)
                rgb_in = is_per_y ? rgb : rgb[:, 2:(end - 1)]
                res_gb = sqrt(sum(abs2, rgb_in) / length(rgb_in))
                @test res_ga > 1.0e-3
                @test res_ga / max(res_gb, 1.0e-15) > 50.0

                step_implicit_pic!(sim_gmm, 0.05)
                @test sim_gmm.step == 1
                @test isfinite(calc_E_energy(g_gmm, sim_gmm.node_E))
            end
        end

        @testset "GPU Milestone 1: AMR Composite Comm, Single-Solve div(E) & Multi-Level Inflow" begin
            g_amr = PICGrid(
                GridConfig(
                    n_cells = (16, 16, 1),
                    prob_lo = (-4.0, -4.0, 0.0),
                    prob_hi = (4.0, 4.0, 1.0),
                    is_periodic = (true, true, true),
                    max_grid_size = 8,
                    max_level = 1,
                    ref_ratio = 2,
                );
                refine_shapes = AbstractGeoShape[BoxShape((-2.0, -2.0, 0.0), (2.0, 2.0, 1.0))],
            )
            @test g_amr.is_gpu
            @test n_levels(g_amr) == 2

            # Helper: stage a MultiFab (including ghosts) to host for scalar-free verification
            _stage_host_mf(mf; nghost = -1) =
                AMReX.copy_mf_to_host!(AMReX.pinned_multifab(mf; nghost = nghost), mf; nghost = nghost, sync = true)
            _stage_host_imf(imf; nghost = -1) =
                AMReX.copy_mf_to_host!(AMReX.pinned_imultifab(imf; nghost = nghost), imf; nghost = nghost, sync = true)
            _upload_mf!(dst, src; nghost = -1) =
                AMReX.copy_mf_to_device!(dst, src; nghost = nghost, sync = true)

            # 1. GPU dive_extend! / dive_fold! exact adjointness <y, T x> == <T^T y, x>
            hval(lev, i, j, k, seed) = sin(12.9898 * (i + 1) + 78.233 * (j + 1) + 37.719 * (k + 1) + 93.173 * (lev + 1) + 51.317 * seed)
            sc_dive = LingXiaoPIC._DivEShellCache(2)
            x_mf = [LingXiaoPIC.allocate_cell_mf(g_amr, l, 1, 1; init_val = 0.0) for l in 0:1]
            y_mf = [LingXiaoPIC.allocate_cell_mf(g_amr, l, 1, 1; init_val = 0.0) for l in 0:1]
            tx_mf = [LingXiaoPIC.allocate_cell_mf(g_amr, l, 1, 1; init_val = 0.0) for l in 0:1]
            tty_mf = [LingXiaoPIC.allocate_cell_mf(g_amr, l, 1, 1; init_val = 0.0) for l in 0:1]
            for l in 0:1
                hx = _stage_host_mf(x_mf[l + 1]; nghost = 1)
                hy = _stage_host_mf(y_mf[l + 1]; nghost = 1)
                hcs = _stage_host_imf(g_amr.cell_status[l + 1]; nghost = 1)
                AMReX.each_fab(hx; tiling = false) do mfi, vbx, xa
                    ya = AMReX.array4(hy, mfi)
                    sa = AMReX.iarray4(hcs, mfi)
                    rx, ry, rz = AMReX.bounds(vbx)
                    ilo, ihi = first(rx), last(rx); jlo, jhi = first(ry), last(ry); klo, khi = first(rz), last(rz)
                    for k in klo:khi, j in (jlo - 1):(jhi + 1), i in (ilo - 1):(ihi + 1)
                        in_v = (ilo <= i <= ihi) && (jlo <= j <= jhi)
                        st = sa[i, j, k, 1]
                        if in_v && Bit.is_owner(st) && !Bit.is_refined(st)
                            xa[i, j, k, 1] = hval(l, i, j, k, 1)
                        end
                        if in_v || (Bit.is_lev_boundary(st) && !Bit.is_domain_boundary(st))
                            ya[i, j, k, 1] = hval(l, i, j, k, 2)
                        end
                    end
                end
                _upload_mf!(x_mf[l + 1], hx; nghost = 1)
                _upload_mf!(y_mf[l + 1], hy; nghost = 1)
                AMReX.copy!(tx_mf[l + 1], x_mf[l + 1], 0, 0, 1, 1)
                AMReX.copy!(tty_mf[l + 1], y_mf[l + 1], 0, 0, 1, 1)
            end
            dive_extend!(tx_mf, g_amr, sc_dive)
            dive_fold!(tty_mf, g_amr, sc_dive)
            AMReX.sync_julia_stream!()
            d_yTx = 0.0; d_TTyx = 0.0
            for l in 0:1
                hx = _stage_host_mf(x_mf[l + 1]; nghost = 1)
                hy = _stage_host_mf(y_mf[l + 1]; nghost = 1)
                htx = _stage_host_mf(tx_mf[l + 1]; nghost = 1)
                htty = _stage_host_mf(tty_mf[l + 1]; nghost = 1)
                hcs = _stage_host_imf(g_amr.cell_status[l + 1]; nghost = 1)
                AMReX.each_fab(hy; tiling = false) do mfi, vbx, ya
                    txa = AMReX.array4(htx, mfi)
                    ttya = AMReX.array4(htty, mfi)
                    xa = AMReX.array4(hx, mfi)
                    sa = AMReX.iarray4(hcs, mfi)
                    rx, ry, rz = AMReX.bounds(vbx)
                    ilo, ihi = first(rx), last(rx); jlo, jhi = first(ry), last(ry); klo, khi = first(rz), last(rz)
                    for k in klo:khi, j in (jlo - 1):(jhi + 1), i in (ilo - 1):(ihi + 1)
                        in_v = (ilo <= i <= ihi) && (jlo <= j <= jhi)
                        st = sa[i, j, k, 1]
                        if in_v || (Bit.is_lev_boundary(st) && !Bit.is_domain_boundary(st))
                            d_yTx += ya[i, j, k, 1] * txa[i, j, k, 1]
                        end
                        if in_v && Bit.is_owner(st) && !Bit.is_refined(st)
                            d_TTyx += ttya[i, j, k, 1] * xa[i, j, k, 1]
                        end
                    end
                end
            end
            @test abs(d_yTx - d_TTyx) / max(abs(d_yTx), abs(d_TTyx), 1.0e-30) < 1.0e-12

            # 2. GPU verify_single_solve_divE_operators & 2-level center_mm divE_cleaning!
            sp_amr = [
                SpeciesConfig(name = "e", charge = -1.0, mass = 1.0, ppc = (3, 3, 1), density = 1.0, u_th = (0.05, 0.05, 0.05)),
                SpeciesConfig(name = "i", charge = 1.0, mass = 16.0, ppc = (3, 3, 1), density = 16.0, u_th = (0.01, 0.01, 0.01)),
            ]
            sim_amr = ImplicitPICSimulation(
                g_amr, sp_amr;
                solver_cfg = ImplicitSolverConfig(
                    theta = 0.5, correct_divE = true, divE_method = :center_mm,
                    divE_rho_theta = 1.0, n_divE_iter = 6, divE_tol = 1.0e-8,
                ),
            )
            init_particles_maxwellian!(sim_amr.species[1], g_amr; rng = MersenneTwister(9101), random_pos = true)
            init_particles_maxwellian!(sim_amr.species[2], g_amr; rng = MersenneTwister(9102), random_pos = true)
            init_implicit_fields!(
                sim_amr;
                B_fn = (x, y, z) -> (0.0, 0.0, 1.0),
                E_fn = (x, y, z) -> (0.05 * sin(2π * x / 8.0), 0.05 * sin(2π * y / 8.0), 0.0),
            )
            vops = verify_single_solve_divE_operators(sim_amr)
            @test vops.adjoint_rel < 1.0e-12
            @test vops.sym_rel < 1.0e-12
            @test vops.uAu >= 0.0
            @test vops.vAv >= 0.0

            cmm_amr = LingXiaoPIC._ensure_divE_cmm!(sim_amr)
            for l in 0:1
                div_node_to_center!(sim_amr.node_E[l + 1], sim_amr.center_div_E[l + 1], inv_cell_size(g_amr, l); is_fake_2d = true)
            end
            LingXiaoPIC._gpu_deposit_divE_center_mm!(sim_amr, cmm_amr, false)
            _leaf_res(sim, cmm) = begin
                s2 = 0.0; cnt = 0
                for l in 0:1
                    hde = _stage_host_mf(sim.center_div_E[l + 1]; nghost = 0)
                    hrh = _stage_host_mf(cmm.center_charge_n[l + 1]; nghost = 0)
                    hcs = _stage_host_imf(sim.grid.cell_status[l + 1]; nghost = 0)
                    AMReX.each_fab(hde; tiling = false) do mfi, vbx, de
                        rh = AMReX.array4(hrh, mfi)
                        st = AMReX.iarray4(hcs, mfi)
                        rx, ry, rz = AMReX.bounds(vbx)
                        for k in rz, j in ry, i in rx
                            if Bit.is_owner(st[i, j, k, 1]) && !Bit.is_refined(st[i, j, k, 1])
                                d = de[i, j, k, 1] - 4π * rh[i, j, k, 1]
                                s2 += d * d
                                cnt += 1
                            end
                        end
                    end
                end
                sqrt(s2 / max(1, cnt))
            end
            r_amr_before = _leaf_res(sim_amr, cmm_amr)
            eb_a0 = calc_B_energy(g_amr, sim_amr.center_B)
            ee_a0 = calc_E_energy(g_amr, sim_amr.node_E)
            divE_cleaning!(sim_amr, 0.02)
            @test calc_B_energy(g_amr, sim_amr.center_B) == eb_a0
            @test calc_E_energy(g_amr, sim_amr.node_E) == ee_a0
            LingXiaoPIC._gpu_deposit_divE_center_mm!(sim_amr, cmm_amr, false)
            r_amr_after = _leaf_res(sim_amr, cmm_amr)
            @test r_amr_before > 1.0e-3
            @test r_amr_before / max(r_amr_after, 1.0e-15) > 10.0

            # 3. GPU composite_prolong! / composite_fold! adjointness, sync_emf_at_interface!, relax_covered_B_to_fine!
            nsc = LingXiaoPIC._NodalShellCache(2)
            nm_u = [LingXiaoPIC.allocate_node_mf(g_amr, l, 3, 1; init_val = 0.0) for l in 0:1]
            nm_v = [LingXiaoPIC.allocate_node_mf(g_amr, l, 3, 1; init_val = 0.0) for l in 0:1]
            nm_pu = [LingXiaoPIC.allocate_node_mf(g_amr, l, 3, 1; init_val = 0.0) for l in 0:1]
            nm_ptv = [LingXiaoPIC.allocate_node_mf(g_amr, l, 3, 1; init_val = 0.0) for l in 0:1]
            for l in 0:1
                hu = _stage_host_mf(nm_u[l + 1]; nghost = 1)
                hv = _stage_host_mf(nm_v[l + 1]; nghost = 1)
                hns = _stage_host_imf(g_amr.node_status[l + 1]; nghost = 0)
                hcs = _stage_host_imf(g_amr.cell_status[l + 1]; nghost = 1)
                AMReX.each_fab(hu; tiling = false) do mfi, vbx, ua
                    va = AMReX.array4(hv, mfi)
                    ns = AMReX.iarray4(hns, mfi)
                    cs = AMReX.iarray4(hcs, mfi)
                    rx, ry, rz = AMReX.bounds(vbx)
                    for k in rz, j in ry, i in rx
                        if Bit.is_owner(ns[i, j, k, 1])
                            is_edge = (l == 1) && LingXiaoPIC._is_coarse_fine_edge(cs, i, j, k, true)
                            for c in 1:3
                                if !is_edge
                                    ua[i, j, k, c] = hval(l, i, j, k, 10 + c)
                                end
                                va[i, j, k, c] = hval(l, i, j, k, 20 + c)
                            end
                        end
                    end
                end
                _upload_mf!(nm_u[l + 1], hu; nghost = 1)
                _upload_mf!(nm_v[l + 1], hv; nghost = 1)
                AMReX.override_sync!(nm_u[l + 1], g_amr.node_status[l + 1], Bit.is_owner, geometry(g_amr, l); ncomp = 3)
                AMReX.copy!(nm_pu[l + 1], nm_u[l + 1], 0, 0, 3, 1)
                AMReX.copy!(nm_ptv[l + 1], nm_v[l + 1], 0, 0, 3, 1)
            end
            composite_prolong!(nm_pu, 3, g_amr, nsc)
            composite_fold!(nm_ptv, 3, g_amr, nsc; do_wall_image = false)
            AMReX.sync_julia_stream!()
            # <v_edge, P u_c> == <P^T v_edge, u_c>
            lhs_cf = 0.0; rhs_cf = 0.0
            let hpu = _stage_host_mf(nm_pu[2]; nghost = 0),
                    hv = _stage_host_mf(nm_v[2]; nghost = 0),
                    hns = _stage_host_imf(g_amr.node_status[2]; nghost = 0),
                    hcs = _stage_host_imf(g_amr.cell_status[2]; nghost = 1)
                AMReX.each_fab(hpu; tiling = false) do mfi, vbx, pua
                    va = AMReX.array4(hv, mfi)
                    ns = AMReX.iarray4(hns, mfi)
                    cs = AMReX.iarray4(hcs, mfi)
                    rx, ry, rz = AMReX.bounds(vbx)
                    for k in rz, j in ry, i in rx
                        if Bit.is_owner(ns[i, j, k, 1]) && LingXiaoPIC._is_coarse_fine_edge(cs, i, j, k, true)
                            for c in 1:3
                                lhs_cf += va[i, j, k, c] * pua[i, j, k, c]
                            end
                        end
                    end
                end
            end
            let hptv = _stage_host_mf(nm_ptv[1]; nghost = 0),
                    hv0 = _stage_host_mf(nm_v[1]; nghost = 0),
                    hu0 = _stage_host_mf(nm_u[1]; nghost = 0),
                    hns0 = _stage_host_imf(g_amr.node_status[1]; nghost = 0)
                AMReX.each_fab(hptv; tiling = false) do mfi, vbx, ptva
                    va = AMReX.array4(hv0, mfi)
                    ua = AMReX.array4(hu0, mfi)
                    ns = AMReX.iarray4(hns0, mfi)
                    rx, ry, rz = AMReX.bounds(vbx)
                    for k in rz, j in ry, i in rx
                        if Bit.is_owner(ns[i, j, k, 1])
                            for c in 1:3
                                rhs_cf += (ptva[i, j, k, c] - va[i, j, k, c]) * ua[i, j, k, c]
                            end
                        end
                    end
                end
            end
            @test abs(lhs_cf - rhs_cf) / max(abs(lhs_cf), abs(rhs_cf), 1.0e-30) < 1.0e-12

            sync_emf_at_interface!(nm_pu, g_amr, nsc)
            AMReX.sync_julia_stream!()
            @test isfinite(AMReX.norm0(nm_pu[1], Int32(0), Int32(0)))
            @test isfinite(AMReX.norm0(nm_pu[2], Int32(0), Int32(0)))

            # relax_covered_B_to_fine! preserves coarse div(B)
            cB_r = [LingXiaoPIC.allocate_cell_mf(g_amr, l, 3, 1; init_val = 0.0) for l in 0:1]
            for l in 0:1
                hb = _stage_host_mf(cB_r[l + 1]; nghost = 0)
                plo = prob_lo(g_amr, l); dx = cell_size(g_amr, l)
                AMReX.each_fab(hb; tiling = false) do _, vbx, ba
                    rx, ry, rz = AMReX.bounds(vbx)
                    for k in rz, j in ry, i in rx
                        x = plo[1] + (i + 0.5) * dx[1]
                        y = plo[2] + (j + 0.5) * dx[2]
                        amp = l == 0 ? 1.0 : 1.5
                        ba[i, j, k, 1] = amp * sin(2π * y / 8.0)
                        ba[i, j, k, 2] = amp * cos(2π * x / 8.0)
                        ba[i, j, k, 3] = 0.2 * amp
                    end
                end
                _upload_mf!(cB_r[l + 1], hb; nghost = 0)
                AMReX.fill_boundary!(cB_r[l + 1], geometry(g_amr, l))
            end
            divB0 = LingXiaoPIC.allocate_node_mf(g_amr, 0, 1, 0; init_val = 0.0)
            divB1 = LingXiaoPIC.allocate_node_mf(g_amr, 0, 1, 0; init_val = 0.0)
            inv_dx0 = inv_cell_size(g_amr, 0)
            div_center_to_node!(cB_r[1], divB0, inv_dx0; is_fake_2d = true)
            rst = LingXiaoPIC._CoveredBRelaxState(g_amr)
            relax_covered_B_to_fine!(cB_r, g_amr, 0, rst; relax_weight = 0.5)
            AMReX.fill_boundary!(cB_r[1], geometry(g_amr, 0))
            div_center_to_node!(cB_r[1], divB1, inv_dx0; is_fake_2d = true)
            AMReX.saxpy!(divB1, -1.0, divB0, 0, 0, 1, 0)
            AMReX.sync_julia_stream!()
            @test AMReX.norm0(divB1, Int32(0), Int32(0)) < 1.0e-12

            # 4. GPU multi-level inject_inflow_particles! skips refined coarse cells
            g_in = PICGrid(
                GridConfig(
                    n_cells = (16, 16, 1),
                    prob_lo = (-4.0, -4.0, 0.0),
                    prob_hi = (4.0, 4.0, 1.0),
                    is_periodic = (false, true, true),
                    max_grid_size = 8,
                    max_level = 1,
                    ref_ratio = 2,
                );
                refine_shapes = AbstractGeoShape[BoxShape((-4.0, -2.0, 0.0), (0.0, 2.0, 1.0))],
            )
            pbc_in = ParticleBCConfig(lo = (PBC_INFLOW, PBC_PERIODIC, PBC_PERIODIC), hi = (PBC_OUTFLOW, PBC_PERIODIC, PBC_PERIODIC))
            icfg_in = InflowBCConfig(
                lo = ([InflowSpeciesState(density = 1.0, u_bulk = (2.0, 0.0, 0.0), u_th = (0.1, 0.1, 0.1))], nothing, nothing),
                hi = (nothing, nothing, nothing),
            )
            sp_in = PicParticles(
                g_in,
                SpeciesConfig(name = "sw", charge = 1.0, mass = 1.0, ppc = (4, 4, 1), density = 1.0, u_bulk = (2.0, 0.0, 0.0), u_th = (0.1, 0.1, 0.1)),
                1,
            )
            n_inj = inject_inflow_particles!(sp_in, g_in, pbc_in, icfg_in, 0.1; rng = MersenneTwister(9201))
            @test n_inj > 0
            # Verify no level-0 particle was injected into refined coarse cells (y in [-2, 2])
            h_cs0 = _stage_host_imf(g_in.cell_status[1]; nghost = 0)
            plo0 = prob_lo(g_in, 0); inv_dx0_in = inv_cell_size(g_in, 0)
            bad_crse = 0
            ext_ka_m1 = Base.get_extension(LingXiaoPIC, :LingXiaoPICKAExt)
            backend_m1 = ext_ka_m1._grid_backend(g_in)
            AMReX.each_fab(h_cs0; tiling = false) do mfi, vbx, cs_arr
                gidx = Int(AMReX.grid_index(mfi)); tidx = Int(AMReX.local_tile_index(mfi))
                np = Int(AMReX.tile_num_particles(sp_in.pc, Int32(0), Int32(gidx), Int32(tidx)))
                np == 0 && return
                id_h = Vector{UInt64}(undef, np)
                px_h = Vector{Float64}(undef, np); py_h = Vector{Float64}(undef, np); pz_h = Vector{Float64}(undef, np)
                qp_h = Vector{Float64}(undef, np); up_h = Vector{Float64}(undef, np); vp_h = Vector{Float64}(undef, np); wp_h = Vector{Float64}(undef, np)
                ext_ka_m1._with_ext_stream(; sync_on_exit = true) do
                    ext_ka_m1._download_tile_soa!(id_h, px_h, py_h, pz_h, qp_h, up_h, vp_h, wp_h, sp_in.pc, backend_m1, 0, gidx, tidx, np)
                end
                rx, ry, _ = AMReX.bounds(vbx)
                for p in 1:np
                    AMReX.is_valid_idcpu(id_h[p]) || continue
                    ii = clamp(floor(Int, (px_h[p] - plo0[1]) * inv_dx0_in[1]), first(rx), last(rx))
                    jj = clamp(floor(Int, (py_h[p] - plo0[2]) * inv_dx0_in[2]), first(ry), last(ry))
                    Bit.is_refined(cs_arr[ii, jj, 0, 1]) && (bad_crse += 1)
                end
            end
            @test bad_crse == 0
        end

        @testset "GPU Milestone 2: Composite AMR Maxwell, Comoving, Upwind & Mars-like Step" begin
            _stage_host_mf(mf; nghost = -1) =
                AMReX.copy_mf_to_host!(AMReX.pinned_multifab(mf; nghost = nghost), mf; nghost = nghost, sync = true)
            _stage_host_imf(imf; nghost = -1) =
                AMReX.copy_mf_to_host!(AMReX.pinned_imultifab(imf; nghost = nghost), imf; nghost = nghost, sync = true)

            function _gpu_max_div_B_level(grid::PICGrid, center_B, lev::Int)::Float64
                inv_dx = inv_cell_size(grid, lev)
                is_f2d = grid.is_fake_2d
                div_mf = LingXiaoPIC.allocate_node_mf(grid, lev, 1, 0; init_val = 0.0)
                div_center_to_node!(center_B[lev + 1], div_mf, inv_dx; is_fake_2d = is_f2d)
                AMReX.sync_julia_stream!()
                h_div = _stage_host_mf(div_mf; nghost = 0)
                h_ns = _stage_host_imf(grid.node_status[lev + 1]; nghost = 0)
                h_cs = _stage_host_imf(grid.cell_status[lev + 1]; nghost = 1)
                dk_lo = is_f2d ? 0 : -1
                is_per = grid.config.is_periodic
                drx, dry, drz = grid.domain_bounds[lev + 1]
                dlo = (first(drx), first(dry), first(drz))
                dhi = (last(drx) + 1, last(dry) + 1, last(drz) + 1)
                m_ref = Ref(0.0)
                AMReX.each_fab(h_div; tiling = false) do mfi, vbx, da
                    nsa = AMReX.iarray4(h_ns, mfi)
                    csa = AMReX.iarray4(h_cs, mfi)
                    rx0, ry0, rz0 = AMReX.bounds(vbx)
                    loc = 0.0
                    @inbounds for k in rz0, j in ry0, i in rx0
                        st = nsa[i, j, k, 1]
                        Bit.is_owner(st) || continue
                        if !is_per[1] && (i == dlo[1] || i == dhi[1])
                            continue
                        end
                        if !is_per[2] && (j == dlo[2] || j == dhi[2])
                            continue
                        end
                        if !is_f2d && !is_per[3] && (k == dlo[3] || k == dhi[3])
                            continue
                        end
                        ok = true
                        for dk in dk_lo:0, dj in -1:0, di in -1:0
                            cst = csa[i + di, j + dj, k + dk, 1]
                            if Bit.is_refined(cst) || Bit.is_lev_boundary(cst) || Bit.is_body(cst)
                                ok = false
                                break
                            end
                        end
                        if ok
                            v = abs(da[i, j, k, 1])
                            v > loc && (loc = v)
                        end
                    end
                    loc > m_ref[] && (m_ref[] = loc)
                end
                return m_ref[]
            end

            # 1. 2-level periodic Composite AMR Maxwell (theta=0.5) energy & div(B) conservation
            g_c = PICGrid(
                GridConfig(
                    n_cells = (16, 16, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (4.0, 4.0, 1.0),
                    is_periodic = (true, true, true), max_grid_size = 8, max_level = 1,
                    ref_ratio = 2,
                );
                refine_shapes = AbstractGeoShape[BoxShape((1.0, 1.0, 0.0), (3.0, 3.0, 1.0))],
            )
            sp_ec = SpeciesConfig(name = "e", charge = -1.0, mass = 1.0, ppc = (2, 2, 1), density = 1.0, u_th = (0.005, 0.005, 0.005), quiet_start = true)
            sp_ic = SpeciesConfig(name = "i", charge = 1.0, mass = 25.0, ppc = (2, 2, 1), density = 25.0, u_th = (0.001, 0.001, 0.001), quiet_start = true)
            scfg_c = ImplicitSolverConfig(
                theta = 0.5, composite_amr = true, krylov_type = SOLVER_GMRES,
                precond_type = PRECOND_BLOCK_JACOBI, tol = 1.0e-10, gmres_restart = 28,
            )
            sim_c = ImplicitPICSimulation(g_c, [sp_ec, sp_ic]; solver_cfg = scfg_c)
            init_particles_maxwellian!(sim_c.species[1], g_c; rng = MersenneTwister(9301))
            init_particles_maxwellian!(sim_c.species[2], g_c; rng = MersenneTwister(9302))
            init_implicit_fields!(sim_c; B_fn = (x, y, z) -> (0.0, 0.0, 1.0), E_fn = (x, y, z) -> (0.0, 0.0, 0.0))

            log_c = EnergyLogEntry[record_implicit_diag(sim_c, 0.0)]
            dt_c = 0.005
            for step in 1:6
                step_implicit_pic!(sim_c, dt_c)
                push!(log_c, record_implicit_diag(sim_c, step * dt_c))
            end
            vf_c = validate_frozen_field(log_c; rtol_eb = 1.0e-3, max_ee_over_eb = 1.0e-3, rtol_etot = 1.0e-2)
            @test vf_c.passed
            @test isfinite(sim_c.last_krylov_rnorm)
            @test _gpu_max_div_B_level(g_c, sim_c.center_B, 0) < 1.0e-11
            @test _gpu_max_div_B_level(g_c, sim_c.center_B, 1) < 1.0e-11

            # 2. Composite matvec linearity A(2x) == 2 A(x)
            ext_ka_m2 = Base.get_extension(LingXiaoPIC, :LingXiaoPICKAExt)
            st_c = LingXiaoPIC.composite_setup!(sim_c)
            gpu_c = ext_ka_m2._COMPOSITE_GPU_CACHE[st_c]
            backend_m2 = ext_ka_m2._grid_backend(g_c)
            ndof_c = 3 * st_c.n_unknown
            x_h = sin.(collect(1:ndof_c) .* 0.13)
            x_d = _CUDA_MOD.CuVector{Float64}(x_h)
            x2_d = 2.0 .* x_d
            y1_d = _CUDA_MOD.zeros(Float64, ndof_c)
            y2_d = _CUDA_MOD.zeros(Float64, ndof_c)
            A_op = ext_ka_m2._GpuCompositeMaxwellOp(sim_c, st_c, gpu_c, backend_m2, dt_c, sim_c.time + 0.5 * dt_c, ndof_c)
            MDV_c = AMReX.GenericMPIDistVector{Float64, typeof(x_d)}
            ext_ka_m2.mul!(MDV_c(y1_d), A_op, MDV_c(x_d))
            ext_ka_m2.mul!(MDV_c(y2_d), A_op, MDV_c(x2_d))
            AMReX.sync_julia_stream!()
            y1_h = Array(y1_d)
            y2_h = Array(y2_d)
            @test ext_ka_m2.norm(y2_h .- 2.0 .* y1_h) / max(ext_ka_m2.norm(y1_h), 1.0) < 1.0e-12

            # 3. GPU Mars-like 3D non-periodic AMR step (comoving + upwind-E + MUSCL curl-upwind B + divE + smooth_J)
            g_m = PICGrid(
                GridConfig(
                    n_cells = (16, 16, 16), prob_lo = (-2.0, -2.0, -2.0), prob_hi = (2.0, 2.0, 2.0),
                    is_periodic = (false, false, false), max_grid_size = 8, max_level = 1,
                    ref_ratio = 2,
                    use_body = true, body_center = (0.0, 0.0, 0.0), body_radius = 0.45,
                    body_field_bc = BODY_LINETIED,
                );
                refine_shapes = AbstractGeoShape[BoxShape((-1.0, -1.0, -1.0), (1.0, 1.0, 1.0))],
            )
            u_sw = (-0.1, 0.0, 0.0)
            b_sw = (0.0, 0.05, 0.0)
            e_sw = (-u_sw[2] * b_sw[3] + u_sw[3] * b_sw[2], -u_sw[3] * b_sw[1] + u_sw[1] * b_sw[3], -u_sw[1] * b_sw[2] + u_sw[2] * b_sw[1])
            sp_em = SpeciesConfig(name = "e", charge = -1.0, mass = 0.0625, ppc = (1, 1, 1), density = 0.0625, u_bulk = u_sw, u_th = (0.05, 0.05, 0.05))
            sp_im = SpeciesConfig(name = "i", charge = 1.0, mass = 1.0, ppc = (1, 1, 1), density = 1.0, u_bulk = u_sw, u_th = (0.0125, 0.0125, 0.0125))
            fbc_m = FieldBCConfig(
                lo = (BC_OUTFLOW, BC_OUTFLOW, BC_OUTFLOW),
                hi = (BC_INFLOW, BC_OUTFLOW, BC_OUTFLOW),
                fixed_B_hi = (b_sw, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
                fixed_E_hi = (e_sw, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
                body_mode = BODY_LINETIED,
            )
            pbc_m = ParticleBCConfig(
                lo = (PBC_ABSORB, PBC_ABSORB, PBC_ABSORB),
                hi = (PBC_INFLOW, PBC_ABSORB, PBC_ABSORB),
                body_mode = BODY_PBC_ABSORB,
            )
            icfg_m = InflowBCConfig(
                hi = (
                    [
                        InflowSpeciesState(density = 0.0625, u_bulk = u_sw, u_th = (0.05, 0.05, 0.05)),
                        InflowSpeciesState(density = 1.0, u_bulk = u_sw, u_th = (0.0125, 0.0125, 0.0125)),
                    ],
                    nothing,
                    nothing,
                ),
            )
            scfg_m = ImplicitSolverConfig(
                theta = 0.55, composite_amr = true, solve_in_comoving = true,
                use_upwind_E = true, c_max_E = -1.0, use_lagged_limiter = true,
                use_upwind_B = true, use_curl_upwind_B = true, fixed_upwind_vel = 0.0,
                limiter_theta_B = 1.0, smooth_J = true, n_smooth_J = 1,
                correct_divE = true, divE_method = :center_mm, n_divE_iter = 2,
                tol = 1.0e-6, max_iter = 100, gmres_restart = 25,
            )
            sim_m = ImplicitPICSimulation(g_m, [sp_em, sp_im]; solver_cfg = scfg_m, field_bc = fbc_m, part_bc = pbc_m, inflow_cfg = icfg_m)
            init_particles_maxwellian!(sim_m.species[1], g_m; rng = MersenneTwister(9401))
            init_particles_maxwellian!(sim_m.species[2], g_m; rng = MersenneTwister(9402))
            init_implicit_fields!(sim_m; B_fn = (x, y, z) -> b_sw, E_fn = (x, y, z) -> e_sw)

            for _ in 1:3
                step_implicit_pic!(sim_m, 0.05)
            end
            # Verify GPU comoving / upwind helper outputs are populated and finite
            @test sim_m.u_bg !== nothing && length(sim_m.u_bg) == 2
            @test sim_m.e_bg !== nothing && length(sim_m.e_bg) == 2
            @test sim_m.node_chi_p !== nothing && length(sim_m.node_chi_p) == 2
            @test sim_m.u_upwind_E !== nothing && length(sim_m.u_upwind_E) == 2
            @test sim_m.a_vac_upwind_B !== nothing && length(sim_m.a_vac_upwind_B) == 2
            for l in 0:1
                @test AMReX.min_val(sim_m.node_chi_p[l + 1], Int32(0), Int32(0)) >= 0.0
                @test AMReX.min_val(sim_m.u_upwind_E[l + 1], Int32(0), Int32(0)) > 0.0
                @test AMReX.min_val(sim_m.a_vac_upwind_B[l + 1], Int32(0), Int32(0)) > 0.0
                @test isfinite(AMReX.norm0(sim_m.node_E[l + 1], Int32(0), Int32(0)))
            end
            # Check exact e_bg == -u_bg x B on strictly unrefined interior nodes of level 0
            LingXiaoPIC.update_u_bg_e_bg!(sim_m)
            h_ub0 = _stage_host_mf(sim_m.u_bg[1]; nghost = 0)
            h_eb0 = _stage_host_mf(sim_m.e_bg[1]; nghost = 0)
            h_b0_m = _stage_host_mf(sim_m.node_B[1]; nghost = 0)
            h_ns0_m = _stage_host_imf(g_m.node_status[1]; nghost = 0)
            max_eb_err = 0.0
            AMReX.each_fab(h_eb0; tiling = false) do mfi, vbx, ea
                ua = AMReX.array4(h_ub0, mfi)
                ba = AMReX.array4(h_b0_m, mfi)
                nsa = AMReX.iarray4(h_ns0_m, mfi)
                rx0, ry0, rz0 = AMReX.bounds(vbx)
                for k in rz0, j in ry0, i in rx0
                    st = nsa[i, j, k, 1]
                    (Bit.is_refined(st) || Bit.is_domain_boundary(st)) && continue
                    max_eb_err = max(
                        max_eb_err,
                        abs(ea[i, j, k, 1] - (-ua[i, j, k, 2] * ba[i, j, k, 3] + ua[i, j, k, 3] * ba[i, j, k, 2])),
                        abs(ea[i, j, k, 2] - (-ua[i, j, k, 3] * ba[i, j, k, 1] + ua[i, j, k, 1] * ba[i, j, k, 3])),
                        abs(ea[i, j, k, 3] - (-ua[i, j, k, 1] * ba[i, j, k, 2] + ua[i, j, k, 2] * ba[i, j, k, 1])),
                    )
                end
            end
            @test max_eb_err < 1.0e-12
            @test isfinite(sim_m.last_krylov_rnorm)
            @test _gpu_max_div_B_level(g_m, sim_m.center_B, 0) < 1.0e-10
            @test _gpu_max_div_B_level(g_m, sim_m.center_B, 1) < 1.0e-10
            bmax_l0 = max(
                abs(AMReX.max_val(sim_m.center_B[1], Int32(0), Int32(0))),
                abs(AMReX.max_val(sim_m.center_B[1], Int32(1), Int32(0))),
                abs(AMReX.max_val(sim_m.center_B[1], Int32(2), Int32(0))),
            )
            bmax_l1 = max(
                abs(AMReX.max_val(sim_m.center_B[2], Int32(0), Int32(0))),
                abs(AMReX.max_val(sim_m.center_B[2], Int32(1), Int32(0))),
                abs(AMReX.max_val(sim_m.center_B[2], Int32(2), Int32(0))),
            )
            @test isfinite(bmax_l0) && bmax_l0 < 1.0
            @test isfinite(bmax_l1) && bmax_l1 < 1.0
            @test AMReX.total_number_of_particles(sim_m.species[1].pc) > 0
            @test AMReX.total_number_of_particles(sim_m.species[2].pc) > 0
        end
    end
end

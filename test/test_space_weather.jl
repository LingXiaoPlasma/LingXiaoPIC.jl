using Exosphere
using IonosphereElectrodynamics
using MagnetostaticsCore: MagnetostaticsCore
using PlasmaPopulations: BiMaxwellian, Oriented, Population, Proton
using Random: MersenneTwister
using StaticArrays

@testset "M2C: General Exosphere Two-Way Reactions & BODY_IONOSPHERE (Hybrid & Implicit PIC)" begin
    if !AMReX.amrex_initialized()
        AMReX.amrex_init(false)
    end

    @testset "ReactionSet with General GriddedNeutralField (drift u_n, two-way feedback, active_only)" begin
        us = NormalizedUnits()
        cfg = GridConfig(
            n_cells = (4, 4, 4),
            prob_lo = (-2.0, -2.0, -2.0),
            prob_hi = (2.0, 2.0, 2.0),
            is_periodic = (true, true, true),
            max_grid_size = 4,
        )
        grid = PICGrid(cfg)
        sp_i = SpeciesConfig(
            name = "H+", charge = 1.0, mass = 1.0,
            ppc = (2, 2, 2), density = 1.0,
            u_bulk = (0.0, 0.0, 0.0), u_th = (0.05, 0.05, 0.05),
        )
        sim = HybridSimulation(grid, [sp_i]; solver_cfg = HybridSolverConfig(electron_temperature = 0.2))
        init_particles_maxwellian!(sim.species[1], grid; rng = MersenneTwister(11))
        init_hybrid_fields!(sim; B_fn = (x, y, z) -> (0.0, 0.0, 1.0))

        # Build GriddedNeutralField matched to [-2, 2]^3 cell centers (-1.5:1.0:1.5) with non-zero neutral drift
        ngrid = CartesianNeutralGrid((-1.5, -1.5, -1.5), (1.0, 1.0, 1.0), (4, 4, 4))
        g_neu = GriddedNeutralField(ngrid, 1; masses = [1.0], two_way = true)
        g_neu.n .= 5.0
        g_neu.T .= 0.2
        g_neu.u .= Ref(SVector{3, Float64}(0.35, -0.15, 0.0))

        # Mark only half the box as kinetic_active when testing active_only = true
        rs_all = ReactionSet(
            us, sim;
            exosphere = g_neu,
            component_species = [1],
            photo_rates = [0.5],
            source_particles = SourceParticles(ppc = (1, 1, 1)),
            active_only = false,
        )
        reset_sources!(g_neu.sources)
        np_before = Int(AMReX.total_number_of_particles(sim.species[1].pc))
        apply_reactions!(sim, rs_all, 0.01)
        np_after = Int(AMReX.total_number_of_particles(sim.species[1].pc))
        @test np_after > np_before
        @test sum(g_neu.sources.dn) < 0.0
        @test sum(g_neu.sources.dmom_x) < 0.0  # neutral loses +x momentum because u_nx > 0
        @test sum(g_neu.sources.dmom_y) > 0.0  # neutral loses -y momentum because u_ny < 0

        # Active-only masking: if NO cells are kinetic_active, zero sources injected & zero two-way feedback
        rs_masked = ReactionSet(
            us, sim;
            exosphere = g_neu,
            component_species = [1],
            photo_rates = [0.5],
            source_particles = SourceParticles(ppc = (1, 1, 1)),
            active_only = true,
        )
        reset_sources!(g_neu.sources)
        np_m0 = Int(AMReX.total_number_of_particles(sim.species[1].pc))
        apply_reactions!(sim, rs_masked, 0.01)
        np_m1 = Int(AMReX.total_number_of_particles(sim.species[1].pc))
        @test np_m1 == np_m0
        @test sum(abs, g_neu.sources.dn) == 0.0
    end

    @testset "BODY_IONOSPHERE in 3D Dipole HybridSimulation & ImplicitPICSimulation" begin
        g_cfg = GridConfig(
            n_cells = (8, 8, 8),
            prob_lo = (-4.0, -4.0, -4.0),
            prob_hi = (4.0, 4.0, 4.0),
            is_periodic = (false, false, false),
            max_grid_size = 8,
            use_body = true,
            body_radius = 1.5,
            body_field_bc = BODY_IONOSPHERE,
        )
        grid = PICGrid(g_cfg)
        b_field = IntrinsicBField(; dipole = DipoleB0((0.0, 0.0, 0.0), (0.0, 0.0, -2.0)))
        bc_cfg = FieldBCConfig(
            lo = (BC_OUTFLOW, BC_OUTFLOW, BC_OUTFLOW),
            hi = (BC_INFLOW, BC_OUTFLOW, BC_OUTFLOW),
            body_mode = BODY_IONOSPHERE,
        )
        pbc_cfg = ParticleBCConfig(
            lo = (PBC_OUTFLOW, PBC_OUTFLOW, PBC_OUTFLOW),
            hi = (PBC_INFLOW, PBC_OUTFLOW, PBC_OUTFLOW),
            absorb_at_body = true,
        )
        sp_i = SpeciesConfig(
            name = "ions", charge = 1.0, mass = 1.0,
            ppc = (1, 1, 1), density = 1.0,
            u_bulk = (0.0, 0.0, 0.0), u_th = (0.05, 0.05, 0.05),
        )
        sp_e = SpeciesConfig(
            name = "electrons", charge = -1.0, mass = 0.04,
            ppc = (1, 1, 1), density = 1.0,
            u_bulk = (0.0, 0.0, 0.0), u_th = (0.1, 0.1, 0.1),
        )

        icfg = IonosphereConfig(; n_theta_hem = 13, n_phi = 24, conductance = UniformConductance(5.0, 2.0))
        isolver = IonosphereSolver(icfg; r_iono = 0.75, dipole_moment = (0.0, 0.0, -2.0))
        coupler_h = PICIonosphereCoupler(isolver; r_fac = 2.0, fac_scale = 1.0, e_scale = 1.0)

        hsim = HybridSimulation(
            grid, [sp_i];
            solver_cfg = HybridSolverConfig(use_predictor_corrector = false, n_subcycle = 1),
            field_bc = bc_cfg, part_bc = pbc_cfg,
            intrinsic_field = b_field, ionosphere = coupler_h,
        )
        init_particles_maxwellian!(hsim.species[1], grid; rng = MersenneTwister(31))
        init_hybrid_fields!(hsim; B_fn = (x, y, z) -> begin
            r2 = x * x + y * y + z * z + 1.0
            (-0.05 * y / r2, 0.05 * x / r2, 0.02 * (x * z) / r2)
        end)

        @test update_ionosphere!(coupler_h, hsim; force = true)
        @test maximum(abs, isolver.jr_outward) > 0.0
        @test maximum(abs, isolver.phi_pot) > 0.0

        step_hybrid!(hsim, 0.005)
        @test isfinite(calc_B_energy(grid, hsim.center_B))
        @test isfinite(calc_E_energy(grid, hsim.node_E))

        # Check E on body nodes satisfies E ⋅ B0 == 0 and has non-zero convection E
        plo = prob_lo(grid, 0)
        dx = cell_size(grid, 0)
        max_eb = 0.0
        max_e_body = 0.0
        AMReX.each_fab(hsim.node_E[1]) do mfi, vbx, arr
            ns_arr = AMReX.iarray4(grid.node_status[1], mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for k in rz, j in ry, i in rx
                if Bit.is_body(ns_arr[i, j, k, 1])
                    ex, ey, ez = arr[i, j, k, 1], arr[i, j, k, 2], arr[i, j, k, 3]
                    em = sqrt(ex^2 + ey^2 + ez^2)
                    em > max_e_body && (max_e_body = em)
                    b0 = eval_b0(b_field, plo[1] + i * dx[1], plo[2] + j * dx[2], plo[3] + k * dx[3])
                    bm = sqrt(b0[1]^2 + b0[2]^2 + b0[3]^2)
                    if em > 1.0e-12 && bm > 0.0
                        eb = abs(ex * b0[1] + ey * b0[2] + ez * b0[3]) / (em * bm)
                        eb > max_eb && (max_eb = eb)
                    end
                end
            end
        end
        @test max_e_body > 0.0
        @test max_eb < 1.0e-12

        # ImplicitPICSimulation with BODY_IONOSPHERE
        isolver2 = IonosphereSolver(icfg; r_iono = 0.75, dipole_moment = (0.0, 0.0, -2.0))
        coupler_i = PICIonosphereCoupler(isolver2; r_fac = 2.0, fac_scale = 1.0, e_scale = 1.0)
        isim = ImplicitPICSimulation(
            grid, [sp_i, sp_e];
            solver_cfg = ImplicitSolverConfig(charge_conserving = false, tol = 1.0e-6, smooth_E = true, n_smooth_E = 1),
            field_bc = bc_cfg, part_bc = pbc_cfg,
            intrinsic_field = b_field, ionosphere = coupler_i,
        )
        for sp in isim.species
            init_particles_maxwellian!(sp, grid; rng = MersenneTwister(41))
        end
        init_implicit_fields!(isim; B_fn = (x, y, z) -> begin
            r2 = x * x + y * y + z * z + 1.0
            (-0.05 * y / r2, 0.05 * x / r2, 0.02 * (x * z) / r2)
        end)
        step_implicit_pic!(isim, 0.005)
        @test isfinite(isim.last_krylov_rnorm)
        @test maximum(abs, isolver2.phi_pot) > 0.0

        max_ei = 0.0; max_ebi = 0.0
        AMReX.each_fab(isim.node_E[1]) do mfi, vbx, arr
            ns_arr = AMReX.iarray4(grid.node_status[1], mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for k in rz, j in ry, i in rx
                if Bit.is_body(ns_arr[i, j, k, 1])
                    ex, ey, ez = arr[i, j, k, 1], arr[i, j, k, 2], arr[i, j, k, 3]
                    em = sqrt(ex^2 + ey^2 + ez^2)
                    em > max_ei && (max_ei = em)
                    b0 = eval_b0(b_field, plo[1] + i * dx[1], plo[2] + j * dx[2], plo[3] + k * dx[3])
                    bm = sqrt(b0[1]^2 + b0[2]^2 + b0[3]^2)
                    if em > 1.0e-12 && bm > 0.0
                        eb = abs(ex * b0[1] + ey * b0[2] + ez * b0[3]) / (em * bm)
                        eb > max_ebi && (max_ebi = eb)
                    end
                end
            end
        end
        @test max_ei > 0.0
        @test max_ebi < 1.0e-12
    end
end

@testset "M3A: MagnetostaticsCore IntrinsicB0 & PlasmaPopulations init_particles_vdf!" begin
    if !AMReX.amrex_initialized()
        AMReX.amrex_init(false)
    end

    dip_pic = DipoleB0(SVector(0.0, 0.0, 0.0), SVector(0.0, 0.0, -1.5))
    dip_core = MagnetostaticsCore.Dipole(SVector(0.0, 0.0, -1.5); k = 1.0)
    @test dip_pic isa MagnetostaticsCore.AbstractMagneticField
    @test dip_pic(1.2, -0.4, 0.6) ≈ dip_core(1.2, -0.4, 0.6) atol = 1.0e-14

    comp = IntrinsicBField(; dipole = dip_pic, extra = MagnetostaticsCore.UniformField(SVector(0.05, 0.0, 0.0)))
    @test comp isa MagnetostaticsCore.AbstractMagneticField
    @test eval_b0(comp, 1.2, -0.4, 0.6) ≈ dip_core(1.2, -0.4, 0.6) + SVector(0.05, 0.0, 0.0) atol = 1.0e-14

    cfg = GridConfig(
        n_cells = (4, 4, 4),
        prob_lo = (-2.0, -2.0, -2.0),
        prob_hi = (2.0, 2.0, 2.0),
        is_periodic = (false, false, false),
        max_grid_size = 4,
    )
    grid = PICGrid(cfg)
    sp_cfg = SpeciesConfig(name = "H+", charge = 1.0, mass = 1.0, ppc = (4, 4, 4), density = 1.0)
    sim = HybridSimulation(
        grid, [sp_cfg];
        solver_cfg = HybridSolverConfig(electron_temperature = 0.05),
        intrinsic_field = dip_core,
    )
    init_hybrid_fields!(sim; B_fn = (x, y, z) -> (0.0, 0.0, 0.0))
    init_particles_maxwellian!(sim.species[1], grid; rng = MersenneTwister(11))
    step_hybrid!(sim, 0.01)
    @test isfinite(calc_B0_energy(grid, sim.b0)) && calc_B0_energy(grid, sim.b0) > 0.0
    @test isfinite(calc_B_energy(grid, sim.center_B))

    function _collect_velocities(sp::PicParticles)
        ux = Float64[]; uy = Float64[]; uz = Float64[]
        for lev in 0:(n_levels(grid) - 1)
            AMReX.each_fab(grid.cell_status[lev + 1]) do mfi, _, _
                gidx = Int(AMReX.grid_index(mfi))
                tidx = Int(AMReX.local_tile_index(mfi))
                np = Int(AMReX.tile_num_particles(sp.pc, Int32(lev), Int32(gidx), Int32(tidx)))
                np == 0 && return
                sv = AMReX.tile_soa_views(sp.pc, lev, gidx, tidx, Val(4), Val(1))
                append!(ux, sv.real[2][1:np])
                append!(uy, sv.real[3][1:np])
                append!(uz, sv.real[4][1:np])
            end
        end
        return ux, uy, uz
    end

    # 1. BiMaxwellian (drift along z, anisotropic T_perp > T_para)
    sp1 = PicParticles(grid, sp_cfg, 1)
    vdf1 = BiMaxwellian(; vth_perp = 0.2, vth_para = 0.05, vd_para = 0.3)
    n1 = init_particles_vdf!(sp1, grid, vdf1; rng = MersenneTwister(101))
    @test n1 == 4^6
    ux1, uy1, uz1 = _collect_velocities(sp1)
    @test abs(sum(uz1) / length(uz1) - 0.3) < 0.01
    var_x1 = sum(ux1 .^ 2) / length(ux1)
    var_z1 = sum((uz1 .- 0.3) .^ 2) / length(uz1)
    @test var_x1 > 8.0 * var_z1

    # 2. Oriented BiMaxwellian (aligned with +y)
    sp2 = PicParticles(grid, sp_cfg, 1)
    vdf2 = Oriented(BiMaxwellian(; vth_perp = 0.2, vth_para = 0.04, vd_para = -0.2), SVector(0.0, 1.0, 0.0))
    n2 = init_particles_vdf!(sp2, grid, vdf2; rng = MersenneTwister(102))
    @test n2 == 4^6
    ux2, uy2, uz2 = _collect_velocities(sp2)
    @test abs(sum(uy2) / length(uy2) + 0.2) < 0.01
    var_x2 = sum(ux2 .^ 2) / length(ux2)
    var_y2 = sum((uy2 .+ 0.2) .^ 2) / length(uy2)
    @test var_x2 > 10.0 * var_y2

    # 3. Population with velocity_scale & callable spatial VDF
    sp3 = PicParticles(grid, sp_cfg, 1)
    pop = Population(Proton, BiMaxwellian(; vth_perp = 1.0e4, vth_para = 1.0e4, vd_para = 2.0e4); n = 1.0e6)
    n3 = init_particles_vdf!(sp3, grid, (x, y, z) -> pop; velocity_scale = 1.0e-5, rng = MersenneTwister(103))
    @test n3 == 4^6
    _, _, uz3 = _collect_velocities(sp3)
    @test abs(sum(uz3) / length(uz3) - 0.2) < 0.01
end

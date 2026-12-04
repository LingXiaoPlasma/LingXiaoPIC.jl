# Ported from FLEKS/tests/freestream, FLEKS/tests/langmuir, FLEKS/tests/beam, FLEKS/tests/counterstream
# Validates:
# 1. Uniform drifting plasma (freestream) in Hybrid-PIC and Full Implicit-PIC:
#    convective electric field E = -u0 x B0 balances Lorentz force, preserving bulk drift velocity,
#    uniform density, and total energy.
# 2. Electrostatic Langmuir oscillation & counter-streaming electron two-stream instability
#    in Full Implicit-PIC, plus divergence cleaning (divE_cleaning!).
# 3. Counter-streaming ion beams in Hybrid-PIC conserving total momentum and bounded energy.

@testset "Free-Stream Drift, Langmuir Wave & Beam Instabilities (freestream, langmuir, beam, counterstream)" begin
    let
        @testset "freestream: Uniform drifting magnetized plasma in Hybrid-PIC and Implicit-PIC" begin
            cfg = GridConfig(
                n_cells = (8, 8, 1),
                prob_lo = (0.0, 0.0, 0.0),
                prob_hi = (1.0, 1.0, 1.0),
                is_periodic = (true, true, true)
            )
            grid = PICGrid(cfg)
            u0 = (0.15, -0.08, 0.0)
            B0 = (0.0, 0.0, 0.5)
            # Convective electric field E0 = -u0 x B0 = (-u0_y B0_z, u0_x B0_z, 0)
            E0 = (-u0[2] * B0[3], u0[1] * B0[3], 0.0)

            sp_h = SpeciesConfig(
                name = "protons", charge = 1.0, mass = 1.0,
                ppc = (2, 2, 1), density = 1.0,
                u_bulk = u0, u_th = (0.0, 0.0, 0.0),
                quiet_start = true
            )
            hsim = HybridSimulation(
                grid, [sp_h];
                solver_cfg = HybridSolverConfig(use_rk4 = true, n_subcycle = 2, use_hall = true)
            )
            init_particles_maxwellian!(hsim.species[1], grid; rng = MersenneTwister(301))
            init_hybrid_fields!(hsim; B_fn = (x, y, z) -> B0)

            inv_before = total_particle_invariants(hsim.species, grid)
            dt = 0.02
            for _ in 1:15
                step_hybrid!(hsim, dt)
            end
            inv_after = total_particle_invariants(hsim.species, grid)

            @test isapprox(inv_after.mass, inv_before.mass; rtol = 1.0e-13)
            @test isapprox(inv_after.px / inv_after.mass, u0[1]; atol = 1.0e-10)
            @test isapprox(inv_after.py / inv_after.mass, u0[2]; atol = 1.0e-10)
            @test isapprox(inv_after.ke, inv_before.ke; rtol = 1.0e-6)

            # Check node_E matches convective E0 = -u0 x B0
            AMReX.each_fab(hsim.node_E[1]) do mfi, vbx, arr
                rx, ry, rz = AMReX.bounds(vbx)
                for k in rz, j in ry, i in rx
                    @test isapprox(arr[i, j, k, 1], E0[1]; atol = 1.0e-4)
                    @test isapprox(arr[i, j, k, 2], E0[2]; atol = 1.0e-4)
                end
            end

            # Full Implicit-PIC quasi-neutral drifting plasma
            sp_e = SpeciesConfig(
                name = "electrons", charge = -1.0, mass = 1.0,
                ppc = (2, 2, 1), density = 1.0,
                u_bulk = u0, u_th = (0.01, 0.01, 0.01),
                quiet_start = true
            )
            sp_i = SpeciesConfig(
                name = "ions", charge = 1.0, mass = 10.0,
                ppc = (2, 2, 1), density = 10.0,
                u_bulk = u0, u_th = (0.003, 0.003, 0.003),
                quiet_start = true
            )
            isim = ImplicitPICSimulation(
                grid, [sp_e, sp_i];
                solver_cfg = ImplicitSolverConfig(theta = 0.5, krylov_type = SOLVER_GMRES, precond_type = PRECOND_BLOCK_JACOBI, tol = 1.0e-10)
            )
            init_particles_maxwellian!(isim.species[1], grid; rng = MersenneTwister(302))
            init_particles_maxwellian!(isim.species[2], grid; rng = MersenneTwister(303))
            init_implicit_fields!(isim; B_fn = (x, y, z) -> B0, E_fn = (x, y, z) -> E0)

            inv_i_before = total_particle_invariants(isim.species, grid)
            for _ in 1:10
                step_implicit_pic!(isim, dt)
            end
            inv_i_after = total_particle_invariants(isim.species, grid)
            @test isapprox(inv_i_after.px, inv_i_before.px; rtol = 1.0e-4)
            @test isapprox(inv_i_after.py, inv_i_before.py; rtol = 1.0e-4)
            @test isapprox(inv_i_after.ke, inv_i_before.ke; rtol = 1.0e-3)
        end

        @testset "langmuir & beam: Implicit-PIC electrostatic oscillation, two-stream & divE_cleaning!" begin
            Lx = 2π
            cfg = GridConfig(
                n_cells = (16, 4, 1),
                prob_lo = (0.0, 0.0, 0.0),
                prob_hi = (Lx, 1.0, 1.0),
                is_periodic = (true, true, true)
            )
            grid = PICGrid(cfg)

            # Counter-streaming electron beams with neutralizing background ions
            v_beam = 0.15
            sp_b1 = SpeciesConfig(
                name = "beam1", charge = -1.0, mass = 1.0,
                ppc = (2, 2, 1), density = 0.5,
                u_bulk = (v_beam, 0.0, 0.0), u_th = (0.02, 0.01, 0.01),
                quiet_start = true
            )
            sp_b2 = SpeciesConfig(
                name = "beam2", charge = -1.0, mass = 1.0,
                ppc = (2, 2, 1), density = 0.5,
                u_bulk = (-v_beam, 0.0, 0.0), u_th = (0.02, 0.01, 0.01),
                quiet_start = true
            )
            sp_ion = SpeciesConfig(
                name = "ions", charge = 1.0, mass = 100.0,
                ppc = (2, 2, 1), density = 100.0,
                u_bulk = (0.0, 0.0, 0.0), u_th = (0.001, 0.001, 0.001),
                quiet_start = true
            )
            # Verify ImplicitSolverConfig enforces 0.5 <= theta <= 1.0 (and theta == 0.5 for charge_conserving)
            @test_throws ArgumentError ImplicitSolverConfig(theta = 0.49)
            @test_throws ArgumentError ImplicitSolverConfig(theta = 1.01)
            @test_throws ArgumentError ImplicitSolverConfig(theta = 0.55, charge_conserving = true)
            @test ImplicitSolverConfig(theta = 0.55).theta == 0.55
            @test ImplicitSolverConfig(theta = 1.0).theta == 1.0

            # Verify exact discrete energy conservation at theta = 0.5 both unsmoothed and
            # with Lapenta (2023) symmetric energy-conserving smoothing (S * M * S)
            for (do_sm, n_sm) in ((false, 0), (true, 2))
                icfg_ec = ImplicitSolverConfig(
                    theta = 0.5,
                    tol = 1.0e-12,
                    max_iter = 80,
                    krylov_type = SOLVER_GMRES,
                    precond_type = PRECOND_BLOCK_JACOBI,
                    correct_divE = false,
                    smooth_E = do_sm,
                    n_smooth_E = n_sm,
                    coef_smooth_E = 0.5,
                )
                sim_ec = ImplicitPICSimulation(grid, [sp_b1, sp_b2, sp_ion]; solver_cfg = icfg_ec)
                init_particles_maxwellian!(sim_ec.species[1], grid; rng = MersenneTwister(401))
                init_particles_maxwellian!(sim_ec.species[2], grid; rng = MersenneTwister(402))
                init_particles_maxwellian!(sim_ec.species[3], grid; rng = MersenneTwister(403))
                init_implicit_fields!(
                    sim_ec;
                    B_fn = (x, y, z) -> (0.0, 0.0, 0.0),
                    E_fn = (x, y, z) -> (0.02 * sin(x), 0.0, 0.0)
                )
                log_ec = EnergyLogEntry[record_implicit_diag(sim_ec, 0.0)]
                for step in 1:10
                    step_implicit_pic!(sim_ec, 0.05)
                    push!(log_ec, record_implicit_diag(sim_ec, step * 0.05))
                end
                @test validate_energy_conservation(log_ec; rtol = 1.0e-10).passed
            end

            icfg = ImplicitSolverConfig(
                theta = 0.5,
                tol = 1.0e-12,
                max_iter = 80,
                krylov_type = SOLVER_GMRES,
                precond_type = PRECOND_BLOCK_JACOBI,
                correct_divE = true,
                n_divE_iter = 10,
                divE_tol = 1.0e-8
            )
            sim = ImplicitPICSimulation(grid, [sp_b1, sp_b2, sp_ion]; solver_cfg = icfg)
            init_particles_maxwellian!(sim.species[1], grid; rng = MersenneTwister(401))
            init_particles_maxwellian!(sim.species[2], grid; rng = MersenneTwister(402))
            init_particles_maxwellian!(sim.species[3], grid; rng = MersenneTwister(403))

            dE = 0.02
            init_implicit_fields!(
                sim;
                B_fn = (x, y, z) -> (0.0, 0.0, 0.0),
                E_fn = (x, y, z) -> (dE * sin(x), 0.0, 0.0)
            )

            log = EnergyLogEntry[record_implicit_diag(sim, 0.0)]
            dt = 0.05
            for step in 1:10
                step_implicit_pic!(sim, dt)
                push!(log, record_implicit_diag(sim, step * dt))
            end

            # GL-ECSIM particle-position div-E cleaning preserves exact discrete energy conservation at theta = 0.5
            ec = validate_energy_conservation(log; rtol = 1.0e-10)
            @test ec.passed
            @test sim.last_krylov_rnorm < 1.0e-8

            # Verify Gauss's law residual is bounded after per-step GL-ECSIM cleaning
            # (note: grid-Nyquist modes lie in the cokernel of average_node_to_center!, while all
            # resolved modes are cleaned; compare against uncleaned residual scale)
            div_node_to_center!(sim.node_E[1], sim.center_div_E[1], inv_cell_size(grid, 0); is_fake_2d = true)
            average_node_to_center!(sim.node_net_charge[1], sim.center_divE_rhs[1]; is_fake_2d = true)
            max_gauss_step = 0.0
            AMReX.each_fab(sim.center_div_E[1]) do mfi, vbx, de_arr
                rq_arr = AMReX.array4(sim.center_divE_rhs[1], mfi)
                rx, ry, rz = AMReX.bounds(vbx)
                for k in rz, j in ry, i in rx
                    max_gauss_step = max(max_gauss_step, abs(de_arr[i, j, k, 1] - 4π * rq_arr[i, j, k, 1]))
                end
            end
            @test max_gauss_step < 0.02

            # Verify divE_cleaning! reduces Gauss's law error on a smooth perturbed E field
            # without modifying E or total energy
            AMReX.each_fab(sim.node_E[1]) do mfi, vbx, arr
                rx, ry, rz = AMReX.bounds(vbx)
                dx = cell_size(grid, 0)
                for k in rz, j in ry, i in rx
                    arr[i, j, k, 1] += 0.1 * sin(2 * i * dx[1])
                end
            end
            AMReX.fill_boundary!(sim.node_E[1], geometry(grid, 0))
            div_node_to_center!(sim.node_E[1], sim.center_div_E[1], inv_cell_size(grid, 0); is_fake_2d = true)
            divE_norm_before = AMReX.norm0(sim.center_div_E[1], Int32(0), Int32(0))
            diag_before = record_implicit_diag(sim, 0.0)
            average_node_to_center!(sim.node_net_charge[1], sim.center_divE_rhs[1]; is_fake_2d = true)
            gauss_before = 0.0
            AMReX.each_fab(sim.center_div_E[1]) do mfi, vbx, de_arr
                rq_arr = AMReX.array4(sim.center_divE_rhs[1], mfi)
                rx, ry, rz = AMReX.bounds(vbx)
                for k in rz, j in ry, i in rx
                    gauss_before = max(gauss_before, abs(de_arr[i, j, k, 1] - 4π * rq_arr[i, j, k, 1]))
                end
            end

            divE_cleaning!(sim, dt)

            div_node_to_center!(sim.node_E[1], sim.center_div_E[1], inv_cell_size(grid, 0); is_fake_2d = true)
            divE_norm_after = AMReX.norm0(sim.center_div_E[1], Int32(0), Int32(0))
            sum_implicit_species_moments!(sim)
            diag_after = record_implicit_diag(sim, 0.0)
            average_node_to_center!(sim.node_net_charge[1], sim.center_divE_rhs[1]; is_fake_2d = true)
            gauss_after = 0.0
            AMReX.each_fab(sim.center_div_E[1]) do mfi, vbx, de_arr
                rq_arr = AMReX.array4(sim.center_divE_rhs[1], mfi)
                rx, ry, rz = AMReX.bounds(vbx)
                for k in rz, j in ry, i in rx
                    gauss_after = max(gauss_after, abs(de_arr[i, j, k, 1] - 4π * rq_arr[i, j, k, 1]))
                end
            end
            @test divE_norm_after == divE_norm_before
            @test abs(diag_after.Etot - diag_before.Etot) <= 1.0e-14 * max(1.0, abs(diag_before.Etot))
            @test gauss_after < 0.1 * gauss_before

            # Mode 2: Exact simultaneous Energy + Gauss's Law conservation (2D unsmoothed & smoothed)
            for do_sm in (false, true)
                icfg_cc = ImplicitSolverConfig(
                    theta = 0.5,
                    tol = 1.0e-12,
                    max_iter = 100,
                    charge_conserving = true,
                    nl_tol = 1.0e-12,
                    nl_max_iter = 20,
                    anderson_m = 4,
                    smooth_E = do_sm,
                    n_smooth_E = 1,
                    coef_smooth_E = 0.5,
                    correct_divE = false,
                    divE_tol = 1.0e-12,
                )
                sim_cc = ImplicitPICSimulation(grid, [sp_b1, sp_b2, sp_ion]; solver_cfg = icfg_cc)
                init_particles_maxwellian!(sim_cc.species[1], grid; rng = MersenneTwister(411))
                init_particles_maxwellian!(sim_cc.species[2], grid; rng = MersenneTwister(412))
                init_particles_maxwellian!(sim_cc.species[3], grid; rng = MersenneTwister(413))
                init_implicit_fields!(
                    sim_cc;
                    B_fn = (x, y, z) -> (0.3, 0.2, 0.5 + 0.02 * cos(x)),
                    E_fn = (x, y, z) -> (0.02 * sin(x), 0.01 * cos(x), 0.005 * sin(x))
                )
                # One-time t=0 Gauss projection (smooth-aware when do_sm == true)
                divE_cleaning!(sim_cc)

                log_cc = EnergyLogEntry[record_implicit_diag(sim_cc, 0.0)]
                for step in 1:8
                    step_implicit_pic!(sim_cc, 0.05)
                    push!(log_cc, record_implicit_diag(sim_cc, step * 0.05))
                end
                @test validate_energy_conservation(log_cc; rtol = 1.0e-11).passed

                # Check discrete Gauss's law residual against (smoothed) cell-averaged net charge
                div_node_to_center!(sim_cc.node_E[1], sim_cc.center_div_E[1], inv_cell_size(grid, 0); is_fake_2d = true)
                if do_sm
                    AMReX.set_val!(sim_cc.node_smooth_E[1], 0.0)
                    AMReX.copy!(sim_cc.node_smooth_E[1], sim_cc.node_net_charge[1], 0, 0, 1, Int(AMReX.n_grow(sim_cc.node_smooth_E[1])))
                    LingXiaoPIC.apply_ec_smooth!(sim_cc.node_smooth_E[1], sim_cc.smooth_scratch3[1], grid, 0, 1, 0.5)
                    average_node_to_center!(sim_cc.node_smooth_E[1], sim_cc.center_divE_rhs[1]; is_fake_2d = true)
                else
                    average_node_to_center!(sim_cc.node_net_charge[1], sim_cc.center_divE_rhs[1]; is_fake_2d = true)
                end
                max_gauss_err = 0.0
                AMReX.each_fab(sim_cc.center_div_E[1]) do mfi, vbx, de_arr
                    rq_arr = AMReX.array4(sim_cc.center_divE_rhs[1], mfi)
                    rx, ry, rz = AMReX.bounds(vbx)
                    for k in rz, j in ry, i in rx
                        max_gauss_err = max(max_gauss_err, abs(de_arr[i, j, k, 1] - 4π * rq_arr[i, j, k, 1]))
                    end
                end
                @test max_gauss_err < 1.0e-9
            end

            # Mode 2: Large-dt stress test (multiple cell crossings, sub-cycling + JFNK fallback)
            let
                sp_fast1 = SpeciesConfig(
                    name = "fast1", charge = -1.0, mass = 1.0,
                    ppc = (2, 2, 1), density = 0.5,
                    u_bulk = (0.5, 0.0, 0.0), u_th = (0.05, 0.02, 0.02),
                    quiet_start = true
                )
                sp_fast2 = SpeciesConfig(
                    name = "fast2", charge = -1.0, mass = 1.0,
                    ppc = (2, 2, 1), density = 0.5,
                    u_bulk = (-0.5, 0.0, 0.0), u_th = (0.05, 0.02, 0.02),
                    quiet_start = true
                )
                icfg_big = ImplicitSolverConfig(
                    theta = 0.5,
                    tol = 1.0e-12,
                    max_iter = 100,
                    charge_conserving = true,
                    nl_tol = 1.0e-11,
                    nl_max_iter = 20,
                    subcycle_cfl = 0.5,
                    subcycle_wc_dt = 0.25,
                    correct_divE = false,
                    divE_tol = 1.0e-12,
                )
                sim_big = ImplicitPICSimulation(grid, [sp_fast1, sp_fast2, sp_ion]; solver_cfg = icfg_big)
                init_particles_maxwellian!(sim_big.species[1], grid; rng = MersenneTwister(421))
                init_particles_maxwellian!(sim_big.species[2], grid; rng = MersenneTwister(422))
                init_particles_maxwellian!(sim_big.species[3], grid; rng = MersenneTwister(423))
                init_implicit_fields!(
                    sim_big;
                    B_fn = (x, y, z) -> (0.3, 0.2, 0.5),
                    E_fn = (x, y, z) -> (0.02 * sin(x), 0.0, 0.0)
                )
                divE_cleaning!(sim_big)

                log_big = EnergyLogEntry[record_implicit_diag(sim_big, 0.0)]
                for step in 1:5
                    step_implicit_pic!(sim_big, 0.8)
                    push!(log_big, record_implicit_diag(sim_big, step * 0.8))
                end
                @test validate_energy_conservation(log_big; rtol = 1.0e-10).passed
                div_node_to_center!(sim_big.node_E[1], sim_big.center_div_E[1], inv_cell_size(grid, 0); is_fake_2d = true)
                average_node_to_center!(sim_big.node_net_charge[1], sim_big.center_divE_rhs[1]; is_fake_2d = true)
                max_gauss_big = 0.0
                AMReX.each_fab(sim_big.center_div_E[1]) do mfi, vbx, de_arr
                    rq_arr = AMReX.array4(sim_big.center_divE_rhs[1], mfi)
                    rx, ry, rz = AMReX.bounds(vbx)
                    for k in rz, j in ry, i in rx
                        max_gauss_big = max(max_gauss_big, abs(de_arr[i, j, k, 1] - 4π * rq_arr[i, j, k, 1]))
                    end
                end
                @test max_gauss_big < 1.0e-8
            end

            # Mode 2: 3D magnetized exact Energy + Gauss's Law conservation
            let
                grid3d = PICGrid(
                    GridConfig(
                        n_cells = (6, 4, 4),
                        prob_lo = (0.0, 0.0, 0.0),
                        prob_hi = (2π, 2.0, 2.0),
                        is_periodic = (true, true, true)
                    )
                )
                sp_e3 = SpeciesConfig(
                    name = "e3d", charge = -1.0, mass = 1.0,
                    ppc = (1, 1, 1), density = 1.0,
                    u_bulk = (0.15, -0.05, 0.08), u_th = (0.05, 0.05, 0.05),
                    quiet_start = true
                )
                sp_i3 = SpeciesConfig(
                    name = "i3d", charge = 1.0, mass = 100.0,
                    ppc = (1, 1, 1), density = 100.0,
                    u_bulk = (0.0, 0.0, 0.0), u_th = (0.005, 0.005, 0.005),
                    quiet_start = true
                )
                icfg3 = ImplicitSolverConfig(
                    theta = 0.5, tol = 1.0e-12, max_iter = 100,
                    charge_conserving = true, nl_tol = 1.0e-12, nl_max_iter = 20,
                    smooth_E = true, n_smooth_E = 1, coef_smooth_E = 0.5,
                    correct_divE = false, n_divE_iter = 40, divE_tol = 1.0e-12,
                )
                sim3 = ImplicitPICSimulation(grid3d, [sp_e3, sp_i3]; solver_cfg = icfg3)
                init_particles_maxwellian!(sim3.species[1], grid3d; rng = MersenneTwister(431))
                init_particles_maxwellian!(sim3.species[2], grid3d; rng = MersenneTwister(432))
                init_implicit_fields!(
                    sim3;
                    B_fn = (x, y, z) -> (0.3, 0.2, 0.5),
                    E_fn = (x, y, z) -> (0.02 * sin(x), 0.01 * cos(π * y), 0.01 * sin(π * z))
                )
                divE_cleaning!(sim3)

                log3 = EnergyLogEntry[record_implicit_diag(sim3, 0.0)]
                for step in 1:5
                    step_implicit_pic!(sim3, 0.05)
                    push!(log3, record_implicit_diag(sim3, step * 0.05))
                end
                @test validate_energy_conservation(log3; rtol = 1.0e-11).passed
                div_node_to_center!(sim3.node_E[1], sim3.center_div_E[1], inv_cell_size(grid3d, 0); is_fake_2d = false)
                AMReX.set_val!(sim3.node_smooth_E[1], 0.0)
                AMReX.copy!(sim3.node_smooth_E[1], sim3.node_net_charge[1], 0, 0, 1, Int(AMReX.n_grow(sim3.node_smooth_E[1])))
                LingXiaoPIC.apply_ec_smooth!(sim3.node_smooth_E[1], sim3.smooth_scratch3[1], grid3d, 0, 1, 0.5)
                average_node_to_center!(sim3.node_smooth_E[1], sim3.center_divE_rhs[1]; is_fake_2d = false)
                max_gauss_3d = 0.0
                AMReX.each_fab(sim3.center_div_E[1]) do mfi, vbx, de_arr
                    rq_arr = AMReX.array4(sim3.center_divE_rhs[1], mfi)
                    rx, ry, rz = AMReX.bounds(vbx)
                    for k in rz, j in ry, i in rx
                        max_gauss_3d = max(max_gauss_3d, abs(de_arr[i, j, k, 1] - 4π * rq_arr[i, j, k, 1]))
                    end
                end
                @test max_gauss_3d < 1.0e-9
            end
        end

        @testset "counterstream: Counter-streaming ion beams in Hybrid-PIC" begin
            cfg = GridConfig(
                n_cells = (16, 4, 1),
                prob_lo = (0.0, 0.0, 0.0),
                prob_hi = (2π, 1.0, 1.0),
                is_periodic = (true, true, true)
            )
            grid = PICGrid(cfg)
            sp1 = SpeciesConfig(
                name = "beam_plus", charge = 1.0, mass = 1.0,
                ppc = (2, 2, 1), density = 0.5,
                u_bulk = (0.2, 0.0, 0.0), u_th = (0.02, 0.02, 0.02),
                quiet_start = true
            )
            sp2 = SpeciesConfig(
                name = "beam_minus", charge = 1.0, mass = 1.0,
                ppc = (2, 2, 1), density = 0.5,
                u_bulk = (-0.2, 0.0, 0.0), u_th = (0.02, 0.02, 0.02),
                quiet_start = true
            )
            sim = HybridSimulation(
                grid, [sp1, sp2];
                solver_cfg = HybridSolverConfig(use_rk4 = true, n_subcycle = 2, use_upwind = true, upwind_limiter_theta = 0.0)
            )
            init_particles_maxwellian!(sim.species[1], grid; rng = MersenneTwister(501))
            init_particles_maxwellian!(sim.species[2], grid; rng = MersenneTwister(502))
            init_hybrid_fields!(sim; B_fn = (x, y, z) -> (1.0, 0.01 * sin(x), 0.01 * cos(x)))

            inv0 = total_particle_invariants(sim.species, grid)
            @test abs(inv0.px) < 1.0e-12

            log = EnergyLogEntry[record_hybrid_diag(sim, 0.0)]
            dt = 0.02
            for step in 1:15
                step_hybrid!(sim, dt)
                push!(log, record_hybrid_diag(sim, step * dt))
            end

            ec = validate_energy_conservation(log; rtol = 0.05)
            @test ec.passed
            inv1 = total_particle_invariants(sim.species, grid)
            @test abs(inv1.px) < 1.0e-3
        end
    end
end

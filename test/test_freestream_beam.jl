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
            grid = FLEKSGrid(cfg)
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
            grid = FLEKSGrid(cfg)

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
            # Verify ImplicitSolverConfig enforces theta == 0.5
            @test_throws ArgumentError ImplicitSolverConfig(theta = 0.51)
            @test_throws ArgumentError ImplicitSolverConfig(theta = 0.55)
            @test_throws ArgumentError ImplicitSolverConfig(theta = 0.49)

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
                tol = 1.0e-10,
                max_iter = 80,
                krylov_type = SOLVER_GMRES,
                precond_type = PRECOND_BLOCK_JACOBI,
                correct_divE = true,
                n_divE_iter = 2,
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

            ec = validate_energy_conservation(log; rtol = 0.05)
            @test ec.passed
            @test sim.last_krylov_rnorm < 1.0e-8

            # Verify divE_cleaning! reduces artificial divergence error on a perturbed E field
            AMReX.each_fab(sim.node_E[1]) do mfi, vbx, arr
                rx, ry, rz = AMReX.bounds(vbx)
                dx = cell_size(grid, 0)
                for k in rz, j in ry, i in rx
                    arr[i, j, k, 1] += 0.1 * sin(2 * i * dx[1])
                end
            end
            AMReX.fill_boundary!(sim.node_E[1], geometry(grid, 0))
            div_node_to_center!(sim.node_E[1], sim.center_div_E[1], inv_cell_size(grid, 0); is_fake_2d = true)
            err_before = AMReX.norm0(sim.center_div_E[1], Int32(0), Int32(0))
            divE_cleaning!(sim, dt)
            div_node_to_center!(sim.node_E[1], sim.center_div_E[1], inv_cell_size(grid, 0); is_fake_2d = true)
            err_after = AMReX.norm0(sim.center_div_E[1], Int32(0), Int32(0))
            @test err_after < err_before
        end

        @testset "counterstream: Counter-streaming ion beams in Hybrid-PIC" begin
            cfg = GridConfig(
                n_cells = (16, 4, 1),
                prob_lo = (0.0, 0.0, 0.0),
                prob_hi = (2π, 1.0, 1.0),
                is_periodic = (true, true, true)
            )
            grid = FLEKSGrid(cfg)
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

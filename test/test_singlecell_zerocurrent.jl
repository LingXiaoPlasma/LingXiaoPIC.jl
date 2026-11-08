# Ported from FLEKS/tests/singlecell and FLEKS/tests/zerocurrent
# Validates:
# 1. Single-cell periodic equilibrium in Hybrid-PIC (RK4, SSPRK3, PC) and Full Implicit-PIC
#    (GMRES + Block-Jacobi, BiCGSTAB + Diag): frozen magnetic field, negligible electric field,
#    and machine-precision energy conservation.
# 2. Zero-current vacuum guard (rho == 0 everywhere, 0 macroparticles) in Hybrid-PIC:
#    verifies that the rho > 0 guard in assemble_ohm_E! keeps E = 0 and a sinusoidal B_y(x)
#    perturbation frozen to machine precision.

@testset "Single-Cell Equilibrium & Zero-Current Vacuum Guard (singlecell, zerocurrent)" begin
    let
        @testset "singlecell: Hybrid-PIC frozen field & energy conservation across RK4, SSPRK3, PC" begin
            for (use_rk4, use_pc) in ((true, false), (false, false), (true, true))
                cfg = GridConfig(
                    n_cells = (1, 1, 1),
                    prob_lo = (0.0, 0.0, 0.0),
                    prob_hi = (1.0, 1.0, 1.0),
                    is_periodic = (true, true, true)
                )
                grid = FLEKSGrid(cfg)
                sp_cfg = SpeciesConfig(
                    name = "protons",
                    charge = 1.0,
                    mass = 1.0,
                    ppc = (4, 4, 1),
                    density = 1.0,
                    u_bulk = (0.0, 0.0, 0.0),
                    u_th = (0.01, 0.01, 0.01),
                    quiet_start = true
                )
                h_cfg = HybridSolverConfig(
                    use_rk4 = use_rk4,
                    n_subcycle = 2,
                    use_predictor_corrector = use_pc,
                    use_hall = true,
                    use_upwind = false,
                    electron_temperature = 0.0
                )
                sim = HybridSimulation(grid, [sp_cfg]; solver_cfg = h_cfg)
                init_particles_maxwellian!(sim.species[1], grid; rng = MersenneTwister(101))
                init_hybrid_fields!(sim; B_fn = (x, y, z) -> (0.2, -0.3, 1.0))

                log = EnergyLogEntry[record_hybrid_diag(sim, 0.0)]
                dt = 0.02
                for step in 1:15
                    step_hybrid!(sim, dt)
                    push!(log, record_hybrid_diag(sim, step * dt))
                end

                vf = validate_frozen_field(log; rtol_eb = 1.0e-12, max_ee_over_eb = 1.0e-12, rtol_etot = 1.0e-10)
                @test vf.passed
                @test vf.rel_eb < 1.0e-12
                @test vf.ee_ratio < 1.0e-12
                @test vf.rel_etot < 1.0e-10
            end
        end

        @testset "singlecell: Full Implicit-PIC frozen field & energy conservation (GMRES & BiCGSTAB)" begin
            for (ktype, ptype) in ((SOLVER_GMRES, PRECOND_BLOCK_JACOBI), (SOLVER_BICGSTAB, PRECOND_DIAG))
                cfg = GridConfig(
                    n_cells = (1, 1, 1),
                    prob_lo = (0.0, 0.0, 0.0),
                    prob_hi = (1.0, 1.0, 1.0),
                    is_periodic = (true, true, true)
                )
                grid = FLEKSGrid(cfg)
                sp_e = SpeciesConfig(
                    name = "electrons", charge = -1.0, mass = 1.0,
                    ppc = (4, 4, 1), density = 1.0,
                    u_bulk = (0.0, 0.0, 0.0), u_th = (0.02, 0.02, 0.02),
                    quiet_start = true
                )
                sp_i = SpeciesConfig(
                    name = "ions", charge = 1.0, mass = 25.0,
                    ppc = (4, 4, 1), density = 25.0,
                    u_bulk = (0.0, 0.0, 0.0), u_th = (0.004, 0.004, 0.004),
                    quiet_start = true
                )
                icfg = ImplicitSolverConfig(
                    theta = 0.5,
                    tol = 1.0e-12,
                    max_iter = 50,
                    krylov_type = ktype,
                    precond_type = ptype,
                    correct_divE = false
                )
                sim = ImplicitPICSimulation(grid, [sp_e, sp_i]; solver_cfg = icfg)
                init_particles_maxwellian!(sim.species[1], grid; rng = MersenneTwister(201))
                init_particles_maxwellian!(sim.species[2], grid; rng = MersenneTwister(202))
                init_implicit_fields!(
                    sim;
                    B_fn = (x, y, z) -> (0.1, -0.2, 0.8),
                    E_fn = (x, y, z) -> (0.0, 0.0, 0.0)
                )

                log = EnergyLogEntry[record_implicit_diag(sim, 0.0)]
                dt = 0.05
                for step in 1:12
                    step_implicit_pic!(sim, dt)
                    push!(log, record_implicit_diag(sim, step * dt))
                end

                vf = validate_frozen_field(log; rtol_eb = 1.0e-10, max_ee_over_eb = 1.0e-10, rtol_etot = 1.0e-6)
                @test vf.passed
                @test sim.last_krylov_rnorm < 1.0e-10
            end
        end

        @testset "zerocurrent: Zero-density vacuum guard keeps sinusoidal B_y(x) frozen" begin
            Lx = 2π
            cfg = GridConfig(
                n_cells = (32, 4, 1),
                prob_lo = (0.0, 0.0, 0.0),
                prob_hi = (Lx, 1.0, 1.0),
                is_periodic = (true, true, true)
            )
            grid = FLEKSGrid(cfg)
            sp_cfg = SpeciesConfig(
                name = "protons",
                charge = 1.0,
                mass = 1.0,
                ppc = (1, 1, 1),
                density = 0.0,
                u_bulk = (0.0, 0.0, 0.0),
                u_th = (0.01, 0.01, 0.01)
            )
            h_cfg = HybridSolverConfig(
                use_rk4 = true,
                n_subcycle = 2,
                use_hall = true,
                use_upwind = false,
                electron_temperature = 0.1,
                electron_gamma = 5.0 / 3.0
            )
            sim = HybridSimulation(grid, [sp_cfg]; solver_cfg = h_cfg)
            # Deliberately do NOT add any particles (0 macroparticles -> rho == 0 everywhere)
            @test AMReX.total_number_of_particles(sim.species[1].pc) == 0

            B0 = 1.0
            dB = 0.15
            init_hybrid_fields!(
                sim;
                B_fn = (x, y, z) -> (B0, dB * sin(x), dB * cos(x))
            )

            # Verify initial curl B is non-zero while rho == 0
            curl_center_to_node!(sim.center_B[1], sim.node_J[1], inv_cell_size(grid, 0); is_fake_2d = true)
            @test AMReX.norm0(sim.node_J[1], Int32(1), Int32(0)) > 0.05

            log = EnergyLogEntry[record_hybrid_diag(sim, 0.0)]
            dt = 0.02
            for step in 1:15
                step_hybrid!(sim, dt)
                push!(log, record_hybrid_diag(sim, step * dt))
            end

            vf = validate_frozen_field(log; rtol_eb = 1.0e-13, max_ee_over_eb = 1.0e-13, rtol_etot = 1.0e-13)
            @test vf.passed
            @test AMReX.norm0(sim.node_E[1], Int32(0), Int32(0)) == 0.0
            @test AMReX.norm0(sim.node_E[1], Int32(1), Int32(0)) == 0.0
            @test AMReX.norm0(sim.node_E[1], Int32(2), Int32(0)) == 0.0

            # Also verify spatial profile of B_y(x) matches initial profile to machine precision
            dx = cell_size(grid, 0)
            max_err_by = 0.0
            AMReX.each_fab(sim.center_B[1]) do mfi, vbx, arr
                rx, ry, rz = AMReX.bounds(vbx)
                for k in rz, j in ry, i in rx
                    xc = (i + 0.5) * dx[1]
                    max_err_by = max(max_err_by, abs(arr[i, j, k, 2] - dB * sin(xc)))
                end
            end
            @test max_err_by < 1.0e-14
        end
    end
end

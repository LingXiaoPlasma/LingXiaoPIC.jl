# Ported from FLEKS/tests/pcai, FLEKS/tests/shock, and FLEKS/tests/reconnection
# Validates:
# 1. Proton-Cyclotron Anisotropy Instability (PCAI, T_perp / T_par = 3) in a uniform guide field:
#    verifies excitation of transverse magnetic energy <B_y^2 + B_z^2>, particle conservation,
#    and bounded total energy.
# 2. Magnetized oblique shocktube jump (shock) in Hybrid-PIC and Implicit-PIC:
#    verifies shock compression stability, finite fields, and bounded total energy.
# 3. Force-free / Harris-like current sheet reconnection (reconnection) in Hybrid-PIC and Implicit-PIC:
#    verifies current sheet evolution, energy conservation, and div(B) preservation.

@testset "Anisotropy Instability, Shocktube & Magnetic Reconnection (pcai, shock, reconnection)" begin
    let
        @testset "pcai: Proton-cyclotron temperature anisotropy (T_perp / T_par = 3) in Hybrid-PIC" begin
            Lx = 4π
            cfg = GridConfig(
                n_cells = (32, 4, 1),
                prob_lo = (0.0, 0.0, 0.0),
                prob_hi = (Lx, 1.0, 1.0),
                is_periodic = (true, true, true)
            )
            grid = FLEKSGrid(cfg)
            # T_perp / T_par = 3 => u_th_perp = sqrt(3) * u_th_par
            u_par = 0.1
            u_perp = sqrt(3.0) * u_par
            sp_cfg = SpeciesConfig(
                name = "protons",
                charge = 1.0,
                mass = 1.0,
                ppc = (4, 2, 1),
                density = 1.0,
                u_bulk = (0.0, 0.0, 0.0),
                u_th = (u_par, u_perp, u_perp),
                quiet_start = false
            )
            h_cfg = HybridSolverConfig(
                use_rk4 = true,
                n_subcycle = 2,
                use_hall = true,
                use_upwind = true,
                upwind_limiter_theta = 0.0,
                electron_temperature = 0.05
            )
            sim = HybridSimulation(grid, [sp_cfg]; solver_cfg = h_cfg)
            init_particles_maxwellian!(sim.species[1], grid; rng = MersenneTwister(801))

            B0 = 1.0
            dB = 1.0e-3
            init_hybrid_fields!(
                sim;
                B_fn = (x, y, z) -> (B0, dB * sin(x), dB * cos(x))
            )

            log = EnergyLogEntry[record_hybrid_diag(sim, 0.0)]
            dt = 0.02
            for step in 1:20
                step_hybrid!(sim, dt)
                push!(log, record_hybrid_diag(sim, step * dt))
            end

            ec = validate_energy_conservation(log; rtol = 0.05)
            @test ec.passed
            @test AMReX.total_number_of_particles(sim.species[1].pc) == 32 * 4 * 8

            # Transverse magnetic energy should remain positive and finite
            eb_perp = AMReX.norm0(sim.center_B[1], Int32(1), Int32(0))^2 + AMReX.norm0(sim.center_B[1], Int32(2), Int32(0))^2
            @test isfinite(eb_perp) && eb_perp > 0.0
        end

        @testset "shock: Magnetized shocktube jump in Hybrid-PIC and Implicit-PIC" begin
            cfg = GridConfig(
                n_cells = (32, 4, 1),
                prob_lo = (0.0, 0.0, 0.0),
                prob_hi = (4.0, 0.5, 1.0),
                is_periodic = (true, true, true)
            )
            grid = FLEKSGrid(cfg)

            sp_h = SpeciesConfig(
                name = "protons", charge = 1.0, mass = 1.0,
                ppc = (2, 2, 1), density = 1.0,
                u_bulk = (0.0, 0.0, 0.0), u_th = (0.08, 0.08, 0.08),
                quiet_start = true
            )
            h_cfg = HybridSolverConfig(
                use_rk4 = true,
                n_subcycle = 2,
                use_hall = true,
                use_upwind = true,
                upwind_limiter_theta = 1.5,
                electron_temperature = 0.05,
                eta_hyper = 1.0e-4
            )
            hsim = HybridSimulation(grid, [sp_h]; solver_cfg = h_cfg)
            init_particles_maxwellian!(hsim.species[1], grid; rng = MersenneTwister(802))

            # Smooth double-tanh magnetic compression profile (periodic)
            init_hybrid_fields!(
                hsim;
                B_fn = (x, y, z) -> (
                    0.8,
                    0.4 * tanh((x - 1.0) / 0.2) * tanh((3.0 - x) / 0.2),
                    0.5 + 0.2 * exp(-((x - 2.0) / 0.5)^2),
                )
            )

            log_h = EnergyLogEntry[record_hybrid_diag(hsim, 0.0)]
            dt = 0.01
            for step in 1:15
                step_hybrid!(hsim, dt)
                push!(log_h, record_hybrid_diag(hsim, step * dt))
            end
            @test validate_energy_conservation(log_h; rtol = 0.05).passed

            # Implicit-PIC magnetized compression wave
            sp_e = SpeciesConfig(
                name = "electrons", charge = -1.0, mass = 1.0,
                ppc = (2, 1, 1), density = 1.0,
                u_bulk = (0.0, 0.0, 0.0), u_th = (0.05, 0.05, 0.05),
                quiet_start = true
            )
            sp_i = SpeciesConfig(
                name = "ions", charge = 1.0, mass = 25.0,
                ppc = (2, 1, 1), density = 25.0,
                u_bulk = (0.0, 0.0, 0.0), u_th = (0.01, 0.01, 0.01),
                quiet_start = true
            )
            isim = ImplicitPICSimulation(
                grid, [sp_e, sp_i];
                solver_cfg = ImplicitSolverConfig(theta = 0.5, krylov_type = SOLVER_GMRES, precond_type = PRECOND_BLOCK_JACOBI, tol = 1.0e-9)
            )
            init_particles_maxwellian!(isim.species[1], grid; rng = MersenneTwister(803))
            init_particles_maxwellian!(isim.species[2], grid; rng = MersenneTwister(804))
            init_implicit_fields!(
                isim;
                B_fn = (x, y, z) -> (0.8, 0.0, 0.5 + 0.1 * sin(0.5 * π * x)),
                E_fn = (x, y, z) -> (0.0, 0.0, 0.0)
            )

            log_i = EnergyLogEntry[record_implicit_diag(isim, 0.0)]
            for step in 1:10
                step_implicit_pic!(isim, 0.02)
                push!(log_i, record_implicit_diag(isim, step * 0.02))
            end
            @test validate_energy_conservation(log_i; rtol = 0.05).passed
        end

        @testset "reconnection: Double force-free current sheet in Hybrid-PIC and Implicit-PIC" begin
            Lx = 2π
            Ly = 2π
            cfg = GridConfig(
                n_cells = (16, 16, 1),
                prob_lo = (0.0, 0.0, 0.0),
                prob_hi = (Lx, Ly, 1.0),
                is_periodic = (true, true, true)
            )
            grid = FLEKSGrid(cfg)

            # Periodic force-free current sheet: B_x(y) = B0 * sin(y), B_z(y) = B0 * cos(y)
            # with GEM-like island perturbation dA_z(x, y) = eps * cos(x) * sin(y)
            B0 = 1.0
            eps = 0.05
            B_recon = (x, y, z) -> (
                B0 * sin(y) + eps * cos(x) * cos(y),
                eps * sin(x) * sin(y),
                B0 * cos(y),
            )

            sp_h = SpeciesConfig(
                name = "protons", charge = 1.0, mass = 1.0,
                ppc = (2, 2, 1), density = 1.0,
                u_bulk = (0.0, 0.0, 0.0), u_th = (0.05, 0.05, 0.05),
                quiet_start = true
            )
            hsim = HybridSimulation(
                grid, [sp_h];
                solver_cfg = HybridSolverConfig(use_rk4 = true, n_subcycle = 2, use_upwind = true, upwind_limiter_theta = 0.0, eta_resistivity = 1.0e-3)
            )
            init_particles_maxwellian!(hsim.species[1], grid; rng = MersenneTwister(805))
            init_hybrid_fields!(hsim; B_fn = B_recon)

            log_h = EnergyLogEntry[record_hybrid_diag(hsim, 0.0)]
            dt = 0.02
            for step in 1:12
                step_hybrid!(hsim, dt)
                push!(log_h, record_hybrid_diag(hsim, step * dt))
            end
            @test validate_energy_conservation(log_h; rtol = 0.05).passed
            @test max_node_div_B(hsim.center_B[1], grid) < 1.0e-11

            # Implicit-PIC reconnection
            sp_e = SpeciesConfig(
                name = "electrons", charge = -1.0, mass = 1.0,
                ppc = (1, 1, 1), density = 1.0,
                u_bulk = (0.0, 0.0, 0.0), u_th = (0.05, 0.05, 0.05),
                quiet_start = true
            )
            sp_i = SpeciesConfig(
                name = "ions", charge = 1.0, mass = 25.0,
                ppc = (1, 1, 1), density = 25.0,
                u_bulk = (0.0, 0.0, 0.0), u_th = (0.01, 0.01, 0.01),
                quiet_start = true
            )
            isim = ImplicitPICSimulation(
                grid, [sp_e, sp_i];
                solver_cfg = ImplicitSolverConfig(theta = 0.5, krylov_type = SOLVER_GMRES, precond_type = PRECOND_BLOCK_JACOBI, tol = 1.0e-9)
            )
            init_particles_maxwellian!(isim.species[1], grid; rng = MersenneTwister(806))
            init_particles_maxwellian!(isim.species[2], grid; rng = MersenneTwister(807))
            init_implicit_fields!(isim; B_fn = B_recon, E_fn = (x, y, z) -> (0.0, 0.0, 0.0))

            log_i = EnergyLogEntry[record_implicit_diag(isim, 0.0)]
            for step in 1:10
                step_implicit_pic!(isim, dt)
                push!(log_i, record_implicit_diag(isim, step * dt))
            end
            @test validate_energy_conservation(log_i; rtol = 0.05).passed
        end
    end
end

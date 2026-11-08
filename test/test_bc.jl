# Ported from FLEKS/tests/bc_reflecting, FLEKS/tests/bc_absorb, FLEKS/tests/bc_outflow,
# FLEKS/tests/bc_inflow, and FLEKS/tests/bc_wave
# Validates:
# 1. Specular reflecting particle walls (PBC_REFLECT) conserving particle count and kinetic energy,
#    and conducting field walls (BC_CONDUCTING) reflecting an electromagnetic pulse in Implicit-PIC
#    while conserving electromagnetic energy.
# 2. Absorbing / open particle boundaries (PBC_ABSORB, PBC_OPEN) removing particles that cross
#    domain walls, and outflow / inflow field boundaries (BC_OUTFLOW, BC_INFLOW, BC_FIXED).
# 3. Time-dependent wave injection at low-x boundary (BC_WAVE) launching a propagating transverse
#    Alfven / EM wave into the domain interior while preserving guide field B_x.

@testset "Boundary Conditions: Reflecting, Absorbing, Outflow, Inflow & Wave Injection (bc_*)" begin
    let
        @testset "bc_reflecting: Specular reflecting particles & conducting field walls" begin
            cfg = GridConfig(
                n_cells = (16, 8, 1),
                prob_lo = (0.0, 0.0, 0.0),
                prob_hi = (2.0, 1.0, 1.0),
                is_periodic = (false, true, true)
            )
            grid = FLEKSGrid(cfg)

            # 1. Specular reflecting particle boundaries at x = 0 and x = 2
            pbc_ref = ParticleBCConfig(
                lo = (PBC_REFLECT, PBC_PERIODIC, PBC_PERIODIC),
                hi = (PBC_REFLECT, PBC_PERIODIC, PBC_PERIODIC)
            )
            sp_cfg = SpeciesConfig(
                name = "protons", charge = 1.0, mass = 1.0,
                ppc = (2, 2, 1), density = 1.0,
                u_bulk = (0.8, 0.0, 0.0), u_th = (0.1, 0.1, 0.1),
                quiet_start = true
            )
            sp = PicParticles(grid, sp_cfg, 1)
            n_init = init_particles_maxwellian!(sp, grid; rng = MersenneTwister(901))
            inv_init = total_particle_invariants(sp, grid)

            node_E = [allocate_node_mf(grid, 0, 3; init_val = 0.0)]
            node_B = [allocate_node_mf(grid, 0, 3; init_val = 0.0)]

            # Push particles across x = 2.0 wall multiple times with E = 0, B = 0:
            # Specular reflection must preserve total particle count and exact kinetic energy!
            for _ in 1:15
                push_particles!(sp, grid, node_E, node_B, 0.1; pbc = pbc_ref)
            end
            inv_final = total_particle_invariants(sp, grid)
            @test AMReX.total_number_of_particles(sp.pc) == n_init
            @test isapprox(inv_final.mass, inv_init.mass; rtol = 1.0e-14)
            @test isapprox(inv_final.ke, inv_init.ke; rtol = 1.0e-13)
            # Bulk x-momentum should have reversed after bouncing off x = 2.0 wall
            @test inv_final.px < 0.0

            # 2. Conducting electromagnetic cavity in Implicit-PIC (vacuum pulse bouncing between walls)
            fbc_cond = FieldBCConfig(
                lo = (BC_CONDUCTING, BC_PERIODIC, BC_PERIODIC),
                hi = (BC_CONDUCTING, BC_PERIODIC, BC_PERIODIC)
            )
            sp_vac = SpeciesConfig(
                name = "electrons", charge = -1.0, mass = 1.0,
                ppc = (1, 1, 1), density = 0.0,
                u_bulk = (0.0, 0.0, 0.0), u_th = (0.01, 0.01, 0.01)
            )
            isim = ImplicitPICSimulation(
                grid, [sp_vac];
                solver_cfg = ImplicitSolverConfig(theta = 0.5, krylov_type = SOLVER_GMRES, precond_type = PRECOND_DIAG, tol = 1.0e-12),
                field_bc = fbc_cond,
                part_bc = pbc_ref
            )
            # Initialize standing eigenmode in cavity x in [0, 2]:
            # E_y(x) = dE * sin(pi * x / 2) (vanishes at x = 0 and x = 2 conducting walls)
            init_implicit_fields!(
                isim;
                B_fn = (x, y, z) -> (0.0, 0.0, 0.0),
                E_fn = (x, y, z) -> (0.0, 0.1 * sin(0.5 * π * x), 0.0)
            )

            log_cav = EnergyLogEntry[record_implicit_diag(isim, 0.0)]
            dt = 0.05
            for step in 1:20
                step_implicit_pic!(isim, dt)
                push!(log_cav, record_implicit_diag(isim, step * dt))
            end
            # Midpoint theta = 0.5 conserves total electromagnetic wave energy in conducting cavity
            @test validate_energy_conservation(log_cav; rtol = 1.0e-2).passed
            # Verify tangential E_y and E_z are strictly 0 on boundary nodes i = 0 and i = 16
            AMReX.each_fab(isim.node_E[1]) do mfi, vbx, arr
                rx, ry, rz = AMReX.bounds(vbx)
                for k in rz, j in ry, i in rx
                    if i == 0 || i == 16
                        @test abs(arr[i, j, k, 2]) < 1.0e-14
                        @test abs(arr[i, j, k, 3]) < 1.0e-14
                    end
                end
            end
        end

        @testset "bc_absorb, bc_outflow & bc_inflow: Absorbing particles & open/fixed field BCs" begin
            cfg = GridConfig(
                n_cells = (16, 8, 1),
                prob_lo = (0.0, 0.0, 0.0),
                prob_hi = (2.0, 1.0, 1.0),
                is_periodic = (false, true, true)
            )
            grid = FLEKSGrid(cfg)

            pbc_abs = ParticleBCConfig(
                lo = (PBC_ABSORB, PBC_PERIODIC, PBC_PERIODIC),
                hi = (PBC_OPEN, PBC_PERIODIC, PBC_PERIODIC)
            )
            B_in = (1.0, 0.2, -0.1)
            E_in = (0.0, -0.15, -0.3)
            fbc_open = FieldBCConfig(
                lo = (BC_INFLOW, BC_PERIODIC, BC_PERIODIC),
                hi = (BC_OUTFLOW, BC_PERIODIC, BC_PERIODIC),
                fixed_B_lo = (B_in, B_in, B_in),
                fixed_E_lo = (E_in, E_in, E_in)
            )
            sp_cfg = SpeciesConfig(
                name = "protons", charge = 1.0, mass = 1.0,
                ppc = (2, 2, 1), density = 1.0,
                u_bulk = (1.5, 0.0, 0.0), u_th = (0.05, 0.05, 0.05),
                quiet_start = true
            )
            hsim = HybridSimulation(
                grid, [sp_cfg];
                solver_cfg = HybridSolverConfig(use_rk4 = true, n_subcycle = 2, use_hall = false, use_upwind = true, upwind_limiter_theta = 0.0),
                field_bc = fbc_open,
                part_bc = pbc_abs
            )
            n_init = init_particles_maxwellian!(hsim.species[1], grid; rng = MersenneTwister(902))
            init_hybrid_fields!(hsim; B_fn = (x, y, z) -> B_in)

            for _ in 1:6
                step_hybrid!(hsim, 0.05)
            end
            n_after = AMReX.total_number_of_particles(hsim.species[1].pc)
            # Fast streaming particles crossing x = 2.0 outflow boundary are absorbed/removed
            @test 0 < n_after < n_init

            # Check inflow boundary ghost cell at i = -1 has fixed B = (1.0, 0.2, -0.1)
            AMReX.each_fab(hsim.center_B[1]) do mfi, vbx, arr
                rx, ry, rz = AMReX.bounds(vbx)
                if first(rx) == 0
                    for k in rz, j in ry
                        @test isapprox(arr[-1, j, k, 1], 1.0; atol = 1.0e-14)
                        @test isapprox(arr[-1, j, k, 2], 0.2; atol = 1.0e-14)
                        @test isapprox(arr[-1, j, k, 3], -0.1; atol = 1.0e-14)
                    end
                end
            end
        end

        @testset "bc_wave: Time-dependent Alfven/Whistler wave injection at low-x boundary" begin
            cfg = GridConfig(
                n_cells = (32, 4, 1),
                prob_lo = (0.0, 0.0, 0.0),
                prob_hi = (4.0, 1.0, 1.0),
                is_periodic = (false, true, true)
            )
            grid = FLEKSGrid(cfg)

            B0 = (1.0, 0.0, 0.0)
            wave_amp = (0.0, 0.15, 0.15)
            wave_freq = 2π * 1.0

            fbc_wave = FieldBCConfig(
                lo = (BC_WAVE, BC_PERIODIC, BC_PERIODIC),
                hi = (BC_OUTFLOW, BC_PERIODIC, BC_PERIODIC),
                fixed_B_lo = (B0, B0, B0),
                wave_amp = wave_amp,
                wave_freq = wave_freq,
                wave_pol = 1
            )
            pbc_ref = ParticleBCConfig(
                lo = (PBC_REFLECT, PBC_PERIODIC, PBC_PERIODIC),
                hi = (PBC_REFLECT, PBC_PERIODIC, PBC_PERIODIC)
            )
            sp_cfg = SpeciesConfig(
                name = "protons", charge = 1.0, mass = 1.0,
                ppc = (2, 2, 1), density = 1.0,
                u_bulk = (0.0, 0.0, 0.0), u_th = (0.01, 0.01, 0.01),
                quiet_start = true
            )
            sim = HybridSimulation(
                grid, [sp_cfg];
                solver_cfg = HybridSolverConfig(use_rk4 = true, n_subcycle = 2, use_upwind = true, upwind_limiter_theta = 0.0),
                field_bc = fbc_wave,
                part_bc = pbc_ref
            )
            init_particles_maxwellian!(sim.species[1], grid; rng = MersenneTwister(903))
            init_hybrid_fields!(sim; B_fn = (x, y, z) -> B0)

            # Initially transverse magnetic field in interior is identically 0
            @test AMReX.norm0(sim.center_B[1], Int32(1), Int32(0)) == 0.0
            @test AMReX.norm0(sim.center_B[1], Int32(2), Int32(0)) == 0.0

            dt = 0.025
            for _ in 1:25
                step_hybrid!(sim, dt)
            end

            # Verify wave has propagated from x = 0 boundary into interior cells (i >= 1)
            by_norm = AMReX.norm0(sim.center_B[1], Int32(1), Int32(0))
            bz_norm = AMReX.norm0(sim.center_B[1], Int32(2), Int32(0))
            @test by_norm > 1.0e-3
            @test bz_norm > 1.0e-3

            # Verify normal magnetic field B_x remains ~1.0 across the domain
            AMReX.each_fab(sim.center_B[1]) do mfi, vbx, arr
                rx, ry, rz = AMReX.bounds(vbx)
                for k in rz, j in ry, i in rx
                    @test isapprox(arr[i, j, k, 1], 1.0; atol = 1.0e-2)
                end
            end
        end
    end
end

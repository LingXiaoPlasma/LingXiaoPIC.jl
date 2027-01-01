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
            grid = PICGrid(cfg)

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

            # 3. Conducting-wall mirror ghosts (node_E / node_B), wall-node moment doubling across
            #    multiple FABs, and non-singular conducting-wall Maxwell rows across preconditioners
            grid_w = PICGrid(
                GridConfig(
                    n_cells = (16, 8, 1),
                    prob_lo = (0.0, 0.0, 0.0),
                    prob_hi = (4.0, 2.0, 1.0),
                    is_periodic = (true, false, true),
                    max_grid_size = 8,
                )
            )
            fbc_y = FieldBCConfig(
                lo = (BC_PERIODIC, BC_CONDUCTING, BC_PERIODIC),
                hi = (BC_PERIODIC, BC_CONDUCTING, BC_PERIODIC),
            )
            pbc_y = ParticleBCConfig(
                lo = (PBC_PERIODIC, PBC_REFLECT, PBC_PERIODIC),
                hi = (PBC_PERIODIC, PBC_REFLECT, PBC_PERIODIC),
            )

            # Check odd/even mirror parity in y-ghost nodes for node_E and node_B
            nE_m = allocate_node_mf(grid_w, 0, 3; init_val = 0.0)
            nB_m = allocate_node_mf(grid_w, 0, 3; init_val = 0.0)
            AMReX.each_fab(nE_m) do mfi, vbx, e_arr
                b_arr = AMReX.array4(nB_m, mfi)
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
            apply_node_E_bc!(grid_w, 0, nE_m, fbc_y)
            apply_node_B_bc!(grid_w, 0, nB_m, fbc_y)
            AMReX.each_fab(nE_m) do mfi, vbx, e_arr
                b_arr = AMReX.array4(nB_m, mfi)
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

            # Check fold_wall_ghost_nodes! with zero_normal = true vs false on vector currents
            for zn in (true, false)
                nJ_test = allocate_node_mf(grid_w, 0, 3; init_val = 0.0)
                AMReX.each_fab(nJ_test) do _, vbx, arr
                    rx, ry, rz = AMReX.bounds(vbx)
                    frx, fry, frz = axes(arr)[1:3]
                    for k in frz, j in fry, i in frx
                        arr[i, j, k, 1] = 1.0
                        arr[i, j, k, 2] = 2.0
                        arr[i, j, k, 3] = 3.0
                    end
                end
                fold_wall_ghost_nodes!(grid_w, 0, nJ_test, pbc_y; is_vector = true, zero_normal = zn)
                AMReX.each_fab(nJ_test) do _, vbx, arr
                    rx, ry, rz = AMReX.bounds(vbx)
                    for k in rz, i in rx
                        if first(ry) == 0
                            @test arr[i, 0, k, 1] ≈ 2.0
                            @test arr[i, 0, k, 2] ≈ (zn ? 0.0 : 4.0)
                            @test arr[i, 0, k, 3] ≈ 6.0
                            @test arr[i, 1, k, 1] ≈ 2.0
                            @test arr[i, 1, k, 2] ≈ (zn ? 0.0 : 4.0)
                            @test arr[i, 1, k, 3] ≈ 6.0
                            @test all(c -> arr[i, -1, k, c] == 0.0, 1:3)
                        end
                        if last(ry) == 8
                            @test arr[i, 8, k, 1] ≈ 2.0
                            @test arr[i, 8, k, 2] ≈ (zn ? 0.0 : 4.0)
                            @test arr[i, 8, k, 3] ≈ 6.0
                            @test arr[i, 7, k, 1] ≈ 2.0
                            @test arr[i, 7, k, 2] ≈ (zn ? 0.0 : 4.0)
                            @test arr[i, 7, k, 3] ≈ 6.0
                            @test all(c -> arr[i, 9, k, c] == 0.0, 1:3)
                        end
                    end
                end
            end

            # Check wall-node doubling on uniform plasma moments and BILU/Block-Jacobi preconditioners
            sp_i_w = SpeciesConfig(
                name = "H+", charge = 1.0, mass = 25.0,
                ppc = (4, 4, 1), density = 25.0, u_th = (0.01, 0.01, 0.01), quiet_start = true,
            )
            sp_e_w = SpeciesConfig(
                name = "e-", charge = -1.0, mass = 1.0,
                ppc = (4, 4, 1), density = 1.0, u_th = (0.05, 0.05, 0.05), quiet_start = true,
            )
            for ptype in (PRECOND_DIAG, PRECOND_BLOCK_JACOBI, PRECOND_BILU)
                sim_w = ImplicitPICSimulation(
                    grid_w, [sp_i_w, sp_e_w];
                    solver_cfg = ImplicitSolverConfig(theta = 0.5, precond_type = ptype, tol = 1.0e-9, max_iter = 100),
                    field_bc = fbc_y,
                    part_bc = pbc_y,
                )
                init_particles_maxwellian!(sim_w.species[1], grid_w; rng = MersenneTwister(911))
                init_particles_maxwellian!(sim_w.species[2], grid_w; rng = MersenneTwister(912))
                init_implicit_fields!(sim_w; B_fn = (x, y, z) -> (1.0, 0.0, 0.3))
                sum_implicit_species_moments!(sim_w)
                (_, _), rho_i = extract_level_grid_data(grid_w, sim_w.node_plasma[1][1]; comp = iRho_)
                # Wall-node density must be doubled to ~1.0 (not 0.5)
                @test isapprox(sum(rho_i[:, 1]) / (size(rho_i, 1) * 25.0), 1.0; atol = 0.05)
                @test isapprox(sum(rho_i[:, end]) / (size(rho_i, 1) * 25.0), 1.0; atol = 0.05)
                step_implicit_pic!(sim_w, 0.05)
                @test sim_w.last_krylov_iters < 50
            end

            # 4. 3D conducting-wall corners (2-wall and 3-wall BC_CONDUCTING + PBC_REFLECT)
            grid_3c = PICGrid(
                GridConfig(
                    n_cells = (6, 6, 6),
                    prob_lo = (0.0, 0.0, 0.0),
                    prob_hi = (1.5, 1.5, 1.5),
                    is_periodic = (false, false, false),
                    max_grid_size = 6,
                )
            )
            fbc_3c = FieldBCConfig(
                lo = (BC_CONDUCTING, BC_CONDUCTING, BC_CONDUCTING),
                hi = (BC_CONDUCTING, BC_CONDUCTING, BC_CONDUCTING),
            )
            pbc_3c = ParticleBCConfig(
                lo = (PBC_REFLECT, PBC_REFLECT, PBC_REFLECT),
                hi = (PBC_REFLECT, PBC_REFLECT, PBC_REFLECT),
            )
            sp_i_3c = SpeciesConfig(
                name = "H+", charge = 1.0, mass = 25.0,
                ppc = (2, 2, 2), density = 25.0, u_th = (0.01, 0.01, 0.01), quiet_start = true,
            )
            sp_e_3c = SpeciesConfig(
                name = "e-", charge = -1.0, mass = 1.0,
                ppc = (2, 2, 2), density = 1.0, u_th = (0.05, 0.05, 0.05), quiet_start = true,
            )
            for ptype in (PRECOND_DIAG, PRECOND_BLOCK_JACOBI, PRECOND_BILU)
                sim_3c = ImplicitPICSimulation(
                    grid_3c, [sp_i_3c, sp_e_3c];
                    solver_cfg = ImplicitSolverConfig(theta = 0.5, precond_type = ptype, tol = 1.0e-8, max_iter = 100),
                    field_bc = fbc_3c,
                    part_bc = pbc_3c,
                )
                init_particles_maxwellian!(sim_3c.species[1], grid_3c; rng = MersenneTwister(931))
                init_particles_maxwellian!(sim_3c.species[2], grid_3c; rng = MersenneTwister(932))
                init_implicit_fields!(sim_3c; B_fn = (x, y, z) -> (0.1 * sin(π * y / 1.5), 0.1 * sin(π * x / 1.5), 0.3))
                sum_implicit_species_moments!(sim_3c)
                corner_ni = NaN
                AMReX.each_fab(sim_3c.node_plasma[1][1]) do _, vbx, arr
                    rx, ry, rz = AMReX.bounds(vbx)
                    if 0 in rx && 0 in ry && 0 in rz
                        corner_ni = arr[0, 0, 0, iRho_] / 25.0
                    end
                end
                @test isapprox(corner_ni, 1.0; atol = 0.05)
                step_implicit_pic!(sim_3c, 0.05)
                @test sim_3c.last_krylov_iters < 30
            end
        end

        @testset "bc_absorb, bc_outflow & bc_inflow: Absorbing particles & open/fixed field BCs" begin
            cfg = GridConfig(
                n_cells = (16, 8, 1),
                prob_lo = (0.0, 0.0, 0.0),
                prob_hi = (2.0, 1.0, 1.0),
                is_periodic = (false, true, true)
            )
            grid = PICGrid(cfg)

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
            grid = PICGrid(cfg)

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

    @testset "Absorbing Sponge Layer (BC_ABSORB)" begin
        grid = PICGrid(GridConfig(n_cells = (20, 4, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (10.0, 2.0, 1.0), is_periodic = (false, true, true)))
        fbc = FieldBCConfig(lo = (BC_OUTFLOW, BC_PERIODIC, BC_PERIODIC), hi = (BC_ABSORB, BC_PERIODIC, BC_PERIODIC))
        acfg = AbsorbLayerConfig(thickness_hi = (2.0, 0.0, 0.0), sigma_max = 5.0, power = 2.0, B_ref = (1.0, 0.0, 0.0), E_ref = (0.0, 0.0, 0.0))
        cB = allocate_cell_mf(grid, 0, 3; init_val = 0.0)
        nE = allocate_node_mf(grid, 0, 3; init_val = 0.0)
        AMReX.each_fab(cB) do mfi, vbx, arr
            rx, ry, rz = AMReX.bounds(vbx)
            for k in rz, j in ry, i in rx
                arr[i, j, k, 1] = 1.0
                arr[i, j, k, 2] = 0.5
            end
        end
        apply_absorbing_layer!(grid, 0, cB, nE, fbc, acfg, 0.5)
        AMReX.each_fab(cB) do mfi, vbx, arr
            # Interior cell x < 8.0 untouched; sponge cell near x = 10.0 strongly damped toward 0
            @test arr[5, 0, 0, 2] ≈ 0.5
            @test arr[19, 0, 0, 2] < 0.15
            @test arr[19, 0, 0, 1] ≈ 1.0
        end
    end

    @testset "WaveWindow, WaveBoundaryManager & TurbulentInflow" begin
        win = WaveWindow(direction = 1, lo = 2.0, hi = 8.0, taper_lo = 1.0, taper_hi = 1.0)
        @test window_weight(win, (0.5, 0.0, 0.0)) == 0.0
        @test window_weight(win, (5.0, 0.0, 0.0)) == 1.0
        @test window_weight(win, (1.5, 0.0, 0.0)) ≈ 0.5 atol = 1.0e-12
        w_mid, g_mid = window_weight_and_grad(win, (1.5, 0.0, 0.0))
        @test w_mid ≈ 0.5 && g_mid[1] > 0.0

        comp = WaveComponent(field = WAVE_FIELD_B, amplitude = 0.2, frequency = 2.0, wavelength = 4.0, pol = (0.0, 1.0, 0.0), profile = WAVE_PACKET, t_center = 1.0, t_width = 0.5)
        mgr = WaveBoundaryManager(components = Dict((1, 1) => [comp]), window = win)
        b_in = eval_wave_B(mgr, 1, 1, (5.0, 0.0, 0.0), 1.0)
        b_out = eval_wave_B(mgr, 1, 1, (0.0, 0.0, 0.0), 1.0)
        @test b_out == (0.0, 0.0, 0.0)
        @test abs(b_in[2]) <= 0.2

        ti = TurbulentInflow(n_mode = 32, lambda_min = 0.5, lambda_max = 4.0, dBrms_over_B0 = 0.2, b0 = (1.0, 0.0, 0.0), v0 = (2.0, 0.0, 0.0), polarization = :in_plane, is_fake_2d = true, seed = 42)
        # Verify exact k ⋅ B = 0 for every mode
        for m in 1:ti.n_mode
            @test abs(ti.kx[m] * ti.Bx[m] + ti.ky[m] * ti.By[m] + ti.kz[m] * ti.Bz[m]) < 1.0e-13
        end
        # Verify spatial RMS matches target dBrms_over_B0 * |B0|
        sum_b2 = 0.0
        nsamp = 400
        rng = MersenneTwister(123)
        for _ in 1:nsamp
            dB, _, _ = eval_turbulent_inflow(ti, (10.0 * rand(rng), 10.0 * rand(rng), 0.0), 0.3)
            sum_b2 += dB[1]^2 + dB[2]^2 + dB[3]^2
        end
        @test isapprox(sqrt(sum_b2 / nsamp), 0.2; rtol = 0.25)
    end

    @testset "DiscontinuityBC (TD & RD)" begin
        s1 = [DiscontinuitySpeciesState(density = 1.0, u_bulk = (2.0, 0.0, 0.0), vth = 0.1)]
        vth2 = LingXiaoPIC.td_balanced_vth(s1, (0.0, 0.0, 1.0), (0.0, 0.0, -1.0), 1.5)
        s2 = [DiscontinuitySpeciesState(density = 1.5, u_bulk = (2.0, 0.5, 0.0), vth = vth2)]
        td = DiscontinuityBC(type = DISC_TD, normal = (1.0, 0.0, 0.0), width = 0.2, t_start = 0.0, d_min = 0.0, b1 = (0.0, 0.0, 1.0), b2 = (0.0, 0.0, -1.0), state1 = s1, state2 = s2)
        @test td.vn ≈ 2.0
        @test eval_disc_B(td, (5.0, 0.0, 0.0), 0.0)[3] ≈ 1.0 atol = 1.0e-12
        @test eval_disc_B(td, (0.0, 0.0, 0.0), 2.0)[3] ≈ -1.0 atol = 1.0e-12

        # Rotational discontinuity: constant |B_t| and Walén velocity jump
        b1_rd = (0.5, 1.0, 0.0)
        b2_rd = (0.5, 0.0, 1.0)
        u2_rd = LingXiaoPIC.rd_walen_velocity(s1[1].u_bulk, b1_rd, b2_rd, 1.0; walen_sign = 1.0)
        s2_rd = [DiscontinuitySpeciesState(density = 1.0, u_bulk = u2_rd, vth = 0.1)]
        rd = DiscontinuityBC(type = DISC_RD, normal = (1.0, 0.0, 0.0), width = 0.5, t_start = 0.0, d_min = 0.0, b1 = b1_rd, b2 = b2_rd, state1 = s1, state2 = s2_rd, walen_sign = 1.0)
        x_center = 3.0 * rd.width + rd.vn * 1.0
        b_mid = eval_disc_B(rd, (x_center, 0.0, 0.0), 1.0)
        @test b_mid[1] ≈ 0.5 atol = 1.0e-12
        @test sqrt(b_mid[2]^2 + b_mid[3]^2) ≈ 1.0 atol = 1.0e-12
        u_mid = eval_disc_u_bulk(rd, (x_center, 0.0, 0.0), 1.0)
        fac = 1.0 / sqrt(4.0 * π * 1.0)
        @test u_mid[2] ≈ s1[1].u_bulk[2] + fac * (b_mid[2] - 1.0) atol = 1.0e-12
        @test u_mid[3] ≈ s1[1].u_bulk[3] + fac * (b_mid[3] - 0.0) atol = 1.0e-12
    end

    @testset "Particle Flux Inflow (PBC_INFLOW) & Open Replenishment (PBC_OPEN)" begin
        # Exact drifting Maxwellian one-sided inward flux checks
        @test isapprox(drifting_maxwellian_inward_flux(2.5, 0.0, 0.8), 2.5 * 0.8 / sqrt(2.0 * π); rtol = 1.0e-14)
        @test isapprox(drifting_maxwellian_inward_flux(1.0, 10.0, 0.5), 10.0; rtol = 1.0e-14)
        for (n_f, u_f, vth_f) in ((1.0, 0.3, 0.7), (2.2, 1.5, 0.4), (0.8, 3.0, 1.2))
            @test isapprox(
                drifting_maxwellian_inward_flux(n_f, u_f, vth_f) -
                    drifting_maxwellian_inward_flux(n_f, -u_f, vth_f),
                n_f * u_f;
                rtol = 1.0e-14,
            )
        end

        # Exact flux sampler mean check for supersonic flow
        rng = MersenneTwister(555)
        u_in = 3.0; vth = 0.5
        samps = [sample_drifting_maxwellian_flux(u_in, vth, rng) for _ in 1:4000]
        @test all(>(0.0), samps)
        # For supersonic u_in >> vth, E[v] ≈ u_in + vth^2 / u_in
        @test isapprox(sum(samps) / length(samps), u_in + vth^2 / u_in; rtol = 0.05)

        grid = PICGrid(GridConfig(n_cells = (8, 4, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (4.0, 2.0, 1.0), is_periodic = (false, true, true)))
        pbc = ParticleBCConfig(lo = (PBC_INFLOW, PBC_PERIODIC, PBC_PERIODIC), hi = (PBC_OUTFLOW, PBC_PERIODIC, PBC_PERIODIC))
        sp = PicParticles(grid, SpeciesConfig(name = "ion", ppc = (4, 4, 1), density = 1.0, u_bulk = (2.0, 0.0, 0.0), u_th = (0.1, 0.1, 0.1)), 1)
        icfg = InflowBCConfig(lo = ([InflowSpeciesState(density = 1.0, u_bulk = (2.0, 0.0, 0.0), u_th = (0.1, 0.1, 0.1))], nothing, nothing))
        n_inj = inject_inflow_particles!(sp, grid, pbc, icfg, 0.1; rng = MersenneTwister(101))
        @test n_inj > 0

        # Open boundary replenishment
        pbc_open = ParticleBCConfig(lo = (PBC_OPEN, PBC_PERIODIC, PBC_PERIODIC), hi = (PBC_OPEN, PBC_PERIODIC, PBC_PERIODIC))
        sim = HybridSimulation(grid, [SpeciesConfig(name = "ion", ppc = (4, 4, 1), density = 1.0, u_th = (0.5, 0.5, 0.5))]; part_bc = pbc_open)
        init_particles_maxwellian!(sim.species[1], grid; rng = MersenneTwister(202))
        sum_all_species_moments!(sim)
        n_open = inject_open_particles!(sim.species[1], grid, pbc_open, sim.node_plasma[1][1], 0.1; rng = MersenneTwister(203))
        @test n_open > 0

        # C9: 3D 4-node interior face average (including d == 3), vacuum_density, clamp_inward_drift, automatic stepper wiring
        g3_open = PICGrid(GridConfig(n_cells = (4, 4, 4), prob_lo = (0.0, 0.0, 0.0), prob_hi = (2.0, 2.0, 2.0), is_periodic = (false, false, false)))
        pbc_z = ParticleBCConfig(lo = (PBC_PERIODIC, PBC_PERIODIC, PBC_OPEN), hi = (PBC_PERIODIC, PBC_PERIODIC, PBC_OPEN))
        sp_z = PicParticles(g3_open, SpeciesConfig(name = "ion", ppc = (2, 2, 2), density = 1.0, u_th = (0.5, 0.5, 0.5)), 1)
        mom_z = allocate_node_mf(g3_open, 0, nMoments)
        AMReX.set_val!(mom_z, 0.0)
        AMReX.each_fab(mom_z) do _, vbx, arr_m
            # Zero at (0, 0, 1), positive at (1, 0, 1) on lo-z interior face (in_k = 1)
            arr_m[1, 0, 1, iRho_] = 4.0
            arr_m[1, 0, 1, iPxx_] = 1.0; arr_m[1, 0, 1, iPyy_] = 1.0; arr_m[1, 0, 1, iPzz_] = 1.0
            # Positive drift (+2.0 in +z) to test clamp_inward_drift
            arr_m[1, 0, 1, iUz_] = 8.0
        end
        @test inject_open_particles!(sp_z, g3_open, pbc_z, mom_z, 0.1; vacuum_density = 2.0) == 0
        n_clamped = inject_open_particles!(sp_z, g3_open, pbc_z, mom_z, 0.1; clamp_inward_drift = true, rng = MersenneTwister(91))
        n_unclamped = inject_open_particles!(sp_z, g3_open, pbc_z, mom_z, 0.1; clamp_inward_drift = false, rng = MersenneTwister(91))
        @test n_clamped > 0
        @test n_unclamped > n_clamped

        # Stepper automatic open injection
        for sim_open in (
                ImplicitPICSimulation(grid, [SpeciesConfig(name = "i", charge = 1.0, mass = 1.0, ppc = (2, 2, 1), density = 1.0, u_th = (0.4, 0.4, 0.4))]; part_bc = pbc_open),
                ExplicitPICSimulation(grid, [SpeciesConfig(name = "i", charge = 1.0, mass = 1.0, ppc = (2, 2, 1), density = 1.0, u_th = (0.4, 0.4, 0.4))]; part_bc = pbc_open),
                HybridSimulation(grid, [SpeciesConfig(name = "i", charge = 1.0, mass = 1.0, ppc = (2, 2, 1), density = 1.0, u_th = (0.4, 0.4, 0.4))]; part_bc = pbc_open, solver_cfg = HybridSolverConfig(use_predictor_corrector = false)),
            )
            @test sim_open.has_open_injection
            init_particles_maxwellian!(sim_open.species[1], grid; rng = MersenneTwister(204))
            if sim_open isa ImplicitPICSimulation
                init_implicit_fields!(sim_open)
                step_implicit_pic!(sim_open, 0.05)
            elseif sim_open isa ExplicitPICSimulation
                init_explicit_fields!(sim_open)
                step_explicit_pic!(sim_open, 0.05)
            else
                init_hybrid_fields!(sim_open; B_fn = (x, y, z) -> (0.0, 0.0, 1.0))
                step_hybrid!(sim_open, 0.05)
            end
            @test AMReX.total_number_of_particles(sim_open.species[1].pc) > 0
        end
    end
end

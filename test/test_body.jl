# Ported from FLEKS/tests/body and FLEKS/tests/body_rarefaction
# Validates:
# 1. Spherical inner obstacle (use_body=true, body_radius=R_body) with all 3 field boundary modes:
#    - BODY_LINETIED: E = 0 on body nodes, interior B frozen to B_body.
#    - BODY_CONDUCTING: E = 0 inside body, normal magnetic field perturbation damped at surface.
#    - BODY_INSULATING: B passes through body undistorted.
# 2. Particle interaction with inner body:
#    - absorb_at_body=true: removes particles entering r < R_body, creating an empty interior
#      (rho == 0 inside) and a downstream rarefaction wake cavity (body_rarefaction).
#    - absorb_at_body=false: specularly reflects particles off the spherical surface r = R_body,
#      conserving total particle count and kinetic energy.

@testset "Inner Spherical Body & Wake Rarefaction (body, body_rarefaction)" begin
    let
        @testset "body: BODY_LINETIED, BODY_CONDUCTING & BODY_INSULATING field boundary modes" begin
            cfg = GridConfig(
                n_cells = (24, 24, 1),
                prob_lo = (-1.5, -1.5, 0.0),
                prob_hi = (1.5, 1.5, 1.0),
                is_periodic = (true, true, true),
                use_body = true,
                body_center = (0.0, 0.0, 0.0),
                body_radius = 0.45
            )
            grid = PICGrid(cfg)
            B_bg = (0.0, 0.15, 1.0)

            for mode in (BODY_LINETIED, BODY_CONDUCTING, BODY_INSULATING)
                fbc = FieldBCConfig(
                    body_mode = mode,
                    B_body = B_bg
                )
                sp_cfg = SpeciesConfig(
                    name = "protons", charge = 1.0, mass = 1.0,
                    ppc = (2, 2, 1), density = 1.0,
                    u_bulk = (0.2, 0.0, 0.0), u_th = (0.05, 0.05, 0.05),
                    quiet_start = true
                )
                sim = HybridSimulation(
                    grid, [sp_cfg];
                    solver_cfg = HybridSolverConfig(use_rk4 = true, n_subcycle = 2, use_upwind = true, upwind_limiter_theta = 0.0),
                    field_bc = fbc,
                    part_bc = ParticleBCConfig(absorb_at_body = true)
                )
                init_particles_maxwellian!(sim.species[1], grid; rng = MersenneTwister(1001))
                init_hybrid_fields!(sim; B_fn = (x, y, z) -> B_bg)

                for _ in 1:8
                    step_hybrid!(sim, 0.02)
                end

                if mode == BODY_LINETIED
                    # Verify E == 0 on all body nodes and B == B_bg inside body cells
                    AMReX.each_fab(sim.node_E[1]) do mfi, vbx, e_arr
                        ns_arr = AMReX.iarray4(grid.node_status[1], mfi)
                        rx, ry, rz = AMReX.bounds(vbx)
                        for k in rz, j in ry, i in rx
                            if Bit.is_body(ns_arr[i, j, k, 1])
                                @test e_arr[i, j, k, 1] == 0.0
                                @test e_arr[i, j, k, 2] == 0.0
                                @test e_arr[i, j, k, 3] == 0.0
                            end
                        end
                    end
                    AMReX.each_fab(sim.center_B[1]) do mfi, vbx, b_arr
                        cs_arr = AMReX.iarray4(grid.cell_status[1], mfi)
                        rx, ry, rz = AMReX.bounds(vbx)
                        for k in rz, j in ry, i in rx
                            if Bit.is_body(cs_arr[i, j, k, 1])
                                @test isapprox(b_arr[i, j, k, 1], B_bg[1]; atol = 1.0e-14)
                                @test isapprox(b_arr[i, j, k, 2], B_bg[2]; atol = 1.0e-14)
                                @test isapprox(b_arr[i, j, k, 3], B_bg[3]; atol = 1.0e-14)
                            end
                        end
                    end
                elseif mode == BODY_CONDUCTING
                    # Verify E == 0 on body nodes and finite B everywhere
                    AMReX.each_fab(sim.node_E[1]) do mfi, vbx, e_arr
                        ns_arr = AMReX.iarray4(grid.node_status[1], mfi)
                        rx, ry, rz = AMReX.bounds(vbx)
                        for k in rz, j in ry, i in rx
                            if Bit.is_body(ns_arr[i, j, k, 1])
                                @test e_arr[i, j, k, 1] == 0.0
                                @test e_arr[i, j, k, 2] == 0.0
                                @test e_arr[i, j, k, 3] == 0.0
                            end
                        end
                    end
                    @test isfinite(AMReX.norm0(sim.center_B[1], Int32(0), Int32(0)))
                else
                    @test isfinite(AMReX.norm0(sim.center_B[1], Int32(0), Int32(0)))
                end
            end
        end

        @testset "body_rarefaction: Absorbing vs specularly reflecting spherical obstacle & wake cavity" begin
            cfg = GridConfig(
                n_cells = (24, 24, 1),
                prob_lo = (-1.5, -1.5, 0.0),
                prob_hi = (1.5, 1.5, 1.0),
                is_periodic = (true, true, true),
                use_body = true,
                body_center = (0.0, 0.0, 0.0),
                body_radius = 0.45
            )
            grid = PICGrid(cfg)

            # 1. Absorbing lunar-like obstacle in streaming solar wind -> downstream wake cavity
            sp_cfg = SpeciesConfig(
                name = "solar_wind", charge = 1.0, mass = 1.0,
                ppc = (2, 2, 1), density = 1.0,
                u_bulk = (0.5, 0.0, 0.0), u_th = (0.05, 0.05, 0.05),
                quiet_start = true
            )
            sim_abs = HybridSimulation(
                grid, [sp_cfg];
                solver_cfg = HybridSolverConfig(use_rk4 = true, n_subcycle = 2, use_upwind = true, upwind_limiter_theta = 0.0),
                field_bc = FieldBCConfig(body_mode = BODY_INSULATING, B_body = (0.0, 0.0, 1.0)),
                part_bc = ParticleBCConfig(absorb_at_body = true)
            )
            n_outside = init_particles_maxwellian!(sim_abs.species[1], grid; rng = MersenneTwister(1002))
            init_hybrid_fields!(sim_abs; B_fn = (x, y, z) -> (0.0, 0.0, 1.0))

            for _ in 1:12
                step_hybrid!(sim_abs, 0.04)
            end
            # Streaming plasma hits obstacle and gets absorbed
            @test AMReX.total_number_of_particles(sim_abs.species[1].pc) < n_outside

            # Compare immediate downstream wake density (x in [0.45, 0.75], |y| < 0.25) vs upstream density (x in [-1.2, -0.6], |y| < 0.25)
            dx = cell_size(grid, 0)
            plo = prob_lo(grid, 0)
            rho_up = 0.0
            n_up = 0
            rho_wake = 0.0
            n_wake = 0
            itot = length(sim_abs.species) + 1
            AMReX.each_fab(sim_abs.node_plasma[itot][1]) do mfi, vbx, arr
                rx, ry, rz = AMReX.bounds(vbx)
                for k in rz, j in ry, i in rx
                    x = plo[1] + i * dx[1]
                    y = plo[2] + j * dx[2]
                    if abs(y) < 0.25
                        if -1.2 <= x <= -0.6
                            rho_up += arr[i, j, k, iRho_]
                            n_up += 1
                        elseif 0.45 <= x <= 0.75
                            rho_wake += arr[i, j, k, iRho_]
                            n_wake += 1
                        end
                    end
                end
            end
            @test (rho_wake / n_wake) < 0.6 * (rho_up / n_up)

            # 2. Specularly reflecting spherical obstacle (absorb_at_body=false)
            sp_ref = PicParticles(grid, sp_cfg, 1)
            n_ref_0 = init_particles_maxwellian!(sp_ref, grid; rng = MersenneTwister(1003))
            inv_ref_0 = total_particle_invariants(sp_ref, grid)

            node_E0 = [allocate_node_mf(grid, 0, 3; init_val = 0.0)]
            node_B0 = [allocate_node_mf(grid, 0, 3; init_val = 0.0)]
            pbc_sphere_ref = ParticleBCConfig(absorb_at_body = false)
            for _ in 1:10
                push_particles!(sp_ref, grid, node_E0, node_B0, 0.05; pbc = pbc_sphere_ref)
            end
            inv_ref_1 = total_particle_invariants(sp_ref, grid)
            @test AMReX.total_number_of_particles(sp_ref.pc) == n_ref_0
            @test isapprox(inv_ref_1.ke, inv_ref_0.ke; rtol = 1.0e-13)
        end

        @testset "BODY_INSULATING E zeroing & BODY_CONDUCTING B projection without B0" begin
            cfg = GridConfig(
                n_cells = (12, 12, 1),
                prob_lo = (-1.5, -1.5, 0.0),
                prob_hi = (1.5, 1.5, 1.0),
                is_periodic = (true, true, true),
                use_body = true,
                body_center = (0.0, 0.0, 0.0),
                body_radius = 0.6,
            )
            grid = PICGrid(cfg)
            plo = prob_lo(grid, 0)
            dx = cell_size(grid, 0)

            # BODY_INSULATING: zero interior E, do not pin interior B
            nE = allocate_node_mf(grid, 0, 3; init_val = 2.5)
            cB = allocate_cell_mf(grid, 0, 3; init_val = 3.0)
            bc_ins = FieldBCConfig(body_mode = BODY_INSULATING, B_body = (0.0, 0.0, 1.0))
            apply_node_E_bc!(grid, 0, nE, bc_ins)
            apply_center_B_bc!(grid, 0, cB, bc_ins)
            AMReX.each_fab(nE) do _, vbx, arr_e
                rx, ry, rz = AMReX.bounds(vbx)
                for k in rz, j in ry, i in rx
                    x = plo[1] + i * dx[1]
                    y = plo[2] + j * dx[2]
                    if x * x + y * y <= 0.55^2
                        @test arr_e[i, j, k, 1] == 0.0
                        @test arr_e[i, j, k, 2] == 0.0
                        @test arr_e[i, j, k, 3] == 0.0
                    end
                end
            end
            AMReX.each_fab(cB) do _, vbx, arr_b
                rx, ry, rz = AMReX.bounds(vbx)
                for k in rz, j in ry, i in rx
                    x = plo[1] + (i + 0.5) * dx[1]
                    y = plo[2] + (j + 0.5) * dx[2]
                    if x * x + y * y <= 0.55^2
                        @test arr_b[i, j, k, 1] == 3.0
                        @test arr_b[i, j, k, 3] == 3.0
                    end
                end
            end

            # BODY_CONDUCTING with no dipole B0: normal B projected out on body surface shell
            nB = allocate_node_mf(grid, 0, 3; init_val = 1.0)
            bc_cond = FieldBCConfig(body_mode = BODY_CONDUCTING)
            apply_node_B_bc!(grid, 0, nB, bc_cond)
            n_shell = 0
            AMReX.each_fab(nB) do mfi, vbx, arr_b
                ns = AMReX.iarray4(grid.node_status[1], mfi)
                rx, ry, rz = AMReX.bounds(vbx)
                for k in rz, j in ry, i in rx
                    st = ns[i, j, k, 1]
                    if LingXiaoPIC.Bit.is_body(st) && !LingXiaoPIC.Bit.is_body_interior(st)
                        x = plo[1] + i * dx[1]
                        y = plo[2] + j * dx[2]
                        r2 = x * x + y * y
                        r2 > 0.0 || continue
                        n_shell += 1
                        bdotr = (x * arr_b[i, j, k, 1] + y * arr_b[i, j, k, 2]) / sqrt(r2)
                        @test abs(bdotr) < 1.0e-14
                    end
                end
            end
            @test n_shell > 0
        end
    end
end

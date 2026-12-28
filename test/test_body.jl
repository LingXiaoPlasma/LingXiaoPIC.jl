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
                    # Verify E == 0 in body interior and E_t == 0 on body surface shell
                    plo_b = prob_lo(grid, 0)
                    dx_b = cell_size(grid, 0)
                    bc0_b = cfg.body_center
                    AMReX.each_fab(sim.node_E[1]) do mfi, vbx, e_arr
                        ns_arr = AMReX.iarray4(grid.node_status[1], mfi)
                        rx, ry, rz = AMReX.bounds(vbx)
                        for k in rz, j in ry, i in rx
                            st = ns_arr[i, j, k, 1]
                            if Bit.is_body_interior(st)
                                @test e_arr[i, j, k, 1] == 0.0
                                @test e_arr[i, j, k, 2] == 0.0
                                @test e_arr[i, j, k, 3] == 0.0
                            elseif Bit.is_body(st)
                                nx = plo_b[1] + i * dx_b[1] - bc0_b[1]
                                ny = plo_b[2] + j * dx_b[2] - bc0_b[2]
                                r = sqrt(nx * nx + ny * ny)
                                if r > 0.0
                                    nx /= r; ny /= r
                                    en = e_arr[i, j, k, 1] * nx + e_arr[i, j, k, 2] * ny
                                    et_x = e_arr[i, j, k, 1] - en * nx
                                    et_y = e_arr[i, j, k, 2] - en * ny
                                    @test sqrt(et_x^2 + et_y^2 + e_arr[i, j, k, 3]^2) <= 1.0e-13
                                end
                            end
                        end
                    end
                    @test isfinite(AMReX.norm0(sim.center_B[1], Int32(0), Int32(0)))
                else
                    @test isfinite(AMReX.norm0(sim.center_B[1], Int32(0), Int32(0)))
                end
            end
        end

        @testset "conflicting body_field_bc & body_mode" begin
            sp = SpeciesConfig(; name = "p", ppc = (1, 1, 1))
            body_grid(mode) = PICGrid(
                GridConfig(;
                    n_cells = (8, 8, 1),
                    prob_lo = (-1.5, -1.5, 0.0),
                    prob_hi = (1.5, 1.5, 1.0),
                    use_body = true,
                    body_radius = 0.4,
                    body_field_bc = mode,
                )
            )
            for Sim in (HybridSimulation, ExplicitPICSimulation, ImplicitPICSimulation)
                build(grid_mode, bc_mode) =
                    Sim(body_grid(grid_mode), [sp]; field_bc = FieldBCConfig(; body_mode = bc_mode))
                @test_throws "conflicting body field BCs" build(BODY_LINETIED, BODY_CONDUCTING)
                @test build(BODY_LINETIED, BODY_LINETIED) isa Sim
                @test build(BODY_LINETIED, BODY_NONE) isa Sim
                @test build(BODY_NONE, BODY_CONDUCTING) isa Sim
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

        @testset "BODY_INSULATING E behavior (full-PIC no-op vs hybrid zeroing) & BODY_CONDUCTING B projection without B0" begin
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

            # BODY_INSULATING: no-op for full-PIC (is_hybrid=false), zero interior E for hybrid (is_hybrid=true)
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
                        @test arr_e[i, j, k, 1] == 2.5
                        @test arr_e[i, j, k, 2] == 2.5
                        @test arr_e[i, j, k, 3] == 2.5
                    end
                end
            end
            apply_node_E_bc!(grid, 0, nE, bc_ins; is_hybrid = true)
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

        @testset "Tier 0 Electron-Body & Implicit Hardening (C1, C3, C4, C6, C7, C8, C10, C12, C13)" begin
            # C13: |Z| != 1 (He++ q=2, m=4) must match D+ (q=1, m=2) at identical q/m and rho_q
            g13 = PICGrid(GridConfig(n_cells = (8, 4, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (4.0, 2.0, 1.0), is_periodic = (true, true, true)))
            sp_he = SpeciesConfig(name = "He2+", charge = 2.0, mass = 4.0, ppc = (2, 2, 1), density = 2.0, u_bulk = (0.1, 0.0, 0.0), u_th = (0.01, 0.01, 0.01), quiet_start = true)
            sp_d = SpeciesConfig(name = "D+", charge = 1.0, mass = 2.0, ppc = (2, 2, 1), density = 2.0, u_bulk = (0.1, 0.0, 0.0), u_th = (0.01, 0.01, 0.01), quiet_start = true)
            sp_e13 = SpeciesConfig(name = "e", charge = -1.0, mass = 1.0, ppc = (2, 2, 1), density = 1.0, u_bulk = (0.0, 0.0, 0.0), u_th = (0.01, 0.01, 0.01), quiet_start = true)
            for cc in (false, true)
                sA = ImplicitPICSimulation(g13, [sp_he, sp_e13]; solver_cfg = ImplicitSolverConfig(charge_conserving = cc, tol = 1.0e-10))
                sB = ImplicitPICSimulation(g13, [sp_d, sp_e13]; solver_cfg = ImplicitSolverConfig(charge_conserving = cc, tol = 1.0e-10))
                for s in 1:2
                    init_particles_maxwellian!(sA.species[s], g13; rng = MersenneTwister(100 + s))
                    init_particles_maxwellian!(sB.species[s], g13; rng = MersenneTwister(100 + s))
                end
                init_implicit_fields!(sA; B_fn = (x, y, z) -> (0.0, 0.0, 0.5), E_fn = (x, y, z) -> (0.05, 0.0, 0.0))
                init_implicit_fields!(sB; B_fn = (x, y, z) -> (0.0, 0.0, 0.5), E_fn = (x, y, z) -> (0.05, 0.0, 0.0))
                step_implicit_pic!(sA, 0.05)
                step_implicit_pic!(sB, 0.05)
                AMReX.saxpy!(sA.node_E[1], -1.0, sB.node_E[1], 0, 0, 3, 0)
                @test AMReX.norm0(sA.node_E[1], Int32(0), Int32(0)) < 1.0e-12
            end

            # C3: exact particle radius initialization + quiet-start pairing preserved
            g3 = PICGrid(GridConfig(n_cells = (6, 6, 1), prob_lo = (-1.5, -1.5, 0.0), prob_hi = (1.5, 1.5, 1.0), is_periodic = (true, true, true), use_body = true, body_center = (0.0, 0.0, 0.0), body_radius = 0.7))
            sp_c3 = PicParticles(g3, SpeciesConfig(name = "e", charge = -1.0, mass = 1.0, ppc = (4, 4, 1), density = 1.0, u_th = (0.1, 0.1, 0.1), quiet_start = true), 1)
            init_particles_maxwellian!(sp_c3, g3; rng = MersenneTwister(303))
            min_r_init = Inf
            pair_pos_ok = true
            pair_vel_ok = true
            AMReX.each_fab(g3.cell_status[1]) do mfi, _, _
                gidx = Int(AMReX.grid_index(mfi)); tidx = Int(AMReX.local_tile_index(mfi))
                np = Int(AMReX.tile_num_particles(sp_c3.pc, Int32(0), Int32(gidx), Int32(tidx)))
                @test iseven(np)
                sv = AMReX.tile_soa_views(sp_c3.pc, 0, gidx, tidx, Val(4), Val(1))
                for p in 1:np
                    r = hypot(sv.px[p], sv.py[p])
                    r < min_r_init && (min_r_init = r)
                end
                for p in 1:2:np
                    pair_pos_ok &= (sv.px[p] == sv.px[p + 1] && sv.py[p] == sv.py[p + 1])
                    pair_vel_ok &= isapprox(sv.real[2][p] + sv.real[2][p + 1], 0.0; atol = 1.0e-14)
                end
            end
            @test min_r_init >= 0.7
            @test pair_pos_ok && pair_vel_ok

            # C1: Implicit Mode 1 & Mode 2 mirror specular reflection vs body absorption
            for cc in (false, true), do_abs in (true, false)
                sb = ImplicitPICSimulation(
                    g3, [SpeciesConfig(name = "p", charge = 1.0, mass = 1.0, ppc = (1, 1, 1), density = 1.0)];
                    solver_cfg = ImplicitSolverConfig(charge_conserving = cc, solve_em = !cc),
                    part_bc = ParticleBCConfig(absorb_at_body = do_abs),
                )
                AMReX.each_fab(g3.cell_status[1]) do mfi, _, _
                    gidx = Int(AMReX.grid_index(mfi)); tidx = Int(AMReX.local_tile_index(mfi))
                    AMReX.ensure_tile!(sb.species[1].pc, Int32(0), Int32(gidx), Int32(tidx))
                    AMReX.resize_tile!(sb.species[1].pc, Int32(0), Int32(gidx), Int32(tidx), 1)
                    sv = AMReX.tile_soa_views(sb.species[1].pc, 0, gidx, tidx, Val(4), Val(1))
                    sv.idcpu[1] = AMReX.pack_idcpu(1, 0)
                    sv.px[1] = 0.71; sv.py[1] = 0.0; sv.pz[1] = 0.0
                    sv.real[1][1] = 0.1; sv.real[2][1] = -0.5; sv.real[3][1] = 0.0; sv.real[4][1] = 0.0
                    sv.int[1][1] = Int32(1)
                end
                init_implicit_fields!(sb; B_fn = (x, y, z) -> (0.0, 0.0, 0.0), E_fn = (x, y, z) -> (0.0, 0.0, 0.0))
                step_implicit_pic!(sb, 0.05)
                np_post = AMReX.total_number_of_particles(sb.species[1].pc)
                if do_abs
                    @test np_post == 0
                else
                    @test np_post == 1
                    AMReX.each_fab(g3.cell_status[1]) do mfi, _, _
                        gidx = Int(AMReX.grid_index(mfi)); tidx = Int(AMReX.local_tile_index(mfi))
                        AMReX.tile_num_particles(sb.species[1].pc, Int32(0), Int32(gidx), Int32(tidx)) == 1 || return
                        sv = AMReX.tile_soa_views(sb.species[1].pc, 0, gidx, tidx, Val(4), Val(1))
                        @test hypot(sv.px[1], sv.py[1]) >= 0.7
                        @test sv.real[2][1] > 0.0
                    end
                end
            end

            # C4 & C5: BODY_CONDUCTING Mode 2 convergence, shell E_n preserved & E_t == 0, JFNK NaN guard
            g4 = PICGrid(GridConfig(n_cells = (12, 12, 1), prob_lo = (-1.5, -1.5, 0.0), prob_hi = (1.5, 1.5, 1.0), is_periodic = (true, true, true), use_body = true, body_center = (0.0, 0.0, 0.0), body_radius = 0.5))
            sp_i4 = SpeciesConfig(name = "i", charge = 1.0, mass = 10.0, ppc = (1, 1, 1), density = 10.0, u_th = (0.01, 0.01, 0.01), quiet_start = true)
            sp_e4 = SpeciesConfig(name = "e", charge = -1.0, mass = 1.0, ppc = (1, 1, 1), density = 1.0, u_th = (0.02, 0.02, 0.02), quiet_start = true)
            s_cond = ImplicitPICSimulation(
                g4, [sp_i4, sp_e4];
                solver_cfg = ImplicitSolverConfig(charge_conserving = true, tol = 1.0e-8, nl_max_iter = 10),
                field_bc = FieldBCConfig(body_mode = BODY_CONDUCTING),
                part_bc = ParticleBCConfig(absorb_at_body = true),
            )
            init_particles_maxwellian!(s_cond.species[1], g4; rng = MersenneTwister(41))
            init_particles_maxwellian!(s_cond.species[2], g4; rng = MersenneTwister(42))
            init_implicit_fields!(s_cond; B_fn = (x, y, z) -> (0.0, 0.0, 0.5), E_fn = (x, y, z) -> (0.0, 0.0, 0.0))
            step_implicit_pic!(s_cond, 0.05)
            @test isfinite(s_cond.last_nl_rnorm) && s_cond.last_nl_rnorm < 1.0e-5
            # Tangential E == 0 on shell, normal E_n preserved
            AMReX.set_val!(s_cond.node_E[1], 0.0)
            plo4, dx4 = prob_lo(g4, 0), cell_size(g4, 0)
            AMReX.each_fab(s_cond.node_E[1]) do mfi, vbx, arr
                rx, ry, rz = AMReX.bounds(vbx)
                for k in rz, j in ry, i in rx
                    x = plo4[1] + i * dx4[1]; y = plo4[2] + j * dx4[2]
                    r = hypot(x, y)
                    r > 0.0 && (arr[i, j, k, 1] = x / r + 1.0; arr[i, j, k, 2] = y / r - 1.0; arr[i, j, k, 3] = 2.0)
                end
            end
            apply_node_E_bc!(g4, 0, s_cond.node_E[1], s_cond.field_bc)
            n_sh4 = 0; max_et_sh = 0.0; max_en_sh = 0.0
            AMReX.each_fab(s_cond.node_E[1]) do mfi, vbx, arr
                ns = AMReX.iarray4(g4.node_status[1], mfi)
                rx, ry, rz = AMReX.bounds(vbx)
                for k in rz, j in ry, i in rx
                    st = ns[i, j, k, 1]
                    LingXiaoPIC.Bit.is_body(st) || continue
                    if LingXiaoPIC.Bit.is_body_interior(st)
                        @test arr[i, j, k, 1] == 0.0 && arr[i, j, k, 2] == 0.0 && arr[i, j, k, 3] == 0.0
                    else
                        x = plo4[1] + i * dx4[1]; y = plo4[2] + j * dx4[2]; r = hypot(x, y)
                        r > 0.0 || continue
                        n_sh4 += 1
                        en = (x * arr[i, j, k, 1] + y * arr[i, j, k, 2]) / r
                        etx = arr[i, j, k, 1] - en * (x / r)
                        ety = arr[i, j, k, 2] - en * (y / r)
                        max_et_sh = max(max_et_sh, hypot(etx, ety), abs(arr[i, j, k, 3]))
                        max_en_sh = max(max_en_sh, abs(en))
                    end
                end
            end
            @test n_sh4 > 0 && max_et_sh < 1.0e-13 && max_en_sh > 0.5
            # _JFNKLinearOp non-finite vector safety
            ws4 = s_cond.cc_ws
            ndof4 = length(ws4.x_curr)
            jfnk4 = LingXiaoPIC._JFNKLinearOp(s_cond, ws4, zeros(ndof4), 0.05, ndof4, Ref(0.0))
            yv4 = similar(zeros(ndof4))
            LinearAlgebra.mul!(yv4, jfnk4, fill(NaN, ndof4))
            @test all(iszero, yv4)

            # C6: divE_cleaning! with use_body = true, divE_shift_mode = :mass_weighted, divE_max_shift
            s_div = ImplicitPICSimulation(
                g4, [sp_i4, sp_e4];
                solver_cfg = ImplicitSolverConfig(
                    correct_divE = true, divE_tol = 1.0e-8, divE_max_iter = 200,
                    divE_shift_mode = :mass_weighted, divE_max_shift = 0.05,
                ),
                field_bc = FieldBCConfig(body_mode = BODY_CONDUCTING),
                part_bc = ParticleBCConfig(absorb_at_body = true),
            )
            init_particles_maxwellian!(s_div.species[1], g4; rng = MersenneTwister(61))
            init_particles_maxwellian!(s_div.species[2], g4; rng = MersenneTwister(62))
            init_implicit_fields!(s_div; B_fn = (x, y, z) -> (0.0, 0.0, 0.0), E_fn = (x, y, z) -> (0.0, 0.0, 0.0))
            AMReX.each_fab(g4.cell_status[1]) do mfi, _, _
                gidx = Int(AMReX.grid_index(mfi)); tidx = Int(AMReX.local_tile_index(mfi))
                np = Int(AMReX.tile_num_particles(s_div.species[2].pc, Int32(0), Int32(gidx), Int32(tidx)))
                sv = AMReX.tile_soa_views(s_div.species[2].pc, 0, gidx, tidx, Val(4), Val(1))
                for p in 1:np
                    sv.px[p] = mod(sv.px[p] + 0.05 + 1.5, 3.0) - 1.5
                end
            end
            sum_implicit_species_moments!(s_div)
            divE_cleaning!(s_div)
            AMReX.each_fab(s_div.node_E[1]) do mfi, vbx, arr
                ns = AMReX.iarray4(g4.node_status[1], mfi)
                rx, ry, rz = AMReX.bounds(vbx)
                for k in rz, j in ry, i in rx
                    if LingXiaoPIC.Bit.is_body_interior(ns[i, j, k, 1])
                        @test arr[i, j, k, 1] == 0.0 && arr[i, j, k, 2] == 0.0
                    end
                end
            end
            @test isfinite(AMReX.norm0(s_div.center_div_E[1], Int32(0), Int32(0)))

            # C7: Rusanov curl-upwind B mask across body cells
            s_c7 = ImplicitPICSimulation(
                g4, [sp_e4];
                solver_cfg = ImplicitSolverConfig(use_curl_upwind_B = true, fixed_upwind_vel = 0.5),
                field_bc = FieldBCConfig(body_mode = BODY_CONDUCTING),
            )
            AMReX.set_val!(s_c7.node_E_theta[1], 0.0)
            AMReX.set_val!(s_c7.node_E[1], 0.0)
            AMReX.each_fab(s_c7.center_B[1]) do mfi, vbx, arr_b
                cs_a = AMReX.iarray4(g4.cell_status[1], mfi)
                rx, ry, rz = AMReX.bounds(vbx)
                for k in (-1):1, j in (first(ry) - 1):(last(ry) + 1), i in (first(rx) - 1):(last(rx) + 1)
                    arr_b[i, j, k, 1] = 0.0; arr_b[i, j, k, 2] = 0.0
                    arr_b[i, j, k, 3] = LingXiaoPIC.Bit.is_body(cs_a[i, j, k, 1]) ? 100.0 : 0.0
                end
            end
            update_fields_from_E_theta!(s_c7, 0.01)
            @test AMReX.norm0(s_c7.node_matvec_in[1], Int32(0), Int32(0)) == 0.0
            @test AMReX.norm0(s_c7.node_matvec_in[1], Int32(1), Int32(0)) == 0.0

            # C8: smooth_node_masked! symmetry, S*1 == 1, zero body leakage
            mf_x = allocate_node_mf(g4, 0, 1); mf_y = allocate_node_mf(g4, 0, 1)
            mf_sx = allocate_node_mf(g4, 0, 1); mf_sy = allocate_node_mf(g4, 0, 1)
            mf_sc = allocate_node_mf(g4, 0, 1)
            AMReX.set_val!(mf_sx, 1.0)
            LingXiaoPIC.apply_ec_smooth!(mf_sx, mf_sc, g4, 0, 1, 0.5)
            AMReX.each_fab(mf_sx) do _, vbx, arr
                rx, ry, rz = AMReX.bounds(vbx)
                for k in rz, j in ry, i in rx
                    @test isapprox(arr[i, j, k, 1], 1.0; atol = 1.0e-14)
                end
            end
            # Zero body leakage
            AMReX.each_fab(mf_sx) do mfi, vbx, arr
                ns = AMReX.iarray4(g4.node_status[1], mfi)
                rx, ry, rz = AMReX.bounds(vbx)
                for k in rz, j in ry, i in rx
                    arr[i, j, k, 1] = LingXiaoPIC.Bit.is_body(ns[i, j, k, 1]) ? 10.0 : 0.0
                end
            end
            LingXiaoPIC.apply_ec_smooth!(mf_sx, mf_sc, g4, 0, 2, 0.5)
            AMReX.each_fab(mf_sx) do mfi, vbx, arr
                ns = AMReX.iarray4(g4.node_status[1], mfi)
                rx, ry, rz = AMReX.bounds(vbx)
                for k in rz, j in ry, i in rx
                    if !LingXiaoPIC.Bit.is_body(ns[i, j, k, 1])
                        @test arr[i, j, k, 1] == 0.0
                    end
                end
            end
            # Symmetry <S x, y> == <x, S y> over unique periodic owned nodes (0:nx-1, 0:ny-1, k=0)
            rng8 = MersenneTwister(808)
            AMReX.each_fab(mf_x) do mfi, vbx, arr_x
                arr_y = AMReX.array4(mf_y, mfi)
                rx, ry, rz = AMReX.bounds(vbx)
                for j in 0:(last(ry) - 1), i in 0:(last(rx) - 1)
                    vx = randn(rng8); vy = randn(rng8)
                    for k in rz
                        arr_x[i, j, k, 1] = vx
                        arr_y[i, j, k, 1] = vy
                    end
                end
                # Wrap periodic hi node to match lo node across all k in rz
                for k in rz, j in 0:(last(ry) - 1)
                    arr_x[last(rx), j, k, 1] = arr_x[0, j, k, 1]
                    arr_y[last(rx), j, k, 1] = arr_y[0, j, k, 1]
                end
                for k in rz, i in rx
                    arr_x[i, last(ry), k, 1] = arr_x[i, 0, k, 1]
                    arr_y[i, last(ry), k, 1] = arr_y[i, 0, k, 1]
                end
            end
            AMReX.copy!(mf_sx, mf_x, 0, 0, 1, 0)
            AMReX.copy!(mf_sy, mf_y, 0, 0, 1, 0)
            LingXiaoPIC.apply_ec_smooth!(mf_sx, mf_sc, g4, 0, 1, 0.5)
            LingXiaoPIC.apply_ec_smooth!(mf_sy, mf_sc, g4, 0, 1, 0.5)
            ip_sxy = 0.0; ip_xsy = 0.0
            AMReX.each_fab(mf_x) do mfi, vbx, arr_x
                arr_y = AMReX.array4(mf_y, mfi)
                arr_sx = AMReX.array4(mf_sx, mfi); arr_sy = AMReX.array4(mf_sy, mfi)
                rx, ry, rz = AMReX.bounds(vbx)
                for j in 0:(last(ry) - 1), i in 0:(last(rx) - 1)
                    ip_sxy += arr_sx[i, j, 0, 1] * arr_y[i, j, 0, 1]
                    ip_xsy += arr_x[i, j, 0, 1] * arr_sy[i, j, 0, 1]
                end
            end
            @test isapprox(ip_sxy, ip_xsy; rtol = 1.0e-12)

            # C10: Relativistic cold beam pressure == 0 + calc_implicit_dt hardening
            sp_rel = PicParticles(g13, SpeciesConfig(name = "e_rel", charge = -1.0, mass = 1.0, ppc = (2, 2, 1), density = 1.0, u_bulk = (1.5, 0.0, 0.0), u_th = (0.0, 0.0, 0.0)), 1)
            init_particles_maxwellian!(sp_rel, g13; rng = MersenneTwister(1010))
            mom_rel = [allocate_node_mf(g13, 0, nMoments)]
            b0_zero = [allocate_node_mf(g13, 0, 3)]
            sum_moments!(sp_rel, g13, mom_rel, b0_zero; convert_to_fluid = true, relativistic = true)
            @test AMReX.norm0(mom_rel[1], Int32(iPxx_ - 1), Int32(0)) < 1.0e-12
            # calc_implicit_dt: skips body/vacuum, clamps by c=1, umax_cap, dt_growth_max
            s_dt_body = ImplicitPICSimulation(
                g4, [sp_e4];
                solver_cfg = ImplicitSolverConfig(cfl = 0.5, relativistic = true, vacuum_density = 1.0e-3),
            )
            AMReX.set_val!(s_dt_body.node_plasma[1][1], 0.0)
            AMReX.each_fab(s_dt_body.node_plasma[1][1]) do mfi, vbx, arr
                ns = AMReX.iarray4(g4.node_status[1], mfi)
                rx, ry, rz = AMReX.bounds(vbx)
                for k in rz, j in ry, i in rx
                    if LingXiaoPIC.Bit.is_body(ns[i, j, k, 1])
                        arr[i, j, k, iRho_] = 1.0; arr[i, j, k, iMx_] = 50.0
                    elseif i == first(rx) && j == first(ry)
                        arr[i, j, k, iRho_] = 1.0e-5; arr[i, j, k, iMx_] = 1.0e-5
                    else
                        arr[i, j, k, iRho_] = 1.0; arr[i, j, k, iMx_] = 0.2
                    end
                end
            end
            dx4_min = min(dx4[1], dx4[2])
            @test isapprox(calc_implicit_dt(s_dt_body), 0.5 * dx4_min / 0.2; rtol = 1.0e-12)

            s_dt = ImplicitPICSimulation(
                g4, [sp_e4];
                solver_cfg = ImplicitSolverConfig(cfl = 0.5, relativistic = true, vacuum_density = 1.0e-3, umax_cap = 0.4, dt_growth_max = 1.5),
            )
            AMReX.set_val!(s_dt.node_plasma[1][1], 0.0)
            AMReX.each_fab(s_dt.node_plasma[1][1]) do mfi, vbx, arr
                ns = AMReX.iarray4(g4.node_status[1], mfi)
                rx, ry, rz = AMReX.bounds(vbx)
                for k in rz, j in ry, i in rx
                    if LingXiaoPIC.Bit.is_body(ns[i, j, k, 1])
                        arr[i, j, k, iRho_] = 1.0; arr[i, j, k, iMx_] = 50.0
                    elseif i == first(rx) && j == first(ry)
                        arr[i, j, k, iRho_] = 1.0e-5; arr[i, j, k, iMx_] = 1.0e-3
                    else
                        arr[i, j, k, iRho_] = 1.0; arr[i, j, k, iMx_] = 10.0
                    end
                end
            end
            @test isapprox(calc_implicit_dt(s_dt), 0.5 * dx4_min / 0.4; rtol = 1.0e-12)
            @test isapprox(calc_implicit_dt(s_dt; prev_dt = 0.01), 0.015; rtol = 1.0e-12)

            # C12: split_particles! & merge_particles! vacuum, weight ratio, body radius guards
            pxc = [0.0, 0.0, 0.0]; pyc = [0.0, 0.0, 0.0]; pzc = [0.0, 0.0, 0.0]
            qpc = [1.0, 1.0, 100.0]; upc = zeros(3); vpc = zeros(3); wpc = zeros(3); idc = UInt64[1, 2, 3]
            @test merge_cluster_exact!([1, 2, 3], pxc, pyc, pzc, qpc, upc, vpc, wpc, idc, true, MersenneTwister(1); max_weight_ratio = 10.0) == 0
            pxb = [-0.2, 0.1, 0.1]; pyb = [0.0, 0.0, 0.0]; pzb = [0.0, 0.0, 0.0]; qpb = [1.0, 1.0, 1.0]
            @test merge_cluster_exact!([1, 2, 3], pxb, pyb, pzb, qpb, upc, vpc, wpc, idc, true, MersenneTwister(2); use_body = true, body_radius = 0.5) == 1
            @test hypot(pxb[1], pyb[1]) >= 0.5
            # vacuum_density skips sparse split
            sp_sm = PicParticles(g4, SpeciesConfig(name = "e_sm", charge = -1.0, mass = 1.0, ppc = (4, 4, 1), density = 1.0), 1)
            AMReX.each_fab(g4.cell_status[1]) do mfi, _, _
                gidx = Int(AMReX.grid_index(mfi)); tidx = Int(AMReX.local_tile_index(mfi))
                AMReX.ensure_tile!(sp_sm.pc, Int32(0), Int32(gidx), Int32(tidx))
                AMReX.resize_tile!(sp_sm.pc, Int32(0), Int32(gidx), Int32(tidx), 1)
                sv = AMReX.tile_soa_views(sp_sm.pc, 0, gidx, tidx, Val(4), Val(1))
                sv.idcpu[1] = AMReX.pack_idcpu(1, 0)
                sv.px[1] = 0.51; sv.py[1] = 0.0; sv.pz[1] = 0.0
                sv.real[1][1] = -1.0e-6; sv.int[1][1] = Int32(1)
            end
            @test split_particles!(sp_sm, g4, SplitMergeConfig(enable_split = true, vacuum_density = 1.0)) == 0
            @test split_particles!(sp_sm, g4, SplitMergeConfig(enable_split = true, vacuum_density = 0.0)) == 1
            AMReX.each_fab(g4.cell_status[1]) do mfi, _, _
                gidx = Int(AMReX.grid_index(mfi)); tidx = Int(AMReX.local_tile_index(mfi))
                np = Int(AMReX.tile_num_particles(sp_sm.pc, Int32(0), Int32(gidx), Int32(tidx)))
                sv = AMReX.tile_soa_views(sp_sm.pc, 0, gidx, tidx, Val(4), Val(1))
                for p in 1:np
                    @test hypot(sv.px[p], sv.py[p]) >= 0.5
                end
            end
        end
    end
end

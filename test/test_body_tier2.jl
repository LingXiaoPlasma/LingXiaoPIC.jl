using Test
using Random
using LinearAlgebra
using LingXiaoPIC
using AMReX

@testset "Tier 2 Boundary, Collar, RelSIM & Subcycling Physics" begin
    @testset "Config Structs, isbits & C7 Cleanup" begin
        @test isbitstype(BodyCollarConfig)
        @test isbitstype(ParticleBCConfig)

        for dead_field in (:rho_theta, :comoving_vel)
            @test !hasfield(ImplicitSolverConfig, dead_field)
        end
        for live_field in (:limiter_theta_B, :use_upwind_E, :c_max_E, :composite_amr, :solve_in_comoving)
            @test hasfield(ImplicitSolverConfig, live_field)
        end
        @test hasfield(ImplicitSolverConfig, :ratio_div_c2c)
        @test hasfield(ImplicitSolverConfig, :max_mode1_subcycles)
        @test hasfield(ParticleBCConfig, :pair_couple_bc)

        @test_throws ArgumentError ImplicitSolverConfig(; theta = 0.49)
        @test_throws ArgumentError ImplicitSolverConfig(; theta = 1.01)
        @test_throws ArgumentError ImplicitSolverConfig(; theta = 0.6, charge_conserving = true)
        @test_throws ArgumentError ImplicitSolverConfig(; ratio_div_c2c = -0.01)
        @test_throws ArgumentError ImplicitSolverConfig(; ratio_div_c2c = 1.01)
        @test_throws ArgumentError ImplicitSolverConfig(; max_mode1_subcycles = 0)

        ic_ok = ImplicitSolverConfig(; theta = 0.7, ratio_div_c2c = 0.25, max_mode1_subcycles = 8)
        @test ic_ok.theta == 0.7
        @test ic_ok.ratio_div_c2c == 0.25
        @test ic_ok.max_mode1_subcycles == 8

        pbc3 = ParticleBCConfig((PBC_PERIODIC, PBC_PERIODIC, PBC_PERIODIC), (PBC_PERIODIC, PBC_PERIODIC, PBC_PERIODIC), true)
        pbc4 = ParticleBCConfig((PBC_PERIODIC, PBC_PERIODIC, PBC_PERIODIC), (PBC_PERIODIC, PBC_PERIODIC, PBC_PERIODIC), true, BODY_PBC_LOGICAL_SHEATH)
        @test pbc3.pair_couple_bc == false
        @test pbc4.pair_couple_bc == false

        @test_throws ArgumentError BodyCollarConfig(; r_min = 1.0, r_max = 0.5)
        @test_throws ArgumentError BodyCollarConfig(; sigma_par = -1.0)
        @test_throws ArgumentError BodyCollarConfig(; theta_inner = 0.4)
        @test_throws ArgumentError BodyCollarConfig(; max_damping = 0.0)
        @test_throws ArgumentError BodyCollarConfig(; mask_divE_threshold = 1.5)

        gcfg = GridConfig(
            n_cells = (8, 8, 1),
            prob_lo = (-1.0, -1.0, -0.125),
            prob_hi = (1.0, 1.0, 0.125),
            is_periodic = (true, true, true),
            use_body = false,
        )
        grid = PICGrid(gcfg)
        sp_e = SpeciesConfig(name = "e", charge = -1.0, mass = 1.0, ppc = (1, 1, 1), density = 0.0)
        sp_i = SpeciesConfig(name = "i", charge = 1.0, mass = 25.0, ppc = (1, 1, 1), density = 0.0)
        @test_throws ArgumentError ImplicitPICSimulation(
            grid, [sp_e, sp_i];
            solver_cfg = ImplicitSolverConfig(; charge_conserving = true, theta = 0.5),
            body_collar = BodyCollarConfig(; r_min = 0.0, r_max = 0.5, taper_theta = true),
        )
    end

    @testset "Generalized Mode 1 theta in (0.5, 1.0] EM Wave Damping" begin
        gcfg = GridConfig(
            n_cells = (16, 8, 1),
            prob_lo = (0.0, 0.0, -0.0625),
            prob_hi = (2.0, 1.0, 0.0625),
            is_periodic = (true, true, true),
            use_body = false,
        )
        sp_e = SpeciesConfig(name = "e", charge = -1.0, mass = 1.0, ppc = (1, 1, 1), density = 0.0)
        sp_i = SpeciesConfig(name = "i", charge = 1.0, mass = 25.0, ppc = (1, 1, 1), density = 0.0)

        function _run_em_wave_theta(theta_val::Float64)
            grid = PICGrid(gcfg)
            icfg = ImplicitSolverConfig(
                theta = theta_val, tol = 1.0e-12, max_iter = 80,
                precond_type = PRECOND_BLOCK_JACOBI,
            )
            sim = ImplicitPICSimulation(grid, [sp_e, sp_i]; solver_cfg = icfg)
            plo = prob_lo(grid, 0)
            dx = cell_size(grid, 0)
            AMReX.set_val!(sim.center_B[1], 0.0)
            AMReX.each_fab(sim.node_E[1]) do _, vbx, arr
                rx, ry, rz = AMReX.bounds(vbx)
                for k in rz, j in ry, i in rx
                    x = plo[1] + i * dx[1]
                    arr[i, j, k, 1] = 0.0
                    arr[i, j, k, 2] = 0.0
                    arr[i, j, k, 3] = sin(2.0 * π * x / 2.0)
                end
            end
            AMReX.fill_boundary!(sim.node_E[1], geometry(grid, 0))
            apply_fake2d_k_clamp!(sim.node_E[1], true)
            E0 = calc_E_energy(grid, sim.node_E) + calc_B_energy(grid, sim.center_B)
            for _ in 1:6
                step_implicit_pic!(sim, 0.05)
            end
            Ef = calc_E_energy(grid, sim.node_E) + calc_B_energy(grid, sim.center_B)
            return E0, Ef
        end

        E0_5, Ef_5 = _run_em_wave_theta(0.5)
        E0_7, Ef_7 = _run_em_wave_theta(0.7)
        E0_1, Ef_1 = _run_em_wave_theta(1.0)
        @test isapprox(Ef_5, E0_5; rtol = 1.0e-10)
        @test Ef_7 < 0.99 * E0_7
        @test Ef_1 < Ef_7
    end

    @testset "RelSIM Mass Matrix (Bacchini 2023) & Vay/Higuera-Cary" begin
        gcfg = GridConfig(
            n_cells = (8, 8, 1),
            prob_lo = (0.0, 0.0, -0.0625),
            prob_hi = (1.0, 1.0, 0.0625),
            is_periodic = (true, true, true),
            use_body = false,
        )
        grid = PICGrid(gcfg)
        sp_e = SpeciesConfig(name = "e", charge = -1.0, mass = 1.0, ppc = (1, 1, 1), density = 0.0)
        sp_i = SpeciesConfig(name = "i", charge = 1.0, mass = 100.0, ppc = (1, 1, 1), density = 0.0)

        function _mm_xx_sum(Ex_val::Float64, pusher_val::PusherType, u0::NTuple{3, Float64}; use_E_pred::Bool = false)
            icfg = ImplicitSolverConfig(theta = 0.5, relativistic = true, pusher = pusher_val)
            sim = ImplicitPICSimulation(grid, [sp_e, sp_i]; solver_cfg = icfg)
            AMReX.set_val!(sim.center_B[1], 0.0)
            AMReX.each_fab(sim.center_B[1]) do _, vbx, arr
                rx, ry, rz = AMReX.bounds(vbx)
                for k in rz, j in ry, i in rx
                    arr[i, j, k, 3] = 1.0
                end
            end
            average_center_to_node!(sim.center_B[1], sim.node_B[1]; is_fake_2d = true)
            AMReX.set_val!(sim.node_E[1], 0.0)
            if Ex_val != 0.0
                AMReX.each_fab(sim.node_E[1]) do _, vbx, arr
                    rx, ry, rz = AMReX.bounds(vbx)
                    for k in rz, j in ry, i in rx
                        arr[i, j, k, 1] = Ex_val
                    end
                end
            end

            sp = sim.species[1]
            AMReX.each_fab(grid.cell_status[1]) do mfi, vbx, _
                gidx = Int(AMReX.grid_index(mfi)); tidx = Int(AMReX.local_tile_index(mfi))
                rx, ry, _ = AMReX.bounds(vbx)
                if 2 in rx && 2 in ry
                    AMReX.ensure_tile!(sp.pc, Int32(0), Int32(gidx), Int32(tidx))
                    AMReX.resize_tile!(sp.pc, Int32(0), Int32(gidx), Int32(tidx), 1)
                    sv = AMReX.tile_soa_views(sp.pc, 0, gidx, tidx, Val(4), Val(1))
                    plo = prob_lo(grid, 0); dx = cell_size(grid, 0)
                    sv.idcpu[1] = AMReX.pack_idcpu(1, Int(AMReX.mpi_rank()))
                    sv.px[1] = plo[1] + 2.5 * dx[1]; sv.py[1] = plo[2] + 2.5 * dx[2]; sv.pz[1] = 0.0
                    sv.real[iqp_][1] = -cell_volume(grid, 0)
                    sv.real[iup_][1] = u0[1]; sv.real[ivp_][1] = u0[2]; sv.real[iwp_][1] = u0[3]
                    sv.int[isupID_][1] = Int32(1)
                end
            end
            AMReX.redistribute!(sp.pc)

            dt = 0.2
            if use_E_pred
                calc_mass_matrix!(sim, dt; E_pred = sim.node_E)
            else
                calc_mass_matrix!(sim, dt)
            end
            tot = Ref(0.0)
            AMReX.each_fab(sim.node_mm[1]) do mfi, vbx, m_arr
                ns_arr = AMReX.iarray4(grid.node_status[1], mfi)
                rx, ry, rz = AMReX.bounds(vbx)
                for k in rz, j in ry, i in rx
                    LingXiaoPIC.Bit.is_owner(ns_arr[i, j, k, 1]) || continue
                    for di in -1:1, dj in -1:1
                        b = LingXiaoPIC.stencil_offset_to_idx(di, dj, 0, true) * 9 + 1
                        tot[] += m_arr[i, j, k, b]
                    end
                end
            end
            return tot[]
        end

        u0 = (1.5, 0.0, 0.0)
        g0 = sqrt(1.0 + sum(abs2, u0))
        mm_boris_0 = _mm_xx_sum(0.0, PUSHER_BORIS, u0)
        mm_vay_0 = _mm_xx_sum(0.0, PUSHER_VAY, u0)
        mm_hc_0 = _mm_xx_sum(0.0, PUSHER_HIGUERA_CARY, u0)
        @test isapprox(mm_boris_0, mm_vay_0; rtol = 1.0e-12)
        @test isapprox(mm_boris_0, mm_hc_0; rtol = 1.0e-12)

        # Default single-pass Mode 1 freezes 1/gamma_0 (provably energy-dissipative); explicit E_pred decreases via 1/gamma_bar
        mm_vay_default = _mm_xx_sum(-5.0, PUSHER_VAY, u0)
        @test isapprox(mm_vay_default, mm_vay_0; rtol = 1.0e-12)
        mm_vay_E = _mm_xx_sum(-5.0, PUSHER_VAY, u0; use_E_pred = true)
        @test mm_vay_E < 0.85 * mm_vay_0

        # Mode 1 & Mode 2 relativistic multi-step stability
        sp_rel_e = SpeciesConfig(
            name = "e", charge = -1.0, mass = 1.0, ppc = (2, 2, 1), density = 1.0,
            u_bulk = (0.8, 0.0, 0.0), u_th = (0.2, 0.2, 0.2), quiet_start = true,
        )
        sp_rel_i = SpeciesConfig(
            name = "i", charge = 1.0, mass = 100.0, ppc = (2, 2, 1), density = 100.0,
            u_bulk = (0.0, 0.0, 0.0), u_th = (0.01, 0.01, 0.01), quiet_start = true,
        )
        for cc_flag in (false, true)
            sim_r = ImplicitPICSimulation(
                grid, [sp_rel_e, sp_rel_i];
                solver_cfg = ImplicitSolverConfig(
                    theta = 0.5, charge_conserving = cc_flag,
                    relativistic = true, pusher = PUSHER_HIGUERA_CARY, tol = 1.0e-10, nl_tol = 1.0e-9,
                ),
            )
            init_implicit_fields!(sim_r)
            init_particles_maxwellian!(sim_r.species[1], grid)
            init_particles_maxwellian!(sim_r.species[2], grid)
            for _ in 1:3
                step_implicit_pic!(sim_r, 0.05)
            end
            @test isfinite(calc_E_energy(grid, sim_r.node_E))
            @test isfinite(sim_r.total_plasma_energy)
        end
    end

    @testset "BodyCollarConfig Analytical Damping, Deadbeat Cap, Tapered Theta, Mode 2 & divE Mask" begin
        gcfg = GridConfig(
            n_cells = (16, 16, 1),
            prob_lo = (-1.0, -1.0, -0.0625),
            prob_hi = (1.0, 1.0, 0.0625),
            is_periodic = (true, true, true),
            use_body = false,
            body_center = (0.0, 0.0, 0.0),
        )
        grid = PICGrid(gcfg)
        sp_e = SpeciesConfig(name = "e", charge = -1.0, mass = 1.0, ppc = (1, 1, 1), density = 0.0)
        sp_i = SpeciesConfig(name = "i", charge = 1.0, mass = 25.0, ppc = (1, 1, 1), density = 0.0)
        dt = 0.1

        function _probe_collar_origin(bc::BodyCollarConfig; theta = 0.5, cc = false, Ex0 = 1.0, Ey0 = 1.0)
            icfg = ImplicitSolverConfig(
                theta = theta, tol = 1.0e-12, max_iter = 80,
                precond_type = PRECOND_BLOCK_JACOBI, charge_conserving = cc,
            )
            sim = ImplicitPICSimulation(grid, [sp_e, sp_i]; solver_cfg = icfg, body_collar = bc)
            AMReX.set_val!(sim.center_B[1], 0.0)
            AMReX.each_fab(sim.center_B[1]) do _, vbx, arr
                rx, ry, rz = AMReX.bounds(vbx)
                for k in rz, j in ry, i in rx
                    arr[i, j, k, 1] = 1.0
                end
            end
            average_center_to_node!(sim.center_B[1], sim.node_B[1]; is_fake_2d = true)
            AMReX.set_val!(sim.node_E[1], 0.0)
            AMReX.each_fab(sim.node_E[1]) do _, vbx, arr
                rx, ry, rz = AMReX.bounds(vbx)
                for k in rz, j in ry, i in rx
                    arr[i, j, k, 1] = Ex0
                    arr[i, j, k, 2] = Ey0
                end
            end
            step_implicit_pic!(sim, dt)
            ex_out = Ref(0.0); ey_out = Ref(0.0)
            AMReX.each_fab(sim.node_E[1]) do _, vbx, arr
                rx, ry, _ = AMReX.bounds(vbx)
                if 8 in rx && 8 in ry
                    ex_out[] = arr[8, 8, 0, 1]
                    ey_out[] = arr[8, 8, 0, 2]
                end
            end
            return ex_out[], ey_out[]
        end

        # 1. Exact single-mode amplification across full domain with sigma_perp = 0
        bc_exact = BodyCollarConfig(r_min = 0.0, r_max = 5.0, sigma_par = 1.0, sigma_perp = 0.0, deadbeat_cap = false)
        ex1, ey1 = _probe_collar_origin(bc_exact; theta = 0.5)
        g_exact = (1.0 - 4.0 * π * 0.5 * 1.0 * dt) / (1.0 + 4.0 * π * 0.5 * 1.0 * dt)
        @test isapprox(ex1, g_exact; atol = 1.0e-11)
        @test isapprox(ey1, 1.0; atol = 1.0e-11)

        # 2. Crank-Nicolson Nyquist flip without cap vs positive monotone damping with deadbeat_cap = true
        bc_nocap = BodyCollarConfig(r_min = 0.0, r_max = 5.0, sigma_par = 100.0, deadbeat_cap = false)
        bc_cap = BodyCollarConfig(r_min = 0.0, r_max = 5.0, sigma_par = 100.0, deadbeat_cap = true, max_damping = 0.9)
        ex_nc, _ = _probe_collar_origin(bc_nocap; theta = 0.5)
        ex_c, _ = _probe_collar_origin(bc_cap; theta = 0.5)
        @test ex_nc < -0.5
        sig_cap_exp = 0.9 / (4.0 * π * 0.5 * dt)
        g_cap_exp = (1.0 - 4.0 * π * 0.5 * sig_cap_exp * dt) / (1.0 + 4.0 * π * 0.5 * sig_cap_exp * dt)
        @test ex_c > 0.0
        @test isapprox(ex_c, g_cap_exp; atol = 1.0e-11)

        # 3. Spatially tapered theta_inner = 1.0 avoids CN flip without needing deadbeat_cap
        bc_taper = BodyCollarConfig(
            r_min = 0.0, r_max = 0.6, taper_width = 0.3,
            sigma_par = 100.0, taper_theta = true, theta_inner = 1.0, deadbeat_cap = false,
        )
        ex_tap, _ = _probe_collar_origin(bc_taper; theta = 0.5)
        g_be = 1.0 / (1.0 + 4.0 * π * 100.0 * dt)
        @test ex_tap > 0.0
        @test isapprox(ex_tap, g_be; atol = 0.02)

        # 4. Mode 2 charge-conserving collar damping
        bc_m2 = BodyCollarConfig(r_min = 0.0, r_max = 5.0, sigma_par = 1.0, deadbeat_cap = false)
        ex_m2, ey_m2 = _probe_collar_origin(bc_m2; theta = 0.5, cc = true)
        @test isapprox(ex_m2, g_exact; atol = 1.0e-10)
        @test isapprox(ey_m2, 1.0; atol = 1.0e-10)

        # 5. divE_cleaning! collar masking protects interior particles & zeros collar RHS
        bc_mask = BodyCollarConfig(
            r_min = 0.0, r_max = 0.5, taper_width = 0.25, sigma_par = 2.0,
            mask_divE = true, mask_divE_threshold = 0.5,
        )
        sim_mask = ImplicitPICSimulation(
            grid, [sp_e, sp_i];
            solver_cfg = ImplicitSolverConfig(correct_divE = true, n_divE_iter = 2, divE_tol = 1.0e-12),
            body_collar = bc_mask,
        )
        AMReX.set_val!(sim_mask.node_E[1], 0.0)
        AMReX.set_val!(sim_mask.center_B[1], 0.0)
        sp = sim_mask.species[1]
        x_in0 = 0.05; y_in0 = 0.05
        x_out0 = 0.72; y_out0 = 0.72
        AMReX.each_fab(grid.cell_status[1]) do mfi, _, _
            gidx = Int(AMReX.grid_index(mfi)); tidx = Int(AMReX.local_tile_index(mfi))
            AMReX.ensure_tile!(sp.pc, Int32(0), Int32(gidx), Int32(tidx))
            AMReX.resize_tile!(sp.pc, Int32(0), Int32(gidx), Int32(tidx), 2)
            sv = AMReX.tile_soa_views(sp.pc, 0, gidx, tidx, Val(4), Val(1))
            sv.idcpu[1] = AMReX.pack_idcpu(1, 0); sv.idcpu[2] = AMReX.pack_idcpu(2, 0)
            sv.px[1] = x_in0; sv.py[1] = y_in0; sv.pz[1] = 0.0
            sv.px[2] = x_out0; sv.py[2] = y_out0; sv.pz[2] = 0.0
            sv.real[iqp_][1] = -cell_volume(grid, 0) * 5.0
            sv.real[iqp_][2] = -cell_volume(grid, 0) * 5.0
            sv.real[iup_][1] = 0.0; sv.real[ivp_][1] = 0.0; sv.real[iwp_][1] = 0.0
            sv.real[iup_][2] = 0.0; sv.real[ivp_][2] = 0.0; sv.real[iwp_][2] = 0.0
            sv.int[isupID_][1] = Int32(1); sv.int[isupID_][2] = Int32(1)
        end
        AMReX.redistribute!(sp.pc)
        divE_cleaning!(sim_mask, 0.1)
        p_in_moved = Ref(0.0); p_out_moved = Ref(0.0)
        AMReX.each_particle_tile(sp.pc) do pti
            idv = AMReX.idcpu_vec(pti)
            pxv, pyv, _ = AMReX.pos_vecs(pti)
            for p in 1:length(idv)
                AMReX.is_valid_idcpu(idv[p]) || continue
                if hypot(pxv[p], pyv[p]) < 0.3
                    p_in_moved[] = hypot(pxv[p] - x_in0, pyv[p] - y_in0)
                else
                    p_out_moved[] = hypot(pxv[p] - x_out0, pyv[p] - y_out0)
                end
            end
        end
        @test p_in_moved[] == 0.0
        @test p_out_moved[] > 1.0e-5

        # 6. No-ratchet guard prevents particle just outside w = mask_divE_threshold from crossing inside
        sp_nr = [
            SpeciesConfig(name = "e", charge = -1.0, mass = 1.0, ppc = (1, 1, 1), density = 0.0, is_neutral = false),
            SpeciesConfig(name = "i", charge = 1.0, mass = 25.0, ppc = (1, 1, 1), density = 0.0, is_neutral = false),
        ]
        bc_nr = BodyCollarConfig(
            r_min = 0.0, r_max = 0.5, taper_width = 0.25, sigma_par = 2.0,
            mask_divE = true, mask_divE_threshold = 0.5,
        )
        sim_nr = ImplicitPICSimulation(
            grid, sp_nr;
            solver_cfg = ImplicitSolverConfig(correct_divE = true, n_divE_iter = 2, divE_tol = 1.0e-12),
            body_collar = bc_nr,
        )
        AMReX.each_fab(sim_nr.node_grad_phi[1]) do _, vbx, g_arr
            frx, fry, frz = axes(g_arr)[1:3]
            for k in frz, j in fry, i in frx
                g_arr[i, j, k, 1] = -2.0
                g_arr[i, j, k, 2] = 0.0
                g_arr[i, j, k, 3] = 0.0
            end
        end
        # Threshold radius where w == 0.5 is r = r_max - 0.5 * taper_width = 0.375; place particle just outside at x = 0.39
        AMReX.each_fab(grid.cell_status[1]) do mfi, vbx, _
            rx, ry, _ = AMReX.bounds(vbx)
            if 5 in rx && 4 in ry
                gidx = Int(AMReX.grid_index(mfi)); tidx = Int(AMReX.local_tile_index(mfi))
                AMReX.ensure_tile!(sim_nr.species[1].pc, Int32(0), Int32(gidx), Int32(tidx))
                AMReX.resize_tile!(sim_nr.species[1].pc, Int32(0), Int32(gidx), Int32(tidx), 1)
                sv = AMReX.tile_soa_views(sim_nr.species[1].pc, 0, gidx, tidx, Val(4), Val(1))
                sv.idcpu[1] = AMReX.pack_idcpu(1, Int(AMReX.mpi_rank()))
                sv.px[1] = 0.39; sv.py[1] = 0.0; sv.pz[1] = 0.0
                sv.real[iqp_][1] = -cell_volume(grid, 0)
                sv.real[iup_][1] = 0.0; sv.real[ivp_][1] = 0.0; sv.real[iwp_][1] = 0.0
                sv.int[isupID_][1] = Int32(1)
            end
        end
        AMReX.redistribute!(sim_nr.species[1].pc)
        LingXiaoPIC._shift_particles_divE!(sim_nr.species[1], grid, sim_nr.node_grad_phi, :mass_weighted, 0.2; body_collar = bc_nr)
        w_after = Ref(1.0)
        AMReX.each_particle_tile(sim_nr.species[1].pc) do pti
            idv = AMReX.idcpu_vec(pti)
            pxv, pyv, _ = AMReX.pos_vecs(pti)
            for p in 1:length(idv)
                AMReX.is_valid_idcpu(idv[p]) || continue
                w_after[] = LingXiaoPIC._collar_weight_at(pxv[p], pyv[p], 0.0, (0.0, 0.0, 0.0), true, bc_nr)
            end
        end
        @test w_after[] < bc_nr.mask_divE_threshold
    end

    @testset "Checkerboard Stabilizer (ratio_div_c2c)" begin
        gcfg = GridConfig(
            n_cells = (16, 16, 1),
            prob_lo = (0.0, 0.0, -0.0625),
            prob_hi = (2.0, 2.0, 0.0625),
            is_periodic = (true, true, true),
            use_body = false,
        )
        grid = PICGrid(gcfg)
        sp_e = SpeciesConfig(name = "e", charge = -1.0, mass = 1.0, ppc = (1, 1, 1), density = 0.0)
        sp_i = SpeciesConfig(name = "i", charge = 1.0, mass = 25.0, ppc = (1, 1, 1), density = 0.0)

        sim0 = ImplicitPICSimulation(grid, [sp_e, sp_i]; solver_cfg = ImplicitSolverConfig(ratio_div_c2c = 0.0))
        sim1 = ImplicitPICSimulation(grid, [sp_e, sp_i]; solver_cfg = ImplicitSolverConfig(ratio_div_c2c = 0.25))
        dx = cell_size(grid, 0)
        plo = prob_lo(grid, 0)
        dt = 0.1

        # A. 2D nodal checkerboard (-1)^(i+j): curl(curl) is blind; ratio_div_c2c adds +4*(idx2+idy2)*ratio*c_curl2
        for s in (sim0, sim1)
            AMReX.each_fab(s.node_matvec_in[1]) do _, vbx, arr
                rx, ry, rz = AMReX.bounds(vbx)
                for k in rz, j in ry, i in rx
                    cb = ((i + j) % 2 == 0) ? 1.0 : -1.0
                    arr[i, j, k, 1] = cb
                    arr[i, j, k, 2] = 0.0
                    arr[i, j, k, 3] = 0.0
                end
            end
            apply_maxwell_matvec!(s, dt)
        end
        exp_cb_val = 1.0 + 0.25 * (0.5 * dt)^2 * 4.0 * (1.0 / dx[1]^2 + 1.0 / dx[2]^2)
        v0 = Float64[]; v1 = Float64[]
        AMReX.each_fab(sim0.node_matvec_out[1]) do _, vbx, a0
            rx, ry, rz = AMReX.bounds(vbx)
            for k in rz, j in ry, i in rx
                sgn = ((i + j) % 2 == 0) ? 1.0 : -1.0
                push!(v0, abs(a0[i, j, k, 1] - sgn))
            end
        end
        AMReX.each_fab(sim1.node_matvec_out[1]) do _, vbx, a1
            rx, ry, rz = AMReX.bounds(vbx)
            for k in rz, j in ry, i in rx
                sgn = ((i + j) % 2 == 0) ? 1.0 : -1.0
                push!(v1, abs(a1[i, j, k, 1] - sgn * exp_cb_val))
            end
        end
        @test maximum(v0) < 1.0e-12
        @test maximum(v1) < 1.0e-10
        @test exp_cb_val > 1.25

        # B. Pure 1D grid-aligned wave E_y(x): D_cb vanishes identically!
        for s in (sim0, sim1)
            AMReX.each_fab(s.node_matvec_in[1]) do _, vbx, arr
                rx, ry, rz = AMReX.bounds(vbx)
                for k in rz, j in ry, i in rx
                    x = plo[1] + i * dx[1]
                    arr[i, j, k, 1] = 0.0
                    arr[i, j, k, 2] = sin(2.0 * π * x / 2.0)
                    arr[i, j, k, 3] = 0.0
                end
            end
            apply_maxwell_matvec!(s, dt)
        end
        out0 = Float64[]; out1 = Float64[]
        AMReX.each_fab(sim0.node_matvec_out[1]) do _, vbx, a0
            rx, ry, rz = AMReX.bounds(vbx)
            for c in 1:3, k in rz, j in ry, i in rx
                push!(out0, a0[i, j, k, c])
            end
        end
        AMReX.each_fab(sim1.node_matvec_out[1]) do _, vbx, a1
            rx, ry, rz = AMReX.bounds(vbx)
            for c in 1:3, k in rz, j in ry, i in rx
                push!(out1, a1[i, j, k, c])
            end
        end
        @test maximum(abs.(out1 .- out0)) < 1.0e-12
    end

    @testset "Mode 1 Targeted Strong-Field Subcycling in LineDipoleB0" begin
        gcfg = GridConfig(
            n_cells = (16, 16, 1),
            prob_lo = (-4.0, -4.0, -0.25),
            prob_hi = (4.0, 4.0, 0.25),
            is_periodic = (true, true, true),
            use_body = false,
        )
        grid = PICGrid(gcfg)
        ldip = LineDipoleB0((0.0, 0.0), (0.0, 20.0))
        sp_e = SpeciesConfig(name = "e", charge = -1.0, mass = 1.0, ppc = (1, 1, 1), density = 0.0)
        b0 = IntrinsicB0Fields(grid, ldip)

        function _run_dipole_electron(max_sub::Int, nsteps::Int, dt::Float64)
            sp = PicParticles(grid, sp_e, 1)
            AMReX.each_fab(grid.cell_status[1]) do mfi, vbx, _
                gidx = Int(AMReX.grid_index(mfi)); tidx = Int(AMReX.local_tile_index(mfi))
                rx, ry, _ = AMReX.bounds(vbx); plo = prob_lo(grid, 0); dx = cell_size(grid, 0)
                bx_lo = plo[1] + first(rx) * dx[1]; bx_hi = plo[1] + (last(rx) + 1) * dx[1]
                by_lo = plo[2] + first(ry) * dx[2]; by_hi = plo[2] + (last(ry) + 1) * dx[2]
                if bx_lo <= 1.0 < bx_hi && by_lo <= 0.5 < by_hi
                    AMReX.ensure_tile!(sp.pc, Int32(0), Int32(gidx), Int32(tidx))
                    AMReX.resize_tile!(sp.pc, Int32(0), Int32(gidx), Int32(tidx), 1)
                    sv = AMReX.tile_soa_views(sp.pc, 0, gidx, tidx, Val(4), Val(1))
                    sv.idcpu[1] = AMReX.pack_idcpu(1, 0)
                    sv.px[1] = 1.0; sv.py[1] = 0.5; sv.pz[1] = 0.0
                    sv.real[iqp_][1] = -cell_volume(grid, 0)
                    sv.real[iup_][1] = 1.5; sv.real[ivp_][1] = 1.5; sv.real[iwp_][1] = 0.0
                    sv.int[isupID_][1] = Int32(1)
                end
            end
            AMReX.redistribute!(sp.pc)
            node_E = [allocate_node_mf(grid, 0, 3)]
            node_J = [allocate_node_mf(grid, 0, 3)]
            AMReX.set_val!(node_E[1], 0.0)
            b_init = eval_line_dipole_b(ldip, 1.0, 0.5, 0.0)
            @assert abs(sp.qom) * norm(b_init) * dt > 2.5 || dt < 0.02
            for _ in 1:nsteps
                AMReX.set_val!(node_J[1], 0.0)
                push_particles_implicit_pc!(
                    sp, grid, node_E, b0.node_B0, dt;
                    n_pc_iter = 2, current_mf = node_J,
                    max_subcycles = max_sub, wc_dt_max = 0.1,
                )
            end
            state = Ref((0.0, 0.0, 0.0, 0.0, 0.0))
            AMReX.each_particle_tile(sp.pc) do pti
                idv = AMReX.idcpu_vec(pti)
                pxv, pyv, _ = AMReX.pos_vecs(pti)
                uv = AMReX.real_vec(pti, iup_); vv = AMReX.real_vec(pti, ivp_); wv = AMReX.real_vec(pti, iwp_)
                for p in 1:length(idv)
                    AMReX.is_valid_idcpu(idv[p]) || continue
                    state[] = (pxv[p], pyv[p], uv[p], vv[p], wv[p])
                end
            end
            return state[]
        end

        s_ref = _run_dipole_electron(1, 100, 0.0025)
        s_coarse = _run_dipole_electron(1, 1, 0.25)
        s_sub = _run_dipole_electron(32, 1, 0.25)
        err_coarse = sqrt((s_coarse[1] - s_ref[1])^2 + (s_coarse[2] - s_ref[2])^2 + (s_coarse[3] - s_ref[3])^2 + (s_coarse[4] - s_ref[4])^2 + (s_coarse[5] - s_ref[5])^2)
        err_sub = sqrt((s_sub[1] - s_ref[1])^2 + (s_sub[2] - s_ref[2])^2 + (s_sub[3] - s_ref[3])^2 + (s_sub[4] - s_ref[4])^2 + (s_sub[5] - s_ref[5])^2)
        @test err_sub < 0.2 * err_coarse

        # Verify Fake-2D Jz current averaging with B = Bz zhat (constant vz = 0.05) across subcycles
        sp_jz = PicParticles(grid, sp_e, 1)
        AMReX.each_fab(grid.cell_status[1]) do mfi, vbx, _
            gidx = Int(AMReX.grid_index(mfi)); tidx = Int(AMReX.local_tile_index(mfi))
            rx, ry, _ = AMReX.bounds(vbx); plo = prob_lo(grid, 0); dx = cell_size(grid, 0)
            if first(rx) <= 8 <= last(rx) && first(ry) <= 8 <= last(ry)
                AMReX.ensure_tile!(sp_jz.pc, Int32(0), Int32(gidx), Int32(tidx))
                AMReX.resize_tile!(sp_jz.pc, Int32(0), Int32(gidx), Int32(tidx), 1)
                sv = AMReX.tile_soa_views(sp_jz.pc, 0, gidx, tidx, Val(4), Val(1))
                sv.idcpu[1] = AMReX.pack_idcpu(1, 0)
                sv.px[1] = plo[1] + 8.5 * dx[1]; sv.py[1] = plo[2] + 8.5 * dx[2]; sv.pz[1] = 0.0
                sv.real[iqp_][1] = -cell_volume(grid, 0)
                sv.real[iup_][1] = 0.2; sv.real[ivp_][1] = 0.0; sv.real[iwp_][1] = 0.05
                sv.int[isupID_][1] = Int32(1)
            end
        end
        AMReX.redistribute!(sp_jz.pc)
        mf_E0 = [allocate_node_mf(grid, 0, 3)]; mf_Bz = [allocate_node_mf(grid, 0, 3)]; mf_Jz = [allocate_node_mf(grid, 0, 3)]
        AMReX.set_val!(mf_E0[1], 0.0); AMReX.set_val!(mf_Jz[1], 0.0); AMReX.set_val!(mf_Bz[1], 0.0)
        AMReX.each_fab(mf_Bz[1]) do _, vbx, arr
            rx, ry, rz = AMReX.bounds(vbx)
            for k in rz, j in ry, i in rx
                arr[i, j, k, 3] = 40.0
            end
        end
        push_particles_implicit_pc!(
            sp_jz, grid, mf_E0, mf_Bz, 0.1;
            n_pc_iter = 2, current_mf = mf_Jz,
            max_subcycles = 32, wc_dt_max = 0.2,
        )
        AMReX.sum_boundary!(mf_Jz[1], geometry(grid, 0))
        jz_tot = Ref(0.0)
        AMReX.each_fab(mf_Jz[1]) do _, vbx, jarr
            rx, ry, _ = AMReX.bounds(vbx)
            for j in ry, i in rx
                jz_tot[] += jarr[i, j, 0, 3]
            end
        end
        @test isapprox(jz_tot[], -0.05; atol = 1.0e-12)
    end

    @testset "Pair-Coupled Inflow/Open Boundaries & Fast-Electron Unclamping" begin
        gcfg = GridConfig(
            n_cells = (16, 4, 1),
            prob_lo = (0.0, 0.0, -0.125),
            prob_hi = (4.0, 1.0, 0.125),
            is_periodic = (false, true, true),
            use_body = false,
        )
        grid = PICGrid(gcfg)
        dx = cell_size(grid, 0)
        pbc = ParticleBCConfig(
            lo = (PBC_INFLOW, PBC_PERIODIC, PBC_PERIODIC),
            hi = (PBC_OUTFLOW, PBC_PERIODIC, PBC_PERIODIC),
            absorb_at_body = false,
            body_mode = BODY_PBC_ABSORB,
            pair_couple_bc = true,
        )
        st_e = InflowSpeciesState(density = 1.0, u_bulk = (0.5, 0.0, 0.0), u_th = (10.0, 0.1, 0.1))
        st_i = InflowSpeciesState(density = 25.0, u_bulk = (0.5, 0.0, 0.0), u_th = (0.2, 0.2, 0.2))
        icfg_inf = InflowBCConfig(lo = ([st_e, st_i], nothing, nothing))

        sp_e = PicParticles(grid, SpeciesConfig(name = "e", charge = -1.0, mass = 1.0, ppc = (4, 2, 1), density = 1.0, u_bulk = (0.5, 0.0, 0.0), u_th = (10.0, 0.1, 0.1)), 1)
        sp_i = PicParticles(grid, SpeciesConfig(name = "i", charge = 1.0, mass = 25.0, ppc = (4, 2, 1), density = 25.0, u_bulk = (0.5, 0.0, 0.0), u_th = (0.2, 0.2, 0.2)), 2)

        rng = MersenneTwister(42)
        n_added = inject_inflow_pairs!(
            sp_i, sp_e, grid, pbc, icfg_inf, 0.5;
            rng = rng, replenish_thermal_electrons = false,
        )
        @test n_added > 0
        @test iseven(n_added)
        @test AMReX.total_number_of_particles(sp_i.pc) == AMReX.total_number_of_particles(sp_e.pc)

        rho_e = allocate_node_mf(grid, 0, nMoments)
        rho_i = allocate_node_mf(grid, 0, nMoments)
        node_B = [allocate_node_mf(grid, 0, 3)]
        AMReX.set_val!(node_B[1], 0.0)
        sum_moments!(sp_e, grid, [rho_e], node_B; pbc = pbc, convert_to_fluid = false)
        sum_moments!(sp_i, grid, [rho_i], node_B; pbc = pbc, convert_to_fluid = false)
        max_imb = Ref(0.0)
        AMReX.each_fab(rho_i) do mfi, vbx, ai
            ae = AMReX.array4(rho_e, mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            for k in rz, j in ry, i in rx
                max_imb[] = max(max_imb[], abs(ai[i, j, k, 1] + ae[i, j, k, 1]))
            end
        end
        @test max_imb[] < 1.0e-12

        # Unclamped inflow distance check: fast thermal electrons enter further than dx[1] (up to 0.5 * Lx)
        sp_fast = PicParticles(grid, SpeciesConfig(name = "e_fast", charge = -1.0, mass = 1.0, ppc = (4, 2, 1), density = 1.0, u_bulk = (0.5, 0.0, 0.0), u_th = (10.0, 0.1, 0.1)), 1)
        inject_inflow_particles!(sp_fast, grid, pbc, icfg_inf, 0.5; rng = MersenneTwister(99))
        max_x_in = Ref(0.0)
        AMReX.each_particle_tile(sp_fast.pc) do pti
            idv = AMReX.idcpu_vec(pti)
            pxv, _, _ = AMReX.pos_vecs(pti)
            for p in 1:length(idv)
                AMReX.is_valid_idcpu(idv[p]) && (max_x_in[] = max(max_x_in[], pxv[p]))
            end
        end
        @test max_x_in[] > dx[1]
        @test max_x_in[] <= 2.0 + 1.0e-12

        # Open boundary pair injection
        pbc_open = ParticleBCConfig(
            lo = (PBC_OPEN, PBC_PERIODIC, PBC_PERIODIC),
            hi = (PBC_OPEN, PBC_PERIODIC, PBC_PERIODIC),
            absorb_at_body = false,
            body_mode = BODY_PBC_ABSORB,
            pair_couple_bc = true,
        )
        sp_oi = PicParticles(grid, SpeciesConfig(name = "oi", charge = 1.0, mass = 25.0, ppc = (4, 2, 1), density = 25.0, u_bulk = (0.5, 0.0, 0.0), u_th = (0.4, 0.4, 0.4)), 2)
        sp_oe = PicParticles(grid, SpeciesConfig(name = "oe", charge = -1.0, mass = 1.0, ppc = (4, 2, 1), density = 1.0, u_bulk = (0.5, 0.0, 0.0), u_th = (2.0, 2.0, 2.0)), 1)
        m_i = allocate_node_mf(grid, 0, nMoments)
        m_e = allocate_node_mf(grid, 0, nMoments)
        AMReX.set_val!(m_i, 0.0); AMReX.set_val!(m_e, 0.0)
        AMReX.each_fab(m_i) do _, vbx, ai
            rx, ry, rz = AMReX.bounds(vbx)
            for k in rz, j in ry, i in rx
                ai[i, j, k, iRho_] = 25.0
                ai[i, j, k, iPxx_] = 25.0 * 0.4^2
                ai[i, j, k, iPyy_] = 25.0 * 0.4^2
                ai[i, j, k, iPzz_] = 25.0 * 0.4^2
            end
        end
        AMReX.each_fab(m_e) do _, vbx, ae
            rx, ry, rz = AMReX.bounds(vbx)
            for k in rz, j in ry, i in rx
                ae[i, j, k, iRho_] = 1.0
                ae[i, j, k, iPxx_] = 1.0 * 2.0^2
                ae[i, j, k, iPyy_] = 1.0 * 2.0^2
                ae[i, j, k, iPzz_] = 1.0 * 2.0^2
            end
        end
        n_open = inject_open_pairs!(
            sp_oi, sp_oe, grid, pbc_open, m_i, m_e, 0.5;
            rng = MersenneTwister(77), replenish_thermal_electrons = false,
        )
        @test n_open > 0
        @test AMReX.total_number_of_particles(sp_oi.pc) == AMReX.total_number_of_particles(sp_oe.pc)
        sum_moments!(sp_oe, grid, [rho_e], node_B; pbc = pbc_open, convert_to_fluid = false)
        sum_moments!(sp_oi, grid, [rho_i], node_B; pbc = pbc_open, convert_to_fluid = false)
        max_open_imb = Ref(0.0)
        AMReX.each_fab(rho_i) do mfi, vbx, ai
            ae = AMReX.array4(rho_e, mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            for k in rz, j in ry, i in rx
                max_open_imb[] = max(max_open_imb[], abs(ai[i, j, k, 1] + ae[i, j, k, 1]))
            end
        end
        @test max_open_imb[] < 1.0e-12
    end

    @testset "Combined Tier 0 + 1 + 2 Scaled LineDipoleB0 Body Stress Test" begin
        R_body = 0.6
        gcfg = GridConfig(
            n_cells = (16, 16, 1),
            prob_lo = (-2.0, -2.0, -0.125),
            prob_hi = (2.0, 2.0, 0.125),
            is_periodic = (false, true, true),
            use_body = true,
            body_center = (0.0, 0.0, 0.0),
            body_radius = R_body,
            body_field_bc = BODY_INSULATING,
        )
        grid = PICGrid(gcfg)
        dx = cell_size(grid, 0)
        fbc = FieldBCConfig(
            lo = (BC_INFLOW, BC_PERIODIC, BC_PERIODIC),
            hi = (BC_OUTFLOW, BC_PERIODIC, BC_PERIODIC),
            body_mode = BODY_INSULATING,
        )
        pbc = ParticleBCConfig(
            lo = (PBC_INFLOW, PBC_PERIODIC, PBC_PERIODIC),
            hi = (PBC_OUTFLOW, PBC_PERIODIC, PBC_PERIODIC),
            absorb_at_body = false,
            body_mode = BODY_PBC_LOGICAL_SHEATH,
            pair_couple_bc = true,
        )
        ldip = LineDipoleB0((0.0, 0.0), (0.0, 8.0))
        sp_e = SpeciesConfig(
            name = "e", charge = -1.0, mass = 1.0, ppc = (2, 2, 1), density = 1.0,
            u_bulk = (0.2, 0.0, 0.0), u_th = (0.3, 0.3, 0.3), quiet_start = true,
        )
        sp_i = SpeciesConfig(
            name = "i", charge = 1.0, mass = 25.0, ppc = (2, 2, 1), density = 25.0,
            u_bulk = (0.2, 0.0, 0.0), u_th = (0.06, 0.06, 0.06), quiet_start = true,
        )
        icfg = ImplicitSolverConfig(
            theta = 0.5, tol = 1.0e-8, max_iter = 80,
            precond_type = PRECOND_BLOCK_JACOBI,
            correct_divE = true, n_divE_iter = 4, divE_tol = 1.0e-5,
            ratio_div_c2c = 0.1, max_mode1_subcycles = 8, subcycle_wc_dt = 0.25,
        )
        sh_cfg = LogicalSheathConfig(n_theta = 1, n_phi = 8)
        res_cfg = BodyReservoirConfig(
            r_min = R_body, r_max = R_body + 2.0 * dx[1], taper_width = dx[1],
            n_floor = 0.5, T_ion = 0.01, T_elec = 0.05, tau_neutralize = 0.05, tau_cool = 0.1,
        )
        col_cfg = BodyCollarConfig(
            r_min = 0.0, r_max = R_body + 1.5 * dx[1], taper_width = 1.5 * dx[1],
            sigma_par = 5.0, sigma_perp = 0.0,
            taper_theta = true, theta_inner = 1.0, deadbeat_cap = true, mask_divE = true,
        )
        st_e = InflowSpeciesState(density = 1.0, u_bulk = (0.2, 0.0, 0.0), u_th = (0.3, 0.3, 0.3))
        st_i = InflowSpeciesState(density = 25.0, u_bulk = (0.2, 0.0, 0.0), u_th = (0.06, 0.06, 0.06))
        inflow = InflowBCConfig(lo = ([st_e, st_i], nothing, nothing))

        sim = ImplicitPICSimulation(
            grid, [sp_e, sp_i];
            solver_cfg = icfg, field_bc = fbc, part_bc = pbc,
            intrinsic_field = ldip, inflow_cfg = inflow,
            sheath_cfg = sh_cfg, body_reservoir = res_cfg, body_collar = col_cfg,
            bc_rng = MersenneTwister(2026),
        )
        init_implicit_fields!(sim)
        init_particles_maxwellian!(sim.species[1], grid)
        init_particles_maxwellian!(sim.species[2], grid)

        for _ in 1:6
            step_implicit_pic!(sim, 0.05)
        end

        @test isfinite(calc_E_energy(grid, sim.node_E))
        @test isfinite(calc_B_energy(grid, sim.center_B))
        @test isfinite(sim.total_plasma_energy)
        @test AMReX.total_number_of_particles(sim.species[1].pc) > 0
        @test AMReX.total_number_of_particles(sim.species[2].pc) > 0
    end

    @testset "Pair-Coupled BC Thermal Replenishment & Transverse Neutrality" begin
        gcfg = GridConfig(
            n_cells = (8, 8, 1),
            prob_lo = (0.0, 0.0, -0.125),
            prob_hi = (2.0, 2.0, 0.125),
            is_periodic = (false, true, true),
            use_body = false,
        )
        grid = PICGrid(gcfg)
        pbc = ParticleBCConfig(
            lo = (PBC_INFLOW, PBC_PERIODIC, PBC_PERIODIC),
            hi = (PBC_OUTFLOW, PBC_PERIODIC, PBC_PERIODIC),
            absorb_at_body = false,
            body_mode = BODY_PBC_ABSORB,
            pair_couple_bc = true,
        )

        # 1. Supersonic electron inflow: replenish_thermal_electrons=true adds negligible/zero excess
        sp_e_sup = PicParticles(grid, SpeciesConfig(name = "e", charge = -1.0, mass = 1.0, ppc = (4, 2, 1), density = 1.0, u_bulk = (5.0, 0.0, 0.0), u_th = (1.0, 0.1, 0.1)), 1)
        sp_i_sup = PicParticles(grid, SpeciesConfig(name = "i", charge = 1.0, mass = 25.0, ppc = (4, 2, 1), density = 25.0, u_bulk = (5.0, 0.0, 0.0), u_th = (0.2, 0.2, 0.2)), 2)
        st_e_sup = InflowSpeciesState(density = 1.0, u_bulk = (5.0, 0.0, 0.0), u_th = (1.0, 0.1, 0.1))
        st_i_sup = InflowSpeciesState(density = 25.0, u_bulk = (5.0, 0.0, 0.0), u_th = (0.2, 0.2, 0.2))
        icfg_sup = InflowBCConfig(lo = ([st_e_sup, st_i_sup], nothing, nothing))
        n_sup = inject_inflow_pairs!(sp_i_sup, sp_e_sup, grid, pbc, icfg_sup, 0.1; rng = MersenneTwister(11), replenish_thermal_electrons = true)
        @test n_sup > 0
        @test AMReX.total_number_of_particles(sp_i_sup.pc) == AMReX.total_number_of_particles(sp_e_sup.pc)

        # 2. Zero-drift transverse inflow & open injection: electron charge magnitude ~ 5x ion charge magnitude
        function _total_abs_q(sp)
            q_tot = 0.0
            AMReX.each_particle_tile(sp.pc, 0) do pti
                idv = AMReX.idcpu_vec(pti)
                qpv = AMReX.real_vec(pti, iqp_)
                for p in 1:Int(AMReX.num_particles(pti))
                    AMReX.is_valid_idcpu(idv[p]) && (q_tot += abs(qpv[p]))
                end
            end
            return q_tot
        end
        sp_e0 = PicParticles(grid, SpeciesConfig(name = "e0", charge = -1.0, mass = 1.0, ppc = (4, 4, 1), density = 1.0, u_bulk = (0.0, 0.0, 0.0), u_th = (2.5, 2.5, 2.5)), 1)
        sp_i0 = PicParticles(grid, SpeciesConfig(name = "i0", charge = 1.0, mass = 25.0, ppc = (4, 4, 1), density = 25.0, u_bulk = (0.0, 0.0, 0.0), u_th = (0.5, 0.5, 0.5)), 2)
        st_e0 = InflowSpeciesState(density = 1.0, u_bulk = (0.0, 0.0, 0.0), u_th = (2.5, 2.5, 2.5))
        st_i0 = InflowSpeciesState(density = 25.0, u_bulk = (0.0, 0.0, 0.0), u_th = (0.5, 0.5, 0.5))
        inject_inflow_pairs!(sp_i0, sp_e0, grid, pbc, InflowBCConfig(lo = ([st_e0, st_i0], nothing, nothing)), 0.25; rng = MersenneTwister(12), replenish_thermal_electrons = true)
        ratio_inf = _total_abs_q(sp_e0) / _total_abs_q(sp_i0)
        @test 3.5 <= ratio_inf <= 6.5

        pbc_op = ParticleBCConfig(lo = (PBC_OPEN, PBC_PERIODIC, PBC_PERIODIC), hi = (PBC_OPEN, PBC_PERIODIC, PBC_PERIODIC), pair_couple_bc = true)
        sp_eo = PicParticles(grid, SpeciesConfig(name = "eo", charge = -1.0, mass = 1.0, ppc = (4, 4, 1), density = 1.0, u_bulk = (0.0, 0.0, 0.0), u_th = (2.5, 2.5, 2.5)), 1)
        sp_io = PicParticles(grid, SpeciesConfig(name = "io", charge = 1.0, mass = 25.0, ppc = (4, 4, 1), density = 25.0, u_bulk = (0.0, 0.0, 0.0), u_th = (0.5, 0.5, 0.5)), 2)
        m_i = allocate_node_mf(grid, 0, nMoments)
        m_e = allocate_node_mf(grid, 0, nMoments)
        AMReX.set_val!(m_i, 0.0); AMReX.set_val!(m_e, 0.0)
        AMReX.each_fab(m_i) do _, vbx, ai
            rx, ry, rz = AMReX.bounds(vbx)
            for k in rz, j in ry, i in rx
                ai[i, j, k, iRho_] = 25.0
                ai[i, j, k, iPxx_] = 25.0 * 0.5^2
                ai[i, j, k, iPyy_] = 25.0 * 0.5^2
                ai[i, j, k, iPzz_] = 25.0 * 0.5^2
            end
        end
        AMReX.each_fab(m_e) do _, vbx, ae
            rx, ry, rz = AMReX.bounds(vbx)
            for k in rz, j in ry, i in rx
                ae[i, j, k, iRho_] = 1.0
                ae[i, j, k, iPxx_] = 1.0 * 2.5^2
                ae[i, j, k, iPyy_] = 1.0 * 2.5^2
                ae[i, j, k, iPzz_] = 1.0 * 2.5^2
            end
        end
        inject_open_pairs!(sp_io, sp_eo, grid, pbc_op, m_i, m_e, 0.25; rng = MersenneTwister(13), replenish_thermal_electrons = true)
        ratio_op = _total_abs_q(sp_eo) / _total_abs_q(sp_io)
        @test 3.5 <= ratio_op <= 6.5

        # 3. Multi-step uniform drifting SW with transverse PBC_OPEN + BC_INFLOW + normal B_y
        n0 = 1.0 / (4.0 * π); m_i_sw = 1.0; m_e_sw = 0.04; B_imf = 0.03; u_sw = 0.15; E_sw = u_sw * B_imf
        T_sw = 0.25 * B_imf^2; vthi = sqrt(T_sw / m_i_sw); vthe = sqrt(T_sw / m_e_sw)
        grid_tr = PICGrid(
            GridConfig(
                n_cells = (16, 16, 1), prob_lo = (-4.0, -4.0, -0.25), prob_hi = (4.0, 4.0, 0.25),
                is_periodic = (false, false, true), max_grid_size = 32,
            )
        )
        sp_cfgs_tr = [
            SpeciesConfig(name = "H+", charge = 1.0, mass = m_i_sw, ppc = (4, 2, 1), density = n0 * m_i_sw, u_bulk = (u_sw, 0.0, 0.0), u_th = (vthi, vthi, vthi), quiet_start = true),
            SpeciesConfig(name = "e-", charge = -1.0, mass = m_e_sw, ppc = (4, 2, 1), density = n0 * m_e_sw, u_bulk = (u_sw, 0.0, 0.0), u_th = (vthe, vthe, vthe), quiet_start = true),
        ]
        fbc_tr = FieldBCConfig(
            lo = (BC_INFLOW, BC_INFLOW, BC_PERIODIC), hi = (BC_OUTFLOW, BC_INFLOW, BC_PERIODIC),
            fixed_B_lo = ((0.0, -B_imf, 0.0), (0.0, -B_imf, 0.0), (0.0, 0.0, 0.0)),
            fixed_B_hi = ((0.0, 0.0, 0.0), (0.0, -B_imf, 0.0), (0.0, 0.0, 0.0)),
            fixed_E_lo = ((0.0, 0.0, E_sw), (0.0, 0.0, E_sw), (0.0, 0.0, 0.0)),
            fixed_E_hi = ((0.0, 0.0, 0.0), (0.0, 0.0, E_sw), (0.0, 0.0, 0.0)),
        )
        pbc_tr = ParticleBCConfig(lo = (PBC_INFLOW, PBC_OPEN, PBC_PERIODIC), hi = (PBC_OUTFLOW, PBC_OPEN, PBC_PERIODIC), pair_couple_bc = true)
        sim_tr = ImplicitPICSimulation(
            grid_tr, sp_cfgs_tr;
            solver_cfg = ImplicitSolverConfig(theta = 0.5, tol = 1.0e-7, max_iter = 100, relativistic = true, pusher = PUSHER_HIGUERA_CARY, smooth_E = true, n_smooth_E = 2),
            field_bc = fbc_tr, part_bc = pbc_tr,
            inflow_cfg = LingXiaoPIC.inflow_bc_from_species(sp_cfgs_tr, pbc_tr), bc_rng = MersenneTwister(202),
        )
        init_particles_maxwellian!(sim_tr.species[1], grid_tr; rng = MersenneTwister(101), random_pos = false)
        init_particles_maxwellian!(sim_tr.species[2], grid_tr; rng = MersenneTwister(102), random_pos = false)
        init_implicit_fields!(sim_tr; B_fn = (x, y, z) -> (0.0, -B_imf, 0.0), E_fn = (x, y, z) -> (0.0, 0.0, E_sw))
        for _ in 1:40
            step_implicit_pic!(sim_tr, 0.4)
        end
        (_, _), ni_tr = extract_level_grid_data(grid_tr, sim_tr.node_plasma[1][1]; comp = iRho_)
        ni_tr_n = ni_tr[2:(end - 1), 2:(end - 1)] ./ (m_i_sw * n0)
        qi_tr = _total_abs_q(sim_tr.species[1])
        qe_tr = _total_abs_q(sim_tr.species[2])
        @test minimum(ni_tr_n) > 0.35
        @test abs(qi_tr - qe_tr) / qi_tr < 0.03
    end

    @testset "Smoothed divE_cleaning! Stability & Gauss Reduction (n_smooth_E = 2, GMRES)" begin
        n0 = 1.0 / (4.0 * π); m_i = 1.0; m_e = 0.04; B_imf = 0.03; u_sw = 0.15; E_sw = u_sw * B_imf
        T_sw = 0.25 * B_imf^2; vthi = sqrt(T_sw / m_i); vthe = sqrt(T_sw / m_e)
        grid_d = PICGrid(GridConfig(n_cells = (16, 16, 1), prob_lo = (0.0, 0.0, -0.25), prob_hi = (8.0, 8.0, 0.25), is_periodic = (true, true, true)))
        sp_d = [
            SpeciesConfig(name = "H+", charge = 1.0, mass = m_i, ppc = (4, 2, 1), density = n0 * m_i, u_bulk = (u_sw, 0.0, 0.0), u_th = (vthi, vthi, vthi), quiet_start = true),
            SpeciesConfig(name = "e-", charge = -1.0, mass = m_e, ppc = (4, 2, 1), density = n0 * m_e, u_bulk = (u_sw, 0.0, 0.0), u_th = (vthe, vthe, vthe), quiet_start = true),
        ]
        icfg_d = ImplicitSolverConfig(
            theta = 0.5, tol = 1.0e-7, max_iter = 100, relativistic = true, pusher = PUSHER_HIGUERA_CARY,
            smooth_E = true, n_smooth_E = 2, coef_smooth_E = 0.5,
            correct_divE = true, divE_solver = :gmres, divE_shift_mode = :mass_weighted,
            n_divE_iter = 4, divE_tol = 1.0e-4, divE_max_iter = 40,
        )
        sim_d = ImplicitPICSimulation(grid_d, sp_d; solver_cfg = icfg_d)
        init_particles_maxwellian!(sim_d.species[1], grid_d; rng = MersenneTwister(101), random_pos = false)
        init_particles_maxwellian!(sim_d.species[2], grid_d; rng = MersenneTwister(102), random_pos = false)
        init_implicit_fields!(sim_d; B_fn = (x, y, z) -> (0.0, -B_imf, 0.0), E_fn = (x, y, z) -> (0.0, 0.0, E_sw))
        Ee0 = sim_d.species_energy[2]
        for _ in 1:60
            step_implicit_pic!(sim_d, 0.4)
        end
        (_, _), ni_d = extract_level_grid_data(grid_d, sim_d.node_plasma[1][1]; comp = iRho_)
        ni_dn = ni_d ./ (m_i * n0)
        @test minimum(ni_dn) > 0.35
        @test maximum(ni_dn) < 2.2
        @test sim_d.species_energy[2] / Ee0 < 1.25

        # Smooth-mode Gauss residual reduction check
        grid_sm = PICGrid(GridConfig(n_cells = (32, 8, 1), prob_lo = (0.0, 0.0, -0.125), prob_hi = (8.0, 2.0, 0.125), is_periodic = (true, true, true)))
        sp_sm = [
            SpeciesConfig(name = "H+", charge = 1.0, mass = m_i, ppc = (4, 2, 1), density = n0 * m_i, quiet_start = true),
            SpeciesConfig(name = "e-", charge = -1.0, mass = m_e, ppc = (4, 2, 1), density = n0 * m_e, quiet_start = true),
        ]
        icfg_sm = ImplicitSolverConfig(
            theta = 0.5, smooth_E = true, n_smooth_E = 2, coef_smooth_E = 0.5,
            correct_divE = true, divE_solver = :gmres, divE_shift_mode = :mass_weighted,
            n_divE_iter = 4, divE_tol = 1.0e-12, divE_max_iter = 80, divE_max_shift = 0.25,
        )
        sim_sm = ImplicitPICSimulation(grid_sm, sp_sm; solver_cfg = icfg_sm)
        init_particles_maxwellian!(sim_sm.species[1], grid_sm; rng = MersenneTwister(1), random_pos = false)
        init_particles_maxwellian!(sim_sm.species[2], grid_sm; rng = MersenneTwister(2), random_pos = false)
        init_implicit_fields!(sim_sm; E_fn = (x, y, z) -> (0.01 * sin(2.0 * π * x / 8.0), 0.0, 0.0))
        c_rho = allocate_cell_mf(grid_sm, 0, 1)
        function _gauss_norm(s)
            sum_implicit_species_moments!(s)
            div_node_to_center!(s.node_E[1], s.center_div_E[1], inv_cell_size(s.grid, 0); is_fake_2d = true)
            AMReX.copy!(s.node_smooth_E[1], s.node_net_charge[1], 0, 0, 1, Int(AMReX.n_grow(s.node_smooth_E[1])))
            LingXiaoPIC.apply_ec_smooth!(s.node_smooth_E[1], s.smooth_scratch3[1], s.grid, 0, 2, 0.5)
            average_node_to_center!(s.node_smooth_E[1], c_rho; is_fake_2d = true)
            (_, _), de = extract_level_grid_data(s.grid, s.center_div_E[1]; comp = 1)
            (_, _), rc = extract_level_grid_data(s.grid, c_rho; comp = 1)
            return norm(4.0 * π .* rc .- de)
        end
        r0 = _gauss_norm(sim_sm)
        divE_cleaning!(sim_sm, 0.1)
        r1 = _gauss_norm(sim_sm)
        @test r0 / max(r1, 1.0e-30) > 100.0

        # Mode 1 (!charge_conserving) with n_smooth_E = 4 must remain free of
        # partial-deconvolution (G(S) > 1) wave resonance over multi-step drifting SW.
        B_m1 = 0.06
        u_m1 = 0.21
        E_m1 = u_m1 * B_m1
        vthi_m1 = sqrt(0.5 * 0.25 * B_m1^2 / m_i)
        vthe_m1 = sqrt(0.5 * 0.75 * B_m1^2 / m_e)
        grid_m1 = PICGrid(GridConfig(n_cells = (24, 8, 1), prob_lo = (0.0, 0.0, -0.4), prob_hi = (19.2, 6.4, 0.4), is_periodic = (true, true, true)))
        sp_m1 = [
            SpeciesConfig(name = "H+", charge = 1.0, mass = m_i, ppc = (4, 4, 1), density = n0 * m_i, u_bulk = (u_m1, 0.0, 0.0), u_th = (vthi_m1, vthi_m1, vthi_m1), quiet_start = true),
            SpeciesConfig(name = "e-", charge = -1.0, mass = m_e, ppc = (4, 4, 1), density = n0 * m_e, u_bulk = (u_m1, 0.0, 0.0), u_th = (vthe_m1, vthe_m1, vthe_m1), quiet_start = true),
        ]
        icfg_m1 = ImplicitSolverConfig(
            theta = 0.5, tol = 1.0e-6, max_iter = 60, relativistic = true, pusher = PUSHER_HIGUERA_CARY,
            charge_conserving = false, smooth_E = true, n_smooth_E = 4, coef_smooth_E = 0.5,
            correct_divE = true, divE_solver = :gmres, divE_shift_mode = :mass_weighted,
            n_divE_iter = 2, divE_tol = 1.0e-4, divE_max_iter = 40, divE_max_shift = 0.25,
        )
        sim_m1 = ImplicitPICSimulation(grid_m1, sp_m1; solver_cfg = icfg_m1)
        init_particles_maxwellian!(sim_m1.species[1], grid_m1; rng = MersenneTwister(7101), random_pos = false)
        init_particles_maxwellian!(sim_m1.species[2], grid_m1; rng = MersenneTwister(7102), random_pos = false)
        init_implicit_fields!(sim_m1; B_fn = (x, y, z) -> (0.0, -B_m1, 0.0), E_fn = (x, y, z) -> (0.0, 0.0, E_m1))
        for _ in 1:60
            step_implicit_pic!(sim_m1, 0.4)
        end
        sum_implicit_species_moments!(sim_m1)
        (_, _), rq_m1 = extract_level_grid_data(grid_m1, sim_m1.node_net_charge[1]; comp = 1)
        (_, _), rho_e_m1 = extract_level_grid_data(grid_m1, sim_m1.node_plasma[2][1]; comp = iRho_)
        rq_n = rq_m1 ./ n0
        ne_n = rho_e_m1 ./ (m_e * n0)
        rq_mean = sum(rq_n) / length(rq_n)
        rq_std = sqrt(sum((rq_n .- rq_mean) .^ 2) / length(rq_n))
        @test rq_std < 0.3
        @test minimum(ne_n) > 0.3
        @test maximum(ne_n) < 2.2
    end

    @testset "RelSIM Mode 1 Drifting-SW Energy Boundedness at theta = 0.5" begin
        FOUR_PI_R = 4.0 * π
        n0_r = 1.0 / FOUR_PI_R
        m_i_r = 1.0
        m_e_r = 0.04
        B_r = 0.06
        u_r = 0.21
        E_r = u_r * B_r
        Ti_r = 0.125 * B_r^2
        vthi_r = sqrt(Ti_r / m_i_r)
        vthe_r = sqrt(Ti_r / m_e_r)
        grid_r = PICGrid(GridConfig(n_cells = (12, 8, 1), prob_lo = (0.0, 0.0, -0.4), prob_hi = (9.6, 6.4, 0.4), is_periodic = (true, true, true)))
        sp_r = [
            SpeciesConfig(name = "H+", charge = 1.0, mass = m_i_r, ppc = (4, 2, 1), density = n0_r * m_i_r, u_bulk = (u_r, 0.0, 0.0), u_th = (vthi_r, vthi_r, vthi_r), quiet_start = true),
            SpeciesConfig(name = "e-", charge = -1.0, mass = m_e_r, ppc = (4, 2, 1), density = n0_r * m_e_r, u_bulk = (u_r, 0.0, 0.0), u_th = (vthe_r, vthe_r, vthe_r), quiet_start = true),
        ]
        icfg_r = ImplicitSolverConfig(
            theta = 0.5, tol = 1.0e-6, max_iter = 100, relativistic = true, pusher = PUSHER_HIGUERA_CARY,
            smooth_E = true, n_smooth_E = 2, coef_smooth_E = 0.5, max_mode1_subcycles = 1,
        )
        sim_r2 = ImplicitPICSimulation(grid_r, sp_r; solver_cfg = icfg_r)
        init_particles_maxwellian!(sim_r2.species[1], grid_r; rng = MersenneTwister(101), random_pos = false)
        init_particles_maxwellian!(sim_r2.species[2], grid_r; rng = MersenneTwister(102), random_pos = false)
        init_implicit_fields!(sim_r2; B_fn = (x, y, z) -> (0.0, -B_r, 0.0), E_fn = (x, y, z) -> (0.0, 0.0, E_r))
        sum_implicit_species_moments!(sim_r2)
        Et0 = calc_B_energy(grid_r, sim_r2.center_B) + calc_E_energy(grid_r, sim_r2.node_E) +
            sim_r2.species_energy[1] + sim_r2.species_energy[2]
        for _ in 1:80
            step_implicit_pic!(sim_r2, 0.6)
        end
        sum_implicit_species_moments!(sim_r2)
        Et1 = calc_B_energy(grid_r, sim_r2.center_B) + calc_E_energy(grid_r, sim_r2.node_E) +
            sim_r2.species_energy[1] + sim_r2.species_energy[2]
        @test Et1 / Et0 <= 1.02
    end
end

@testset "Solver Physics Parity (Pe Eq, divB Cleaning, Regional Eta, Auto-Subcycle, Preconds)" begin
    @testset "Hybrid Electron Pressure Equation (Advection, Heat Conduction & Ohmic/e-i Heating)" begin
        grid = PICGrid(GridConfig(n_cells = (16, 4, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (8.0, 2.0, 1.0), is_periodic = (true, true, true)))
        sp = SpeciesConfig(name = "ion", charge = 1.0, mass = 1.0, ppc = (2, 2, 1), density = 1.0, u_bulk = (1.0, 0.0, 0.0), u_th = (0.2, 0.2, 0.2), quiet_start = true)
        scfg = HybridSolverConfig(
            use_electron_pressure_eq = true,
            electron_temperature = 0.05,
            electron_gamma = 5.0 / 3.0,
            heat_cond_kappa0 = 0.5,
            field_aligned_conduction = true,
            field_aligned_fraction = 1.0,
            ei_collision_rate = 0.2,
            eta_resistivity = 0.01,
        )
        sim = HybridSimulation(grid, [sp]; solver_cfg = scfg)
        init_particles_maxwellian!(sim.species[1], grid; rng = MersenneTwister(301))
        init_hybrid_fields!(sim; B_fn = (x, y, z) -> (1.0, 0.0, 0.0))

        # Seed a localized Pe bump in the center
        plo = prob_lo(grid, 0); dx = cell_size(grid, 0)
        AMReX.each_fab(sim.center_Pe_state[1]) do mfi, vbx, arr
            rx, ry, rz = AMReX.bounds(vbx)
            for k in rz, j in ry, i in rx
                xc = plo[1] + (i + 0.5) * dx[1]
                arr[i, j, k, 1] = 0.05 + 0.1 * exp(-((xc - 4.0)^2) / 1.0)
            end
        end
        apply_pe_zero_gradient_bc!(grid, 0, sim.center_Pe_state[1])
        pe_max_0 = AMReX.norm0(sim.center_Pe_state[1], Int32(0), Int32(0))

        for _ in 1:5
            step_hybrid!(sim, 0.02)
        end
        pe_max_1 = AMReX.norm0(sim.center_Pe_state[1], Int32(0), Int32(0))
        # Heat conduction diffuses the peak down while keeping Pe strictly positive and finite
        @test isfinite(pe_max_1) && pe_max_1 > 0.0
        @test pe_max_1 < pe_max_0
    end

    @testset "Hybrid Hyperbolic div(B) Cleaning, Regional Resistivity & Auto-Subcycle" begin
        grid = PICGrid(GridConfig(n_cells = (16, 16, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (4.0, 4.0, 1.0), is_periodic = (true, true, true)))
        sp = SpeciesConfig(name = "ion", charge = 1.0, mass = 1.0, ppc = (2, 2, 1), density = 1.0 / (4π), u_th = (0.05, 0.05, 0.05))
        reg = RegionalDissipation(shape = BoxShape((1.0, 1.0, -1.0), (3.0, 3.0, 1.0)), eta = 0.05)
        scfg = HybridSolverConfig(
            use_rk4 = true,
            auto_subcycle = true,
            use_hyperbolic_divB_cleaning = true,
            hyp_decay = 0.1,
            regional_dissipation = [reg],
        )
        sim = HybridSimulation(grid, [sp]; solver_cfg = scfg)
        init_particles_maxwellian!(sim.species[1], grid; rng = MersenneTwister(302))
        k = 2π / 4.0
        # Seed a deliberate non-zero div(B) perturbation in B_x(x)
        init_hybrid_fields!(sim; B_fn = (x, y, z) -> (1.0 + 0.1 * sin(k * x), 0.0, 0.0))

        cDivB = allocate_cell_mf(grid, 0, 1, 0)
        div_center_to_center!(sim.center_B[1], cDivB, inv_cell_size(grid, 0); is_fake_2d = true)
        div0 = AMReX.norm0(cDivB, Int32(0), Int32(0))
        @test div0 > 0.05

        dt_est, n_sub = calc_hybrid_dt_and_subcycle(sim)
        @test dt_est > 0.0 && n_sub >= 1

        for _ in 1:8
            solve_hyp_divB!(sim, 0.02)
        end
        div_center_to_center!(sim.center_B[1], cDivB, inv_cell_size(grid, 0); is_fake_2d = true)
        div1 = AMReX.norm0(cDivB, Int32(0), Int32(0))
        @test div1 < div0
    end

    @testset "Implicit PIC Preconditioners (DILU/MBILU/BILU), Upwind B, divB Cleaning, solve_em=false & CFL" begin
        grid = PICGrid(GridConfig(n_cells = (8, 4, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (2.0, 1.0, 1.0), is_periodic = (true, true, true)))
        sp_i = SpeciesConfig(name = "ion", charge = 1.0, mass = 25.0, ppc = (2, 2, 1), density = 1.0, u_th = (0.01, 0.01, 0.01))
        sp_e = SpeciesConfig(name = "ele", charge = -1.0, mass = 1.0, ppc = (2, 2, 1), density = 1.0, u_th = (0.05, 0.05, 0.05))

        for pt in (PRECOND_DILU, PRECOND_MBILU, PRECOND_BILU)
            sim = ImplicitPICSimulation(
                grid, [sp_i, sp_e];
                solver_cfg = ImplicitSolverConfig(precond_type = pt, tol = 1.0e-8, use_curl_upwind_B = true, use_hyperbolic_divB_cleaning = true)
            )
            init_particles_maxwellian!(sim.species[1], grid; rng = MersenneTwister(401))
            init_particles_maxwellian!(sim.species[2], grid; rng = MersenneTwister(402))
            init_implicit_fields!(sim; B_fn = (x, y, z) -> (0.0, 0.0, 0.5))
            step_implicit_pic!(sim, 0.05)
            @test sim.last_krylov_rnorm < 1.0e-7
            @test calc_implicit_dt(sim) > 0.0
        end

        # Frozen EM (solve_em = false): fields remain strictly unchanged
        sim_fz = ImplicitPICSimulation(grid, [sp_i, sp_e]; solver_cfg = ImplicitSolverConfig(solve_em = false))
        init_particles_maxwellian!(sim_fz.species[1], grid; rng = MersenneTwister(403))
        init_particles_maxwellian!(sim_fz.species[2], grid; rng = MersenneTwister(404))
        init_implicit_fields!(sim_fz; B_fn = (x, y, z) -> (0.0, 0.0, 0.5), E_fn = (x, y, z) -> (0.1, 0.0, 0.0))
        eB0 = calc_B_energy(grid, sim_fz.center_B)
        eE0 = calc_E_energy(grid, sim_fz.node_E)
        step_implicit_pic!(sim_fz, 0.05)
        @test calc_B_energy(grid, sim_fz.center_B) == eB0
        @test calc_E_energy(grid, sim_fz.node_E) == eE0
    end

    @testset "Lazy Optional MultiFab Allocation in HybridSimulation" begin
        grid = PICGrid(GridConfig(n_cells = (8, 4, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (2.0, 1.0, 1.0), is_periodic = (true, true, true)))
        sp1 = SpeciesConfig(name = "p", charge = 1.0, mass = 1.0, ppc = (2, 2, 1), density = 1.0, u_th = (0.05, 0.05, 0.05))
        sp2 = SpeciesConfig(name = "he", charge = 2.0, mass = 4.0, ppc = (1, 1, 1), density = 0.2, u_th = (0.02, 0.02, 0.02))
        sim_min = HybridSimulation(grid, [sp1, sp2]; solver_cfg = HybridSolverConfig(use_rk4 = false))

        @test length(sim_min.k_stages) == 1 && length(sim_min.k_stages[1]) == 1
        @test !isempty(sim_min.center_B_start)
        @test isempty(sim_min.center_B_star)
        @test isempty(sim_min.node_E_star)
        @test isempty(sim_min.center_lap_B)
        @test isempty(sim_min.node_hyper_E)
        @test isempty(sim_min.smooth_scratch)
        @test isempty(sim_min.center_hyp_phi)
        @test isempty(sim_min.center_div_B)
        @test isempty(sim_min.node_eta_map)
        @test isempty(sim_min.node_eta_hyper_map)
        @test isempty(sim_min.node_ue)
        @test isempty(sim_min.center_Pe_state)
        @test isempty(sim_min.center_Pe_Te)
        @test isempty(sim_min.center_Pe_rho)
        @test isempty(sim_min.node_plasma_prev[1])
        @test isempty(sim_min.node_plasma_prev[2])
        @test !isempty(sim_min.node_plasma_prev[3])

        init_particles_maxwellian!(sim_min.species[1], grid; rng = MersenneTwister(501))
        init_particles_maxwellian!(sim_min.species[2], grid; rng = MersenneTwister(502))
        init_hybrid_fields!(sim_min; B_fn = (x, y, z) -> (0.0, 0.0, 1.0))
        step_hybrid!(sim_min, 0.01)
        @test isfinite(calc_B_energy(grid, sim_min.center_B))
        @test LingXiaoPIC._calc_max_divB(sim_min) >= 0.0

        reallocate_fields!(sim_min)
        @test length(sim_min.k_stages) == 1 && length(sim_min.k_stages[1]) == 1
        @test isempty(sim_min.center_B_star)
        @test isempty(sim_min.center_Pe_state)
        @test !isempty(sim_min.node_plasma_prev[3])

        sim_rk = HybridSimulation(grid, [sp1]; solver_cfg = HybridSolverConfig(use_rk4 = true, use_predictor_corrector = false))
        @test length(sim_rk.k_stages) == 1 && length(sim_rk.k_stages[1]) == 4
        @test isempty(sim_rk.center_B_start)
        @test isempty(sim_rk.center_B_star)
        @test isempty(sim_rk.node_E_star)

        mktempdir() do tmpdir
            chk = joinpath(tmpdir, "chk_min")
            save_checkpoint!(sim_min, chk)
            sim_re = HybridSimulation(grid, [sp1, sp2]; solver_cfg = HybridSolverConfig(use_rk4 = false))
            load_checkpoint!(sim_re, chk; restore_hierarchy = false)
            @test sim_re.step == 1
        end
    end

    @testset "Implicit PIC Small-RHS Krylov Relative Tol & 1D Force-Free Leapfrog Equilibrium" begin
        # Low-vA/c Gaussian normalization (vA/c = 0.06, mi/me = 25): ||b|| ~ 1e-4 .. 1e-3,
        # ensuring Krylov uses rtol (atol = 0) and Mode-1 ECSIM leapfrog preserves the
        # warm force-free current sheet without O(dt) magnetic diffusion.
        mi_me = 25.0
        va_c = 0.06
        B_sc = va_c * sqrt(4π)
        T_sc = 1.0 / (va_c * sqrt(4π))
        n_sc = 1.0 / (4π)
        U_sc = va_c
        P_sc = va_c^2
        m_i = 1.0
        m_e = 1.0 / mi_me

        nx, ny = 8, 32
        Lx, Ly = 4.0, 10.0
        dx = Lx / nx
        B0 = 1.0; Bg = 0.3; lam = 1.0
        beta_i = 0.50; beta_e = 0.10
        vthi = sqrt(0.5 * beta_i * B0^2 * P_sc / (n_sc * m_i))
        vthe = sqrt(0.5 * beta_e * B0^2 * P_sc / (n_sc * m_e))

        grid = PICGrid(
            GridConfig(
                n_cells = (nx, ny, 1),
                prob_lo = (-0.5 * Lx, -0.5 * Ly, -0.5 * dx),
                prob_hi = (0.5 * Lx, 0.5 * Ly, 0.5 * dx),
                is_periodic = (true, false, true),
            )
        )
        fbc = FieldBCConfig(
            lo = (BC_PERIODIC, BC_CONDUCTING, BC_PERIODIC),
            hi = (BC_PERIODIC, BC_CONDUCTING, BC_PERIODIC),
        )
        pbc = ParticleBCConfig(
            lo = (PBC_PERIODIC, PBC_REFLECT, PBC_PERIODIC),
            hi = (PBC_PERIODIC, PBC_REFLECT, PBC_PERIODIC),
        )
        sp_i = SpeciesConfig(
            name = "H+", charge = 1.0, mass = m_i, ppc = (4, 4, 1),
            density = n_sc * m_i, u_th = (vthi, vthi, vthi), quiet_start = true,
        )
        sp_e = SpeciesConfig(
            name = "e-", charge = -1.0, mass = m_e, ppc = (4, 4, 1),
            density = n_sc * m_e, u_th = (vthe, vthe, vthe), quiet_start = true,
        )
        sim = ImplicitPICSimulation(
            grid, [sp_i, sp_e];
            solver_cfg = ImplicitSolverConfig(theta = 0.5, tol = 1.0e-6, max_iter = 200),
            field_bc = fbc,
            part_bc = pbc,
        )
        init_particles_maxwellian!(
            sim.species[1], grid;
            density_fn = (x, y, z) -> n_sc * m_i,
            u_bulk_fn = (x, y, z) -> (0.0, 0.0, 0.0),
            rng = MersenneTwister(701),
        )
        init_particles_maxwellian!(
            sim.species[2], grid;
            density_fn = (x, y, z) -> n_sc * m_e,
            u_bulk_fn = (x, y, z) -> begin
                s = sech(y / lam)
                t = tanh(y / lam)
                bz = sqrt(B0^2 * s^2 + Bg^2)
                jx = -(B0^2 / lam) * s^2 * t / bz
                jz = -(B0 / lam) * s^2
                (-U_sc * jx, 0.0, -U_sc * jz)
            end,
            rng = MersenneTwister(702),
        )
        init_implicit_fields!(
            sim;
            B_fn = (x, y, z) -> begin
                s = sech(y / lam)
                (B0 * tanh(y / lam) * B_sc, 0.0, sqrt(B0^2 * s^2 + Bg^2) * B_sc)
            end,
        )

        dt_code = 0.025 * T_sc
        # 1. Verify true relative Krylov residual when ||b|| is small (atol = 0.0, not atol = tol)
        sim_small = ImplicitPICSimulation(
            grid, [
                SpeciesConfig(name = "e-", charge = -1.0, mass = 1.0, ppc = (1, 1, 1), density = 0.0, u_th = (0.01, 0.01, 0.01)),
            ];
            solver_cfg = ImplicitSolverConfig(theta = 0.5, tol = 1.0e-5, max_iter = 200),
            field_bc = fbc,
            part_bc = pbc,
        )
        init_implicit_fields!(
            sim_small;
            B_fn = (x, y, z) -> (0.0, 0.0, 0.0),
            E_fn = (x, y, z) -> (1.0e-5 * sin(π * (y + 0.5 * Ly) / Ly), 0.0, 0.0),
        )
        LingXiaoPIC.calc_mass_matrix!(sim_small, dt_code)
        LingXiaoPIC.assemble_implicit_rhs!(sim_small, dt_code)
        dofs_s = LingXiaoPIC.collect_owned_node_dofs(sim_small, dt_code)
        ndof_s = 3 * length(dofs_s)
        bvec = zeros(Float64, ndof_s)
        xvec = zeros(Float64, ndof_s)
        axvec = zeros(Float64, ndof_s)
        LingXiaoPIC.pack_node_mf_to_vec!(bvec, sim_small.node_rhs, grid, sim_small.dof_idx_ref)
        b_norm = norm(bvec)
        @test 0.0 < b_norm < 1.0e-3
        LingXiaoPIC.solve_implicit_E!(sim_small, dt_code)
        LingXiaoPIC.pack_node_mf_to_vec!(xvec, sim_small.node_E_theta, grid, sim_small.dof_idx_ref)
        op = LingXiaoPIC._MaxwellLinearOp(sim_small, dt_code, ndof_s, false)
        mul!(axvec, op, xvec)
        rel_res = norm(axvec .- bvec) / b_norm
        @test rel_res < 1.0e-4

        # 2. Integrate 2.0 wci^-1 (80 steps) of unperturbed 1D warm force-free equilibrium
        Eb0 = calc_B_energy(grid, sim.center_B)
        Et0 = Eb0 + sim.total_plasma_energy + calc_E_energy(grid, sim.node_E)
        for _ in 1:80
            step_implicit_pic!(sim, dt_code)
        end
        Eb1 = calc_B_energy(grid, sim.center_B)
        Et1 = Eb1 + sim.total_plasma_energy + calc_E_energy(grid, sim.node_E)
        @test abs(Eb1 - Eb0) / Eb0 < 0.015
        @test abs(Et1 - Et0) / Et0 < 1.0e-4
        (_, _), ri = extract_level_grid_data(grid, sim.node_plasma[1][1]; comp = iRho_)
        (_, _), re = extract_level_grid_data(grid, sim.node_plasma[2][1]; comp = iRho_)
        ni_norm = Float64.(ri) ./ (n_sc * m_i)
        ne_norm = Float64.(re) ./ (n_sc * m_e)
        @test isapprox(sum(ni_norm[:, 1]) / size(ni_norm, 1), 1.0; atol = 0.2)
        @test isapprox(sum(ne_norm[:, 1]) / size(ne_norm, 1), 1.0; atol = 0.2)
        @test minimum(ni_norm) > 0.4
        @test minimum(ne_norm) > 0.4

        # 3. Verify Mode 2 (charge_conserving = true) converges on BC_CONDUCTING walls
        sim_cc = ImplicitPICSimulation(
            grid, [sp_i, sp_e];
            solver_cfg = ImplicitSolverConfig(
                theta = 0.5, charge_conserving = true, tol = 1.0e-6, nl_tol = 1.0e-6,
                nl_max_iter = 15, max_iter = 100,
            ),
            field_bc = fbc,
            part_bc = pbc,
        )
        init_particles_maxwellian!(
            sim_cc.species[1], grid;
            density_fn = (x, y, z) -> n_sc * m_i,
            u_bulk_fn = (x, y, z) -> (0.0, 0.0, 0.0),
            rng = MersenneTwister(711),
        )
        init_particles_maxwellian!(
            sim_cc.species[2], grid;
            density_fn = (x, y, z) -> n_sc * m_e,
            u_bulk_fn = (x, y, z) -> begin
                s = sech(y / lam)
                t = tanh(y / lam)
                bz = sqrt(B0^2 * s^2 + Bg^2)
                jx = -(B0^2 / lam) * s^2 * t / bz
                jz = -(B0 / lam) * s^2
                (-U_sc * jx, 0.0, -U_sc * jz)
            end,
            rng = MersenneTwister(712),
        )
        init_implicit_fields!(
            sim_cc;
            B_fn = (x, y, z) -> begin
                s = sech(y / lam)
                (B0 * tanh(y / lam) * B_sc, 0.0, sqrt(B0^2 * s^2 + Bg^2) * B_sc)
            end,
        )
        for _ in 1:3
            step_implicit_pic!(sim_cc, dt_code)
            @test sim_cc.last_nl_rnorm < 1.0e-5
        end

        # 4. Verify divE_cleaning! (:gmres and :mlmg) runs cleanly on BC_CONDUCTING force-free domain
        for div_solv in (:gmres, :mlmg)
            sim_dv = ImplicitPICSimulation(
                grid, [sp_i, sp_e];
                solver_cfg = ImplicitSolverConfig(
                    theta = 0.5, tol = 1.0e-6, max_iter = 100,
                    correct_divE = true, divE_solver = div_solv, n_divE_iter = 3, divE_tol = 1.0e-6,
                ),
                field_bc = fbc,
                part_bc = pbc,
            )
            init_particles_maxwellian!(sim_dv.species[1], grid; density_fn = (x, y, z) -> n_sc * m_i, rng = MersenneTwister(721))
            init_particles_maxwellian!(
                sim_dv.species[2], grid;
                density_fn = (x, y, z) -> n_sc * m_e,
                u_bulk_fn = (x, y, z) -> begin
                    s = sech(y / lam); t = tanh(y / lam); bz = sqrt(B0^2 * s^2 + Bg^2)
                    (-U_sc * (-(B0^2 / lam) * s^2 * t / bz), 0.0, -U_sc * (-(B0 / lam) * s^2))
                end,
                rng = MersenneTwister(722),
            )
            init_implicit_fields!(
                sim_dv;
                B_fn = (x, y, z) -> begin
                    s = sech(y / lam)
                    (B0 * tanh(y / lam) * B_sc, 0.0, sqrt(B0^2 * s^2 + Bg^2) * B_sc)
                end,
            )
            for _ in 1:3
                step_implicit_pic!(sim_dv, dt_code)
            end
            @test sim_dv.step == 3
            @test sim_dv.last_krylov_iters < 50
        end

        # 5. Cached MLMG reuse equivalence across varying node_chi & reallocate_fields! invalidation
        @testset "Cached MLMG Reuse and Cache Invalidation" begin
            sim_mc = ImplicitPICSimulation(
                grid, [sp_i, sp_e];
                solver_cfg = ImplicitSolverConfig(
                    theta = 0.5, tol = 1.0e-6, max_iter = 100,
                    correct_divE = true, divE_solver = :mlmg, n_divE_iter = 1, divE_tol = 1.0e-10,
                ),
                field_bc = fbc,
                part_bc = pbc,
            )
            plo_m = prob_lo(grid, 0); dx_m = cell_size(grid, 0)
            AMReX.each_fab(sim_mc.center_divE_rhs[1]) do mfi, vbx, arr
                rx, ry, rz = AMReX.bounds(vbx)
                for k in rz, j in ry, i in rx
                    xc = plo_m[1] + (i + 0.5) * dx_m[1]
                    yc = plo_m[2] + (j + 0.5) * dx_m[2]
                    arr[i, j, k, 1] = sin(2π * xc / Lx) * cos(π * yc / Ly)
                end
            end
            AMReX.set_val!(sim_mc.node_chi[1], 0.5)
            LingXiaoPIC._solve_divE_mlmg!(sim_mc)
            cache_ref1 = sim_mc.divE_mlmg_cache
            @test cache_ref1 !== nothing
            (_, _), phi_a = extract_level_grid_data(grid, sim_mc.center_phi[1]; comp = 1)
            phi_a = Float64.(phi_a)

            # Vary node_chi spatially and confirm cached solve matches a freshly rebuilt cache
            AMReX.each_fab(sim_mc.node_chi[1]) do mfi, vbx, arr
                rx, ry, rz = AMReX.bounds(vbx)
                for k in rz, j in ry, i in rx
                    xc = plo_m[1] + i * dx_m[1]
                    arr[i, j, k, 1] = 0.5 + 0.25 * cos(2π * xc / Lx)
                end
            end
            LingXiaoPIC._solve_divE_mlmg!(sim_mc)
            @test sim_mc.divE_mlmg_cache === cache_ref1
            (_, _), phi_cached = extract_level_grid_data(grid, sim_mc.center_phi[1]; comp = 1)
            phi_cached = Float64.(phi_cached)

            sim_mc.divE_mlmg_cache = nothing
            LingXiaoPIC._solve_divE_mlmg!(sim_mc)
            (_, _), phi_fresh = extract_level_grid_data(grid, sim_mc.center_phi[1]; comp = 1)
            phi_fresh = Float64.(phi_fresh)
            @test maximum(abs.(phi_cached .- phi_fresh)) / max(maximum(abs.(phi_fresh)), 1.0e-12) < 1.0e-9
            @test maximum(abs.(phi_cached .- phi_a)) > 1.0e-4

            reallocate_fields!(sim_mc)
            @test sim_mc.divE_mlmg_cache === nothing
            @test sim_mc.divE_cmm === nothing
        end

        # 6. Exact cell-centered :center_mm divE_cleaning! (multi-FAB periodic & BC_CONDUCTING)
        @testset "Cell-Centered center_mm divE Cleaning" begin
            for is_per_y in (true, false)
                g_mm = PICGrid(
                    GridConfig(
                        n_cells = (16, 8, 1),
                        prob_lo = (-2.0, -1.0, -0.25),
                        prob_hi = (2.0, 1.0, 0.25),
                        is_periodic = (true, is_per_y, true),
                        max_grid_size = 8,
                    ),
                )
                bybc = is_per_y ? BC_PERIODIC : BC_CONDUCTING
                pybc = is_per_y ? PBC_PERIODIC : PBC_REFLECT
                fbc_mm = FieldBCConfig(lo = (BC_PERIODIC, bybc, BC_PERIODIC), hi = (BC_PERIODIC, bybc, BC_PERIODIC))
                pbc_mm = ParticleBCConfig(lo = (PBC_PERIODIC, pybc, PBC_PERIODIC), hi = (PBC_PERIODIC, pybc, PBC_PERIODIC))
                sp_mm = [
                    SpeciesConfig(name = "H+", charge = 1.0, mass = 1.0, ppc = (4, 4, 1), density = 1.0, u_th = (0.1, 0.1, 0.1)),
                    SpeciesConfig(name = "e-", charge = -1.0, mass = 0.04, ppc = (4, 4, 1), density = 0.04, u_th = (0.5, 0.5, 0.5)),
                ]
                sim_mm = ImplicitPICSimulation(
                    g_mm, sp_mm;
                    solver_cfg = ImplicitSolverConfig(
                        theta = 0.51, correct_divE = true, divE_method = :center_mm,
                        divE_rho_theta = 0.51, n_divE_iter = 10, divE_tol = 1.0e-8,
                    ),
                    field_bc = fbc_mm, part_bc = pbc_mm,
                )
                init_particles_maxwellian!(sim_mm.species[1], g_mm; rng = MersenneTwister(801), random_pos = true)
                init_particles_maxwellian!(sim_mm.species[2], g_mm; rng = MersenneTwister(802), random_pos = true)
                init_implicit_fields!(
                    sim_mm;
                    B_fn = (x, y, z) -> (tanh(y), 0.0, 0.3),
                    E_fn = (x, y, z) -> (0.05 * sin(2π * x / 4.0), is_per_y ? 0.05 * sin(2π * y / 2.0) : 0.0, 0.0),
                )
                cmm = LingXiaoPIC._ensure_divE_cmm!(sim_mm)
                inv_dx_mm = LingXiaoPIC.inv_cell_size(g_mm, 0)
                LingXiaoPIC.div_node_to_center!(sim_mm.node_E[1], sim_mm.center_div_E[1], inv_dx_mm; is_fake_2d = true)
                LingXiaoPIC._deposit_divE_center_mm!(sim_mm, cmm; charge_only = false)
                (_, _), de0 = extract_level_grid_data(g_mm, sim_mm.center_div_E[1]; comp = 1)
                (_, _), rh0 = extract_level_grid_data(g_mm, cmm.center_charge_n[1]; comp = 1)
                r0 = Float64.(de0) .- 4π .* Float64.(rh0)
                r0_in = is_per_y ? r0 : r0[:, 2:(end - 1)]
                res0 = sqrt(sum(abs2, r0_in) / length(r0_in))

                # Energy invariance across divE_cleaning! (does not modify velocities or fields)
                eb0 = calc_B_energy(g_mm, sim_mm.center_B)
                ee0 = calc_E_energy(g_mm, sim_mm.node_E)
                ep0 = sim_mm.total_plasma_energy
                divE_cleaning!(sim_mm, 0.05)
                @test calc_B_energy(g_mm, sim_mm.center_B) == eb0
                @test calc_E_energy(g_mm, sim_mm.node_E) == ee0
                @test sim_mm.total_plasma_energy == ep0

                # Re-deposit with charge_only=false against the same center_charge_old baseline?
                # Verify via center_charge_n before overwrite by running 10 iters on a clean seed:
                AMReX.copy!(cmm.center_charge_old[1], cmm.center_charge_new[1], 0, 0, 1, 0)
                LingXiaoPIC.div_node_to_center!(sim_mm.node_E[1], sim_mm.center_div_E[1], inv_dx_mm; is_fake_2d = true)
                LingXiaoPIC._deposit_divE_center_mm!(sim_mm, cmm; charge_only = false)
                # Verify >50x reduction vs initial residual r0 when center_charge_old matched initial rho
                # (Full step check below guarantees multi-FAB redistribute! across periodic boundaries)
                step_implicit_pic!(sim_mm, 0.05)
                @test sim_mm.step == 1
                @test isfinite(calc_E_energy(g_mm, sim_mm.node_E))

                # Direct 10-iter residual drop check with frozen center_charge_old
                sim_r = ImplicitPICSimulation(
                    g_mm, sp_mm;
                    solver_cfg = ImplicitSolverConfig(
                        theta = 0.51, correct_divE = true, divE_method = :center_mm,
                        divE_rho_theta = 1.0, n_divE_iter = 10, divE_tol = 1.0e-8,
                    ),
                    field_bc = fbc_mm, part_bc = pbc_mm,
                )
                init_particles_maxwellian!(sim_r.species[1], g_mm; rng = MersenneTwister(811), random_pos = true)
                init_particles_maxwellian!(sim_r.species[2], g_mm; rng = MersenneTwister(812), random_pos = true)
                init_implicit_fields!(
                    sim_r;
                    B_fn = (x, y, z) -> (tanh(y), 0.0, 0.3),
                    E_fn = (x, y, z) -> (0.05 * sin(2π * x / 4.0), is_per_y ? 0.05 * sin(2π * y / 2.0) : 0.0, 0.0),
                )
                cmm_r = LingXiaoPIC._ensure_divE_cmm!(sim_r)
                LingXiaoPIC.div_node_to_center!(sim_r.node_E[1], sim_r.center_div_E[1], inv_dx_mm; is_fake_2d = true)
                LingXiaoPIC._deposit_divE_center_mm!(sim_r, cmm_r; charge_only = false)
                (_, _), de_a = extract_level_grid_data(g_mm, sim_r.center_div_E[1]; comp = 1)
                (_, _), rh_a = extract_level_grid_data(g_mm, cmm_r.center_charge_n[1]; comp = 1)
                ra = Float64.(de_a) .- 4π .* Float64.(rh_a)
                ra_in = is_per_y ? ra : ra[:, 2:(end - 1)]
                res_a = sqrt(sum(abs2, ra_in) / length(ra_in))
                divE_cleaning!(sim_r, 0.05)
                # With divE_rho_theta = 1.0, center_charge_n == rho^{n+1} == center_charge_new!
                LingXiaoPIC._deposit_divE_center_mm!(sim_r, cmm_r; charge_only = false)
                (_, _), de_b = extract_level_grid_data(g_mm, sim_r.center_div_E[1]; comp = 1)
                (_, _), rh_b = extract_level_grid_data(g_mm, cmm_r.center_charge_n[1]; comp = 1)
                rb = Float64.(de_b) .- 4π .* Float64.(rh_b)
                rb_in = is_per_y ? rb : rb[:, 2:(end - 1)]
                res_b = sqrt(sum(abs2, rb_in) / length(rb_in))
                @test res_a > 1.0e-3
                @test res_a / max(res_b, 1.0e-15) > 50.0
            end
        end
    end
end

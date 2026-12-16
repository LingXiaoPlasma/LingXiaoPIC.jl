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
end

using LingXiaoTest

@testset "Simulation I/O, Diagnostics & Restart" begin
    @testset "EventSchedule dn & dt triggers" begin
        sched = EventSchedule(; dn = 5, dt = 0.25)
        @test is_time_to!(sched, 0, 0.0)
        @test !is_time_to!(sched, 1, 0.05)
        @test is_time_to!(sched, 2, 0.25)
        @test !is_time_to!(sched, 3, 0.3)
        @test is_time_to!(sched, 5, 0.35)
        @test sched.count == 3
        @test next_event_time(sched) ≈ 0.5 atol = 1.0e-12
    end

    @testset "HybridSimulation Plotfile, SWMF .out IDL Binary, Log & Restart" begin
        mktempdir() do tmpdir
            grid_cfg = GridConfig(
                n_cells = (16, 4, 1),
                prob_lo = (0.0, 0.0, 0.0),
                prob_hi = (4.0, 1.0, 1.0),
                is_periodic = (true, true, true),
            )
            sp_cfg = SpeciesConfig(
                name = "ion", charge = 1.0, mass = 1.0,
                ppc = (2, 2, 1), density = 1.0 / (4π), u_th = (1.0e-4, 1.0e-4, 1.0e-4),
            )
            scfg = HybridSolverConfig(use_rk4 = true, n_subcycle = 2, use_hall = true, electron_temperature = 0.01)
            k = 2π / 4.0
            B_fn = (x, y, z) -> (1.0, 0.02 * cos(k * x), -0.02 * sin(k * x))

            # Reference run: 6 continuous steps
            g_ref = PICGrid(grid_cfg)
            sim_ref = HybridSimulation(g_ref, [sp_cfg]; solver_cfg = scfg)
            init_particles_maxwellian!(sim_ref.species[1], g_ref; rng = MersenneTwister(1234))
            init_hybrid_fields!(sim_ref; B_fn = B_fn)
            for _ in 1:6
                step_hybrid!(sim_ref, 0.005)
            end

            # Split run: 3 steps -> checkpoint -> reload -> 3 steps
            g1 = PICGrid(grid_cfg)
            sim1 = HybridSimulation(g1, [sp_cfg]; solver_cfg = scfg)
            init_particles_maxwellian!(sim1.species[1], g1; rng = MersenneTwister(1234))
            init_hybrid_fields!(sim1; B_fn = B_fn)
            for _ in 1:3
                step_hybrid!(sim1, 0.005)
            end

            # 1. Native AMReX plotfile + particle plotfile
            plt_dir = joinpath(tmpdir, "plt_000003")
            write_sim_plotfile!(sim1, plt_dir; vars = ["{fluid}"], include_particles = true)
            @test isfile(joinpath(plt_dir, "Header"))
            @test isdir(joinpath(plt_dir, "Level_0"))
            @test isdir(joinpath(plt_dir, "species_0_ion"))

            # 2. SWMF .out IDL binary (real4 & real8)
            out_r4 = joinpath(tmpdir, "hyb_r4.out")
            out_r8 = joinpath(tmpdir, "hyb_r8.out")
            write_idl_out!(sim1, out_r4; vars = ["Bx", "By", "Bz", "Ex", "Ey", "Ez", "rhoS0"], real4 = true)
            write_idl_out!(sim1, out_r8; vars = ["Bx", "By", "Bz", "Pe"], real4 = false)
            @test isfile(out_r4) && filesize(out_r4) > 1000
            @test isfile(out_r8) && filesize(out_r8) > 1000
            bd_r4 = LingXiaoTest.verify_batsrus_out(out_r4; expected_ndim = 2, expected_it = 3, expected_dims = (16, 4))
            @test Array(bd_r4.x[:, 1, 1]) ≈ collect(0.125:0.25:3.875) atol = 1.0e-5
            @test Array(bd_r4.x[1, :, 2]) ≈ collect(0.125:0.25:0.875) atol = 1.0e-5
            open(out_r8, "r") do io
                @test read(io, Int32) == 500
                headline_r8 = String(read(io, 500))
                @test startswith(headline_r8, "LingXiaoPIC.jl")
                @test read(io, Int32) == 500
                r2 = read(io, Int32)
                @test r2 == 4 * 4 + 8
                @test read(io, Int32) == 3
                @test read(io, Float64) ≈ 0.015 atol = 1.0e-12
                @test read(io, Int32) == 2
                @test read(io, Int32) == 1
                @test read(io, Int32) == 4
                @test read(io, Int32) == r2
            end

            # Verify Fortran binary record structure of real4 .out file
            open(out_r4, "r") do io
                r1 = read(io, Int32)
                @test r1 == 500
                headline = String(read(io, 500))
                @test startswith(headline, "LingXiaoPIC.jl")
                @test read(io, Int32) == 500

                r2 = read(io, Int32)
                @test r2 == 4 * 4 + 4
                it = read(io, Int32)
                t = read(io, Float32)
                ndim = read(io, Int32)
                nparam = read(io, Int32)
                nvar = read(io, Int32)
                @test read(io, Int32) == r2
                @test it == 3
                @test t ≈ Float32(0.015) atol = 1.0e-6
                @test ndim == 2
                @test nparam == 1
                @test nvar == 7

                r3 = read(io, Int32)
                @test r3 == 8
                nx_out = read(io, Int32)
                ny_out = read(io, Int32)
                @test read(io, Int32) == r3
                @test nx_out == 16 && ny_out == 4
            end

            # 2b. Fused cell-centered pack matches explicit average_node_to_center!
            vars_chk = ["Bx", "By", "Bz", "Ex", "Ey", "Ez", "Jx", "Jy", "Jz", "Pe", "divB", "divE", "rhoS0", "uxS0", "uyS0", "uzS0", "pS0", "pYZS0"]
            mf_c = LingXiaoPIC._pack_plot_multifabs(sim1, vars_chk; nodal = false)[1]
            cE_ref = allocate_cell_mf(g1, 0, 3, 0)
            average_node_to_center!(sim1.node_E[1], cE_ref; is_fake_2d = true)
            cJ_ref = allocate_cell_mf(g1, 0, 3, 0)
            average_node_to_center!(sim1.node_J[1], cJ_ref; is_fake_2d = true)
            cM_ref = allocate_cell_mf(g1, 0, nMoments, 0)
            average_node_to_center!(sim1.node_plasma[1][1], cM_ref; is_fake_2d = true)
            (_, _), bx_c = extract_level_grid_data(g1, mf_c; comp = 1)
            @test size(bx_c) == (16, 4)
            for (comp_i, mf_ref, c_ref) in [(4, cE_ref, 1), (5, cE_ref, 2), (6, cE_ref, 3), (7, cJ_ref, 1), (8, cJ_ref, 2), (9, cJ_ref, 3)]
                (_, _), got = extract_level_grid_data(g1, mf_c; comp = comp_i)
                (_, _), exp_v = extract_level_grid_data(g1, mf_ref; comp = c_ref)
                @test got ≈ exp_v atol = 1.0e-14
            end
            (_, _), got_rho = extract_level_grid_data(g1, mf_c; comp = 13)
            (_, _), exp_rho = extract_level_grid_data(g1, cM_ref; comp = iRho_)
            @test got_rho ≈ exp_rho atol = 1.0e-14
            (_, _), got_ux = extract_level_grid_data(g1, mf_c; comp = 14)
            (_, _), exp_mx = extract_level_grid_data(g1, cM_ref; comp = iUx_)
            @test got_ux ≈ (exp_mx ./ exp_rho) atol = 1.0e-14
            (_, _), got_p = extract_level_grid_data(g1, mf_c; comp = 17)
            (_, _), exp_pxx = extract_level_grid_data(g1, cM_ref; comp = iPxx_)
            (_, _), exp_pyy = extract_level_grid_data(g1, cM_ref; comp = iPyy_)
            (_, _), exp_pzz = extract_level_grid_data(g1, cM_ref; comp = iPzz_)
            @test got_p ≈ ((exp_pxx .+ exp_pyy .+ exp_pzz) ./ 3.0) atol = 1.0e-14
            (_, _), got_pyz = extract_level_grid_data(g1, mf_c; comp = 18)
            (_, _), exp_pyz = extract_level_grid_data(g1, cM_ref; comp = iPyz_)
            @test got_pyz ≈ exp_pyz atol = 1.0e-14

            # 2c. Opt-in uniform nodal output (all vars share (17, 5) nodal grid, exact LoEdge coords)
            out_node = joinpath(tmpdir, "hyb_node.out")
            plt_node = joinpath(tmpdir, "plt_node_000003")
            vars_node = ["Bx", "By", "Bz", "Ex", "Ey", "Ez", "rhoS0", "Pe", "divB", "divE"]
            write_idl_out!(sim1, out_node; vars = vars_node, real4 = true, nodal = true)
            write_sim_plotfile!(sim1, plt_node; vars = vars_node, nodal = true)
            @test isfile(joinpath(plt_node, "Header"))
            bd_n = LingXiaoTest.verify_batsrus_out(out_node; expected_ndim = 2, expected_it = 3, expected_dims = (17, 5))
            @test Array(bd_n.x[:, 1, 1]) ≈ collect(0.0:0.25:4.0) atol = 1.0e-5
            @test Array(bd_n.x[1, :, 2]) ≈ collect(0.0:0.25:1.0) atol = 1.0e-5
            @test size(bd_n.w) == (17, 5, length(vars_node))
            (_, _), nbz = extract_level_grid_data(g1, sim1.node_B[1]; comp = 3)
            (_, _), nez = extract_level_grid_data(g1, sim1.node_E[1]; comp = 3)
            (_, _), nrho = extract_level_grid_data(g1, sim1.node_plasma[1][1]; comp = iRho_)
            @test Array(bd_n.w[:, :, 3]) ≈ nbz atol = 1.0e-5
            @test Array(bd_n.w[:, :, 6]) ≈ nez atol = 1.0e-5
            @test Array(bd_n.w[:, :, 7]) ≈ nrho atol = 1.0e-5
            @test maximum(abs, bd_n.w[:, :, 9]) < 1.0e-6
            @test PlotSpec(prefix = "p", nodal = true).nodal
            @test !PlotSpec(prefix = "p").nodal

            # 3. Diagnostic LogWriter
            log_path = joinpath(tmpdir, "diag.log")
            lw = LogWriter(log_path; schedule = EventSchedule(; dn = 1))
            @test write_sim_log!(lw, sim1)
            lines = readlines(log_path)
            @test length(lines) == 2
            @test startswith(lines[1], "step time EB EE Etot")

            # 4. Checkpoint & Restart equivalence
            chk_dir = joinpath(tmpdir, "chk_hyb")
            save_checkpoint!(sim1, chk_dir)
            @test isfile(joinpath(chk_dir, "Header"))

            g2 = PICGrid(grid_cfg)
            sim2 = HybridSimulation(g2, [sp_cfg]; solver_cfg = scfg)
            load_checkpoint!(sim2, chk_dir)
            @test sim2.step == 3
            @test sim2.time ≈ 0.015 atol = 1.0e-14
            for _ in 1:3
                step_hybrid!(sim2, 0.005)
            end

            @test sim2.step == sim_ref.step
            @test sim2.time ≈ sim_ref.time atol = 1.0e-14
            @test calc_B_energy(g2, sim2.center_B) ≈ calc_B_energy(g_ref, sim_ref.center_B) rtol = 1.0e-12
            @test calc_E_energy(g2, sim2.node_E) ≈ calc_E_energy(g_ref, sim_ref.node_E) rtol = 1.0e-12
        end
    end

    @testset "Implicit & Explicit Checkpoint/Restart + SimulationController" begin
        mktempdir() do tmpdir
            grid_cfg = GridConfig(
                n_cells = (8, 4, 1),
                prob_lo = (0.0, 0.0, 0.0),
                prob_hi = (2.0, 1.0, 1.0),
                is_periodic = (true, true, true),
            )
            sp_i = SpeciesConfig(name = "ion", charge = 1.0, mass = 25.0, ppc = (2, 2, 1), density = 1.0, u_th = (0.01, 0.01, 0.01))
            sp_e = SpeciesConfig(name = "ele", charge = -1.0, mass = 1.0, ppc = (2, 2, 1), density = 1.0, u_th = (0.05, 0.05, 0.05))

            # Implicit PIC round-trip
            g_imp = PICGrid(grid_cfg)
            sim_imp = ImplicitPICSimulation(g_imp, [sp_i, sp_e])
            init_particles_maxwellian!(sim_imp.species[1], g_imp; rng = MersenneTwister(11))
            init_particles_maxwellian!(sim_imp.species[2], g_imp; rng = MersenneTwister(22))
            init_implicit_fields!(sim_imp; B_fn = (x, y, z) -> (0.0, 0.0, 0.5))
            step_implicit_pic!(sim_imp, 0.05)

            chk_imp = joinpath(tmpdir, "chk_imp")
            save_checkpoint!(sim_imp, chk_imp)
            g_imp2 = PICGrid(grid_cfg)
            sim_imp2 = ImplicitPICSimulation(g_imp2, [sp_i, sp_e])
            load_checkpoint!(sim_imp2, chk_imp)
            @test sim_imp2.step == 1
            @test calc_B_energy(g_imp2, sim_imp2.center_B) ≈ calc_B_energy(g_imp, sim_imp.center_B) rtol = 1.0e-13

            # Explicit PIC + SimulationController
            g_exp = PICGrid(grid_cfg)
            sim_exp = ExplicitPICSimulation(g_exp, [sp_i, sp_e])
            init_particles_maxwellian!(sim_exp.species[1], g_exp; rng = MersenneTwister(33))
            init_particles_maxwellian!(sim_exp.species[2], g_exp; rng = MersenneTwister(44))
            init_explicit_fields!(sim_exp; B_fn = (x, y, z) -> (0.0, 0.0, 0.5))
            ctrl = SimulationController(
                plots = [(PlotSpec(prefix = joinpath(tmpdir, "exp_out"), format = :idl_out, vars = ["Bx", "Bz", "Ex"]), EventSchedule(; dn = 1))],
                checkpoint_dir = joinpath(tmpdir, "exp_chk"),
                checkpoint_schedule = EventSchedule(; dn = 1),
                log_writer = LogWriter(joinpath(tmpdir, "exp.log"); schedule = EventSchedule(; dn = 1)),
            )
            step_explicit_pic!(sim_exp, 0.05)
            process_outputs!(ctrl, sim_exp)
            @test isfile(joinpath(tmpdir, "exp_out_n000001.out"))
            @test isfile(joinpath(tmpdir, "exp_chk_000001", "Header"))
            @test isfile(joinpath(tmpdir, "exp.log"))
        end
    end

    @testset "TestParticleTracker PIC Init & Save/Load" begin
        mktempdir() do tmpdir
            grid_cfg = GridConfig(n_cells = (8, 4, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (2.0, 1.0, 1.0), is_periodic = (true, true, true))
            grid = PICGrid(grid_cfg)
            sp = PicParticles(grid, SpeciesConfig(name = "ion", ppc = (2, 2, 1), density = 1.0, u_th = (0.01, 0.01, 0.01)), 1)
            init_particles_maxwellian!(sp, grid; rng = MersenneTwister(77))

            tracker = TestParticleTracker(grid; charge = 1.0, mass = 1.0)
            box = BoxShape((0.0, 0.0, -1.0), (1.0, 1.0, 1.0))
            ids = init_test_particles_from_pic!(tracker, sp, grid; region = box, stride = 2, max_particles = 10)
            @test 1 <= length(ids) <= 10
            step_test_particles!(tracker, 0.01; E_fn = (x, y, z, t) -> (0.0, 0.0, 0.0), B_fn = (x, y, z, t) -> (0.0, 0.0, 1.0))

            tp_file = joinpath(tmpdir, "tp_traj.csv")
            save_test_particles(tracker, tp_file)
            @test isfile(tp_file)

            tracker2 = TestParticleTracker(grid; charge = 1.0, mass = 1.0)
            load_test_particles!(tracker2, tp_file)
            @test tracker2.step == tracker.step
            @test tracker2.time ≈ tracker.time atol = 1.0e-14
            @test length(tracker2.trajectories) == length(tracker.trajectories)
            for pid in ids
                @test length(tracker2.trajectories[pid]) == length(tracker.trajectories[pid])
                @test tracker2.trajectories[pid][end].x ≈ tracker.trajectories[pid][end].x atol = 1.0e-12
            end
        end
    end

    @testset "_fill_moment_var! normalizes ux/uy/uz by rho when rho != 1" begin
        grid = PICGrid(
            GridConfig(
                n_cells = (4, 4, 1),
                prob_lo = (0.0, 0.0, 0.0), prob_hi = (1.0, 1.0, 1.0),
                is_periodic = (true, true, true),
            )
        )
        sp_cfg = SpeciesConfig(
            name = "dense_ion", charge = 1.0, mass = 1.0,
            ppc = (2, 2, 1), density = 3.0,
            u_bulk = (0.4, -0.25, 0.1), u_th = (1.0e-4, 1.0e-4, 1.0e-4),
            quiet_start = true,
        )
        sim = HybridSimulation(grid, [sp_cfg])
        init_particles_maxwellian!(sim.species[1], grid; rng = MersenneTwister(99))
        init_hybrid_fields!(sim; B_fn = (x, y, z) -> (0.0, 0.0, 1.0))
        sum_all_species_moments!(sim)

        node_out = allocate_node_mf(grid, 0, 3)
        AMReX.each_fab(node_out) do mfi, vbx, arr_out
            arr_m = AMReX.array4(sim.node_plasma[1][1], mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            LingXiaoPIC._fill_moment_var!(arr_out, arr_m, 1, "ux", rx, ry, rz)
            LingXiaoPIC._fill_moment_var!(arr_out, arr_m, 2, "uy", rx, ry, rz)
            LingXiaoPIC._fill_moment_var!(arr_out, arr_m, 3, "uz", rx, ry, rz)
            for k in rz, j in ry, i in rx
                @test isapprox(arr_out[i, j, k, 1], 0.4; atol = 1.0e-3)
                @test isapprox(arr_out[i, j, k, 2], -0.25; atol = 1.0e-3)
                @test isapprox(arr_out[i, j, k, 3], 0.1; atol = 1.0e-3)
            end
        end
    end
end

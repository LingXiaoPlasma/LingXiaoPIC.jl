# Phase 6 & 7: Code Hygiene (Aqua.jl), Type-Stability (@inferred), Zero-Allocation Kernels,
# FastInterpolations.jl & TimerOutputs.jl

using FastInterpolations
using LingXiaoTest

@noinline function _measure_alloc(f::F) where {F}
    f()
    return @allocated f()
end

@testset "Code Quality & Hygiene (LingXiaoTest), Zero-Allocation Kernels, FastInterpolations & TimerOutputs" begin
    let
        @testset "Code Quality & Hygiene (LingXiaoTest)" begin
            run_hygiene_checks(
                LingXiaoPIC;
                check_explicit_imports = false,
                piracies = true,
            )
            arr_raw = zeros(Float64, 6 * 6 * 2 * 3)
            GC.@preserve arr_raw begin
                arr = AMReX.Array4View{Float64}(pointer(arr_raw), (-1, -1, 0), (6, 6, 2, 3))
                x0 = (0.12, 0.22, 0.0)
                x1 = (0.14, 0.23, 0.0)
                plo = (0.0, 0.0, 0.0)
                inv_dx = (10.0, 10.0, 1.0)
                dx = (0.1, 0.1, 1.0)
                deposit_esirkepov!(arr, x0, x1, 1.0, 0.5, plo, inv_dx, dx, 100.0, 100.0, true)
                alloc_bytes = @allocated deposit_esirkepov!(arr, x0, x1, 1.0, 0.5, plo, inv_dx, dx, 100.0, 100.0, true)
                @test alloc_bytes == 0
            end
        end
        GC.gc()
        if !AMReX.amrex_initialized()
            AMReX.amrex_init(false)
        end

        @testset "Zero-allocation Esirkepov current deposition & type stability" begin
            @test @inferred(boris_push_nonrelativistic(0.1, 0.2, 0.3, 0.01, -0.01, 0.0, 0.0, 0.0, 1.0, 0.05)) isa NTuple{3, Float64}
            @test @inferred(boris_push_relativistic(0.1, 0.2, 0.3, 0.01, -0.01, 0.0, 0.0, 0.0, 1.0, 0.05)) isa NTuple{3, Float64}
            @test @inferred(bspline_weights_1d(0.25, Val(1))) isa Tuple{Int, NTuple{2, Float64}}
            @test @inferred(bspline_weights_1d(0.25, Val(2))) isa Tuple{Int, NTuple{3, Float64}}
            @test @inferred(bspline_weights_1d(0.25, Val(3))) isa Tuple{Int, NTuple{4, Float64}}

            arr_raw = zeros(Float64, 6 * 6 * 2 * 3)
            GC.@preserve arr_raw begin
                arr = AMReX.Array4View{Float64}(pointer(arr_raw), (-1, -1, 0), (6, 6, 2, 3))
                x0 = (0.12, 0.22, 0.0)
                x1 = (0.14, 0.23, 0.0)
                plo = (0.0, 0.0, 0.0)
                inv_dx = (10.0, 10.0, 1.0)
                dx = (0.1, 0.1, 1.0)
                deposit_esirkepov!(arr, x0, x1, 1.0, 0.5, plo, inv_dx, dx, 100.0, 100.0, true)
                alloc_bytes = @allocated deposit_esirkepov!(arr, x0, x1, 1.0, 0.5, plo, inv_dx, dx, 100.0, 100.0, true)
                @test alloc_bytes == 0
            end
        end

        @testset "FastInterpolations gridded field interpolation & analytical gradients" begin
            cfg = GridConfig(
                n_cells = (16, 16, 1),
                prob_lo = (0.0, 0.0, 0.0),
                prob_hi = (1.0, 1.0, 1.0),
                is_periodic = (true, true, true)
            )
            grid = PICGrid(cfg)
            sp_cfg = SpeciesConfig(
                name = "ions", charge = 1.0, mass = 1.0,
                ppc = (1, 1, 1), density = 1.0,
                u_bulk = (0.0, 0.0, 0.0), u_th = (0.01, 0.01, 0.01)
            )
            sim = HybridSimulation(grid, [sp_cfg])
            init_hybrid_fields!(
                sim;
                B_fn = (x, y, z) -> (sin(2π * x), cos(2π * y), 1.0 + 0.2 * sin(2π * x) * cos(2π * y))
            )

            vfi = build_vector_field_interpolant(grid, sim.center_B[1], 0; is_node = false)
            val = @inferred vfi(0.3, 0.4, 0.0)
            @test isapprox(val[1], sin(2π * 0.3); atol = 5.0e-3)
            @test isapprox(val[2], cos(2π * 0.4); atol = 5.0e-3)
            @test isapprox(val[3], 1.0 + 0.2 * sin(2π * 0.3) * cos(2π * 0.4); atol = 5.0e-3)

            jac = @inferred field_jacobian(vfi, 0.3, 0.4, 0.0)
            @test isapprox(jac[1, 1], 2π * cos(2π * 0.3); atol = 3.0e-2)
            @test isapprox(jac[2, 2], -2π * sin(2π * 0.4); atol = 3.0e-2)

            gb = @inferred grad_field_magnitude(vfi, 0.3, 0.4, 0.0)
            @test all(isfinite, gb)

            @test @allocated(vfi(0.3, 0.4, 0.0)) == 0
            @test @allocated(field_jacobian(vfi, 0.3, 0.4, 0.0)) == 0
            @test @allocated(grad_field_magnitude(vfi, 0.3, 0.4, 0.0)) == 0

            out_line = zeros(Float64, 3, 10)
            interpolate_along_line!(out_line, vfi, (0.1, 0.1, 0.0), (0.9, 0.9, 0.0))
            @test @allocated(interpolate_along_line!(out_line, vfi, (0.1, 0.1, 0.0), (0.9, 0.9, 0.0))) == 0

            tracker = TestParticleTracker(grid; charge = 1.0, mass = 1.0, relativistic = false, record_history = true)
            add_test_particles!(tracker, [(0.5, 0.5, 0.0)], [(0.1, 0.0, 0.0)])
            reset_timer!(tracker)
            step_test_particles!(
                tracker, 0.01;
                E_fn = (x, y, z, t) -> (0.0, 0.0, 0.0),
                B_fn = vfi
            )
            @test get_timer(tracker) isa TimerOutput
            io = IOBuffer()
            print_timer(io, tracker)
            @test occursin("step_test_particles!", String(take!(io)))
        end

        @testset "TimerOutputs instrumentation & preallocated Krylov workspaces" begin
            cfg = GridConfig(
                n_cells = (8, 8, 1),
                prob_lo = (0.0, 0.0, 0.0),
                prob_hi = (1.0, 1.0, 1.0),
                is_periodic = (true, true, true)
            )
            grid = PICGrid(cfg)
            sp_cfg = SpeciesConfig(
                name = "ions", charge = 1.0, mass = 1.0,
                ppc = (2, 2, 1), density = 1.0,
                u_bulk = (0.0, 0.0, 0.0), u_th = (0.02, 0.02, 0.02)
            )
            hsim = HybridSimulation(grid, [sp_cfg])
            init_particles_maxwellian!(hsim.species[1], grid; rng = MersenneTwister(101))
            init_hybrid_fields!(hsim; B_fn = (x, y, z) -> (0.0, 0.0, 1.0))
            reset_timer!(hsim)
            step_hybrid!(hsim, 0.005)
            io_h = IOBuffer()
            print_timer(io_h, hsim)
            @test occursin("step_hybrid!", String(take!(io_h)))

            sp_e = SpeciesConfig(
                name = "electrons", charge = -1.0, mass = 1.0,
                ppc = (2, 2, 1), density = 1.0,
                u_bulk = (0.0, 0.0, 0.0), u_th = (0.05, 0.05, 0.05)
            )
            isim = ImplicitPICSimulation(grid, [sp_e])
            init_particles_maxwellian!(isim.species[1], grid; rng = MersenneTwister(202))
            init_implicit_fields!(isim; B_fn = (x, y, z) -> (0.0, 0.0, 1.0), E_fn = (x, y, z) -> (0.01 * sin(2π * x), 0.0, 0.0))
            reset_timer!(isim)
            step_implicit_pic!(isim, 0.005)
            @test isfinite(isim.last_krylov_rnorm)
            io_i = IOBuffer()
            print_timer(io_i, isim)
            s_i = String(take!(io_i))
            @test occursin("step_implicit_pic!", s_i)
            @test occursin("solve_implicit_E!", s_i)
        end

        @testset "Hot-path type stability & allocation bounds" begin
            cfg = GridConfig(
                n_cells = (8, 8, 1),
                prob_lo = (0.0, 0.0, 0.0),
                prob_hi = (1.0, 1.0, 1.0),
                is_periodic = (true, true, true)
            )
            grid = PICGrid(cfg)
            sp_i = SpeciesConfig(
                name = "ions", charge = 1.0, mass = 1.0,
                ppc = (2, 2, 1), density = 1.0,
                u_bulk = (0.0, 0.0, 0.0), u_th = (0.05, 0.05, 0.05)
            )
            sp_e = SpeciesConfig(
                name = "electrons", charge = -1.0, mass = 0.04,
                ppc = (2, 2, 1), density = 1.0,
                u_bulk = (0.0, 0.0, 0.0), u_th = (0.1, 0.1, 0.1)
            )

            # Hybrid (RK4 + Predictor-Corrector)
            hsim_rk = HybridSimulation(
                grid, [sp_i];
                solver_cfg = HybridSolverConfig(use_predictor_corrector = false, use_rk4 = true, n_subcycle = 2)
            )
            init_particles_maxwellian!(hsim_rk.species[1], grid; rng = MersenneTwister(11))
            init_hybrid_fields!(hsim_rk; B_fn = (x, y, z) -> (0.0, 0.0, 1.0))
            @test _measure_alloc(() -> step_hybrid!(hsim_rk, 0.005)) == 0
            @test @inferred(calc_B_energy(grid, hsim_rk.center_B)) isa Float64
            @test @inferred(calc_E_energy(grid, hsim_rk.node_E)) isa Float64
            @test @inferred(calc_hybrid_dt_and_subcycle(hsim_rk)) isa Tuple{Float64, Int}
            @test _measure_alloc(() -> calc_B_energy(grid, hsim_rk.center_B)) <= 32
            @test _measure_alloc(() -> calc_E_energy(grid, hsim_rk.node_E)) <= 32
            @test _measure_alloc(() -> calc_hybrid_dt_and_subcycle(hsim_rk)) <= 64

            hsim_pc = HybridSimulation(
                grid, [sp_i];
                solver_cfg = HybridSolverConfig(use_predictor_corrector = true, use_rk4 = true, n_subcycle = 2)
            )
            init_particles_maxwellian!(hsim_pc.species[1], grid; rng = MersenneTwister(12))
            init_hybrid_fields!(hsim_pc; B_fn = (x, y, z) -> (0.0, 0.0, 1.0))
            @test _measure_alloc(() -> step_hybrid!(hsim_pc, 0.005)) == 0

            # Implicit PIC (Mode 1 ECsim + Mode 2 CC)
            isim1 = ImplicitPICSimulation(
                grid, [sp_i, sp_e];
                solver_cfg = ImplicitSolverConfig(charge_conserving = false, tol = 1.0e-8)
            )
            for sp in isim1.species
                init_particles_maxwellian!(sp, grid; rng = MersenneTwister(13))
            end
            init_implicit_fields!(isim1; B_fn = (x, y, z) -> (0.0, 0.0, 1.0))
            @test _measure_alloc(() -> step_implicit_pic!(isim1, 0.005)) == 0
            @test @inferred(calc_implicit_dt(isim1)) isa Float64
            @test _measure_alloc(() -> calc_implicit_dt(isim1)) <= 32

            isim2 = ImplicitPICSimulation(
                grid, [sp_i, sp_e];
                solver_cfg = ImplicitSolverConfig(charge_conserving = true, tol = 1.0e-8, nl_tol = 1.0e-8)
            )
            for sp in isim2.species
                init_particles_maxwellian!(sp, grid; rng = MersenneTwister(14))
            end
            init_implicit_fields!(isim2; B_fn = (x, y, z) -> (0.0, 0.0, 1.0))
            @test _measure_alloc(() -> step_implicit_pic!(isim2, 0.005)) == 0

            # Explicit PIC
            esim = ExplicitPICSimulation(grid, [sp_i, sp_e])
            for sp in esim.species
                init_particles_maxwellian!(sp, grid; rng = MersenneTwister(15))
            end
            init_explicit_fields!(esim; B_fn = (x, y, z) -> (0.0, 0.0, 1.0))
            @test _measure_alloc(() -> step_explicit_pic!(esim, 0.002)) == 0

            # Non-periodic BCs
            cfg_np = GridConfig(
                n_cells = (8, 8, 1),
                prob_lo = (0.0, 0.0, 0.0),
                prob_hi = (1.0, 1.0, 1.0),
                is_periodic = (false, false, true)
            )
            grid_np = PICGrid(cfg_np)
            bc_np = FieldBCConfig(
                lo = (BC_OUTFLOW, BC_CONDUCTING, BC_PERIODIC),
                hi = (BC_OUTFLOW, BC_CONDUCTING, BC_PERIODIC)
            )
            hsim_np = HybridSimulation(grid_np, [sp_i]; field_bc = bc_np)
            init_hybrid_fields!(hsim_np; B_fn = (x, y, z) -> (0.0, 0.0, 1.0))
            @test _measure_alloc(() -> apply_center_B_bc!(grid_np, 0, hsim_np.center_B[1], bc_np)) == 0
            @test _measure_alloc(() -> apply_node_E_bc!(grid_np, 0, hsim_np.node_E[1], bc_np)) == 0

            # Test particles (steady-state after trajectory vectors have capacity)
            tracker = TestParticleTracker(grid; charge = 1.0, mass = 1.0, record_history = true)
            add_test_particles!(tracker, [(0.5, 0.5, 0.0), (0.3, 0.7, 0.0)], [(0.1, 0.0, 0.0), (0.0, 0.1, 0.0)])
            for _ in 1:4
                step_test_particles!(tracker, 0.005; B_fn = (x, y, z, t) -> (0.0, 0.0, 1.0))
            end
            @test _measure_alloc(() -> step_test_particles!(tracker, 0.005; B_fn = (x, y, z, t) -> (0.0, 0.0, 1.0))) == 0

            # Reactions & split/merge
            rs = ReactionSet(NormalizedUnits(), hsim_rk; source_particles = SourceParticles(ppc = (2, 2, 1)))
            @test _measure_alloc(() -> set_source!(rs, hsim_rk, 0.005)) <= 512
            AMReX.set_val!(rs.node_loss[1][1], 0.1)
            @test _measure_alloc(() -> apply_particle_loss!(hsim_rk.species[1], grid, rs.node_loss[1], 0.005)) <= 1024
            AMReX.set_val!(rs.node_source[1][1], 0.05)
            @test _measure_alloc(() -> add_particles_source!(hsim_rk.species[1], grid, rs.node_source[1], 0.005, rs.srcp; n_ref = rs.n_ref)) <= 1024

            sm_cfg = SplitMergeConfig()
            @test _measure_alloc(() -> split_particles!(hsim_rk.species[1], grid, sm_cfg)) <= 64
            @test _measure_alloc(() -> merge_particles!(hsim_rk.species[1], grid, sm_cfg)) <= 64
        end

        @testset "Core-only loading isolation (weakdeps stay unloaded)" begin
            script = """
                using AMReX, LingXiaoPIC, Random
                loaded = Set(pkg.name for pkg in keys(Base.loaded_modules))
                for forbidden in (
                    "BorisPushers", "KernelAbstractions", "LLVM", "Atomix",
                    "LingXiaoPICKAExt", "FastInterpolations", "Unitful",
                    "Exosphere", "IonosphereElectrodynamics",
                    "LinearOperators", "Krylov", "SparseArrays", "LingXiaoPICKrylovExt",
                )
                    @assert !(forbidden in loaded) "Unexpectedly loaded: \$forbidden"
                end
                @assert "BorisPushersCore" in loaded

                # Unitful-free fallbacks for CrustalField, td_balanced_temperature, rd_walen_velocity
                us = PhysicalUnits(1.0e5, 1.0e5, 1.0, 1.0, 1.0, 1.0, 1.0e-7, 1.0e-2, 1.0, 1.0, 1.0)
                cf = CrustalField(; r_planet = 0.0, C = zeros(1, 1), D = zeros(1, 1))
                try
                    to_config(us, cf)
                    error("expected positive planet radius error")
                catch e
                    @assert e isa ArgumentError && occursin("positive planet radius", e.msg)
                end
                cf_n = CrustalField(; r_planet = 1.0, C = ones(1, 1), D = zeros(1, 1))
                cf_none = CrustalField(; r_planet = 1.0, C = ones(1, 1), D = zeros(1, 1), unit = nothing)
                @assert to_config(NormalizedUnits(), cf_n).coefC == to_config(NormalizedUnits(), cf_none).coefC

                st1 = [DiscontinuitySpeciesState(density = 1.0, u_bulk = (2.0, 0.0, 0.0), vth = 0.2)]
                b1 = (0.0, 0.3, 0.4)
                b2 = (0.0, -0.4, 0.3)
                @assert LingXiaoPIC.td_balanced_temperature(NormalizedUnits(), st1, b1, b2, 2.0) > 0.0
                u2 = LingXiaoPIC.rd_walen_velocity(NormalizedUnits(), (2.0, 0.0, 0.0), b1, b2, st1)
                @assert length(u2) == 3

                AMReX.amrex_init(false)
                grid = PICGrid(GridConfig(n_cells = (4, 4, 1), prob_lo = (0, 0, 0), prob_hi = (1, 1, 1)))
                sim = HybridSimulation(grid, [SpeciesConfig()])
                init_particles_maxwellian!(sim.species[1], grid; rng = MersenneTwister(1))
                init_hybrid_fields!(sim; B_fn = (x, y, z) -> (0.0, 0.0, 1.0))
                step_hybrid!(sim, 0.01)
                @assert reclaim_memory!() isa Bool
                AMReX.amrex_finalize()
            """
            cmd = `$(Base.julia_cmd()) --project=$(Base.active_project()) --startup-file=no -e $script`
            @test success(run(cmd))
            @test @inferred(reclaim_memory!(; gc = false)) isa Bool
        end
    end
end

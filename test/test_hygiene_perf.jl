# Phase 6 & 7: Code Hygiene (Aqua.jl), Type-Stability (@inferred), Zero-Allocation Kernels,
# FastInterpolations.jl & TimerOutputs.jl

using LingXiaoTest

@testset "Code Quality & Hygiene (LingXiaoTest), Zero-Allocation Kernels, FastInterpolations & TimerOutputs" begin
    let
        @testset "Code Quality & Hygiene (LingXiaoTest)" begin
            run_hygiene_checks(
                LingXiaoPIC;
                check_explicit_imports = false,
                piracies = false,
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
    end
end

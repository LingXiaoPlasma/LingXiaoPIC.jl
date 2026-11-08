# Ported from FLEKS/tests/lightwave (explicit full-PIC, PicExplicit.cpp).
# Validates the explicit solver: vacuum light-wave energy conservation and phase speed for
# leapfrog and predictor-corrector, Maxwell sub-cycling, explicit Langmuir oscillation
# ω = ω_pe, and exact (round-off) preservation of Gauss's law by Esirkepov deposition.

function _ey_phase(sim)
    grid = sim.grid
    dx = cell_size(grid, 0)
    plo = prob_lo(grid, 0)
    c = 0.0
    s = 0.0
    AMReX.each_fab(sim.node_E[1]) do mfi, vbx, arr
        rx, ry, rz = AMReX.bounds(vbx)
        for k in rz, j in ry, i in rx
            x = plo[1] + i * dx[1]
            c += arr[i, j, k, 2] * cos(x)
            s += arr[i, j, k, 2] * sin(x)
        end
    end
    return atan(s, c)
end

function _gauss_residual(sim)
    grid = sim.grid
    cdiv = allocate_cell_mf(grid, 0, 1)
    crho = allocate_cell_mf(grid, 0, 1)
    div_node_to_center!(sim.node_E[1], cdiv, inv_cell_size(grid, 0); is_fake_2d = grid.is_fake_2d)
    average_node_to_center!(sim.node_net_charge[1], crho; is_fake_2d = grid.is_fake_2d)
    res = Float64[]
    rho = Float64[]
    AMReX.each_fab(cdiv) do mfi, vbx, a
        r = AMReX.array4(crho, mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        for k in rz, j in ry, i in rx
            push!(res, a[i, j, k, 1] - 4π * r[i, j, k, 1])
            push!(rho, 4π * r[i, j, k, 1])
        end
    end
    return res, rho
end

@testset "Explicit full-PIC solver (lightwave, langmuir, Gauss's law)" begin
    let
        L = 2π
        grid = FLEKSGrid(GridConfig(n_cells = (32, 4, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (L, L / 8, 1.0)))

        @testset "lightwave: vacuum EM wave, leapfrog & predictor-corrector" begin
            for pc in (false, true)
                sim = ExplicitPICSimulation(
                    grid, SpeciesConfig[];
                    solver_cfg = ExplicitSolverConfig(use_predictor_corrector = pc)
                )
                A = 0.1
                init_explicit_fields!(
                    sim; E_fn = (x, y, z) -> (0.0, A * cos(x), 0.0),
                    B_fn = (x, y, z) -> (0.0, 0.0, A * cos(x))
                )
                e0 = calc_E_energy(grid, sim.node_E) + calc_B_energy(grid, sim.center_B)
                @test e0 > 0
                nsteps = round(Int, L / (0.5 * explicit_cfl_dt(sim)))
                dt = L / nsteps                      # exactly one wave period (c = 1)
                for _ in 1:nsteps
                    step_explicit_pic!(sim, dt)
                end
                e1 = calc_E_energy(grid, sim.node_E) + calc_B_energy(grid, sim.center_B)
                @test isfinite(e1)
                @test 0.3 <= e1 / e0 <= 3.0                          # C++ validate.py bound
                @test abs(e1 / e0 - 1) < 1.0e-6                        # leapfrog is non-dissipative
                # phase speed: after one period the wave is back in place (phase error < 2%)
                @test abs(_ey_phase(sim)) / (2π) < 0.02
                @test sim.step == nsteps
            end
        end

        @testset "Maxwell sub-cycling matches a smaller step" begin
            A = 0.1
            run_lw(nsub, dt, n) = begin
                sim = ExplicitPICSimulation(grid, SpeciesConfig[]; solver_cfg = ExplicitSolverConfig(n_subcycle = nsub))
                init_explicit_fields!(
                    sim; E_fn = (x, y, z) -> (0.0, A * cos(x), 0.0),
                    B_fn = (x, y, z) -> (0.0, 0.0, A * cos(x))
                )
                for _ in 1:n
                    step_explicit_pic!(sim, dt)
                end
                _ey_phase(sim)
            end
            dt = 0.05
            @test run_lw(2, 2dt, 20) ≈ run_lw(1, dt, 40) atol = 1.0e-12
            sim2 = ExplicitPICSimulation(grid, SpeciesConfig[]; solver_cfg = ExplicitSolverConfig(n_subcycle = 3))
            @test explicit_cfl_dt(sim2) ≈ 3 * 0.9 / sqrt(sum(abs2, inv_cell_size(grid, 0)[1:2]))
        end

        @testset "langmuir: explicit electrostatic oscillation & Gauss's law" begin
            rho_e = 1.0 / (4π)                                # ω_pe = 1 for q/m = -1
            el = SpeciesConfig(
                name = "e", charge = -1.0, mass = 1.0, ppc = (4, 2, 1), density = rho_e,
                u_th = (0.0, 0.0, 0.0), quiet_start = true
            )
            ion = SpeciesConfig(
                name = "i", charge = 1.0, mass = 1.0e4, ppc = (4, 2, 1), density = rho_e * 1.0e4,
                u_th = (0.0, 0.0, 0.0), quiet_start = true
            )
            for pc in (false, true)
                sim = ExplicitPICSimulation(grid, [el, ion]; solver_cfg = ExplicitSolverConfig(use_predictor_corrector = pc))
                init_particles_maxwellian!(sim.species[1], grid; rng = MersenneTwister(1))
                init_particles_maxwellian!(sim.species[2], grid; rng = MersenneTwister(2))
                init_explicit_fields!(sim; E_fn = (x, y, z) -> (1.0e-4 * sin(x), 0.0, 0.0))
                g0, _ = _gauss_residual(sim)
                dt = 0.05
                ee = Float64[calc_E_energy(grid, sim.node_E)]
                for _ in 1:80
                    step_explicit_pic!(sim, dt)
                    push!(ee, calc_E_energy(grid, sim.node_E))
                end
                g1, rho1 = _gauss_residual(sim)
                # Esirkepov deposition preserves div(E) - 4πρ to round-off
                @test maximum(abs.(g1 .- g0)) < 1.0e-10 * max(maximum(abs.(rho1)), 1.0e-300) + 1.0e-14
                # E energy ∝ cos²(ω_pe t): first minimum at π/2 (parabolic refinement)
                i = findfirst(i -> ee[i] < ee[i - 1] && ee[i] <= ee[i + 1], 2:(length(ee) - 1)) + 1
                a, b, c = ee[i - 1], ee[i], ee[i + 1]
                t_min = ((i - 1) + 0.5 * (a - c) / (a - 2b + c)) * dt
                @test π / (2 * t_min) ≈ 1.0 rtol = 0.02
            end
        end

        @testset "relativistic pusher option & physical-units constructor" begin
            us = PhysicalUnits(; L = 1u"km")
            sp = Species(name = "e", charge = -1, mass = 9.1093837e-31u"kg", n = 1u"cm^-3", temperature = 1u"keV", ppc = (1, 1, 1))
            gp = FLEKSGrid(us, Domain(lo = (0u"km", 0u"km", 0u"km"), hi = (8u"km", 8u"km", 1u"km"), n_cells = (8, 8, 1)))
            sim = ExplicitPICSimulation(gp, [sp]; units = us, options = ExplicitSolverConfig(relativistic = true))
            @test sim.units === us
            init_particles_maxwellian!(sim.species[1], gp; rng = MersenneTwister(3))
            init_explicit_fields!(sim; B_fn = (x, y, z) -> (0.0, 0.0, 1.0e-3))
            step_explicit_pic!(sim, 0.1 * explicit_cfl_dt(sim))
            @test isfinite(sim.total_plasma_energy) && sim.total_plasma_energy > 0
            @test haskey(sim.timer.inner_timers, "step_explicit_pic!")
        end
    end
end

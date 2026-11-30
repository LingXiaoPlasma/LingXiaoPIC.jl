# Ported from FLEKS/tests/hybrid_upwind, FLEKS/tests/hybrid_upwind_divb, and FLEKS/tests/hyper_resistivity
# Validates:
# 1. First-order Rusanov upwind damping rate (upwind_limiter_theta=0.0) against exact discrete eigenvalue.
# 2. MC-limited second-order upwind (upwind_limiter_theta=2.0) monotonic decay
#    with rate strictly between 0 and first-order Rusanov damping.
# 3. 2D noisy plasma div(B) preservation under upwind dissipation (hybrid_upwind_divb):
#    verifies node-centered div(B) remains invariant to machine precision (< 1e-12).
# 4. Hyper-resistive damping rate (-(eta_H / 4π) * curl(laplacian(B))) against exact discrete bi-Laplacian rate
#    gamma = (eta_H / 4π) * k_eff^4.

@testset "Upwind Dissipation, Div(B) Invariance & Hyper-Resistivity (hybrid_upwind, hybrid_upwind_divb, hyper_resistivity)" begin
    let
        @testset "hybrid_upwind: 1st-order Rusanov and 2nd-order MC-limited decay rates" begin
            Lx = 2π
            nx = 32
            dx_val = Lx / nx
            k_wave = 1.0
            k_eff = sin(k_wave * dx_val / 2.0) / (dx_val / 2.0)
            a_fixed = 1.0
            gamma_1st_exact = 0.5 * a_fixed * dx_val * k_eff^2

            function run_upwind_test(theta::Float64)
                cfg = GridConfig(
                    n_cells = (nx, 4, 1),
                    prob_lo = (0.0, 0.0, 0.0),
                    prob_hi = (Lx, 1.0, 1.0),
                    is_periodic = (true, true, true)
                )
                grid = PICGrid(cfg)
                sp_cfg = SpeciesConfig(
                    name = "ions", charge = 1.0, mass = 1.0e6,
                    ppc = (1, 1, 1), density = 1.0,
                    u_bulk = (0.0, 0.0, 0.0), u_th = (0.0, 0.0, 0.0),
                    quiet_start = true
                )
                h_cfg = HybridSolverConfig(
                    use_rk4 = true,
                    n_subcycle = 2,
                    use_hall = false,
                    use_upwind = true,
                    upwind_limiter_theta = theta,
                    upwind_fixed_speed = a_fixed,
                    electron_temperature = 0.0
                )
                sim = HybridSimulation(grid, [sp_cfg]; solver_cfg = h_cfg)
                init_particles_maxwellian!(sim.species[1], grid; rng = MersenneTwister(701))

                B0 = 1.0
                dB = 1.0e-4
                init_hybrid_fields!(
                    sim;
                    B_fn = (x, y, z) -> (B0, 0.0, dB * sin(k_wave * x))
                )

                times = Float64[0.0]
                amps = Float64[abs(measure_transverse_fourier_mode(sim.center_B[1], grid, k_wave))]
                dt = 0.02
                for step in 1:15
                    step_hybrid!(sim, dt)
                    push!(times, step * dt)
                    push!(amps, abs(measure_transverse_fourier_mode(sim.center_B[1], grid, k_wave)))
                end
                return fit_exponential_decay(times, amps), amps
            end

            fit1, amps1 = run_upwind_test(0.0) # 1st-order Rusanov
            fit2, amps2 = run_upwind_test(2.0) # 2nd-order MC limiter

            @test isapprox(fit1.gamma, gamma_1st_exact; rtol = 1.0e-3)
            @test fit1.r2 > 0.9999
            @test issorted(amps1; rev = true)

            # Second-order MC limiter must be strictly less dissipative than 1st-order Rusanov
            # while still monotonically damping the perturbation:
            @test 0.0 < fit2.gamma < 0.5 * fit1.gamma
            @test issorted(amps2; rev = true)
        end

        @testset "hybrid_upwind_divb: 2D noisy plasma preserves node div(B) to machine precision" begin
            cfg = GridConfig(
                n_cells = (16, 16, 1),
                prob_lo = (0.0, 0.0, 0.0),
                prob_hi = (2π, 2π, 1.0),
                is_periodic = (true, true, true)
            )
            grid = PICGrid(cfg)
            sp_cfg = SpeciesConfig(
                name = "protons", charge = 1.0, mass = 1.0,
                ppc = (2, 2, 1), density = 1.0,
                u_bulk = (0.05, -0.03, 0.0), u_th = (0.1, 0.1, 0.1),
                quiet_start = false
            )
            h_cfg = HybridSolverConfig(
                use_rk4 = true,
                n_subcycle = 2,
                use_hall = true,
                use_upwind = true,
                upwind_limiter_theta = 2.0,
                electron_temperature = 0.05
            )
            sim = HybridSimulation(grid, [sp_cfg]; solver_cfg = h_cfg)
            init_particles_maxwellian!(sim.species[1], grid; rng = MersenneTwister(702))

            init_hybrid_fields!(
                sim;
                B_fn = (x, y, z) -> (1.0, 0.0, 0.2)
            )
            divb_0 = max_node_div_B(sim.center_B[1], grid)
            @test divb_0 < 1.0e-14

            dt = 0.01
            for _ in 1:15
                step_hybrid!(sim, dt)
            end

            divb_end = max_node_div_B(sim.center_B[1], grid)
            @test divb_end < 1.0e-12
        end

        @testset "hyper_resistivity: Exact discrete bi-Laplacian damping rate gamma = (eta_H / 4π) * k_eff^4" begin
            Lx = 2π
            nx = 32
            dx_val = Lx / nx
            k_wave = 2.0
            k_eff = sin(k_wave * dx_val / 2.0) / (dx_val / 2.0)
            eta_H = 0.2
            gamma_exact = (eta_H / (4.0 * π)) * k_eff^4

            cfg = GridConfig(
                n_cells = (nx, 4, 1),
                prob_lo = (0.0, 0.0, 0.0),
                prob_hi = (Lx, 1.0, 1.0),
                is_periodic = (true, true, true)
            )
            grid = PICGrid(cfg)
            sp_cfg = SpeciesConfig(
                name = "ions", charge = 1.0, mass = 1.0e6,
                ppc = (1, 1, 1), density = 1.0,
                u_bulk = (0.0, 0.0, 0.0), u_th = (0.0, 0.0, 0.0),
                quiet_start = true
            )
            h_cfg = HybridSolverConfig(
                use_rk4 = true,
                n_subcycle = 2,
                use_hall = false,
                use_upwind = false,
                eta_hyper = eta_H,
                electron_temperature = 0.0
            )
            sim = HybridSimulation(grid, [sp_cfg]; solver_cfg = h_cfg)
            init_particles_maxwellian!(sim.species[1], grid; rng = MersenneTwister(703))

            dB = 0.1
            init_hybrid_fields!(
                sim;
                B_fn = (x, y, z) -> (0.0, 0.0, dB * sin(k_wave * x))
            )

            times = Float64[0.0]
            amps = Float64[abs(measure_transverse_fourier_mode(sim.center_B[1], grid, k_wave))]
            dt = 0.02
            for step in 1:20
                step_hybrid!(sim, dt)
                push!(times, step * dt)
                push!(amps, abs(measure_transverse_fourier_mode(sim.center_B[1], grid, k_wave)))
            end

            fit = fit_exponential_decay(times, amps)
            @test fit.r2 > 0.99999
            @test isapprox(fit.gamma, gamma_exact; rtol = 1.0e-2)
        end

        @testset "3D Z-upwind, regional eta_hyper, PC midpoint E, and update_Pe_hybrid!" begin
            cfg3 = GridConfig(
                n_cells = (4, 4, 8),
                prob_lo = (0.0, 0.0, 0.0),
                prob_hi = (2.0, 2.0, 2π),
                is_periodic = (true, true, true),
            )
            g3 = PICGrid(cfg3)
            sp3 = SpeciesConfig(
                name = "ions", charge = 1.0, mass = 1.0,
                ppc = (1, 1, 1), density = 1.0,
                u_bulk = (0.0, 0.0, 0.05), u_th = (0.05, 0.05, 0.05),
                quiet_start = true,
            )
            kz = 1.0
            reg = RegionalDissipation(
                shape = BoxShape((-1.0, -1.0, -1.0), (5.0, 5.0, 10.0)),
                eta = 0.02,
                eta_hyper = 0.05,
            )
            hcfg3 = HybridSolverConfig(
                use_rk4 = false,
                use_predictor_corrector = true,
                n_subcycle = 2,
                use_hall = true,
                use_upwind = true,
                upwind_limiter_theta = 1.0,
                eta_resistivity = 0.0,
                eta_hyper = 0.0,
                regional_dissipation = [reg],
                use_electron_pressure_eq = true,
                electron_temperature = 0.05,
                heat_cond_kappa0 = 1.0e-3,
                field_aligned_conduction = true,
                ei_collision_rate = 0.1,
            )
            sim3 = HybridSimulation(g3, [sp3]; solver_cfg = hcfg3)
            init_particles_maxwellian!(sim3.species[1], g3; rng = MersenneTwister(704))
            init_hybrid_fields!(sim3; B_fn = (x, y, z) -> (0.2 * sin(kz * z), 0.2 * cos(kz * z), 1.0))

            _sum_pe = mf -> begin
                s = 0.0
                AMReX.each_fab(mf) do _, vbx, arr
                    rx, ry, rz = AMReX.bounds(vbx)
                    for k in rz, j in ry, i in rx
                        s += arr[i, j, k, 1]
                    end
                end
                s
            end
            pe0 = _sum_pe(sim3.center_Pe_state[1])
            for _ in 1:3
                step_hybrid!(sim3, 0.01)
            end
            pe1 = _sum_pe(sim3.center_Pe_state[1])
            @test sim3.step == 3
            @test isfinite(pe1) && pe1 > 0.0 && pe0 > 0.0
            @test max_node_div_B(sim3.center_B[1], g3) < 1.0e-12

            # node_E_star must hold finite E^n values from Predictor-Corrector save
            has_nonzero_e = false
            AMReX.each_fab(sim3.node_E_star[1]) do _, vbx, arr_e
                rx, ry, rz = AMReX.bounds(vbx)
                for k in rz, j in ry, i in rx, c in 1:3
                    @test isfinite(arr_e[i, j, k, c])
                    abs(arr_e[i, j, k, c]) > 0.0 && (has_nonzero_e = true)
                end
            end
            @test has_nonzero_e

            # Mode 1 Implicit PIC (charge_conserving = false) on 3D grid populates node_J_tot & Z-upwind B
            sp_e3 = SpeciesConfig(
                name = "e", charge = -1.0, mass = 0.04,
                ppc = (1, 1, 1), density = 1.0,
                u_bulk = (0.2, 0.0, 0.1), u_th = (0.02, 0.02, 0.02),
                quiet_start = true,
            )
            sim_imp3 = ImplicitPICSimulation(
                g3, [sp3, sp_e3];
                solver_cfg = ImplicitSolverConfig(
                    charge_conserving = false, use_upwind_B = true, fixed_upwind_vel = 0.2,
                ),
            )
            init_particles_maxwellian!(sim_imp3.species[1], g3; rng = MersenneTwister(705))
            init_particles_maxwellian!(sim_imp3.species[2], g3; rng = MersenneTwister(706))
            init_implicit_fields!(sim_imp3; B_fn = (x, y, z) -> (0.1 * sin(kz * z), 0.0, 0.5))
            step_implicit_pic!(sim_imp3, 0.02)
            j_norm2 = 0.0
            AMReX.each_fab(sim_imp3.node_J_tot[1]) do _, vbx, arr_j
                rx, ry, rz = AMReX.bounds(vbx)
                for k in rz, j in ry, i in rx, c in 1:3
                    j_norm2 += arr_j[i, j, k, c]^2
                end
            end
            @test j_norm2 > 0.0
        end
    end
end

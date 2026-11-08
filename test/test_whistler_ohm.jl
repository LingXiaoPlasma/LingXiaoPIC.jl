# Ported from FLEKS/tests/ohm and FLEKS/tests/whistler
# Validates:
# 1. Exact term-by-term verification of Generalized Ohm's Law (assemble_ohm_E!):
#    - Convective term: E = -u_i x B
#    - Hall term: E = (J x B) / (q n_e)
#    - Ambipolar electron pressure gradient: E = -grad(p_e) / (q n_e) (adiabatic & isothermal)
#    - Hyper-resistivity: E = -(eta_H / 4π) * curl(laplacian(B))
# 2. Right-hand circularly polarized parallel Whistler-Alfven eigenmode dispersion relation
#    verified across RK4, PC, and SSPRK3 integrators via complex Fourier mode phase tracking.

@testset "Generalized Ohm's Law & Whistler-Alfven Dispersion (ohm, whistler)" begin
    let
        @testset "ohm: Term-by-term verification of Generalized Ohm's Law" begin
            Lx = 2π
            Ly = 2π
            cfg = GridConfig(
                n_cells = (32, 32, 1),
                prob_lo = (0.0, 0.0, 0.0),
                prob_hi = (Lx, Ly, 1.0),
                is_periodic = (true, true, true)
            )
            grid = FLEKSGrid(cfg)
            dx = cell_size(grid, 0)

            # 1. Polytropic closure unit test: polytropic_closure(rho, p0, inv_rho0, gamma, Te)
            p_iso = polytropic_closure(2.0, 1.0, 1.0, 1.0, 0.5)
            @test isapprox(p_iso, 1.0; atol = 1.0e-15)

            p_ad = polytropic_closure(2.0, 0.5, 1.0, 5.0 / 3.0, 0.5)
            @test isapprox(p_ad, 0.5 * 2.0^(5.0 / 3.0); atol = 1.0e-15)

            # 2. Convective + Hall + Ambipolar pressure + Resistive + Hyper-resistive terms
            sp_cfg = SpeciesConfig(
                name = "protons", charge = 1.0, mass = 1.0,
                ppc = (1, 1, 1), density = 1.0,
                u_bulk = (0.0, 0.0, 0.0), u_th = (0.01, 0.01, 0.01)
            )
            h_cfg = HybridSolverConfig(
                use_rk4 = true,
                n_subcycle = 1,
                use_hall = true,
                electron_temperature = 0.4,
                electron_density0 = 1.0,
                electron_gamma = 1.0, # isothermal: Pe = rho * Te
                eta_resistivity = 0.05,
                eta_hyper = 0.01,
                use_upwind = false
            )
            sim = HybridSimulation(grid, [sp_cfg]; solver_cfg = h_cfg)
            init_hybrid_fields!(
                sim;
                B_fn = (x, y, z) -> (1.0, 0.3 * sin(x), 0.0)
            )

            # Prescribe analytic moments (rho, mx, my, mz) on sim.node_plasma[2][1] and node_plasma_prev[2][1]:
            # rho(x) = 1.0 + 0.2 * sin(x)
            # u(x) = (0.1, 0.2, 0.0) -> mx = rho * 0.1, my = rho * 0.2
            itot = length(sim.species) + 1
            for mf in (sim.node_plasma[itot][1], sim.node_plasma_prev[itot][1])
                AMReX.each_fab(mf) do mfi, vbx, arr
                    rx, ry, rz = AMReX.bounds(vbx)
                    for k in rz, j in ry, i in rx
                        x = i * dx[1]
                        rho = 1.0 + 0.2 * sin(x)
                        arr[i, j, k, iRho_] = rho
                        arr[i, j, k, iMx_] = rho * 0.1
                        arr[i, j, k, iMy_] = rho * 0.2
                        arr[i, j, k, iMz_] = 0.0
                    end
                end
                AMReX.fill_boundary!(mf, geometry(grid, 0))
            end

            compute_ambipolar_E!(sim)
            assemble_ohm_E!(sim, sim.center_B[1], sim.node_E[1], 0, 1.0, true)

            # At node x:
            # B_node = (1.0, 0.3 * sin(x), 0.0)
            # J_node = (1 / 4π) * (0, 0, 0.3 * cos(x))
            # -(u x B)_z = -(0.1 * 0.3*sin(x) - 0.2 * 1.0) = 0.2 - 0.03 * sin(x)
            # (J x B)_x / rho = (-J_z * B_y) / rho
            # (J x B)_y / rho = (J_z * B_x) / rho
            # -(grad p_e)_x / rho = -Te0 * d(rho)/dx / rho = -0.4 * 0.2 * cos(x) / rho
            # (eta + eta_H * k^2) * J_z = (0.05 + 0.01) * J_z
            inv4pi = 1.0 / (4.0 * π)
            max_err_ex = 0.0
            max_err_ey = 0.0
            max_err_ez = 0.0
            AMReX.each_fab(sim.node_E[1]) do mfi, vbx, arr
                rx, ry, rz = AMReX.bounds(vbx)
                for k in rz, j in ry, i in rx
                    x = i * dx[1]
                    rho = 1.0 + 0.2 * sin(x)
                    by = 0.3 * sin(x)
                    jz = 0.3 * cos(x) * inv4pi
                    ex_exact = (-jz * by - 0.4 * 0.2 * cos(x)) / rho
                    ey_exact = (jz * 1.0) / rho
                    ez_exact = (0.2 - 0.03 * sin(x)) + (0.05 + 0.01) * jz

                    max_err_ex = max(max_err_ex, abs(arr[i, j, k, 1] - ex_exact))
                    max_err_ey = max(max_err_ey, abs(arr[i, j, k, 2] - ey_exact))
                    max_err_ez = max(max_err_ez, abs(arr[i, j, k, 3] - ez_exact))
                end
            end
            @test max_err_ex < 5.0e-3
            @test max_err_ey < 5.0e-3
            @test max_err_ez < 5.0e-3
        end

        @testset "whistler: Right-hand circularly polarized Whistler-Alfven dispersion across RK4, PC, SSPRK3" begin
            # Exact Hall MHD right-hand circularly polarized eigenmode in cold stationary uniform plasma:
            # dB/dt = -curl((J x B_0) / rho_0), where J = (1 / 4π) curl(B).
            # For B_y + i B_z = dB * exp(i (k x - omega t)):
            # omega_hall = k^2 * B_0 / (4π * rho_0) (exact discrete eigenvalue: (k_eff * avg_fac)^2 / (4π))
            Lx = 2π
            nx = 32
            dx_val = Lx / nx
            k_wave = 1.0
            k_eff = sin(k_wave * dx_val / 2.0) / (dx_val / 2.0)
            avg_fac = cos(k_wave * dx_val / 2.0)
            omega_exact = (k_eff * avg_fac)^2 / (4.0 * π)

            for (use_rk4, use_pc) in ((true, false), (true, true), (false, false))
                cfg = GridConfig(
                    n_cells = (nx, 4, 1),
                    prob_lo = (0.0, 0.0, 0.0),
                    prob_hi = (Lx, 1.0, 1.0),
                    is_periodic = (true, true, true)
                )
                grid = FLEKSGrid(cfg)
                sp_cfg = SpeciesConfig(
                    name = "ions", charge = 1.0, mass = 1.0e6,
                    ppc = (1, 1, 1), density = 1.0,
                    u_bulk = (0.0, 0.0, 0.0), u_th = (0.0, 0.0, 0.0),
                    quiet_start = true
                )
                h_cfg = HybridSolverConfig(
                    use_rk4 = use_rk4,
                    n_subcycle = 2,
                    use_predictor_corrector = use_pc,
                    use_hall = true,
                    use_upwind = false,
                    electron_temperature = 0.0
                )
                sim = HybridSimulation(grid, [sp_cfg]; solver_cfg = h_cfg)
                init_particles_maxwellian!(sim.species[1], grid; rng = MersenneTwister(601))

                B0 = 1.0
                dB = 0.05
                init_hybrid_fields!(
                    sim;
                    B_fn = (x, y, z) -> (B0, dB * cos(k_wave * x), dB * sin(k_wave * x))
                )

                times = Float64[0.0]
                modes = ComplexF64[measure_transverse_fourier_mode(sim.center_B[1], grid, k_wave)]
                eb_0 = calc_B_energy(grid, sim.center_B)

                dt = 0.1
                nsteps = 25
                for step in 1:nsteps
                    step_hybrid!(sim, dt)
                    push!(times, step * dt)
                    push!(modes, measure_transverse_fourier_mode(sim.center_B[1], grid, k_wave))
                end

                omega_meas = abs(measure_phase_frequency(times, modes))
                @test isapprox(omega_meas, omega_exact; rtol = 0.02)

                # Wave amplitude should remain well-conserved in non-dissipative Hall MHD
                eb_end = calc_B_energy(grid, sim.center_B)
                @test isapprox(eb_end, eb_0; rtol = 0.02)
            end
        end
    end
end

# Standalone Test Particle Tracker & Guiding-Center Diagnostics
# Validates:
# 1. Exact non-relativistic Boris gyromotion in uniform B_z = B_0: constant speed, magnetic moment mu,
#    and analytical phase x(t) = r_L sin(Omega t), y(t) = r_L cos(Omega t).
# 2. E x B drift velocity in crossed uniform E_y and B_z fields: v_ExB = E_y / B_z.
# 3. Relativistic Boris pusher conserving Lorentz factor gamma in pure magnetic field,
#    plus grad-B / curvature guiding-center drift diagnostics (calc_guiding_center_drifts).

@testset "Test Particle Tracker, Boris Gyromotion, ExB Drift & Adiabatic Invariants" begin
    let
        cfg = GridConfig(
            n_cells = (8, 8, 8),
            prob_lo = (-10.0, -10.0, -10.0),
            prob_hi = (10.0, 10.0, 10.0),
            is_periodic = (true, true, true)
        )
        grid = FLEKSGrid(cfg)

        @testset "Non-relativistic gyromotion in uniform B_z = B0" begin
            q = 1.0
            m = 1.0
            B0 = 2.0
            v_perp = 0.4
            omega_c = q * B0 / m
            r_L = v_perp / omega_c # 0.2

            tracker = TestParticleTracker(
                grid;
                charge = q, mass = m, relativistic = false, record_history = true
            )
            pids = add_test_particles!(tracker, [(0.0, r_L, 0.0)], [(v_perp, 0.0, 0.1)])

            dt = (2π / omega_c) / 100.0
            for _ in 1:100
                step_test_particles!(
                    tracker, dt;
                    E_fn = (x, y, z, t) -> (0.0, 0.0, 0.0),
                    B_fn = (x, y, z, t) -> (0.0, 0.0, B0)
                )
            end

            st_end = last(tracker.trajectories[pids[1]])
            @test isapprox(st_end.x, 0.0; atol = 1.0e-2)
            @test isapprox(st_end.y, r_L; atol = 1.0e-2)
            v_mag_final = hypot(st_end.ux, st_end.uy)
            @test isapprox(v_mag_final, v_perp; rtol = 1.0e-14)

            mu0 = calc_magnetic_moment(m, v_perp, 0.0, 0.1, 0.0, 0.0, B0)
            mu1 = calc_magnetic_moment(m, st_end.ux, st_end.uy, st_end.uz, 0.0, 0.0, B0)
            @test isapprox(mu1, mu0; rtol = 1.0e-14)
            @test isapprox(mu0, 0.5 * m * v_perp^2 / B0; rtol = 1.0e-14)
        end

        @testset "E x B drift in crossed uniform E_y and B_z fields" begin
            Ey = 0.2
            Bz = 2.0
            v_ExB = Ey / Bz # +0.1 along x

            tracker = TestParticleTracker(
                grid;
                charge = 1.0, mass = 1.0, relativistic = false, record_history = true
            )
            pids = add_test_particles!(tracker, [(0.0, 0.0, 0.0)], [(v_ExB, 0.1, 0.05)])

            nsteps = 200
            dt = (2π) / nsteps
            for _ in 1:nsteps
                step_test_particles!(
                    tracker, dt;
                    E_fn = (x, y, z, t) -> (0.0, Ey, 0.0),
                    B_fn = (x, y, z, t) -> (0.0, 0.0, Bz)
                )
            end
            st_end = last(tracker.trajectories[pids[1]])
            t_end = st_end.t
            @test isapprox(st_end.x, v_ExB * t_end; atol = 1.0e-3)
            @test isapprox(st_end.y, 0.0; atol = 1.0e-3)
            @test isapprox(st_end.z, 0.05 * t_end; atol = 1.0e-12)
        end

        @testset "Relativistic Boris pusher energy conservation & guiding-center drift diagnostics" begin
            v0 = 0.6
            Bz = 2.0
            gamma_exact = 1.0 / sqrt(1.0 - v0^2) # 1.25
            tracker_rel = TestParticleTracker(
                grid;
                charge = 1.0, mass = 1.0, relativistic = true, record_history = true
            )
            pids_r = add_test_particles!(tracker_rel, [(0.0, 0.0, 0.0)], [(v0, 0.0, 0.0)])
            T_rel = 2π * gamma_exact / Bz
            n_r = 400
            dt_r = T_rel / n_r
            for _ in 1:n_r
                step_test_particles!(
                    tracker_rel, dt_r;
                    E_fn = (x, y, z, t) -> (0.0, 0.0, 0.0),
                    B_fn = (x, y, z, t) -> (0.0, 0.0, Bz)
                )
            end
            hist_r = tracker_rel.trajectories[pids_r[1]]
            st_r = last(hist_r)
            @test isapprox(st_r.x, 0.0; atol = 2.0e-3)
            @test isapprox(st_r.y, 0.0; atol = 2.0e-3)
            @test isapprox(st_r.ux, v0; atol = 2.0e-3)
            @test isapprox(st_r.uy, 0.0; atol = 2.0e-3)
            @test isapprox(st_r.mu, hist_r[2].mu; rtol = 1.0e-12)

            v_exb, v_gb = calc_guiding_center_drifts(
                1.0, 1.0, 0.0, 0.2, 0.0, (0.0, 0.2, 0.0), (0.0, 0.0, Bz), (0.1, 0.0, 0.0)
            )
            @test isapprox(v_exb[1], 0.2 / Bz; atol = 1.0e-15)
            @test isapprox(v_gb[2], 0.5 * 1.0 * 0.04 / (1.0 * Bz^2) * 0.1; atol = 1.0e-15)
        end
    end
end

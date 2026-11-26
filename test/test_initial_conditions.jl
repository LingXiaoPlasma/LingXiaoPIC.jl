# Ported from FLEKS/src/ic/* (GemIC, FadeevIC, ForceFreeIC, WaveIC, BeamIC, TopHatIC).
# Verifies the analytic equilibria (pressure balance, J = ∇×B/4π carried by the species
# drifts, J×B = ∇p, ∇·B = 0), the wave presets (lightwave polarization, Walén kick,
# ion-acoustic density perturbation), the beam split, and top-hat propagation at c.

# central finite differences of a vector field component
_fd(f, x, y, h, dim) = dim == 1 ? (f(x + h, y) - f(x - h, y)) / 2h : (f(x, y + h) - f(x, y - h)) / 2h

function _drift_current(ic, cfgs, x, y)
    J = (0.0, 0.0, 0.0)
    for (s, c) in enumerate(cfgs)
        n = LingXiaoPIC.ic_density(ic, s, c, x, y, 0.0)
        u = LingXiaoPIC.ic_drift(ic, s, c, x, y, 0.0)
        J = J .+ c.charge * n .* u
    end
    return J
end

function _curlB_over_4pi(ic, x, y; h = 1.0e-5)
    B(i) = (xx, yy) -> last(LingXiaoPIC.ic_fields(ic, xx, yy, 0.0))[i]
    jx = _fd(B(3), x, y, h, 2) / 4π
    jy = -_fd(B(3), x, y, h, 1) / 4π
    jz = (_fd(B(2), x, y, h, 1) - _fd(B(1), x, y, h, 2)) / 4π
    return (jx, jy, jz)
end

_divB(ic, x, y; h = 1.0e-5) = _fd((a, b) -> last(LingXiaoPIC.ic_fields(ic, a, b, 0.0))[1], x, y, h, 1) +
    _fd((a, b) -> last(LingXiaoPIC.ic_fields(ic, a, b, 0.0))[2], x, y, h, 2)

struct _FakeGrid
    lo::NTuple{3, Float64}
    hi::NTuple{3, Float64}
end
LingXiaoPIC.prob_lo(g::_FakeGrid, ::Int) = g.lo
LingXiaoPIC.prob_hi(g::_FakeGrid, ::Int) = g.hi

@testset "Preset initial conditions (src/ic)" begin
    let
        nu = NormalizedUnits()
        ion = SpeciesConfig(name = "i", charge = 1.0, mass = 1.0, ppc = (2, 2, 1), density = 1.0, u_th = (0.1, 0.1, 0.1))
        ele = SpeciesConfig(name = "e", charge = -1.0, mass = 0.04, ppc = (2, 2, 1), density = 0.04, u_th = (0.25, 0.25, 0.25))
        fg = _FakeGrid((-12.8, -6.4, 0.0), (12.8, 6.4, 1.0))
        ys = (-2.0, -0.7, -0.1, 0.0, 0.3, 1.1, 3.0)

        @testset "GemIC Harris: pressure balance and J = ∇×B/4π" begin
            T = 0.5
            ic = resolve_ic(GemIC(nu; b0 = 1.0, lambda = 0.5, n_b = 0.2, T_total = T, te_over_ti = 0.2), fg)
            g = LingXiaoPIC._gem_geom(ic)
            ptot = [LingXiaoPIC.gem_density(ic, g, y) * T + last(LingXiaoPIC.ic_fields(ic, 0.0, y, 0.0))[1]^2 / 8π for y in ys]
            @test maximum(ptot) - minimum(ptot) < 1.0e-12 * maximum(ptot)
            @test LingXiaoPIC.gem_density(ic, g, 0.0) ≈ 0.2 + 1 / (8π * T)
            for y in ys
                Jd = _drift_current(ic, (ion, ele), 1.3, y)
                Jc = _curlB_over_4pi(ic, 1.3, y)
                @test Jd[3] ≈ Jc[3] rtol = 1.0e-6 atol = 1.0e-10
                # current split by temperature: Te/Ti = 0.2 → ions carry 1/1.2
                ui = LingXiaoPIC.ic_drift(ic, 1, ion, 1.3, y, 0.0)[3]
                n = LingXiaoPIC.gem_density(ic, g, y)
                @test ui * n ≈ Jc[3] / 1.2 rtol = 1.0e-6 atol = 1.0e-10
            end
        end

        @testset "GemIC variants: ∇·B = 0 and consistent currents" begin
            for (variant, pert, kw) in (
                    (:harris, :modal, (;)), (:harris, :gaussian, (; gauss_x = 2.0, gauss_y = 1.0)),
                    (:double, :modal, (; gauss_x = 2.0, gauss_y = 1.0)),
                    (:reflected, :modal, (;)),
                    (:asymmetric, :modal, (; gauss_x = 2.0, gauss_y = 1.0, b1 = 1.0, b2 = 0.6, t1 = 0.5, t2 = 0.3)),
                )
                ic = resolve_ic(
                    GemIC(
                        nu; b0 = 1.0, lambda = 0.5, n_b = 0.2, T_total = 0.5, variant = variant, pert = pert,
                        apert = 0.1, kw...
                    ), fg
                )
                for (x, y) in ((0.3, 0.2), (-2.1, 1.4), (4.0, -1.7))
                    @test abs(_divB(ic, x, y)) < 1.0e-6
                end
                ic0 = resolve_ic(GemIC(nu; b0 = 1.0, lambda = 0.5, n_b = 0.2, T_total = 0.5, variant = variant, kw...), fg)
                for y in (-1.7, -0.2, 0.4, 1.9)
                    @test _drift_current(ic0, (ion, ele), 0.0, y)[3] ≈ _curlB_over_4pi(ic0, 0.0, y)[3] rtol = 1.0e-5 atol = 1.0e-9
                end
            end
            asym = resolve_ic(
                GemIC(
                    nu; b0 = 1.0, lambda = 0.5, n_b = 0.2, T_total = 0.5, variant = :asymmetric,
                    b1 = 1.0, b2 = 0.6, t1 = 0.5, t2 = 0.3
                ), fg
            )
            @test LingXiaoPIC.ic_thermal_scale(asym, 1, ion, 0.0, 0.0, 0.0)[1] != 1.0
            @test_throws ArgumentError GemIC(nu; b0 = 1.0, lambda = 0.5, n_b = 0.2, T_total = 0.5, variant = :asymmetric)
            @test_throws ArgumentError GemIC(nu; b0 = 1.0, lambda = 0.5, n_b = 0.2, T_total = 0.5, variant = :nope)
            # uniform-pressure guide field: |B|² constant
            up = resolve_ic(GemIC(nu; b0 = 1.0, lambda = 0.5, n_b = 0.2, T_total = 0.5, uniform_pressure = true, bg = 0.3), fg)
            b2s = [sum(abs2, last(LingXiaoPIC.ic_fields(up, 0.0, y, 0.0))) for y in ys]
            @test maximum(b2s) - minimum(b2s) < 1.0e-12
        end

        @testset "GemIC from physical units" begin
            us = PhysicalUnits(; L = 100u"km", c = 3000u"km/s")
            ic = GemIC(us; b0 = 20u"nT", lambda = 500u"km", n_b = 0.2u"cm^-3", T_total = 1u"keV")
            @test ic.b0 ≈ to_code(us, :magnetic_field, 20u"nT")
            @test ic.lambda ≈ 5.0
            @test_throws ArgumentError GemIC(us; b0 = 20.0, lambda = 500u"km", n_b = 0.2u"cm^-3", T_total = 1u"keV")
        end

        @testset "FadeevIC: ∇·B = 0, diamagnetic J = ∇×B/4π, J×B = ∇p" begin
            fgF = _FakeGrid((-2π, -4.0, 0.0), (2π, 4.0, 1.0))
            ε, nb, n0, b0 = 0.3, 0.2, 1.0, 1.0
            pmax = (1 + ε) / (1 - ε)
            Ttot = b0^2 * pmax / (8π * n0 * (1 - nb))
            ionF = SpeciesConfig(name = "i", charge = 1.0, mass = 1.0, u_th = ntuple(_ -> sqrt(0.5Ttot), 3))
            eleF = SpeciesConfig(name = "e", charge = -1.0, mass = 0.04, u_th = ntuple(_ -> sqrt(0.5Ttot / 0.04), 3))
            ic = resolve_ic(FadeevIC(nu; L = 1.0, eps = ε, b0 = b0, n0 = n0, nb = nb), fgF)
            icp = resolve_ic(FadeevIC(nu; L = 1.0, eps = ε, b0 = b0, n0 = n0, nb = nb, perturb = 0.05), fgF)
            for (x, y) in ((0.4, 0.3), (-1.2, -0.8), (2.5, 1.1), (3.0, 0.2))   # away from the X-point null
                @test abs(_divB(icp, x, y)) < 1.0e-6
                Jd = _drift_current(ic, (ionF, eleF), x, y)
                Jc = _curlB_over_4pi(ic, x, y)
                @test Jd[3] ≈ Jc[3] rtol = 1.0e-5 atol = 1.0e-9
                B = last(LingXiaoPIC.ic_fields(ic, x, y, 0.0))
                p(a, b) = LingXiaoPIC.ic_density(ic, 1, ionF, a, b, 0.0) * Ttot
                gradp = (_fd(p, x, y, 1.0e-5, 1), _fd(p, x, y, 1.0e-5, 2))
                JxB = (Jc[2] * B[3] - Jc[3] * B[2], Jc[3] * B[1] - Jc[1] * B[3])
                @test JxB[1] ≈ gradp[1] atol = 1.0e-8
                @test JxB[2] ≈ gradp[2] atol = 1.0e-8
            end
            @test LingXiaoPIC.ic_density(ic, 1, ionF, π, 0.0, 0.0) ≈ n0 * (nb + (1 - nb) * (1 - ε^2) / (1 - ε)^2 / pmax)
        end

        @testset "ForceFreeIC: |B| constant, J×B = 0, J = ∇×B/4π" begin
            ic = resolve_ic(ForceFreeIC(nu; lambda = 0.5, b0 = 1.0, n0 = 1.0, bg = 0.4), fg)
            Bmag = [sqrt(sum(abs2, last(LingXiaoPIC.ic_fields(ic, 0.0, y, 0.0)))) for y in ys]
            @test all(b -> isapprox(b, sqrt(1 + 0.16); rtol = 1.0e-12), Bmag)
            for y in ys
                Jd = _drift_current(ic, (ion, ele), 0.7, y)
                Jc = _curlB_over_4pi(ic, 0.7, y)
                @test all(isapprox.(Jd, Jc; rtol = 1.0e-5, atol = 1.0e-9))
                B = last(LingXiaoPIC.ic_fields(ic, 0.7, y, 0.0))
                JxB = (Jd[2] * B[3] - Jd[3] * B[2], Jd[3] * B[1] - Jd[1] * B[3], Jd[1] * B[2] - Jd[2] * B[1])
                @test maximum(abs.(JxB)) < 1.0e-9
            end
        end

        @testset "WaveIC presets" begin
            lw = resolve_ic(WaveIC(nu, :lightwave; wavelength = 10.0), fg)
            @test !LingXiaoPIC.ic_loads_particles(lw)
            for (x, y) in ((0.3, 0.1), (2.0, -1.0))
                E, B = LingXiaoPIC.ic_fields(lw, x, y, 0.0)
                k = lw.dir
                @test abs(sum(E .* k)) < 1.0e-14 && abs(sum(B .* k)) < 1.0e-14
                @test sum(abs2, E) ≈ sum(abs2, B)
                S = (E[2] * B[3] - E[3] * B[2], E[3] * B[1] - E[1] * B[3], E[1] * B[2] - E[2] * B[1])
                @test collect(S ./ sqrt(sum(abs2, S))) ≈ collect(k) atol = 1.0e-12
            end
            hw = resolve_ic(WaveIC(nu, :hybridwave; B_guide = 1.0, frac = 0.05, n_ref = 1.0, seed_E = true), fg)
            E, B = LingXiaoPIC.ic_fields(hw, 1.7, 0.0, 0.0)
            u = LingXiaoPIC.ic_drift(hw, 1, ion, 1.7, 0.0, 0.0)
            @test u[2] ≈ -B[2] / sqrt(4π) && u[3] ≈ -B[3] / sqrt(4π)                    # Walén relation
            @test collect(E) ≈ -collect((u[2] * B[3] - u[3] * B[2], u[3] * B[1] - u[1] * B[3], u[1] * B[2] - u[2] * B[1]))
            @test sqrt(B[2]^2 + B[3]^2) ≈ 0.05                                         # circular polarization
            ap = resolve_ic(WaveIC(nu, :alfvenpulse; B_guide = 1.0), fg)
            @test ap.gauss_width ≈ 0.25 * 25.6 && last(LingXiaoPIC.ic_fields(ap, 0.0, 0.0, 0.0))[2] ≈ 0.02
            @test LingXiaoPIC.ic_drift(ap, 1, ion, 0.0, 0.0, 0.0) == (0.0, 0.0, 0.0)
            ia = resolve_ic(WaveIC(nu, :ionacousticwave; pert = 0.1, aniso = 4.0), fg)
            @test LingXiaoPIC.ic_thermal_scale(ia, 1, ion, 0.0, 0.0, 0.0) == (1.0, 2.0, 2.0)
            @test_throws ArgumentError WaveIC(nu, :hybridwave; B_guide = 1.0)              # needs n_ref
            @test_throws ArgumentError WaveIC(nu, :bogus)
        end

        @testset "Grid application: ion-acoustic density, beam split, top-hat at c" begin
            grid = PICGrid(GridConfig(n_cells = (32, 4, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (2π, 1.0, 1.0)))
            # Ion-acoustic: density weight perturbation 1 + 0.1 sin(kx)
            sp = SpeciesConfig(name = "i", charge = 1.0, mass = 1.0, ppc = (4, 2, 1), density = 1.0, u_th = (0.0, 0.0, 0.0))
            sim = ExplicitPICSimulation(grid, [sp])
            apply_initial_condition!(sim, WaveIC(nu, :ionacousticwave; pert = 0.1); rng = MersenneTwister(1))
            s1 = 0.0
            s0 = 0.0
            dx = cell_size(grid, 0)
            AMReX.each_fab(sim.node_plasma[1][1]) do mfi, vbx, a
                rx, ry, rz = AMReX.bounds(vbx)
                for k in rz, j in ry, i in rx
                    x = i * dx[1]
                    s1 += a[i, j, k, iRho_] * sin(x)
                    s0 += a[i, j, k, iRho_]
                end
            end
            @test 2 * s1 / s0 ≈ 0.1 rtol = 0.05

            # Beam: exact mass fraction and momentum of the beam
            sb = SpeciesConfig(
                name = "b", charge = 1.0, mass = 1.0, ppc = (4, 4, 1), density = 1.0,
                u_bulk = (0.05, 0.0, 0.0), u_th = (0.0, 0.0, 0.0)
            )
            simb = ExplicitPICSimulation(grid, [sb])
            apply_initial_condition!(simb, BeamIC(nu; species = 1, ratio = 0.25, velocity = (0.0, 0.3, 0.0)); rng = MersenneTwister(2))
            inv = total_particle_invariants(simb.species, grid)
            vol = prod(prob_hi(grid, 0) .- prob_lo(grid, 0))
            @test inv.mass ≈ vol rtol = 1.0e-12
            @test inv.py ≈ 0.25 * vol * 0.3 rtol = 1.0e-12
            @test inv.px ≈ 0.75 * vol * 0.05 rtol = 1.0e-12
            @test_throws ArgumentError BeamIC(nu; species = 1, ratio = 1.5, velocity = (0, 0, 0))

            # Top-hat pulse: propagates at c = 1 without particles
            simt = ExplicitPICSimulation(grid, [sp])
            apply_initial_condition!(simt, TopHatIC(nu; amplitude = 1.0, x_lo = 1.0, x_hi = 2.0))
            @test AMReX.total_number_of_particles(simt.species[1].pc) == 0
            centroid(sim) = begin
                num = 0.0
                den = 0.0
                AMReX.each_fab(sim.node_E[1]) do mfi, vbx, a
                    rx, ry, rz = AMReX.bounds(vbx)
                    for k in rz, j in ry, i in rx
                        w = a[i, j, k, 2]^2
                        num += w * i * dx[1]
                        den += w
                    end
                end
                num / den
            end
            c0 = centroid(simt)
            e0 = calc_E_energy(grid, simt.node_E) + calc_B_energy(grid, simt.center_B)
            dt = 0.5 * explicit_cfl_dt(simt)
            nsteps = round(Int, 1.5 / dt)
            for _ in 1:nsteps
                step_explicit_pic!(simt, dt)
            end
            # the discontinuous pulse propagates in +x; grid dispersion slows its sharp edges
            shift = centroid(simt) - c0
            @test 0.8 * nsteps * dt < shift < 1.02 * nsteps * dt
            e1 = calc_E_energy(grid, simt.node_E) + calc_B_energy(grid, simt.center_B)
            @test e1 ≈ e0 rtol = 1.0e-2
        end

        @testset "GEM reconnection setup runs in the hybrid solver" begin
            g = PICGrid(
                GridConfig(
                    n_cells = (32, 16, 1), prob_lo = (-12.8, -6.4, 0.0), prob_hi = (12.8, 6.4, 1.0),
                    is_periodic = (true, true, true)
                )
            )
            T = 0.5
            ion_h = SpeciesConfig(
                name = "i", charge = 1.0, mass = 1.0, ppc = (4, 4, 1), density = 1.0,
                u_th = ntuple(_ -> sqrt(T), 3), quiet_start = true
            )
            sim = HybridSimulation(g, [ion_h]; solver_cfg = HybridSolverConfig(electron_temperature = 0.0, n_subcycle = 2))
            ric = apply_initial_condition!(
                sim, GemIC(
                    nu; b0 = 1.0, lambda = 0.5, n_b = 0.2, T_total = T, apert = 0.1,
                    variant = :double, gauss_x = 2.0, gauss_y = 1.0
                );
                rng = MersenneTwister(3)
            )
            @test ric isa GemIC && ric.Lx ≈ 25.6
            rho_max = AMReX.norm0(sim.node_plasma[1][1], Int32(iRho_ - 1), Int32(0))
            @test rho_max ≈ LingXiaoPIC.gem_density(ric, LingXiaoPIC._gem_geom(ric), 3.2) rtol = 0.15
            for _ in 1:3
                step_hybrid!(sim, 0.01)
            end
            @test isfinite(calc_B_energy(g, sim.center_B)) && isfinite(sim.total_plasma_energy)
        end

        @testset "UniformStateIC & ShockTubeIC (Rankine-Hugoniot)" begin
            g = PICGrid(GridConfig(n_cells = (16, 4, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (4.0, 1.0, 1.0), is_periodic = (true, true, true)))
            sp = SpeciesConfig(name = "ion", charge = 1.0, mass = 1.0, ppc = (2, 2, 1), density = 1.0, u_th = (0.1, 0.1, 0.1), quiet_start = true)

            # UniformStateIC
            uic = UniformStateIC(B0 = (0.0, 0.0, 2.0), u_bulk = (1.5, 0.0, 0.0), density = 1.2)
            E_u, B_u = LingXiaoPIC.ic_fields(uic, 1.0, 0.5, 0.0)
            @test B_u == (0.0, 0.0, 2.0)
            @test all(isapprox.(E_u, (0.0, 3.0, 0.0)))
            sim_u = HybridSimulation(g, [sp])
            apply_initial_condition!(sim_u, uic; rng = MersenneTwister(12))
            @test AMReX.norm0(sim_u.center_B[1], Int32(2), Int32(0)) ≈ 2.0

            # Rankine-Hugoniot perpendicular shock
            sic = rankine_hugoniot_perp_shock(n1 = 1.0, B1 = 1.0, T1 = 0.1, M_A = 3.0, shock_position = 2.0)
            r = sic.density_right / sic.density_left
            @test 1.0 < r < 4.0
            @test sic.B_right[3] / sic.B_left[3] ≈ r rtol = 1.0e-12
            @test sic.u_left[1] / sic.u_right[1] ≈ r rtol = 1.0e-12
            # Verify electric field continuity E_y = u_x B_z across shock
            EL, _ = LingXiaoPIC.ic_fields(sic, 0.5, 0.5, 0.0)
            ER, _ = LingXiaoPIC.ic_fields(sic, 3.5, 0.5, 0.0)
            @test EL[2] ≈ ER[2] rtol = 1.0e-12

            sim_s = HybridSimulation(g, [sp])
            apply_initial_condition!(sim_s, sic; rng = MersenneTwister(13))
            @test isfinite(calc_B_energy(g, sim_s.center_B))
        end
    end
end

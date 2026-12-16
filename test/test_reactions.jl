# Ported from FLEKS/tests/reactions, FLEKS/tests/exosphere and FLEKS/tests/ionosphereemission
# (UserSource.h, ParticlesReactions.cpp, ParticlesInit.cpp, Pic::inject_ionosphere_emission).
#
# Reaction decks run in a field-free hybrid box far from a 1 m "planet" (uniform neutrals),
# exactly like the C++ decks: lNorm = 100 km, uNorm = 100 km/s (code time unit 1 s).

using Exosphere: Exosphere, OpticalDepth, ShadowCylinder, chapman_function, photo_attenuation

const RX_US = PhysicalUnits(; L = 100u"km", c = 100u"km/s")
const RX_L = 100u"km"

function _rx_grid(; nx = 16)
    return PICGrid(
        RX_US, Domain(
            lo = (100RX_L, -0.05RX_L, -0.05RX_L), hi = (106.4RX_L, 0.05RX_L, 0.05RX_L),
            n_cells = (nx, 2, 1)
        )
    )
end

_uniform_neutrals(n0; T = 1000u"K") = exosphere(
    RX_US; planet_radius = 1u"m",
    components = [NeutralComponent(profile = :exponential, n0 = n0, H = 1.0e15u"m", T = T)]
)

_mass(sp, grid) = total_particle_invariants(sp, grid).mass
_ke(sp, grid) = total_particle_invariants(sp, grid).ke

_hybrid(grid, species; Te = 0u"eV") = _hybrid_us(grid, species, RX_US; Te = Te)
_hybrid_us(grid, species, us; Te = 0u"eV") =
    HybridSimulation(grid, species; units = us, options = HybridOptions(Te = Te, use_hall = false))

function _total_source_rate(rs, s, grid)
    tot = 0.0
    vol = cell_volume(grid, 0)
    AMReX.each_fab(rs.node_source[s][1]) do mfi, vbx, a
        rx, ry, rz = AMReX.bounds(vbx)
        # nodal values are dual-cell averages; skip duplicate periodic hi nodes
        for k in rz, j in ry, i in rx
            (i == last(rx) && grid.config.is_periodic[1]) && continue
            (j == last(ry) && grid.config.is_periodic[2]) && continue
            (grid.is_fake_2d ? k != first(rz) : (k == last(rz) && grid.config.is_periodic[3])) && continue
            tot += a[i, j, k, 1] * vol
        end
    end
    return tot
end

@testset "Reactions, exosphere & ionospheric emission (reactions, exosphere, ionosphereemission)" begin
    let
        mp = Unitful.mp

        @testset "ionneutral & stiff: A+ + N -> B+ (decay, conservation, drift inheritance)" begin
            for (k, nsteps, tol_decay, check_drift) in ((1.0e-10u"cm^3/s", 30, 0.01, true), (3.0e-8u"cm^3/s", 5, 0.02, false))
                grid = _rx_grid()
                A = Species(
                    name = "A+", mass = 16mp, n = 5u"cm^-3", velocity = (100u"km/s", 0u"km/s", 0u"km/s"),
                    temperature = 1000u"K", ppc = (20, 2, 1)
                )
                B = Species(name = "B+", mass = 32mp, n = 1.0e-6u"cm^-3", ppc = (4, 1, 1))
                sim = _hybrid(grid, [A, B])
                init_particles_maxwellian!(sim.species[1], grid; rng = MersenneTwister(1), random_pos = true)
                init_hybrid_fields!(sim; B_fn = (x, y, z) -> (0.0, 0.0, 0.0))
                rs = ReactionSet(
                    RX_US, sim; exosphere = _uniform_neutrals(1.0e15u"m^-3"),
                    chemistry = [ChemistryReaction(RX_US; reactant = 1, product = 2, neutral = 1, k = k)],
                    source_particles = SourceParticles(ppc = (4, 1, 1))
                )
                ν = to_code(RX_US, :rate_coefficient, k) * to_code(RX_US, :number_density, 1.0e15u"m^-3")
                dt = to_code(RX_US, :time, 0.1u"s")
                mA0 = _mass(sim.species[1], grid)
                n0 = mA0 / 16
                wdec = 0.0
                wcons = 0.0
                for step in 1:nsteps
                    step_with_reactions!(sim, rs, dt)
                    mA = _mass(sim.species[1], grid)
                    mB = _mass(sim.species[2], grid)
                    t = step * dt
                    exp(-ν * t) > 1.0e-3 && (wdec = max(wdec, abs(mA / mA0 - exp(-ν * t)) / exp(-ν * t)))
                    wcons = max(wcons, abs((mA / 16 + mB / 32) - n0) / n0)
                end
                @test wdec < tol_decay
                @test wcons < 0.01
                if check_drift
                    iA = total_particle_invariants(sim.species[1], grid)
                    iB = total_particle_invariants(sim.species[2], grid)
                    @test (iB.ke / iB.mass) / (iA.ke / iA.mass) ≈ 1 rtol = 0.03
                    @test iB.px / iB.mass ≈ iA.px / iA.mass rtol = 0.03
                end
            end
        end

        @testset "recombination_hybrid: n(t) = n0 / (1 + k n0 t)" begin
            grid = _rx_grid()
            O2 = Species(name = "O2+", mass = 32mp, n = 5u"cm^-3", temperature = 1000u"K", ppc = (20, 2, 1))
            sim = _hybrid(grid, [O2]; Te = 0.8617u"eV")
            init_particles_maxwellian!(sim.species[1], grid; rng = MersenneTwister(2), random_pos = true)
            init_hybrid_fields!(sim; B_fn = (x, y, z) -> (0.0, 0.0, 0.0))
            rec = Recombination(RX_US; species = 1, k0 = 0.4u"cm^3/s", temp_exp = 0.5, T_ref = 2500u"K")
            rs = ReactionSet(RX_US, sim; recombination = [rec])
            kn0 = 1.0                                   # k(1e4 K) n0 = 0.2 cm^3/s × 5 cm^-3 = 1/s
            dt = 0.05
            m0 = _mass(sim.species[1], grid)
            worst = 0.0
            for step in 1:20
                step_with_reactions!(sim, rs, dt)
                worst = max(worst, abs(_mass(sim.species[1], grid) / m0 * (1 + kn0 * step * dt) - 1))
            end
            @test worst < 0.04
        end

        @testset "cx: drifting H+ beam slows down, mass conserved" begin
            grid = _rx_grid()
            H = Species(
                name = "H+", mass = mp, n = 5u"cm^-3", velocity = (100u"km/s", 0u"km/s", 0u"km/s"),
                temperature = 1000u"K", ppc = (20, 2, 1)
            )
            sim = _hybrid(grid, [H])
            init_particles_maxwellian!(sim.species[1], grid; rng = MersenneTwister(3), random_pos = true)
            init_hybrid_fields!(sim; B_fn = (x, y, z) -> (0.0, 0.0, 0.0))
            σ = 1.5e-21u"m^2"                           # n σ u0 = 1e15 × 1.5e-21 × 1e5 = 0.15 /s
            rs = ReactionSet(
                RX_US, sim; exosphere = _uniform_neutrals(1.0e15u"m^-3"), component_species = [1],
                cx_cross_sections = fill(σ, 1, 1), source_particles = SourceParticles(ppc = (4, 1, 1))
            )
            ν0 = 0.15
            dt = 0.1
            m0 = _mass(sim.species[1], grid)
            e0 = _ke(sim.species[1], grid)
            eTh = 1.5 * ustrip(u"m^2/s^2", Unitful.k * 1000u"K" / mp)
            eBeam = 0.5 * 1.0e10 + eTh
            wm = 0.0
            we = 0.0
            for step in 1:30
                step_with_reactions!(sim, rs, dt)
                r = 1 / (1 + ν0 * step * dt)
                wm = max(wm, abs(_mass(sim.species[1], grid) / m0 - 1))
                we = max(we, abs(_ke(sim.species[1], grid) / e0 / (r + (1 - r) * eTh / eBeam) - 1))
            end
            @test wm < 0.01
            @test we < 0.03
        end

        @testset "weightfloor & sourceppc: photo-ionization source injection" begin
            grid = _rx_grid(nx = 64)
            O = Species(name = "O+", mass = 16mp, n = 0.01u"cm^-3", ppc = (20, 2, 1))
            Hb = Species(name = "H+", mass = mp, n = 5u"cm^-3", ppc = (20, 2, 1))
            sim = _hybrid(grid, [O, Hb])
            init_particles_maxwellian!(sim.species[1], grid; rng = MersenneTwister(4))
            init_particles_maxwellian!(sim.species[2], grid; rng = MersenneTwister(5))
            init_hybrid_fields!(sim; B_fn = (x, y, z) -> (0.0, 0.0, 0.0))
            exo = _uniform_neutrals(1.0e9u"m^-3")
            rs = ReactionSet(
                RX_US, sim; exosphere = exo, component_species = [1], photo_rates = [1.0e-6u"s^-1"],
                source_particles = SourceParticles(ppc = (1, 1, 1), min_weight_ratio = 1.0e-2)
            )
            mO0 = _mass(sim.species[1], grid)
            mH0 = _mass(sim.species[2], grid)
            dt = 0.1
            nsteps = 60
            for _ in 1:nsteps
                apply_reactions!(sim, rs, dt)
            end
            # S / seed = (1e-6 × 1e9 m^-3 s^-1) / 0.01 cm^-3 = 0.1 /s
            gain = _mass(sim.species[1], grid) / mO0 - 1
            @test gain ≈ 0.1 * nsteps * dt rtol = 0.06
            @test _mass(sim.species[2], grid) == mH0
            # analytic total source rate: S V (code cell volume of the fake-2D grid)
            vol = prod(grid.config.n_cells) * cell_volume(grid, 0)
            @test _total_source_rate(rs, 1, grid) ≈ to_code(RX_US, :source_rate, 1.0e3u"m^-3*s^-1") * vol rtol = 1.0e-6

            # sourceppc: without a floor every cell injects exactly ppc particles per step
            rs2 = ReactionSet(
                RX_US, sim; exosphere = exo, component_species = [1], photo_rates = [1.0e-6u"s^-1"],
                source_particles = SourceParticles(ppc = (1, 1, 1))
            )
            n_before = AMReX.total_number_of_particles(sim.species[1].pc)
            apply_reactions!(sim, rs2, dt)
            @test AMReX.total_number_of_particles(sim.species[1].pc) - n_before == 64 * 2
            @test rs2.inject_count[1] == 64 * 2
        end

        @testset "electronimpact: source rate n_n n_e <σv>" begin
            grid = _rx_grid()
            Op = Species(name = "O+", mass = 16mp, n = 5u"cm^-3", ppc = (4, 2, 1))
            sim = _hybrid(grid, [Op]; Te = 20u"eV")
            init_particles_maxwellian!(sim.species[1], grid; rng = MersenneTwister(6))
            init_hybrid_fields!(sim; B_fn = (x, y, z) -> (0.0, 0.0, 0.0))
            ei = ElectronImpact(RX_US; E_ion = 13.6u"eV", A = 1.0e-8u"cm^3/s", K = 0.5, X = 1.0)
            rs = ReactionSet(
                RX_US, sim; exosphere = _uniform_neutrals(1.0e12u"m^-3"), component_species = [1],
                electron_impact = [ei]
            )
            set_source!(rs, sim, 0.1)
            t = 20 / 13.6
            σv = 1.0e-14 * t^0.5 / (1 + t) * exp(-13.6 / 20)              # m^3/s
            S = 1.0e12 * 5.0e6 * σv                                          # m^-3 s^-1
            vol = prod(grid.config.n_cells) * cell_volume(grid, 0)
            @test _total_source_rate(rs, 1, grid) ≈ to_code(RX_US, :source_rate, S * u"m^-3*s^-1") * vol rtol = 1.0e-3
            e0 = _mass(sim.species[1], grid)
            for _ in 1:3
                apply_reactions!(sim, rs, 0.1)
            end
            @test _mass(sim.species[1], grid) > e0
        end

        @testset "chemistry: multi-species network (CX product, photo source, recombination)" begin
            grid = _rx_grid()
            Hp = Species(name = "H+", mass = mp, n = 1u"cm^-3", velocity = (50u"km/s", 0u"km/s", 0u"km/s"), ppc = (8, 2, 1))
            Op = Species(name = "O+", mass = 16mp, n = 1u"cm^-3", ppc = (8, 2, 1))
            O2p = Species(name = "O2+", mass = 32mp, n = 1u"cm^-3", ppc = (8, 2, 1))
            sim = _hybrid(grid, [Hp, Op, O2p]; Te = 1u"eV")
            for (s, seed) in zip(1:3, 7:9)
                init_particles_maxwellian!(sim.species[s], grid; rng = MersenneTwister(seed))
            end
            init_hybrid_fields!(sim; B_fn = (x, y, z) -> (0.0, 0.0, 0.0))
            exo = exosphere(
                RX_US; planet_radius = 1u"m", components = [
                    NeutralComponent(profile = :exponential, n0 = 1.0e14u"m^-3", H = 1.0e15u"m", T = 300u"K", name = "O"),
                    NeutralComponent(profile = :exponential, n0 = 1.0e14u"m^-3", H = 1.0e15u"m", T = 300u"K", name = "O2"),
                ]
            )
            chem = [
                ChemistryReaction(RX_US; reactant = 1, product = 2, neutral = 1, k = 1.0e-9u"cm^3/s"),   # H+ + O -> O+
                ChemistryReaction(RX_US; reactant = 2, product = 3, neutral = 2, k = 1.0e-9u"cm^3/s"),   # O+ + O2 -> O2+
                ChemistryReaction(RX_US; product = 2, neutral = 1, photo_rate = 1.0e-3u"s^-1"),        # O + hν -> O+
                ChemistryReaction(RX_US; reactant = 3, product = 0, k = 1.0e-7u"cm^3/s"),
            ]              # O2+ + e -> O + O
            rs = ReactionSet(RX_US, sim; exosphere = exo, chemistry = chem, source_particles = SourceParticles(ppc = (2, 1, 1)))
            m0 = [_mass(sp, grid) for sp in sim.species]
            for _ in 1:10
                step_with_reactions!(sim, rs, 0.1)
            end
            m1 = [_mass(sp, grid) for sp in sim.species]
            @test m1[1] < m0[1]                                   # H+ lost by CX
            @test m1[3] > m0[3]                                   # O2+ grows (CX production > recombination)
            @test all(isfinite, m1)
            @test_throws ArgumentError ReactionSet(
                RX_US, sim; exosphere = exo, chemistry = chem, component_species = [2, 3],
                photo_rates = [1.0e-3u"s^-1", 0u"s^-1"]
            )
            @test_throws ArgumentError ChemistryReaction(RX_US; reactant = 0, product = 0, neutral = 1, k = 1.0e-9u"cm^3/s")
        end

        @testset "exosphere: dual-cell averaged photoproduction (aligned, shifted, corona)" begin
            R, H, n0, ν = 1.5e5, 1.0e3, 1.0e12, 1.0e-3
            usx = PhysicalUnits(; L = 1.0e5u"m", c = 1.0e5u"m/s")
            P_exp = ν * n0 * 4π * (R^2 * H + 2R * H^2 + 2H^3)     # m^-3 s^-1 × m^3
            prod_rate(lo; comp, optical = nothing) = begin
                g = PICGrid(
                    usx, Domain(
                        lo = (lo, lo, lo) .* 1.0e5u"m", hi = (lo + 8, lo + 8, lo + 8) .* 1.0e5u"m",
                        n_cells = (24, 24, 24), max_grid_size = 24
                    )
                )
                sp = Species(name = "p", mass = mp, n = 1.0e3u"m^-3", ppc = (1, 1, 1))
                sim = _hybrid_us(g, [sp], usx)
                exo = exosphere(
                    usx; planet_radius = R * u"m", components = [comp], inner_radius = R * u"m",
                    optical_depth = optical
                )
                rs = ReactionSet(usx, sim; exosphere = exo, component_species = [1], photo_rates = [ν * u"s^-1"])
                set_source!(rs, sim, 0.1)
                # Σ S_code V_code → particles per second
                _total_source_rate(rs, 1, g) * usx.n0 * usx.L0^3 / usx.T0 * u"s^-1"
            end
            thin = NeutralComponent(profile = :exponential, n0 = n0 * u"m^-3", H = H * u"m", T = 300u"K")
            Pa = ustrip(u"s^-1", prod_rate(-4.0; comp = thin))
            Ps = ustrip(u"s^-1", prod_rate(-3.9; comp = thin))
            @test Pa ≈ P_exp rtol = 0.1
            @test Ps ≈ P_exp rtol = 0.1
            @test Ps ≈ Pa rtol = 0.05                                # grid invariance

            # Chamberlain corona, transparent (tiny cross section) with geometric shadow behind the planet
            H0 = 1.5e6
            cor = NeutralComponent(profile = :chamberlain, n0 = n0 * u"m^-3", H = H0 * u"m", T = 300u"K")
            od = optical_depth(usx; cross_sections = [1.0e-40u"m^2"], solar_dir = (1, 0, 0), tau_floor = 0.0)
            Pc = ustrip(u"s^-1", prod_rate(-4.0; comp = cor, optical = od))
            # independent midpoint quadrature of ν ∫ n lit dV
            nq = 160
            edges = range(-4.0e5, 4.0e5; length = nq + 1)
            cc = 0.5 .* (edges[1:(end - 1)] .+ edges[2:end])
            dv = step(edges)^3
            Pref = 0.0
            for x in cc, y in cc, z in cc
                r = sqrt(x^2 + y^2 + z^2)
                lit = r > R && !(x < 0 && y^2 + z^2 < R^2)
                lit && (Pref += n0 * exp(-H0 * (1 / R - 1 / r)) * dv)
            end
            @test Pc ≈ ν * Pref rtol = 0.05
        end

        @testset "optical depth, Chapman function & shadow cylinder attenuation" begin
            usx = PhysicalUnits(; L = 3.39e6u"m", c = 3.0e5u"m/s")
            Rp = 3.39e6
            comp = NeutralComponent(profile = :exponential, n0 = 1.0e17u"m^-3", H = 1.0e4u"m", T = 300u"K")
            σ = 1.0e-21
            exo = exosphere(
                usx; planet_radius = Rp * u"m", components = [comp],
                optical_depth = optical_depth(usx; cross_sections = [σ * u"m^2"], solar_dir = (1, 0, 0))
            )
            for rr in (1.0005, 1.001, 1.002, 1.004)
                r = rr                                             # code units (L = Rp)
                τ = 1.0e17 * exp(-(rr - 1) * Rp / 1.0e4) * σ * 1.0e4
                att = photo_attenuation(exo, LingXiaoPIC.SVector(r, 0.0, 0.0), r)
                expect = τ >= 11.5 ? 1.0e-5 : max(exp(-max(τ, 6.0e-3)), 1.0e-5)
                @test att ≈ expect rtol = 1.0e-6
                # slanted (60° SZA): τ/μ
                x = LingXiaoPIC.SVector(r * cosd(60), r * sind(60), 0.0)
                expect60 = τ / 0.5 >= 11.5 ? 1.0e-5 : max(exp(-max(τ, 6.0e-3) / 0.5), 1.0e-5)
                @test photo_attenuation(exo, x, r) ≈ expect60 rtol = 1.0e-6
                @test photo_attenuation(exo, LingXiaoPIC.SVector(-r, 0.0, 0.0), r) == 1.0e-5   # nightside
            end
            exoC = exosphere(
                usx; planet_radius = Rp * u"m", components = [comp],
                optical_depth = optical_depth(usx; cross_sections = [σ * u"m^2"], solar_dir = (1, 0, 0), chapman = true)
            )
            r = 1.004
            τ = 1.0e17 * exp(-0.004 * Rp / 1.0e4) * σ * 1.0e4
            ch = chapman_function(r * Rp / 1.0e4, 1.0)
            @test photo_attenuation(exoC, LingXiaoPIC.SVector(r, 0.0, 0.0), r) ≈ max(exp(-τ * ch), 1.0e-6) rtol = 1.0e-10
            @test chapman_function(1000.0, 1.0) ≈ 1.0 rtol = 0.03                      # overhead sun → ≈ 1/μ = 1 (fit accuracy)
            @test photo_attenuation(exoC, LingXiaoPIC.SVector(-r, 0.0, 0.0), r) < 1.0e-5
            sc = shadow_cylinder(usx; solar_dir = (1, 0, 0), radius = Rp * u"m", half_height = 10Rp * u"m")
            exoS = exosphere(usx; planet_radius = Rp * u"m", components = [comp], shadow = sc)
            @test photo_attenuation(exoS, LingXiaoPIC.SVector(-2.0, 0.5, 0.0), 2.06) == 0.0
            @test photo_attenuation(exoS, LingXiaoPIC.SVector(-2.0, 1.5, 0.0), 2.5) == 1.0
            @test photo_attenuation(exoS, LingXiaoPIC.SVector(2.0, 0.5, 0.0), 2.06) == 1.0
            @test_throws ArgumentError exosphere(
                usx; planet_radius = Rp * u"m", components = [comp], shadow = sc,
                optical_depth = optical_depth(usx; cross_sections = [σ * u"m^2"], solar_dir = (1, 0, 0))
            )
            @test stiff_factor(0.0) == 1.0 && stiff_factor(3.0) ≈ (1 - exp(-3)) / 3
            @test (@allocated stiff_factor(0.5)) == 0
        end

        @testset "ionosphereemission: shell mass, outward velocities, charge-neutral pairs" begin
            usx = PhysicalUnits(; L = 1000u"km", c = 3000u"km/s")
            R = 1000u"km"
            g = PICGrid(usx, Domain(lo = (-3R, -3R, -0.125R), hi = (3R, 3R, 0.125R), n_cells = (24, 24, 1)))
            ion = Species(name = "O+", mass = 16mp, n = 1u"cm^-3", ppc = (1, 1, 1))
            ele = Species(name = "e", charge = -1, mass = 9.109e-31u"kg", n = 1u"cm^-3", ppc = (1, 1, 1))
            sim = ExplicitPICSimulation(g, [ion, ele]; units = usx)
            em = IonosphereEmission(
                usx; radius = R, solar_dir = (1, 0, 0), noon = 1.0, night = 0.1, ppc = 4,
                rates = [1.0e24u"s^-1", 1.0e24u"s^-1"], temperatures = [1000u"K", 1.0e4u"K"]
            )
            dt = 0.1
            counts = emit_ionosphere_particles!(sim.species, g, em, dt)
            @test counts[1] > 0 && counts[1] == counts[2]
            inv_i = total_particle_invariants(sim.species[1], g)
            # emitted ion mass = rate × dt × m (code mass)
            rate_code = to_code(usx, :frequency, 1.0e24u"s^-1")
            @test inv_i.mass ≈ rate_code * dt * 16 rtol = 1.0e-10
            # outward velocities and exact charge balance
            qi = 0.0
            qe = 0.0
            nin = 0
            for (s, sp) in enumerate(sim.species), lev in 0:0
                AMReX.each_particle_tile(sp.pc, lev) do pti
                    px, py, _ = AMReX.pos_vecs(pti)
                    up = AMReX.real_vec(pti, iup_)
                    vp = AMReX.real_vec(pti, ivp_)
                    qp = AMReX.real_vec(pti, iqp_)
                    for p in 1:Int(AMReX.num_particles(pti))
                        (up[p] * px[p] + vp[p] * py[p] < 0) && (nin += 1)
                        # the particle weight qp is the signed charge of the macro-particle
                        s == 1 ? (qi += qp[p]) : (qe += qp[p])
                    end
                end
            end
            @test nin == 0
            @test qi + qe ≈ 0 atol = 1.0e-12 * abs(qi)
            W = emission_shell_weights(g, em, (0.0, 0.0, 0.0))
            wsum = Ref(0.0)
            AMReX.each_fab(W[1]) do mfi, vbx, a
                rx, ry, rz = AMReX.bounds(vbx)
                for k in rz, j in ry, i in rx
                    wsum[] += a[i, j, k, 1]
                end
            end
            @test wsum[] ≈ 1.0
        end
    end
end

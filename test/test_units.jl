# Consistent unit system: PhysicalUnits / PlanetaryUnits / NormalizedUnits,
# Unitful-based input conversion, C++ FLEKS Si2No* parity, and an SI Langmuir check.


# Independent re-implementation of C++ FLEKS NormalizationParams::calc_normalization_units
function cxx_si2no(lNormSI, uNormSI; scaling = 1.0)
    mp, e = 1.67262192369e-27, 1.602176634e-19
    mNormSI = 1.0e7 * lNormSI * (mp / e * scaling)^2
    Lnorm, Unorm, Mnorm = 100lNormSI, 100uNormSI, 1000mNormSI
    RHOnorm = Mnorm / Lnorm^3
    Bnorm = sqrt(RHOnorm) * Unorm
    Qnorm = sqrt(Mnorm * Lnorm) * Unorm
    Pnorm = RHOnorm * Unorm^2
    Jnorm = Qnorm * Unorm / Lnorm^3
    return (
        Si2NoRho = 0.001 / RHOnorm, Si2NoV = 100.0 / Unorm, Si2NoB = 1.0e4 / Bnorm,
        Si2NoP = 10.0 / Pnorm, Si2NoL = 100.0 / Lnorm, Si2NoJ = 1.0e-5 * Unorm / Jnorm,
        Si2NoE = 1.0e6 / Unorm / Bnorm,
    )
end

@testset "Unit system (PhysicalUnits / NormalizedUnits)" begin
    @testset "C++ Si2No parity" begin
        for (L, U, S) in ((6.371e6, 2.99792458e8, 1.0), (2.4397e6, 3.0e6, 1.0), (1.0e3, 1.0e7, 4.0))
            us = PhysicalUnits(; L = L * u"m", c = U * u"m/s", scaling = S)
            ref = cxx_si2no(L, U; scaling = S)
            f = si2no_factors(us)
            for k in keys(ref)
                @test getfield(f, k) ≈ getfield(ref, k) rtol = 1.0e-12
            end
            @test f.Si2NoT ≈ f.Si2NoL / f.Si2NoV rtol = 1.0e-14
        end
    end

    @testset "round trips for every kind" begin
        us = PlanetaryUnits(3389.5u"km"; c = 1.0e4u"km/s")
        samples = (
            :length => 2.0u"km", :time => 3.0u"s", :velocity => 400.0u"km/s",
            :number_density => 5.0u"cm^-3", :mass_density => 1.0e-20u"kg/m^3",
            :magnetic_field => 10.0u"nT", :electric_field => 1.0u"mV/m",
            :pressure => 1.0u"nPa", :current_density => 1.0u"nA/m^2",
            :temperature => 1.0e4u"K", :energy => 13.6u"eV", :frequency => 1.0e-6u"s^-1",
            :rate_coefficient => 1.0e-10u"cm^3/s", :cross_section => 1.0e-19u"m^2",
            :source_rate => 1.0e3u"m^-3*s^-1", :mass => 16.0u"u", :charge => 1.602176634e-19u"C",
            :resistivity => 1.0u"Ω*m", :hyper_resistivity => 1.0u"Ω*m^3",
        )
        for (kind, q) in samples
            x = to_code(us, kind, q)
            @test x isa Float64
            @test to_physical(us, kind, x, unit(q)) ≈ q rtol = 1.0e-12
        end
        @test to_code(us, :mass, 1.67262192369e-27u"kg") ≈ 1.0
        @test to_code(us, :charge, -1.602176634e-19u"C") ≈ -1.0
        @test to_code(us, :velocity, (1u"km/s", 2u"km/s", 0u"km/s")) isa NTuple{3, Float64}
        @test to_code(us, :length, 1.0u"km") ≈ 1.0 / 3389.5
    end

    @testset "temperature in K or eV" begin
        us = PhysicalUnits(; L = 1u"km")
        @test to_code(us, :temperature, 1.0u"eV") ≈ to_code(us, :temperature, 11604.518u"K") rtol = 1.0e-6
        @test to_physical(us, :temperature, to_code(us, :temperature, 2.0u"eV"), u"eV") ≈ 2.0u"eV" rtol = 1.0e-12
    end

    @testset "strictness: bare numbers and wrong dimensions" begin
        us = PhysicalUnits(; L = 1u"km")
        @test_throws ArgumentError to_code(us, :number_density, 5.0)
        @test_throws ArgumentError to_code(us, :number_density, 5.0u"km")
        @test_throws ArgumentError to_code(us, :magnetic_field, 1.0u"V/m")
        @test_throws ArgumentError to_code(us, :not_a_kind, 1.0u"m")
        @test to_code(us, :velocity, 0) == 0.0          # zero is unit-independent
        @test to_code(us, :dimensionless, 0.3) == 0.3
        nu = NormalizedUnits()
        @test to_code(nu, :number_density, 2.5) == 2.5
        @test_throws ArgumentError to_code(nu, :number_density, 5.0u"cm^-3")
        @test_throws ArgumentError to_physical(nu, :length, 1.0)
        @test_throws ArgumentError PhysicalUnits(; L = 1.0)
        @test_throws ArgumentError to_config(us, Species(n = 5.0))
        @test_throws ArgumentError to_config(us, Species())                       # neither n nor rho
        @test_throws ArgumentError to_config(us, Species(n = 1u"cm^-3", rho = 1.0e-21u"kg/m^3"))
        @test_throws ArgumentError to_config(us, SpeciesConfig())
    end

    @testset "Species / Domain / options conversion" begin
        us = PlanetaryUnits(2439.7u"km"; c = 3000u"km/s")
        # Ion inertial length d_i = c/ω_pi is 101.9 km at 5 cm^-3
        sp = Species(n = 5u"cm^-3", temperature = 10u"eV", velocity = (400u"km/s", 0u"km/s", 0u"km/s"))
        cfg = to_config(us, sp)
        d_i_code = 1 / plasma_frequency(us, sp)       # c = 1 in code units
        @test to_physical(us, :length, d_i_code, u"km") ≈ 101.85u"km" rtol = 2.0e-3
        @test cfg.u_bulk[1] ≈ 400 / 3000
        @test cfg.u_th[1] ≈ ustrip(u"m/s", sqrt(10u"eV" / Unitful.mp)) / 3.0e6 rtol = 1.0e-9

        el = Species(name = "e", charge = -1, mass = 9.1093837e-31u"kg", n = 5u"cm^-3", temperature = (1u"eV", 2u"eV", 2u"eV"))
        ecfg = to_config(us, el)
        @test ecfg.mass ≈ 1 / 1836.15267 rtol = 1.0e-6
        @test ecfg.u_th[2] / ecfg.u_th[1] ≈ sqrt(2)

        R = 2439.7u"km"
        g = to_config(us, Domain(lo = (-2R, -2R, -0.5R), hi = (2R, 2R, 0.5R), n_cells = (8, 8, 1), body_radius = R))
        @test g.prob_lo == (-2.0, -2.0, -0.5) && g.body_radius ≈ 1.0 && g.use_body

        h = to_config(us, HybridOptions(Te = 10u"eV", eta = 1.0e3u"Ω*m", use_hall = false, n_subcycle = 3))
        @test h.electron_temperature ≈ to_code(us, :temperature, 10u"eV")
        @test h.n_subcycle == 3 && !h.use_hall && h.eta_resistivity > 0
        @test_throws ArgumentError to_config(us, HybridOptions(Te = 10.0))

        # NormalizedUnits reproduces bare-number configs exactly
        nu = NormalizedUnits()
        ncfg = to_config(nu, Species(n = 2.0, mass = 4.0, charge = 2, thermal_speed = 0.1))
        @test ncfg.density == 8.0 && ncfg.u_th == (0.1, 0.1, 0.1) && ncfg.charge == 2.0
    end

    @testset "type stability of conversions" begin
        us = PhysicalUnits(; L = 1u"km")
        @test @inferred(to_code(us, :length, 1.0u"km")) isa Float64
        @test @inferred(to_code(NormalizedUnits(), :length, 1.0)) isa Float64
    end

    @testset "SI Langmuir oscillation: ω_pe = sqrt(n e² / (ε0 m_e))" begin
        n_e = 1.0u"cm^-3"
        m_e = 9.1093837015e-31u"kg"
        ωpe_SI = sqrt(n_e * Unitful.q^2 / (Unitful.ε0 * m_e)) |> u"s^-1"
        d_e = uconvert(u"km", Unitful.c0 / ωpe_SI)
        us = PhysicalUnits(; L = d_e)                         # one code length = d_e
        dom = Domain(lo = (0u"km", 0u"km", 0u"km"), hi = (2π * d_e, d_e, d_e), n_cells = (32, 2, 1))
        grid = FLEKSGrid(us, dom)
        el = Species(name = "e", charge = -1, mass = m_e, n = n_e, ppc = (2, 2, 1), quiet_start = true)
        ion = Species(name = "p", charge = 1, mass = Unitful.mp * 1.0e4, n = n_e, ppc = (2, 2, 1), quiet_start = true)
        sim = ImplicitPICSimulation(
            grid, [el, ion]; units = us,
            options = ImplicitOptions(theta = 0.5, tol = 1.0e-11, max_iter = 80)
        )
        @test sim.units === us
        init_particles_maxwellian!(sim.species[1], grid; rng = MersenneTwister(11))
        init_particles_maxwellian!(sim.species[2], grid; rng = MersenneTwister(12))
        # Linear regime: electron displacement E0/(4π n_e e) must be << dx
        dE = 1.0e-7
        init_implicit_fields!(sim; E_fn = (x, y, z) -> (dE * sin(x), 0.0, 0.0))

        dt = 0.05
        ee = Float64[calc_E_energy(grid, sim.node_E)]
        for _ in 1:90
            step_implicit_pic!(sim, dt)
            push!(ee, calc_E_energy(grid, sim.node_E))
        end
        # E energy ∝ cos²(ω t): first minimum at t = π/(2ω); refine by a parabola.
        imin = findfirst(i -> ee[i] < ee[i - 1] && ee[i] <= ee[i + 1], 2:(length(ee) - 1))
        @test imin !== nothing
        i = imin + 1
        a, b, c = ee[i - 1], ee[i], ee[i + 1]
        shift = 0.5 * (a - c) / (a - 2b + c)
        t_min = ((i - 1) + shift) * dt
        ω_code = π / (2 * t_min)
        ω_meas = ω_code / to_physical(us, :time, 1.0)
        @test ustrip(u"s^-1", ω_meas) ≈ ustrip(u"s^-1", ωpe_SI) rtol = 0.02
    end
end

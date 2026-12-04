# Planar Solar-Wind Discontinuities (TD, RD, General & HFA-Readiness)
# Ported from FLEKS DiscontinuityBC.cpp and tests/bc_discontinuity/{PARAM.in, PARAM.in.rd, validate.py}

@testset "Planar Solar-Wind Discontinuities (TD, RD & Hot Flow Anomaly Setup)" begin
    @testset "Rankine-Hugoniot startup validation, projections & target-T2 hints" begin
        st1 = [DiscontinuitySpeciesState(density = 1.0, u_bulk = (2.0, 0.0, 0.0), vth = 0.2)]
        b1 = (0.0, 0.3, 0.4) # |B1| = 0.5
        b2 = (0.0, -0.4, 0.3) # |B2| = 0.5
        vth2 = LingXiaoPIC.td_balanced_vth(st1, b1, b2, 2.0)
        st2 = [DiscontinuitySpeciesState(density = 2.0, u_bulk = (2.0, 0.4, -0.2), vth = vth2)]

        # Geometry & state arity checks
        @test_throws ArgumentError DiscontinuityBC(type = DISC_TD, normal = (0.0, 0.0, 0.0), b1 = b1, b2 = b2, state1 = st1, state2 = st2)
        @test_throws ArgumentError DiscontinuityBC(type = DISC_TD, normal = (1.0, 0.0, 0.0), width = -0.1, b1 = b1, b2 = b2, state1 = st1, state2 = st2)
        @test_throws ArgumentError DiscontinuityBC(type = DISC_TD, normal = (1.0, 0.0, 0.0), t_start = -1.0, b1 = b1, b2 = b2, state1 = st1, state2 = st2)
        @test_throws ArgumentError DiscontinuityBC(type = DISC_TD, normal = (1.0, 0.0, 0.0), b1 = b1, b2 = b2, state1 = DiscontinuitySpeciesState[], state2 = st2)
        @test_throws ArgumentError DiscontinuityBC(type = DISC_TD, normal = (1.0, 0.0, 0.0), b1 = b1, b2 = b2, state1 = st1, state2 = [st2[1], st2[1]])
        # Negative V_n (discontinuity moving outward instead of inward)
        @test_throws ArgumentError DiscontinuityBC(type = DISC_TD, normal = (-1.0, 0.0, 0.0), b1 = b1, b2 = b2, state1 = st1, state2 = st2)

        # TD Rankine-Hugoniot checks: B_n == 0, delta_u_n == 0, total pressure balance
        @test_throws ArgumentError DiscontinuityBC(type = DISC_TD, normal = (1.0, 0.0, 0.0), b1 = (0.2, 0.3, 0.4), b2 = b2, state1 = st1, state2 = st2)
        @test_throws ArgumentError DiscontinuityBC(type = DISC_TD, normal = (1.0, 0.0, 0.0), b1 = b1, b2 = (0.2, -0.4, 0.3), state1 = st1, state2 = st2)
        st2_bad_un = [DiscontinuitySpeciesState(density = 2.0, u_bulk = (2.5, 0.0, 0.0), vth = vth2)]
        @test_throws ArgumentError DiscontinuityBC(type = DISC_TD, normal = (1.0, 0.0, 0.0), b1 = b1, b2 = b2, state1 = st1, state2 = st2_bad_un)

        st2_bad_p = [DiscontinuitySpeciesState(density = 2.0, u_bulk = (2.0, 0.0, 0.0), vth = 0.2)]
        err_td = try
            DiscontinuityBC(type = DISC_TD, normal = (1.0, 0.0, 0.0), b1 = b1, b2 = b2, state1 = st1, state2 = st2_bad_p)
            nothing
        catch ex
            ex
        end
        @test err_td isa ArgumentError
        @test occursin("Hint: single-ion pressure balance requires", err_td.msg)

        # PhysicalUnits TD error hint in K and eV (with hybrid electron pressure)
        us = PhysicalUnits(; L = 100.0u"km")
        sw = Species(; name = "p", n = 5.0u"cm^-3", velocity = (400.0, 0.0, 0.0) .* u"km/s", temperature = 1.0e5u"K")
        hop = HybridOptions(; Te = 1.2e5u"K", n_ref = 5.0u"cm^-3", electron_gamma = 5 / 3)
        bad_spec = Discontinuity(;
            type = :td, normal = (1.0, 0.0, 0.0), width = 200.0u"km",
            b1 = (0.0, 5.0, 0.0) .* u"nT", b2 = (0.0, -3.0, 0.0) .* u"nT",
            state1 = sw,
            state2 = Species(; name = "p", n = 8.0u"cm^-3", velocity = (400.0, 0.0, 0.0) .* u"km/s", temperature = 1.0e5u"K"),
        )
        err_phys = try
            to_config(us, bad_spec; hybrid_options = hop)
            nothing
        catch ex
            ex
        end
        @test err_phys isa ArgumentError
        @test occursin("K", err_phys.msg) && occursin("eV", err_phys.msg)

        # Exact balanced temperature helper makes construction succeed
        t2_exact = LingXiaoPIC.td_balanced_temperature(
            us, sw, (0.0, 5.0, 0.0) .* u"nT", (0.0, -3.0, 0.0) .* u"nT", 8.0u"cm^-3";
            hybrid_options = hop,
        )
        good_spec = Discontinuity(;
            type = :td, normal = (1.0, 0.0, 0.0), width = 200.0u"km",
            b1 = (0.0, 5.0, 0.0) .* u"nT", b2 = (0.0, -3.0, 0.0) .* u"nT",
            state1 = sw,
            state2 = Species(; name = "p", n = 8.0u"cm^-3", velocity = (400.0, 0.0, 0.0) .* u"km/s", temperature = t2_exact),
        )
        dbc_good = to_config(us, good_spec; hybrid_options = hop)
        @test dbc_good.type == DISC_TD

        # Sub-tolerance numerical noise projection (exact B_n == 0 on TD, exact |B2| == |B1| on RD)
        td_proj = DiscontinuityBC(
            type = DISC_TD, normal = (1.0, 0.0, 0.0), width = 0.1,
            b1 = (1.0e-4, 0.3, 0.4), b2 = (-1.0e-4, -0.4, 0.3),
            state1 = st1,
            state2 = [DiscontinuitySpeciesState(density = 2.0, u_bulk = (2.0002, 0.4, 0.0), vth = vth2 * 1.001)],
        )
        @test abs(td_proj.b1[1]) < 1.0e-15
        @test abs(td_proj.b2[1]) < 1.0e-15
        @test td_proj.u_bulk2[1] ≈ td_proj.u_bulk1[1] atol = 1.0e-14

        # RD validation checks & auto-detected walen_sign = -1
        b1_rd = (0.4, 0.3, 0.0)
        b2_rd = (0.4, -0.3, 0.0)
        u2_minus = LingXiaoPIC.rd_walen_velocity((2.0, 0.0, 0.0), b1_rd, b2_rd, 1.0; walen_sign = -1.0)
        st2_rd_minus = [DiscontinuitySpeciesState(density = 1.0, u_bulk = u2_minus, vth = 0.2)]
        rd_auto = DiscontinuityBC(
            type = DISC_RD, normal = (1.0, 0.0, 0.0), width = 0.2,
            b1 = b1_rd, b2 = b2_rd, state1 = st1, state2 = st2_rd_minus, walen_sign = 0.0,
        )
        @test rd_auto.walen_sign == -1.0
        @test rd_auto.vn ≈ 2.0 - (-1.0) * 0.4 / sqrt(4π) atol = 1.0e-12

        # RD failure cases: B_n == 0, |B2| != |B1|, n2 != n1, T2 != T1, bad Walén jump, bad vn_override
        @test_throws ArgumentError DiscontinuityBC(type = DISC_RD, normal = (1.0, 0.0, 0.0), b1 = (0.0, 0.5, 0.0), b2 = (0.0, -0.5, 0.0), state1 = st1, state2 = st1)
        @test_throws ArgumentError DiscontinuityBC(type = DISC_RD, normal = (1.0, 0.0, 0.0), b1 = b1_rd, b2 = (0.4, -0.8, 0.0), state1 = st1, state2 = st2_rd_minus)
        @test_throws ArgumentError DiscontinuityBC(
            type = DISC_RD, normal = (1.0, 0.0, 0.0), b1 = b1_rd, b2 = b2_rd, state1 = st1,
            state2 = [DiscontinuitySpeciesState(density = 1.5, u_bulk = u2_minus, vth = 0.2)],
        )
        @test_throws ArgumentError DiscontinuityBC(
            type = DISC_RD, normal = (1.0, 0.0, 0.0), b1 = b1_rd, b2 = b2_rd, state1 = st1,
            state2 = [DiscontinuitySpeciesState(density = 1.0, u_bulk = u2_minus, vth = 0.3)],
        )
        @test_throws ArgumentError DiscontinuityBC(type = DISC_RD, normal = (1.0, 0.0, 0.0), b1 = b1_rd, b2 = b2_rd, state1 = st1, state2 = st1)
        @test_throws ArgumentError DiscontinuityBC(
            type = DISC_RD, normal = (1.0, 0.0, 0.0), b1 = b1_rd, b2 = b2_rd, state1 = st1,
            state2 = st2_rd_minus, vn_override = 9.9,
        )

        # Multi-species padding (proton + heavy alpha + zero-density trace pickup ion)
        st1_multi = [
            DiscontinuitySpeciesState(1.0, (2.0, 0.0, 0.0), 0.2, 1.0, 1.0),
            DiscontinuitySpeciesState(0.05, (2.0, 0.0, 0.0), 0.1, 4.0, 2.0),
            DiscontinuitySpeciesState(0.0, (0.0, 0.0, 0.0), 0.05, 16.0, 1.0),
        ]
        # Total thermal pressure in State 1: 1.0 * 0.04 + 0.05 * (4 * 0.01) = 0.042;
        # With equal |B1| == |B2| and padded species 2 keeping n2=0.05 and T2 = T_p2:
        # n_p2 * T_p2 + 0.05 * T_p2 = 0.042 => T_p2 = 0.042 / 2.05
        vth_p2 = sqrt(0.042 / 2.05)
        st2_short = [DiscontinuitySpeciesState(2.0, (2.0, 0.3, 0.0), vth_p2, 1.0, 1.0)]
        td_multi = DiscontinuityBC(
            type = DISC_TD, normal = (1.0, 0.0, 0.0), width = 0.1,
            b1 = b1, b2 = b2, state1 = st1_multi, state2 = st2_short,
        )
        @test length(td_multi.state2) == 3
        @test td_multi.state2[2].vth ≈ vth_p2 / sqrt(4.0) atol = 1.0e-14
        @test td_multi.state2[3].density == 0.0
    end

    @testset "Analytic profiles: 3w padding, finite-width TD pressure dip, circular RD & zero alloc" begin
        grid = PICGrid(GridConfig(n_cells = (8, 8, 1), prob_lo = (-2.0, -2.0, 0.0), prob_hi = (2.0, 2.0, 1.0), is_periodic = (false, false, true)))
        st1 = [DiscontinuitySpeciesState(1.0, (1.5, -0.5, 0.0), 0.35, 1.0, 1.0)]
        b1 = (0.3, 0.3, 0.4)
        b2 = (-0.2, -0.2, 0.6) # n = (1, -1, 0)/sqrt(2) => B_n = 0 on both sides!
        te0 = 0.03; ne0 = 1.0; ge = 5.0 / 3.0
        vth2 = LingXiaoPIC.td_balanced_vth(
            st1, b1, b2, 1.8;
            is_hybrid_pic = true, electron_temperature = te0, electron_density0 = ne0, electron_gamma = ge,
        )
        st2 = [DiscontinuitySpeciesState(1.8, (1.2, -0.8, 0.2), vth2, 1.0, 1.0)]
        td = DiscontinuityBC(
            type = DISC_TD, normal = (1.0, -1.0, 0.0), width = 0.25, t_start = 1.0,
            grid = grid, b1 = b1, b2 = b2, state1 = st1, state2 = st2,
            is_hybrid_pic = true, electron_temperature = te0, electron_density0 = ne0, electron_gamma = ge,
        )

        # 1. At t <= t_start, every corner of the domain lies >= 3*width ahead of the plane (alpha == 0)
        for x in (-2.0, 2.0), y in (-2.0, 2.0)
            @test phase_distance(td, (x, y, 0.0), 1.0) >= 3.0 * td.width - 1.0e-12
            @test alpha_at(td, (x, y, 0.0), 1.0) == 0.0
            @test eval_disc_B(td, (x, y, 0.0), 1.0) == b1
        end

        # 2. Finite-width TD total pressure P_ion(α) + P_e(α) + |B(α)|^2/(8π) is constant across the layer!
        p_ref = st1[1].density * st1[1].vth^2 + ne0 * te0 + sum(abs2, b1) / (8π)
        for t_samp in range(1.0, 4.0; length = 25)
            pos = (-1.5, 1.5, 0.0)
            b_loc = eval_disc_B(td, pos, t_samp)
            n_loc, _, vt_loc = eval_disc_species(td, 1, pos, t_samp)
            p_ion = n_loc * vt_loc^2
            p_e = (ne0 * te0) * (n_loc / ne0)^ge
            p_mag = sum(abs2, b_loc) / (8π)
            @test isapprox(p_ion + p_e + p_mag, p_ref; rtol = 1.0e-12)
        end

        # 3. 180-degree RD: |B(α)| constant everywhere, rd+ vs rd- opposite tangential handedness
        b1_rd = (0.4, 0.3, 0.0)
        b2_rd = (0.4, -0.3, 0.0)
        u2_rd = LingXiaoPIC.rd_walen_velocity((1.5, 0.0, 0.0), b1_rd, b2_rd, 1.0; walen_sign = 1.0)
        st1_rd = [DiscontinuitySpeciesState(1.0, (1.5, 0.0, 0.0), 0.15, 1.0, 1.0)]
        st2_rd = [DiscontinuitySpeciesState(1.0, u2_rd, 0.15, 1.0, 1.0)]
        rd_p = DiscontinuityBC(type = DISC_RD, normal = (1.0, 0.0, 0.0), width = 0.2, d_min = 0.0, b1 = b1_rd, b2 = b2_rd, state1 = st1_rd, state2 = st2_rd, rd_rotation_sign = 1)
        rd_m = DiscontinuityBC(type = DISC_RD, normal = (1.0, 0.0, 0.0), width = 0.2, d_min = 0.0, b1 = b1_rd, b2 = b2_rd, state1 = st1_rd, state2 = st2_rd, rd_rotation_sign = -1)
        t_mid = (3.0 * 0.2) / rd_p.vn # s == 0 at x = 0 => alpha == 0.5
        bp = eval_disc_B(rd_p, (0.0, 0.0, 0.0), t_mid)
        bm = eval_disc_B(rd_m, (0.0, 0.0, 0.0), t_mid)
        @test hypot(bp[1], bp[2], bp[3]) ≈ 0.5 atol = 1.0e-13
        @test hypot(bm[1], bm[2], bm[3]) ≈ 0.5 atol = 1.0e-13
        @test bp[3] ≈ -bm[3] atol = 1.0e-13
        @test abs(bp[3]) ≈ 0.3 atol = 1.0e-13

        # 4. HFA motional electric field convergence helper & inflow_bc_from_species mass->number density
        st1_hfa = [DiscontinuitySpeciesState(1.0, (2.0, 0.0, 0.0), 0.1, 1.0, 1.0)]
        st2_hfa = [DiscontinuitySpeciesState(1.0, (2.0, 0.0, 0.0), 0.1, 1.0, 1.0)]
        # n = (1, -1, 0)/sqrt(2), u = (2, 0, 0):
        # B1 = (0, 0, -1) => E1 = -u × B1 = (0, -2, 0) => E1 ⋅ n = +sqrt(2) > 0;
        # B1 = (0, 0, +1) => E1 = (0, +2, 0) => E1 ⋅ n = -sqrt(2) < 0 (points toward plane from s > 0)
        # B2 = (0, 0, -1) => E2 = (0, -2, 0) => E2 ⋅ n = +sqrt(2) > 0 (points toward plane from s < 0)
        td_hfa = DiscontinuityBC(
            type = DISC_TD, normal = (1.0, -1.0, 0.0), width = 0.1, d_min = 0.0,
            b1 = (0.0, 0.0, 1.0), b2 = (0.0, 0.0, -1.0), state1 = st1_hfa, state2 = st2_hfa,
        )
        conv = LingXiaoPIC.discontinuity_convection_E_normal(td_hfa)
        @test conv.converging_side1 && conv.converging_side2
        @test conv.E1_dot_n < 0.0 && conv.E2_dot_n > 0.0

        sp_he = SpeciesConfig(name = "He2+", charge = 2.0, mass = 4.0, density = 8.0, u_bulk = (1.0, 0.0, 0.0), u_th = (0.1, 0.1, 0.1))
        pbc_in = ParticleBCConfig(lo = (PBC_INFLOW, PBC_PERIODIC, PBC_PERIODIC), hi = (PBC_OUTFLOW, PBC_PERIODIC, PBC_PERIODIC))
        icfg_he = LingXiaoPIC.inflow_bc_from_species([sp_he], pbc_in)
        @test icfg_he.lo[1][1].density ≈ 2.0 # rho / m = 8 / 4

        # 5. Type stability & zero heap allocation on hot-path evaluators
        dp = LingXiaoPIC._disc_field_params(td)
        pos0 = (0.1, -0.2, 0.0)
        @test @inferred(phase_distance(td, pos0, 2.0)) isa Float64
        @test @inferred(alpha_at(td, pos0, 2.0)) isa Float64
        @test @inferred(eval_disc_B(td, pos0, 2.0)) isa NTuple{3, Float64}
        @test @inferred(eval_disc_E(td, pos0, 2.0)) isa NTuple{3, Float64}
        @test @inferred(eval_disc_species(td, 1, pos0, 2.0)) isa Tuple{Float64, NTuple{3, Float64}, Float64}
        @test @inferred(LingXiaoPIC._eval_disc_B_params(dp, pos0, 2.0)) isa NTuple{3, Float64}
        @test @inferred(LingXiaoPIC._eval_disc_E_params(dp, pos0, 2.0)) isa NTuple{3, Float64}
        eval_disc_B(td, pos0, 2.0); eval_disc_E(td, pos0, 2.0); eval_disc_species(td, 1, pos0, 2.0)
        LingXiaoPIC._eval_disc_B_params(dp, pos0, 2.0); LingXiaoPIC._eval_disc_E_params(dp, pos0, 2.0)
        @test @allocated(eval_disc_B(td, pos0, 2.0)) == 0
        @test @allocated(eval_disc_E(td, pos0, 2.0)) == 0
        @test @allocated(eval_disc_species(td, 1, pos0, 2.0)) == 0
        @test @allocated(LingXiaoPIC._eval_disc_B_params(dp, pos0, 2.0)) == 0
        @test @allocated(LingXiaoPIC._eval_disc_E_params(dp, pos0, 2.0)) == 0
    end

    @testset "Ported FLEKS 2D 45-degree Tilted TD Hybrid-PIC Propagation" begin
        # Mirrors FLEKS/tests/bc_discontinuity/PARAM.in in PhysicalUnits
        us = PhysicalUnits(; L = 100.0u"km")
        dom = Domain(;
            lo = (-1600.0u"km", -1600.0u"km", 0.0u"km"),
            hi = (1600.0u"km", 1600.0u"km", 100.0u"km"),
            n_cells = (24, 24, 1),
            periodic = (false, false, true),
            max_grid_size = 24,
        )
        grid = PICGrid(to_config(us, dom))
        sw1 = Species(;
            name = "p",
            n = 5.0u"cm^-3",
            velocity = (400.0, -150.0, 0.0) .* u"km/s",
            temperature = 1.0e5u"K",
            ppc = (3, 3, 1),
        )
        b1_phys = (3.0, 3.0, 4.0) .* u"nT"
        b2_phys = (-2.0, -2.0, 6.0) .* u"nT"
        t2_phys = LingXiaoPIC.td_balanced_temperature(us, sw1, b1_phys, b2_phys, 8.0u"cm^-3")
        @test isapprox(Unitful.ustrip(u"K", t2_phys), 26476.42; rtol = 2.0e-3)

        disc_spec = Discontinuity(;
            type = :td,
            normal = (1.0, -1.0, 0.0),
            width = 200.0u"km",
            t_start = 0.0u"s",
            b1 = b1_phys,
            b2 = b2_phys,
            state2 = Species(;
                name = "p",
                n = 8.0u"cm^-3",
                velocity = (350.0, -200.0, 20.0) .* u"km/s",
                temperature = t2_phys,
            ),
        )
        b1_c = to_code(us, :magnetic_field, b1_phys)
        u1_c = to_code(us, :velocity, (400.0, -150.0, 0.0) .* u"km/s")
        e1_c = (
            -(u1_c[2] * b1_c[3] - u1_c[3] * b1_c[2]),
            -(u1_c[3] * b1_c[1] - u1_c[1] * b1_c[3]),
            -(u1_c[1] * b1_c[2] - u1_c[2] * b1_c[1]),
        )
        fbc = FieldBCConfig(
            lo = (BC_INFLOW, BC_OUTFLOW, BC_PERIODIC),
            hi = (BC_OUTFLOW, BC_INFLOW, BC_PERIODIC),
            fixed_B_lo = (b1_c, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
            fixed_B_hi = ((0.0, 0.0, 0.0), b1_c, (0.0, 0.0, 0.0)),
            fixed_E_lo = (e1_c, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
            fixed_E_hi = ((0.0, 0.0, 0.0), e1_c, (0.0, 0.0, 0.0)),
        )
        pbc = ParticleBCConfig(
            lo = (PBC_INFLOW, PBC_OUTFLOW, PBC_PERIODIC),
            hi = (PBC_OUTFLOW, PBC_INFLOW, PBC_PERIODIC),
        )
        hopts = HybridOptions(
            use_predictor_corrector = false,
            use_rk4 = true,
            n_subcycle = 2,
            use_hall = false,
            use_upwind = true,
            smooth_moments = true,
            n_smooth_moments = 1,
        )
        sim = HybridSimulation(
            grid, [sw1];
            units = us, options = hopts, field_bc = fbc, part_bc = pbc,
            disc_bc = disc_spec, bc_rng = MersenneTwister(2026),
        )
        @test sim.has_inflow_injection
        init_particles_maxwellian!(sim.species[1], grid; rng = MersenneTwister(101))
        init_hybrid_fields!(sim)

        dt_code = to_code(us, :time, 0.25u"s")
        for _ in 1:28 # t_final = 7.0 s
            step_hybrid!(sim, dt_code)
        end

        b2_c = sim.disc_bc.b2
        n1_c = sim.disc_bc.state1[1].density
        n2_c = sim.disc_bc.state2[1].density
        s2_inv = 1.0 / sqrt(2.0)

        # Sample upstream (s > 5*width, State 1) vs behind TD front (s < -3*width, State 2)
        bz_up = Float64[]; bz_dn = Float64[]
        bn_all = Float64[]
        rho_up = Float64[]; rho_dn = Float64[]
        plo = prob_lo(grid, 0); dx = cell_size(grid, 0)
        AMReX.each_fab(sim.center_B[1]) do mfi, vbx, arr_b
            arr_m = AMReX.array4(sim.node_plasma[2][1], mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            for k in rz, j in ry, i in rx
                # Exclude 2-cell outflow edge margin
                (i >= last(rx) - 1 || j <= first(ry) + 1) && continue
                xc = plo[1] + (i + 0.5) * dx[1]
                yc = plo[2] + (j + 0.5) * dx[2]
                s_loc = phase_distance(sim.disc_bc, (xc, yc, 0.0), sim.time)
                bx = arr_b[i, j, k, 1]; by = arr_b[i, j, k, 2]; bz = arr_b[i, j, k, 3]
                push!(bn_all, abs((bx - by) * s2_inv))
                if s_loc > 4.0 * sim.disc_bc.width
                    push!(bz_up, bz)
                    push!(rho_up, arr_m[i, j, k, iRho_] / sim.species[1].mass)
                elseif s_loc < -2.5 * sim.disc_bc.width
                    push!(bz_dn, bz)
                    push!(rho_dn, arr_m[i, j, k, iRho_] / sim.species[1].mass)
                end
            end
        end
        @test !isempty(bz_up) && !isempty(bz_dn)
        @test isapprox(sum(bz_up) / length(bz_up), b1_c[3]; rtol = 0.08)
        @test isapprox(sum(bz_dn) / length(bz_dn), b2_c[3]; rtol = 0.12)
        @test isapprox(sum(rho_up) / length(rho_up), n1_c; rtol = 0.12)
        @test isapprox(sum(rho_dn) / length(rho_dn), n2_c; rtol = 0.15)
        @test sum(bn_all) / length(bn_all) < 0.12 * hypot(b2_c...)
    end

    @testset "Ported FLEKS 180-degree RD Hybrid-PIC Propagation" begin
        # Mirrors FLEKS/tests/bc_discontinuity/PARAM.in.rd in 1D-like Fake-2D setup
        us = PhysicalUnits(; L = 100.0u"km")
        dom = Domain(;
            lo = (-1600.0u"km", -200.0u"km", 0.0u"km"),
            hi = (1600.0u"km", 200.0u"km", 100.0u"km"),
            n_cells = (32, 4, 1),
            periodic = (false, true, true),
            max_grid_size = 32,
        )
        grid = PICGrid(to_config(us, dom))
        u1_phys = (400.0, 0.0, 0.0) .* u"km/s"
        b1_phys = (4.0, 3.0, 0.0) .* u"nT"
        b2_phys = (4.0, -3.0, 0.0) .* u"nT"
        sw1 = Species(; name = "p", n = 5.0u"cm^-3", velocity = u1_phys, temperature = 1.0e5u"K", ppc = (4, 4, 1))
        u2_phys = LingXiaoPIC.rd_walen_velocity(us, u1_phys, b1_phys, b2_phys, sw1; walen_sign = 1.0)

        disc_spec = Discontinuity(;
            type = :rd_plus,
            normal = (1.0, 0.0, 0.0),
            width = 300.0u"km",
            t_start = 0.0u"s",
            b1 = b1_phys,
            b2 = b2_phys,
            state2 = Species(; name = "p", n = 5.0u"cm^-3", velocity = u2_phys, temperature = 1.0e5u"K"),
            walen_sign = 1.0,
        )
        fbc = FieldBCConfig(
            lo = (BC_INFLOW, BC_PERIODIC, BC_PERIODIC),
            hi = (BC_OUTFLOW, BC_PERIODIC, BC_PERIODIC),
            fixed_B_lo = (to_code(us, :magnetic_field, b1_phys), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        )
        pbc = ParticleBCConfig(
            lo = (PBC_INFLOW, PBC_PERIODIC, PBC_PERIODIC),
            hi = (PBC_OUTFLOW, PBC_PERIODIC, PBC_PERIODIC),
        )
        hopts = HybridOptions(
            use_predictor_corrector = false, use_rk4 = true, n_subcycle = 2,
            use_hall = false, use_upwind = true, smooth_moments = true, n_smooth_moments = 1,
        )
        sim = HybridSimulation(
            grid, [sw1];
            units = us, options = hopts, field_bc = fbc, part_bc = pbc,
            disc_bc = disc_spec, bc_rng = MersenneTwister(3030),
        )
        init_particles_maxwellian!(sim.species[1], grid; rng = MersenneTwister(303))
        init_hybrid_fields!(sim)

        dt_code = to_code(us, :time, 0.25u"s")
        for _ in 1:24 # t_final = 6.0 s
            step_hybrid!(sim, dt_code)
        end

        b1_c = sim.disc_bc.b1
        b2_c = sim.disc_bc.b2
        b_mag_target = hypot(b1_c...)
        by_up = Float64[]; by_dn = Float64[]
        uy_up = Float64[]; uy_dn = Float64[]
        bmag_min = Inf
        max_bz = 0.0
        plo = prob_lo(grid, 0); dx = cell_size(grid, 0)
        AMReX.each_fab(sim.center_B[1]) do mfi, vbx, arr_b
            arr_m = AMReX.array4(sim.node_plasma[2][1], mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            for k in rz, j in ry, i in rx
                i >= last(rx) - 1 && continue
                xc = plo[1] + (i + 0.5) * dx[1]
                s_loc = phase_distance(sim.disc_bc, (xc, 0.0, 0.0), sim.time)
                bx = arr_b[i, j, k, 1]; by = arr_b[i, j, k, 2]; bz = arr_b[i, j, k, 3]
                bm = hypot(bx, by, bz)
                bm < bmag_min && (bmag_min = bm)
                abs(bz) > max_bz && (max_bz = abs(bz))
                rho = max(arr_m[i, j, k, iRho_], 1.0e-30)
                uy = arr_m[i, j, k, iUy_] / rho
                if s_loc > 3.5 * sim.disc_bc.width
                    push!(by_up, by); push!(uy_up, uy)
                elseif s_loc < -1.5 * sim.disc_bc.width
                    push!(by_dn, by); push!(uy_dn, uy)
                end
            end
        end
        @test !isempty(by_up) && !isempty(by_dn)
        @test isapprox(sum(by_up) / length(by_up), b1_c[2]; rtol = 0.1)
        @test isapprox(sum(by_dn) / length(by_dn), b2_c[2]; rtol = 0.15)
        # Out-of-plane Bz develops inside the 180-deg circular rotation so |B| does not collapse to |Bx|
        @test max_bz > 0.25 * abs(b1_c[2])
        @test bmag_min > 0.88 * b_mag_target
        # Verify Walén velocity jump sign and magnitude
        du_y_expected = sim.disc_bc.u_bulk2[2] - sim.disc_bc.u_bulk1[2]
        du_y_meas = (sum(uy_dn) / length(uy_dn)) - (sum(uy_up) / length(uy_up))
        @test isapprox(du_y_meas, du_y_expected; rtol = 0.25)
    end

    @testset "Planetary HFA Readiness: Delayed TD + Dipole B0 + PC + Checkpoint Restart" begin
        gcfg = GridConfig(
            n_cells = (12, 12, 1),
            prob_lo = (-3.0, -3.0, 0.0),
            prob_hi = (3.0, 3.0, 1.0),
            is_periodic = (false, false, true),
            max_grid_size = 12,
            use_body = true,
            body_radius = 0.8,
            body_field_bc = BODY_CONDUCTING,
        )
        grid = PICGrid(gcfg)
        b_dip = IntrinsicBField(; dipole = DipoleB0((0.0, 0.0, 0.0), (0.0, 0.0, -0.5)))
        sp_cfg = SpeciesConfig(
            name = "sw_p", charge = 1.0, mass = 1.0, ppc = (2, 2, 1),
            density = 1.0, u_bulk = (1.5, 0.0, 0.0), u_th = (0.15, 0.15, 0.15),
        )
        st1 = [DiscontinuitySpeciesState(1.0, (1.5, 0.0, 0.0), 0.15, 1.0, 1.0)]
        st2 = [DiscontinuitySpeciesState(1.0, (1.5, 0.0, 0.0), 0.15, 1.0, 1.0)]
        disc = DiscontinuityBC(
            type = DISC_TD, normal = (1.0, -0.5, 0.0), width = 0.2, t_start = 0.1,
            grid = grid, b1 = (0.0, 0.0, 0.4), b2 = (0.0, 0.0, -0.4),
            state1 = st1, state2 = st2, is_hybrid_pic = true,
        )
        fbc = FieldBCConfig(
            lo = (BC_INFLOW, BC_OUTFLOW, BC_PERIODIC),
            hi = (BC_OUTFLOW, BC_OUTFLOW, BC_PERIODIC),
            body_mode = BODY_CONDUCTING,
        )
        pbc = ParticleBCConfig(
            lo = (PBC_INFLOW, PBC_OUTFLOW, PBC_PERIODIC),
            hi = (PBC_OUTFLOW, PBC_OUTFLOW, PBC_PERIODIC),
            absorb_at_body = true,
        )
        sim = HybridSimulation(
            grid, [sp_cfg];
            solver_cfg = HybridSolverConfig(use_predictor_corrector = true, use_rk4 = true, n_subcycle = 2),
            field_bc = fbc, part_bc = pbc, intrinsic_field = b_dip,
            disc_bc = disc, bc_rng = MersenneTwister(404),
        )
        init_particles_maxwellian!(sim.species[1], grid; rng = MersenneTwister(405))
        init_hybrid_fields!(sim)

        # Verify exact B_tot = B1 + B0 == B_disc(x, t) on upstream inflow ghost cells!
        plo = prob_lo(grid, 0); dx = cell_size(grid, 0)
        dlo_x = first(grid.domain_bounds[1][1])
        AMReX.each_fab(sim.center_B[1]) do mfi, _, arr_b
            arr_b0 = AMReX.array4(sim.b0.center_B0[1], mfi)
            frx, fry, frz = axes(arr_b)[1:3]
            for k in frz, j in fry, i in first(frx):(dlo_x - 1)
                pos = (plo[1] + (i + 0.5) * dx[1], plo[2] + (j + 0.5) * dx[2], 0.0)
                bd = eval_disc_B(disc, pos, sim.time)
                @test arr_b[i, j, k, 1] + arr_b0[i, j, k, 1] ≈ bd[1] atol = 1.0e-13
                @test arr_b[i, j, k, 2] + arr_b0[i, j, k, 2] ≈ bd[2] atol = 1.0e-13
                @test arr_b[i, j, k, 3] + arr_b0[i, j, k, 3] ≈ bd[3] atol = 1.0e-13
            end
        end

        # Advance across t_start = 0.1 with Predictor-Corrector enabled
        for _ in 1:5
            step_hybrid!(sim, 0.05)
        end
        @test sim.time ≈ 0.25
        @test isfinite(calc_B_energy(grid, sim.center_B))
        @test isfinite(calc_E_energy(grid, sim.node_E))

        # Save & reload checkpoint at t = 0.25 > t_start and verify ghost B1 + B0 == B_disc(x, 0.25)
        mktempdir() do tmpd
            chk_dir = joinpath(tmpd, "chk_disc")
            save_checkpoint!(sim, chk_dir)
            sim2 = HybridSimulation(
                grid, [sp_cfg];
                solver_cfg = HybridSolverConfig(use_predictor_corrector = true, use_rk4 = true, n_subcycle = 2),
                field_bc = fbc, part_bc = pbc, intrinsic_field = b_dip,
                disc_bc = disc, bc_rng = MersenneTwister(999),
            )
            load_checkpoint!(sim2, chk_dir)
            @test sim2.time ≈ 0.25
            AMReX.each_fab(sim2.center_B[1]) do mfi, _, arr_b
                arr_b0 = AMReX.array4(sim2.b0.center_B0[1], mfi)
                frx, fry, frz = axes(arr_b)[1:3]
                for k in frz, j in fry, i in first(frx):(dlo_x - 1)
                    pos = (plo[1] + (i + 0.5) * dx[1], plo[2] + (j + 0.5) * dx[2], 0.0)
                    bd = eval_disc_B(disc, pos, sim2.time)
                    @test arr_b[i, j, k, 3] + arr_b0[i, j, k, 3] ≈ bd[3] atol = 1.0e-13
                end
            end
        end
    end

    @testset "Implicit-PIC (Inhomogeneous Dirichlet Lifting) & Explicit-PIC Discontinuity" begin
        gcfg = GridConfig(
            n_cells = (12, 4, 1),
            prob_lo = (0.0, 0.0, 0.0),
            prob_hi = (3.0, 1.0, 1.0),
            is_periodic = (false, true, true),
            max_grid_size = 12,
        )
        grid = PICGrid(gcfg)
        sp_i = SpeciesConfig(name = "ions", charge = 1.0, mass = 1.0, ppc = (2, 2, 1), density = 1.0, u_bulk = (0.4, 0.0, 0.0), u_th = (0.08, 0.08, 0.08))
        sp_e = SpeciesConfig(name = "electrons", charge = -1.0, mass = 0.1, ppc = (2, 2, 1), density = 0.1, u_bulk = (0.4, 0.0, 0.0), u_th = (0.25, 0.25, 0.25))

        st1 = [
            DiscontinuitySpeciesState(1.0, (0.4, 0.0, 0.0), 0.08, 1.0, 1.0),
            DiscontinuitySpeciesState(1.0, (0.4, 0.0, 0.0), 0.25, 0.1, -1.0),
        ]
        # B1 = (0, 0, 0.5), B2 = (0, 0, -0.5) => equal |B| so n2 = 1.0 keeps exact pressure balance
        st2 = [
            DiscontinuitySpeciesState(1.0, (0.4, 0.1, 0.0), 0.08, 1.0, 1.0),
            DiscontinuitySpeciesState(1.0, (0.4, 0.1, 0.0), 0.25, 0.1, -1.0),
        ]
        disc_pic = DiscontinuityBC(
            type = DISC_TD, normal = (1.0, 0.0, 0.0), width = 0.2, t_start = 0.0,
            grid = grid, b1 = (0.0, 0.0, 0.5), b2 = (0.0, 0.0, -0.5),
            state1 = st1, state2 = st2,
        )
        fbc = FieldBCConfig(
            lo = (BC_INFLOW, BC_PERIODIC, BC_PERIODIC),
            hi = (BC_OUTFLOW, BC_PERIODIC, BC_PERIODIC),
        )
        pbc = ParticleBCConfig(
            lo = (PBC_INFLOW, PBC_PERIODIC, PBC_PERIODIC),
            hi = (PBC_OUTFLOW, PBC_PERIODIC, PBC_PERIODIC),
        )

        # 1. Implicit-PIC Mode 1 (ECsim): verify strict linearity of A_op + exact wall E^theta & E^{n+1}
        isim = ImplicitPICSimulation(
            grid, [sp_i, sp_e];
            solver_cfg = ImplicitSolverConfig(tol = 1.0e-10, precond_type = PRECOND_DILU),
            field_bc = fbc, part_bc = pbc, disc_bc = disc_pic, bc_rng = MersenneTwister(501),
        )
        @test isim.has_dirichlet_E_bc
        @test isim.has_inflow_injection
        for (k, sp) in enumerate(isim.species)
            init_particles_maxwellian!(sp, grid; rng = MersenneTwister(510 + k))
        end
        init_implicit_fields!(isim)

        # Check strict operator linearity: A(0) == 0 and A(2v) == 2*A(v)
        calc_mass_matrix!(isim, 0.05)
        dofs = LingXiaoPIC.collect_owned_node_dofs(isim, 0.05)
        ndof = 3 * length(dofs)
        A_op = LingXiaoPIC._MaxwellLinearOp(isim, 0.05, ndof, false)
        z_in = zeros(ndof); y0 = ones(ndof)
        mul!(y0, A_op, z_in)
        @test norm(y0) == 0.0
        v_in = randn(MersenneTwister(77), ndof)
        y1 = zeros(ndof); y2 = zeros(ndof)
        mul!(y1, A_op, v_in)
        mul!(y2, A_op, 2.0 .* v_in)
        @test isapprox(y2, 2.0 .* y1; rtol = 1.0e-13)

        for _ in 1:6
            step_implicit_pic!(isim, 0.05)
        end
        @test isim.last_krylov_rnorm < 1.0e-8
        # Inflow boundary node i == 0 must match eval_disc_E(disc_pic, (0, y, 0), isim.time)
        e_inflow_expected = eval_disc_E(disc_pic, (0.0, 0.5, 0.0), isim.time)
        AMReX.each_fab(isim.node_E[1]) do _, vbx, arr_e
            rx, ry, rz = AMReX.bounds(vbx)
            if 0 in rx
                for k in rz, j in ry
                    @test arr_e[0, j, k, 1] ≈ e_inflow_expected[1] atol = 1.0e-12
                    @test arr_e[0, j, k, 2] ≈ e_inflow_expected[2] atol = 1.0e-12
                    @test arr_e[0, j, k, 3] ≈ e_inflow_expected[3] atol = 1.0e-12
                end
            end
        end

        # 2. Implicit-PIC Mode 2 (charge_conserving = true) smoke check with inhomogeneous Dirichlet E
        isim_cc = ImplicitPICSimulation(
            grid, [sp_i, sp_e];
            solver_cfg = ImplicitSolverConfig(charge_conserving = true, tol = 1.0e-9, nl_tol = 1.0e-8),
            field_bc = fbc, part_bc = pbc, disc_bc = disc_pic, bc_rng = MersenneTwister(502),
        )
        for (k, sp) in enumerate(isim_cc.species)
            init_particles_maxwellian!(sp, grid; rng = MersenneTwister(520 + k))
        end
        init_implicit_fields!(isim_cc)
        step_implicit_pic!(isim_cc, 0.02)
        @test isfinite(isim_cc.last_nl_rnorm)

        # 3. Explicit-PIC discontinuity propagation
        esim = ExplicitPICSimulation(
            grid, [sp_i, sp_e];
            solver_cfg = ExplicitSolverConfig(n_subcycle = 4, use_predictor_corrector = true),
            field_bc = fbc, part_bc = pbc, disc_bc = disc_pic, bc_rng = MersenneTwister(503),
        )
        @test esim.has_inflow_injection
        for (k, sp) in enumerate(esim.species)
            init_particles_maxwellian!(sp, grid; rng = MersenneTwister(530 + k))
        end
        init_explicit_fields!(esim)
        dt_exp = 0.5 * explicit_cfl_dt(esim)
        for _ in 1:4
            step_explicit_pic!(esim, dt_exp)
        end
        e_exp_expected = eval_disc_E(disc_pic, (0.0, 0.5, 0.0), esim.time)
        AMReX.each_fab(esim.node_E[1]) do _, vbx, arr_e
            rx, ry, rz = AMReX.bounds(vbx)
            if 0 in rx
                for k in rz, j in ry
                    @test arr_e[0, j, k, 2] ≈ e_exp_expected[2] atol = 1.0e-12
                end
            end
        end
    end

    @testset "Interior TD, Density-Balanced Layer, & PC Inflow Injection Callback" begin
        # 1. Validation & geometry for interior = true and td_balance = :density
        b0 = 1.0
        va = b0 / sqrt(4π * 1.0)
        vth0 = va / sqrt(2.0) # beta_i = 1.0
        st1 = [
            DiscontinuitySpeciesState(density = 1.0, u_bulk = (10.0 * va, 0.0, 0.0), vth = vth0),
            DiscontinuitySpeciesState(density = 0.0, u_bulk = (-20.0 * va, 0.0, 0.0), vth = 8.0 * vth0),
        ]
        st2 = [
            DiscontinuitySpeciesState(density = 1.0, u_bulk = (10.0 * va, 0.0, 0.0), vth = vth0),
            DiscontinuitySpeciesState(density = 0.0, u_bulk = (-20.0 * va, 0.0, 0.0), vth = 8.0 * vth0),
        ]
        b1 = (b0, 0.0, 0.0)
        b2 = (0.0, 0.0, -b0)

        @test_throws ArgumentError DiscontinuityBC(
            type = DISC_TD, normal = (0.0, -1.0, 0.0), width = 32.0,
            interior = true, b1 = b1, b2 = b2, state1 = st1, state2 = st2,
        )
        @test_throws ArgumentError DiscontinuityBC(
            type = DISC_TD, normal = (0.0, -1.0, 0.0), width = 32.0,
            d_min = -130.0, interior = true, td_balance = :bogus,
            b1 = b1, b2 = b2, state1 = st1, state2 = st2,
        )

        # Stationary interior TD (vn = 0) with density-based pressure balance (T_e = 0)
        y_td = 130.0
        disc_stat = DiscontinuityBC(
            type = DISC_TD, normal = (0.0, -1.0, 0.0), width = 32.0,
            d_min = -y_td, interior = true, td_balance = :density,
            b1 = b1, b2 = b2, state1 = st1, state2 = st2, is_hybrid_pic = true,
        )
        @test disc_stat.vn == 0.0
        @test disc_stat.interior
        @test disc_stat.td_balance_density
        @test LingXiaoPIC.alpha_at(disc_stat, (50.0, y_td, 0.0), 0.0) ≈ 0.5 atol = 1.0e-13
        @test LingXiaoPIC.alpha_at(disc_stat, (50.0, 0.0, 0.0), 0.0) == 0.0
        @test LingXiaoPIC.alpha_at(disc_stat, (50.0, 260.0, 0.0), 0.0) == 1.0

        dparams = LingXiaoPIC._disc_field_params(disc_stat)
        for ytest in (10.0, 100.0, y_td, 160.0, 250.0)
            @test LingXiaoPIC._alpha_at_params(dparams, (50.0, ytest, 0.0), 0.0) ≈
                LingXiaoPIC.alpha_at(disc_stat, (50.0, ytest, 0.0), 0.0) atol = 1.0e-14
        end

        n_mid, _, vt_mid = LingXiaoPIC.eval_disc_species(disc_stat, 1, (50.0, y_td, 0.0), 0.0)
        @test n_mid ≈ 1.5 atol = 1.0e-12
        @test vt_mid ≈ vth0 atol = 1.0e-12
        n_fs_mid, _, _ = LingXiaoPIC.eval_disc_species(disc_stat, 2, (50.0, y_td, 0.0), 0.0)
        @test n_fs_mid == 0.0

        p_tot1 = LingXiaoPIC._compute_total_pressure(st1, b1, true, false, 0.0, 1.0, 5.0 / 3.0)
        for ytest in (105.0, 115.0, y_td, 145.0, 155.0)
            ny, _, vty = LingXiaoPIC.eval_disc_species(disc_stat, 1, (50.0, ytest, 0.0), 0.0)
            by = LingXiaoPIC.eval_disc_B(disc_stat, (50.0, ytest, 0.0), 0.0)
            ptot_y = ny * vty^2 + sum(abs2, by) / (2.0 * 4.0 * π)
            @test ptot_y ≈ p_tot1 atol = 1.0e-12
            @test vty ≈ vth0 atol = 1.0e-12
        end

        # Delayed moving interior TD with finite Te > 0 pressure balance
        te0 = 0.5 * va^2
        st_te1 = [DiscontinuitySpeciesState(density = 1.0, u_bulk = (10.0 * va, -va, 0.0), vth = vth0)]
        st_te2 = [DiscontinuitySpeciesState(density = 1.0, u_bulk = (10.0 * va, -va, 0.0), vth = vth0)]
        disc_mov = DiscontinuityBC(
            type = DISC_TD, normal = (0.0, -1.0, 0.0), width = 20.0,
            t_start = 2.0, d_min = -100.0, interior = true, td_balance = :density,
            b1 = b1, b2 = b2, state1 = st_te1, state2 = st_te2,
            is_hybrid_pic = true, electron_temperature = te0, electron_density0 = 1.0,
        )
        @test disc_mov.vn ≈ va atol = 1.0e-13
        # Parked before t_start, moves at vn * (t - t_start) afterward
        @test LingXiaoPIC.alpha_at(disc_mov, (0.0, 100.0, 0.0), 0.0) ≈ 0.5 atol = 1.0e-13
        @test LingXiaoPIC.alpha_at(disc_mov, (0.0, 100.0, 0.0), 2.0) ≈ 0.5 atol = 1.0e-13
        @test LingXiaoPIC.alpha_at(disc_mov, (0.0, 100.0 - 3.0 * va, 0.0), 5.0) ≈ 0.5 atol = 1.0e-13

        p_tot_te1 = LingXiaoPIC._compute_total_pressure(st_te1, b1, true, true, te0, 1.0, 5.0 / 3.0)
        for ytest in (80.0, 90.0, 100.0, 110.0, 120.0)
            ny, _, vty = LingXiaoPIC.eval_disc_species(disc_mov, 1, (0.0, ytest, 0.0), 0.0)
            by = LingXiaoPIC.eval_disc_B(disc_mov, (0.0, ytest, 0.0), 0.0)
            pe_y = ny^(5.0 / 3.0) * te0
            ptot_y = ny * vty^2 + pe_y + sum(abs2, by) / (2.0 * 4.0 * π)
            @test ptot_y ≈ p_tot_te1 atol = 1.0e-11
            @test vty ≈ vth0 atol = 1.0e-12
        end

        # Discontinuity physical wrapper forwards interior, d_min, td_balance
        us = PhysicalUnits(; L = 100.0u"km")
        sw = Species(; name = "p", n = 5.0u"cm^-3", velocity = (487.7, 0.0, 0.0) .* u"km/s", temperature = 1.44e5u"K")
        spec_int = Discontinuity(;
            type = :td, normal = (0, -1, 0), width = 3200.0u"km",
            d_min = -13000.0u"km", interior = true, td_balance = :density,
            b1 = (5.0, 0.0, 0.0) .* u"nT", b2 = (0.0, 0.0, -5.0) .* u"nT",
            state1 = sw, state2 = sw,
        )
        dbc_phys = to_config(us, spec_int)
        @test dbc_phys.interior
        @test dbc_phys.td_balance_density
        @test dbc_phys.d_min ≈ -130.0

        # 2. Predictor-Corrector consistency with inflow_inject_cb
        gcfg = GridConfig(
            n_cells = (8, 4, 1),
            prob_lo = (0.0, 0.0, 0.0),
            prob_hi = (8.0, 4.0, 1.0),
            is_periodic = (false, true, true),
            max_grid_size = 8,
        )
        grid = PICGrid(gcfg)
        sp1 = SpeciesConfig(
            name = "sw_p", charge = 1.0, mass = 1.0, ppc = (2, 2, 1),
            density = 1.0, u_bulk = (1.0, 0.0, 0.0), u_th = (0.2, 0.2, 0.2),
        )
        sp2 = SpeciesConfig(
            name = "beam_p", charge = 1.0, mass = 1.0, ppc = (2, 2, 1),
            density = 0.0, u_bulk = (-2.0, 0.0, 0.0), u_th = (0.2, 0.2, 0.2),
        )
        fbc = FieldBCConfig(
            lo = (BC_INFLOW, BC_PERIODIC, BC_PERIODIC),
            hi = (BC_OUTFLOW, BC_PERIODIC, BC_PERIODIC),
            fixed_B_lo = ((0.0, 0.0, 1.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
            fixed_E_lo = ((0.0, -1.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        )
        pbc = ParticleBCConfig(
            lo = (PBC_INFLOW, PBC_PERIODIC, PBC_PERIODIC),
            hi = (PBC_ABSORB, PBC_PERIODIC, PBC_PERIODIC),
        )
        sim = HybridSimulation(
            grid, [sp1, sp2];
            solver_cfg = HybridSolverConfig(use_predictor_corrector = true, n_subcycle = 2),
            field_bc = fbc, part_bc = pbc, bc_rng = MersenneTwister(17),
        )
        init_particles_maxwellian!(sim.species[1], grid; rng = MersenneTwister(18))
        init_hybrid_fields!(sim; B_fn = (x, y, z) -> (0.0, 0.0, 1.0))

        # Cold deterministic inward beam at x_hi on cells j in 0:1 only (2 cells total)
        function test_beam_cb!(s, dt_s, _tmid)
            spb = s.species[2]
            geom = geometry(s.grid, 0)
            plo_s = AMReX.prob_lo_tuple(geom)
            phi_s = AMReX.prob_hi_tuple(geom)
            dx_s = AMReX.cell_sizes(geom)
            dlo = (
                first(s.grid.domain_bounds[1][1]),
                first(s.grid.domain_bounds[1][2]),
                first(s.grid.domain_bounds[1][3]),
            )
            dhi_x = last(s.grid.domain_bounds[1][1])
            flux = 0.5 * 2.0 # n_beam * |u_x| = 1.0
            w_macro = (0.5 * prod(dx_s)) / 4.0
            area = dx_s[2] * dx_s[3]
            expected_np = (flux * area * dt_s) / w_macro
            added = 0
            AMReX.each_fab(s.center_B[1]) do mfi, vbx, _
                gidx = Int(AMReX.grid_index(mfi))
                tidx = Int(AMReX.local_tile_index(mfi))
                rx, ry, rz = AMReX.bounds(vbx)
                (dhi_x in rx) || return
                np_new = 0
                new_y = Float64[]
                for k in rz, j in ry
                    j <= 1 || continue
                    ckey = LingXiaoPIC._inflow_cell_key(1, 2, dhi_x, j, k, dlo, true)
                    acc = get(spb.inject_flux_acc, ckey, 0.0) + expected_np
                    ncnt = floor(Int, acc)
                    spb.inject_flux_acc[ckey] = acc - ncnt
                    for _ in 1:ncnt
                        push!(new_y, plo_s[2] + (j + 0.5) * dx_s[2])
                        np_new += 1
                    end
                end
                if np_new > 0
                    AMReX.ensure_tile!(spb.pc, Int32(0), Int32(gidx), Int32(tidx))
                    old_np = Int(AMReX.tile_num_particles(spb.pc, Int32(0), Int32(gidx), Int32(tidx)))
                    AMReX.resize_tile!(spb.pc, Int32(0), Int32(gidx), Int32(tidx), old_np + np_new)
                    sv = AMReX.tile_soa_views(spb.pc, 0, gidx, tidx, Val(4), Val(1))
                    for m in 1:np_new
                        dst = old_np + m
                        sv.idcpu[dst] = AMReX.pack_idcpu(spb.next_id, 0)
                        spb.next_id += 1
                        sv.px[dst] = prevfloat(phi_s[1]) - 0.1
                        sv.py[dst] = new_y[m]
                        sv.pz[dst] = 0.0
                        sv.real[1][dst] = w_macro
                        sv.real[2][dst] = -2.0
                        sv.real[3][dst] = 0.0
                        sv.real[4][dst] = 0.0
                        sv.int[1][dst] = Int32(2)
                    end
                    added += np_new
                end
            end
            added > 0 && AMReX.redistribute!(spb.pc)
            return nothing
        end

        step_hybrid!(sim, 0.25; inflow_inject_cb = test_beam_cb!)
        # 2 cells * flux(1.0) * area(1.0) * dt(0.25) / w_macro(0.125) = 4.0 -> exactly 4 particles, NOT 8!
        np_beam = Ref(0)
        AMReX.each_particle_tile(sim.species[2].pc, 0) do pti
            np_beam[] += Int(AMReX.num_particles(pti))
        end
        @test np_beam[] == 4
    end
end

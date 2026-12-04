# Ported from FLEKS/tests/intrinsic_field (IntrinsicBField.h/.cpp):
# body (analytic dipole), body_conducting, crustal (g10-only), crustal_nm2, crustal_nm2_signed,
# dipole_crustal, plus static-B0 / Lorentz-force integration and zero-allocation checks.

const B_EQ_NT = 100.0
const IFIELD_DATA = joinpath(@__DIR__, "data")

# Independent reference (C++ validate.py dipole_b0): tilted dipole in nT, r in planetary radii
function ref_dipole_nT(x, y, z; theta = 90.0, phi = 180.0, beq = B_EQ_NT)
    th, ph = deg2rad(theta), deg2rad(phi)
    mh = (-sin(th) * cos(ph), -sin(th) * sin(ph), cos(th))
    r = sqrt(x^2 + y^2 + z^2)
    rh = (x / r, y / r, z / r)
    mdr = sum(mh .* rh)
    f = beq / r^3
    return f .* (3mdr .* rh .- mh)
end

# Independent reference (C++ validate.py crustal_b0): coefficients Dict{(n,m) => (g,h)} [nT]
function ref_crustal_nT(coeffs, x, y, z; r_planet = 1.0)
    n_max = maximum(first(k) for k in keys(coeffs)) + 1
    r = sqrt(x^2 + y^2 + z^2)
    ct = z / r
    st = sqrt(max(0.0, 1 - ct^2))
    ph = atan(y, x)
    N = n_max + 2
    R = zeros(N + 1, N + 1)          # R[n+1, m+1]
    R[1, 1] = 1.0
    R[2, 1] = ct
    for n in 1:(N - 1)
        R[n + 1, n + 1] = n == 1 ? st * R[1, 1] : sqrt((n - 0.5) / n) * st * R[n, n]
        R[n + 2, n + 1] = ct * sqrt(2n + 1.0) * R[n + 1, n + 1]
    end
    for m in 0:(N - 1), l in (m + 2):N
        R[l + 1, m + 1] = (ct * (2l - 1.0) * R[l, m + 1] - R[l - 1, m + 1] * sqrt((l + m - 1.0) * (l - m - 1.0))) /
            sqrt(1.0 * l^2 - 1.0 * m^2)
    end
    arr = r_planet / max(r, r_planet)
    br = bth = bph = 0.0
    for ((n, m), (g, h)) in coeffs
        (n >= n_max || m > n) && continue
        cd = g * cos(m * ph) + h * sin(m * ph)
        drnm = m == 0 ? -sqrt((n + 1.0) * n / 2) * R[n + 1, m + 2] :
            st <= 1.0e-6 ? -sqrt((n + m + 1.0) * (n - m)) * R[n + 1, m + 2] :
            m * ct * R[n + 1, m + 1] / st - sqrt((n + m + 1.0) * (n - m)) * R[n + 1, m + 2]
        a = arr^(n + 2)
        br += (n + 1) * a * R[n + 1, m + 1] * cd
        bth -= a * drnm * cd
        st > 1.0e-6 && (bph -= a * R[n + 1, m + 1] * m / st * (-g * sin(m * ph) + h * cos(m * ph)))
    end
    cp, sp = cos(ph), sin(ph)
    return (br * st * cp + bth * ct * cp - bph * sp, br * st * sp + bth * ct * sp + bph * cp, br * ct - bth * st)
end

const CRUSTAL_NM2 = Dict((1, 0) => (100.0, 0.0), (2, 0) => (-18.0, 0.0), (2, 1) => (6.25, 3.5))

_median(v) = (s = sort(v); n = length(s); isodd(n) ? s[(n + 1) ÷ 2] : 0.5 * (s[n ÷ 2] + s[n ÷ 2 + 1]))
_relerr(a, b) = sqrt(sum(abs2, a .- b)) / max(sqrt(sum(abs2, b)), 1.0e-300)

@testset "Intrinsic magnetic field B0 (intrinsic_field)" begin
    let
        Rp = 100.0u"km"                                  # #PLANETRADIUS 1e5 m
        us = PlanetaryUnits(Rp; c = 3000u"km/s")
        bconv(b) = ustrip.(u"nT", to_physical.(Ref(us), :magnetic_field, Tuple(b)))
        dip = DipoleField(B_eq = B_EQ_NT * u"nT", r_ref = Rp, theta_deg = 90.0, phi_deg = 180.0)
        pts = [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (1.3, -0.7, 0.4), (-2.1, 1.7, -0.9), (0.6, 0.2, 3.0)]

        @testset "body: analytic tilted dipole & round-trip |B0| = B_eq at r_ref" begin
            d = to_config(us, dip)
            @test dipole_axis(90.0, 180.0) ≈ [1.0, 0.0, 0.0] atol = 1.0e-15
            errs = [_relerr(bconv(eval_dipole_b(d, p...)), ref_dipole_nT(p...)) for p in pts]
            @test maximum(errs) < 1.0e-10
            @test sqrt(sum(abs2, bconv(eval_dipole_b(d, 0.0, 1.0, 0.0)))) ≈ B_EQ_NT rtol = 1.0e-12
            @test eval_dipole_b(d, 0.0, 0.0, 0.0) == zeros(3)
            @test_throws ArgumentError to_config(us, DipoleField(B_eq = 100.0, r_ref = Rp))
        end

        @testset "crustal: g10-only file equals the axial dipole outside the planet" begin
            cr = to_config(us, CrustalField(joinpath(IFIELD_DATA, "crustal_nm1.txt"), 3; r_planet = Rp))
            d0 = to_config(us, DipoleField(B_eq = B_EQ_NT * u"nT", r_ref = Rp, theta_deg = 0.0))
            for p in pts
                @test _relerr(eval_crustal_b(cr, p...), eval_dipole_b(d0, p...)) < 1.0e-12
            end
            # Inside the planet the amplitude radius is clamped to R_p, direction kept
            bin = eval_crustal_b(cr, 0.3, 0.2, 0.1)
            @test sqrt(sum(abs2, bin)) < sqrt(sum(abs2, eval_dipole_b(d0, 0.3, 0.2, 0.1)))
        end

        @testset "crustal_nm2 (+ signed layout) vs independent reference" begin
            C, D = read_crustal_coefficients(joinpath(IFIELD_DATA, "crustal_nm2.txt"), 3)
            Cs, Ds = read_crustal_coefficients(joinpath(IFIELD_DATA, "crustal_nm2_signed.txt"), 3)
            @test C == Cs && D == Ds
            @test C[3, 2] == 6.25 && D[3, 2] == 3.5 && C[2, 1] == 100.0
            cr = to_config(us, CrustalField(r_planet = Rp, C = C, D = D))
            for p in vcat(pts, [(0.3, 0.2, 0.1), (0.0, 0.0, 2.0)])          # incl. interior & pole
                @test _relerr(bconv(eval_crustal_b(cr, p...)), ref_crustal_nT(CRUSTAL_NM2, p...)) < 1.0e-8
            end
            @test_throws ArgumentError read_crustal_coefficients(joinpath(IFIELD_DATA, "crustal_nm2.txt"), 0)
        end

        @testset "dipole_crustal: superposition" begin
            C, D = read_crustal_coefficients(joinpath(IFIELD_DATA, "crustal_nm2.txt"), 3)
            f = intrinsic_field(us; dipole = dip, crustal = CrustalField(r_planet = Rp, C = C, D = D))
            @test f isa IntrinsicBField{DipoleB0, CrustalB0}
            p = (1.3, -0.7, 0.4)
            @test eval_b0(f, p...) ≈ eval_dipole_b(f.dipole, p...) + eval_crustal_b(f.crustal, p...)
            @test eval_b0(IntrinsicBField(), p...) == zeros(3)
        end

        @testset "type stability & zero allocations" begin
            d = to_config(us, dip)
            C, D = read_crustal_coefficients(joinpath(IFIELD_DATA, "crustal_nm2.txt"), 3)
            cr = to_config(us, CrustalField(r_planet = Rp, C = C, D = D))
            f = IntrinsicBField(d, cr)
            @test @inferred(eval_dipole_b(d, 1.0, 0.5, 0.2)) isa LingXiaoPIC.SVector{3, Float64}
            @test @inferred(eval_crustal_b(cr, 1.0, 0.5, 0.2)) isa LingXiaoPIC.SVector{3, Float64}
            @test @inferred(eval_b0(f, 1.0, 0.5, 0.2)) isa LingXiaoPIC.SVector{3, Float64}
            eval_b0(f, 1.0, 0.5, 0.2)
            @test (@allocated eval_dipole_b(d, 1.0, 0.5, 0.2)) == 0
            @test (@allocated eval_crustal_b(cr, 1.0, 0.5, 0.2)) == 0
        end

        # Grid decks: 2D slice in the XY plane, 28 x 28 cells over [-3.5, 3.5] R_p
        dom(; body = false) = Domain(
            lo = (-3.5Rp, -3.5Rp, -0.125Rp), hi = (3.5Rp, 3.5Rp, 0.125Rp), n_cells = (28, 28, 1),
            body_radius = body ? Rp : nothing,
            body_field_bc = body ? BODY_CONDUCTING : BODY_NONE
        )
        plasma = Species(
            name = "H+", n = 5u"cm^-3", velocity = (100u"km/s", 0u"km/s", 0u"km/s"),
            ppc = (2, 2, 1), quiet_start = true
        )

        @testset "grid B0: nodal & cell-centered values, static, never evolved" begin
            grid = PICGrid(us, dom())
            f = intrinsic_field(us; dipole = dip)
            sim = HybridSimulation(grid, [plasma]; units = us, intrinsic_field = f)
            has_b0 = sim.b0 isa IntrinsicB0Fields
            @test has_b0
            init_particles_maxwellian!(sim.species[1], grid; rng = MersenneTwister(5))
            init_hybrid_fields!(sim; B_fn = (x, y, z) -> (0.0, 0.0, 0.0))
            plo, dx = prob_lo(grid, 0), cell_size(grid, 0)
            errs = Float64[]
            Emax = 0.0
            Eerr = 0.0
            u = to_code(us, :velocity, 100u"km/s")
            AMReX.each_fab(sim.b0.node_B0[1]) do mfi, vbx, arr
                E = AMReX.array4(sim.node_E[1], mfi)
                rx, ry, rz = AMReX.bounds(vbx)
                for k in rz, j in ry, i in rx
                    x, y = plo[1] + i * dx[1], plo[2] + j * dx[2]
                    r = hypot(x, y)
                    (0.6 < r < 3.5) || continue
                    b = (arr[i, j, k, 1], arr[i, j, k, 2], arr[i, j, k, 3])
                    push!(errs, _relerr(bconv(b), ref_dipole_nT(x, y, 0.0)))
                    # Hybrid Ohm's law with B1 = 0: E = -u × B0 = (0, u B0z, -u B0y)
                    Eref = (0.0, u * b[3], -u * b[2])
                    Emax = max(Emax, sqrt(sum(abs2, Eref)))
                    Eerr = max(Eerr, sqrt((E[i, j, k, 1] - Eref[1])^2 + (E[i, j, k, 2] - Eref[2])^2 + (E[i, j, k, 3] - Eref[3])^2))
                end
            end
            @test _median(errs) < 1.0e-6
            @test maximum(errs) < 1.0e-10
            @test Eerr < 1.0e-8 * Emax
            # cell-centred B0 also analytic; total = B1 + B0 used for the Lorentz force
            @test calc_B0_energy(grid, sim.b0) > 0
            same_tot = lorentz_node_B(sim) === sim.b0.node_B_tot
            @test same_tot
            # B0 is static and never enters Faraday's law (stepped with the inner body:
            # a bare dipole is singular at the origin, exactly as in the C++ decks)
            gb = PICGrid(us, dom(body = true))
            sb = HybridSimulation(gb, [plasma]; units = us, intrinsic_field = f)
            init_particles_maxwellian!(sb.species[1], gb; rng = MersenneTwister(8))
            init_hybrid_fields!(sb; B_fn = (x, y, z) -> (0.0, 0.0, 0.0))
            b0_before = AMReX.norm0(sb.b0.node_B0[1], Int32(0), Int32(0))
            c0_before = AMReX.norm0(sb.b0.center_B0[1], Int32(0), Int32(0))
            for _ in 1:3
                step_hybrid!(sb, 0.002)
            end
            @test AMReX.norm0(sb.b0.node_B0[1], Int32(0), Int32(0)) == b0_before
            @test AMReX.norm0(sb.b0.center_B0[1], Int32(0), Int32(0)) == c0_before
            eb1 = calc_B_energy(gb, sb.center_B)
            @test isfinite(eb1) && eb1 < 1.0e-3 * calc_B0_energy(gb, sb.b0)
        end

        @testset "body_conducting: B_tot · n = 0 on the body shell" begin
            grid = PICGrid(us, dom(body = true))
            sim = HybridSimulation(grid, [plasma]; units = us, intrinsic_field = intrinsic_field(us; dipole = dip))
            init_particles_maxwellian!(sim.species[1], grid; rng = MersenneTwister(6))
            init_hybrid_fields!(sim; B_fn = (x, y, z) -> (0.0, 0.0, 0.0))
            plo, dx = prob_lo(grid, 0), cell_size(grid, 0)
            nshell = 0
            worst = 0.0
            AMReX.each_fab(sim.node_B[1]) do mfi, vbx, arr
                ns = AMReX.iarray4(grid.node_status[1], mfi)
                a0 = AMReX.array4(sim.b0.node_B0[1], mfi)
                rx, ry, rz = AMReX.bounds(vbx)
                for k in rz, j in ry, i in rx
                    st = ns[i, j, k, 1]
                    (LingXiaoPIC.Bit.is_body(st) && !LingXiaoPIC.Bit.is_body_interior(st)) || continue
                    x, y = plo[1] + i * dx[1], plo[2] + j * dx[2]
                    r = hypot(x, y)
                    n = (x / r, y / r, 0.0)
                    bt = ntuple(c -> arr[i, j, k, c] + a0[i, j, k, c], 3)
                    worst = max(worst, abs(sum(bt .* n)) / sqrt(sum(abs2, ntuple(c -> a0[i, j, k, c], 3))))
                    nshell += 1
                end
            end
            @test nshell > 0
            @test worst < 1.0e-6
        end

        @testset "Lorentz force includes B0 in the explicit pusher" begin
            gn = PICGrid(GridConfig(n_cells = (16, 16, 1), prob_lo = (-2.0, -2.0, 0.0), prob_hi = (2.0, 2.0, 1.0)))
            sp = SpeciesConfig(
                name = "p", charge = 1.0, mass = 1.0, ppc = (1, 1, 1), density = 1.0e-8,
                u_bulk = (0.01, 0.0, 0.0), u_th = (0.0, 0.0, 0.0)
            )
            fz = IntrinsicBField(DipoleB0(LingXiaoPIC.SVector(0.0, 0.0, 0.0), LingXiaoPIC.SVector(0.0, 0.0, 1.0)), nothing)
            inv = map((nothing, fz)) do f
                sim = ExplicitPICSimulation(gn, [sp]; intrinsic_field = f)
                init_particles_maxwellian!(sim.species[1], gn; rng = MersenneTwister(7))
                init_explicit_fields!(sim)
                for _ in 1:5
                    step_explicit_pic!(sim, 0.05)
                end
                total_particle_invariants(sim.species, gn)
            end
            @test inv[1].px ≈ inv[1].mass * 0.01 rtol = 1.0e-8           # no field: free streaming
            @test abs(inv[2].px - inv[1].px) > 1.0e-3 * abs(inv[1].px)   # B0 rotates velocities
            @test inv[2].ke ≈ inv[1].ke rtol = 1.0e-4                     # magnetic force does no work
        end

        @testset "LineDipoleB0 & LineDipoleField 2D intrinsic field (C14)" begin
            ldip = LineDipoleB0((0.0, 0.0), (0.0, 1.0); r_min = 0.25)
            b1 = eval_line_dipole_b(ldip, 2.0, 0.0, 0.0)
            b2 = ldip(4.0, 0.0, 5.0)
            # 1/r^2 decay along equatorial x-axis, B_y = -m_y / r^2, B_z = 0
            @test isapprox(b1[1], 0.0; atol = 1.0e-14)
            @test isapprox(b1[2], -0.25; atol = 1.0e-14)
            @test b1[3] == 0.0
            @test isapprox(b2[2], b1[2] / 4.0; atol = 1.0e-14)
            @test b2[3] == 0.0
            # Softening at r < r_min
            @test eval_line_dipole_b(ldip, 0.05, 0.0, 0.0)[2] ≈ -16.0
            # Analytic 2D div(B) == 0 and curl_z(B) == 0 via finite differences
            h = 1.0e-5
            px, py = 1.7, -1.1
            dBxdx = (ldip(px + h, py, 0.0)[1] - ldip(px - h, py, 0.0)[1]) / (2h)
            dBydy = (ldip(px, py + h, 0.0)[2] - ldip(px, py - h, 0.0)[2]) / (2h)
            dBydx = (ldip(px + h, py, 0.0)[2] - ldip(px - h, py, 0.0)[2]) / (2h)
            dBxdy = (ldip(px, py + h, 0.0)[1] - ldip(px, py - h, 0.0)[1]) / (2h)
            @test abs(dBxdx + dBydy) < 1.0e-8
            @test abs(dBydx - dBxdy) < 1.0e-8
            # IntrinsicBField integration + LineDipoleField normalization
            ib = IntrinsicBField(; dipole = ldip)
            @test ib(px, py, 0.0) == eval_b0(ib, px, py, 0.0)
            usn = NormalizedUnits()
            ld_norm = to_config(usn, LineDipoleField(; B_eq = 2.0, r_ref = 3.0, angle_deg = 90.0))
            @test isapprox(eval_line_dipole_b(ld_norm, 3.0, 0.0, 0.0)[2], -2.0; atol = 1.0e-14)
            @test isapprox(eval_line_dipole_b(ld_norm, 0.0, 3.0, 0.0)[2], 2.0; atol = 1.0e-14)
            @test_throws ArgumentError to_config(PlanetaryUnits(100.0u"km"), LineDipoleField(; moment = (0.0, 1.0)))
            ld_phys = to_config(PlanetaryUnits(100.0u"km"), LineDipoleField(; B_eq = 100.0u"nT", r_ref = 100.0u"km", angle_deg = 90.0))
            @test ld_phys isa LineDipoleB0 && isfinite(ld_phys.moment[2])
        end
    end
end

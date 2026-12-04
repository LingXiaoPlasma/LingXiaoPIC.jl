# Tier 1 tests:
# 1. BodyParticleBCType, LogicalSheathConfig, BodyReservoirConfig & Hybrid guard
# 2. Ray-sphere hit-back & relativistic/non-relativistic barrier energy
# 3. Parker (1993) floating logical sheath benchmark + ties + thermal reflection
# 4. Self-consistent Implicit (Mode 1 & Mode 2) + Explicit logical sheath runs
# 5. FAC-aware BODY_PBC_IONO_SHEATH (3 regimes, alpha_q feedback, curl Jr sign)
# 6. BodyReservoirConfig (cut-cell refill, no density ratchet, surplus trim, OU+ExB, LineDipoleB0)
# 7. IonosphereEmission velocity modes (:half_maxwellian, :isotropic, :ambipolar)

using LinearAlgebra

@inline function _pti_views(pti)
    np = Int(AMReX.num_particles(pti))
    idv = AMReX.idcpu_vec(pti)
    pxv, pyv, pzv = AMReX.pos_vecs(pti)
    qpv = AMReX.real_vec(pti, iqp_)
    upv = AMReX.real_vec(pti, iup_)
    vpv = AMReX.real_vec(pti, ivp_)
    wpv = AMReX.real_vec(pti, iwp_)
    return (np = np, idv = idv, px = pxv, py = pyv, pz = pzv, qpv = qpv, upv = upv, vpv = vpv, wpv = wpv)
end

@testset "Tier 1 Sub-grid Body Sheath, Reservoir & Ionosphere Velocity Modes (body_tier1)" begin
    @testset "Config structs isbits, compatibility & HybridSimulation guard" begin
        @test isbits(ParticleBCConfig())
        cfg_sh_def = LogicalSheathConfig()
        cfg_res_def = BodyReservoirConfig()
        @test cfg_sh_def.reflected_bc == :specular
        @test cfg_res_def.cool_species == :electrons

        pbc_refl = ParticleBCConfig(; absorb_at_body = false)
        @test pbc_refl.body_mode == BODY_PBC_REFLECT
        pbc_compat = ParticleBCConfig(
            (PBC_PERIODIC, PBC_PERIODIC, PBC_PERIODIC),
            (PBC_PERIODIC, PBC_PERIODIC, PBC_PERIODIC),
            false,
        )
        @test pbc_compat.body_mode == BODY_PBC_REFLECT
        @test pbc_compat.absorb_at_body == false

        pbc_sh = ParticleBCConfig(; body_mode = BODY_PBC_LOGICAL_SHEATH)
        pbc_iono = ParticleBCConfig(; body_mode = BODY_PBC_IONO_SHEATH)
        @test LingXiaoPIC._is_sheath_body_pbc(pbc_sh)
        @test LingXiaoPIC._is_sheath_body_pbc(pbc_iono)
        @test !LingXiaoPIC._body_pbc_absorbs(pbc_sh)
        @test LingXiaoPIC._body_pbc_absorbs(ParticleBCConfig(; absorb_at_body = true))

        g = PICGrid(
            GridConfig(;
                n_cells = (12, 12, 1),
                prob_lo = (-1.5, -1.5, 0.0),
                prob_hi = (1.5, 1.5, 1.0),
                is_periodic = (true, true, true),
                use_body = true,
                body_center = (0.0, 0.0, 0.0),
                body_radius = 0.4,
            ),
        )
        sp_p = SpeciesConfig(; name = "p", charge = 1.0, mass = 1.0, ppc = (1, 1, 1), density = 1.0)
        @test_throws ArgumentError HybridSimulation(g, [sp_p]; part_bc = pbc_sh)
        @test_throws ArgumentError HybridSimulation(g, [sp_p]; part_bc = pbc_iono)
    end

    @testset "Ray-sphere hit-back & relativistic barrier energy" begin
        bctr = (0.0, 0.0, 0.0)
        R = 0.5
        xh, yh, zh, nx, ny, nz = LingXiaoPIC._ray_sphere_hit_back(0.6, 0.0, 0.0, 0.4, 0.0, 0.0, bctr, R, true)
        @test isapprox(xh, 0.5; atol = 1.0e-12)
        @test isapprox(yh, 0.0; atol = 1.0e-12)
        @test isapprox(nx, 1.0; atol = 1.0e-12)
        @test nz == 0.0

        xh3, yh3, zh3, nx3, ny3, nz3 = LingXiaoPIC._ray_sphere_hit_back(
            0.0, 0.0, 0.7, 0.0, 0.3, 0.3, bctr, R, false,
        )
        @test isapprox(sqrt(xh3^2 + yh3^2 + zh3^2), R; atol = 1.0e-12)
        @test isapprox(sqrt(nx3^2 + ny3^2 + nz3^2), 1.0; atol = 1.0e-12)
        @test nx3 * (0.0 - xh3) + ny3 * (0.3 - yh3) + nz3 * (0.3 - zh3) < 0.0

        # Outward velocity has zero barrier energy
        @test LingXiaoPIC._normal_barrier_energy(0.2, 0.1, 0.0, 1.0, 0.0, 0.0, 25.0, false) == 0.0
        @test LingXiaoPIC._normal_barrier_energy(0.2, 0.1, 0.0, 1.0, 0.0, 0.0, 25.0, true) == 0.0

        # Non-relativistic formula & small-u relativistic limit
        E_nr = LingXiaoPIC._normal_barrier_energy(-0.3, 0.4, 0.0, 1.0, 0.0, 0.0, 25.0, false)
        @test isapprox(E_nr, 0.5 * 0.09 / 25.0; rtol = 1.0e-13)
        E_small_nr = LingXiaoPIC._normal_barrier_energy(-1.0e-3, 5.0e-4, 0.0, 1.0, 0.0, 0.0, 10.0, false)
        E_small_rl = LingXiaoPIC._normal_barrier_energy(-1.0e-3, 5.0e-4, 0.0, 1.0, 0.0, 0.0, 10.0, true)
        @test isapprox(E_small_rl, E_small_nr; rtol = 1.0e-5)

        # Exact relativistic barrier: (gamma - gamma_perp) / |qom|
        u, v, w = -0.6, 0.4, 0.2
        E_rel = LingXiaoPIC._normal_barrier_energy(u, v, w, 1.0, 0.0, 0.0, 2.0, true)
        E_rel_ref = (sqrt(1.0 + u^2 + v^2 + w^2) - sqrt(1.0 + v^2 + w^2)) / 2.0
        @test isapprox(E_rel, E_rel_ref; rtol = 1.0e-14)
    end

    @testset "Parker (1993) floating sheath (mi/me=25), ties & thermal reflection" begin
        grid = PICGrid(
            GridConfig(;
                n_cells = (16, 16, 1),
                prob_lo = (-2.0, -2.0, 0.0),
                prob_hi = (2.0, 2.0, 1.0),
                is_periodic = (true, true, true),
                use_body = true,
                body_center = (0.0, 0.0, 0.0),
                body_radius = 0.5,
            ),
        )
        pbc = ParticleBCConfig(; body_mode = BODY_PBC_LOGICAL_SHEATH)
        cfg_sh = LogicalSheathConfig(; n_theta = 1, n_phi = 1, min_electrons_per_patch = 1)
        mi_me = 25.0
        Te = 0.04
        vte = sqrt(Te / 1.0)

        function run_parker_case(ion_flux_ratio::Float64; N_e::Int = 30000, refl_bc::Symbol = :specular, T_refl::Float64 = 0.0)
            rng = MersenneTwister(4242)
            sp_i_cfg = SpeciesConfig(; name = "i", charge = 1.0, mass = mi_me, ppc = (1, 1, 1), density = mi_me)
            sp_e_cfg = SpeciesConfig(; name = "e", charge = -1.0, mass = 1.0, ppc = (1, 1, 1), density = 1.0)
            sp_i = PicParticles(grid, sp_i_cfg, 1)
            sp_e = PicParticles(grid, sp_e_cfg, 2)

            dx = cell_size(grid, 0)
            plo = prob_lo(grid, 0)
            zmid = plo[3] + 0.5 * dx[3]
            R = 0.5
            r_in = 0.48
            dt = 0.01

            w_e = 1.0e-5
            N_i = round(Int, N_e * ion_flux_ratio)
            AMReX.ensure_tile!(sp_i.pc, Int32(0), Int32(0), Int32(0))
            AMReX.resize_tile!(sp_i.pc, Int32(0), Int32(0), Int32(0), N_i)
            sv_i = AMReX.tile_soa_views(sp_i.pc, 0, 0, 0, Val(4), Val(1))
            for p in 1:N_i
                ang = 2.0 * π * rand(rng)
                sv_i.idcpu[p] = AMReX.pack_idcpu(sp_i.next_id, 0)
                sp_i.next_id += 1
                sv_i.px[p] = r_in * cos(ang)
                sv_i.py[p] = r_in * sin(ang)
                sv_i.pz[p] = zmid
                sv_i.real[iqp_][p] = w_e
                sv_i.real[iup_][p] = -0.1 * cos(ang)
                sv_i.real[ivp_][p] = -0.1 * sin(ang)
                sv_i.real[iwp_][p] = 0.0
                sv_i.int[isupID_][p] = Int32(1)
            end

            AMReX.ensure_tile!(sp_e.pc, Int32(0), Int32(0), Int32(0))
            AMReX.resize_tile!(sp_e.pc, Int32(0), Int32(0), Int32(0), N_e)
            sv_e = AMReX.tile_soa_views(sp_e.pc, 0, 0, 0, Val(4), Val(1))
            for p in 1:N_e
                ang = 2.0 * π * rand(rng)
                nx = cos(ang); ny = sin(ang)
                vn = -vte * sqrt(-2.0 * log(max(1.0e-30, rand(rng))))
                vt = vte * randn(rng)
                sv_e.idcpu[p] = AMReX.pack_idcpu(sp_e.next_id, 0)
                sp_e.next_id += 1
                sv_e.px[p] = r_in * nx
                sv_e.py[p] = r_in * ny
                sv_e.pz[p] = zmid
                sv_e.real[iqp_][p] = -w_e
                sv_e.real[iup_][p] = vn * nx - vt * ny
                sv_e.real[ivp_][p] = vn * ny + vt * nx
                sv_e.real[iwp_][p] = vte * randn(rng)
                sv_e.int[isupID_][p] = Int32(2)
            end
            AMReX.redistribute!(sp_i.pc)
            AMReX.redistribute!(sp_e.pc)

            sh = BodySheathState(
                LogicalSheathConfig(; n_theta = 1, n_phi = 1, min_electrons_per_patch = 1, reflected_bc = refl_bc, T_reflect_e = T_refl),
                grid,
            )
            apply_body_logical_sheath!(
                sh, [sp_i, sp_e], grid, dt;
                pbc = pbc, prev_pos_fn = (s, l, g, t, p, x, y, z, u, v, w, _dt) -> begin
                    r = max(1.0e-12, sqrt(x^2 + y^2))
                    (1.04 * (x / r) * R, 1.04 * (y / r) * R, z)
                end,
                rng = MersenneTwister(99),
            )
            return sh, sp_i, sp_e
        end

        # 1. Warm equal-temp flux ratio sqrt(me/mi) = 1/5 => e*Phi/Te = 0.5*ln(25) = 1.6094
        sh1, _, _ = run_parker_case(1.0 / sqrt(mi_me))
        @test isapprox(sh1.phi_sheath[1] / Te, 1.6094; atol = 0.05)
        @test isapprox(sh1.Q_e_abs[1], sh1.Q_i_abs[1]; rtol = 1.0e-3)

        # 2. Cold-ion Bohm flux ratio sqrt(2*pi*me/mi) => e*Phi/Te = 0.5*ln(25/(2*pi)) = 0.6905
        sh2, _, _ = run_parker_case(sqrt(2.0 * π / mi_me))
        @test isapprox(sh2.phi_sheath[1] / Te, 0.6905; atol = 0.04)

        # 3. Warm-ion Bohm flux ratio sqrt(4*pi*me/mi) => e*Phi/Te = 0.5*ln(25/(4*pi)) = 0.3440
        sh3, _, sp_e_th = run_parker_case(sqrt(4.0 * π / mi_me); refl_bc = :thermal, T_refl = 0.02)
        @test isapprox(sh3.phi_sheath[1] / Te, 0.3440; atol = 0.04)
        n_refl = Int(AMReX.total_number_of_particles(sp_e_th.pc))
        @test n_refl > 0
        all_out = Ref(true)
        AMReX.each_particle_tile(sp_e_th.pc, 0) do pti
            sv = _pti_views(pti)
            for p in 1:sv.np
                AMReX.is_valid_idcpu(sv.idv[p]) || continue
                r = sqrt(sv.px[p]^2 + sv.py[p]^2)
                vr = (sv.px[p] * sv.upv[p] + sv.py[p] * sv.vpv[p]) / max(1.0e-12, r)
                if r < 0.5 || vr <= 0.0
                    all_out[] = false
                end
            end
        end
        @test all_out[]

        # 4. Exact tie-breaking on monoenergetic crossing electrons (does not absorb all tied particles)
        sp_it = PicParticles(grid, SpeciesConfig(; name = "it", charge = 1.0, mass = 25.0, ppc = (1, 1, 1), density = 25.0), 1)
        sp_et = PicParticles(grid, SpeciesConfig(; name = "et", charge = -1.0, mass = 1.0, ppc = (1, 1, 1), density = 1.0), 2)
        AMReX.ensure_tile!(sp_it.pc, Int32(0), Int32(0), Int32(0))
        AMReX.resize_tile!(sp_it.pc, Int32(0), Int32(0), Int32(0), 4)
        AMReX.ensure_tile!(sp_et.pc, Int32(0), Int32(0), Int32(0))
        AMReX.resize_tile!(sp_et.pc, Int32(0), Int32(0), Int32(0), 10)
        svi = AMReX.tile_soa_views(sp_it.pc, 0, 0, 0, Val(4), Val(1))
        sve = AMReX.tile_soa_views(sp_et.pc, 0, 0, 0, Val(4), Val(1))
        for p in 1:4
            svi.idcpu[p] = AMReX.pack_idcpu(p, 0)
            svi.px[p] = 0.48; svi.py[p] = 0.0; svi.pz[p] = 0.5
            svi.real[iqp_][p] = 1.0; svi.real[iup_][p] = -0.05; svi.real[ivp_][p] = 0.0; svi.real[iwp_][p] = 0.0
            svi.int[isupID_][p] = Int32(1)
        end
        for p in 1:10
            sve.idcpu[p] = AMReX.pack_idcpu(p, 0)
            sve.px[p] = 0.48; sve.py[p] = 0.0; sve.pz[p] = 0.5
            sve.real[iqp_][p] = -1.0; sve.real[iup_][p] = -0.2; sve.real[ivp_][p] = 0.0; sve.real[iwp_][p] = 0.0
            sve.int[isupID_][p] = Int32(2)
        end
        AMReX.redistribute!(sp_it.pc); AMReX.redistribute!(sp_et.pc)
        sh_tie = BodySheathState(cfg_sh, grid)
        apply_body_logical_sheath!(sh_tie, [sp_it, sp_et], grid, 0.01; pbc = pbc)
        @test isapprox(sh_tie.Q_e_abs[1], 4.0; atol = 1.0e-12)
        @test Int(AMReX.total_number_of_particles(sp_et.pc)) == 6
    end

    @testset "Self-consistent Implicit Mode 1/2 & Explicit BODY_PBC_LOGICAL_SHEATH" begin
        grid = PICGrid(
            GridConfig(;
                n_cells = (16, 16, 1),
                prob_lo = (-1.6, -1.6, 0.0),
                prob_hi = (1.6, 1.6, 1.0),
                is_periodic = (true, true, true),
                use_body = true,
                body_center = (0.0, 0.0, 0.0),
                body_radius = 0.35,
            ),
        )
        sp_cfgs = [
            SpeciesConfig(; name = "i", charge = 1.0, mass = 25.0, ppc = (2, 2, 1), density = 25.0, u_th = (0.04, 0.04, 0.04)),
            SpeciesConfig(; name = "e", charge = -1.0, mass = 1.0, ppc = (2, 2, 1), density = 1.0, u_th = (0.20, 0.20, 0.20)),
        ]
        sh_cfg = LogicalSheathConfig(; n_theta = 1, n_phi = 8, min_electrons_per_patch = 1)
        fbc = FieldBCConfig(; body_mode = BODY_INSULATING)

        function run_mode1_q(body_mode::BodyParticleBCType)
            sim = ImplicitPICSimulation(
                grid, sp_cfgs;
                solver_cfg = ImplicitSolverConfig(; tol = 1.0e-8, max_iter = 40),
                field_bc = fbc,
                part_bc = ParticleBCConfig(; body_mode = body_mode),
                sheath_cfg = sh_cfg,
            )
            for (s, sp) in enumerate(sim.species)
                init_particles_maxwellian!(sp, grid; rng = MersenneTwister(300 + s))
            end
            init_implicit_fields!(sim)
            for _ in 1:6
                step_implicit_pic!(sim, 0.05)
            end
            qt = 0.0
            for sp in sim.species
                AMReX.each_particle_tile(sp.pc, 0) do pti
                    sv = _pti_views(pti)
                    for p in 1:sv.np
                        AMReX.is_valid_idcpu(sv.idv[p]) && (qt += sv.qpv[p])
                    end
                end
            end
            return sim, abs(qt)
        end

        _, qerr_abs = run_mode1_q(BODY_PBC_ABSORB)
        sim_sh, qerr_sh = run_mode1_q(BODY_PBC_LOGICAL_SHEATH)
        @test isfinite(sim_sh.total_plasma_energy) && sim_sh.total_plasma_energy > 0.0
        @test qerr_sh <= qerr_abs + 1.0e-12

        # Implicit Mode 2 (charge_conserving = true)
        sim_cc = ImplicitPICSimulation(
            grid, sp_cfgs;
            solver_cfg = ImplicitSolverConfig(; charge_conserving = true, nl_tol = 1.0e-7, nl_max_iter = 10),
            field_bc = fbc,
            part_bc = ParticleBCConfig(; body_mode = BODY_PBC_LOGICAL_SHEATH),
            sheath_cfg = sh_cfg,
        )
        for (s, sp) in enumerate(sim_cc.species)
            init_particles_maxwellian!(sp, grid; rng = MersenneTwister(400 + s))
        end
        init_implicit_fields!(sim_cc)
        for _ in 1:4
            step_implicit_pic!(sim_cc, 0.04)
        end
        @test isfinite(sim_cc.total_plasma_energy) && sim_cc.total_plasma_energy > 0.0

        # Explicit PIC
        sim_ex = ExplicitPICSimulation(
            grid, sp_cfgs;
            solver_cfg = ExplicitSolverConfig(; n_subcycle = 2),
            field_bc = fbc,
            part_bc = ParticleBCConfig(; body_mode = BODY_PBC_LOGICAL_SHEATH),
            sheath_cfg = sh_cfg,
        )
        for (s, sp) in enumerate(sim_ex.species)
            init_particles_maxwellian!(sp, grid; rng = MersenneTwister(500 + s))
        end
        init_explicit_fields!(sim_ex)
        for _ in 1:5
            step_explicit_pic!(sim_ex, 0.02)
        end
        @test isfinite(sim_ex.total_plasma_energy) && sim_ex.total_plasma_energy > 0.0
    end

    @testset "BODY_PBC_IONO_SHEATH 3 regimes, alpha_q feedback & curl Jr sign" begin
        grid = PICGrid(
            GridConfig(;
                n_cells = (20, 20, 1),
                prob_lo = (-2.0, -2.0, 0.0),
                prob_hi = (2.0, 2.0, 1.0),
                is_periodic = (false, false, true),
                use_body = true,
                body_center = (0.0, 0.0, 0.0),
                body_radius = 0.5,
            ),
        )
        # B_z = 4*pi*c*x => curl(B)_y = -4*pi*c => J_r = -c*sin(phi)
        # At y < 0 (patches 1, 2): J_r > 0 (upward FAC); at y > 0 (patches 3, 4): J_r < 0 (downward FAC)
        cB = [allocate_cell_mf(grid, 0, 3)]
        dx = cell_size(grid, 0)
        plo = prob_lo(grid, 0)
        c_fac = 0.05
        AMReX.each_fab(cB[1]) do mfi, _, arr
            ax1, ax2, ax3 = axes(arr, 1), axes(arr, 2), axes(arr, 3)
            for k in ax3, j in ax2, i in ax1
                xc = plo[1] + (i + 0.5) * dx[1]
                arr[i, j, k, 1] = 0.0
                arr[i, j, k, 2] = 0.0
                arr[i, j, k, 3] = 4.0 * π * c_fac * xc
            end
        end
        sh_fac = BodySheathState(LogicalSheathConfig(; n_theta = 1, n_phi = 4), grid)
        LingXiaoPIC._measure_shell_fac!(sh_fac, grid, cB, (0.0, 0.0, 0.0), 0.5)
        @test sh_fac.J_r_target[1] > 0.0 && sh_fac.J_r_target[2] > 0.0
        @test sh_fac.J_r_target[3] < 0.0 && sh_fac.J_r_target[4] < 0.0

        pbc_iono = ParticleBCConfig(; body_mode = BODY_PBC_IONO_SHEATH)
        function setup_iono_species(; n_e_cross = 20, q_ext_extra = 0.0, sat_ions = false)
            sp_i = PicParticles(grid, SpeciesConfig(; name = "i", charge = 1.0, mass = 25.0, ppc = (1, 1, 1), density = 25.0), 1)
            sp_e = PicParticles(grid, SpeciesConfig(; name = "e", charge = -1.0, mass = 1.0, ppc = (1, 1, 1), density = 1.0), 2)
            AMReX.ensure_tile!(sp_i.pc, Int32(0), Int32(0), Int32(0))
            AMReX.resize_tile!(sp_i.pc, Int32(0), Int32(0), Int32(0), 4)
            svi = AMReX.tile_soa_views(sp_i.pc, 0, 0, 0, Val(4), Val(1))
            for p in 1:4
                svi.idcpu[p] = AMReX.pack_idcpu(p, 0)
                svi.px[p] = 0.48; svi.py[p] = 0.0; svi.pz[p] = 0.5
                svi.real[iqp_][p] = 1.0; svi.real[iup_][p] = -0.1; svi.real[ivp_][p] = 0.0; svi.real[iwp_][p] = 0.0
                svi.int[isupID_][p] = Int32(1)
            end
            n_tot_e = n_e_cross + (q_ext_extra != 0.0 ? 1 : 0)
            AMReX.ensure_tile!(sp_e.pc, Int32(0), Int32(0), Int32(0))
            AMReX.resize_tile!(sp_e.pc, Int32(0), Int32(0), Int32(0), n_tot_e)
            sve = AMReX.tile_soa_views(sp_e.pc, 0, 0, 0, Val(4), Val(1))
            for p in 1:n_e_cross
                sve.idcpu[p] = AMReX.pack_idcpu(p, 0)
                sve.px[p] = 0.48; sve.py[p] = 0.0; sve.pz[p] = 0.5
                sve.real[iqp_][p] = -1.0; sve.real[iup_][p] = -0.1 * p; sve.real[ivp_][p] = 0.0; sve.real[iwp_][p] = 0.0
                sve.int[isupID_][p] = Int32(2)
            end
            if q_ext_extra != 0.0
                p = n_tot_e
                sve.idcpu[p] = AMReX.pack_idcpu(p, 0)
                sve.px[p] = 0.65; sve.py[p] = 0.0; sve.pz[p] = 0.5
                sve.real[iqp_][p] = q_ext_extra
                sve.real[iup_][p] = 0.0; sve.real[ivp_][p] = 0.0; sve.real[iwp_][p] = 0.0
                sve.int[isupID_][p] = Int32(2)
            end
            AMReX.redistribute!(sp_i.pc); AMReX.redistribute!(sp_e.pc)
            cfg = LogicalSheathConfig(;
                n_theta = 1, n_phi = 1, alpha_q = 0.5, weight_cold_e = 1.0,
                T_cold_e = 0.01, min_electrons_per_patch = 1,
                emit_upward_ions_on_saturation = sat_ions,
            )
            return BodySheathState(cfg, grid), sp_i, sp_e
        end

        # Regime A (Normal): Q_i_abs = 4, Q_net_ext = -4 => target = 4 - 0.5*(-4) = 6 in (0, 20)
        sh_n, sp_in, sp_en = setup_iono_species(; q_ext_extra = -4.0)
        apply_body_logical_sheath!(sh_n, [sp_in, sp_en], grid, 0.05; pbc = pbc_iono, rng = MersenneTwister(1))
        @test isapprox(sh_n.Q_e_abs[1], 6.0; atol = 1.0e-12)
        @test sh_n.Q_e_emit[1] == 0.0

        # Regime B (Downward FAC / excess positive Q_net_ext): reflect all 6 & emit 4 cold electrons
        sp_ib = PicParticles(grid, SpeciesConfig(; name = "ib", charge = 1.0, mass = 25.0, ppc = (1, 1, 1), density = 25.0), 1)
        sp_eb = PicParticles(grid, SpeciesConfig(; name = "eb", charge = -1.0, mass = 1.0, ppc = (1, 1, 1), density = 1.0), 2)
        AMReX.ensure_tile!(sp_ib.pc, Int32(0), Int32(0), Int32(0))
        AMReX.resize_tile!(sp_ib.pc, Int32(0), Int32(0), Int32(0), 2)
        AMReX.ensure_tile!(sp_eb.pc, Int32(0), Int32(0), Int32(0))
        AMReX.resize_tile!(sp_eb.pc, Int32(0), Int32(0), Int32(0), 6)
        svi_b = AMReX.tile_soa_views(sp_ib.pc, 0, 0, 0, Val(4), Val(1))
        sve_b = AMReX.tile_soa_views(sp_eb.pc, 0, 0, 0, Val(4), Val(1))
        svi_b.idcpu[1] = AMReX.pack_idcpu(1, 0); svi_b.px[1] = 0.48; svi_b.py[1] = 0.0; svi_b.pz[1] = 0.5
        svi_b.real[iqp_][1] = 1.0; svi_b.real[iup_][1] = -0.1; svi_b.real[ivp_][1] = 0.0; svi_b.real[iwp_][1] = 0.0; svi_b.int[isupID_][1] = Int32(1)
        svi_b.idcpu[2] = AMReX.pack_idcpu(2, 0); svi_b.px[2] = 0.65; svi_b.py[2] = 0.0; svi_b.pz[2] = 0.5
        svi_b.real[iqp_][2] = 10.0; svi_b.real[iup_][2] = 0.0; svi_b.real[ivp_][2] = 0.0; svi_b.real[iwp_][2] = 0.0; svi_b.int[isupID_][2] = Int32(1)
        for p in 1:6
            sve_b.idcpu[p] = AMReX.pack_idcpu(p, 0); sve_b.px[p] = 0.48; sve_b.py[p] = 0.0; sve_b.pz[p] = 0.5
            sve_b.real[iqp_][p] = -1.0; sve_b.real[iup_][p] = -0.1 * p; sve_b.real[ivp_][p] = 0.0; sve_b.real[iwp_][p] = 0.0; sve_b.int[isupID_][p] = Int32(2)
        end
        AMReX.redistribute!(sp_ib.pc); AMReX.redistribute!(sp_eb.pc)
        sh_dn = BodySheathState(LogicalSheathConfig(; n_theta = 1, n_phi = 1, alpha_q = 0.5, weight_cold_e = 1.0, T_cold_e = 0.01, min_electrons_per_patch = 1), grid)
        apply_body_logical_sheath!(sh_dn, [sp_ib, sp_eb], grid, 0.05; pbc = pbc_iono, rng = MersenneTwister(2))
        @test sh_dn.Q_e_abs[1] == 0.0
        @test isapprox(sh_dn.Q_e_emit[1], 4.0; atol = 1.0e-12)
        @test Int(AMReX.total_number_of_particles(sp_eb.pc)) == 10

        # Regime C (Knight saturation): absorb all 5, emit ZERO electrons
        sh_sat, sp_is, sp_es = setup_iono_species(; n_e_cross = 5, q_ext_extra = -12.0, sat_ions = false)
        apply_body_logical_sheath!(sh_sat, [sp_is, sp_es], grid, 0.05; pbc = pbc_iono, rng = MersenneTwister(3))
        @test isapprox(sh_sat.Q_e_abs[1], 5.0; atol = 1.0e-12)
        @test sh_sat.Q_e_emit[1] == 0.0
        @test Int(AMReX.total_number_of_particles(sp_is.pc)) == 0
        @test Int(AMReX.total_number_of_particles(sp_es.pc)) == 1

        # With emit_upward_ions_on_saturation = true => emits cold ions for remaining deficit
        sh_sati, sp_isi, sp_esi = setup_iono_species(; n_e_cross = 5, q_ext_extra = -12.0, sat_ions = true)
        apply_body_logical_sheath!(sh_sati, [sp_isi, sp_esi], grid, 0.05; pbc = pbc_iono, rng = MersenneTwister(4))
        @test isapprox(sh_sati.Q_e_abs[1], 5.0; atol = 1.0e-12)
        @test Int(AMReX.total_number_of_particles(sp_isi.pc)) == 5
    end

    @testset "BodyReservoirConfig refill, ratchet elimination, trim, OU+ExB & LineDipoleB0" begin
        @test isapprox(LingXiaoPIC._reservoir_taper(1.0, 1.5, 2.2, 0.3), 0.0)
        @test isapprox(LingXiaoPIC._reservoir_taper(1.7, 1.5, 2.2, 0.3), 1.0)
        @test isapprox(LingXiaoPIC._reservoir_taper(2.05, 1.5, 2.2, 0.3), 0.5; atol = 1.0e-12)
        @test isapprox(LingXiaoPIC._reservoir_taper(2.25, 1.5, 2.2, 0.3), 0.0)

        grid = PICGrid(
            GridConfig(;
                n_cells = (24, 24, 1),
                prob_lo = (-2.4, -2.4, 0.0),
                prob_hi = (2.4, 2.4, 1.0),
                is_periodic = (true, true, true),
                use_body = true,
                body_center = (0.0, 0.0, 0.0),
                body_radius = 0.6,
            ),
        )
        sp_i = PicParticles(grid, SpeciesConfig(; name = "i", charge = 1.0, mass = 25.0, ppc = (2, 2, 1), density = 25.0), 1)
        sp_e = PicParticles(grid, SpeciesConfig(; name = "e", charge = -1.0, mass = 1.0, ppc = (2, 2, 1), density = 1.0), 2)

        # 1. Start empty shell, apply reservoir => refill ions & electrons cleanly, interior stays empty
        res_cfg = BodyReservoirConfig(;
            r_min = 0.6, r_max = 1.2, taper_width = 0.0,
            n_floor = 2.0, T_ion = 0.02, T_elec = 0.04, ppc_target = 4,
            tau_neutralize = 0.1, tau_cool = 0.0,
        )
        apply_body_reservoir!(res_cfg, [sp_i, sp_e], grid, 0.1; rng = MersenneTwister(11))
        qi_tot = 0.0; qe_tot = 0.0; n_inside = 0
        AMReX.each_particle_tile(sp_i.pc, 0) do pti
            sv = _pti_views(pti)
            for p in 1:sv.np
                AMReX.is_valid_idcpu(sv.idv[p]) || continue
                qi_tot += sv.qpv[p]
                (sv.px[p]^2 + sv.py[p]^2 < 0.6^2) && (n_inside += 1)
            end
        end
        AMReX.each_particle_tile(sp_e.pc, 0) do pti
            sv = _pti_views(pti)
            for p in 1:sv.np
                AMReX.is_valid_idcpu(sv.idv[p]) || continue
                qe_tot += sv.qpv[p]
                (sv.px[p]^2 + sv.py[p]^2 < 0.6^2) && (n_inside += 1)
            end
        end
        @test n_inside == 0
        @test qi_tot > 0.0
        @test isapprox(abs(qe_tot), qi_tot; rtol = 1.0e-12)

        # 2. Ratchet elimination: ion charge stays fixed across repeated neutralization under electron depletion
        qi_before = qi_tot
        AMReX.each_particle_tile(sp_e.pc, 0) do pti
            sv = _pti_views(pti)
            for p in 1:2:sv.np
                sv.idv[p] = AMReX.make_invalid_idcpu(sv.idv[p])
            end
        end
        AMReX.redistribute!(sp_e.pc)
        apply_body_reservoir!(res_cfg, [sp_i, sp_e], grid, 0.1; rng = MersenneTwister(12))
        qi_after = 0.0; qe_after = 0.0
        AMReX.each_particle_tile(sp_i.pc, 0) do pti
            sv = _pti_views(pti)
            for p in 1:sv.np
                AMReX.is_valid_idcpu(sv.idv[p]) && (qi_after += sv.qpv[p])
            end
        end
        AMReX.each_particle_tile(sp_e.pc, 0) do pti
            sv = _pti_views(pti)
            for p in 1:sv.np
                AMReX.is_valid_idcpu(sv.idv[p]) && (qe_after += sv.qpv[p])
            end
        end
        @test isapprox(qi_after, qi_before; rtol = 1.0e-12)
        @test isapprox(abs(qe_after), qi_after; rtol = 1.0e-12)

        # 3. Surplus electron trimming: double electron charge without changing ions
        AMReX.each_particle_tile(sp_e.pc, 0) do pti
            sv = _pti_views(pti)
            for p in 1:sv.np
                AMReX.is_valid_idcpu(sv.idv[p]) && (sv.qpv[p] *= 2.0)
            end
        end
        apply_body_reservoir!(res_cfg, [sp_i, sp_e], grid, 0.1; rng = MersenneTwister(13))
        qe_trim = 0.0
        AMReX.each_particle_tile(sp_e.pc, 0) do pti
            sv = _pti_views(pti)
            for p in 1:sv.np
                AMReX.is_valid_idcpu(sv.idv[p]) && (qe_trim += sv.qpv[p])
            end
        end
        @test isapprox(abs(qe_trim), qi_after; rtol = 1.0e-12)

        # 4. OU velocity cooling + E x B drift
        nE = [allocate_node_mf(grid, 0, 3)]
        nB = [allocate_node_mf(grid, 0, 3)]
        AMReX.set_val!(nE[1], 0.0)
        AMReX.set_val!(nB[1], 0.0)
        AMReX.each_fab(nE[1]) do mfi, _, arr_e
            arr_b = AMReX.array4(nB[1], mfi)
            ax1, ax2, ax3 = axes(arr_e, 1), axes(arr_e, 2), axes(arr_e, 3)
            for k in ax3, j in ax2, i in ax1
                arr_e[i, j, k, 2] = 0.05   # Ey
                arr_b[i, j, k, 3] = 0.50   # Bz => vx_ExB = Ey / Bz = 0.10
            end
        end
        res_cool = BodyReservoirConfig(;
            r_min = 0.6, r_max = 1.2, taper_width = 0.0,
            n_floor = 0.0, T_elec = 0.01, tau_cool = 0.05,
            cool_species = :electrons, use_ExB_drift = true,
        )
        for step_c in 1:8
            apply_body_reservoir!(res_cool, [sp_i, sp_e], grid, 0.1; node_E = nE, node_B = nB, rng = MersenneTwister(20 + step_c))
        end
        vx_sum = 0.0; w_sum = 0.0
        AMReX.each_particle_tile(sp_e.pc, 0) do pti
            sv = _pti_views(pti)
            for p in 1:sv.np
                AMReX.is_valid_idcpu(sv.idv[p]) || continue
                w = abs(sv.qpv[p])
                vx_sum += w * sv.upv[p]
                w_sum += w
            end
        end
        @test isapprox(vx_sum / w_sum, 0.10; atol = 0.015)

        # 5. Magnetized Fake-2D LineDipoleB0 ImplicitPICSimulation stress test with body_reservoir
        ldip = LineDipoleB0((0.0, 0.0), (0.0, 0.5))
        sim_dip = ImplicitPICSimulation(
            grid,
            [
                SpeciesConfig(; name = "i", charge = 1.0, mass = 25.0, ppc = (2, 2, 1), density = 25.0, u_th = (0.03, 0.03, 0.03)),
                SpeciesConfig(; name = "e", charge = -1.0, mass = 1.0, ppc = (2, 2, 1), density = 1.0, u_th = (0.15, 0.15, 0.15)),
            ];
            solver_cfg = ImplicitSolverConfig(; tol = 1.0e-7, max_iter = 30),
            field_bc = FieldBCConfig(; body_mode = BODY_CONDUCTING),
            part_bc = ParticleBCConfig(; body_mode = BODY_PBC_LOGICAL_SHEATH),
            intrinsic_field = ldip,
            sheath_cfg = LogicalSheathConfig(; n_theta = 1, n_phi = 8, min_electrons_per_patch = 1),
            body_reservoir = BodyReservoirConfig(;
                r_min = 0.6, r_max = 1.0, taper_width = 0.2,
                n_floor = 1.0, T_ion = 0.0225, T_elec = 0.0225,
                tau_neutralize = 0.05, tau_cool = 0.1, cadence = 1,
            ),
        )
        for (s, sp) in enumerate(sim_dip.species)
            init_particles_maxwellian!(sp, grid; rng = MersenneTwister(70 + s))
        end
        init_implicit_fields!(sim_dip)
        for _ in 1:4
            step_implicit_pic!(sim_dip, 0.04)
        end
        @test isfinite(sim_dip.total_plasma_energy) && sim_dip.total_plasma_energy > 0.0
    end

    @testset "IonosphereEmission velocity_mode (:half_maxwellian, :isotropic, :ambipolar)" begin
        grid = PICGrid(
            GridConfig(;
                n_cells = (16, 16, 16),
                prob_lo = (-2.0, -2.0, -2.0),
                prob_hi = (2.0, 2.0, 2.0),
                is_periodic = (false, false, false),
            ),
        )
        us = NormalizedUnits()
        sp_cfgs = [
            SpeciesConfig(; name = "H+", charge = 1.0, mass = 25.0, ppc = (1, 1, 1), density = 25.0),
            SpeciesConfig(; name = "e-", charge = -1.0, mass = 1.0, ppc = (1, 1, 1), density = 1.0),
        ]

        function measure_radial_vr(mode::Symbol; u_out::Float64 = 0.0)
            em = IonosphereEmission(
                us; radius = 0.9, solar_dir = (1.0, 0.0, 0.0), noon = 1.0, night = 1.0,
                ppc = 8, rates = (10.0, 10.0), temperatures = (0.04, 0.16),
                velocity_mode = mode, u_out = u_out,
            )
            W = emission_shell_weights(grid, em, (0.0, 0.0, 0.0))
            sim = HybridSimulation(grid, sp_cfgs)
            emit_ionosphere_particles!(
                sim.species, grid, em, 0.1;
                center = (0.0, 0.0, 0.0), step = 1, weights = W, rng = Random.Xoshiro(901),
            )
            vr_stats = Tuple{Float64, Float64, Int}[]
            for sp in sim.species
                n_tot = 0; n_in = 0; vr_sum = 0.0
                AMReX.each_particle_tile(sp.pc, 0) do pti
                    sv = _pti_views(pti)
                    for p in 1:sv.np
                        AMReX.is_valid_idcpu(sv.idv[p]) || continue
                        r = sqrt(sv.px[p]^2 + sv.py[p]^2 + sv.pz[p]^2)
                        vr = (sv.px[p] * sv.upv[p] + sv.py[p] * sv.vpv[p] + sv.pz[p] * sv.wpv[p]) / r
                        vr_sum += vr
                        vr < 0.0 && (n_in += 1)
                        n_tot += 1
                    end
                end
                push!(vr_stats, (vr_sum / n_tot, n_in / n_tot, n_tot))
            end
            return vr_stats
        end

        st_half = measure_radial_vr(:half_maxwellian)
        @test st_half[1][2] == 0.0 && st_half[2][2] == 0.0

        st_iso = measure_radial_vr(:isotropic)
        @test 0.35 < st_iso[1][2] < 0.65
        @test 0.35 < st_iso[2][2] < 0.65

        # Auto ambipolar speed c_s = sqrt((0.16 + 0.04) / 25) = sqrt(0.008) = 0.08944
        st_amb = measure_radial_vr(:ambipolar)
        cs_exp = sqrt((0.16 + 0.04) / 25.0)
        @test isapprox(st_amb[1][1], cs_exp; atol = 0.015)
        @test isapprox(st_amb[2][1], cs_exp; atol = 0.025)

        # Custom u_out
        st_uout = measure_radial_vr(:ambipolar; u_out = 0.25)
        @test isapprox(st_uout[1][1], 0.25; atol = 0.015)
        @test isapprox(st_uout[2][1], 0.25; atol = 0.025)
    end
end

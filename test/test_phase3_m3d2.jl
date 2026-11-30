using Test
using Random
using AMReX
using LingXiaoPIC

function _species_total_momentum_and_ke(sp::PicParticles, grid::PICGrid)
    px_tot = 0.0; py_tot = 0.0; pz_tot = 0.0; ke_tot = 0.0
    m_over_q = sp.config.is_neutral ? sp.mass : (sp.mass / abs(sp.charge))
    for lev in 0:(n_levels(grid) - 1)
        AMReX.each_particle_tile(sp.pc, lev) do pti
            np = Int(AMReX.num_particles(pti))
            idv = AMReX.idcpu_vec(pti)
            qpv = AMReX.real_vec(pti, iqp_)
            upv = AMReX.real_vec(pti, iup_)
            vpv = AMReX.real_vec(pti, ivp_)
            wpv = AMReX.real_vec(pti, iwp_)
            for p in 1:np
                AMReX.is_valid_idcpu(idv[p]) || continue
                mp = abs(qpv[p]) * m_over_q
                ux = upv[p]; uy = vpv[p]; uz = wpv[p]
                px_tot += mp * ux; py_tot += mp * uy; pz_tot += mp * uz
                ke_tot += 0.5 * mp * (ux^2 + uy^2 + uz^2)
            end
        end
    end
    return (px_tot, py_tot, pz_tot), ke_tot
end

function _species_directional_temps(sp::PicParticles, grid::PICGrid)
    n_sum = 0.0; vx2 = 0.0; vy2 = 0.0; vz2 = 0.0
    vx_m = 0.0; vy_m = 0.0; vz_m = 0.0
    for lev in 0:(n_levels(grid) - 1)
        AMReX.each_particle_tile(sp.pc, lev) do pti
            np = Int(AMReX.num_particles(pti))
            idv = AMReX.idcpu_vec(pti)
            qpv = AMReX.real_vec(pti, iqp_)
            upv = AMReX.real_vec(pti, iup_)
            vpv = AMReX.real_vec(pti, ivp_)
            wpv = AMReX.real_vec(pti, iwp_)
            for p in 1:np
                AMReX.is_valid_idcpu(idv[p]) || continue
                w = abs(qpv[p])
                n_sum += w
                vx_m += w * upv[p]; vy_m += w * vpv[p]; vz_m += w * wpv[p]
                vx2 += w * upv[p]^2; vy2 += w * vpv[p]^2; vz2 += w * wpv[p]^2
            end
        end
    end
    vx_m /= n_sum; vy_m /= n_sum; vz_m /= n_sum
    Tx = sp.mass * (vx2 / n_sum - vx_m^2)
    Ty = sp.mass * (vy2 / n_sum - vy_m^2)
    Tz = sp.mass * (vz2 / n_sum - vz_m^2)
    return (Tx, Ty, Tz)
end

function _total_net_charge(species::AbstractVector{PicParticles}, grid::PICGrid)
    q_tot = 0.0
    for sp in species
        sp.config.is_neutral && continue
        for lev in 0:(n_levels(grid) - 1)
            AMReX.each_particle_tile(sp.pc, lev) do pti
                np = Int(AMReX.num_particles(pti))
                idv = AMReX.idcpu_vec(pti)
                qpv = AMReX.real_vec(pti, iqp_)
                for p in 1:np
                    AMReX.is_valid_idcpu(idv[p]) || continue
                    q_tot += qpv[p]
                end
            end
        end
    end
    return q_tot
end

@testset "M3D.2: Coulomb/MCC Collisions, Silver-Muller/CPML BCs, 3x3 Block-ILU/DILU & MLMG divE" begin
    @testset "Binary Coulomb Collisions (Takizuka-Abe / Nanbu)" begin
        # 1. Intra-species even & odd particle counts per cell: exact conservation + isotropization
        g = PICGrid(GridConfig(n_cells = (8, 8, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (4.0, 4.0, 1.0), is_periodic = (true, true, true)))
        for ppc_cfg in ((2, 2, 1), (3, 1, 1))
            sp = PicParticles(g, SpeciesConfig(name = "i", charge = 1.0, mass = 1.0, ppc = ppc_cfg, density = 1.0, u_th = (0.4, 0.05, 0.05)), 1)
            init_particles_maxwellian!(sp, g; rng = MersenneTwister(101))
            mom0, ke0 = _species_total_momentum_and_ke(sp, g)
            Tx0, Ty0, Tz0 = _species_directional_temps(sp, g)
            @test Tx0 > 20.0 * Ty0

            cfg_cc = CoulombCollisionConfig(coulomb_log = 10.0, nu0 = 0.5, nanbu_cutoff = 0.1)
            rng = MersenneTwister(202)
            n_pairs = 0
            for _ in 1:15
                n_pairs += apply_coulomb_collisions!(sp, sp, g, 0.01, cfg_cc; rng = rng)
            end
            @test n_pairs > 0

            mom1, ke1 = _species_total_momentum_and_ke(sp, g)
            Tx1, Ty1, Tz1 = _species_directional_temps(sp, g)
            @test isapprox(mom1[1], mom0[1]; atol = 1.0e-12)
            @test isapprox(mom1[2], mom0[2]; atol = 1.0e-12)
            @test isapprox(mom1[3], mom0[3]; atol = 1.0e-12)
            @test isapprox(ke1, ke0; rtol = 1.0e-12)
            @test Tx1 < Tx0 && Ty1 > Ty0 && Tz1 > Tz0
        end

        # 2. Large-angle Nanbu branch + inter-species unequal-count momentum/energy conservation & thermalization
        g2 = PICGrid(GridConfig(n_cells = (6, 6, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (3.0, 3.0, 1.0), is_periodic = (true, true, true)))
        sp_a = PicParticles(g2, SpeciesConfig(name = "hot", charge = 1.0, mass = 1.0, ppc = (4, 1, 1), density = 4.0, u_th = (0.2, 0.2, 0.2)), 1)
        sp_b = PicParticles(g2, SpeciesConfig(name = "cold", charge = -1.0, mass = 4.0, ppc = (3, 1, 1), density = 12.0, u_th = (0.01, 0.01, 0.01)), 2)
        init_particles_maxwellian!(sp_a, g2; rng = MersenneTwister(103))
        init_particles_maxwellian!(sp_b, g2; rng = MersenneTwister(104))

        ma0, ka0 = _species_total_momentum_and_ke(sp_a, g2)
        mb0, kb0 = _species_total_momentum_and_ke(sp_b, g2)
        Ta0 = sum(_species_directional_temps(sp_a, g2)) / 3.0
        Tb0 = sum(_species_directional_temps(sp_b, g2)) / 3.0
        @test Ta0 > 10.0 * Tb0

        cfg_nanbu = CoulombCollisionConfig(coulomb_log = 10.0, nu0 = 0.2, nanbu_cutoff = 0.01)
        rng2 = MersenneTwister(205)
        n_inter = 0
        for _ in 1:10
            n_inter += apply_coulomb_collisions!(sp_a, sp_b, g2, 0.01, cfg_nanbu; rng = rng2)
        end
        @test n_inter > 0
        ma1, ka1 = _species_total_momentum_and_ke(sp_a, g2)
        mb1, kb1 = _species_total_momentum_and_ke(sp_b, g2)
        @test isapprox(ma1[1] + mb1[1], ma0[1] + mb0[1]; atol = 1.0e-12)
        @test isapprox(ma1[2] + mb1[2], ma0[2] + mb0[2]; atol = 1.0e-12)
        @test isapprox(ma1[3] + mb1[3], ma0[3] + mb0[3]; atol = 1.0e-12)
        @test isapprox(ka1 + kb1, ka0 + kb0; rtol = 1.0e-12)
        Ta1 = sum(_species_directional_temps(sp_a, g2)) / 3.0
        Tb1 = sum(_species_directional_temps(sp_b, g2)) / 3.0
        @test Ta1 < Ta0 && Tb1 > Tb0
    end

    @testset "Monte Carlo Collisions (MCC)" begin
        g = PICGrid(GridConfig(n_cells = (8, 4, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (4.0, 2.0, 1.0), is_periodic = (true, true, true)))
        bg = MCCBackground((x, y, z) -> 10.0; u_bulk = (0.0, 0.0, 0.0), v_th = 0.0)

        # 1. Elastic scattering rate + energy conservation on heavy target
        sp_e = PicParticles(g, SpeciesConfig(name = "e", charge = -1.0, mass = 1.0, ppc = (4, 4, 1), density = 1.0, u_bulk = (1.0, 0.0, 0.0), u_th = (0.0, 0.0, 0.0)), 1)
        init_particles_maxwellian!(sp_e, g; rng = MersenneTwister(301))
        _, ke0_el = _species_total_momentum_and_ke(sp_e, g)
        proc_el = MCCProcess(MCC_ELASTIC, E -> 0.5; target_mass = 1000.0, sigma_v_max = 0.6)
        res_el = apply_mcc_collisions!([sp_e], 1, g, bg, [proc_el], 0.02; rng = MersenneTwister(302))
        _, ke1_el = _species_total_momentum_and_ke(sp_e, g)
        n_total = Int(AMReX.total_number_of_particles(sp_e.pc))
        expected_coll = n_total * (1.0 - exp(-10.0 * 0.5 * 1.0 * 0.02))
        @test abs(res_el.collided - expected_coll) < 4.0 * sqrt(expected_coll) + 5.0
        @test res_el.created == 0
        @test isapprox(ke1_el, ke0_el; rtol = 2.0e-2)

        # 2. Excitation threshold & exact energy loss
        sp_low = PicParticles(g, SpeciesConfig(name = "low", charge = -1.0, mass = 1.0, ppc = (2, 2, 1), density = 1.0, u_bulk = (0.4, 0.0, 0.0), u_th = (0.0, 0.0, 0.0)), 1)
        init_particles_maxwellian!(sp_low, g; rng = MersenneTwister(303))
        proc_ex = MCCProcess(MCC_EXCITATION, E -> 1.0; threshold_energy = 0.25, target_mass = 1000.0, sigma_v_max = 2.0)
        res_low = apply_mcc_collisions!([sp_low], 1, g, bg, [proc_ex], 0.05; rng = MersenneTwister(304))
        @test res_low.collided == 0 # E = 0.5 * 1 * 0.16 = 0.08 < 0.25

        sp_hi = PicParticles(g, SpeciesConfig(name = "hi", charge = -1.0, mass = 1.0, ppc = (4, 4, 1), density = 1.0, u_bulk = (1.0, 0.0, 0.0), u_th = (0.0, 0.0, 0.0)), 1)
        init_particles_maxwellian!(sp_hi, g; rng = MersenneTwister(305))
        _, ke0_hi = _species_total_momentum_and_ke(sp_hi, g)
        res_hi = apply_mcc_collisions!([sp_hi], 1, g, bg, [proc_ex], 0.02; rng = MersenneTwister(306))
        _, ke1_hi = _species_total_momentum_and_ke(sp_hi, g)
        @test res_hi.collided > 0
        @test ke1_hi < ke0_hi - 0.9 * res_hi.collided * 0.25 * (sp_hi.mass * 1.0 / (4 * 4) * LingXiaoPIC.cell_volume(g, 0))

        # 3. Ionization spawns secondary electron + ion with exact net charge conservation
        sp_ion = PicParticles(g, SpeciesConfig(name = "ion", charge = 1.0, mass = 25.0, ppc = (1, 1, 1), density = 25.0, u_th = (0.0, 0.0, 0.0)), 1)
        sp_ele = PicParticles(g, SpeciesConfig(name = "ele", charge = -1.0, mass = 1.0, ppc = (2, 2, 1), density = 1.0, u_bulk = (1.2, 0.0, 0.0), u_th = (0.0, 0.0, 0.0)), 2)
        init_particles_maxwellian!(sp_ion, g; rng = MersenneTwister(307))
        init_particles_maxwellian!(sp_ele, g; rng = MersenneTwister(308))
        q0_net = _total_net_charge([sp_ion, sp_ele], g)
        ni0 = Int(AMReX.total_number_of_particles(sp_ion.pc))
        ne0 = Int(AMReX.total_number_of_particles(sp_ele.pc))

        proc_iz = MCCProcess(MCC_IONIZATION, E -> 1.5; threshold_energy = 0.25, ion_species_idx = 1, electron_species_idx = 2, sigma_v_max = 3.0)
        res_iz = apply_mcc_collisions!([sp_ion, sp_ele], 2, g, bg, [proc_iz], 0.02; rng = MersenneTwister(309))
        @test res_iz.collided > 0
        @test res_iz.created == 2 * res_iz.collided
        @test Int(AMReX.total_number_of_particles(sp_ion.pc)) == ni0 + res_iz.collided
        @test Int(AMReX.total_number_of_particles(sp_ele.pc)) == ne0 + res_iz.collided
        @test isapprox(_total_net_charge([sp_ion, sp_ele], g), q0_net; atol = 1.0e-12)

        # 4. Charge exchange relaxes streaming ion momentum to neutral background
        sp_cx = PicParticles(g, SpeciesConfig(name = "cx", charge = 1.0, mass = 1.0, ppc = (4, 4, 1), density = 1.0, u_bulk = (1.0, 0.0, 0.0), u_th = (0.0, 0.0, 0.0)), 1)
        init_particles_maxwellian!(sp_cx, g; rng = MersenneTwister(310))
        mom0_cx, _ = _species_total_momentum_and_ke(sp_cx, g)
        proc_cx = MCCProcess(MCC_CHARGE_EXCHANGE, E -> 2.0; sigma_v_max = 3.0)
        res_cx = apply_mcc_collisions!([sp_cx], 1, g, bg, [proc_cx], 0.03; rng = MersenneTwister(311))
        mom1_cx, _ = _species_total_momentum_and_ke(sp_cx, g)
        @test res_cx.collided > 0
        @test mom1_cx[1] < mom0_cx[1]
    end

    @testset "Silver-Muller & CPML Absorbing Wave Boundaries" begin
        nx = 64
        g_wave = PICGrid(
            GridConfig(
                n_cells = (nx, 4, 1),
                prob_lo = (0.0, 0.0, 0.0),
                prob_hi = (16.0, 1.0, 1.0),
                is_periodic = (false, true, true),
                n_ghost = 2,
            )
        )
        sp_empty = SpeciesConfig[] # pure vacuum EM wave test

        pulse_B(x, y, z) = (0.0, 0.0, exp(-(x - 6.0)^2))
        pulse_E(x, y, z) = (0.0, exp(-(x - 6.0)^2), 0.0)

        function _run_pulse_reflection(fbc::FieldBCConfig; cpml_cfg = nothing)
            sim = ExplicitPICSimulation(
                g_wave, sp_empty;
                solver_cfg = ExplicitSolverConfig(cfl = 0.5),
                field_bc = fbc,
                cpml_cfg = cpml_cfg,
            )
            init_explicit_fields!(sim; B_fn = pulse_B, E_fn = pulse_E)
            e0 = calc_B_energy(g_wave, sim.center_B) + calc_E_energy(g_wave, sim.node_E)
            dt = 0.05
            nsteps = 300 # t = 15.0: +x pulse traverses x = 6 -> 16 (distance 10) cleanly before t = 15
            for _ in 1:nsteps
                step_explicit_pic!(sim, dt)
            end
            e_end = calc_B_energy(g_wave, sim.center_B) + calc_E_energy(g_wave, sim.node_E)
            return sim, e_end / e0
        end

        fbc_pec = FieldBCConfig(lo = (BC_CONDUCTING, BC_PERIODIC, BC_PERIODIC), hi = (BC_CONDUCTING, BC_PERIODIC, BC_PERIODIC))
        fbc_sm = FieldBCConfig(lo = (BC_SILVER_MULLER, BC_PERIODIC, BC_PERIODIC), hi = (BC_SILVER_MULLER, BC_PERIODIC, BC_PERIODIC))
        cpml_cfg = CPMLConfig(n_cells_lo = (8, 0, 0), n_cells_hi = (8, 0, 0), poly_order = 3.0)

        _, refl_pec = _run_pulse_reflection(fbc_pec)
        _, refl_sm = _run_pulse_reflection(fbc_sm)
        sim_cpml, refl_cpml = _run_pulse_reflection(fbc_pec; cpml_cfg = cpml_cfg)

        @test refl_pec > 0.80
        @test refl_sm < 0.01
        @test refl_cpml < 0.01

        reallocate_fields!(sim_cpml)
        @test sim_cpml.cpml !== nothing
        @test length(sim_cpml.cpml.psi_E) == n_levels(g_wave)
    end

    @testset "Real 3x3 Block-ILU(0) & Block-DILU Preconditioners" begin
        # 2D stiff magnetized dense ECsim step (large dt = 0.5)
        g2 = PICGrid(GridConfig(n_cells = (12, 8, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (6.0, 4.0, 1.0), is_periodic = (true, true, true)))
        sp2 = [
            SpeciesConfig(name = "ion", charge = 1.0, mass = 25.0, ppc = (2, 2, 1), density = 25.0, u_th = (0.02, 0.02, 0.02)),
            SpeciesConfig(name = "ele", charge = -1.0, mass = 1.0, ppc = (2, 2, 1), density = 1.0, u_th = (0.08, 0.08, 0.08)),
        ]
        dt_stiff = 0.5

        results = Dict{PrecondType, Tuple{Int, Float64, Float64}}()
        ref_eB = 0.0
        for pt in (PRECOND_BLOCK_JACOBI, PRECOND_DILU, PRECOND_MBILU, PRECOND_BILU)
            sim = ImplicitPICSimulation(
                g2, sp2;
                solver_cfg = ImplicitSolverConfig(precond_type = pt, tol = 1.0e-9, max_iter = 400),
            )
            init_particles_maxwellian!(sim.species[1], g2; rng = MersenneTwister(501))
            init_particles_maxwellian!(sim.species[2], g2; rng = MersenneTwister(502))
            init_implicit_fields!(sim; B_fn = (x, y, z) -> (0.2, 0.1, 1.0), E_fn = (x, y, z) -> (0.05 * sin(2π * x / 6.0), 0.02 * cos(2π * y / 4.0), 0.0))
            step_implicit_pic!(sim, dt_stiff)
            eB = calc_B_energy(g2, sim.center_B)
            eE = calc_E_energy(g2, sim.node_E)
            results[pt] = (sim.last_krylov_iters, sim.last_krylov_rnorm, eB + eE)
            @test sim.last_krylov_rnorm < 1.0e-7
            pt == PRECOND_BLOCK_JACOBI && (ref_eB = eB + eE)
        end

        iters_bj = results[PRECOND_BLOCK_JACOBI][1]
        iters_dilu = results[PRECOND_DILU][1]
        iters_bilu = results[PRECOND_BILU][1]
        @test iters_bilu < iters_bj
        @test iters_dilu < iters_bj
        for pt in (PRECOND_DILU, PRECOND_MBILU, PRECOND_BILU)
            @test isapprox(results[pt][3], ref_eB; rtol = 1.0e-6)
        end

        # 3D check with PRECOND_BILU
        g3 = PICGrid(GridConfig(n_cells = (6, 6, 6), prob_lo = (0.0, 0.0, 0.0), prob_hi = (3.0, 3.0, 3.0), is_periodic = (true, true, true)))
        sim3 = ImplicitPICSimulation(
            g3, [SpeciesConfig(name = "ele", charge = -1.0, mass = 1.0, ppc = (1, 1, 1), density = 1.0, u_th = (0.05, 0.05, 0.05))];
            solver_cfg = ImplicitSolverConfig(precond_type = PRECOND_BILU, tol = 1.0e-8),
        )
        init_particles_maxwellian!(sim3.species[1], g3; rng = MersenneTwister(503))
        init_implicit_fields!(sim3; B_fn = (x, y, z) -> (0.1, 0.2, 1.0), E_fn = (x, y, z) -> (0.05 * sin(2π * x / 3.0), 0.0, 0.0))
        step_implicit_pic!(sim3, 0.2)
        @test sim3.last_krylov_rnorm < 1.0e-7
    end

    @testset "AMReX MLMG divE_cleaning! (2D & 3D)" begin
        @test_throws ArgumentError ImplicitSolverConfig(divE_solver = :invalid)

        function _divE_residual_norm(sim)
            grid = sim.grid
            LingXiaoPIC._deposit_divE_charge_and_chi!(sim)
            nlev = n_levels(grid)
            r2 = 0.0
            for lev in 0:(nlev - 1)
                inv_dx = inv_cell_size(grid, lev)
                cDivE = sim.center_div_E[lev + 1]
                cRho = sim.center_divE_rhs[lev + 1]
                div_node_to_center!(sim.node_E[lev + 1], cDivE, inv_dx; is_fake_2d = grid.is_fake_2d)
                average_node_to_center!(sim.node_net_charge[lev + 1], cRho; is_fake_2d = grid.is_fake_2d)
                cs = grid.cell_status[lev + 1]
                AMReX.each_fab(cDivE) do mfi, vbx, de_arr
                    rho_arr = AMReX.array4(cRho, mfi)
                    st_arr = AMReX.iarray4(cs, mfi)
                    rx, ry, rz = AMReX.bounds(vbx)
                    for k in rz, j in ry, i in rx
                        st = st_arr[i, j, k, 1]
                        if Bit.is_owner(st) && !Bit.is_refined(st)
                            d = 4π * rho_arr[i, j, k, 1] - de_arr[i, j, k, 1]
                            r2 += d * d
                        end
                    end
                end
            end
            return sqrt(r2)
        end

        for is_3d in (false, true)
            nc = is_3d ? (6, 6, 6) : (16, 16, 1)
            phi = is_3d ? (3.0, 3.0, 3.0) : (8.0, 8.0, 1.0)
            g = PICGrid(GridConfig(n_cells = nc, prob_lo = (0.0, 0.0, 0.0), prob_hi = phi, is_periodic = (true, true, true)))
            Lx = phi[1]
            sp_div = [
                SpeciesConfig(name = "ion", charge = 1.0, mass = 25.0, ppc = is_3d ? (1, 1, 1) : (2, 2, 1), density = 25.0, u_th = (0.01, 0.01, 0.01)),
                SpeciesConfig(name = "ele", charge = -1.0, mass = 1.0, ppc = is_3d ? (1, 1, 1) : (2, 2, 1), density = 1.0, u_th = (0.02, 0.02, 0.02)),
            ]
            sim = ImplicitPICSimulation(
                g, sp_div;
                solver_cfg = ImplicitSolverConfig(correct_divE = true, divE_solver = :mlmg, n_divE_iter = 6, divE_tol = 1.0e-8),
            )
            init_particles_maxwellian!(sim.species[1], g; rng = MersenneTwister(601))
            init_particles_maxwellian!(sim.species[2], g; rng = MersenneTwister(602))
            init_implicit_fields!(sim; E_fn = (x, y, z) -> (0.01 * sin(2π * x / Lx), 0.0, 0.0))

            res_before = _divE_residual_norm(sim)
            divE_cleaning!(sim, 0.05)
            res_after = _divE_residual_norm(sim)
            @test res_before > 1.0e-2
            @test res_after < 0.05 * res_before
        end
    end
end

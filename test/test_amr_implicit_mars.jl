@testset "AMR Semi-Implicit Mars Fixes & Single-Solve div(E)" begin
    function _max_div_B_level(grid::PICGrid, center_B, lev::Int)::Float64
        inv_dx = inv_cell_size(grid, lev)
        is_f2d = grid.is_fake_2d
        div_mf = allocate_node_mf(grid, lev, 1, 0; init_val = 0.0)
        div_center_to_node!(center_B[lev + 1], div_mf, inv_dx; is_fake_2d = is_f2d)
        ns_mf = grid.node_status[lev + 1]
        cs_mf = grid.cell_status[lev + 1]
        dk_lo = is_f2d ? 0 : -1
        is_per = grid.config.is_periodic
        drx, dry, drz = grid.domain_bounds[lev + 1]
        dlo = (first(drx), first(dry), first(drz))
        dhi = (last(drx) + 1, last(dry) + 1, last(drz) + 1)
        m_ref = Ref(0.0)
        AMReX.each_fab(div_mf) do mfi, vbx, da
            nsa = AMReX.iarray4(ns_mf, mfi)
            csa = AMReX.iarray4(cs_mf, mfi)
            rx0, ry0, rz0 = AMReX.bounds(vbx)
            loc = 0.0
            @inbounds for k in rz0, j in ry0, i in rx0
                st = nsa[i, j, k, 1]
                Bit.is_owner(st) || continue
                # Skip physical domain boundary nodes on non-periodic faces (ghosts set by BC)
                if !is_per[1] && (i == dlo[1] || i == dhi[1])
                    continue
                end
                if !is_per[2] && (j == dlo[2] || j == dhi[2])
                    continue
                end
                if !is_f2d && !is_per[3] && (k == dlo[3] || k == dhi[3])
                    continue
                end
                # Only evaluate interior unrefined non-body/non-lev-boundary nodes
                ok = true
                for dk in dk_lo:0, dj in -1:0, di in -1:0
                    cst = csa[i + di, j + dj, k + dk, 1]
                    if Bit.is_refined(cst) || Bit.is_lev_boundary(cst) || Bit.is_body(cst)
                        ok = false
                        break
                    end
                end
                if ok
                    v = abs(da[i, j, k, 1])
                    v > loc && (loc = v)
                end
            end
            loc > m_ref[] && (m_ref[] = loc)
        end
        return m_ref[]
    end

    function _dive_gauss_l2(sim::ImplicitPICSimulation)::Float64
        grid = sim.grid
        cmm = sim.divE_cmm
        cmm === nothing && return 0.0
        nlev = n_levels(grid)
        s_ref = Ref(0.0)
        for lev in 0:(nlev - 1)
            inv_dx = inv_cell_size(grid, lev)
            vol = cell_volume(grid, lev)
            div_node_to_center!(sim.node_E[lev + 1], sim.center_div_E[lev + 1], inv_dx; is_fake_2d = grid.is_fake_2d)
            cs_mf = grid.cell_status[lev + 1]
            cDiv = sim.center_div_E[lev + 1]
            cRho = cmm.center_charge_new[lev + 1]
            AMReX.each_fab(cDiv) do mfi, vbx, de
                ra = AMReX.array4(cRho, mfi)
                sa = AMReX.iarray4(cs_mf, mfi)
                rx0, ry0, rz0 = AMReX.bounds(vbx)
                loc = 0.0
                @inbounds for k in rz0, j in ry0, i in rx0
                    st = sa[i, j, k, 1]
                    if Bit.is_owner(st) && !Bit.is_refined(st) && !Bit.is_body(st)
                        r = de[i, j, k, 1] - 4.0 * pi * ra[i, j, k, 1]
                        loc += vol * r * r
                    end
                end
                s_ref[] += loc
            end
        end
        return sqrt(s_ref[])
    end

    @testset "1. Single-solve AMR div(E) algebraic self-test (2D, 3D, 3-level, #BODY, vacuum)" begin
        sp_e = SpeciesConfig(name = "e", charge = -1.0, mass = 1.0, ppc = (2, 2, 1), density = 1.0, u_th = (0.05, 0.05, 0.05))
        sp_i = SpeciesConfig(name = "i", charge = 1.0, mass = 4.0, ppc = (2, 2, 1), density = 4.0, u_th = (0.02, 0.02, 0.02))
        scfg = ImplicitSolverConfig(correct_divE = true, divE_method = :center_mm, n_divE_iter = 2, divE_tol = 1.0e-10)

        # 2-level fake-2D periodic
        g2d = PICGrid(
            GridConfig(
                n_cells = (16, 16, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (4.0, 4.0, 1.0),
                is_periodic = (true, true, true), max_grid_size = 8, max_level = 1,
                ref_ratio = 2,
            );
            refine_shapes = AbstractGeoShape[BoxShape((1.0, 1.0, 0.0), (3.0, 3.0, 1.0))],
        )
        s2d = ImplicitPICSimulation(g2d, [sp_e, sp_i]; solver_cfg = scfg)
        init_particles_maxwellian!(s2d.species[1], g2d; rng = MersenneTwister(101))
        init_particles_maxwellian!(s2d.species[2], g2d; rng = MersenneTwister(102))
        init_implicit_fields!(s2d; B_fn = (x, y, z) -> (0.0, 0.0, 1.0))
        res2d = verify_single_solve_divE_operators(s2d)
        @test res2d.adjoint_rel < 1.0e-12
        @test res2d.sym_rel < 1.0e-12
        @test res2d.uAu >= 0.0
        @test res2d.vAv >= 0.0

        # 2-level 3D periodic
        sp_e3 = SpeciesConfig(name = "e", charge = -1.0, mass = 1.0, ppc = (1, 1, 1), density = 1.0, u_th = (0.05, 0.05, 0.05))
        sp_i3 = SpeciesConfig(name = "i", charge = 1.0, mass = 4.0, ppc = (1, 1, 1), density = 4.0, u_th = (0.02, 0.02, 0.02))
        g3d = PICGrid(
            GridConfig(
                n_cells = (8, 8, 8), prob_lo = (-2.0, -2.0, -2.0), prob_hi = (2.0, 2.0, 2.0),
                is_periodic = (true, true, true), max_grid_size = 4, max_level = 1,
                ref_ratio = 2,
            );
            refine_shapes = AbstractGeoShape[BoxShape((-1.0, -1.0, -1.0), (1.0, 1.0, 1.0))],
        )
        s3d = ImplicitPICSimulation(g3d, [sp_e3, sp_i3]; solver_cfg = scfg)
        init_particles_maxwellian!(s3d.species[1], g3d; rng = MersenneTwister(201))
        init_particles_maxwellian!(s3d.species[2], g3d; rng = MersenneTwister(202))
        init_implicit_fields!(s3d; B_fn = (x, y, z) -> (0.0, 0.0, 1.0))
        res3d = verify_single_solve_divE_operators(s3d)
        @test res3d.adjoint_rel < 1.0e-12
        @test res3d.sym_rel < 1.0e-12
        @test res3d.uAu >= 0.0
        @test res3d.vAv >= 0.0

        # 3-level nested AMR fake-2D (explicit per-level refine shapes: lev=0 -> L1, lev=1 -> L2)
        g3l_cfg = GridConfig(
            n_cells = (32, 32, 1), prob_lo = (-4.0, -4.0, 0.0), prob_hi = (4.0, 4.0, 1.0),
            is_periodic = (true, true, true), max_grid_size = 8, max_level = 2,
            ref_ratio = 2,
        )
        rb3l = AMReX.RealBox(-4.0, -4.0, 0.0, 4.0, 4.0, 1.0)
        amr3l = AMReX.AmrCore(
            rb3l, g3l_cfg.n_cells;
            max_level = 2, coord = 0, is_periodic = g3l_cfg.is_periodic,
            max_grid_size = (8, 8, 1), blocking_factor = (4, 4, 1),
        )
        LingXiaoPIC.register_refine_shape!(amr3l, BoxShape((-2.0, -2.0, 0.0), (2.0, 2.0, 1.0)); lev = 0)
        LingXiaoPIC.register_refine_shape!(amr3l, BoxShape((-1.0, -1.0, 0.0), (1.0, 1.0, 1.0)); lev = 1)
        AMReX.init_from_scratch!(amr3l, 0.0)
        g3l = PICGrid(amr3l, g3l_cfg)
        @test n_levels(g3l) == 3
        s3l = ImplicitPICSimulation(g3l, [sp_e, sp_i]; solver_cfg = scfg)
        init_particles_maxwellian!(s3l.species[1], g3l; rng = MersenneTwister(301))
        init_particles_maxwellian!(s3l.species[2], g3l; rng = MersenneTwister(302))
        init_implicit_fields!(s3l; B_fn = (x, y, z) -> (0.0, 0.0, 1.0))
        res3l = verify_single_solve_divE_operators(s3l)
        @test res3l.adjoint_rel < 1.0e-12
        @test res3l.sym_rel < 1.0e-12
        @test res3l.uAu >= 0.0
        @test res3l.vAv >= 0.0

        # Non-periodic #BODY modes + vacuum cells
        for bmode in (BODY_LINETIED, BODY_CONDUCTING, BODY_INSULATING)
            gb = PICGrid(
                GridConfig(
                    n_cells = (16, 16, 1), prob_lo = (-3.0, -3.0, 0.0), prob_hi = (3.0, 3.0, 1.0),
                    is_periodic = (false, false, true), max_grid_size = 8, max_level = 1,
                    ref_ratio = 2,
                    use_body = true, body_center = (0.0, 0.0, 0.5), body_radius = 0.6,
                    body_field_bc = bmode,
                );
                refine_shapes = AbstractGeoShape[BoxShape((-1.5, -1.5, 0.0), (1.5, 1.5, 1.0))],
            )
            fbc = FieldBCConfig(lo = (BC_OUTFLOW, BC_OUTFLOW, BC_PERIODIC), hi = (BC_OUTFLOW, BC_OUTFLOW, BC_PERIODIC), body_mode = bmode)
            pbc = ParticleBCConfig(lo = (PBC_ABSORB, PBC_ABSORB, PBC_PERIODIC), hi = (PBC_ABSORB, PBC_ABSORB, PBC_PERIODIC), body_mode = BODY_PBC_ABSORB)
            sb = ImplicitPICSimulation(gb, [sp_e, sp_i]; solver_cfg = scfg, field_bc = fbc, part_bc = pbc)
            init_particles_maxwellian!(sb.species[1], gb; rng = MersenneTwister(401))
            init_particles_maxwellian!(sb.species[2], gb; rng = MersenneTwister(402))
            init_implicit_fields!(sb; B_fn = (x, y, z) -> (0.0, 0.0, 1.0))
            resb = verify_single_solve_divE_operators(sb)
            @test resb.adjoint_rel < 1.0e-12
            @test resb.sym_rel < 1.0e-12
            @test resb.uAu >= 0.0
            @test resb.vAv >= 0.0
        end
    end

    @testset "2. Single-solve AMR div(E) Gauss residual reduction & charge conservation" begin
        g = PICGrid(
            GridConfig(
                n_cells = (16, 16, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (4.0, 4.0, 1.0),
                is_periodic = (true, true, true), max_grid_size = 8, max_level = 1,
                ref_ratio = 2,
            );
            refine_shapes = AbstractGeoShape[BoxShape((1.0, 1.0, 0.0), (3.0, 3.0, 1.0))],
        )
        sp_e = SpeciesConfig(name = "e", charge = -1.0, mass = 1.0, ppc = (3, 3, 1), density = 1.0, u_th = (0.02, 0.02, 0.02))
        sp_i = SpeciesConfig(name = "i", charge = 1.0, mass = 16.0, ppc = (3, 3, 1), density = 16.0, u_th = (0.005, 0.005, 0.005))
        scfg = ImplicitSolverConfig(
            correct_divE = true, divE_method = :center_mm, n_divE_iter = 6,
            divE_tol = 1.0e-12, divE_max_iter = 200, divE_rho_theta = 1.0, divE_max_shift = 0.25,
        )
        sim = ImplicitPICSimulation(g, [sp_e, sp_i]; solver_cfg = scfg)
        init_particles_maxwellian!(sim.species[1], g; rng = MersenneTwister(501))
        init_particles_maxwellian!(sim.species[2], g; rng = MersenneTwister(502))
        # Apply a smooth periodic electric field straddling the coarse-fine interface
        init_implicit_fields!(
            sim;
            B_fn = (x, y, z) -> (0.0, 0.0, 1.0),
            E_fn = (x, y, z) -> (0.01 * sin(2 * pi * x / 4.0), 0.0, 0.0),
        )
        np0 = Int(AMReX.total_number_of_particles(sim.species[1].pc)) + Int(AMReX.total_number_of_particles(sim.species[2].pc))
        cmm = LingXiaoPIC._ensure_divE_cmm!(sim)
        LingXiaoPIC._deposit_divE_center_mm!(sim, cmm; charge_only = true)
        r0 = _dive_gauss_l2(sim)
        divE_cleaning!(sim, 0.01)
        r1 = _dive_gauss_l2(sim)
        np1 = Int(AMReX.total_number_of_particles(sim.species[1].pc)) + Int(AMReX.total_number_of_particles(sim.species[2].pc))
        @test r0 > 0.0
        @test r1 < r0 / 10.0
        @test np1 == np0
    end

    @testset "3. Divergence-free relax_covered_B_to_fine! & chi_p gating" begin
        for is_3d in (false, true)
            nc = is_3d ? (8, 8, 8) : (16, 16, 1)
            plo = is_3d ? (-2.0, -2.0, -2.0) : (-2.0, -2.0, 0.0)
            phi = is_3d ? (2.0, 2.0, 2.0) : (2.0, 2.0, 1.0)
            mgs = is_3d ? 4 : 8
            rr = 2
            rbox = is_3d ? BoxShape((-1.0, -1.0, -1.0), (1.0, 1.0, 1.0)) : BoxShape((-1.0, -1.0, 0.0), (1.0, 1.0, 1.0))
            g = PICGrid(
                GridConfig(
                    n_cells = nc, prob_lo = plo, prob_hi = phi,
                    is_periodic = (true, true, true), max_grid_size = mgs,
                    max_level = 1, ref_ratio = rr,
                );
                refine_shapes = AbstractGeoShape[rbox],
            )
            cB = [allocate_cell_mf(g, l, 3, 1; init_val = 0.0) for l in 0:1]
            # Fine level carries a divergence-free shear perturbation
            for lev in 0:1
                plo_l = prob_lo(g, lev)
                dx_l = cell_size(g, lev)
                amp = lev == 1 ? 0.5 : 0.0
                AMReX.each_fab(cB[lev + 1]) do _, vbx, ba
                    rx0, ry0, rz0 = AMReX.bounds(vbx)
                    @inbounds for k in rz0, j in ry0, i in rx0
                        x = plo_l[1] + (i + 0.5) * dx_l[1]
                        y = plo_l[2] + (j + 0.5) * dx_l[2]
                        ba[i, j, k, 1] = amp * sin(2 * pi * y / 4.0)
                        ba[i, j, k, 2] = 1.0 + amp * cos(2 * pi * x / 4.0)
                        ba[i, j, k, 3] = 0.0
                    end
                end
                AMReX.fill_boundary!(cB[lev + 1], geometry(g, lev))
            end
            rs = LingXiaoPIC._CoveredBRelaxState(g)
            # Full relaxation (chi_p large) vs vacuum-attenuated relaxation (chi_p = 0)
            cB_vac = [allocate_cell_mf(g, l, 3, 1; init_val = 0.0) for l in 0:1]
            for l in 1:2
                AMReX.copy!(cB_vac[l], cB[l], 0, 0, 3, 1)
            end
            chi_zero = [allocate_node_mf(g, l, 1, 1; init_val = 0.0) for l in 0:1]
            chi_high = [allocate_node_mf(g, l, 1, 1; init_val = 100.0) for l in 0:1]
            relax_covered_B_to_fine!(cB, g, 0, rs; relax_weight = 1.0, vac_relax_weight = 0.02, node_chi_p = chi_high)
            relax_covered_B_to_fine!(cB_vac, g, 0, rs; relax_weight = 1.0, vac_relax_weight = 0.02, node_chi_p = chi_zero)
            AMReX.fill_boundary!(cB[1], geometry(g, 0))
            AMReX.fill_boundary!(cB_vac[1], geometry(g, 0))
            @test _max_div_B_level(g, cB, 0) < 1.0e-12
            @test _max_div_B_level(g, cB_vac, 0) < 1.0e-12
            # High chi_p relaxes much more strongly than zero chi_p
            norm_hi = AMReX.max_val(cB[1], Int32(0), Int32(0))
            norm_va = AMReX.max_val(cB_vac[1], Int32(0), Int32(0))
            @test norm_hi > 5.0 * norm_va
        end
    end

    @testset "4. Composite AMR Maxwell (theta=0.5) energy conservation" begin
        g = PICGrid(
            GridConfig(
                n_cells = (16, 16, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (4.0, 4.0, 1.0),
                is_periodic = (true, true, true), max_grid_size = 8, max_level = 1,
                ref_ratio = 2,
            );
            refine_shapes = AbstractGeoShape[BoxShape((1.0, 1.0, 0.0), (3.0, 3.0, 1.0))],
        )
        sp_e = SpeciesConfig(name = "e", charge = -1.0, mass = 1.0, ppc = (2, 2, 1), density = 1.0, u_th = (0.005, 0.005, 0.005), quiet_start = true)
        sp_i = SpeciesConfig(name = "i", charge = 1.0, mass = 25.0, ppc = (2, 2, 1), density = 25.0, u_th = (0.001, 0.001, 0.001), quiet_start = true)
        scfg = ImplicitSolverConfig(
            theta = 0.5, composite_amr = true, krylov_type = SOLVER_GMRES,
            precond_type = PRECOND_BLOCK_JACOBI, tol = 1.0e-10, gmres_restart = 28,
        )
        sim = ImplicitPICSimulation(g, [sp_e, sp_i]; solver_cfg = scfg)
        init_particles_maxwellian!(sim.species[1], g; rng = MersenneTwister(601))
        init_particles_maxwellian!(sim.species[2], g; rng = MersenneTwister(602))
        init_implicit_fields!(sim; B_fn = (x, y, z) -> (0.0, 0.0, 1.0), E_fn = (x, y, z) -> (0.0, 0.0, 0.0))
        log_c = EnergyLogEntry[record_implicit_diag(sim, 0.0)]
        dt = 0.005
        for step in 1:6
            step_implicit_pic!(sim, dt)
            push!(log_c, record_implicit_diag(sim, step * dt))
        end
        vf = validate_frozen_field(log_c; rtol_eb = 1.0e-3, max_ee_over_eb = 1.0e-3, rtol_etot = 1.0e-2)
        @test vf.passed
        @test _max_div_B_level(g, sim.center_B, 0) < 1.0e-11
        @test _max_div_B_level(g, sim.center_B, 1) < 1.0e-11
    end

    @testset "5. Mars-like 3D non-periodic comoving_b0_implicit1 regression" begin
        g = PICGrid(
            GridConfig(
                n_cells = (16, 16, 16), prob_lo = (-2.0, -2.0, -2.0), prob_hi = (2.0, 2.0, 2.0),
                is_periodic = (false, false, false), max_grid_size = 8, max_level = 1,
                ref_ratio = 2,
                use_body = true, body_center = (0.0, 0.0, 0.0), body_radius = 0.45,
                body_field_bc = BODY_LINETIED,
            );
            refine_shapes = AbstractGeoShape[BoxShape((-1.0, -1.0, -1.0), (1.0, 1.0, 1.0))],
        )
        u_sw = (-0.1, 0.0, 0.0)
        b_sw = (0.0, 0.05, 0.0)
        e_sw = (-u_sw[2] * b_sw[3] + u_sw[3] * b_sw[2], -u_sw[3] * b_sw[1] + u_sw[1] * b_sw[3], -u_sw[1] * b_sw[2] + u_sw[2] * b_sw[1])
        sp_e = SpeciesConfig(name = "e", charge = -1.0, mass = 0.0625, ppc = (1, 1, 1), density = 0.0625, u_bulk = u_sw, u_th = (0.05, 0.05, 0.05))
        sp_i = SpeciesConfig(name = "i", charge = 1.0, mass = 1.0, ppc = (1, 1, 1), density = 1.0, u_bulk = u_sw, u_th = (0.0125, 0.0125, 0.0125))
        fbc = FieldBCConfig(
            lo = (BC_OUTFLOW, BC_OUTFLOW, BC_OUTFLOW),
            hi = (BC_INFLOW, BC_OUTFLOW, BC_OUTFLOW),
            fixed_B_hi = (b_sw, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
            fixed_E_hi = (e_sw, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
            body_mode = BODY_LINETIED,
        )
        pbc = ParticleBCConfig(
            lo = (PBC_ABSORB, PBC_ABSORB, PBC_ABSORB),
            hi = (PBC_INFLOW, PBC_ABSORB, PBC_ABSORB),
            body_mode = BODY_PBC_ABSORB,
        )
        icfg = InflowBCConfig(
            hi = (
                [
                    InflowSpeciesState(density = 0.0625, u_bulk = u_sw, u_th = (0.05, 0.05, 0.05)),
                    InflowSpeciesState(density = 1.0, u_bulk = u_sw, u_th = (0.0125, 0.0125, 0.0125)),
                ],
                nothing,
                nothing,
            ),
        )
        scfg = ImplicitSolverConfig(
            theta = 0.55, composite_amr = true, solve_in_comoving = true,
            use_upwind_E = true, c_max_E = -1.0, use_lagged_limiter = true,
            use_upwind_B = true, use_curl_upwind_B = true, fixed_upwind_vel = 0.0,
            correct_divE = true, divE_method = :center_mm, n_divE_iter = 2,
            tol = 1.0e-6, max_iter = 100, gmres_restart = 28,
        )
        sim = ImplicitPICSimulation(g, [sp_e, sp_i]; solver_cfg = scfg, field_bc = fbc, part_bc = pbc, inflow_cfg = icfg)
        init_particles_maxwellian!(sim.species[1], g; rng = MersenneTwister(701))
        init_particles_maxwellian!(sim.species[2], g; rng = MersenneTwister(702))
        init_implicit_fields!(sim; B_fn = (x, y, z) -> b_sw, E_fn = (x, y, z) -> e_sw)

        for _ in 1:4
            step_implicit_pic!(sim, 0.05)
        end
        @test isfinite(sim.last_krylov_rnorm)
        @test _max_div_B_level(g, sim.center_B, 0) < 1.0e-11
        @test _max_div_B_level(g, sim.center_B, 1) < 1.0e-11
        bmax_l0 = max(
            abs(AMReX.max_val(sim.center_B[1], Int32(0), Int32(0))),
            abs(AMReX.max_val(sim.center_B[1], Int32(1), Int32(0))),
            abs(AMReX.max_val(sim.center_B[1], Int32(2), Int32(0))),
        )
        bmax_l1 = max(
            abs(AMReX.max_val(sim.center_B[2], Int32(0), Int32(0))),
            abs(AMReX.max_val(sim.center_B[2], Int32(1), Int32(0))),
            abs(AMReX.max_val(sim.center_B[2], Int32(2), Int32(0))),
        )
        @test isfinite(bmax_l0) && bmax_l0 < 1.0
        @test isfinite(bmax_l1) && bmax_l1 < 1.0
    end

    @testset "6. Load-balance ghost preservation & Hybrid node_plasma_prev migration" begin
        g = PICGrid(
            GridConfig(
                n_cells = (16, 16, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (4.0, 4.0, 1.0),
                is_periodic = (true, true, true), max_grid_size = 8, max_level = 1,
                ref_ratio = 2,
            );
            refine_shapes = AbstractGeoShape[BoxShape((1.0, 1.0, 0.0), (3.0, 3.0, 1.0))],
        )
        sp_h = SpeciesConfig(name = "i", charge = 1.0, mass = 1.0, ppc = (1, 1, 1), density = 1.0, u_th = (0.02, 0.02, 0.02))
        hsim = HybridSimulation(g, [sp_h])
        init_particles_maxwellian!(hsim.species[1], g; rng = MersenneTwister(801))
        init_hybrid_fields!(hsim; B_fn = (x, y, z) -> (0.0, 0.0, 1.0))
        step_hybrid!(hsim, 0.005)
        # Sentinel value in node_plasma_prev[end] (total moments) must survive load_balance_pic! without overwrite
        AMReX.set_val!(hsim.node_plasma_prev[end][1], 42.5)
        load_balance_pic!(hsim; strategy = :sfc)
        @test isapprox(AMReX.min_val(hsim.node_plasma_prev[end][1], Int32(0), Int32(0)), 42.5; atol = 1.0e-12)
        @test isapprox(AMReX.max_val(hsim.node_plasma_prev[end][1], Int32(0), Int32(0)), 42.5; atol = 1.0e-12)
    end
end

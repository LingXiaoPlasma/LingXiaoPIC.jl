using Test
using Random
using AMReX
using LingXiaoPIC

@testset "M3D.1: 4-Vel Relativistic Pushers, High-Order Shapes, AMR Regrid/Load-Balance & Diagnostics" begin
    @testset "Relativistic 4-vel Pushers (Boris, Vay, Higuera-Cary)" begin
        # 1. Zero-allocation & @inferred checks
        for pusher in (PUSHER_BORIS, PUSHER_VAY, PUSHER_HIGUERA_CARY)
            @test @inferred(push_velocity_4vel(pusher, 0.5, 0.2, -0.1, 0.01, -0.02, 0.0, 0.0, 0.0, 1.0, 0.1)) isa NTuple{3, Float64}
            @test @allocated(push_velocity_4vel(pusher, 0.5, 0.2, -0.1, 0.01, -0.02, 0.0, 0.0, 0.0, 1.0, 0.1)) == 0
        end
        @test @inferred(boris_push_4vel(0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.1)) isa NTuple{3, Float64}
        @test @inferred(vay_push_4vel(0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.1)) isa NTuple{3, Float64}
        @test @inferred(higuera_cary_push_4vel(0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.1)) isa NTuple{3, Float64}

        # 2. Exact Vay E × B equilibrium cancellation at ultra-relativistic γ = 10, large Δt
        gamma_target = 10.0
        vd = sqrt(1.0 - 1.0 / gamma_target^2)
        ux0 = gamma_target * vd
        Bz = 2.0
        Ey = vd * Bz # E + v × B = 0 for v = (vd, 0, 0), B = (0, 0, Bz)
        qdt2m = 2.5

        ux_v, uy_v, uz_v = vay_push_4vel(ux0, 0.0, 0.0, 0.0, Ey, 0.0, 0.0, 0.0, Bz, qdt2m)
        @test isapprox(ux_v, ux0; rtol = 1.0e-13)
        @test isapprox(uy_v, 0.0; atol = 1.0e-13)
        @test isapprox(uz_v, 0.0; atol = 1.0e-15)

        ux_hc, uy_hc, uz_hc = higuera_cary_push_4vel(ux0, 0.0, 0.0, 0.0, Ey, 0.0, 0.0, 0.0, Bz, qdt2m)
        ux_b, uy_b, uz_b = boris_push_4vel(ux0, 0.0, 0.0, 0.0, Ey, 0.0, 0.0, 0.0, Bz, qdt2m)
        @test abs(uy_b) > 1.0e-3 # Boris suffers E×B spurious drift at large γ, Δt
        @test isfinite(ux_hc) && isfinite(uy_hc) && uz_hc == 0.0

        # 3. Relativistic gyro-motion Ω_c = q B / (γ m) & exact |u| conservation
        u0 = 1.5
        gamma0 = sqrt(1.0 + u0^2)
        B0 = 2.0
        T_gyro = 2π * gamma0 / B0
        nsteps = 400
        dt = T_gyro / nsteps
        for pusher in (PUSHER_BORIS, PUSHER_VAY, PUSHER_HIGUERA_CARY)
            x, y, z = 0.0, 0.0, 0.0
            ux, uy, uz = u0, 0.0, 0.0
            for _ in 1:nsteps
                ux, uy, uz = push_velocity_4vel(pusher, ux, uy, uz, 0.0, 0.0, 0.0, 0.0, 0.0, B0, 0.5 * dt)
                inv_g = 1.0 / sqrt(1.0 + ux^2 + uy^2 + uz^2)
                x += (ux * inv_g) * dt
                y += (uy * inv_g) * dt
                @test isapprox(sqrt(ux^2 + uy^2 + uz^2), u0; rtol = 1.0e-12)
            end
            @test isapprox(x, 0.0; atol = 2.0e-3)
            @test isapprox(y, 0.0; atol = 2.0e-3)
            @test isapprox(ux, u0; atol = 2.0e-3)
            @test isapprox(uy, 0.0; atol = 2.0e-3)
        end

        # 4. Relativistic ExplicitPICSimulation & ImplicitPICSimulation end-to-end
        g = PICGrid(GridConfig(n_cells = (8, 8, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (8.0, 8.0, 1.0), is_periodic = (true, true, true)))
        sp_rel = [SpeciesConfig(name = "e", charge = -1.0, mass = 1.0, ppc = (2, 2, 1), density = 1.0, u_bulk = (1.5, 0.0, 0.0), u_th = (0.3, 0.3, 0.3))]

        for pusher in (PUSHER_VAY, PUSHER_HIGUERA_CARY)
            esim = ExplicitPICSimulation(
                g, sp_rel;
                solver_cfg = ExplicitSolverConfig(relativistic = true, pusher = pusher, cfl = 0.5),
            )
            init_particles_maxwellian!(esim.species[1], g; rng = MersenneTwister(11))
            init_explicit_fields!(esim; B_fn = (x, y, z) -> (0.0, 0.0, 1.0))
            dt_e = 0.25 * explicit_cfl_dt(esim)
            for _ in 1:3
                step_explicit_pic!(esim, dt_e)
            end
            @test isfinite(esim.total_plasma_energy) && esim.total_plasma_energy > 0.0
        end

        isim = ImplicitPICSimulation(
            g, sp_rel;
            solver_cfg = ImplicitSolverConfig(relativistic = true, pusher = PUSHER_HIGUERA_CARY, tol = 1.0e-8),
        )
        init_particles_maxwellian!(isim.species[1], g; rng = MersenneTwister(12))
        init_implicit_fields!(isim; B_fn = (x, y, z) -> (0.0, 0.0, 1.0))
        for _ in 1:2
            step_implicit_pic!(isim, 0.05)
        end
        @test isfinite(isim.total_plasma_energy) && isim.total_plasma_energy > 0.0
        @test isim.last_krylov_rnorm < 1.0e-6
    end

    @testset "Higher-Order B-Spline Shapes (TSC Val(2), PCS Val(3))" begin
        # 1. Config validation
        g1 = PICGrid(GridConfig(n_cells = (8, 8, 1), n_ghost = 1, is_periodic = (true, true, true)))
        sp1 = [SpeciesConfig(name = "i", charge = 1.0, mass = 1.0, ppc = (1, 1, 1))]
        @test_throws ArgumentError HybridSimulation(g1, sp1; solver_cfg = HybridSolverConfig(shape_order = 2))
        @test_throws ArgumentError ExplicitPICSimulation(g1, sp1; solver_cfg = ExplicitSolverConfig(shape_order = 2))
        g3 = PICGrid(GridConfig(n_cells = (8, 8, 1), n_ghost = 3, is_periodic = (true, true, true)))
        @test_throws ArgumentError ImplicitPICSimulation(g3, sp1; solver_cfg = ImplicitSolverConfig(shape_order = 2))

        # 2. Zero-allocation check on Val(2) and Val(3) Esirkepov & B-spline gather
        arr_raw = zeros(Float64, 10 * 10 * 10 * 3)
        GC.@preserve arr_raw begin
            arr2 = AMReX.Array4View{Float64}(pointer(arr_raw), (-3, -3, -3), (10, 10, 10, 3))
            x0 = (0.32, 0.44, 0.0)
            x1 = (0.35, 0.47, 0.0)
            plo = (0.0, 0.0, 0.0)
            inv_dx = (10.0, 10.0, 10.0)
            dx = (0.1, 0.1, 0.1)
            for ord in (Val(1), Val(2), Val(3))
                @test @inferred(interpolate_node_vector_bspline(arr2, 0.32, 0.44, 0.0, plo, inv_dx, true, ord)) isa NTuple{3, Float64}
                @test @allocated(interpolate_node_vector_bspline(arr2, 0.32, 0.44, 0.0, plo, inv_dx, true, ord)) == 0
                deposit_esirkepov!(arr2, x0, x1, 1.0, 0.25, plo, inv_dx, dx, 100.0, 1000.0, true, ord)
                @test @allocated(deposit_esirkepov!(arr2, x0, x1, 1.0, 0.25, plo, inv_dx, dx, 100.0, 1000.0, true, ord)) == 0
            end
        end

        # 3. Exact discrete charge conservation div_node_to_center(J) + d_t average_node_to_center(rho) == 0
        for is_3d in (false, true)
            nc = is_3d ? (8, 8, 8) : (12, 12, 1)
            phi = is_3d ? (4.0, 4.0, 4.0) : (6.0, 6.0, 1.0)
            g_cc = PICGrid(GridConfig(n_cells = nc, prob_lo = (0.0, 0.0, 0.0), prob_hi = phi, is_periodic = (true, true, true), n_ghost = 3))
            geom = geometry(g_cc, 0)
            plo = prob_lo(g_cc, 0)
            dx = cell_size(g_cc, 0)
            inv_dx = inv_cell_size(g_cc, 0)
            inv_vol = inv_cell_volume(g_cc, 0)
            dt = 0.05
            inv_dt = 1.0 / dt

            for ord in (Val(2), Val(3))
                rho0_mf = allocate_node_mf(g_cc, 0, 1, 3)
                rho1_mf = allocate_node_mf(g_cc, 0, 1, 3)
                j_mf = allocate_node_mf(g_cc, 0, 3, 3)
                c_rho0 = allocate_cell_mf(g_cc, 0, 1, 0)
                c_rho1 = allocate_cell_mf(g_cc, 0, 1, 0)
                c_divJ = allocate_cell_mf(g_cc, 0, 1, 0)

                x0 = is_3d ? (1.85, 2.15, 1.95) : (2.75, 3.15, 0.0)
                v = is_3d ? (2.1, -1.7, 1.3) : (2.3, -1.9, 0.7)
                x1 = is_3d ? (x0[1] + v[1] * dt, x0[2] + v[2] * dt, x0[3] + v[3] * dt) :
                             (x0[1] + v[1] * dt, x0[2] + v[2] * dt, 0.0)
                q = 1.37

                AMReX.each_fab(j_mf) do mfi, _, j_arr
                    rx, ry, _ = AMReX.bounds(AMReX.valid_box(mfi))
                    # Single box spanning periodic grid in this unit test
                    r0_arr = AMReX.array4(rho0_mf, mfi)
                    r1_arr = AMReX.array4(rho1_mf, mfi)
                    deposit_node_scalar_bspline!(r0_arr, x0[1], x0[2], x0[3], plo, inv_dx, q * inv_vol, g_cc.is_fake_2d, ord, 1)
                    deposit_node_scalar_bspline!(r1_arr, x1[1], x1[2], x1[3], plo, inv_dx, q * inv_vol, g_cc.is_fake_2d, ord, 1)
                    ok = deposit_esirkepov!(j_arr, x0, x1, q, v[3], plo, inv_dx, dx, inv_dt, inv_vol, g_cc.is_fake_2d, ord)
                    @test ok
                end
                for mf in (rho0_mf, rho1_mf, j_mf)
                    AMReX.sum_boundary!(mf, geom)
                    AMReX.fill_boundary!(mf, geom)
                    apply_fake2d_k_clamp!(mf, g_cc.is_fake_2d)
                end
                average_node_to_center!(rho0_mf, c_rho0; is_fake_2d = g_cc.is_fake_2d)
                average_node_to_center!(rho1_mf, c_rho1; is_fake_2d = g_cc.is_fake_2d)
                div_node_to_center!(j_mf, c_divJ, inv_dx; is_fake_2d = g_cc.is_fake_2d)

                max_err_ref = Ref(0.0)
                AMReX.each_fab(c_divJ) do mfi, vbx, d_arr
                    r0 = AMReX.array4(c_rho0, mfi)
                    r1 = AMReX.array4(c_rho1, mfi)
                    rx, ry, rz = AMReX.bounds(vbx)
                    m_loc = 0.0
                    for k in rz, j in ry, i in rx
                        res = d_arr[i, j, k, 1] + (r1[i, j, k, 1] - r0[i, j, k, 1]) * inv_dt
                        m_loc = max(m_loc, abs(res))
                    end
                    max_err_ref[] = max(max_err_ref[], m_loc)
                end
                @test max_err_ref[] < 1.0e-12
            end
        end

        # 4. End-to-end HybridSimulation (TSC) and ExplicitPICSimulation (PCS)
        sp_ho = [SpeciesConfig(name = "i", charge = 1.0, mass = 1.0, ppc = (2, 2, 1), density = 1.0, u_th = (0.05, 0.05, 0.05))]
        hsim = HybridSimulation(g3, sp_ho; solver_cfg = HybridSolverConfig(shape_order = 2))
        init_particles_maxwellian!(hsim.species[1], g3; rng = MersenneTwister(21))
        init_hybrid_fields!(hsim; B_fn = (x, y, z) -> (0.0, 0.0, 1.0))
        step_hybrid!(hsim, 0.005)
        @test isfinite(hsim.total_plasma_energy) && hsim.total_plasma_energy > 0.0

        esim3 = ExplicitPICSimulation(g3, sp_ho; solver_cfg = ExplicitSolverConfig(shape_order = 3, cfl = 0.5))
        init_particles_maxwellian!(esim3.species[1], g3; rng = MersenneTwister(22))
        init_explicit_fields!(esim3; B_fn = (x, y, z) -> (0.0, 0.0, 1.0))
        step_explicit_pic!(esim3, 0.25 * explicit_cfl_dt(esim3))
        @test isfinite(esim3.total_plasma_energy) && esim3.total_plasma_energy > 0.0
    end

    @testset "AMR Sync, Dynamic Regridding & Particle-Weighted Load Balancing" begin
        # 2-level HybridSimulation with refine box on left half
        cfg_amr = GridConfig(
            n_cells = (16, 16, 1),
            prob_lo = (0.0, 0.0, 0.0),
            prob_hi = (8.0, 8.0, 1.0),
            is_periodic = (true, true, true),
            max_level = 1,
            max_grid_size = 8,
            n_ghost = 2,
        )
        left_box = BoxShape((0.5, 0.5, -1.0), (3.5, 7.5, 2.0))
        g_amr = PICGrid(cfg_amr; refine_shapes = AbstractGeoShape[left_box])
        @test n_levels(g_amr) == 2

        sp_amr = [SpeciesConfig(name = "i", charge = 1.0, mass = 1.0, ppc = (2, 2, 1), density = 1.0, u_th = (0.05, 0.05, 0.05))]
        hsim = HybridSimulation(g_amr, sp_amr; solver_cfg = HybridSolverConfig(use_predictor_corrector = false))
        n_init = init_particles_maxwellian!(hsim.species[1], g_amr; rng = MersenneTwister(31))
        init_hybrid_fields!(hsim; B_fn = (x, y, z) -> (0.2 * sin(2π * y / 8.0), 0.1, 1.0))

        for _ in 1:2
            step_hybrid!(hsim, 0.005)
        end
        @test Int(AMReX.total_number_of_particles(hsim.species[1].pc)) == n_init

        # Clear static shape & regrid dynamically to right side
        AMReX.clear_refine_boxes!(g_amr.amr)
        tag_right = (lev, tags, _t) -> begin
            lev == 0 || return
            plo = prob_lo(g_amr, lev)
            dx = cell_size(g_amr, lev)
            AMReX.each_fab(tags) do _, vbx, tarr
                rx, ry, rz = AMReX.bounds(vbx)
                for k in rz, j in ry, i in rx
                    xc = plo[1] + (i + 0.5) * dx[1]
                    yc = plo[2] + (j + 0.5) * dx[2]
                    tarr[i, j, k, 1] = (4.5 <= xc <= 7.5 && 0.5 <= yc <= 7.5) ? Int8(AMReX.TagSet) : Int8(AMReX.TagClear)
                end
            end
        end
        eb_before = calc_B_energy(g_amr, hsim.center_B)
        regrid_pic!(hsim, tag_right; load_balance = true, particle_weight = 2.0, strategy = :knapsack)
        @test n_levels(hsim.grid) == 2
        @test Int(AMReX.total_number_of_particles(hsim.species[1].pc)) == n_init
        eb_after = calc_B_energy(hsim.grid, hsim.center_B)
        @test isapprox(eb_after, eb_before; rtol = 5.0e-2)
        step_hybrid!(hsim, 0.005)
        @test isfinite(hsim.total_plasma_energy)

        # SFC load balancing & dynamic coarsening back to 1 level
        load_balance_pic!(hsim; particle_weight = 1.5, strategy = :sfc)
        @test Int(AMReX.total_number_of_particles(hsim.species[1].pc)) == n_init
        tag_clear = (lev, tags, _t) -> begin
            AMReX.each_fab(tags) do _, vbx, tarr
                rx, ry, rz = AMReX.bounds(vbx)
                for k in rz, j in ry, i in rx
                    tarr[i, j, k, 1] = Int8(AMReX.TagClear)
                end
            end
        end
        regrid_pic!(hsim, tag_clear)
        @test n_levels(hsim.grid) == 1
        @test Int(AMReX.total_number_of_particles(hsim.species[1].pc)) == n_init

        # 2-level ExplicitPICSimulation step + regrid preserves uniform B and particles
        g_exp = PICGrid(cfg_amr; refine_shapes = AbstractGeoShape[left_box])
        esim = ExplicitPICSimulation(g_exp, sp_amr; solver_cfg = ExplicitSolverConfig(cfl = 0.5))
        n_exp = init_particles_maxwellian!(esim.species[1], g_exp; rng = MersenneTwister(32))
        init_explicit_fields!(esim; B_fn = (x, y, z) -> (0.0, 0.0, 1.5))
        step_explicit_pic!(esim, 0.25 * explicit_cfl_dt(esim))
        regrid_pic!(esim, tag_right)
        @test n_levels(esim.grid) == 2
        @test Int(AMReX.total_number_of_particles(esim.species[1].pc)) == n_exp
        step_explicit_pic!(esim, 0.25 * explicit_cfl_dt(esim))
        @test isfinite(esim.total_plasma_energy)
    end

    @testset "Diagnostics: VDF, Virtual Satellite, 1D Power Spectrum & Dispersion (k, ω)" begin
        # 1. VDF binning (1D, 2D, and par/perp)
        g = PICGrid(GridConfig(n_cells = (12, 12, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (6.0, 6.0, 1.0), is_periodic = (true, true, true), max_grid_size = 6))
        sp_cfg = SpeciesConfig(name = "i", charge = 1.0, mass = 1.0, ppc = (4, 4, 1), density = 1.0, u_bulk = (0.3, -0.2, 0.0), u_th = (0.1, 0.1, 0.1))
        hsim = HybridSimulation(g, [sp_cfg])
        init_particles_maxwellian!(hsim.species[1], g; rng = MersenneTwister(41))
        init_hybrid_fields!(hsim; B_fn = (x, y, z) -> (1.0 / sqrt(2.0), 1.0 / sqrt(2.0), 0.0))

        cx, ex, counts, wsum = compute_vdf_1d(hsim.species[1], g; component = :vx, nbins = 48, normalize = true)
        @test wsum > 0.0
        dv = ex[2] - ex[1]
        @test isapprox(sum(counts) * dv, 1.0; atol = 1.0e-12)
        mean_vx = sum(cx .* counts) * dv
        @test isapprox(mean_vx, 0.3; atol = 2.5e-2)

        sub_box = BoxShape((0.0, 0.0, -1.0), (3.0, 6.0, 2.0))
        _, _, _, w_half = compute_vdf_1d(hsim.species[1], g; component = :vx, region = sub_box, normalize = true)
        @test isapprox(w_half, 0.5 * wsum; rtol = 5.0e-2)

        c1, c2, e1, e2, h2d, w2d = compute_vdf_2d(hsim.species[1], g; comp1 = :vx, comp2 = :vy, nbins = (24, 24), normalize = true)
        @test isapprox(sum(h2d) * (e1[2] - e1[1]) * (e2[2] - e2[1]), 1.0; atol = 1.0e-12)
        @test isapprox(w2d, wsum; rtol = 1.0e-12)

        vpar_c, vperp_c, epar, eperp, hpp, wpp = compute_vdf_par_perp(hsim.species[1], g, hsim.node_B; nbins = (24, 24), normalize = true)
        dvpar = epar[2] - epar[1]
        dvperp = eperp[2] - eperp[1]
        @test isapprox(sum(hpp) * dvpar * dvperp, 1.0; atol = 1.0e-12)
        # Expected bulk v_par = (0.3 - 0.2) / sqrt(2) ≈ 0.0707
        mean_vpar = sum(vpar_c[i] * hpp[i, j] for i in eachindex(vpar_c), j in eachindex(vperp_c)) * dvpar * dvperp
        @test isapprox(mean_vpar, (0.3 - 0.2) / sqrt(2.0); atol = 3.0e-2)

        # 2. Virtual satellite trajectory sampling
        sat = VirtualSatelliteTracker(t -> (1.5 + t, 3.0, 0.0); name = "mms1", dn = 1)
        B_exact(x, y, z) = (0.5 + 0.1 * x, -0.3 + 0.05 * y, 1.0)
        E_exact(x, y, z) = (0.02 * x, -0.01 * y, 0.0)
        init_hybrid_fields!(hsim; B_fn = B_exact, E_fn = E_exact)
        rec0 = sample_virtual_satellite!(sat, hsim)
        @test rec0 !== nothing
        @test length(sat.records) == 1
        @test isapprox(rec0.B[1], 0.5 + 0.1 * 1.5; atol = 2.0e-3)
        @test isapprox(rec0.E[1], 0.02 * 1.5; atol = 1.0e-3)
        @test isapprox(rec0.rho, 1.0; rtol = 5.0e-2)

        # 3. 1D spatial power spectrum on power-of-2 nodal & non-power-of-2 cell MultiFabs
        g_spec = PICGrid(GridConfig(n_cells = (16, 4, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (8.0, 2.0, 1.0), is_periodic = (true, true, true)))
        h_spec = HybridSimulation(g_spec, [SpeciesConfig(name = "i", ppc = (1, 1, 1), density = 1.0)])
        init_hybrid_fields!(h_spec; B_fn = (x, y, z) -> (sin(2π * 3.0 * x / 8.0), 0.0, 1.0))
        sp_nodal = compute_power_spectrum_1d(g_spec, h_spec.node_B[1]; axis = 1, comp = 1)
        idx_peak = argmax(sp_nodal.power)
        @test idx_peak == 4 # k index 0, 1, 2, 3 -> 4th entry corresponds to mode m = 3
        @test isapprox(sp_nodal.k[idx_peak], 2π * 3.0 / 8.0; rtol = 1.0e-12)

        g_np2 = PICGrid(GridConfig(n_cells = (12, 4, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (6.0, 2.0, 1.0), is_periodic = (true, true, true)))
        h_np2 = HybridSimulation(g_np2, [SpeciesConfig(name = "i", ppc = (1, 1, 1), density = 1.0)])
        init_hybrid_fields!(h_np2; B_fn = (x, y, z) -> (cos(2π * 2.0 * x / 6.0), 0.0, 1.0))
        sp_cell = compute_power_spectrum_1d(g_np2, h_np2.center_B[1]; axis = 1, comp = 1)
        @test argmax(sp_cell.power) == 3 # mode m = 2

        # 4. 2D dispersion relation ω(k) on traveling wave cos(k0*x - ω0*t)
        nx, nt = 32, 32
        Lx, Tt = 8.0, 4.0
        dx_s = Lx / nx
        dt_s = Tt / nt
        k0 = 2π * 3 / Lx
        w0 = 2π * 5 / Tt
        snap = [cos(k0 * (i - 1) * dx_s - w0 * (j - 1) * dt_s) for i in 1:nx, j in 1:nt]
        disp = compute_dispersion_wk(snap, dx_s, dt_s; hann_window = false)
        ij = argmax(disp.power)
        @test isapprox(disp.k[ij[1]], k0; rtol = 1.0e-12)
        @test isapprox(disp.omega[ij[2]], w0; rtol = 1.0e-12)
    end
end

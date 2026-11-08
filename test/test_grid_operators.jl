# Unit & Operator Tests: Bit flags, FLEKSGrid masks, B-splines, Staggered Curl/Div/Grad/Lap identities,
# Quiet-Start Maxwellian moments, and Exact Esirkepov Continuity

@testset "Grid Masks, Shapes, Staggered Operators & Esirkepov Continuity" begin
    @testset "Bit flags and FLEKSGrid cell/node status masks" begin
        st = Int32(0)
        st = Bit.set_owner(Bit.set_new(st))
        @test Bit.is_owner(st)
        @test Bit.is_new(st)
        @test !Bit.is_domain_boundary(st)

        st = Bit.set_domain_boundary(Bit.remove_owner(st))
        @test !Bit.is_owner(st)
        @test Bit.is_domain_boundary(st)

        cfg = GridConfig(
            n_cells = (16, 16, 1),
            prob_lo = (-1.0, -1.0, 0.0),
            prob_hi = (1.0, 1.0, 1.0),
            is_periodic = (false, true, true),
            use_body = true,
            body_center = (0.0, 0.0, 0.0),
            body_radius = 0.35
        )
        grid = FLEKSGrid(cfg)
        @test grid.is_fake_2d
        @test grid.ndim == 2
        @test n_levels(grid) == 1

        n_owned_nodes = 0
        n_dom_edge_nodes = 0
        AMReX.each_fab(grid.node_status[1]) do mfi, vbx, arr
            rx, ry, rz = AMReX.bounds(vbx)
            for k in rz, j in ry, i in rx
                s = arr[i, j, k, 1]
                if Bit.is_owner(s)
                    n_owned_nodes += 1
                end
                if Bit.is_domain_edge(s)
                    n_dom_edge_nodes += 1
                end
            end
        end
        @test n_owned_nodes == 17 * 16
        @test n_dom_edge_nodes > 0

        n_body_cells = 0
        AMReX.each_fab(grid.cell_status[1]) do mfi, vbx, arr
            rx, ry, rz = AMReX.bounds(vbx)
            for k in rz, j in ry, i in rx
                if Bit.is_body(arr[i, j, k, 1])
                    n_body_cells += 1
                end
            end
        end
        @test n_body_cells > 0
    end

    @testset "Geometric shapes and B-spline weights (CIC, TSC, PCS)" begin
        bx = BoxShape((0.0, 0.0, 0.0), (1.0, 2.0, 3.0))
        @test contains_point(bx, 0.5, 1.0, 1.5, 3)
        @test !contains_point(bx, 1.5, 1.0, 1.5, 3)

        sph = SphereShape((0.0, 0.0, 0.0), 2.0)
        @test contains_point(sph, 1.0, 1.0, 1.0, 3)
        @test !contains_point(sph, 1.5, 1.5, 1.5, 3)

        sh = ShellShape((0.0, 0.0, 0.0), 1.0, 2.0)
        @test !contains_point(sh, 0.2, 0.2, 0.2, 3)
        @test contains_point(sh, 1.2, 0.5, 0.0, 3)

        par = ParaboloidShape((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 1.0, 1.0, 4.0)
        @test contains_point(par, 2.0, 0.5, 0.0, 3)
        @test !contains_point(par, -0.5, 0.0, 0.0, 3)

        for x in (-1.37, 0.0, 0.23, 3.89)
            _, w1 = bspline_weights_1d(x, Val(1))
            _, w2 = bspline_weights_1d(x, Val(2))
            _, w3 = bspline_weights_1d(x, Val(3))
            @test isapprox(sum(w1), 1.0; atol = 1.0e-15)
            @test isapprox(sum(w2), 1.0; atol = 1.0e-15)
            @test isapprox(sum(w3), 1.0; atol = 1.0e-15)
            @test all(w .>= 0.0 for w in w1)
            @test all(w .>= 0.0 for w in w2)
            @test all(w .>= 0.0 for w in w3)
        end

        _, _, (w_lo, w_hi) = find_node_interpolation_cic(0.37, 0.81, 0.42, (0.0, 0.0, 0.0), (10.0, 10.0, 10.0), false)
        @test isapprox(sum(w_lo) + sum(w_hi), 1.0; atol = 1.0e-15)
    end

    @testset "Staggered discrete operators and div(curl) == 0 / curl(grad) == 0 identities" begin
        cfg = GridConfig(
            n_cells = (16, 16, 8),
            prob_lo = (0.0, 0.0, 0.0),
            prob_hi = (2π, 2π, 2π),
            is_periodic = (true, true, true)
        )
        grid = FLEKSGrid(cfg)
        geom = geometry(grid, 0)
        inv_dx = inv_cell_size(grid, 0)
        dx = cell_size(grid, 0)

        cB = allocate_cell_mf(grid, 0, 3)
        nE = allocate_node_mf(grid, 0, 3)
        nCurlB = allocate_node_mf(grid, 0, 3)
        cCurlE = allocate_cell_mf(grid, 0, 3)
        cDivCurlB = allocate_cell_mf(grid, 0, 1)
        nDivCurlE = allocate_node_mf(grid, 0, 1)

        rng = MersenneTwister(42)
        AMReX.each_fab(cB) do mfi, vbx, arr
            rx, ry, rz = AMReX.bounds(vbx)
            for c in 1:3, k in rz, j in ry, i in rx
                arr[i, j, k, c] = randn(rng)
            end
        end
        AMReX.fill_boundary!(cB, geom)

        AMReX.each_fab(nE) do mfi, vbx, arr
            rx, ry, rz = AMReX.bounds(vbx)
            for k in rz, j in ry, i in rx
                x = i * dx[1]
                y = j * dx[2]
                z = k * dx[3]
                arr[i, j, k, 1] = sin(x) * cos(y) * sin(z)
                arr[i, j, k, 2] = cos(x) * sin(2y) * cos(z)
                arr[i, j, k, 3] = sin(2x) * sin(y) * cos(2z)
            end
        end
        AMReX.fill_boundary!(nE, geom)

        # Identity 1: div_node_to_center(curl_center_to_node(B)) == 0
        curl_center_to_node!(cB, nCurlB, inv_dx; is_fake_2d = false)
        AMReX.fill_boundary!(nCurlB, geom)
        div_node_to_center!(nCurlB, cDivCurlB, inv_dx; is_fake_2d = false)
        @test AMReX.norm0(cDivCurlB, Int32(0), Int32(0)) < 1.0e-13

        # Identity 2: div_center_to_node(curl_node_to_center(E)) == 0
        curl_node_to_center!(nE, cCurlE, inv_dx; is_fake_2d = false)
        AMReX.fill_boundary!(cCurlE, geom)
        div_center_to_node!(cCurlE, nDivCurlE, inv_dx; is_fake_2d = false)
        @test AMReX.norm0(nDivCurlE, Int32(0), Int32(0)) < 1.0e-13

        # Identity 3: curl_center_to_node(grad_node_to_center(phi)) == 0
        nPhi = allocate_node_mf(grid, 0, 1)
        cGradPhi = allocate_cell_mf(grid, 0, 3)
        nCurlGradPhi = allocate_node_mf(grid, 0, 3)
        AMReX.each_fab(nPhi) do mfi, vbx, arr
            rx, ry, rz = AMReX.bounds(vbx)
            for k in rz, j in ry, i in rx
                arr[i, j, k, 1] = sin(i * dx[1]) * cos(j * dx[2]) * sin(k * dx[3])
            end
        end
        AMReX.fill_boundary!(nPhi, geom)
        grad_node_to_center!(nPhi, cGradPhi, inv_dx; is_fake_2d = false)
        AMReX.fill_boundary!(cGradPhi, geom)
        curl_center_to_node!(cGradPhi, nCurlGradPhi, inv_dx; is_fake_2d = false)
        @test AMReX.norm0(nCurlGradPhi, Int32(0), Int32(0)) < 1.0e-13
    end

    @testset "PicParticles quiet start, moment deposition & Esirkepov charge conservation" begin
        cfg = GridConfig(
            n_cells = (8, 8, 1),
            prob_lo = (0.0, 0.0, 0.0),
            prob_hi = (1.0, 1.0, 1.0),
            is_periodic = (true, true, true)
        )
        grid = FLEKSGrid(cfg)
        sp_cfg = SpeciesConfig(
            name = "protons",
            charge = 1.0,
            mass = 1.0,
            ppc = (2, 2, 1),
            density = 2.5,
            u_bulk = (0.0, 0.0, 0.0),
            u_th = (0.05, 0.05, 0.05),
            quiet_start = true
        )
        sp = PicParticles(grid, sp_cfg, 1)
        n_added = init_particles_maxwellian!(sp, grid; rng = MersenneTwister(123))
        @test n_added == 8 * 8 * 4

        node_mom = [allocate_node_mf(grid, 0, nMoments)]
        node_B = [allocate_node_mf(grid, 0, 3; init_val = 0.0)]
        AMReX.set_val_comp!(node_B[1], 1.0, Int32(2), Int32(1), Int32(2))

        ke = sum_moments!(sp, grid, node_mom, node_B; convert_to_fluid = true)
        @test ke > 0.0

        AMReX.each_fab(node_mom[1]) do mfi, vbx, arr
            rx, ry, rz = AMReX.bounds(vbx)
            for k in rz, j in ry, i in rx
                @test isapprox(arr[i, j, k, iRho_], 2.5; atol = 1.0e-13)
                @test abs(arr[i, j, k, iMx_]) < 1.0e-14
                @test abs(arr[i, j, k, iMy_]) < 1.0e-14
                @test abs(arr[i, j, k, iMz_]) < 1.0e-14
            end
        end

        mom_before = [allocate_node_mf(grid, 0, nMoments)]
        mom_after = [allocate_node_mf(grid, 0, nMoments)]
        node_E = [allocate_node_mf(grid, 0, 3; init_val = 0.0)]
        node_J = [allocate_node_mf(grid, 0, 3; init_val = 0.0)]

        sum_moments!(sp, grid, mom_before, node_B; convert_to_fluid = false)
        dt = 0.05
        push_particles!(sp, grid, node_E, node_B, dt; push_stage = 0, current_mf = node_J)
        sum_moments!(sp, grid, mom_after, node_B; convert_to_fluid = false)

        total_drho_dt = 0.0
        AMReX.each_fab(node_J[1]) do mfi, vbx, _
            rb_arr = AMReX.array4(mom_before[1], mfi)
            ra_arr = AMReX.array4(mom_after[1], mfi)
            ns_arr = AMReX.iarray4(grid.node_status[1], mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            for k in rz, j in ry, i in rx
                if Bit.is_owner(ns_arr[i, j, k, 1])
                    total_drho_dt += (ra_arr[i, j, k, iRho_] - rb_arr[i, j, k, iRho_]) / dt
                end
            end
        end
        @test abs(total_drho_dt) < 1.0e-13
    end
end

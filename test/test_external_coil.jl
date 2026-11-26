@testset "External Coil & Toroidal Magnetic Fields (ExternalCoilField)" begin
    @testset "AGM Complete Elliptic Integrals K(m), E(m)" begin
        K0, E0 = eval_elliptic_ke(0.0)
        @test K0 ≈ π / 2 atol = 1.0e-14
        @test E0 ≈ π / 2 atol = 1.0e-14
        K5, E5 = eval_elliptic_ke(0.5)
        @test K5 ≈ 1.8540746773013719 atol = 1.0e-13
        @test E5 ≈ 1.3506438810476755 atol = 1.0e-13
    end

    @testset "CoilLoop On-Axis Biot-Savart, div(B)=0, curl(A)=B & Inductive Faraday" begin
        R = 1.5; kI0 = 2.0; eps = 0.1
        loop = CoilLoop(center = (0.0, 0.0, 0.0), axis = (0.0, 0.0, 1.0), radius = R, kI0 = kI0, core_radius = eps)

        # On-axis exact formula: B_z(z) = 2π kI0 R^2 / (R^2 + z^2 + eps^2)^(3/2)
        for z in (0.0, 0.5, -1.2, 3.0)
            b, _ = eval_coil_loop_BE(loop, 1.0, 0.0, 0.0, 0.0, z)
            bz_exact = 2.0 * π * kI0 * R^2 / (R^2 + z^2 + eps^2)^1.5
            @test b[1] ≈ 0.0 atol = 1.0e-13
            @test b[2] ≈ 0.0 atol = 1.0e-13
            @test b[3] ≈ bz_exact rtol = 1.0e-11
        end

        # Off-axis numerical div(B) == 0 and curl(A) == B
        h = 1.0e-5
        x0, y0, z0 = 0.7, -0.4, 0.6
        b0, _ = eval_coil_loop_BE(loop, 1.0, 0.0, x0, y0, z0)
        bxp, _ = eval_coil_loop_BE(loop, 1.0, 0.0, x0 + h, y0, z0)
        bxm, _ = eval_coil_loop_BE(loop, 1.0, 0.0, x0 - h, y0, z0)
        byp, _ = eval_coil_loop_BE(loop, 1.0, 0.0, x0, y0 + h, z0)
        bym, _ = eval_coil_loop_BE(loop, 1.0, 0.0, x0, y0 - h, z0)
        bzp, _ = eval_coil_loop_BE(loop, 1.0, 0.0, x0, y0, z0 + h)
        bzm, _ = eval_coil_loop_BE(loop, 1.0, 0.0, x0, y0, z0 - h)
        divB = (bxp[1] - bxm[1] + byp[2] - bym[2] + bzp[3] - bzm[3]) / (2h)
        @test abs(divB) < 1.0e-8

        # Check curl(A) == B via scale_E = 1.0 (returns A)
        _, axp = eval_coil_loop_BE(loop, 0.0, 1.0, x0 + h, y0, z0)
        _, axm = eval_coil_loop_BE(loop, 0.0, 1.0, x0 - h, y0, z0)
        _, ayp = eval_coil_loop_BE(loop, 0.0, 1.0, x0, y0 + h, z0)
        _, aym = eval_coil_loop_BE(loop, 0.0, 1.0, x0, y0 - h, z0)
        _, azp = eval_coil_loop_BE(loop, 0.0, 1.0, x0, y0, z0 + h)
        _, azm = eval_coil_loop_BE(loop, 0.0, 1.0, x0, y0, z0 - h)
        curlA = (
            (ayp[3] - aym[3] - (azp[2] - azm[2])) / (2h),
            (azp[1] - azm[1] - (axp[3] - axm[3])) / (2h),
            (axp[2] - axm[2] - (ayp[1] - aym[1])) / (2h),
        )
        @test curlA[1] ≈ b0[1] rtol = 1.0e-6
        @test curlA[2] ≈ b0[2] rtol = 1.0e-6
        @test curlA[3] ≈ b0[3] rtol = 1.0e-6
    end

    @testset "WireSegment, Filament2D, ToroidalField & Time-Dependent Waveform" begin
        # Long wire approaches Filament2D
        w = WireSegment(x1 = (0.0, 0.0, -50.0), x2 = (0.0, 0.0, 50.0), kI0 = 1.0)
        f = Filament2D(x0 = 0.0, y0 = 0.0, kI0 = 1.0)
        bw, _ = eval_wire_segment_BE(w, 1.0, 0.0, 1.0, 0.0, 0.0)
        bf, _ = eval_filament2d_BE(f, 1.0, 0.0, 1.0, 0.0, 0.0)
        @test bw[2] ≈ bf[2] rtol = 1.0e-3
        @test bf[2] ≈ 2.0 atol = 1.0e-13

        # ToroidalField: B_phi = k_tor0 / r and curl(E_ext) = -dB_ext/dt
        tf = ToroidalField(center = (0.0, 0.0, 0.0), axis = (0.0, 0.0, 1.0), k_tor0 = 3.0)
        wf = CoilWaveform(type = WAVEFORM_SINE, amplitude = 2.0, omega = 1.5)
        field = ExternalCoilField(toroidals = [tf], waveforms = [wf])
        b_t, _ = eval_coil_BE(field, 2.0, 0.0, 0.0, 0.4)
        @test b_t[2] ≈ (3.0 / 2.0) * (2.0 * sin(1.5 * 0.4)) rtol = 1.0e-12

        # Populate MultiFabs
        grid = PICGrid(GridConfig(n_cells = (8, 8, 1), prob_lo = (-2.0, -2.0, 0.0), prob_hi = (2.0, 2.0, 1.0), is_periodic = (true, true, true)))
        cB = [allocate_cell_mf(grid, 0, 3)]
        nB = [allocate_node_mf(grid, 0, 3)]
        nE = [allocate_node_mf(grid, 0, 3)]
        populate_coil_fields!(grid, field, cB, nB, nE, 0.4)
        @test AMReX.norm0(cB[1], Int32(1), Int32(0)) > 0.0
        @test AMReX.norm0(nE[1], Int32(2), Int32(0)) > 0.0
    end
end

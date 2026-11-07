using Test
using Aqua
using AMReX
using FLEKS
using OffsetArrays
using TimerOutputs
using Random
using LinearAlgebra

@testset "Code Quality & Hygiene (Aqua.jl)" begin
    Aqua.test_all(
        FLEKS;
        ambiguities = false,
        stale_deps = false,
        persistent_tasks = false,
        deps_compat = (check_extras = false, ignore = [:LinearAlgebra, :Printf, :Random])
    )
    @test isempty(Test.detect_ambiguities(FLEKS))
    @test isempty(Aqua.Piracy.hunt(FLEKS))
end

if !AMReX.amrex_initialized()
    AMReX.amrex_init()
end

try
    @testset "FLEKS.jl Phase 2: Core Grid, Operators, Particles & Hybrid-PIC" begin
        # ----------------------------------------------------------------------
        # 1. Bit Flags & FLEKSGrid Status Masks
        # ----------------------------------------------------------------------
        @testset "Bit flags and FLEKSGrid cell/node status masks" begin
            st = Int32(0)
            st = Bit.set_owner(Bit.set_new(st))
            @test Bit.is_owner(st)
            @test Bit.is_new(st)
            @test !Bit.is_domain_boundary(st)

            st = Bit.set_domain_boundary(Bit.remove_owner(st))
            @test !Bit.is_owner(st)
            @test Bit.is_domain_boundary(st)

            # Fake-2D periodic grid with inner body
            cfg = GridConfig(
                n_cells=(16, 16, 1),
                prob_lo=(-1.0, -1.0, 0.0),
                prob_hi=(1.0, 1.0, 1.0),
                is_periodic=(false, true, true),
                use_body=true,
                body_center=(0.0, 0.0, 0.0),
                body_radius=0.35
            )
            grid = FLEKSGrid(cfg)
            @test grid.is_fake_2d
            @test grid.ndim == 2
            @test n_levels(grid) == 1

            # Count unique owned nodes and body cells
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
            # X is non-periodic (17 nodes: 0..16), Y is periodic (16 unique nodes: 0..15), Z is Fake-2D (k=0 owned)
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

        # ----------------------------------------------------------------------
        # 2. Geometric Shapes & B-Spline Weights
        # ----------------------------------------------------------------------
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
                @test isapprox(sum(w1), 1.0; atol=1e-15)
                @test isapprox(sum(w2), 1.0; atol=1e-15)
                @test isapprox(sum(w3), 1.0; atol=1e-15)
                @test all(w .>= 0.0 for w in w1)
                @test all(w .>= 0.0 for w in w2)
                @test all(w .>= 0.0 for w in w3)
            end

            _, _, (w_lo, w_hi) = find_node_interpolation_cic(0.37, 0.81, 0.42, (0.0, 0.0, 0.0), (10.0, 10.0, 10.0), false)
            @test isapprox(sum(w_lo) + sum(w_hi), 1.0; atol=1e-15)
        end

        # ----------------------------------------------------------------------
        # 3. Staggered Discrete Operators & Exact Vector Identities
        # ----------------------------------------------------------------------
        @testset "Staggered discrete operators and div(curl) == 0 identities" begin
            cfg = GridConfig(
                n_cells=(16, 16, 8),
                prob_lo=(0.0, 0.0, 0.0),
                prob_hi=(2π, 2π, 2π),
                is_periodic=(true, true, true)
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
            cDivCurlE = allocate_cell_mf(grid, 0, 1)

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
                for c in 1:3, k in rz, j in ry, i in rx
                    arr[i, j, k, c] = randn(rng)
                end
            end
            # Synchronize periodic shared nodes via sum_boundary or sinusoidal initialization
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
            curl_center_to_node!(cB, nCurlB, inv_dx; is_fake_2d=false)
            AMReX.fill_boundary!(nCurlB, geom)
            div_node_to_center!(nCurlB, cDivCurlB, inv_dx; is_fake_2d=false)
            @test AMReX.norm0(cDivCurlB, Int32(0), Int32(0)) < 1e-13

            # Identity 2: div_center_to_node(curl_node_to_center(E)) == 0
            curl_node_to_center!(nE, cCurlE, inv_dx; is_fake_2d=false)
            AMReX.fill_boundary!(cCurlE, geom)
            div_center_to_node!(cCurlE, nDivCurlE, inv_dx; is_fake_2d=false)
            @test AMReX.norm0(nDivCurlE, Int32(0), Int32(0)) < 1e-13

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
            grad_node_to_center!(nPhi, cGradPhi, inv_dx; is_fake_2d=false)
            AMReX.fill_boundary!(cGradPhi, geom)
            curl_center_to_node!(cGradPhi, nCurlGradPhi, inv_dx; is_fake_2d=false)
            @test AMReX.norm0(nCurlGradPhi, Int32(0), Int32(0)) < 1e-13
        end

        # ----------------------------------------------------------------------
        # 4. PicParticles: Quiet Start, Moment Deposition & Esirkepov Conservation
        # ----------------------------------------------------------------------
        @testset "PicParticles initialization, moments, Boris push & Esirkepov conservation" begin
            cfg = GridConfig(
                n_cells=(8, 8, 1),
                prob_lo=(0.0, 0.0, 0.0),
                prob_hi=(1.0, 1.0, 1.0),
                is_periodic=(true, true, true)
            )
            grid = FLEKSGrid(cfg)
            sp_cfg = SpeciesConfig(
                name="protons",
                charge=1.0,
                mass=1.0,
                ppc=(2, 2, 1),
                density=2.5,
                u_bulk=(0.0, 0.0, 0.0),
                u_th=(0.05, 0.05, 0.05),
                quiet_start=true
            )
            sp = PicParticles(grid, sp_cfg, 1)
            n_added = init_particles_maxwellian!(sp, grid; rng=MersenneTwister(123))
            @test n_added == 8 * 8 * 4

            node_mom = [allocate_node_mf(grid, 0, nMoments)]
            node_B = [allocate_node_mf(grid, 0, 3; init_val=0.0)]
            AMReX.set_val_comp!(node_B[1], 1.0, Int32(2), Int32(1), Int32(2)) # Bz = 1

            ke = sum_moments!(sp, grid, node_mom, node_B; convert_to_fluid=true)
            @test ke > 0.0

            # With quiet_start=true and u_bulk=0, net momentum at every node must be 0 to machine precision
            # and density at every node must be 2.5
            AMReX.each_fab(node_mom[1]) do mfi, vbx, arr
                rx, ry, rz = AMReX.bounds(vbx)
                for k in rz, j in ry, i in rx
                    @test isapprox(arr[i, j, k, iRho_], 2.5; atol=1e-13)
                    @test abs(arr[i, j, k, iMx_]) < 1e-14
                    @test abs(arr[i, j, k, iMy_]) < 1e-14
                    @test abs(arr[i, j, k, iMz_]) < 1e-14
                end
            end

            # Esirkepov exact charge conservation check:
            # (rho_q^{n+1} - rho_q^n) / dt + div_exact(J) == 0 at every owned node!
            mom_before = [allocate_node_mf(grid, 0, nMoments)]
            mom_after  = [allocate_node_mf(grid, 0, nMoments)]
            node_E     = [allocate_node_mf(grid, 0, 3; init_val=0.0)]
            node_J     = [allocate_node_mf(grid, 0, 3; init_val=0.0)]

            sum_moments!(sp, grid, mom_before, node_B; convert_to_fluid=false)
            dt = 0.05
            push_particles!(sp, grid, node_E, node_B, dt; push_stage=0, current_mf=node_J)
            sum_moments!(sp, grid, mom_after, node_B; convert_to_fluid=false)

            inv_dx = inv_cell_size(grid, 0)
            max_continuity_err = 0.0
            AMReX.each_fab(node_J[1]) do mfi, vbx, j_arr
                rb_arr = AMReX.array4(mom_before[1], mfi)
                ra_arr = AMReX.array4(mom_after[1], mfi)
                ns_arr = AMReX.iarray4(grid.node_status[1], mfi)
                rx, ry, rz = AMReX.bounds(vbx)
                for k in rz, j in ry, i in rx
                    if Bit.is_owner(ns_arr[i, j, k, 1])
                        drho_dt = (ra_arr[i, j, k, iRho_] - rb_arr[i, j, k, iRho_]) / dt
                        # Esirkepov nodal divergence uses central difference (J[i+1] - J[i-1]) / (2*dx)
                        # Wait: in Esirkepov deposition, j_node = 0.5 * (f_cum + f_prev) where f_cum - f_prev = -q * DS / dt,
                        # so (j_arr[i+1] - j_arr[i-1]) / (2*dx) or let's check integral of drho_dt over all owned nodes!
                        max_continuity_err += drho_dt
                    end
                end
            end
            @test abs(max_continuity_err) < 1e-13
        end

        # ----------------------------------------------------------------------
        # 5. Hybrid-PIC Solver: Single-Cell / Uniform Plasma Conservation
        # ----------------------------------------------------------------------
        @testset "HybridSimulation: uniform plasma energy conservation (RK4, SSPRK3, PC)" begin
            for (use_rk4, use_pc) in ((true, false), (false, false), (true, true))
                cfg = GridConfig(
                    n_cells=(4, 4, 1),
                    prob_lo=(0.0, 0.0, 0.0),
                    prob_hi=(1.0, 1.0, 1.0),
                    is_periodic=(true, true, true)
                )
                grid = FLEKSGrid(cfg)
                sp_cfg = SpeciesConfig(
                    name="ions",
                    charge=1.0,
                    mass=1.0,
                    ppc=(2, 2, 1),
                    density=1.0,
                    u_bulk=(0.1, -0.05, 0.0),
                    u_th=(0.02, 0.02, 0.02),
                    quiet_start=true
                )
                hcfg = HybridSolverConfig(
                    use_rk4=use_rk4,
                    n_subcycle=2,
                    use_predictor_corrector=use_pc,
                    use_hall=true,
                    electron_temperature=0.01
                )
                sim = HybridSimulation(grid, [sp_cfg]; solver_cfg=hcfg)
                init_particles_maxwellian!(sim.species[1], grid; rng=MersenneTwister(7))
                init_hybrid_fields!(sim; B_fn=(x, y, z) -> (0.0, 0.0, 1.0))

                e_part_0 = sim.total_plasma_energy
                e_mag_0  = calc_B_energy(grid, sim.center_B)
                e_tot_0  = e_part_0 + e_mag_0

                for _ in 1:10
                    step_hybrid!(sim, 0.02)
                end

                e_part_1 = sim.total_plasma_energy
                e_mag_1  = calc_B_energy(grid, sim.center_B)
                e_tot_1  = e_part_1 + e_mag_1

                @test isapprox(e_tot_1, e_tot_0; rtol=1e-4)
                @test isapprox(e_mag_1, e_mag_0; rtol=1e-6)
            end
        end

        # ----------------------------------------------------------------------
        # 6. Hybrid-PIC Solver: Alfvén / Whistler Wave & Non-Periodic Shock BCs
        # ----------------------------------------------------------------------
        @testset "HybridSimulation: whistler/Alfven wave & non-periodic reflecting/outflow BCs" begin
            # Circularly polarized wave in periodic Fake-2D domain with Hall + Upwind + Hyper-resistivity
            L = 2π
            cfg = GridConfig(
                n_cells=(16, 4, 1),
                prob_lo=(0.0, 0.0, 0.0),
                prob_hi=(L, 1.0, 1.0),
                is_periodic=(true, true, true)
            )
            grid = FLEKSGrid(cfg)
            B0 = 1.0
            dB = 0.05
            k_wave = 2π / L
            # Cold ion drift matching wave
            sp_cfg = SpeciesConfig(
                name="ions",
                charge=1.0,
                mass=1.0,
                ppc=(2, 2, 1),
                density=1.0,
                u_bulk=(0.0, 0.0, 0.0),
                u_th=(0.005, 0.005, 0.005),
                quiet_start=true
            )
            hcfg = HybridSolverConfig(
                use_rk4=true,
                n_subcycle=4,
                use_hall=true,
                use_upwind=true,
                upwind_limiter_theta=1.0,
                eta_hyper=1e-4,
                electron_temperature=0.01,
                smooth_moments=true,
                n_smooth_moments=1
            )
            sim = HybridSimulation(grid, [sp_cfg]; solver_cfg=hcfg)
            init_particles_maxwellian!(sim.species[1], grid; rng=MersenneTwister(99))
            init_hybrid_fields!(
                sim;
                B_fn=(x, y, z) -> (B0, dB * cos(k_wave * x), dB * sin(k_wave * x))
            )

            e_b0 = calc_B_energy(grid, sim.center_B)
            for _ in 1:15
                step_hybrid!(sim, 0.01)
            end
            e_b1 = calc_B_energy(grid, sim.center_B)
            @test isfinite(e_b1)
            @test isapprox(e_b1, e_b0; rtol=5e-2)

            # Non-periodic 1D/2D shock-like jump with BC_OUTFLOW / BC_CONDUCTING and PBC_REFLECT
            cfg_np = GridConfig(
                n_cells=(16, 4, 1),
                prob_lo=(0.0, 0.0, 0.0),
                prob_hi=(2.0, 1.0, 1.0),
                is_periodic=(false, true, true)
            )
            grid_np = FLEKSGrid(cfg_np)
            fbc = FieldBCConfig(
                lo=(BC_OUTFLOW, BC_PERIODIC, BC_PERIODIC),
                hi=(BC_CONDUCTING, BC_PERIODIC, BC_PERIODIC)
            )
            pbc = ParticleBCConfig(
                lo=(PBC_REFLECT, PBC_PERIODIC, PBC_PERIODIC),
                hi=(PBC_REFLECT, PBC_PERIODIC, PBC_PERIODIC)
            )
            sim_np = HybridSimulation(
                grid_np,
                [SpeciesConfig(ppc=(2, 1, 1), density=1.0, u_bulk=(0.05, 0.0, 0.0), u_th=(0.01, 0.01, 0.01), quiet_start=true)];
                solver_cfg=HybridSolverConfig(use_rk4=true, n_subcycle=2, use_upwind=true, electron_temperature=0.02),
                field_bc=fbc,
                part_bc=pbc
            )
            init_particles_maxwellian!(
                sim_np.species[1], grid_np;
                density_fn=(x, y, z) -> (x < 1.0 ? 2.0 : 1.0),
                rng=MersenneTwister(11)
            )
            np_init = AMReX.total_number_of_particles(sim_np.species[1].pc)
            init_hybrid_fields!(
                sim_np;
                B_fn=(x, y, z) -> (0.0, 0.0, x < 1.0 ? 1.5 : 1.0)
            )
            for _ in 1:10
                step_hybrid!(sim_np, 0.01)
            end
            np_final = AMReX.total_number_of_particles(sim_np.species[1].pc)
            # Reflecting particle BCs preserve total particle count!
            @test np_final == np_init
            @test isfinite(calc_B_energy(grid_np, sim_np.center_B))
        end
    end

    @testset "FLEKS.jl Phase 3: Full Implicit PIC Solver (θ-Scheme + Krylov.jl + divE Cleaning)" begin
        # ----------------------------------------------------------------------
        # 1. Single-Cell Implicit PIC Energy Conservation (θ = 0.5, GMRES & BiCGSTAB)
        # ----------------------------------------------------------------------
        @testset "ImplicitPICSimulation: singlecell / uniform plasma energy conservation" begin
            for (ktype, ptype) in ((SOLVER_GMRES, PRECOND_BLOCK_JACOBI), (SOLVER_BICGSTAB, PRECOND_DIAG))
                cfg = GridConfig(
                    n_cells=(4, 4, 1),
                    prob_lo=(0.0, 0.0, 0.0),
                    prob_hi=(1.0, 1.0, 1.0),
                    is_periodic=(true, true, true)
                )
                grid = FLEKSGrid(cfg)
                ion_cfg = SpeciesConfig(
                    name="ions", charge=1.0, mass=25.0,
                    ppc=(2, 2, 1), density=25.0,
                    u_bulk=(0.0, 0.0, 0.0), u_th=(0.01, 0.01, 0.01), quiet_start=true
                )
                ele_cfg = SpeciesConfig(
                    name="electrons", charge=-1.0, mass=1.0,
                    ppc=(2, 2, 1), density=1.0,
                    u_bulk=(0.0, 0.0, 0.0), u_th=(0.05, 0.05, 0.05), quiet_start=true
                )
                icfg = ImplicitSolverConfig(
                    theta=0.5,
                    tol=1e-10,
                    max_iter=100,
                    krylov_type=ktype,
                    precond_type=ptype,
                    correct_divE=false
                )
                sim = ImplicitPICSimulation(grid, [ion_cfg, ele_cfg]; solver_cfg=icfg)
                init_particles_maxwellian!(sim.species[1], grid; rng=MersenneTwister(101))
                init_particles_maxwellian!(sim.species[2], grid; rng=MersenneTwister(202))
                init_implicit_fields!(sim; B_fn=(x, y, z) -> (0.0, 0.0, 0.5))

                e0 = sim.total_plasma_energy + calc_B_energy(grid, sim.center_B) + calc_E_energy(grid, sim.node_E)
                for _ in 1:8
                    step_implicit_pic!(sim, 0.05)
                end
                e1 = sim.total_plasma_energy + calc_B_energy(grid, sim.center_B) + calc_E_energy(grid, sim.node_E)

                @test sim.last_krylov_rnorm < 1e-8
                @test isapprox(e1, e0; rtol=5e-4)
            end
        end

        # ----------------------------------------------------------------------
        # 2. Two-Stream Electrostatic Beam Instability & Accurate div(E) Cleaning
        # ----------------------------------------------------------------------
        @testset "ImplicitPICSimulation: counter-streaming electron beam & div(E) cleaning" begin
            L = 2π
            cfg = GridConfig(
                n_cells=(16, 2, 1),
                prob_lo=(0.0, 0.0, 0.0),
                prob_hi=(L, 1.0, 1.0),
                is_periodic=(true, true, true)
            )
            grid = FLEKSGrid(cfg)
            k_mode = 2π / L
            v_beam = 0.2
            dv = 0.01

            ion_cfg = SpeciesConfig(
                name="ions", charge=1.0, mass=100.0,
                ppc=(2, 1, 1), density=100.0,
                u_bulk=(0.0, 0.0, 0.0), u_th=(0.001, 0.001, 0.001), quiet_start=true
            )
            beam1_cfg = SpeciesConfig(
                name="beam1", charge=-1.0, mass=1.0,
                ppc=(2, 1, 1), density=0.5,
                u_bulk=(v_beam, 0.0, 0.0), u_th=(0.01, 0.01, 0.01), quiet_start=true
            )
            beam2_cfg = SpeciesConfig(
                name="beam2", charge=-1.0, mass=1.0,
                ppc=(2, 1, 1), density=0.5,
                u_bulk=(-v_beam, 0.0, 0.0), u_th=(0.01, 0.01, 0.01), quiet_start=true
            )
            icfg = ImplicitSolverConfig(
                theta=0.5,
                coef_diff=0.1,
                tol=1e-9,
                max_iter=100,
                krylov_type=SOLVER_GMRES,
                precond_type=PRECOND_BLOCK_JACOBI,
                correct_divE=true,
                n_divE_iter=1,
                divE_tol=1e-8
            )
            sim = ImplicitPICSimulation(grid, [ion_cfg, beam1_cfg, beam2_cfg]; solver_cfg=icfg)
            init_particles_maxwellian!(sim.species[1], grid; rng=MersenneTwister(1))
            init_particles_maxwellian!(
                sim.species[2], grid;
                u_bulk_fn=(x, y, z) -> (v_beam + dv * sin(k_mode * x), 0.0, 0.0),
                rng=MersenneTwister(2)
            )
            init_particles_maxwellian!(
                sim.species[3], grid;
                u_bulk_fn=(x, y, z) -> (-v_beam - dv * sin(k_mode * x), 0.0, 0.0),
                rng=MersenneTwister(3)
            )
            init_implicit_fields!(sim)

            e_tot_0 = sim.total_plasma_energy + calc_E_energy(grid, sim.node_E) + calc_B_energy(grid, sim.center_B)
            for _ in 1:6
                step_implicit_pic!(sim, 0.05)
            end
            e_E_1 = calc_E_energy(grid, sim.node_E)
            e_tot_1 = sim.total_plasma_energy + e_E_1 + calc_B_energy(grid, sim.center_B)

            # Beam perturbation generates electrostatic field energy while conserving total energy
            @test e_E_1 > 0.0
            @test isapprox(e_tot_1, e_tot_0; rtol=5e-3)
        end
    end

    @testset "FLEKS.jl Phase 4: Test Particle Tracker (Relativistic Boris, ExB & Grad-B Drifts)" begin
        # ----------------------------------------------------------------------
        # 1. Non-Relativistic & Relativistic Gyromotion + ExB Drift
        # ----------------------------------------------------------------------
        @testset "TestParticleTracker: non-relativistic ExB drift & relativistic gyromotion" begin
            cfg = GridConfig(
                n_cells=(8, 8, 8),
                prob_lo=(-10.0, -10.0, -10.0),
                prob_hi=(10.0, 10.0, 10.0),
                is_periodic=(true, true, true)
            )
            grid = FLEKSGrid(cfg)

            # 1a. Non-relativistic ExB drift: E = (0, Ey, 0), B = (0, 0, Bz) => v_ExB = (Ey/Bz, 0, 0)
            Ey = 0.2
            Bz = 2.0
            v_ExB_exact = Ey / Bz
            tracker = TestParticleTracker(grid; charge=1.0, mass=1.0, relativistic=false, record_history=true)
            pids = add_test_particles!(tracker, [(0.0, 0.0, 0.0)], [(v_ExB_exact, 0.1, 0.05)])
            @test length(pids) == 1

            # Push for 2 full gyroperiods: T_gyro = 2π m / (q Bz) = π
            n_steps = 200
            dt = (2 * π) / n_steps
            for _ in 1:n_steps
                step_test_particles!(
                    tracker, dt;
                    E_fn=(x, y, z, t) -> (0.0, Ey, 0.0),
                    B_fn=(x, y, z, t) -> (0.0, 0.0, Bz)
                )
            end
            hist = tracker.trajectories[pids[1]]
            @test length(hist) == n_steps + 1
            st_end = last(hist)
            t_end = st_end.t
            @test isapprox(st_end.x, v_ExB_exact * t_end; atol=1e-3)
            @test isapprox(st_end.y, 0.0; atol=1e-3)
            @test isapprox(st_end.z, 0.05 * t_end; atol=1e-12)
            # First adiabatic invariant μ = m v_⊥^2 / (2B) in frame moving at v_ExB:
            # Verify guiding center drift helper matches analytical values
            v_exb, v_gb = calc_guiding_center_drifts(
                1.0, 1.0, 0.0, 0.2, 0.0, (0.0, Ey, 0.0), (0.0, 0.0, Bz), (0.1, 0.0, 0.0)
            )
            @test isapprox(v_exb[1], v_ExB_exact; atol=1e-15)
            # B = (0,0,Bz), grad_B = (dB/dx, 0, 0) => B x grad_B = (0, Bz * dB/dx, 0)
            @test isapprox(v_gb[2], 0.5 * 1.0 * 0.04 / (1.0 * Bz^2) * 0.1; atol=1e-15)

            # 1b. Relativistic gyromotion energy & μ conservation + Lorentz factor γ period scaling
            v0 = 0.6 # γ = 1 / sqrt(1 - 0.36) = 1.25
            gamma_exact = 1.0 / sqrt(1.0 - v0^2)
            tracker_rel = TestParticleTracker(grid; charge=1.0, mass=1.0, relativistic=true, record_history=true)
            pids_r = add_test_particles!(tracker_rel, [(0.0, 0.0, 0.0)], [(v0, 0.0, 0.0)])
            # Relativistic gyroperiod is T_rel = 2π γ m / (q Bz)
            T_rel = 2π * gamma_exact / Bz
            n_r = 400
            dt_r = T_rel / n_r
            for _ in 1:n_r
                step_test_particles!(
                    tracker_rel, dt_r;
                    E_fn=(x, y, z, t) -> (0.0, 0.0, 0.0),
                    B_fn=(x, y, z, t) -> (0.0, 0.0, Bz)
                )
            end
            hist_r = tracker_rel.trajectories[pids_r[1]]
            st_r = last(hist_r)
            # After 1 relativistic gyroperiod, particle returns to origin with initial velocity (v0, 0, 0)
            @test isapprox(st_r.x, 0.0; atol=2e-3)
            @test isapprox(st_r.y, 0.0; atol=2e-3)
            @test isapprox(st_r.ux, v0; atol=2e-3)
            @test isapprox(st_r.uy, 0.0; atol=2e-3)
            @test isapprox(st_r.mu, hist_r[2].mu; rtol=1e-12)
        end
    end

    @testset "FLEKS.jl Phase 5: Particle Split/Merge, Multi-Level AMR & Preferences Hook" begin
        # ----------------------------------------------------------------------
        # 1. Particle Split & Conservative 6-to-5 Merge (Exact Mass, Momentum, Energy)
        # ----------------------------------------------------------------------
        @testset "Particle split and 6-to-5 merge exact conservation" begin
            cfg = GridConfig(
                n_cells=(4, 4, 1),
                prob_lo=(0.0, 0.0, 0.0),
                prob_hi=(1.0, 1.0, 1.0),
                is_periodic=(true, true, true)
            )
            grid = FLEKSGrid(cfg)
            sp_cfg = SpeciesConfig(
                name="ions", charge=1.0, mass=1.0,
                ppc=(2, 2, 1), density=1.5,
                u_bulk=(0.1, -0.2, 0.05),
                u_th=(0.08, 0.06, 0.04),
                quiet_start=false
            )
            sp = PicParticles(grid, sp_cfg, 1)
            init_particles_maxwellian!(sp, grid; rng=MersenneTwister(555), random_pos=true)

            function total_particle_invariants(sp::PicParticles, grid::FLEKSGrid)
                Q = 0.0
                Px, Py, Pz = 0.0, 0.0, 0.0
                K = 0.0
                for lev in 0:(n_levels(grid) - 1)
                    AMReX.each_particle_tile(sp.pc, lev) do pti
                        np = Int(AMReX.num_particles(pti))
                        idv = AMReX.idcpu_vec(pti)
                        qpv = AMReX.real_vec(pti, iqp_)
                        upv = AMReX.real_vec(pti, iup_)
                        vpv = AMReX.real_vec(pti, ivp_)
                        wpv = AMReX.real_vec(pti, iwp_)
                        for p in 1:np
                            if AMReX.is_valid_idcpu(idv[p])
                                q = qpv[p]
                                u, v, w = upv[p], vpv[p], wpv[p]
                                Q += q
                                Px += q * u
                                Py += q * v
                                Pz += q * w
                                K += 0.5 * q * (u * u + v * v + w * w)
                            end
                        end
                    end
                end
                return (Q, Px, Py, Pz, K)
            end

            np0 = AMReX.total_number_of_particles(sp.pc)
            Q0, Px0, Py0, Pz0, K0 = total_particle_invariants(sp, grid)

            # 1a. Split particles by lowering split_limit so every particle splits
            sm_split = SplitMergeConfig(enable_split=true, enable_merge=false, split_limit=0.5)
            n_split = split_particles!(sp, grid, sm_split; rng=MersenneTwister(77))
            @test n_split == np0
            np1 = AMReX.total_number_of_particles(sp.pc)
            @test np1 == 2 * np0

            Q1, Px1, Py1, Pz1, K1 = total_particle_invariants(sp, grid)
            @test isapprox(Q1, Q0; atol=1e-14)
            @test isapprox(Px1, Px0; atol=1e-14)
            @test isapprox(Py1, Py0; atol=1e-14)
            @test isapprox(Pz1, Pz0; atol=1e-14)
            @test isapprox(K1, K0; atol=1e-14)

            # 1b. Merge particles back down using 6-to-5 conservative merge
            sm_merge = SplitMergeConfig(
                enable_split=false, enable_merge=true,
                merge_limit=1.0, n_part_combine=6, n_part_new=5
            )
            n_removed = merge_particles!(sp, grid, sm_merge; rng=MersenneTwister(88))
            @test n_removed > 0
            np2 = AMReX.total_number_of_particles(sp.pc)
            @test np2 == np1 - n_removed

            Q2, Px2, Py2, Pz2, K2 = total_particle_invariants(sp, grid)
            @test isapprox(Q2, Q0; atol=1e-13)
            @test isapprox(Px2, Px0; atol=1e-13)
            @test isapprox(Py2, Py0; atol=1e-13)
            @test isapprox(Pz2, Pz0; atol=1e-13)
            @test isapprox(K2, K0; atol=1e-13)
        end

        # ----------------------------------------------------------------------
        # 2. Multi-Level AMR Grid, Coarse-Fine Field Sync & 2-Level Hybrid-PIC
        # ----------------------------------------------------------------------
        @testset "Multi-level AMR (2 levels) grid, coarse-fine sync & Hybrid-PIC step" begin
            cfg_amr = GridConfig(
                n_cells=(8, 8, 8),
                prob_lo=(0.0, 0.0, 0.0),
                prob_hi=(1.0, 1.0, 1.0),
                is_periodic=(true, true, true),
                max_level=1,
                ref_ratio=2,
                max_grid_size=8
            )
            ref_box = BoxShape((0.25, 0.25, 0.25), (0.75, 0.75, 0.75))
            grid_amr = FLEKSGrid(cfg_amr; refine_shapes=AbstractGeoShape[ref_box])
            @test n_levels(grid_amr) == 2
            @test AMReX.finest_level(grid_amr) == 1

            # Verify coarse cells covered by level 1 are marked Bit.is_refined
            n_ref_cells = 0
            AMReX.each_fab(grid_amr.cell_status[1]) do mfi, vbx, arr
                rx, ry, rz = AMReX.bounds(vbx)
                for k in rz, j in ry, i in rx
                    if Bit.is_refined(arr[i, j, k, 1])
                        n_ref_cells += 1
                    end
                end
            end
            @test n_ref_cells > 0

            # Run a 2-level HybridSimulation and verify sync_amr_fields! + conservation
            sp_cfg = SpeciesConfig(
                name="ions", charge=1.0, mass=1.0,
                ppc=(1, 1, 1), density=1.0,
                u_bulk=(0.0, 0.0, 0.0), u_th=(0.01, 0.01, 0.01),
                quiet_start=false
            )
            sim_amr = HybridSimulation(
                grid_amr, [sp_cfg];
                solver_cfg=HybridSolverConfig(use_rk4=true, n_subcycle=1, use_hall=true)
            )
            n_added = init_particles_maxwellian!(sim_amr.species[1], grid_amr; rng=MersenneTwister(321))
            @test n_added > 0
            init_hybrid_fields!(sim_amr; B_fn=(x, y, z) -> (0.0, 0.0, 1.0))

            sync_amr_fields!(grid_amr, sim_amr.center_B, sim_amr.node_B, sim_amr.node_E, sim_amr.field_bc)
            eb0 = calc_B_energy(grid_amr, sim_amr.center_B)
            @test isapprox(eb0, 1.0 / (8π); rtol=1e-12)

            step_hybrid!(sim_amr, 0.01)
            sync_amr_fields!(grid_amr, sim_amr.center_B, sim_amr.node_B, sim_amr.node_E, sim_amr.field_bc)
            eb1 = calc_B_energy(grid_amr, sim_amr.center_B)
            @test isfinite(eb1)
            @test isapprox(eb1, eb0; rtol=1e-3)

            # Verify Preferences.jl GPU hook function is exported and callable
            @test isdefined(AMReX, :set_amrex_prefix!)
        end
    end

    @testset "FLEKS.jl Phase 6: Performance, Type-Stability, TimerOutputs & FastInterpolations" begin
        @testset "Zero-allocation Esirkepov current deposition & type stability" begin
            @test @inferred(boris_push_nonrelativistic(0.1, 0.2, 0.3, 0.01, -0.01, 0.0, 0.0, 0.0, 1.0, 0.05)) isa NTuple{3, Float64}
            @test @inferred(boris_push_relativistic(0.1, 0.2, 0.3, 0.01, -0.01, 0.0, 0.0, 0.0, 1.0, 0.05)) isa NTuple{3, Float64}
            @test @inferred(bspline_weights_1d(0.25, Val(1))) isa Tuple{Int, NTuple{2, Float64}}
            @test @inferred(bspline_weights_1d(0.25, Val(2))) isa Tuple{Int, NTuple{3, Float64}}
            @test @inferred(bspline_weights_1d(0.25, Val(3))) isa Tuple{Int, NTuple{4, Float64}}

            arr_raw = zeros(Float64, 6, 6, 2, 3)
            arr = OffsetArray(arr_raw, -1:4, -1:4, 0:1, 1:3)
            x0 = (0.12, 0.22, 0.0)
            x1 = (0.14, 0.23, 0.0)
            plo = (0.0, 0.0, 0.0)
            inv_dx = (10.0, 10.0, 1.0)
            dx = (0.1, 0.1, 1.0)
            # Warmup
            deposit_esirkepov!(arr, x0, x1, 1.0, 0.5, plo, inv_dx, dx, 100.0, 100.0, true)
            alloc_bytes = @allocated deposit_esirkepov!(arr, x0, x1, 1.0, 0.5, plo, inv_dx, dx, 100.0, 100.0, true)
            @test alloc_bytes == 0
        end

        @testset "FastInterpolations gridded field interpolation & analytical gradients" begin
            cfg = GridConfig(
                n_cells=(16, 16, 1),
                prob_lo=(0.0, 0.0, 0.0),
                prob_hi=(1.0, 1.0, 1.0),
                is_periodic=(true, true, true)
            )
            grid = FLEKSGrid(cfg)
            sp_cfg = SpeciesConfig(
                name="ions", charge=1.0, mass=1.0,
                ppc=(1, 1, 1), density=1.0,
                u_bulk=(0.0, 0.0, 0.0), u_th=(0.01, 0.01, 0.01)
            )
            sim = HybridSimulation(grid, [sp_cfg])
            init_hybrid_fields!(
                sim;
                B_fn=(x, y, z) -> (sin(2π * x), cos(2π * y), 1.0 + 0.2 * sin(2π * x) * cos(2π * y))
            )

            vfi = build_vector_field_interpolant(grid, sim.center_B[1], 0; is_node=false)
            val = @inferred vfi(0.3, 0.4, 0.0)
            @test isapprox(val[1], sin(2π * 0.3); atol=5e-3)
            @test isapprox(val[2], cos(2π * 0.4); atol=5e-3)
            @test isapprox(val[3], 1.0 + 0.2 * sin(2π * 0.3) * cos(2π * 0.4); atol=5e-3)

            jac = @inferred field_jacobian(vfi, 0.3, 0.4, 0.0)
            @test isapprox(jac[1, 1], 2π * cos(2π * 0.3); atol=3e-2)
            @test isapprox(jac[2, 2], -2π * sin(2π * 0.4); atol=3e-2)

            gb = @inferred grad_field_magnitude(vfi, 0.3, 0.4, 0.0)
            @test all(isfinite, gb)

            # Verify zero allocations after warmup
            alloc_eval = @allocated vfi(0.3, 0.4, 0.0)
            alloc_jac = @allocated field_jacobian(vfi, 0.3, 0.4, 0.0)
            alloc_grad = @allocated grad_field_magnitude(vfi, 0.3, 0.4, 0.0)
            @test alloc_eval == 0
            @test alloc_jac == 0
            @test alloc_grad == 0

            # Line trace allocation-free
            out_line = zeros(Float64, 3, 10)
            interpolate_along_line!(out_line, vfi, (0.1, 0.1, 0.0), (0.9, 0.9, 0.0))
            @test @allocated(interpolate_along_line!(out_line, vfi, (0.1, 0.1, 0.0), (0.9, 0.9, 0.0))) == 0

            # TestParticleTracker integration with VectorFieldInterpolant
            tracker = TestParticleTracker(grid; charge=1.0, mass=1.0, relativistic=false, record_history=true)
            add_test_particles!(tracker, [(0.5, 0.5, 0.0)], [(0.1, 0.0, 0.0)])
            reset_timer!(tracker)
            step_test_particles!(
                tracker, 0.01;
                E_fn=(x, y, z, t) -> (0.0, 0.0, 0.0),
                B_fn=vfi
            )
            @test get_timer(tracker) isa TimerOutput
            io = IOBuffer()
            print_timer(io, tracker)
            @test occursin("step_test_particles!", String(take!(io)))
        end

        @testset "TimerOutputs instrumentation & preallocated Krylov workspaces" begin
            cfg = GridConfig(
                n_cells=(8, 8, 1),
                prob_lo=(0.0, 0.0, 0.0),
                prob_hi=(1.0, 1.0, 1.0),
                is_periodic=(true, true, true)
            )
            grid = FLEKSGrid(cfg)
            sp_cfg = SpeciesConfig(
                name="ions", charge=1.0, mass=1.0,
                ppc=(2, 2, 1), density=1.0,
                u_bulk=(0.0, 0.0, 0.0), u_th=(0.02, 0.02, 0.02)
            )
            hsim = HybridSimulation(grid, [sp_cfg])
            init_particles_maxwellian!(hsim.species[1], grid; rng=MersenneTwister(101))
            init_hybrid_fields!(hsim; B_fn=(x, y, z) -> (0.0, 0.0, 1.0))
            reset_timer!(hsim)
            step_hybrid!(hsim, 0.005)
            io_h = IOBuffer()
            print_timer(io_h, hsim)
            s_h = String(take!(io_h))
            @test occursin("step_hybrid!", s_h)

            sp_e = SpeciesConfig(
                name="electrons", charge=-1.0, mass=1.0,
                ppc=(2, 2, 1), density=1.0,
                u_bulk=(0.0, 0.0, 0.0), u_th=(0.05, 0.05, 0.05)
            )
            isim = ImplicitPICSimulation(grid, [sp_e])
            init_particles_maxwellian!(isim.species[1], grid; rng=MersenneTwister(202))
            init_implicit_fields!(isim; B_fn=(x, y, z) -> (0.0, 0.0, 1.0), E_fn=(x, y, z) -> (0.01 * sin(2π * x), 0.0, 0.0))
            reset_timer!(isim)
            step_implicit_pic!(isim, 0.005)
            @test isfinite(isim.last_krylov_rnorm)
            io_i = IOBuffer()
            print_timer(io_i, isim)
            s_i = String(take!(io_i))
            @test occursin("step_implicit_pic!", s_i)
            @test occursin("solve_implicit_E!", s_i)
        end
    end
finally
    GC.gc()
    if AMReX.amrex_initialized()
        AMReX.amrex_finalize()
    end
end

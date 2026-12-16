# Arbitrary Inner Body Support (Analytic Shapes, CSG Trees, and Closed Triangle Meshes)
# Mirrors FLEKS tests/body (validate.py, PARAM.in.mesh_conducting, PARAM.in.region_csg)

using Exosphere: Exosphere

function _count_particles_inside(sp::PicParticles, grid::PICGrid)
    n_in = 0
    is_f2d = grid.is_fake_2d
    nlev = n_levels(grid)
    for lev in 0:(nlev - 1)
        cs = grid.cell_status[lev + 1]
        AMReX.each_fab(cs) do mfi, _, _
            gidx = Int(AMReX.grid_index(mfi))
            tidx = Int(AMReX.local_tile_index(mfi))
            np = Int(AMReX.tile_num_particles(sp.pc, Int32(lev), Int32(gidx), Int32(tidx)))
            np == 0 && return
            sv = AMReX.tile_soa_views(sp.pc, lev, gidx, tidx, Val(0), Val(0))
            idv = sv.idcpu
            pxv, pyv, pzv = sv.px, sv.py, sv.pz
            @inbounds for p in 1:np
                AMReX.is_valid_idcpu(idv[p]) || continue
                z = is_f2d ? grid.config.body_center[3] : pzv[p]
                is_inside_body(grid, pxv[p], pyv[p], z) && (n_in += 1)
            end
        end
    end
    return n_in
end

@testset "Arbitrary Inner Body Shapes, CSG & Closed Meshes" begin
    @testset "Analytic shapes, SphereShape parity, Domain conversion & guards" begin
        # 1. SphereShape vs legacy body_radius parity
        cfg_leg = GridConfig(
            n_cells = (20, 20, 1),
            prob_lo = (-1.5, -1.5, 0.0),
            prob_hi = (1.5, 1.5, 1.0),
            is_periodic = (true, true, true),
            use_body = true,
            body_center = (0.1, -0.05, 0.0),
            body_radius = 0.42,
        )
        cfg_sph = GridConfig(
            n_cells = (20, 20, 1),
            prob_lo = (-1.5, -1.5, 0.0),
            prob_hi = (1.5, 1.5, 1.0),
            is_periodic = (true, true, true),
            body_shape = SphereShape((0.1, -0.05, 0.0), 0.42),
        )
        g_leg = PICGrid(cfg_leg)
        g_sph = PICGrid(cfg_sph)
        @test is_body_sphere(g_leg)
        @test is_body_sphere(g_sph)
        @test body_bounding_radius(g_sph) ≈ 0.42
        @test is_inside_body(g_sph, 0.1, -0.05, 0.0)
        @test !is_inside_body(g_sph, 0.9, 0.0, 0.0)
        q_sph = query_body(g_sph, 0.6, -0.05, 0.0)
        @test q_sph.signed_dist ≈ 0.08 atol = 1.0e-12
        @test q_sph.normal[1] ≈ 1.0 atol = 1.0e-12

        ns_match = true
        nbn_match = true
        AMReX.each_fab(g_leg.node_status[1]) do mfi, vbx, a1
            a2 = AMReX.iarray4(g_sph.node_status[1], mfi)
            n1 = AMReX.array4(g_leg.node_body_normal[1], mfi)
            n2 = AMReX.array4(g_sph.node_body_normal[1], mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            for k in rz, j in ry, i in rx
                a1[i, j, k, 1] == a2[i, j, k, 1] || (ns_match = false)
                for c in 1:3
                    abs(n1[i, j, k, c] - n2[i, j, k, c]) < 1.0e-14 || (nbn_match = false)
                end
            end
        end
        @test ns_match && nbn_match

        # 2. Analytic non-spherical shapes: Box, Ellipsoid, Cylinder, Shell, Paraboloid, CustomSDF
        shapes_2d = (
            BoxShape((-0.4, -0.3, -1.0), (0.4, 0.3, 1.0)),
            EllipsoidShape((0.0, 0.0, 0.0), (0.55, 0.3, 0.4)),
            CylinderShape((0.0, 0.0, 0.0), 0.38, 2.0; axis = :z),
            ShellShape((0.0, 0.0, 0.0), 0.25, 0.55),
            ParaboloidShape((0.4, 0.0, 0.0), (-1.0, 0.0, 0.0), 0.5, 0.5, 0.8),
            CustomSDFShape((x, y, z) -> abs(x) + abs(y) - 0.5),
        )
        for sh in shapes_2d
            g_sh = PICGrid(
                GridConfig(
                    n_cells = (16, 16, 1),
                    prob_lo = (-1.5, -1.5, 0.0),
                    prob_hi = (1.5, 1.5, 1.0),
                    is_periodic = (true, true, true),
                    body_shape = sh,
                ),
            )
            @test !is_body_sphere(g_sh)
            @test g_sh.config.use_body
            @test sh isa CustomSDFShape ? body_bounding_radius(g_sh) == 0.0 : body_bounding_radius(g_sh) > 0.0
            lo_b, hi_b = body_bounds(g_sh)
            @test all(lo_b .<= hi_b)
            n_surf = 0
            AMReX.each_fab(g_sh.node_status[1]) do mfi, vbx, st_arr
                nbn_arr = AMReX.array4(g_sh.node_body_normal[1], mfi)
                rx, ry, rz = AMReX.bounds(vbx)
                for k in rz, j in ry, i in rx
                    st = st_arr[i, j, k, 1]
                    if Bit.is_body(st) && !Bit.is_body_interior(st)
                        n_surf += 1
                        n2 = nbn_arr[i, j, k, 1]^2 + nbn_arr[i, j, k, 2]^2 + nbn_arr[i, j, k, 3]^2
                        @test isapprox(n2, 1.0; atol = 1.0e-8) || n2 == 0.0
                    end
                end
            end
            @test n_surf > 0
        end

        # 3. Domain(..., body_shape = ...) with unit system
        us_p = PlanetaryUnits(1.0e6u"m")
        dom = Domain(
            n_cells = (16, 16, 1),
            lo = (-3.0e6u"m", -3.0e6u"m", 0.0u"m"),
            hi = (3.0e6u"m", 3.0e6u"m", 1.0e6u"m"),
            periodic = (true, true, true),
            body_shape = BoxShape((-0.5, -0.5, -1.0), (0.5, 0.5, 1.0)),
        )
        cfg_u = to_config(us_p, dom)
        @test cfg_u.use_body
        @test cfg_u.body_shape isa BoxShape
        g_u = PICGrid(us_p, dom)
        @test is_inside_body(g_u, 0.0, 0.0, 0.0)
        @test !is_inside_body(g_u, 1.0, 0.0, 0.0)

        # 4. Spherical-only ArgumentError guards
        box_sh = BoxShape((-0.4, -0.4, -1.0), (0.4, 0.4, 1.0))
        @test_throws ArgumentError PICGrid(
            GridConfig(
                n_cells = (16, 16, 1),
                prob_lo = (-1.5, -1.5, 0.0),
                prob_hi = (1.5, 1.5, 1.0),
                body_shape = box_sh,
                body_field_bc = BODY_IONOSPHERE,
            ),
        )
        g_box = PICGrid(
            GridConfig(
                n_cells = (16, 16, 1),
                prob_lo = (-1.5, -1.5, 0.0),
                prob_hi = (1.5, 1.5, 1.0),
                is_periodic = (true, true, true),
                body_shape = box_sh,
            ),
        )
        sp_e = SpeciesConfig(name = "e", charge = -1.0, mass = 0.04, ppc = (1, 1, 1), density = 1.0, u_th = (0.05, 0.05, 0.05))
        sp_i = SpeciesConfig(name = "i", charge = 1.0, mass = 1.0, ppc = (1, 1, 1), density = 1.0, u_th = (0.02, 0.02, 0.02))
        @test_throws ArgumentError HybridSimulation(
            g_box, [sp_i]; field_bc = FieldBCConfig(body_mode = BODY_IONOSPHERE),
        )
        @test_throws ArgumentError ImplicitPICSimulation(
            g_box, [sp_i, sp_e]; field_bc = FieldBCConfig(body_mode = BODY_IONOSPHERE),
        )
        @test_throws ArgumentError ExplicitPICSimulation(
            g_box, [sp_i, sp_e]; field_bc = FieldBCConfig(body_mode = BODY_IONOSPHERE),
        )
        @test_throws ArgumentError ImplicitPICSimulation(
            g_box, [sp_i, sp_e]; part_bc = ParticleBCConfig(body_mode = BODY_PBC_LOGICAL_SHEATH),
        )
        @test_throws ArgumentError ImplicitPICSimulation(
            g_box, [sp_i, sp_e]; part_bc = ParticleBCConfig(body_mode = BODY_PBC_IONO_SHEATH),
        )
        @test_throws ArgumentError ExplicitPICSimulation(
            g_box, [sp_i, sp_e]; part_bc = ParticleBCConfig(body_mode = BODY_PBC_LOGICAL_SHEATH),
        )
    end

    @testset "CSG Tree (+lobe1 +lobe2 -cavity) Geometry & Conducting Projection" begin
        lobe1 = SphereShape((-0.6, 0.0, 0.0), 0.9)
        lobe2 = SphereShape((0.6, 0.0, 0.0), 0.9)
        cavity = BoxShape((-0.4, -0.4, -1.0), (0.4, 0.4, 1.0))
        csg = DifferenceShape(UnionShape(lobe1, lobe2), cavity)

        g_csg = PICGrid(
            GridConfig(
                n_cells = (32, 32, 1),
                prob_lo = (-2.4, -2.4, 0.0),
                prob_hi = (2.4, 2.4, 1.0),
                is_periodic = (true, true, true),
                body_shape = csg,
            ),
        )
        @test is_inside_body(g_csg, -0.8, 0.0, 0.0)
        @test is_inside_body(g_csg, 0.8, 0.0, 0.0)
        @test !is_inside_body(g_csg, 0.0, 0.0, 0.0) # carved out by cavity
        @test !is_inside_body(g_csg, 0.0, 1.5, 0.0)

        sp = SpeciesConfig(
            name = "protons", charge = 1.0, mass = 1.0,
            ppc = (2, 2, 1), density = 1.0,
            u_bulk = (0.3, 0.0, 0.0), u_th = (0.05, 0.05, 0.05),
        )
        sim = HybridSimulation(
            g_csg, [sp];
            field_bc = FieldBCConfig(body_mode = BODY_CONDUCTING),
            part_bc = ParticleBCConfig(body_mode = BODY_PBC_REFLECT),
        )
        init_particles_maxwellian!(sim.species[1], g_csg; rng = MersenneTwister(2026))
        init_hybrid_fields!(sim; B_fn = (x, y, z) -> (0.2, 0.3, 1.0))
        for _ in 1:4
            step_hybrid!(sim, 0.01)
        end
        @test _count_particles_inside(sim.species[1], g_csg) == 0

        # Check conducting tangential E and normal B projection at surface nodes
        apply_node_E_bc!(sim.grid, 0, sim.node_E[1], sim.field_bc)
        project_conducting_body_B!(sim.grid, 0, sim.node_B[1], nothing)
        max_Et = 0.0
        max_Bn = 0.0
        AMReX.each_fab(sim.node_E[1]) do mfi, vbx, e_arr
            ns_arr = AMReX.iarray4(g_csg.node_status[1], mfi)
            nbn = AMReX.array4(g_csg.node_body_normal[1], mfi)
            b_arr = AMReX.array4(sim.node_B[1], mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            for k in rz, j in ry, i in rx
                st = ns_arr[i, j, k, 1]
                Bit.is_body(st) || continue
                if Bit.is_body_interior(st)
                    @test e_arr[i, j, k, 1] == 0.0
                    @test e_arr[i, j, k, 2] == 0.0
                    @test e_arr[i, j, k, 3] == 0.0
                else
                    nx, ny, nz = nbn[i, j, k, 1], nbn[i, j, k, 2], nbn[i, j, k, 3]
                    if nx * nx + ny * ny + nz * nz > 0.5
                        ex, ey, ez = e_arr[i, j, k, 1], e_arr[i, j, k, 2], e_arr[i, j, k, 3]
                        en = ex * nx + ey * ny + ez * nz
                        et = sqrt((ex - en * nx)^2 + (ey - en * ny)^2 + (ez - en * nz)^2)
                        bn = abs(b_arr[i, j, k, 1] * nx + b_arr[i, j, k, 2] * ny + b_arr[i, j, k, 3] * nz)
                        max_Et = max(max_Et, et)
                        max_Bn = max(max_Bn, bn)
                    end
                end
            end
        end
        @test max_Et < 1.0e-12
        @test max_Bn < 1.0e-12
    end

    @testset "Closed Triangle Meshes (owl.obj & binary owl.stl): Probes, Conducting, Linetied, Reflecting" begin
        obj_path = joinpath(@__DIR__, "data", "owl.obj")
        stl_path = joinpath(@__DIR__, "data", "owl.stl")
        mesh_obj = load_body_mesh(obj_path; scale = 1.0, center = (0.0, 0.0, 0.0), z_slice = 0.0)
        mesh_stl = load_body_mesh(stl_path; scale = 1.0, center = (0.0, 0.0, 0.0), z_slice = 0.0)

        g_obj = PICGrid(
            GridConfig(
                n_cells = (64, 64, 1),
                prob_lo = (-3.2, -3.2, -0.05),
                prob_hi = (3.2, 3.2, 0.05),
                is_periodic = (false, false, true),
                body_shape = mesh_obj,
            ),
        )
        g_stl = PICGrid(
            GridConfig(
                n_cells = (64, 64, 1),
                prob_lo = (-3.2, -3.2, -0.05),
                prob_hi = (3.2, 3.2, 0.05),
                is_periodic = (false, false, true),
                body_shape = mesh_stl,
            ),
        )

        # All 10 FLEKS tests/body/validate.py geometry probes (scale = 1.0)
        probes = [
            ((0.0, 1.0, 0.0), true),     # head
            ((0.0, 0.0, 0.0), true),     # torso
            ((-0.56, 1.44, 0.0), true),   # left ear tuft
            ((0.56, 1.44, 0.0), true),    # right ear tuft
            ((0.0, -1.25, 0.0), true),    # tail
            ((0.0, 1.56, 0.0), false),    # above crown
            ((-0.62, 1.2, 0.0), false),  # left under-ear notch
            ((0.62, 1.2, 0.0), false),   # right under-ear notch
            ((-0.52, -1.0, 0.0), false), # left tail waist
            ((0.52, -1.0, 0.0), false),  # right tail waist
        ]
        for (pt, expected) in probes
            @test is_inside_body(g_obj, pt[1], pt[2], pt[3]) == expected
            @test is_inside_body(g_stl, pt[1], pt[2], pt[3]) == expected
        end

        # Verify OBJ and binary STL produce matching cell_status body bitmasks
        n_diff = 0
        n_body_cells = 0
        AMReX.each_fab(g_obj.cell_status[1]) do mfi, vbx, c1
            c2 = AMReX.iarray4(g_stl.cell_status[1], mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            for k in rz, j in ry, i in rx
                Bit.is_body(c1[i, j, k, 1]) && (n_body_cells += 1)
                Bit.is_body(c1[i, j, k, 1]) != Bit.is_body(c2[i, j, k, 1]) && (n_diff += 1)
            end
        end
        @test n_body_cells > 100
        @test n_diff == 0

        # Plot output variables: body, bodySurf, bodyInt, bodyNx, bodyNy, bodyNz
        sp_m = SpeciesConfig(
            name = "protons", charge = 1.0, mass = 1.0,
            ppc = (2, 2, 1), density = 1.0,
            u_bulk = (0.3, 0.0, 0.0), u_th = (0.04, 0.04, 0.04),
        )
        hsim_c = HybridSimulation(
            g_stl, [sp_m];
            field_bc = FieldBCConfig(
                lo = (BC_OUTFLOW, BC_OUTFLOW, BC_PERIODIC),
                hi = (BC_OUTFLOW, BC_OUTFLOW, BC_PERIODIC),
                body_mode = BODY_CONDUCTING,
            ),
            part_bc = ParticleBCConfig(
                lo = (PBC_ABSORB, PBC_ABSORB, PBC_PERIODIC),
                hi = (PBC_ABSORB, PBC_ABSORB, PBC_PERIODIC),
                body_mode = BODY_PBC_REFLECT,
            ),
        )
        init_particles_maxwellian!(hsim_c.species[1], g_stl; rng = MersenneTwister(3031))
        init_hybrid_fields!(hsim_c; B_fn = (x, y, z) -> (0.25, -0.15, 1.0))
        for _ in 1:4
            step_hybrid!(hsim_c, 0.01)
        end
        @test _count_particles_inside(hsim_c.species[1], g_stl) == 0

        # Check conducting E and B projection on owl surface nodes
        apply_node_E_bc!(hsim_c.grid, 0, hsim_c.node_E[1], hsim_c.field_bc)
        LingXiaoPIC.project_conducting_body_B!(hsim_c.grid, 0, hsim_c.node_B[1], nothing)
        max_Et_owl = 0.0
        max_Bn_owl = 0.0
        AMReX.each_fab(hsim_c.node_E[1]) do mfi, vbx, e_arr
            ns_arr = AMReX.iarray4(g_stl.node_status[1], mfi)
            nbn = AMReX.array4(g_stl.node_body_normal[1], mfi)
            b_arr = AMReX.array4(hsim_c.node_B[1], mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            for k in rz, j in ry, i in rx
                st = ns_arr[i, j, k, 1]
                (Bit.is_body(st) && !Bit.is_body_interior(st)) || continue
                nx, ny, nz = nbn[i, j, k, 1], nbn[i, j, k, 2], nbn[i, j, k, 3]
                if nx * nx + ny * ny + nz * nz > 0.5
                    ex, ey, ez = e_arr[i, j, k, 1], e_arr[i, j, k, 2], e_arr[i, j, k, 3]
                    en = ex * nx + ey * ny + ez * nz
                    max_Et_owl = max(max_Et_owl, sqrt((ex - en * nx)^2 + (ey - en * ny)^2 + (ez - en * nz)^2))
                    max_Bn_owl = max(max_Bn_owl, abs(b_arr[i, j, k, 1] * nx + b_arr[i, j, k, 2] * ny + b_arr[i, j, k, 3] * nz))
                end
            end
        end
        @test max_Et_owl < 1.0e-12
        @test max_Bn_owl < 1.0e-12

        # Check IDL plot output with body* variables
        mktempdir() do tmp
            pfile = joinpath(tmp, "owl_body.out")
            write_idl_out!(
                hsim_c, pfile;
                vars = ["body", "bodySurf", "bodyInt", "bodyNx", "bodyNy", "bodyNz"],
            )
            @test isfile(pfile)
        end

        # Implicit Mode 1 & Mode 2 + Explicit on owl.obj (with coarse 32x32 grid for fast CI)
        g_owl32 = PICGrid(
            GridConfig(
                n_cells = (32, 32, 1),
                prob_lo = (-3.2, -3.2, -0.05),
                prob_hi = (3.2, 3.2, 0.05),
                is_periodic = (true, true, true),
                body_shape = mesh_obj,
            ),
        )
        sp_e = SpeciesConfig(name = "e", charge = -1.0, mass = 0.04, ppc = (1, 1, 1), density = 1.0, u_th = (0.05, 0.05, 0.05))
        sp_i = SpeciesConfig(name = "i", charge = 1.0, mass = 1.0, ppc = (1, 1, 1), density = 1.0, u_th = (0.02, 0.02, 0.02))

        isim_m1 = ImplicitPICSimulation(
            g_owl32, [sp_i, sp_e];
            solver_cfg = ImplicitSolverConfig(charge_conserving = false, tol = 1.0e-6),
            field_bc = FieldBCConfig(body_mode = BODY_CONDUCTING),
            part_bc = ParticleBCConfig(body_mode = BODY_PBC_REFLECT),
        )
        for (s, sp) in enumerate(isim_m1.species)
            init_particles_maxwellian!(sp, g_owl32; rng = MersenneTwister(4000 + s))
        end
        init_implicit_fields!(isim_m1; B_fn = (x, y, z) -> (0.0, 0.0, 1.0))
        step_implicit_pic!(isim_m1, 0.01)
        divE_cleaning!(isim_m1, 0.01)
        @test _count_particles_inside(isim_m1.species[1], g_owl32) == 0
        @test _count_particles_inside(isim_m1.species[2], g_owl32) == 0

        isim_m2 = ImplicitPICSimulation(
            g_owl32, [sp_i, sp_e];
            solver_cfg = ImplicitSolverConfig(charge_conserving = true, tol = 1.0e-6),
            field_bc = FieldBCConfig(body_mode = BODY_LINETIED),
            part_bc = ParticleBCConfig(body_mode = BODY_PBC_REFLECT),
        )
        for (s, sp) in enumerate(isim_m2.species)
            init_particles_maxwellian!(sp, g_owl32; rng = MersenneTwister(4100 + s))
        end
        init_implicit_fields!(isim_m2; B_fn = (x, y, z) -> (0.0, 0.0, 1.0))
        step_implicit_pic!(isim_m2, 0.005)
        @test _count_particles_inside(isim_m2.species[1], g_owl32) == 0
        @test _count_particles_inside(isim_m2.species[2], g_owl32) == 0

        esim = ExplicitPICSimulation(
            g_owl32, [sp_i, sp_e];
            field_bc = FieldBCConfig(body_mode = BODY_CONDUCTING),
            part_bc = ParticleBCConfig(body_mode = BODY_PBC_ABSORB),
        )
        for (s, sp) in enumerate(esim.species)
            init_particles_maxwellian!(sp, g_owl32; rng = MersenneTwister(4200 + s))
        end
        init_explicit_fields!(esim; B_fn = (x, y, z) -> (0.0, 0.0, 1.0))
        step_explicit_pic!(esim, 0.002)
        @test _count_particles_inside(esim.species[1], g_owl32) == 0
        @test _count_particles_inside(esim.species[2], g_owl32) == 0
    end

    @testset "Downstream Integrations: Tracker, Split/Merge, Reservoir & Exosphere" begin
        box_sh = BoxShape((-0.5, -0.5, -1.0), (0.5, 0.5, 1.0))
        g_box = PICGrid(
            GridConfig(
                n_cells = (16, 16, 1),
                prob_lo = (-2.0, -2.0, 0.0),
                prob_hi = (2.0, 2.0, 1.0),
                is_periodic = (true, true, true),
                body_shape = box_sh,
            ),
        )

        # 1. TestParticleTracker absorption on BoxShape
        tracker = TestParticleTracker(g_box; charge = 1.0, mass = 1.0, record_history = false)
        add_test_particles!(tracker, [(-0.6, 0.0, 0.0), (1.5, 0.0, 0.0)], [(5.0, 0.0, 0.0), (0.1, 0.0, 0.0)])
        step_test_particles!(tracker, 0.05)
        n_tp = Int(AMReX.total_number_of_particles(tracker.pc))
        @test n_tp == 1

        # 2. Split & Merge on BoxShape
        sp_sm = SpeciesConfig(
            name = "i", charge = 1.0, mass = 1.0,
            ppc = (2, 2, 1), density = 1.0, u_th = (0.02, 0.02, 0.02),
        )
        sim_sm = HybridSimulation(g_box, [sp_sm])
        init_particles_maxwellian!(sim_sm.species[1], g_box; rng = MersenneTwister(5001))
        split_particles!(sim_sm.species[1], g_box, SplitMergeConfig(; enable_split = true, split_limit = 0.5); rng = MersenneTwister(5002))
        @test _count_particles_inside(sim_sm.species[1], g_box) == 0
        merge_particles!(sim_sm.species[1], g_box, SplitMergeConfig(; enable_merge = true, merge_limit = 0.5, n_part_combine = 3, n_part_new = 2); rng = MersenneTwister(5003))
        @test _count_particles_inside(sim_sm.species[1], g_box) == 0

        # 3. BodyReservoirConfig on BoxShape
        sim_res = ImplicitPICSimulation(
            g_box,
            [
                SpeciesConfig(name = "i", charge = 1.0, mass = 1.0, ppc = (1, 1, 1), density = 0.2, u_th = (0.02, 0.02, 0.02)),
                SpeciesConfig(name = "e", charge = -1.0, mass = 0.04, ppc = (1, 1, 1), density = 0.2, u_th = (0.05, 0.05, 0.05)),
            ],
        )
        for (s, sp) in enumerate(sim_res.species)
            init_particles_maxwellian!(sp, g_box; rng = MersenneTwister(5100 + s))
        end
        res_cfg = BodyReservoirConfig(; r_max = 1.2, n_floor = 1.0, tau_neutralize = 0.05, ppc_target = 2)
        apply_body_reservoir!(res_cfg, sim_res.species, g_box, 0.01; rng = MersenneTwister(5105))
        @test _count_particles_inside(sim_res.species[1], g_box) == 0
        @test _count_particles_inside(sim_res.species[2], g_box) == 0

        # 4. Exosphere build_neutral_average masking on BoxShape
        ngrid = Exosphere.CartesianNeutralGrid((-2.0, -2.0, -0.5), (0.5, 0.5, 1.0), (9, 9, 2))
        g_neu = Exosphere.GriddedNeutralField(ngrid, 1; masses = [1.0])
        g_neu.n .= 2.0
        navg = build_neutral_average(g_box, g_neu)
        frac_idx = 4
        in_zero = true
        out_one = true
        AMReX.each_fab(navg[1]) do mfi, vbx, arr
            plo = prob_lo(g_box, 0)
            dx = cell_size(g_box, 0)
            rx, ry, rz = AMReX.bounds(vbx)
            for k in rz, j in ry, i in rx
                x = plo[1] + i * dx[1]
                y = plo[2] + j * dx[2]
                if is_inside_body(g_box, x, y, 0.0)
                    arr[i, j, k, frac_idx] == 0.0 || (in_zero = false)
                else
                    arr[i, j, k, frac_idx] == 1.0 || (out_one = false)
                end
            end
        end
        @test in_zero && out_one
    end
end

# Multi-rank MPI verification script for LingXiaoPIC.jl
# Run with: mpiexec -n 2 julia --project=LingXiaoPIC.jl LingXiaoPIC.jl/test/test_mpi.jl

using Test
using LinearAlgebra
using Random
using AMReX
using IonosphereElectrodynamics
using Krylov
using LingXiaoPIC

AMReX.amrex_init(false)
try
    rank = Int(AMReX.parallel_myproc())
    nprocs = Int(AMReX.parallel_nprocs())

    grid = PICGrid(
        GridConfig(
            n_cells = (16, 16, 1),
            prob_lo = (0.0, 0.0, 0.0),
            prob_hi = (4.0, 4.0, 1.0),
            is_periodic = (true, true, true),
            max_grid_size = 8,
        )
    )
    sp_cfg = SpeciesConfig(
        name = "ion",
        charge = 1.0,
        mass = 1.0,
        ppc = (2, 2, 1),
        density = 1.0,
        u_th = (0.01, 0.01, 0.01),
    )
    sim = HybridSimulation(grid, [sp_cfg])
    n_loc = init_particles_maxwellian!(sim.species[1], grid; rng = Random.MersenneTwister(1234 + rank))
    init_hybrid_fields!(sim; B_fn = (x, y, z) -> (1.0, 0.0, 0.0))
    for _ in 1:3
        step_hybrid!(sim, 0.005)
    end

    n_tot_added = Int(AMReX.parallel_reduce_sum_long(Int64(n_loc)))
    n_tot_particles = Int(AMReX.total_number_of_particles(sim.species[1].pc))
    v = LingXiaoPIC.MPIDistVector([1.0, 2.0])
    v_dot = LinearAlgebra.dot(v, v)

    if rank == 0
        @testset "MPI ($nprocs ranks) Particle Counts & MPIDistVector" begin
            @test n_tot_added == 16 * 16 * 4
            @test n_tot_particles == 16 * 16 * 4
            @test isapprox(v_dot, 5.0 * nprocs; rtol = 1.0e-12)
        end
    end

    AMReX.parallel_barrier()
    outdir = joinpath(tempdir(), "lingxiaopic_mpi_idl_$(nprocs)")
    out_r4 = joinpath(outdir, "pic_mpi.out")
    if rank == 0
        mkpath(outdir)
    end
    AMReX.parallel_barrier()
    write_idl_out!(sim, out_r4; vars = ["Bx", "By", "Bz", "rhoS0"], real4 = true)
    AMReX.parallel_barrier()
    if rank == 0
        @testset "MPI ($nprocs ranks) write_idl_out! completeness" begin
            @test isfile(out_r4)
            npts = 16 * 16
            open(out_r4, "r") do io
                skip(io, 4 + 500 + 4)          # headline record
                skip(io, 4 + 20 + 4)           # scalars record (real4)
                skip(io, 4 + 8 + 4)            # nx record
                skip(io, 4 + 4 + 4)            # params record (gamma)
                skip(io, 4 + 500 + 4)          # varnames record
                skip(io, 4 + 2 * npts * 4 + 4) # coordinates record
                for _ in 1:3
                    skip(io, 4 + npts * 4 + 4) # Bx, By, Bz records
                end
                rtag = read(io, Int32)
                @test rtag == npts * 4
                rho_vals = Vector{Float32}(undef, npts)
                read!(io, rho_vals)
                @test read(io, Int32) == rtag
                @test all(>(0.5f0), rho_vals)
            end
        end
        rm(outdir; recursive = true, force = true)
    end
    AMReX.parallel_barrier()

    # M2D.3a: 2-Rank Implicit-PIC (ECsim) + divE_cleaning!
    isim = ImplicitPICSimulation(
        grid,
        [
            SpeciesConfig(name = "ion", charge = 1.0, mass = 1.0, ppc = (2, 2, 1), density = 1.0, u_th = (0.02, 0.02, 0.02)),
            SpeciesConfig(name = "electron", charge = -1.0, mass = 0.04, ppc = (2, 2, 1), density = 1.0, u_th = (0.05, 0.05, 0.05)),
        ];
        solver_cfg = ImplicitSolverConfig(charge_conserving = false, tol = 1.0e-6),
    )
    for (s, sp) in enumerate(isim.species)
        init_particles_maxwellian!(sp, grid; rng = Random.MersenneTwister(2000 + 100 * s + rank))
    end
    init_implicit_fields!(isim; B_fn = (x, y, z) -> (0.0, 0.0, 1.0))
    np_i0 = Int(AMReX.total_number_of_particles(isim.species[1].pc))
    np_e0 = Int(AMReX.total_number_of_particles(isim.species[2].pc))
    for _ in 1:3
        step_implicit_pic!(isim, 0.005)
    end
    divE_cleaning!(isim, 0.005)
    eb_imp = calc_B_energy(grid, isim.center_B)
    ee_imp = calc_E_energy(grid, isim.node_E)
    @testset "MPI ($nprocs ranks) Implicit-PIC" begin
        @test Int(AMReX.total_number_of_particles(isim.species[1].pc)) == np_i0
        @test Int(AMReX.total_number_of_particles(isim.species[2].pc)) == np_e0
        @test isfinite(isim.last_krylov_rnorm)
        @test isapprox(AMReX.parallel_reduce_max_real(eb_imp), AMReX.parallel_reduce_min_real(eb_imp); rtol = 1.0e-14)
        @test isapprox(AMReX.parallel_reduce_max_real(ee_imp), AMReX.parallel_reduce_min_real(ee_imp); rtol = 1.0e-14)
    end
    AMReX.parallel_barrier()

    # M2D.3b: 2-Rank Explicit-PIC
    esim = ExplicitPICSimulation(
        grid,
        [
            SpeciesConfig(name = "ion", charge = 1.0, mass = 1.0, ppc = (2, 2, 1), density = 1.0, u_th = (0.02, 0.02, 0.02)),
            SpeciesConfig(name = "electron", charge = -1.0, mass = 0.04, ppc = (2, 2, 1), density = 1.0, u_th = (0.05, 0.05, 0.05)),
        ],
    )
    for (s, sp) in enumerate(esim.species)
        init_particles_maxwellian!(sp, grid; rng = Random.MersenneTwister(3000 + 100 * s + rank))
    end
    init_explicit_fields!(esim; B_fn = (x, y, z) -> (0.0, 0.0, 1.0))
    np_ei0 = Int(AMReX.total_number_of_particles(esim.species[1].pc))
    np_ee0 = Int(AMReX.total_number_of_particles(esim.species[2].pc))
    for _ in 1:3
        step_explicit_pic!(esim, 0.002)
    end
    eb_exp = calc_B_energy(grid, esim.center_B)
    ee_exp = calc_E_energy(grid, esim.node_E)
    @testset "MPI ($nprocs ranks) Explicit-PIC" begin
        @test Int(AMReX.total_number_of_particles(esim.species[1].pc)) == np_ei0
        @test Int(AMReX.total_number_of_particles(esim.species[2].pc)) == np_ee0
        @test isfinite(eb_exp) && isfinite(ee_exp)
        @test isapprox(AMReX.parallel_reduce_max_real(eb_exp), AMReX.parallel_reduce_min_real(eb_exp); rtol = 1.0e-14)
    end
    AMReX.parallel_barrier()

    # M2D.3c: 2-Rank 3D Dipole PICIonosphereCoupler + BODY_IONOSPHERE
    g_iono = PICGrid(
        GridConfig(
            n_cells = (8, 8, 8),
            prob_lo = (-4.0, -4.0, -4.0),
            prob_hi = (4.0, 4.0, 4.0),
            is_periodic = (false, false, false),
            max_grid_size = 4,
            use_body = true,
            body_radius = 1.5,
            body_field_bc = BODY_IONOSPHERE,
        ),
    )
    b_field = IntrinsicBField(; dipole = DipoleB0((0.0, 0.0, 0.0), (0.0, 0.0, -2.0)))
    icfg = IonosphereConfig(; n_theta_hem = 13, n_phi = 24, conductance = UniformConductance(5.0, 2.0))
    isolver = IonosphereSolver(icfg; r_iono = 0.75, dipole_moment = (0.0, 0.0, -2.0))
    coupler = PICIonosphereCoupler(isolver; r_fac = 2.0)
    h_iono = HybridSimulation(
        g_iono,
        [SpeciesConfig(name = "ion", charge = 1.0, mass = 1.0, ppc = (1, 1, 1), density = 1.0, u_th = (0.05, 0.05, 0.05))];
        solver_cfg = HybridSolverConfig(use_predictor_corrector = false, n_subcycle = 1),
        field_bc = FieldBCConfig(lo = (BC_OUTFLOW, BC_OUTFLOW, BC_OUTFLOW), hi = (BC_INFLOW, BC_OUTFLOW, BC_OUTFLOW), body_mode = BODY_IONOSPHERE),
        part_bc = ParticleBCConfig(lo = (PBC_OUTFLOW, PBC_OUTFLOW, PBC_OUTFLOW), hi = (PBC_INFLOW, PBC_OUTFLOW, PBC_OUTFLOW), absorb_at_body = true),
        intrinsic_field = b_field,
        ionosphere = coupler,
    )
    init_particles_maxwellian!(h_iono.species[1], g_iono; rng = Random.MersenneTwister(4000 + rank))
    init_hybrid_fields!(
        h_iono; B_fn = (x, y, z) -> begin
            r2 = x * x + y * y + z * z + 1.0
            (-0.05 * y / r2, 0.05 * x / r2, 0.02 * (x * z) / r2)
        end
    )
    @test update_ionosphere!(coupler, h_iono; force = true)
    step_hybrid!(h_iono, 0.005)
    phi_max_loc = maximum(abs, isolver.phi_pot)
    jr_max_loc = maximum(abs, isolver.jr_outward)
    @testset "MPI ($nprocs ranks) BODY_IONOSPHERE & Rank Parity" begin
        @test jr_max_loc > 0.0
        @test phi_max_loc > 0.0
        @test isapprox(AMReX.parallel_reduce_max_real(phi_max_loc), AMReX.parallel_reduce_min_real(phi_max_loc); rtol = 1.0e-12)
        @test isapprox(AMReX.parallel_reduce_max_real(jr_max_loc), AMReX.parallel_reduce_min_real(jr_max_loc); rtol = 1.0e-12)
    end
    AMReX.parallel_barrier()

    # M3D.1: 2-Rank Particle-Weighted Load Balancing + VDF + Virtual Satellite
    np_lb0 = Int(AMReX.total_number_of_particles(sim.species[1].pc))
    eb_lb0 = calc_B_energy(grid, sim.center_B)
    load_balance_pic!(sim; particle_weight = 2.0, strategy = :knapsack)
    np_lb1 = Int(AMReX.total_number_of_particles(sim.species[1].pc))
    eb_lb1 = calc_B_energy(grid, sim.center_B)

    cx_mpi, ex_mpi, cnt_mpi, wsum_mpi = compute_vdf_1d(sim.species[1], grid; component = :vx, nbins = 32)
    sat_mpi = VirtualSatelliteTracker((1.25, 2.25, 0.0); name = "sat_mpi", dn = 1)
    rec_mpi = sample_virtual_satellite!(sat_mpi, sim; force = true)
    eb_max = AMReX.parallel_reduce_max_real(rec_mpi.B[1])
    eb_min = AMReX.parallel_reduce_min_real(rec_mpi.B[1])
    @testset "MPI ($nprocs ranks) M3D.1 Load Balance & Diagnostics" begin
        @test np_lb1 == np_lb0
        @test isapprox(eb_lb1, eb_lb0; rtol = 1.0e-12)
        @test wsum_mpi > 0.0
        @test isapprox(sum(cnt_mpi) * (ex_mpi[2] - ex_mpi[1]), 1.0; atol = 1.0e-12)
        @test isapprox(eb_max, eb_min; rtol = 1.0e-12)
    end
    AMReX.parallel_barrier()

    # M3D.2: 2-Rank Binary Coulomb Collisions & MLMG divE_cleaning!
    function _mpi_ke(sp_loc::PicParticles, g_loc::PICGrid)
        ke_loc = 0.0
        moq = sp_loc.mass / abs(sp_loc.charge)
        for lev in 0:(n_levels(g_loc) - 1)
            AMReX.each_particle_tile(sp_loc.pc, lev) do pti
                np = Int(AMReX.num_particles(pti))
                idv = AMReX.idcpu_vec(pti)
                qpv = AMReX.real_vec(pti, iqp_)
                upv = AMReX.real_vec(pti, iup_)
                vpv = AMReX.real_vec(pti, ivp_)
                wpv = AMReX.real_vec(pti, iwp_)
                for p in 1:np
                    AMReX.is_valid_idcpu(idv[p]) || continue
                    ke_loc += 0.5 * abs(qpv[p]) * moq * (upv[p]^2 + vpv[p]^2 + wpv[p]^2)
                end
            end
        end
        return AMReX.parallel_reduce_sum(ke_loc)
    end

    ke_cc_0 = _mpi_ke(sim.species[1], grid)
    n_cc_pairs = apply_coulomb_collisions!(
        sim.species[1], sim.species[1], grid, 0.02,
        CoulombCollisionConfig(coulomb_log = 10.0, nu0 = 0.2);
        rng = Random.MersenneTwister(5500 + rank),
    )
    ke_cc_1 = _mpi_ke(sim.species[1], grid)

    isim_mlmg = ImplicitPICSimulation(
        grid,
        [
            SpeciesConfig(name = "ion", charge = 1.0, mass = 25.0, ppc = (2, 2, 1), density = 25.0, u_th = (0.01, 0.01, 0.01)),
            SpeciesConfig(name = "electron", charge = -1.0, mass = 1.0, ppc = (2, 2, 1), density = 1.0, u_th = (0.02, 0.02, 0.02)),
        ];
        solver_cfg = ImplicitSolverConfig(correct_divE = true, divE_solver = :mlmg, divE_tol = 1.0e-7),
    )
    for (s, sp_m) in enumerate(isim_mlmg.species)
        init_particles_maxwellian!(sp_m, grid; rng = Random.MersenneTwister(6000 + 100 * s + rank))
    end
    init_implicit_fields!(isim_mlmg; E_fn = (x, y, z) -> (0.005 * sin(2π * x / 4.0), 0.0, 0.0))
    divE_cleaning!(isim_mlmg, 0.01)

    @testset "MPI ($nprocs ranks) M3D.2 Coulomb Collisions & MLMG divE" begin
        @test n_cc_pairs > 0
        @test isapprox(ke_cc_1, ke_cc_0; rtol = 1.0e-12)
        @test isim_mlmg.total_plasma_energy > 0.0
    end
    AMReX.parallel_barrier()

    # Planar TD Discontinuity + PBC_INFLOW across multi-rank patches
    grid_disc = PICGrid(
        GridConfig(;
            n_cells = (16, 16, 1),
            prob_lo = (-2.0, -2.0, 0.0),
            prob_hi = (2.0, 2.0, 1.0),
            is_periodic = (false, false, true),
            max_grid_size = 8,
        ),
    )
    st1_mpi = [DiscontinuitySpeciesState(1.0, (1.5, -0.5, 0.0), 0.2, 1.0, 1.0)]
    st2_mpi = [DiscontinuitySpeciesState(1.0, (1.2, -0.8, 0.0), 0.2, 1.0, 1.0)]
    disc_mpi = DiscontinuityBC(;
        type = DISC_TD, normal = (1.0, -1.0, 0.0), width = 0.25, t_start = 0.0,
        grid = grid_disc, b1 = (0.0, 0.0, 0.5), b2 = (0.0, 0.0, -0.5),
        state1 = st1_mpi, state2 = st2_mpi, is_hybrid_pic = true,
    )
    fbc_mpi = FieldBCConfig(;
        lo = (BC_INFLOW, BC_OUTFLOW, BC_PERIODIC),
        hi = (BC_OUTFLOW, BC_INFLOW, BC_PERIODIC),
    )
    pbc_mpi = ParticleBCConfig(;
        lo = (PBC_INFLOW, PBC_OUTFLOW, PBC_PERIODIC),
        hi = (PBC_OUTFLOW, PBC_INFLOW, PBC_PERIODIC),
    )
    sim_disc = HybridSimulation(
        grid_disc,
        [SpeciesConfig(; name = "p", charge = 1.0, mass = 1.0, ppc = (2, 2, 1), density = 1.0, u_bulk = (1.5, -0.5, 0.0), u_th = (0.2, 0.2, 0.2))];
        solver_cfg = HybridSolverConfig(; use_predictor_corrector = true, use_rk4 = true, n_subcycle = 2),
        field_bc = fbc_mpi, part_bc = pbc_mpi, disc_bc = disc_mpi,
    )
    init_particles_maxwellian!(sim_disc.species[1], grid_disc; rng = Random.MersenneTwister(7100 + rank))
    init_hybrid_fields!(sim_disc)
    for _ in 1:6
        step_hybrid!(sim_disc, 0.05)
    end
    eb_disc = calc_B_energy(grid_disc, sim_disc.center_B)
    np_disc = Int(AMReX.total_number_of_particles(sim_disc.species[1].pc))
    if rank == 0
        @testset "MPI ($nprocs ranks) DiscontinuityBC & PBC_INFLOW" begin
            @test sim_disc.has_inflow_injection
            @test isfinite(eb_disc) && eb_disc > 0.0
            @test np_disc > 0
        end
    end
    AMReX.parallel_barrier()

    # Tier 1 Logical Sheath & FAC Ionospheric Sheath across multiple MPI ranks
    grid_sh_mpi = PICGrid(
        GridConfig(;
            n_cells = (16, 16, 1),
            prob_lo = (-2.0, -2.0, 0.0),
            prob_hi = (2.0, 2.0, 1.0),
            is_periodic = (true, true, true),
            max_grid_size = 8,
            use_body = true,
            body_center = (0.0, 0.0, 0.0),
            body_radius = 0.5,
        ),
    )
    sp_i_sh = PicParticles(grid_sh_mpi, SpeciesConfig(; name = "i_sh", charge = 1.0, mass = 25.0, ppc = (1, 1, 1), density = 25.0), 1)
    sp_e_sh = PicParticles(grid_sh_mpi, SpeciesConfig(; name = "e_sh", charge = -1.0, mass = 1.0, ppc = (1, 1, 1), density = 1.0), 2)
    z_mid_mpi = 0.5
    rng_sh = Random.MersenneTwister(8100 + rank)
    # Place 100 ions & 500 electrons crossing into r < 0.5 in rank-local owned FABs spanning x < 0 vs x > 0
    AMReX.each_fab(grid_sh_mpi.cell_status[1]) do mfi, vbx, _
        gidx = Int(AMReX.grid_index(mfi))
        tidx = Int(AMReX.local_tile_index(mfi))
        rx_b, ry_b, _ = AMReX.bounds(vbx)
        dx_m = cell_size(grid_sh_mpi, 0)
        plo_m = prob_lo(grid_sh_mpi, 0)
        bx_lo = plo_m[1] + first(rx_b) * dx_m[1]
        bx_hi = plo_m[1] + (last(rx_b) + 1) * dx_m[1]
        by_lo = plo_m[2] + first(ry_b) * dx_m[2]
        by_hi = plo_m[2] + (last(ry_b) + 1) * dx_m[2]
        cx_t = 0.5 * clamp(0.0, bx_lo + 0.02, bx_hi - 0.02) + 0.5 * clamp(bx_lo <= 0.0 <= bx_hi ? (bx_lo < 0.0 && abs(bx_lo) > abs(bx_hi) ? -0.15 : 0.15) : 0.0, bx_lo + 0.02, bx_hi - 0.02)
        cy_t = clamp(0.0, by_lo + 0.02, by_hi - 0.02)
        if cx_t^2 + cy_t^2 < 0.45^2 && bx_lo <= cx_t <= bx_hi && by_lo <= cy_t <= by_hi
            AMReX.ensure_tile!(sp_i_sh.pc, Int32(0), Int32(gidx), Int32(tidx))
            AMReX.resize_tile!(sp_i_sh.pc, Int32(0), Int32(gidx), Int32(tidx), 50)
            svi = AMReX.tile_soa_views(sp_i_sh.pc, 0, gidx, tidx, Val(4), Val(1))
            for p in 1:50
                svi.idcpu[p] = AMReX.pack_idcpu(sp_i_sh.next_id, rank); sp_i_sh.next_id += 1
                svi.px[p] = cx_t; svi.py[p] = cy_t; svi.pz[p] = z_mid_mpi
                svi.real[iqp_][p] = 1.0; svi.real[iup_][p] = -0.05; svi.real[ivp_][p] = 0.0; svi.real[iwp_][p] = 0.0
                svi.int[isupID_][p] = Int32(1)
            end
            AMReX.ensure_tile!(sp_e_sh.pc, Int32(0), Int32(0 + gidx), Int32(tidx))
            AMReX.resize_tile!(sp_e_sh.pc, Int32(0), Int32(gidx), Int32(tidx), 250)
            sve = AMReX.tile_soa_views(sp_e_sh.pc, 0, gidx, tidx, Val(4), Val(1))
            for p in 1:250
                sve.idcpu[p] = AMReX.pack_idcpu(sp_e_sh.next_id, rank); sp_e_sh.next_id += 1
                sve.px[p] = cx_t; sve.py[p] = cy_t; sve.pz[p] = z_mid_mpi
                sve.real[iqp_][p] = -1.0
                sve.real[iup_][p] = -0.2 * sqrt(-2.0 * log(max(1.0e-12, rand(rng_sh)))) * (cx_t >= 0 ? 1.0 : -1.0)
                sve.real[ivp_][p] = 0.0; sve.real[iwp_][p] = 0.0
                sve.int[isupID_][p] = Int32(2)
            end
        end
    end
    AMReX.redistribute!(sp_i_sh.pc)
    AMReX.redistribute!(sp_e_sh.pc)
    sh_mpi = BodySheathState(LogicalSheathConfig(; n_theta = 1, n_phi = 1, min_electrons_per_patch = 1), grid_sh_mpi)
    apply_body_logical_sheath!(
        sh_mpi, [sp_i_sh, sp_e_sh], grid_sh_mpi, 0.05;
        pbc = ParticleBCConfig(; body_mode = BODY_PBC_LOGICAL_SHEATH),
        rng = Random.MersenneTwister(8200 + rank),
    )

    # Single-owner deterministic emission across ranks under BODY_PBC_IONO_SHEATH (downward FAC / excess positive exterior charge)
    sp_i_dn = PicParticles(grid_sh_mpi, SpeciesConfig(; name = "i_dn", charge = 1.0, mass = 25.0, ppc = (1, 1, 1), density = 25.0), 1)
    sp_e_dn = PicParticles(grid_sh_mpi, SpeciesConfig(; name = "e_dn", charge = -1.0, mass = 1.0, ppc = (1, 1, 1), density = 1.0), 2)
    # Place one exterior positive ion charge +12 at (0.65, 0.0, 0.5) on owning rank
    AMReX.each_fab(grid_sh_mpi.cell_status[1]) do mfi, vbx, _
        gidx = Int(AMReX.grid_index(mfi)); tidx = Int(AMReX.local_tile_index(mfi))
        rx_b, ry_b, _ = AMReX.bounds(vbx); dx_m = cell_size(grid_sh_mpi, 0); plo_m = prob_lo(grid_sh_mpi, 0)
        bx_lo = plo_m[1] + first(rx_b) * dx_m[1]; bx_hi = plo_m[1] + (last(rx_b) + 1) * dx_m[1]
        by_lo = plo_m[2] + first(ry_b) * dx_m[2]; by_hi = plo_m[2] + (last(ry_b) + 1) * dx_m[2]
        if bx_lo <= 0.65 < bx_hi && by_lo <= 0.05 < by_hi
            AMReX.ensure_tile!(sp_i_dn.pc, Int32(0), Int32(gidx), Int32(tidx))
            AMReX.resize_tile!(sp_i_dn.pc, Int32(0), Int32(gidx), Int32(tidx), 1)
            sv = AMReX.tile_soa_views(sp_i_dn.pc, 0, gidx, tidx, Val(4), Val(1))
            sv.idcpu[1] = AMReX.pack_idcpu(1, rank)
            sv.px[1] = 0.65; sv.py[1] = 0.05; sv.pz[1] = z_mid_mpi
            sv.real[iqp_][1] = 12.0; sv.real[iup_][1] = 0.0; sv.real[ivp_][1] = 0.0; sv.real[iwp_][1] = 0.0
            sv.int[isupID_][1] = Int32(1)
        end
    end
    AMReX.redistribute!(sp_i_dn.pc)
    sh_dn_mpi = BodySheathState(
        LogicalSheathConfig(; n_theta = 1, n_phi = 1, alpha_q = 0.5, weight_cold_e = 1.0, T_cold_e = 0.01, min_electrons_per_patch = 1),
        grid_sh_mpi,
    )
    apply_body_logical_sheath!(
        sh_dn_mpi, [sp_i_dn, sp_e_dn], grid_sh_mpi, 0.05;
        pbc = ParticleBCConfig(; body_mode = BODY_PBC_IONO_SHEATH),
        rng = Random.MersenneTwister(8300 + rank),
    )
    n_emit_glob = Int(AMReX.total_number_of_particles(sp_e_dn.pc))
    if rank == 0
        @testset "MPI ($nprocs ranks) Logical Sheath & Single-Owner FAC Emission" begin
            @test sh_mpi.Q_i_abs[1] > 0.0
            @test isapprox(sh_mpi.Q_e_abs[1], sh_mpi.Q_i_abs[1]; rtol = 0.05)
            # Q_net_ext = +12, alpha_q = 0.5 => target = -6 => exact single-owner emits 6 electrons globally (no duplicates)
            @test n_emit_glob == 6
            @test isapprox(sh_dn_mpi.Q_e_emit[1], 6.0; atol = 1.0e-12)
        end
    end
    AMReX.parallel_barrier()

    # 6. Multi-rank Implicit BodyCollar + Checkerboard Seam Consistency (x = 0 seam)
    gcfg_col_mpi = GridConfig(
        n_cells = (16, 8, 1),
        prob_lo = (-1.0, -0.5, -0.0625),
        prob_hi = (1.0, 0.5, 0.0625),
        is_periodic = (true, true, true),
        max_grid_size = 8,
        use_body = false,
        body_center = (0.0, 0.0, 0.0),
    )
    grid_col_mpi = PICGrid(gcfg_col_mpi)
    bcol_loc_mpi = BodyCollarConfig(
        r_min = 0.0, r_max = 0.35, taper_width = 0.0,
        sigma_par = 2.0, sigma_perp = 0.0,
        taper_theta = false, deadbeat_cap = true,
    )
    bcol_unif_mpi = BodyCollarConfig(
        r_min = 0.0, r_max = 5.0, taper_width = 0.0,
        sigma_par = 2.0, sigma_perp = 0.0,
        taper_theta = false, deadbeat_cap = true,
    )
    sp_col_e = SpeciesConfig(name = "e", charge = -1.0, mass = 1.0, ppc = (1, 1, 1), density = 0.0)
    sp_col_i = SpeciesConfig(name = "i", charge = 1.0, mass = 25.0, ppc = (1, 1, 1), density = 0.0)
    icfg_col_mpi = ImplicitSolverConfig(
        theta = 0.5, tol = 1.0e-12, max_iter = 60,
        precond_type = PRECOND_BLOCK_JACOBI, ratio_div_c2c = 0.2,
    )
    sim_loc_mpi = ImplicitPICSimulation(
        grid_col_mpi, [sp_col_e, sp_col_i];
        solver_cfg = icfg_col_mpi, body_collar = bcol_loc_mpi,
    )
    AMReX.set_val!(sim_loc_mpi.center_B[1], 0.0)
    AMReX.each_fab(sim_loc_mpi.center_B[1]) do _, vbx, arr
        rx_b, ry_b, rz_b = AMReX.bounds(vbx)
        for k in rz_b, j in ry_b, i in rx_b
            arr[i, j, k, 1] = 1.0
        end
    end
    average_center_to_node!(sim_loc_mpi.center_B[1], sim_loc_mpi.node_B[1]; is_fake_2d = true)
    calc_mass_matrix!(sim_loc_mpi, 0.05)

    mm_00_base = LingXiaoPIC.stencil_offset_to_idx(0, 0, 0, true) * 9 + 1
    loc_seam_mm = 0.0
    loc_out_mm = 0.0
    loc_seam_cnt = 0
    AMReX.each_fab(sim_loc_mpi.node_mm[1]) do mfi, vbx, marr
        ns_arr = AMReX.iarray4(grid_col_mpi.node_status[1], mfi)
        rx_b, ry_b, rz_b = AMReX.bounds(vbx)
        for k in rz_b, j in ry_b, i in rx_b
            LingXiaoPIC.Bit.is_owner(ns_arr[i, j, k, 1]) || continue
            if i == 8 && j == 4
                loc_seam_mm = marr[i, j, k, mm_00_base]
                loc_seam_cnt = 1
            elseif i == 0 && j == 0
                loc_out_mm = marr[i, j, k, mm_00_base]
            end
        end
    end
    loc_cnt_glob = round(Int, Float64(AMReX.parallel_reduce_sum_real(Float64(loc_seam_cnt))))
    loc_seam_mm_glob = Float64(AMReX.parallel_reduce_sum_real(loc_seam_mm))
    loc_out_mm_glob = Float64(AMReX.parallel_reduce_sum_real(loc_out_mm))

    sim_col_mpi = ImplicitPICSimulation(
        grid_col_mpi, [sp_col_e, sp_col_i];
        solver_cfg = icfg_col_mpi, body_collar = bcol_unif_mpi,
    )
    AMReX.set_val!(sim_col_mpi.center_B[1], 0.0)
    AMReX.each_fab(sim_col_mpi.center_B[1]) do _, vbx, arr
        rx_b, ry_b, rz_b = AMReX.bounds(vbx)
        for k in rz_b, j in ry_b, i in rx_b
            arr[i, j, k, 1] = 1.0
        end
    end
    average_center_to_node!(sim_col_mpi.center_B[1], sim_col_mpi.node_B[1]; is_fake_2d = true)
    AMReX.set_val!(sim_col_mpi.node_E[1], 0.0)
    AMReX.each_fab(sim_col_mpi.node_E[1]) do _, vbx, arr
        rx_b, ry_b, rz_b = AMReX.bounds(vbx)
        for k in rz_b, j in ry_b, i in rx_b
            arr[i, j, k, 1] = 1.0
            arr[i, j, k, 2] = 1.0
        end
    end

    dt_col = 0.05
    step_implicit_pic!(sim_col_mpi, dt_col)

    # Analytical single-mode amplification at collar node (0, 0) on the x=0 seam (no double-counting!)
    g_expected = (1.0 - 4.0 * π * 0.5 * 2.0 * dt_col) / (1.0 + 4.0 * π * 0.5 * 2.0 * dt_col)
    seam_mm_local = 0.0
    seam_ex_local = 0.0
    seam_ey_local = 0.0
    seam_count_local = 0
    AMReX.each_fab(sim_col_mpi.node_E[1]) do mfi, vbx, earr
        marr = AMReX.array4(sim_col_mpi.node_mm[1], mfi)
        ns_arr = AMReX.iarray4(grid_col_mpi.node_status[1], mfi)
        rx_b, ry_b, rz_b = AMReX.bounds(vbx)
        for k in rz_b, j in ry_b, i in rx_b
            if i == 8 && j == 4 && LingXiaoPIC.Bit.is_owner(ns_arr[i, j, k, 1])
                seam_mm_local = marr[i, j, k, mm_00_base]
                seam_ex_local = earr[i, j, k, 1]
                seam_ey_local = earr[i, j, k, 2]
                seam_count_local = 1
            end
        end
    end
    seam_count_glob = round(Int, Float64(AMReX.parallel_reduce_sum_real(Float64(seam_count_local))))
    seam_mm_glob = Float64(AMReX.parallel_reduce_sum_real(seam_mm_local))
    seam_ex_glob = Float64(AMReX.parallel_reduce_sum_real(seam_ex_local))
    seam_ey_glob = Float64(AMReX.parallel_reduce_sum_real(seam_ey_local))
    if rank == 0
        @testset "MPI ($nprocs ranks) BodyCollar Seam MM & Damping Consistency" begin
            @test loc_cnt_glob == 1
            @test isapprox(loc_seam_mm_glob, 2.0; atol = 1.0e-12)
            @test isapprox(loc_out_mm_glob, 0.0; atol = 1.0e-12)
            @test seam_count_glob == 1
            @test isapprox(seam_mm_glob, 2.0; atol = 1.0e-12)
            @test isapprox(seam_ex_glob, g_expected; atol = 1.0e-10)
            @test isapprox(seam_ey_glob, 1.0; atol = 1.0e-10)
        end
    end
    AMReX.parallel_barrier()

    # Arbitrary Inner Body Mesh (Rank-0 load & broadcast + conducting step)
    owl_stl_mpi = joinpath(@__DIR__, "data", "owl.stl")
    mesh_mpi = load_body_mesh(owl_stl_mpi; scale = 1.0, center = (0.0, 0.0, 0.0), z_slice = 0.0)
    g_mesh_mpi = PICGrid(
        GridConfig(
            n_cells = (32, 32, 1),
            prob_lo = (-3.2, -3.2, -0.05),
            prob_hi = (3.2, 3.2, 0.05),
            is_periodic = (false, false, true),
            max_grid_size = 16,
            body_shape = mesh_mpi,
        ),
    )
    sp_mesh_mpi = SpeciesConfig(
        name = "protons", charge = 1.0, mass = 1.0,
        ppc = (1, 1, 1), density = 1.0,
        u_bulk = (0.2, 0.0, 0.0), u_th = (0.04, 0.04, 0.04),
    )
    hsim_mesh_mpi = HybridSimulation(
        g_mesh_mpi, [sp_mesh_mpi];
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
    init_particles_maxwellian!(hsim_mesh_mpi.species[1], g_mesh_mpi; rng = Random.MersenneTwister(7100 + rank))
    init_hybrid_fields!(hsim_mesh_mpi; B_fn = (x, y, z) -> (0.2, 0.1, 1.0))
    step_hybrid!(hsim_mesh_mpi, 0.01)

    n_in_loc = 0
    AMReX.each_fab(g_mesh_mpi.cell_status[1]) do mfi, _, _
        gidx = Int(AMReX.grid_index(mfi))
        tidx = Int(AMReX.local_tile_index(mfi))
        np = Int(AMReX.tile_num_particles(hsim_mesh_mpi.species[1].pc, Int32(0), Int32(gidx), Int32(tidx)))
        np == 0 && return
        sv = AMReX.tile_soa_views(hsim_mesh_mpi.species[1].pc, 0, gidx, tidx, Val(0), Val(0))
        for p in 1:np
            AMReX.is_valid_idcpu(sv.idcpu[p]) || continue
            is_inside_body(g_mesh_mpi, sv.px[p], sv.py[p], 0.0) && (n_in_loc += 1)
        end
    end
    n_in_glob = Int(AMReX.parallel_reduce_sum_long(Int64(n_in_loc)))
    @testset "MPI ($nprocs ranks) Arbitrary Body Mesh" begin
        @test is_inside_body(g_mesh_mpi, 0.0, 0.0, 0.0)
        @test is_inside_body(g_mesh_mpi, 0.0, -1.25, 0.0)
        @test !is_inside_body(g_mesh_mpi, 0.0, 2.25, 0.0)
        @test n_in_glob == 0
    end
    AMReX.parallel_barrier()

    # Single-solve AMR div(E) and Composite AMR Maxwell under 2-rank MPI
    g_amr_mpi = PICGrid(
        GridConfig(
            n_cells = (16, 16, 1),
            prob_lo = (0.0, 0.0, 0.0),
            prob_hi = (4.0, 4.0, 1.0),
            is_periodic = (true, true, true),
            max_grid_size = 8,
            max_level = 1,
            ref_ratio = 2,
        );
        refine_shapes = AbstractGeoShape[BoxShape((1.0, 1.0, 0.0), (3.0, 3.0, 1.0))],
    )
    sp_em = SpeciesConfig(name = "e", charge = -1.0, mass = 1.0, ppc = (2, 2, 1), density = 1.0, u_th = (0.02, 0.02, 0.02))
    sp_im = SpeciesConfig(name = "i", charge = 1.0, mass = 16.0, ppc = (2, 2, 1), density = 16.0, u_th = (0.005, 0.005, 0.005))
    isim_amr_mpi = ImplicitPICSimulation(
        g_amr_mpi, [sp_em, sp_im];
        solver_cfg = ImplicitSolverConfig(
            theta = 0.5, composite_amr = true, correct_divE = true,
            divE_method = :center_mm, n_divE_iter = 2, divE_tol = 1.0e-10,
            tol = 1.0e-8, gmres_restart = 28,
        ),
    )
    init_particles_maxwellian!(isim_amr_mpi.species[1], g_amr_mpi; rng = Random.MersenneTwister(8100 + rank))
    init_particles_maxwellian!(isim_amr_mpi.species[2], g_amr_mpi; rng = Random.MersenneTwister(8200 + rank))
    init_implicit_fields!(isim_amr_mpi; B_fn = (x, y, z) -> (0.0, 0.0, 1.0))
    res_mpi = verify_single_solve_divE_operators(isim_amr_mpi)
    for _ in 1:2
        step_implicit_pic!(isim_amr_mpi, 0.005)
    end
    @testset "MPI ($nprocs ranks) Single-Solve div(E) & Composite AMR Maxwell" begin
        @test res_mpi.adjoint_rel < 1.0e-12
        @test res_mpi.sym_rel < 1.0e-12
        @test res_mpi.uAu >= 0.0
        @test res_mpi.vAv >= 0.0
        @test isfinite(isim_amr_mpi.last_krylov_rnorm)
    end
    AMReX.parallel_barrier()
finally
    GC.gc()
    AMReX.amrex_finalize()
end

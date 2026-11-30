# Multi-rank MPI verification script for LingXiaoPIC.jl
# Run with: mpiexec -n 2 julia --project=LingXiaoPIC.jl LingXiaoPIC.jl/test/test_mpi.jl

using Test
using LinearAlgebra
using Random
using AMReX
using IonosphereElectrodynamics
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
    init_hybrid_fields!(h_iono; B_fn = (x, y, z) -> begin
        r2 = x * x + y * y + z * z + 1.0
        (-0.05 * y / r2, 0.05 * x / r2, 0.02 * (x * z) / r2)
    end)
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
finally
    GC.gc()
    AMReX.amrex_finalize()
end

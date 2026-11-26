# Multi-rank MPI verification script for LingXiaoPIC.jl
# Run with: mpiexec -n 2 julia --project=LingXiaoPIC.jl LingXiaoPIC.jl/test/test_mpi.jl

using Test
using LinearAlgebra
using Random
using AMReX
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
finally
    GC.gc()
    AMReX.amrex_finalize()
end

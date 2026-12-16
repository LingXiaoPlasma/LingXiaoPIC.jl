# Benchmark driver for 2D Fadeev reconnection (Semi-Implicit Full-PIC),
# matched to FLEKS PARAM.in.fadeev_pic.
# Usage:
#   mpiexec -n <ranks> env -u LD_LIBRARY_PATH julia -t <threads> --project=. \
#       benchmark/fleks_comparison/bench_fadeev_pic.jl [--nsteps=150] [--warmup=2]

const _T_PROC_START = time_ns()

using AMReX
using LingXiaoPIC
using Printf
using Random
using TimerOutputs
using Unitful

function parse_args(args)
    nsteps = 200
    warmup = 2
    for a in args
        if startswith(a, "--nsteps=")
            nsteps = parse(Int, split(a, "=")[2])
        elseif startswith(a, "--warmup=")
            warmup = parse(Int, split(a, "=")[2])
        else
            error("Unknown argument: $a")
        end
    end
    return nsteps, warmup
end

function build_sim(rank::Int)
    us = PhysicalUnits(; L = 1.0e5u"m", c = 1.0e5u"m/s")

    grid = PICGrid(
        GridConfig(;
            n_cells = (64, 32, 1),
            prob_lo = (-31.4, -15.7, -0.5),
            prob_hi = (31.4, 15.7, 0.5),
            is_periodic = (true, false, true),
            max_grid_size = 16,
        )
    )

    T_code = to_code(us, :temperature, 304000.0u"K")
    n_bg_code = to_code(us, :number_density, 12.5u"cm^-3")
    nb = 0.2
    n0_peak = n_bg_code / nb

    m_ion = 1.0
    m_ele = 0.04

    ion_cfg = SpeciesConfig(;
        name = "ion",
        charge = 1.0,
        mass = m_ion,
        ppc = (10, 10, 1),
        density = n_bg_code * m_ion,
        u_th = ntuple(_ -> sqrt(T_code / m_ion), 3),
    )
    ele_cfg = SpeciesConfig(;
        name = "electron",
        charge = -1.0,
        mass = m_ele,
        ppc = (10, 10, 1),
        density = n_bg_code * m_ele,
        u_th = ntuple(_ -> sqrt(T_code / m_ele), 3),
    )

    solver_cfg = ImplicitSolverConfig(;
        theta = 0.51,
        tol = 1.0e-6,
        max_iter = 200,
        krylov_type = SOLVER_GMRES,
        precond_type = PRECOND_BLOCK_JACOBI,
        charge_conserving = false,
        correct_divE = false,
        ratio_div_c2c = 0.0,
        smooth_E = false,
    )

    field_bc = FieldBCConfig(;
        lo = (BC_PERIODIC, BC_OUTFLOW, BC_PERIODIC),
        hi = (BC_PERIODIC, BC_OUTFLOW, BC_PERIODIC),
    )
    part_bc = ParticleBCConfig(;
        lo = (PBC_PERIODIC, PBC_OUTFLOW, PBC_PERIODIC),
        hi = (PBC_PERIODIC, PBC_OUTFLOW, PBC_PERIODIC),
    )

    sim = ImplicitPICSimulation(
        grid, [ion_cfg, ele_cfg];
        solver_cfg = solver_cfg,
        field_bc = field_bc,
        part_bc = part_bc,
        units = us,
    )

    ic = FadeevIC(;
        L = 5.0,
        eps = 0.4,
        b0 = 1.0,
        bg = 0.0,
        perturb = -0.05,
        n0 = n0_peak,
        nb = nb,
    )
    apply_initial_condition!(sim, ic; rng = MersenneTwister(1234 + rank))
    return sim
end

function count_boxes(grid::PICGrid)
    n_loc = 0
    AMReX.each_fab(grid.cell_status[1]) do _, _, _
        n_loc += 1
    end
    return Int(AMReX.parallel_reduce_sum_long(Int64(n_loc)))
end

function total_particles(sim)
    return sum(sp -> Int(AMReX.total_number_of_particles(sp.pc)), sim.species)
end

function flatten_timer_dict(d::Dict{String, Any}, prefix::String = "")
    out = Pair{String, Float64}[]
    inner = get(d, "inner_timers", Dict{String, Any}())
    for (k, v) in sort!(collect(inner); by = first)
        name = isempty(prefix) ? k : string(prefix, "/", k)
        push!(out, name => Float64(v["time_ns"]) * 1.0e-9)
        append!(out, flatten_timer_dict(v, name))
    end
    return out
end

function main()
    nsteps, warmup = parse_args(ARGS)
    dt = 0.005

    AMReX.amrex_init(false)
    try
        rank = Int(AMReX.parallel_myproc())
        nprocs = Int(AMReX.parallel_nprocs())
        nthreads = Threads.nthreads()

        # 1. Warmup run (compiles all kernels before timed run)
        if warmup > 0
            sim_w = build_sim(rank)
            for _ in 1:warmup
                step_implicit_pic!(sim_w, dt)
            end
            sim_w = nothing
            GC.gc()
        end

        # 2. Fresh benchmark run
        sim = build_sim(rank)
        n_boxes = count_boxes(sim.grid)
        np_init = total_particles(sim)
        eb_init = calc_B_energy(sim.grid, sim.center_B)
        ee_init = calc_E_energy(sim.grid, sim.node_E)
        ek_init = sim.total_plasma_energy

        AMReX.parallel_barrier()
        startup_warmup_s = (time_ns() - _T_PROC_START) * 1.0e-9

        reset_timer!(sim)
        gmres_iters = Vector{Int}(undef, nsteps)
        AMReX.parallel_barrier()
        t0 = time_ns()
        for step in 1:nsteps
            step_implicit_pic!(sim, dt)
            gmres_iters[step] = sim.last_krylov_iters
        end
        AMReX.parallel_barrier()
        t1 = time_ns()

        wall_s = (t1 - t0) * 1.0e-9
        np_final = total_particles(sim)
        eb_final = calc_B_energy(sim.grid, sim.center_B)
        ee_final = calc_E_energy(sim.grid, sim.node_E)
        ek_final = sim.total_plasma_energy

        gmres_tot = sum(gmres_iters)
        gmres_mean = gmres_tot / max(1, nsteps)
        gmres_min = isempty(gmres_iters) ? 0 : minimum(gmres_iters)
        gmres_max = isempty(gmres_iters) ? 0 : maximum(gmres_iters)

        tdict = TimerOutputs.todict(sim.timer)
        flat = flatten_timer_dict(tdict)

        if rank == 0
            print_timer(sim)
            println()
            timer_entries = join(
                [@sprintf("\"%s\": %.9f", k, v) for (k, v) in flat],
                ", ",
            )
            @printf(
                "BENCH_JSON: {\"solver\": \"fullpic\", \"code\": \"lingxiaopic\", \"nprocs\": %d, \"nthreads\": %d, \"n_boxes\": %d, \"nsteps\": %d, \"warmup\": %d, \"wall_s\": %.9f, \"startup_warmup_s\": %.9f, \"np_init\": %d, \"np_final\": %d, \"E_B_init\": %.10e, \"E_B_final\": %.10e, \"E_E_init\": %.10e, \"E_E_final\": %.10e, \"E_kin_init\": %.10e, \"E_kin_final\": %.10e, \"gmres_iters_total\": %d, \"gmres_iters_mean\": %.4f, \"gmres_iters_min\": %d, \"gmres_iters_max\": %d, \"timers_s\": {%s}}\n",
                nprocs, nthreads, n_boxes, nsteps, warmup,
                wall_s, startup_warmup_s,
                np_init, np_final,
                eb_init, eb_final, ee_init, ee_final, ek_init, ek_final,
                gmres_tot, gmres_mean, gmres_min, gmres_max,
                timer_entries,
            )
        end
    finally
        GC.gc()
        AMReX.amrex_finalize()
    end
    return nothing
end

main()

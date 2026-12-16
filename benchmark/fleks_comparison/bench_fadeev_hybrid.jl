# Benchmark driver for 2D Fadeev reconnection (Hybrid-PIC), matched to FLEKS PARAM.in.fadeev_hybrid.
# Usage:
#   mpiexec -n <ranks> env -u LD_LIBRARY_PATH julia -t <threads> --project=. \
#       benchmark/fleks_comparison/bench_fadeev_hybrid.jl [--nsteps=200] [--warmup=2]

const _T_PROC_START = time_ns()

using AMReX
using LingXiaoPIC
using Printf
using Random
using TimerOutputs
using Unitful

function parse_args(args)
    nsteps = 600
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

    T_i_code = to_code(us, :temperature, 304000.0u"K")
    n_bg_code = to_code(us, :number_density, 12.5u"cm^-3")
    nb = 0.2
    n0_peak = n_bg_code / nb

    ion_cfg = SpeciesConfig(;
        name = "ion",
        charge = 1.0,
        mass = 1.0,
        ppc = (10, 10, 1),
        density = n_bg_code,
        u_th = ntuple(_ -> sqrt(T_i_code), 3),
    )

    T_e_code = to_code(us, :temperature, 20.0u"eV")
    ne0_code = to_code(us, :number_density, 1.0u"cm^-3")
    eta_code = 4.0 * π * 8.0e5 / (us.L0 * us.U0)

    solver_cfg = HybridSolverConfig(;
        use_rk4 = true,
        n_subcycle = 1,
        use_predictor_corrector = false,
        use_hall = true,
        eta_resistivity = eta_code,
        electron_temperature = T_e_code,
        electron_density0 = ne0_code,
        electron_gamma = 1.0,
        rho_min_ohm = 1.0e-6,
        use_upwind = true,
        upwind_limiter_theta = 2.0,
        upwind_whistler_coef = 0.0,
        upwind_fixed_speed = 0.0,
    )

    field_bc = FieldBCConfig(;
        lo = (BC_PERIODIC, BC_OUTFLOW, BC_PERIODIC),
        hi = (BC_PERIODIC, BC_OUTFLOW, BC_PERIODIC),
    )
    part_bc = ParticleBCConfig(;
        lo = (PBC_PERIODIC, PBC_OUTFLOW, PBC_PERIODIC),
        hi = (PBC_PERIODIC, PBC_OUTFLOW, PBC_PERIODIC),
    )

    sim = HybridSimulation(
        grid, [ion_cfg];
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
    dt = 0.02

    AMReX.amrex_init(false)
    try
        rank = Int(AMReX.parallel_myproc())
        nprocs = Int(AMReX.parallel_nprocs())
        nthreads = Threads.nthreads()

        # 1. Warmup run (compiles all kernels before timed run)
        if warmup > 0
            sim_w = build_sim(rank)
            for _ in 1:warmup
                step_hybrid!(sim_w, dt)
            end
            sim_w = nothing
            GC.gc()
        end

        # 2. Fresh benchmark run
        sim = build_sim(rank)
        n_boxes = count_boxes(sim.grid)
        np_init = Int(AMReX.total_number_of_particles(sim.species[1].pc))
        eb_init = calc_B_energy(sim.grid, sim.center_B)
        ee_init = calc_E_energy(sim.grid, sim.node_E)
        ek_init = sim.total_plasma_energy

        AMReX.parallel_barrier()
        startup_warmup_s = (time_ns() - _T_PROC_START) * 1.0e-9

        reset_timer!(sim)
        AMReX.parallel_barrier()
        t0 = time_ns()
        for _ in 1:nsteps
            step_hybrid!(sim, dt)
        end
        AMReX.parallel_barrier()
        t1 = time_ns()

        wall_s = (t1 - t0) * 1.0e-9
        np_final = Int(AMReX.total_number_of_particles(sim.species[1].pc))
        eb_final = calc_B_energy(sim.grid, sim.center_B)
        ee_final = calc_E_energy(sim.grid, sim.node_E)
        ek_final = sim.total_plasma_energy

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
                "BENCH_JSON: {\"solver\": \"hybrid\", \"code\": \"lingxiaopic\", \"nprocs\": %d, \"nthreads\": %d, \"n_boxes\": %d, \"nsteps\": %d, \"warmup\": %d, \"wall_s\": %.9f, \"startup_warmup_s\": %.9f, \"np_init\": %d, \"np_final\": %d, \"E_B_init\": %.10e, \"E_B_final\": %.10e, \"E_E_init\": %.10e, \"E_E_final\": %.10e, \"E_kin_init\": %.10e, \"E_kin_final\": %.10e, \"timers_s\": {%s}}\n",
                nprocs, nthreads, n_boxes, nsteps, warmup,
                wall_s, startup_warmup_s,
                np_init, np_final,
                eb_init, eb_final, ee_init, ee_final, ek_init, ek_final,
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

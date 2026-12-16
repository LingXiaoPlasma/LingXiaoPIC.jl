# Memory watermark and allocation profiler for 2D Fadeev reconnection in LingXiaoPIC.jl,
# matching PARAM.in.fadeev_hybrid (600 steps) and PARAM.in.fadeev_pic (200 steps).
# Usage:
#   mpiexec -n <nr> env -u LD_LIBRARY_PATH /usr/bin/time -f "RANK_TIME_MAXRSS_KB=%M" \
#       julia -t <nt> --project=benchmark/fleks_comparison \
#       benchmark/fleks_comparison/bench_memory_fadeev.jl --solver=hybrid --nsteps=600 --sample_every=50

using AMReX
using LingXiaoPIC
using Printf
using Random
using TimerOutputs
using Unitful

function parse_args(args)
    solver = "hybrid"
    nsteps = -1
    sample_every = 50
    do_reclaim = false
    for a in args
        if startswith(a, "--solver=")
            solver = lowercase(split(a, "=")[2])
        elseif startswith(a, "--nsteps=")
            nsteps = parse(Int, split(a, "=")[2])
        elseif startswith(a, "--sample_every=")
            sample_every = parse(Int, split(a, "=")[2])
        elseif a == "--reclaim"
            do_reclaim = true
        else
            error("Unknown argument: $a")
        end
    end
    solver in ("hybrid", "fullpic") || error("Unsupported --solver=$solver")
    if nsteps < 0
        nsteps = solver == "hybrid" ? 600 : 200
    end
    return solver, nsteps, sample_every, do_reclaim
end

function read_proc_status_mib()
    vmpeak = 0.0
    vmsize = 0.0
    vmhwm = 0.0
    vmrss = 0.0
    open("/proc/self/status", "r") do io
        for line in eachline(io)
            if startswith(line, "VmPeak:")
                vmpeak = parse(Float64, split(line)[2]) / 1024.0
            elseif startswith(line, "VmSize:")
                vmsize = parse(Float64, split(line)[2]) / 1024.0
            elseif startswith(line, "VmHWM:")
                vmhwm = parse(Float64, split(line)[2]) / 1024.0
            elseif startswith(line, "VmRSS:")
                vmrss = parse(Float64, split(line)[2]) / 1024.0
            end
        end
    end
    return (vmpeak = vmpeak, vmsize = vmsize, vmhwm = vmhwm, vmrss = vmrss)
end

function reduce_mem_stats(val::Float64)
    nprocs = Int(AMReX.parallel_nprocs())
    mn = Float64(AMReX.parallel_reduce_min_real(val))
    mx = Float64(AMReX.parallel_reduce_max_real(val))
    sm = Float64(AMReX.parallel_reduce_sum_real(val))
    return (min = mn, avg = sm / nprocs, max = mx, sum = sm)
end

function reduce_proc_snapshot()
    st = read_proc_status_mib()
    return (
        vmpeak = reduce_mem_stats(st.vmpeak),
        vmsize = reduce_mem_stats(st.vmsize),
        vmhwm = reduce_mem_stats(st.vmhwm),
        vmrss = reduce_mem_stats(st.vmrss),
    )
end

function build_hybrid_sim(rank::Int)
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

function build_fullpic_sim(rank::Int)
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

function run_benchmark(
        build_fn::BF,
        step_fn::SF,
        solver::String,
        step_key::String,
        dt::Float64,
        nsteps::Int,
        sample_every::Int,
        do_reclaim::Bool,
    ) where {BF, SF}
    AMReX.amrex_init(false)
    try
        rank = Int(AMReX.parallel_myproc())
        nprocs = Int(AMReX.parallel_nprocs())
        nthreads = Threads.nthreads()

        # 1. Baseline (runtime + packages + AMReX init, before building grid/sim)
        AMReX.parallel_barrier()
        snap_baseline = reduce_proc_snapshot()

        # 2. Build simulation & apply IC
        sim = build_fn(rank)
        AMReX.parallel_barrier()
        snap_post_init = reduce_proc_snapshot()
        GC.gc()
        gc_live_init = reduce_mem_stats(Float64(Base.gc_live_bytes()) / 1024.0^2)

        # 3. Step 1 (JIT-compiles only the active solver's step kernels)
        step_fn(sim, dt)
        if do_reclaim
            reclaim_memory!()
        end
        AMReX.parallel_barrier()
        snap_post_step1 = reduce_proc_snapshot()

        timeseries = NamedTuple{(:step, :rss_min, :rss_avg, :rss_max, :rss_sum, :hwm_max, :hwm_sum), NTuple{7, Float64}}[]
        push!(
            timeseries,
            (
                step = 0.0,
                rss_min = snap_post_init.vmrss.min,
                rss_avg = snap_post_init.vmrss.avg,
                rss_max = snap_post_init.vmrss.max,
                rss_sum = snap_post_init.vmrss.sum,
                hwm_max = snap_post_init.vmhwm.max,
                hwm_sum = snap_post_init.vmhwm.sum,
            ),
        )
        push!(
            timeseries,
            (
                step = 1.0,
                rss_min = snap_post_step1.vmrss.min,
                rss_avg = snap_post_step1.vmrss.avg,
                rss_max = snap_post_step1.vmrss.max,
                rss_sum = snap_post_step1.vmrss.sum,
                hwm_max = snap_post_step1.vmhwm.max,
                hwm_sum = snap_post_step1.vmhwm.sum,
            ),
        )

        # 4. Steady-state loop (steps 2..nsteps)
        reset_timer!(sim)
        gc_before = Base.gc_num()
        AMReX.parallel_barrier()
        t0 = time_ns()

        loop_peak_rss_max = snap_post_step1.vmrss.max
        loop_peak_rss_sum = snap_post_step1.vmrss.sum

        for step in 2:nsteps
            step_fn(sim, dt)
            if (sample_every > 0 && step % sample_every == 0) || step == nsteps
                snap = reduce_proc_snapshot()
                loop_peak_rss_max = max(loop_peak_rss_max, snap.vmrss.max)
                loop_peak_rss_sum = max(loop_peak_rss_sum, snap.vmrss.sum)
                push!(
                    timeseries,
                    (
                        step = Float64(step),
                        rss_min = snap.vmrss.min,
                        rss_avg = snap.vmrss.avg,
                        rss_max = snap.vmrss.max,
                        rss_sum = snap.vmrss.sum,
                        hwm_max = snap.vmhwm.max,
                        hwm_sum = snap.vmhwm.sum,
                    ),
                )
            end
        end
        AMReX.parallel_barrier()
        t1 = time_ns()
        gc_after = Base.gc_num()
        steady_wall_s = (t1 - t0) * 1.0e-9

        # 5. End checkpoints (pre-GC and post-GC)
        snap_end_pre_gc = reduce_proc_snapshot()
        if do_reclaim
            reclaim_memory!()
        else
            GC.gc()
        end
        AMReX.parallel_barrier()
        snap_end_post_gc = reduce_proc_snapshot()
        gc_live_end = reduce_mem_stats(Float64(Base.gc_live_bytes()) / 1024.0^2)

        # 6. Allocation & GC telemetry over steps 2..nsteps
        gdiff = Base.GC_Diff(gc_after, gc_before)
        gc_pause_ms = reduce_mem_stats(Float64(gdiff.total_time) * 1.0e-6)
        gc_cycles = reduce_mem_stats(Float64(gdiff.pause))
        gc_major = reduce_mem_stats(Float64(gdiff.full_sweep))
        gc_alloc_mib = reduce_mem_stats(Float64(gdiff.allocd) / 1024.0^2)

        tdict = TimerOutputs.todict(sim.timer)
        inner = get(tdict, "inner_timers", Dict{String, Any}())
        step_node = get(inner, step_key, Dict{String, Any}())
        step_alloc_bytes = Float64(get(step_node, "total_allocated_bytes", 0))
        steady_alloc_mib = reduce_mem_stats(step_alloc_bytes / 1024.0^2)

        np_final = sum(sp -> Int(AMReX.total_number_of_particles(sp.pc)), sim.species)

        if rank == 0
            ts_json = join(
                [
                    @sprintf(
                        "{\"step\": %d, \"rss_min_mib\": %.4f, \"rss_avg_mib\": %.4f, \"rss_max_mib\": %.4f, \"rss_sum_mib\": %.4f, \"hwm_max_mib\": %.4f, \"hwm_sum_mib\": %.4f}",
                        Int(t.step), t.rss_min, t.rss_avg, t.rss_max, t.rss_sum, t.hwm_max, t.hwm_sum
                    )
                    for t in timeseries
                ],
                ", ",
            )
            @printf(
                "MEM_JSON: {\"solver\": \"%s\", \"code\": \"lingxiaopic\", \"nprocs\": %d, \"nthreads\": %d, \"nsteps\": %d, \"np_final\": %d, \"steady_wall_s\": %.6f, \"baseline_rss_max_mib\": %.4f, \"baseline_rss_sum_mib\": %.4f, \"post_init_rss_max_mib\": %.4f, \"post_init_rss_sum_mib\": %.4f, \"post_step1_rss_max_mib\": %.4f, \"post_step1_rss_sum_mib\": %.4f, \"loop_peak_rss_max_mib\": %.4f, \"loop_peak_rss_sum_mib\": %.4f, \"end_pre_gc_rss_max_mib\": %.4f, \"end_pre_gc_rss_sum_mib\": %.4f, \"end_post_gc_rss_max_mib\": %.4f, \"end_post_gc_rss_sum_mib\": %.4f, \"vmhwm_max_mib\": %.4f, \"vmhwm_sum_mib\": %.4f, \"vmpeak_max_mib\": %.4f, \"vmpeak_sum_mib\": %.4f, \"gc_live_init_max_mib\": %.4f, \"gc_live_init_sum_mib\": %.4f, \"gc_live_end_max_mib\": %.4f, \"gc_live_end_sum_mib\": %.4f, \"steady_step_alloc_max_mib\": %.4f, \"steady_step_alloc_sum_mib\": %.4f, \"gc_alloc_max_mib\": %.4f, \"gc_pause_max_ms\": %.4f, \"gc_cycles_max\": %.1f, \"gc_major_max\": %.1f, \"timeseries\": [%s]}\n",
                solver, nprocs, nthreads, nsteps, np_final, steady_wall_s,
                snap_baseline.vmrss.max, snap_baseline.vmrss.sum,
                snap_post_init.vmrss.max, snap_post_init.vmrss.sum,
                snap_post_step1.vmrss.max, snap_post_step1.vmrss.sum,
                loop_peak_rss_max, loop_peak_rss_sum,
                snap_end_pre_gc.vmrss.max, snap_end_pre_gc.vmrss.sum,
                snap_end_post_gc.vmrss.max, snap_end_post_gc.vmrss.sum,
                snap_end_post_gc.vmhwm.max, snap_end_post_gc.vmhwm.sum,
                snap_end_post_gc.vmpeak.max, snap_end_post_gc.vmpeak.sum,
                gc_live_init.max, gc_live_init.sum,
                gc_live_end.max, gc_live_end.sum,
                steady_alloc_mib.max, steady_alloc_mib.sum,
                gc_alloc_mib.max, gc_pause_ms.max, gc_cycles.max, gc_major.max,
                ts_json,
            )
        end
    finally
        GC.gc()
        AMReX.amrex_finalize()
    end
    return nothing
end

let (solver, nsteps, sample_every, do_reclaim) = parse_args(ARGS)
    if solver == "hybrid"
        run_benchmark(build_hybrid_sim, step_hybrid!, solver, "step_hybrid!", 0.02, nsteps, sample_every, do_reclaim)
    else
        run_benchmark(build_fullpic_sim, step_implicit_pic!, solver, "step_implicit_pic!", 0.005, nsteps, sample_every, do_reclaim)
    end
end

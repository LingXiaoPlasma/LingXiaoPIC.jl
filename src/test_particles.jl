# Test Particle Tracker (Non-Relativistic & Relativistic Boris Pusher, Trajectory History & Drift Diagnostics)
# Matching FLEKS TestParticles.cpp

"""
    TestParticleState

Single-point trajectory snapshot `(t, x, y, z, ux, uy, uz, mu)` recorded by `TestParticleTracker`.
"""
struct TestParticleState
    t::Float64
    x::Float64
    y::Float64
    z::Float64
    ux::Float64
    uy::Float64
    uz::Float64
    mu::Float64
end

"""
    TestParticleTracker(grid::PICGrid; charge=1.0, mass=1.0, relativistic=false, pbc=ParticleBCConfig(), record_history=true)

Test particle tracer advancing ensembles of charged particles in prescribed analytical or
interpolated `MultiFab` electromagnetic fields using non-relativistic or relativistic Boris pushers.
"""
mutable struct TestParticleTracker <: AbstractTimedObject
    grid::PICGrid
    charge::Float64
    mass::Float64
    qom::Float64
    relativistic::Bool
    pbc::ParticleBCConfig
    pc::AMReX.JlParticleContainerAllocated
    next_id::Int64
    record_history::Bool
    trajectories::Dict{Int64, Vector{TestParticleState}}
    time::Float64
    step::Int
    timer::TimerOutput
end

function TestParticleTracker(
        grid::PICGrid;
        charge::Float64 = 1.0,
        mass::Float64 = 1.0,
        relativistic::Bool = false,
        pbc::ParticleBCConfig = ParticleBCConfig(),
        record_history::Bool = true
    )
    pc = AMReX.ParticleContainer(grid.amr; n_real = 4, n_int = 1)
    qom = charge / mass
    return TestParticleTracker(
        grid, charge, mass, qom, relativistic, pbc, pc,
        Int64(1), record_history, Dict{Int64, Vector{TestParticleState}}(),
        0.0, 0, TimerOutput("LingXiaoPIC TestParticles")
    )
end

"""
    add_test_particles!(tracker::TestParticleTracker, positions::Vector{NTuple{3, Float64}},
                        velocities::Vector{NTuple{3, Float64}}; weights=nothing)

Insert test particles at explicit `(x, y, z)` positions and `(ux, uy, uz)` velocities on level 0,
and redistribute them across the AMR grid hierarchy.
"""
function add_test_particles!(
        tracker::TestParticleTracker,
        positions::Vector{NTuple{3, Float64}},
        velocities::Vector{NTuple{3, Float64}};
        weights::Union{Nothing, Vector{Float64}} = nothing
    )
    n_add = length(positions)
    @assert length(velocities) == n_add "positions and velocities must have the same length"
    if n_add == 0
        return Int64[]
    end

    my_rank = Int(AMReX.mpi_rank())
    lev = 0
    gidx = 0
    tidx = 0
    AMReX.ensure_tile!(tracker.pc, Int32(lev), Int32(gidx), Int32(tidx))
    old_np = Int(AMReX.tile_num_particles(tracker.pc, Int32(lev), Int32(gidx), Int32(tidx)))
    AMReX.resize_tile!(tracker.pc, Int32(lev), Int32(gidx), Int32(tidx), old_np + n_add)

    idv = AMReX.tile_idcpu_vec(tracker.pc, lev, gidx, tidx)
    pxv, pyv, pzv = AMReX.tile_pos_vecs(tracker.pc, lev, gidx, tidx)
    qpv = AMReX.tile_real_vec(tracker.pc, lev, gidx, tidx, iqp_)
    upv = AMReX.tile_real_vec(tracker.pc, lev, gidx, tidx, iup_)
    vpv = AMReX.tile_real_vec(tracker.pc, lev, gidx, tidx, ivp_)
    wpv = AMReX.tile_real_vec(tracker.pc, lev, gidx, tidx, iwp_)
    supv = AMReX.tile_int_vec(tracker.pc, lev, gidx, tidx, isupID_)

    added_ids = Vector{Int64}(undef, n_add)
    for k in 1:n_add
        dst = old_np + k
        pid = tracker.next_id
        tracker.next_id += 1
        added_ids[k] = pid

        idv[dst] = AMReX.pack_idcpu(pid, my_rank)
        pxv[dst] = positions[k][1]
        pyv[dst] = positions[k][2]
        pzv[dst] = tracker.grid.is_fake_2d ? 0.0 : positions[k][3]
        qpv[dst] = weights === nothing ? 1.0 : weights[k]
        upv[dst] = velocities[k][1]
        vpv[dst] = velocities[k][2]
        wpv[dst] = velocities[k][3]
        supv[dst] = Int32(1)

        if tracker.record_history
            tracker.trajectories[pid] = [
                TestParticleState(
                    tracker.time,
                    positions[k][1], positions[k][2], positions[k][3],
                    velocities[k][1], velocities[k][2], velocities[k][3],
                    0.0
                ),
            ]
        end
    end

    AMReX.redistribute!(tracker.pc)
    return added_ids
end

"""
    calc_magnetic_moment(mass::Float64, ux::Float64, uy::Float64, uz::Float64,
                         bx::Float64, by::Float64, bz::Float64; relativistic::Bool=false) -> Float64

Compute the first adiabatic invariant `μ = m v_⊥² / (2 B)` (or `γ² m v_⊥² / (2 B)` when `relativistic=true`).
"""
@inline function calc_magnetic_moment(
        mass::Float64,
        ux::Float64, uy::Float64, uz::Float64,
        bx::Float64, by::Float64, bz::Float64;
        relativistic::Bool = false
    )::Float64
    b2 = bx * bx + by * by + bz * bz
    if b2 <= 1.0e-30
        return 0.0
    end
    b_abs = sqrt(b2)
    v2 = ux * ux + uy * uy + uz * uz
    v_par = (ux * bx + uy * by + uz * bz) / b_abs
    v_perp2 = max(0.0, v2 - v_par * v_par)
    gamma2 = relativistic ? (1.0 / max(1.0e-20, 1.0 - v2)) : 1.0
    return 0.5 * mass * gamma2 * v_perp2 / b_abs
end

"""
    calc_guiding_center_drifts(charge::Float64, mass::Float64,
                               ux::Float64, uy::Float64, uz::Float64,
                               E::NTuple{3, Float64}, B::NTuple{3, Float64},
                               grad_B::NTuple{3, Float64})

Compute analytical guiding-center drift velocities `(v_ExB, v_gradB)`:
- `v_ExB = (E × B) / B²`
- `v_gradB = (m v_⊥² / (2 q B³)) (B × ∇|B|)`
"""
@inline function calc_guiding_center_drifts(
        charge::Float64, mass::Float64,
        ux::Float64, uy::Float64, uz::Float64,
        E::NTuple{3, Float64}, B::NTuple{3, Float64},
        grad_B::NTuple{3, Float64}
    )
    bx, by, bz = B
    ex, ey, ez = E
    gbx, gby, gbz = grad_B
    b2 = bx * bx + by * by + bz * bz
    if b2 <= 1.0e-30
        return ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    end
    inv_b2 = 1.0 / b2
    b_abs = sqrt(b2)

    v_ExB = (
        (ey * bz - ez * by) * inv_b2,
        (ez * bx - ex * bz) * inv_b2,
        (ex * by - ey * bx) * inv_b2,
    )

    v2 = ux * ux + uy * uy + uz * uz
    v_par = (ux * bx + uy * by + uz * bz) / b_abs
    v_perp2 = max(0.0, v2 - v_par * v_par)
    factor = 0.5 * mass * v_perp2 / (charge * b2 * b_abs)

    v_gradB = (
        factor * (by * gbz - bz * gby),
        factor * (bz * gbx - bx * gbz),
        factor * (bx * gby - by * gbx),
    )
    return (v_ExB, v_gradB)
end

"""
    step_test_particles!(tracker::TestParticleTracker, dt::Float64;
                         node_E=nothing, node_B=nothing,
                         E_fn=nothing, B_fn=nothing)

Advance all test particles in `tracker` by `dt` using either grid-interpolated fields `(node_E, node_B)`,
analytical field functions `(E_fn(x, y, z, t), B_fn(x, y, z, t))`, or the sum of both.
"""
function step_test_particles!(
        tracker::TestParticleTracker, dt::Float64;
        node_E::Union{Nothing, AbstractVector{<:AMReX.JlMultiFab}} = nothing,
        node_B::Union{Nothing, AbstractVector{<:AMReX.JlMultiFab}} = nothing,
        E_fn::FE = nothing,
        B_fn::FB = nothing
    ) where {FE, FB}
    @timeit tracker.timer "step_test_particles!" begin
        grid = tracker.grid
        nlev = n_levels(grid)
        qdto2mc = tracker.qom * 0.5 * dt
        is_per = grid.config.is_periodic
        use_body = grid.config.use_body
        bcenter = grid.config.body_center
        brad2 = grid.config.body_radius^2
        t_eval = tracker.time + 0.5 * dt
        t_new = tracker.time + dt

        for lev in 0:(nlev - 1)
            plo = prob_lo(grid, lev)
            phi = prob_hi(grid, lev)
            inv_dx = inv_cell_size(grid, lev)
            cs = grid.cell_status[lev + 1]

            AMReX.each_fab(cs) do mfi, vbx, _
                gidx = Int(AMReX.grid_index(mfi))
                tidx = Int(AMReX.local_tile_index(mfi))
                np = Int(AMReX.tile_num_particles(tracker.pc, Int32(lev), Int32(gidx), Int32(tidx)))
                if np == 0
                    return
                end

                E_arr = node_E !== nothing ? AMReX.array4(node_E[lev + 1], mfi) : nothing
                B_arr = node_B !== nothing ? AMReX.array4(node_B[lev + 1], mfi) : nothing

                idv = AMReX.tile_idcpu_vec(tracker.pc, lev, gidx, tidx)
                pxv, pyv, pzv = AMReX.tile_pos_vecs(tracker.pc, lev, gidx, tidx)
                upv = AMReX.tile_real_vec(tracker.pc, lev, gidx, tidx, iup_)
                vpv = AMReX.tile_real_vec(tracker.pc, lev, gidx, tidx, ivp_)
                wpv = AMReX.tile_real_vec(tracker.pc, lev, gidx, tidx, iwp_)

                @inbounds for p in 1:np
                    if !AMReX.is_valid_idcpu(idv[p])
                        continue
                    end
                    xp = pxv[p]
                    yp = pyv[p]
                    zp = pzv[p]
                    ux = upv[p]
                    uy = vpv[p]
                    uz = wpv[p]

                    ex, ey, ez = 0.0, 0.0, 0.0
                    bx, by, bz = 0.0, 0.0, 0.0

                    if E_arr !== nothing || B_arr !== nothing
                        (i0, j0, k0), _, weights = find_node_interpolation_cic(
                            xp, yp, grid.is_fake_2d ? 0.0 : zp, plo, inv_dx, grid.is_fake_2d
                        )
                        if E_arr !== nothing
                            gex, gey, gez = interpolate_node_vector_cic(E_arr, i0, j0, k0, weights, grid.is_fake_2d)
                            ex += gex
                            ey += gey
                            ez += gez
                        end
                        if B_arr !== nothing
                            gbx, gby, gbz = interpolate_node_vector_cic(B_arr, i0, j0, k0, weights, grid.is_fake_2d)
                            bx += gbx
                            by += gby
                            bz += gbz
                        end
                    end

                    if E_fn !== nothing
                        aex, aey, aez = E_fn(xp, yp, zp, t_eval)
                        ex += aex
                        ey += aey
                        ez += aez
                    end
                    if B_fn !== nothing
                        abx, aby, abz = B_fn(xp, yp, zp, t_eval)
                        bx += abx
                        by += aby
                        bz += abz
                    end

                    if tracker.relativistic
                        unp1, vnp1, wnp1 = boris_push_relativistic(
                            ux, uy, uz, ex, ey, ez, bx, by, bz, qdto2mc
                        )
                    else
                        unp1, vnp1, wnp1 = boris_push_nonrelativistic(
                            ux, uy, uz, ex, ey, ez, bx, by, bz, qdto2mc
                        )
                    end

                    x_new = xp + unp1 * dt
                    y_new = yp + vnp1 * dt
                    z_new = grid.is_fake_2d ? 0.0 : (zp + wnp1 * dt)

                    upv[p] = unp1
                    vpv[p] = vnp1
                    wpv[p] = wnp1
                    pxv[p] = x_new
                    pyv[p] = y_new
                    pzv[p] = z_new

                    if use_body
                        zb = grid.is_fake_2d ? bcenter[3] : z_new
                        if (x_new - bcenter[1])^2 + (y_new - bcenter[2])^2 + (zb - bcenter[3])^2 < brad2
                            idv[p] = AMReX.make_invalid_idcpu(idv[p])
                            continue
                        end
                    end

                    apply_particle_domain_bc!(
                        pxv, pyv, pzv, upv, vpv, wpv, idv, p,
                        plo, phi, is_per, tracker.pbc, grid.is_fake_2d
                    )

                    if tracker.record_history && AMReX.is_valid_idcpu(idv[p])
                        pid = AMReX.unpack_id(idv[p])
                        mu = calc_magnetic_moment(
                            tracker.mass, unp1, vnp1, wnp1, bx, by, bz;
                            relativistic = tracker.relativistic
                        )
                        hist = get!(tracker.trajectories, pid, TestParticleState[])
                        push!(hist, TestParticleState(t_new, pxv[p], pyv[p], pzv[p], upv[p], vpv[p], wpv[p], mu))
                    end
                end
            end
        end

        AMReX.redistribute!(tracker.pc)
        tracker.time = t_new
        tracker.step += 1
    end
    return nothing
end

"""
    init_test_particles_from_pic!(tracker::TestParticleTracker, sp::PicParticles, grid::PICGrid;
                                  region=nothing, stride=1, max_particles=typemax(Int)) -> Vector{Int64}

Seed `tracker` directly from active macro-particles in `sp` (mirrors `#TPINITFROMPIC` / `#TPREGION`).
Optional `region::AbstractGeoShape` filters positions, `stride` subsamples every `stride`-th
matching particle, and `max_particles` caps the total inserted count.
"""
function init_test_particles_from_pic!(
        tracker::TestParticleTracker, sp::PicParticles, grid::PICGrid;
        region::Union{Nothing, AbstractGeoShape} = nothing,
        stride::Int = 1,
        max_particles::Int = typemax(Int)
    )::Vector{Int64}
    stride >= 1 || throw(ArgumentError("stride must be >= 1"))
    positions = NTuple{3, Float64}[]
    velocities = NTuple{3, Float64}[]
    weights = Float64[]
    seen = 0

    for lev in 0:(n_levels(grid) - 1)
        AMReX.each_fab(grid.cell_status[lev + 1]) do mfi, vbx, _
            gidx = Int(AMReX.grid_index(mfi))
            tidx = Int(AMReX.local_tile_index(mfi))
            np = Int(AMReX.tile_num_particles(sp.pc, Int32(lev), Int32(gidx), Int32(tidx)))
            np == 0 && return
            idv = AMReX.tile_idcpu_vec(sp.pc, lev, gidx, tidx)
            pxv, pyv, pzv = AMReX.tile_pos_vecs(sp.pc, lev, gidx, tidx)
            qpv = AMReX.tile_real_vec(sp.pc, lev, gidx, tidx, iqp_)
            upv = AMReX.tile_real_vec(sp.pc, lev, gidx, tidx, iup_)
            vpv = AMReX.tile_real_vec(sp.pc, lev, gidx, tidx, ivp_)
            wpv = AMReX.tile_real_vec(sp.pc, lev, gidx, tidx, iwp_)
            for p in 1:np
                length(positions) >= max_particles && return
                AMReX.is_valid_idcpu(idv[p]) || continue
                x, y, z = pxv[p], pyv[p], pzv[p]
                if region !== nothing && !contains_point(region, x, y, z)
                    continue
                end
                seen += 1
                if (seen - 1) % stride == 0
                    push!(positions, (x, y, z))
                    push!(velocities, (upv[p], vpv[p], wpv[p]))
                    push!(weights, qpv[p])
                end
            end
        end
    end

    return add_test_particles!(tracker, positions, velocities; weights = weights)
end

"""
    save_test_particles(tracker::TestParticleTracker, filepath::AbstractString) -> String

Save `tracker` trajectories and metadata (`time`, `step`, `charge`, `mass`, `relativistic`)
to a plain-text CSV file (mirrors `#TPSAVE` / `#TPRESTART`).
"""
function save_test_particles(tracker::TestParticleTracker, filepath::AbstractString)::String
    p = String(filepath)
    if AMReX.mpi_rank() == 0
        mkpath(dirname(abspath(p)))
        open(p, "w") do io
            println(io, "# time=$(repr(tracker.time)) step=$(tracker.step) charge=$(repr(tracker.charge)) mass=$(repr(tracker.mass)) relativistic=$(tracker.relativistic)")
            println(io, "id,t,x,y,z,ux,uy,uz,mu")
            for pid in sort!(collect(keys(tracker.trajectories)))
                for st in tracker.trajectories[pid]
                    @printf(
                        io, "%d,%.15e,%.15e,%.15e,%.15e,%.15e,%.15e,%.15e,%.15e\n",
                        pid, st.t, st.x, st.y, st.z, st.ux, st.uy, st.uz, st.mu
                    )
                end
            end
        end
    end
    return p
end

"""
    load_test_particles!(tracker::TestParticleTracker, filepath::AbstractString) -> tracker

Load test-particle trajectories saved by [`save_test_particles`](@ref) and re-insert each
particle's latest state into `tracker.pc`.
"""
function load_test_particles!(tracker::TestParticleTracker, filepath::AbstractString)
    isfile(filepath) || throw(ArgumentError("Test particle file not found: $filepath"))
    empty!(tracker.trajectories)
    for line in eachline(filepath)
        s = strip(line)
        isempty(s) && continue
        if startswith(s, "#")
            for tok in split(s[2:end])
                kv = split(tok, '='; limit = 2)
                length(kv) == 2 || continue
                if kv[1] == "time"
                    tracker.time = parse(Float64, kv[2])
                elseif kv[1] == "step"
                    tracker.step = parse(Int, kv[2])
                end
            end
            continue
        end
        startswith(s, "id,") && continue
        parts = split(s, ',')
        length(parts) == 9 || continue
        pid = parse(Int64, parts[1])
        st = TestParticleState(
            parse(Float64, parts[2]),
            parse(Float64, parts[3]), parse(Float64, parts[4]), parse(Float64, parts[5]),
            parse(Float64, parts[6]), parse(Float64, parts[7]), parse(Float64, parts[8]),
            parse(Float64, parts[9])
        )
        push!(get!(Vector{TestParticleState}, tracker.trajectories, pid), st)
    end

    pids = sort!(collect(keys(tracker.trajectories)))
    if !isempty(pids)
        positions = NTuple{3, Float64}[]
        velocities = NTuple{3, Float64}[]
        for pid in pids
            st = tracker.trajectories[pid][end]
            push!(positions, (st.x, st.y, st.z))
            push!(velocities, (st.ux, st.uy, st.uz))
        end
        old_rec = tracker.record_history
        tracker.record_history = false
        tracker.next_id = maximum(pids) + 1
        add_test_particles!(tracker, positions, velocities)
        tracker.record_history = old_rec
    end
    return tracker
end

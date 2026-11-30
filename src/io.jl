# Simulation I/O, Diagnostics, Event Scheduling & Checkpoint/Restart
# Supports native AMReX plotfiles (and HDF5), SWMF .out IDL binary files
# (compatible with Batsrus.jl / flekspy), VisMF + ParticleContainer checkpoints,
# and time-series diagnostic log files.

const AbstractSimulation = Union{HybridSimulation, ImplicitPICSimulation, ExplicitPICSimulation}

# ---------------------------------------------------------------------------
# Event Scheduling (mirrors C++ EventCtr / TimeCtr)
# ---------------------------------------------------------------------------

"""
    EventSchedule(; dn=-1, dt=-1.0)

Periodic trigger controlling plotfile, checkpoint, or diagnostic log cadence by step interval
`dn > 0` and/or simulation-time interval `dt > 0`.
"""
mutable struct EventSchedule
    dn::Int
    dt::Float64
    last_step::Int
    next_step::Int
    last_time::Float64
    next_time::Float64
    count::Int
end

function EventSchedule(; dn::Int = -1, dt::Float64 = -1.0)
    return EventSchedule(dn, dt, -1, dn > 0 ? 0 : typemax(Int), -Inf, dt > 0.0 ? 0.0 : Inf, 0)
end

"""
    is_time_to!(sched::EventSchedule, step::Int, time::Float64; force=false) -> Bool

Return `true` if `sched` triggers at `(step, time)` (or if `force == true`), advancing the
internal next-trigger thresholds.
"""
function is_time_to!(sched::EventSchedule, step::Int, time::Float64; force::Bool = false)::Bool
    triggered = force
    if !triggered && sched.dn > 0 && step >= sched.next_step
        triggered = true
    end
    if !triggered && sched.dt > 0.0 && time >= sched.next_time - 1.0e-12 * max(1.0, abs(sched.dt))
        triggered = true
    end
    if triggered
        sched.last_step = step
        sched.last_time = time
        sched.count += 1
        if sched.dn > 0
            sched.next_step = ((step ÷ sched.dn) + 1) * sched.dn
        end
        if sched.dt > 0.0
            k = floor(Int, (time + 1.0e-12 * sched.dt) / sched.dt) + 1
            sched.next_time = k * sched.dt
        end
    end
    return triggered
end

"""
    next_event_time(sched::EventSchedule) -> Float64

Return the next scheduled simulation time (`Inf` if time-based triggering is inactive).
"""
@inline next_event_time(sched::EventSchedule)::Float64 = sched.dt > 0.0 ? sched.next_time : Inf

# ---------------------------------------------------------------------------
# Plot Variable Expansion & Cell-Centered Packing
# ---------------------------------------------------------------------------

"""
    PlotSpec(; prefix="plt", format=:amrex, vars=["{fluid}"], real4=true,
               include_particles=false, lev=0, plot_min=nothing, plot_max=nothing,
               headline="LingXiaoPIC.jl output")

Specification for a simulation output stream (`format ∈ (:amrex, :amrex_hdf5, :idl_out)`).
"""
Base.@kwdef struct PlotSpec
    prefix::String = "plt"
    format::Symbol = :amrex
    vars::Vector{String} = ["{fluid}"]
    real4::Bool = true
    include_particles::Bool = false
    lev::Int = 0
    plot_min::Union{Nothing, NTuple{3, Float64}} = nothing
    plot_max::Union{Nothing, NTuple{3, Float64}} = nothing
    headline::String = "LingXiaoPIC.jl output"
end

"""
    expand_plot_vars(vars::AbstractVector{<:AbstractString}, sim::AbstractSimulation) -> Vector{String}

Expand `{fluid}` and `{all}` macro variable groups matching FLEKS `PlotWriter::expand_variables`.
"""
function expand_plot_vars(vars::AbstractVector{<:AbstractString}, sim::AbstractSimulation)::Vector{String}
    nspec = length(sim.species)
    out = String[]
    for raw in vars
        v = strip(String(raw))
        if v == "{fluid}"
            append!(out, ["Bx", "By", "Bz", "Ex", "Ey", "Ez"])
            if sim isa HybridSimulation && nspec > 1
                append!(out, ["rho", "ux", "uy", "uz", "p"])
            end
            for s in 0:(nspec - 1)
                for base in ("rhoS", "uxS", "uyS", "uzS", "pS", "pXXS", "pYYS", "pZZS", "pXYS", "pXZS", "pYZS")
                    push!(out, base * string(s))
                end
            end
        elseif v == "{all}"
            append!(out, ["Bx", "By", "Bz", "Ex", "Ey", "Ez", "Jx", "Jy", "Jz"])
            if sim isa HybridSimulation
                push!(out, "Pe")
            end
            for s in 0:(nspec - 1)
                for base in ("rhoS", "uxS", "uyS", "uzS", "pS", "pXXS", "pYYS", "pZZS", "pXYS", "pXZS", "pYZS", "numS")
                    push!(out, base * string(s))
                end
            end
        else
            push!(out, v)
        end
    end
    return out
end

function _parse_species_var(v::String)
    # Match "<prefix>S<idx>" where idx is 0-based species index (matching C++ FLEKS)
    idx_S = findlast('S', v)
    if idx_S !== nothing && idx_S < lastindex(v)
        tail = v[nextind(v, idx_S):end]
        sp_idx = tryparse(Int, tail)
        if sp_idx !== nothing && sp_idx >= 0
            return (v[1:prevind(v, idx_S)], sp_idx + 1)
        end
    end
    return (v, 0)
end

function _sim_node_J(sim::AbstractSimulation)
    if sim isa HybridSimulation
        return sim.node_J
    elseif sim isa ImplicitPICSimulation
        return sim.node_J_tot
    else
        return sim.node_J
    end
end

function _pack_plot_multifabs(sim::AbstractSimulation, varnames::Vector{String})
    grid = sim.grid
    nlev = n_levels(grid)
    nvar = length(varnames)
    is_fake_2d = grid.is_fake_2d
    nspec = length(sim.species)
    itot = nspec + 1

    # Ensure moments are up-to-date before packing
    if sim isa HybridSimulation
        sum_all_species_moments!(sim)
    elseif sim isa ImplicitPICSimulation
        sum_implicit_species_moments!(sim)
    else
        sum_explicit_species_moments!(sim)
    end

    node_J = _sim_node_J(sim)
    out_mfs = Vector{AMReX.JlMultiFabAllocated}(undef, nlev)

    for lev in 0:(nlev - 1)
        mf = allocate_cell_mf(grid, lev, nvar, 0; init_val = 0.0)
        cB = sim.center_B[lev + 1]
        nE = sim.node_E[lev + 1]
        nJ = node_J[lev + 1]
        inv_dx = inv_cell_size(grid, lev)

        # Temporary cell-centered buffers for nodal fields
        cE = allocate_cell_mf(grid, lev, 3, 0)
        average_node_to_center!(nE, cE; is_fake_2d = is_fake_2d)

        need_J = any(v -> v in ("Jx", "Jy", "Jz"), varnames)
        cJ = need_J ? allocate_cell_mf(grid, lev, 3, 0) : nothing
        if need_J
            average_node_to_center!(nJ, cJ; is_fake_2d = is_fake_2d)
        end

        need_divB = any(v -> v == "divB", varnames)
        cDivB = need_divB ? allocate_cell_mf(grid, lev, 1, 0) : nothing
        if need_divB
            div_center_to_center!(cB, cDivB, inv_dx; is_fake_2d = is_fake_2d)
        end

        need_divE = any(v -> v == "divE", varnames)
        cDivE = need_divE ? allocate_cell_mf(grid, lev, 1, 0) : nothing
        if need_divE
            div_node_to_center!(nE, cDivE, inv_dx; is_fake_2d = is_fake_2d)
        end

        # Pre-average any requested species/total moment MultiFabs to cell centers
        cMom_cache = Dict{Int, AMReX.JlMultiFabAllocated}()
        for v in varnames
            base, sp1 = _parse_species_var(v)
            if sp1 >= 1 && sp1 <= nspec && !haskey(cMom_cache, sp1)
                cm = allocate_cell_mf(grid, lev, nMoments, 0)
                average_node_to_center!(sim.node_plasma[sp1][lev + 1], cm; is_fake_2d = is_fake_2d)
                cMom_cache[sp1] = cm
            elseif v in ("rho", "ux", "uy", "uz", "p") && !haskey(cMom_cache, itot)
                cm = allocate_cell_mf(grid, lev, nMoments, 0)
                average_node_to_center!(sim.node_plasma[itot][lev + 1], cm; is_fake_2d = is_fake_2d)
                cMom_cache[itot] = cm
            end
        end

        AMReX.each_fab(mf) do mfi, vbx, arr_out
            arr_B = AMReX.array4(cB, mfi)
            arr_E = AMReX.array4(cE, mfi)
            arr_J = need_J ? AMReX.array4(cJ, mfi) : nothing
            arr_divB = need_divB ? AMReX.array4(cDivB, mfi) : nothing
            arr_divE = need_divE ? AMReX.array4(cDivE, mfi) : nothing
            arr_Pe = (sim isa HybridSimulation) ? AMReX.array4(sim.center_Pe[lev + 1], mfi) : nothing
            arr_B0 = (sim.b0 !== nothing) ? AMReX.array4(sim.b0.center_B0[lev + 1], mfi) : nothing
            rx, ry, rz = AMReX.bounds(vbx)

            for (iv, v) in enumerate(varnames)
                if v == "Bx"
                    @inbounds for k in rz, j in ry, i in rx
                        arr_out[i, j, k, iv] = arr_B[i, j, k, 1] + (arr_B0 === nothing ? 0.0 : arr_B0[i, j, k, 1])
                    end
                elseif v == "By"
                    @inbounds for k in rz, j in ry, i in rx
                        arr_out[i, j, k, iv] = arr_B[i, j, k, 2] + (arr_B0 === nothing ? 0.0 : arr_B0[i, j, k, 2])
                    end
                elseif v == "Bz"
                    @inbounds for k in rz, j in ry, i in rx
                        arr_out[i, j, k, iv] = arr_B[i, j, k, 3] + (arr_B0 === nothing ? 0.0 : arr_B0[i, j, k, 3])
                    end
                elseif v == "B1x"
                    @inbounds for k in rz, j in ry, i in rx
                        arr_out[i, j, k, iv] = arr_B[i, j, k, 1]
                    end
                elseif v == "B1y"
                    @inbounds for k in rz, j in ry, i in rx
                        arr_out[i, j, k, iv] = arr_B[i, j, k, 2]
                    end
                elseif v == "B1z"
                    @inbounds for k in rz, j in ry, i in rx
                        arr_out[i, j, k, iv] = arr_B[i, j, k, 3]
                    end
                elseif v == "Ex"
                    @inbounds for k in rz, j in ry, i in rx
                        arr_out[i, j, k, iv] = arr_E[i, j, k, 1]
                    end
                elseif v == "Ey"
                    @inbounds for k in rz, j in ry, i in rx
                        arr_out[i, j, k, iv] = arr_E[i, j, k, 2]
                    end
                elseif v == "Ez"
                    @inbounds for k in rz, j in ry, i in rx
                        arr_out[i, j, k, iv] = arr_E[i, j, k, 3]
                    end
                elseif v == "Jx" && arr_J !== nothing
                    @inbounds for k in rz, j in ry, i in rx
                        arr_out[i, j, k, iv] = arr_J[i, j, k, 1]
                    end
                elseif v == "Jy" && arr_J !== nothing
                    @inbounds for k in rz, j in ry, i in rx
                        arr_out[i, j, k, iv] = arr_J[i, j, k, 2]
                    end
                elseif v == "Jz" && arr_J !== nothing
                    @inbounds for k in rz, j in ry, i in rx
                        arr_out[i, j, k, iv] = arr_J[i, j, k, 3]
                    end
                elseif v == "Pe" && arr_Pe !== nothing
                    @inbounds for k in rz, j in ry, i in rx
                        arr_out[i, j, k, iv] = arr_Pe[i, j, k, 1]
                    end
                elseif v == "divB" && arr_divB !== nothing
                    @inbounds for k in rz, j in ry, i in rx
                        arr_out[i, j, k, iv] = arr_divB[i, j, k, 1]
                    end
                elseif v == "divE" && arr_divE !== nothing
                    @inbounds for k in rz, j in ry, i in rx
                        arr_out[i, j, k, iv] = arr_divE[i, j, k, 1]
                    end
                elseif v in ("rho", "ux", "uy", "uz", "p")
                    arr_m = AMReX.array4(cMom_cache[itot], mfi)
                    _fill_moment_var!(arr_out, arr_m, iv, v, rx, ry, rz)
                else
                    base, sp1 = _parse_species_var(v)
                    if sp1 >= 1 && sp1 <= nspec && haskey(cMom_cache, sp1)
                        arr_m = AMReX.array4(cMom_cache[sp1], mfi)
                        _fill_moment_var!(arr_out, arr_m, iv, base, rx, ry, rz)
                    end
                end
            end
        end
        out_mfs[lev + 1] = mf
    end
    return out_mfs
end

function _fill_moment_var!(arr_out, arr_m, iv::Int, base::String, rx, ry, rz)
    if base == "rho"
        @inbounds for k in rz, j in ry, i in rx
            arr_out[i, j, k, iv] = arr_m[i, j, k, iRho_]
        end
    elseif base == "ux"
        @inbounds for k in rz, j in ry, i in rx
            rho = arr_m[i, j, k, iRho_]
            arr_out[i, j, k, iv] = abs(rho) > 1.0e-30 ? arr_m[i, j, k, iUx_] / rho : 0.0
        end
    elseif base == "uy"
        @inbounds for k in rz, j in ry, i in rx
            rho = arr_m[i, j, k, iRho_]
            arr_out[i, j, k, iv] = abs(rho) > 1.0e-30 ? arr_m[i, j, k, iUy_] / rho : 0.0
        end
    elseif base == "uz"
        @inbounds for k in rz, j in ry, i in rx
            rho = arr_m[i, j, k, iRho_]
            arr_out[i, j, k, iv] = abs(rho) > 1.0e-30 ? arr_m[i, j, k, iUz_] / rho : 0.0
        end
    elseif base == "p"
        @inbounds for k in rz, j in ry, i in rx
            arr_out[i, j, k, iv] = (arr_m[i, j, k, iPxx_] + arr_m[i, j, k, iPyy_] + arr_m[i, j, k, iPzz_]) / 3.0
        end
    elseif base == "pXX"
        @inbounds for k in rz, j in ry, i in rx
            arr_out[i, j, k, iv] = arr_m[i, j, k, iPxx_]
        end
    elseif base == "pYY"
        @inbounds for k in rz, j in ry, i in rx
            arr_out[i, j, k, iv] = arr_m[i, j, k, iPyy_]
        end
    elseif base == "pZZ"
        @inbounds for k in rz, j in ry, i in rx
            arr_out[i, j, k, iv] = arr_m[i, j, k, iPzz_]
        end
    elseif base == "pXY"
        @inbounds for k in rz, j in ry, i in rx
            arr_out[i, j, k, iv] = arr_m[i, j, k, iPxy_]
        end
    elseif base == "pXZ"
        @inbounds for k in rz, j in ry, i in rx
            arr_out[i, j, k, iv] = arr_m[i, j, k, iPxz_]
        end
    elseif base == "pYZ"
        @inbounds for k in rz, j in ry, i in rx
            arr_out[i, j, k, iv] = arr_m[i, j, k, iPyz_]
        end
    elseif base == "pPar"
        @inbounds for k in rz, j in ry, i in rx
            arr_out[i, j, k, iv] = arr_m[i, j, k, iPpar_]
        end
    elseif base == "pPerp"
        @inbounds for k in rz, j in ry, i in rx
            arr_out[i, j, k, iv] = arr_m[i, j, k, iPperp_]
        end
    elseif base == "num"
        @inbounds for k in rz, j in ry, i in rx
            arr_out[i, j, k, iv] = arr_m[i, j, k, iNum_]
        end
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Native AMReX & HDF5 Plotfiles
# ---------------------------------------------------------------------------

"""
    write_sim_plotfile!(sim::AbstractSimulation, dir::AbstractString;
                        vars=["{fluid}"], hdf5=false, include_particles=false) -> String

Write a multi-level native AMReX plotfile (or HDF5 plotfile when `hdf5=true`) for `sim`
into directory `dir`. When `include_particles=true`, also writes each species `ParticleContainer`.
"""
function write_sim_plotfile!(
        sim::AbstractSimulation, dir::AbstractString;
        vars::AbstractVector{<:AbstractString} = ["{fluid}"],
        hdf5::Bool = false,
        include_particles::Bool = false
    )::String
    grid = sim.grid
    nlev = n_levels(grid)
    varnames = expand_plot_vars(vars, sim)
    out_mfs = _pack_plot_multifabs(sim, varnames)
    geoms = [geometry(grid, l) for l in 0:(nlev - 1)]
    rrs = [Tuple(Int.(AMReX.ref_ratio_tuple(grid.amr, l))) for l in 0:max(0, nlev - 2)]
    rr_arg = nlev > 1 ? rrs : (2, 2, 2)

    if hdf5
        AMReX.write_plotfile_hdf5(
            String(dir), out_mfs, geoms;
            varnames = varnames, time = sim.time, step = sim.step, ref_ratio = rr_arg
        )
    else
        AMReX.write_plotfile(
            String(dir), out_mfs, geoms;
            varnames = varnames, time = sim.time, step = sim.step, ref_ratio = rr_arg
        )
    end

    if include_particles
        for (s, sp) in enumerate(sim.species)
            pname = "species_$(s - 1)_$(sp.config.name)"
            if hdf5
                AMReX.write_plotfile_hdf5(sp.pc, String(dir), pname)
            else
                AMReX.write_plotfile(sp.pc, String(dir), pname)
            end
        end
    end
    return String(dir)
end

# ---------------------------------------------------------------------------
# SWMF .out IDL Binary Output (Directly readable by Batsrus.jl & flekspy)
# ---------------------------------------------------------------------------

function _write_fortran_record(io::IO, data)
    nbytes = Int32(sizeof(data))
    write(io, nbytes)
    write(io, data)
    write(io, nbytes)
    return nothing
end

function _write_fortran_string_record(io::IO, s::AbstractString, width::Int = 500)
    buf = fill(UInt8(' '), width)
    bytes = codeunits(String(s))
    ncopy = min(length(bytes), width)
    copyto!(buf, 1, bytes, 1, ncopy)
    _write_fortran_record(io, buf)
    return nothing
end

"""
    write_idl_out!(sim::AbstractSimulation, filepath::AbstractString;
                   vars=["{fluid}"], real4=true, lev=0,
                   plot_min=nothing, plot_max=nothing,
                   headline="LingXiaoPIC.jl output") -> String

Write a single-file SWMF/BATSRUS `.out` IDL Fortran-unformatted binary file (compatible with
`Batsrus.jl`'s `load(filepath)` and `flekspy`) for AMR level `lev`.
Supports `real4=true` (`Float32`) and `real4=false` (`Float64`), 1D/2D/3D domains, and
optional `(plot_min, plot_max)` sub-box slicing.
"""
function write_idl_out!(
        sim::AbstractSimulation, filepath::AbstractString;
        vars::AbstractVector{<:AbstractString} = ["{fluid}"],
        real4::Bool = true,
        lev::Int = 0,
        plot_min::Union{Nothing, NTuple{3, Float64}} = nothing,
        plot_max::Union{Nothing, NTuple{3, Float64}} = nothing,
        headline::AbstractString = "LingXiaoPIC.jl output"
    )::String
    grid = sim.grid
    varnames = expand_plot_vars(vars, sim)
    nvar = length(varnames)
    out_mfs = _pack_plot_multifabs(sim, varnames)
    mf = out_mfs[lev + 1]

    geom = geometry(grid, lev)
    dom = AMReX.domain(geom)
    rx_dom, ry_dom, rz_dom = AMReX.bounds(dom)
    plo = prob_lo(grid, lev)
    dx = cell_size(grid, lev)
    nx_all = length(rx_dom)
    ny_all = length(ry_dom)
    nz_all = length(rz_dom)

    # Assemble full level-`lev` structured array across all MPI ranks via global sum-reduction
    full_data = zeros(Float64, nx_all, ny_all, nz_all, nvar)
    counts = zeros(Float64, nx_all, ny_all, nz_all)
    i0 = first(rx_dom)
    j0 = first(ry_dom)
    k0 = first(rz_dom)
    AMReX.each_fab(mf) do mfi, vbx, arr
        rx, ry, rz = AMReX.bounds(vbx)
        @inbounds for k in rz, j in ry, i in rx
            ii = i - i0 + 1
            jj = j - j0 + 1
            kk = k - k0 + 1
            counts[ii, jj, kk] += 1.0
            for v in 1:nvar
                full_data[ii, jj, kk, v] += arr[i, j, k, v]
            end
        end
    end
    if AMReX.parallel_nprocs() > 1
        AMReX.parallel_reduce_sum_real_vec!(vec(full_data))
        AMReX.parallel_reduce_sum_real_vec!(vec(counts))
    end
    @inbounds for k in 1:nz_all, j in 1:ny_all, i in 1:nx_all
        c = counts[i, j, k]
        if c > 1.0
            inv_c = inv(c)
            for v in 1:nvar
                full_data[i, j, k, v] *= inv_c
            end
        end
    end

    # Determine spatial slice bounds
    xs = [plo[1] + (i0 + ix - 0.5) * dx[1] for ix in 0:(nx_all - 1)]
    ys = [plo[2] + (j0 + iy - 0.5) * dx[2] for iy in 0:(ny_all - 1)]
    zs = [plo[3] + (k0 + iz - 0.5) * dx[3] for iz in 0:(nz_all - 1)]

    ix_range = 1:nx_all
    iy_range = 1:ny_all
    iz_range = 1:nz_all
    if plot_min !== nothing && plot_max !== nothing
        ix_sel = findall(x -> plot_min[1] <= x <= plot_max[1], xs)
        iy_sel = findall(y -> plot_min[2] <= y <= plot_max[2], ys)
        iz_sel = findall(z -> plot_min[3] <= z <= plot_max[3], zs)
        !isempty(ix_sel) && (ix_range = first(ix_sel):last(ix_sel))
        !isempty(iy_sel) && (iy_range = first(iy_sel):last(iy_sel))
        !isempty(iz_sel) && (iz_range = first(iz_sel):last(iz_sel))
    end

    # Determine effective dimensionality (skip singleton trailing axes)
    xs_sub = xs[ix_range]
    ys_sub = ys[iy_range]
    zs_sub = zs[iz_range]
    ndim_out = grid.is_fake_2d ? (length(ys_sub) == 1 ? 1 : 2) : 3
    if ndim_out == 3 && length(zs_sub) == 1
        ndim_out = length(ys_sub) == 1 ? 1 : 2
    end

    nx_dims = ndim_out == 1 ? Int32[length(xs_sub)] :
        ndim_out == 2 ? Int32[length(xs_sub), length(ys_sub)] :
        Int32[length(xs_sub), length(ys_sub), length(zs_sub)]

    T = real4 ? Float32 : Float64
    coord_names = ndim_out == 1 ? "x" : (ndim_out == 2 ? "x y" : "x y z")
    param_names = "gamma"
    var_header = string(coord_names, " ", join(varnames, " "), " ", param_names)
    gamma_val = sim isa HybridSimulation ? sim.solver_cfg.electron_gamma : 5.0 / 3.0
    params = T[T(gamma_val)]

    if AMReX.mpi_rank() == 0
        mkpath(dirname(abspath(String(filepath))))
        open(String(filepath), "w") do io
            # Record 1: 500-byte headline
            _write_fortran_string_record(io, headline, 500)

            # Record 2: (it::Int32, t::T, ndim::Int32, nparam::Int32, nvar::Int32)
            rec2_bytes = Int32(4 * sizeof(Int32) + sizeof(T))
            write(io, rec2_bytes)
            write(io, Int32(sim.step))
            write(io, T(sim.time))
            write(io, Int32(ndim_out))
            write(io, Int32(length(params)))
            write(io, Int32(nvar))
            write(io, rec2_bytes)

            # Record 3: grid dimensions nx_I
            _write_fortran_record(io, nx_dims)

            # Record 4: scalar parameters param_I
            _write_fortran_record(io, params)

            # Record 5: 500-byte variable names string
            _write_fortran_string_record(io, var_header, 500)

            # Record 6: coordinate array (ndim_out, nx, [ny, [nz]])
            npts = prod(Int.(nx_dims))
            coords = Array{T}(undef, ndim_out, npts)
            idx = 0
            if ndim_out == 1
                for ix in eachindex(xs_sub)
                    idx += 1
                    coords[1, idx] = T(xs_sub[ix])
                end
            elseif ndim_out == 2
                for iy in eachindex(ys_sub), ix in eachindex(xs_sub)
                    idx += 1
                    coords[1, idx] = T(xs_sub[ix])
                    coords[2, idx] = T(ys_sub[iy])
                end
            else
                for iz in eachindex(zs_sub), iy in eachindex(ys_sub), ix in eachindex(xs_sub)
                    idx += 1
                    coords[1, idx] = T(xs_sub[ix])
                    coords[2, idx] = T(ys_sub[iy])
                    coords[3, idx] = T(zs_sub[iz])
                end
            end
            _write_fortran_record(io, coords)

            # Records 7..6+nvar: one record per variable
            vbuf = Vector{T}(undef, npts)
            for iv in 1:nvar
                idx = 0
                if ndim_out == 1
                    iy1 = first(iy_range)
                    iz1 = first(iz_range)
                    for ix in ix_range
                        idx += 1
                        vbuf[idx] = T(full_data[ix, iy1, iz1, iv])
                    end
                elseif ndim_out == 2
                    iz1 = first(iz_range)
                    for iy in iy_range, ix in ix_range
                        idx += 1
                        vbuf[idx] = T(full_data[ix, iy, iz1, iv])
                    end
                else
                    for iz in iz_range, iy in iy_range, ix in ix_range
                        idx += 1
                        vbuf[idx] = T(full_data[ix, iy, iz, iv])
                    end
                end
                _write_fortran_record(io, vbuf)
            end
        end
    end
    return String(filepath)
end

# ---------------------------------------------------------------------------
# Checkpoint & Restart (VisMF + ParticleContainer)
# ---------------------------------------------------------------------------

_sim_type_tag(::HybridSimulation) = "HybridSimulation"
_sim_type_tag(::ImplicitPICSimulation) = "ImplicitPICSimulation"
_sim_type_tag(::ExplicitPICSimulation) = "ExplicitPICSimulation"

"""
    save_checkpoint!(sim::AbstractSimulation, dir::AbstractString) -> String

Save a complete restart checkpoint of `sim` (fields via `AMReX.vismf_write`, particles via
`AMReX.checkpoint`, and metadata header) into directory `dir`.
"""
function save_checkpoint!(sim::AbstractSimulation, dir::AbstractString)::String
    d = String(dir)
    mkpath(d)
    nlev = n_levels(sim.grid)
    nspec = length(sim.species)

    for lev in 0:(nlev - 1)
        ldir = joinpath(d, "Level_$(lev)")
        mkpath(ldir)
        AMReX.vismf_write(sim.center_B[lev + 1], joinpath(ldir, "center_B"))
        AMReX.vismf_write(sim.node_E[lev + 1], joinpath(ldir, "node_E"))
        AMReX.vismf_write(sim.node_B[lev + 1], joinpath(ldir, "node_B"))
        if sim isa HybridSimulation
            AMReX.vismf_write(sim.center_Pe_state[lev + 1], joinpath(ldir, "center_Pe_state"))
            for s in 1:(nspec + 1)
                AMReX.vismf_write(sim.node_plasma_prev[s][lev + 1], joinpath(ldir, "node_plasma_prev_$(s)"))
            end
        elseif sim isa ImplicitPICSimulation
            AMReX.vismf_write(sim.center_hyp_phi[lev + 1], joinpath(ldir, "center_hyp_phi"))
        end
    end

    for s in 1:nspec
        AMReX.checkpoint(sim.species[s].pc, d, "species_$(s)")
    end

    if AMReX.mpi_rank() == 0
        open(joinpath(d, "Header"), "w") do io
            println(io, "sim_type = ", _sim_type_tag(sim))
            println(io, "time = ", repr(sim.time))
            println(io, "step = ", sim.step)
            println(io, "n_levels = ", nlev)
            println(io, "n_species = ", nspec)
            println(io, "next_ids = ", join([string(sp.next_id) for sp in sim.species], ","))
        end
    end
    return d
end

"""
    load_checkpoint!(sim::AbstractSimulation, dir::AbstractString) -> sim

Restore fields, particles, and time/step metadata into `sim` from a checkpoint created by
[`save_checkpoint!`](@ref).
"""
function load_checkpoint!(sim::AbstractSimulation, dir::AbstractString)
    d = String(dir)
    hdr_path = joinpath(d, "Header")
    isfile(hdr_path) || throw(ArgumentError("Checkpoint header not found: $hdr_path"))

    meta = Dict{String, String}()
    for line in eachline(hdr_path)
        s = strip(line)
        isempty(s) && continue
        parts = split(s, '='; limit = 2)
        length(parts) == 2 && (meta[strip(parts[1])] = strip(parts[2]))
    end

    expected_tag = _sim_type_tag(sim)
    got_tag = get(meta, "sim_type", "")
    got_tag == expected_tag || throw(ArgumentError("Checkpoint sim_type=$got_tag does not match $expected_tag"))

    nlev = n_levels(sim.grid)
    nspec = length(sim.species)
    parse(Int, meta["n_levels"]) == nlev || throw(ArgumentError("Checkpoint n_levels mismatch"))
    parse(Int, meta["n_species"]) == nspec || throw(ArgumentError("Checkpoint n_species mismatch"))

    for lev in 0:(nlev - 1)
        ldir = joinpath(d, "Level_$(lev)")
        AMReX.vismf_read!(sim.center_B[lev + 1], joinpath(ldir, "center_B"))
        AMReX.vismf_read!(sim.node_E[lev + 1], joinpath(ldir, "node_E"))
        AMReX.vismf_read!(sim.node_B[lev + 1], joinpath(ldir, "node_B"))
        apply_center_B_bc!(sim.grid, lev, sim.center_B[lev + 1], sim.field_bc)
        _apply_sim_node_B_bc!(sim, lev, sim.node_B[lev + 1])
        apply_node_E_bc!(sim.grid, lev, sim.node_E[lev + 1], sim.field_bc)
        if sim isa HybridSimulation
            AMReX.vismf_read!(sim.center_Pe_state[lev + 1], joinpath(ldir, "center_Pe_state"))
            apply_pe_zero_gradient_bc!(sim.grid, lev, sim.center_Pe_state[lev + 1])
            for s in 1:(nspec + 1)
                AMReX.vismf_read!(sim.node_plasma_prev[s][lev + 1], joinpath(ldir, "node_plasma_prev_$(s)"))
                AMReX.fill_boundary!(sim.node_plasma_prev[s][lev + 1], geometry(sim.grid, lev))
            end
        elseif sim isa ImplicitPICSimulation
            phi_path = joinpath(ldir, "center_hyp_phi")
            if AMReX.vismf_exist(phi_path)
                AMReX.vismf_read!(sim.center_hyp_phi[lev + 1], phi_path)
                AMReX.fill_boundary!(sim.center_hyp_phi[lev + 1], geometry(sim.grid, lev))
            end
        end
    end

    next_ids = [parse(Int64, strip(x)) for x in split(meta["next_ids"], ",") if !isempty(strip(x))]
    for s in 1:nspec
        AMReX.restart!(sim.species[s].pc, d, "species_$(s)")
        if s <= length(next_ids)
            sim.species[s].next_id = next_ids[s]
        end
    end

    sim.time = parse(Float64, meta["time"])
    sim.step = parse(Int, meta["step"])

    # Refresh derived moments & ambipolar E
    if sim isa HybridSimulation
        sum_all_species_moments!(sim)
        compute_ambipolar_E!(sim)
    elseif sim isa ImplicitPICSimulation
        sum_implicit_species_moments!(sim)
    else
        sum_explicit_species_moments!(sim)
    end
    return sim
end

# ---------------------------------------------------------------------------
# Diagnostic Log Writer (mirrors Pic::write_log)
# ---------------------------------------------------------------------------

"""
    LogWriter(filepath::AbstractString; schedule=EventSchedule(dn=1))

Appends global energy, particle-count, and divergence diagnostics to `filepath` on rank 0.
"""
mutable struct LogWriter
    filepath::String
    schedule::EventSchedule
    header_written::Bool
end

LogWriter(filepath::AbstractString; schedule::EventSchedule = EventSchedule(; dn = 1)) =
    LogWriter(String(filepath), schedule, false)

function _calc_max_divB(sim::HybridSimulation)::Float64
    grid = sim.grid
    max_val = 0.0
    for lev in 0:(n_levels(grid) - 1)
        cDivB = sim.center_div_B[lev + 1]
        div_center_to_center!(sim.center_B[lev + 1], cDivB, inv_cell_size(grid, lev); is_fake_2d = grid.is_fake_2d)
        max_val = max(max_val, Float64(AMReX.norm0(cDivB, Int32(0), Int32(0))))
    end
    return max_val
end

function _calc_max_divB(sim::AbstractSimulation)::Float64
    grid = sim.grid
    max_val = 0.0
    for lev in 0:(n_levels(grid) - 1)
        cDivB = allocate_cell_mf(grid, lev, 1, 0)
        div_center_to_center!(sim.center_B[lev + 1], cDivB, inv_cell_size(grid, lev); is_fake_2d = grid.is_fake_2d)
        max_val = max(max_val, Float64(AMReX.norm0(cDivB, Int32(0), Int32(0))))
    end
    return max_val
end

function _calc_max_divE(sim::ImplicitPICSimulation)::Float64
    grid = sim.grid
    max_val = 0.0
    for lev in 0:(n_levels(grid) - 1)
        cDivE = sim.center_div_E[lev + 1]
        div_node_to_center!(sim.node_E[lev + 1], cDivE, inv_cell_size(grid, lev); is_fake_2d = grid.is_fake_2d)
        max_val = max(max_val, Float64(AMReX.norm0(cDivE, Int32(0), Int32(0))))
    end
    return max_val
end

function _calc_max_divE(sim::AbstractSimulation)::Float64
    grid = sim.grid
    max_val = 0.0
    for lev in 0:(n_levels(grid) - 1)
        cDivE = allocate_cell_mf(grid, lev, 1, 0)
        div_node_to_center!(sim.node_E[lev + 1], cDivE, inv_cell_size(grid, lev); is_fake_2d = grid.is_fake_2d)
        max_val = max(max_val, Float64(AMReX.norm0(cDivE, Int32(0), Int32(0))))
    end
    return max_val
end

function _species_kin_energy_and_count(sp::PicParticles, grid::PICGrid)
    ke_ref = Ref(0.0)
    npart_ref = Ref(0)
    inv_qom = sp.config.mass / abs(sp.config.charge == 0.0 ? 1.0 : sp.config.charge)
    for lev in 0:(n_levels(grid) - 1)
        AMReX.each_fab(grid.cell_status[lev + 1]) do mfi, vbx, _
            gidx = Int(AMReX.grid_index(mfi))
            tidx = Int(AMReX.local_tile_index(mfi))
            sv = AMReX.tile_soa_views(sp.pc, lev, gidx, tidx, Val(4), Val(0))
            np = sv.np
            np == 0 && return
            idv = sv.idcpu
            qpv = sv.real[iqp_]
            upv = sv.real[iup_]
            vpv = sv.real[ivp_]
            wpv = sv.real[iwp_]
            ke_fab = 0.0
            npart_fab = 0
            @inbounds for p in 1:np
                if AMReX.is_valid_idcpu(idv[p])
                    npart_fab += 1
                    mp = abs(qpv[p]) * inv_qom
                    ke_fab += 0.5 * mp * (upv[p]^2 + vpv[p]^2 + wpv[p]^2)
                end
            end
            ke_ref[] += ke_fab
            npart_ref[] += npart_fab
        end
    end
    ke_global = Float64(AMReX.parallel_reduce_sum(ke_ref[]))
    np_global = round(Int, Float64(AMReX.parallel_reduce_sum(Float64(npart_ref[]))))
    return (ke_global, np_global)
end

"""
    write_sim_log!(writer::LogWriter, sim::AbstractSimulation; force=false) -> Bool

If `writer.schedule` triggers (or `force=true`), compute global energies, particle counts,
and `max|∇⋅B|`, `max|∇⋅E|` and append a row to `writer.filepath`. Returns `true` if written.
"""
function write_sim_log!(writer::LogWriter, sim::AbstractSimulation; force::Bool = false)::Bool
    is_time_to!(writer.schedule, sim.step, sim.time; force = force) || return false

    eB = calc_B_energy(sim.grid, sim.center_B)
    eE = calc_E_energy(sim.grid, sim.node_E)
    nspec = length(sim.species)
    eK = Vector{Float64}(undef, nspec)
    nP = Vector{Int}(undef, nspec)
    for s in 1:nspec
        eK[s], nP[s] = _species_kin_energy_and_count(sim.species[s], sim.grid)
    end
    eTot = eB + eE + sum(eK)
    max_divB = _calc_max_divB(sim)
    max_divE = _calc_max_divE(sim)

    if AMReX.mpi_rank() == 0
        mkpath(dirname(abspath(writer.filepath)))
        mode = writer.header_written ? "a" : "w"
        open(writer.filepath, mode) do io
            if !writer.header_written
                cols = ["step", "time", "EB", "EE", "Etot", "max_divB", "max_divE"]
                for s in 0:(nspec - 1)
                    push!(cols, "EK_S$(s)")
                    push!(cols, "Npart_S$(s)")
                end
                println(io, join(cols, " "))
                writer.header_written = true
            end
            @printf(io, "%d %.10e %.10e %.10e %.10e %.10e %.10e", sim.step, sim.time, eB, eE, eTot, max_divB, max_divE)
            for s in 1:nspec
                @printf(io, " %.10e %d", eK[s], nP[s])
            end
            println(io)
        end
    end
    return true
end

# ---------------------------------------------------------------------------
# SimulationController (Unified Output & Checkpoint Orchestrator)
# ---------------------------------------------------------------------------

"""
    SimulationController(; plots=Tuple{PlotSpec, EventSchedule}[],
                           checkpoint_dir="restart", checkpoint_schedule=EventSchedule(),
                           log_writer=nothing)

Orchestrates periodic plotfile, `.out`, checkpoint, and diagnostic log outputs during a
simulation loop via [`process_outputs!`](@ref).
"""
mutable struct SimulationController
    plots::Vector{Tuple{PlotSpec, EventSchedule}}
    checkpoint_dir::String
    checkpoint_schedule::EventSchedule
    log_writer::Union{Nothing, LogWriter}
end

function SimulationController(;
        plots::Vector{Tuple{PlotSpec, EventSchedule}} = Tuple{PlotSpec, EventSchedule}[],
        checkpoint_dir::AbstractString = "restart",
        checkpoint_schedule::EventSchedule = EventSchedule(),
        log_writer::Union{Nothing, LogWriter} = nothing
    )
    return SimulationController(plots, String(checkpoint_dir), checkpoint_schedule, log_writer)
end

"""
    process_outputs!(ctrl::SimulationController, sim::AbstractSimulation; force=false)

Evaluate all scheduled plots, checkpoints, and log writers at `(sim.step, sim.time)`.
"""
function process_outputs!(ctrl::SimulationController, sim::AbstractSimulation; force::Bool = false)
    for (spec, sched) in ctrl.plots
        if is_time_to!(sched, sim.step, sim.time; force = force)
            tag = @sprintf("%06d", sim.step)
            if spec.format == :amrex
                write_sim_plotfile!(
                    sim, "$(spec.prefix)_$(tag)";
                    vars = spec.vars, hdf5 = false, include_particles = spec.include_particles
                )
            elseif spec.format == :amrex_hdf5
                write_sim_plotfile!(
                    sim, "$(spec.prefix)_$(tag)";
                    vars = spec.vars, hdf5 = true, include_particles = spec.include_particles
                )
            elseif spec.format == :idl_out
                write_idl_out!(
                    sim, "$(spec.prefix)_n$(tag).out";
                    vars = spec.vars, real4 = spec.real4, lev = spec.lev,
                    plot_min = spec.plot_min, plot_max = spec.plot_max,
                    headline = spec.headline
                )
            else
                throw(ArgumentError("Unknown PlotSpec format: $(spec.format)"))
            end
        end
    end

    if is_time_to!(ctrl.checkpoint_schedule, sim.step, sim.time; force = force)
        tag = @sprintf("%06d", sim.step)
        save_checkpoint!(sim, "$(ctrl.checkpoint_dir)_$(tag)")
    end

    if ctrl.log_writer !== nothing
        write_sim_log!(ctrl.log_writer, sim; force = force)
    end
    return nothing
end

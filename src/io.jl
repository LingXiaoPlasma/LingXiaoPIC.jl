# Simulation I/O, Diagnostics, Event Scheduling & Checkpoint/Restart
# Supports native AMReX plotfiles (and HDF5), SWMF .out IDL binary files
# (compatible with Batsrus.jl / flekspy), VisMF + ParticleContainer checkpoints,
# and time-series diagnostic log files.

const AbstractSimulation = Union{HybridSimulation, ImplicitPICSimulation, ExplicitPICSimulation}

# ---------------------------------------------------------------------------
# Event Scheduling (backed by LingXiaoIO.EventSchedule)
# ---------------------------------------------------------------------------

"""
    is_time_to!(sched::EventSchedule, step::Integer, time::Real; force=false) -> Bool

Return `true` if `sched` triggers at `(step, time)` (or if `force == true`), advancing the
internal next-trigger thresholds. Delegates to `LingXiaoIO.should_trigger!`.
"""
@inline function is_time_to!(sched::EventSchedule, step::Integer, time::Real; force::Bool = false)::Bool
    return LingXiaoIO.should_trigger!(sched, step, time; force = force)
end

# ---------------------------------------------------------------------------
# Plot Variable Expansion & Cell-Centered Packing
# ---------------------------------------------------------------------------

"""
    PlotSpec(; prefix="plt", format=:amrex, vars=["{fluid}"], real4=true,
               include_particles=false, nodal=false, lev=0, plot_min=nothing,
               plot_max=nothing, headline="LingXiaoPIC.jl output")

Specification for a simulation output stream (`format ∈ (:amrex, :amrex_hdf5, :idl_out)`).
When `nodal = false` (default), all variables are saved on the uniform cell-centered grid
`(Nx, Ny, Nz)`. When `nodal = true`, all variables are saved on the uniform nodal grid
`(Nx + 1, Ny + 1, Nz + 1)` (with `Nz = 1` in fake-2D).
"""
Base.@kwdef struct PlotSpec
    prefix::String = "plt"
    format::Symbol = :amrex
    vars::Vector{String} = ["{fluid}"]
    real4::Bool = true
    include_particles::Bool = false
    nodal::Bool = false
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

@inline function _avg_n2c(arr, i::Int, j::Int, k::Int, c::Int, is_fake_2d::Bool)::Float64
    if is_fake_2d
        return 0.25 * (
            Float64(arr[i, j, 0, c]) + Float64(arr[i + 1, j, 0, c]) +
                Float64(arr[i, j + 1, 0, c]) + Float64(arr[i + 1, j + 1, 0, c])
        )
    else
        return 0.125 * (
            Float64(arr[i, j, k, c]) + Float64(arr[i + 1, j, k, c]) +
                Float64(arr[i, j + 1, k, c]) + Float64(arr[i + 1, j + 1, k, c]) +
                Float64(arr[i, j, k + 1, c]) + Float64(arr[i + 1, j, k + 1, c]) +
                Float64(arr[i, j + 1, k + 1, c]) + Float64(arr[i + 1, j + 1, k + 1, c])
        )
    end
end

function _pack_plot_multifabs(sim::AbstractSimulation, varnames::Vector{String}; nodal::Bool = false)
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
    need_J = any(v -> v in ("Jx", "Jy", "Jz"), varnames)
    need_Pe = (sim isa HybridSimulation) && any(v -> v == "Pe", varnames)
    need_divB = any(v -> v == "divB", varnames)
    need_divE = any(v -> v == "divE", varnames)
    need_body_status = any(v -> v in ("body", "bodySurf", "bodyInt"), varnames)
    bnorm_vec = nodal ? grid.node_body_normal : grid.cell_body_normal
    need_body_norm = grid.config.use_body && !isempty(bnorm_vec) &&
        any(v -> v in ("bodyNx", "bodyNy", "bodyNz"), varnames)

    _with_gpu_stream(grid; sync_on_exit = true) do
        for lev in 0:(nlev - 1)
            L = lev + 1
            mf = nodal ? allocate_node_mf(grid, lev, nvar, 0; init_val = 0.0) :
                allocate_cell_mf(grid, lev, nvar, 0; init_val = 0.0)
            B_src = nodal ? sim.node_B[L] : sim.center_B[L]
            B0_src = sim.b0 !== nothing ? (nodal ? sim.b0.node_B0[L] : sim.b0.center_B0[L]) : nothing
            E_src = sim.node_E[L]
            J_src = need_J ? node_J[L] : nothing
            inv_dx = inv_cell_size(grid, lev)

            Pe_src = if need_Pe
                if nodal
                    pe_tmp = allocate_cell_mf(grid, lev, 1, 1; init_val = 0.0)
                    AMReX.copy!(pe_tmp, sim.center_Pe[L], 0, 0, 1, 0)
                    apply_pe_zero_gradient_bc!(grid, lev, pe_tmp)
                    nPe = allocate_node_mf(grid, lev, 1, 0)
                    average_center_to_node!(pe_tmp, nPe; is_fake_2d = is_fake_2d)
                    nPe
                else
                    sim.center_Pe[L]
                end
            else
                nothing
            end

            divB_src = if need_divB
                if nodal
                    nDivB = allocate_node_mf(grid, lev, 1, 0)
                    div_center_to_node!(sim.center_B[L], nDivB, inv_dx; is_fake_2d = is_fake_2d)
                    nDivB
                else
                    cDivB = allocate_cell_mf(grid, lev, 1, 0)
                    div_center_to_center!(sim.center_B[L], cDivB, inv_dx; is_fake_2d = is_fake_2d)
                    cDivB
                end
            else
                nothing
            end

            divE_src = if need_divE
                if nodal
                    cDivE = allocate_cell_mf(grid, lev, 1, 1; init_val = 0.0)
                    div_node_to_center!(E_src, cDivE, inv_dx; is_fake_2d = is_fake_2d)
                    apply_pe_zero_gradient_bc!(grid, lev, cDivE)
                    nDivE = allocate_node_mf(grid, lev, 1, 0)
                    average_center_to_node!(cDivE, nDivE; is_fake_2d = is_fake_2d)
                    nDivE
                else
                    cDivE = allocate_cell_mf(grid, lev, 1, 0)
                    div_node_to_center!(E_src, cDivE, inv_dx; is_fake_2d = is_fake_2d)
                    cDivE
                end
            else
                nothing
            end

            # Reference native nodal moments directly (fused n->c averaging when nodal=false; zero temp MFs)
            mom_cache = Dict{Int, AMReX.JlMultiFabAllocated}()
            for v in varnames
                _, sp1 = _parse_species_var(v)
                if sp1 >= 1 && sp1 <= nspec && !haskey(mom_cache, sp1)
                    mom_cache[sp1] = sim.node_plasma[sp1][L]
                elseif v in ("rho", "ux", "uy", "uz", "p") && !haskey(mom_cache, itot)
                    mom_cache[itot] = sim.node_plasma[itot][L]
                end
            end

            if grid.is_gpu
                mom_keys = Any[k for k in keys(mom_cache)]
                mom_vals = Any[mom_cache[k] for k in mom_keys]
                _gpu_pack_plot_multifab!(
                    mf, sim, lev, B_src, E_src, J_src, divB_src, divE_src,
                    Pe_src, B0_src, mom_keys, mom_vals, varnames;
                    nodal = nodal, is_fake_2d = is_fake_2d,
                )
            else
                status_mf = nodal ? grid.node_status[L] : grid.cell_status[L]
                bnorm_mf = need_body_norm ? bnorm_vec[L] : nothing
                AMReX.each_fab(mf) do mfi, vbx, arr_out
                    arr_B = AMReX.array4(B_src, mfi)
                    arr_E = AMReX.array4(E_src, mfi)
                    arr_J = need_J ? AMReX.array4(J_src, mfi) : nothing
                    arr_divB = need_divB ? AMReX.array4(divB_src, mfi) : nothing
                    arr_divE = need_divE ? AMReX.array4(divE_src, mfi) : nothing
                    arr_Pe = need_Pe ? AMReX.array4(Pe_src, mfi) : nothing
                    arr_B0 = B0_src !== nothing ? AMReX.array4(B0_src, mfi) : nothing
                    arr_cs = need_body_status ? AMReX.iarray4(status_mf, mfi) : nothing
                    arr_cbn = need_body_norm ? AMReX.array4(bnorm_mf, mfi) : nothing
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
                            if nodal
                                @inbounds for k in rz, j in ry, i in rx
                                    arr_out[i, j, k, iv] = arr_E[i, j, k, 1]
                                end
                            else
                                @inbounds for k in rz, j in ry, i in rx
                                    arr_out[i, j, k, iv] = _avg_n2c(arr_E, i, j, k, 1, is_fake_2d)
                                end
                            end
                        elseif v == "Ey"
                            if nodal
                                @inbounds for k in rz, j in ry, i in rx
                                    arr_out[i, j, k, iv] = arr_E[i, j, k, 2]
                                end
                            else
                                @inbounds for k in rz, j in ry, i in rx
                                    arr_out[i, j, k, iv] = _avg_n2c(arr_E, i, j, k, 2, is_fake_2d)
                                end
                            end
                        elseif v == "Ez"
                            if nodal
                                @inbounds for k in rz, j in ry, i in rx
                                    arr_out[i, j, k, iv] = arr_E[i, j, k, 3]
                                end
                            else
                                @inbounds for k in rz, j in ry, i in rx
                                    arr_out[i, j, k, iv] = _avg_n2c(arr_E, i, j, k, 3, is_fake_2d)
                                end
                            end
                        elseif v == "Jx" && arr_J !== nothing
                            if nodal
                                @inbounds for k in rz, j in ry, i in rx
                                    arr_out[i, j, k, iv] = arr_J[i, j, k, 1]
                                end
                            else
                                @inbounds for k in rz, j in ry, i in rx
                                    arr_out[i, j, k, iv] = _avg_n2c(arr_J, i, j, k, 1, is_fake_2d)
                                end
                            end
                        elseif v == "Jy" && arr_J !== nothing
                            if nodal
                                @inbounds for k in rz, j in ry, i in rx
                                    arr_out[i, j, k, iv] = arr_J[i, j, k, 2]
                                end
                            else
                                @inbounds for k in rz, j in ry, i in rx
                                    arr_out[i, j, k, iv] = _avg_n2c(arr_J, i, j, k, 2, is_fake_2d)
                                end
                            end
                        elseif v == "Jz" && arr_J !== nothing
                            if nodal
                                @inbounds for k in rz, j in ry, i in rx
                                    arr_out[i, j, k, iv] = arr_J[i, j, k, 3]
                                end
                            else
                                @inbounds for k in rz, j in ry, i in rx
                                    arr_out[i, j, k, iv] = _avg_n2c(arr_J, i, j, k, 3, is_fake_2d)
                                end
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
                        elseif v == "body" && arr_cs !== nothing
                            @inbounds for k in rz, j in ry, i in rx
                                arr_out[i, j, k, iv] = Bit.is_body(arr_cs[i, j, k, 1]) ? 1.0 : 0.0
                            end
                        elseif v == "bodySurf" && arr_cs !== nothing
                            @inbounds for k in rz, j in ry, i in rx
                                st = arr_cs[i, j, k, 1]
                                arr_out[i, j, k, iv] = (Bit.is_body(st) && !Bit.is_body_interior(st)) ? 1.0 : 0.0
                            end
                        elseif v == "bodyInt" && arr_cs !== nothing
                            @inbounds for k in rz, j in ry, i in rx
                                arr_out[i, j, k, iv] = Bit.is_body_interior(arr_cs[i, j, k, 1]) ? 1.0 : 0.0
                            end
                        elseif v == "bodyNx" && arr_cbn !== nothing
                            @inbounds for k in rz, j in ry, i in rx
                                arr_out[i, j, k, iv] = arr_cbn[i, j, k, 1]
                            end
                        elseif v == "bodyNy" && arr_cbn !== nothing
                            @inbounds for k in rz, j in ry, i in rx
                                arr_out[i, j, k, iv] = arr_cbn[i, j, k, 2]
                            end
                        elseif v == "bodyNz" && arr_cbn !== nothing
                            @inbounds for k in rz, j in ry, i in rx
                                arr_out[i, j, k, iv] = arr_cbn[i, j, k, 3]
                            end
                        elseif v in ("rho", "ux", "uy", "uz", "p")
                            arr_m = AMReX.array4(mom_cache[itot], mfi)
                            if nodal
                                _fill_moment_var!(arr_out, arr_m, iv, v, rx, ry, rz)
                            else
                                _fill_moment_var_n2c!(arr_out, arr_m, iv, v, rx, ry, rz, is_fake_2d)
                            end
                        else
                            base, sp1 = _parse_species_var(v)
                            if sp1 >= 1 && sp1 <= nspec && haskey(mom_cache, sp1)
                                arr_m = AMReX.array4(mom_cache[sp1], mfi)
                                if nodal
                                    _fill_moment_var!(arr_out, arr_m, iv, base, rx, ry, rz)
                                else
                                    _fill_moment_var_n2c!(arr_out, arr_m, iv, base, rx, ry, rz, is_fake_2d)
                                end
                            end
                        end
                    end
                end
            end
            out_mfs[L] = mf
        end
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

function _fill_moment_var_n2c!(arr_out, arr_m, iv::Int, base::String, rx, ry, rz, is_fake_2d::Bool)
    if base == "rho"
        @inbounds for k in rz, j in ry, i in rx
            arr_out[i, j, k, iv] = _avg_n2c(arr_m, i, j, k, iRho_, is_fake_2d)
        end
    elseif base == "ux"
        @inbounds for k in rz, j in ry, i in rx
            rho = _avg_n2c(arr_m, i, j, k, iRho_, is_fake_2d)
            arr_out[i, j, k, iv] = abs(rho) > 1.0e-30 ? _avg_n2c(arr_m, i, j, k, iUx_, is_fake_2d) / rho : 0.0
        end
    elseif base == "uy"
        @inbounds for k in rz, j in ry, i in rx
            rho = _avg_n2c(arr_m, i, j, k, iRho_, is_fake_2d)
            arr_out[i, j, k, iv] = abs(rho) > 1.0e-30 ? _avg_n2c(arr_m, i, j, k, iUy_, is_fake_2d) / rho : 0.0
        end
    elseif base == "uz"
        @inbounds for k in rz, j in ry, i in rx
            rho = _avg_n2c(arr_m, i, j, k, iRho_, is_fake_2d)
            arr_out[i, j, k, iv] = abs(rho) > 1.0e-30 ? _avg_n2c(arr_m, i, j, k, iUz_, is_fake_2d) / rho : 0.0
        end
    elseif base == "p"
        @inbounds for k in rz, j in ry, i in rx
            arr_out[i, j, k, iv] = (
                _avg_n2c(arr_m, i, j, k, iPxx_, is_fake_2d) +
                    _avg_n2c(arr_m, i, j, k, iPyy_, is_fake_2d) +
                    _avg_n2c(arr_m, i, j, k, iPzz_, is_fake_2d)
            ) / 3.0
        end
    elseif base == "pXX"
        @inbounds for k in rz, j in ry, i in rx
            arr_out[i, j, k, iv] = _avg_n2c(arr_m, i, j, k, iPxx_, is_fake_2d)
        end
    elseif base == "pYY"
        @inbounds for k in rz, j in ry, i in rx
            arr_out[i, j, k, iv] = _avg_n2c(arr_m, i, j, k, iPyy_, is_fake_2d)
        end
    elseif base == "pZZ"
        @inbounds for k in rz, j in ry, i in rx
            arr_out[i, j, k, iv] = _avg_n2c(arr_m, i, j, k, iPzz_, is_fake_2d)
        end
    elseif base == "pXY"
        @inbounds for k in rz, j in ry, i in rx
            arr_out[i, j, k, iv] = _avg_n2c(arr_m, i, j, k, iPxy_, is_fake_2d)
        end
    elseif base == "pXZ"
        @inbounds for k in rz, j in ry, i in rx
            arr_out[i, j, k, iv] = _avg_n2c(arr_m, i, j, k, iPxz_, is_fake_2d)
        end
    elseif base == "pYZ"
        @inbounds for k in rz, j in ry, i in rx
            arr_out[i, j, k, iv] = _avg_n2c(arr_m, i, j, k, iPyz_, is_fake_2d)
        end
    elseif base == "pPar"
        @inbounds for k in rz, j in ry, i in rx
            arr_out[i, j, k, iv] = _avg_n2c(arr_m, i, j, k, iPpar_, is_fake_2d)
        end
    elseif base == "pPerp"
        @inbounds for k in rz, j in ry, i in rx
            arr_out[i, j, k, iv] = _avg_n2c(arr_m, i, j, k, iPperp_, is_fake_2d)
        end
    elseif base == "num"
        @inbounds for k in rz, j in ry, i in rx
            arr_out[i, j, k, iv] = _avg_n2c(arr_m, i, j, k, iNum_, is_fake_2d)
        end
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Native AMReX & HDF5 Plotfiles
# ---------------------------------------------------------------------------

"""
    write_sim_plotfile!(sim::AbstractSimulation, dir::AbstractString;
                        vars=["{fluid}"], hdf5=false, include_particles=false,
                        nodal=false) -> String

Write a multi-level native AMReX plotfile (or HDF5 plotfile when `hdf5=true`) for `sim`
into directory `dir`. All variables share one uniform grid: cell-centered by default
(`nodal=false`), or nodal when `nodal=true` (recommended for debugging or targeted
high-`k` wave diagnostics). When `include_particles=true`, also writes each species
`ParticleContainer`.
"""
function write_sim_plotfile!(
        sim::AbstractSimulation, dir::AbstractString;
        vars::AbstractVector{<:AbstractString} = ["{fluid}"],
        hdf5::Bool = false,
        include_particles::Bool = false,
        nodal::Bool = false,
    )::String
    grid = sim.grid
    nlev = n_levels(grid)
    varnames = expand_plot_vars(vars, sim)
    out_mfs = _pack_plot_multifabs(sim, varnames; nodal = nodal)
    geoms = [geometry(grid, l) for l in 0:(nlev - 1)]
    rrs = [Int(AMReX.ref_ratio_tuple(grid.amr, l)[1]) for l in 0:max(-1, nlev - 2)]

    if hdf5
        LingXiaoIO.write_amrex_plotfile_hdf5(
            String(dir), out_mfs, geoms;
            varnames = varnames, time = sim.time, step = sim.step, ref_ratios = rrs,
        )
    else
        LingXiaoIO.write_amrex_plotfile(
            String(dir), out_mfs, geoms;
            varnames = varnames, time = sim.time, step = sim.step, ref_ratios = rrs,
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
# SWMF .out IDL Binary Output (via LingXiaoIO; readable by Batsrus.jl & flekspy)
# ---------------------------------------------------------------------------

"""
    write_idl_out!(sim::AbstractSimulation, filepath::AbstractString;
                   vars=["{fluid}"], real4=true, lev=0, nodal=false,
                   plot_min=nothing, plot_max=nothing,
                   headline="LingXiaoPIC.jl output") -> String

Write a single-file SWMF/BATSRUS `.out` IDL Fortran-unformatted binary file (compatible with
`Batsrus.jl`'s `load(filepath)` and `flekspy`) for AMR level `lev`.
All output variables share one uniform grid: cell-centered by default (`nodal=false`),
or co-located nodal (`nodal=true`, matching FLEKS `.out` coordinates without the half-cell
shift on cell-centered diagnostics).
Supports `real4=true` (`Float32`) and `real4=false` (`Float64`), 1D/2D/3D domains, and
optional `(plot_min, plot_max)` sub-box slicing.
"""
function write_idl_out!(
        sim::AbstractSimulation, filepath::AbstractString;
        vars::AbstractVector{<:AbstractString} = ["{fluid}"],
        real4::Bool = true,
        lev::Int = 0,
        nodal::Bool = false,
        plot_min::Union{Nothing, NTuple{3, Float64}} = nothing,
        plot_max::Union{Nothing, NTuple{3, Float64}} = nothing,
        headline::AbstractString = "LingXiaoPIC.jl output"
    )::String
    grid = sim.grid
    varnames = expand_plot_vars(vars, sim)
    out_mfs = _pack_plot_multifabs(sim, varnames; nodal = nodal)
    mf = out_mfs[lev + 1]
    geom = geometry(grid, lev)
    rx_dom, ry_dom, rz_dom = AMReX.bounds(AMReX.domain(geom))
    plo = prob_lo(grid, lev)
    dx = cell_size(grid, lev)

    nx_sub = length(rx_dom) + (nodal ? 1 : 0)
    ny_sub = length(ry_dom) + (nodal ? 1 : 0)
    nz_sub = grid.is_fake_2d ? 1 : (length(rz_dom) + (nodal ? 1 : 0))
    if plot_min !== nothing && plot_max !== nothing
        off = nodal ? 0.0 : 0.5
        i0, j0, k0 = first(rx_dom), first(ry_dom), first(rz_dom)
        xs = [plo[1] + (i0 + ix + off) * dx[1] for ix in 0:(nx_sub - 1)]
        ys = [plo[2] + (j0 + iy + off) * dx[2] for iy in 0:(ny_sub - 1)]
        zs = [plo[3] + (k0 + iz + off) * dx[3] for iz in 0:(nz_sub - 1)]
        ix_sel = findall(x -> plot_min[1] <= x <= plot_max[1], xs)
        iy_sel = findall(y -> plot_min[2] <= y <= plot_max[2], ys)
        iz_sel = findall(z -> plot_min[3] <= z <= plot_max[3], zs)
        !isempty(ix_sel) && (nx_sub = last(ix_sel) - first(ix_sel) + 1)
        !isempty(iy_sel) && (ny_sub = last(iy_sel) - first(iy_sel) + 1)
        !isempty(iz_sel) && (nz_sub = last(iz_sel) - first(iz_sel) + 1)
    end
    ndim_out = (grid.is_fake_2d || nz_sub == 1) ? (ny_sub == 1 ? 1 : 2) : 3
    gamma_val = sim isa HybridSimulation ? Float64(sim.solver_cfg.electron_gamma) : 5.0 / 3.0

    return LingXiaoIO.write_amrex_swmf_out(
        String(filepath),
        mf,
        geom,
        varnames;
        step = sim.step,
        time = sim.time,
        active_dims = ndim_out,
        format = real4 ? :real4 : :real8,
        headline = headline,
        params = ["gamma" => gamma_val],
        plot_min = plot_min,
        plot_max = plot_max,
        header_width = 500,
    )
end

# ---------------------------------------------------------------------------
# Checkpoint & Restart (AMRHierarchy + VisMF + ParticleContainer)
# ---------------------------------------------------------------------------

_sim_type_tag(::HybridSimulation) = "HybridSimulation"
_sim_type_tag(::ImplicitPICSimulation) = "ImplicitPICSimulation"
_sim_type_tag(::ExplicitPICSimulation) = "ExplicitPICSimulation"

"""
    save_checkpoint!(sim::AbstractSimulation, dir::AbstractString) -> String

Save a rank-independent restart checkpoint of `sim` (AMR hierarchy via
`LingXiaoIO.save_amr_hierarchy`, fields via `LingXiaoIO.write_level_mfs!`, particles via
`AMReX.checkpoint`, and atomic metadata header) into directory `dir`.
"""
function save_checkpoint!(sim::AbstractSimulation, dir::AbstractString)::String
    d = String(dir)
    nlev = n_levels(sim.grid)
    nspec = length(sim.species)

    LingXiaoIO.save_amr_hierarchy(d, sim.grid.amr; n_levels = nlev)
    LingXiaoIO.write_level_mfs!(d, sim.center_B, "center_B")
    LingXiaoIO.write_level_mfs!(d, sim.node_E, "node_E")
    LingXiaoIO.write_level_mfs!(d, sim.node_B, "node_B")
    if sim isa HybridSimulation
        isempty(sim.center_Pe_state) || LingXiaoIO.write_level_mfs!(d, sim.center_Pe_state, "center_Pe_state")
        for s in 1:(nspec + 1)
            isempty(sim.node_plasma_prev[s]) || LingXiaoIO.write_level_mfs!(d, sim.node_plasma_prev[s], "node_plasma_prev_$(s)")
        end
        isempty(sim.center_hyp_phi) || LingXiaoIO.write_level_mfs!(d, sim.center_hyp_phi, "center_hyp_phi")
    elseif sim isa ImplicitPICSimulation
        LingXiaoIO.write_level_mfs!(d, sim.center_hyp_phi, "center_hyp_phi")
    end

    for s in 1:nspec
        AMReX.checkpoint(sim.species[s].pc, d, "species_$(s)")
    end

    if AMReX.parallel_ioprocessor()
        hdr = joinpath(d, "Header")
        tmp = joinpath(d, ".tmp_Header_$(getpid())_$(time_ns())")
        try
            open(tmp, "w") do io
                println(io, "sim_type = ", _sim_type_tag(sim))
                println(io, "time = ", repr(sim.time))
                println(io, "step = ", sim.step)
                println(io, "n_levels = ", nlev)
                println(io, "n_species = ", nspec)
                println(io, "next_ids = ", join([string(sp.next_id) for sp in sim.species], ","))
            end
            mv(tmp, hdr; force = true)
        catch
            rm(tmp; force = true)
            rethrow()
        end
    end
    AMReX.parallel_barrier()
    return d
end

"""
    load_checkpoint!(sim::AbstractSimulation, dir::AbstractString; restore_hierarchy = true) -> sim

Restore AMR hierarchy (unless `restore_hierarchy = false`), fields, particles, and time/step
metadata into `sim` from a checkpoint created by [`save_checkpoint!`](@ref). Supports
restarting on a different MPI rank count when `AMRHierarchy` is present.
"""
function load_checkpoint!(
        sim::AbstractSimulation,
        dir::AbstractString;
        restore_hierarchy::Bool = true,
    )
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

    saved_nlev = parse(Int, meta["n_levels"])
    nspec = length(sim.species)
    parse(Int, meta["n_species"]) == nspec || throw(ArgumentError("Checkpoint n_species mismatch"))

    if isfile(joinpath(d, "AMRHierarchy"))
        if restore_hierarchy
            restored_nlev = LingXiaoIO.restore_amr_hierarchy!(sim.grid.amr, d)
            restored_nlev == saved_nlev || throw(ArgumentError("Restored n_levels=$restored_nlev != Header $saved_nlev"))
            rebuild_status_masks!(sim.grid)
        end
        reallocate_fields!(sim)
    end

    nlev = n_levels(sim.grid)
    saved_nlev == nlev || throw(ArgumentError("Checkpoint n_levels=$saved_nlev mismatch with grid n_levels=$nlev"))

    LingXiaoIO.read_level_mfs!(sim.center_B, d, "center_B")
    LingXiaoIO.read_level_mfs!(sim.node_E, d, "node_E")
    LingXiaoIO.read_level_mfs!(sim.node_B, d, "node_B")
    if sim isa HybridSimulation
        if !isempty(sim.center_Pe_state) && AMReX.vismf_exist(joinpath(d, "Level_0", "center_Pe_state"))
            LingXiaoIO.read_level_mfs!(sim.center_Pe_state, d, "center_Pe_state")
        end
        for s in 1:(nspec + 1)
            if !isempty(sim.node_plasma_prev[s]) && AMReX.vismf_exist(joinpath(d, "Level_0", "node_plasma_prev_$(s)"))
                LingXiaoIO.read_level_mfs!(sim.node_plasma_prev[s], d, "node_plasma_prev_$(s)")
            end
        end
        if !isempty(sim.center_hyp_phi)
            for lev in 0:(nlev - 1)
                phi_path = joinpath(d, "Level_$(lev)", "center_hyp_phi")
                if AMReX.vismf_exist(phi_path)
                    AMReX.vismf_read!(sim.center_hyp_phi[lev + 1], phi_path)
                    AMReX.fill_boundary!(sim.center_hyp_phi[lev + 1], geometry(sim.grid, lev))
                end
            end
        end
    elseif sim isa ImplicitPICSimulation
        for lev in 0:(nlev - 1)
            phi_path = joinpath(d, "Level_$(lev)", "center_hyp_phi")
            if AMReX.vismf_exist(phi_path)
                AMReX.vismf_read!(sim.center_hyp_phi[lev + 1], phi_path)
                AMReX.fill_boundary!(sim.center_hyp_phi[lev + 1], geometry(sim.grid, lev))
            end
        end
    end

    sim.time = parse(Float64, meta["time"])
    sim.step = parse(Int, meta["step"])

    for lev in 0:(nlev - 1)
        _apply_sim_center_B_bc!(sim, lev, sim.center_B[lev + 1]; time = sim.time)
        _apply_sim_node_B_bc!(sim, lev, sim.node_B[lev + 1]; time = sim.time)
        _apply_sim_node_E_bc!(sim, lev, sim.node_E[lev + 1]; time = sim.time)
        if sim isa HybridSimulation
            isempty(sim.center_Pe_state) || apply_pe_zero_gradient_bc!(sim.grid, lev, sim.center_Pe_state[lev + 1])
            for s in 1:(nspec + 1)
                isempty(sim.node_plasma_prev[s]) || AMReX.fill_boundary!(sim.node_plasma_prev[s][lev + 1], geometry(sim.grid, lev))
            end
        end
    end

    next_ids = [parse(Int64, strip(x)) for x in split(meta["next_ids"], ",") if !isempty(strip(x))]
    for s in 1:nspec
        AMReX.clear_particles!(sim.species[s].pc)
        empty!(sim.species[s].inject_flux_acc)
        AMReX.restart!(sim.species[s].pc, d, "species_$(s)")
        if s <= length(next_ids)
            sim.species[s].next_id = next_ids[s]
        end
    end

    # Refresh derived moments & ambipolar E
    if sim isa HybridSimulation
        sum_all_species_moments!(sim)
        compute_ambipolar_E!(sim)
    elseif sim isa ImplicitPICSimulation
        sum_implicit_species_moments!(sim)
        if sim.solver_cfg.correct_divE && sim.solver_cfg.divE_method === :center_mm
            cmm = _ensure_divE_cmm!(sim)
            cmm.initialized_old = false
            if sim.grid.is_gpu
                _gpu_deposit_divE_center_mm!(sim, cmm, true)
            else
                _deposit_divE_center_mm!(sim, cmm; charge_only = true)
            end
        end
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
    has_divb = !isempty(sim.center_div_B)
    for lev in 0:(n_levels(grid) - 1)
        cDivB = has_divb ? sim.center_div_B[lev + 1] : allocate_cell_mf(grid, lev, 1, 0)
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
    grid.is_gpu && return _gpu_species_ke_and_count(sp, grid)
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
                    vars = spec.vars, hdf5 = false, include_particles = spec.include_particles,
                    nodal = spec.nodal,
                )
            elseif spec.format == :amrex_hdf5
                write_sim_plotfile!(
                    sim, "$(spec.prefix)_$(tag)";
                    vars = spec.vars, hdf5 = true, include_particles = spec.include_particles,
                    nodal = spec.nodal,
                )
            elseif spec.format == :idl_out
                write_idl_out!(
                    sim, "$(spec.prefix)_n$(tag).out";
                    vars = spec.vars, real4 = spec.real4, lev = spec.lev, nodal = spec.nodal,
                    plot_min = spec.plot_min, plot_max = spec.plot_max,
                    headline = spec.headline,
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

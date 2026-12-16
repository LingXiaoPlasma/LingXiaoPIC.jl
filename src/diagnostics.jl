# Kinetic & Field Diagnostics: VDF Binning, Virtual Satellite Trajectories,
# and 1D / (k, ω) Spectral Dispersion Analysis

# ---------------------------------------------------------------------------
# 1. Phase-Space / Velocity Distribution Function (VDF) Binning
# ---------------------------------------------------------------------------

const _VDF_VALID_COMPONENTS = (:vx, :vy, :vz, :v, :ux, :uy, :uz, :u, :energy)

@inline function _validate_vdf_component(comp::Symbol)
    (comp in _VDF_VALID_COMPONENTS) || throw(
        ArgumentError("Unsupported VDF component :$comp (expected one of $_VDF_VALID_COMPONENTS)")
    )
    return nothing
end

@inline function _particle_scalar_quantity(
        comp::Symbol, up::Float64, vp::Float64, wp::Float64, relativistic::Bool
    )::Float64
    if relativistic
        u2 = up * up + vp * vp + wp * wp
        gamma = sqrt(1.0 + u2)
        if comp === :ux
            return up
        elseif comp === :uy
            return vp
        elseif comp === :uz
            return wp
        elseif comp === :u
            return sqrt(u2)
        elseif comp === :energy
            return u2 / (gamma + 1.0)
        end
        inv_g = 1.0 / gamma
        if comp === :vx
            return up * inv_g
        elseif comp === :vy
            return vp * inv_g
        elseif comp === :vz
            return wp * inv_g
        else # :v
            return sqrt(u2) * inv_g
        end
    else
        if comp === :vx || comp === :ux
            return up
        elseif comp === :vy || comp === :uy
            return vp
        elseif comp === :vz || comp === :uz
            return wp
        elseif comp === :energy
            return 0.5 * (up * up + vp * vp + wp * wp)
        else # :v or :u
            return sqrt(up * up + vp * vp + wp * wp)
        end
    end
end

@inline function _particle_vel_3d(
        up::Float64, vp::Float64, wp::Float64, relativistic::Bool
    )::NTuple{3, Float64}
    if relativistic
        inv_g = 1.0 / sqrt(1.0 + up * up + vp * vp + wp * wp)
        return (up * inv_g, vp * inv_g, wp * inv_g)
    else
        return (up, vp, wp)
    end
end

function _resolve_bin_bounds(
        loc_min::Float64, loc_max::Float64,
        vmin::Union{Nothing, Real}, vmax::Union{Nothing, Real};
        default_lo::Float64 = 0.0, default_hi::Float64 = 1.0,
    )::NTuple{2, Float64}
    is_mpi = AMReX.parallel_nprocs() > 1
    g_min = vmin === nothing ? (is_mpi ? Float64(AMReX.parallel_reduce_min_real(loc_min)) : loc_min) : Float64(vmin)
    g_max = vmax === nothing ? (is_mpi ? Float64(AMReX.parallel_reduce_max_real(loc_max)) : loc_max) : Float64(vmax)

    if !isfinite(g_min) || !isfinite(g_max)
        g_min = vmin === nothing ? default_lo : Float64(vmin)
        g_max = vmax === nothing ? max(default_hi, g_min + 1.0) : Float64(vmax)
    end
    if g_max <= g_min
        pad = max(1.0e-6, 0.05 * max(1.0, abs(g_min)))
        if vmin === nothing && vmax === nothing
            g_min -= pad
            g_max += pad
        elseif vmax === nothing
            g_max = g_min + 2.0 * pad
        elseif vmin === nothing
            g_min = g_max - 2.0 * pad
        else
            throw(ArgumentError("VDF histogram requires vmax > vmin (got vmin=$g_min, vmax=$g_max)"))
        end
    end
    return (g_min, g_max)
end

"""
    compute_vdf_1d(sp::PicParticles, grid::PICGrid;
                   component=:vx, nbins=64, vmin=nothing, vmax=nothing,
                   region=nothing, relativistic=false, normalize=true)
        -> (centers, edges, counts, weight_sum)

Compute a weight-accumulated (`|qp|`) 1D velocity/energy distribution function across all
valid particles of `sp` (optionally filtered to `region::AbstractGeoShape`) with full MPI
reduction. Supported `component`s: `:vx, :vy, :vz, :v, :ux, :uy, :uz, :u, :energy`.
When `normalize = true` and `weight_sum > 0`, `counts` is normalized to unit integral (`∑ counts * dv = 1`).
"""
function compute_vdf_1d(
        sp::PicParticles,
        grid::PICGrid;
        component::Symbol = :vx,
        nbins::Int = 64,
        vmin::Union{Nothing, Real} = nothing,
        vmax::Union{Nothing, Real} = nothing,
        region::Union{Nothing, AbstractGeoShape} = nothing,
        relativistic::Bool = false,
        normalize::Bool = true,
    )
    nbins >= 1 || throw(ArgumentError("compute_vdf_1d: nbins must be >= 1 (got $nbins)"))
    _validate_vdf_component(component)
    grid.is_gpu && return _gpu_compute_vdf_1d(sp, grid, component, nbins, vmin, vmax, region, relativistic, normalize)
    nlev = n_levels(grid)
    is_fake_2d = grid.is_fake_2d
    has_reg = region !== nothing

    loc_min = Inf
    loc_max = -Inf
    if vmin === nothing || vmax === nothing
        for lev in 0:(nlev - 1)
            AMReX.each_particle_tile(sp.pc, lev) do pti
                np = Int(AMReX.num_particles(pti))
                np == 0 && return
                idv = AMReX.idcpu_vec(pti)
                pxv, pyv, pzv = AMReX.pos_vecs(pti)
                upv = AMReX.real_vec(pti, iup_)
                vpv = AMReX.real_vec(pti, ivp_)
                wpv = AMReX.real_vec(pti, iwp_)
                @inbounds for p in 1:np
                    AMReX.is_valid_idcpu(idv[p]) || continue
                    if has_reg
                        zp = is_fake_2d ? 0.0 : pzv[p]
                        contains_point(region, pxv[p], pyv[p], zp) || continue
                    end
                    val = _particle_scalar_quantity(component, upv[p], vpv[p], wpv[p], relativistic)
                    val < loc_min && (loc_min = val)
                    val > loc_max && (loc_max = val)
                end
            end
        end
    end

    v_lo, v_hi = _resolve_bin_bounds(loc_min, loc_max, vmin, vmax)
    inv_dv = nbins / (v_hi - v_lo)
    buf = zeros(Float64, nbins + 1) # buf[1:nbins] = counts, buf[end] = weight_sum

    for lev in 0:(nlev - 1)
        AMReX.each_particle_tile(sp.pc, lev) do pti
            np = Int(AMReX.num_particles(pti))
            np == 0 && return
            idv = AMReX.idcpu_vec(pti)
            pxv, pyv, pzv = AMReX.pos_vecs(pti)
            qpv = AMReX.real_vec(pti, iqp_)
            upv = AMReX.real_vec(pti, iup_)
            vpv = AMReX.real_vec(pti, ivp_)
            wpv = AMReX.real_vec(pti, iwp_)
            @inbounds for p in 1:np
                AMReX.is_valid_idcpu(idv[p]) || continue
                if has_reg
                    zp = is_fake_2d ? 0.0 : pzv[p]
                    contains_point(region, pxv[p], pyv[p], zp) || continue
                end
                val = _particle_scalar_quantity(component, upv[p], vpv[p], wpv[p], relativistic)
                if v_lo <= val <= v_hi
                    idx = unsafe_trunc(Int, floor((val - v_lo) * inv_dv)) + 1
                    idx = clamp(idx, 1, nbins)
                    w = abs(qpv[p])
                    buf[idx] += w
                    buf[nbins + 1] += w
                end
            end
        end
    end

    if AMReX.parallel_nprocs() > 1
        AMReX.parallel_reduce_sum_real_vec!(buf)
    end

    counts = buf[1:nbins]
    weight_sum = buf[nbins + 1]
    edges = collect(range(v_lo, v_hi; length = nbins + 1))
    dv = (v_hi - v_lo) / nbins
    centers = Float64[(edges[i] + edges[i + 1]) * 0.5 for i in 1:nbins]
    if normalize && weight_sum > 0.0
        counts ./= (weight_sum * dv)
    end
    return (centers, edges, counts, weight_sum)
end

"""
    compute_vdf_2d(sp::PicParticles, grid::PICGrid;
                   comp1=:vx, comp2=:vy, nbins=(32, 32), range1=nothing, range2=nothing,
                   region=nothing, relativistic=false, normalize=true)
        -> (centers1, centers2, edges1, edges2, hist, weight_sum)

Compute a weight-accumulated (`|qp|`) 2D phase-space distribution `(comp1, comp2)` across all
valid particles of `sp` (optionally restricted to `region`) with MPI reduction.
"""
function compute_vdf_2d(
        sp::PicParticles,
        grid::PICGrid;
        comp1::Symbol = :vx,
        comp2::Symbol = :vy,
        nbins::NTuple{2, Int} = (32, 32),
        range1::Union{Nothing, NTuple{2, Real}} = nothing,
        range2::Union{Nothing, NTuple{2, Real}} = nothing,
        region::Union{Nothing, AbstractGeoShape} = nothing,
        relativistic::Bool = false,
        normalize::Bool = true,
    )
    nx, ny = nbins
    (nx >= 1 && ny >= 1) || throw(ArgumentError("compute_vdf_2d: nbins must be >= (1, 1) (got $nbins)"))
    _validate_vdf_component(comp1)
    _validate_vdf_component(comp2)
    grid.is_gpu && return _gpu_compute_vdf_2d(sp, grid, comp1, comp2, nbins, range1, range2, region, relativistic, normalize)
    nlev = n_levels(grid)
    is_fake_2d = grid.is_fake_2d
    has_reg = region !== nothing

    loc1_min = Inf
    loc1_max = -Inf
    loc2_min = Inf
    loc2_max = -Inf
    if range1 === nothing || range2 === nothing
        for lev in 0:(nlev - 1)
            AMReX.each_particle_tile(sp.pc, lev) do pti
                np = Int(AMReX.num_particles(pti))
                np == 0 && return
                idv = AMReX.idcpu_vec(pti)
                pxv, pyv, pzv = AMReX.pos_vecs(pti)
                upv = AMReX.real_vec(pti, iup_)
                vpv = AMReX.real_vec(pti, ivp_)
                wpv = AMReX.real_vec(pti, iwp_)
                @inbounds for p in 1:np
                    AMReX.is_valid_idcpu(idv[p]) || continue
                    if has_reg
                        zp = is_fake_2d ? 0.0 : pzv[p]
                        contains_point(region, pxv[p], pyv[p], zp) || continue
                    end
                    v1 = _particle_scalar_quantity(comp1, upv[p], vpv[p], wpv[p], relativistic)
                    v2 = _particle_scalar_quantity(comp2, upv[p], vpv[p], wpv[p], relativistic)
                    v1 < loc1_min && (loc1_min = v1)
                    v1 > loc1_max && (loc1_max = v1)
                    v2 < loc2_min && (loc2_min = v2)
                    v2 > loc2_max && (loc2_max = v2)
                end
            end
        end
    end

    r1_lo, r1_hi = _resolve_bin_bounds(
        loc1_min, loc1_max,
        range1 === nothing ? nothing : range1[1],
        range1 === nothing ? nothing : range1[2],
    )
    r2_lo, r2_hi = _resolve_bin_bounds(
        loc2_min, loc2_max,
        range2 === nothing ? nothing : range2[1],
        range2 === nothing ? nothing : range2[2],
    )

    inv_d1 = nx / (r1_hi - r1_lo)
    inv_d2 = ny / (r2_hi - r2_lo)
    ncells = nx * ny
    buf = zeros(Float64, ncells + 1)

    for lev in 0:(nlev - 1)
        AMReX.each_particle_tile(sp.pc, lev) do pti
            np = Int(AMReX.num_particles(pti))
            np == 0 && return
            idv = AMReX.idcpu_vec(pti)
            pxv, pyv, pzv = AMReX.pos_vecs(pti)
            qpv = AMReX.real_vec(pti, iqp_)
            upv = AMReX.real_vec(pti, iup_)
            vpv = AMReX.real_vec(pti, ivp_)
            wpv = AMReX.real_vec(pti, iwp_)
            @inbounds for p in 1:np
                AMReX.is_valid_idcpu(idv[p]) || continue
                if has_reg
                    zp = is_fake_2d ? 0.0 : pzv[p]
                    contains_point(region, pxv[p], pyv[p], zp) || continue
                end
                v1 = _particle_scalar_quantity(comp1, upv[p], vpv[p], wpv[p], relativistic)
                v2 = _particle_scalar_quantity(comp2, upv[p], vpv[p], wpv[p], relativistic)
                if (r1_lo <= v1 <= r1_hi) && (r2_lo <= v2 <= r2_hi)
                    ix = clamp(unsafe_trunc(Int, floor((v1 - r1_lo) * inv_d1)) + 1, 1, nx)
                    iy = clamp(unsafe_trunc(Int, floor((v2 - r2_lo) * inv_d2)) + 1, 1, ny)
                    w = abs(qpv[p])
                    buf[ix + (iy - 1) * nx] += w
                    buf[ncells + 1] += w
                end
            end
        end
    end

    if AMReX.parallel_nprocs() > 1
        AMReX.parallel_reduce_sum_real_vec!(buf)
    end

    hist = reshape(buf[1:ncells], nx, ny)
    weight_sum = buf[ncells + 1]
    edges1 = collect(range(r1_lo, r1_hi; length = nx + 1))
    edges2 = collect(range(r2_lo, r2_hi; length = ny + 1))
    centers1 = Float64[(edges1[i] + edges1[i + 1]) * 0.5 for i in 1:nx]
    centers2 = Float64[(edges2[j] + edges2[j + 1]) * 0.5 for j in 1:ny]
    if normalize && weight_sum > 0.0
        dv1 = (r1_hi - r1_lo) / nx
        dv2 = (r2_hi - r2_lo) / ny
        hist ./= (weight_sum * dv1 * dv2)
    end
    return (centers1, centers2, edges1, edges2, hist, weight_sum)
end

"""
    compute_vdf_par_perp(sp::PicParticles, grid::PICGrid, node_B::AbstractVector{<:AMReX.JlMultiFab};
                         nbins=(32, 32), vpar_range=nothing, vperp_range=nothing,
                         region=nothing, relativistic=false, normalize=true)
        -> (vpar_centers, vperp_centers, vpar_edges, vperp_edges, hist, weight_sum)

Bin particle velocities in the local magnetic-field-aligned frame `(v_∥, v_⊥)` by interpolating
`node_B` at each particle position (CIC), optionally filtered to `region`, with MPI reduction.
"""
function compute_vdf_par_perp(
        sp::PicParticles,
        grid::PICGrid,
        node_B::AbstractVector{<:AMReX.JlMultiFab};
        nbins::NTuple{2, Int} = (32, 32),
        vpar_range::Union{Nothing, NTuple{2, Real}} = nothing,
        vperp_range::Union{Nothing, NTuple{2, Real}} = nothing,
        region::Union{Nothing, AbstractGeoShape} = nothing,
        relativistic::Bool = false,
        normalize::Bool = true,
    )
    npar, nperp = nbins
    (npar >= 1 && nperp >= 1) || throw(ArgumentError("compute_vdf_par_perp: nbins must be >= (1, 1) (got $nbins)"))
    grid.is_gpu && return _gpu_compute_vdf_par_perp(sp, grid, node_B, nbins, vpar_range, vperp_range, region, relativistic, normalize)
    nlev = n_levels(grid)
    is_fake_2d = grid.is_fake_2d
    has_reg = region !== nothing

    loc_par_min = Inf
    loc_par_max = -Inf
    loc_perp_max = -Inf
    if vpar_range === nothing || vperp_range === nothing
        for lev in 0:(nlev - 1)
            plo = prob_lo(grid, lev)
            inv_dx = inv_cell_size(grid, lev)
            B_mf = node_B[lev + 1]
            AMReX.each_fab(B_mf) do mfi, _, B_arr
                gidx = Int(AMReX.grid_index(mfi))
                tidx = Int(AMReX.local_tile_index(mfi))
                np = Int(AMReX.tile_num_particles(sp.pc, Int32(lev), Int32(gidx), Int32(tidx)))
                np == 0 && return
                sv = AMReX.tile_soa_views(sp.pc, lev, gidx, tidx, Val(4), Val(0))
                idv = sv.idcpu
                pxv, pyv, pzv = sv.px, sv.py, sv.pz
                upv, vpv, wpv = sv.real[iup_], sv.real[ivp_], sv.real[iwp_]
                @inbounds for p in 1:np
                    AMReX.is_valid_idcpu(idv[p]) || continue
                    xp = pxv[p]
                    yp = pyv[p]
                    zp = is_fake_2d ? 0.0 : pzv[p]
                    if has_reg
                        contains_point(region, xp, yp, zp) || continue
                    end
                    vx, vy, vz = _particle_vel_3d(upv[p], vpv[p], wpv[p], relativistic)
                    (i0, j0, k0), _, w_cic = find_node_interpolation_cic(xp, yp, zp, plo, inv_dx, is_fake_2d)
                    bx, by, bz = interpolate_node_vector_cic(B_arr, i0, j0, k0, w_cic, is_fake_2d)
                    babs = sqrt(bx * bx + by * by + bz * bz)
                    v2 = vx * vx + vy * vy + vz * vz
                    vpar = babs > 1.0e-30 ? ((vx * bx + vy * by + vz * bz) / babs) : 0.0
                    vperp = sqrt(max(0.0, v2 - vpar * vpar))
                    vpar < loc_par_min && (loc_par_min = vpar)
                    vpar > loc_par_max && (loc_par_max = vpar)
                    vperp > loc_perp_max && (loc_perp_max = vperp)
                end
            end
        end
    end

    par_lo, par_hi = _resolve_bin_bounds(
        loc_par_min, loc_par_max,
        vpar_range === nothing ? nothing : vpar_range[1],
        vpar_range === nothing ? nothing : vpar_range[2],
    )
    perp_lo, perp_hi = _resolve_bin_bounds(
        0.0, loc_perp_max,
        vperp_range === nothing ? 0.0 : vperp_range[1],
        vperp_range === nothing ? nothing : vperp_range[2];
        default_lo = 0.0, default_hi = 1.0,
    )

    inv_dpar = npar / (par_hi - par_lo)
    inv_dperp = nperp / (perp_hi - perp_lo)
    ncells = npar * nperp
    buf = zeros(Float64, ncells + 1)

    for lev in 0:(nlev - 1)
        plo = prob_lo(grid, lev)
        inv_dx = inv_cell_size(grid, lev)
        B_mf = node_B[lev + 1]
        AMReX.each_fab(B_mf) do mfi, _, B_arr
            gidx = Int(AMReX.grid_index(mfi))
            tidx = Int(AMReX.local_tile_index(mfi))
            np = Int(AMReX.tile_num_particles(sp.pc, Int32(lev), Int32(gidx), Int32(tidx)))
            np == 0 && return
            sv = AMReX.tile_soa_views(sp.pc, lev, gidx, tidx, Val(4), Val(0))
            idv = sv.idcpu
            pxv, pyv, pzv = sv.px, sv.py, sv.pz
            qpv = sv.real[iqp_]
            upv, vpv, wpv = sv.real[iup_], sv.real[ivp_], sv.real[iwp_]
            @inbounds for p in 1:np
                AMReX.is_valid_idcpu(idv[p]) || continue
                xp = pxv[p]
                yp = pyv[p]
                zp = is_fake_2d ? 0.0 : pzv[p]
                if has_reg
                    contains_point(region, xp, yp, zp) || continue
                end
                vx, vy, vz = _particle_vel_3d(upv[p], vpv[p], wpv[p], relativistic)
                (i0, j0, k0), _, w_cic = find_node_interpolation_cic(xp, yp, zp, plo, inv_dx, is_fake_2d)
                bx, by, bz = interpolate_node_vector_cic(B_arr, i0, j0, k0, w_cic, is_fake_2d)
                babs = sqrt(bx * bx + by * by + bz * bz)
                v2 = vx * vx + vy * vy + vz * vz
                vpar = babs > 1.0e-30 ? ((vx * bx + vy * by + vz * bz) / babs) : 0.0
                vperp = sqrt(max(0.0, v2 - vpar * vpar))
                if (par_lo <= vpar <= par_hi) && (perp_lo <= vperp <= perp_hi)
                    ip = clamp(unsafe_trunc(Int, floor((vpar - par_lo) * inv_dpar)) + 1, 1, npar)
                    iq = clamp(unsafe_trunc(Int, floor((vperp - perp_lo) * inv_dperp)) + 1, 1, nperp)
                    w = abs(qpv[p])
                    buf[ip + (iq - 1) * npar] += w
                    buf[ncells + 1] += w
                end
            end
        end
    end

    if AMReX.parallel_nprocs() > 1
        AMReX.parallel_reduce_sum_real_vec!(buf)
    end

    hist = reshape(buf[1:ncells], npar, nperp)
    weight_sum = buf[ncells + 1]
    vpar_edges = collect(range(par_lo, par_hi; length = npar + 1))
    vperp_edges = collect(range(perp_lo, perp_hi; length = nperp + 1))
    vpar_centers = Float64[(vpar_edges[i] + vpar_edges[i + 1]) * 0.5 for i in 1:npar]
    vperp_centers = Float64[(vperp_edges[j] + vperp_edges[j + 1]) * 0.5 for j in 1:nperp]
    if normalize && weight_sum > 0.0
        dvpar = (par_hi - par_lo) / npar
        dvperp = (perp_hi - perp_lo) / nperp
        hist ./= (weight_sum * dvpar * dvperp)
    end
    return (vpar_centers, vperp_centers, vpar_edges, vperp_edges, hist, weight_sum)
end

# ---------------------------------------------------------------------------
# 2. Virtual Satellite / Spacecraft Trajectory Sampler
# ---------------------------------------------------------------------------

"""
    VirtualSatelliteRecord

Single time sample along a virtual spacecraft trajectory holding position `pos`,
fields `(B, E)`, total plasma mass density `rho`, bulk velocity `u_bulk`, and
diagonal pressure tensor components `P_diag = (Pxx, Pyy, Pzz)`.
"""
struct VirtualSatelliteRecord
    time::Float64
    pos::NTuple{3, Float64}
    B::NTuple{3, Float64}
    E::NTuple{3, Float64}
    rho::Float64
    u_bulk::NTuple{3, Float64}
    P_diag::NTuple{3, Float64}
end

"""
    VirtualSatelliteTracker(pos_or_fn; name="satellite", dn=1, dt=0.0)

In-situ spacecraft trajectory diagnostic tracking local `(B, E, rho, u_bulk, P_diag)` on an
`EventSchedule` across AMR levels and MPI ranks. `pos_or_fn` may be a stationary
`NTuple{3, Real}` position or a callable `t -> (x, y, z)`.
"""
mutable struct VirtualSatelliteTracker{FT}
    name::String
    trajectory::FT
    schedule::EventSchedule
    records::Vector{VirtualSatelliteRecord}
end

function VirtualSatelliteTracker(
        pos_or_fn::FT;
        name::AbstractString = "satellite",
        dn::Int = 1,
        dt::Real = 0.0,
    ) where {FT}
    sched = EventSchedule(; dn = dn, dt = Float64(dt))
    return VirtualSatelliteTracker{FT}(String(name), pos_or_fn, sched, VirtualSatelliteRecord[])
end

@inline Base.@propagate_inbounds function _interp_node_scalar_cic(
        arr, i0::Int, j0::Int, k0::Int, weights, is_fake_2d::Bool, comp::Int
    )::Float64
    w_lo, w_hi = weights
    w000, w100, w010, w110 = w_lo
    val = w000 * arr[i0, j0, k0, comp] +
          w100 * arr[i0 + 1, j0, k0, comp] +
          w010 * arr[i0, j0 + 1, k0, comp] +
          w110 * arr[i0 + 1, j0 + 1, k0, comp]
    if !is_fake_2d
        w001, w101, w011, w111 = w_hi
        k1 = k0 + 1
        val += w001 * arr[i0, j0, k1, comp] +
               w101 * arr[i0 + 1, j0, k1, comp] +
               w011 * arr[i0, j0 + 1, k1, comp] +
               w111 * arr[i0 + 1, j0 + 1, k1, comp]
    end
    return val
end

"""
    sample_virtual_satellite!(tracker::VirtualSatelliteTracker, sim; force=false) -> Union{Nothing, VirtualSatelliteRecord}

Sample the simulation fields and total plasma moments at `tracker`'s current trajectory
position when `tracker.schedule` triggers (or `force = true`), using the finest covering AMR
level and MPI reduction across ranks. Appends the record to `tracker.records` and returns it.
"""
function sample_virtual_satellite!(
        tracker::VirtualSatelliteTracker,
        sim::Union{HybridSimulation, ImplicitPICSimulation, ExplicitPICSimulation};
        force::Bool = false,
    )::Union{Nothing, VirtualSatelliteRecord}
    is_time_to!(tracker.schedule, sim.step, sim.time; force = force) || return nothing

    grid = sim.grid
    pos_raw = tracker.trajectory isa Tuple ? tracker.trajectory : tracker.trajectory(sim.time)
    x = Float64(pos_raw[1])
    y = Float64(pos_raw[2])
    z = grid.is_fake_2d ? 0.0 : Float64(pos_raw[3])
    pos = (x, y, z)

    nlev = n_levels(grid)
    is_fake_2d = grid.is_fake_2d
    is_mpi = AMReX.parallel_nprocs() > 1
    Bl = lorentz_node_B(sim)
    mom_tot = sim.node_plasma[end]
    cs_all = grid.cell_status

    buf = zeros(Float64, 14) # [found, bx, by, bz, ex, ey, ez, rho, mx, my, mz, pxx, pyy, pzz]

    for lev in (nlev - 1):-1:0
        plo = prob_lo(grid, lev)
        inv_dx = inv_cell_size(grid, lev)
        drx, dry, drz = grid.domain_bounds[lev + 1]
        ix = clamp(unsafe_trunc(Int, floor((x - plo[1]) * inv_dx[1])), first(drx), last(drx))
        iy = clamp(unsafe_trunc(Int, floor((y - plo[2]) * inv_dx[2])), first(dry), last(dry))
        iz = is_fake_2d ? first(drz) : clamp(unsafe_trunc(Int, floor((z - plo[3]) * inv_dx[3])), first(drz), last(drz))

        B_mf = Bl[lev + 1]
        E_mf = sim.node_E[lev + 1]
        M_mf = mom_tot[lev + 1]
        cs_mf = cs_all[lev + 1]
        local_found = false

        if grid.is_gpu
            _gpu_sample_virtual_satellite!(buf, grid, B_mf, E_mf, M_mf, cs_mf, lev, x, y, z)
            local_found = buf[1] > 0.0
        else
            AMReX.each_fab(B_mf) do mfi, vbx, B_arr
                local_found && return
                rx, ry, rz = AMReX.bounds(vbx)
                if (ix in rx) && (iy in ry) && (is_fake_2d || (iz in rz))
                    st_arr = AMReX.iarray4(cs_mf, mfi)
                    @inbounds st = st_arr[ix, iy, iz, 1]
                    Bit.is_refined(st) && return

                    E_arr = AMReX.array4(E_mf, mfi)
                    M_arr = AMReX.array4(M_mf, mfi)
                    (i0, j0, k0), _, w_cic = find_node_interpolation_cic(x, y, z, plo, inv_dx, is_fake_2d)
                    @inbounds begin
                        bx, by, bz = interpolate_node_vector_cic(B_arr, i0, j0, k0, w_cic, is_fake_2d)
                        ex, ey, ez = interpolate_node_vector_cic(E_arr, i0, j0, k0, w_cic, is_fake_2d)
                        rho = _interp_node_scalar_cic(M_arr, i0, j0, k0, w_cic, is_fake_2d, iRho_)
                        mx = _interp_node_scalar_cic(M_arr, i0, j0, k0, w_cic, is_fake_2d, iMx_)
                        my = _interp_node_scalar_cic(M_arr, i0, j0, k0, w_cic, is_fake_2d, iMy_)
                        mz = _interp_node_scalar_cic(M_arr, i0, j0, k0, w_cic, is_fake_2d, iMz_)
                        pxx = _interp_node_scalar_cic(M_arr, i0, j0, k0, w_cic, is_fake_2d, iPxx_)
                        pyy = _interp_node_scalar_cic(M_arr, i0, j0, k0, w_cic, is_fake_2d, iPyy_)
                        pzz = _interp_node_scalar_cic(M_arr, i0, j0, k0, w_cic, is_fake_2d, iPzz_)
                    end
                    buf[1] = 1.0
                    buf[2] = bx; buf[3] = by; buf[4] = bz
                    buf[5] = ex; buf[6] = ey; buf[7] = ez
                    buf[8] = rho
                    buf[9] = mx; buf[10] = my; buf[11] = mz
                    buf[12] = pxx; buf[13] = pyy; buf[14] = pzz
                    local_found = true
                end
            end
        end

        glob_found = is_mpi ? Int(AMReX.parallel_reduce_sum_long(Int64(local_found))) : Int(local_found)
        if glob_found > 0
            break
        end
    end

    if is_mpi
        AMReX.parallel_reduce_sum_real_vec!(buf)
    end

    found = buf[1]
    if found > 0.0
        inv_f = 1.0 / found
        B = (buf[2] * inv_f, buf[3] * inv_f, buf[4] * inv_f)
        E = (buf[5] * inv_f, buf[6] * inv_f, buf[7] * inv_f)
        rho = buf[8] * inv_f
        mx = buf[9] * inv_f
        my = buf[10] * inv_f
        mz = buf[11] * inv_f
        u_bulk = abs(rho) > 1.0e-30 ? (mx / rho, my / rho, mz / rho) : (0.0, 0.0, 0.0)
        P_diag = (buf[12] * inv_f, buf[13] * inv_f, buf[14] * inv_f)
    else
        B = (0.0, 0.0, 0.0)
        E = (0.0, 0.0, 0.0)
        rho = 0.0
        u_bulk = (0.0, 0.0, 0.0)
        P_diag = (0.0, 0.0, 0.0)
    end

    rec = VirtualSatelliteRecord(sim.time, pos, B, E, rho, u_bulk, P_diag)
    push!(tracker.records, rec)
    return rec
end

# ---------------------------------------------------------------------------
# 3. Spectral Diagnostics (Pure-Julia 1D Power Spectrum & Dispersion ω-k)
# ---------------------------------------------------------------------------

function _fft_1d(x::AbstractVector{ComplexF64}; inverse::Bool = false)::Vector{ComplexF64}
    n = length(x)
    out = Vector{ComplexF64}(x)
    n <= 1 && return out
    sgn = inverse ? 1.0 : -1.0

    if ispow2(n)
        # Bit-reversal permutation
        j = 1
        for i in 1:n
            if i < j
                out[i], out[j] = out[j], out[i]
            end
            m = n >> 1
            while m >= 1 && j > m
                j -= m
                m >>= 1
            end
            j += m
        end
        # Iterative Cooley-Tukey butterflies
        len = 2
        while len <= n
            half = len >> 1
            ang = sgn * (2π / len)
            s, c = sincos(ang)
            wlen = ComplexF64(c, s)
            for i in 1:len:n
                w = ComplexF64(1.0, 0.0)
                @inbounds for k in 0:(half - 1)
                    u = out[i + k]
                    v = out[i + k + half] * w
                    out[i + k] = u + v
                    out[i + k + half] = u - v
                    w *= wlen
                end
            end
            len <<= 1
        end
    else
        y = Vector{ComplexF64}(undef, n)
        base_ang = sgn * (2π / n)
        @inbounds for k in 0:(n - 1)
            acc = ComplexF64(0.0, 0.0)
            for m in 0:(n - 1)
                s, c = sincos(base_ang * k * m)
                acc += out[m + 1] * ComplexF64(c, s)
            end
            y[k + 1] = acc
        end
        out = y
    end

    if inverse
        out ./= n
    end
    return out
end

function _extract_level_component_mpi(
        grid::PICGrid, mf::AMReX.JlMultiFab; lev::Int = 0, comp::Int = 1
    )
    dom = AMReX.domain(geometry(grid, lev))
    rx_d, ry_d, rz_d = AMReX.bounds(dom)
    nx_c, ny_c, nz_c = length(rx_d), length(ry_d), length(rz_d)
    b0 = AMReX.get_box(AMReX.box_array(mf), Int32(0))
    nod_x = Bool(AMReX.is_nodal(b0, Int32(0)))
    nod_y = Bool(AMReX.is_nodal(b0, Int32(1)))
    nod_z = !grid.is_fake_2d && Bool(AMReX.is_nodal(b0, Int32(2)))

    per = grid.config.is_periodic
    nx = (nod_x && !per[1]) ? (nx_c + 1) : nx_c
    ny = (nod_y && !per[2]) ? (ny_c + 1) : ny_c
    nz = grid.is_fake_2d ? 1 : ((nod_z && !per[3]) ? (nz_c + 1) : nz_c)

    i_off, j_off, k_off = first(rx_d), first(ry_d), first(rz_d)
    data = zeros(Float64, nx, ny, nz)
    counts = zeros(Float64, nx, ny, nz)

    src_mf = mf
    src_comp = comp
    if !AMReX.is_host_accessible(mf)
        pinned = AMReX.pinned_multifab(mf; ncomp = 1, nghost = 0)
        AMReX.copy_mf_to_host!(pinned, mf; scomp = comp - 1, dcomp = 0, ncomp = 1, nghost = 0, sync = true)
        src_mf = pinned
        src_comp = 1
    end

    AMReX.each_fab(src_mf) do _, vbx, arr
        rx, ry, rz = AMReX.bounds(vbx)
        @inbounds for k in rz, j in ry, i in rx
            ii = i - i_off + 1
            jj = j - j_off + 1
            kk = grid.is_fake_2d ? 1 : (k - k_off + 1)
            if (1 <= ii <= nx) && (1 <= jj <= ny) && (1 <= kk <= nz)
                data[ii, jj, kk] += arr[i, j, grid.is_fake_2d ? 0 : k, src_comp]
                counts[ii, jj, kk] += 1.0
            end
        end
    end

    if AMReX.parallel_nprocs() > 1
        AMReX.parallel_reduce_sum_real_vec!(vec(data))
        AMReX.parallel_reduce_sum_real_vec!(vec(counts))
    end
    @inbounds for idx in eachindex(data)
        c = counts[idx]
        if c > 0.0
            data[idx] /= c
        end
    end
    return data
end

"""
    compute_power_spectrum_1d(grid::PICGrid, mf::AMReX.JlMultiFab;
                              axis=1, comp=1, lev=0, slice_index=nothing,
                              detrend=true, hann_window=false)
        -> (; k, power)

Compute the 1D spatial Fourier power spectrum `|f̂(k)|² / N²` along `axis ∈ (1, 2, 3)` for
component `comp` of `mf` on AMR level `lev`. On periodic nodal grids, the redundant endpoint
node is omitted so `N` equals the number of periodic cells along `axis`. When
`slice_index === nothing`, transverse axes are averaged before transforming; otherwise
`slice_index = (idx_trans_1, idx_trans_2)` selects a single transverse line.
"""
function compute_power_spectrum_1d(
        grid::PICGrid,
        mf::AMReX.JlMultiFab;
        axis::Int = 1,
        comp::Int = 1,
        lev::Int = 0,
        slice_index::Union{Nothing, NTuple{2, Int}} = nothing,
        detrend::Bool = true,
        hann_window::Bool = false,
    )
    (1 <= axis <= 3) || throw(ArgumentError("compute_power_spectrum_1d: axis must be 1, 2, or 3 (got $axis)"))
    !(grid.is_fake_2d && axis == 3) || throw(ArgumentError("compute_power_spectrum_1d: axis=3 invalid on fake-2D grid"))

    data = _extract_level_component_mpi(grid, mf; lev = lev, comp = comp)
    nx, ny, nz = size(data)
    dx_ax = cell_size(grid, lev)[axis]

    if axis == 1
        N = nx
        sig = Vector{Float64}(undef, N)
        if slice_index === nothing
            inv_t = 1.0 / (ny * nz)
            @inbounds for i in 1:N
                s = 0.0
                for k in 1:nz, j in 1:ny
                    s += data[i, j, k]
                end
                sig[i] = s * inv_t
            end
        else
            j0 = clamp(slice_index[1], 1, ny)
            k0 = clamp(slice_index[2], 1, nz)
            @inbounds for i in 1:N
                sig[i] = data[i, j0, k0]
            end
        end
    elseif axis == 2
        N = ny
        sig = Vector{Float64}(undef, N)
        if slice_index === nothing
            inv_t = 1.0 / (nx * nz)
            @inbounds for j in 1:N
                s = 0.0
                for k in 1:nz, i in 1:nx
                    s += data[i, j, k]
                end
                sig[j] = s * inv_t
            end
        else
            i0 = clamp(slice_index[1], 1, nx)
            k0 = clamp(slice_index[2], 1, nz)
            @inbounds for j in 1:N
                sig[j] = data[i0, j, k0]
            end
        end
    else
        N = nz
        sig = Vector{Float64}(undef, N)
        if slice_index === nothing
            inv_t = 1.0 / (nx * ny)
            @inbounds for k in 1:N
                s = 0.0
                for j in 1:ny, i in 1:nx
                    s += data[i, j, k]
                end
                sig[k] = s * inv_t
            end
        else
            i0 = clamp(slice_index[1], 1, nx)
            j0 = clamp(slice_index[2], 1, ny)
            @inbounds for k in 1:N
                sig[k] = data[i0, j0, k]
            end
        end
    end

    if detrend && N > 0
        m = sum(sig) / N
        sig .-= m
    end
    if hann_window && N > 1
        @inbounds for i in 1:N
            w = 0.5 * (1.0 - cos(2π * (i - 1) / N))
            sig[i] *= w
        end
    end

    F = _fft_1d(ComplexF64.(sig); inverse = false)
    nk = div(N, 2) + 1
    k_vec = Float64[2π * m / (N * dx_ax) for m in 0:(nk - 1)]
    inv_n2 = 1.0 / (N * N)
    power = Float64[abs2(F[m + 1]) * inv_n2 for m in 0:(nk - 1)]
    return (k = k_vec, power = power)
end

"""
    compute_dispersion_wk(snapshots::AbstractMatrix{<:Real}, dx::Real, dt::Real;
                          detrend=true, hann_window=true) -> (; k, omega, power)

Compute the 2D space-time dispersion spectrum `P(k, ω)` from a `(N_x, N_t)` space-time
snapshot matrix sampled at spacing `(dx, dt)`. Spatial transform uses `exp(-i k x)` and
temporal transform uses `exp(+i ω t)`, so a forward-propagating wave `cos(k0*x - ω0*t)` peaks
at `(k = +k0, ω = +ω0)`. Returns centered `k ∈ [-π/dx, π/dx)`, non-negative `ω ∈ [0, π/dt]`,
and `power` matrix of size `(N_x, div(N_t, 2) + 1)`.
"""
function compute_dispersion_wk(
        snapshots::AbstractMatrix{<:Real},
        dx::Real,
        dt::Real;
        detrend::Bool = true,
        hann_window::Bool = true,
    )
    nx, nt = size(snapshots)
    (nx >= 2 && nt >= 2) || throw(ArgumentError("compute_dispersion_wk: snapshots must be at least 2×2 (got $(size(snapshots)))"))
    (dx > 0.0 && dt > 0.0) || throw(ArgumentError("compute_dispersion_wk: dx and dt must be positive"))

    work = Matrix{ComplexF64}(undef, nx, nt)
    mean_val = detrend ? (sum(Float64, snapshots) / (nx * nt)) : 0.0
    @inbounds for t in 1:nt
        wt = hann_window ? (0.5 * (1.0 - cos(2π * (t - 1) / nt))) : 1.0
        for x in 1:nx
            wx = hann_window ? (0.5 * (1.0 - cos(2π * (x - 1) / nx))) : 1.0
            work[x, t] = ComplexF64((Float64(snapshots[x, t]) - mean_val) * wx * wt, 0.0)
        end
    end

    # 1. Forward FFT along x: exp(-i k x)
    @inbounds for t in 1:nt
        col = _fft_1d(view(work, :, t); inverse = false)
        for x in 1:nx
            work[x, t] = col[x]
        end
    end

    # 2. Opposite-sign FFT along t: exp(+i ω t) (scale back by nt to match raw sum amplitude)
    @inbounds for x in 1:nx
        row = _fft_1d(ComplexF64[work[x, t] for t in 1:nt]; inverse = true)
        for t in 1:nt
            work[x, t] = row[t] * nt
        end
    end

    # Shift k to [-div(nx,2), ..., nx - 1 - div(nx,2)]
    n_neg = div(nx, 2)
    k_idx = collect((-n_neg):(nx - 1 - n_neg))
    k_vec = Float64[2π * m / (nx * Float64(dx)) for m in k_idx]

    n_omega = div(nt, 2) + 1
    omega_vec = Float64[2π * m / (nt * Float64(dt)) for m in 0:(n_omega - 1)]

    inv_n2 = 1.0 / ((nx * nt)^2)
    power = Matrix{Float64}(undef, nx, n_omega)
    @inbounds for (ik, m) in enumerate(k_idx)
        raw_x = mod(m, nx) + 1
        for iw in 1:n_omega
            power[ik, iw] = abs2(work[raw_x, iw]) * inv_n2
        end
    end
    return (k = k_vec, omega = omega_vec, power = power)
end

# ---------------------------------------------------------------------------
# 4. Process Heap / Memory Reclamation
# ---------------------------------------------------------------------------

"""
    reclaim_memory!(; gc::Bool = true) -> Bool

Force a full garbage collection (when `gc = true`) and, on Linux with glibc, call
`malloc_trim(0)` to return unused C/LLVM/JIT heap pages to the operating system.
Recommended once after step 1 (post-JIT warmup) on memory-constrained MPI runs.
Returns `true` if glibc reported releasing memory, `false` otherwise (and on
non-Linux platforms).
"""
function reclaim_memory!(; gc::Bool = true)::Bool
    gc && GC.gc(true)
    @static if Sys.islinux()
        try
            return ccall(:malloc_trim, Cint, (Csize_t,), 0) != 0
        catch
            return false
        end
    end
    return false
end

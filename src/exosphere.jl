# Neutral exosphere and EUV attenuation (delegating core math to Exosphere.jl).
#
# Physical inputs (n0 [m^-3], H [m], σ [m^2], T [K], ...) are converted once by
# `to_config(us, spec)` / unit-aware constructors, while `Exosphere.jl` supplies
# `NeutralComponentCode`, `ShadowCylinder`, `OpticalDepth`, `ExosphereModel`,
# `chapman_function`, `photo_attenuation`, and `integrate_exosphere_box!`.

"""
    NeutralComponent(; profile=:exponential, n0, H=nothing, k=0.0, T, name="neutral")

Physical spec of one neutral exosphere component with base density `n0` at the planet
radius ``R_p`` and temperature `T` (the temperature of the ions it produces):

- `:exponential`: ``n = n_0 e^{-(r-R_p)/H}`` (`H` length; local scale height `H`),
- `:powerlaw`: ``n = n_0 (R_p/r)^k`` (scale height `r/k`),
- `:chamberlain`: ``n = n_0 \\exp[-H(1/R_p - 1/r)]`` (`H` length; scale height `r^2/H`).
"""
Base.@kwdef struct NeutralComponent{TN, TH, TT}
    profile::Symbol = :exponential
    n0::TN
    H::TH = nothing
    k::Float64 = 0.0
    T::TT
    name::String = "neutral"
end

function to_config(us::AbstractUnitSystem, c::NeutralComponent)::NeutralComponentCode
    H = c.H === nothing ? 0.0 : to_code(us, :length, c.H)
    T0 = to_code(us, :temperature, c.T)
    return NeutralComponentCode(c.profile, to_code(us, :number_density, c.n0), H, c.k, T0, c.name)
end

"""
    shadow_cylinder(us::AbstractUnitSystem; solar_dir, radius, half_height) -> ShadowCylinder

Unit-converting builder for [`Exosphere.ShadowCylinder`](@ref).
"""
function shadow_cylinder(us::AbstractUnitSystem; solar_dir, radius, half_height)
    d = SVector{3, Float64}(_vec3(solar_dir))
    norm(d) > 0 || throw(ArgumentError("shadow_cylinder: solar_dir must be non-zero"))
    return ShadowCylinder(d / norm(d), to_code(us, :length, radius), to_code(us, :length, half_height))
end

"""
    optical_depth(us::AbstractUnitSystem; cross_sections, solar_dir, scale_heights=nothing, chapman=false, ...) -> OpticalDepth

Unit-converting builder for [`Exosphere.OpticalDepth`](@ref).
"""
function optical_depth(
        us::AbstractUnitSystem; cross_sections, solar_dir, scale_heights = nothing, chapman::Bool = false,
        min_production = nothing, tau_floor::Real = 6.0e-3, tau_cutoff::Real = 11.5,
        cos_sza_floor::Real = 5.0e-4, chapman_tau_max::Real = 13.8, chapman_component = nothing
    )
    σ = Float64[to_code(us, :cross_section, s) for s in cross_sections]
    H = scale_heights === nothing ? fill(-1.0, length(σ)) :
        Float64[h === nothing ? -1.0 : to_code(us, :length, h) for h in scale_heights]
    return OpticalDepth(
        ;
        cross_sections = σ,
        solar_dir = _vec3(solar_dir),
        scale_heights = H,
        chapman = chapman,
        min_production = min_production,
        tau_floor = tau_floor,
        tau_cutoff = tau_cutoff,
        cos_sza_floor = cos_sza_floor,
        chapman_tau_max = chapman_tau_max,
        chapman_component = chapman_component,
    )
end

"""
    exosphere(us; planet_radius, components, center=(0,0,0), shadow=nothing, optical_depth=nothing,
              inner_radius=nothing, photochem_radius=nothing) -> ExosphereModel

Build a code-unit [`ExosphereModel`](@ref) from physical specs ([`NeutralComponent`](@ref),
[`shadow_cylinder`](@ref), [`optical_depth`](@ref)). Shadow cylinder and optical depth are
alternative models of the same physics and cannot be combined.
"""
function exosphere(
        us::AbstractUnitSystem; planet_radius, components, center = (0.0, 0.0, 0.0),
        shadow::Union{Nothing, ShadowCylinder} = nothing,
        optical_depth::Union{Nothing, OpticalDepth} = nothing,
        inner_radius = nothing, photochem_radius = nothing
    )
    comps = NeutralComponentCode[to_config(us, c) for c in components]
    return build_exosphere_model(
        ;
        planet_radius = to_code(us, :length, planet_radius),
        components = comps,
        center = to_code(us, :length, _vec3(center)),
        shadow = shadow,
        optical_depth = optical_depth,
        inner_radius = inner_radius === nothing ? 0.0 : to_code(us, :length, inner_radius),
        photochem_radius = photochem_radius === nothing ? 0.0 : to_code(us, :length, photochem_radius),
    )
end

"""
    build_neutral_average(grid, exo) -> Vector{MultiFab}

Per level nodal MultiFab with `3nC + 1` components: dual-cell averages ⟨n_c⟩,
⟨n_c·att⟩ above the photochemical boundary, ⟨n_c⟩ above it, and the plasma (outside
body) volume fraction of the dual cell. This prevents an unresolved thin atmosphere from
aliasing with the grid.
"""
function build_neutral_average(grid::PICGrid, exo::ExosphereModel)
    nC = n_components(exo)
    out = [allocate_node_mf(grid, l, 3nC + 1) for l in 0:(n_levels(grid) - 1)]
    rcut = max(exo.inner_radius, exo.Rp)
    rprod = max(rcut, exo.photochem_radius)
    sumN = zeros(nC); sumNA = zeros(nC); prodN = zeros(nC); prodNA = zeros(nC)
    dN = zeros(nC); dNA = zeros(nC)
    for lev in 0:(n_levels(grid) - 1)
        plo = prob_lo(grid, lev)
        dx = cell_size(grid, lev)
        ndimf = grid.is_fake_2d ? 2 : 3
        hbox = SVector{3, Float64}(ntuple(d -> d <= ndimf ? dx[d] : 0.0, 3))
        vbox = prod(hbox[1:ndimf])
        dom = AMReX.domain(geometry(grid, lev))
        rxd, ryd, rzd = AMReX.bounds(dom)
        nhi = (last(rxd) + 1, last(ryd) + 1, last(rzd) + 1)
        fill_mf = grid.is_gpu ? AMReX.pinned_multifab(out[lev + 1]; nghost = 0) : out[lev + 1]
        AMReX.each_fab(fill_mf) do mfi, vbx, arr
            rx, ry, rz = AMReX.bounds(vbx)
            for k in rz, j in ry, i in rx
                idx = (i, j, k)
                idx = ntuple(d -> (grid.config.is_periodic[d] && idx[d] == nhi[d]) ? 0 : idx[d], 3)
                cvec = SVector{3, Float64}(ntuple(d -> d <= ndimf ? plo[d] + idx[d] * dx[d] - exo.center[d] : 0.0, 3))
                fill!(sumN, 0.0); fill!(sumNA, 0.0)
                vout = integrate_exosphere_box!(sumN, sumNA, exo, cvec, hbox, 0, rcut)
                vpl = vout
                if exo.inner_radius <= 0
                    vpl = vbox
                elseif rcut > exo.inner_radius
                    fill!(dN, 0.0); fill!(dNA, 0.0)
                    vpl = integrate_exosphere_box!(dN, dNA, exo, cvec, hbox, 0, exo.inner_radius)
                end
                if rprod > rcut
                    fill!(prodN, 0.0); fill!(prodNA, 0.0)
                    integrate_exosphere_box!(prodN, prodNA, exo, cvec, hbox, 0, rprod)
                else
                    prodN .= sumN
                    prodNA .= sumNA
                end
                for c in 1:nC
                    arr[i, j, k, c] = sumN[c] / vbox
                    arr[i, j, k, nC + c] = prodNA[c] / vbox
                    arr[i, j, k, 2nC + c] = prodN[c] / vbox
                end
                arr[i, j, k, 3nC + 1] = vpl / vbox
            end
        end
        if grid.is_gpu
            AMReX.copy_mf_to_device!(out[lev + 1], fill_mf; nghost = 0, sync = true)
        end
        AMReX.fill_boundary!(out[lev + 1], geometry(grid, lev))
    end
    return out
end

@noinline function _fill_neutral_average_mf!(
        fill_mf::AMReX.JlMultiFab,
        plo::NTuple{3, Float64},
        dx::NTuple{3, Float64},
        exo::Exosphere.AbstractNeutralModel,
        use_body::Bool,
        bc::NTuple{3, Float64},
        br2::Float64,
        bshape::BS,
        bblo::NTuple{3, Float64},
        bbhi::NTuple{3, Float64},
        is_fake_2d::Bool,
        nC::Int,
    ) where {BS <: Union{Nothing, AbstractGeoShape}}
    AMReX.each_fab(fill_mf) do _, vbx, arr
        rx, ry, rz = AMReX.bounds(vbx)
        @inbounds for k in rz, j in ry, i in rx
            xn = plo[1] + i * dx[1]
            yn = plo[2] + j * dx[2]
            zn = is_fake_2d ? 0.0 : (plo[3] + k * dx[3])
            pos = SVector{3, Float64}(xn, yn, zn)
            att = Float64(Exosphere.photo_attenuation(exo, pos))
            zb = is_fake_2d ? bc[3] : zn
            frac = (use_body && _point_inside_body(xn, yn, zb, bc, br2, bshape, bblo, bbhi, is_fake_2d)) ? 0.0 : 1.0
            for c in 1:nC
                ns = Exosphere.neutral_state(exo, pos; species = c)
                nc_val = Float64(ns.n) * frac
                arr[i, j, k, c] = nc_val
                arr[i, j, k, nC + c] = nc_val * att
                arr[i, j, k, 2nC + c] = nc_val
            end
            arr[i, j, k, 3nC + 1] = frac
        end
    end
    return nothing
end

function build_neutral_average(grid::PICGrid, exo::Exosphere.AbstractNeutralModel)
    nC = n_components(exo)
    out = [allocate_node_mf(grid, l, 3nC + 1) for l in 0:(n_levels(grid) - 1)]
    use_body = grid.config.use_body
    bc = grid.config.body_center
    br2 = grid.config.body_radius^2
    bshape = grid.body_shape_eff
    bblo = grid.body_aabb_lo
    bbhi = grid.body_aabb_hi
    is_f2d = grid.is_fake_2d
    for lev in 0:(n_levels(grid) - 1)
        plo = prob_lo(grid, lev)
        dx = cell_size(grid, lev)
        fill_mf = grid.is_gpu ? AMReX.pinned_multifab(out[lev + 1]; nghost = 0) : out[lev + 1]
        _fill_neutral_average_mf!(fill_mf, plo, dx, exo, use_body, bc, br2, bshape, bblo, bbhi, is_f2d, nC)
        if grid.is_gpu
            AMReX.copy_mf_to_device!(out[lev + 1], fill_mf; nghost = 0, sync = true)
        end
        AMReX.fill_boundary!(out[lev + 1], geometry(grid, lev))
    end
    return out
end

"""
    build_neutral_kinematics(grid, exo) -> Vector{MultiFab}

Per-level nodal MultiFab with `4 * nC` components storing `(u_nx, u_ny, u_nz, T_n)` for each
neutral species `c = 1:nC` queried from `exo`.
"""
function build_neutral_kinematics(grid::PICGrid, exo::Exosphere.AbstractNeutralModel)
    nC = n_components(exo)
    out = [allocate_node_mf(grid, l, 4 * nC) for l in 0:(n_levels(grid) - 1)]
    for lev in 0:(n_levels(grid) - 1)
        plo = prob_lo(grid, lev)
        dx = cell_size(grid, lev)
        fill_mf = grid.is_gpu ? AMReX.pinned_multifab(out[lev + 1]; nghost = 0) : out[lev + 1]
        AMReX.each_fab(fill_mf) do _, vbx, arr
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for k in rz, j in ry, i in rx
                xn = plo[1] + i * dx[1]
                yn = plo[2] + j * dx[2]
                zn = grid.is_fake_2d ? 0.0 : (plo[3] + k * dx[3])
                pos = SVector{3, Float64}(xn, yn, zn)
                for c in 1:nC
                    ns = Exosphere.neutral_state(exo, pos; species = c)
                    base = 4 * (c - 1)
                    arr[i, j, k, base + 1] = Float64(ns.u[1])
                    arr[i, j, k, base + 2] = Float64(ns.u[2])
                    arr[i, j, k, base + 3] = Float64(ns.u[3])
                    arr[i, j, k, base + 4] = Float64(ns.T)
                end
            end
        end
        if grid.is_gpu
            AMReX.copy_mf_to_device!(out[lev + 1], fill_mf; nghost = 0, sync = true)
        end
        AMReX.fill_boundary!(out[lev + 1], geometry(grid, lev))
    end
    return out
end

@inline _exo_T0(exo::ExosphereModel) = Float64[c.T0 for c in exo.comps]
@inline function _exo_T0(exo::Exosphere.AbstractNeutralModel)
    nC = n_components(exo)
    return Float64[Float64(Exosphere.neutral_state(exo, SVector(0.0, 0.0, 0.0); species = c).T) for c in 1:nC]
end

@inline _exo_center(exo::ExosphereModel, ::PICGrid) = Tuple(exo.center)
@inline function _exo_center(exo::Exosphere.AbstractNeutralModel, grid::PICGrid)
    hasproperty(exo, :grid) && hasproperty(exo.grid, :center) && return Tuple(exo.grid.center)
    return grid.config.body_center
end

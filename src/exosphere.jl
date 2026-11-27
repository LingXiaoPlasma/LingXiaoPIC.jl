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
    ShadowCylinder(us::AbstractUnitSystem; solar_dir, radius, half_height)

Unit-converting constructor for `Exosphere.ShadowCylinder`.
"""
function Exosphere.ShadowCylinder(us::AbstractUnitSystem; solar_dir, radius, half_height)
    d = SVector{3, Float64}(_vec3(solar_dir))
    norm(d) > 0 || throw(ArgumentError("ShadowCylinder: solar_dir must be non-zero"))
    return ShadowCylinder(d / norm(d), to_code(us, :length, radius), to_code(us, :length, half_height))
end

"""
    OpticalDepth(us::AbstractUnitSystem; cross_sections, solar_dir, scale_heights=nothing, chapman=false, ...)

Unit-converting constructor for `Exosphere.OpticalDepth`.
"""
function Exosphere.OpticalDepth(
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
[`ShadowCylinder`](@ref), [`OpticalDepth`](@ref)). Shadow cylinder and optical depth are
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
        AMReX.each_fab(out[lev + 1]) do mfi, vbx, arr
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
        AMReX.fill_boundary!(out[lev + 1], geometry(grid, lev))
    end
    return out
end

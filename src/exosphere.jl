# Neutral exosphere and EUV attenuation stubs (implemented in `ext/LingXiaoPICExosphereExt.jl` when `Exosphere` is loaded).

function _exo_ext_missing(fn::AbstractString)
    throw(
        ArgumentError(
            "`LingXiaoPIC.$fn` requires `Exosphere` (`using Exosphere`) to load `LingXiaoPICExosphereExt`.",
        ),
    )
end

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

"""
    shadow_cylinder(us::AbstractUnitSystem; solar_dir, radius, half_height) -> ShadowCylinder

Unit-converting builder for `Exosphere.ShadowCylinder`.
Requires `using Exosphere` to load `LingXiaoPICExosphereExt`.
"""
function shadow_cylinder end
shadow_cylinder(args...; kwargs...) = _exo_ext_missing("shadow_cylinder")

"""
    optical_depth(us::AbstractUnitSystem; cross_sections, solar_dir, scale_heights=nothing, chapman=false, ...) -> OpticalDepth

Unit-converting builder for `Exosphere.OpticalDepth`.
Requires `using Exosphere` to load `LingXiaoPICExosphereExt`.
"""
function optical_depth end
optical_depth(args...; kwargs...) = _exo_ext_missing("optical_depth")

"""
    exosphere(us; planet_radius, components, center=(0,0,0), shadow=nothing, optical_depth=nothing,
              inner_radius=nothing, photochem_radius=nothing) -> ExosphereModel

Build a code-unit `Exosphere.ExosphereModel` from physical specs ([`NeutralComponent`](@ref),
[`shadow_cylinder`](@ref), [`optical_depth`](@ref)). Shadow cylinder and optical depth are
alternative models of the same physics and cannot be combined.

Requires `using Exosphere` to load `LingXiaoPICExosphereExt`.
"""
function exosphere end
exosphere(args...; kwargs...) = _exo_ext_missing("exosphere")

"""
    build_neutral_average(grid, exo) -> Vector{MultiFab}

Per level nodal MultiFab with `3nC + 1` components: dual-cell averages ⟨n_c⟩,
⟨n_c·att⟩ above the photochemical boundary, ⟨n_c⟩ above it, and the plasma (outside
body) volume fraction of the dual cell. This prevents an unresolved thin atmosphere from
aliasing with the grid.

Requires `using Exosphere` to load `LingXiaoPICExosphereExt`.
"""
function build_neutral_average end
build_neutral_average(args...; kwargs...) = _exo_ext_missing("build_neutral_average")

"""
    build_neutral_kinematics(grid, exo) -> Vector{MultiFab}

Per-level nodal MultiFab with `4 * nC` components storing `(u_nx, u_ny, u_nz, T_n)` for each
neutral species `c = 1:nC` queried from `exo`.

Requires `using Exosphere` to load `LingXiaoPICExosphereExt`.
"""
function build_neutral_kinematics end
build_neutral_kinematics(args...; kwargs...) = _exo_ext_missing("build_neutral_kinematics")

_exo_n_components(args...) = _exo_ext_missing("_exo_n_components")
_exo_T0(args...) = _exo_ext_missing("_exo_T0")
_exo_center(args...) = _exo_ext_missing("_exo_center")
_exo_is_two_way(::Nothing)::Bool = false
_exo_is_two_way(::Vararg{Any})::Bool = false
_deposit_pic_neutral_feedback!(args...) = _exo_ext_missing("_deposit_pic_neutral_feedback!")

# User-facing physical-input layer.
#
# These specs accept `Unitful.Quantity` inputs (or bare code-unit numbers under
# `NormalizedUnits`) and produce the internal, normalized `@kwdef` configs with
# `to_config(us, spec)`. Dimensionless numerical knobs stay plain numbers.

_vec3(x) = x isa Tuple ? x : (x[1], x[2], x[3])

"""
    Species(; name="ion", charge=1, mass=nothing, n=nothing, rho=nothing,
              velocity=(0,0,0), temperature=nothing, thermal_speed=nothing,
              ppc=(2,2,1), is_neutral=false, quiet_start=false)

Physical description of a kinetic particle species.

- `charge`: charge number `Z` (dimensionless) or a charge quantity (e.g. `-1.602e-19u"C"`).
- `mass`: mass quantity (e.g. `16u"u"`, `9.109e-31u"kg"`). `nothing` means one proton mass.
  Under `NormalizedUnits` it is the mass in proton masses.
- `n` (number density) **or** `rho` (mass density).
- `velocity`: bulk velocity (3-tuple of velocity quantities).
- `temperature` (scalar or 3-tuple, K or eV) **or** `thermal_speed` (velocity, scalar or
  3-tuple); the per-component thermal speed is `sqrt(k T / m)`.
"""
Base.@kwdef struct Species{C, M, N, R, V, T, W}
    name::String = "ion"
    charge::C = 1
    mass::M = nothing
    n::N = nothing
    rho::R = nothing
    velocity::V = (0.0, 0.0, 0.0)
    temperature::T = nothing
    thermal_speed::W = nothing
    ppc::NTuple{3, Int} = (2, 2, 1)
    is_neutral::Bool = false
    quiet_start::Bool = false
end

_charge_number(us::AbstractUnitSystem, q::Real) = Float64(q)
_charge_number(us::AbstractUnitSystem, q::Unitful.Quantity) =
    us isa PhysicalUnits ? to_code(us, :charge, q) :
    Float64(Unitful.ustrip(Unitful.u"C", q)) / _E_SI

_mass_code(us::AbstractUnitSystem, ::Nothing) = 1.0
_mass_code(us::AbstractUnitSystem, m) = to_code(us, :mass, m)

"""
    to_config(us::AbstractUnitSystem, spec)

Convert a user-facing physical spec ([`Species`](@ref), [`Domain`](@ref),
[`HybridOptions`](@ref), [`ImplicitOptions`](@ref), ...) to its internal normalized
configuration struct.
"""
function to_config end

function to_config(us::AbstractUnitSystem, s::Species)::SpeciesConfig
    Z = _charge_number(us, s.charge)
    m = _mass_code(us, s.mass)
    m > 0 || throw(ArgumentError("Species $(s.name): mass must be positive"))

    (s.n === nothing) == (s.rho === nothing) &&
        throw(ArgumentError("Species $(s.name): give exactly one of `n` or `rho`"))
    rho = s.n !== nothing ? to_code(us, :number_density, s.n) * m :
                            to_code(us, :mass_density, s.rho)

    ub = to_code(us, :velocity, _vec3(s.velocity))

    (s.temperature !== nothing && s.thermal_speed !== nothing) &&
        throw(ArgumentError("Species $(s.name): give at most one of `temperature` or `thermal_speed`"))
    uth = if s.temperature !== nothing
        T = s.temperature isa Union{Tuple, AbstractVector} ? to_code(us, :temperature, _vec3(s.temperature)) :
            ntuple(_ -> to_code(us, :temperature, s.temperature), 3)
        any(<(0), T) && throw(ArgumentError("Species $(s.name): temperature must be non-negative"))
        map(t -> sqrt(t / m), T)
    elseif s.thermal_speed !== nothing
        s.thermal_speed isa Union{Tuple, AbstractVector} ? to_code(us, :velocity, _vec3(s.thermal_speed)) :
            ntuple(_ -> to_code(us, :velocity, s.thermal_speed), 3)
    else
        (0.0, 0.0, 0.0)
    end

    return SpeciesConfig(; name=s.name, charge=Z, mass=m, ppc=s.ppc, density=rho,
                         u_bulk=ub, u_th=uth, is_neutral=s.is_neutral, quiet_start=s.quiet_start)
end

"""
    Domain(; lo, hi, n_cells=(32,32,1), periodic=(true,true,true), max_level=0, ref_ratio=2,
             max_grid_size=32, n_ghost=2, body_center=nothing, body_radius=nothing,
             body_field_bc=BODY_NONE)

Physical simulation domain. `lo`, `hi`, `body_center`, `body_radius` are lengths.
A body is enabled when `body_radius` is given.
"""
Base.@kwdef struct Domain{L, H, BC, BR}
    lo::L
    hi::H
    n_cells::NTuple{3, Int} = (32, 32, 1)
    periodic::NTuple{3, Bool} = (true, true, true)
    max_level::Int = 0
    ref_ratio::Int = 2
    max_grid_size::Int = 32
    n_ghost::Int = 2
    body_center::BC = nothing
    body_radius::BR = nothing
    body_field_bc::BodyFieldBCType = BODY_NONE
end

function to_config(us::AbstractUnitSystem, d::Domain)::GridConfig
    lo = to_code(us, :length, _vec3(d.lo))
    hi = to_code(us, :length, _vec3(d.hi))
    all(hi .> lo) || throw(ArgumentError("Domain: every hi must exceed lo"))
    use_body = d.body_radius !== nothing
    bc = d.body_center === nothing ? (0.0, 0.0, 0.0) : to_code(us, :length, _vec3(d.body_center))
    br = use_body ? to_code(us, :length, d.body_radius) : 0.0
    return GridConfig(; n_cells=d.n_cells, prob_lo=lo, prob_hi=hi, is_periodic=d.periodic,
                      max_level=d.max_level, ref_ratio=d.ref_ratio, max_grid_size=d.max_grid_size,
                      n_ghost=d.n_ghost, use_body=use_body, body_center=bc, body_radius=br,
                      body_field_bc=d.body_field_bc)
end

FLEKSGrid(us::AbstractUnitSystem, d::Domain; kwargs...) = FLEKSGrid(to_config(us, d); kwargs...)

"""
    HybridOptions(; Te=0, n_ref=nothing, eta=0, eta_hyper=0, upwind_fixed_speed=0, kwargs...)

Physical options for [`HybridSimulation`](@ref): electron temperature `Te` (K or eV),
reference plasma number density `n_ref` for the polytropic electron closure (proton-mass
weighted), resistivity `eta` [Ω·m], hyper-resistivity `eta_hyper` [Ω·m³], and a fixed
upwind speed. All other keywords are dimensionless and forwarded to
[`HybridSolverConfig`](@ref).
"""
struct HybridOptions{K}
    Te::Any
    n_ref::Any
    eta::Any
    eta_hyper::Any
    upwind_fixed_speed::Any
    kwargs::K
end
HybridOptions(; Te=0, n_ref=nothing, eta=0, eta_hyper=0, upwind_fixed_speed=0, kwargs...) =
    HybridOptions(Te, n_ref, eta, eta_hyper, upwind_fixed_speed, NamedTuple(kwargs))

function to_config(us::AbstractUnitSystem, o::HybridOptions)::HybridSolverConfig
    nref = o.n_ref === nothing ? 1.0 : to_code(us, :number_density, o.n_ref)
    return HybridSolverConfig(; electron_temperature=to_code(us, :temperature, o.Te),
                              electron_density0=nref,
                              eta_resistivity=to_code(us, :resistivity, o.eta),
                              eta_hyper=to_code(us, :hyper_resistivity, o.eta_hyper),
                              upwind_fixed_speed=to_code(us, :velocity, o.upwind_fixed_speed),
                              o.kwargs...)
end

"""
    ImplicitOptions(; fixed_upwind_vel=0, kwargs...)

Physical options for [`ImplicitPICSimulation`](@ref). Only `fixed_upwind_vel` is
dimensional; all other keywords are forwarded to [`ImplicitSolverConfig`](@ref).
"""
struct ImplicitOptions{K}
    fixed_upwind_vel::Any
    kwargs::K
end
ImplicitOptions(; fixed_upwind_vel=0, kwargs...) = ImplicitOptions(fixed_upwind_vel, NamedTuple(kwargs))

to_config(us::AbstractUnitSystem, o::ImplicitOptions)::ImplicitSolverConfig =
    ImplicitSolverConfig(; fixed_upwind_vel=to_code(us, :velocity, o.fixed_upwind_vel), o.kwargs...)

to_config(::AbstractUnitSystem, cfg::Union{SpeciesConfig, GridConfig, HybridSolverConfig, ImplicitSolverConfig}) =
    throw(ArgumentError("$(typeof(cfg)) is already an internal code-unit config; pass a physical spec instead"))

"""
    plasma_frequency(us, species::Species) -> Float64

Plasma frequency of `species` in code units, `sqrt(4π n Z² / m)` (normalized CGS-Gaussian).
"""
function plasma_frequency(us::AbstractUnitSystem, s::Species)
    cfg = to_config(us, s)
    return sqrt(4π * cfg.density * (cfg.charge / cfg.mass)^2)
end

"""
    HybridSimulation(grid, species::AbstractVector{<:Species}; units, options=HybridOptions(), kwargs...)

Build a [`HybridSimulation`](@ref) from physical species specs and options; `units` is stored
in the simulation for physical diagnostics.
"""
function HybridSimulation(grid::FLEKSGrid, species::AbstractVector{<:Species};
                          units::AbstractUnitSystem, options::HybridOptions=HybridOptions(), kwargs...)
    cfgs = SpeciesConfig[to_config(units, s) for s in species]
    return HybridSimulation(grid, cfgs; solver_cfg=to_config(units, options), units=units, kwargs...)
end

"""
    ImplicitPICSimulation(grid, species::AbstractVector{<:Species}; units, options=ImplicitOptions(), kwargs...)

Build an [`ImplicitPICSimulation`](@ref) from physical species specs and options.
"""
function ImplicitPICSimulation(grid::FLEKSGrid, species::AbstractVector{<:Species};
                               units::AbstractUnitSystem, options::ImplicitOptions=ImplicitOptions(), kwargs...)
    cfgs = SpeciesConfig[to_config(units, s) for s in species]
    return ImplicitPICSimulation(grid, cfgs; solver_cfg=to_config(units, options), units=units, kwargs...)
end

"""
    ExplicitPICSimulation(grid, species::AbstractVector{<:Species}; units, options=ExplicitSolverConfig(), kwargs...)

Build an [`ExplicitPICSimulation`](@ref) from physical species specs (`ExplicitSolverConfig`
is purely dimensionless).
"""
function ExplicitPICSimulation(grid::FLEKSGrid, species::AbstractVector{<:Species};
                               units::AbstractUnitSystem,
                               options::ExplicitSolverConfig=ExplicitSolverConfig(), kwargs...)
    cfgs = SpeciesConfig[to_config(units, s) for s in species]
    return ExplicitPICSimulation(grid, cfgs; solver_cfg=options, units=units, kwargs...)
end


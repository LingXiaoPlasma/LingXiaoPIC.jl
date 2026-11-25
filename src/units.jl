# Consistent unit system: physical (SI / planetary) inputs → normalized code units.
#
# Dimensional inputs are given as `Unitful.Quantity` values and converted **once**,
# at construction time, to `Float64` code units. Kernels never see a `Quantity`.
#
# The code-unit convention reproduces C++ FLEKS `NormalizationParams` (normalized
# CGS-Gaussian, speed of light = 1 in code units, proton charge-to-mass ratio = 1).

const _MP_SI = 1.67262192369e-27    # proton mass [kg]
const _E_SI = 1.602176634e-19       # elementary charge [C]
const _KB_SI = 1.380649e-23         # Boltzmann constant [J/K]
const _C_SI = 2.99792458e8          # speed of light [m/s]

"""
    AbstractUnitSystem

Supertype of the unit systems that translate user inputs into code units.
Concrete subtypes: [`PhysicalUnits`](@ref) (and its convenience constructor
[`PlanetaryUnits`](@ref)) and [`NormalizedUnits`](@ref).
"""
abstract type AbstractUnitSystem end

"""
    NormalizedUnits()

Explicit opt-in for dimensionless (already normalized) problem setups, e.g. classic
GEM reconnection or Langmuir benchmarks. In this mode dimensional inputs are bare
`Real` numbers interpreted directly as code units; passing a `Unitful.Quantity`
raises an `ArgumentError` because there is no physical scale to convert it with.
"""
struct NormalizedUnits <: AbstractUnitSystem end

@doc raw"""
    PhysicalUnits(; L, c=299792458u"m/s", scaling=1.0)

Physical unit system. All dimensional inputs must be `Unitful.Quantity` values;
bare numbers for dimensional quantities raise an `ArgumentError`.

- `L`: length normalization (any length quantity). One code length unit equals `L`.
- `c`: (possibly reduced) speed of light; it is the velocity normalization, so the
  speed of light is exactly `1` in code units, as in C++ LingXiaoPIC.
- `scaling`: C++ FLEKS `ScalingFactor` (artificially increases the ion inertial length).

The mass normalization is chosen so that the proton charge-to-mass ratio is `1` in code
units (normalized CGS-Gaussian):

```math
M_0 = 10^{7} L_0 \left(\frac{m_p}{e}\right)^2 S^2,\quad
\rho_0 = M_0/L_0^3,\quad
B_0 = \sqrt{10^{-7}\rho_0}\,U_0,\quad
E_0 = U_0 B_0,\quad
P_0 = \rho_0 U_0^2 .
```
"""
struct PhysicalUnits <: AbstractUnitSystem
    L0::Float64       # [m]
    U0::Float64       # [m/s]
    T0::Float64       # [s]
    M0::Float64       # [kg]
    rho0::Float64     # [kg/m^3]
    n0::Float64       # [1/m^3]  number density unit (rho0 / m_p)
    B0::Float64       # [T]
    E0::Float64       # [V/m]
    P0::Float64       # [Pa]
    J0::Float64       # [A/m^2]
    scaling::Float64
end

function PhysicalUnits(; L, c = _C_SI * Unitful.u"m/s", scaling::Real = 1.0)
    L0 = _strip_checked(L, Unitful.u"m", :length)
    U0 = _strip_checked(c, Unitful.u"m/s", :velocity)
    (L0 > 0 && U0 > 0) || throw(ArgumentError("PhysicalUnits: L and c must be positive"))
    scaling > 0 || throw(ArgumentError("PhysicalUnits: scaling must be positive"))
    S = Float64(scaling)
    T0 = L0 / U0
    M0 = 1.0e7 * L0 * (_MP_SI / _E_SI * S)^2
    rho0 = M0 / L0^3
    n0 = rho0 / _MP_SI
    B0 = sqrt(1.0e-7 * rho0) * U0
    E0 = U0 * B0
    P0 = rho0 * U0^2
    # Current density: reproduce C++ Si2NoJ = 1e-5 * Unorm / Jnorm (all CGS).
    Lcgs = 100.0 * L0
    Ucgs = 100.0 * U0
    Mcgs = 1000.0 * M0
    Qcgs = sqrt(Mcgs * Lcgs) * Ucgs
    Jcgs = Qcgs * Ucgs / Lcgs^3
    J0 = Jcgs / (1.0e-5 * Ucgs)
    return PhysicalUnits(L0, U0, T0, M0, rho0, n0, B0, E0, P0, J0, S)
end

"""
    PlanetaryUnits(R_planet; c=299792458u"m/s", scaling=1.0)

Convenience [`PhysicalUnits`](@ref) whose length unit is one planetary radius, matching
the SWMF/BATSRUS convention. Lengths can then be written naturally, e.g.
`R = 2439.7u"km"; Domain(lo=(-4R, -4R, -4R), ...)`.
"""
PlanetaryUnits(R_planet; c = _C_SI * Unitful.u"m/s", scaling::Real = 1.0) =
    PhysicalUnits(; L = R_planet, c = c, scaling = scaling)

# -----------------------------------------------------------------------------
# Quantity kinds: expected SI unit and code-unit factor
# -----------------------------------------------------------------------------

"""
    QUANTITY_KINDS

Supported physical quantity kinds for [`to_code`](@ref) / [`to_physical`](@ref):
`:length`, `:time`, `:velocity`, `:number_density`, `:mass_density`, `:magnetic_field`,
`:electric_field`, `:pressure`, `:current_density`, `:temperature`, `:energy`,
`:frequency`, `:rate_coefficient`, `:cross_section`, `:source_rate`, `:mass`, `:charge`,
`:resistivity`, `:hyper_resistivity`, `:dimensionless`.
"""
const QUANTITY_KINDS = (
    :length, :time, :velocity, :number_density, :mass_density, :magnetic_field,
    :electric_field, :pressure, :current_density, :temperature, :energy, :frequency,
    :rate_coefficient, :cross_section, :source_rate, :mass, :charge, :resistivity,
    :hyper_resistivity, :dimensionless,
)

function _si_unit(kind::Symbol)
    kind === :length && return Unitful.u"m"
    kind === :time && return Unitful.u"s"
    kind === :velocity && return Unitful.u"m/s"
    kind === :number_density && return Unitful.u"m^-3"
    kind === :mass_density && return Unitful.u"kg/m^3"
    kind === :magnetic_field && return Unitful.u"T"
    kind === :electric_field && return Unitful.u"V/m"
    kind === :pressure && return Unitful.u"Pa"
    kind === :current_density && return Unitful.u"A/m^2"
    kind === :temperature && return Unitful.u"K"
    kind === :energy && return Unitful.u"J"
    kind === :frequency && return Unitful.u"s^-1"
    kind === :rate_coefficient && return Unitful.u"m^3/s"
    kind === :cross_section && return Unitful.u"m^2"
    kind === :source_rate && return Unitful.u"m^-3*s^-1"
    kind === :mass && return Unitful.u"kg"
    kind === :charge && return Unitful.u"C"
    kind === :resistivity && return Unitful.u"Ω*m"
    kind === :hyper_resistivity && return Unitful.u"Ω*m^3"
    throw(ArgumentError("unknown quantity kind :$kind; supported kinds: $(QUANTITY_KINDS)"))
end

const _KIND_EXAMPLES = Dict{Symbol, String}(
    :length => "100u\"km\"", :time => "1u\"s\"", :velocity => "400u\"km/s\"",
    :number_density => "5u\"cm^-3\"", :mass_density => "1e-20u\"kg/m^3\"",
    :magnetic_field => "10u\"nT\"", :electric_field => "1u\"mV/m\"",
    :pressure => "1u\"nPa\"", :current_density => "1u\"nA/m^2\"",
    :temperature => "1u\"eV\" or 1e4u\"K\"", :energy => "13.6u\"eV\"",
    :frequency => "1e-6u\"s^-1\"", :rate_coefficient => "1e-10u\"cm^3/s\"",
    :cross_section => "1e-19u\"m^2\"", :source_rate => "1e3u\"m^-3*s^-1\"",
    :mass => "16u\"u\"", :charge => "1.602176634e-19u\"C\"",
    :resistivity => "1u\"Ω*m\"", :hyper_resistivity => "1u\"Ω*m^3\"",
)

_example(kind::Symbol) = get(_KIND_EXAMPLES, kind, "")

# Multiply an SI value by this factor to obtain code units.
function _si2no(us::PhysicalUnits, kind::Symbol)::Float64
    kind === :length && return 1.0 / us.L0
    kind === :time && return 1.0 / us.T0
    kind === :velocity && return 1.0 / us.U0
    kind === :number_density && return 1.0 / us.n0
    kind === :mass_density && return 1.0 / us.rho0
    kind === :magnetic_field && return 1.0 / us.B0
    kind === :electric_field && return 1.0 / us.E0
    kind === :pressure && return 1.0 / us.P0
    kind === :current_density && return 1.0 / us.J0
    kind === :temperature && return _KB_SI / (_MP_SI * us.U0^2)   # kT/m_p in code velocity^2
    kind === :energy && return 1.0 / (_MP_SI * us.U0^2)           # per-particle energy / (m_p U0^2)
    kind === :frequency && return us.T0
    kind === :rate_coefficient && return us.n0 * us.T0             # nu = k n
    kind === :cross_section && return us.n0 * us.L0                # nu = n sigma v
    kind === :source_rate && return us.T0 / us.n0                  # dn/dt
    kind === :mass && return 1.0 / _MP_SI                          # species mass in m_p
    kind === :charge && return 1.0 / _E_SI                         # charge number
    kind === :resistivity && return us.J0 / us.E0                  # E = eta J
    kind === :hyper_resistivity && return us.J0 / (us.E0 * us.L0^2)
    kind === :dimensionless && return 1.0
    throw(ArgumentError("unknown quantity kind :$kind; supported kinds: $(QUANTITY_KINDS)"))
end

function _strip_checked(q::Unitful.Quantity, unit, kind::Symbol)::Float64
    if Unitful.dimension(q) != Unitful.dimension(unit)
        throw(ArgumentError("expected a $kind quantity (e.g. $(_example(kind))), got $q"))
    end
    return Float64(Unitful.ustrip(unit, q))
end
_strip_checked(x, unit, kind::Symbol) = throw(
    ArgumentError(
        "expected a $kind quantity with units (e.g. $(_example(kind))), got $(repr(x))"
    )
)

# Temperature: accept absolute temperature [K] or an energy [eV, J] via k_B.
function _temperature_si(q::Unitful.Quantity)::Float64
    d = Unitful.dimension(q)
    if d == Unitful.dimension(Unitful.u"K")
        return Float64(Unitful.ustrip(Unitful.u"K", q))
    elseif d == Unitful.dimension(Unitful.u"J")
        return Float64(Unitful.ustrip(Unitful.u"J", q)) / _KB_SI
    end
    throw(ArgumentError("expected a temperature (e.g. $(_example(:temperature))), got $q"))
end

"""
    to_code(us::AbstractUnitSystem, kind::Symbol, x) -> Float64 (or NTuple)

Convert the input `x` of physical quantity `kind` (see [`QUANTITY_KINDS`](@ref)) to code
units.

- `PhysicalUnits`: `x` must be a `Unitful.Quantity` of the matching dimension (temperatures
  may be given in K or as an energy such as eV). Bare numbers raise an `ArgumentError`,
  except for `:dimensionless`.
- `NormalizedUnits`: `x` must be a bare `Real` (already in code units); a `Quantity`
  raises an `ArgumentError`.

Tuples and `AbstractVector`s are converted elementwise and returned as `NTuple`s.
"""
function to_code end

to_code(us::AbstractUnitSystem, kind::Symbol, x::Tuple) = map(v -> to_code(us, kind, v), x)
to_code(us::AbstractUnitSystem, kind::Symbol, x::AbstractVector) = Tuple(to_code(us, kind, v) for v in x)

function to_code(us::PhysicalUnits, kind::Symbol, x::Unitful.Quantity)::Float64
    if kind === :temperature
        return _temperature_si(x) * _si2no(us, kind)
    elseif kind === :dimensionless
        Unitful.dimension(x) == Unitful.NoDims ||
            throw(ArgumentError("expected a dimensionless value, got $x"))
        return Float64(Unitful.ustrip(Unitful.NoUnits, x))
    end
    return _strip_checked(x, _si_unit(kind), kind) * _si2no(us, kind)
end

function to_code(us::PhysicalUnits, kind::Symbol, x::Real)::Float64
    kind === :dimensionless && return Float64(x)
    kind in QUANTITY_KINDS || _si_unit(kind)   # throws for an unknown kind
    if iszero(x)
        # Zero is unambiguous in every unit (but not for temperatures given as offsets).
        return 0.0
    end
    throw(
        ArgumentError(
            "PhysicalUnits requires units for $kind inputs, e.g. $(_example(kind)); got bare number $x"
        )
    )
end

function to_code(::NormalizedUnits, kind::Symbol, x::Real)::Float64
    kind === :dimensionless || kind in QUANTITY_KINDS ||
        throw(ArgumentError("unknown quantity kind :$kind; supported kinds: $(QUANTITY_KINDS)"))
    return Float64(x)
end

function to_code(::NormalizedUnits, kind::Symbol, x::Unitful.Quantity)
    if Unitful.dimension(x) == Unitful.NoDims
        return Float64(Unitful.ustrip(Unitful.NoUnits, x))
    end
    throw(
        ArgumentError(
            "NormalizedUnits takes bare numbers in code units; got the physical quantity $x for $kind. " *
                "Use PhysicalUnits/PlanetaryUnits to supply physical inputs."
        )
    )
end

to_code(::AbstractUnitSystem, kind::Symbol, ::Nothing) = nothing

"""
    to_physical(us::PhysicalUnits, kind::Symbol, x::Real) -> Unitful.Quantity
    to_physical(us::PhysicalUnits, kind::Symbol, x::Real, unit) -> Unitful.Quantity

Convert a code-unit value back to a physical quantity (SI by default, or `unit`).
Temperatures are returned in K.
"""
function to_physical(us::PhysicalUnits, kind::Symbol, x::Real)
    kind === :dimensionless && return Float64(x)
    return (Float64(x) / _si2no(us, kind)) * _si_unit(kind)
end

function to_physical(us::PhysicalUnits, kind::Symbol, x::Real, unit)
    q = to_physical(us, kind, x)
    if kind === :temperature && Unitful.dimension(unit) == Unitful.dimension(Unitful.u"J")
        return Unitful.uconvert(unit, Unitful.ustrip(Unitful.u"K", q) * _KB_SI * Unitful.u"J")
    end
    return Unitful.uconvert(unit, q)
end

to_physical(::NormalizedUnits, kind::Symbol, x::Real, unit = nothing) = throw(
    ArgumentError(
        "NormalizedUnits has no physical scale; cannot convert $kind back to physical units"
    )
)

"""
    code_speed_of_light(us) -> Float64

Speed of light in code units (`1.0` for every unit system, as in C++ FLEKS).
"""
code_speed_of_light(::AbstractUnitSystem) = 1.0

"""
    si2no_factors(us::PhysicalUnits) -> NamedTuple

Multiplicative SI → code-unit factors, named like the C++ FLEKS `Si2No*` members
(`Si2NoL`, `Si2NoV`, `Si2NoRho`, `Si2NoB`, `Si2NoE`, `Si2NoP`, `Si2NoJ`, `Si2NoT`, `Si2NoN`).
Useful for cross-checking against C++ output.
"""
function si2no_factors(us::PhysicalUnits)
    return (
        Si2NoL = _si2no(us, :length), Si2NoV = _si2no(us, :velocity),
        Si2NoRho = _si2no(us, :mass_density), Si2NoB = _si2no(us, :magnetic_field),
        Si2NoE = _si2no(us, :electric_field), Si2NoP = _si2no(us, :pressure),
        Si2NoJ = _si2no(us, :current_density), Si2NoT = _si2no(us, :time),
        Si2NoN = _si2no(us, :number_density),
    )
end

Base.show(io::IO, us::PhysicalUnits) = print(
    io,
    "PhysicalUnits(L0=", us.L0, " m, U0=", us.U0, " m/s, n0=", us.n0, " m^-3, B0=", us.B0,
    " T, scaling=", us.scaling, ")"
)

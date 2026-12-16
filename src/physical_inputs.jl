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

_unitful_ext() = Base.get_extension(@__MODULE__, :LingXiaoPICUnitfulExt)

_charge_number(us::AbstractUnitSystem, q::Real) = Float64(q)
function _charge_number(::AbstractUnitSystem, q)
    throw(
        ArgumentError(
            "Unsupported charge input $q; load `Unitful` (`using Unitful`) to pass physical charge quantities.",
        ),
    )
end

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

    return SpeciesConfig(;
        name = s.name, charge = Z, mass = m, ppc = s.ppc, density = rho,
        u_bulk = ub, u_th = uth, is_neutral = s.is_neutral, quiet_start = s.quiet_start
    )
end

"""
    Domain(; lo, hi, n_cells=(32,32,1), periodic=(true,true,true), max_level=0, ref_ratio=2,
             max_grid_size=32, n_ghost=2, body_center=nothing, body_radius=nothing,
             body_shape=nothing, body_field_bc=BODY_NONE)

Physical simulation domain. `lo`, `hi`, `body_center`, `body_radius` are lengths.
A body is enabled when `body_radius` or `body_shape` (already in code units, e.g. from
[`load_body_mesh`](@ref)) is given.
"""
Base.@kwdef struct Domain{L, H, BC, BR, BS}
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
    body_shape::BS = nothing
    body_field_bc::BodyFieldBCType = BODY_NONE
end

function to_config(us::AbstractUnitSystem, d::Domain)::GridConfig
    lo = to_code(us, :length, _vec3(d.lo))
    hi = to_code(us, :length, _vec3(d.hi))
    all(hi .> lo) || throw(ArgumentError("Domain: every hi must exceed lo"))
    use_body = (d.body_radius !== nothing) || (d.body_shape !== nothing)
    bc = d.body_center === nothing ? (0.0, 0.0, 0.0) : to_code(us, :length, _vec3(d.body_center))
    br = d.body_radius !== nothing ? to_code(us, :length, d.body_radius) : 0.0
    if d.body_shape isa SphereShape && d.body_radius === nothing
        sc = d.body_shape.center
        bc = (Float64(sc[1]), Float64(sc[2]), Float64(sc[3]))
        br = Float64(d.body_shape.radius)
    end
    return GridConfig(;
        n_cells = d.n_cells, prob_lo = lo, prob_hi = hi, is_periodic = d.periodic,
        max_level = d.max_level, ref_ratio = d.ref_ratio, max_grid_size = d.max_grid_size,
        n_ghost = d.n_ghost, body_shape = d.body_shape, use_body = use_body,
        body_center = bc, body_radius = br, body_field_bc = d.body_field_bc,
    )
end

PICGrid(us::AbstractUnitSystem, d::Domain; kwargs...) = PICGrid(to_config(us, d); kwargs...)

"""
    HybridOptions(; Te=0, n_ref=nothing, eta=0, eta_hyper=0, upwind_fixed_speed=0, kwargs...)

Physical options for [`HybridSimulation`](@ref): electron temperature `Te` (K or eV),
reference plasma number density `n_ref` for the polytropic electron closure (proton-mass
weighted), resistivity `eta` [Ω·m], hyper-resistivity `eta_hyper` [Ω·m³] (retained for
backward compatibility and comparison; prefer `use_upwind = true` in almost all cases), and
a fixed upwind speed. All other keywords are dimensionless and forwarded to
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
HybridOptions(; Te = 0, n_ref = nothing, eta = 0, eta_hyper = 0, upwind_fixed_speed = 0, kwargs...) =
    HybridOptions(Te, n_ref, eta, eta_hyper, upwind_fixed_speed, NamedTuple(kwargs))

function to_config(us::AbstractUnitSystem, o::HybridOptions)::HybridSolverConfig
    nref = o.n_ref === nothing ? 1.0 : to_code(us, :number_density, o.n_ref)
    return HybridSolverConfig(;
        electron_temperature = to_code(us, :temperature, o.Te),
        electron_density0 = nref,
        eta_resistivity = to_code(us, :resistivity, o.eta),
        eta_hyper = to_code(us, :hyper_resistivity, o.eta_hyper),
        upwind_fixed_speed = to_code(us, :velocity, o.upwind_fixed_speed),
        o.kwargs...
    )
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
ImplicitOptions(; fixed_upwind_vel = 0, kwargs...) = ImplicitOptions(fixed_upwind_vel, NamedTuple(kwargs))

to_config(us::AbstractUnitSystem, o::ImplicitOptions)::ImplicitSolverConfig =
    ImplicitSolverConfig(; fixed_upwind_vel = to_code(us, :velocity, o.fixed_upwind_vel), o.kwargs...)

to_config(
    ::AbstractUnitSystem,
    cfg::Union{SpeciesConfig, GridConfig, HybridSolverConfig, ImplicitSolverConfig, DiscontinuityBC},
) = throw(ArgumentError("$(typeof(cfg)) is already an internal code-unit config; pass a physical spec instead"))

"""
    Discontinuity(; type=:td, normal=(1,0,0), width=0, t_start=0, b1=nothing, b2,
                    state1=nothing, state2, vn=nothing, rd_rotation_sign=1,
                    walen_sign=nothing, validate=true)

Physical specification of a planar solar-wind discontinuity propagating into the domain
across `BC_INFLOW` / `PBC_INFLOW` boundaries (mirrors C++ FLEKS `#DISCONTINUITY`):

- `type`: `:td` (tangential), `:rd` or `Symbol("rd+")` (rotational, shortest/`+π` arc),
  `Symbol("rd-")` (rotational, reverse/`-π` arc), `:general`, or a [`DiscontinuityType`](@ref).
- `normal`: 3-component propagation normal vector (dimensionless, auto-normalized).
- `width`: transition half-width length (`Unitful.Quantity` under `PhysicalUnits` /
  `PlanetaryUnits`, e.g. `1200u"km"` or `0.6 * R_p`, with `0` allowed bare for a sharp step;
  bare code length under `NormalizedUnits`).
- `t_start`: onset time (`Unitful.Quantity` such as `50.0u"s"`, with `0` allowed bare).
- `b1`: upstream State 1 magnetic field 3-tuple (optional when `field_bc` already sets
  `fixed_B_lo` / `fixed_B_hi` on an inflow face).
- `b2`: post-discontinuity State 2 magnetic field 3-tuple.
- `state1`: optional upstream [`Species`](@ref) or vector of `Species` (automatically
  populated from the simulation's `species` when passed to a simulation constructor).
- `state2`: post-discontinuity [`Species`](@ref) or vector of `Species`. Species in `state2`
  inherit `mass` and `charge` from `state1` when `mass === nothing`.
- `vn`: optional normal propagation speed override (`nothing` computes `vn` automatically).
- `d_min`: optional signed plane position `n̂ ⋅ x₀` (required when `interior = true`).
- `interior`: if `true`, initializes the discontinuity center plane inside the domain at `d_min` at `t = 0`.
- `td_balance`: `:temperature` (default) or `:density` for compensating the TD magnetic pressure dip.
"""
Base.@kwdef struct Discontinuity{N, W, TS, B1, B2, S1, S2, VN, DM}
    type::Union{Symbol, DiscontinuityType} = :td
    normal::N = (1.0, 0.0, 0.0)
    width::W = 0.0
    t_start::TS = 0.0
    b1::B1 = nothing
    b2::B2
    state1::S1 = nothing
    state2::S2
    vn::VN = nothing
    d_min::DM = nothing
    interior::Bool = false
    td_balance::Symbol = :temperature
    rd_rotation_sign::Int = 1
    walen_sign::Union{Nothing, Float64} = nothing
    validate::Bool = true
end

function _parse_disc_type(t::DiscontinuityType, rot_sign::Int)
    return t, rot_sign
end

function _parse_disc_type(t::Symbol, rot_sign::Int)
    s = lowercase(String(t))
    s == "td" && return (DISC_TD, 1)
    (s == "rd" || s == "rd+" || s == "rd_plus") && return (DISC_RD, rot_sign < 0 ? -1 : 1)
    (s == "rd-" || s == "rd_minus") && return (DISC_RD, -1)
    s == "general" && return (DISC_GENERAL, 1)
    throw(
        ArgumentError(
            "Discontinuity: `type` must be :td, :rd, :rd_plus (or Symbol(\"rd+\")), " *
                ":rd_minus (or Symbol(\"rd-\")), or :general (got :$t)",
        ),
    )
end

function _species_cfg_to_disc_state(cfg::SpeciesConfig)::DiscontinuitySpeciesState
    n_code = cfg.mass > 0.0 ? (cfg.density / cfg.mass) : 0.0
    vth_code = sqrt((cfg.u_th[1]^2 + cfg.u_th[2]^2 + cfg.u_th[3]^2) / 3.0)
    return DiscontinuitySpeciesState(n_code, cfg.u_bulk, vth_code, cfg.mass, cfg.charge)
end

function _species_spec_to_disc_state(
        us::AbstractUnitSystem, s::Species, ref::Union{Nothing, DiscontinuitySpeciesState} = nothing,
    )::DiscontinuitySpeciesState
    m = if s.mass !== nothing
        _mass_code(us, s.mass)
    elseif ref !== nothing
        ref.mass
    else
        1.0
    end
    m > 0.0 || throw(ArgumentError("Discontinuity Species $(s.name): mass must be positive"))
    Z = ref !== nothing && s.mass === nothing && s.charge === 1 ? ref.charge : _charge_number(us, s.charge)

    (s.n === nothing) == (s.rho === nothing) &&
        throw(ArgumentError("Discontinuity Species $(s.name): give exactly one of `n` or `rho`"))
    n_code = s.n !== nothing ? to_code(us, :number_density, s.n) :
        (to_code(us, :mass_density, s.rho) / m)

    ub = to_code(us, :velocity, _vec3(s.velocity))
    (s.temperature !== nothing && s.thermal_speed !== nothing) &&
        throw(ArgumentError("Discontinuity Species $(s.name): give at most one of `temperature` or `thermal_speed`"))
    vth = if s.temperature !== nothing
        T = s.temperature isa Union{Tuple, AbstractVector} ?
            sum(to_code(us, :temperature, _vec3(s.temperature))) / 3.0 :
            to_code(us, :temperature, s.temperature)
        T < 0.0 && throw(ArgumentError("Discontinuity Species $(s.name): temperature must be non-negative"))
        sqrt(T / m)
    elseif s.thermal_speed !== nothing
        vt = s.thermal_speed isa Union{Tuple, AbstractVector} ?
            to_code(us, :velocity, _vec3(s.thermal_speed)) :
            ntuple(_ -> to_code(us, :velocity, s.thermal_speed), 3)
        sqrt((vt[1]^2 + vt[2]^2 + vt[3]^2) / 3.0)
    else
        0.0
    end
    return DiscontinuitySpeciesState(n_code, ub, vth, m, Z)
end

function _infer_inflow_B1(field_bc::Union{Nothing, FieldBCConfig})
    field_bc === nothing && return nothing
    for d in 1:3
        field_bc.lo[d] == BC_INFLOW && return field_bc.fixed_B_lo[d]
        field_bc.hi[d] == BC_INFLOW && return field_bc.fixed_B_hi[d]
    end
    return nothing
end

function to_config(
        us::AbstractUnitSystem,
        spec::Discontinuity;
        grid::Union{Nothing, PICGrid} = nothing,
        species::Union{Nothing, AbstractVector} = nothing,
        b1 = nothing,
        solver_cfg = nothing,
        hybrid_options::Union{Nothing, HybridOptions} = nothing,
        field_bc::Union{Nothing, FieldBCConfig} = nothing,
    )::DiscontinuityBC
    dtype, rot_sign = _parse_disc_type(spec.type, spec.rd_rotation_sign)
    n_raw = _vec3(spec.normal)
    n_tup = (Float64(n_raw[1]), Float64(n_raw[2]), Float64(n_raw[3]))
    w_code = to_code(us, :length, spec.width)
    ts_code = to_code(us, :time, spec.t_start)
    b2_code = to_code(us, :magnetic_field, _vec3(spec.b2))
    vn_code = spec.vn === nothing ? -1.0 : to_code(us, :velocity, spec.vn)
    dmin_code = spec.d_min === nothing ? nothing : to_code(us, :length, spec.d_min)

    b1_code = if spec.b1 !== nothing
        to_code(us, :magnetic_field, _vec3(spec.b1))
    elseif b1 !== nothing
        to_code(us, :magnetic_field, _vec3(b1))
    else
        b1_fb = _infer_inflow_B1(field_bc)
        b1_fb === nothing && throw(
            ArgumentError(
                "Discontinuity: specify `b1` (State 1 magnetic field) or configure a `BC_INFLOW` " *
                    "face with `fixed_B_lo` / `fixed_B_hi`",
            ),
        )
        b1_fb
    end

    st1_src = spec.state1 !== nothing ? spec.state1 : species
    st1_src === nothing && throw(
        ArgumentError("Discontinuity: provide `state1` or pass `species` via simulation constructor"),
    )
    s1_list = st1_src isa Species ? [st1_src] : collect(st1_src)
    isempty(s1_list) && throw(ArgumentError("Discontinuity: `state1` must not be empty"))

    st1 = DiscontinuitySpeciesState[
        x isa DiscontinuitySpeciesState ? x :
            (x isa SpeciesConfig ? _species_cfg_to_disc_state(x) : _species_spec_to_disc_state(us, x))
            for x in s1_list
    ]

    s2_list = spec.state2 isa Union{Species, DiscontinuitySpeciesState, SpeciesConfig} ?
        [spec.state2] : collect(spec.state2)
    isempty(s2_list) && throw(ArgumentError("Discontinuity: `state2` must not be empty"))
    length(s2_list) <= length(st1) || throw(
        ArgumentError(
            "Discontinuity: `state2` has more species ($(length(s2_list))) than `state1` ($(length(st1)))",
        ),
    )

    nb = length(s2_list)
    st2_raw = Vector{DiscontinuitySpeciesState}(undef, nb)
    for i in 1:nb
        x2 = s2_list[i]
        st2_raw[i] = if x2 isa DiscontinuitySpeciesState
            DiscontinuitySpeciesState(x2.density, x2.u_bulk, x2.vth, st1[i].mass, st1[i].charge)
        elseif x2 isa SpeciesConfig
            st2_cfg = _species_cfg_to_disc_state(x2)
            DiscontinuitySpeciesState(st2_cfg.density, st2_cfg.u_bulk, st2_cfg.vth, st1[i].mass, st1[i].charge)
        else
            _species_spec_to_disc_state(us, x2, st1[i])
        end
    end
    st2 = if nb == length(st1)
        st2_raw
    else
        [
            i <= nb ? st2_raw[i] : DiscontinuitySpeciesState(
                    st1[i].density,
                    st1[i].density > 0.0 ? st2_raw[nb].u_bulk : st1[i].u_bulk,
                    (st1[i].mass > 0.0 && st1[nb].mass > 0.0) ?
                    st2_raw[nb].vth * sqrt(st1[nb].mass / st1[i].mass) : st2_raw[nb].vth,
                    st1[i].mass,
                    st1[i].charge,
                )
                for i in eachindex(st1)
        ]
    end

    hcfg = if solver_cfg isa HybridSolverConfig
        solver_cfg
    elseif hybrid_options !== nothing
        to_config(us, hybrid_options)
    else
        nothing
    end
    is_hyb = hcfg !== nothing
    te0 = hcfg === nothing ? 0.0 : hcfg.electron_temperature
    ne0 = hcfg === nothing ? 1.0 : hcfg.electron_density0
    ge = hcfg === nothing ? (5.0 / 3.0) : hcfg.electron_gamma

    if spec.validate && dtype == DISC_TD && us isa PhysicalUnits
        use_pe = is_hyb && te0 > 0.0 && ne0 > 0.0
        p_tot1 = _compute_total_pressure(st1, b1_code, is_hyb, use_pe, te0, ne0, ge)
        p_tot2 = _compute_total_pressure(st2, b2_code, is_hyb, use_pe, te0, ne0, ge)
        p_scale = max(p_tot1, p_tot2, 1.0e-30)
        if abs(p_tot2 - p_tot1) > 1.5e-2 * p_scale
            p_mag2 = _dot3(b2_code, b2_code) / (2.0 * _FOUR_PI)
            p_pe2 = _compute_hybrid_pe(st2, use_pe, te0, ne0, ge)
            p_ion2 = p_tot1 - p_mag2 - p_pe2
            if p_ion2 > 0.0 && st2[1].density > 0.0
                t2_code = p_ion2 / st2[1].density
                hint_str = if (ext = _unitful_ext()) !== nothing
                    ext._format_td_temp_hint(us, t2_code)
                else
                    t2_K = t2_code * LingXiaoBase.unit_scale(us, :temperature)
                    "$(round(t2_K; sigdigits = 4)) K"
                end
                throw(
                    ArgumentError(
                        "Invalid Discontinuity (:td): total pressure is not balanced across the " *
                            "tangential discontinuity (|P_tot,2 - P_tot,1| / P_tot = " *
                            "$(abs(p_tot2 - p_tot1) / p_scale) > 1.5%). " *
                            "Hint: single-ion pressure balance requires T2 ≈ $hint_str.",
                    ),
                )
            end
        end
    end

    return DiscontinuityBC(;
        type = dtype,
        normal = n_tup,
        width = w_code,
        t_start = ts_code,
        vn_override = vn_code,
        d_min = dmin_code,
        grid = grid,
        b1 = b1_code,
        b2 = b2_code,
        state1 = st1,
        state2 = st2,
        rd_rotation_sign = rot_sign,
        walen_sign = spec.walen_sign,
        is_hybrid_pic = is_hyb,
        electron_temperature = te0,
        electron_density0 = ne0,
        electron_gamma = ge,
        interior = spec.interior,
        td_balance = spec.td_balance,
        validate = spec.validate,
    )
end

function _resolve_disc_bc(
        units::AbstractUnitSystem, spec::Discontinuity, grid::PICGrid,
        species_cfgs::Vector{SpeciesConfig}, solver_cfg, field_bc::FieldBCConfig,
    )::DiscontinuityBC
    return to_config(
        units, spec;
        grid = grid, species = species_cfgs, solver_cfg = solver_cfg, field_bc = field_bc,
    )
end

"""
    LingXiaoPIC.td_balanced_temperature(us, state1, b1, b2, n2; unit=u"K", solver_cfg=nothing,
                                        hybrid_options=nothing, mass2=nothing, charge2=1)

Compute the exact State 2 ion temperature satisfying total thermal + fluid-electron +
magnetic pressure balance across a tangential discontinuity. Under `PhysicalUnits`, returns
a `Unitful.Quantity` in `unit` (`u"K"` or `u"eV"`); under `NormalizedUnits`, returns code `T2`.
"""
function td_balanced_temperature(
        us::AbstractUnitSystem,
        state1,
        b1,
        b2,
        n2;
        unit = nothing,
        solver_cfg = nothing,
        hybrid_options::Union{Nothing, HybridOptions} = nothing,
        mass2 = nothing,
        charge2 = 1,
    )
    s1_list = state1 isa Union{Species, SpeciesConfig, DiscontinuitySpeciesState} ? [state1] : collect(state1)
    st1 = DiscontinuitySpeciesState[
        x isa DiscontinuitySpeciesState ? x :
            (x isa SpeciesConfig ? _species_cfg_to_disc_state(x) : _species_spec_to_disc_state(us, x))
            for x in s1_list
    ]
    b1_c = to_code(us, :magnetic_field, _vec3(b1))
    b2_c = to_code(us, :magnetic_field, _vec3(b2))
    n2_c = to_code(us, :number_density, n2)
    m2_c = mass2 === nothing ? st1[1].mass : _mass_code(us, mass2)
    z2_c = _charge_number(us, charge2)

    hcfg = solver_cfg isa HybridSolverConfig ? solver_cfg :
        (hybrid_options !== nothing ? to_config(us, hybrid_options) : nothing)
    is_hyb = hcfg !== nothing
    te0 = hcfg === nothing ? 0.0 : hcfg.electron_temperature
    ne0 = hcfg === nothing ? 1.0 : hcfg.electron_density0
    ge = hcfg === nothing ? (5.0 / 3.0) : hcfg.electron_gamma

    vth2_c = td_balanced_vth(
        st1, b1_c, b2_c, n2_c;
        mass2 = m2_c, charge2 = z2_c, is_hybrid_pic = is_hyb,
        electron_temperature = te0, electron_density0 = ne0, electron_gamma = ge,
    )
    t2_c = m2_c * vth2_c * vth2_c
    if us isa PhysicalUnits
        if unit !== nothing
            return to_physical(us, :temperature, t2_c, unit)
        elseif (ext = _unitful_ext()) !== nothing
            return ext._default_td_temp(us, t2_c)
        end
        return t2_c * LingXiaoBase.unit_scale(us, :temperature)
    end
    return t2_c
end

"""
    LingXiaoPIC.rd_walen_velocity(us, u1, b1, b2, state1; walen_sign=1.0, unit=u"km/s", is_hybrid_pic=false)

Compute the exact State 2 velocity 3-tuple `u2 = u1 + walen_sign * (B2 - B1) / sqrt(4π ρ_{m,1})`
for a rotational discontinuity in unit system `us`.
"""
function rd_walen_velocity(
        us::AbstractUnitSystem,
        u1,
        b1,
        b2,
        state1;
        walen_sign::Real = 1.0,
        unit = nothing,
        is_hybrid_pic::Bool = false,
    )
    s1_list = state1 isa Union{Species, SpeciesConfig, DiscontinuitySpeciesState} ? [state1] : collect(state1)
    st1 = DiscontinuitySpeciesState[
        x isa DiscontinuitySpeciesState ? x :
            (x isa SpeciesConfig ? _species_cfg_to_disc_state(x) : _species_spec_to_disc_state(us, x))
            for x in s1_list
    ]
    _, rho_m1 = _mass_weighted_bulk(st1, is_hybrid_pic)
    u1_c = to_code(us, :velocity, _vec3(u1))
    b1_c = to_code(us, :magnetic_field, _vec3(b1))
    b2_c = to_code(us, :magnetic_field, _vec3(b2))
    u2_c = rd_walen_velocity(u1_c, b1_c, b2_c, rho_m1; walen_sign = walen_sign)
    if us isa PhysicalUnits
        if unit !== nothing
            return ntuple(d -> to_physical(us, :velocity, u2_c[d], unit), 3)
        elseif (ext = _unitful_ext()) !== nothing
            return ext._default_rd_vel(us, u2_c)
        end
        scale_v = LingXiaoBase.unit_scale(us, :velocity)
        return ntuple(d -> u2_c[d] * scale_v, 3)
    end
    return u2_c
end

"""
    LingXiaoPIC.inflow_bc_from_species(species_cfgs::Vector{SpeciesConfig}, pbc::ParticleBCConfig) -> InflowBCConfig

Construct an [`InflowBCConfig`](@ref) populating every `PBC_INFLOW` face in `pbc` from
`species_cfgs` (converting mass density `ρ = n m` to number density `n = ρ / m`).
"""
function inflow_bc_from_species(
        species_cfgs::Vector{SpeciesConfig}, pbc::ParticleBCConfig,
    )::InflowBCConfig
    states = InflowSpeciesState[
        InflowSpeciesState(;
            density = cfg.mass > 0.0 ? (cfg.density / cfg.mass) : 0.0,
            u_bulk = cfg.u_bulk,
            u_th = cfg.u_th,
        ) for cfg in species_cfgs
    ]
    lo = ntuple(d -> pbc.lo[d] == PBC_INFLOW ? states : nothing, 3)
    hi = ntuple(d -> pbc.hi[d] == PBC_INFLOW ? states : nothing, 3)
    return InflowBCConfig(; lo = lo, hi = hi)
end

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
function HybridSimulation(
        grid::PICGrid, species::AbstractVector{<:Species};
        units::AbstractUnitSystem, options::HybridOptions = HybridOptions(), kwargs...
    )
    cfgs = SpeciesConfig[to_config(units, s) for s in species]
    return HybridSimulation(grid, cfgs; solver_cfg = to_config(units, options), units = units, kwargs...)
end

"""
    ImplicitPICSimulation(grid, species::AbstractVector{<:Species}; units, options=ImplicitOptions(), kwargs...)

Build an [`ImplicitPICSimulation`](@ref) from physical species specs and options.
"""
function ImplicitPICSimulation(
        grid::PICGrid, species::AbstractVector{<:Species};
        units::AbstractUnitSystem, options::ImplicitOptions = ImplicitOptions(), kwargs...
    )
    cfgs = SpeciesConfig[to_config(units, s) for s in species]
    return ImplicitPICSimulation(grid, cfgs; solver_cfg = to_config(units, options), units = units, kwargs...)
end

"""
    ExplicitPICSimulation(grid, species::AbstractVector{<:Species}; units, options=ExplicitSolverConfig(), kwargs...)

Build an [`ExplicitPICSimulation`](@ref) from physical species specs (`ExplicitSolverConfig`
is purely dimensionless).
"""
function ExplicitPICSimulation(
        grid::PICGrid, species::AbstractVector{<:Species};
        units::AbstractUnitSystem,
        options::ExplicitSolverConfig = ExplicitSolverConfig(), kwargs...
    )
    cfgs = SpeciesConfig[to_config(units, s) for s in species]
    return ExplicitPICSimulation(grid, cfgs; solver_cfg = options, units = units, kwargs...)
end

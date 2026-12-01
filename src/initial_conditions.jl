# Preset initial conditions (port of C++ FLEKS src/ic/*).
#
# Each preset is an immutable struct holding code-unit parameters, built from physical
# inputs through a constructor taking the unit system first, e.g.
# `GemIC(us; b0=20u"nT", lambda=500u"km", n_b=0.2u"cm^-3", T_total=1u"keV")`.
# `apply_initial_condition!(sim, ic)` loads the particles of every species with the IC
# density / drift / thermal-speed profiles and then sets E and B (which also deposits the
# initial moments).
#
# Note: pressure balance uses the Gaussian magnetic pressure B²/8π consistently with the
# code-unit current J = ∇×B/4π (the C++ GemIC writes the magnetic pressure as B²/2).

"""
    AbstractInitialCondition

Interface for preset initial conditions. Methods (all in code units, defaults in
parentheses):

- `ic_fields(ic, x, y, z) -> (E::NTuple{3}, B::NTuple{3})` (zero fields)
- `ic_density(ic, s, cfg, x, y, z)` number density or `nothing` to keep the species value
- `ic_drift(ic, s, cfg, x, y, z) -> NTuple{3}` added to the species bulk velocity (zero)
- `ic_thermal_scale(ic, s, cfg, x, y, z) -> NTuple{3}` multiplies the thermal speed (ones)
- `ic_loads_particles(ic) -> Bool` (`true`)
- `resolve_ic(ic, grid)` fills domain-dependent quantities (identity)
"""
abstract type AbstractInitialCondition end

ic_fields(::AbstractInitialCondition, x, y, z) = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
ic_density(::AbstractInitialCondition, s, cfg, x, y, z) = nothing
ic_drift(::AbstractInitialCondition, s, cfg, x, y, z) = (0.0, 0.0, 0.0)
ic_thermal_scale(::AbstractInitialCondition, s, cfg, x, y, z) = (1.0, 1.0, 1.0)
ic_loads_particles(::AbstractInitialCondition) = true
"""
    resolve_ic(ic::AbstractInitialCondition, grid) -> AbstractInitialCondition

Return a copy of `ic` with its domain-dependent quantities filled from `grid` (domain
lengths, default wavelengths, pulse width/center, sheet center). Presets without such
quantities are returned unchanged.
"""
resolve_ic(ic::AbstractInitialCondition, grid) = ic

_domain_lengths(grid) = (prob_hi(grid, 0) .- prob_lo(grid, 0))
_domain_mid(grid) = 0.5 .* (prob_hi(grid, 0) .+ prob_lo(grid, 0))
@inline _sech2(u) = abs(u) > 40.0 ? 0.0 : 1.0 / cosh(u)^2
_species_T(cfg::SpeciesConfig) = cfg.mass * (cfg.u_th[1]^2 + cfg.u_th[2]^2 + cfg.u_th[3]^2) / 3

function _current_fraction(charge, te_over_ti)
    te_over_ti < 0 && return 0.5
    return charge > 0 ? 1.0 / (1.0 + te_over_ti) : te_over_ti / (1.0 + te_over_ti)
end

# =============================================================================
# GEM / Harris current sheets
# =============================================================================

"""
    GemIC(us; b0, lambda, n_b, T_total, variant=:harris, apert=0.0, pert=:modal, bg=0.0,
          uniform_pressure=false, gauss_x=nothing, gauss_y=nothing, wavelength_x=nothing,
          wavelength_y=nothing, te_over_ti=1.0, uniform_ion_pressure=false,
          b1=nothing, b2=nothing, t1=nothing, t2=nothing)

GEM reconnection / Harris current-sheet family (C++ `GemIC`):

- `variant`: `:harris` (single sheet, ``B_x = b_0\\tanh(y/\\lambda)``), `:double` (two
  opposite sheets at ``y=\\pm W_y/4``), `:asymmetric` (double sheet with ``b_1 \\ne b_2``
  and ``T_1 \\ne T_2``), `:reflected` (reflected GEM sheets).
- Pressure balance: ``n(y) = [n_b T + (p_B - B_{x0}^2)/8\\pi]/T(y)`` with
  ``p_B = b_0^2`` (``\\max(b_1,b_2)^2`` for `:asymmetric`).
- Current ``J_z = -\\partial_y B_x/4\\pi`` carried by the species in proportion to their
  temperatures (`te_over_ti`), or by the electrons only (`uniform_ion_pressure`).
- Guide field ``B_z = b_g b_0`` (or the uniform-pressure guide field ``B_z^2 = b_0^2 - B_{x0}^2 + b_g^2 b_0^2``).
- Perturbation: classic modal GEM ψ perturbation (`pert=:modal`) or a Gaussian X-point
  (`pert=:gaussian`, widths `gauss_x`, `gauss_y`), amplitude `apert` (fraction of `b0`).

`b0`, `b1`, `b2` are magnetic fields; `lambda`, `gauss_*`, `wavelength_*` lengths; `n_b`
a number density; `T_total`, `t1`, `t2` temperatures (sum over species); the rest are
dimensionless.
"""
Base.@kwdef struct GemIC <: AbstractInitialCondition
    variant::Symbol = :harris
    b0::Float64 = 1.0
    b1::Float64 = 1.0
    b2::Float64 = 1.0
    tp::Float64 = 1.0
    t1::Float64 = 1.0
    t2::Float64 = 1.0
    lambda::Float64 = 1.0
    nb::Float64 = 1.0
    apert::Float64 = 0.0
    pert::Symbol = :modal
    bg::Float64 = 0.0
    uniform_pressure::Bool = false
    gauss_x::Float64 = 0.0
    gauss_y::Float64 = 0.0
    wavelength_x::Float64 = 0.0
    wavelength_y::Float64 = 0.0
    te_over_ti::Float64 = 1.0
    uniform_ion_pressure::Bool = false
    # resolved geometry
    Lx::Float64 = NaN
    Ly::Float64 = NaN
end

function GemIC(
        us::AbstractUnitSystem; b0, lambda, n_b, T_total, variant::Symbol = :harris,
        apert::Real = 0.0, pert::Symbol = :modal, bg::Real = 0.0, uniform_pressure::Bool = false,
        gauss_x = nothing, gauss_y = nothing, wavelength_x = nothing, wavelength_y = nothing,
        te_over_ti::Real = 1.0, uniform_ion_pressure::Bool = false,
        b1 = nothing, b2 = nothing, t1 = nothing, t2 = nothing
    )
    variant in (:harris, :double, :asymmetric, :reflected) ||
        throw(ArgumentError("GemIC: unknown variant :$variant"))
    pert in (:modal, :gaussian) || throw(ArgumentError("GemIC: pert must be :modal or :gaussian"))
    B0 = to_code(us, :magnetic_field, b0)
    T0 = to_code(us, :temperature, T_total)
    opt(kind, v, default) = v === nothing ? default : to_code(us, kind, v)
    if variant === :asymmetric
        (b1 === nothing || b2 === nothing || t1 === nothing || t2 === nothing) &&
            throw(ArgumentError("GemIC(:asymmetric) needs b1, b2, t1, t2"))
    end
    return GemIC(;
        variant, b0 = B0, b1 = opt(:magnetic_field, b1, B0), b2 = opt(:magnetic_field, b2, B0),
        tp = T0, t1 = opt(:temperature, t1, T0), t2 = opt(:temperature, t2, T0),
        lambda = to_code(us, :length, lambda), nb = to_code(us, :number_density, n_b),
        apert = Float64(apert), pert, bg = Float64(bg), uniform_pressure,
        gauss_x = opt(:length, gauss_x, 0.0), gauss_y = opt(:length, gauss_y, 0.0),
        wavelength_x = opt(:length, wavelength_x, 0.0), wavelength_y = opt(:length, wavelength_y, 0.0),
        te_over_ti = Float64(te_over_ti), uniform_ion_pressure
    )
end

function resolve_ic(ic::GemIC, grid)
    L = _domain_lengths(grid)
    return GemIC(; (f => getfield(ic, f) for f in fieldnames(GemIC))..., Lx = L[1], Ly = L[2])
end

# Derived geometry of the GEM family (C++ GemIC::init_geometry)
function _gem_geom(ic::GemIC)
    Wx = ic.wavelength_x > 0 ? ic.wavelength_x : ic.Lx
    Wy = ic.wavelength_y > 0 ? ic.wavelength_y : ic.Ly
    if ic.variant === :asymmetric
        b0e, tpe, pB = 0.5 * (ic.b1 + ic.b2), 0.5 * (ic.t1 + ic.t2), max(ic.b1, ic.b2)^2
        ys, xT, xB = 0.25Wy, 0.25Wx, -0.25Wx
    elseif ic.variant === :double
        b0e, tpe, pB = ic.b0, ic.tp, ic.b0^2
        ys, xT, xB = 0.25Wy, 0.25Wx, -0.25Wx
    elseif ic.variant === :reflected
        b0e, tpe, pB = ic.b0, ic.tp, ic.b0^2
        ys, xT, xB = 0.5Wy, 0.0, 0.0
    else
        b0e, tpe, pB = ic.b0, ic.tp, ic.b0^2
        ys, xT, xB = 0.0, 0.0, 0.0
    end
    Kx = Wx > 0 ? 2π / Wx : 0.0
    Ky = Wy > 0 ? 2π / Wy : 0.0
    gxi = ic.gauss_x > 0 ? 1.0 / ic.gauss_x : 0.0
    gyi = ic.gauss_y > 0 ? 1.0 / ic.gauss_y : 0.0
    return (; Wx, Wy, b0e, tpe, pB, ys, xT, xB, Kx, Ky, gxi, gyi)
end

function gem_Bx0(ic::GemIC, g, y)
    l0 = ic.lambda > 0 ? ic.lambda : 1.0
    if ic.variant === :double
        return g.b0e * (tanh((y + g.ys) / l0) - tanh((y - g.ys) / l0) - 1.0)
    elseif ic.variant === :asymmetric
        Wy = g.Wy
        return -g.b0e * (
            tanh((y - 0.25Wy) / l0) - tanh((y - 0.75Wy) / l0) +
                tanh((y - 1.25Wy) / l0) - tanh((y + 0.25Wy) / l0) + 1.0
        ) + 0.5 * (ic.b1 - ic.b2)
    elseif ic.variant === :reflected
        return y > 0 ? g.b0e * tanh((y - g.ys) / l0) : -g.b0e * tanh((y + g.ys) / l0)
    end
    return g.b0e * tanh(y / l0)
end

function gem_Jz(ic::GemIC, g, y)
    l0 = ic.lambda > 0 ? ic.lambda : 1.0
    f = -g.b0e / (4π * l0)
    if ic.variant === :double
        return f * (_sech2((y + g.ys) / l0) - _sech2((y - g.ys) / l0))
    elseif ic.variant === :asymmetric
        # J_z = -∂_y B_x/4π of the asymmetric profile (the C++ GemIC has the opposite sign here)
        Wy = g.Wy
        return -f * (
            _sech2((y - 0.25Wy) / l0) - _sech2((y - 0.75Wy) / l0) +
                _sech2((y - 1.25Wy) / l0) - _sech2((y + 0.25Wy) / l0)
        )
    elseif ic.variant === :reflected
        return y > 0 ? f * _sech2((y - g.ys) / l0) : -f * _sech2((y + g.ys) / l0)
    end
    return f * _sech2(y / l0)
end

function gem_perturbation(ic::GemIC, g, x, y)
    ic.apert == 0.0 && return (0.0, 0.0)
    a0 = ic.apert * g.b0e
    xr = g.Wx > 0 ? x - g.Wx * round(x / g.Wx) : x
    gx2, gy2, Kx, Ky = g.gxi^2, g.gyi^2, g.Kx, g.Ky
    if ic.variant === :double || ic.variant === :asymmetric
        a1 = -a0 * exp(-(xr - g.xT)^2 * gx2 - (y - g.ys)^2 * gy2)
        a2 = a0 * exp(-(xr - g.xB)^2 * gx2 - (y + g.ys)^2 * gy2)
        dbx = a1 * (
            -2(y - g.ys) * gy2 * cos(Kx * (xr - g.xT)) * cos(Ky * (y - g.ys)) -
                Ky * cos(Kx * (xr - g.xT)) * sin(Ky * (y - g.ys))
        ) +
            a2 * (
            -2(y + g.ys) * gy2 * cos(Kx * (xr - g.xB)) * cos(Ky * (y + g.ys)) -
                Ky * cos(Kx * (xr - g.xB)) * sin(Ky * (y + g.ys))
        )
        dby = a1 * (
            2(xr - g.xT) * gx2 * cos(Kx * (xr - g.xT)) * cos(Ky * (y - g.ys)) +
                Kx * sin(Kx * (xr - g.xT)) * cos(Ky * (y - g.ys))
        ) +
            a2 * (
            2(xr - g.xB) * gx2 * cos(Kx * (xr - g.xB)) * cos(Ky * (y + g.ys)) +
                Kx * sin(Kx * (xr - g.xB)) * cos(Ky * (y + g.ys))
        )
        return (dbx, dby)
    elseif ic.variant === :reflected
        kx, ky = 2π / ic.Lx, 2π / ic.Ly
        return (
            -2a0 * (π / ic.Ly) * cos(kx * x) * sin(ky * (y - g.ys)),
            a0 * (2π / ic.Lx) * sin(kx * x) * cos(ky * (y - g.ys)),
        )
    elseif ic.pert === :modal
        kx, ky = 2π / ic.Lx, π / ic.Ly
        return (-a0 * ky * cos(kx * x) * sin(ky * y), a0 * kx * sin(kx * x) * cos(ky * y))
    end
    a = a0 * exp(-xr^2 * gx2 - y^2 * gy2)
    return (
        a * (-2y * gy2 * cos(Kx * xr) * cos(Ky * y) - Ky * cos(Kx * xr) * sin(Ky * y)),
        a * (2xr * gx2 * cos(Kx * xr) * cos(Ky * y) + Kx * sin(Kx * xr) * cos(Ky * y)),
    )
end

function gem_Tp(ic::GemIC, g, y)
    if ic.variant === :asymmetric
        l0 = ic.lambda > 0 ? ic.lambda : 1.0
        return ic.t2 + 0.5 * (ic.t1 - ic.t2) * (tanh((y + g.ys) / l0) - tanh((y - g.ys) / l0))
    end
    return g.tpe
end

function gem_density(ic::GemIC, g, y)
    bx0 = gem_Bx0(ic, g, y)
    dP = max(0.0, (g.pB - bx0^2) / (8π))
    Tp = gem_Tp(ic, g, y)
    Tp <= 0 && return ic.nb
    return (ic.nb * g.tpe + dP) / Tp
end

function ic_fields(ic::GemIC, x, y, z)
    g = _gem_geom(ic)
    bx0 = gem_Bx0(ic, g, y)
    dbx, dby = gem_perturbation(ic, g, x, y)
    bz = g.b0e * ic.bg
    if ic.uniform_pressure
        bz2 = g.b0e^2 - bx0^2 + (g.b0e * ic.bg)^2
        bz = bz2 > 0 ? sqrt(bz2) : 0.0
    end
    return ((0.0, 0.0, 0.0), (bx0 + dbx, dby, bz))
end

ic_density(ic::GemIC, s, cfg, x, y, z) = gem_density(ic, _gem_geom(ic), y)

function ic_drift(ic::GemIC, s, cfg, x, y, z)
    cfg.charge == 0 && return (0.0, 0.0, 0.0)
    g = _gem_geom(ic)
    n = gem_density(ic, g, y)
    n <= 0 && return (0.0, 0.0, 0.0)
    jz = gem_Jz(ic, g, y)
    frac = ic.uniform_ion_pressure ? (cfg.charge > 0 ? 0.0 : 1.0) : _current_fraction(cfg.charge, ic.te_over_ti)
    return (0.0, 0.0, frac * jz / (cfg.charge * n))
end

function ic_thermal_scale(ic::GemIC, s, cfg, x, y, z)
    ic.variant === :asymmetric || return (1.0, 1.0, 1.0)
    g = _gem_geom(ic)
    tp = gem_Tp(ic, g, y)
    (g.tpe <= 0 || tp <= 0) && return (1.0, 1.0, 1.0)
    f = sqrt(tp / g.tpe)
    return (f, f, f)
end

# =============================================================================
# Fadeev magnetic island chain
# =============================================================================

"""
    FadeevIC(us; L, eps, b0, n0, nb=0.2, bg=0.0, perturb=0.0)

Fadeev island-chain equilibrium (C++ `FadeevIC`):
``B_x = b_0\\sinh(y/L)/D``, ``B_y = b_0\\epsilon\\sin(x/L)/D``, ``D = \\cosh(y/L) + \\epsilon\\cos(x/L)``,
guide field ``B_z = b_g b_0``, plus an ``m=1`` tearing perturbation of relative amplitude
`perturb`. Density ``n = n_0[n_b + (1-n_b)\\,(1-\\epsilon^2)/(D^2 p_\\max)]`` with
``p_\\max = (1+\\epsilon)/(1-\\epsilon)``; species carry the diamagnetic drift
``u_s = -(T_s/q_s)(\\nabla n\\times\\mathbf B)/(n B^2)``. With
``\\sum_s T_s = b_0^2 p_\\max/[8\\pi n_0 (1-n_b)]`` the state is in force balance.
"""
Base.@kwdef struct FadeevIC <: AbstractInitialCondition
    L::Float64 = 1.0
    eps::Float64 = 0.3
    b0::Float64 = 1.0
    bg::Float64 = 0.0
    perturb::Float64 = 0.0
    n0::Float64 = 1.0
    nb::Float64 = 0.2
    Lx::Float64 = NaN
    Ly::Float64 = NaN
end

function FadeevIC(us::AbstractUnitSystem; L, eps::Real, b0, n0, nb::Real = 0.2, bg::Real = 0.0, perturb::Real = 0.0)
    0 <= eps < 1 || throw(ArgumentError("FadeevIC: eps must be in [0, 1)"))
    return FadeevIC(;
        L = to_code(us, :length, L), eps = Float64(eps), b0 = to_code(us, :magnetic_field, b0),
        bg = Float64(bg), perturb = Float64(perturb), n0 = to_code(us, :number_density, n0), nb = Float64(nb)
    )
end

function resolve_ic(ic::FadeevIC, grid)
    Lg = _domain_lengths(grid)
    return FadeevIC(; (f => getfield(ic, f) for f in fieldnames(FadeevIC))..., Lx = Lg[1], Ly = Lg[2])
end

function _fadeev_B(ic::FadeevIC, x, y)
    D = cosh(y / ic.L) + ic.eps * cos(x / ic.L)
    Dinv = D > 0 ? 1.0 / D : 0.0
    dbx = -ic.perturb * ic.b0 * ic.Lx / ic.Ly * cos(2π * x / ic.Lx) * sin(π * y / ic.Ly)
    dby = ic.perturb * ic.b0 * 2.0 * sin(2π * x / ic.Lx) * cos(π * y / ic.Ly)
    return (ic.b0 * sinh(y / ic.L) * Dinv + dbx, ic.b0 * ic.eps * sin(x / ic.L) * Dinv + dby, ic.b0 * ic.bg)
end

ic_fields(ic::FadeevIC, x, y, z) = ((0.0, 0.0, 0.0), _fadeev_B(ic, x, y))

function _fadeev_n(ic::FadeevIC, x, y)
    D = cosh(y / ic.L) + ic.eps * cos(x / ic.L)
    pmax = (1 + ic.eps) / (1 - ic.eps)
    ratio = (1 - ic.eps^2) / (D * D) / pmax
    return ic.n0 * (ic.nb + (1 - ic.nb) * ratio), D, ratio
end

ic_density(ic::FadeevIC, s, cfg, x, y, z) = first(_fadeev_n(ic, x, y))

function ic_drift(ic::FadeevIC, s, cfg, x, y, z)
    T = _species_T(cfg)
    (T <= 0 || cfg.charge == 0) && return (0.0, 0.0, 0.0)
    n, D, ratio = _fadeev_n(ic, x, y)
    (n <= 0 || D <= 0) && return (0.0, 0.0, 0.0)
    dDdx = -(ic.eps / ic.L) * sin(x / ic.L)
    dDdy = sinh(y / ic.L) / ic.L
    dndx = ic.n0 * (1 - ic.nb) * ratio * (-2 / D) * dDdx
    dndy = ic.n0 * (1 - ic.nb) * ratio * (-2 / D) * dDdy
    Bx, By, Bz = _fadeev_B(ic, x, y)
    B2 = Bx^2 + By^2 + Bz^2
    B2 <= 0 && return (0.0, 0.0, 0.0)
    return (0.0, 0.0, -(T / cfg.charge) * (dndx * By - dndy * Bx) / (n * B2))
end

# =============================================================================
# Force-free current sheet
# =============================================================================

"""
    ForceFreeIC(us; lambda, b0, n0, bg=0.0, perturb=0.0, te_over_ti=1.0, uniform_ion_pressure=false)

Constant-``|\\mathbf B|`` force-free current sheet (C++ `ForceFreeIC`), centred in the domain:
``B_x = b_0\\tanh(y/\\lambda)``, ``B_z = \\sqrt{b_g^2 + b_0^2\\,\\mathrm{sech}^2(y/\\lambda)}``,
uniform density `n0`, and species drifts carrying ``\\mathbf J = \\nabla\\times\\mathbf B/4\\pi``.
`bg` is the asymptotic guide field (a magnetic field).
"""
Base.@kwdef struct ForceFreeIC <: AbstractInitialCondition
    lambda::Float64 = 1.0
    b0::Float64 = 1.0
    bg::Float64 = 0.0
    perturb::Float64 = 0.0
    n0::Float64 = 1.0
    te_over_ti::Float64 = 1.0
    uniform_ion_pressure::Bool = false
    Lx::Float64 = NaN
    Ly::Float64 = NaN
    xmid::Float64 = 0.0
    ymid::Float64 = 0.0
end

function ForceFreeIC(
        us::AbstractUnitSystem; lambda, b0, n0, bg = 0, perturb::Real = 0.0,
        te_over_ti::Real = 1.0, uniform_ion_pressure::Bool = false
    )
    return ForceFreeIC(;
        lambda = to_code(us, :length, lambda), b0 = to_code(us, :magnetic_field, b0),
        bg = to_code(us, :magnetic_field, bg), perturb = Float64(perturb),
        n0 = to_code(us, :number_density, n0), te_over_ti = Float64(te_over_ti), uniform_ion_pressure
    )
end

function resolve_ic(ic::ForceFreeIC, grid)
    L = _domain_lengths(grid)
    m = _domain_mid(grid)
    return ForceFreeIC(;
        (f => getfield(ic, f) for f in fieldnames(ForceFreeIC))...,
        Lx = L[1], Ly = L[2], xmid = m[1], ymid = m[2]
    )
end

function ic_fields(ic::ForceFreeIC, x, y, z)
    xs, ys = x - ic.xmid, y - ic.ymid
    th = tanh(ys / ic.lambda)
    sech = 1.0 / cosh(ys / ic.lambda)
    dbx = -ic.perturb * ic.b0 * (0.5 * ic.Lx / ic.Ly) * cos(2π * xs / ic.Lx) * sin(π * ys / ic.Ly)
    dby = ic.perturb * ic.b0 * sin(2π * xs / ic.Lx) * cos(π * ys / ic.Ly)
    return ((0.0, 0.0, 0.0), (ic.b0 * th + dbx, dby, sqrt(ic.bg^2 + ic.b0^2 * sech^2)))
end

ic_density(ic::ForceFreeIC, s, cfg, x, y, z) = ic.n0

function ic_drift(ic::ForceFreeIC, s, cfg, x, y, z)
    cfg.charge == 0 && return (0.0, 0.0, 0.0)
    ys = y - ic.ymid
    th = tanh(ys / ic.lambda)
    s2 = _sech2(ys / ic.lambda)
    bz = sqrt(ic.bg^2 + ic.b0^2 * s2)
    bz <= 0 && return (0.0, 0.0, 0.0)
    jx = -(ic.b0^2 / (4π * ic.lambda * bz)) * s2 * th
    jz = -(ic.b0 / (4π * ic.lambda)) * s2
    frac = ic.uniform_ion_pressure ? (cfg.charge > 0 ? 0.0 : 1.0) : _current_fraction(cfg.charge, ic.te_over_ti)
    return (frac * jx / (cfg.charge * ic.n0), 0.0, frac * jz / (cfg.charge * ic.n0))
end

# =============================================================================
# Waves
# =============================================================================

"""
    WaveIC(us, profile; kwargs...)

Wave presets (C++ `WaveIC`), `profile` one of:

- `:lightwave` — oblique vacuum EM wave, no particles: ``\\mathbf E = (-n_y\\sin\\phi, n_x\\sin\\phi, -\\cos\\phi)A``,
  ``\\mathbf B = (-n_y\\cos\\phi, n_x\\cos\\phi, \\sin\\phi)A``, ``\\phi = \\mathbf k\\cdot\\mathbf x``.
  Keywords: `amplitude` (field), `wavelength` (length, default 48 code lengths or domain),
  `dir=(0.6, 0.8, 0)`.
- `:hybridwave` — circularly polarized transverse wave on a guide field `B_guide` along x:
  ``\\mathbf B = (B_0, B_1\\cos kx, h B_1 \\sin kx)``, ``B_1 = \\mathrm{frac}\\,B_0``, with the
  Walén velocity kick ``\\mathbf u_\\perp = -B_1 (\\cos kx, h\\sin kx)/\\sqrt{4\\pi\\rho}``
  (``\\rho`` from `n_ref`, proton masses) and optional motional field ``-\\mathbf u\\times\\mathbf B`` (`seed_E`).
- `:alfvenpulse` — Gaussian packet ``B_y = B_1 e^{-((x-x_c)/w)^2}`` (no kick, width `gauss_width`,
  default L/4).
- `:convectionwave` — like `:hybridwave` without the kick (`frac=0.2`).
- `:ionacousticwave` — density weight perturbation ``1 + \\mathrm{pert}\\sin kx`` and optional
  bi-Maxwellian ``T_\\perp/T_\\parallel`` (`aniso`).

`wave_mode` sets ``k = 2\\pi\\,\\mathrm{mode}/L_x``; `right_hand=true` gives ``h=-1``.
"""
Base.@kwdef struct WaveIC <: AbstractInitialCondition
    profile::Symbol = :hybridwave
    amplitude::Float64 = 1.0
    wavelength::Float64 = 0.0
    dir::NTuple{3, Float64} = (0.6, 0.8, 0.0)
    B_guide::Float64 = 1.0
    frac::Float64 = 0.02
    wave_mode::Int = 1
    right_hand::Bool = false
    walen::Float64 = 0.0
    vel_kick::Bool = true
    seed_E::Bool = false
    pert::Float64 = 0.1
    aniso::Float64 = 0.0
    gauss_width::Float64 = 0.0
    x_center::Float64 = 0.0
    k::Float64 = NaN
end

function WaveIC(
        us::AbstractUnitSystem, profile::Symbol; amplitude = nothing, wavelength = nothing,
        dir = (0.6, 0.8, 0.0), B_guide = nothing, frac = nothing, wave_mode::Int = 1, right_hand::Bool = false,
        n_ref = nothing, seed_E::Bool = false, pert::Real = 0.1, aniso::Real = 0.0,
        gauss_width = nothing, x_center = nothing
    )
    profile in (:lightwave, :hybridwave, :alfvenpulse, :convectionwave, :ionacousticwave) ||
        throw(ArgumentError("WaveIC: unknown profile :$profile"))
    d = Float64.(_vec3(dir))
    nd = sqrt(sum(abs2, d))
    nd > 0 || throw(ArgumentError("WaveIC: dir must be non-zero"))
    defaults = Dict(
        :hybridwave => (0.02, true), :alfvenpulse => (0.02, false),
        :convectionwave => (0.2, false), :lightwave => (0.0, false), :ionacousticwave => (0.0, false)
    )
    fdef, kick = defaults[profile]
    needs_guide = profile in (:hybridwave, :alfvenpulse, :convectionwave)
    needs_guide && B_guide === nothing && throw(ArgumentError("WaveIC(:$profile) needs B_guide"))
    walen = 0.0
    if kick
        n_ref === nothing && throw(ArgumentError("WaveIC(:hybridwave) needs n_ref for the Walén velocity kick"))
        walen = 1.0 / sqrt(4π * to_code(us, :number_density, n_ref))
    end
    return WaveIC(;
        profile,
        amplitude = amplitude === nothing ? (us isa NormalizedUnits ? 1.0 : 0.0) : to_code(us, :magnetic_field, amplitude),
        wavelength = wavelength === nothing ? 0.0 : to_code(us, :length, wavelength),
        dir = d ./ nd, B_guide = B_guide === nothing ? 0.0 : to_code(us, :magnetic_field, B_guide),
        frac = frac === nothing ? fdef : Float64(frac), wave_mode, right_hand, walen,
        vel_kick = kick, seed_E, pert = Float64(pert), aniso = Float64(aniso),
        gauss_width = gauss_width === nothing ? 0.0 : to_code(us, :length, gauss_width),
        x_center = x_center === nothing ? NaN : to_code(us, :length, x_center)
    )
end

function resolve_ic(ic::WaveIC, grid)
    L = _domain_lengths(grid)
    k = if ic.profile === :lightwave
        2π / (ic.wavelength > 0 ? ic.wavelength : L[1])
    else
        2π * ic.wave_mode / L[1]
    end
    gw = (ic.profile === :alfvenpulse && ic.gauss_width <= 0) ? 0.25 * L[1] : ic.gauss_width
    xc = isnan(ic.x_center) ? (ic.profile === :alfvenpulse ? _domain_mid(grid)[1] : 0.0) : ic.x_center
    return WaveIC(; (f => getfield(ic, f) for f in fieldnames(WaveIC))..., k = k, gauss_width = gw, x_center = xc)
end

ic_loads_particles(ic::WaveIC) = ic.profile !== :lightwave
_helicity(ic::WaveIC) = ic.right_hand ? -1.0 : 1.0

function _wave_envelope(ic::WaveIC, x)
    if ic.gauss_width > 0
        xi = (x - ic.x_center) / ic.gauss_width
        return (exp(-xi * xi), 0.0)
    end
    return (cos(ic.k * x), sin(ic.k * x))
end

function ic_fields(ic::WaveIC, x, y, z)
    if ic.profile === :lightwave
        n = ic.dir
        ph = ic.k * (n[1] * x + n[2] * y + n[3] * z)
        c, s = cos(ph), sin(ph)
        A = ic.amplitude
        return ((-n[2] * s * A, n[1] * s * A, -c * A), (-n[2] * c * A, n[1] * c * A, s * A))
    elseif ic.profile === :ionacousticwave
        return ((0.0, 0.0, 0.0), (ic.B_guide, 0.0, 0.0))
    end
    f, g = _wave_envelope(ic, x)
    h = _helicity(ic)
    B1 = ic.frac * ic.B_guide
    B = (ic.B_guide, B1 * f, h * B1 * g)
    if ic.seed_E && ic.vel_kick
        amp = ic.walen * B1
        u = (0.0, -amp * f, -h * amp * g)
        E = (u[3] * B[2] - u[2] * B[3], u[1] * B[3] - u[3] * B[1], u[2] * B[1] - u[1] * B[2])
        return (E, B)
    end
    return ((0.0, 0.0, 0.0), B)
end

function ic_density(ic::WaveIC, s, cfg, x, y, z)
    ic.profile === :ionacousticwave || return nothing
    return max(0.0, 1 + ic.pert * sin(ic.k * x)) * cfg.density / cfg.mass
end

function ic_drift(ic::WaveIC, s, cfg, x, y, z)
    ic.vel_kick || return (0.0, 0.0, 0.0)
    f, g = _wave_envelope(ic, x)
    amp = ic.walen * ic.frac * ic.B_guide
    return (0.0, -amp * f, -_helicity(ic) * amp * g)
end

function ic_thermal_scale(ic::WaveIC, s, cfg, x, y, z)
    ic.aniso > 0 || return (1.0, 1.0, 1.0)
    a = sqrt(ic.aniso)
    return (1.0, a, a)
end

# =============================================================================
# Top-hat EM pulse
# =============================================================================

"""
    TopHatIC(us; amplitude, x_lo, x_hi)

Pure EM step / square-pulse test (C++ `TopHatIC`): ``E_y = B_z = A`` for
``x_\\text{lo} \\le x < x_\\text{hi}`` and zero elsewhere, with no macro-particles. The pulse
propagates in +x at the speed of light.
"""
Base.@kwdef struct TopHatIC <: AbstractInitialCondition
    amplitude::Float64 = 1.0
    x_lo::Float64 = 0.0
    x_hi::Float64 = 1.0
end

TopHatIC(us::AbstractUnitSystem; amplitude, x_lo, x_hi) =
    TopHatIC(to_code(us, :magnetic_field, amplitude), to_code(us, :length, x_lo), to_code(us, :length, x_hi))

ic_loads_particles(::TopHatIC) = false
function ic_fields(ic::TopHatIC, x, y, z)
    a = (ic.x_lo <= x < ic.x_hi) ? ic.amplitude : 0.0
    return ((0.0, a, 0.0), (0.0, 0.0, a))
end

# =============================================================================
# Beam split
# =============================================================================

"""
    BeamIC(us; species, ratio, velocity)

Beam split of one species (C++ `BeamIC`): in every cell the first
``n_\\text{beam} = \\lfloor n_\\text{pc}\\,\\text{ratio}\\rfloor`` particles get the bulk velocity
`velocity` (weights scaled by ``\\text{ratio}\\,n_\\text{pc}/n_\\text{beam}``), the remaining ones
keep the species bulk velocity (weights scaled by
``(1-\\text{ratio})\\,n_\\text{pc}/(n_\\text{pc}-n_\\text{beam})``), so the beam carries exactly the
fraction `ratio` of the charge and mass.
"""
Base.@kwdef struct BeamIC <: AbstractInitialCondition
    species::Int = 1
    ratio::Float64 = 0.1
    velocity::NTuple{3, Float64} = (0.0, 0.0, 0.0)
end

function BeamIC(us::AbstractUnitSystem; species::Int, ratio::Real, velocity)
    0 < ratio < 1 || throw(ArgumentError("BeamIC: ratio must be in (0, 1)"))
    return BeamIC(species, Float64(ratio), to_code(us, :velocity, _vec3(velocity)))
end

"""
    apply_beam_split!(sp::PicParticles, grid, ic::BeamIC)

Apply the [`BeamIC`](@ref) split to freshly loaded particles of `sp` (particles of a cell
are stored consecutively by `init_particles_maxwellian!`).
"""
function apply_beam_split!(sp::PicParticles, grid::PICGrid, ic::BeamIC)
    grid.is_gpu && return _gpu_apply_beam_split!(sp, grid, ic)
    ppc = sp.config.ppc
    npc = ppc[1] * ppc[2] * (grid.is_fake_2d ? 1 : ppc[3])
    nbeam = floor(Int, npc * ic.ratio)
    (nbeam < 1 || nbeam >= npc) && throw(
        ArgumentError(
            "BeamIC: ratio * particles-per-cell must give between 1 and npc-1 beam particles"
        )
    )
    wb = ic.ratio * npc / nbeam
    wr = (1 - ic.ratio) * npc / (npc - nbeam)
    ub = sp.config.u_bulk
    for lev in 0:(n_levels(grid) - 1)
        AMReX.each_particle_tile(sp.pc, lev) do pti
            np = Int(AMReX.num_particles(pti))
            qpv = AMReX.real_vec(pti, iqp_)
            upv = AMReX.real_vec(pti, iup_)
            vpv = AMReX.real_vec(pti, ivp_)
            wpv = AMReX.real_vec(pti, iwp_)
            @inbounds for p in 1:np
                if (p - 1) % npc < nbeam
                    upv[p] += ic.velocity[1] - ub[1]
                    vpv[p] += ic.velocity[2] - ub[2]
                    wpv[p] += ic.velocity[3] - ub[3]
                    qpv[p] *= wb
                else
                    qpv[p] *= wr
                end
            end
        end
    end
    return nothing
end

# =============================================================================
# Application
# =============================================================================

_init_fields!(sim::HybridSimulation; B_fn, E_fn) = init_hybrid_fields!(sim; B_fn = B_fn, E_fn = E_fn)
_init_fields!(sim::ImplicitPICSimulation; B_fn, E_fn) = init_implicit_fields!(sim; B_fn = B_fn, E_fn = E_fn)
_init_fields!(sim::ExplicitPICSimulation; B_fn, E_fn) = init_explicit_fields!(sim; B_fn = B_fn, E_fn = E_fn)

"""
    load_species_ic!(sp::PicParticles, grid, ic; rng=Random.default_rng(), random_pos=false)

Load the particles of species `sp` with the density, drift and thermal-speed profiles of
`ic` (the IC must already be resolved with [`resolve_ic`](@ref)).
"""
function load_species_ic!(
        sp::PicParticles, grid::PICGrid, ic::AbstractInitialCondition;
        rng::AbstractRNG = Random.default_rng(), random_pos::Bool = false
    )
    cfg = sp.config
    s = sp.species_id
    dens = (x, y, z) -> begin
        n = ic_density(ic, s, cfg, x, y, z)
        n === nothing ? cfg.density : cfg.mass * n
    end
    ubulk = (x, y, z) -> cfg.u_bulk .+ ic_drift(ic, s, cfg, x, y, z)
    uth = (x, y, z) -> cfg.u_th .* ic_thermal_scale(ic, s, cfg, x, y, z)
    return init_particles_maxwellian!(
        sp, grid; density_fn = dens, u_bulk_fn = ubulk, u_th_fn = uth,
        rng = rng, random_pos = random_pos
    )
end

"""
    apply_initial_condition!(sim, ic::AbstractInitialCondition; rng=Random.default_rng(), random_pos=false)

Apply a preset initial condition to a `HybridSimulation`, `ImplicitPICSimulation` or
`ExplicitPICSimulation`: load the particles of every species (unless the IC is pure EM),
apply a [`BeamIC`](@ref) split, then set E and B and deposit the initial moments.
Returns the resolved IC.
"""
function apply_initial_condition!(
        sim, ic::AbstractInitialCondition;
        rng::AbstractRNG = Random.default_rng(), random_pos::Bool = false
    )
    grid = sim.grid
    return _with_gpu_stream(grid; sync_on_exit = true) do
        ric = resolve_ic(ic, grid)
        if ic_loads_particles(ric)
            for sp in sim.species
                load_species_ic!(sp, grid, ric; rng = rng, random_pos = random_pos)
            end
        end
        _init_fields!(
            sim; B_fn = (x, y, z) -> last(ic_fields(ric, x, y, z)),
            E_fn = (x, y, z) -> first(ic_fields(ric, x, y, z))
        )
        return ric
    end
end

function apply_initial_condition!(
        sim, ic::BeamIC; rng::AbstractRNG = Random.default_rng(), random_pos::Bool = false,
        B_fn = (x, y, z) -> (0.0, 0.0, 0.0), E_fn = (x, y, z) -> (0.0, 0.0, 0.0)
    )
    grid = sim.grid
    1 <= ic.species <= length(sim.species) || throw(ArgumentError("BeamIC: species index out of range"))
    return _with_gpu_stream(grid; sync_on_exit = true) do
        for sp in sim.species
            init_particles_maxwellian!(sp, grid; rng = rng, random_pos = random_pos)
        end
        apply_beam_split!(sim.species[ic.species], grid, ic)
        _init_fields!(sim; B_fn = B_fn, E_fn = E_fn)
        return ic
    end
end

# ---------------------------------------------------------------------------
# UniformStateIC & ShockTubeIC (mirrors #UNIFORMSTATE / #SHOCKTUBE / #SHOCKPOSITION)
# ---------------------------------------------------------------------------

"""
    UniformStateIC(; B0=(0,0,1), u_bulk=(0,0,0), E0=nothing, density=1.0)

Uniform background plasma & electromagnetic field initializer. If `E0 === nothing`, sets
the ideal convective electric field `E0 = -u_bulk × B0`.
"""
Base.@kwdef struct UniformStateIC <: AbstractInitialCondition
    B0::NTuple{3, Float64} = (0.0, 0.0, 1.0)
    u_bulk::NTuple{3, Float64} = (0.0, 0.0, 0.0)
    E0::Union{Nothing, NTuple{3, Float64}} = nothing
    density::Float64 = 1.0
end

function ic_fields(ic::UniformStateIC, x::Float64, y::Float64, z::Float64)
    B = ic.B0
    E = if ic.E0 !== nothing
        ic.E0
    else
        u = ic.u_bulk
        (-(u[2] * B[3] - u[3] * B[2]), -(u[3] * B[1] - u[1] * B[3]), -(u[1] * B[2] - u[2] * B[1]))
    end
    return (E, B)
end

ic_density(ic::UniformStateIC, s::Int, cfg::SpeciesConfig, x::Float64, y::Float64, z::Float64) = ic.density
ic_drift(ic::UniformStateIC, s::Int, cfg::SpeciesConfig, x::Float64, y::Float64, z::Float64) = ic.u_bulk

"""
    ShockTubeIC(; axis=1, shock_position=0.5, width=0.0,
                  density_left=1.0, density_right=1.0,
                  u_left=(0,0,0), u_right=(0,0,0),
                  vth_scale_left=1.0, vth_scale_right=1.0,
                  B_left=(0,0,1), B_right=(0,0,1))

1D/2D/3D planar Riemann shock-tube initial condition across `x[axis] == shock_position`
with optional smooth `tanh` transition `width`. Automatically sets convective `E = -u × B`.
"""
Base.@kwdef struct ShockTubeIC <: AbstractInitialCondition
    axis::Int = 1
    shock_position::Float64 = 0.5
    width::Float64 = 0.0
    density_left::Float64 = 1.0
    density_right::Float64 = 1.0
    u_left::NTuple{3, Float64} = (0.0, 0.0, 0.0)
    u_right::NTuple{3, Float64} = (0.0, 0.0, 0.0)
    vth_scale_left::Float64 = 1.0
    vth_scale_right::Float64 = 1.0
    B_left::NTuple{3, Float64} = (0.0, 0.0, 1.0)
    B_right::NTuple{3, Float64} = (0.0, 0.0, 1.0)
end

@inline function _shock_alpha(ic::ShockTubeIC, x::Float64, y::Float64, z::Float64)::Float64
    coord = ic.axis == 1 ? x : (ic.axis == 2 ? y : z)
    s = coord - ic.shock_position
    if ic.width <= 0.0
        return s >= 0.0 ? 1.0 : 0.0
    end
    return 0.5 * (1.0 + tanh(s / ic.width))
end

function ic_fields(ic::ShockTubeIC, x::Float64, y::Float64, z::Float64)
    a = _shock_alpha(ic, x, y, z)
    om = 1.0 - a
    B = (
        om * ic.B_left[1] + a * ic.B_right[1],
        om * ic.B_left[2] + a * ic.B_right[2],
        om * ic.B_left[3] + a * ic.B_right[3],
    )
    u = (
        om * ic.u_left[1] + a * ic.u_right[1],
        om * ic.u_left[2] + a * ic.u_right[2],
        om * ic.u_left[3] + a * ic.u_right[3],
    )
    E = (-(u[2] * B[3] - u[3] * B[2]), -(u[3] * B[1] - u[1] * B[3]), -(u[1] * B[2] - u[2] * B[1]))
    return (E, B)
end

function ic_density(ic::ShockTubeIC, s::Int, cfg::SpeciesConfig, x::Float64, y::Float64, z::Float64)
    a = _shock_alpha(ic, x, y, z)
    return (1.0 - a) * ic.density_left + a * ic.density_right
end

function ic_drift(ic::ShockTubeIC, s::Int, cfg::SpeciesConfig, x::Float64, y::Float64, z::Float64)
    a = _shock_alpha(ic, x, y, z)
    om = 1.0 - a
    return (
        om * ic.u_left[1] + a * ic.u_right[1],
        om * ic.u_left[2] + a * ic.u_right[2],
        om * ic.u_left[3] + a * ic.u_right[3],
    )
end

function ic_thermal_scale(ic::ShockTubeIC, s::Int, cfg::SpeciesConfig, x::Float64, y::Float64, z::Float64)
    a = _shock_alpha(ic, x, y, z)
    return sqrt(max(0.0, (1.0 - a) * ic.vth_scale_left^2 + a * ic.vth_scale_right^2))
end

"""
    rankine_hugoniot_perp_shock(; n1=1.0, B1=1.0, T1=0.1, M_A=3.0, gamma=5/3,
                                  shock_position=0.5, width=0.0, axis=1) -> ShockTubeIC

Construct a stationary perpendicular MHD Rankine–Hugoniot shock in the shock rest frame
(`B ⊥ n`, `u ∥ n`) with upstream density `n1`, magnetic field `B1`, temperature `T1` (`p1 = n1 * T1`),
and upstream Alfvén Mach number `M_A = u1 / v_A1` (`v_A1 = B1 / sqrt(4π n1)`).
"""
function rankine_hugoniot_perp_shock(;
        n1::Float64 = 1.0,
        B1::Float64 = 1.0,
        T1::Float64 = 0.1,
        M_A::Float64 = 3.0,
        gamma::Float64 = 5.0 / 3.0,
        shock_position::Float64 = 0.5,
        width::Float64 = 0.0,
        axis::Int = 1
    )::ShockTubeIC
    va1 = B1 / sqrt(4.0 * π * n1)
    u1 = M_A * va1
    p1 = n1 * T1
    beta1 = 8.0 * π * p1 / (B1 * B1)
    # Solve quadratic for compression ratio r = n2/n1 = B2/B1 = u1/u2:
    # 2(2 - γ) r^2 + [2 γ (β1 + 1) + (γ - 1) γ M_A^2] r - γ (γ + 1) M_A^2 = 0
    A = 2.0 * (2.0 - gamma)
    B = 2.0 * gamma * (beta1 + 1.0) + (gamma - 1.0) * gamma * M_A^2
    C = -gamma * (gamma + 1.0) * M_A^2
    r = (-B + sqrt(max(0.0, B * B - 4.0 * A * C))) / (2.0 * A)

    n2 = r * n1
    u2 = u1 / r
    B2 = r * B1
    # Momentum conservation: p2 + B2^2/(8π) + n2 u2^2 = p1 + B1^2/(8π) + n1 u1^2
    p2 = p1 + (B1 * B1 - B2 * B2) / (8.0 * π) + n1 * u1 * u1 * (1.0 - 1.0 / r)
    T2 = max(1.0e-12, p2 / n2)

    uL = axis == 1 ? (u1, 0.0, 0.0) : (axis == 2 ? (0.0, u1, 0.0) : (0.0, 0.0, u1))
    uR = axis == 1 ? (u2, 0.0, 0.0) : (axis == 2 ? (0.0, u2, 0.0) : (0.0, 0.0, u2))
    BL = axis == 3 ? (B1, 0.0, 0.0) : (0.0, 0.0, B1)
    BR = axis == 3 ? (B2, 0.0, 0.0) : (0.0, 0.0, B2)

    return ShockTubeIC(
        axis = axis, shock_position = shock_position, width = width,
        density_left = n1, density_right = n2,
        u_left = uL, u_right = uR,
        vth_scale_left = 1.0, vth_scale_right = sqrt(T2 / max(T1, 1.0e-30)),
        B_left = BL, B_right = BR
    )
end

# Neutral exosphere and EUV attenuation (port of C++ FLEKS UserSource.h exosphere part).
#
# Everything is evaluated in code units: the physical inputs (n0 [m^-3], H [m], σ [m^2],
# T [K], ...) are converted once by `to_config(us, spec)`. Ratios such as τ = n σ H or
# r/H are unit-free, so the formulas are those of C++ FLEKS / BATSRUS ModUserMars.

const _EXO_EXPONENTIAL = 1
const _EXO_POWERLAW = 2
const _EXO_CHAMBERLAIN = 3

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

struct NeutralComponentCode
    kind::Int
    n0::Float64
    H::Float64
    k::Float64
    T0::Float64
    name::String
end

function to_config(us::AbstractUnitSystem, c::NeutralComponent)::NeutralComponentCode
    kind = c.profile === :exponential ? _EXO_EXPONENTIAL :
        c.profile === :powerlaw ? _EXO_POWERLAW :
        c.profile === :chamberlain ? _EXO_CHAMBERLAIN :
        throw(ArgumentError("NeutralComponent: unknown profile :$(c.profile)"))
    H = c.H === nothing ? 0.0 : to_code(us, :length, c.H)
    (kind != _EXO_POWERLAW && H <= 0) && throw(ArgumentError("NeutralComponent $(c.name): profile :$(c.profile) needs H > 0"))
    T0 = to_code(us, :temperature, c.T)
    T0 > 0 || throw(ArgumentError("NeutralComponent $(c.name): T must be positive (temperature of new ions)"))
    return NeutralComponentCode(kind, to_code(us, :number_density, c.n0), H, c.k, T0, c.name)
end

"""
    ShadowCylinder(us; solar_dir, radius, half_height)

Geometric shadow cylinder behind the planet (C++ `#SHADOWCYLINDER`): photo-ionization is
zero inside it.
"""
struct ShadowCylinder
    dir::SVector{3, Float64}
    radius::Float64
    half_height::Float64
end
function ShadowCylinder(us::AbstractUnitSystem; solar_dir, radius, half_height)
    d = SVector{3, Float64}(_vec3(solar_dir))
    norm(d) > 0 || throw(ArgumentError("ShadowCylinder: solar_dir must be non-zero"))
    return ShadowCylinder(d / norm(d), to_code(us, :length, radius), to_code(us, :length, half_height))
end

"""
    OpticalDepth(us; cross_sections, solar_dir, scale_heights=nothing, chapman=false,
                 min_production=nothing, tau_floor=6e-3, tau_cutoff=11.5, cos_sza_floor=5e-4,
                 chapman_tau_max=13.8, chapman_component=nothing)

EUV attenuation ``e^{-\\tau/\\mu}`` with the vertical column ``\\tau = \\sum_c n_c\\sigma_c H_c``
(C++ `#OPTICALDEPTH`, BATSRUS ModUserMars). `cross_sections` (m²) and optional
`scale_heights` (lengths; `nothing` entries use the profile scale height) are per neutral
component. With `chapman=true` the Smith & Smith Chapman function is used instead of
``1/\\mu``. Behind the terminator a corona is lit along rays grazing the planet at the
tangent radius.
"""
struct OpticalDepth
    sigma::Vector{Float64}
    H::Vector{Float64}           # < 0: profile scale height
    dir::SVector{3, Float64}
    chapman::Bool
    min_production::Float64
    tau_floor::Float64
    tau_cutoff::Float64
    cos_sza_floor::Float64
    chapman_tau_max::Float64
    chapman_component::Int       # 0: auto (largest vertical optical depth)
end
function OpticalDepth(
        us::AbstractUnitSystem; cross_sections, solar_dir, scale_heights = nothing, chapman::Bool = false,
        min_production = nothing, tau_floor::Real = 6.0e-3, tau_cutoff::Real = 11.5,
        cos_sza_floor::Real = 5.0e-4, chapman_tau_max::Real = 13.8, chapman_component = nothing
    )
    σ = Float64[to_code(us, :cross_section, s) for s in cross_sections]
    any(<(0), σ) && throw(ArgumentError("OpticalDepth: cross sections must be >= 0"))
    any(>(0), σ) || throw(ArgumentError("OpticalDepth: needs at least one positive cross section"))
    H = scale_heights === nothing ? fill(-1.0, length(σ)) :
        Float64[h === nothing ? -1.0 : to_code(us, :length, h) for h in scale_heights]
    length(H) == length(σ) || throw(ArgumentError("OpticalDepth: scale_heights must match cross_sections"))
    d = SVector{3, Float64}(_vec3(solar_dir))
    norm(d) > 0 || throw(ArgumentError("OpticalDepth: solar_dir must be non-zero"))
    (0 < cos_sza_floor < 1) || throw(ArgumentError("OpticalDepth: cos_sza_floor must be in (0, 1)"))
    tau_floor >= 0 || throw(ArgumentError("OpticalDepth: tau_floor must be >= 0"))
    tau_cutoff > 0 || throw(ArgumentError("OpticalDepth: tau_cutoff must be > 0"))
    mp = min_production === nothing ? (chapman ? 1.0e-6 : 1.0e-5) : Float64(min_production)
    (0 <= mp <= 1) || throw(ArgumentError("OpticalDepth: min_production must be in [0, 1]"))
    return OpticalDepth(
        σ, H, d / norm(d), chapman, mp, Float64(tau_floor), Float64(tau_cutoff),
        Float64(cos_sza_floor), Float64(chapman_tau_max),
        chapman_component === nothing ? 0 : Int(chapman_component)
    )
end

"""
    ExosphereModel

Code-unit neutral exosphere: planet radius and center, neutral components, optional
shadow cylinder or optical-depth attenuation, inner body radius (plasma-free region)
and photochemical radius (below which ionization does not feed the plasma).
Build it with [`exosphere`](@ref).
"""
struct ExosphereModel
    Rp::Float64
    center::SVector{3, Float64}
    comps::Vector{NeutralComponentCode}
    shadow::Union{Nothing, ShadowCylinder}
    optical::Union{Nothing, OpticalDepth}
    inner_radius::Float64
    photochem_radius::Float64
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
    (shadow !== nothing && optical_depth !== nothing) && throw(
        ArgumentError(
            "exosphere: a shadow cylinder and optical-depth attenuation describe the same physics; keep one"
        )
    )
    comps = NeutralComponentCode[to_config(us, c) for c in components]
    isempty(comps) && throw(ArgumentError("exosphere: needs at least one neutral component"))
    if optical_depth !== nothing
        length(optical_depth.sigma) == length(comps) ||
            throw(ArgumentError("OpticalDepth: one cross section per neutral component required"))
    end
    exo = ExosphereModel(
        to_code(us, :length, planet_radius), SVector{3, Float64}(to_code(us, :length, _vec3(center))),
        comps, shadow, optical_depth,
        inner_radius === nothing ? 0.0 : to_code(us, :length, inner_radius),
        photochem_radius === nothing ? 0.0 : to_code(us, :length, photochem_radius)
    )
    if optical_depth !== nothing
        for (i, c) in enumerate(comps)
            optical_depth.sigma[i] > 0 && exo_scale_height(exo, exo.Rp, i) <= 0 &&
                throw(ArgumentError("OpticalDepth: component $i has a cross section but no usable scale height"))
        end
        if optical_depth.chapman && optical_depth.chapman_component == 0
            best, bi = -1.0, 1
            for i in eachindex(comps)
                h = exo_scale_height(exo, exo.Rp, i)
                (optical_depth.sigma[i] <= 0 || h <= 0) && continue
                τ = exo_component_density(exo, exo.Rp, i) * optical_depth.sigma[i] * h
                τ > best && ((best, bi) = (τ, i))
            end
            exo = ExosphereModel(
                exo.Rp, exo.center, comps, shadow,
                OpticalDepth(
                    optical_depth.sigma, optical_depth.H, optical_depth.dir, true,
                    optical_depth.min_production, optical_depth.tau_floor,
                    optical_depth.tau_cutoff, optical_depth.cos_sza_floor,
                    optical_depth.chapman_tau_max, bi
                ),
                exo.inner_radius, exo.photochem_radius
            )
        end
    end
    return exo
end

n_components(exo::ExosphereModel) = length(exo.comps)

"""
    exo_component_density(exo, r, c) -> Float64

Number density of neutral component `c` at radius `r` (zero inside the planet).
"""
function exo_component_density(exo::ExosphereModel, r::Float64, c::Int)
    r < exo.Rp && return 0.0
    p = exo.comps[c]
    if p.kind == _EXO_EXPONENTIAL
        return p.H > 0 ? p.n0 * exp(-(r - exo.Rp) / p.H) : 0.0
    elseif p.kind == _EXO_POWERLAW
        return r > 0 ? p.n0 * (exo.Rp / r)^p.k : 0.0
    else
        return (exo.Rp > 0 && r > 0) ? p.n0 * exp(-p.H * (1 / exo.Rp - 1 / r)) : 0.0
    end
end

"""
    exo_density(exo, r) -> Float64

Total neutral number density (sum over components) at radius `r`.
"""
exo_density(exo::ExosphereModel, r::Float64) = sum(c -> exo_component_density(exo, r, c), eachindex(exo.comps))

"""
    exo_scale_height(exo, r, c) -> Float64

Local scale height ``-1/(d\\ln n/dr)`` of component `c` (or the explicit optical-depth
scale height); `0` when undefined.
"""
function exo_scale_height(exo::ExosphereModel, r::Float64, c::Int)
    od = exo.optical
    if od !== nothing && od.H[c] > 0
        return od.H[c]
    end
    r <= 0 && return 0.0
    p = exo.comps[c]
    p.kind == _EXO_EXPONENTIAL && return max(p.H, 0.0)
    p.kind == _EXO_CHAMBERLAIN && return p.H > 0 ? r * r / p.H : 0.0
    return p.k > 0 ? r / p.k : 0.0
end

function _vertical_optical_depth(exo::ExosphereModel, od::OpticalDepth, r::Float64, only::Int)
    τ = 0.0
    for c in eachindex(exo.comps)
        (only > 0 && c != only) && continue
        σ = od.sigma[c]
        σ <= 0 && continue
        h = exo_scale_height(exo, r, c)
        h <= 0 && continue
        τ += exo_component_density(exo, r, c) * σ * h
    end
    return τ
end

function _grazing_optical_depth(exo::ExosphereModel, od::OpticalDepth, p::Float64)
    τ = 0.0
    for c in eachindex(exo.comps)
        σ = od.sigma[c]
        σ <= 0 && continue
        h = exo_scale_height(exo, p, c)
        h <= 0 && continue
        τ += exo_component_density(exo, p, c) * σ * h * sqrt(2π * p / h)
    end
    return τ
end

"""
    chapman_function(Xp, cos_sza) -> Float64

Chapman grazing-incidence function for a curved atmosphere (Smith & Smith 1972 fits,
as in BATSRUS ModUserMars), `Xp = r/H`.
"""
function chapman_function(Xp::Float64, cosSZA::Float64)
    y = sqrt(0.5 * Xp) * abs(cosSZA)
    if cosSZA > 0
        y < 8 && return sqrt(0.5π * Xp) * (1.0606963 + 0.5564383y) / (1.0619896 + 1.7245609y + y * y)
        y < 100 && return sqrt(0.5π * Xp) * 0.56498823 / (0.6651874 + y)
        return 0.0
    end
    sinSZA = sqrt(max(1 - cosSZA^2, 0.0))
    if y < 8
        return sqrt(2π * Xp) * (
            sqrt(sinSZA) * exp(Xp * (1 - sinSZA)) -
                0.5 * (1.0606963 + 0.5564383y) / (1.0619896 + 1.7245609y + y * y)
        )
    end
    y < 100 && return sqrt(2π * Xp) * (
        sqrt(sinSZA) * exp(min(100.0, Xp * (1 - sinSZA))) -
            0.5 * 0.56498823 / (0.6651874 + y)
    )
    return 0.0
end

function _in_shadow(sc::ShadowCylinder, x::SVector{3, Float64})
    proj = dot(x, sc.dir)
    proj >= 0 && return false
    -proj > sc.half_height && return false
    return dot(x, x) - proj^2 <= sc.radius^2
end

"""
    photo_attenuation(exo, x, r) -> Float64

Attenuation factor (0..1) of the ionizing flux at position `x` relative to the planet
center (`r = |x|`), port of C++ `UserSource::photo_attenuation`.
"""
function photo_attenuation(exo::ExosphereModel, x::SVector{3, Float64}, r::Float64)
    sc = exo.shadow
    od = exo.optical
    if od === nothing
        return (sc !== nothing && _in_shadow(sc, x)) ? 0.0 : 1.0
    end
    rs = max(r, 1.0e-3 * max(exo.Rp, 1.0e-300))
    proj = dot(x, od.dir)
    cosSZA = proj / rs
    mu = max(cosSZA, od.cos_sza_floor)
    if od.chapman
        c = od.chapman_component > 0 ? od.chapman_component : 1
        τv = _vertical_optical_depth(exo, od, r, c)
        τv > od.chapman_tau_max && return od.min_production * max(mu, od.min_production)
        h = exo_scale_height(exo, r, c)
        h <= 0 && return od.min_production
        ch = chapman_function(r / h, cosSZA)
        ch <= 0 && return od.min_production * max(mu, od.min_production)
        return max(exp(-τv * ch), od.min_production)
    end
    τ = if proj <= 0
        p = sqrt(max(r * r - proj * proj, 0.0))
        p <= exo.Rp && return od.min_production
        max(_grazing_optical_depth(exo, od, p), od.tau_floor)
    else
        max(_vertical_optical_depth(exo, od, r, 0), od.tau_floor) / mu
    end
    τ >= od.tau_cutoff && return od.min_production
    return max(exp(-τ), od.min_production)
end

# ---------------------------------------------------------------------------
# Dual-cell averages (C++ integrate_cube / build_neutral_average)
# ---------------------------------------------------------------------------

const _MAX_CUBE_DEPTH = 8

function _steepest_scale_height(exo::ExosphereModel, rmin::Float64)
    hmin = 1.0e300
    rref = max(rmin, exo.Rp)
    for c in eachindex(exo.comps)
        n = exo_component_density(exo, rref, c)
        n <= 1.0e-20 * max(exo.comps[c].n0, 1.0e-300) && continue
        h = exo_scale_height(exo, rref, c)
        h > 0 && (hmin = min(hmin, h))
    end
    return hmin
end

function _integrate_cube!(
        sumN, sumNA, exo::ExosphereModel, c::SVector{3, Float64}, h::SVector{3, Float64},
        depth::Int, rcut::Float64
    )
    r = norm(c)
    half = 0.5 * norm(h)
    vol = prod(hd -> hd > 0 ? hd : 1.0, h)
    r + half <= rcut && return 0.0
    straddle = r - half < rcut
    hmax = maximum(h)
    hs = _steepest_scale_height(exo, r - half)
    split = straddle ? (hmax > 0.5hs && hs < 1.0e299) : hmax > 2hs
    if split && depth < _MAX_CUBE_DEPTH
        vout = 0.0
        for ic in 0:7
            s1 = (ic & 1) == 1 ? 1 : -1
            s2 = ((ic >> 1) & 1) == 1 ? 1 : -1
            s3 = ((ic >> 2) & 1) == 1 ? 1 : -1
            if (h[1] <= 0 && s1 > 0) || (h[2] <= 0 && s2 > 0) || (h[3] <= 0 && s3 > 0)
                continue
            end
            cc = SVector{3, Float64}(
                h[1] > 0 ? c[1] + s1 * 0.25 * h[1] : c[1],
                h[2] > 0 ? c[2] + s2 * 0.25 * h[2] : c[2],
                h[3] > 0 ? c[3] + s3 * 0.25 * h[3] : c[3]
            )
            hh = SVector{3, Float64}(
                h[1] > 0 ? 0.5 * h[1] : 0.0,
                h[2] > 0 ? 0.5 * h[2] : 0.0,
                h[3] > 0 ? 0.5 * h[3] : 0.0
            )
            vout += _integrate_cube!(sumN, sumNA, exo, cc, hh, depth + 1, rcut)
        end
        return vout
    end
    fout = 1.0
    if straddle
        nin = 0
        for a in 0:3, b in 0:3, e in 0:3
            off = ((a + 0.5) / 4 - 0.5, (b + 0.5) / 4 - 0.5, (e + 0.5) / 4 - 0.5)
            q2 = 0.0
            for d in 1:3
                q2 += (c[d] + off[d] * h[d])^2
            end
            q2 > rcut^2 && (nin += 1)
        end
        fout = nin / 64
    end
    fout <= 0 && return 0.0
    ce = c
    re = r
    if straddle && r > 0
        rE = max(r, rcut + 0.25 * half)
        ce = c * (rE / r)
        re = rE
    end
    re <= 0 && return fout * vol
    att = photo_attenuation(exo, ce, re)
    for k in eachindex(exo.comps)
        n = exo_component_density(exo, re, k)
        n <= 0 && continue
        hC = exo_scale_height(exo, re, k)
        if hC > 0 && !straddle
            for d in 1:3
                a = 0.5 * h[d] * abs(ce[d] / re) / hC
                a > 1.0e-6 && (n *= sinh(a) / a)
            end
        end
        sumN[k] += n * fout * vol
        sumNA[k] += n * att * fout * vol
    end
    return fout * vol
end

"""
    build_neutral_average(grid, exo) -> Vector{MultiFab}

Per level nodal MultiFab with `3nC + 1` components: dual-cell averages ⟨n_c⟩,
⟨n_c·att⟩ above the photochemical boundary, ⟨n_c⟩ above it, and the plasma (outside
body) volume fraction of the dual cell. This prevents an unresolved thin atmosphere from
aliasing with the grid.
"""
function build_neutral_average(grid::FLEKSGrid, exo::ExosphereModel)
    nC = n_components(exo)
    out = [allocate_node_mf(grid, l, 3nC + 1) for l in 0:(n_levels(grid) - 1)]
    rcut = max(exo.inner_radius, exo.Rp)
    rprod = max(rcut, exo.photochem_radius)
    @no_escape begin
        sumN = @alloc(Float64, nC)
        sumNA = @alloc(Float64, nC)
        prodN = @alloc(Float64, nC)
        prodNA = @alloc(Float64, nC)
        dN = @alloc(Float64, nC)
        dNA = @alloc(Float64, nC)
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
                    vout = _integrate_cube!(sumN, sumNA, exo, cvec, hbox, 0, rcut)
                    vpl = vout
                    if exo.inner_radius <= 0
                        vpl = vbox
                    elseif rcut > exo.inner_radius
                        fill!(dN, 0.0); fill!(dNA, 0.0)
                        vpl = _integrate_cube!(dN, dNA, exo, cvec, hbox, 0, exo.inner_radius)
                    end
                    if rprod > rcut
                        fill!(prodN, 0.0); fill!(prodNA, 0.0)
                        _integrate_cube!(prodN, prodNA, exo, cvec, hbox, 0, rprod)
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
    end
    return out
end

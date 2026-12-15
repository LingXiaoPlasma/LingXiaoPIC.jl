# Ionization, charge exchange, recombination, chemistry, source particles and ionospheric
# emission (port of C++ FLEKS UserSource::set_source, Particles::apply_loss,
# Particles::add_particles_source, Pic::inject_ionosphere_emission).
#
# All quantities are in code units (see `units.jl`); every physical input goes through
# `to_code`. Per step:
#   1. `set_source!`       nodal loss frequencies ν_s and source rates of every species,
#   2. `apply_particle_loss!`  w ← w e^{-ν dt} (Russian roulette below a weight floor),
#   3. `add_particles_source!` Maxwellian source particles carrying S_n dt,
#   4. `emit_ionosphere_particles!` outward half-Maxwellian shell emission.

# ---------------------------------------------------------------------------
# Physical specs
# ---------------------------------------------------------------------------

"""
    ElectronImpact(us; E_ion, A, K, X)

Electron-impact ionization of one neutral component (C++ `#ELECTRONIMPACT`):
``\\langle\\sigma v\\rangle = A\\, t^K/(X+t)\\, e^{-E_\\text{ion}/T_e}``, ``t = T_e/E_\\text{ion}``,
with `E_ion` an energy (e.g. `13.6u"eV"`), `A` a rate coefficient (e.g. `u"cm^3/s"`),
`K`, `X` dimensionless.
"""
struct ElectronImpact
    E_ion::Float64
    A::Float64
    K::Float64
    X::Float64
end
ElectronImpact(us::AbstractUnitSystem; E_ion, A, K::Real, X::Real) =
    ElectronImpact(to_code(us, :energy, E_ion), to_code(us, :rate_coefficient, A), Float64(K), Float64(X))

"""
    Recombination(us; species, k0, temp_exp=0.0, T_ref=nothing)

Dissociative/radiative recombination of ion `species` with electrons (C++
`#RECOMBINATION`): ``k(T_e) = k_0 (T_\\text{ref}/T_e)^\\alpha``, loss frequency ``k n_e``.
"""
struct Recombination
    species::Int
    k0::Float64
    temp_exp::Float64
    T_ref::Float64
end
function Recombination(us::AbstractUnitSystem; species::Int, k0, temp_exp::Real = 0.0, T_ref = nothing)
    k = to_code(us, :rate_coefficient, k0)
    k > 0 || throw(ArgumentError("Recombination: k0 must be positive"))
    (temp_exp != 0 && T_ref === nothing) && throw(ArgumentError("Recombination: temp_exp ≠ 0 needs T_ref"))
    return Recombination(species, k, Float64(temp_exp), T_ref === nothing ? 0.0 : to_code(us, :temperature, T_ref))
end

"""
    ChemistryReaction(us; reactant=0, product=0, neutral=0, photo_rate=nothing, k=nothing,
                      temp_exp=0.0, T_ref=nothing)

One reaction of the unified chemistry table (C++ `#CHEMISTRY`). `reactant`/`product` are
species indices (0 = none: ionization of a neutral, resp. recombination), `neutral` a
neutral component index (0 = none). Give either a photo rate (frequency, attenuated by the
EUV model) or a thermal rate coefficient `k` with optional ``(T_\\text{ref}/T_e)^\\alpha``.
"""
struct ChemistryReaction
    reactant::Int
    product::Int
    neutral::Int
    is_photo::Bool
    rate::Float64
    temp_exp::Float64
    T_ref::Float64
end
function ChemistryReaction(
        us::AbstractUnitSystem; reactant::Int = 0, product::Int = 0, neutral::Int = 0,
        photo_rate = nothing, k = nothing, temp_exp::Real = 0.0, T_ref = nothing
    )
    (photo_rate === nothing) == (k === nothing) &&
        throw(ArgumentError("ChemistryReaction: give exactly one of photo_rate or k"))
    (reactant == 0 && product == 0) && throw(ArgumentError("ChemistryReaction: reactant and product both 0 (no-op)"))
    photo = photo_rate !== nothing
    photo && neutral == 0 && throw(ArgumentError("ChemistryReaction: photoionization needs a neutral component"))
    (!photo && neutral == 0 && reactant == 0) &&
        throw(ArgumentError("ChemistryReaction: thermal reaction with neither neutral nor reactant ion"))
    rate = photo ? to_code(us, :frequency, photo_rate) : to_code(us, :rate_coefficient, k)
    return ChemistryReaction(
        reactant, product, neutral, photo, rate, Float64(temp_exp),
        T_ref === nothing ? 0.0 : to_code(us, :temperature, T_ref)
    )
end

"""
    SourceParticles(; ppc=(1,1,1), adaptive_ppc=false, min_weight_ratio=0.0)

Source-particle injection options (C++ `#SOURCEPARTICLES`, `#ADAPTIVESOURCEPPC`).
`min_weight_ratio > 0` enables the weight floor: no source particle is lighter than
`min_weight_ratio` times a reference-plasma particle; weaker cells inject one floor-weight
particle with probability `source/floor` (Russian roulette, mass conserved on average).
"""
Base.@kwdef struct SourceParticles
    ppc::NTuple{3, Int} = (1, 1, 1)
    adaptive_ppc::Bool = false
    min_weight_ratio::Float64 = 0.0
end

"""
    IonosphereEmission(us; radius, solar_dir, noon, night, ppc, rates, temperatures)

Ionospheric outflow from a spherical shell (C++ `#IONOSPHEREEMISSION`): species `s` emits
`rates[s]` particles per second (a frequency, e.g. `1e24u"s^-1"`) from the one-cell shell
just outside `radius`, weighted by the day/night profile
``f = \\text{noon} + (\\text{night}-\\text{noon})(1-\\cos\\chi)`` (``f=\\text{night}`` on the night side),
as an outward half-Maxwellian at `temperatures[s]`. In full PIC co-located electrons
balance the charge exactly.
"""
struct IonosphereEmission
    radius::Float64
    dir::SVector{3, Float64}
    noon::Float64
    night::Float64
    ppc::Int
    rates::Vector{Float64}       # [particles / code time]
    temperatures::Vector{Float64}
    velocity_mode::Symbol
    u_out::Float64
end
function IonosphereEmission(
        radius::Float64, dir::SVector{3, Float64}, noon::Float64, night::Float64,
        ppc::Int, rates::Vector{Float64}, temperatures::Vector{Float64},
    )
    return IonosphereEmission(
        radius, dir, noon, night, ppc, rates, temperatures, :half_maxwellian, 0.0,
    )
end
function IonosphereEmission(
        us::AbstractUnitSystem; radius, solar_dir, noon::Real, night::Real, ppc::Int,
        rates, temperatures, velocity_mode::Symbol = :half_maxwellian, u_out::Real = 0.0
    )
    d = SVector{3, Float64}(_vec3(solar_dir))
    (norm(d) > 0 && ppc >= 1) || throw(ArgumentError("IonosphereEmission: solar_dir and ppc must be positive"))
    r = to_code(us, :length, radius)
    r > 0 || throw(ArgumentError("IonosphereEmission: radius must be positive"))
    velocity_mode in (:half_maxwellian, :isotropic, :ambipolar) ||
        throw(ArgumentError("IonosphereEmission: velocity_mode must be :half_maxwellian, :isotropic, or :ambipolar (got :$velocity_mode)"))
    u_code = Float64(to_code(us, :velocity, u_out))
    u_code >= 0.0 || throw(ArgumentError("IonosphereEmission: u_out must be >= 0"))
    rt = Float64[to_code(us, :frequency, q) for q in rates]
    Ts = Float64[to_code(us, :temperature, T) for T in temperatures]
    (any(<(0), rt) || any(<(0), Ts)) && throw(ArgumentError("IonosphereEmission: rates and temperatures must be >= 0"))
    length(rt) == length(Ts) || throw(ArgumentError("IonosphereEmission: one rate and temperature per species"))
    # rates are "particles per unit time": a count, not a density, so only the time unit converts
    return IonosphereEmission(r, d / norm(d), Float64(noon), Float64(night), ppc, rt, Ts, velocity_mode, u_code)
end

# ---------------------------------------------------------------------------
# Reaction set
# ---------------------------------------------------------------------------

"""
    ReactionSet(us, sim; exosphere, component_species=nothing, photo_rates=nothing,
                electron_impact=nothing, cx_cross_sections=nothing, recombination=[],
                chemistry=[], source_particles=SourceParticles(), emission=nothing)

Code-unit reaction/source configuration attached to a simulation's grid and species:

- `component_species[c]`: species produced by ionization / charge exchange of neutral
  component `c` (required for photo-ionization, electron impact and charge exchange),
- `photo_rates[c]`: unattenuated photo-ionization frequencies,
- `electron_impact[c]`: [`ElectronImpact`](@ref) per component,
- `cx_cross_sections[c, s]`: constant charge-exchange cross sections (area) between
  component `c` and ion species `s` (loss frequency ``n_n\\sigma|\\mathbf u_s|``, the new ion
  appears at rest at the neutral temperature),
- `recombination`: [`Recombination`](@ref) list, `chemistry`: [`ChemistryReaction`](@ref)
  list (mutually exclusive with photo-ionization, charge exchange and recombination),
- `emission`: optional [`IonosphereEmission`](@ref).

The electron species is the first negatively charged kinetic species (full PIC); in hybrid
runs the electrons are a quasi-neutral fluid with the solver electron temperature.
"""
struct ReactionSourceScratch
    T0::Vector{Float64}
    mass::Vector{Float64}
    Z::Vector{Float64}
    nuL::Vector{Float64}
    nuR::Vector{Float64}
    stf::Vector{Float64}
    Sn::Vector{Float64}
    Su::Matrix{Float64}
    ST::Vector{Float64}
    nsp::Vector{Float64}
    usp::Matrix{Float64}
    Tsp::Vector{Float64}
    umag::Vector{Float64}
    chem_nu::Vector{Float64}
    mom_views::Vector{AMReX.Array4View{AMReX.AMREX_REAL_TYPE}}
    src_views::Vector{AMReX.Array4View{AMReX.AMREX_REAL_TYPE}}
    lss_views::Vector{AMReX.Array4View{AMReX.AMREX_REAL_TYPE}}
    rng::Random.Xoshiro
end

mutable struct ReactionSet
    const exo::Union{Nothing, Exosphere.AbstractNeutralModel}
    const comp_species::Vector{Int}
    const photo::Vector{Float64}
    const impact::Vector{ElectronImpact}
    const cx::Matrix{Float64}
    const recomb::Vector{Recombination}
    const chem::Vector{ChemistryReaction}
    const srcp::SourceParticles
    const emission::Union{Nothing, IonosphereEmission}
    const emission_weights::Union{Nothing, Vector{AMReX.JlMultiFabAllocated}}
    const electron_species::Int
    const hybrid_Te::Float64
    const n_ref::Float64                              # reference ion number density (weight floors)
    const active_only::Bool                           # restrict creation/loss/deposition to Bit.is_kinetic_active cells
    const neu::Vector{AMReX.JlMultiFabAllocated}            # dual-cell neutral averages
    const neu_kin::Vector{AMReX.JlMultiFabAllocated}        # dual-cell neutral (ux, uy, uz, T) per species
    const node_source::Vector{Vector{AMReX.JlMultiFabAllocated}}   # per species: S_n, S_n u (3), S_n T
    const node_loss::Vector{Vector{AMReX.JlMultiFabAllocated}}     # per species: ν
    step::Int
    const inject_count::Vector{Int}
    const inject_mass::Vector{Float64}
    const scratch::ReactionSourceScratch
end

_species_of(sim) = sim.species
_hybrid_Te(sim::HybridSimulation) = sim.solver_cfg.electron_temperature
_hybrid_Te(sim) = 0.0

function ReactionSet(
        us::AbstractUnitSystem, sim; exosphere::Union{Nothing, Exosphere.AbstractNeutralModel} = nothing,
        component_species = nothing, photo_rates = nothing, electron_impact = nothing,
        cx_cross_sections = nothing, recombination = Recombination[], chemistry = ChemistryReaction[],
        source_particles::SourceParticles = SourceParticles(),
        emission::Union{Nothing, IonosphereEmission} = nothing,
        active_only::Bool = false
    )
    grid = sim.grid
    species = _species_of(sim)
    nS = length(species)
    nC = exosphere === nothing ? 0 : n_components(exosphere)
    eidx = something(findfirst(sp -> sp.charge < 0 && !sp.config.is_neutral, species), 0)
    is_ion(s) = 1 <= s <= nS && species[s].charge > 0

    photo = photo_rates === nothing ? Float64[] : Float64[to_code(us, :frequency, q) for q in photo_rates]
    impact = electron_impact === nothing ? ElectronImpact[] : collect(ElectronImpact, electron_impact)
    cx = cx_cross_sections === nothing ? zeros(0, 0) :
        [to_code(us, :cross_section, cx_cross_sections[c, s]) for c in axes(cx_cross_sections, 1), s in axes(cx_cross_sections, 2)]
    maps = !isempty(photo) || !isempty(impact) || !isempty(cx)
    if maps || !isempty(chemistry)
        exosphere === nothing && throw(ArgumentError("ReactionSet: ionization/charge exchange/chemistry need an exosphere"))
    end
    csp = component_species === nothing ? Int[] : collect(Int, component_species)
    if maps
        length(csp) == nC || throw(ArgumentError("ReactionSet: component_species needs one species per neutral component"))
        all(is_ion, csp) || throw(ArgumentError("ReactionSet: component_species must name ion species"))
    end
    isempty(photo) || length(photo) == nC || throw(ArgumentError("ReactionSet: one photo rate per component"))
    isempty(impact) || length(impact) == nC || throw(ArgumentError("ReactionSet: one ElectronImpact per component"))
    isempty(cx) || size(cx) == (nC, nS) || throw(ArgumentError("ReactionSet: cx_cross_sections must be nComponents × nSpecies"))
    for r in recombination
        is_ion(r.species) || throw(ArgumentError("Recombination: species $(r.species) is not an ion species"))
    end
    if !isempty(chemistry)
        (!isempty(photo) || !isempty(cx) || !isempty(recombination)) && throw(
            ArgumentError(
                "ReactionSet: chemistry cannot be combined with photo-ionization, charge exchange or recombination"
            )
        )
        for rx in chemistry
            (rx.reactant == 0 || is_ion(rx.reactant)) || throw(ArgumentError("ChemistryReaction: reactant $(rx.reactant) out of range"))
            (rx.product == 0 || is_ion(rx.product)) || throw(ArgumentError("ChemistryReaction: product $(rx.product) out of range"))
            rx.neutral <= nC || throw(ArgumentError("ChemistryReaction: neutral $(rx.neutral) > number of components"))
        end
    end
    nref = sum((sp.config.density / sp.mass for sp in species if sp.charge > 0); init = 0.0)
    nlev = n_levels(grid)
    neu = exosphere === nothing ? AMReX.JlMultiFabAllocated[] : build_neutral_average(grid, exosphere)
    neu_kin = exosphere === nothing ? AMReX.JlMultiFabAllocated[] : build_neutral_kinematics(grid, exosphere)
    src = [[allocate_node_mf(grid, l, 5) for l in 0:(nlev - 1)] for _ in 1:nS]
    loss = [[allocate_node_mf(grid, l, 1) for l in 0:(nlev - 1)] for _ in 1:nS]
    T0 = nC == 0 ? Float64[] : _exo_T0(exosphere)
    mass = Float64[sp.mass for sp in species]
    Z = Float64[sp.charge for sp in species]
    scratch = ReactionSourceScratch(
        T0, mass, Z,
        zeros(nS), zeros(nS), ones(nS),
        zeros(nS), zeros(3, nS), zeros(nS),
        zeros(nS), zeros(3, nS), zeros(nS),
        zeros(nS), zeros(length(chemistry)),
        Vector{AMReX.Array4View{AMReX.AMREX_REAL_TYPE}}(undef, nS),
        Vector{AMReX.Array4View{AMReX.AMREX_REAL_TYPE}}(undef, nS),
        Vector{AMReX.Array4View{AMReX.AMREX_REAL_TYPE}}(undef, nS),
        Random.Xoshiro(1)
    )
    em_weights = if emission === nothing
        nothing
    else
        c = exosphere === nothing ? grid.config.body_center : _exo_center(exosphere, grid)
        emission_shell_weights(grid, emission, c)
    end
    return ReactionSet(
        exosphere, csp, photo, impact, cx, collect(Recombination, recombination),
        collect(ChemistryReaction, chemistry), source_particles, emission, em_weights, eidx,
        _hybrid_Te(sim), nref, active_only, neu, neu_kin, src, loss, 0, zeros(Int, nS), zeros(nS), scratch
    )
end

"""
    stiff_factor(nu_dt) -> Float64

Fraction ``(1-e^{-\\nu\\Delta t})/(\\nu\\Delta t)`` of the linear-rate loss that an
exponential decay over one step really removes; products are scaled with it so they carry
exactly the reactant mass lost, also for stiff rates.
"""
@inline stiff_factor(nudt::Float64) = nudt < 1.0e-8 ? 1.0 : -expm1(-nudt) / nudt

@inline function _chem_k(rx::ChemistryReaction, Te::Float64)
    k = rx.rate
    (rx.temp_exp != 0 && Te > 0) && (k *= (rx.T_ref / Te)^rx.temp_exp)
    return k
end
@inline function _recomb_k(r::Recombination, Te::Float64)
    k = r.k0
    (r.temp_exp != 0 && Te > 0) && (k *= (r.T_ref / Te)^r.temp_exp)
    return k
end
@inline function _impact_rate(ei::ElectronImpact, ne::Float64, Te::Float64)
    (ne <= 0 || Te <= 0) && return 0.0
    t = Te / ei.E_ion
    return ne * ei.A * t^ei.K / (ei.X + t) * exp(-ei.E_ion / Te)
end

"""
    set_source!(rs::ReactionSet, sim, dt)

Port of C++ `UserSource::set_source`: from the current plasma moments (`sim.node_plasma`)
and the dual-cell neutral averages compute, at every node, the loss frequency of every
species and the source rates (number, momentum, thermal energy) of new particles.
"""
function set_source!(rs::ReactionSet, sim, dt::Float64)
    grid = sim.grid
    species = _species_of(sim)
    nS = length(species)
    nS == 0 && return nothing
    grid.is_gpu && return _gpu_set_source!(rs, sim, dt)
    nC = rs.exo === nothing ? 0 : n_components(rs.exo)
    eS = rs.electron_species
    sc = rs.scratch
    T0 = sc.T0
    mass = sc.mass
    Z = sc.Z
    nuL = sc.nuL
    nuR = sc.nuR
    stf = sc.stf
    Sn = sc.Sn
    Su = sc.Su
    ST = sc.ST
    nsp = sc.nsp
    usp = sc.usp
    Tsp = sc.Tsp
    umag = sc.umag
    chem_nu = sc.chem_nu
    mom = sc.mom_views
    src = sc.src_views
    lss = sc.lss_views
    has_cx = !isempty(rs.cx)
    has_photo = !isempty(rs.photo)
    has_impact = !isempty(rs.impact)
    has_comp = !isempty(rs.comp_species)
    has_chem = !isempty(rs.chem)

    for lev in 0:(n_levels(grid) - 1)
        for s in 1:nS
            AMReX.set_val!(rs.node_source[s][lev + 1], 0.0)
            AMReX.set_val!(rs.node_loss[s][lev + 1], 0.0)
        end
        AMReX.each_fab(rs.node_source[1][lev + 1]) do mfi, vbx, _
            @inbounds for s in 1:nS
                mom[s] = AMReX.array4(sim.node_plasma[s][lev + 1], mfi)
                src[s] = AMReX.array4(rs.node_source[s][lev + 1], mfi)
                lss[s] = AMReX.array4(rs.node_loss[s][lev + 1], mfi)
            end
            neu = nC > 0 ? AMReX.array4(rs.neu[lev + 1], mfi) : src[1]
            nkin = nC > 0 ? AMReX.array4(rs.neu_kin[lev + 1], mfi) : src[1]
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for k in rz, j in ry, i in rx
                # plasma state of the node
                for s in 1:nS
                    ms = mom[s]
                    ρ = ms[i, j, k, iRho_]
                    if ρ > 0
                        inv_rho = 1.0 / ρ
                        ns = ρ / mass[s]
                        nsp[s] = ns
                        ux = ms[i, j, k, iMx_] * inv_rho
                        uy = ms[i, j, k, iMy_] * inv_rho
                        uz = ms[i, j, k, iMz_] * inv_rho
                        usp[1, s] = ux
                        usp[2, s] = uy
                        usp[3, s] = uz
                        umag[s] = sqrt(ux * ux + uy * uy + uz * uz)
                        p = (ms[i, j, k, iPxx_] + ms[i, j, k, iPyy_] + ms[i, j, k, iPzz_]) / 3
                        Tsp[s] = max(p, 0.0) / ns
                    else
                        nsp[s] = 0.0
                        Tsp[s] = 0.0
                        usp[1, s] = 0.0
                        usp[2, s] = 0.0
                        usp[3, s] = 0.0
                        umag[s] = 0.0
                    end
                end
                if eS > 0
                    ne = nsp[eS]; Te = Tsp[eS]
                else
                    ne = 0.0
                    for s in 1:nS
                        Z[s] > 0 && (ne += Z[s] * nsp[s])
                    end
                    Te = rs.hybrid_Te
                end
                frac = nC > 0 ? neu[i, j, k, 3nC + 1] : 1.0
                inv_frac = frac > 0 ? 1.0 / frac : 0.0

                fill!(nuL, 0.0); fill!(nuR, 0.0); fill!(Sn, 0.0); fill!(Su, 0.0); fill!(ST, 0.0)
                # ---- loss frequencies ----
                if has_cx
                    for c in 1:nC
                        nn = frac > 0 ? neu[i, j, k, c] * inv_frac : 0.0
                        nn <= 0 && continue
                        for s in 1:nS
                            Z[s] > 0 || continue
                            nuL[s] += nn * rs.cx[c, s] * umag[s]
                        end
                    end
                end
                for r in rs.recomb
                    ν = _recomb_k(r, Te) * ne
                    nuL[r.species] += ν
                    nuR[r.species] += ν
                end
                if has_chem
                    for ir in eachindex(rs.chem)
                        rx_item = rs.chem[ir]
                        if rx_item.reactant > 0
                            c = rx_item.neutral
                            ν = if rx_item.is_photo
                                ep = neu[i, j, k, 2nC + c]
                                rx_item.rate * (ep > 0 ? neu[i, j, k, nC + c] / ep : 0.0)
                            else
                                _chem_k(rx_item, Te) * (c > 0 ? (frac > 0 ? neu[i, j, k, c] * inv_frac : 0.0) : ne)
                            end
                            chem_nu[ir] = ν
                            ν <= 0 && continue
                            nuL[rx_item.reactant] += ν
                            rx_item.product == 0 && (nuR[rx_item.reactant] += ν)
                        else
                            chem_nu[ir] = 0.0
                        end
                    end
                end
                for s in 1:nS
                    stf[s] = stiff_factor(nuL[s] * dt)
                end
                # ---- ionization and charge-exchange products ----
                if has_comp
                    for c in 1:nC
                        p = rs.comp_species[c]
                        dens = neu[i, j, k, c]
                        dens <= 0 && continue
                        Sion = 0.0
                        has_photo && (Sion += rs.photo[c] * neu[i, j, k, nC + c])
                        has_impact && (Sion += _impact_rate(rs.impact[c], ne, Te) * neu[i, j, k, 2nC + c])
                        Scx = 0.0
                        if has_cx
                            for s in 1:nS
                                (Z[s] > 0 && nsp[s] > 0) || continue
                                Scx += dens * nsp[s] * stf[s] * rs.cx[c, s] * umag[s]
                            end
                        end
                        S = Sion + Scx
                        base_k = 4 * (c - 1)
                        unx = nkin[i, j, k, base_k + 1]
                        uny = nkin[i, j, k, base_k + 2]
                        unz = nkin[i, j, k, base_k + 3]
                        Tn = nkin[i, j, k, base_k + 4]
                        Sn[p] += S
                        Su[1, p] += S * unx
                        Su[2, p] += S * uny
                        Su[3, p] += S * unz
                        ST[p] += S * Tn
                        if Sion > 0 && eS > 0
                            Sn[eS] += Sion
                            Su[1, eS] += Sion * unx
                            Su[2, eS] += Sion * uny
                            Su[3, eS] += Sion * unz
                            ST[eS] += Sion * Tn
                        end
                    end
                end
                # ---- chemistry products ----
                if has_chem
                    for ir in eachindex(rs.chem)
                        rx_item = rs.chem[ir]
                        c = rx_item.neutral
                        sR = 0.0
                        if rx_item.reactant > 0
                            ν = chem_nu[ir]
                            sR = ν * stf[rx_item.reactant] * nsp[rx_item.reactant] * frac
                        elseif c > 0
                            sR = rx_item.is_photo ? rx_item.rate * neu[i, j, k, nC + c] : _chem_k(rx_item, Te) * ne * neu[i, j, k, 2nC + c]
                        end
                        (rx_item.product <= 0 || sR <= 0) && continue
                        p = rx_item.product
                        Sn[p] += sR
                        if rx_item.reactant > 0
                            r = rx_item.reactant
                            for d in 1:3
                                Su[d, p] += sR * usp[d, r]
                            end
                            ST[p] += sR * Tsp[r]
                        else
                            kT = c > 0 ? T0[c] : 0.0
                            ST[p] += sR * kT
                            if eS > 0
                                Sn[eS] += sR
                                ST[eS] += sR * kT
                            end
                        end
                    end
                end
                # ---- electron loss by recombination ----
                if eS > 0
                    recomb = 0.0
                    for s in 1:nS
                        nuR[s] > 0 && (recomb += nsp[s] * nuR[s] * stf[s])
                    end
                    if recomb > 0 && ne > 0
                        nuL[eS] = dt > 0 ? -log1p(-min(recomb * dt / ne, 1 - 1.0e-12)) / dt : recomb / ne
                    end
                end
                for s in 1:nS
                    sr = src[s]
                    sr[i, j, k, 1] = Sn[s]
                    sr[i, j, k, 2] = Su[1, s]
                    sr[i, j, k, 3] = Su[2, s]
                    sr[i, j, k, 4] = Su[3, s]
                    sr[i, j, k, 5] = ST[s]
                    lss[s][i, j, k, 1] = nuL[s]
                end
            end
        end
        for s in 1:nS
            AMReX.fill_boundary!(rs.node_source[s][lev + 1], geometry(grid, lev))
            AMReX.fill_boundary!(rs.node_loss[s][lev + 1], geometry(grid, lev))
        end
    end
    if rs.exo !== nothing && Exosphere.coupling_mode(rs.exo) === Exosphere.TwoWayCoupling()
        _deposit_pic_neutral_feedback!(rs, sim, dt)
    end
    return nothing
end

function _deposit_pic_neutral_feedback!(rs::ReactionSet, sim, dt::Float64)
    exo = rs.exo
    grid = sim.grid
    nC = n_components(exo)
    nC == 0 && return nothing
    species = _species_of(sim)
    nS = length(species)
    is_fake_2d = grid.is_fake_2d
    has_cx = !isempty(rs.cx)
    has_photo = !isempty(rs.photo)
    has_impact = !isempty(rs.impact)
    eS = rs.electron_species
    mass = rs.scratch.mass
    Z = rs.scratch.Z

    for lev in 0:(n_levels(grid) - 1)
        plo = prob_lo(grid, lev)
        dx = cell_size(grid, lev)
        inv_dx = inv_cell_size(grid, lev)
        cs = grid.cell_status[lev + 1]
        host_cs = AMReX.is_host_accessible(cs) ? cs : AMReX.copy_mf_to_host!(AMReX.pinned_imultifab(cs; nghost = 0), cs; nghost = 0, sync = true)
        host_moms = if AMReX.is_host_accessible(sim.node_plasma[1][lev + 1])
            [sim.node_plasma[s][lev + 1] for s in 1:nS]
        else
            [AMReX.copy_mf_to_host!(AMReX.pinned_multifab(sim.node_plasma[s][lev + 1]), sim.node_plasma[s][lev + 1]; nghost = -1, sync = true) for s in 1:nS]
        end
        AMReX.each_fab(host_cs) do mfi, vbx, status
            rx, ry, rz = AMReX.bounds(vbx)
            mom = [AMReX.array4(host_moms[s], mfi) for s in 1:nS]
            @inbounds for k in rz, j in ry, i in rx
                st = status[i, j, k, 1]
                Bit.is_refined(st) && continue
                Bit.is_body(st) && continue
                rs.active_only && !Bit.is_kinetic_active(st) && continue

                xc = plo[1] + (i + 0.5) * dx[1]
                yc = plo[2] + (j + 0.5) * dx[2]
                zc = is_fake_2d ? 0.0 : plo[3] + (k + 0.5) * dx[3]
                pos = SVector{3, Float64}(xc, yc, zc)
                (i0, j0, k0), _, w = find_node_interpolation_cic(xc, yc, zc, plo, inv_dx, is_fake_2d)

                # Estimate cell-center ion states and electron pressure/density
                ne = 0.0
                for s in 1:nS
                    rho_s = _cic_scalar(mom[s], i0, j0, k0, w, iRho_, is_fake_2d)
                    if Z[s] > 0 && rho_s > 0.0
                        ne += Z[s] * (rho_s / mass[s])
                    elseif s == eS && rho_s > 0.0
                        ne = rho_s / mass[s]
                    end
                end
                Te = if eS > 0
                    rho_e = _cic_scalar(mom[eS], i0, j0, k0, w, iRho_, is_fake_2d)
                    ne_loc = rho_e > 0 ? rho_e / mass[eS] : 0.0
                    pe_loc = (
                        _cic_scalar(mom[eS], i0, j0, k0, w, iPxx_, is_fake_2d) +
                            _cic_scalar(mom[eS], i0, j0, k0, w, iPyy_, is_fake_2d) +
                            _cic_scalar(mom[eS], i0, j0, k0, w, iPzz_, is_fake_2d)
                    ) / 3
                    ne_loc > 0 ? max(pe_loc, 0.0) / ne_loc : rs.hybrid_Te
                else
                    rs.hybrid_Te
                end

                att = Float64(Exosphere.photo_attenuation(exo, pos))
                for c in 1:nC
                    ns_c = Exosphere.neutral_state(exo, pos; species = c)
                    dens = Float64(ns_c.n)
                    dens <= 0.0 && continue
                    m_n = Float64(Exosphere.species_mass(exo, c))
                    un = SVector{3, Float64}(ns_c.u[1], ns_c.u[2], ns_c.u[3])
                    Tn = Float64(ns_c.T)
                    un2 = un[1]^2 + un[2]^2 + un[3]^2

                    # Photo + electron-impact neutral loss rate density
                    Sion = 0.0
                    has_photo && (Sion += rs.photo[c] * dens * att)
                    has_impact && (Sion += _impact_rate(rs.impact[c], ne, Te) * dens)
                    dn_tot = -Sion
                    dmom_tot = -(m_n * Sion) * un
                    dE_tot = -Sion * (0.5 * m_n * un2 + 1.5 * Tn)

                    # Charge-exchange momentum & energy transfer between ions and neutrals
                    if has_cx
                        for s in 1:nS
                            (Z[s] > 0) || continue
                            rho_s = _cic_scalar(mom[s], i0, j0, k0, w, iRho_, is_fake_2d)
                            rho_s <= 0.0 && continue
                            n_s = rho_s / mass[s]
                            ux_s = _cic_scalar(mom[s], i0, j0, k0, w, iMx_, is_fake_2d) / rho_s
                            uy_s = _cic_scalar(mom[s], i0, j0, k0, w, iMy_, is_fake_2d) / rho_s
                            uz_s = _cic_scalar(mom[s], i0, j0, k0, w, iMz_, is_fake_2d) / rho_s
                            us2 = ux_s^2 + uy_s^2 + uz_s^2
                            ps = (
                                _cic_scalar(mom[s], i0, j0, k0, w, iPxx_, is_fake_2d) +
                                    _cic_scalar(mom[s], i0, j0, k0, w, iPyy_, is_fake_2d) +
                                    _cic_scalar(mom[s], i0, j0, k0, w, iPzz_, is_fake_2d)
                            ) / 3
                            Ts = max(ps, 0.0) / n_s
                            um_s = sqrt(us2)
                            rcx = dens * n_s * rs.cx[c, s] * um_s
                            u_vec_s = SVector{3, Float64}(ux_s, uy_s, uz_s)
                            dmom_tot += rcx * (mass[s] * u_vec_s - m_n * un)
                            dE_tot += rcx * ((0.5 * mass[s] * us2 + 1.5 * Ts) - (0.5 * m_n * un2 + 1.5 * Tn))
                        end
                    end

                    Exosphere.deposit_neutral_source!(
                        exo, pos, Exosphere.MomentSource(dn_tot, dmom_tot, dE_tot), c,
                    )
                end
            end
        end
    end
    return nothing
end

Base.@propagate_inbounds @inline function _cic_scalar(arr, i0, j0, k0, w, comp, is_fake_2d)
    w_lo, w_hi = w
    v = w_lo[1] * arr[i0, j0, k0, comp] + w_lo[2] * arr[i0 + 1, j0, k0, comp] +
        w_lo[3] * arr[i0, j0 + 1, k0, comp] + w_lo[4] * arr[i0 + 1, j0 + 1, k0, comp]
    if !is_fake_2d
        v += w_hi[1] * arr[i0, j0, k0 + 1, comp] + w_hi[2] * arr[i0 + 1, j0, k0 + 1, comp] +
            w_hi[3] * arr[i0, j0 + 1, k0 + 1, comp] + w_hi[4] * arr[i0 + 1, j0 + 1, k0 + 1, comp]
    end
    return v
end

@inline function _splitmix64(x::UInt64)::UInt64
    z = x + 0x9e3779b97f4a7c15
    z = (z ⊻ (z >> 30)) * 0xbf58476d1ce4e5b9
    z = (z ⊻ (z >> 27)) * 0x94d049bb133111eb
    return z ⊻ (z >> 31)
end

@inline function _reseed_cell_rng!(
        rng::Random.Xoshiro, lev::Int, i::Int, j::Int, k::Int, salt::Int, step::Int
    )
    s = _splitmix64(reinterpret(UInt64, Int64(step)) ⊻ (_splitmix64(reinterpret(UInt64, Int64(salt))) * 0x9e3779b97f4a7c15))
    s = _splitmix64(s ⊻ reinterpret(UInt64, Int64(lev)))
    s = _splitmix64(s ⊻ reinterpret(UInt64, Int64(i)))
    s = _splitmix64(s ⊻ reinterpret(UInt64, Int64(j)))
    s = _splitmix64(s ⊻ reinterpret(UInt64, Int64(k)))
    s0 = _splitmix64(s)
    s1 = _splitmix64(s0)
    s2 = _splitmix64(s1)
    s3 = _splitmix64(s2)
    (s0 | s1 | s2 | s3) == 0 && (s0 = 0x01)
    rng.s0 = s0
    rng.s1 = s1
    rng.s2 = s2
    rng.s3 = s3
    @static if :s4 in fieldnames(Random.Xoshiro)
        rng.s4 = _splitmix64(s3)
    end
    return rng
end

"""
    apply_particle_loss!(sp::PicParticles, grid, node_loss, dt; step=0, min_loss_weight_ratio=1e-6)

Multiply every particle weight by the interpolated nodal survival factor ``e^{-\\nu\\Delta t}``
(C++ `Particles::apply_loss`). Particles with ``\\nu\\Delta t > 50`` are removed; below
`min_loss_weight_ratio` times a reference particle weight a particle plays Russian roulette
(survives with probability ``w/w_\\min`` at weight ``w_\\min``).
"""
function apply_particle_loss!(
        sp::PicParticles, grid::PICGrid, node_loss::AbstractVector{<:AMReX.JlMultiFab},
        dt::Float64; step::Int = 0, min_loss_weight_ratio::Float64 = 1.0e-6,
        active_only::Bool = false,
        rng::Random.Xoshiro = Random.Xoshiro(1)
    )
    grid.is_gpu && return _gpu_apply_particle_loss!(sp, grid, node_loss, dt, step, min_loss_weight_ratio, active_only, rng)
    is_fake_2d = grid.is_fake_2d
    ppc = sp.config.ppc
    npc = ppc[1] * ppc[2] * (is_fake_2d ? 1 : ppc[3])
    abs_qom = sp.config.is_neutral ? 1.0 : abs(sp.charge) / sp.mass
    for lev in 0:(n_levels(grid) - 1)
        plo = prob_lo(grid, lev)
        inv_dx = inv_cell_size(grid, lev)
        vol = cell_volume(grid, lev)
        wmin = min_loss_weight_ratio * abs_qom * sp.config.density * vol / max(npc, 1)
        cs = active_only ? grid.cell_status[lev + 1] : nothing
        AMReX.each_fab(node_loss[lev + 1]) do mfi, vbx, L
            gidx = Int(AMReX.grid_index(mfi))
            tidx = Int(AMReX.local_tile_index(mfi))
            sv = AMReX.tile_soa_views(sp.pc, lev, gidx, tidx, Val(1), Val(0))
            np = sv.np
            np == 0 && return
            cs_arr = active_only ? AMReX.iarray4(something(cs), mfi) : L
            rx, ry, rz = AMReX.bounds(vbx)
            _reseed_cell_rng!(rng, lev, gidx, tidx, 0, 313, step)
            idv = sv.idcpu
            pxv, pyv, pzv = sv.px, sv.py, sv.pz
            qpv = sv.real[iqp_]
            @inbounds for p in 1:np
                AMReX.is_valid_idcpu(idv[p]) || continue
                if active_only
                    ic = clamp(floor(Int, (pxv[p] - plo[1]) * inv_dx[1]), first(rx), last(rx) - 1)
                    jc = clamp(floor(Int, (pyv[p] - plo[2]) * inv_dx[2]), first(ry), last(ry) - 1)
                    kc = is_fake_2d ? first(rz) : clamp(floor(Int, (pzv[p] - plo[3]) * inv_dx[3]), first(rz), last(rz) - 1)
                    Bit.is_kinetic_active(cs_arr[ic, jc, kc, 1]) || continue
                end
                zp = is_fake_2d ? 0.0 : pzv[p]
                (i0, j0, k0), _, w = find_node_interpolation_cic(pxv[p], pyv[p], zp, plo, inv_dx, is_fake_2d)
                ν = _cic_scalar(L, i0, j0, k0, w, 1, is_fake_2d)
                ν <= 0 && continue
                νdt = ν * dt
                if νdt > 50.0
                    idv[p] = AMReX.make_invalid_idcpu(idv[p])
                    continue
                end
                qpv[p] *= exp(-νdt)
                a = abs(qpv[p])
                if a < wmin
                    if rand(rng) * wmin < a
                        qpv[p] *= wmin / a
                    else
                        idv[p] = AMReX.make_invalid_idcpu(idv[p])
                    end
                end
            end
        end
    end
    AMReX.redistribute!(sp.pc)
    return nothing
end

"""
    add_particles_source!(sp::PicParticles, grid, node_source, dt, opts::SourceParticles;
                          n_ref, step=0) -> Int

Create Maxwellian source particles carrying the nodal source rates `S_n dt` of species `sp`
(C++ `Particles::add_particles_source`), with adaptive PPC and the weight floor of
[`SourceParticles`](@ref). `n_ref` is the reference-plasma ion number density for the floor.
Returns the number of created particles.
"""
function add_particles_source!(
        sp::PicParticles, grid::PICGrid, node_source::AbstractVector{<:AMReX.JlMultiFab},
        dt::Float64, opts::SourceParticles; n_ref::Float64, step::Int = 0,
        active_only::Bool = false,
        rng::Random.Xoshiro = Random.Xoshiro(1)
    )
    sp.config.is_neutral && return 0
    grid.is_gpu && return _gpu_add_particles_source!(sp, grid, node_source, dt, opts, n_ref, step, active_only, rng)
    return _add_particles_source_typed!(sp, grid, node_source, dt, opts, n_ref, step, active_only, rng, grid.body_shape_eff)
end

@noinline function _add_particles_source_typed!(
        sp::PicParticles, grid::PICGrid, node_source::AbstractVector{<:AMReX.JlMultiFab},
        dt::Float64, opts::SourceParticles, n_ref::Float64, step::Int,
        active_only::Bool, rng::Random.Xoshiro, bshape::BS,
    ) where {BS <: Union{Nothing, AbstractGeoShape}}
    is_fake_2d = grid.is_fake_2d
    my_rank = Int(AMReX.mpi_rank())
    abs_qom = abs(sp.charge) / sp.mass
    m = sp.mass
    init_ppc = sp.config.ppc[1] * sp.config.ppc[2] * (is_fake_2d ? 1 : sp.config.ppc[3])
    ndim = is_fake_2d ? 2 : 3
    opts_npc = is_fake_2d ? (opts.ppc[1] * opts.ppc[2]) : (opts.ppc[1] * opts.ppc[2] * opts.ppc[3])
    use_body = grid.config.use_body
    bc = grid.config.body_center
    br2 = grid.config.body_radius^2
    bblo = grid.body_aabb_lo
    bbhi = grid.body_aabb_hi
    sc = sp.sm_scratch
    total_ref = Ref(0)
    for lev in 0:(n_levels(grid) - 1)
        plo = prob_lo(grid, lev)
        dx = cell_size(grid, lev)
        inv_dx = inv_cell_size(grid, lev)
        vol = cell_volume(grid, lev)
        cs = grid.cell_status[lev + 1]
        AMReX.each_fab(cs) do mfi, vbx, status
            S = AMReX.array4(node_source[lev + 1], mfi)
            gidx = Int(AMReX.grid_index(mfi))
            tidx = Int(AMReX.local_tile_index(mfi))
            empty!(sc.new_px); empty!(sc.new_py); empty!(sc.new_pz); empty!(sc.new_qp)
            empty!(sc.new_up); empty!(sc.new_vp); empty!(sc.new_wp)
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for k in rz, j in ry, i in rx
                st = status[i, j, k, 1]
                Bit.is_refined(st) && continue
                active_only && !Bit.is_kinetic_active(st) && continue
                xc = plo[1] + (i + 0.5) * dx[1]
                yc = plo[2] + (j + 0.5) * dx[2]
                zc = is_fake_2d ? bc[3] : plo[3] + (k + 0.5) * dx[3]
                if use_body && _point_inside_body(xc, yc, zc, bc, br2, bshape, bblo, bbhi, is_fake_2d)
                    continue
                end
                (ic0, jc0, kc0), _, wc = find_node_interpolation_cic(xc, yc, zc, plo, inv_dx, is_fake_2d)
                nsrc = _cic_scalar(S, ic0, jc0, kc0, wc, 1, is_fake_2d) * dt
                nsrc <= 0 && continue
                ppc_cell = opts.ppc
                if opts.adaptive_ppc
                    avg_init = (sp.config.density / m) / init_ppc
                    avg_src = nsrc / opts_npc
                    target = 0.1 * avg_init
                    if avg_src < target
                        ratio = (avg_src / target)^(1 / ndim)
                        ppc_cell = is_fake_2d ?
                            (max(1, floor(Int, opts.ppc[1] * ratio)), max(1, floor(Int, opts.ppc[2] * ratio)), 1) :
                            (max(1, floor(Int, opts.ppc[1] * ratio)), max(1, floor(Int, opts.ppc[2] * ratio)), max(1, floor(Int, opts.ppc[3] * ratio)))
                    end
                end
                wscale = 1.0
                _reseed_cell_rng!(rng, lev, i, j, k, 919, step)
                npc = is_fake_2d ? (ppc_cell[1] * ppc_cell[2]) : (ppc_cell[1] * ppc_cell[2] * ppc_cell[3])
                if opts.min_weight_ratio > 0
                    wmin = opts.min_weight_ratio * n_ref / init_ppc
                    if nsrc / npc < wmin
                        npc = 1
                        if nsrc < wmin
                            rand(rng) * wmin >= nsrc && continue
                            wscale = wmin / nsrc
                        end
                    end
                end
                q_coef = sp.qom_sign * abs_qom * vol * m * dt / npc * wscale
                for _ in 1:npc
                    xp = plo[1] + (i + rand(rng)) * dx[1]
                    yp = plo[2] + (j + rand(rng)) * dx[2]
                    zp = is_fake_2d ? 0.0 : plo[3] + (k + rand(rng)) * dx[3]
                    (i0, j0, k0), _, w = find_node_interpolation_cic(xp, yp, zp, plo, inv_dx, is_fake_2d)
                    sn = _cic_scalar(S, i0, j0, k0, w, 1, is_fake_2d)
                    sn <= 0 && continue
                    inv_sn = 1.0 / sn
                    ux = _cic_scalar(S, i0, j0, k0, w, 2, is_fake_2d) * inv_sn
                    uy = _cic_scalar(S, i0, j0, k0, w, 3, is_fake_2d) * inv_sn
                    uz = _cic_scalar(S, i0, j0, k0, w, 4, is_fake_2d) * inv_sn
                    T = max(_cic_scalar(S, i0, j0, k0, w, 5, is_fake_2d) * inv_sn, 0.0)
                    uth = sqrt(T / m)
                    q = q_coef * sn
                    push!(sc.new_px, xp); push!(sc.new_py, yp); push!(sc.new_pz, zp); push!(sc.new_qp, q)
                    push!(sc.new_up, ux + uth * randn(rng)); push!(sc.new_vp, uy + uth * randn(rng))
                    push!(sc.new_wp, uz + uth * randn(rng))
                end
            end
            total_ref[] += _append_particles!(sp, lev, gidx, tidx, sc, my_rank)
        end
    end
    AMReX.redistribute!(sp.pc)
    return total_ref[]
end

function _append_particles!(sp::PicParticles, lev::Int, gidx::Int, tidx::Int, sc::SplitMergeScratch, my_rank::Int)
    return _append_particles!(
        sp, lev, gidx, tidx,
        (sc.new_px, sc.new_py, sc.new_pz, sc.new_qp, sc.new_up, sc.new_vp, sc.new_wp),
        my_rank
    )
end

function _append_particles!(sp::PicParticles, lev::Int, gidx::Int, tidx::Int, new, my_rank::Int)
    n_add = length(new[1])
    n_add == 0 && return 0
    old = Int(AMReX.tile_num_particles(sp.pc, Int32(lev), Int32(gidx), Int32(tidx)))
    AMReX.resize_tile!(sp.pc, Int32(lev), Int32(gidx), Int32(tidx), old + n_add)
    sv = AMReX.tile_soa_views(sp.pc, lev, gidx, tidx, Val(4), Val(1))
    idv = sv.idcpu
    pxv, pyv, pzv = sv.px, sv.py, sv.pz
    qpv = sv.real[iqp_]
    upv = sv.real[iup_]
    vpv = sv.real[ivp_]
    wpv = sv.real[iwp_]
    supv = sv.int[isupID_]
    sid = Int32(sp.species_id)
    @inbounds for n in 1:n_add
        d = old + n
        idv[d] = AMReX.pack_idcpu(sp.next_id, my_rank)
        sp.next_id += 1
        pxv[d] = new[1][n]; pyv[d] = new[2][n]; pzv[d] = new[3][n]
        qpv[d] = new[4][n]; upv[d] = new[5][n]; vpv[d] = new[6][n]; wpv[d] = new[7][n]
        supv[d] = sid
    end
    return n_add
end

"""
    emission_shell_weights(grid, em::IonosphereEmission, center) -> Vector{MultiFab}

Cell weights (summing to one over the domain) of the one-cell emission shell just outside
`em.radius`, proportional to the day/night profile times the cell volume.
"""
function emission_shell_weights(grid::PICGrid, em::IonosphereEmission, center)
    grid.is_gpu && return _gpu_emission_shell_weights(grid, em, center)
    nlev = n_levels(grid)
    is_fake_2d = grid.is_fake_2d
    W = [allocate_cell_mf(grid, l, 1) for l in 0:(nlev - 1)]
    total_ref = Ref(0.0)
    em_dir = SVector{3, Float64}(em.dir[1], em.dir[2], em.dir[3])
    for lev in 0:(nlev - 1)
        plo = prob_lo(grid, lev)
        dx = cell_size(grid, lev)
        vol = cell_volume(grid, lev)
        dmax = is_fake_2d ? max(dx[1], dx[2]) : max(dx[1], dx[2], dx[3])
        cs = grid.cell_status[lev + 1]
        AMReX.each_fab(W[lev + 1]) do mfi, vbx, w
            st = AMReX.iarray4(cs, mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            total_fab = 0.0
            @inbounds for k in rz, j in ry, i in rx
                w[i, j, k, 1] = 0.0
                Bit.is_refined(st[i, j, k, 1]) && continue
                x = SVector(
                    plo[1] + (i + 0.5) * dx[1] - center[1], plo[2] + (j + 0.5) * dx[2] - center[2],
                    is_fake_2d ? 0.0 : plo[3] + (k + 0.5) * dx[3] - center[3]
                )
                r = norm(x)
                (em.radius <= r < em.radius + dmax) || continue
                cosχ = r > 0 ? dot(x, em_dir) / r : 1.0
                f = cosχ > 0 ? em.noon + (em.night - em.noon) * (1 - cosχ) : em.night
                fv = f * vol
                w[i, j, k, 1] = fv
                total_fab += fv
            end
            total_ref[] += total_fab
        end
    end
    total = AMReX.parallel_reduce_sum(total_ref[])
    total > 0 || throw(ArgumentError("IonosphereEmission: no grid cell lies in the emission shell"))
    for mf in W
        AMReX.scale!(mf, 1 / total)
    end
    return W
end

"""
    emit_ionosphere_particles!(species, grid, em::IonosphereEmission, dt; center, step=0) -> Vector{Int}

Inject the ionospheric outflow of one step: for every ion species with a positive rate,
`rate·dt·w/V` new particles per unit volume in each shell cell, `em.ppc` per cell, as an
outward half-Maxwellian; in full PIC co-located electrons with exactly the opposite charge
(distributed over the electron species by their rates). Returns per-species particle counts.
"""
function emit_ionosphere_particles!(
        species::AbstractVector{PicParticles}, grid::PICGrid, em::IonosphereEmission,
        dt::Float64; center = (0.0, 0.0, 0.0), step::Int = 0,
        weights = emission_shell_weights(grid, em, center),
        rng::Random.Xoshiro = Random.Xoshiro(1)
    )
    nS = length(species)
    length(em.rates) == nS || throw(ArgumentError("IonosphereEmission: one rate per species required"))
    grid.is_gpu && return _gpu_emit_ionosphere_particles!(species, grid, em, dt, center, step, weights, rng)
    is_fake_2d = grid.is_fake_2d
    my_rank = Int(AMReX.mpi_rank())
    ions = [s for s in 1:nS if species[s].charge > 0 && em.rates[s] > 0]
    eles = [s for s in 1:nS if species[s].charge < 0]
    erate = sum((em.rates[e] * abs(species[e].charge) for e in eles if em.rates[e] > 0); init = 0.0)
    efrac = Float64[erate > 0 ? em.rates[e] * abs(species[e].charge) / erate : 1 / max(length(eles), 1) for e in eles]
    vte_vec = Float64[sqrt(em.temperatures[e] / species[e].mass) for e in eles]
    v_mode = em.velocity_mode == :half_maxwellian ? 0 : (em.velocity_mode == :isotropic ? 1 : 2)
    v_out = if v_mode == 2
        if em.u_out > 0.0
            em.u_out
        elseif !isempty(ions)
            i0 = ions[1]
            Te_0 = isempty(eles) ? 0.0 : em.temperatures[eles[1]]
            Ti_0 = em.temperatures[i0]
            sqrt(max(0.0, Te_0 + Ti_0) / species[i0].mass)
        else
            0.0
        end
    else
        em.u_out
    end
    counts = zeros(Int, nS)
    for s in ions
        sp = species[s]
        sc = sp.sm_scratch
        vth = sqrt(em.temperatures[s] / sp.mass)
        for lev in 0:(n_levels(grid) - 1)
            plo = prob_lo(grid, lev)
            dx = cell_size(grid, lev)
            vol = cell_volume(grid, lev)
            AMReX.each_fab(weights[lev + 1]) do mfi, vbx, W
                gidx = Int(AMReX.grid_index(mfi))
                tidx = Int(AMReX.local_tile_index(mfi))
                empty!(sc.new_px); empty!(sc.new_py); empty!(sc.new_pz); empty!(sc.new_qp)
                empty!(sc.new_up); empty!(sc.new_vp); empty!(sc.new_wp)
                for ie in eachindex(eles)
                    esc = species[eles[ie]].sm_scratch
                    empty!(esc.new_px); empty!(esc.new_py); empty!(esc.new_pz); empty!(esc.new_qp)
                    empty!(esc.new_up); empty!(esc.new_vp); empty!(esc.new_wp)
                end
                rx, ry, rz = AMReX.bounds(vbx)
                q_coef = sp.qom_sign * abs(sp.charge) * em.rates[s] * dt / em.ppc
                @inbounds for k in rz, j in ry, i in rx
                    w = W[i, j, k, 1]
                    w <= 0 && continue
                    _reseed_cell_rng!(rng, lev, i, j, k, 271 + s, step)
                    q = q_coef * w
                    for _ in 1:em.ppc
                        xp = plo[1] + (i + rand(rng)) * dx[1]
                        yp = plo[2] + (j + rand(rng)) * dx[2]
                        zp = is_fake_2d ? 0.0 : plo[3] + (k + rand(rng)) * dx[3]
                        rx_c = xp - center[1]
                        ry_c = yp - center[2]
                        rz_c = is_fake_2d ? 0.0 : zp - center[3]
                        rmag = sqrt(rx_c * rx_c + ry_c * ry_c + rz_c * rz_c)
                        inv_rm = rmag > 1.0e-30 ? (1.0 / rmag) : 0.0
                        ux_out = v_out * rx_c * inv_rm
                        uy_out = v_out * ry_c * inv_rm
                        uz_out = v_out * rz_c * inv_rm
                        vx = vth * randn(rng); vy = vth * randn(rng); vz = vth * randn(rng)
                        if v_mode == 0 && (vx * rx_c + vy * ry_c + vz * rz_c < 0)
                            vx = -vx; vy = -vy; vz = -vz
                        end
                        vx += ux_out; vy += uy_out; vz += uz_out
                        push!(sc.new_px, xp); push!(sc.new_py, yp); push!(sc.new_pz, zp); push!(sc.new_qp, q)
                        push!(sc.new_up, vx); push!(sc.new_vp, vy); push!(sc.new_wp, vz)
                        for ie in eachindex(eles)
                            vte = vte_vec[ie]
                            vex = vte * randn(rng); vey = vte * randn(rng); vez = vte * randn(rng)
                            if v_mode == 0 && (vex * rx_c + vey * ry_c + vez * rz_c < 0)
                                vex = -vex; vey = -vey; vez = -vez
                            end
                            vex += ux_out; vey += uy_out; vez += uz_out
                            esc = species[eles[ie]].sm_scratch
                            push!(esc.new_px, xp); push!(esc.new_py, yp); push!(esc.new_pz, zp); push!(esc.new_qp, -efrac[ie] * q)
                            push!(esc.new_up, vex); push!(esc.new_vp, vey); push!(esc.new_wp, vez)
                        end
                    end
                end
                counts[s] += _append_particles!(sp, lev, gidx, tidx, sc, my_rank)
                for ie in eachindex(eles)
                    e = eles[ie]
                    counts[e] += _append_particles!(species[e], lev, gidx, tidx, species[e].sm_scratch, my_rank)
                end
            end
        end
    end
    for sp in species
        AMReX.redistribute!(sp.pc)
    end
    return counts
end

_refresh_moments!(sim::HybridSimulation) = sum_all_species_moments!(sim)
_refresh_moments!(sim::ImplicitPICSimulation) = sum_implicit_species_moments!(sim)
_refresh_moments!(sim::ExplicitPICSimulation) = sum_explicit_species_moments!(sim)

"""
    apply_reactions!(sim, rs::ReactionSet, dt)

One reaction/source update: [`set_source!`](@ref) from the current moments, exponential
particle losses, source particles for every species, ionospheric emission, and a moment
refresh. Call it once per step before the field/particle step (see
[`step_with_reactions!`](@ref)).
"""
function apply_reactions!(sim, rs::ReactionSet, dt::Float64)
    grid = sim.grid
    _with_gpu_stream(grid; sync_on_exit = true) do
        species = _species_of(sim)
        rs.step += 1
        set_source!(rs, sim, dt)
        rng = rs.scratch.rng
        for (s, sp) in enumerate(species)
            apply_particle_loss!(sp, grid, rs.node_loss[s], dt; step = rs.step, active_only = rs.active_only, rng = rng)
            rs.inject_count[s] += add_particles_source!(sp, grid, rs.node_source[s], dt, rs.srcp; n_ref = rs.n_ref, step = rs.step, active_only = rs.active_only, rng = rng)
        end
        if rs.emission !== nothing
            c = rs.exo === nothing ? grid.config.body_center : _exo_center(rs.exo, grid)
            w = something(rs.emission_weights)
            cnt = emit_ionosphere_particles!(species, grid, rs.emission, dt; center = c, step = rs.step, weights = w, rng = rng)
            rs.inject_count .+= cnt
        end
        _refresh_moments!(sim)
    end
    return nothing
end

_step!(sim::HybridSimulation, dt) = step_hybrid!(sim, dt)
_step!(sim::ImplicitPICSimulation, dt) = step_implicit_pic!(sim, dt)
_step!(sim::ExplicitPICSimulation, dt) = step_explicit_pic!(sim, dt)

"""
    step_with_reactions!(sim, rs::ReactionSet, dt)

[`apply_reactions!`](@ref) followed by the regular solver step.
"""
function step_with_reactions!(sim, rs::ReactionSet, dt::Float64)
    apply_reactions!(sim, rs, dt)
    _step!(sim, dt)
    return nothing
end

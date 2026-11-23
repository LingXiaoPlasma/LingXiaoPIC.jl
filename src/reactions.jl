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
end
function IonosphereEmission(
        us::AbstractUnitSystem; radius, solar_dir, noon::Real, night::Real, ppc::Int,
        rates, temperatures
    )
    d = SVector{3, Float64}(_vec3(solar_dir))
    (norm(d) > 0 && ppc >= 1) || throw(ArgumentError("IonosphereEmission: solar_dir and ppc must be positive"))
    r = to_code(us, :length, radius)
    r > 0 || throw(ArgumentError("IonosphereEmission: radius must be positive"))
    rt = Float64[to_code(us, :frequency, q) for q in rates]
    Ts = Float64[to_code(us, :temperature, T) for T in temperatures]
    (any(<(0), rt) || any(<(0), Ts)) && throw(ArgumentError("IonosphereEmission: rates and temperatures must be >= 0"))
    length(rt) == length(Ts) || throw(ArgumentError("IonosphereEmission: one rate and temperature per species"))
    # rates are "particles per unit time": a count, not a density, so only the time unit converts
    return IonosphereEmission(r, d / norm(d), Float64(noon), Float64(night), ppc, rt, Ts)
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
mutable struct ReactionSet
    exo::Union{Nothing, ExosphereModel}
    comp_species::Vector{Int}
    photo::Vector{Float64}
    impact::Vector{ElectronImpact}
    cx::Matrix{Float64}
    recomb::Vector{Recombination}
    chem::Vector{ChemistryReaction}
    srcp::SourceParticles
    emission::Union{Nothing, IonosphereEmission}
    electron_species::Int
    hybrid_Te::Float64
    n_ref::Float64                                    # reference ion number density (weight floors)
    neu::Vector{AMReX.JlMultiFabAllocated}            # dual-cell neutral averages
    node_source::Vector{Vector{AMReX.JlMultiFabAllocated}}   # per species: S_n, S_n u (3), S_n T
    node_loss::Vector{Vector{AMReX.JlMultiFabAllocated}}     # per species: ν
    step::Int
    inject_count::Vector{Int}
    inject_mass::Vector{Float64}
end

_species_of(sim) = sim.species
_hybrid_Te(sim::HybridSimulation) = sim.solver_cfg.electron_temperature
_hybrid_Te(sim) = 0.0

function ReactionSet(
        us::AbstractUnitSystem, sim; exosphere::Union{Nothing, ExosphereModel} = nothing,
        component_species = nothing, photo_rates = nothing, electron_impact = nothing,
        cx_cross_sections = nothing, recombination = Recombination[], chemistry = ChemistryReaction[],
        source_particles::SourceParticles = SourceParticles(),
        emission::Union{Nothing, IonosphereEmission} = nothing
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
    src = [[allocate_node_mf(grid, l, 5) for l in 0:(nlev - 1)] for _ in 1:nS]
    loss = [[allocate_node_mf(grid, l, 1) for l in 0:(nlev - 1)] for _ in 1:nS]
    return ReactionSet(
        exosphere, csp, photo, impact, cx, collect(Recombination, recombination),
        collect(ChemistryReaction, chemistry), source_particles, emission, eidx,
        _hybrid_Te(sim), nref, neu, src, loss, 0, zeros(Int, nS), zeros(nS)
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
    nC = rs.exo === nothing ? 0 : n_components(rs.exo)
    eS = rs.electron_species
    @no_escape begin
        T0 = @alloc(Float64, nC)
        if nC > 0
            @inbounds for c in 1:nC
                T0[c] = rs.exo.comps[c].T0
            end
        end
        mass = @alloc(Float64, nS)
        Z = @alloc(Float64, nS)
        @inbounds for s in 1:nS
            mass[s] = species[s].mass
            Z[s] = species[s].charge
        end
        nuL = @alloc(Float64, nS)
        nuR = @alloc(Float64, nS)
        stf = @alloc(Float64, nS)
        Sn = @alloc(Float64, nS)
        Su = @alloc(Float64, 3, nS)
        ST = @alloc(Float64, nS)
        nsp = @alloc(Float64, nS)
        usp = @alloc(Float64, 3, nS)
        Tsp = @alloc(Float64, nS)
        for lev in 0:(n_levels(grid) - 1)
            for s in 1:nS
                AMReX.set_val!(rs.node_source[s][lev + 1], 0.0)
                AMReX.set_val!(rs.node_loss[s][lev + 1], 0.0)
            end
            AMReX.each_fab(rs.node_source[1][lev + 1]) do mfi, vbx, _
                mom = [AMReX.array4(sim.node_plasma[s][lev + 1], mfi) for s in 1:nS]
                src = [AMReX.array4(rs.node_source[s][lev + 1], mfi) for s in 1:nS]
                lss = [AMReX.array4(rs.node_loss[s][lev + 1], mfi) for s in 1:nS]
                neu = nC > 0 ? AMReX.array4(rs.neu[lev + 1], mfi) : nothing
                rx, ry, rz = AMReX.bounds(vbx)
                for k in rz, j in ry, i in rx
                    # plasma state of the node
                    for s in 1:nS
                        ρ = mom[s][i, j, k, iRho_]
                        if ρ > 0
                            nsp[s] = ρ / mass[s]
                            for d in 1:3
                                usp[d, s] = mom[s][i, j, k, iMx_ + d - 1] / ρ
                            end
                            p = (mom[s][i, j, k, iPxx_] + mom[s][i, j, k, iPyy_] + mom[s][i, j, k, iPzz_]) / 3
                            Tsp[s] = max(p, 0.0) / nsp[s]
                        else
                            nsp[s] = 0.0; Tsp[s] = 0.0
                            usp[1, s] = usp[2, s] = usp[3, s] = 0.0
                        end
                    end
                    if eS > 0
                        ne = nsp[eS]; Te = Tsp[eS]
                    else
                        ne = 0.0
                        @inbounds for s in 1:nS
                            Z[s] > 0 && (ne += Z[s] * nsp[s])
                        end
                        Te = rs.hybrid_Te
                    end
                    frac = nC > 0 ? neu[i, j, k, 3nC + 1] : 1.0

                    fill!(nuL, 0.0); fill!(nuR, 0.0); fill!(Sn, 0.0); fill!(Su, 0.0); fill!(ST, 0.0)
                    # ---- loss frequencies ----
                    if !isempty(rs.cx)
                        for c in 1:nC
                            nn = frac > 0 ? neu[i, j, k, c] / frac : 0.0
                            nn <= 0 && continue
                            for s in 1:nS
                                Z[s] > 0 || continue
                                nuL[s] += nn * rs.cx[c, s] * sqrt(usp[1, s]^2 + usp[2, s]^2 + usp[3, s]^2)
                            end
                        end
                    end
                    for r in rs.recomb
                        ν = _recomb_k(r, Te) * ne
                        nuL[r.species] += ν
                        nuR[r.species] += ν
                    end
                    for rx_item in rs.chem
                        rx_item.reactant > 0 || continue
                        c = rx_item.neutral
                        ν = if rx_item.is_photo
                            ep = neu[i, j, k, 2nC + c]
                            rx_item.rate * (ep > 0 ? neu[i, j, k, nC + c] / ep : 0.0)
                        else
                            _chem_k(rx_item, Te) * (c > 0 ? (frac > 0 ? neu[i, j, k, c] / frac : 0.0) : ne)
                        end
                        ν <= 0 && continue
                        nuL[rx_item.reactant] += ν
                        rx_item.product == 0 && (nuR[rx_item.reactant] += ν)
                    end
                    for s in 1:nS
                        stf[s] = stiff_factor(nuL[s] * dt)
                    end
                    # ---- ionization and charge-exchange products ----
                    for c in 1:nC
                        isempty(rs.comp_species) && break
                        p = rs.comp_species[c]
                        dens = neu[i, j, k, c]
                        dens <= 0 && continue
                        Sion = 0.0
                        isempty(rs.photo) || (Sion += rs.photo[c] * neu[i, j, k, nC + c])
                        isempty(rs.impact) || (Sion += _impact_rate(rs.impact[c], ne, Te) * neu[i, j, k, 2nC + c])
                        Scx = 0.0
                        if !isempty(rs.cx)
                            for s in 1:nS
                                (Z[s] > 0 && nsp[s] > 0) || continue
                                Scx += dens * nsp[s] * stf[s] * rs.cx[c, s] * sqrt(usp[1, s]^2 + usp[2, s]^2 + usp[3, s]^2)
                            end
                        end
                        S = Sion + Scx
                        Sn[p] += S
                        ST[p] += S * T0[c]
                        if Sion > 0 && eS > 0
                            Sn[eS] += Sion
                            ST[eS] += Sion * T0[c]
                        end
                    end
                    # ---- chemistry products ----
                    for rx_item in rs.chem
                        c = rx_item.neutral
                        sR = 0.0
                        if rx_item.reactant > 0
                            ν = if rx_item.is_photo
                                ep = neu[i, j, k, 2nC + c]
                                rx_item.rate * (ep > 0 ? neu[i, j, k, nC + c] / ep : 0.0)
                            else
                                _chem_k(rx_item, Te) * (c > 0 ? (frac > 0 ? neu[i, j, k, c] / frac : 0.0) : ne)
                            end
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
                        src[s][i, j, k, 1] = Sn[s]
                        src[s][i, j, k, 2] = Su[1, s]
                        src[s][i, j, k, 3] = Su[2, s]
                        src[s][i, j, k, 4] = Su[3, s]
                        src[s][i, j, k, 5] = ST[s]
                        lss[s][i, j, k, 1] = nuL[s]
                    end
                end
            end
            for s in 1:nS
                AMReX.fill_boundary!(rs.node_source[s][lev + 1], geometry(grid, lev))
                AMReX.fill_boundary!(rs.node_loss[s][lev + 1], geometry(grid, lev))
            end
        end
    end
    return nothing
end

@inline function _cic_scalar(arr, i0, j0, k0, w, comp, is_fake_2d)
    w_lo, w_hi = w
    v = w_lo[1] * arr[i0, j0, k0, comp] + w_lo[2] * arr[i0 + 1, j0, k0, comp] +
        w_lo[3] * arr[i0, j0 + 1, k0, comp] + w_lo[4] * arr[i0 + 1, j0 + 1, k0, comp]
    if !is_fake_2d
        v += w_hi[1] * arr[i0, j0, k0 + 1, comp] + w_hi[2] * arr[i0 + 1, j0, k0 + 1, comp] +
            w_hi[3] * arr[i0, j0 + 1, k0 + 1, comp] + w_hi[4] * arr[i0 + 1, j0 + 1, k0 + 1, comp]
    end
    return v
end

_cell_rng(lev, i, j, k, salt, step) = Random.Xoshiro(hash((lev, i, j, k, salt, step)))

"""
    apply_particle_loss!(sp::PicParticles, grid, node_loss, dt; step=0, min_loss_weight_ratio=1e-6)

Multiply every particle weight by the interpolated nodal survival factor ``e^{-\\nu\\Delta t}``
(C++ `Particles::apply_loss`). Particles with ``\\nu\\Delta t > 50`` are removed; below
`min_loss_weight_ratio` times a reference particle weight a particle plays Russian roulette
(survives with probability ``w/w_\\min`` at weight ``w_\\min``).
"""
function apply_particle_loss!(
        sp::PicParticles, grid::FLEKSGrid, node_loss::AbstractVector{<:AMReX.JlMultiFab},
        dt::Float64; step::Int = 0, min_loss_weight_ratio::Float64 = 1.0e-6
    )
    ppc = sp.config.ppc
    npc = ppc[1] * ppc[2] * (grid.is_fake_2d ? 1 : ppc[3])
    abs_qom = sp.config.is_neutral ? 1.0 : abs(sp.charge) / sp.mass
    for lev in 0:(n_levels(grid) - 1)
        plo = prob_lo(grid, lev)
        inv_dx = inv_cell_size(grid, lev)
        vol = cell_volume(grid, lev)
        wmin = min_loss_weight_ratio * abs_qom * sp.config.density * vol / max(npc, 1)
        AMReX.each_fab(node_loss[lev + 1]) do mfi, vbx, L
            gidx = Int(AMReX.grid_index(mfi))
            tidx = Int(AMReX.local_tile_index(mfi))
            np = Int(AMReX.tile_num_particles(sp.pc, Int32(lev), Int32(gidx), Int32(tidx)))
            np == 0 && return
            rng = _cell_rng(lev, gidx, tidx, 0, 313, step)
            idv = AMReX.tile_idcpu_vec(sp.pc, lev, gidx, tidx)
            pxv, pyv, pzv = AMReX.tile_pos_vecs(sp.pc, lev, gidx, tidx)
            qpv = AMReX.tile_real_vec(sp.pc, lev, gidx, tidx, iqp_)
            @inbounds for p in 1:np
                AMReX.is_valid_idcpu(idv[p]) || continue
                zp = grid.is_fake_2d ? 0.0 : pzv[p]
                (i0, j0, k0), _, w = find_node_interpolation_cic(pxv[p], pyv[p], zp, plo, inv_dx, grid.is_fake_2d)
                ν = _cic_scalar(L, i0, j0, k0, w, 1, grid.is_fake_2d)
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
        sp::PicParticles, grid::FLEKSGrid, node_source::AbstractVector{<:AMReX.JlMultiFab},
        dt::Float64, opts::SourceParticles; n_ref::Float64, step::Int = 0
    )
    sp.config.is_neutral && return 0
    my_rank = Int(AMReX.mpi_rank())
    abs_qom = abs(sp.charge) / sp.mass
    m = sp.mass
    init_ppc = sp.config.ppc[1] * sp.config.ppc[2] * (grid.is_fake_2d ? 1 : sp.config.ppc[3])
    ndim = grid.is_fake_2d ? 2 : 3
    use_body = grid.config.use_body
    bc = grid.config.body_center
    br2 = grid.config.body_radius^2
    total = 0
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
            new = (Float64[], Float64[], Float64[], Float64[], Float64[], Float64[], Float64[])
            rx, ry, rz = AMReX.bounds(vbx)
            for k in rz, j in ry, i in rx
                Bit.is_refined(status[i, j, k, 1]) && continue
                xc = plo[1] + (i + 0.5) * dx[1]
                yc = plo[2] + (j + 0.5) * dx[2]
                zc = grid.is_fake_2d ? 0.0 : plo[3] + (k + 0.5) * dx[3]
                if use_body && (xc - bc[1])^2 + (yc - bc[2])^2 + (grid.is_fake_2d ? 0.0 : (zc - bc[3])^2) < br2
                    continue
                end
                (ic0, jc0, kc0), _, wc = find_node_interpolation_cic(xc, yc, zc, plo, inv_dx, grid.is_fake_2d)
                nsrc = _cic_scalar(S, ic0, jc0, kc0, wc, 1, grid.is_fake_2d) * dt
                nsrc <= 0 && continue
                ppc_cell = opts.ppc
                if opts.adaptive_ppc
                    avg_init = (sp.config.density / m) / init_ppc
                    avg_src = nsrc / prod(opts.ppc[1:ndim])
                    target = 0.1 * avg_init
                    if avg_src < target
                        ratio = (avg_src / target)^(1 / ndim)
                        ppc_cell = ntuple(d -> d <= ndim ? max(1, floor(Int, opts.ppc[d] * ratio)) : 1, 3)
                    end
                end
                wscale = 1.0
                rng = _cell_rng(lev, i, j, k, 919, step)
                if opts.min_weight_ratio > 0
                    wmin = opts.min_weight_ratio * n_ref / init_ppc
                    if nsrc / prod(ppc_cell[1:ndim]) < wmin
                        ppc_cell = (1, 1, 1)
                        if nsrc < wmin
                            rand(rng) * wmin >= nsrc && continue
                            wscale = wmin / nsrc
                        end
                    end
                end
                npc = prod(ppc_cell[1:ndim])
                for _ in 1:npc
                    xp = plo[1] + (i + rand(rng)) * dx[1]
                    yp = plo[2] + (j + rand(rng)) * dx[2]
                    zp = grid.is_fake_2d ? 0.0 : plo[3] + (k + rand(rng)) * dx[3]
                    (i0, j0, k0), _, w = find_node_interpolation_cic(xp, yp, zp, plo, inv_dx, grid.is_fake_2d)
                    sn = _cic_scalar(S, i0, j0, k0, w, 1, grid.is_fake_2d)
                    sn <= 0 && continue
                    u = ntuple(d -> _cic_scalar(S, i0, j0, k0, w, 1 + d, grid.is_fake_2d) / sn, 3)
                    T = max(_cic_scalar(S, i0, j0, k0, w, 5, grid.is_fake_2d) / sn, 0.0)
                    uth = sqrt(T / m)
                    q = sp.qom_sign * abs_qom * vol * m * sn * dt / npc * wscale
                    push!(new[1], xp); push!(new[2], yp); push!(new[3], zp); push!(new[4], q)
                    push!(new[5], u[1] + uth * randn(rng)); push!(new[6], u[2] + uth * randn(rng))
                    push!(new[7], u[3] + uth * randn(rng))
                end
            end
            total += _append_particles!(sp, lev, gidx, tidx, new, my_rank)
        end
    end
    AMReX.redistribute!(sp.pc)
    return total
end

function _append_particles!(sp::PicParticles, lev::Int, gidx::Int, tidx::Int, new, my_rank::Int)
    n_add = length(new[1])
    n_add == 0 && return 0
    old = Int(AMReX.tile_num_particles(sp.pc, Int32(lev), Int32(gidx), Int32(tidx)))
    AMReX.resize_tile!(sp.pc, Int32(lev), Int32(gidx), Int32(tidx), old + n_add)
    idv = AMReX.tile_idcpu_vec(sp.pc, lev, gidx, tidx)
    pxv, pyv, pzv = AMReX.tile_pos_vecs(sp.pc, lev, gidx, tidx)
    qpv = AMReX.tile_real_vec(sp.pc, lev, gidx, tidx, iqp_)
    upv = AMReX.tile_real_vec(sp.pc, lev, gidx, tidx, iup_)
    vpv = AMReX.tile_real_vec(sp.pc, lev, gidx, tidx, ivp_)
    wpv = AMReX.tile_real_vec(sp.pc, lev, gidx, tidx, iwp_)
    supv = AMReX.tile_int_vec(sp.pc, lev, gidx, tidx, isupID_)
    @inbounds for n in 1:n_add
        d = old + n
        idv[d] = AMReX.pack_idcpu(sp.next_id, my_rank)
        sp.next_id += 1
        pxv[d] = new[1][n]; pyv[d] = new[2][n]; pzv[d] = new[3][n]
        qpv[d] = new[4][n]; upv[d] = new[5][n]; vpv[d] = new[6][n]; wpv[d] = new[7][n]
        supv[d] = Int32(sp.species_id)
    end
    return n_add
end

"""
    emission_shell_weights(grid, em::IonosphereEmission, center) -> Vector{MultiFab}

Cell weights (summing to one over the domain) of the one-cell emission shell just outside
`em.radius`, proportional to the day/night profile times the cell volume.
"""
function emission_shell_weights(grid::FLEKSGrid, em::IonosphereEmission, center)
    nlev = n_levels(grid)
    W = [allocate_cell_mf(grid, l, 1) for l in 0:(nlev - 1)]
    total = 0.0
    for lev in 0:(nlev - 1)
        plo = prob_lo(grid, lev)
        dx = cell_size(grid, lev)
        vol = cell_volume(grid, lev)
        dmax = maximum(dx[1:(grid.is_fake_2d ? 2 : 3)])
        cs = grid.cell_status[lev + 1]
        AMReX.each_fab(W[lev + 1]) do mfi, vbx, w
            st = AMReX.iarray4(cs, mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            for k in rz, j in ry, i in rx
                w[i, j, k, 1] = 0.0
                Bit.is_refined(st[i, j, k, 1]) && continue
                x = SVector(
                    plo[1] + (i + 0.5) * dx[1] - center[1], plo[2] + (j + 0.5) * dx[2] - center[2],
                    grid.is_fake_2d ? 0.0 : plo[3] + (k + 0.5) * dx[3] - center[3]
                )
                r = norm(x)
                (em.radius <= r < em.radius + dmax) || continue
                cosχ = r > 0 ? dot(x, em.dir) / r : 1.0
                f = cosχ > 0 ? em.noon + (em.night - em.noon) * (1 - cosχ) : em.night
                w[i, j, k, 1] = f * vol
                total += f * vol
            end
        end
    end
    total = AMReX.parallel_reduce_sum(total)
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
        species::AbstractVector{PicParticles}, grid::FLEKSGrid, em::IonosphereEmission,
        dt::Float64; center = (0.0, 0.0, 0.0), step::Int = 0,
        weights = emission_shell_weights(grid, em, center)
    )
    nS = length(species)
    length(em.rates) == nS || throw(ArgumentError("IonosphereEmission: one rate per species required"))
    my_rank = Int(AMReX.mpi_rank())
    ions = [s for s in 1:nS if species[s].charge > 0 && em.rates[s] > 0]
    eles = [s for s in 1:nS if species[s].charge < 0]
    erate = sum((em.rates[e] * abs(species[e].charge) for e in eles if em.rates[e] > 0); init = 0.0)
    efrac = Dict(e => (erate > 0 ? em.rates[e] * abs(species[e].charge) / erate : 1 / length(eles)) for e in eles)
    counts = zeros(Int, nS)
    for s in ions
        sp = species[s]
        vth = sqrt(em.temperatures[s] / sp.mass)
        for lev in 0:(n_levels(grid) - 1)
            plo = prob_lo(grid, lev)
            dx = cell_size(grid, lev)
            vol = cell_volume(grid, lev)
            AMReX.each_fab(weights[lev + 1]) do mfi, vbx, W
                gidx = Int(AMReX.grid_index(mfi))
                tidx = Int(AMReX.local_tile_index(mfi))
                new = (Float64[], Float64[], Float64[], Float64[], Float64[], Float64[], Float64[])
                enew = Dict(e => (Float64[], Float64[], Float64[], Float64[], Float64[], Float64[], Float64[]) for e in eles)
                rx, ry, rz = AMReX.bounds(vbx)
                for k in rz, j in ry, i in rx
                    w = W[i, j, k, 1]
                    w <= 0 && continue
                    n = em.rates[s] * dt * w / vol
                    rng = _cell_rng(lev, i, j, k, 271 + s, step)
                    q = sp.qom_sign * abs(sp.charge) / sp.mass * sp.mass * n * vol / em.ppc
                    for _ in 1:em.ppc
                        xp = plo[1] + (i + rand(rng)) * dx[1]
                        yp = plo[2] + (j + rand(rng)) * dx[2]
                        zp = grid.is_fake_2d ? 0.0 : plo[3] + (k + rand(rng)) * dx[3]
                        r = (xp - center[1], yp - center[2], grid.is_fake_2d ? 0.0 : zp - center[3])
                        v = (vth * randn(rng), vth * randn(rng), vth * randn(rng))
                        (v[1] * r[1] + v[2] * r[2] + v[3] * r[3] < 0) && (v = .-v)
                        push!(new[1], xp); push!(new[2], yp); push!(new[3], zp); push!(new[4], q)
                        push!(new[5], v[1]); push!(new[6], v[2]); push!(new[7], v[3])
                        for e in eles
                            ep = species[e]
                            vte = sqrt(em.temperatures[e] / ep.mass)
                            ve = (vte * randn(rng), vte * randn(rng), vte * randn(rng))
                            (ve[1] * r[1] + ve[2] * r[2] + ve[3] * r[3] < 0) && (ve = .-ve)
                            b = enew[e]
                            push!(b[1], xp); push!(b[2], yp); push!(b[3], zp); push!(b[4], -efrac[e] * q)
                            push!(b[5], ve[1]); push!(b[6], ve[2]); push!(b[7], ve[3])
                        end
                    end
                end
                counts[s] += _append_particles!(sp, lev, gidx, tidx, new, my_rank)
                for e in eles
                    counts[e] += _append_particles!(species[e], lev, gidx, tidx, enew[e], my_rank)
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
    species = _species_of(sim)
    rs.step += 1
    set_source!(rs, sim, dt)
    for (s, sp) in enumerate(species)
        apply_particle_loss!(sp, grid, rs.node_loss[s], dt; step = rs.step)
        rs.inject_count[s] += add_particles_source!(sp, grid, rs.node_source[s], dt, rs.srcp; n_ref = rs.n_ref, step = rs.step)
    end
    if rs.emission !== nothing
        c = rs.exo === nothing ? grid.config.body_center : Tuple(rs.exo.center)
        cnt = emit_ionosphere_particles!(species, grid, rs.emission, dt; center = c, step = rs.step)
        rs.inject_count .+= cnt
    end
    _refresh_moments!(sim)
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

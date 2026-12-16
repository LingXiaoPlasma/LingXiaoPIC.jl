# Reactions, Exosphere & Ionospheric Sources

This page covers the port of C++ FLEKS `UserSource.h`, `Particles::apply_loss`, `Particles::add_particles_source` and `Pic::inject_ionosphere_emission`. All inputs are physical quantities. They are converted to code units once, and every formula is evaluated in code units.

## Neutral exosphere

Exosphere builders are provided via the `LingXiaoPICExosphereExt` package extension: load `using Exosphere` alongside `using LingXiaoPIC` to construct exosphere models and dual-cell neutral averages.

[`NeutralComponent`](@ref) profiles are measured from the planet radius $R_p$:

| Profile | Density | Scale height |
|---|---|---|
| `:exponential` | $n_0 e^{-(r-R_p)/H}$ | $H$ |
| `:powerlaw` | $n_0 (R_p/r)^k$ | $r/k$ |
| `:chamberlain` | $n_0\exp[-H(1/R_p-1/r)]$ | $r^2/H$ |

[`exosphere`](@ref) assembles the components with an optional attenuation model:

- `Exosphere.ShadowCylinder`: no photo-ionization in the geometric shadow.
- `Exosphere.OpticalDepth`: $e^{-\tau/\mu}$ with the vertical column $\tau=\sum_c n_c\sigma_c H_c$ (BATSRUS `ModUserMars`). Behind the terminator, rays grazing the planet at tangent radius $p$ use the column $\sum_c n_c(p)\sigma_c H_c\sqrt{2\pi p/H_c}$. The Smith & Smith `Exosphere.chapman_function` can be used instead of $1/\mu$.

**Dual-cell averaging.** [`build_neutral_average`](@ref) stores at every node the average of $n_c$ and $n_c\cdot\text{att}$ over the node's dual cell. It does this by adaptive octree integration with the exact planar-exponential box average $\prod_d \sinh(a_d)/a_d$, splitting cubes that straddle the body. This prevents an unresolved thin atmosphere (scale height much smaller than the cell size) from aliasing with the grid.

## Reactions

A [`ReactionSet`](@ref) combines:

| Process | Spec | Loss frequency / source |
|---|---|---|
| Photo-ionization | `photo_rates` | $S = \nu_0\langle n_c\,\text{att}\rangle$ |
| Electron impact | [`ElectronImpact`](@ref) | $S = n_e A\,t^K/(X+t)\,e^{-E_i/T_e}\,\langle n_c\rangle$ |
| Charge exchange (constant σ) | `cx_cross_sections[c,s]` | $\nu_s = n_c\sigma_{cs}\lvert\mathbf u_s\rvert$; the new ion is at rest at $T_c$ |
| Recombination | [`Recombination`](@ref) | $\nu = k_0(T_\text{ref}/T_e)^\alpha n_e$ |
| Chemistry table | [`ChemistryReaction`](@ref) | photo or thermal rates; products inherit the reactant $\mathbf u$ and $T$ |

Products are scaled with the [`stiff_factor`](@ref) $(1-e^{-\nu\Delta t})/(\nu\Delta t)$, so they carry exactly the mass that the reactant particles lose, even when $\nu\Delta t\gg 1$.

Each step of [`apply_reactions!`](@ref) runs:

1. [`set_source!`](@ref): nodal loss frequencies and source rates (number, momentum, thermal energy) of every species.
2. [`apply_particle_loss!`](@ref): $w\leftarrow w\,e^{-\nu\Delta t}$, with Russian roulette below a weight floor.
3. [`add_particles_source!`](@ref): Maxwellian source particles, with adaptive PPC and the [`SourceParticles`](@ref) weight floor (probabilistic injection; mass is conserved on average).
4. [`emit_ionosphere_particles!`](@ref): an [`IonosphereEmission`](@ref) shell with a day/night profile, an outward half-Maxwellian, and in full PIC co-located electrons with exactly opposite charge.

[`step_with_reactions!`](@ref) is `apply_reactions!` followed by the regular solver step.

```julia
using LingXiaoPIC, Exosphere, Unitful
us  = PhysicalUnits(; L=100u"km", c=100u"km/s")
exo = exosphere(us; planet_radius=3389.5u"km", components=[
          NeutralComponent(profile=:exponential, n0=1e17u"m^-3", H=10u"km", T=300u"K", name="O")])
rs  = ReactionSet(us, sim; exosphere=exo, component_species=[2], photo_rates=[1e-6u"s^-1"],
                  cx_cross_sections=fill(1e-19u"m^2", 1, length(sim.species)),
                  source_particles=SourceParticles(ppc=(2, 2, 1), min_weight_ratio=1e-2))
for _ in 1:nsteps
    step_with_reactions!(sim, rs, dt)
end
```

In hybrid runs the electrons are a quasi-neutral fluid: $n_e = \sum_s Z_s n_s$ and $T_e$ is the solver electron temperature. In full PIC the first negatively charged species is the electron.

## Verification (`test/test_reactions.jl`)

The checks below are ported from C++ `tests/reactions`, `tests/exosphere` and `tests/ionosphereemission`, with the C++ tolerances.

**Reactions**

- `ionneutral`: $N_A/N_{A0} = e^{-\nu t}$ within 1%; $N_A+N_B$ is conserved within 1%; the product inherits the reactant drift within 3%.
- `stiff` ($\nu\Delta t = 3$): $N_A+N_B$ is conserved within 1%.
- `recombination_hybrid`: $n/n_0 = 1/(1+kn_0t)$ within 4%.
- `cx`: H⁺ mass is conserved within 1%; $E/E_0 = r+(1-r)e_\text{th}/e_\text{beam}$ with $r=1/(1+n\sigma u_0t)$, within 3%.
- `weightfloor`: injected mass equals $SVt$ within 6%, and the background is untouched. `sourceppc`: exactly one particle per cell and step.
- `electronimpact`: the source rate matches $n_n n_e\langle\sigma v\rangle$. `chemistry`: H⁺ is lost and O₂⁺ grows.

**Exosphere**

- `aligned`/`shifted`: integrated photoproduction vs $4\pi\nu n_0(R^2H+2RH^2+2H^3)$ within 10%, and grid-shift invariant within 5%.
- `corona`: a transparent Chamberlain corona with a geometric shadow, within 5% of an independent quadrature.
- Attenuation: $e^{-\tau/\mu}$ along the subsolar and 60° lines; Chapman function; nightside floor; shadow cylinder.

**Ionospheric emission**

- The emitted mass equals rate × Δt × m.
- All velocities point outward.
- The co-created electrons give exact charge neutrality.


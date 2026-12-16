# Units & Physical Inputs

LingXiaoPIC.jl takes **physical inputs**, in SI or in a convenient planetary unit set (with `Unitful` loaded via `using Unitful` to activate `LingXiaoBaseUnitfulExt` and `LingXiaoPICUnitfulExt`), and converts them **once**, when the simulation is built, into normalized code units. You never convert to code units by hand, and a dimensional number without units is rejected.

```julia
using LingXiaoPIC, Unitful

R_M = 2439.7u"km"                          # Mercury radius
us  = PlanetaryUnits(R_M; c=3000u"km/s")   # 1 code length = 1 R_M, reduced c

dom = Domain(lo=(-4R_M, -4R_M, -0.5R_M), hi=(4R_M, 4R_M, 0.5R_M),
             n_cells=(64, 64, 1), body_radius=R_M)
grid = PICGrid(us, dom)

sw = Species(name="H+", n=30u"cm^-3", velocity=(-400u"km/s", 0u"km/s", 0u"km/s"),
             temperature=10u"eV", ppc=(4, 4, 1))
sim = HybridSimulation(grid, [sw]; units=us,
                       options=HybridOptions(Te=10u"eV", use_hall=true, n_subcycle=2))
```

## Unit systems

| Type | Purpose |
|---|---|
| [`PhysicalUnits`](@ref)`(; L, c, scaling)` | General physical unit system: one code length is `L`, and the (possibly reduced) speed of light `c` is the velocity unit. |
| [`PlanetaryUnits`](@ref)`(R; c, scaling)` | `PhysicalUnits` with one planetary radius as the length unit (the SWMF/BATSRUS convention). |
| [`NormalizedUnits`](@ref)`()` | Explicit opt-in for dimensionless benchmarks: dimensional inputs are bare numbers already in code units. |

Under `PhysicalUnits`, passing a bare number for a dimensional input (anything except zero) raises an `ArgumentError` with a suggested unit. Under `NormalizedUnits`, passing a `Unitful.Quantity` raises an error, because there is no physical scale to convert it with.

## Normalization

The code units reproduce C++ FLEKS (normalized CGS-Gaussian). The speed of light is `1` in code units and the proton charge-to-mass ratio is `1`:

```math
M_0 = 10^{7} L_0 \left(\frac{m_p}{e}\right)^2 S^2,\qquad
\rho_0 = \frac{M_0}{L_0^3},\qquad n_0 = \frac{\rho_0}{m_p},
```
```math
B_0 = \sqrt{10^{-7}\rho_0}\;U_0,\qquad E_0 = U_0 B_0,\qquad P_0 = \rho_0 U_0^2,\qquad T_0 = L_0/U_0 .
```

With this choice the ion inertial length is $d_i = 1/\sqrt{4\pi\rho}$ in code units, and Maxwell's equations keep their Gaussian form ($\nabla\times\mathbf B = 4\pi\mathbf J + \partial_t\mathbf E$). [`si2no_factors`](@ref) returns the C++-named `Si2No*` factors for cross-checking.

## Quantity kinds

[`to_code`](@ref)`(us, kind, x)` and [`to_physical`](@ref)`(us, kind, x[, unit])` convert one quantity. The `kind` makes the meaning unambiguous; for example, `m^-3` is always a particle number density.

| Kind | SI unit | Code value |
|---|---|---|
| `:length`, `:time`, `:velocity` | m, s, m/s | ÷ L₀, T₀, U₀ |
| `:number_density`, `:mass_density` | m⁻³, kg/m³ | ÷ n₀, ρ₀ |
| `:magnetic_field`, `:electric_field` | T, V/m | ÷ B₀, E₀ |
| `:pressure`, `:current_density` | Pa, A/m² | ÷ P₀, J₀ |
| `:temperature` | K **or** energy (eV) | $k_BT/(m_pU_0^2)$ |
| `:energy` (per particle) | J, eV | $E/(m_pU_0^2)$ |
| `:frequency`, `:source_rate` | s⁻¹, m⁻³ s⁻¹ | × T₀, × T₀/n₀ |
| `:rate_coefficient`, `:cross_section` | m³/s, m² | × n₀T₀, × n₀L₀ |
| `:mass`, `:charge` | kg, C | in units of mₚ, e |
| `:resistivity`, `:hyper_resistivity` | Ω·m, Ω·m³ | via E = ηJ |

## Two configuration layers

- **User-facing physical specs**: [`Species`](@ref), [`Domain`](@ref), [`HybridOptions`](@ref), [`ImplicitOptions`](@ref), plus the intrinsic-field, initial-condition and reaction specs. [`to_config`](@ref) converts each spec to its internal config.
- **Internal code-unit configs**: `SpeciesConfig`, `GridConfig`, `HybridSolverConfig`, `ImplicitSolverConfig`, and so on. These hold plain `Float64` values in code units. They are useful for dimensionless benchmarks and are what the solvers consume.

Dimensionless numerical knobs (CFL number, θ, tolerances, particles per cell, limiter parameters) stay plain numbers in both layers. Each simulation stores its unit system in `sim.units`, so diagnostics can be reported in physical units:

```julia
t_phys = to_physical(sim.units, :time, sim.time, u"s")
```


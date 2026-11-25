# Preset Initial Conditions

These presets port C++ FLEKS `src/ic/*`. Each one is an immutable struct of code-unit parameters. You build it from physical inputs through a constructor that takes the unit system first. Under [`NormalizedUnits`](@ref) the inputs are plain numbers.

```julia
using LingXiaoPIC, Unitful
us  = PhysicalUnits(; L=100u"km", c=3000u"km/s")
ic  = GemIC(us; b0=20u"nT", lambda=500u"km", n_b=0.2u"cm^-3", T_total=1u"keV", apert=0.1)
ric = apply_initial_condition!(sim, ic; rng=MersenneTwister(1))
```

[`apply_initial_condition!`](@ref) works for hybrid, implicit and explicit simulations. It runs in three steps:

1. [`resolve_ic`](@ref) fills in domain-dependent quantities: domain lengths and default wavelengths.
2. Every species is loaded with the IC density (number density × species mass), the species bulk velocity plus the IC drift, and the species thermal speed scaled by the IC factor.
3. E and B are set, and the initial moments are deposited.

New presets implement the [`AbstractInitialCondition`](@ref) interface: `ic_fields`, `ic_density`, `ic_drift`, `ic_thermal_scale`, `ic_loads_particles`.

| Preset | Description |
|---|---|
| [`GemIC`](@ref) | GEM / Harris family in four variants: `:harris`, `:double`, `:asymmetric` ($b_1\ne b_2$, $T_1\ne T_2$), `:reflected`. Optional guide field or uniform-pressure guide field. Perturbation is modal ψ or a Gaussian X-point. |
| [`FadeevIC`](@ref) | Fadeev island chain, $B_x = b_0\sinh(y/L)/D$, $B_y = b_0\epsilon\sin(x/L)/D$, with diamagnetic species drifts and an $m=1$ tearing seed. |
| [`ForceFreeIC`](@ref) | Constant-$\lvert\mathbf B\rvert$ force-free sheet, $B_x=b_0\tanh(y/\lambda)$, $B_z=\sqrt{b_g^2+b_0^2\mathrm{sech}^2}$, uniform density, current-carrying drifts. |
| [`WaveIC`](@ref) | `:lightwave` (oblique vacuum EM wave, no particles), `:hybridwave` (circularly polarized Alfvén wave with Walén kick), `:alfvenpulse`, `:convectionwave`, `:ionacousticwave` (density perturbation, optional $T_\perp/T_\parallel$). |
| [`BeamIC`](@ref) | Splits one species into a beam carrying exactly the fraction `ratio` of the mass, and a background. |
| [`TopHatIC`](@ref) | EM square pulse $E_y = B_z = A$ with no particles. |
| [`UniformStateIC`](@ref) | Uniform background plasma & electromagnetic field with convective $\mathbf{E}_0 = -\mathbf{u}\times\mathbf{B}_0$. |
| [`ShockTubeIC`](@ref) | Planar Riemann shock-tube state across `shock_position` with optional `tanh` width; [`rankine_hugoniot_perp_shock`](@ref) constructs exact perpendicular MHD Rankine–Hugoniot jump conditions. |

!!! note "Gaussian pressure balance"
    Pressure balance uses the magnetic pressure $B^2/8\pi$, consistent with the code-unit current $\mathbf J = \nabla\times\mathbf B/4\pi$. Two places deviate from C++:

    - The C++ `GemIC` writes the magnetic pressure as $B^2/2$.
    - The C++ asymmetric-sheet current has the opposite sign to $-\partial_y B_x/4\pi$.

    The Julia presets satisfy $\mathbf J = \nabla\times\mathbf B/4\pi$ in every variant.

## Verification (`test/test_initial_conditions.jl`)

- **GEM:**
  - Harris total pressure $nT + B^2/8\pi$ is constant to 1e-12.
  - The species drift current equals $\nabla\times\mathbf B/4\pi$ for every variant.
  - The current is split by $T_e/T_i$.
  - $\nabla\cdot\mathbf B = 0$ including the perturbations.
- **Fadeev:**
  - The diamagnetic current equals $\nabla\times\mathbf B/4\pi$.
  - $\mathbf J\times\mathbf B = \nabla p$ when $\sum_s T_s = b_0^2 p_\max/[8\pi n_0(1-n_b)]$.
- **Force-free:** $\lvert\mathbf B\rvert$ is constant, the drifts carry $\nabla\times\mathbf B/4\pi$, and $\mathbf J\times\mathbf B = 0$.
- **Waves:**
  - Light-wave polarization satisfies $\mathbf E,\mathbf B\perp\mathbf k$, $\lvert\mathbf E\rvert=\lvert\mathbf B\rvert$, and $\mathbf E\times\mathbf B\parallel\mathbf k$.
  - Walén relation $\mathbf u_\perp = -\delta\mathbf B/\sqrt{4\pi\rho}$ and motional $\mathbf E = -\mathbf u\times\mathbf B$.
  - The ion-acoustic density perturbation on the grid matches within 5%.
- **Beam:** exact mass fraction and momenta.
- **Top-hat:** the pulse travels in +x at about $c$.
- **GEM in the hybrid solver:** the double current sheet loads the expected sheet density and steps stably.


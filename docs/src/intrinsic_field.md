# Intrinsic Magnetic Field

A port of C++ FLEKS `IntrinsicBField`. A planetary field is split as $\mathbf B_\text{tot} = \mathbf B_1 + \mathbf B_0$:

- $\mathbf B_0$ is static and curl-free, so it never enters Faraday's law, the current $\mathbf J = \nabla\times\mathbf B_1/4\pi$, or $\nabla\cdot\mathbf B$ cleaning. It is therefore not eroded by numerical dissipation.
- $\mathbf B_0$ is added wherever the **total** field matters:
  - every particle pusher,
  - the hybrid Ohm's law terms $\mathbf u\times\mathbf B$ and $\mathbf J\times\mathbf B$,
  - the implicit mass-matrix rotation and the moment deposition,
  - the conducting-body condition.

## Components

**Analytic dipole** ([`DipoleField`](@ref) → [`DipoleB0`](@ref)):

```math
\mathbf B_\text{dip} = \frac{3(\mathbf m\cdot\hat{\mathbf r})\hat{\mathbf r} - \mathbf m}{r^3},\qquad
\mathbf m = B_\text{eq} r_\text{ref}^3\,\hat{\mathbf m},\quad
\hat{\mathbf m} = (-\sin\theta\cos\phi, -\sin\theta\sin\phi, \cos\theta).
```

**Crustal spherical harmonics** ([`CrustalField`](@ref) → [`CrustalB0`](@ref)) use Schmidt semi-normalized $g_n^m, h_n^m$, with the BATSRUS `ModUserMars` recurrence. The amplitude uses $r_\text{eff} = \max(r, R_p)$, which avoids the $(R_p/r)^{n+2}$ blow-up inside the planet, while the direction uses the true position. [`read_crustal_coefficients`](@ref) reads BATSRUS coefficient files, including the signed-order layout of the Morschhauser file.

```julia
using LingXiaoPIC, Unitful
R  = 3389.5u"km"
us = PlanetaryUnits(R; c=3000u"km/s")
f  = intrinsic_field(us;
        dipole  = DipoleField(B_eq=100u"nT", r_ref=R, theta_deg=90, phi_deg=180),
        crustal = CrustalField("mars_crustal.txt", 60; r_planet=R))
sim = HybridSimulation(grid, species; units=us, intrinsic_field=f)
```

The simulation stores nodal and cell-centered $\mathbf B_0$ in `sim.b0` ([`IntrinsicB0Fields`](@ref)). These are evaluated analytically, ghost cells included. [`lorentz_node_B`](@ref) returns the refreshed nodal total field.

## Conducting body

When the body uses `BODY_CONDUCTING` and an intrinsic field is present, [`project_conducting_body_B!`](@ref) removes the normal component of the **total** field on the body surface shell. The result is $\mathbf B_1 = -(\mathbf B_0\cdot\hat{\mathbf n})\hat{\mathbf n}$ when $\mathbf B_1$ starts at zero.

## Verification (`test/test_intrinsic_field.jl`)

Ported from C++ `tests/intrinsic_field`:

| Check | Tolerance |
|---|---|
| tilted dipole vs analytic; $\lvert\mathbf B_0\rvert = B_\text{eq}$ at $r_\text{ref}$ | 1e-10 |
| g10-only crustal file equals the axial dipole outside the planet | 1e-12 |
| `crustal_nm2` (and the signed layout) vs an independent reference, including interior and pole | 1e-8 |
| hybrid $\mathbf E = -\mathbf u\times\mathbf B_0$ with $\mathbf B_1 = 0$ | 1e-8 |
| $\mathbf B_0$ unchanged by time stepping | exact |
| conducting shell $\mathbf B_\text{tot}\cdot\hat{\mathbf n}$ | < 1e-6 of $\lvert\mathbf B_0\rvert$ |
| zero-allocation evaluators | 0 bytes |

## External Coil & Toroidal Fields (`src/external_coil.jl`)

Ports C++ `ExternalCoilField` for laboratory and fusion magnetic configurations with exact Biot–Savart primitives and optional time-dependent current waveforms:

- **[`CoilLoop`](@ref)**: Circular current loop evaluated via machine-precision AGM complete elliptic integrals ([`eval_elliptic_ke`](@ref)) with Plummer axial softening preserving $\nabla\times\mathbf{A}_0 = \mathbf{B}_0$.
- **[`WireSegment`](@ref)**: Finite straight current-carrying wire segment.
- **[`Filament2D`](@ref)**: Infinite out-of-plane 2D line current.
- **[`ToroidalField`](@ref)**: Axisymmetric toroidal winding $B_\phi \propto k_{\text{tor}} \rho / (\rho^2 + \epsilon^2)$.
- **[`CoilWaveform`](@ref)**: Group-level time envelopes (`WAVEFORM_CONSTANT`, `WAVEFORM_RAMP`, `WAVEFORM_SINE`, `WAVEFORM_PULSE`, `WAVEFORM_CUSTOM`) producing both $\mathbf{B}_{\text{ext}}(\mathbf{x}, t) = f(t)\mathbf{B}_0(\mathbf{x})$ and inductive $\mathbf{E}_{\text{ext}}(\mathbf{x}, t) = -f'(t)\mathbf{A}_0(\mathbf{x})$ so $\nabla\times\mathbf{E}_{\text{ext}} = -\partial_t\mathbf{B}_{\text{ext}}$ identically.
- **[`ExternalCoilField`](@ref)**, **[`eval_coil_BE`](@ref)**, and **[`populate_coil_fields!`](@ref)**: Composite container and multi-level `MultiFab` populator (verified in `test/test_external_coil.jl`).


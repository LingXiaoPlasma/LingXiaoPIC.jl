# Pure-Julia Configuration Structs for LingXiaoPIC.jl

"""
    FieldBCType

Domain boundary condition types for electromagnetic fields:
- `BC_PERIODIC`: Periodic boundary wrap-around.
- `BC_FIXED`: Dirichlet fixed field values (`fixed_B_lo`/`hi`, `fixed_E_lo`/`hi`).
- `BC_INFLOW`: Supersonic/Alfvénic plasma inflow boundary.
- `BC_OUTFLOW`: Zero-gradient Neumann outflow boundary.
- `BC_CONDUCTING`: Perfect electric conductor (PEC) wall boundary.
- `BC_WAVE`: Time-harmonic polarized electromagnetic wave driver boundary.
- `BC_ABSORB`: Polynomial absorbing sponge layer (`AbsorbLayerConfig`).
- `BC_VACUUM`: Vacuum/extrapolation boundary.
- `BC_SILVER_MULLER`: First-order Silver–Müller outgoing electromagnetic radiation boundary condition.
"""
@enum FieldBCType begin
    BC_PERIODIC
    BC_FIXED
    BC_INFLOW
    BC_OUTFLOW
    BC_CONDUCTING
    BC_WAVE
    BC_ABSORB
    BC_VACUUM
    BC_SILVER_MULLER
end

"""
    ParticleBCType

Domain boundary condition types for macro-particles:
- `PBC_PERIODIC`: Periodic wrap-around.
- `PBC_ABSORB`: Absorb (invalidate) particles leaving the domain.
- `PBC_REFLECT`: Specular reflection at domain walls.
- `PBC_OPEN`: Open boundary (absorb outflowing particles & replenish thermal inflow flux).
- `PBC_INFLOW`: Prescribed drifting Maxwellian flux injection at inflow faces.
- `PBC_OUTFLOW`: Free outflow (absorb exiting particles without replenishment).
"""
@enum ParticleBCType begin
    PBC_PERIODIC
    PBC_ABSORB
    PBC_REFLECT
    PBC_OPEN
    PBC_INFLOW
    PBC_OUTFLOW
end

@doc raw"""
    BodyFieldBCType

Internal obstacle (planetary/arbitrary body) boundary condition types:
- `BODY_NONE`: No internal body obstacle.
- `BODY_INSULATING`: Insulating obstacle ($\mathbf{B}$ passes through unpinned, zeroed interior $\mathbf{E}$).
- `BODY_LINETIED`: Line-tied ionosphere obstacle (damped electric field inside the body).
- `BODY_CONDUCTING`: Perfectly conducting obstacle ($\mathbf{E} = \mathbf{0}$ inside body interior, tangential $\mathbf{E}$ and normal $\mathbf{B}$ zeroed on surface shell).
- `BODY_IONOSPHERE`: Ionospheric potential-mapped convection electric field ($\mathbf{E} = -\nabla\Phi + \mathbf{E}_{\text{corot}}$) inside $r \le R_{\text{body}}$ coupled via `IonosphereElectrodynamics.jl` (spherical bodies only).
"""
@enum BodyFieldBCType begin
    BODY_NONE
    BODY_INSULATING
    BODY_LINETIED
    BODY_CONDUCTING
    BODY_IONOSPHERE
end

@doc raw"""
    BodyParticleBCType

Internal obstacle macro-particle boundary condition modes:
- `BODY_PBC_ABSORB`: Absorb (invalidate) particles entering the body.
- `BODY_PBC_REFLECT`: Specularly reflect particles off the body surface.
- `BODY_PBC_LOGICAL_SHEATH`: Sub-grid Debye floating logical sheath (Parker et al. 1993)
  enforcing net-zero charge flux per angular patch by energy-sorting incident electrons (spherical bodies only).
- `BODY_PBC_IONO_SHEATH`: FAC-aware ionospheric logical sheath matching parallel
  Birkeland current $J_{\parallel}$ while regulating exterior net charge buildup (spherical bodies only).
"""
@enum BodyParticleBCType begin
    BODY_PBC_ABSORB
    BODY_PBC_REFLECT
    BODY_PBC_LOGICAL_SHEATH
    BODY_PBC_IONO_SHEATH
end

@doc raw"""
    PrecondType

Preconditioner types for the matrix-free implicit Maxwell linear solver:
- `PRECOND_NONE`: Unpreconditioned Krylov iteration.
- `PRECOND_DIAG`: Point-Jacobi diagonal scaling.
- `PRECOND_BLOCK_JACOBI`: $3\times 3$ nodal block-Jacobi inversion using the local mass matrix $I + M_{00}$.
- `PRECOND_DILU`, `PRECOND_MBILU`, `PRECOND_BILU`: Block ILU variants.
"""
@enum PrecondType begin
    PRECOND_NONE
    PRECOND_DIAG
    PRECOND_BLOCK_JACOBI
    PRECOND_DILU
    PRECOND_MBILU
    PRECOND_BILU
end

"""
    KrylovSolverType

Krylov subspace solver selection (`SOLVER_GMRES` or `SOLVER_BICGSTAB`) backed by `Krylov.jl`.
"""
@enum KrylovSolverType begin
    SOLVER_GMRES
    SOLVER_BICGSTAB
end

"""
    PusherType

Particle velocity pusher algorithm:
- `PUSHER_BORIS`: Classic volume-preserving Boris pusher.
- `PUSHER_VAY`: Vay (2008) relativistic pusher preserving exact `E × B` cancellation.
- `PUSHER_HIGUERA_CARY`: Higuera & Cary (2017) volume- and phase-space-preserving relativistic pusher.
"""
@enum PusherType begin
    PUSHER_BORIS
    PUSHER_VAY
    PUSHER_HIGUERA_CARY
end

"""
    FieldBCConfig(; kwargs...)

Configuration for domain and internal body electromagnetic field boundary conditions.
`body_mode = BODY_NONE` defers to `GridConfig.body_field_bc`; simulation constructors throw an
`ArgumentError` if both are set to different modes.
"""
Base.@kwdef struct FieldBCConfig
    lo::NTuple{3, FieldBCType} = (BC_PERIODIC, BC_PERIODIC, BC_PERIODIC)
    hi::NTuple{3, FieldBCType} = (BC_PERIODIC, BC_PERIODIC, BC_PERIODIC)
    fixed_E_lo::NTuple{3, NTuple{3, Float64}} = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    fixed_E_hi::NTuple{3, NTuple{3, Float64}} = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    fixed_B_lo::NTuple{3, NTuple{3, Float64}} = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    fixed_B_hi::NTuple{3, NTuple{3, Float64}} = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    wave_amp::NTuple{3, Float64} = (0.0, 0.0, 0.0)
    wave_freq::Float64 = 0.0
    wave_pol::Int = 1
    body_mode::BodyFieldBCType = BODY_NONE
    B_body::NTuple{3, Float64} = (0.0, 0.0, 0.0)
end

@doc raw"""
    ParticleBCConfig(; lo, hi, absorb_at_body=true, body_mode=..., pair_couple_bc=false)

Configuration for domain and internal body macro-particle boundary conditions.
When `body_mode == BODY_PBC_REFLECT` (or `absorb_at_body == false`), particles hitting
$r \le R_{\text{body}}$ undergo specular reflection. When `body_mode` is
`BODY_PBC_LOGICAL_SHEATH` or `BODY_PBC_IONO_SHEATH`, sub-grid Debye logical sheath
boundary handling is applied via [`LogicalSheathConfig`](@ref). When `pair_couple_bc` is
`true`, domain `PBC_INFLOW` and `PBC_OPEN` boundary injection emits charge-neutral
co-located/pair-coupled ion+electron pairs (see [`inject_inflow_pairs!`](@ref) and
[`inject_open_pairs!`](@ref)).
"""
Base.@kwdef struct ParticleBCConfig
    lo::NTuple{3, ParticleBCType} = (PBC_PERIODIC, PBC_PERIODIC, PBC_PERIODIC)
    hi::NTuple{3, ParticleBCType} = (PBC_PERIODIC, PBC_PERIODIC, PBC_PERIODIC)
    absorb_at_body::Bool = true
    body_mode::BodyParticleBCType = absorb_at_body ? BODY_PBC_ABSORB : BODY_PBC_REFLECT
    pair_couple_bc::Bool = false
end

function ParticleBCConfig(
        lo::NTuple{3, ParticleBCType},
        hi::NTuple{3, ParticleBCType},
        absorb_at_body::Bool,
    )
    mode = absorb_at_body ? BODY_PBC_ABSORB : BODY_PBC_REFLECT
    return ParticleBCConfig(lo, hi, absorb_at_body, mode, false)
end

function ParticleBCConfig(
        lo::NTuple{3, ParticleBCType},
        hi::NTuple{3, ParticleBCType},
        absorb_at_body::Bool,
        body_mode::BodyParticleBCType,
    )
    return ParticleBCConfig(lo, hi, absorb_at_body, body_mode, false)
end

@inline _is_sheath_body_pbc(pbc::ParticleBCConfig) =
    pbc.body_mode == BODY_PBC_LOGICAL_SHEATH || pbc.body_mode == BODY_PBC_IONO_SHEATH

@inline _body_pbc_absorbs(pbc::ParticleBCConfig) =
    pbc.body_mode == BODY_PBC_ABSORB

@doc raw"""
    LogicalSheathConfig(; kwargs...)

Configuration for sub-grid Debye floating (`BODY_PBC_LOGICAL_SHEATH`) and FAC-aware
ionospheric (`BODY_PBC_IONO_SHEATH`) logical sheath inner boundary conditions.

Fields:
- `n_theta`, `n_phi`: Equal-area angular patch grid around the obstacle (`n_theta` is
  collapsed to 1 in Fake-2D runs).
- `sheath_radius`: Effective sheath sphere radius (`<= 0` uses `grid.body_radius`).
- `reflected_bc`: Reflection model for sub-barrier electrons (`:specular` or `:thermal`).
- `T_reflect_e`: Thermal energy scale ($k_B T_e$) used when `reflected_bc == :thermal`.
- `alpha_q`: Negative charge-error feedback gain $\alpha_q \in [0, 1]$ regulating
  exterior cut-cell net charge buildup in `BODY_PBC_IONO_SHEATH`.
- `T_cold_e`, `weight_cold_e`: Temperature and macroparticle weight (`<= 0` infers from
  ambient particles) of cold return electrons injected under downward FAC.
- `emit_upward_ions_on_saturation`: When `true`, upward-FAC Knight saturation emits cold
  ionospheric ions ($T_{\text{cold,i}}$) for any current deficit exceeding ambient flux.
- `T_cold_i`: Cold ionospheric ion temperature when saturation emission is enabled.
- `min_electrons_per_patch`: Minimum incident electrons on a patch before energy cutting.
- `deposit_current`: Deposit Esirkepov currents for sheath-reflected and emitted particles.
"""
Base.@kwdef struct LogicalSheathConfig
    n_theta::Int = 8
    n_phi::Int = 16
    sheath_radius::Float64 = 0.0
    reflected_bc::Symbol = :specular
    T_reflect_e::Float64 = 0.0
    alpha_q::Float64 = 0.5
    T_cold_e::Float64 = 0.01
    weight_cold_e::Float64 = 0.0
    emit_upward_ions_on_saturation::Bool = false
    T_cold_i::Float64 = 0.01
    min_electrons_per_patch::Int = 4
    deposit_current::Bool = true
end

@doc raw"""
    BodyReservoirConfig(; kwargs...)

Configuration for a charge-neutralizing thermalizing plasma reservoir shell in
$r \in [r_{\min}, r_{\max}]$ outside the internal obstacle (`apply_body_reservoir!`).

Provides three decoupled mechanisms:
1. Ion **number-density** floor refill (`n_floor > 0` in code number-density units so
   `q_floor = sp_i.charge * n_floor * V_ext`, `T_ion`) with cut-cell exterior volume weighting.
2. Independent electron-only charge neutralization (`tau_neutralize > 0`, `T_elec`) matching
   local ion charge without injecting artificial positive-charge density ratchets.
3. Conservative Ornstein–Uhlenbeck / Krook velocity thermalization (`tau_cool > 0`) toward
   local $\mathbf{E}\times\mathbf{B}/B^2$ drift plus thermal spread.
"""
Base.@kwdef struct BodyReservoirConfig
    r_min::Float64 = 0.0
    r_max::Float64 = 0.0
    taper_width::Float64 = 0.0
    n_floor::Float64 = 0.0
    T_ion::Float64 = 0.01
    T_elec::Float64 = 0.01
    ppc_target::Int = 4
    tau_neutralize::Float64 = 0.0
    tau_cool::Float64 = 0.0
    cool_species::Symbol = :electrons
    cadence::Int = 1
    use_ExB_drift::Bool = true
end

@doc raw"""
    BodyCollarConfig(; kwargs...)

Configuration for an implicit tapered parallel-conductivity collar
``\boldsymbol{\sigma}(r) = \sigma_\parallel(r)\,\hat{\mathbf{b}}\hat{\mathbf{b}}^{\mathsf{T}} + \sigma_\perp(r)(\mathbf{I} - \hat{\mathbf{b}}\hat{\mathbf{b}}^{\mathsf{T}})``
around an internal body (`r_min <= r < r_max`) in [`ImplicitPICSimulation`](@ref).

Supports:
- Radial smooth cosine tapering across `[max(r_min, r_max - taper_width), r_max]` when `taper_width > 0`.
- Optional spatial tapering of the implicitness parameter ``\theta(r)`` from `theta_inner`
  (e.g., `1.0` backward Euler) at full collar weight `w = 1` to the solver's `theta` outside `r_max`.
- Optional deadbeat Nyquist cap (`deadbeat_cap = true`), clamping
  ``4\pi (1 - \theta_{\mathrm{eff}})\sigma \Delta t \le \text{max\_damping}`` so ``\theta < 1``
  collars cannot produce alternating-sign ``E_\parallel`` oscillations.
- Optional suppression of GL-ECSIM ``\nabla\cdot\mathbf{E}`` particle-shift cleaning where
  collar weight exceeds `mask_divE_threshold` (`mask_divE = true`).

All fields are strictly `isbits` (`Float64` and `Bool`) for zero-allocation CPU/GPU kernels.
"""
Base.@kwdef struct BodyCollarConfig
    r_min::Float64 = 0.0
    r_max::Float64 = 0.0
    taper_width::Float64 = 0.0
    sigma_par::Float64 = 0.0
    sigma_perp::Float64 = 0.0
    taper_theta::Bool = false
    theta_inner::Float64 = 1.0
    deadbeat_cap::Bool = true
    max_damping::Float64 = 0.99
    mask_divE::Bool = true
    mask_divE_threshold::Float64 = 0.5

    function BodyCollarConfig(
            r_min::Real, r_max::Real, taper_width::Real,
            sigma_par::Real, sigma_perp::Real,
            taper_theta::Bool, theta_inner::Real,
            deadbeat_cap::Bool, max_damping::Real,
            mask_divE::Bool, mask_divE_threshold::Real,
        )
        rmin = Float64(r_min)
        rmax = Float64(r_max)
        tw = Float64(taper_width)
        sp = Float64(sigma_par)
        sperp = Float64(sigma_perp)
        thi = Float64(theta_inner)
        md = Float64(max_damping)
        mth = Float64(mask_divE_threshold)
        rmin >= 0.0 || throw(ArgumentError("BodyCollarConfig requires r_min >= 0 (got $rmin)."))
        rmax >= rmin || throw(ArgumentError("BodyCollarConfig requires r_max >= r_min (got r_max=$rmax < r_min=$rmin)."))
        tw >= 0.0 || throw(ArgumentError("BodyCollarConfig requires taper_width >= 0 (got $tw)."))
        sp >= 0.0 || throw(ArgumentError("BodyCollarConfig requires sigma_par >= 0 (got $sp)."))
        sperp >= 0.0 || throw(ArgumentError("BodyCollarConfig requires sigma_perp >= 0 (got $sperp)."))
        (0.5 <= thi <= 1.0) || throw(ArgumentError("BodyCollarConfig requires 0.5 <= theta_inner <= 1.0 (got $thi)."))
        (0.0 < md <= 1.0) || throw(ArgumentError("BodyCollarConfig requires 0 < max_damping <= 1.0 (got $md)."))
        (0.0 <= mth <= 1.0) || throw(ArgumentError("BodyCollarConfig requires 0 <= mask_divE_threshold <= 1.0 (got $mth)."))
        return new(rmin, rmax, tw, sp, sperp, taper_theta, thi, deadbeat_cap, md, mask_divE, mth)
    end
end

"""
    AbsorbLayerConfig(; thickness_lo, thickness_hi, sigma_max=1.0, power=2.0, B_ref, E_ref)

Configuration for smooth polynomial absorbing sponge layers near `BC_ABSORB` domain faces
(mirrors C++ `#ABSORB`). Fields inside the sponge are relaxed toward `(B_ref, E_ref)` via
`exp(-sigma_max * (d / L)^power * dt)`.
"""
Base.@kwdef struct AbsorbLayerConfig
    thickness_lo::NTuple{3, Float64} = (0.0, 0.0, 0.0)
    thickness_hi::NTuple{3, Float64} = (0.0, 0.0, 0.0)
    sigma_max::Float64 = 1.0
    power::Float64 = 2.0
    B_ref::NTuple{3, Float64} = (0.0, 0.0, 0.0)
    E_ref::NTuple{3, Float64} = (0.0, 0.0, 0.0)
end

"""
    CPMLConfig(; n_cells_lo=(0,0,0), n_cells_hi=(0,0,0), sigma_max=0.0, kappa_max=1.0,
                 alpha_max=0.05, poly_order=3.0, alpha_order=1.0)

Configuration for Convolutional Perfectly Matched Layer (CPML) absorbing boundaries in
[`ExplicitPICSimulation`](@ref). When `sigma_max <= 0`, an optimal polynomial grading
`0.8 * (poly_order + 1) / dx_d` is chosen automatically per axis (`c = 1` in code units).
"""
Base.@kwdef struct CPMLConfig
    n_cells_lo::NTuple{3, Int} = (0, 0, 0)
    n_cells_hi::NTuple{3, Int} = (0, 0, 0)
    sigma_max::Float64 = 0.0
    kappa_max::Float64 = 1.0
    alpha_max::Float64 = 0.05
    poly_order::Float64 = 3.0
    alpha_order::Float64 = 1.0
end

"""
    InflowSpeciesState(; density=1.0, u_bulk=(0,0,0), u_th=(0.01,0.01,0.01))

Prescribed upstream Maxwellian plasma state for a species at a `PBC_INFLOW` boundary face.
"""
Base.@kwdef struct InflowSpeciesState
    density::Float64 = 1.0
    u_bulk::NTuple{3, Float64} = (0.0, 0.0, 0.0)
    u_th::NTuple{3, Float64} = (0.01, 0.01, 0.01)
end

"""
    InflowBCConfig(; lo, hi)

Per-axis `(lo, hi)` upstream inflow states for `PBC_INFLOW` faces, indexed by species.
"""
Base.@kwdef struct InflowBCConfig
    lo::NTuple{3, Union{Nothing, Vector{InflowSpeciesState}}} = (nothing, nothing, nothing)
    hi::NTuple{3, Union{Nothing, Vector{InflowSpeciesState}}} = (nothing, nothing, nothing)
end

"""
    GridConfig(; n_cells, prob_lo, prob_hi, is_periodic, max_level, ...)

Configuration for the `PICGrid` domain, resolution, AMR hierarchy, and optional internal
obstacle (spherical via `body_center`/`body_radius`, or arbitrary via `body_shape`).
"""
Base.@kwdef struct GridConfig
    n_cells::NTuple{3, Int} = (32, 32, 1)
    prob_lo::NTuple{3, Float64} = (0.0, 0.0, 0.0)
    prob_hi::NTuple{3, Float64} = (1.0, 1.0, 1.0)
    is_periodic::NTuple{3, Bool} = (true, true, true)
    max_level::Int = 0
    ref_ratio::Int = 2
    max_grid_size::Int = 32
    n_ghost::Int = 2
    body_shape::Union{Nothing, AbstractGeoShape} = nothing
    use_body::Bool = (body_shape !== nothing)
    body_center::NTuple{3, Float64} = (0.0, 0.0, 0.0)
    body_radius::Float64 = 0.0
    body_field_bc::BodyFieldBCType = BODY_NONE
end

function GridConfig(
        n_cells::NTuple{3, Int},
        prob_lo::NTuple{3, Float64},
        prob_hi::NTuple{3, Float64},
        is_periodic::NTuple{3, Bool},
        max_level::Int,
        ref_ratio::Int,
        max_grid_size::Int,
        n_ghost::Int,
        use_body::Bool,
        body_center::NTuple{3, Float64},
        body_radius::Float64,
        body_field_bc::BodyFieldBCType,
    )
    return GridConfig(
        n_cells, prob_lo, prob_hi, is_periodic, max_level, ref_ratio, max_grid_size,
        n_ghost, nothing, use_body, body_center, body_radius, body_field_bc,
    )
end

"""
    SpeciesConfig(; name="ion", charge=1.0, mass=1.0, ppc=(2,2,1), density=1.0, u_bulk=(0,0,0), u_th=(0.01,0.01,0.01), ...)

Physical parameters and initial Maxwellian state for a kinetic particle species.
"""
Base.@kwdef struct SpeciesConfig
    name::String = "ion"
    charge::Float64 = 1.0
    mass::Float64 = 1.0
    ppc::NTuple{3, Int} = (2, 2, 1)
    density::Float64 = 1.0
    u_bulk::NTuple{3, Float64} = (0.0, 0.0, 0.0)
    u_th::NTuple{3, Float64} = (0.01, 0.01, 0.01)
    is_neutral::Bool = false
    quiet_start::Bool = false
end

"""
    RegionalDissipation(; shape, eta=0.0, eta_hyper=0.0)

Spatially localized anomalous resistivity (`eta`) and hyper-resistivity (`eta_hyper`) applied
inside `shape` (any `AbstractGeoShape` supporting `contains_point`).
"""
Base.@kwdef struct RegionalDissipation
    shape::AbstractGeoShape
    eta::Float64 = 0.0
    eta_hyper::Float64 = 0.0
end

@doc raw"""
    HybridSolverConfig(; use_rk4=true, n_subcycle=1, use_predictor_corrector=false, use_hall=true, ...)

Numerical parameters for the `HybridSimulation` solver, including RK4/SSPRK3 Faraday sub-cycling,
Hall and ambipolar electron pressure terms, electron pressure fluid evolution (advection,
Spitzer/field-aligned heat conduction, e–i heating), MUSCL-Rusanov upwind magnetic diffusion
(`use_upwind = true`, preferred over hyper-resistivity in almost all cases), hyperbolic
$\nabla\cdot\mathbf{B}$ cleaning, and resistive ($\eta$) / hyper-resistive ($\eta_H$)
dissipation (global and regional; `eta_hyper` is retained for backward compatibility and
comparison).
"""
Base.@kwdef struct HybridSolverConfig
    use_rk4::Bool = true              # true: RK4, false: SSPRK3
    n_subcycle::Int = 1               # Faraday subcycling steps per PIC step
    auto_subcycle::Bool = false
    use_predictor_corrector::Bool = false
    use_hall::Bool = true
    eta_resistivity::Float64 = 0.0
    eta_hyper::Float64 = 0.0
    regional_dissipation::Vector{RegionalDissipation} = RegionalDissipation[]
    electron_temperature::Float64 = 0.0
    electron_density0::Float64 = 1.0
    electron_gamma::Float64 = 5.0 / 3.0
    use_electron_pressure_eq::Bool = false
    pe_min::Float64 = 1.0e-12
    pe_limiter_type::Int = 1          # 0: upwind1, 1: minmod, 2: vanleer, 3: mc
    pe_compression_exp::Bool = true
    heat_cond_kappa0::Float64 = 0.0
    field_aligned_conduction::Bool = false
    field_aligned_fraction::Float64 = 1.0
    heat_cond_method::Symbol = :point_implicit  # :point_implicit or :subcycle
    n_cond_iter::Int = 4
    n_cond_subcycle_max::Int = 50
    ei_collision_rate::Float64 = 0.0
    rho_min_ohm::Float64 = 0.05
    use_upwind::Bool = false
    upwind_limiter_theta::Float64 = 1.0
    upwind_fixed_speed::Float64 = 0.0
    upwind_whistler_coef::Float64 = 0.0
    smooth_moments::Bool = false
    n_smooth_moments::Int = 1
    coef_smooth_moments::Float64 = 0.5
    smooth_E::Bool = false
    n_smooth_E::Int = 1
    use_hyperbolic_divB_cleaning::Bool = false
    hyp_decay::Float64 = 0.1
    cfl::Float64 = 0.5
    fixed_umax::Float64 = -1.0
    shape_order::Int = 1
end

@doc raw"""
    ImplicitSolverConfig(; theta=0.5, tol=1e-8, max_iter=200, krylov_type=SOLVER_GMRES, precond_type=PRECOND_BLOCK_JACOBI, ...)

Numerical parameters for the energy-conserving semi-implicit ($\theta = 0.5$ ECsim) full-PIC
`ImplicitPICSimulation` solver, including `Krylov.jl` tolerances, preconditioner choice,
Lapenta (2023) symmetric smoothing (`smooth_E`), optional exact energy- and charge-conserving
nonlinear mode (`charge_conserving = true` with Anderson-accelerated ECsim-preconditioned
quasi-Newton / JFNK and adaptive orbit sub-cycling), GL-ECSIM particle-position-adjustment
$\nabla\cdot\mathbf{E}$ cleaning (`correct_divE = true`, Chen & Tóth 2019), checkerboard
stabilizer blending (`ratio_div_c2c`), and strong-field Mode 1 predictor-corrector orbit
subcycling (`max_mode1_subcycles`).
Mode 1 (ECSIM) allows `0.5 <= theta <= 1.0`; `charge_conserving = true` (Mode 2) requires
`theta == 0.5` for exact discrete energy and charge conservation.
"""
Base.@kwdef struct ImplicitSolverConfig
    theta::Float64 = 0.5
    tol::Float64 = 1.0e-8
    max_iter::Int = 200
    krylov_type::KrylovSolverType = SOLVER_GMRES
    precond_type::PrecondType = PRECOND_BLOCK_JACOBI
    charge_conserving::Bool = false
    nl_tol::Float64 = 1.0e-10
    nl_max_iter::Int = 20
    anderson_m::Int = 4
    subcycle_cfl::Float64 = 0.5
    subcycle_wc_dt::Float64 = 0.25
    use_jfnk::Bool = false
    jfnk_eps::Float64 = 1.0e-7
    correct_divE::Bool = false
    n_divE_iter::Int = 10
    divE_tol::Float64 = 1.0e-6
    divE_max_iter::Int = 100
    composite_amr::Bool = false
    divE_solver::Symbol = :gmres
    smooth_E::Bool = false
    divE_method::Symbol = (composite_amr && !charge_conserving && !smooth_E && divE_solver !== :mlmg) ? :center_mm : :nodal_chi
    divE_rho_theta::Float64 = 0.51
    use_hyperbolic_divB_cleaning::Bool = false
    hyp_decay::Float64 = 0.1
    use_upwind_B::Bool = false
    use_curl_upwind_B::Bool = false
    fixed_upwind_vel::Float64 = 0.0
    solve_em::Bool = true
    cfl::Float64 = 0.5
    fixed_umax::Float64 = -1.0
    n_smooth_E::Int = 1
    coef_smooth_E::Float64 = 0.5
    pusher::PusherType = PUSHER_BORIS
    relativistic::Bool = false
    shape_order::Int = 1
    divE_shift_mode::Symbol = :sign
    divE_max_shift::Float64 = 0.1
    vacuum_density::Float64 = 0.0
    umax_cap::Float64 = 0.0
    dt_growth_max::Float64 = 0.0
    ratio_div_c2c::Float64 = 0.0
    max_mode1_subcycles::Int = 1
    solve_in_comoving::Bool = false
    n_smooth_u_bg::Int = 5
    use_upwind_E::Bool = false
    limiter_theta_E::Float64 = 1.0
    use_lagged_limiter::Bool = true
    c_max_E::Float64 = -1.0
    limiter_theta_B::Float64 = 1.0
    smooth_J::Bool = false
    n_smooth_J::Int = 1
    coef_smooth_J::Float64 = 0.5
    gmres_restart::Int = 28

    function ImplicitSolverConfig(
            theta::Real, tol::Real, max_iter::Integer,
            krylov_type::KrylovSolverType, precond_type::PrecondType,
            charge_conserving::Bool, nl_tol::Real, nl_max_iter::Integer,
            anderson_m::Integer, subcycle_cfl::Real, subcycle_wc_dt::Real,
            use_jfnk::Bool, jfnk_eps::Real,
            correct_divE::Bool, n_divE_iter::Integer, divE_tol::Real, divE_max_iter::Integer,
            composite_amr::Bool,
            divE_solver::Symbol, smooth_E::Bool,
            divE_method::Symbol, divE_rho_theta::Real,
            use_hyperbolic_divB_cleaning::Bool, hyp_decay::Real,
            use_upwind_B::Bool, use_curl_upwind_B::Bool, fixed_upwind_vel::Real,
            solve_em::Bool,
            cfl::Real, fixed_umax::Real,
            n_smooth_E::Integer, coef_smooth_E::Real,
            pusher::PusherType, relativistic::Bool, shape_order::Integer,
            divE_shift_mode::Symbol, divE_max_shift::Real,
            vacuum_density::Real, umax_cap::Real, dt_growth_max::Real,
            ratio_div_c2c::Real, max_mode1_subcycles::Integer,
            solve_in_comoving::Bool, n_smooth_u_bg::Integer,
            use_upwind_E::Bool, limiter_theta_E::Real, use_lagged_limiter::Bool, c_max_E::Real,
            limiter_theta_B::Real,
            smooth_J::Bool, n_smooth_J::Integer, coef_smooth_J::Real,
            gmres_restart::Integer,
        )
        th = Float64(theta)
        (0.5 <= th <= 1.0) || throw(
            ArgumentError(
                "ImplicitSolverConfig requires 0.5 <= theta <= 1.0 (got theta = $th)."
            )
        )
        if charge_conserving && th != 0.5
            throw(
                ArgumentError(
                    "ImplicitSolverConfig with charge_conserving=true requires theta == 0.5 (got theta = $th)."
                )
            )
        end
        so = Int(shape_order)
        (1 <= so <= 3) || throw(ArgumentError("ImplicitSolverConfig requires 1 <= shape_order <= 3 (got $so)."))
        (divE_solver === :gmres || divE_solver === :mlmg) || throw(
            ArgumentError("ImplicitSolverConfig requires divE_solver === :gmres or :mlmg (got :$divE_solver).")
        )
        (divE_method === :nodal_chi || divE_method === :center_mm) || throw(
            ArgumentError("ImplicitSolverConfig requires divE_method === :nodal_chi or :center_mm (got :$divE_method).")
        )
        drt = Float64(divE_rho_theta)
        (0.0 < drt <= 1.0) || throw(
            ArgumentError("ImplicitSolverConfig requires 0.0 < divE_rho_theta <= 1.0 (got $drt).")
        )
        (divE_shift_mode === :sign || divE_shift_mode === :mass_weighted) || throw(
            ArgumentError("ImplicitSolverConfig requires divE_shift_mode === :sign or :mass_weighted (got :$divE_shift_mode).")
        )
        dmax = Float64(divE_max_shift)
        dmax > 0.0 || throw(ArgumentError("ImplicitSolverConfig requires divE_max_shift > 0 (got $dmax)."))
        rdc = Float64(ratio_div_c2c)
        (0.0 <= rdc <= 1.0) || throw(ArgumentError("ImplicitSolverConfig requires 0.0 <= ratio_div_c2c <= 1.0 (got $rdc)."))
        ms = Int(max_mode1_subcycles)
        ms >= 1 || throw(ArgumentError("ImplicitSolverConfig requires max_mode1_subcycles >= 1 (got $ms)."))
        nsub = Int(n_smooth_u_bg)
        nsub >= 0 || throw(ArgumentError("ImplicitSolverConfig requires n_smooth_u_bg >= 0 (got $nsub)."))
        nsj = Int(n_smooth_J)
        nsj >= 0 || throw(ArgumentError("ImplicitSolverConfig requires n_smooth_J >= 0 (got $nsj)."))
        gmr = Int(gmres_restart)
        gmr >= 0 || throw(ArgumentError("ImplicitSolverConfig requires gmres_restart >= 0 (got $gmr)."))
        return new(
            th, Float64(tol), Int(max_iter),
            krylov_type, precond_type,
            charge_conserving, Float64(nl_tol), Int(nl_max_iter),
            Int(anderson_m), Float64(subcycle_cfl), Float64(subcycle_wc_dt),
            use_jfnk, Float64(jfnk_eps),
            correct_divE, Int(n_divE_iter), Float64(divE_tol), Int(divE_max_iter),
            composite_amr,
            divE_solver, smooth_E,
            divE_method, drt,
            use_hyperbolic_divB_cleaning, Float64(hyp_decay),
            use_upwind_B, use_curl_upwind_B, Float64(fixed_upwind_vel),
            solve_em,
            Float64(cfl), Float64(fixed_umax),
            Int(n_smooth_E), Float64(coef_smooth_E),
            pusher, relativistic, so,
            divE_shift_mode, dmax,
            Float64(vacuum_density), Float64(umax_cap), Float64(dt_growth_max),
            rdc, ms,
            solve_in_comoving, nsub,
            use_upwind_E, Float64(limiter_theta_E), use_lagged_limiter, Float64(c_max_E),
            Float64(limiter_theta_B),
            smooth_J, nsj, Float64(coef_smooth_J),
            gmr,
        )
    end
end

"""
    SplitMergeConfig(; enable_split=false, enable_merge=false, split_limit=1.5, merge_limit=1.2, ...)

Configuration for dynamic cell-wise octree particle splitting and exact momentum/energy-conserving
cluster merging.
"""
Base.@kwdef struct SplitMergeConfig
    enable_split::Bool = false
    enable_merge::Bool = false
    split_limit::Float64 = 1.5
    merge_limit::Float64 = 1.2
    n_part_combine::Int = 6
    n_part_new::Int = 5
    merge_threshold_distance::Float64 = 2.0
    fast_merge::Bool = false
    separate_velocity::Bool = false
    vacuum_density::Float64 = 0.0
    max_weight_ratio::Float64 = 0.0
end


@doc raw"""
    ExplicitSolverConfig(; n_subcycle=1, use_predictor_corrector=false, smooth_current=false,
                         n_smooth=1, smooth_coef=0.5, relativistic=false, cfl=0.9)

Numerical parameters for the explicit full-PIC `ExplicitPICSimulation` solver (C++
`PicExplicit.cpp`): leapfrog or 2nd-order predictor-corrector time integration, sub-cycled
explicit Maxwell leapfrog (`n_subcycle` substeps of $\Delta t/n_\text{sub}$), optional binomial
current smoothing, and a relativistic Boris pusher. The speed of light is `1` in code units.
"""
Base.@kwdef struct ExplicitSolverConfig
    n_subcycle::Int = 1
    use_predictor_corrector::Bool = false
    smooth_current::Bool = false
    n_smooth::Int = 1
    smooth_coef::Float64 = 0.5
    relativistic::Bool = false
    cfl::Float64 = 0.9
    pusher::PusherType = PUSHER_BORIS
    shape_order::Int = 1
end

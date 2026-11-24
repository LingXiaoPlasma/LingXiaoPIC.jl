# Pure-Julia Configuration Structs for FLEKS.jl

"""
    FieldBCType

Domain boundary condition types for electromagnetic fields:
- `BC_PERIODIC`: Periodic boundary wrap-around.
- `BC_FIXED`: Dirichlet fixed field values (`fixed_B_lo`/`hi`, `fixed_E_lo`/`hi`).
- `BC_INFLOW`: Supersonic/Alfvénic plasma inflow boundary.
- `BC_OUTFLOW`: Zero-gradient Neumann outflow boundary.
- `BC_CONDUCTING`: Perfect electric conductor (PEC) wall boundary.
- `BC_WAVE`: Time-harmonic polarized electromagnetic wave driver boundary.
"""
@enum FieldBCType begin
    BC_PERIODIC
    BC_FIXED
    BC_INFLOW
    BC_OUTFLOW
    BC_CONDUCTING
    BC_WAVE
end

"""
    ParticleBCType

Domain boundary condition types for macro-particles:
- `PBC_PERIODIC`: Periodic wrap-around.
- `PBC_ABSORB`: Absorb (invalidate) particles leaving the domain.
- `PBC_REFLECT`: Specular reflection at domain walls.
- `PBC_OPEN`: Open boundary (absorb outflowing particles).
"""
@enum ParticleBCType begin
    PBC_PERIODIC
    PBC_ABSORB
    PBC_REFLECT
    PBC_OPEN
end

@doc raw"""
    BodyFieldBCType

Internal spherical obstacle (planetary body) boundary condition types:
- `BODY_NONE`: No internal body obstacle.
- `BODY_INSULATING`: Insulating obstacle (unperturbed interior dipole/fixed $\mathbf{B}$, zeroed interior $\mathbf{E}$).
- `BODY_LINETIED`: Line-tied ionosphere obstacle (damped electric field inside $r \le R_{\text{body}}$).
- `BODY_CONDUCTING`: Perfectly conducting spherical core ($\mathbf{E} = \mathbf{0}$ inside $r \le R_{\text{body}}$).
"""
@enum BodyFieldBCType begin
    BODY_NONE
    BODY_INSULATING
    BODY_LINETIED
    BODY_CONDUCTING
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
    FieldBCConfig(; kwargs...)

Configuration for domain and internal body electromagnetic field boundary conditions.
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
    ParticleBCConfig(; lo, hi, absorb_at_body=true)

Configuration for domain and internal body macro-particle boundary conditions.
When `absorb_at_body == false`, particles hitting $r \le R_{\text{body}}$ undergo specular reflection.
"""
Base.@kwdef struct ParticleBCConfig
    lo::NTuple{3, ParticleBCType} = (PBC_PERIODIC, PBC_PERIODIC, PBC_PERIODIC)
    hi::NTuple{3, ParticleBCType} = (PBC_PERIODIC, PBC_PERIODIC, PBC_PERIODIC)
    absorb_at_body::Bool = true
end

"""
    GridConfig(; n_cells, prob_lo, prob_hi, is_periodic, max_level, ...)

Configuration for the `FLEKSGrid` domain, resolution, AMR hierarchy, and optional internal spherical obstacle.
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
    use_body::Bool = false
    body_center::NTuple{3, Float64} = (0.0, 0.0, 0.0)
    body_radius::Float64 = 0.0
    body_field_bc::BodyFieldBCType = BODY_NONE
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

@doc raw"""
    HybridSolverConfig(; use_rk4=true, n_subcycle=1, use_predictor_corrector=false, use_hall=true, ...)

Numerical parameters for the `HybridSimulation` solver, including RK4/SSPRK3 Faraday sub-cycling,
Hall and ambipolar electron pressure terms, resistive ($\eta$) and hyper-resistive ($\eta_H$)
dissipation, and MUSCL upwind magnetic dissipation.
"""
Base.@kwdef struct HybridSolverConfig
    use_rk4::Bool = true              # true: RK4, false: SSPRK3
    n_subcycle::Int = 1               # Faraday subcycling steps per PIC step
    auto_subcycle::Bool = false
    use_predictor_corrector::Bool = false
    use_hall::Bool = true
    eta_resistivity::Float64 = 0.0
    eta_hyper::Float64 = 0.0
    electron_temperature::Float64 = 0.0
    electron_density0::Float64 = 1.0
    electron_gamma::Float64 = 5.0 / 3.0
    use_electron_pressure_eq::Bool = false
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
end

@doc raw"""
    ImplicitSolverConfig(; theta=0.5, tol=1e-8, max_iter=200, krylov_type=SOLVER_GMRES, precond_type=PRECOND_BLOCK_JACOBI, ...)

Numerical parameters for the energy-conserving semi-implicit ($\theta = 0.5$ ECsim) full-PIC
`ImplicitPICSimulation` solver, including `Krylov.jl` tolerances, preconditioner choice,
Lapenta (2023) symmetric smoothing (`smooth_E`), optional exact energy- and charge-conserving
nonlinear mode (`charge_conserving = true` with Anderson-accelerated ECsim-preconditioned
quasi-Newton / JFNK and adaptive orbit sub-cycling), and GL-ECSIM particle-position-adjustment
$\nabla\cdot\mathbf{E}$ cleaning (`correct_divE = true`, Chen & Tóth 2019).
Only `theta == 0.5` is permitted so that exact discrete energy conservation and second-order
temporal accuracy are preserved.
"""
Base.@kwdef struct ImplicitSolverConfig
    theta::Float64 = 0.5
    rho_theta::Float64 = 1.0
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
    use_hyperbolic_divB_cleaning::Bool = false
    hyp_decay::Float64 = 0.1
    use_upwind_B::Bool = false
    use_curl_upwind_B::Bool = false
    limiter_theta_B::Float64 = 1.0
    fixed_upwind_vel::Float64 = 0.0
    smooth_E::Bool = false
    n_smooth_E::Int = 1
    coef_smooth_E::Float64 = 0.5

    function ImplicitSolverConfig(
            theta::Real, rho_theta::Real, tol::Real, max_iter::Integer,
            krylov_type::KrylovSolverType, precond_type::PrecondType,
            charge_conserving::Bool, nl_tol::Real, nl_max_iter::Integer,
            anderson_m::Integer, subcycle_cfl::Real, subcycle_wc_dt::Real,
            use_jfnk::Bool, jfnk_eps::Real,
            correct_divE::Bool, n_divE_iter::Integer, divE_tol::Real, divE_max_iter::Integer,
            use_hyperbolic_divB_cleaning::Bool, hyp_decay::Real,
            use_upwind_B::Bool, use_curl_upwind_B::Bool, limiter_theta_B::Real, fixed_upwind_vel::Real,
            smooth_E::Bool, n_smooth_E::Integer, coef_smooth_E::Real
        )
        th = Float64(theta)
        th == 0.5 || throw(ArgumentError(
            "ImplicitSolverConfig requires theta == 0.5 for exact discrete energy conservation (got theta = $th)."
        ))
        return new(
            th, Float64(rho_theta), Float64(tol), Int(max_iter),
            krylov_type, precond_type,
            charge_conserving, Float64(nl_tol), Int(nl_max_iter),
            Int(anderson_m), Float64(subcycle_cfl), Float64(subcycle_wc_dt),
            use_jfnk, Float64(jfnk_eps),
            correct_divE, Int(n_divE_iter), Float64(divE_tol), Int(divE_max_iter),
            use_hyperbolic_divB_cleaning, Float64(hyp_decay),
            use_upwind_B, use_curl_upwind_B, Float64(limiter_theta_B), Float64(fixed_upwind_vel),
            smooth_E, Int(n_smooth_E), Float64(coef_smooth_E)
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
end

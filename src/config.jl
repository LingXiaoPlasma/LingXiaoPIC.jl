# Pure-Julia Configuration Structs for FLEKS.jl

@enum FieldBCType begin
    BC_PERIODIC
    BC_FIXED
    BC_INFLOW
    BC_OUTFLOW
    BC_CONDUCTING
    BC_WAVE
end

@enum ParticleBCType begin
    PBC_PERIODIC
    PBC_ABSORB
    PBC_REFLECT
    PBC_OPEN
end

@enum BodyFieldBCType begin
    BODY_NONE
    BODY_INSULATING
    BODY_LINETIED
    BODY_CONDUCTING
end

@enum PrecondType begin
    PRECOND_NONE
    PRECOND_DIAG
    PRECOND_BLOCK_JACOBI
    PRECOND_DILU
    PRECOND_MBILU
    PRECOND_BILU
end

@enum KrylovSolverType begin
    SOLVER_GMRES
    SOLVER_BICGSTAB
end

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

Base.@kwdef struct ParticleBCConfig
    lo::NTuple{3, ParticleBCType} = (PBC_PERIODIC, PBC_PERIODIC, PBC_PERIODIC)
    hi::NTuple{3, ParticleBCType} = (PBC_PERIODIC, PBC_PERIODIC, PBC_PERIODIC)
    absorb_at_body::Bool = true
end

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

Base.@kwdef struct ImplicitSolverConfig
    theta::Float64 = 0.5
    rho_theta::Float64 = 1.0
    coef_diff::Float64 = 0.0
    tol::Float64 = 1e-8
    max_iter::Int = 200
    krylov_type::KrylovSolverType = SOLVER_GMRES
    precond_type::PrecondType = PRECOND_BLOCK_JACOBI
    use_jfnk::Bool = false
    jfnk_eps::Float64 = 1e-7
    correct_divE::Bool = false
    n_divE_iter::Int = 1
    divE_tol::Float64 = 1e-6
    divE_max_iter::Int = 100
    use_hyperbolic_divB_cleaning::Bool = false
    hyp_decay::Float64 = 0.1
    use_upwind_B::Bool = false
    use_curl_upwind_B::Bool = false
    limiter_theta_B::Float64 = 1.0
    fixed_upwind_vel::Float64 = 0.0
    smooth_J::Bool = false
    n_smooth_J::Int = 1
    coef_smooth_J::Float64 = 0.5
    smooth_E::Bool = false
    n_smooth_E::Int = 1
end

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


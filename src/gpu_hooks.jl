# Extension hooks implemented by `ext/LingXiaoPICKAExt.jl` when
# KernelAbstractions, Adapt, and Atomix are loaded.
#
# Every stub uses `::Any` for the solver/container dispatch slots with an explicit
# concrete return type so extension methods strictly specialize them without method
# overwriting, while CPU call sites remain 100% inferred with zero allocation regression.

const _IN_GPU_STREAM = Ref(false)

@inline function _with_gpu_stream(f::F, grid::PICGrid; sync_on_exit::Bool = false) where {F}
    if !grid.is_gpu || _IN_GPU_STREAM[]
        return f()
    end
    _IN_GPU_STREAM[] = true
    try
        return AMReX.with_julia_stream(f; sync_on_exit = sync_on_exit)
    finally
        _IN_GPU_STREAM[] = false
    end
end

function _ka_ext_missing(fn::AbstractString)
    error(
        "GPU execution for `LingXiaoPIC.$fn` requires `KernelAbstractions`, `Adapt`, and `Atomix` " *
            "(and `using CUDA` for NVIDIA GPUs) to activate `LingXiaoPICKAExt`.",
    )
end

# ---------------------------------------------------------------------------
# Grid & Grid Utility Operators
# ---------------------------------------------------------------------------

@noinline function _gpu_mark_node_region_bits!(::Any, ::Any, ::Any)::Nothing
    return _ka_ext_missing("_gpu_mark_node_region_bits!")
end

@noinline function _gpu_curl_center_to_node!(::Any, ::Any, ::NTuple{3, Float64}, ::Bool)::Nothing
    return _ka_ext_missing("_gpu_curl_center_to_node!")
end

@noinline function _gpu_curl_node_to_center!(::Any, ::Any, ::NTuple{3, Float64}, ::Bool)::Nothing
    return _ka_ext_missing("_gpu_curl_node_to_center!")
end

@noinline function _gpu_grad_center_to_node!(::Any, ::Any, ::NTuple{3, Float64}, ::Bool)::Nothing
    return _ka_ext_missing("_gpu_grad_center_to_node!")
end

@noinline function _gpu_grad_node_to_center!(::Any, ::Any, ::NTuple{3, Float64}, ::Bool)::Nothing
    return _ka_ext_missing("_gpu_grad_node_to_center!")
end

@noinline function _gpu_div_node_to_center!(::Any, ::Any, ::NTuple{3, Float64}, ::Bool)::Nothing
    return _ka_ext_missing("_gpu_div_node_to_center!")
end

@noinline function _gpu_div_center_to_node!(::Any, ::Any, ::NTuple{3, Float64}, ::Bool)::Nothing
    return _ka_ext_missing("_gpu_div_center_to_node!")
end

@noinline function _gpu_div_center_to_center!(::Any, ::Any, ::NTuple{3, Float64}, ::Bool)::Nothing
    return _ka_ext_missing("_gpu_div_center_to_center!")
end

@noinline function _gpu_lap_center_to_center!(::Any, ::Any, ::NTuple{3, Float64}, ::Bool)::Nothing
    return _ka_ext_missing("_gpu_lap_center_to_center!")
end

@noinline function _gpu_lap_node_to_node!(::Any, ::Any, ::NTuple{3, Float64}, ::Bool)::Nothing
    return _ka_ext_missing("_gpu_lap_node_to_node!")
end

@noinline function _gpu_average_center_to_node!(::Any, ::Any, ::Bool)::Nothing
    return _ka_ext_missing("_gpu_average_center_to_node!")
end

@noinline function _gpu_average_node_to_center!(::Any, ::Any, ::Bool, ::Int)::Nothing
    return _ka_ext_missing("_gpu_average_node_to_center!")
end

@noinline function _gpu_smooth_multifab!(
        ::Any, ::Any, ::Any, ::Int, ::Float64, ::Bool, ::Int,
    )::Nothing
    return _ka_ext_missing("_gpu_smooth_multifab!")
end

@noinline function _gpu_smooth_node_masked!(
        ::Any, ::Any, ::Any, ::Any, ::Float64, ::Bool, ::Int,
        ::NTuple{3, Int}, ::NTuple{3, Int}, ::NTuple{3, Bool}, ::Bool,
    )::Nothing
    return _ka_ext_missing("_gpu_smooth_node_masked!")
end

# ---------------------------------------------------------------------------
# Boundary Conditions
# ---------------------------------------------------------------------------

@noinline function _gpu_apply_fake2d_k_clamp!(::Any)::Nothing
    return _ka_ext_missing("_gpu_apply_fake2d_k_clamp!")
end

@noinline function _gpu_apply_center_B_bc!(
        ::Any, ::Int, ::Any, ::FieldBCConfig, ::Float64, ::Any, ::Any, ::Any, ::Bool,
    )::Nothing
    return _ka_ext_missing("_gpu_apply_center_B_bc!")
end

@noinline function _gpu_apply_node_B_bc_core!(
        ::Any, ::Int, ::Any, ::FieldBCConfig, ::Any, ::Float64, ::Any, ::Any, ::Bool,
    )::Nothing
    return _ka_ext_missing("_gpu_apply_node_B_bc_core!")
end

@noinline function _gpu_project_conducting_body_B!(::Any, ::Int, ::Any, ::Any)::Nothing
    return _ka_ext_missing("_gpu_project_conducting_body_B!")
end

@noinline function _gpu_apply_node_E_bc!(
        ::Any, ::Int, ::Any, ::FieldBCConfig, ::Float64, ::Any, ::Any, ::Bool, ::Any, ::Any, ::Bool, ::Bool,
    )::Nothing
    return _ka_ext_missing("_gpu_apply_node_E_bc!")
end

@noinline function _gpu_apply_ambipolar_E_bc!(
        ::Any, ::Int, ::Any, ::FieldBCConfig,
    )::Nothing
    return _ka_ext_missing("_gpu_apply_ambipolar_E_bc!")
end

@noinline function _gpu_apply_pe_zero_gradient_bc!(::Any, ::Int, ::Any)::Nothing
    return _ka_ext_missing("_gpu_apply_pe_zero_gradient_bc!")
end

@noinline function _gpu_fold_wall_ghost_nodes!(
        ::Any, ::Int, ::Any, ::ParticleBCConfig, ::Bool, ::Bool = true,
    )::Nothing
    return _ka_ext_missing("_gpu_fold_wall_ghost_nodes!")
end

@noinline function _gpu_apply_mass_matrix_mirror!(
        ::Any, ::Int, ::Any, ::ParticleBCConfig, ::Bool,
    )::Nothing
    return _ka_ext_missing("_gpu_apply_mass_matrix_mirror!")
end

@noinline function _gpu_apply_absorbing_layer!(
        ::Any, ::Int, ::Any, ::Any, ::FieldBCConfig, ::AbsorbLayerConfig, ::Float64,
    )::Nothing
    return _ka_ext_missing("_gpu_apply_absorbing_layer!")
end

@noinline function _gpu_inject_inflow_particles!(
        ::Any, ::Any, ::ParticleBCConfig, ::Union{Nothing, InflowBCConfig}, ::Float64,
        ::Float64, ::Any, ::Any, ::Any,
    )::Int
    return _ka_ext_missing("_gpu_inject_inflow_particles!")
end

@noinline function _gpu_apply_silver_muller_bc_old!(
        ::Any, ::Int, ::Any, ::Any, ::Any, ::FieldBCConfig, ::Float64, ::Float64,
    )::Nothing
    return _ka_ext_missing("_gpu_apply_silver_muller_bc_old!")
end

@noinline function _gpu_apply_silver_muller_bc_rhs!(
        ::Any, ::Int, ::Any, ::Any, ::Any, ::Any, ::FieldBCConfig, ::Float64, ::Float64,
    )::Nothing
    return _ka_ext_missing("_gpu_apply_silver_muller_bc_rhs!")
end

@noinline function _gpu_apply_cpml_curl_E!(
        ::Any, ::Any, ::Int, ::Any, ::Any, ::Float64,
    )::Nothing
    return _ka_ext_missing("_gpu_apply_cpml_curl_E!")
end

@noinline function _gpu_apply_cpml_curl_B!(
        ::Any, ::Any, ::Int, ::Any, ::Any, ::Float64,
    )::Nothing
    return _ka_ext_missing("_gpu_apply_cpml_curl_B!")
end

@noinline function _gpu_inject_open_particles!(
        ::Any, ::Any, ::ParticleBCConfig, ::Any, ::Float64, ::Any, ::Float64, ::Bool,
    )::Int
    return _ka_ext_missing("_gpu_inject_open_particles!")
end

@noinline function _gpu_inject_inflow_pairs!(
        ::Any, ::Any, ::Any, ::ParticleBCConfig, ::Any, ::Float64, ::Float64, ::Any, ::Any, ::Any, ::Bool,
    )::Int
    return _ka_ext_missing("_gpu_inject_inflow_pairs!")
end

@noinline function _gpu_inject_open_pairs!(
        ::Any, ::Any, ::Any, ::ParticleBCConfig, ::Any, ::Any, ::Float64, ::Any, ::Float64, ::Bool, ::Bool,
    )::Int
    return _ka_ext_missing("_gpu_inject_open_pairs!")
end

# ---------------------------------------------------------------------------
# Intrinsic B0 & External Coils
# ---------------------------------------------------------------------------

@noinline function _gpu_populate_b0!(::Any, ::Any)::Nothing
    return _ka_ext_missing("_gpu_populate_b0!")
end

@noinline function _gpu_total_node_B!(::Any, ::Any)::Nothing
    return _ka_ext_missing("_gpu_total_node_B!")
end

@noinline function _gpu_populate_coil_fields!(
        ::Any, ::Any, ::Any, ::Any, ::Any, ::Float64,
    )::Nothing
    return _ka_ext_missing("_gpu_populate_coil_fields!")
end

# ---------------------------------------------------------------------------
# Particles & Initial Conditions
# ---------------------------------------------------------------------------

@noinline function _gpu_populate_particles_cells!(
        ::Any, ::Any, ::Any, ::Any, ::Any, ::Any, ::Bool, ::Bool,
    )::Int
    return _ka_ext_missing("_gpu_populate_particles_cells!")
end

@noinline function _gpu_save_particles_for_pc!(::Any, ::Any)::Nothing
    return _ka_ext_missing("_gpu_save_particles_for_pc!")
end

@noinline function _gpu_restore_particles_from_pc!(::Any, ::Any)::Nothing
    return _ka_ext_missing("_gpu_restore_particles_from_pc!")
end

@noinline function _gpu_push_particles_impl!(
        ::Any, ::Any, ::Any, ::Any, ::Float64, ::Float64, ::Int,
        ::ParticleBCConfig, ::Any, ::Bool, ::Bool, ::PusherType, ::Val{Order},
        ::Bool, ::Bool,
    )::Nothing where {Order}
    return _ka_ext_missing("_gpu_push_particles_impl!")
end

@noinline function _gpu_update_position_to_half_stage!(
        ::Any, ::Any, ::Float64, ::ParticleBCConfig,
    )::Nothing
    return _ka_ext_missing("_gpu_update_position_to_half_stage!")
end

@noinline function _gpu_sum_moments_impl!(
        ::Any, ::Any, ::Any, ::Any, ::ParticleBCConfig, ::Bool, ::Bool, ::Val{Order},
    )::Float64 where {Order}
    return _ka_ext_missing("_gpu_sum_moments_impl!")
end

@noinline function _gpu_convert_to_fluid_moments!(::Any, ::Any, ::Bool)::Nothing
    return _ka_ext_missing("_gpu_convert_to_fluid_moments!")
end

@noinline function _gpu_populate_cells_from_arrays!(
        ::Any, ::Any, ::Any, ::Any, ::Any, ::Any, ::Float64, ::Any, ::Bool, ::Bool,
    )::Int
    return _ka_ext_missing("_gpu_populate_cells_from_arrays!")
end

@noinline function _gpu_prune_and_refresh_buffer_particles!(
        ::Any, ::Any, ::Any, ::Any, ::Any, ::Bool, ::Bool, ::Float64, ::Any, ::Bool,
    )::Int
    return _ka_ext_missing("_gpu_prune_and_refresh_buffer_particles!")
end

@noinline function _gpu_apply_beam_split!(::Any, ::Any, ::Any)::Nothing
    return _ka_ext_missing("_gpu_apply_beam_split!")
end

# ---------------------------------------------------------------------------
# Explicit PIC & Hybrid PIC Solvers
# ---------------------------------------------------------------------------

@noinline function _gpu_fill_mf_fn!(
        ::Any, ::NTuple{3, Float64}, ::NTuple{3, Float64}, ::Float64, ::Bool, ::Any,
    )::Nothing
    return _ka_ext_missing("_gpu_fill_mf_fn!")
end

@noinline function _gpu_finalize_explicit_current!(::Any)::Nothing
    return _ka_ext_missing("_gpu_finalize_explicit_current!")
end

@noinline function _gpu_populate_regional_dissipation!(
        ::Any, ::Any, ::Any, ::Any,
    )::Nothing
    return _ka_ext_missing("_gpu_populate_regional_dissipation!")
end

@noinline function _gpu_init_hybrid_fields!(::Any, ::Any, ::Any)::Nothing
    return _ka_ext_missing("_gpu_init_hybrid_fields!")
end

@noinline function _gpu_init_electron_pressure!(::Any)::Nothing
    return _ka_ext_missing("_gpu_init_electron_pressure!")
end

@noinline function _gpu_compute_ambipolar_E!(::Any)::Nothing
    return _ka_ext_missing("_gpu_compute_ambipolar_E!")
end

@noinline function _gpu_assemble_ohm_E!(
        ::Any, ::Any, ::Any, ::Int, ::Float64, ::Bool, ::Float64,
    )::Nothing
    return _ka_ext_missing("_gpu_assemble_ohm_E!")
end

@noinline function _gpu_update_Pe_hybrid!(::Any, ::Float64)::Nothing
    return _ka_ext_missing("_gpu_update_Pe_hybrid!")
end

@noinline function _gpu_solve_hyp_divB!(::Any, ::Float64, ::Float64)::Nothing
    return _ka_ext_missing("_gpu_solve_hyp_divB!")
end

@noinline function _gpu_calc_hybrid_dt_and_subcycle(::Any, ::Float64)::Tuple{Float64, Int}
    return _ka_ext_missing("_gpu_calc_hybrid_dt_and_subcycle")
end

@noinline function _gpu_calc_B_energy(::Any, ::Any)::Float64
    return _ka_ext_missing("_gpu_calc_B_energy")
end

@noinline function _gpu_calc_E_energy(::Any, ::Any)::Float64
    return _ka_ext_missing("_gpu_calc_E_energy")
end

# ---------------------------------------------------------------------------
# Implicit PIC Solver & Collisions
# ---------------------------------------------------------------------------

@noinline function _gpu_calc_mass_matrix!(::Any, ::Float64, ::Any = nothing)::Nothing
    return _ka_ext_missing("_gpu_calc_mass_matrix!")
end

@noinline function _gpu_assemble_implicit_rhs!(::Any, ::Float64)::Nothing
    return _ka_ext_missing("_gpu_assemble_implicit_rhs!")
end

@noinline function _gpu_apply_maxwell_matvec!(::Any, ::Float64, ::Bool, ::Float64)::Nothing
    return _ka_ext_missing("_gpu_apply_maxwell_matvec!")
end

@noinline function _gpu_solve_implicit_E!(::Any, ::Float64, ::Bool, ::Any)::Nothing
    return _ka_ext_missing("_gpu_solve_implicit_E!")
end

@noinline function _gpu_push_particles_implicit_pc!(
        ::Any, ::Any, ::Any, ::Any, ::Float64, ::Int,
        ::ParticleBCConfig, ::Any, ::Bool, ::PusherType, ::Bool, ::Bool,
        ::Int, ::Float64,
    )::Nothing
    return _ka_ext_missing("_gpu_push_particles_implicit_pc!")
end

@noinline function _gpu_add_curl_upwind_E!(::Any, ::Any, ::Any, ::Float64, ::Bool, ::Bool)::Nothing
    return _ka_ext_missing("_gpu_add_curl_upwind_E!")
end

@noinline function _gpu_update_E_tapered_theta!(
        ::Any, ::Any, ::Any, ::Int, ::Float64, ::BodyCollarConfig,
    )::Nothing
    return _ka_ext_missing("_gpu_update_E_tapered_theta!")
end

@noinline function _gpu_calc_implicit_dt(::Any, ::Float64)::Float64
    return _ka_ext_missing("_gpu_calc_implicit_dt")
end

@noinline function _gpu_divE_cleaning!(::Any, ::Float64, ::Bool)::Nothing
    return _ka_ext_missing("_gpu_divE_cleaning!")
end

@noinline function _gpu_deposit_divE_center_mm!(::Any, ::Any, ::Bool)::Nothing
    return _ka_ext_missing("_gpu_deposit_divE_center_mm!")
end

@noinline function _gpu_shift_particles_divE_center_mm!(::Any, ::Any, ::Any, ::Any, ::Symbol, ::Float64)::Nothing
    return _ka_ext_missing("_gpu_shift_particles_divE_center_mm!")
end

@noinline function _gpu_step_implicit_pic_cc!(::Any, ::Float64)::Nothing
    return _ka_ext_missing("_gpu_step_implicit_pic_cc!")
end

@noinline function _gpu_mask_non_active_nodes!(::Any, ::Any, ::Any)::Nothing
    return _ka_ext_missing("_gpu_mask_non_active_nodes!")
end

@noinline function _gpu_zero_dirichlet_E_nodes!(
        ::Any, ::Any, ::Int, ::FieldBCConfig,
    )::Nothing
    return _ka_ext_missing("_gpu_zero_dirichlet_E_nodes!")
end

@noinline function _gpu_copy_dirichlet_E_nodes!(
        ::Any, ::Any, ::Any, ::Int, ::FieldBCConfig,
    )::Nothing
    return _ka_ext_missing("_gpu_copy_dirichlet_E_nodes!")
end

@noinline function _gpu_copy_conducting_wall_Et!(
        ::Any, ::Any, ::Any, ::Int, ::FieldBCConfig,
    )::Nothing
    return _ka_ext_missing("_gpu_copy_conducting_wall_Et!")
end

@noinline function _gpu_apply_coulomb_collisions!(
        ::Any, ::Any, ::Any, ::Float64, ::CoulombCollisionConfig, ::AbstractRNG,
    )::Int
    return _ka_ext_missing("_gpu_apply_coulomb_collisions!")
end

@noinline function _gpu_apply_mcc_collisions!(
        ::Any, ::Int, ::Any, ::MCCBackground, ::Any, ::Float64, ::AbstractRNG,
    )::NamedTuple{(:collided, :created), Tuple{Int, Int}}
    return _ka_ext_missing("_gpu_apply_mcc_collisions!")
end

# ---------------------------------------------------------------------------
# Stage 4.3: I/O, diagnostics, test particles, split/merge, reactions
# ---------------------------------------------------------------------------

@noinline function _gpu_pack_plot_multifab!(
        ::Any, ::Any, ::Int, ::Any, ::Any, ::Any, ::Any, ::Any, ::Any, ::Any,
        ::Vector{Any}, ::Vector{Any}, ::Vector{String},
    )::Nothing
    return _ka_ext_missing("_gpu_pack_plot_multifab!")
end

@noinline function _gpu_species_ke_and_count(
        ::Any, ::Any,
    )::Tuple{Float64, Int}
    return _ka_ext_missing("_gpu_species_ke_and_count")
end

@noinline function _gpu_compute_vdf_1d(
        ::Any, ::Any, ::Symbol, ::Int, ::Any, ::Any,
        ::Any, ::Bool, ::Bool,
    )::Tuple{Vector{Float64}, Vector{Float64}, Vector{Float64}, Float64}
    return _ka_ext_missing("_gpu_compute_vdf_1d")
end

@noinline function _gpu_compute_vdf_2d(
        ::Any, ::Any, ::Symbol, ::Symbol, ::NTuple{2, Int},
        ::Any, ::Any, ::Any, ::Bool, ::Bool,
    )::Tuple{Vector{Float64}, Vector{Float64}, Vector{Float64}, Vector{Float64}, Matrix{Float64}, Float64}
    return _ka_ext_missing("_gpu_compute_vdf_2d")
end

@noinline function _gpu_compute_vdf_par_perp(
        ::Any, ::Any, ::Any, ::NTuple{2, Int},
        ::Any, ::Any, ::Any, ::Bool, ::Bool,
    )::Tuple{Vector{Float64}, Vector{Float64}, Vector{Float64}, Vector{Float64}, Matrix{Float64}, Float64}
    return _ka_ext_missing("_gpu_compute_vdf_par_perp")
end

@noinline function _gpu_sample_virtual_satellite!(
        ::Vector{Float64}, ::Any, ::Any, ::Any, ::Any, ::Any, ::Int,
        ::Float64, ::Float64, ::Float64,
    )::Nothing
    return _ka_ext_missing("_gpu_sample_virtual_satellite!")
end

@noinline function _gpu_add_test_particles!(
        ::Any, ::Vector{NTuple{3, Float64}}, ::Vector{NTuple{3, Float64}}, ::Any,
    )::Vector{Int64}
    return _ka_ext_missing("_gpu_add_test_particles!")
end

@noinline function _gpu_step_test_particles!(
        ::Any, ::Float64, ::Any, ::Any, ::Any, ::Any,
    )::Nothing
    return _ka_ext_missing("_gpu_step_test_particles!")
end

@noinline function _gpu_collect_test_particles!(
        ::Vector{NTuple{3, Float64}}, ::Vector{NTuple{3, Float64}}, ::Vector{Float64},
        ::Any, ::Any, ::Any, ::Int, ::Int,
    )::Nothing
    return _ka_ext_missing("_gpu_collect_test_particles!")
end

@noinline function _gpu_split_particles!(
        ::Any, ::Any, ::Any, ::AbstractRNG,
    )::Int
    return _ka_ext_missing("_gpu_split_particles!")
end

@noinline function _gpu_merge_particles!(
        ::Any, ::Any, ::Any, ::AbstractRNG,
    )::Int
    return _ka_ext_missing("_gpu_merge_particles!")
end

@noinline function _gpu_set_source!(
        ::Any, ::Any, ::Float64,
    )::Nothing
    return _ka_ext_missing("_gpu_set_source!")
end

@noinline function _gpu_apply_particle_loss!(
        ::Any, ::Any, ::Any, ::Float64, ::Int, ::Float64, ::Bool, ::AbstractRNG,
    )::Nothing
    return _ka_ext_missing("_gpu_apply_particle_loss!")
end

@noinline function _gpu_add_particles_source!(
        ::Any, ::Any, ::Any, ::Float64, ::Any, ::Float64, ::Int, ::Bool, ::AbstractRNG,
    )::Int
    return _ka_ext_missing("_gpu_add_particles_source!")
end

@noinline function _gpu_emission_shell_weights(
        ::Any, ::Any, ::Any,
    )::Vector{AMReX.JlMultiFabAllocated}
    return _ka_ext_missing("_gpu_emission_shell_weights")
end

@noinline function _gpu_emit_ionosphere_particles!(
        ::Any, ::Any, ::Any, ::Float64, ::Any, ::Int, ::Any, ::AbstractRNG,
    )::Vector{Int}
    return _ka_ext_missing("_gpu_emit_ionosphere_particles!")
end

@noinline function _gpu_apply_body_logical_sheath!(
        ::Any, ::Any, ::Any, ::Float64, ::Any, ::Any, ::ParticleBCConfig, ::Bool, ::AbstractRNG,
    )::Nothing
    return _ka_ext_missing("_gpu_apply_body_logical_sheath!")
end

@noinline function _gpu_apply_body_reservoir!(
        ::Any, ::Any, ::Any, ::Float64, ::Any, ::Any, ::AbstractRNG,
    )::Nothing
    return _ka_ext_missing("_gpu_apply_body_reservoir!")
end

@noinline function _gpu_dive_extend!(::Any, ::Any, ::Any)::Nothing
    return _ka_ext_missing("_gpu_dive_extend!")
end

@noinline function _gpu_dive_fold!(::Any, ::Any, ::Any)::Nothing
    return _ka_ext_missing("_gpu_dive_fold!")
end

@noinline function _gpu_fill_fine_lev_edge_from_coarse!(
        ::Any, ::Any, ::Any, ::Int, ::Int, ::Any,
    )::Nothing
    return _ka_ext_missing("_gpu_fill_fine_lev_edge_from_coarse!")
end

@noinline function _gpu_fill_fine_lev_bny_from_coarse!(
        ::Any, ::Any, ::Any, ::Int, ::Int, ::Any,
    )::Nothing
    return _ka_ext_missing("_gpu_fill_fine_lev_bny_from_coarse!")
end

@noinline function _gpu_composite_fold!(
        ::Any, ::Int, ::Any, ::Any, ::Bool,
    )::Nothing
    return _ka_ext_missing("_gpu_composite_fold!")
end

@noinline function _gpu_sum_two_lev_interface_node!(
        ::Any, ::Any, ::Any, ::Int, ::Any,
    )::Nothing
    return _ka_ext_missing("_gpu_sum_two_lev_interface_node!")
end

@noinline function _gpu_sync_emf_at_interface!(
        ::Any, ::Any, ::Any, ::Any,
    )::Nothing
    return _ka_ext_missing("_gpu_sync_emf_at_interface!")
end

@noinline function _gpu_relax_covered_B_to_fine!(
        ::Any, ::Any, ::Int, ::Any, ::Float64, ::Float64, ::Any,
    )::Nothing
    return _ka_ext_missing("_gpu_relax_covered_B_to_fine!")
end

@noinline function _gpu_verify_single_solve_divE_operators(::Any, ::Bool)
    return _ka_ext_missing("_gpu_verify_single_solve_divE_operators")
end

@noinline function _gpu_update_u_bg_e_bg!(::Any)::Nothing
    return _ka_ext_missing("_gpu_update_u_bg_e_bg!")
end

@noinline function _gpu_prepare_node_chi_p!(::Any, ::Float64)::Nothing
    return _ka_ext_missing("_gpu_prepare_node_chi_p!")
end

@noinline function _gpu_prepare_upwind_E_speed!(::Any, ::Float64)::Nothing
    return _ka_ext_missing("_gpu_prepare_upwind_E_speed!")
end

@noinline function _gpu_prepare_curl_upwind_vac_speed!(::Any)::Nothing
    return _ka_ext_missing("_gpu_prepare_curl_upwind_vac_speed!")
end

@noinline function _gpu_add_upwind_E_matvec!(::Any, ::Any, ::Any, ::Int, ::Float64)::Nothing
    return _ka_ext_missing("_gpu_add_upwind_E_matvec!")
end

@noinline function _gpu_add_curl_upwind_E_muscl!(::Any, ::Any, ::Int, ::Float64)::Nothing
    return _ka_ext_missing("_gpu_add_curl_upwind_E_muscl!")
end

@noinline function _gpu_add_ghost_curl_upwind_E!(::Any, ::Any, ::Int, ::Float64)::Nothing
    return _ka_ext_missing("_gpu_add_ghost_curl_upwind_E!")
end

@noinline function _gpu_zero_body_interior_mf!(::Any, ::Any, ::Bool)::Nothing
    return _ka_ext_missing("_gpu_zero_body_interior_mf!")
end

@noinline function _gpu_composite_setup!(::Any)
    return _ka_ext_missing("_gpu_composite_setup!")
end

@noinline function _gpu_composite_fill_ghost!(::Any, ::Any, ::Any, ::Symbol, ::Float64)::Nothing
    return _ka_ext_missing("_gpu_composite_fill_ghost!")
end

@noinline function _gpu_solve_implicit_E_composite!(::Any, ::Float64)::Nothing
    return _ka_ext_missing("_gpu_solve_implicit_E_composite!")
end

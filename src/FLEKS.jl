module FLEKS

using AMReX
using OffsetArrays
using StaticArrays
using LinearAlgebra
using LinearOperators
using Krylov
using Printf
using Random

include("bit.jl")
include("config.jl")
include("shape.jl")
include("grid.jl")
include("grid_utility.jl")
include("bc.jl")
include("particles.jl")
include("hybrid_solver.jl")
include("implicit_solver.jl")
include("test_particles.jl")
include("split_merge.jl")

export Bit
export FieldBCType, BC_PERIODIC, BC_FIXED, BC_INFLOW, BC_OUTFLOW, BC_CONDUCTING, BC_WAVE
export ParticleBCType, PBC_PERIODIC, PBC_ABSORB, PBC_REFLECT, PBC_OPEN
export BodyFieldBCType, BODY_NONE, BODY_INSULATING, BODY_LINETIED, BODY_CONDUCTING
export PrecondType, PRECOND_NONE, PRECOND_DIAG, PRECOND_BLOCK_JACOBI, PRECOND_DILU, PRECOND_MBILU, PRECOND_BILU
export KrylovSolverType, SOLVER_GMRES, SOLVER_BICGSTAB
export FieldBCConfig, ParticleBCConfig, GridConfig, SpeciesConfig, HybridSolverConfig, ImplicitSolverConfig, SplitMergeConfig

export AbstractGeoShape, BoxShape, SphereShape, ShellShape, ParaboloidShape, contains_point
export find_node_interpolation_cic, bspline_weights_1d
export interpolate_node_vector_cic, deposit_node_vector_cic!, deposit_node_scalar_cic!

export FLEKSGrid, finest_level, n_levels, geometry, box_array, node_box_array, dist_map
export cell_size, inv_cell_size, prob_lo, prob_hi, cell_volume, inv_cell_volume
export allocate_cell_mf, allocate_node_mf, allocate_cell_imf, allocate_node_imf
export rebuild_status_masks!, update_cell_status!, update_node_status!, mark_refined_cells!

export curl_center_to_node!, curl_node_to_center!
export grad_center_to_node!, grad_node_to_center!
export div_node_to_center!, div_center_to_node!, div_center_to_center!
export lap_center_to_center!, lap_node_to_node!
export average_center_to_node!, average_node_to_center!
export smooth_multifab!, muscl_slope

export apply_fake2d_k_clamp!, apply_center_B_bc!, apply_node_B_bc!, apply_node_E_bc!
export apply_pe_zero_gradient_bc!, fold_wall_ghost_nodes!, apply_particle_domain_bc!

export iRho_, iUx_, iUy_, iUz_, iMx_, iMy_, iMz_
export iPxx_, iPyy_, iPzz_, iPxy_, iPxz_, iPyz_, iPpar_, iPperp_, iNum_, iWeight_, nMoments, nHybridMomentsComps
export iqp_, iup_, ivp_, iwp_, isupID_
export PicParticles, boris_push_nonrelativistic, boris_push_relativistic
export init_particles_maxwellian!, save_particles_for_pc!, restore_particles_from_pc!
export deposit_esirkepov!, push_particles!, update_position_to_half_stage!
export sum_moments!, convert_to_fluid_moments!

export HybridSimulation, polytropic_closure, init_hybrid_fields!
export sum_all_species_moments!, compute_ambipolar_E!, assemble_ohm_E!
export update_B_hybrid!, step_hybrid!, calc_B_energy, calc_E_energy

export ImplicitPICSimulation, init_implicit_fields!, sum_implicit_species_moments!
export calc_mass_matrix!, assemble_implicit_rhs!, apply_maxwell_matvec!
export solve_implicit_E!, push_particles_implicit_pc!, update_fields_from_E_theta!
export divE_cleaning!, step_implicit_pic!

export TestParticleState, TestParticleTracker, add_test_particles!
export calc_magnetic_moment, calc_guiding_center_drifts, step_test_particles!

export split_particles!, merge_cluster_exact!, merge_particles!, sync_amr_fields!

end # module FLEKS

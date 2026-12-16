@doc raw"""
    LingXiaoPIC

Julia implementation of the **Flexible Exascale Kinetic Simulator (FLEKS)** built on
`AMReX.jl`.

Provides:
- Block-structured staggered cell/node grids (`PICGrid`) and status bitmasks (`Bit`).
- Staggered 2nd-order discrete curl, divergence, gradient, Laplacian, and MUSCL operators.
- Pure-SoA `PicParticles` with non-relativistic & relativistic Boris pushers, 14-moment
  deposition, and Esirkepov charge-conserving current deposition.
- Hybrid-PIC solver (`HybridSimulation`) with Predictor-Corrector magnetic sub-cycling,
  generalized Ohm's law (convective, Hall, ambipolar electron pressure, MUSCL-Rusanov upwind
  diffusion, and optional resistive/hyper-resistive dissipation), and internal body obstacles.
- Semi-implicit ($\theta$-scheme) full-PIC solver (`ImplicitPICSimulation`) with particle
  mass matrix $M_{ij}$, matrix-free `Krylov.jl` GMRES/BiCGSTAB solvers, and accurate
  $\nabla\cdot\mathbf{E}$ cleaning.
- Explicit full-PIC solver (`ExplicitPICSimulation`) with leapfrog or 2nd-order predictor-corrector
  integration, sub-cycled Maxwell updates, and Esirkepov charge-conserving current.
- Static intrinsic magnetic field (analytic dipole + crustal spherical harmonics) added to every
  Lorentz-force term but never evolved.
- Multi-level AMR synchronization, octree particle splitting, and exact momentum/energy-conserving
  particle merging.
- Consistent physical unit system (`PhysicalUnits`, `PlanetaryUnits`, `NormalizedUnits`) with
  `Unitful.jl` inputs converted once to code units.
- Preset initial conditions (GEM/Harris family, Fadeev islands, force-free sheet, waves, beams,
  top-hat EM pulse).
- Neutral exosphere (exponential, power-law, Chamberlain), EUV attenuation (shadow cylinder,
  optical depth, Chapman function), photo/electron-impact ionization, charge exchange,
  recombination, chemistry networks, source particles and ionospheric emission.
- Test particle tracing (`TestParticleTracker`), guiding-center drift diagnostics,
  `FastInterpolations.jl` cubic spline field evaluators, and `TimerOutputs.jl` profiling.
"""
module LingXiaoPIC

using AMReX
import AMReX: allocate_cell_imf, allocate_cell_mf, allocate_node_imf, allocate_node_mf
using BorisPushersCore: update_velocity_boris, update_velocity_vay, update_velocity_higuera_cary
using Exosphere: Exosphere, ExosphereModel, NeutralComponentCode, OpticalDepth, ShadowCylinder,
    build_exosphere_model, chapman_function, exo_component_density, exo_density,
    exo_scale_height, integrate_exosphere_box!, n_components, photo_attenuation
using StaticArrays
using LinearAlgebra
using LinearOperators
using IonosphereElectrodynamics: AbstractIonosphereFieldModel, DipoleFieldModel, IonosphereSolver,
    eval_B0, eval_ionosphere_E, ionosphere_field_view, map_fac_sample_point, solve_ionosphere!
using Krylov
using LingXiaoBase: AbstractAMReXGrid, AbstractGeoShape, AbstractPlasmaUnits, AbstractTimedObject,
    AbstractUnitSystem, Bit, BoxShape, ComplementShape, CustomSDFShape, CylinderShape,
    DifferenceShape, EllipsoidShape, IntersectionShape, LingXiaoBase, NormalizedUnits,
    ParaboloidShape, PhysicalUnits, PlanetaryUnits, QUANTITY_KINDS, ShapeQuery, ShellShape,
    SphereShape, TriangleMeshShape, UnionShape, bounding_box, bounding_radius, cell_volume,
    code_speed_of_light, contains_point, inv_cell_volume, load_triangle_mesh,
    register_refine_shape!, shape_query, si2no_factors, signed_distance, surface_normal,
    to_code, to_physical
import LingXiaoBase: is_fake_1d, is_fake_2d, mark_refined_cells!, reallocate_fields!,
    rebuild_status_masks!, update_cell_status!, update_node_status!
using LingXiaoIO: LingXiaoIO, EventSchedule, next_event_time, read_crustal_coefficients
using MagnetostaticsCore: AbstractMagneticField
using PlasmaPopulations: AbstractVDF, C_SI, E_SI, EPS0_SI, KB_SI, ME_SI, MP_SI, MU0_SI,
    Oriented, Population
using TimerOutputs: TimerOutputs, TimerOutput, @timeit, get_timer, print_timer, reset_timer!
import FastInterpolations
using PrecompileTools: @setup_workload, @compile_workload
using Printf
using Random
import Unitful

include("config.jl")
include("units.jl")
include("shape.jl")
include("grid.jl")
include("inner_body.jl")
include("grid_utility.jl")
include("intrinsic_b.jl")
include("external_coil.jl")
include("wave_bc.jl")
include("discontinuity_bc.jl")
include("bc.jl")
include("particles.jl")
include("body_boundary.jl")
include("hybrid_solver.jl")
include("implicit_solver.jl")
include("explicit_solver.jl")
include("test_particles.jl")
include("split_merge.jl")
include("interpolation.jl")
include("physical_inputs.jl")
include("initial_conditions.jl")
include("exosphere.jl")
include("reactions.jl")
include("collisions.jl")
include("ionosphere.jl")
include("io.jl")
include("diagnostics.jl")
include("gpu_hooks.jl")

const _PICTimed = Union{HybridSimulation, ImplicitPICSimulation, ExplicitPICSimulation, TestParticleTracker}
@inline TimerOutputs.get_timer(obj::_PICTimed)::TimerOutput = obj.timer
@inline TimerOutputs.reset_timer!(obj::_PICTimed) = (TimerOutputs.reset_timer!(obj.timer); obj)
@inline TimerOutputs.print_timer(obj::_PICTimed; kwargs...) = TimerOutputs.print_timer(obj.timer; kwargs...)
@inline TimerOutputs.print_timer(io::IO, obj::_PICTimed; kwargs...) = TimerOutputs.print_timer(io, obj.timer; kwargs...)

export Bit
export FieldBCType, BC_PERIODIC, BC_FIXED, BC_INFLOW, BC_OUTFLOW, BC_CONDUCTING, BC_WAVE, BC_ABSORB, BC_VACUUM, BC_SILVER_MULLER
export ParticleBCType, PBC_PERIODIC, PBC_ABSORB, PBC_REFLECT, PBC_OPEN, PBC_INFLOW, PBC_OUTFLOW
export BodyFieldBCType, BODY_NONE, BODY_INSULATING, BODY_LINETIED, BODY_CONDUCTING, BODY_IONOSPHERE
export BodyParticleBCType, BODY_PBC_ABSORB, BODY_PBC_REFLECT, BODY_PBC_LOGICAL_SHEATH, BODY_PBC_IONO_SHEATH
export PrecondType, PRECOND_NONE, PRECOND_DIAG, PRECOND_BLOCK_JACOBI, PRECOND_DILU, PRECOND_MBILU, PRECOND_BILU
export KrylovSolverType, SOLVER_GMRES, SOLVER_BICGSTAB
export PusherType, PUSHER_BORIS, PUSHER_VAY, PUSHER_HIGUERA_CARY
export FieldBCConfig, ParticleBCConfig, LogicalSheathConfig, BodyReservoirConfig, BodyCollarConfig, AbsorbLayerConfig, CPMLConfig, CPMLState
export BodySheathState, apply_body_logical_sheath!, apply_body_reservoir!
export InflowSpeciesState, InflowBCConfig
export RegionalDissipation, GridConfig, SpeciesConfig, HybridSolverConfig, ImplicitSolverConfig, SplitMergeConfig
export WaveProfileType, WAVE_MONO, WAVE_PACKET, WAVE_SPECTRAL, WAVE_CUSTOM
export WaveFieldType, WAVE_FIELD_B, WAVE_FIELD_E, WAVE_FIELD_V, WAVE_FIELD_N
export WaveComponent, eval_wave_component, WaveWindow, window_weight, window_weight_and_grad
export TurbulentInflow, eval_turbulent_inflow, WaveBoundaryManager, eval_wave_B, eval_wave_E, eval_wave_velocity_kick
export DiscontinuityType, DISC_TD, DISC_RD, DISC_GENERAL
export DiscontinuitySpeciesState, DiscontinuityBC, phase_distance, alpha_at
export eval_disc_B, eval_disc_u_bulk, eval_disc_E, eval_disc_species
export apply_absorbing_layer!, apply_silver_muller_bc!, apply_cpml_curl_E!, apply_cpml_curl_B!, drifting_maxwellian_inward_flux, sample_drifting_maxwellian_flux
export inject_inflow_particles!, inject_open_particles!, inject_inflow_pairs!, inject_open_pairs!

export AbstractGeoShape, BoxShape, SphereShape, CylinderShape, EllipsoidShape, ShellShape,
    ParaboloidShape, CustomSDFShape, UnionShape, IntersectionShape, DifferenceShape,
    ComplementShape, TriangleMeshShape, ShapeQuery, contains_point, signed_distance,
    surface_normal, bounding_box, shape_query, bounding_radius, load_triangle_mesh
export load_body_mesh, is_body_sphere, body_bounds, body_bounding_radius,
    is_inside_body, query_body
export find_node_interpolation_cic, bspline_weights_1d
export interpolate_node_vector_cic, deposit_node_vector_cic!, deposit_node_scalar_cic!
export interpolate_node_vector_bspline, deposit_node_vector_bspline!,
    deposit_node_scalar_bspline!, deposit_node_moments_bspline!

export PICGrid, finest_level, n_levels, geometry, box_array, node_box_array, dist_map
export cell_size, inv_cell_size, prob_lo, prob_hi, cell_volume, inv_cell_volume
export allocate_cell_mf, allocate_node_mf, allocate_cell_imf, allocate_node_imf
export rebuild_status_masks!, update_cell_status!, update_node_status!, mark_refined_cells!,
    mark_node_region_bits!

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
export boris_push_4vel, vay_push_4vel, higuera_cary_push_4vel, push_velocity_4vel
export init_particles_maxwellian!, init_particles_vdf!, populate_cells_from_arrays!, prune_and_refresh_buffer_particles!
export save_particles_for_pc!, restore_particles_from_pc!
export deposit_esirkepov!, push_particles!, update_position_to_half_stage!
export sum_moments!, convert_to_fluid_moments!

export HybridSimulation, polytropic_closure, init_hybrid_fields!, init_electron_pressure!,
    save_current_moments_to_prev!, reallocate_fields!
export sum_all_species_moments!, compute_ambipolar_E!, assemble_ohm_E!
export update_Pe_hybrid!, solve_hyp_divB!, calc_hybrid_dt_and_subcycle, calc_implicit_dt
export update_B_hybrid!, step_hybrid!, calc_B_energy, calc_E_energy

export ImplicitPICSimulation, init_implicit_fields!, sum_implicit_species_moments!
export calc_mass_matrix!, assemble_implicit_rhs!, apply_maxwell_matvec!
export solve_implicit_E!, push_particles_implicit_pc!, update_fields_from_E_theta!
export divE_cleaning!, step_implicit_pic!

export ExplicitSolverConfig, ExplicitPICSimulation, init_explicit_fields!, sum_explicit_species_moments!
export push_and_deposit_explicit!, finalize_explicit_current!, update_EB_explicit_leapfrog!
export explicit_cfl_dt, step_explicit_pic!

export TestParticleState, TestParticleTracker, add_test_particles!
export calc_magnetic_moment, calc_guiding_center_drifts, step_test_particles!
export init_test_particles_from_pic!, save_test_particles, load_test_particles!

export EventSchedule, is_time_to!, next_event_time
export PlotSpec, expand_plot_vars, write_sim_plotfile!, write_idl_out!
export save_checkpoint!, load_checkpoint!
export LogWriter, write_sim_log!, SimulationController, process_outputs!

export split_particles!, merge_cluster_exact!, merge_particles!, sync_amr_fields!
export regrid_pic!, load_balance_pic!
export get_timer, reset_timer!, print_timer
export AbstractUnitSystem, PhysicalUnits, PlanetaryUnits, NormalizedUnits, QUANTITY_KINDS
export to_code, to_physical, code_speed_of_light, si2no_factors
export Species, Domain, HybridOptions, ImplicitOptions, Discontinuity, to_config, plasma_frequency
export DipoleB0, LineDipoleB0, CrustalB0, IntrinsicBField, IntrinsicB0Fields, DipoleField, LineDipoleField, CrustalField
export eval_dipole_b, eval_line_dipole_b, eval_crustal_b, eval_b0, dipole_axis, read_crustal_coefficients, intrinsic_field
export populate_b0!, total_node_B!, calc_B0_energy, project_conducting_body_B!, lorentz_node_B
export AbstractInitialCondition, GemIC, FadeevIC, ForceFreeIC, WaveIC, TopHatIC, BeamIC
export UniformStateIC, ShockTubeIC, rankine_hugoniot_perp_shock
export resolve_ic, apply_initial_condition!, load_species_ic!, apply_beam_split!
export CoilWaveformType, WAVEFORM_CONSTANT, WAVEFORM_RAMP, WAVEFORM_SINE, WAVEFORM_PULSE, WAVEFORM_CUSTOM
export CoilWaveform, eval_waveform, eval_elliptic_ke
export CoilLoop, eval_coil_loop_BE, WireSegment, eval_wire_segment_BE
export Filament2D, eval_filament2d_BE, ToroidalField, eval_toroidal_BE
export ExternalCoilField, eval_coil_BE, eval_coil_B, populate_coil_fields!
export NeutralComponent, ShadowCylinder, OpticalDepth, ExosphereModel, exosphere,
    shadow_cylinder, optical_depth
export exo_component_density, exo_density, exo_scale_height, chapman_function, photo_attenuation
export build_neutral_average, build_neutral_kinematics
export ElectronImpact, Recombination, ChemistryReaction, SourceParticles, IonosphereEmission, ReactionSet
export stiff_factor, set_source!, apply_particle_loss!, add_particles_source!
export emission_shell_weights, emit_ionosphere_particles!, apply_reactions!, step_with_reactions!
export CoulombCollisionConfig, apply_coulomb_collisions!
export MCCProcessType, MCC_ELASTIC, MCC_EXCITATION, MCC_IONIZATION, MCC_CHARGE_EXCHANGE
export MCCProcess, MCCBackground, apply_mcc_collisions!
export PICIonosphereCoupler, extract_fac!, update_ionosphere!, apply_ionosphere_E_bc!
export extract_level_grid_data, build_scalar_interpolant, VectorFieldInterpolant
export build_vector_field_interpolant, field_jacobian, grad_field_magnitude, interpolate_along_line!
export compute_vdf_1d, compute_vdf_2d, compute_vdf_par_perp
export VirtualSatelliteRecord, VirtualSatelliteTracker, sample_virtual_satellite!
export compute_power_spectrum_1d, compute_dispersion_wk

@setup_workload begin
    @compile_workload begin
        _ = boris_push_nonrelativistic(0.1, 0.2, 0.3, 0.01, -0.01, 0.0, 0.0, 0.0, 1.0, 0.05)
        _ = boris_push_relativistic(0.1, 0.2, 0.3, 0.01, -0.01, 0.0, 0.0, 0.0, 1.0, 0.05)
        _ = bspline_weights_1d(0.25, Val(1))
        _ = bspline_weights_1d(0.25, Val(2))
        _ = bspline_weights_1d(0.25, Val(3))
        (i0, j0, k0), _, w = find_node_interpolation_cic(0.15, 0.25, 0.0, (0.0, 0.0, 0.0), (10.0, 10.0, 1.0), true)
        arr_raw = zeros(Float64, 6 * 6 * 2 * 3)
        GC.@preserve arr_raw begin
            arr = AMReX.Array4View{Float64}(pointer(arr_raw), (-1, -1, 0), (6, 6, 2, 3))
            _ = interpolate_node_vector_cic(arr, i0, j0, k0, w, true)
            deposit_node_vector_cic!(arr, i0, j0, k0, w, (1.0, 2.0, 3.0), true)
            deposit_esirkepov!(arr, (0.12, 0.22, 0.0), (0.14, 0.23, 0.0), 1.0, 0.5, (0.0, 0.0, 0.0), (10.0, 10.0, 1.0), (0.1, 0.1, 1.0), 100.0, 100.0, true)
        end
        _ = muscl_slope(1, 0.2, 0.3)
        _ = muscl_slope(2, 0.2, 0.3)
        _ = polytropic_closure(1.0, 1.0, 1.0, 1.6667, 1.0)
        _ = calc_magnetic_moment(1.0, 0.1, 0.2, 0.0, 0.0, 0.0, 1.0)
        _ = calc_guiding_center_drifts(1.0, 1.0, 0.1, 0.2, 0.0, (0.0, 0.1, 0.0), (0.0, 0.0, 1.0), (0.01, 0.0, 0.0))
        xr = range(0.0, 1.0; length = 8)
        yr = range(0.0, 1.0; length = 8)
        d2 = [sin(x) * cos(y) for x in xr, y in yr]
        itp2 = FastInterpolations.cubic_interp((xr, yr), d2; extrap = (FastInterpolations.WrapExtrap(), FastInterpolations.WrapExtrap()))
        vfi2 = VectorFieldInterpolant(itp2, itp2, itp2, true)
        _ = vfi2(0.3, 0.4, 0.0)
        _ = field_jacobian(vfi2, 0.3, 0.4, 0.0)
        _ = grad_field_magnitude(vfi2, 0.3, 0.4, 0.0)
        dip = DipoleB0(SVector(0.0, 0.0, 0.0), SVector(0.0, 0.0, 1.0))
        _ = eval_dipole_b(dip, 1.3, -0.7, 0.4)
        ldip = LineDipoleB0((0.0, 0.0), (0.0, 1.0))
        _ = eval_line_dipole_b(ldip, 1.3, -0.7, 0.0)
        cr = CrustalB0((0.0, 0.0, 0.0), 1.0, [0.0 0.0; 1.0 0.0], zeros(2, 2), 1.0)
        _ = eval_crustal_b(cr, 1.3, -0.7, 0.4)
        _ = eval_b0(IntrinsicBField(dip, cr), 1.3, -0.7, 0.4)
        _ = eval_b0(IntrinsicBField(ldip, nothing), 1.3, -0.7, 0.0)
        ds1 = [DiscontinuitySpeciesState(1.0, (0.2, 0.0, 0.0), 0.1, 1.0, 1.0)]
        ds2 = [DiscontinuitySpeciesState(1.5, (0.2, 0.0, 0.0), sqrt(0.01 / 1.5), 1.0, 1.0)]
        dbc = DiscontinuityBC(;
            type = DISC_TD, normal = (1.0, 0.0, 0.0), width = 0.05, t_start = 0.0,
            d_min = 0.0, b1 = (0.0, 0.1, 0.0), b2 = (0.0, -0.1, 0.0),
            state1 = ds1, state2 = ds2, is_hybrid_pic = true,
        )
        _ = eval_disc_B(dbc, (0.05, 0.0, 0.0), 0.5)
        _ = eval_disc_E(dbc, (0.05, 0.0, 0.0), 0.5)
        _ = eval_disc_species(dbc, 1, (0.05, 0.0, 0.0), 0.5)
        _ = ParticleBCConfig(; body_mode = BODY_PBC_LOGICAL_SHEATH)
        _ = LogicalSheathConfig(; n_theta = 4, n_phi = 8)
        _ = BodyReservoirConfig(; r_min = 1.5, r_max = 2.0, n_floor = 1.0)
        bcol_wl = BodyCollarConfig(; r_min = 1.0, r_max = 1.5, taper_width = 0.25, sigma_par = 10.0)
        _ = _collar_tensor_at(0.0, 0.0, 1.0, 1.1, 0.0, 0.0, (0.0, 0.0, 0.0), true, 0.5, 0.1, bcol_wl)
        _ = _ray_sphere_hit_back(1.2, 0.0, 0.0, 0.8, 0.0, 0.0, (0.0, 0.0, 0.0), 1.0, true)
        _ = _normal_barrier_energy(-0.2, 0.0, 0.0, 1.0, 0.0, 0.0, 25.0, false)
        _ = _normal_barrier_energy(-0.2, 0.0, 0.0, 1.0, 0.0, 0.0, 25.0, true)
        _ = _reservoir_taper(1.8, 1.5, 2.0, 0.4)
        _ = bounding_radius(BoxShape((-1.0, -1.0, 0.0), (1.0, 1.0, 1.0)), (0.0, 0.0, 0.0), 3)
        _ = shape_query(BoxShape((-1.0, -1.0, 0.0), (1.0, 1.0, 1.0)), 1.5, 0.2, 0.3, 3)

        precompile(PICGrid, (GridConfig,))
        precompile(is_body_sphere, (PICGrid,))
        precompile(body_bounds, (PICGrid,))
        precompile(body_bounding_radius, (PICGrid,))
        precompile(is_inside_body, (PICGrid, Float64, Float64, Float64))
        precompile(query_body, (PICGrid, Float64, Float64, Float64))
        precompile(HybridSimulation, (PICGrid, Vector{SpeciesConfig}))
        precompile(init_particles_maxwellian!, (PicParticles, PICGrid))
        precompile(init_hybrid_fields!, (HybridSimulation,))
        precompile(step_hybrid!, (HybridSimulation, Float64))
        precompile(assemble_ohm_E!, (HybridSimulation, AMReX.JlMultiFab, AMReX.JlMultiFab, Int, Float64))
        precompile(update_B_hybrid!, (HybridSimulation, Float64))
        precompile(push_particles!, (PicParticles, PICGrid, Vector{AMReX.JlMultiFabAllocated}, Vector{AMReX.JlMultiFabAllocated}, Float64))
        precompile(sum_all_species_moments!, (HybridSimulation,))
        precompile(ImplicitPICSimulation, (PICGrid, Vector{SpeciesConfig}))
        precompile(step_implicit_pic!, (ImplicitPICSimulation, Float64))
    end
end

end # module LingXiaoPIC

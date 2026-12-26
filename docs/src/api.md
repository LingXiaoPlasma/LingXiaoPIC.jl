# API Reference

## Module & Status Bitmasks

```@docs
FLEKS
Bit
```

## Configuration Structs & Enums

```@docs
FieldBCType
ParticleBCType
BodyFieldBCType
BodyParticleBCType
PrecondType
KrylovSolverType
FieldBCConfig
ParticleBCConfig
LogicalSheathConfig
BodyReservoirConfig
BodyCollarConfig
AbsorbLayerConfig
InflowSpeciesState
InflowBCConfig
RegionalDissipation
GridConfig
SpeciesConfig
HybridSolverConfig
ImplicitSolverConfig
SplitMergeConfig
```

## Units & Physical Inputs

```@docs
AbstractUnitSystem
PhysicalUnits
PlanetaryUnits
NormalizedUnits
QUANTITY_KINDS
to_code
to_physical
code_speed_of_light
si2no_factors
Species
Domain
HybridOptions
ImplicitOptions
Discontinuity
to_config
plasma_frequency
```

## Grid, Shapes & B-Spline Weights

```@docs
PICGrid
ShapeQuery
TriangleMeshShape
load_triangle_mesh
load_body_mesh
shape_query
bounding_radius
is_body_sphere
body_bounds
body_bounding_radius
is_inside_body
query_body
find_node_interpolation_cic
bspline_weights_1d
```

## Staggered Discrete Operators

```@docs
curl_center_to_node!
curl_node_to_center!
grad_center_to_node!
grad_node_to_center!
div_node_to_center!
div_center_to_node!
div_center_to_center!
lap_center_to_center!
lap_node_to_node!
average_center_to_node!
average_node_to_center!
smooth_multifab!
muscl_slope
```

## Boundary Conditions

```@docs
apply_fake2d_k_clamp!
apply_center_B_bc!
apply_node_B_bc!
apply_node_E_bc!
apply_pe_zero_gradient_bc!
fold_wall_ghost_nodes!
apply_particle_domain_bc!
BodySheathState
apply_body_logical_sheath!
apply_body_reservoir!
apply_absorbing_layer!
drifting_maxwellian_inward_flux
sample_drifting_maxwellian_flux
inject_inflow_particles!
inject_open_particles!
inject_inflow_pairs!
inject_open_pairs!
WaveComponent
eval_wave_component
WaveWindow
window_weight
window_weight_and_grad
TurbulentInflow
eval_turbulent_inflow
WaveBoundaryManager
DiscontinuityType
DiscontinuitySpeciesState
DiscontinuityBC
phase_distance
alpha_at
eval_disc_B
eval_disc_u_bulk
eval_disc_E
eval_disc_species
```

## Kinetic Particles (`PicParticles`)

```@docs
PicParticles
boris_push_nonrelativistic
boris_push_relativistic
init_particles_maxwellian!
deposit_esirkepov!
push_particles!
sum_moments!
convert_to_fluid_moments!
```

## Hybrid-PIC Solver

```@docs
HybridSimulation
polytropic_closure
init_hybrid_fields!
sum_all_species_moments!
compute_ambipolar_E!
assemble_ohm_E!
update_Pe_hybrid!
solve_hyp_divB!
calc_hybrid_dt_and_subcycle
update_B_hybrid!
step_hybrid!
calc_B_energy
calc_E_energy
```

## Semi-Implicit Full-PIC Solver

```@docs
ImplicitPICSimulation
init_implicit_fields!
sum_implicit_species_moments!
calc_mass_matrix!
assemble_implicit_rhs!
apply_maxwell_matvec!
solve_implicit_E!
push_particles_implicit_pc!
update_fields_from_E_theta!
divE_cleaning!
calc_implicit_dt
step_implicit_pic!
verify_single_solve_divE_operators
dive_extend!
dive_fold!
composite_prolong!
composite_fold!
sync_emf_at_interface!
relax_covered_B_to_fine!
```

## Explicit Full-PIC Solver

```@docs
ExplicitSolverConfig
ExplicitPICSimulation
init_explicit_fields!
sum_explicit_species_moments!
push_and_deposit_explicit!
finalize_explicit_current!
update_EB_explicit_leapfrog!
explicit_cfl_dt
step_explicit_pic!
```

## Intrinsic Magnetic Field

```@docs
DipoleB0
LineDipoleB0
CrustalB0
IntrinsicBField
DipoleField
LineDipoleField
CrustalField
dipole_axis
eval_dipole_b
eval_line_dipole_b
eval_crustal_b
eval_b0
read_crustal_coefficients
intrinsic_field
IntrinsicB0Fields
populate_b0!
total_node_B!
lorentz_node_B
calc_B0_energy
project_conducting_body_B!
CoilWaveform
eval_waveform
eval_elliptic_ke
CoilLoop
WireSegment
Filament2D
ToroidalField
ExternalCoilField
eval_coil_BE
populate_coil_fields!
```

## Preset Initial Conditions

```@docs
AbstractInitialCondition
GemIC
FadeevIC
ForceFreeIC
WaveIC
TopHatIC
BeamIC
UniformStateIC
ShockTubeIC
rankine_hugoniot_perp_shock
resolve_ic
apply_initial_condition!
load_species_ic!
apply_beam_split!
```

## Exosphere, Reactions & Sources

Exosphere builders (`exosphere`, `shadow_cylinder`, `optical_depth`, `build_neutral_average`,
`build_neutral_kinematics`) require `using Exosphere` (`LingXiaoPICExosphereExt`).

```@docs
NeutralComponent
exosphere
shadow_cylinder
optical_depth
build_neutral_average
ElectronImpact
Recombination
ChemistryReaction
SourceParticles
IonosphereEmission
ReactionSet
stiff_factor
set_source!
apply_particle_loss!
add_particles_source!
emission_shell_weights
emit_ionosphere_particles!
apply_reactions!
step_with_reactions!
```

## Multi-Level AMR & Particle Split/Merge

```@docs
split_particles!
merge_cluster_exact!
merge_particles!
sync_amr_fields!
```

## Test Particles, FastInterpolations & Timers

```@docs
TestParticleState
TestParticleTracker
add_test_particles!
calc_magnetic_moment
calc_guiding_center_drifts
step_test_particles!
init_test_particles_from_pic!
save_test_particles
load_test_particles!
EventSchedule
is_time_to!
next_event_time
PlotSpec
expand_plot_vars
write_sim_plotfile!
write_idl_out!
save_checkpoint!
load_checkpoint!
LogWriter
write_sim_log!
SimulationController
process_outputs!
extract_level_grid_data
build_scalar_interpolant
VectorFieldInterpolant
build_vector_field_interpolant
field_jacobian
grad_field_magnitude
interpolate_along_line!
get_timer
reset_timer!
print_timer
reclaim_memory!
```


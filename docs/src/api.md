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
PrecondType
KrylovSolverType
FieldBCConfig
ParticleBCConfig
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
to_config
plasma_frequency
```

## Grid, Shapes & B-Spline Weights

```@docs
FLEKSGrid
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
step_implicit_pic!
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
```


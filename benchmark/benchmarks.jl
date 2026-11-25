using BenchmarkTools
using AMReX
using LingXiaoPIC
using OffsetArrays
using Random

if !AMReX.amrex_initialized()
    AMReX.amrex_init()
    atexit() do
        if AMReX.amrex_initialized()
            AMReX.amrex_finalize()
        end
    end
end

const SUITE = BenchmarkGroup()

# ==============================================================================
# 1. Particle & Shape Kernels
# ==============================================================================
SUITE["kernels"] = BenchmarkGroup(["pic", "particles", "esirkepov", "boris"])

let
    SUITE["kernels"]["boris_nonrelativistic"] = @benchmarkable boris_push_nonrelativistic(
        0.1, 0.2, 0.3, 0.01, -0.01, 0.0, 0.0, 0.0, 1.0, 0.05
    )
    SUITE["kernels"]["boris_relativistic"] = @benchmarkable boris_push_relativistic(
        0.1, 0.2, 0.3, 0.01, -0.01, 0.0, 0.0, 0.0, 1.0, 0.05
    )
    SUITE["kernels"]["bspline_weights_order2"] = @benchmarkable bspline_weights_1d(0.25, $(Val(2)))

    plo = (0.0, 0.0, 0.0)
    inv_dx = (10.0, 10.0, 1.0)
    dx = (0.1, 0.1, 1.0)
    SUITE["kernels"]["find_node_interpolation_cic"] = @benchmarkable find_node_interpolation_cic(
        0.15, 0.25, 0.0, $plo, $inv_dx, true
    )

    arr_raw = zeros(Float64, 6, 6, 2, 3)
    arr = OffsetArray(arr_raw, -1:4, -1:4, 0:1, 1:3)
    x0 = (0.12, 0.22, 0.0)
    x1 = (0.14, 0.23, 0.0)
    SUITE["kernels"]["deposit_esirkepov_2d"] = @benchmarkable deposit_esirkepov!(
        $arr, $x0, $x1, 1.0, 0.5, $plo, $inv_dx, $dx, 100.0, 100.0, true
    )
end

# ==============================================================================
# 2. Staggered Grid Finite-Difference Operators
# ==============================================================================
SUITE["operators"] = BenchmarkGroup(["grid", "curl", "div", "grad"])

let
    cfg = GridConfig(
        n_cells = (32, 32, 1),
        prob_lo = (0.0, 0.0, 0.0),
        prob_hi = (1.0, 1.0, 1.0),
        is_periodic = (true, true, true)
    )
    grid = PICGrid(cfg)
    c_vec = allocate_cell_mf(grid, 0, 3, 2)
    n_vec = allocate_node_mf(grid, 0, 3, 2)
    c_sca = allocate_cell_mf(grid, 0, 1, 2)
    inv_dx = inv_cell_size(grid, 0)

    SUITE["operators"]["curl_center_to_node"] = @benchmarkable curl_center_to_node!(
        $c_vec, $n_vec, $inv_dx; is_fake_2d = true
    )
    SUITE["operators"]["curl_node_to_center"] = @benchmarkable curl_node_to_center!(
        $n_vec, $c_vec, $inv_dx; is_fake_2d = true
    )
    SUITE["operators"]["div_node_to_center"] = @benchmarkable div_node_to_center!(
        $n_vec, $c_sca, $inv_dx; is_fake_2d = true
    )
    SUITE["operators"]["grad_center_to_node"] = @benchmarkable grad_center_to_node!(
        $c_sca, $n_vec, $inv_dx; is_fake_2d = true
    )
end

# ==============================================================================
# 3. FastInterpolations Gridded Field Evaluation & Analytical Spline Gradients
# ==============================================================================
SUITE["interpolation"] = BenchmarkGroup(["FastInterpolations", "splines", "gradients"])

let
    cfg = GridConfig(
        n_cells = (32, 32, 1),
        prob_lo = (0.0, 0.0, 0.0),
        prob_hi = (1.0, 1.0, 1.0),
        is_periodic = (true, true, true)
    )
    grid = PICGrid(cfg)
    sp_cfg = SpeciesConfig(
        name = "ions", charge = 1.0, mass = 1.0,
        ppc = (1, 1, 1), density = 1.0,
        u_bulk = (0.0, 0.0, 0.0), u_th = (0.01, 0.01, 0.01)
    )
    sim = HybridSimulation(grid, [sp_cfg])
    init_hybrid_fields!(
        sim;
        B_fn = (x, y, z) -> (sin(2π * x), cos(2π * y), 1.0 + 0.2 * sin(2π * x) * cos(2π * y))
    )
    vfi = build_vector_field_interpolant(grid, sim.node_B[1], 0; is_node = true)
    line_buf = zeros(Float64, 3, 64)

    SUITE["interpolation"]["eval_vector_field"] = @benchmarkable ($vfi)(0.35, 0.65, 0.0)
    SUITE["interpolation"]["field_jacobian"] = @benchmarkable field_jacobian($vfi, 0.35, 0.65, 0.0)
    SUITE["interpolation"]["grad_field_magnitude"] = @benchmarkable grad_field_magnitude($vfi, 0.35, 0.65, 0.0)
    SUITE["interpolation"]["interpolate_along_line_64pts"] = @benchmarkable interpolate_along_line!(
        $line_buf, $vfi, (0.1, 0.1, 0.0), (0.9, 0.9, 0.0)
    )
end

# ==============================================================================
# 4. Full Solver Timesteps (Hybrid-PIC, Implicit-PIC, TestParticleTracker)
# ==============================================================================
SUITE["solvers"] = BenchmarkGroup(["HybridPIC", "ImplicitPIC", "TestParticles"])

let
    cfg = GridConfig(
        n_cells = (8, 8, 1),
        prob_lo = (0.0, 0.0, 0.0),
        prob_hi = (1.0, 1.0, 1.0),
        is_periodic = (true, true, true)
    )
    grid = PICGrid(cfg)

    # Hybrid-PIC
    sp_ion = SpeciesConfig(
        name = "ions", charge = 1.0, mass = 1.0,
        ppc = (2, 2, 1), density = 1.0,
        u_bulk = (0.0, 0.0, 0.0), u_th = (0.02, 0.02, 0.02)
    )
    hsim = HybridSimulation(
        grid, [sp_ion];
        solver_cfg = HybridSolverConfig(use_rk4 = false, n_subcycle = 2, use_hall = true)
    )
    init_particles_maxwellian!(hsim.species[1], grid; rng = MersenneTwister(42))
    init_hybrid_fields!(hsim; B_fn = (x, y, z) -> (0.0, 0.0, 1.0))

    SUITE["solvers"]["step_hybrid"] = @benchmarkable step_hybrid!($hsim, 0.005)

    # Semi-Implicit Full-PIC
    sp_e = SpeciesConfig(
        name = "electrons", charge = -1.0, mass = 1.0,
        ppc = (2, 2, 1), density = 1.0,
        u_bulk = (0.0, 0.0, 0.0), u_th = (0.05, 0.05, 0.05)
    )
    isim = ImplicitPICSimulation(
        grid, [sp_e];
        solver_cfg = ImplicitSolverConfig(theta = 0.5, tol = 1.0e-6, max_iter = 15)
    )
    init_particles_maxwellian!(isim.species[1], grid; rng = MersenneTwister(123))
    init_implicit_fields!(
        isim;
        B_fn = (x, y, z) -> (0.0, 0.0, 1.0),
        E_fn = (x, y, z) -> (0.01 * sin(2π * x), 0.0, 0.0)
    )

    SUITE["solvers"]["step_implicit_pic"] = @benchmarkable step_implicit_pic!($isim, 0.005)

    # Test Particles with FastInterpolations field evaluator
    vfi_B = build_vector_field_interpolant(grid, hsim.node_B[1], 0; is_node = true)
    tracker = TestParticleTracker(grid; charge = 1.0, mass = 1.0, relativistic = false, record_history = false)
    add_test_particles!(
        tracker,
        [(0.25, 0.25, 0.0), (0.5, 0.5, 0.0), (0.75, 0.75, 0.0), (0.3, 0.7, 0.0)],
        [(0.1, 0.0, 0.0), (0.0, 0.1, 0.0), (-0.1, 0.0, 0.0), (0.05, -0.05, 0.0)]
    )
    e_zero = (x, y, z, t) -> (0.0, 0.0, 0.0)

    SUITE["solvers"]["step_test_particles_spline_B"] = @benchmarkable step_test_particles!(
        $tracker, 0.005; E_fn = $e_zero, B_fn = $vfi_B
    )
end


# ==============================================================================
# 4. Explicit full-PIC step & intrinsic field evaluation (Phase 9)
# ==============================================================================
SUITE["explicit"] = BenchmarkGroup(["explicit", "pic", "b0"])

let
    grid = PICGrid(GridConfig(n_cells = (32, 32, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (1.0, 1.0, 1.0)))
    sp_e = SpeciesConfig(
        name = "electrons", charge = -1.0, mass = 1.0, ppc = (2, 2, 1), density = 1.0,
        u_th = (0.05, 0.05, 0.05)
    )
    esim = ExplicitPICSimulation(grid, [sp_e])
    init_particles_maxwellian!(esim.species[1], grid; rng = MersenneTwister(7))
    init_explicit_fields!(esim; B_fn = (x, y, z) -> (0.0, 0.0, 1.0))
    dt = 0.5 * explicit_cfl_dt(esim)
    SUITE["explicit"]["step_explicit_pic"] = @benchmarkable step_explicit_pic!($esim, $dt)

    d = DipoleB0(LingXiaoPIC.SVector(0.0, 0.0, 0.0), LingXiaoPIC.SVector(0.0, 0.0, 1.0))
    C = zeros(8, 8); D = zeros(8, 8); C[2, 1] = 1.0; C[3, 2] = 0.3; D[4, 3] = 0.1
    cr = CrustalB0((0.0, 0.0, 0.0), 1.0, C, D, 1.0)
    SUITE["explicit"]["eval_dipole_b"] = @benchmarkable eval_dipole_b($d, 1.3, -0.7, 0.4)
    SUITE["explicit"]["eval_crustal_b_n8"] = @benchmarkable eval_crustal_b($cr, 1.3, -0.7, 0.4)
end

# ==============================================================================
# 5. Reaction source evaluation (Phase 9)
# ==============================================================================
SUITE["reactions"] = BenchmarkGroup(["reactions", "exosphere", "source"])

let
    us = NormalizedUnits()
    grid = PICGrid(GridConfig(n_cells = (32, 32, 1), prob_lo = (2.0, -1.0, 0.0), prob_hi = (4.0, 1.0, 1.0)))
    sp = SpeciesConfig(name = "ion", charge = 1.0, mass = 1.0, ppc = (2, 2, 1), density = 1.0, u_th = (0.05, 0.05, 0.05))
    hsim = HybridSimulation(grid, [sp])
    init_particles_maxwellian!(hsim.species[1], grid; rng = MersenneTwister(9))
    init_hybrid_fields!(hsim; B_fn = (x, y, z) -> (0.0, 0.0, 1.0))
    exo = exosphere(us; planet_radius = 1.0, components = [NeutralComponent(profile = :exponential, n0 = 1.0, H = 0.5, T = 0.01)])
    rs = ReactionSet(
        us, hsim; exosphere = exo, component_species = [1], photo_rates = [0.01],
        cx_cross_sections = fill(0.1, 1, 1)
    )
    SUITE["reactions"]["set_source"] = @benchmarkable set_source!($rs, $hsim, 0.01)
end

using Test
using Random
using LinearAlgebra
using TimerOutputs
using AMReX
using Krylov
using LingXiaoPIC
using Unitful

include("test_helpers.jl")

function parse_test_args(args::Vector{String})
    filters = String[]
    include_expensive = false
    for a in args
        if a == "--include-expensive" || a == "--all"
            include_expensive = true
        elseif startswith(a, "--test=")
            push!(filters, lowercase(split(a, '='; limit = 2)[2]))
        elseif !startswith(a, "-")
            push!(filters, lowercase(a))
        end
    end
    return filters, include_expensive
end

const TEST_SUITES = [
    ("hygiene_perf", "test_hygiene_perf.jl", ["hygiene", "aqua", "perf", "timer", "interp"]),
    ("grid_operators", "test_grid_operators.jl", ["grid", "operators", "bspline", "esirkepov"]),
    ("singlecell_zerocurrent", "test_singlecell_zerocurrent.jl", ["singlecell", "zerocurrent"]),
    ("freestream_beam", "test_freestream_beam.jl", ["freestream", "langmuir", "beam", "counterstream"]),
    ("whistler_ohm", "test_whistler_ohm.jl", ["whistler", "ohm"]),
    ("dissipation", "test_dissipation.jl", ["dissipation", "hybrid_upwind", "upwind", "hyper_resistivity"]),
    ("pcai_shock_recon", "test_pcai_shock_recon.jl", ["pcai", "shock", "reconnection"]),
    ("bc", "test_bc.jl", ["bc", "bc_reflecting", "bc_absorb", "bc_outflow", "bc_inflow", "bc_wave"]),
    ("discontinuity", "test_discontinuity.jl", ["discontinuity", "bc_discontinuity", "td", "rd", "hfa"]),
    ("body", "test_body.jl", ["body", "body_rarefaction"]),
    ("body_arbitrary", "test_body_arbitrary.jl", ["body", "body_arbitrary", "mesh", "csg"]),
    ("body_tier1", "test_body_tier1.jl", ["body_tier1", "sheath", "reservoir"]),
    ("body_tier2", "test_body_tier2.jl", ["body_tier2", "collar", "relsim", "checkerboard", "subcycle", "pair_bc"]),
    ("amr_splitmerge", "test_amr_splitmerge.jl", ["amr", "constantppv", "amr_equilibrium", "wave_amr_3d", "splitmerge"]),
    ("amr_implicit_mars", "test_amr_implicit_mars.jl", ["amr", "amr_implicit_mars", "composite", "single_solve", "mars"]),
    ("particle_tracker", "test_particle_tracker.jl", ["tracker", "particle_tracker", "boris"]),
    ("units", "test_units.jl", ["units", "unitful", "normalization"]),
    ("intrinsic_field", "test_intrinsic_field.jl", ["intrinsic_field", "b0", "dipole", "crustal"]),
    ("explicit_lightwave", "test_explicit_lightwave.jl", ["explicit", "lightwave", "explicit_langmuir"]),
    ("reactions", "test_reactions.jl", ["reactions", "exosphere", "ionosphereemission", "chemistry", "cx"]),
    ("initial_conditions", "test_initial_conditions.jl", ["initial_conditions", "ic", "gem", "fadeev", "forcefree", "waveic", "tophat", "beamic"]),
    ("external_coil", "test_external_coil.jl", ["coil", "external_coil", "toroidal"]),
    ("io_restart", "test_io_restart.jl", ["io", "io_restart", "restart", "plotfile", "idl"]),
    ("solver_physics", "test_solver_physics.jl", ["solver_physics", "electron_pressure", "divb", "precond"]),
    ("space_weather", "test_space_weather.jl", ["space_weather", "ionosphere", "exosphere"]),
    ("phase3_m3d1", "test_phase3_m3d1.jl", ["phase3", "m3d1", "regrid", "vay", "bspline", "diagnostics"]),
    ("phase3_m3d2", "test_phase3_m3d2.jl", ["phase3", "m3d2", "collisions", "coulomb", "mcc", "cpml", "silver_muller", "bilu", "mlmg"]),
]

function should_run_suite(name::String, aliases::Vector{String}, filters::Vector{String})
    isempty(filters) && return true
    candidates = vcat([lowercase(name)], aliases)
    return any(f -> any(c -> occursin(f, c), candidates), filters)
end

const (TEST_FILTERS, INCLUDE_EXPENSIVE) = parse_test_args(ARGS)

try
    @testset "LingXiaoPIC.jl Modular & Ported Physics Test Suite" begin
        for (suite_name, filename, aliases) in TEST_SUITES
            if should_run_suite(suite_name, aliases, TEST_FILTERS)
                if suite_name != "hygiene_perf" && !AMReX.amrex_initialized()
                    AMReX.amrex_init(false)
                end
                include(filename)
            end
        end
    end
finally
    GC.gc()
    if AMReX.amrex_initialized()
        AMReX.amrex_finalize()
    end
end

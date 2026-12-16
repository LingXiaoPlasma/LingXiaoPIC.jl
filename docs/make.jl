using Documenter
using DocumenterVitepress
using Literate
using AMReX
using LingXiaoPIC

!AMReX.amrex_initialized() && AMReX.amrex_init(false)

const EXAMPLES_DIR = joinpath(@__DIR__, "..", "examples")
const EXAMPLES_OUT = joinpath(@__DIR__, "src", "examples")
mkpath(EXAMPLES_OUT)

const DEMO_SCRIPTS = [
    "waves_dispersion.jl",
    "gem_reconnection.jl",
    "instabilities_shocks.jl",
    "planetary_interaction.jl",
    "amr_test_particles.jl",
    "iaw_landau_damping.jl",
    "pcai_instability.jl",
    "hfa_beam_td.jl",
    "hfa_planar_shock.jl",
]

for script in DEMO_SCRIPTS
    Literate.markdown(
        joinpath(EXAMPLES_DIR, script),
        EXAMPLES_OUT;
        documenter = true,
        credit = false,
    )
end

DocMeta.setdocmeta!(LingXiaoPIC, :DocTestSetup, :(using AMReX, LingXiaoPIC); recursive = true)

try
    makedocs(;
        modules = [LingXiaoPIC],
        authors = "Hongyang Zhou <hyzhou@umich.edu>",
        repo = Remotes.GitHub("LingXiaoPlasma", "LingXiaoPIC.jl"),
        sitename = "LingXiaoPIC.jl",
        format = DocumenterVitepress.MarkdownVitepress(
            repo = "github.com/LingXiaoPlasma/LingXiaoPIC.jl",
            devbranch = "main",
            devurl = "dev",
            build_vitepress = get(ENV, "BUILD_VITEPRESS", "true") == "true",
        ),
        pages = [
            "Home" => "index.md",
            "User Guide" => [
                "Getting Started" => "getting_started.md",
                "Units & Physical Inputs" => "units.md",
                "Grid, Staggered Operators & BCs" => "grid_operators_bc.md",
            ],
            "Examples & Demos" => [
                "Waves & Dispersion" => "examples/waves_dispersion.md",
                "GEM Magnetic Reconnection" => "examples/gem_reconnection.md",
                "Kinetic Instabilities & Shocks" => "examples/instabilities_shocks.md",
                "Planetary Magnetosphere & Exosphere" => "examples/planetary_interaction.md",
                "Multi-Level AMR & Test Particles" => "examples/amr_test_particles.md",
                "Ion Acoustic Wave & Landau Damping" => "examples/iaw_landau_damping.md",
                "Proton Cyclotron Anisotropy (PCAI)" => "examples/pcai_instability.md",
                "Hot Flow Anomaly (Beam + TD)" => "examples/hfa_beam_td.md",
                "Hot Flow Anomaly (Planar Shock + TD)" => "examples/hfa_planar_shock.md",
            ],
            "Physics & Solvers" => [
                "Hybrid-PIC Solver" => "hybrid_pic.md",
                "Semi-Implicit Full-PIC Solver" => "implicit_pic.md",
                "Explicit Full-PIC Solver" => "explicit_pic.md",
                "Intrinsic & External Magnetic Fields" => "intrinsic_field.md",
                "Preset Initial Conditions" => "initial_conditions.md",
                "Reactions, Exosphere & Sources" => "reactions_sources.md",
                "Multi-Level AMR & Particle Resampling" => "amr_split_merge.md",
                "I/O, Restart, Diagnostics & Test Particles" => "diagnostics_postproc.md",
            ],
            "Performance & Benchmarks" => "performance_benchmarks.md",
            "API Reference" => "api.md",
        ],
        checkdocs = :none,
        warnonly = true,
    )

    DocumenterVitepress.deploydocs(;
        repo = "github.com/LingXiaoPlasma/LingXiaoPIC.jl",
        target = joinpath(@__DIR__, "build"),
        branch = "gh-pages",
        devbranch = "main",
        push_preview = true,
    )
finally
    GC.gc()
    if AMReX.amrex_initialized()
        AMReX.amrex_finalize()
    end
end

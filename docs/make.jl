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
    "01_waves_dispersion.jl",
    "02_gem_reconnection.jl",
    "03_instabilities_shocks.jl",
    "04_planetary_interaction.jl",
    "05_amr_test_particles.jl",
    "06_iaw_landau_damping.jl",
    "07_pcai_instability.jl",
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
        repo = Remotes.GitHub("henry2004y", "LingXiaoPIC.jl"),
        sitename = "LingXiaoPIC.jl",
        format = DocumenterVitepress.MarkdownVitepress(
            repo = "github.com/henry2004y/LingXiaoPIC.jl",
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
                "Waves & Dispersion" => "examples/01_waves_dispersion.md",
                "GEM Magnetic Reconnection" => "examples/02_gem_reconnection.md",
                "Kinetic Instabilities & Shocks" => "examples/03_instabilities_shocks.md",
                "Planetary Magnetosphere & Exosphere" => "examples/04_planetary_interaction.md",
                "Multi-Level AMR & Test Particles" => "examples/05_amr_test_particles.md",
                "Ion Acoustic Wave & Landau Damping" => "examples/06_iaw_landau_damping.md",
                "Proton Cyclotron Anisotropy (PCAI)" => "examples/07_pcai_instability.md",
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
            "API Reference" => "api.md",
        ],
        checkdocs = :none,
        warnonly = true,
    )

    DocumenterVitepress.deploydocs(;
        repo = "github.com/henry2004y/LingXiaoPIC.jl",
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

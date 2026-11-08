using Documenter
using DocumenterVitepress
using AMReX
using FLEKS

DocMeta.setdocmeta!(FLEKS, :DocTestSetup, :(using AMReX, FLEKS); recursive=true)

makedocs(;
    modules = [FLEKS],
    authors = "Hongyang Zhou <hyzhou@umich.edu>",
    repo = Remotes.GitHub("henry2004y", "FLEKS.jl"),
    sitename = "FLEKS.jl",
    format = DocumenterVitepress.MarkdownVitepress(
        repo = "github.com/henry2004y/FLEKS.jl",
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
        "Physics & Solvers" => [
            "Hybrid-PIC Solver" => "hybrid_pic.md",
            "Semi-Implicit Full-PIC Solver" => "implicit_pic.md",
            "Explicit Full-PIC Solver" => "explicit_pic.md",
            "Intrinsic Magnetic Field" => "intrinsic_field.md",
            "Preset Initial Conditions" => "initial_conditions.md",
            "Reactions, Exosphere & Sources" => "reactions_sources.md",
            "Multi-Level AMR & Particle Resampling" => "amr_split_merge.md",
            "Diagnostics, Test Particles & Interpolation" => "diagnostics_postproc.md",
        ],
        "API Reference" => "api.md",
    ],
    checkdocs = :none,
    warnonly = true,
)

DocumenterVitepress.deploydocs(;
    repo = "github.com/henry2004y/FLEKS.jl",
    target = joinpath(@__DIR__, "build"),
    branch = "gh-pages",
    devbranch = "main",
    push_preview = true,
)


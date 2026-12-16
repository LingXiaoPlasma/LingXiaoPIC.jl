See [README.md](./README.md) for the package overview, [docs/src/api.md](./docs/src/api.md) for the public API, [docs/src/getting_started.md](./docs/src/getting_started.md) for setup, and [docs/src/hybrid_pic.md](./docs/src/hybrid_pic.md), [docs/src/implicit_pic.md](./docs/src/implicit_pic.md), and [docs/src/explicit_pic.md](./docs/src/explicit_pic.md) for solver details.

# Code, invariants, and commits
- Format Julia code with [Runic.jl](https://github.com/fredrikekre/Runic.jl) (92-char limit; checked by [`.github/workflows/CI.yml`](./.github/workflows/CI.yml)).
- Avoid `Any` in function signatures, use an explicit `;` before keyword arguments in calls, and prefer explicit imports (`using Pkg: sym`) in `src/`.
- Preserve `@inferred` type stability and `0 B` steady-state heap allocations on particle push, moment/Esirkepov deposition, Ohm's law, field BC, and test-particle hot paths (verified in [test/test_hygiene_perf.jl](./test/test_hygiene_perf.jl)).
- Keep `PICGrid` status bitmasks (`LingXiaoBase.Bit`) and `AMReX.AmrCore` ownership compatible with `LingXiaoFluid` and `LingXiaoCoupling`; delegate neutral exosphere models to `Exosphere` and geometry/status masks to `LingXiaoBase`.
- Wrap AMReX runs cleanly with `AMReX.amrex_init`, `GC.gc()`, and `AMReX.amrex_finalize()`, and keep `@compile_workload` in [src/LingXiaoPIC.jl](./src/LingXiaoPIC.jl) and [docs/src/api.md](./docs/src/api.md) in sync with API changes.
- Document every exported symbol; add internal comments or docstrings only when behavior is not obvious from names and types.
- Commit titles follow `<type>: brief summary` (e.g., `feat:`, `fix:`, `perf:`, `refactor:`, `docs:`); link external issues/PRs as `owner/repo#123`.
- Respect manual user edits to code you wrote; explain concerns and ask before reintroducing modified or deleted code.

# Dependencies and environments
- Never edit `Manifest.toml` manually. Manage dependencies with `Pkg.add` and `Pkg.rm`; edit [Project.toml](./Project.toml) directly only for `[compat]` (keep `run_hygiene_checks` passing; minimum supported Julia version is `1.13`).
- [docs/Project.toml](./docs/Project.toml) wires the root package via `[sources]`. Keep test-only packages (`Test`, `LingXiaoTest`) in `[extras]`/`[targets]`.

# Testing, docs, and benchmarks
- Full single-rank test suite (hygiene/perf + 18 modular physics suites): `julia --project=. -e 'using Pkg; Pkg.test()'`
- Targeted suites via `test_args` (e.g., `hygiene`, `whistler`, `bc`, `body`, `amr`, `reactions`, or `--include-expensive`): `julia --project=. -e 'using Pkg; Pkg.test(; test_args=["hygiene", "whistler"])'`
- 2-rank MPI test suite ([test/test_mpi.jl](./test/test_mpi.jl), matching [`.github/workflows/mpi.yml`](./.github/workflows/mpi.yml)):
  `julia --project=. -e 'using AMReX; mpi = getfield(AMReX.jlamrex_jll, Symbol(AMReX.jlamrex_jll.MPIPreferences.binary)); run(`$(mpi.mpiexec()) -n 2 env -u LD_LIBRARY_PATH $(Base.julia_cmd()) --project=. test/test_mpi.jl`)'`
- Docs build (processes Literate demos in `examples/`; set `BUILD_VITEPRESS=false` to skip VitePress): `julia --project=docs -e 'using Pkg; Pkg.instantiate()'` then `julia --project=docs docs/make.jl`.
- Benchmarks ([benchmark/benchmarks.jl](./benchmark/benchmarks.jl)): `benchpkg LingXiaoPIC --rev=main,dirty` (`AirspeedVelocity.jl`).
- FLEKS CPU timing & memory comparison baselines ([docs/src/performance_benchmarks.md](./docs/src/performance_benchmarks.md), [benchmark/fleks_comparison/REPORT.md](./benchmark/fleks_comparison/REPORT.md), [benchmark/fleks_comparison/MEMORY_REPORT.md](./benchmark/fleks_comparison/MEMORY_REPORT.md)): reproduce via `python3 benchmark/fleks_comparison/run_campaign.py` and `python3 benchmark/fleks_comparison/run_memory_campaign.py`.

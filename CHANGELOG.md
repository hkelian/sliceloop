# Changelog

The releases of `sliceloop`, newest first.
Versions follow [semantic versioning](https://semver.org).

## 1.0.0 (2026-12-22)

First public release.

- The outer loop: it imposes sampled semidefinite constraints at a growing active set of grid points, checks every other point at high precision on arb balls (python-flint), adds the most negative point of each violated region, and prunes points that stay inert.
- Two inner solvers, scone (the default) and SDPB, run as programs; others can be plugged in from Python through `InnerSolver`.
- The input format: constant and sampled blocks in JSON, with numbers as exact decimal strings, and writers for it in Python and in Wolfram Language.
- Seeding a run from an earlier one, and options for ladders of problems: seed checks at a given or extrapolated solution, transfer of the active set to new blocks, seed thinning, filling short violated regions.
- Outputs: `solution.json`, `binding_points.json` (a seed for the next run) and the last inner problem; the exit status follows the outcome.
- Library use: `solve` with `DriverOptions`, `load_problem_workers`, `load_solution` and `load_seed`.
- Three examples (toy, Fejér, Bessel), and a benchmark on an S-matrix bootstrap problem ([docs/benchmark.md](docs/benchmark.md)).

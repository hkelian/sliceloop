# Changelog

The releases of `sliceloop`, newest first.
Versions follow [semantic versioning](https://semver.org).

## 1.0.1 (2026-12-23)

Documentation and citation only; the code is that of 1.0.0.

- The paper SLICE was initially built for has its arXiv number, now in the README and the benchmark page: E. Armanini, A. Guerrieri and K. Häring, *Tracking String Theory across Dimensions*, [arXiv:2612.37743](https://arxiv.org/abs/2612.37743).
- The Zenodo DOI of all versions, [10.5281/zenodo.25531268](https://doi.org/10.5281/zenodo.25531268), in the README (a badge and *How to cite*) and in `CITATION.cff`, so that *Cite this repository* gives it.

## 1.0.0 (2026-12-22)

First public release.

- The outer loop: it imposes sampled semidefinite constraints at a growing active set of grid points, checks every other point at high precision on arb balls (python-flint), adds the most negative point of each violated region, and prunes points that stay inert.
- Two inner solvers, scone (the default) and SDPB, run as programs; others can be plugged in from Python through `InnerSolver`.
- The input format: constant and sampled blocks in JSON, with numbers as exact decimal strings, and writers for it in Python and in Wolfram Language.
- Seeding a run from an earlier one, and options for ladders of problems: seed checks at a given or extrapolated solution, transfer of the active set to new blocks, seed thinning, filling short violated regions.
- Outputs: `solution.json`, `binding_points.json` (a seed for the next run) and the last inner problem; the exit status follows the outcome.
- Library use: `solve` with `DriverOptions`, `load_problem_workers`, `load_solution` and `load_seed`.
- Three examples (toy, Fejér, Bessel), and a benchmark on an S-matrix bootstrap problem ([docs/benchmark.md](docs/benchmark.md)).

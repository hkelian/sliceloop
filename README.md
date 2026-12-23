# SLICE — Sampled Lazy Iterative Constraint Enforcement

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25531268.svg)](https://doi.org/10.5281/zenodo.25531268)

SLICE (the Python package `sliceloop`) solves semidefinite programs whose matrix constraints must hold at every point of a fine grid, as when a constraint over a continuous range is known only through its values at chosen points.
It imposes the constraints at a small, growing set of points, solves that small problem with an inner solver ([scone](https://github.com/andreaguerr/scone) by default, or [SDPB](https://github.com/davidsd/sdpb)), checks every other grid point at high precision on interval balls, adds the most violated ones, and repeats until no grid point is violated: the result is the optimum of the whole grid, found without ever solving it.

## When to use it

Use it when the matrices of your constraints $F_j(x) = \sum_n z_n M_j^n(x) \succeq 0$ are **not polynomials** in $x$, but values on a grid you chose, and the problem with every grid point imposed is too large or too slow to solve.
SLICE:

- starts from a small active set of grid points (you say which),
- solves the problem with only those points imposed,
- evaluates $F_j$ at every other grid point at `--precision` bits, on interval balls (python-flint's arb),
- adds the most negative point (the **tip**) of each violated region,
- drops imposed points that have stayed slack,
- repeats until a check finds no violated point: the grid is then certified.

A run's active set can seed the next run on a neighbouring problem: along the benchmark's ladder this cuts the outer iterations from 11–13 to 3–7 ([benchmark](docs/benchmark.md)).

SLICE was built for S-matrix bootstrap problems, whose constraints are computed numerically at chosen points, but nothing in it is specific to them.

## Install

- An inner solver, one of:
  - [scone](https://github.com/andreaguerr/scone) 0.1.0 or later, the default: the program `scone`, on `PATH` or named with `--solver-bin`.
  - [SDPB](https://github.com/davidsd/sdpb) 3, with `--solver sdpb`: the programs `sdpb` and `pmp2sdp`, and `mpirun` for a parallel solve, on `PATH` or named with `--solver-bin`, `--pmp2sdp-bin` and `--mpirun-bin`.
- Python 3.10 or later.

```sh
pip install -e /path/to/sliceloop             # python-flint comes with it
```

This installs the command `sliceloop` (also `python -m sliceloop`) and the package `sliceloop`.

## Quick start

[examples/toy/](examples/toy/) is a small problem, $f_1 = 1 + x^4$, $f_2 = x^2 + x^4/12$, with one sampled block of 20 grid points.
Its generator needs mpmath (`pip install mpmath`, or the `dev` extra):

```sh
cd examples/toy
python3 make_problem.py                          # writes problem/
sliceloop problem --work-dir work --precision 200 \
    --duality-gap 1e-30 --k-add-per-block 3      # add --solver sdpb for sdpb
```

Expected, with either solver: 3 outer iterations, and an optimum of 1.84028… in `work/solution.json` (the value at the grid point closest to the true optimum at $x \approx 1.0425$).

Two examples beyond polynomials, each with its README: [examples/fejer/](examples/fejer/), Fejér's cosine problem, whose exact answer a run can be checked against, and [examples/bessel/](examples/bessel/), a positivity problem on Bessel functions $J_0(kx)$.

## Documentation

- [How it works](docs/how-it-works.md): the outer loop, the check, what a result certifies, block rescaling, pruning, seeding, the limits.
- [Input format](docs/input-format.md): `problem.json`, the block files, several studies on one set of blocks, the Python and Mathematica writers.
- [Options](docs/options.md): every option, what it allows and why, its default.
- [Inner solvers](docs/solvers.md): scone and SDPB, MPI, containers.
- [Output](docs/output.md): the work folder, `solution.json`, `binding_points.json`, `block_scaling.json`.
- [Library use](docs/library.md): calling SLICE from Python; a schedule of duality gaps.
- [Benchmark](docs/benchmark.md): SLICE against imposing the whole grid at once, on a real S-matrix bootstrap problem taken from E. Armanini, A. Guerrieri and K. Häring, *Tracking String Theory across Dimensions*, [arXiv:2612.37743](https://arxiv.org/abs/2612.37743).
- [Tests](docs/testing.md): how to run them and what each checks.

## Used in

- E. Armanini, A. Guerrieri and K. Häring, *Tracking String Theory across Dimensions*, [arXiv:2612.37743](https://arxiv.org/abs/2612.37743) (2026).

## How to cite

If SLICE helps your work, please cite the version you used: [CITATION.cff](CITATION.cff) holds the reference, and GitHub's *Cite this repository* gives it as APA or BibTeX.
Every release is archived on Zenodo with its own DOI; [10.5281/zenodo.25531268](https://doi.org/10.5281/zenodo.25531268) names all of them and leads to the latest.

## Acknowledgements

SLICE builds on [scone](https://github.com/andreaguerr/scone), [SDPB](https://github.com/davidsd/sdpb) and [python-flint](https://github.com/flintlib/python-flint) ([FLINT](https://flintlib.org)'s arb balls).
Its outer loop is inspired by SDPB's [`outer_limits`](https://github.com/davidsd/sdpb/blob/master/docs/Outer_Limits_Usage.md), which imposes positivity at a growing set of points, adding them where the functional fails, for polynomial problems; SLICE takes that loop to constraints known only on a grid.

Thanks to Elisabetta Armanini, Andrea Guerrieri and Sebastiano Bocchia for testing early versions and for discussions.

SLICE's idea, design and direction are the author's.
Its code, tests and documentation were partially written with Claude (Anthropic), under the author's direction.

## License

MIT; see [LICENSE](LICENSE).

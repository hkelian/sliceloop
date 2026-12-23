# Benchmark

On a real problem, SLICE gives the same optimum as solving the whole grid at once, to the duality gap, at every size tried.

## The problem

The problem comes from E. Armanini, A. Guerrieri and K. Häring, *Tracking String Theory across Dimensions* ([arXiv:2612.37743](https://arxiv.org/abs/2612.37743)): the minimum-α problem of the S-matrix bootstrap of maximal supergravity in d = 11, with N = 26, at 16 cut-offs L = 50, 60, …, 200.
It has 355 variables; its sampled blocks are mostly 2×2, of 1000 grid points each; a larger cut-off adds blocks, up to 102 000 constraints at L = 200.
Every block has the same grid, Chebyshev points of the angle $\varphi = 2\arctan\sqrt{s}$: $s_k = \tan^2(\varphi_k/2)$ with $\varphi_k = \frac{\pi}{2}\left(1 - \cos\frac{\pi k}{1001}\right)$, $k = 1, \dots, 1000$, from $s \approx 1.5 \times 10^{-11}$ to $6.7 \times 10^{10}$.

## Three ways to solve it

- **Full grid:** every grid point of every block imposed at once, and one scone solve.
- **SLICE, cold start:** each size from scratch, with the default options.
  Every block starts from the points its block file lists, evenly spaced: every 40th grid point and the last (26 points), or for two of the blocks every 20th and the last (51).
- **SLICE, ladder:** L = 50 cold, then each size seeded from the one before.
  The seed is the previous size's `binding_points.json`.
  The blocks new at this size start from the points of the block added last at the previous size (`--seed-fallback transfer --transfer-from`).
  The grid is first checked at the previous size's solution and at its extrapolation from the two sizes before (`--seed-check-at`, `--seed-check-extrapolate`), with `--fill-negative-regions 20` (see [options.md](options.md), *Seeding and ladders*).

Every run uses scone 0.1.0 at 256 bits, on 24 cores of a genoa node of Snellius (shared nodes).
Core-hours are the wall time times the cores Slurm bills, which counts memory as cores: from L = 90 on, the full grid needs more memory than 24 cores' share and is billed 48.
The SLICE runs use this release's code; the full-grid and coarse-grid runs were made four days earlier, with an earlier version.

## Cost comparison

![Wall time and core-hours per size, and summed over the sizes](figures/benchmark_cost.png)

| | per size | all 16 sizes | outer iterations |
|---|---|---|---|
| SLICE, ladder | 225–359 s, 1.5–2.4 core-hours | 4 495 s, 30 core-hours | 3–7 (L = 50: 13) |
| SLICE, cold start | 303–596 s, 2.0–4.0 core-hours | 7 601 s, 51 core-hours | 11–13 |
| Full grid | 331–1 238 s, 2.2–16.5 core-hours | 11 961 s, 149 core-hours | one solve |

At L = 50 a cold SLICE run costs as much as the full grid.
The full grid's cost grows with the grid, while SLICE's solves stay small: at L = 200 a cold run ends with 1 666 active points of the 102 000 (*Results*, below), and costs a quarter of the full grid's core-hours.
Seeding roughly halves the cost of each larger size again.

The full grid's jump at L = 120 and 130 is not noise: a rerun took the same path to the iteration and gave the same optimum.
scone's first, double-double stage stalls on these two problems and hands over to its slower multiprecision stage; SLICE's smaller solves show no such jump.

## Results

SLICE's optimum, cold or along the ladder, is the full grid's to within 8 × 10⁻¹⁶ at every size (duality gap 10⁻¹⁵).

<img src="figures/benchmark_binding.png" alt="Where SLICE's solution binds at L = 200, grid point against block" width="600">

Few grid points carry the solution.
A point binds when its slack's relative smallest eigenvalue is at most 10⁻³, the rule of `binding_points.json` (`--binding-tol`).
A cold run binds at 730 of the 27 000 grid points at L = 50 (2.7 %) and at 1 614 of 102 000 at L = 200 (1.6 %, the figure: one row per block, spin J = 0, 2, …, 200 and the block labelled sky); the ladder's runs at 867–2 532.
Every one of these points but one (the sky block's first point at L = 200) also binds in the full grid's solution.

The coarser grid used in [arXiv:2212.00151](https://arxiv.org/abs/2212.00151) imposes 326 of the 1000 points of every block (every fourth, and the last 101) in one solve.
Its optimum lies 1.3–3.6 × 10⁻⁴ above the full grid's, and the check finds 185–406 violated regions on the full grid at every size: its bound is not valid on the grid.

## Pruning and precision

Without in-run pruning (`--no-in-run-prune`), 73–80 % of a cold run's final active points are inert at the optimum (L = 50, 120 and 200).
With it, the default, 1–6 % are ([how-it-works.md](how-it-works.md), *In-run pruning*).
The inert points cost time, increasingly so at large L: the same cold runs took 366, 544 and 1103 s without pruning, against 287, 459 and 570 s with it (+28 %, +19 % and +94 %; these runs, made two days before the others on this page, vary by about 10 % between repeats).

256 bits is the lowest precision at which scone certifies every solve on this problem, for SLICE and the full grid alike; at 192 bits the first solve of every run fails.
More bits give the same optima for more time: at 512 bits the full grid took 45 % longer.

These benchmarks were performed on the Dutch national e-infrastructure (Snellius) with the support of the SURF Cooperative.

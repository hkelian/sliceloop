# How SLICE works

## The problem

SLICE solves the semidefinite program

$$
\begin{aligned}
\text{maximize}\quad & b \cdot z \\
\text{subject to}\quad & \nu \cdot z = 1, \\
& F_j(x) = \sum_{n=0}^{N} z_n M_j^n(x) \succeq 0 \quad \forall x \in X,
\end{aligned}
$$

over $z = (z_0, \dots, z_N)$, with $b$ the `objective` and $\nu$ the `normalization` of `problem.json`.
If the $M_j^n(x)$ were polynomials in $x$, positivity on all of $X$ could be imposed exactly, as [SDPB](https://github.com/davidsd/sdpb) does for polynomial matrix programs.
Here they can be general functions, often known only through a numerical evaluation (an integral, a special function), so the problem is discretized: $X$ is replaced by a grid $\lbrace x_k \rbrace$ you choose, and $F_j(x_k) \succeq 0$ is imposed at its points.
The normalization fixes the scale of $z$; the solvers eliminate one component of $z$ through it and work with $N$ free variables $y$, which is why the output has both.
The file format is in [input-format.md](input-format.md).

Imposing every grid point of every block gives one very large SDP, most of whose constraints are slack at the optimum.
SLICE imposes a small subset and grows it only where it is needed.

## The outer loop

Each outer iteration:

1. **Solve** the SDP with the constant blocks and the **active** grid points only (a small problem), with the inner solver (scone or SDPB, [solvers.md](solvers.md)).
   Every inner solve starts cold: the interior-point iterate is not reused, only the choice of points (*Limits and possible extensions*, below).
2. **Check** every inactive grid point of every block at the new $z$: compute $\lambda_{\min}(F_j(x_k))$ at `--precision` bits on interval balls (python-flint's arb).
   A point is violated when $\lambda_{\min}$ is below $-$`tol_tip`.
3. **Add tips.** The violated points of a block form runs of consecutive grid indices; each run contributes its most negative point, its **tip**, up to `--k-add-per-block` runs per block (the most negative first).
4. **Prune** active points that have stayed slack for several iterations (*In-run pruning* below).
5. **Stop** when a check finds no violated point on the whole grid: the active set then certifies the grid, and the last solve's objective is the result.

```mermaid
flowchart LR
    S["Solve with the active points"] --> C["Check every inactive grid point"]
    C -->|violated points| A["Add each violated run's tip"]
    A --> P["Prune inert active points"]
    P --> S
    C -->|no violated point| E(["Stop: the grid is certified"])
```

A run starts from each block's `initial_active` points (in the block file), a per-study `initial_active_override`, or a seed from an earlier run (*Seeding* below).

The figure shows a run of the Bessel example ([examples/bessel/](../examples/bessel/)), which maximizes $z_1$ subject to $1 + \sum_{k=1}^{4} z_k J_0(kx) \ge 0$ on 2000 grid points of $[0, 40]$, from 17 spread points.
Each panel is one outer iteration: $F(x)$ at that iteration's $z$, the points imposed in its solve (filled), the tips its check adds (red circles), the points pruned after it (crosses).
The first solves overshoot and $F(x)$ dips below zero all along the interval; each check adds the tip of every dip, and after three iterations the solution has settled near its two contacts, at $x \approx 3.9$ and $5.0$.
The last six iterations close the dips there, and the run ends when the check finds no violated point.

![The outer iterations of the Bessel example](../examples/bessel/iterations.png)

### Loading and checking the grid

At load every number is read once, to the nearest `--precision`-bit value, as an arb ball, with the block rescaling applied; the checks reuse these arrays.
The sampled blocks are loaded by up to `--procs` worker processes, which keep their blocks for the whole run and check them, so the check runs on up to `--procs` cores.

For a block of size $R \geq 2$ the check first tries to prove $F_j(x_k)$ positive definite: it computes the leading principal minors on balls, and if every one lies above zero, Sylvester's criterion gives the proof.
This settles most points at late iterations without an eigenvalue computation; where it fails, the check computes the smallest eigenvalue (in closed form up to $2 \times 2$, with flint's eigenvalue routine above) and compares it with the tolerance.

## What a result certifies

On an optimal run, the last solve's dual objective is a lower bound and its primal objective an upper bound on the optimum of the imposed problem (the active points, rescaled and rounded to `--precision` bits), under the inner solver's numerical certificate.
The imposed problem is a relaxation of the grid problem, so `primal_objective` bounds the grid optimum from above; the final check passed on every grid point (allowing $\lambda_{\min}$ down to $-$`tol_tip`), so `dual_objective` bounds it from below.

**Nothing is said between grid points.** Violations between two grid points are invisible, so choosing a grid dense enough is up to the user (*Limits and possible extensions* below).
Fejér's problem ([examples/fejer/](../examples/fejer/)) has an exact answer to compare with, $\sqrt3 = 1.7320508\ldots$ at $K = 4$:

| grid points | SLICE | above $\sqrt3$ |
|---|---|---|
| 100 | 1.7322689 | 2.2 × 10⁻⁴ |
| 1000 | 1.7320529 | 2.1 × 10⁻⁶ |
| 10000 | 1.73205083 | 2.1 × 10⁻⁸ |

The excess falls as the square of the spacing: at the optimum the constraint touches zero, generally between two grid points.

## Block rescaling

Rescaling (on by default) is what lets a run use a modest `--precision`.
The entries of one block can span many orders of magnitude: near the edge of a region, a grid point's coefficients can sit far below the block's largest entries.
The inner solver's starting point and stopping thresholds are absolute, so without rescaling these points need many more bits before the solver can handle them at all.
Without it, the tip rule is relative to the block's largest entry and can miss a violation at such a point, so the run can end on a bound the grid does not satisfy.
Rescaled, every diagonal entry is of order one, the solver and the tip rule see these points like any others, and fewer bits suffice.
This rescaling follows the idea of [arXiv:2609.09282](https://arxiv.org/abs/2609.09282), App. D.

At load each block pencil, that is each constant block and each grid point of each sampled block, gets its own diagonal matrix $D$, the same for every $n$, and is replaced by the exact congruence

$$\tilde M^n = D M^n D,\qquad D=\mathrm{diag}(2^{-e_a/2}),\qquad
e_a = 2\mathrm{round}\big(\tfrac12\log_2 \max_{n\ge0}|M^n_{aa}|\big),$$

so every diagonal coefficient's largest absolute value lands in $[\tfrac12, 2)$ (power-of-two shifts, exact at any precision).
As $D$ is the same for every $n$, the constraint transforms as a whole, $\tilde F_j(x_k) = D F_j(x_k) D$, and as $D$ is invertible, $\tilde F_j(x_k) \succeq 0$ exactly when $F_j(x_k) \succeq 0$.
The feasible set, the objective and the interior-point central path are unchanged in exact arithmetic; what changes is what the solver's start point and its absolute error thresholds see.

What it means for what you read back:

- `z` and `y` in `solution.json` keep their meaning (the congruence acts on the constraint matrices, not on the variables).
- The tip tolerance `--tol-tip` is absolute in rescaled coordinates.
- The slack of each solve, the residuals in `solution.json`, and the slack tests of pruning and seeding are in rescaled coordinates.
  The relative slack $\lambda_{\min}/\max$ they use is not invariant under the congruence, so `--prune-tol` and `--binding-tol` are set for these coordinates.
- `block_scaling.json` in the work folder records every block's exponents (per grid point for sampled blocks), so a block value can be un-scaled with $C = D^{-1}\tilde C D^{-1}$.
  SLICE itself never un-scales.
- The load prints one summary line (per-block lines with `-v`); a diagonal outside $[\tfrac12, 2)$ is an error, an off-diagonal entry above $10^4$ only a warning.

`--no-block-rescale` turns it off (a relative tip rule, unscaled slacks), for comparison runs.

## In-run pruning

At the optimum, complementary slackness splits the active points into **binding** ones (the smallest eigenvalue of the slack $\approx 0$; they pin the optimum) and **slack** ones (well above 0; imposed but inert).
An inert point added early rides along in every later solve: on the benchmark problem ([benchmark.md](benchmark.md)), cold runs without pruning end with 73–80 % of their active points inert, against 1–6 % with pruning.
Pruning (on by default) drops them during the run, from the slack each solve returns:

- Each outer iteration, an active point whose relative slack eigenvalue is above `--prune-tol` (default `1e-4`) extends its **inert streak**; a binding point resets it.
- A point inert for `--prune-patience` consecutive iterations (default 3) is dropped, but only on an iteration that adds tips, never on the last one.
- New tips (no streak yet) and binding points are never dropped.

**The result is unchanged.** The loop ends only when the check finds no violation on the whole grid, and the final iteration never prunes, so the final active set certifies the grid as it would without pruning.
If a needed point is dropped, the next solve moves, the check finds it again, and it is re-added and then kept for good: each point is pruned at most once, so the loop cannot cycle.
Pruning changes the path (the size of the solves, perhaps the number of iterations), not the answer, up to the duality gap and the tip tolerance, as between any two solver runs.

In the figure under *The outer loop*, iterations 2 to 5 drop the points imposed early across the interval (crosses), once the solution no longer leans on them, and the run ends with 9 points, all at the two contacts.

The counts are in the `[iter …] … pruned=[…]` log line and in `history[].pruned_per_sampled_block`.
Its cost, about one small eigendecomposition per active point per iteration, is far below the check's.

The relative slack of an active point is computed from its slack matrix $S$, its constraint at the solve's $z$: $S = \tilde F_j(x_k) = \sum_n z_n \tilde M^n_j(x_k)$, in rescaled coordinates.
It is $\lambda_{\min}(S) / \max_{ab} |S_{ab}|$, the smallest eigenvalue measured against the matrix's own largest entry, so that the test does not depend on the scale of $S$.
A $1 \times 1$ slack would always give 1, so it is used as it is when blocks are rescaled (the default), and relative to the block's largest active slack otherwise.

## Seeding from an earlier run

The active set, not the solver's iterate, is what carries over between runs.
A previous run's active set (its `binding_points.json`, or any `solution.json`'s `final_active`) can start a new run on a neighbouring problem (`--initial-active-from`), which cuts the number of outer iterations: on the benchmark problem a cold run takes 11–13 and a run seeded from the next smaller size 3–7 ([benchmark.md](benchmark.md)).
After an optimal run SLICE writes `binding_points.json`: the binding active points only (the same slack test as pruning, with `--binding-tol`), which re-certifies the optimum in one solve; as pruning has already dropped most inert points, it is not much smaller than the final active set (on the benchmark, 1–4 % smaller after a cold run, up to 24 % after a seeded one).
Before the first solve, the grid can also be checked at a given $z$, such as the previous problem's solution or its extrapolation along a ladder of problems (`--seed-check-at`, `--seed-check-extrapolate`): each violated region adds its tip, so the first solve already holds points the seed lacks.
These and the other options for ladders are in [options.md](options.md), *Seeding and ladders*.

## Limits and possible extensions

- **Between grid points.** SLICE checks the grid you give it and nothing else.
  Predicting $F_j$ between grid points, and evaluating it where it may dip, would remove that limit; SDPB's [`outer_limits`](https://github.com/davidsd/sdpb/blob/master/docs/Outer_Limits_Usage.md) does it for polynomials, but for functions known only through a numerical evaluation it is not straightforward.
- **Constraints without a continuum** (not tried).
  SLICE never uses the values of $x$, which only label the grid points, so a large finite family of constraints could be solved with SLICE too: constraints of one matrix size as the points of a block, many $j$ as many blocks.
- **Warm start.** Each inner solve starts cold.
  The problem changes size between iterations, as points are added and pruned, so the previous solution does not fit the new problem as it is: a warm start has to extend it first.
  This was tried with SDPB and did not pay: most of a solve's cost is the descent of its barrier parameter, which a better starting point does not shorten.
  A solver built to resume after constraints are added could change that.
- **Other inner solvers.** SLICE was built for bootstrap problems, around SDPB and scone, but the outer loop talks to its solver through a small interface: from Python, `DriverOptions(solver=...)` takes any object with the methods of `sliceloop.InnerSolver`, which is given the problem SLICE writes (SDPB's JSON format, every entry a constant) and returns the optimum, $z$, $y$ and the slack of the active points.
  The command line offers scone and sdpb.

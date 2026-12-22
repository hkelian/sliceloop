# Options

Every option of the command line: what it allows, why, and its default.
The library takes the same settings as fields of `DriverOptions` ([library.md](library.md)).
The measured gains quoted here come from the benchmark problem described in the [README](../README.md#where-the-numbers-come-from).

```sh
sliceloop <problem_dir or problem_*.json> --work-dir <work_dir> \
    [--solver scone|sdpb] [--precision 512] [--duality-gap 1e-15] [--procs 1] \
    [--solver-bin PROGRAM] [--solver-extra=ARGS ...] [--solver-launch="WORDS"] \
    [-v] [--no-parallel-load] [--max-outer-iterations 50] [--write seed,scaling,pmp,solver] \
    [--initial-active-from FILE] [--seed-fallback empty|defaults|transfer] \
    [--transfer-from LABEL | --transfer-map FILE] [--seed-thin 2] \
    [--seed-check-at FILE ...] [--seed-check-extrapolate FAR NEAR] [--fill-negative-regions 0] \
    [--tol-tip 1e-30] [--k-add-per-block 50] \
    [--no-in-run-prune] [--prune-patience 3] [--prune-tol 1e-4] [--binding-tol 1e-3] \
    [--max-iterations-inner 500] [--no-block-rescale] \
    [--pmp2sdp-bin pmp2sdp] [--mpirun-bin mpirun]      # sdpb only
```

The values shown are the defaults.
`sliceloop --help` lists the options in the same groups.
Options take their full names only: an abbreviation is refused.

**Exit status** follows the run's `status` in `solution.json`: `0` optimal, `3` infeasible (an inner solve proved the problem infeasible), `4` halted (an inner solve ended without converging, or `--max-outer-iterations` was reached; the reported optimum is then the last good iterate, not a bound).
`1` is a crash; `2` a refused command line (an unknown or ill-formed option, options that conflict, a solver program that cannot be run), always before the problem is loaded.

## The run

- `-w, --work-dir DIR` (required): where the run writes `solution.json` and what `--write` keeps ([output.md](output.md)).
- `--solver scone|sdpb` (default `scone`): the inner solver.
  Both take the same path on the problems we tested; scone was three to five times faster ([solvers.md](solvers.md)).
  Each solver's own options are refused with the other.
- `--precision BITS` (default 512): the precision of SLICE's own arithmetic, the grid check and the numbers written for the solver; with scone also its `--prec`, with sdpb also its computing precision, rounded up to whole 64-bit limbs so that the check runs at exactly sdpb's precision.
- `--duality-gap GAP` (default `1e-15`): the gap at which every inner solve stops (sdpb's `--dualityGapThreshold`, scone's `--gap`).
  The result is good to about this gap.
  From Python a schedule of gaps is possible ([library.md](library.md)); on the benchmark it saved at most a few percent.
- `--procs N` (default 1): processes for every parallel part, the workers that load and check the grid and the inner solver's (sdpb: MPI ranks, `1` runs it without `mpirun`; scone: `--threads N`).
- `--max-outer-iterations N` (default 50): a safety limit; the run then ends halted (exit 4), with `solution.json` written.
- `--write ITEMS` (default `seed,scaling,pmp,solver`): what the work folder keeps besides `solution.json` ([output.md](output.md)).
- `-v, --verbose`: streams the inner solver's output (sdpb and pmp2sdp, or scone's report) and prints a line per block at every check (*Verbose output* below).
- `--no-parallel-load`: load and check the grid in this process instead of in `--procs` worker processes.
  Same results, slower; for debugging, or where worker processes cannot be started.

## The check

- `--tol-tip TOL` (default `1e-30`, a decimal string): a grid point is violated when the smallest eigenvalue of its rescaled block is below −TOL.
  The bound is absolute in rescaled coordinates, where the solver's own feasibility thresholds also live, so "violated beyond TOL" means beyond what the solver would have enforced had the point been imposed.
  If you lower the precision and relax sdpb's thresholds (e.g. `1e-20` at 192 bits), relax this the same way.
  Under `--no-block-rescale` the bound is relative to the block's largest entry.
- `--k-add-per-block K` (default 50): the most tips a block adds per outer iteration (the most negative first).
  A small cap costs iterations: on the benchmark 5 took 1.9× the solver time of 50, and 10 took 1.2×; from 25 to 1000 the times were within 8 % of each other, with 50 and 100 slightly ahead.
  No harm from a large cap was seen (peak active set and memory were the same from 25 up).

## Block rescaling

- `--no-block-rescale`: turn off the rescaling of every block at load (on by default).
  Rescaling is what lets a run use a modest `--precision`: without it the benchmark could not be solved at 256 bits, and at 512 bits the runs ended with a bound slightly too good (violations too small for a relative tip rule to see) at about twice the cost.
  For comparison runs only.
  Why, and what changes in the output: [how-it-works.md](how-it-works.md), *Block rescaling*.

## Pruning

What pruning does and why it leaves the result unchanged: [how-it-works.md](how-it-works.md), *In-run pruning*.

- `--no-in-run-prune`: turn pruning off; by default active points that stay slack are dropped, so every inner solve stays small.
  On the benchmark it saved up to 40 % of the wall time at the largest size.
- `--prune-tol T` (default `1e-4`): a point is slack when the smallest eigenvalue of its slack, relative to the block, is above T. Smaller prunes more, and more points come back; `1e-4` saved another 12 % of the solver's time over `1e-3`.
- `--prune-patience N` (default 3): consecutive slack iterations before a point is dropped.
  Higher prunes later; 1 thrashed (hundreds of re-adds, 20 to 40 % slower).

## Seeding and ladders

A run can start from an earlier run's active set on a neighbouring problem: along the benchmark's ladder this cuts the outer iterations from 11–13 to 3–7 ([benchmark.md](benchmark.md)).
The rest of this section is for ladders: series of problems that differ by one step (a grid, a cut-off, a parameter), each run seeded from the one below.

- `--initial-active-from FILE`: a previous run's `binding_points.json` or `solution.json`.
  Each sampled block starts from the seed's points for the block with the same label:

  | block | starts from |
  |---|---|
  | in the seed | the seed's points for its label |
  | not in the seed | nothing (default); its own `initial_active` with `--seed-fallback defaults` (an error if the block file has none and there is no `initial_active_override`); another block's seed points with `--seed-fallback transfer` |

  Starting empty, a new block finds its tips at the first check.
  A seed index beyond a block's grid (the grid was rebuilt) is an error rather than a wrong start.
  Only which points are active carries over, never the solver's iterate ([how-it-works.md](how-it-works.md), *Limits and possible extensions*).
- `--binding-tol T` (default `1e-3`): `binding_points.json`, written after an optimal run, keeps the active points whose relative slack eigenvalue is at most T, the binding ones, and these still re-certify the optimum in one solve.
  On the benchmark they are 96–99 % of a cold run's final active set and 76–100 % of a seeded run's ([benchmark.md](benchmark.md)).
  Larger keeps more (a more cautious seed).
  `1e-4` was a tie on the benchmark.
- `--seed-fallback empty|defaults|transfer` (default `empty`): how a block the seed does not hold starts, as in the table above.
- `--transfer-from LABEL`, `--transfer-map FILE` (with `--seed-fallback transfer`): a block the seed does not hold starts from the seed's points of another block, copied as grid indices, so the two grids must be equal (else an error).
  `--transfer-from LABEL` gives every such block the points of `LABEL`: along a ladder in a cut-off, the previous top block's points start each new block near its own.
  `--transfer-map FILE` names a source per block, `{"NEW": "OLD", ..., "*": "OLD"}`; blocks not listed and without `"*"` start empty.
  A target that is in the seed or not in the problem, and a source that is not in both, are refused.
  Transfer comes after thinning, so a new block takes its source's thinned points.
- `--seed-thin N` (default 2; 0 or 1: off): thin the seed as it is read, keeping every N-th point of each run of consecutive points and the run's last.
  Neighbouring binding points carry much the same information, and the check puts back any that is needed; on a seeded run of the benchmark thinning at 2 saved 8 % of the solver's time without an extra iteration.
  It acts on the seed only: `--seed-fallback defaults` points and the seed checks' tips are not thinned, and `binding_points.json` stays complete.
  An explicit value without a seed is refused.
- `--seed-check-at FILE` (repeatable) and `--seed-check-extrapolate FAR NEAR` (off by default): before the first solve, check the grid at a given $z$ and add each violated region's tip, so the first solve already holds points the seed's run did not need.
  `FILE` is a `solution.json` or `{"z": [...]}` with decimal strings.
  The extrapolation checks at $2 z_{\text{NEAR}} - z_{\text{FAR}}$, one equal step past NEAR, from the solutions two steps and one step down the ladder; nothing can check their order or spacing.
  The `--seed-check-at` checks run first, in order.
  A $z$ of the wrong length, or off the normalization ($\nu \cdot z \neq 1$), is refused.
- `--fill-negative-regions W` (default 0: off): from the second check of a run on (its second outer iteration), add every point of a violated region at most W points wide, not only its tip; wider regions still give their tip, and `--k-add-per-block` still caps the regions per block.
  The first check gives tips only: from a poor start its regions are wide and would pass anyway (on the Fejér example, filling from the first check gives the same run).
  It is meant for seeded runs along a ladder; the benchmark's ladder uses W = 20 ([benchmark.md](benchmark.md)).

  What it changes shows on the Fejér example ([examples/fejer/](../examples/fejer/)).
  With tips only, once the two dips are found, each check adds one point per dip and the dip gets a little shallower: 8 iterations in all (the first figure of [examples/fejer/](../examples/fejer/)).
  With W = 20 the third check adds both violated regions whole (the red arcs in the inset), and the next solve has no violated point left: 4 iterations, with 39 points imposed instead of 10.

  ![The Fejér example with --fill-negative-regions 20](../examples/fejer/iterations_fill20.png)

`solution.json` records the ladder options only when they act: `filled_per_sampled_block` in the history, `seed_checks`, `seed_thinning`, `transfer_map`.

## The inner solver

Details for each solver are in [solvers.md](solvers.md).

- `--solver-bin PROGRAM` (default: `scone` or `sdpb`): the solver's program, a path or a name on `PATH`.
- `--solver-extra=ARGS` (repeatable): words added to every call of the solver, split as a shell would; use the `=` form.
  Options SLICE sets itself, or that change the outcome or the output, are refused.
- `--solver-launch="WORDS"`: a launcher (srun, mpirun, a container) put before the solver's programs on every call: to run scone's MPI build over several nodes, or sdpb in a container.
- `--max-iterations-inner N` (default 500): the iteration limit of each inner solve (sdpb's `--maxIterations`; scone's `--maxit`, which holds for each stage of its precision ladder).
- `--pmp2sdp-bin PROGRAM`, `--mpirun-bin PROGRAM` (sdpb only; defaults `pmp2sdp`, `mpirun`): the two other programs an sdpb solve uses, named here when they are not on `PATH` under these names (`--solver-bin` names sdpb itself).
  Each solve first runs `pmp2sdp`, which turns SLICE's problem file into sdpb's input, then `sdpb` on it.
  Without `--solver-launch`, `--procs` > 1 runs sdpb as `mpirun -n PROCS sdpb`, and `pmp2sdp` alone; with it, the launcher goes before both programs and sets the processes itself.

## Verbose output

With `-v` every check prints a line per block:

```
[iter 12] check positivity:
  sky           n_active= 104  inactive= 896  chol_pass=896/896  scale=4.4e+4  worst λ_min=0 @ k=-1  runs=0  tips_added=[-]
  unit_J=0      n_active=  94  inactive= 906  chol_pass=903/906  scale=3.9    worst λ_min=-1.4e-12 @ k=412  runs=1  tips_added=[(412,-1.4e-12)]
  ...
```

The fields: active and inactive points; the inactive points proved positive definite without an eigenvalue computation; the block's largest entry (the scale of the relative rule under `--no-block-rescale`); the most negative $\lambda_{\min}$ and where; the violated runs found (before the `--k-add-per-block` cap); the tips added.

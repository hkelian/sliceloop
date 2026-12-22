# Library use

```python
from sliceloop import load_problem_workers, solve, DriverOptions, Plateau, SconeSolver

options = DriverOptions(
    precision=512,
    plateaus=[Plateau(duality_gap=1e-15, tol_tip="1e-30")],
    k_add_per_block=50,
    procs=8,
    solver=SconeSolver(scone_bin="scone"),   # the default inner solver
)
with load_problem_workers("path/to/my_problem", options.precision, options.procs,
                          rescale=options.block_rescale) as problem:   # a directory or a problem_*.json file
    solution = solve(problem, work_dir="path/to/work", options=options)
print(solution["optimal"])
```

`load_problem_workers` loads the problem as the command line does: the sampled blocks go to up to `procs` worker processes, which keep them for the whole run and check them in parallel; leaving the `with` block stops them.
It converts the numbers at load, so give it the precision and the block rescaling the run uses (`solve` refuses a mismatch).
`load_problem` instead keeps every block in the calling process, converted when `solve` starts, and the check then runs on one core: enough for a small problem.

`solve` returns what it writes to `solution.json` ([output.md](output.md)).
`DriverOptions` holds the command line's settings, with the same defaults ([options.md](options.md)); every field is optional.
Each solver's own settings (its programs, extra options) are fields of the solver object.
For sdpb, pass `solver=SdpbSolver()` (also exported by `sliceloop`).
The library does not round `precision`: give sdpb whole 64-bit limbs (`SdpbSolver().working_precision(bits)` does it), as the command line does.

A seed is a mapping from block label to grid indices, read from an earlier run by `load_seed`:

```python
from sliceloop import load_seed
options = DriverOptions(initial_active_override=load_seed("prev/binding_points.json"))
```

## A schedule of duality gaps

A command-line run solves every outer iteration at one duality gap and one tip tolerance.
`DriverOptions.plateaus` takes a schedule instead: a list of `(duality_gap, tol_tip[, max_iterations])`, gaps strictly decreasing.
The outer loop runs at each plateau until an iteration adds no tip, or for at most `max_iterations` outer iterations, then moves to the next; the last plateau takes no cap and runs until the grid is certified, so the result is certified as without a schedule.

```python
DriverOptions(plateaus=[(1e-8, "1e-16", 1), (1e-15, "1e-30")])  # one loose iteration first
```

If a plateau before the last converges with no tip at its first iteration, the active set already certifies the grid at that gap, and the loop goes straight to the last plateau.

The idea comes from SDPB's [`outer_limits`](https://github.com/davidsd/sdpb/blob/master/docs/Outer_Limits_Usage.md), written for polynomial problems.
On the benchmark problem it brought no clear gain: a loose plateau run to completion costs extra outer iterations (to converge it, then to confirm the tight gap), and one or two loose iterations saved only 1–4 %.
It is kept for problems where it may help.

A run's schedule is recorded in `solution.json` under `options.plateaus`.

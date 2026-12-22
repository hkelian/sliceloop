# Output

## The work folder (`--work-dir`, `--write`)

A run always writes `solution.json`.
`--write ITEMS` (comma-separated) says what else the folder keeps at the end:

| item | file | default |
|---|---|---|
| `seed` | `binding_points.json`, after an optimal run (below) | yes |
| `scaling` | `block_scaling.json`, the rescaling exponents (below) | yes |
| `pmp` | `pmp.json`, the last iteration's PMP | yes |
| `solver` | the solver's own files (sdpb: `sdp/`, `sdp.ck/`, `sdpb_out/`; scone: `scone_out/`, `scone_report.txt`) | yes |
| `intermediate_pmp` | `intermediate/pmp.iter_<N>.json`, every iteration's PMP | no |

`--write=` (empty) keeps `solution.json` only.
`solution.json` records the list under `options.write`.

**A reused work folder.** A run in a folder that holds an earlier run's results first moves that run's `solution.json`, `binding_points.json` and `block_scaling.json` into `previous/` (replacing an older `previous/`), and deletes its `pmp.json` and `intermediate/`, with one line saying so.
A run that then halts or fails leaves no earlier result that looks like its own.
A seed or check file in the same folder (`-w W --initial-active-from W/binding_points.json`) is read before anything moves.

## `solution.json`

```json
{
  "status":  "optimal",
  "optimal": "<dual objective of the last solve>",
  "z":       ["<z_0>", "<z_1>", "...", "<z_N>"],
  "y":       ["<y_1>", "...", "<y_N>"],
  "constant_residuals": [
    { "label": "infinity",
      "min_eigenvalue_F": "<smallest eigenvalue of F at the constant point>" }
  ],
  "sampled_blocks": [
    { "label": "spin J=0",
      "final_active": [0, 7, 12, 23, ...],
      "worst_inactive_min_eigenvalue_F": "<value>",
      "worst_inactive_k": 412 }
  ],
  "history": [
    { "iter": 0, "gap_target": 1e-15,
      "num_active_per_sampled_block": [3],
      "tips_added_per_sampled_block": [1],
      "inner_status": "optimal",
      "inner_reason": "found primal-dual optimal solution",
      "inner_iterations": 103,
      "primal_objective": "...", "dual_objective": "...",
      "duality_gap": "...",
      "wall_seconds": 0.5,
      "wall_seconds_check": 0.1,
      "pruned_per_sampled_block": [0],
      "readded_per_sampled_block": [0] }
  ],
  "options": { "precision": "512",
               "plateaus": [{ "duality_gap": "1e-15", "tol_tip": "1e-30" }],
               "block_rescale": "True", "procs": "1",
               "write": ["seed", "scaling", "pmp", "solver"], "...": "..." },
  "inner_solver": { "name": "scone", "version": "scone 0.1.0", "options": { "...": "..." } },
  "sliceloop": { "version": "1.0.0", "git": "v1.0.0" }
}
```

The machine-readable description of the file is the `solution` entry of [schema.json](../src/sliceloop/schema.json).

`status` is the outcome of the run:

| `status` | meaning | `optimal` | `halt` | `binding_points.json` | exit |
|---|---|---|---|---|---|
| `optimal` | the final check certified the whole grid | the bound | absent | written | 0 |
| `halted` | an inner solve ended without converging, or `--max-outer-iterations` was reached | last good iterate, not a bound (`""` if none) | present | not written | 4 |
| `infeasible` | an inner solve proved the imposed problem infeasible, so the full problem is | `null` | present | not written | 3 |

`halt` says what ended the run.
`cause` is `inner_solve` (an inner solve ended not optimal) or `max_outer_iterations` (the limit was reached).
Then `outer_iter`, `gap_target`, and the fields of the solve concerned (the failed one, or for the limit the last, optimal one): `inner_status` (`not_converged`, `infeasible` or `optimal`), `inner_reason` (the solver's own words, verbatim), `inner_iterations`, `primal_objective`, `dual_objective`.
Each history entry keeps the same solver fields for every solve; `wall_seconds_check` is the time of the grid check alone.

`z` is the inner solver's full $(N{+}1)$-vector (its `z.txt`), the variables of $F_j$.
`y` is the $N$-vector of free variables (`y.txt`): one component was eliminated by the normalization.
To rebuild $F_j$ or plot the solution, read `z`.

`options` records every setting that changes the result, always, except the ladder options (`fill_negative_regions`, `seed_thin`, `transfer_map`) and a plateau's `max_iterations`, recorded only when used (numbers and booleans as strings); the inner solver's own settings are under `inner_solver.options`.
`sliceloop` records the package version and, when run from a git checkout, `git describe --always --dirty`.

On an optimal run `worst_inactive_min_eigenvalue_F` is $\ge -$`tol_tip` (in rescaled coordinates, with block rescaling on).
A clearly more negative value means the loop stopped early: look into it, then rerun with a tighter `--tol-tip` or a denser grid.

**From Python.** `load_solution` and `load_seed` read these files:

```python
from sliceloop import load_solution, load_seed
sol = load_solution("work/solution.json")     # the file as a dict
seed = load_seed("work/binding_points.json")  # {label: final_active}
```

## `binding_points.json`

After an optimal run (`--write`'s `seed`, on by default): the same shape `--initial-active-from` reads, holding only the **binding** active points, those whose smallest slack eigenvalue, relative to the block, is at most `--binding-tol` (default `1e-3`).
It is read from the slack the inner solver returns, with no new evaluation of $F$.
It is meant to seed another run ([options.md](options.md), *Seeding and ladders*); `solution.json`'s `final_active` is the certificate and is never thinned.
Writing it is best-effort: a failure only warns, as the solve and `solution.json` are already complete.

## `block_scaling.json`

The exponents of the block rescaling ([how-it-works.md](how-it-works.md), *Block rescaling*), per block and, for sampled blocks, per grid point, so a block value in rescaled coordinates can be brought back with $C = D^{-1}\tilde C D^{-1}$.

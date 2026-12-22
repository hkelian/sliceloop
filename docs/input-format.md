# Input format

SLICE reads a **directory** with a top-level `problem.json` and one JSON file per block under `blocks/`.
The JSON Schema of all three files is [schema.json](../src/sliceloop/schema.json).

```
my_problem/
  problem.json
  blocks/
    const_<label>.json     # one per constant block (a single point, always imposed)
    grid_<label>.json      # one per sampled block (per spin, per family, …)
```

The writers [wolfram/SliceWrite.wl](../wolfram/SliceWrite.wl) (Mathematica) and `sliceloop.writers` (Python) write this layout; *Writers* below.
The format is inspired by SDPB's JSON input for polynomial matrix programs ([SDPB's usage notes](https://github.com/davidsd/sdpb/blob/master/docs/Usage.md#create-input-files)): the same `objective` and `normalization`, numbers as decimal strings, and for each matrix entry one coefficient per component of $z$.
Where SDPB takes each coefficient as a polynomial in $x$, a sampled block gives its values at the grid points, and a constant block a single value.

## `problem.json`

```json
{
  "objective":     ["<b_0>", "<b_1>", "...", "<b_N>"],
  "normalization": ["<n_0>", "<n_1>", "...", "<n_N>"],
  "constant_blocks": [
    { "label": "infinity", "file": "blocks/const_infinity.json" }
  ],
  "sampled_blocks": [
    { "label": "spin J=0", "file": "blocks/grid_J0.json" },
    { "label": "spin J=2", "file": "blocks/grid_J2.json",
      "initial_active_override": [0, 50, 200, 500, 999] }
  ]
}
```

`initial_active_override` is optional per sampled block.
If present, it takes precedence over the `initial_active` in the block file (*Convergence studies* below).

All numbers are **high-precision decimal strings** (the SDPB JSON convention).
SLICE reads each one once, at load, to the nearest `--precision`-bit value on an interval ball (python-flint's arb), and writes the PMP it sends to the inner solver from those values.

`normalization` can be any vector with `normalization[0] != 0` (SDPB uses slot 0 as the pivot when it eliminates one component of $z$ through $\nu \cdot z = 1$).
SLICE reads the full $z$ back from the solver.

## Constant block file

A single-point constraint, always in the active set.

```json
{
  "dim": 2,
  "values": [
    [
      [ "<M^0_00>", "<M^1_00>", "...", "<M^N_00>" ],
      [ "<M^0_01>", "<M^1_01>", "...", "<M^N_01>" ]
    ],
    [
      [ "<M^0_10>", "...", "..." ],
      [ "<M^0_11>", "...", "..." ]
    ]
  ]
}
```

`values[r][s][n]` is $M_{rs}^n$ (no grid axis).
`dim` is $R$, the matrix size; for $R = 1$ it is just `values[0][0][n]`.

## Sampled block file

A constraint over a grid, with the initial active subset the run grows.

```json
{
  "dim": 1,
  "grid_x": ["<x_0>", "<x_1>", "...", "<x_{n_grid-1}>"],
  "samples": [
    [
      [
        ["<M^0(x_0)>", "<M^0(x_1)>", "...", "<M^0(x_{n-1})>"],
        ["<M^1(x_0)>", "<M^1(x_1)>", "...", "<M^1(x_{n-1})>"]
      ]
    ]
  ],
  "initial_active": [0, 7, 23, 99, 999]
}
```

`samples[r][s][n][k]` is $M_{rs}^n(x_k)$.
`initial_active` is the set of **0-based** grid indices a run starts from (order ignored).
It is optional: a block file without it loads, as long as every run gives the start set another way, by an `initial_active_override` in `problem.json` or a seed (`--initial-active-from`) holding the block's label.
A run that needs the missing default (a cold start, or `--seed-fallback defaults` on a label the seed lacks) stops there with an error rather than guess.

## Indexing

- Inside the JSON: **0-based** everywhere.
- The writers: `initial_active` in a block is **1-based** in Mathematica and 0-based in Python; `initial_active_override` in an entry of `WriteSliceProblemFile` is **1-based** in both.
  They write 0-based.

## Block order in the PMP

The PMP sent to the inner solver holds, in this order:

1. every constant block, in `problem.json` order;
2. every sampled block, in `problem.json` order, each with one entry per active grid index (ascending).

## Convergence studies: several problem files, one set of blocks

The block files are the large part, and they are written once.
Studies that differ only by which blocks they include, or by their initial active sets, use several `problem_*.json` next to the same `blocks/`:

```
my_problem/
  blocks/                       # written once
    const_inf_J0.json
    ...
    grid_unit_J50.json

  problem_Lmax20.json           # lists J=0,2,…,20
  problem_Lmax30.json           # lists J=0,2,…,30
  problem_Lmax50.json           # lists all
```

Each `problem_*.json` lists only the blocks of its study, and only those are loaded.
Pass the file instead of the directory:

```sh
sliceloop my_problem/problem_Lmax20.json --work-dir runs/Lmax20
sliceloop my_problem/problem_Lmax30.json --work-dir runs/Lmax30
```

To vary the initial active set between studies without copying block data, give `initial_active_override` in each entry.

## Writers

[wolfram/SliceWrite.wl](../wolfram/SliceWrite.wl) (Mathematica, context `` SliceWrite` ``) and `sliceloop.writers` (Python) write the same files, byte for byte: a whole problem at once (`WriteSliceProblem`), or block by block for problems too large to hold in memory (`WriteConstantBlockFile`, `WriteSampledBlockFile`, then `WriteSliceProblemFile` for `problem.json`).
Both are shown on the toy problem in [examples/toy/](../examples/toy/): `make_problem.py` and `make_problem_mathematica.wl`.

# toy references

Outputs of `tests/test_toy.py`'s run of `examples/toy`:

    sliceloop <toy problem> -w <work> --solver sdpb --precision 200 --duality-gap 1e-30 --k-add-per-block 3 \
        --write seed,scaling,pmp,solver,intermediate_pmp

plus, at their present defaults, the options whose defaults may change (`ARGS` in `tests/test_toy.py`). sliceloop rounds the precision up to 256 bits, whole limbs, for SDPB.

- `solution.json`, `binding_points.json`, `block_scaling.json`: the outputs; `../legacy/` holds the same run's outputs in an older format, for the reader of old files (`sliceloop.results`).
  `binding_points.json` holds k = 8, the binding point.
- `pmp.sha256`: SHA-256 of the last intermediate PMP.
- `inner_replay.json`: the run's inner solves, replayed without sdpb by `tests/replay.py` (re-record with `tests/record_replay.py`).

Run with SDPB: 3 outer iterations, 195 to 197 sdpb iterations each, optimal 1.84028517583575539318426568163089...

## scone (`tests/test_scone.py`)

No scone references: `tests/test_scone.py` runs the same command with `--solver scone` and checks the path against these files and the result by the overlap of the last solve's [dual, primal] intervals. sliceloop then runs at exactly 200 bits, so the intermediate PMP differs from SDPB's in its digits and is not compared.

Recorded 2026-12-07 with scone 0.1.0 (`--prec 768`): SDPB's path, 3 outer iterations, 23 scone iterations each, optimal 1.84028517583575539318426568162925...
(last solve: gap 5.6e-31, interval [1.84028517583575539318426568162925..., 1.84028517583575539318426568163132...]).

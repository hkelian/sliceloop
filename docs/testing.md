# Tests

```sh
pip install -e ".[dev]"     # adds pytest
pytest                      # about 20 s: unit tests and the toy end to end
```

- **End to end** (`tests/test_toy.py`): the toy problem with sdpb, against `tests/reference/toy/`.
  The outputs must equal the references up to timings and version stamps, and the intermediate PMP must match byte for byte.
- **The outer loop alone** (`tests/test_replay.py`): the toy run's inner solves are recorded once (`tests/reference/toy/inner_replay.json`, by `tests/record_replay.py`) and replayed without a solver, checking at each iteration that SLICE writes the same PMP.
  Edited recordings test the failure paths: halted and infeasible runs, a missing or malformed slack, a solver crash.
  Also the readers of old files (`tests/reference/legacy/`).
- **scone** (`tests/test_scone.py`): the toy with scone, against the sdpb references above (there are no scone references: its last digits depend on the machine and compiler).
  Two kinds of test, so that a failure says which: the result (status optimal, the last solve's [dual, primal] interval overlaps sdpb's) and the path (the same decisions at every outer iteration, the same final active set and seed).
  A different path with a right result is a change of cost to look at, not a wrong answer.
- **Examples** (`tests/test_examples.py`): the Fejér and Bessel examples with scone, against their exact answers (above them, and close on a dense grid).
- **Writers** (`tests/test_writers.py`): the Python and Wolfram writers against reference files, byte for byte.
- **Schema** (`tests/test_schema.py`): `schema.json` against inputs, references and the output of a run.

Tests that run sdpb need `sdpb` and `pmp2sdp` on `PATH`; the scone tests run the program named by `$SLICELOOP_SCONE` (a path or a name on `PATH`), else `scone`; the Wolfram writer test needs `wolframscript`.
Each is skipped when its program is missing.
Re-record the replay only when the PMP SLICE writes changes on purpose.

The references were made on an Apple-silicon Mac with SDPB 3.1.0; another machine or SDPB version can differ in the last digits.

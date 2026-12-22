"""Record the toy run's inner solves for the replay tests (needs sdpb).

    .venv/bin/python tests/record_replay.py

Writes tests/reference/toy/inner_replay.json.  Re-record only when the emitted
PMP changes on purpose (test_intermediate_pmp_is_byte_identical flags it), and
check first that the real toy run still matches the references.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import pytest

TESTS = Path(__file__).parent
sys.path.insert(0, str(TESTS))

from conftest import REFERENCE  # noqa: E402
from replay import RecordingSolver, run_cli  # noqa: E402
from test_toy import ARGS, _make  # noqa: E402

from sliceloop.inner_sdpb import SdpbSolver  # noqa: E402


def main() -> None:
    rec = RecordingSolver(SdpbSolver())
    with tempfile.TemporaryDirectory() as tmp, pytest.MonkeyPatch.context() as mp:
        tmp = Path(tmp)
        run_cli([_make(tmp), "-w", tmp / "work", *ARGS], rec, mp)
    out = REFERENCE / "toy" / "inner_replay.json"
    out.write_text(json.dumps({
        "about": "Inner solves of the toy run (tests/test_toy.py ARGS), recorded "
                 "with SDPB by tests/record_replay.py; replayed by tests/test_replay.py.",
        "args": ARGS,
        "solver": {"name": rec.name, "options": rec.options_record()},
        "solves": rec.records,
    }, indent=1) + "\n")
    print(f"wrote {out}: {len(rec.records)} solves")


if __name__ == "__main__":
    main()

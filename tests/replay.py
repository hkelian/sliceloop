"""Record the inner solves of a run, and replay them without the solver.

RecordingSolver wraps a real backend and keeps, for every solve, the result
and the SHA-256 of the PMP it was given.  ReplaySolver returns those results
in order, after checking that the driver hands it the same PMP at the same
iteration: a driver change that alters the active sets fails at the first
iteration where they differ, instead of replaying results that no longer fit.

run_cli(argv, solver, monkeypatch) runs the CLI in-process with the given
backend, so a replayed run goes through the same option handling as a real one.
"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path

from compare import sha256
from sliceloop.inner import InnerResult, Status

FIELDS = ("reason", "iterations", "primal_objective", "dual_objective",
          "duality_gap", "z", "y", "slack", "slack_note")


def result_to_record(pmp_sha: str, r: InnerResult) -> dict:
    return {"pmp_sha256": pmp_sha, "status": r.status.value,
            **{k: getattr(r, k) for k in FIELDS}}


def record_to_result(rec: dict) -> InnerResult:
    return InnerResult(status=Status(rec["status"]),
                       **{k: json.loads(json.dumps(rec[k])) for k in FIELDS if k in rec})


class RecordingSolver:
    def __init__(self, inner):
        self.inner = inner
        self.name = inner.name
        self.records: list[dict] = []

    def version(self):
        return self.inner.version()

    def options_record(self):
        return self.inner.options_record()

    def output_paths(self, scratch_dir):
        return self.inner.output_paths(scratch_dir)

    def solve(self, pmp_path, scratch_dir, **kw):
        r = self.inner.solve(pmp_path, scratch_dir, **kw)
        self.records.append(result_to_record(sha256(pmp_path), r))
        return r


class ReplaySolver:
    """Replays recorded solves; reports the recorded solver's name and
    options, so its run record matches the recorded run's."""

    def __init__(self, records: list[dict], name: str = "sdpb", options: dict | None = None):
        self.records = records
        self.name = name
        self.options = options or {}
        self.calls = 0
        self.gaps = []  # the gap of each solve asked for

    def version(self):
        return "replay"

    def options_record(self):
        return self.options

    def output_paths(self, scratch_dir):
        return [Path(scratch_dir) / "replay_out"]

    def solve(self, pmp_path, scratch_dir, *, want_slack, **kw):
        # A file of its own, as a real solver writes, for --write's solver item.
        (Path(scratch_dir) / "replay_out").mkdir(exist_ok=True)
        (Path(scratch_dir) / "replay_out" / "out.txt").write_text("replayed\n")
        i = self.calls
        assert i < len(self.records), (
            f"the driver asked for solve {i}, the recording has {len(self.records)}")
        rec = self.records[i]
        self.gaps.append(kw.get("gap"))
        got = sha256(pmp_path)
        assert got == rec["pmp_sha256"], (
            f"outer iteration {i}: the emitted PMP differs from the recorded one "
            f"(the driver chose different active points)")
        self.calls += 1
        r = record_to_result(rec)
        if not want_slack:
            r.slack = None
            r.slack_note = None
        return r


def load_recording(path: Path) -> tuple[list[dict], dict]:
    """(solves, solver identity {"name", "options"}) of a recording."""
    data = json.loads(Path(path).read_text())
    return data["solves"], data["solver"]


def run_cli(argv, solver, monkeypatch) -> int:
    """sliceloop's CLI, in-process, with `solver` as the inner solver."""
    import sliceloop.cli as cli
    real_solve = cli.solve

    def solve_with(problem, work_dir, options):
        return real_solve(problem, work_dir, dataclasses.replace(options, solver=solver))

    monkeypatch.setattr(cli, "solve", solve_with)
    skip_program_checks(monkeypatch)
    return cli.main([str(a) for a in argv])


def skip_program_checks(monkeypatch) -> None:
    """The CLI's solver never runs here: its programs need not exist."""
    from sliceloop import SconeSolver, SdpbSolver
    for cls in (SdpbSolver, SconeSolver):
        monkeypatch.setattr(cls, "check_programs", lambda self, *, procs: None)

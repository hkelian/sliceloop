"""schema.json against what sliceloop reads and writes: the problem inputs, the
reference solutions, and a run that ends in each way."""
from __future__ import annotations

import json
from importlib.resources import files

import jsonschema
import pytest

from conftest import REFERENCE
from test_replay import RECORDS, _not_converged, _run, _solution
from test_toy import _make

from sliceloop.results import load_solution

SCHEMA = json.loads(files("sliceloop").joinpath("schema.json").read_text())


def _validator(definition: str) -> jsonschema.Draft202012Validator:
    schema = {**SCHEMA, "$ref": f"#/$defs/{definition}"}
    jsonschema.Draft202012Validator.check_schema(schema)
    return jsonschema.Draft202012Validator(schema)


SOLUTION = _validator("solution")


def _check_problem_dir(problem_json):
    """problem.json and every block file it lists."""
    problem = json.loads(problem_json.read_text())
    _validator("problem").validate(problem)
    for key, entries in (("constantBlock", problem.get("constant_blocks", [])),
                         ("sampledBlock", problem.get("sampled_blocks", []))):
        block = _validator(key)
        for entry in entries:
            block.validate(json.loads((problem_json.parent / entry["file"]).read_text()))
    return problem


def test_toy_problem(tmp_path):
    _check_problem_dir(_make(tmp_path) / "problem.json")


def test_writers_problem():
    _check_problem_dir(REFERENCE / "writers" / "python" / "problem.json")


def _assert_current_names(sol):
    """Every key known and of the right type; missing keys allowed."""
    errors = [e for e in SOLUTION.iter_errors(sol) if e.validator != "required"]
    assert not errors, [f"{list(e.absolute_path)}: {e.message}" for e in errors]


def test_toy_reference_solution():
    # Stored without its timings (the comparison ignores them); the full
    # check of the same run is test_run_solution[optimal].
    _assert_current_names(json.loads((REFERENCE / "toy" / "solution.json").read_text()))


def test_legacy_solution_once_loaded():
    # Older files lack fields added since (inner_solver, sliceloop, options).
    _assert_current_names(load_solution(REFERENCE / "legacy" / "solution.json"))


def _infeasible(rec):
    rec = _not_converged(rec, "primal infeasible")
    rec["status"] = "infeasible"
    return rec


RUNS = {
    "optimal": (RECORDS, ()),
    "halted_first_solve": ([_not_converged(RECORDS[0])], ()),
    "halted_later": ([RECORDS[0], _not_converged(RECORDS[1])], ()),
    "halted_at_limit": (RECORDS, ("--max-outer-iterations", "1")),
    "infeasible": ([RECORDS[0], _infeasible(RECORDS[1])], ()),
}


@pytest.mark.parametrize("run", list(RUNS))
def test_run_solution(tmp_path, monkeypatch, run):
    records, extra = RUNS[run]
    _, work, _ = _run(tmp_path, records, monkeypatch, *extra)
    sol = _solution(work)
    assert sol["status"] == run.split("_")[0]
    SOLUTION.validate(sol)


def test_schema_refuses_what_it_should(tmp_path, monkeypatch):
    _, work, _ = _run(tmp_path, RECORDS, monkeypatch)
    sol = _solution(work)
    SOLUTION.validate(sol)
    for bad in ({**sol, "unknown_key": 1}, {**sol, "status": "done"},
                {k: v for k, v in sol.items() if k != "history"}):
        with pytest.raises(jsonschema.ValidationError):
            SOLUTION.validate(bad)

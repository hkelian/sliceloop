"""The ladder options: filling short violated regions, seed
checks before the first solve, thinning the seed on reading.  Each is off by
default, and the reference tests run with them off; these tests turn them on."""
from __future__ import annotations

import json
from decimal import Decimal

import jsonschema
import pytest

from conftest import REFERENCE, needs_sdpb, run_sliceloop
from test_toy import _make

from sliceloop import arbnum
from sliceloop.driver import (DriverOptions, SeedCheck, SeedCheckError, _seed_check_z,
                              thin_runs)
from sliceloop.grid import LocalGrid, load_problem_workers
from sliceloop.problem import load_problem
from sliceloop.violation import find_negative_tips, parse_z

PRECISION = 128

# A 1x1 block whose F at grid point k is VALUES[k] (one weight, z = [1]).
# Violated regions: {2, 3, 4} (tip 3), {8, ..., 15} (tip 12), {18} (tip 18).
VALUES = ["1", "1", "-1", "-3", "-2", "1", "1", "1",
          "-1", "-1", "-2", "-1", "-5", "-1", "-1", "-1", "1", "1", "-0.5", "1"]


@pytest.fixture
def precision():
    old = arbnum.precision()
    arbnum.set_precision(PRECISION)
    yield PRECISION
    arbnum.set_precision(old)


def _problem_dir(root, n_blocks=1):
    (root / "blocks").mkdir(parents=True)
    sampled = []
    for i in range(n_blocks):
        values = VALUES[i:] + VALUES[:i]   # each block's regions shifted
        block = {"dim": 1, "grid_x": [str(k) for k in range(len(values))],
                 "samples": [[[values]]], "initial_active": []}
        (root / "blocks" / f"b{i}.json").write_text(json.dumps(block))
        sampled.append({"label": f"b{i}", "file": f"blocks/b{i}.json"})
    (root / "problem.json").write_text(json.dumps(
        {"objective": ["1"], "normalization": ["1"], "sampled_blocks": sampled}))
    return root


def _tips(tmp_path, *, fill_width, k_add=5, active=()):
    root = tmp_path / f"p_{fill_width}_{k_add}_{len(active)}"
    problem = load_problem(_problem_dir(root))
    problem.materialize(PRECISION)
    return find_negative_tips(problem.sampled_blocks[0], set(active), parse_z(["1"]),
                              tol_rel=arbnum.parse("0"), k_add_per_block=k_add,
                              absolute=True, fill_width=fill_width)


def test_fill_adds_narrow_regions_only(tmp_path, precision):
    r = _tips(tmp_path, fill_width=3)
    assert r.tips == [12, 3, 18]            # most negative first, as without fill
    assert r.filled == [2, 4]               # {2,3,4} is 3 wide; {8..15} is 8 wide
    assert r.runs == [[2, 3, 4], list(range(8, 16)), [18]]


def test_fill_off_and_wide(tmp_path, precision):
    assert _tips(tmp_path, fill_width=0).filled == []
    r = _tips(tmp_path, fill_width=8)
    assert r.filled == [2, 4] + [8, 9, 10, 11, 13, 14, 15]


def test_fill_follows_the_cap_on_regions(tmp_path, precision):
    r = _tips(tmp_path, fill_width=8, k_add=1)   # only region {8..15} is chosen
    assert r.tips == [12] and r.filled == [8, 9, 10, 11, 13, 14, 15]


def test_fill_stops_at_active_points(tmp_path, precision):
    r = _tips(tmp_path, fill_width=3, active={10})   # splits {8..15} into {8,9} and {11..15}
    assert r.runs == [[2, 3, 4], [8, 9], [11, 12, 13, 14, 15], [18]]
    assert r.filled == [2, 4, 9]                   # {8,9}: tip 8 or 9 at -1 each, the lower k


def test_fill_same_in_workers(tmp_path, precision):
    root = _problem_dir(tmp_path, n_blocks=3)
    local = load_problem(root)
    local.materialize(PRECISION)
    workers = load_problem_workers(root, PRECISION, procs=2)
    try:
        z, tol, active = parse_z(["1"]), arbnum.parse("0"), [set(), {5}, set()]
        want = LocalGrid(local).check(z, active, tol, 2, True, 4)
        got = workers.grid.check(z, active, tol, 2, True, 4)
        assert [(r.tips, r.filled) for r in got] == [(r.tips, r.filled) for r in want]
        assert any(r.filled for r in got)
    finally:
        workers.grid.close()


def test_thin_runs():
    assert thin_runs([], 2) == []
    assert thin_runs([1, 2, 3, 4, 5, 9, 10, 20], 2) == [1, 3, 5, 9, 10, 20]
    assert thin_runs(range(10), 4) == [0, 4, 8, 9]
    assert thin_runs([3, 1, 2, 2], 1) == [1, 2, 3]


def test_seed_check_z(tmp_path, precision):
    problem = load_problem(_problem_dir(tmp_path))
    problem.objective, problem.normalization = ["0", "1"], ["1", "0"]   # n_y = 2
    at = _seed_check_z(problem, SeedCheck("at", ("1", "-1.25")), PRECISION)
    assert at == parse_z(["1", "-1.25"], PRECISION)
    ex = _seed_check_z(problem, SeedCheck("extrapolate", (("1", "0.1"), ("1", "0.3"))), PRECISION)
    assert ex[0] == 1
    assert ex[1] == arbnum.mid(2 * arbnum.parse("0.3") - arbnum.parse("0.1"))
    assert arbnum.text(ex[1]).startswith("0.5")
    with pytest.raises(SeedCheckError, match="entries"):
        _seed_check_z(problem, SeedCheck("at", ("1",)), PRECISION)
    with pytest.raises(SeedCheckError, match="n.z"):
        _seed_check_z(problem, SeedCheck("at", ("2", "0")), PRECISION)


def test_options_are_checked():
    with pytest.raises(ValueError):
        DriverOptions(fill_negative_regions=-1)
    with pytest.raises(ValueError):
        DriverOptions(seed_thin=-1)
    with pytest.raises(ValueError, match="kind"):
        DriverOptions(seed_checks=[SeedCheck("before", ("1",))])
    with pytest.raises(ValueError, match="z vector"):
        DriverOptions(seed_checks=[SeedCheck("extrapolate", (("1",),))])


# --- the CLI on the toy (needs sdpb) ------------------------------------------

# Every option whose default may change is given here, so a change of default cannot change the path
# the references record.
ARGS = ["--solver", "sdpb", "--precision", "200", "--duality-gap", "1e-30", "--k-add-per-block", "3",
        "--no-parallel-load", "--prune-patience", "3", "--prune-tol", "1e-3", "--binding-tol", "1e-3"]
SOLUTION = jsonschema.Draft202012Validator(
    {**json.loads((REFERENCE.parent.parent / "src" / "sliceloop" / "schema.json").read_text()),
     "$ref": "#/$defs/solution"})


def _run(tmp_path, *extra):
    work = tmp_path / "work"
    run_sliceloop(_make(tmp_path), "-w", work, *ARGS, *extra)
    sol = json.loads((work / "solution.json").read_text())
    SOLUTION.validate(sol)
    ref = json.loads((REFERENCE / "toy" / "solution.json").read_text())
    assert sol["status"] == "optimal"
    assert abs(Decimal(sol["optimal"]) - Decimal(ref["optimal"])) < Decimal("1e-25")
    return sol


@needs_sdpb
def test_toy_fill(tmp_path):
    sol = _run(tmp_path, "--fill-negative-regions", "20")
    assert sol["options"]["fill_negative_regions"] == "20"
    assert all("filled_per_sampled_block" in h for h in sol["history"])


@needs_sdpb
def test_toy_seed_checks(tmp_path):
    # At y_1 = 1.9, above the optimum 1.84..., F < 0 near x = 1.04.
    beyond = tmp_path / "beyond.json"
    beyond.write_text(json.dumps({"z": ["1", "-1.9"]}))
    near = tmp_path / "near.json"
    near.write_text(json.dumps({"z": ["1", "-1.85"]}))
    sol = _run(tmp_path, "--seed-check-extrapolate", near, beyond,
               "--seed-check-at", beyond)
    checks = sol["seed_checks"]
    assert [c["kind"] for c in checks] == ["at", "extrapolate"]       # "at" first
    assert checks[0]["sources"] == [str(beyond)] and checks[0]["tips_added_per_sampled_block"][0] >= 1
    assert checks[1]["sources"] == [str(near), str(beyond)]


@needs_sdpb
def test_toy_seed_check_refuses_another_problem(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"z": ["1", "-1.9", "0"]}))
    res = run_sliceloop(_make(tmp_path), "-w", tmp_path / "work", *ARGS,
                        "--seed-check-at", bad, check=False)
    assert res.returncode != 0 and "z has 3 entries" in res.stderr


@needs_sdpb
def test_toy_seed_thin(tmp_path):
    sol = _run(tmp_path, "--initial-active-from", REFERENCE / "toy" / "solution.json",
               "--seed-thin", "2")
    assert sol["options"]["seed_thin"] == "2"
    assert sol["seed_thinning"] == {"every": 2, "points_read": 5, "points_kept": 4}


def test_seed_thin_needs_a_seed(tmp_path):
    res = run_sliceloop(_make(tmp_path), "-w", tmp_path / "work", *ARGS, "--seed-thin", "2",
                        check=False)
    assert res.returncode != 0 and "--seed-thin" in res.stderr

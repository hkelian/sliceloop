"""End-to-end on the toy problem of examples/toy.

The reference outputs in reference/toy/ were written by an earlier version on
the same problem and options, then given the current output names (keys
renamed, new fields added); reference/legacy/ keeps them in the earlier format.
These tests check that sliceloop still gives exactly those results.
"""
from __future__ import annotations

import json

import pytest

from compare import assert_json_matches, json_diff, sha256, strip_timings
from conftest import REFERENCE, load_toy_generator, needs_sdpb, run_sliceloop

# The toy tests the serial load; test_grid.py the parallel one.
# Every option whose default may change is given here, so a change of default cannot change the path
# the references record.
ARGS = ["--solver", "sdpb", "--precision", "200", "--duality-gap", "1e-30",
        "--k-add-per-block", "3", "--write", "seed,scaling,pmp,solver,intermediate_pmp", "--no-parallel-load",
        "--prune-patience", "3", "--prune-tol", "1e-3", "--binding-tol", "1e-3", "--seed-thin", "0",
        "--fill-negative-regions", "0"]
OUTPUTS = ["solution.json", "binding_points.json", "block_scaling.json"]


def _make(tmp):
    out = tmp / "problem"
    load_toy_generator().main(out)
    return out


@pytest.fixture(scope="module")
def toy_run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("toy")
    run_sliceloop(_make(tmp), "-w", tmp / "work", *ARGS)
    return tmp / "work"


@needs_sdpb
@pytest.mark.parametrize("name", OUTPUTS)
def test_outputs_match_reference(toy_run, name):
    assert_json_matches(REFERENCE / "toy" / name, toy_run / name)


@needs_sdpb
def test_intermediate_pmp_is_byte_identical(toy_run):
    assert sha256(toy_run / "pmp.json") == (REFERENCE / "toy" / "pmp.sha256").read_text().strip()


@needs_sdpb
def test_seed_under_either_key_gives_same_run(tmp_path):
    problem = _make(tmp_path)
    legacy_seed = REFERENCE / "legacy" / "solution.json"   # key "cutting_plane_blocks"
    new_seed = REFERENCE / "toy" / "solution.json"         # key "sampled_blocks"
    for seed, work in [(legacy_seed, "w_legacy"), (new_seed, "w_new")]:
        run_sliceloop(problem, "-w", tmp_path / work, *ARGS, "--initial-active-from", seed)
    a, b = (strip_timings(json.loads((tmp_path / w / "solution.json").read_text()))
            for w in ("w_legacy", "w_new"))
    # Each run records the seed file it read; everything else is identical.
    assert a["options"].pop("initial_active_from") == str(legacy_seed)
    assert b["options"].pop("initial_active_from") == str(new_seed)
    assert not json_diff(a, b)
    assert a["optimal"].startswith("1.8402851758357553931842656816")

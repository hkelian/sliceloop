"""--seed-fallback transfer: a block the seed does not cover starts from another
block's seed points, copied as grid indices.

The problem is the toy with three sampled blocks: toy and toy2 share a grid,
toy3's grid differs in one point."""
from __future__ import annotations

import json

import pytest

from conftest import SCONE, needs_scone, run_sliceloop
from test_toy import _make
from replay import skip_program_checks

from sliceloop import DriverOptions, load_problem
from sliceloop.driver import _initial_active_sets


def _three_blocks(tmp_path, labels=("toy", "toy2", "toy3")):
    root = _make(tmp_path)
    blocks = root / "blocks"
    other = json.loads((blocks / "grid_toy.json").read_text())
    other["grid_x"][3] = "0.25"
    (blocks / "grid_toy3.json").write_text(json.dumps(other))
    files = {"toy": "blocks/grid_toy.json", "toy2": "blocks/grid_toy.json",
             "toy3": "blocks/grid_toy3.json"}
    pj = json.loads((root / "problem.json").read_text())
    pj["sampled_blocks"] = [{"label": lb, "file": files[lb]} for lb in labels]
    (root / "problem.json").write_text(json.dumps(pj))
    return root


def _starts(problem, seed, transfer_map, **kw):
    o = DriverOptions(initial_active_override=seed, seed_fallback="transfer",
                      transfer_map=transfer_map, **kw)
    return dict(zip([b.label for b in problem.sampled_blocks],
                    _initial_active_sets(problem, o, seed)))


def test_every_unmatched_block_from_one_source(tmp_path):
    problem = load_problem(_three_blocks(tmp_path, ("toy", "toy2")))
    assert _starts(problem, {"toy": [0, 7, 8]}, {"*": "toy"}) == {"toy": {0, 7, 8},
                                                                    "toy2": {0, 7, 8}}


def test_a_map_names_each_target_and_the_others_start_empty(tmp_path):
    problem = load_problem(_three_blocks(tmp_path))
    assert _starts(problem, {"toy": [0, 7]}, {"toy2": "toy"}) == {
        "toy": {0, 7}, "toy2": {0, 7}, "toy3": set()}


def test_the_source_is_taken_after_thinning(tmp_path):
    from sliceloop.driver import _thinned_seed
    problem = load_problem(_three_blocks(tmp_path, ("toy", "toy2")))
    o = DriverOptions(initial_active_override={"toy": [0, 1, 2, 3, 4]}, seed_fallback="transfer",
                      transfer_map={"*": "toy"}, seed_thin=2)
    seed, _ = _thinned_seed(problem, o)
    assert _initial_active_sets(problem, o, seed) == [{0, 2, 4}, {0, 2, 4}]


@pytest.mark.parametrize("transfer_map, match", [
    ({"toy3": "toy"}, "different grids"),
    ({"*": "toy"}, "different grids"),
    ({"toy": "toy2"}, "'toy' is in the seed"),
    ({"tyo2": "toy"}, "'tyo2' is not a sampled block"),
    ({"toy2": "toy3"}, "source 'toy3'.*both the seed and the problem"),
])
def test_transfer_refusals(tmp_path, transfer_map, match):
    problem = load_problem(_three_blocks(tmp_path))
    with pytest.raises(ValueError, match=match):
        _starts(problem, {"toy": [0, 7]}, transfer_map)


def test_transfer_options_are_checked():
    with pytest.raises(ValueError, match="give a seed"):
        DriverOptions(seed_fallback="transfer", transfer_map={"*": "toy"})
    with pytest.raises(ValueError, match="needs transfer_map"):
        DriverOptions(initial_active_override={}, seed_fallback="transfer")
    with pytest.raises(ValueError, match="only with seed_fallback 'transfer'"):
        DriverOptions(transfer_map={"*": "toy"})


# --- the CLI ---------------------------------------------------------------------

def _capture(monkeypatch):
    import sliceloop.cli as cli
    seen = {}
    monkeypatch.setattr(cli, "solve", lambda problem, work_dir, options:
                        seen.setdefault("o", options) and {"status": "optimal", "optimal": "0"})
    skip_program_checks(monkeypatch)
    return cli, seen


def test_cli_transfer_from_and_map(tmp_path, monkeypatch):
    cli, seen = _capture(monkeypatch)
    root = _three_blocks(tmp_path, ("toy", "toy2"))
    seed = tmp_path / "seed.json"
    seed.write_text(json.dumps({"sampled_blocks": [{"label": "toy", "final_active": [0, 7]}]}))
    base = [str(root), "-w", str(tmp_path / "w"), "--initial-active-from", str(seed),
            "--seed-fallback", "transfer"]
    assert cli.main([*base, "--transfer-from", "toy"]) == 0
    assert seen.pop("o").transfer_map == {"*": "toy"}
    tmap = tmp_path / "map.json"
    tmap.write_text(json.dumps({"toy2": "toy"}))
    assert cli.main([*base, "--transfer-map", str(tmap)]) == 0
    assert seen.pop("o").transfer_map == {"toy2": "toy"}


@pytest.mark.parametrize("argv, match", [
    (["--transfer-from", "toy"], "--transfer-from needs --seed-fallback transfer"),
    (["--seed-fallback", "transfer", "--initial-active-from", "S"], "needs one of"),
    (["--seed-fallback", "transfer", "--initial-active-from", "S", "--transfer-from", "a",
      "--transfer-map", "m.json"], "needs one of"),
    (["--seed-fallback", "transfer", "--transfer-from", "a"], "give --initial-active-from"),
    (["--seed-fallback", "transfer", "--initial-active-from", "S", "--transfer-map", "MAP"],
     "expected a non-empty JSON object"),
])
def test_cli_transfer_refusals(tmp_path, argv, match):
    from sliceloop.cli import main
    seed = tmp_path / "seed.json"
    seed.write_text(json.dumps({"sampled_blocks": [{"label": "toy", "final_active": [0]}]}))
    (tmp_path / "bad_map.json").write_text("[]")
    argv = [str(seed) if a == "S" else str(tmp_path / "bad_map.json") if a == "MAP" else a
            for a in argv]
    with pytest.raises(SystemExit, match=match) as e:
        main([str(tmp_path / "no_such_problem"), "-w", str(tmp_path / "w"), *argv])
    assert e.value.code == 2


@needs_scone
def test_a_transferred_start_is_recorded_and_certifies(tmp_path):
    """toy2 starts from toy's points; the run solves both blocks and certifies."""
    root = _three_blocks(tmp_path, ("toy", "toy2"))
    seed = tmp_path / "seed.json"
    seed.write_text(json.dumps({"sampled_blocks": [{"label": "toy", "final_active": [0, 8]}]}))
    work = tmp_path / "work"
    run_sliceloop(root, "-w", work, "--solver", "scone", "--solver-bin", SCONE,
                  "--precision", "256", "--no-parallel-load", "--initial-active-from", seed,
                  "--seed-fallback", "transfer", "--transfer-from", "toy")
    sol = json.loads((work / "solution.json").read_text())
    assert sol["status"] == "optimal"
    assert sol["options"]["seed_fallback"] == "transfer"
    assert sol["options"]["transfer_map"] == {"*": "toy"}
    assert sol["history"][0]["num_active_per_sampled_block"] == [2, 2]

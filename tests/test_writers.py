"""The writers of the input format.

reference/writers/ holds the files that earlier writers wrote for the same
inputs: every byte must stay the same.
"""
from __future__ import annotations

import shutil
import subprocess

import pytest

from conftest import REFERENCE, REPO, TESTS


def _assert_same_tree(reference, got):
    ref_files = sorted(p.relative_to(reference) for p in reference.rglob("*.json"))
    got_files = sorted(p.relative_to(got) for p in got.rglob("*.json"))
    assert ref_files == got_files
    for rel in ref_files:
        assert (reference / rel).read_bytes() == (got / rel).read_bytes(), f"{rel} differs"


def test_python_writers_match_reference(tmp_path):
    from sliceloop import writers as w
    d = str(tmp_path)
    vals = [[["1", "0.5"], ["2", "-3"]], [["4", "5"], ["6", "7"]]]     # dim 2, N+1 = 2
    samples = [[[["1.5", "2.5", "3.5"], ["4", "5", "6"]]]]            # dim 1, N+1 = 2, 3 points
    grid = ["0.1", "0.2", "0.3"]
    c = w.WriteConstantBlockFile(d, "infinity", 2, vals, 30)
    g = w.WriteSampledBlockFile(d, "spin J=0", 1, grid, samples, [0, 2], 30)
    g2 = w.WriteSampledBlockFile(d, "x", 1, grid, samples, [1], 30, filename="custom.json")
    w.WriteSliceProblemFile(d, "problem.json", ["0", "-1"], ["1", "0"], [c],
                            [g, {**g2, "initial_active_override": [1, 3]}], 30)
    _assert_same_tree(REFERENCE / "writers" / "python", tmp_path)


WL = r'''
Get["{slicewrite}"]; Get["{inputs}"];
WriteSliceProblem["{out}/new", SliceProblem[{{0, -1}}, {{1, 0}},
  {{ConstantBlock[<|"label" -> "infinity", "dim" -> 2, "values" -> vals|>]}},
  {{SampledBlock[<|"label" -> "spin J=0", "dim" -> 1, "grid_x" -> gridX,
                  "samples" -> samples, "initial_active" -> {{1, 3}}|>]}}], prec];
'''


@pytest.mark.skipif(not shutil.which("wolframscript"), reason="needs wolframscript")
def test_wolfram_writer_matches_reference(tmp_path):
    script = tmp_path / "write.wl"
    wl, outputs = WL, ["new"]
    script.write_text(wl.format(slicewrite=REPO / "wolfram" / "SliceWrite.wl",
                                inputs=TESTS / "writers_inputs.wl", out=tmp_path))
    subprocess.run(["wolframscript", "-file", str(script)], check=True,
                   capture_output=True, timeout=600)
    for sub in outputs:
        _assert_same_tree(REFERENCE / "writers" / "wolfram", tmp_path / sub)

"""The non-polynomial examples (examples/fejer, examples/bessel) end to end with scone.

Each grid optimum lies above the exact optimum of the continuous problem (the
grid imposes fewer constraints) and close to it on a dense grid; the margins
below hold with room to spare (examples' READMEs give the measured values).
"""
from __future__ import annotations

import json
from decimal import Decimal

import pytest

from conftest import SCONE, load_example_generator, needs_scone, run_sliceloop

pytestmark = needs_scone
mpmath = pytest.importorskip("mpmath")


def run(tmp_path, gen, **kw) -> dict:
    problem, work = tmp_path / "problem", tmp_path / "work"
    gen.write(problem, **kw)
    run_sliceloop(problem, "-w", work, "--precision", "256", "--solver-bin", SCONE)
    return json.loads((work / "solution.json").read_text())


def excess(solution: dict, exact) -> Decimal:
    assert solution["status"] == "optimal"
    return Decimal(solution["optimal"]) - Decimal(mpmath.nstr(exact, 40))


def test_fejer_close_to_exact(tmp_path):
    gen = load_example_generator("fejer")
    over = excess(run(tmp_path, gen, K=4, n_grid=1000), gen.exact(4))
    assert Decimal(0) < over < Decimal("1e-5"), over


def test_bessel_one_term_close_to_exact(tmp_path):
    gen = load_example_generator("bessel")
    over = excess(run(tmp_path, gen, K=1, n_grid=1000, xmax="40"), gen.exact_K1())
    assert Decimal(0) < over < Decimal("1e-3"), over


def test_bessel_default(tmp_path):
    gen = load_example_generator("bessel")
    sol = run(tmp_path, gen, K=4, n_grid=2000, xmax="40")
    assert sol["status"] == "optimal"
    assert abs(Decimal(sol["optimal"]) - Decimal("3.302508678563181")) < Decimal("1e-12")

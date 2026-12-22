"""PmpWriter, which keeps entries' text between writes, against json.dump of the
whole tree, over a sequence of active sets that adds, drops and re-adds points
and empties a block; on the serial (strings) and the parallel (numbers) load."""
from __future__ import annotations

import json

import pytest

from test_toy import _make

from sliceloop import emit_pmp
from sliceloop.arbnum import pmp_digits, pmp_text
from sliceloop.problem import load_problem, load_problem_parallel

PRECISION = 192


def _reference(problem, active, precision):
    """The PMP as json.dump of the full tree."""
    n = pmp_digits(precision)

    def entry(get, dim, n_weights):
        return {"prefactor": emit_pmp.PREFACTOR_ONE,
                "polynomials": [[[[get(r, s, w)] for w in range(n_weights)]
                                 for s in range(dim)] for r in range(dim)]}

    pmps = []
    for blk in problem.constant_blocks:
        if blk.values is not None:
            get = lambda r, s, w, v=blk.values: v[r][s][w]
        else:
            get = lambda r, s, w, a=blk.values_arb: pmp_text(a[r][s][0, w], n)
        pmps.append(entry(get, blk.dim, len(problem.objective)))
    for blk, act in zip(problem.sampled_blocks, active):
        for k in sorted(act):
            if blk._samples is not None:
                get = lambda r, s, w, v=blk._samples, k=k: v[r][s][w][k]
            else:
                get = lambda r, s, w, a=blk.samples_arb, k=k: pmp_text(a[r][s][k, w], n)
            pmps.append(entry(get, blk.dim, blk.n_weights))
    return json.dumps({"objective": problem.objective,
                       "normalization": problem.normalization,
                       "PositiveMatrixWithPrefactorArray": pmps})


def _sequence(problem):
    n = [blk.n_grid for blk in problem.sampled_blocks]
    first = [set(range(0, m, 7)) for m in n]
    grown = [a | {1, 2, m - 1} for a, m in zip(first, n)]
    pruned = [a - {0, 7, m - 1} for a, m in zip(grown, n)]
    readded = [a | {0, m - 1} for a, m in zip(pruned, n)]
    emptied = [set()] + readded[1:]
    return [first, grown, pruned, readded, emptied, first]


@pytest.mark.parametrize("parallel", [False, True])
def test_writer_matches_full_dump(tmp_path, parallel):
    path = _make(tmp_path)
    if parallel:
        problem = load_problem_parallel(path, PRECISION, procs=2, rescale=True)
    else:
        problem = load_problem(path)
    writer = emit_pmp.PmpWriter(problem, precision=PRECISION)
    out = tmp_path / "pmp.json"
    for active in _sequence(problem):
        writer.write(active, out)
        assert out.read_text() == _reference(problem, active, PRECISION)

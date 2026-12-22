"""BlockWorkers (the sampled numbers in worker processes) against LocalGrid (the
same numbers in this process): identical metadata, checks, residuals and PMP
text, on a synthetic problem with sampled blocks of sizes 1, 2 and 3, a
constant block, and z's that violate many points."""
from __future__ import annotations

import json
import os
import random
import signal

import pytest

from sliceloop import arbnum
from sliceloop.emit_pmp import PmpWriter
from sliceloop.grid import GridWorkerError, LocalGrid, load_problem_workers
from sliceloop.problem import load_problem_parallel
from sliceloop.violation import parse_z

PRECISION = 192
N_WEIGHTS = 4
DIMS = [2, 1, 3, 2, 2]


def _make(root):
    rng = random.Random(7)
    (root / "blocks").mkdir(parents=True)

    def sym(dim, draw):
        m = [[None] * dim for _ in range(dim)]
        for r in range(dim):
            for s in range(r, dim):
                m[r][s] = m[s][r] = draw()
        return m

    sampled = []
    for i, dim in enumerate(DIMS):
        n_grid = 30 + 7 * i
        per_n = [sym(dim, lambda: [repr(rng.uniform(-1, 1) * 10 ** rng.randint(-2, 2))
                                   for _ in range(n_grid)]) for _ in range(N_WEIGHTS)]
        samples = [[[per_n[n][r][s] for n in range(N_WEIGHTS)] for s in range(dim)]
                   for r in range(dim)]
        block = {"dim": dim, "grid_x": [repr(0.1 * k) for k in range(n_grid)],
                 "samples": samples, "initial_active": [0, n_grid // 2]}
        (root / "blocks" / f"s{i}.json").write_text(json.dumps(block))
        sampled.append({"label": f"s{i}", "file": f"blocks/s{i}.json"})
    per_n = [sym(2, lambda: repr(rng.uniform(1, 2))) for _ in range(N_WEIGHTS)]
    values = [[[per_n[n][r][s] for n in range(N_WEIGHTS)] for s in range(2)] for r in range(2)]
    (root / "blocks" / "c0.json").write_text(json.dumps({"dim": 2, "values": values}))
    problem = {"objective": ["0", "-1", "0", "0"], "normalization": ["1", "0", "0", "0"],
               "constant_blocks": [{"label": "c0", "file": "blocks/c0.json"}],
               "sampled_blocks": sampled}
    (root / "problem.json").write_text(json.dumps(problem))
    return root


@pytest.fixture
def precision():
    old = arbnum.precision()
    arbnum.set_precision(PRECISION)
    yield
    arbnum.set_precision(old)


def mpf(s):
    return arbnum.parse(str(s))


@pytest.fixture(params=[1, 2, 3, 8], ids=lambda p: f"procs{p}")
def pair(tmp_path, request, precision):
    path = _make(tmp_path / "problem")
    local = load_problem_parallel(path, PRECISION, procs=2, rescale=True)
    workers = load_problem_workers(path, PRECISION, procs=request.param, rescale=True)
    yield local, workers
    workers.grid.close()


def _zs():
    rng = random.Random(11)
    return [parse_z([repr(rng.uniform(-2, 2)) for _ in range(N_WEIGHTS)], PRECISION)
            for _ in range(3)]


def _actives(problem):
    rng = random.Random(3)
    return [set(rng.sample(range(blk.n_grid), 5)) for blk in problem.sampled_blocks]


def test_metadata_matches(pair):
    local, workers = pair
    assert workers.rescale_stats == local.rescale_stats
    for a, b in zip(local.constant_blocks, workers.constant_blocks):
        assert (a.label, a.dim, a.values_arb, a.scale_exp) == (b.label, b.dim, b.values_arb, b.scale_exp)
    for a, b in zip(local.sampled_blocks, workers.sampled_blocks):
        assert (a.label, a.dim, a.grid_x, a.initial_active, a.scale_exp, a.n_weights) == \
               (b.label, b.dim, b.grid_x, b.initial_active, b.scale_exp, b.n_weights)
        assert b.samples_arb is None


@pytest.mark.parametrize("absolute", [True, False])
def test_check_and_residuals_match(pair, absolute):
    local, workers = pair
    grid = LocalGrid(local)
    active = _actives(local)
    n_tips = 0
    for z in _zs():
        want = grid.check(z, active, mpf("1e-30"), 3, absolute)
        got = workers.grid.check(z, active, mpf("1e-30"), 3, absolute)
        assert got == want
        n_tips += sum(len(r.tips) for r in want)
        assert workers.grid.residuals(z, active) == grid.residuals(z, active)
    assert n_tips > 0   # the z's do violate points, so tips and eigenvalues are exercised


def test_pmp_text_matches(pair, tmp_path):
    local, workers = pair
    active = _actives(local)
    a = PmpWriter(local, precision=PRECISION)
    b = PmpWriter(workers, precision=PRECISION, grid=workers.grid)
    for step in range(2):
        a.write(active, tmp_path / "a.json")
        b.write(active, tmp_path / "b.json")
        assert (tmp_path / "a.json").read_text() == (tmp_path / "b.json").read_text()
        active = [x | {1, 2} for x in active]


def test_worker_errors_are_raised(tmp_path, precision):
    problem = load_problem_workers(_make(tmp_path / "problem"), PRECISION, procs=2)
    grid = problem.grid
    active = _actives(problem)
    try:
        with pytest.raises(GridWorkerError, match="ValueError"):
            grid.check(_zs()[0][:2], active, mpf(0), 3, True)    # z too short
        grid.check(_zs()[0], active, mpf(0), 3, True)            # the workers still answer
        os.kill(grid._procs[1].pid, signal.SIGKILL)
        with pytest.raises(GridWorkerError, match="ended unexpectedly"):
            grid.check(_zs()[0], active, mpf(0), 3, True)
    finally:
        grid.close()


def test_worker_dead_before_request(tmp_path, precision):
    """A worker that died before the request was sent (the send fails with
    BrokenPipeError) is reported as ended, and the other workers' answers do
    not linger: the next request to them gets its own answer."""
    problem = load_problem_workers(_make(tmp_path / "problem"), PRECISION, procs=2)
    grid = problem.grid
    active = _actives(problem)
    try:
        held = {j: x for j, x in enumerate(active) if grid._owner(j) == 0}
        want = grid._ask("residuals", held, _zs()[1])
        dead = grid._procs[1]
        os.kill(dead.pid, signal.SIGKILL)
        dead.join(timeout=10)
        with pytest.raises(GridWorkerError, match="ended unexpectedly"):
            grid.check(_zs()[0], active, mpf(0), 3, True)
        assert grid._ask("residuals", held, _zs()[1]) == want
    finally:
        grid.close()

"""The slack test behind in-run pruning and binding_points.json."""
from types import SimpleNamespace

import pytest

from sliceloop import arbnum
from sliceloop.violation import active_slack_min_eigs, binding_active_sets


@pytest.fixture(autouse=True)
def _precision():
    old = arbnum.precision()
    arbnum.set_precision(128)
    yield
    arbnum.set_precision(old)


def mpf(s):
    return arbnum.parse(str(s))


def _block(dim, rescaled=True):
    return SimpleNamespace(dim=dim, scale_exp=[[0] * dim] if rescaled else None)


def test_scalar_slack_binds_when_rescaled():
    # Rescaled: the 1x1 slack is read as it is.
    blocks = [_block(1)]
    slack = [["1e-20"], ["0.5"], ["2e-4"]]
    assert binding_active_sets(0, blocks, [{3, 7, 9}], slack, mpf("1e-3")) == [[3, 9]]


def test_scalar_slack_relative_to_largest_when_not_rescaled():
    blocks = [_block(1, rescaled=False)]
    slack = [["1e-20"], ["400"], ["0.2"]]
    rel = active_slack_min_eigs(0, blocks, [{3, 7, 9}], slack)[0]
    assert rel[7] == 1
    assert binding_active_sets(0, blocks, [{3, 7, 9}], slack, mpf("1e-3")) == [[3, 9]]


def test_matrix_slack_unchanged():
    # 2x2 packed (0,0),(0,1),(1,1): [[1,1],[1,1]] has eigenvalue 0, [[1,0],[0,1]] none.
    blocks = [_block(1), _block(2)]
    slack = [["0.5"], ["1", "1", "1"], ["1", "0", "1"]]
    assert binding_active_sets(0, blocks, [{4}, {1, 2}], slack, mpf("1e-3")) == [[], [1]]

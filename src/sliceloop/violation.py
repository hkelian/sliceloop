"""The grid check: F_j(x_k) from z, its smallest eigenvalue, the tips of each
sampled block; and the reading of the active points' dual slack.

Everything runs on arb balls at the working precision (arbnum.py): no double
between the solver's z and a violation decision.  A point is proved positive
definite on balls (arbnum.proved_pd); for the others the smallest eigenvalue
is computed and compared with the threshold as an exact number, so the same
input always gives the same tips.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

from flint import arb, arb_mat

from .arbnum import ZERO, min_eig, mid, parse, proved_pd, sup_abs
from .problem import ConstantBlock, SampledBlock


@dataclass
class TipSearchResult:
    """find_negative_tips' answer: the tips, and diagnostics for the log."""
    tips: list[int]                         # grid indices, at most k_add_per_block
    tips_with_lam: list[tuple]              # [(k, lam_min), ...] in the order of tips
    n_inactive: int
    scale_max: arb                          # largest sup|F| over the inactive points
    threshold: arb                          # a point is violated below it (negative)
    worst_lam: arb                          # smallest lambda_min among the points not proved PD
    worst_k: int                            # its grid index; -1 if every point was proved PD
    n_runs: int                             # violated runs found, before the k_add_per_block cap
    n_cholesky_pass: int = 0                # points proved positive definite
    n_eigsy: int = 0                        # points whose lambda_min was computed
    # Every violated run, its grid indices ascending, in grid order.
    runs: list = field(default_factory=list)
    # With fill_width: the other points of each chosen tip's run, when the run
    # is at most fill_width wide; ascending, disjoint from tips.
    filled: list[int] = field(default_factory=list)


# ----------------------------------------------------------------------------
# F at the grid points
# ----------------------------------------------------------------------------

def z_column(z: list) -> arb_mat:
    return arb_mat(len(z), 1, z)


def _check_len(n_weights: int, z: list) -> None:
    if len(z) != n_weights:
        raise ValueError(f"z has {len(z)} components, expected {n_weights}")


def sampled_F_entries(block: SampledBlock, z: list) -> dict:
    """{(r, s): [F_rs(x_k) for every grid point k]} for r <= s: one product of
    the entry's coefficient matrix with z each.  z is the full (N+1)-vector, z_0
    included: the n=0 term is multiplied by z_0 rather than assuming z_0 = 1."""
    if block.samples_arb is None:
        raise RuntimeError(f"SampledBlock {block.label!r} not materialized; "
                           f"call Problem.materialize(precision) first")
    _check_len(block.n_weights, z)
    zc = z_column(z)
    arr = block.samples_arb
    return {(r, s): (arr[r][s] * zc).entries()
            for r in range(block.dim) for s in range(r, block.dim)}


def point_F(entries: dict, dim: int, k: int) -> list:
    """F(x_k) as a dim x dim list of lists, upper triangle filled."""
    F = [[None] * dim for _ in range(dim)]
    for r in range(dim):
        for s in range(r, dim):
            F[r][s] = entries[(r, s)][k]
    return F


def constant_F(block: ConstantBlock, z: list) -> list:
    """F of a constant block, upper triangle filled."""
    if block.values_arb is None:
        raise RuntimeError(f"ConstantBlock {block.label!r} not materialized; "
                           f"call Problem.materialize(precision) first")
    _check_len(block.values_arb[0][0].ncols(), z)
    zc = z_column(z)
    F = [[None] * block.dim for _ in range(block.dim)]
    for r in range(block.dim):
        for s in range(r, block.dim):
            F[r][s] = (block.values_arb[r][s] * zc)[0, 0]
    return F


def F_matrix(block, k: int | None, z: list) -> list:
    """F of a constant block (k None) or of grid point k of a sampled block,
    as a dim x dim list of lists with the upper triangle filled."""
    if isinstance(block, ConstantBlock):
        if k is not None:
            raise ValueError("ConstantBlock does not accept a k argument")
        return constant_F(block, z)
    if isinstance(block, SampledBlock):
        if k is None:
            raise ValueError("SampledBlock requires a grid index k")
        return point_F(sampled_F_entries(block, z), block.dim, k)
    raise TypeError(f"Unknown block type {type(block)}")


def min_eigenvalue(F: list) -> arb:
    """Smallest eigenvalue of a symmetric F (F_matrix's layout), exact."""
    return min_eig(F, len(F))


# ----------------------------------------------------------------------------
# Tip search for one sampled block
# ----------------------------------------------------------------------------

def find_negative_tips(
    block: SampledBlock,
    active: set[int],
    z: list,
    *,
    tol_rel: arb,
    k_add_per_block: int,
    absolute: bool = False,
    fill_width: int = 0,
) -> TipSearchResult:
    """The tips of one sampled block: its violated inactive points, one per run,
    at most k_add_per_block, most negative first.  With fill_width > 0, a chosen
    tip whose run is at most fill_width points wide also brings the rest of its
    run (`filled`); the cap counts runs, not points.

    Violated:
      absolute=True  : lambda_min(F(x_k)) < -tol_rel.  For a rescaled problem,
                       whose coordinates are those in which the inner solver's
                       own error thresholds are absolute.
      absolute=False : lambda_min(F(x_k)) < -tol_rel * max_k' sup|F(x_k')|,
                       relative to the block's largest entry.

    A run is a maximal stretch of consecutive inactive grid indices that are
    all violated; an active point or a point that is not violated ends it.
    Its tip is its most negative point.
    """
    n = block.n_grid
    inactive = [k for k in range(n) if k not in active]
    if not inactive:
        return TipSearchResult([], [], 0, ZERO, ZERO, ZERO, -1, 0)

    entries = sampled_F_entries(block, z)
    dim = block.dim
    # Only for the points not proved positive definite.
    lam: dict[int, arb] = {}
    scale_max = ZERO
    worst_lam = None
    worst_k = -1
    n_pd = 0
    for k in inactive:
        F = point_F(entries, dim, k)
        s = sup_abs(F, dim)
        if s > scale_max:
            scale_max = s
        # A positive definite point cannot be a tip: the threshold is negative.
        if proved_pd(F, dim):
            n_pd += 1
            continue
        lam_k = min_eig(F, dim)
        lam[k] = lam_k
        if worst_lam is None or lam_k < worst_lam:
            worst_lam = lam_k
            worst_k = k
    if scale_max == 0:
        scale_max = arb(1)
    threshold = -tol_rel if absolute else mid(-tol_rel * scale_max)

    runs: list[list[int]] = []
    tips: list[tuple] = []   # (lambda_min, k) per run
    prev_k: int | None = None
    for k in inactive:
        if k in lam and lam[k] < threshold:
            if prev_k is not None and k == prev_k + 1:
                runs[-1].append(k)
            else:
                runs.append([k])
            prev_k = k
        else:
            prev_k = None
    run_of: dict[int, list[int]] = {}
    for members in runs:
        tip = min(((lam[k], k) for k in members), key=_lam_key)
        tips.append(tip)
        run_of[tip[1]] = members

    n_runs = len(tips)
    tips.sort(key=_lam_key)  # most-negative first
    chosen = tips[:k_add_per_block]
    filled = sorted(k for _, tip in chosen if 0 < len(run_of[tip]) <= fill_width
                    for k in run_of[tip] if k != tip)
    return TipSearchResult(
        tips=[k for _, k in chosen],
        tips_with_lam=[(k, lam_v) for lam_v, k in chosen],
        n_inactive=len(inactive),
        scale_max=scale_max,
        threshold=threshold,
        worst_lam=worst_lam if worst_lam is not None else ZERO,
        worst_k=worst_k,
        n_runs=n_runs,
        n_cholesky_pass=n_pd,
        n_eigsy=len(lam),
        runs=runs,
        filled=filled,
    )


def _lam_key(t: tuple) -> "_LamKey":
    """Order (lambda, k) pairs by lambda, then k: lambdas are exact numbers,
    so a float of each is not enough to break near ties."""
    return _LamKey(t)


class _LamKey:
    __slots__ = ("lam", "k")

    def __init__(self, t: tuple):
        self.lam, self.k = t

    def __lt__(self, other: "_LamKey") -> bool:
        if self.lam < other.lam:
            return True
        if other.lam < self.lam:
            return False
        return self.k < other.k


def sampled_block_residual(
    block: SampledBlock,
    active: set[int],
    z: list,
) -> tuple[arb, int]:
    """The smallest lambda_min(F) over the inactive grid points and its grid
    index; (0, -1) when every point is active."""
    inactive = [k for k in range(block.n_grid) if k not in active]
    if not inactive:
        return ZERO, -1
    entries = sampled_F_entries(block, z)
    worst_lam = None
    worst_k = -1
    for k in inactive:
        lam = min_eig(point_F(entries, block.dim, k), block.dim)
        if worst_lam is None or lam < worst_lam:
            worst_lam = lam
            worst_k = k
    return worst_lam, worst_k


def constant_block_residual(block: ConstantBlock, z: list) -> arb:
    """lambda_min(F) for a constant block."""
    return min_eig(constant_F(block, z), block.dim)


def parse_z(z_strings: Iterable[str], bits: int | None = None) -> list:
    """The inner solver's z (the full (N+1)-vector, z_0 included) as exact
    balls at `bits` (default: the working precision), like the samples."""
    return [parse(s, bits) for s in z_strings]


# ----------------------------------------------------------------------------
# Binding or inert active points, from the dual slack c_minus_By of a solve
#
# An active point binds when its slack's smallest relative eigenvalue is about
# 0 and is inert when it is well above.  The slack covers exactly the active
# points, which are the only ones pruning or the seed can drop, so no F is
# rebuilt here.
# ----------------------------------------------------------------------------

def rel_min_eig_packed(flat: list, dim: int) -> arb:
    """min-eig(M) / max|M_ij| of a symmetric matrix stored as a c_minus_By
    block: its dim*(dim+1)/2 number strings in column-major packed upper
    triangle order (LAPACK 'U'): (0,0),(0,1),(1,1),(0,2),(1,2),(2,2),...
    Row-major would read the same for dim <= 2 only.  At the working precision.
    """
    expected = dim * (dim + 1) // 2
    if len(flat) != expected:
        raise ValueError(
            f"c_minus_By block has {len(flat)} entries, expected "
            f"{expected} for dim={dim} (packed upper triangle)"
        )
    M = [[None] * dim for _ in range(dim)]
    it = iter(flat)
    scale = ZERO
    for j in range(dim):
        for i in range(j + 1):
            v = parse(next(it))
            M[i][j] = v
            if abs(v) > scale:
                scale = abs(v)
    if scale == 0:
        scale = arb(1)
    return mid(min_eig(M, dim) / scale)


def active_slack_min_eigs(
    n_constant_blocks: int,
    cp_blocks: list,
    active: list,
    c_minus_By: list,
) -> list:
    """Per sampled block, {grid_index: smallest relative eigenvalue of its
    slack} over its active points.

    Relative to what: for dim >= 2, the slack's own largest entry
    (rel_min_eig_packed).  A 1x1 slack v has no scale of its own (v / |v| is 1
    for every v > 0, so no 1x1 point would ever bind): it is taken as it is
    when the block is rescaled (scale_exp set), where the pencil's
    coefficients are of order 1, and relative to the block's largest
    active slack otherwise.

    c_minus_By lists the blocks in the order emit_pmp wrote them: the
    n_constant_blocks constant blocks, then each sampled block's active grid
    indices ascending.  `active` must be the active sets of that solve, in the
    order of cp_blocks.
    """
    slack_per_block: list = []
    idx = n_constant_blocks
    for blk, act in zip(cp_blocks, active):
        ks = sorted(act)
        flats = c_minus_By[idx:idx + len(ks)]
        idx += len(ks)
        if blk.dim == 1:
            slacks = _scalar_slacks(ks, flats, rescaled=blk.scale_exp is not None)
        else:
            slacks = {k: rel_min_eig_packed(f, blk.dim) for k, f in zip(ks, flats)}
        slack_per_block.append(slacks)
    if idx != len(c_minus_By):
        raise ValueError(
            f"c_minus_By has {len(c_minus_By)} blocks but the constant + active "
            f"points account for {idx}; block-order/active-set mismatch"
        )
    return slack_per_block


def _scalar_slacks(ks: list, flats: list, *, rescaled: bool) -> dict:
    """{k: v} for 1x1 slacks [v] (active_slack_min_eigs' contract for dim 1)."""
    for f in flats:
        if len(f) != 1:
            raise ValueError(
                f"c_minus_By block has {len(f)} entries, expected 1 for dim=1")
    vals = [parse(f[0]) for f in flats]
    scale = arb(1)
    if not rescaled:
        scale = ZERO
        for v in vals:
            if abs(v) > scale:
                scale = abs(v)
        if scale == 0:
            scale = arb(1)
    return {k: mid(v / scale) for k, v in zip(ks, vals)}


def binding_active_sets(
    n_constant_blocks: int,
    cp_blocks: list,
    active: list,
    c_minus_By: list,
    tol: arb,
) -> list:
    """Per sampled block, the sorted active grid indices whose slack's relative
    smallest eigenvalue is at most tol (active_slack_min_eigs' contract)."""
    return [
        sorted(k for k, v in slacks.items() if v <= tol)
        for slacks in active_slack_min_eigs(
            n_constant_blocks, cp_blocks, active, c_minus_By)
    ]

"""Write the intermediate PMP: SDPB's polynomial-matrix-program JSON with
every polynomial a constant (degree 0, prefactor 1), which every inner solver
reads.  Each constant block and each active grid point is one
PositiveMatrixWithPrefactor entry.

The order of the entries is a contract (violation.active_slack_min_eigs reads
the slack by it): constant blocks in problem.json order, then the sampled
blocks in problem.json order, each with its active grid indices ascending.

Numbers are the problem's strings when they exist, else the arrays formatted
at `precision` bits (parallel load, or rescaling): MPFR's digits, rounded to
nearest, as 'd.ddd...e<exp>' (arbnum.pmp_text).
"""
from __future__ import annotations

import json
from pathlib import Path

from .arbnum import pmp_digits, pmp_text
from .problem import Problem


PREFACTOR_ONE = {"base": "1", "constant": "1", "poles": []}


def _entry(polys: list) -> dict:
    """One PMP entry from polys[r][s] = [the N+1 number texts]."""
    return {
        "prefactor": PREFACTOR_ONE,
        "polynomials": [[[[v] for v in polys_rs] for polys_rs in row] for row in polys],
    }


def _no_fmt(label):
    raise ValueError(
        f"block {label!r} has no raw strings (parallel load, or rescaling); "
        f"the PMP writer needs precision= to format its numbers")


def _formatter(precision: int | None):
    """The text of an exact ball with enough digits to read back as the same
    `precision`-bit number (arbnum.pmp_text); None without a precision."""
    if precision is None:
        return None
    n = pmp_digits(precision)
    return lambda x: pmp_text(x, n)


def _rows_text(arr: list, dim: int, row: int, fmt) -> list:
    """[r][s] -> texts of row `row` of each entry's arb_mat; mirrored entries
    that share one matrix are formatted once."""
    done: dict = {}
    out = [[None] * dim for _ in range(dim)]
    for r in range(dim):
        for s in range(dim):
            m = arr[r][s]
            t = done.get(id(m))
            if t is None:
                t = done[id(m)] = [fmt(m[row, n]) for n in range(m.ncols())]
            out[r][s] = t
    return out


def constant_entry_text(blk, fmt=None) -> str:
    """The JSON text of a constant block's entry: from its strings when they
    exist, else its numbers formatted by `fmt` (_formatter)."""
    if blk.values is not None:
        polys = blk.values
    else:
        polys = _rows_text(blk.values_arb, blk.dim, 0, fmt or _no_fmt(blk.label))
    return json.dumps(_entry(polys))


def sample_entry_text(blk, k: int, fmt=None) -> str:
    """The JSON text of grid point k's entry: from the block's strings when
    they exist, else its numbers formatted by `fmt` (_formatter)."""
    if blk._samples is not None:
        S = blk._samples
        polys = [[[S[r][s][n][k] for n in range(len(S[r][s]))] for s in range(blk.dim)]
                 for r in range(blk.dim)]
    else:
        polys = _rows_text(blk.samples_arb, blk.dim, k, fmt or _no_fmt(blk.label))
    return json.dumps(_entry(polys))


def sample_entry_texts(blocks, wanted: dict, precision: int | None) -> dict:
    """{j: {k: text}} for wanted = {j: grid indices} over blocks[j] (a list,
    or {j: block})."""
    fmt = _formatter(precision)
    return {j: {k: sample_entry_text(blocks[j], k, fmt) for k in ks}
            for j, ks in wanted.items()}


class PmpWriter:
    """Writes the PMP of successive active sets of one problem.  Each entry's
    JSON text is made once and kept while its point stays active, since only
    the active sets change between outer iterations; the file is the same,
    byte for byte, as json.dump of the whole tree (default separators).
    Memory: about one PMP file's worth of text, for the current active sets.
    """

    def __init__(self, problem: Problem, precision: int | None = None, grid=None):
        """`precision` (bits) is needed only when a block's strings are gone.
        `grid` (grid.py) makes the sampled entries' text where the numbers
        live; None: from the problem's own blocks."""
        self._problem = problem
        self._precision = precision
        self._grid = grid
        fmt = _formatter(precision)
        self._head = (
            '{"objective": ' + json.dumps(problem.objective)
            + ', "normalization": ' + json.dumps(problem.normalization)
            + ', "PositiveMatrixWithPrefactorArray": [')
        self._constant = [constant_entry_text(blk, fmt) for blk in problem.constant_blocks]
        self._sampled: list[dict[int, str]] = [{} for _ in problem.sampled_blocks]

    def write(self, active_per_cp_block: list[set[int]], path: str | Path) -> None:
        """Write the PMP of the given active sets (one set per sampled block,
        in problem.sampled_blocks' order) to `path`."""
        blocks = self._problem.sampled_blocks
        if len(active_per_cp_block) != len(blocks):
            raise ValueError(
                f"active_per_cp_block has {len(active_per_cp_block)} entries, "
                f"problem has {len(blocks)} sampled blocks"
            )
        missing = {j: [k for k in sorted(active) if k not in old]
                   for j, (active, old) in enumerate(zip(active_per_cp_block, self._sampled))}
        missing = {j: ks for j, ks in missing.items() if ks}
        if self._grid is not None:
            new = self._grid.entry_texts(missing, self._precision)
        else:
            new = sample_entry_texts(blocks, missing, self._precision)
        self._sampled = [
            {k: old[k] if k in old else new[j][k] for k in sorted(active)}
            for j, (active, old) in enumerate(zip(active_per_cp_block, self._sampled))]

        with open(path, "w") as f:
            f.write(self._head)
            sep = ""
            for text in self._constant:
                f.write(sep)
                f.write(text)
                sep = ", "
            for entries in self._sampled:
                for text in entries.values():
                    f.write(sep)
                    f.write(text)
                    sep = ", "
            f.write("]}")


def write_intermediate_pmp(
    problem: Problem,
    active_per_cp_block: list[set[int]],
    path: str | Path,
    precision: int | None = None,
) -> None:
    """Write the PMP of the given active sets (one set per sampled block, in
    problem.sampled_blocks' order) to `path`.  `precision` (bits) is needed
    only when a block's strings are gone.  For a run, keep one PmpWriter.
    """
    PmpWriter(problem, precision).write(active_per_cp_block, path)

"""Load a problem: problem.json and its block files (format: schema.json, docs/input-format.md).

Two paths: load_problem keeps the number strings and materialize converts
them in this process; load_problem_parallel converts in worker processes and
drops the strings (grid.load_problem_workers does the same and leaves the
sampled numbers in the workers).  Both convert with _block_arrays, to the same
exact arb balls (arbnum.py).  Downstream code must not assume the strings
exist: emit_pmp formats from the arrays when they are gone.

The arrays: per block entry (r, s), one arb_mat with a row per grid point (a
single row for a constant block) and a column per weight n.  When the file
gives (s, r) the same numbers as (r, s), the two share one matrix.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class ConstantBlock:
    label: str
    dim: int
    # values[r][s][n]: number strings; None once dropped (parallel load, rescaling)
    values: list[list[list[str]]]
    # values_arb[r][s]: arb_mat 1 x (N+1), after materialization
    values_arb: Optional[list] = None
    # Block-rescaling exponents [e_1..e_dim] (rescale.py) when the *_arb array
    # holds the rescaled pencil ~M = D M D, D = diag(2^-e_a/2); None = unscaled.
    scale_exp: Optional[list[int]] = None


@dataclass
class SampledBlock:
    label: str
    dim: int
    file_path: Path
    # 0-based grid indices: the problem.json entry's initial_active_override,
    # else the block file's initial_active, else None (the driver raises only
    # if a run needs it: no seed, or seed_fallback "defaults").
    initial_active: Optional[set[int]]
    _grid_x: Optional[list[str]] = field(default=None, repr=False)
    _samples: Optional[list[list[list[list[str]]]]] = field(default=None, repr=False)
    # samples_arb[r][s]: arb_mat n_grid x (N+1), after materialization
    samples_arb: Optional[list] = None
    # Block-rescaling exponents per grid point, scale_exp[k] = [e_1..e_dim]
    # (rescale.py) when samples_arb holds the rescaled pencils; None = unscaled.
    scale_exp: Optional[list[list[int]]] = None
    # N+1, set when the block's numbers live in a worker process (grid.py).
    _n_weights: Optional[int] = field(default=None, repr=False)

    def _ensure_loaded(self) -> None:
        if self._samples is not None:
            return
        # `_grid_x` set and `_samples` None means the strings were dropped on
        # purpose (parallel load, or rescaling: they would be unscaled).
        # Reloading them would hand out stale numbers and several times the
        # memory of the arrays.
        # A block with both None has never been read and loads normally.
        if self._grid_x is not None:
            raise RuntimeError(
                f"block {self.label!r}: the raw sample strings were intentionally "
                f"dropped (parallel load, or block rescaling at materialization); "
                f"reloading them is a memory bug and would bypass the rescaling. "
                f"Use samples_arb for values and the cached grid_x/n_grid for the grid."
            )
        with open(self.file_path) as f:
            data = json.load(f)
        if data["dim"] != self.dim:
            raise ValueError(f"{self.file_path}: dim mismatch ({data['dim']} vs {self.dim})")
        self._grid_x = data["grid_x"]
        self._samples = data["samples"]

    @property
    def grid_x(self) -> list[str]:
        # Not through _ensure_loaded when the grid is there: the strings may
        # have been dropped on purpose.
        if self._grid_x is None:
            self._ensure_loaded()
        assert self._grid_x is not None
        return self._grid_x

    @property
    def samples(self) -> list[list[list[list[str]]]]:
        self._ensure_loaded()
        assert self._samples is not None
        return self._samples

    @property
    def n_grid(self) -> int:
        return len(self.grid_x)

    @property
    def n_weights(self) -> int:
        """The number of pencil coefficients n = 0..N, i.e. N+1, from the strings
        or, when they were dropped, from the arrays."""
        if self._n_weights is not None:
            return self._n_weights
        if self._samples is not None:
            return len(self._samples[0][0])
        if self.samples_arb is not None:
            return self.samples_arb[0][0].ncols()
        return len(self.samples[0][0])  # neither present: lazy-load strings from file


@dataclass
class Problem:
    objective: list[str]
    normalization: list[str]
    constant_blocks: list[ConstantBlock]
    sampled_blocks: list[SampledBlock]
    root_dir: Path
    # True once the *_arb arrays hold the rescaled pencils: everything
    # downstream (emit, F, residuals, c_minus_By) is then in rescaled
    # coordinates.  rescale_stats: label -> rescale.py's diagnostics.
    rescaled: bool = False
    rescale_stats: dict = field(default_factory=dict)
    # Bits the *_arb arrays were converted at; None while the numbers are
    # strings only (load_problem, before materialize).
    converted_at: Optional[int] = None
    # Where the sampled blocks' numbers live when not in this process
    # (grid.BlockWorkers); None: in the blocks' own arrays (grid.LocalGrid).
    grid: Optional[object] = field(default=None, repr=False)

    def close(self) -> None:
        """Stop the worker processes that hold the sampled blocks, if any; the
        problem cannot be solved again after it."""
        if self.grid is not None:
            self.grid.close()

    def __enter__(self) -> "Problem":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    @property
    def n_y(self) -> int:
        """Length of the dual vector y, including y_0 fixed by normalization."""
        return len(self.objective)

    def materialize(self, precision: int, rescale: bool = False) -> None:
        """Fill the *_arb arrays from the strings at `precision` bits; sets
        the working precision (arbnum.set_precision) and does not restore it.

        rescale=True also rescales the arrays (rescale.py), records the
        exponents on each block and drops the strings, which no longer match."""
        for blk in self.constant_blocks:
            arr, exps, stats = _block_arrays("const", blk.dim, blk.values, precision, rescale)
            blk.values_arb = arr
            if rescale:
                blk.scale_exp, self.rescale_stats[blk.label] = exps, stats
                blk.values = None
        for blk in self.sampled_blocks:
            arr, exps, stats = _block_arrays("grid", blk.dim, blk.samples, precision, rescale)
            blk.samples_arb = arr
            if rescale:
                blk.scale_exp, self.rescale_stats[blk.label] = exps, stats
                blk._samples = None
        self.rescaled = rescale
        self.converted_at = precision

    # Legacy name, kept so existing callers keep working.
    materialize_mpf = materialize

    def rescale_summary(self) -> tuple[list[str], list[str]]:
        """(per-block summary lines, warnings) for a rescaled problem; runs the
        [1/2, 2) diagonal gate (raises on violation).  Empty lists if unscaled."""
        from .rescale import check_stats, summary_line
        lines, warnings = [], []
        if not self.rescaled:
            return lines, warnings
        for blk in [*self.constant_blocks, *self.sampled_blocks]:
            st = self.rescale_stats[blk.label]
            lines.append(summary_line(blk.label, blk.dim, st))
            w = check_stats(blk.label, st)
            if w:
                warnings.append(w)
        return lines, warnings


SAMPLED_KEY = "sampled_blocks"


def _sampled_entries(m: dict, problem_path: Path) -> list:
    """The sampled-block entries of a problem.json."""
    if SAMPLED_KEY not in m:
        raise ValueError(f"{problem_path}: no {SAMPLED_KEY!r} list")
    return m[SAMPLED_KEY]


def load_problem(problem_path: str | Path) -> Problem:
    """Load a problem from problem.json (or a directory containing it)."""
    problem_path = Path(problem_path)
    if problem_path.is_dir():
        problem_path = problem_path / "problem.json"
    root = problem_path.parent

    with open(problem_path) as f:
        m = json.load(f)

    constant_blocks = []
    for entry in m.get("constant_blocks", []):
        block_path = root / entry["file"]
        with open(block_path) as f:
            blk = json.load(f)
        constant_blocks.append(ConstantBlock(
            label=entry["label"],
            dim=blk["dim"],
            values=blk["values"],
        ))

    cp_blocks = []
    for entry in _sampled_entries(m, problem_path):
        block_path = root / entry["file"]
        with open(block_path) as f:
            blk = json.load(f)
        override = entry.get("initial_active_override")
        baked = blk.get("initial_active")
        active = (set(override) if override is not None
                  else set(baked) if baked is not None else None)
        cp_blocks.append(SampledBlock(
            label=entry["label"],
            dim=blk["dim"],
            file_path=block_path,
            initial_active=active,
            _grid_x=blk["grid_x"],
            _samples=blk["samples"],
        ))

    return Problem(
        objective=m["objective"],
        normalization=m["normalization"],
        constant_blocks=constant_blocks,
        sampled_blocks=cp_blocks,
        root_dir=root,
    )


def _block_arrays(kind: str, dim: int, strings: list, precision: int,
                  rescale: bool) -> tuple:
    """(arr, exps, stats): a block's numbers as exact balls at `precision`
    bits, rescaled if asked (exps, stats as rescale.py returns them, else
    None), in arr[r][s] = arb_mat (module docstring).  strings[r][s][n] for a
    constant block ("const"), strings[r][s][n][k] for a sampled one."""
    from flint import arb_mat
    from .arbnum import parse_pair, from_pair, set_precision
    set_precision(precision)   # rescaling's exact shifts need it

    def conv(x):
        return [conv(y) for y in x] if isinstance(x, list) else from_pair(*parse_pair(x, precision))

    def copy(x):
        return [copy(y) for y in x] if isinstance(x, list) and x and isinstance(x[0], list) else list(x)

    # Parse each pair of mirrored entries once when their strings agree; the
    # copy keeps the rescaling from shifting one list twice.
    same = [[strings[r][s] == strings[s][r] for s in range(dim)] for r in range(dim)]
    nums = [[None] * dim for _ in range(dim)]
    for r in range(dim):
        for s in range(dim):
            if s < r and same[s][r]:
                nums[r][s] = copy(nums[s][r])
            else:
                nums[r][s] = conv(strings[r][s])
    exps = stats = None
    if rescale:
        from .rescale import equilibrate_samples, equilibrate_values
        if kind == "const":
            exps, stats = equilibrate_values(nums, dim)
        else:
            exps, stats = equilibrate_samples(nums, dim, len(nums[0][0][0]))
    arr = [[None] * dim for _ in range(dim)]
    for r in range(dim):
        for s in range(dim):
            if s < r and same[s][r]:
                arr[r][s] = arr[s][r]
            elif kind == "const":
                arr[r][s] = arb_mat(1, len(nums[r][s]), nums[r][s])
            else:
                per_n = nums[r][s]
                n_grid = len(per_n[0])
                arr[r][s] = arb_mat(n_grid, len(per_n),
                                    [per_n[n][k] for k in range(n_grid) for n in range(len(per_n))])
            nums[r][s] = None
    return arr, exps, stats


def _convert_block_worker(task):
    """Read one block file and convert it (_block_arrays).  The strings stay
    in the worker: only the arrays are sent back.

    task = (kind, label, file_path, precision, override, rescale); returns
    (kind, label, dim, arr, grid_x, active, exps, stats).
    """
    kind, label, file_path, precision, override, rescale = task
    with open(file_path) as f:
        data = json.load(f)
    dim = data["dim"]
    if kind == "const":
        arr, exps, stats = _block_arrays(kind, dim, data["values"], precision, rescale)
        return (kind, label, dim, arr, None, None, exps, stats)
    grid_x = data["grid_x"]
    active = list(override) if override is not None else data.get("initial_active")
    samples = data["samples"]
    del data
    arr, exps, stats = _block_arrays(kind, dim, samples, precision, rescale)
    return (kind, label, dim, arr, grid_x, active, exps, stats)


def _parallel_tasks(problem_path: str | Path, precision: int, rescale: bool):
    """The manifest of a problem and one _convert_block_worker task per block
    file: (m, root, const_entries, sampled_entries, const_tasks, sampled_tasks)."""
    problem_path = Path(problem_path)
    if problem_path.is_dir():
        problem_path = problem_path / "problem.json"
    root = problem_path.parent
    with open(problem_path) as f:
        m = json.load(f)
    const_entries = m.get("constant_blocks", [])
    cp_entries = _sampled_entries(m, problem_path)
    const_tasks = [("const", e["label"], root / e["file"], precision, None, rescale)
                   for e in const_entries]
    cp_tasks = [("grid", e["label"], root / e["file"], precision,
                 e.get("initial_active_override"), rescale)
                for e in cp_entries]
    return m, root, const_entries, cp_entries, const_tasks, cp_tasks


def _assemble_parallel(m: dict, root: Path, const_entries: list, cp_entries: list,
                       results: dict, rescale: bool, precision: int) -> Problem:
    """The Problem from _convert_block_worker's results by label.  A sampled
    block whose arr is None keeps its numbers elsewhere (grid.py) and gets its
    n_weights from the result's last field."""
    rescale_stats: dict = {}
    constant_blocks = []
    for e in const_entries:
        dim, arr, _, _, exps, stats, _ = results[e["label"]]
        blk = ConstantBlock(label=e["label"], dim=dim, values=None)
        blk.values_arb = arr
        blk.scale_exp = exps
        if stats is not None:
            rescale_stats[e["label"]] = stats
        constant_blocks.append(blk)

    cp_blocks = []
    for e in cp_entries:
        dim, arr, grid_x, active, exps, stats, n_weights = results[e["label"]]
        blk = SampledBlock(
            label=e["label"], dim=dim, file_path=root / e["file"],
            initial_active=set(active) if active is not None else None,
            _grid_x=grid_x, _samples=None,
            _n_weights=n_weights if arr is None else None)
        blk.samples_arb = arr
        blk.scale_exp = exps
        if stats is not None:
            rescale_stats[e["label"]] = stats
        cp_blocks.append(blk)

    return Problem(
        objective=m["objective"], normalization=m["normalization"],
        constant_blocks=constant_blocks, sampled_blocks=cp_blocks,
        root_dir=root, rescaled=rescale, rescale_stats=rescale_stats,
        converted_at=precision)


def load_problem_parallel(problem_path: str | Path, precision: int,
                          procs: Optional[int] = None,
                          rescale: bool = False) -> Problem:
    """load_problem(path) then materialize(precision, rescale), with one
    forked worker task per block file, the strings dropped (samples, values =
    None).  procs None: one per core, at
    most one per block.
    """
    from multiprocessing import get_context

    m, root, const_entries, cp_entries, const_tasks, cp_tasks = \
        _parallel_tasks(problem_path, precision, rescale)
    tasks = const_tasks + cp_tasks
    if procs is None:
        procs = min(len(tasks), os.cpu_count() or 1)
    procs = max(1, min(procs, len(tasks)))

    results = {}
    ctx = get_context("fork")
    with ctx.Pool(procs) as pool:
        for kind, label, dim, arr, grid_x, active, exps, stats in \
                pool.imap_unordered(_convert_block_worker, tasks):
            results[label] = (dim, arr, grid_x, active, exps, stats, None)
    return _assemble_parallel(m, root, const_entries, cp_entries, results, rescale, precision)

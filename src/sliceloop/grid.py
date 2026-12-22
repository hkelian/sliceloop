"""Where the sampled blocks' numbers live, and what is computed over them: the
grid check, the final residuals, the PMP text of grid points.

LocalGrid computes over the Problem's own arrays.  BlockWorkers keeps the
sampled numbers in worker processes, each holding a fixed share of the blocks
for the whole run, so the driver's process holds none of the grid and the
check runs on several cores.  The workers load their blocks themselves: a
process forked from one that holds the grid would copy every page it reads, since
reading a Python number writes its reference count.

Both run the same code (violation.find_negative_tips,
violation.sampled_block_residual, emit_pmp.sample_entry_text) at the driver's
working precision (sent with every request), so their answers are identical.
Balls cross the pipes exactly (arbnum's pickling).
"""
from __future__ import annotations

import traceback
from pathlib import Path
from typing import Optional

from . import arbnum
from .emit_pmp import sample_entry_texts
from .problem import (Problem, SampledBlock, _assemble_parallel,
                      _convert_block_worker, _parallel_tasks, load_problem_parallel)
from .violation import find_negative_tips, sampled_block_residual


# Each request's handler: (the blocks held, {j: this block's part}, *args) -> {j: answer}.

def _check(blocks: dict, active: dict, z: list, tol, k_add_per_block: int,
           absolute: bool, fill_width: int = 0) -> dict:
    return {j: find_negative_tips(blocks[j], act, z, tol_rel=tol,
                                  k_add_per_block=k_add_per_block, absolute=absolute,
                                  fill_width=fill_width)
            for j, act in active.items()}


def _residuals(blocks: dict, active: dict, z: list) -> dict:
    return {j: sampled_block_residual(blocks[j], act, z) for j, act in active.items()}


class LocalGrid:
    """The sampled numbers in this process, in the Problem's blocks."""

    def __init__(self, problem: Problem):
        self._blocks = dict(enumerate(problem.sampled_blocks))

    def check(self, z: list, active: list, tol, k_add_per_block: int,
              absolute: bool, fill_width: int = 0) -> list:
        """Per sampled block, find_negative_tips' result for its active set."""
        out = _check(self._blocks, dict(enumerate(active)), z, tol,
                     k_add_per_block, absolute, fill_width)
        return [out[j] for j in range(len(active))]

    def residuals(self, z: list, active: list) -> list:
        """Per sampled block, sampled_block_residual's (worst λ_min, k)."""
        out = _residuals(self._blocks, dict(enumerate(active)), z)
        return [out[j] for j in range(len(active))]

    def entry_texts(self, wanted: dict, precision: Optional[int]) -> dict:
        """{j: {k: PMP entry text}} for wanted = {j: grid indices}."""
        return sample_entry_texts(self._blocks, wanted, precision)

    def close(self) -> None:
        pass


# ----------------------------------------------------------------------------
# Worker processes
# ----------------------------------------------------------------------------

def _worker_main(conn, tasks: list) -> None:
    """Load the given blocks, reply with what the driver's Problem needs, then
    answer requests until "close" or the pipe ends.  tasks: [(j, task)], j the
    sampled block's index, or None for a constant block (sent back whole)."""
    held: dict = {}
    try:
        loaded = []
        for j, task in tasks:
            kind, label, dim, arr, grid_x, active, exps, stats = _convert_block_worker(task)
            n_weights = arr[0][0].ncols()
            if j is None:
                loaded.append((label, (dim, arr, None, None, exps, stats, n_weights)))
                continue
            blk = SampledBlock(label=label, dim=dim, file_path=Path(task[2]),
                               initial_active=None, _grid_x=grid_x, _samples=None)
            blk.samples_arb = arr
            held[j] = blk
            loaded.append((label, (dim, None, grid_x, active, exps, stats, n_weights)))
        conn.send(("ok", loaded))
    except BaseException:
        conn.send(("error", traceback.format_exc()))
        return
    handlers = {"check": _check, "residuals": _residuals,
                "entry_texts": sample_entry_texts}
    while True:
        try:
            cmd, bits, args = conn.recv()
        except (EOFError, OSError):     # the driver is gone (Linux: a reset)
            return
        if cmd == "close":
            return
        try:
            arbnum.set_precision(bits)
            conn.send(("ok", handlers[cmd](held, *args)))
        except BaseException:
            conn.send(("error", traceback.format_exc()))


class GridWorkerError(RuntimeError):
    """A grid worker failed or ended; the message carries its traceback."""


class BlockWorkers:
    """The sampled numbers in worker processes; worker w holds the blocks
    j with j % n_workers == w.  Made by load_problem_workers."""

    def __init__(self, procs: list, conns: list, n_blocks: int):
        self._procs = procs
        self._conns = conns
        self._n_blocks = n_blocks

    def _owner(self, j: int) -> int:
        return j % len(self._conns)

    def _ended(self, w: int) -> GridWorkerError:
        self._procs[w].join(timeout=5)
        return GridWorkerError(
            f"grid worker {w} ended unexpectedly (exit code "
            f"{self._procs[w].exitcode}; out of memory?)")

    def _recv(self, w: int):
        # A dead worker shows as EOFError, or on Linux (a socket pair) as
        # ConnectionResetError when it died with a request unread.
        try:
            status, payload = self._conns[w].recv()
        except (EOFError, OSError):
            raise self._ended(w) from None
        if status == "error":
            raise GridWorkerError(f"grid worker {w} failed:\n{payload}")
        return payload

    def _ask(self, cmd: str, per_block: dict, *args) -> dict:
        """Send each worker the part of per_block = {j: x} it holds, run cmd
        on all at once, and return the merged {j: answer}."""
        bits = arbnum.precision()
        parts: dict = {}
        for j, x in per_block.items():
            parts.setdefault(self._owner(j), {})[j] = x
        # Every worker that got the request is read before raising, so that no
        # answer is left in a pipe to be taken for the next request's.
        sent = []
        error = None
        for w, part in parts.items():
            try:
                self._conns[w].send((cmd, bits, (part, *args)))
                sent.append(w)
            except OSError:             # BrokenPipeError: the worker is gone
                error = error or self._ended(w)
        out: dict = {}
        for w in sent:
            try:
                out.update(self._recv(w))
            except GridWorkerError as e:
                error = error or e
        if error is not None:
            raise error
        return out

    def check(self, z: list, active: list, tol, k_add_per_block: int,
              absolute: bool, fill_width: int = 0) -> list:
        """Per sampled block, find_negative_tips' result for its active set."""
        out = self._ask("check", dict(enumerate(active)), z, tol,
                        k_add_per_block, absolute, fill_width)
        return [out[j] for j in range(len(active))]

    def residuals(self, z: list, active: list) -> list:
        """Per sampled block, sampled_block_residual's (worst λ_min, k)."""
        out = self._ask("residuals", dict(enumerate(active)), z)
        return [out[j] for j in range(len(active))]

    def entry_texts(self, wanted: dict, precision: Optional[int]) -> dict:
        """{j: {k: PMP entry text}} for wanted = {j: grid indices}."""
        return self._ask("entry_texts", wanted, precision)

    def close(self) -> None:
        for conn in self._conns:
            try:
                conn.send(("close", None, None))
            except (BrokenPipeError, OSError):
                pass
        for p in self._procs:
            p.join(timeout=10)
            if p.is_alive():
                p.terminate()


def load_problem_workers(problem_path: str | Path, precision: int,
                         procs: Optional[int] = None,
                         rescale: bool = False) -> Problem:
    """load_problem_parallel, with the sampled numbers left in min(procs,
    sampled blocks) worker processes (problem.grid, a BlockWorkers) instead of
    sent back.  The constant blocks come back whole.  Close problem.grid when
    done.  procs None: one per core."""
    import os
    from multiprocessing import get_context

    m, root, const_entries, cp_entries, const_tasks, cp_tasks = \
        _parallel_tasks(problem_path, precision, rescale)
    if not cp_tasks:
        return load_problem_parallel(problem_path, precision, procs, rescale)
    if procs is None:
        procs = os.cpu_count() or 1
    n_workers = max(1, min(procs, len(cp_tasks)))

    tasks: list = [[] for _ in range(n_workers)]
    for j, task in enumerate(cp_tasks):
        tasks[j % n_workers].append((j, task))
    for i, task in enumerate(const_tasks):
        tasks[i % n_workers].append((None, task))

    ctx = get_context("fork")
    procs_list, conns = [], []
    for w in range(n_workers):
        parent, child = ctx.Pipe()
        p = ctx.Process(target=_worker_main, args=(child, tasks[w]), daemon=True,
                        name=f"sliceloop-grid-{w}")
        p.start()
        child.close()
        procs_list.append(p)
        conns.append(parent)
    workers = BlockWorkers(procs_list, conns, len(cp_tasks))

    results: dict = {}
    try:
        for w in range(n_workers):
            for label, result in workers._recv(w):
                results[label] = result
    except BaseException:
        workers.close()
        raise
    problem = _assemble_parallel(m, root, const_entries, cp_entries, results, rescale, precision)
    problem.grid = workers
    return problem

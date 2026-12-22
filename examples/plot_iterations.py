"""Plot a run's outer iterations on a problem with one 1x1 sampled block.

For every outer iteration: the constraint F(x) = sum_n z_n M^n(x) at that
iteration's z, through the grid points (ticks along the bottom); the points
imposed in that solve (filled); the tips the check then adds (open circles);
the points pruned after it (crosses). Where the most negative value is too small
to see at the panel's scale, an inset zooms on it.

    python3 plot_iterations.py PROBLEM_DIR OUT.png [--solver-bin scone] [--precision 256] [--ymax Y] [--fill W]

Needs matplotlib. The run's z at each iteration is not part of solution.json, so
the script runs the problem itself through the library, with a solver that
records each solve.
"""
from __future__ import annotations

import argparse
import json
import math
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from sliceloop import DriverOptions, SconeSolver, load_problem, solve


@dataclass
class RecordingScone(SconeSolver):
    """scone, keeping each solve's z and the PMP it solved."""
    solves: list = field(default_factory=list)

    def solve(self, pmp_path, scratch_dir, **kw):
        result = super().solve(pmp_path, scratch_dir, **kw)
        pmp = json.loads(Path(pmp_path).read_text())["PositiveMatrixWithPrefactorArray"]
        self.solves.append(([float(v) for v in result.z], pmp))
        return result


MARKS = {
    "grid point": dict(marker="|", ms=4, color="0.6", mew=0.6),
    "imposed": dict(marker="o", ms=4, color="tab:blue"),
    "tips added": dict(marker="o", ms=7, mfc="none", mec="tab:red", mew=1.4),
    "pruned": dict(marker="x", ms=6, color="0.3"),
}


def grid_of(problem_dir: Path):
    """grid_x and the matrix G (grid point x component n) of the one sampled block."""
    manifest = json.loads((problem_dir / "problem.json").read_text())
    entries = manifest["sampled_blocks"]
    if len(entries) != 1:
        raise SystemExit("this script plots problems with one sampled block")
    block = json.loads((problem_dir / entries[0]["file"]).read_text())
    if block["dim"] != 1:
        raise SystemExit("this script plots 1x1 blocks")
    x = np.array([float(v) for v in block["grid_x"]])
    G = np.array([[float(v) for v in comp] for comp in block["samples"][0][0]]).T
    return x, G, len(manifest.get("constant_blocks", []))


def imposed_points(pmp, G, n_constant):
    """The grid indices a PMP imposes: each sampled entry is a grid point's
    vector (M^0, ..., M^N)(x_k), possibly rescaled, so it is matched by direction."""
    unit = G / np.linalg.norm(G, axis=1, keepdims=True)
    points = set()
    for entry in pmp[n_constant:]:
        v = np.array([float(p[0]) for p in entry["polynomials"][0][0]])
        points.add(int(np.argmax(unit @ (v / np.linalg.norm(v)))))
    return points


def draw(ax, x, F, imposed, tips, pruned):
    ax.axhline(0, color="0.6", lw=0.8)
    ax.plot(x, F, color="tab:blue", lw=1.0, zorder=1)
    ax.plot(x[imposed], F[imposed], ls="none", **MARKS["imposed"])
    if tips:
        ax.plot(x[tips], F[tips], ls="none", **MARKS["tips added"])
    if pruned:
        ax.plot(x[pruned], F[pruned], ls="none", **MARKS["pruned"])


def zoom(ax, x, F, imposed, tips, pruned):
    """An inset on the most negative point: the stretch of grid around it where
    F stays within a few times its depth, at a scale where the dip shows."""
    k, depth = int(np.argmin(F)), -float(F.min())
    lo = hi = k
    while lo > 0 and F[lo - 1] < 3 * depth:
        lo -= 1
    while hi < len(x) - 1 and F[hi + 1] < 3 * depth:
        hi += 1
    lo, hi = max(lo - 2, 0), min(hi + 2, len(x) - 1)
    inset = ax.inset_axes([0.56, 0.5, 0.41, 0.44])
    draw(inset, x, F, imposed, tips, pruned)
    inset.plot(x[lo:hi + 1], np.zeros(hi + 1 - lo), ls="none",
               transform=inset.get_xaxis_transform(), **MARKS["grid point"])
    inset.set_xlim(x[lo], x[hi])
    inset.set_ylim(-1.6 * depth, 3 * depth)
    inset.tick_params(labelsize=6)
    inset.yaxis.get_offset_text().set_fontsize(6)
    ax.indicate_inset_zoom(inset, edgecolor="0.5")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("problem", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--solver-bin", default="scone")
    p.add_argument("--precision", type=int, default=256)
    p.add_argument("--fill", type=int, default=0, metavar="W",
                   help="run with --fill-negative-regions W: violated regions at most W points wide "
                        "are added whole")
    p.add_argument("--ymax", type=float,
                   help="top of every panel (default: the panel's largest F), to look closer at zero")
    a = p.parse_args()

    x, G, n_constant = grid_of(a.problem)
    solver = RecordingScone(scone_bin=a.solver_bin)
    with tempfile.TemporaryDirectory() as work:
        sol = solve(load_problem(a.problem), work_dir=work,
                    options=DriverOptions(precision=a.precision, solver=solver, write=(),
                                          fill_negative_regions=a.fill))
    print(f"{sol['status']}: {sol['optimal']}")

    actives = [imposed_points(pmp, G, n_constant) for _, pmp in solver.solves]
    n = len(actives)
    cols = min(n, 3)
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 2.8 * rows),
                             sharex=True, squeeze=False)
    values = [G @ np.array(z) for z, _ in solver.solves]
    for i, ax in enumerate(axes.flat):
        if i >= n:
            ax.axis("off")
            continue
        F, now = values[i], actives[i]
        after = actives[i + 1] if i + 1 < n else now
        tips, pruned = sorted(after - now), sorted(now - after)
        imposed = sorted(now)
        draw(ax, x, F, imposed, tips, pruned)
        ax.plot(x, np.zeros_like(x), ls="none", transform=ax.get_xaxis_transform(),
                **MARKS["grid point"])
        low, high = min(F.min(), 0.0), F.max() if a.ymax is None else a.ymax
        ax.set_ylim(low - 0.06 * (high - low), high + 0.06 * (high - low))
        if tips and -F.min() < 0.03 * (high - low):
            zoom(ax, x, F, imposed, tips, pruned)
        if i + 1 < n:
            word = "added" if a.fill else f"tip{'s' * (len(tips) != 1)}"
            status = f"{len(tips)} {word}, min F = {F.min():.1e}"
        else:
            status = "no violated point: done"
        ax.set_title(f"iteration {i}: {len(imposed)} imposed, {status}", fontsize=9)
    labels = {"tips added": "added (tips, filled regions)"} if a.fill else {}
    fig.legend(handles=[plt.Line2D([], [], ls="none", label=labels.get(k, k), **v)
                        for k, v in MARKS.items()],
               loc="upper center", ncol=4, fontsize=8, frameon=False)
    for ax in axes[-1]:
        ax.set_xlabel("x")
    for ax in axes[:, 0]:
        ax.set_ylabel("F(x)")
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.35 / fig.get_figheight()))
    fig.savefig(a.out, dpi=150)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()

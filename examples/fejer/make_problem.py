"""Fejér's cosine problem as a sliceloop problem.

Maximize a_1 subject to  p(x) = 1 + a_1 cos x + ... + a_K cos Kx >= 0  on [0, pi],
on a uniform grid.
The optimum is 2 cos(pi / (K + 2)) (Fejér, Egerváry and Szász), so a run can be
checked to many digits. Variables z = (1, a_1, ..., a_K): normalization z_0 = 1.

    python3 make_problem.py [OUT] [--K 4] [--grid 1000]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from mpmath import mp, mpf, cos, pi

mp.prec = 300
DPS = 60
HERE = Path(__file__).parent


def nstr(v):
    return mp.nstr(v, DPS, strip_zeros=False)


def exact(K):
    """The optimum of a_1."""
    return 2 * cos(pi / (K + 2))


def write(out: Path, K: int, n_grid: int) -> None:
    xs = [pi * k / (n_grid - 1) for k in range(n_grid)]
    samples = [[[[nstr(mpf(1)) for _ in xs]]
                + [[nstr(cos(n * x)) for x in xs] for n in range(1, K + 1)]]]
    # A start that bounds the problem: 4K + 1 evenly spread points.
    m = 4 * K + 1
    initial = sorted({round(i * (n_grid - 1) / (m - 1)) for i in range(m)})
    block = {"dim": 1, "grid_x": [nstr(x) for x in xs], "samples": samples,
             "initial_active": initial}
    problem = {"objective": ["0", "1"] + ["0"] * (K - 1),
               "normalization": ["1"] + ["0"] * K,
               "constant_blocks": [],
               "sampled_blocks": [{"label": "p", "file": "blocks/grid_p.json"}]}
    (out / "blocks").mkdir(parents=True, exist_ok=True)
    (out / "blocks" / "grid_p.json").write_text(json.dumps(block, indent=1))
    (out / "problem.json").write_text(json.dumps(problem, indent=2))
    print(f"wrote {out}/: K = {K}, {n_grid} grid points; exact a_1 = {nstr(exact(K))}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", nargs="?", default=str(HERE / "problem"))
    p.add_argument("--K", type=int, default=4)
    p.add_argument("--grid", type=int, default=1000)
    a = p.parse_args()
    write(Path(a.out), a.K, a.grid)

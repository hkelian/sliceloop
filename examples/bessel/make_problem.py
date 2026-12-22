"""A Bessel positivity problem as a sliceloop problem.

Maximize z_1 subject to  1 + z_1 J_0(x) + z_2 J_0(2x) + ... + z_K J_0(Kx) >= 0
for x in [0, X], on a uniform grid. With K = 1 the optimum is 1 / |J_0(j_{1,1})|,
j_{1,1} = 3.8317... the first zero of J_1, where J_0 is smallest; with K > 1
there is no closed form. Variables z = (1, z_1, ..., z_K): normalization z_0 = 1.

    python3 make_problem.py [OUT] [--K 4] [--grid 2000] [--xmax 40]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from mpmath import mp, mpf, besselj, besseljzero

mp.prec = 300
DPS = 60
HERE = Path(__file__).parent


def nstr(v):
    return mp.nstr(v, DPS, strip_zeros=False)


def exact_K1():
    """The optimum of z_1 for K = 1."""
    return 1 / abs(besselj(0, besseljzero(1, 1)))


def write(out: Path, K: int, n_grid: int, xmax) -> None:
    xs = [mpf(xmax) * k / (n_grid - 1) for k in range(n_grid)]
    samples = [[[[nstr(mpf(1)) for _ in xs]]
                + [[nstr(besselj(0, n * x)) for x in xs] for n in range(1, K + 1)]]]
    # A start that bounds the problem: 4K + 1 evenly spread points.
    m = 4 * K + 1
    initial = sorted({round(i * (n_grid - 1) / (m - 1)) for i in range(m)})
    block = {"dim": 1, "grid_x": [nstr(x) for x in xs], "samples": samples,
             "initial_active": initial}
    problem = {"objective": ["0", "1"] + ["0"] * (K - 1),
               "normalization": ["1"] + ["0"] * K,
               "constant_blocks": [],
               "sampled_blocks": [{"label": "J0", "file": "blocks/grid_J0.json"}]}
    (out / "blocks").mkdir(parents=True, exist_ok=True)
    (out / "blocks" / "grid_J0.json").write_text(json.dumps(block, indent=1))
    (out / "problem.json").write_text(json.dumps(problem, indent=2))
    note = f"; exact z_1 = {nstr(exact_K1())}" if K == 1 else ""
    print(f"wrote {out}/: K = {K}, {n_grid} grid points on [0, {xmax}]{note}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", nargs="?", default=str(HERE / "problem"))
    p.add_argument("--K", type=int, default=4)
    p.add_argument("--grid", type=int, default=2000)
    p.add_argument("--xmax", default="40")
    a = p.parse_args()
    write(Path(a.out), a.K, a.grid, a.xmax)

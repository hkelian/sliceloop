"""Build a sliceloop problem directory for the outer_limits toy problem.

f1(x) = 1 + x^4 = sum_n M^n(x) * y_n with n=0
f2(x) = x^2 + x^4/12

Objective [0, -1], normalization [1, 0] => y_0 = 1 fixed, maximize -y_1.
Optimal -y_1 = 1.840265763127732853... per the outer_limits manual.

Single sampled block, dim=1, on a hand-picked grid that brackets the
violation at x ~ 1.04.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from mpmath import mp, mpf

mp.prec = 300
DPS = 60       # decimal digits when stringifying

HERE = Path(__file__).parent


def f1(x): return mpf(1) + x**4
def f2(x): return x**2 + x**4 / mpf(12)


def nstr(v): return mp.nstr(v, DPS, strip_zeros=False)


grid_x_mpf = [
    mpf("0.01"), mpf("0.05"), mpf("0.1"),  mpf("0.2"),  mpf("0.4"),
    mpf("0.7"),  mpf("0.9"),  mpf("1.0"),  mpf("1.04"), mpf("1.1"),
    mpf("1.3"),  mpf("1.7"),  mpf("2.5"),  mpf("4.0"),  mpf("7.0"),
    mpf("12"),   mpf("25"),   mpf("50"),   mpf("100"),  mpf("200"),
]

# samples[r][s][n][k]; r=s=0 (dim 1); n in {0, 1}; k = grid index.
grid_block = {
    "dim": 1,
    "grid_x": [nstr(x) for x in grid_x_mpf],
    "samples": [[[
        [nstr(f1(x)) for x in grid_x_mpf],   # n=0 = M^0(x_k) = f1
        [nstr(f2(x)) for x in grid_x_mpf],   # n=1 = M^1(x_k) = f2
    ]]],
    "initial_active": [0, 9, 19],   # 0.01, 1.1, 200 — span but skip x~1.04
}

problem = {
    "objective":     ["0", "-1"],
    "normalization": ["1", "0"],
    "constant_blocks": [],
    "sampled_blocks": [
        {"label": "toy", "file": "blocks/grid_toy.json"},
    ],
}


def main(out: Path = HERE / "problem"):
    """Write the problem into `out` (default ./problem)."""
    out = Path(out)
    (out / "blocks").mkdir(parents=True, exist_ok=True)
    prob = dict(problem)

    with open(out / "blocks" / "grid_toy.json", "w") as f:
        json.dump(grid_block, f, indent=2)
    with open(out / "problem.json", "w") as f:
        json.dump(prob, f, indent=2)

    print(f"Wrote {out}/")
    print(f"  problem.json, blocks/grid_toy.json ({len(grid_x_mpf)} grid points)")
    print(f"  initial_active = {grid_block['initial_active']}")
    print(f"  violation expected near x ~ 1.04 (k=8)")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "problem")

"""Per-sample Jacobi equilibration of the block pencils, after arXiv 2609.09282
App. D.

For one block -- a constant block, or one grid point x_k of a sampled
block -- with pencil F(z) = sum_{n>=0} z_n M^n, M^n an m x m symmetric matrix:

    s_a  = max_{n>=0} |M^n_aa|                       (n = 0 anchor included)
    e_a  = 2 * round(log2(s_a) / 2)                  (nearest EVEN integer; 0 if s_a = 0)
    ~M^n_ab = 2^{-(e_a + e_b)/2} M^n_ab              (integer shift => exact)

i.e. ~F = D F D with D = diag(2^{-e_a/2}): a congruence, so the feasible set,
the objective and the interior-point central path are unchanged, while every
diagonal coefficient sup-norm lands in [1/2, 2).  What changes is what the
inner solver sees: its starting point (a multiple of the identity) and its
absolute error thresholds now meet blocks of order 1.

The arrays hold exact arb balls (arbnum.py); the shifts are exact at the
arrays' precision, which must be the working precision (arb rounds a product
to flint.ctx.prec), so the caller sets it first.
"""
from __future__ import annotations

import math


# Diagnostic threshold: after scaling every diagonal sup is in [1/2, 2); an
# off-diagonal coefficient sup above this means the pencil is far from
# diagonally dominant in the Jacobi sense (§10 Ruiz trigger).  Warn only --
# the design decision is no further rescaling.
OFF_DIAG_WARN = 1e4


# ---------------------------------------------------------------------------
# Number primitives
# ---------------------------------------------------------------------------

def frexp(x) -> tuple[float, int]:
    """(mantissa, exponent) of the exact ball x != 0, x = mantissa * 2**exponent,
    mantissa in [1/2, 1) rounded to the nearest double (the only rounding
    row_exponent sees)."""
    from .arbnum import pair
    m, e = pair(x)
    m = abs(m)
    b = m.bit_length()
    return m / (1 << b), e + b


_POW2: dict = {}


def ldexp(x, n: int):
    """x * 2**n, exact while x has at most the working precision's bits."""
    p = _POW2.get(n)
    if p is None:
        from flint import arb
        p = _POW2[n] = arb(2) ** n
    return x * p


# ---------------------------------------------------------------------------
# The rule
# ---------------------------------------------------------------------------

def row_exponent(s) -> int:
    """e = 2*round(log2(s)/2), the nearest EVEN integer to log2(s) (ties to
    even, like Python's round), for s >= 0; 0 for s == 0.  log2(s) is taken from
    the binary exponent plus a double-precision log2 of the mantissa, so the
    only rounding that matters is at exact half-integer ties of log2(s)/2,
    where a +-2 difference leaves the scaled diagonal in [1/4, 4) at worst."""
    if s == 0:
        return 0
    m, e = frexp(s)
    log2_s = e + math.log2(float(m))      # m in [1/2, 1) -> log2 m in [-1, 0)
    return 2 * round(log2_s / 2)


def _shift(e: list[int], a: int, b: int) -> int:
    # every e even => (e_a + e_b)/2 is an exact integer
    return -((e[a] + e[b]) // 2)


def equilibrate_values(values: list, dim: int) -> tuple[list[int], dict]:
    """Rescale one constant block IN PLACE.  values[r][s][n] (exact balls).
    Returns (e, stats) with e = [e_1..e_m] and stats the diagnostic dict of
    `_stats` (diag/off-diag sups after scaling, exponent range)."""
    e = []
    for a in range(dim):
        s_a = max(abs(v) for v in values[a][a])
        e.append(row_exponent(s_a))
    off_max = 0.0
    diag_after = []
    for a in range(dim):
        for b in range(dim):
            sh = _shift(e, a, b)
            row = values[a][b]
            if sh != 0:
                for n in range(len(row)):
                    row[n] = ldexp(row[n], sh)
            m_ab = max(abs(v) for v in row)
            if a == b:
                diag_after.append(float(m_ab))
            elif float(m_ab) > off_max:
                off_max = float(m_ab)
    return e, _stats([e], diag_after, off_max)


def equilibrate_samples(samples: list, dim: int, n_grid: int
                        ) -> tuple[list[list[int]], dict]:
    """Rescale every grid point of one sampled block IN PLACE.
    samples[r][s][n][k] (exact balls).  Returns (exps, stats) with
    exps[k] = [e_1..e_m] for grid point k."""
    n_weights = len(samples[0][0])
    exps: list[list[int]] = []
    off_max = 0.0
    diag_after: list[float] = []
    diag_rows = [samples[a][a] for a in range(dim)]
    for k in range(n_grid):
        e = []
        for a in range(dim):
            rows_n = diag_rows[a]
            s_a = abs(rows_n[0][k])
            for n in range(1, n_weights):
                v = abs(rows_n[n][k])
                if v > s_a:
                    s_a = v
            e.append(row_exponent(s_a))
        exps.append(e)
        for a in range(dim):
            for b in range(dim):
                sh = _shift(e, a, b)
                rows_n = samples[a][b]
                if sh != 0:
                    for n in range(n_weights):
                        rows_n[n][k] = ldexp(rows_n[n][k], sh)
                if a == b:
                    m_aa = abs(rows_n[0][k])
                    for n in range(1, n_weights):
                        v = abs(rows_n[n][k])
                        if v > m_aa:
                            m_aa = v
                    diag_after.append(float(m_aa))
                elif a < b:
                    for n in range(n_weights):
                        v = float(abs(rows_n[n][k]))
                        if v > off_max:
                            off_max = v
    return exps, _stats(exps, diag_after, off_max)


def _stats(exps: list[list[int]], diag_after: list[float], off_max: float) -> dict:
    flat = [v for e in exps for v in e]
    nz = [d for d in diag_after if d > 0]
    return {
        "e_min": min(flat) if flat else 0,
        "e_max": max(flat) if flat else 0,
        "diag_after_min": min(nz) if nz else 0.0,
        "diag_after_max": max(nz) if nz else 0.0,
        "off_after_max": off_max,
        "n_zero_rows": len(diag_after) - len(nz),
    }


def check_stats(label: str, st: dict) -> str | None:
    """Gate + diagnostic.  Raises if a non-zero diagonal sup did not land in
    [1/2, 2) (up to rounding-tie slack); returns a warning string if the
    off-diagonal sup exceeds OFF_DIAG_WARN, else None."""
    lo, hi = 0.5 * (1 - 1e-9), 2.0 * (1 + 1e-9)
    if st["diag_after_max"] > 0 and not (lo <= st["diag_after_min"] and st["diag_after_max"] < hi):
        raise RuntimeError(
            f"block {label!r}: rescaled diagonal sups in "
            f"[{st['diag_after_min']:.4g}, {st['diag_after_max']:.4g}], expected [1/2, 2)")
    if st["off_after_max"] > OFF_DIAG_WARN:
        return (f"block {label!r}: off-diagonal coefficient sup after rescaling is "
                f"{st['off_after_max']:.3g} (> {OFF_DIAG_WARN:g}); the pencil is far from "
                f"Jacobi-balanced -- no further rescaling is applied (design §10 fallback "
                f"is diagnostic only)")
    return None


def summary_line(label: str, dim: int, st: dict) -> str:
    return (f"[block-rescale] {label:20s} dim={dim}  e in [{st['e_min']}, {st['e_max']}] bits "
            f"(~10^{st['e_min'] * 0.30103:.0f}..10^{st['e_max'] * 0.30103:.0f})  "
            f"diag after [{st['diag_after_min']:.3f}, {st['diag_after_max']:.3f}]  "
            f"off-diag after max {st['off_after_max']:.3g}"
            + (f"  zero rows {st['n_zero_rows']}" if st["n_zero_rows"] else ""))


# ---------------------------------------------------------------------------
# Self-check on a synthetic 3x3 pencil:  python -m sliceloop.rescale
# ---------------------------------------------------------------------------

def _selfcheck() -> int:
    import random
    from flint import arb
    from .arbnum import min_eig, parse, set_precision

    prec = 256
    set_precision(prec)
    random.seed(7)
    dim, N, n_grid = 3, 4, 5
    scales = [-40, 0, 25]                       # decimal exponents of the diagonal sups

    def rnd(exp10: int):
        return parse(f"{random.uniform(-1, 1):.17f}e{exp10}")

    # samples[r][s][n][k]: symmetric in (r,s); off-diagonal ~ sqrt(product of scales)
    samples = [[[[None] * n_grid for _ in range(N)] for _ in range(dim)] for _ in range(dim)]
    for k in range(n_grid):
        for a in range(dim):
            for b in range(a, dim):
                e10 = (scales[a] + scales[b]) // 2 + random.randint(-1, 1)
                for n in range(N):
                    v = rnd(e10)
                    samples[a][b][n][k] = v
                    samples[b][a][n][k] = v
    orig = [[[[samples[a][b][n][k] for k in range(n_grid)] for n in range(N)]
             for b in range(dim)] for a in range(dim)]

    exps, st = equilibrate_samples(samples, dim, n_grid)
    warn = check_stats("synthetic", st)
    assert warn is None, warn
    for k in range(n_grid):
        e = exps[k]
        assert all(v % 2 == 0 for v in e), e
        for a in range(dim):
            s_a = max((abs(orig[a][a][n][k]) for n in range(N)), key=float)
            d = s_a * arb(2) ** (-e[a])
            assert 0.5 <= float(d) < 2, (k, a, d)
            for b in range(dim):
                for n in range(N):
                    expect = orig[a][b][n][k] * arb(2) ** (-(e[a] + e[b]) // 2)
                    assert samples[a][b][n][k] == expect, (k, a, b, n)   # exact
        # congruence: ~F(z) = D F(z) D, so the eigenvalue signs agree (Sylvester)
        z = [arb(1)] + [rnd(random.randint(-3, 3)) for _ in range(N - 1)]
        F = [[sum((z[n] * orig[a][b][n][k] for n in range(N)), arb(0))
              for b in range(dim)] for a in range(dim)]
        Ft = [[sum((z[n] * samples[a][b][n][k] for n in range(N)), arb(0))
               for b in range(dim)] for a in range(dim)]
        for a in range(dim):
            for b in range(dim):
                assert Ft[a][b].overlaps(F[a][b] * arb(2) ** (-(e[a] + e[b]) // 2))
        assert (min_eig(F, dim) < 0) == (min_eig(Ft, dim) < 0), k
    print(f"[selfcheck] {n_grid} grid pts OK; {summary_line('synthetic', dim, st)}")

    values = [[[orig[a][b][n][0] for n in range(N)] for b in range(dim)] for a in range(dim)]
    e0, st0 = equilibrate_values(values, dim)
    assert e0 == exps[0], (e0, exps[0])
    assert check_stats("const", st0) is None
    print("[selfcheck] constant-block path agrees with grid point 0")
    return 0


if __name__ == "__main__":
    raise SystemExit(_selfcheck())

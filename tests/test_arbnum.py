"""arbnum against the libraries it replaced: the same numbers as MPFR's
mpfr(s, bits), the same PMP text as MPFR's digits, the same output text as
mpmath's str and nstr, eigenvalues that agree with mpmath's eigsy, and exact
pickling.  gmpy2 and mpmath are dev extras, used here as references only."""
from __future__ import annotations

import pickle
import random

import pytest
from flint import arb_mat

from sliceloop import arbnum

gmpy2 = pytest.importorskip("gmpy2")
mpmath = pytest.importorskip("mpmath")

PRECISIONS = [53, 192, 256, 512]


@pytest.fixture(autouse=True)
def _restore_precision():
    old = arbnum.precision()
    yield
    arbnum.set_precision(old)


def _decimals(n: int, seed: int) -> list[str]:
    """Decimal strings of every shape the inputs use: long and short
    mantissas, leading zeros, exponents, signs, exact ties in binary."""
    rng = random.Random(seed)
    out = ["0", "-0.0", "1", "-1", "0.5", "0.125", "2.5", "1e-30", "+5", "123456789e40",
           "-7.25E-3", "99.95", "9.9999999999999999999999999999", "5e-6"]
    for _ in range(n):
        digits = str(rng.randint(1, 10 ** rng.randint(1, 120)))
        shape = rng.randrange(4)
        sign = rng.choice(["", "-"])
        if shape == 0:
            out.append(f"{sign}{digits}e{rng.randint(-80, 60)}")
        elif shape == 1:
            out.append(f"{sign}0.{'0' * rng.randint(0, 60)}{digits}")
        elif shape == 2:
            cut = rng.randint(1, len(digits))
            out.append(f"{sign}{digits[:cut]}.{digits[cut:] or '0'}")
        else:
            out.append(f"{sign}{digits}")
    return out


@pytest.mark.parametrize("bits", PRECISIONS)
def test_parse_is_mpfr_nearest(bits):
    gmpy2.set_context(gmpy2.context(precision=bits))
    for s in _decimals(3000, bits):
        m, e = arbnum.parse_pair(s, bits)
        want = gmpy2.mpfr(s, bits)
        got = gmpy2.mpfr(m) * gmpy2.mpfr(2) ** e if m else gmpy2.mpfr(0)
        assert got == want, s


@pytest.mark.parametrize("bits", PRECISIONS)
def test_pmp_text_is_mpfr_digits(bits):
    gmpy2.set_context(gmpy2.context(precision=bits))
    n = arbnum.pmp_digits(bits)
    for s in _decimals(3000, bits + 1):
        x = arbnum.parse(s, bits)
        m, e, _ = gmpy2.mpfr(s, bits).digits(10, n)
        neg = m.startswith("-")
        m = m.lstrip("-")
        want = "0" if m == "0" else (("-" if neg else "") + m[0] + "." + (m[1:] or "0")
                                     + "e" + str(e - 1))
        assert arbnum.pmp_text(x, n) == want, s


@pytest.mark.parametrize("bits", PRECISIONS)
def test_text_is_mpmath_str(bits):
    arbnum.set_precision(bits)
    mpmath.mp.prec = bits
    for s in _decimals(2000, bits + 2):
        x = arbnum.parse(s)
        m = mpmath.mpf(s)
        assert arbnum.text(x) == str(m), s
        for n in (1, 3, 6):
            assert arbnum.text(x, n) == mpmath.nstr(m, n), (s, n)


def test_bad_text_is_refused():
    for s in ["", "abc", "1e", "1.2.3", "--1", "inf", "nan"]:
        with pytest.raises(ValueError):
            arbnum.parse_pair(s, 64)


def _random_sym(rng, dim):
    B = [[rng.uniform(-1, 1) for _ in range(dim)] for _ in range(dim)]
    shift = rng.uniform(-0.5, 0.5)
    return [[repr(sum(B[i][k] * B[j][k] for k in range(dim)) + (shift if i == j else 0))
             for j in range(dim)] for i in range(dim)]


@pytest.mark.parametrize("dim", [1, 2, 3, 5])
def test_eigenvalues_and_definiteness(dim):
    bits = 256
    arbnum.set_precision(bits)
    mpmath.mp.prec = bits
    rng = random.Random(dim)
    n_pd = 0
    for _ in range(60):
        S = _random_sym(rng, dim)
        F = [[arbnum.parse(S[i][j]) for j in range(dim)] for i in range(dim)]
        lam = arbnum.min_eig(F, dim)
        want = min(mpmath.eigsy(mpmath.matrix([[mpmath.mpf(v) for v in row] for row in S]),
                                eigvals_only=True))
        assert abs(float(lam) - float(want)) <= 1e-60 * max(1.0, abs(float(want)))
        assert abs(mpmath.mpf(arbnum.text(lam)) - want) < mpmath.mpf(2) ** -(bits - 20)
        pd = arbnum.proved_pd(F, dim)
        assert pd == (want > 0)       # the random matrices are far from singular
        n_pd += pd
    assert 0 < n_pd < 60


def test_pickling_is_exact():
    arbnum.set_precision(300)
    x = arbnum.parse("1.25") + arbnum.parse("1e-100") / 3      # a ball, not exact
    y = pickle.loads(pickle.dumps(x))
    assert arbnum.pair(y) == arbnum.pair(x) and y.contains(x)
    z = arbnum.parse("-3.75e-40")
    assert pickle.loads(pickle.dumps(z)) == z
    M = arb_mat(2, 3, [arbnum.parse(str(v)) for v in (1, -2, 3.5, 0, 7e30, -1e-30)])
    M2 = pickle.loads(pickle.dumps(M))
    assert (M2.nrows(), M2.ncols()) == (2, 3) and M2 == M

"""sliceloop's high-precision numbers: python-flint's arb balls.

A number read from text (a block file, the solver's z and slack, a tolerance)
is rounded once, to the nearest number of `bits` bits (ties to even), and held
as an exact ball (radius 0): the number MPFR's mpfr(s, bits)
gives.  Arithmetic on balls gives balls
whose radius bounds the rounding.

Two kinds of answer come out of the check:
- certified signs (proved_pd): True only if the ball proves it;
- eigenvalues as exact numbers (the midpoint of the computed value), so every
  comparison with a threshold is a plain comparison of two numbers and gives
  the same answer every time.

flint's working precision is per process (flint.ctx.prec): set_precision sets
it; grid workers set it on every request.
"""
from __future__ import annotations

import copyreg
import functools
import math

import flint
from flint import acb_mat, arb, arb_mat, arf

ZERO = arb(0)


def set_precision(bits: int) -> None:
    flint.ctx.prec = int(bits)


def precision() -> int:
    return flint.ctx.prec


# ----------------------------------------------------------------------------
# Text -> exact number
# ----------------------------------------------------------------------------

@functools.lru_cache(maxsize=None)
def _pow5(k: int) -> int:
    return 5 ** k


@functools.lru_cache(maxsize=None)
def _pow10(k: int) -> int:
    return 10 ** k


def _round_bits(q: int, extra: int, sticky: bool) -> tuple[int, int]:
    """q >> extra rounded to nearest, ties to even; sticky: nonzero bits were
    already dropped below q.  Returns (mantissa, extra bits removed), the
    mantissa possibly one bit longer after a carry (the caller renormalizes)."""
    if extra <= 0:
        return q, 0
    low = q & ((1 << extra) - 1)
    q >>= extra
    half = 1 << (extra - 1)
    if low > half or (low == half and (sticky or q & 1)):
        q += 1
    return q, extra


def parse_pair(s: str, bits: int) -> tuple[int, int]:
    """(m, e) with m * 2**e the nearest `bits`-bit number to the decimal s
    (ties to even); (0, 0) for zero.  Accepts [+-]digits[.digits][e[+-]digits]."""
    t = s.strip()
    neg = t[:1] == "-"
    if t[:1] in "+-":
        t = t[1:]
    mant, sep, ex = t.lower().partition("e")
    ip, _, fp = mant.partition(".")
    digits = ip + fp
    if not digits.isdigit() or (sep and not ex.lstrip("+-").isdigit()):
        raise ValueError(f"not a decimal number: {s!r}")
    num = int(digits)
    if num == 0:
        return (0, 0)
    k = len(fp) - (int(ex) if sep else 0)          # s = num * 10**-k
    if k <= 0:
        num *= _pow10(-k)
        extra = num.bit_length() - bits
        m, sh = _round_bits(num, extra, False)
        e = sh
    else:
        d = _pow5(k)                                 # s = num / d * 2**-k
        sh = bits + 1 - (num.bit_length() - d.bit_length())
        if sh >= 0:
            q, r = divmod(num << sh, d)
        else:
            q, r = divmod(num, d << -sh)
        extra = q.bit_length() - bits                # 1 or 2
        m, ex2 = _round_bits(q, extra, r != 0)
        e = -sh - k + ex2
    if m.bit_length() > bits:                        # carry into a new bit
        m >>= 1
        e += 1
    return (-m if neg else m, e)


def from_pair(m: int, e: int) -> arb:
    return arb(arf((m, e))) if m else arb(0)


def parse(s: str, bits: int | None = None) -> arb:
    """The exact ball of the nearest `bits`-bit number to s (default: the
    working precision)."""
    return from_pair(*parse_pair(s, bits or flint.ctx.prec))


def mid(x: arb) -> arb:
    """x's midpoint as an exact ball."""
    return arb(x.mid())


def pair(x: arb) -> tuple[int, int]:
    """(m, e) of x's midpoint, as Python integers."""
    m, e = x.mid().man_exp()
    return int(m), int(e)


# ----------------------------------------------------------------------------
# Exact number -> text
# ----------------------------------------------------------------------------

def _scaled(m: int, e: int, s: int) -> tuple[int, int, int]:
    """(q, r, d) with m * 2**e * 10**s = (q + r/d), 0 <= r < d: the integer
    part and the remainder of a positive number scaled by a power of ten."""
    if s >= 0:
        num = m * _pow10(s)
        if e >= 0:
            return num << e, 0, 1
        q = num >> -e
        return q, num - (q << -e), 1 << -e
    num, den = m, _pow10(-s)
    if e >= 0:
        num <<= e
    else:
        den <<= -e
    q, r = divmod(num, den)
    return q, r, den


def _digits(x: arb, n: int) -> tuple[bool, str, int]:
    """(negative, the n significant decimal digits of x's midpoint rounded to
    nearest with ties to even, E) with the value 0.d1d2...dn * 10**E; MPFR's
    mpfr_get_str with RNDN.  ("", 0) digits for zero."""
    m, e = pair(x)
    if m == 0:
        return False, "", 0
    neg = m < 0
    m = -m if neg else m
    # E: 10**(E-1) <= value < 10**E, estimated from the leading bits, then
    # checked on the truncated digits.
    b = m.bit_length()
    top = m >> (b - 53) if b > 53 else m << (53 - b)
    E = math.floor(math.log10(top) + (b + e - 53) * 0.30102999566398120) + 1
    while True:
        q, r, den = _scaled(m, e, n - E)
        if q >= _pow10(n):
            E += 1
        elif q < _pow10(n - 1):
            E -= 1
        else:
            break
    if 2 * r > den or (2 * r == den and q & 1):
        q += 1
        if q == _pow10(n):
            q //= 10
            E += 1
    return neg, str(q), E


def pmp_text(x: arb, n: int) -> str:
    """x's midpoint with n significant digits as 'd.ddd...e<exp>' (n digits,
    trailing zeros kept, 'e0' included), or '0': the text of every PMP number
    that is not the problem's own string."""
    neg, d, E = _digits(x, n)
    if not d:
        return "0"
    frac = d[1:] if len(d) > 1 else "0"
    return ("-" if neg else "") + d[0] + "." + frac + "e" + str(E - 1)


def pmp_digits(bits: int) -> int:
    """Significant digits that read back as the same `bits`-bit number
    (ceil(bits * log10 2) + 1 suffice; 4 more for margin)."""
    return int(bits * 0.30102999566398114) + 4


_LOG2_10 = 3.3219280948873626


def text(x: arb, n: int | None = None) -> str:
    """x's midpoint for outputs and logs, written exactly as mpmath writes the
    same number (str, or nstr(x, n)), so outputs and logs keep their look: n
    significant digits (default: as many as the working precision holds,
    mpmath's dps), trailing zeros dropped, fixed notation near unit
    magnitude.  The digits follow mpmath's own steps: a truncated expansion
    with 10 digits to spare, rounded to n with ties to even."""
    dps = n if n is not None else max(1, int(round(flint.ctx.prec / _LOG2_10) - 1))
    m, e = pair(x)
    if m == 0:
        return "0.0"
    sign = "-" if m < 0 else ""
    m = abs(m)
    # mpmath's to_digits_exp(x, dps + 10)
    bitprec = int((dps + 10) * _LOG2_10) + 10
    fixprec = max(bitprec - e - m.bit_length(), 0)
    fixdps = int(fixprec / _LOG2_10 + 0.5)
    sh = e + fixprec
    sf = m << sh if sh >= 0 else m >> -sh
    d = str((sf * _pow10(fixdps)) >> fixprec).rjust(dps + 10, "0")
    exponent = len(d) - fixdps - 1
    # mpmath's round_digits, to nearest
    if d[dps] == "5" and not d[dps + 1:].strip("0") and int(d[dps - 1]) % 2 == 0:
        d = d[:dps] + "4"
    if d[dps] in "56789":
        d = d[:dps]
        i = dps - 1
        while i >= 0 and d[i] == "9":
            i -= 1
        if i >= 0:
            d = d[:i] + str(int(d[i]) + 1) + "0" * (dps - i - 1)
        else:
            d = "1" + "0" * (dps - 1)
            exponent += 1
    else:
        d = d[:dps]
    if min(-(dps // 3), -5) < exponent < dps:
        if exponent < 0:
            d = "0" * (-exponent) + d
            split = 1
        else:
            split = exponent + 1
            if split > dps:
                d += "0" * (split - dps)
        exponent = 0
    else:
        split = 1
    d = (d[:split] + "." + d[split:]).rstrip("0")
    if d[-1] == ".":
        d += "0"
    return sign + d if exponent == 0 else sign + d + f"e{exponent:+}"


# ----------------------------------------------------------------------------
# Symmetric matrices of balls: certified positive definiteness, eigenvalues
# ----------------------------------------------------------------------------

def proved_pd(F: list, dim: int) -> bool:
    """True iff the balls prove the symmetric F (a dim x dim list of lists,
    upper triangle read) positive definite: every leading minor > 0
    (Sylvester).  False: not positive definite, or too close to singular to
    tell at this precision."""
    if dim == 1:
        return F[0][0] > 0
    if dim == 2:
        a, b, c = F[0][0], F[0][1], F[1][1]
        return a > 0 and a * c - b * b > 0
    if not F[0][0] > 0:
        return False
    M = arb_mat([[F[min(i, j)][max(i, j)] for j in range(dim)] for i in range(dim)])
    for m in range(2, dim + 1):
        sub = M if m == dim else arb_mat([[M[i, j] for j in range(m)] for i in range(m)])
        if not sub.det() > 0:
            return False
    return True


def min_eig(F: list, dim: int) -> arb:
    """The smallest eigenvalue of the symmetric F (upper triangle read) as an
    exact number: the midpoint of the computed value.  Closed form up to 2x2;
    above, flint's approximate eigenvalues at the working precision."""
    if dim == 1:
        return mid(F[0][0])
    if dim == 2:
        a, b, c = F[0][0], F[0][1], F[1][1]
        h = (a + c) / 2
        d = (a - c) / 2
        return mid(h - (d * d + b * b).nonnegative_part().sqrt())
    M = acb_mat([[F[min(i, j)][max(i, j)] for j in range(dim)] for i in range(dim)])
    return min(mid(v.real) for v in M.eig(algorithm="approx"))


def sup_abs(F: list, dim: int) -> arb:
    """max |F_rs| over the upper triangle, as an exact number."""
    best = ZERO
    for r in range(dim):
        for s in range(r, dim):
            v = abs(mid(F[r][s]))
            if v > best:
                best = v
    return best


# ----------------------------------------------------------------------------
# Pickling (grid workers send balls through pipes), exact
# ----------------------------------------------------------------------------

def _arb_parts(x: arb) -> tuple:
    m, e = pair(x)
    rm, re = pair(arb(x.rad()))
    return (m, e, rm, re)


def _arb_from_parts(m: int, e: int, rm: int, re: int) -> arb:
    x = from_pair(m, e)
    return x if rm == 0 else arb(x.mid(), from_pair(rm, re).mid())


def _reduce_arb(x: arb):
    return _arb_from_parts, _arb_parts(x)


def _mat_from_parts(nrows: int, ncols: int, parts: list) -> arb_mat:
    return arb_mat(nrows, ncols, [_arb_from_parts(*p) for p in parts])


def _reduce_arb_mat(M: arb_mat):
    return _mat_from_parts, (M.nrows(), M.ncols(), [_arb_parts(x) for x in M.entries()])


copyreg.pickle(arb, _reduce_arb)
copyreg.pickle(arb_mat, _reduce_arb_mat)

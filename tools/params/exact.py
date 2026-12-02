"""Exact lower-tail certificate and honest-abort cap.

Origin. The functions `exp_grid_upper`, `distribution`, `polynomial_product`,
`floor_root` and `full_cdf` are copied from
fast-bool-paper/experiments/optimizer/dense160_search.py (paper commit
048db09, sha256 128aa64d...). `joint_energy_cap` and `ceil_rational_root` are
copied from fast-bool-paper/experiments/optimizer/parameters.py (sha256
07fea390...). `certify_common_tilt` and its helpers are copied from
fast-bool-paper/experiments/analysis/tail_bounds.py (sha256 4ba22d24...).

Changes from the originals: the scalar constants (K, t), the grid (a, r), the
mass precision and the soundness target are parameters (a `Scalar`) instead of
module constants, and the certificate returns integers as Python ints so the
caller can serialize them as strings. The arithmetic is unchanged; the
regression test checks that the paper's point is reproduced bit for bit.

Every accepted inequality here uses Python integers or Fractions. Floats only
rank moment orders (an ordering mistake can lose optimality, never soundness)
and fill descriptive `*_approx` fields.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
import math
import sys

sys.set_int_max_str_digits(0)


@dataclass(frozen=True)
class Scalar:
    """Supplied one-row estimate Pr[E' <= z Q] <= K^c exp(t z), plus grid data."""
    name: str
    K: Fraction
    t: Fraction
    a: Fraction = Fraction(1, 1024)      # smallest grid point
    r: Fraction = Fraction(33, 32)       # grid ratio
    mass_bits: int = 192
    work_bits: int = 160
    degree: int = 128                    # Taylor degree for exp upper bounds
    b_upper: Fraction = Fraction(121, 500)  # upper bound on -log(K)/t

    def as_json(self) -> dict:
        return {"name": self.name, "K": str(self.K), "t": str(self.t),
                "grid_min": str(self.a), "grid_ratio": str(self.r),
                "mass_bits": self.mass_bits, "exp_work_bits": self.work_bits,
                "exp_taylor_degree": self.degree,
                "comparison_support_factor_upper": str(self.b_upper)}


# The paper's certified constants (CertifiedJL scalar estimate).
PAPER = Scalar("paper", Fraction(681, 1250), Fraction(25123, 10000))
# The Lean route's constants (NormComparison.lean). Only used through the
# float model in screen.py; never certified here.
LEAN = Scalar("lean", Fraction(21, 40), Fraction(3), b_upper=Fraction(43, 200))


def ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


@lru_cache(None)
def exp_grid_upper(s: Scalar, j: int) -> int:
    """2^work_bits times exp(t*a*r**j), rounded upward with an exact Taylor tail."""
    fp = 1 << s.work_bits
    x = s.t * s.a * s.r**j
    assert 0 <= x < s.degree + 2
    a, b = x.numerator, x.denominator
    term = total = fp
    for k in range(1, s.degree + 1):
        term = ceil_div(term * a, b * k)
        total += term
    omitted = ceil_div(term * a, b * (s.degree + 1))
    remainder = ceil_div(omitted * b * (s.degree + 2), b * (s.degree + 2) - a)
    return total + remainder


@lru_cache(None)
def distribution(s: Scalar, width: int) -> tuple[int, tuple[int, ...]]:
    """Upward-rounded grid CDF of the comparison variable Z_c, as integer masses."""
    D = 1 << s.mass_bits
    fp = 1 << s.work_bits
    p = s.K**width

    def cdf(j):
        return min(D, ceil_div(D * p.numerator * exp_grid_upper(s, j), p.denominator * fp))
    zero = previous = cdf(0)
    masses = []
    for j in range(4000):
        current = cdf(j + 1)
        assert current >= previous
        masses.append(current - previous)
        if current == D:
            assert zero + sum(masses) == D
            return zero, tuple(masses)
        previous = current
    raise AssertionError("grid unexpectedly large")


def polynomial_product(polynomials: list[tuple[int, ...]], mass_bits: int):
    """Exact convolution by coefficient packing, with no inter-slot carries."""
    layers = len(polynomials)
    slot_bytes = (layers * mass_bits + 8) // 8
    slot_bits = 8 * slot_bytes
    bound = 1 << slot_bits
    assert math.prod(sum(p) for p in polynomials) < bound
    encoded = 1
    for poly in polynomials:
        packed = int.from_bytes(b"".join(v.to_bytes(slot_bytes, "little") for v in poly), "little")
        encoded *= packed
    length = 1 + sum(len(p) - 1 for p in polynomials)
    raw = encoded.to_bytes(length * slot_bytes, "little")
    return tuple(int.from_bytes(raw[i * slot_bytes:(i + 1) * slot_bytes], "little")
                 for i in range(length))


def floor_root(value: int, degree: int) -> int:
    if degree == 1:
        return value
    x = 1 << ceil_div(value.bit_length(), degree)
    while True:
        y = ((degree - 1) * x + value // x**(degree - 1)) // degree
        if y >= x:
            break
        x = y
    while (x + 1)**degree <= value:
        x += 1
    while x**degree > value:
        x -= 1
    assert x**degree <= value < (x + 1)**degree
    return x


@lru_cache(None)
def full_cdf(s: Scalar, widths: tuple[int, ...], groups: int, bits: int) -> dict | None:
    """Largest grid rho with Pr[prod Z_{c_i} < rho]^groups <= 2^-bits, or None.

    `widths` must be sorted (the law is symmetric in the layer order); callers
    use `certify_lower` below.
    """
    D = 1 << s.mass_bits
    distributions = [distribution(s, c) for c in widths]
    polys = [p for _, p in distributions]
    coefficients = polynomial_product(polys, s.mass_bits)
    denominator = D**len(widths)
    positive_mass = math.prod(sum(p) for p in polys)
    assert sum(coefficients) == positive_mass
    numerator = denominator - positive_mass
    target = floor_root(1 << (s.mass_bits * len(widths) * groups - bits), groups)
    if numerator > target:
        return None
    exponent = 0
    for mass in coefficients:
        if numerator + mass > target:
            next_numerator = numerator + mass
            break
        numerator += mass
        exponent += 1
    else:
        raise AssertionError("entire probability cannot meet a tiny tail budget")
    assert numerator**groups * 2**bits <= denominator**groups
    assert next_numerator**groups * 2**bits > denominator**groups
    atom = 1 - math.prod(1 - s.K**c for c in widths)
    return {
        "rho_grid_exponent": exponent,
        "failure_numerator": numerator,
        "failure_denominator": denominator,
        "next_failure_numerator": next_numerator,
        "projection_bits_approx": groups * (math.log2(denominator) - math.log2(numerator)),
        "atom_barrier_bits_approx": groups * (math.log2(atom.denominator) - math.log2(atom.numerator)),
        "distribution_bins": [len(p) for p in polys],
    }


def certify_lower(s: Scalar, widths: tuple[int, ...], groups: int, bits: int) -> dict | None:
    return full_cdf(s, tuple(sorted(widths)), groups, bits)


def rho_of(s: Scalar, depth: int, exponent: int) -> Fraction:
    return s.a**depth * s.r**exponent


# ----------------------------------------------------------------------------
# Honest-abort cap (copied from parameters.py: joint_energy_cap).

def ceil_rational_root(numerator: int, denominator: int, order: int) -> int:
    """Smallest integer x with denominator*x**order >= numerator."""
    if numerator < 0 or denominator <= 0 or order < 1:
        raise ValueError("Expected nonnegative numerator, positive denominator/order")
    if numerator == 0:
        return 0
    bit_bound = max(0, numerator.bit_length() - denominator.bit_length() + 1)
    hi = 1 << ((bit_bound + order - 1) // order)
    while denominator * hi**order < numerator:
        hi *= 2
    lo = 0
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if denominator * mid**order >= numerator:
            hi = mid
        else:
            lo = mid
    return hi


@lru_cache(maxsize=100_000)
def joint_energy_cap(exponent: int, widths: tuple[int, ...], groups: int,
                     honest_bits: int, max_order: int = 256) -> dict:
    """Integer cap C with groups * 2^honest_bits * n^p * prod_i (c_i/2)_p <= C^p.

    n = 2^exponent. Floats rank moment orders 1..max_order; the three best are
    evaluated exactly and the smallest cap is kept.
    """
    log_product = 0.0
    approximate = []
    for order in range(1, max_order + 1):
        k = order - 1
        log_product += sum(math.log2(c + 2*k) - 1 for c in widths)
        log_cap = exponent + (math.log2(groups) + honest_bits + log_product) / order
        approximate.append((log_cap, order))
    best = None
    for _, order in sorted(approximate)[:3]:
        product = 1
        for c in widths:
            for k in range(order):
                product *= c + 2*k
        numerator = groups * 2**honest_bits * 2**(exponent * order) * product
        denominator = 2**(len(widths) * order)
        cap = ceil_rational_root(numerator, denominator, order)
        assert denominator * cap**order >= numerator
        certificate = {
            "order": order, "cap": cap,
            "moment_product_numerator": product,
            "moment_product_denominator": denominator,
        }
        if best is None or cap < best[0]:
            best = (cap, certificate)
    return best[1]


# ----------------------------------------------------------------------------
# Scalar self-checks (copied from tail_bounds.py and dense160_search.py).

def exp_neg_upper(x: Fraction, terms: int = 128) -> Fraction:
    """exp(-x) <= reciprocal of a finite positive Taylor sum, x>=0."""
    assert x >= 0
    term = total = Fraction(1)
    for k in range(1, terms + 1):
        term *= x / k
        total += term
    return 1 / total


def exp_upper(x: Fraction, terms: int = 128) -> Fraction:
    assert 0 <= x < terms + 2
    term = total = Fraction(1)
    for k in range(1, terms + 1):
        term *= x / k
        total += term
    first_omitted = term * x / (terms + 1)
    return total + first_omitted / (1 - x / (terms + 2))


def singleton_envelope_upper(tilt: Fraction) -> Fraction:
    e0 = exp_neg_upper(9 * tilt)
    e1 = exp_neg_upper(Fraction(49, 50)**2 * tilt)
    e2 = exp_neg_upper(Fraction(101, 50)**2 * tilt)
    return (1 + e0 + e1 + e2) / (2 * (1 - e0))


def scalar_self_check(s: Scalar) -> dict:
    """Exact checks on the supplied scalar constants used by a certificate."""
    if s.name != "paper":
        raise ValueError("only the paper constants are certified by this tool")
    upper = singleton_envelope_upper(s.t)
    assert s.t >= Fraction(1250, 2401)
    assert upper < s.K
    # -log(K)/t < b_upper, i.e. K * exp(t*b_upper) > 1, via a lower Taylor sum.
    x = s.t * s.b_upper
    lower_exp = sum(x**j / math.factorial(j) for j in range(20))
    assert s.K * lower_exp > 1
    for j in (0, 100, 250):
        assert Fraction(exp_grid_upper(s, j), 1 << s.work_bits) >= exp_upper(s.t * s.a * s.r**j)
    return {"singleton_envelope_below_K": True,
            "support_factor_certificate": "K*sum_{j<20}(t*b_upper)^j/j! > 1",
            "grid_exp_spot_checks": True}

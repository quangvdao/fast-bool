"""Float model of the lower-tail certificate, for screening only.

Nothing here accepts a parameter set. The screen uses it to pick topologies;
`exact.full_cdf` certifies every topology that reaches a params file. The
model mirrors `exact.full_cdf`: the same grid, the same comparison variables,
but masses are fixed-point integers at `bits` fractional bits that are
truncated after every convolution, and exp/K^c are doubles.

For the Lean route (K = 21/40, t = 3) the model also adds the per-stage
collapse probability 2^-c_i of `stage_collapse_le` (ternary entries have
no-two-consecutive bound 1/2) to each group's failure. That estimate is not
certified by anything in this repository.
"""
from __future__ import annotations

from functools import lru_cache
import math

from .exact import Scalar


@lru_cache(None)
def float_distribution(s: Scalar, width: int, bits: int) -> tuple[float, tuple[int, ...]]:
    """(zero mass as float, fixed-point masses of the grid bins at scale 2^bits)."""
    K, t, a, r = float(s.K), float(s.t), float(s.a), float(s.r)
    logp = width * math.log(K)

    def cdf(j):
        return min(1.0, math.exp(logp + t * a * r**j))
    zero = cdf(0)
    masses = []
    previous = zero
    j = 0
    while previous < 1.0:
        current = cdf(j + 1)
        masses.append(int(math.ldexp(current - previous, bits)))
        previous = current
        j += 1
        assert j < 4000
    return zero, tuple(masses)


def _pack(values, slot_bytes):
    return int.from_bytes(b"".join(v.to_bytes(slot_bytes, "little") for v in values), "little")


def convolve(x: tuple[int, ...], y: tuple[int, ...], bits: int) -> tuple[int, ...]:
    """Fixed-point convolution: inputs and output at scale 2^bits (truncated)."""
    slot_bits = 2 * bits + 2 + max(len(x), len(y)).bit_length()
    slot_bytes = (slot_bits + 7) // 8
    product = _pack(x, slot_bytes) * _pack(y, slot_bytes)
    length = len(x) + len(y) - 1
    raw = product.to_bytes(length * slot_bytes + slot_bytes, "little")
    return tuple(int.from_bytes(raw[i * slot_bytes:(i + 1) * slot_bytes], "little") >> bits
                 for i in range(length))


def precision_bits(groups: int, bits: int) -> int:
    return -(-bits // groups) + 40


class Partial:
    """Convolution of all widths but the first, kept as a cumulative sum."""
    __slots__ = ("poly", "cum", "widths")

    def __init__(self, poly, widths):
        self.poly = poly
        self.widths = tuple(widths)
        total = 0
        cum = []
        for m in poly:
            total += m
            cum.append(total)
        self.cum = cum

    def extend(self, s: Scalar, width: int, B: int) -> "Partial":
        return Partial(convolve(float_distribution(s, width, B)[1], self.poly, B),
                       (width,) + self.widths)


def make_partial(s: Scalar, widths, B: int) -> Partial:
    poly = float_distribution(s, widths[0], B)[1]
    for c in widths[1:]:
        poly = convolve(poly, float_distribution(s, c, B)[1], B)
    return Partial(poly, widths)


def grid_exponent(s: Scalar, widths, groups: int, bits: int = 136,
                  collapse: bool = False, partial: Partial | None = None) -> int | None:
    """Float estimate of `rho_grid_exponent` (None when even rho -> 0 fails).

    `partial` may hold the cumulative convolution of widths[1:] at precision
    `precision_bits(groups, bits)`. The exponent is the first convolution
    index s at which base + F(s) exceeds the budget, where
    F(s) = sum_i x_i * cum_{s-i} and x is the first width's grid law.
    """
    B = precision_bits(groups, bits)
    log_survive = sum(math.log1p(-float_distribution(s, c, B)[0]) for c in widths)
    extra = sum(2.0**-c for c in widths) if collapse else 0.0
    base = -math.expm1(log_survive) + extra
    target = 2.0 ** (-bits / groups)
    if base > target:
        return None
    if partial is None:
        partial = make_partial(s, widths[1:], B)
    x = float_distribution(s, widths[0], B)[1]
    cum = partial.cum
    last = len(cum) - 1
    top = cum[-1]
    budget = int(math.ldexp(target - base, B))

    def F(t):
        acc = 0
        for i in range(min(len(x), t + 1)):
            j = t - i
            acc += x[i] * (cum[j] if j <= last else top)
        return acc >> B
    lo, hi = 0, len(x) + last          # F(hi) is the full mass, above any budget
    if F(hi - 1) <= budget:
        raise AssertionError("tail budget exceeds total mass")
    while lo < hi:
        mid = (lo + hi) // 2
        if F(mid) > budget:
            hi = mid
        else:
            lo = mid + 1
    return lo


def float_cap_log2(log_n: int, widths, groups: int, honest_bits: int = 40,
                   max_order: int = 256) -> tuple[float, int]:
    """log2 of the honest cap at the best moment order, and that order."""
    log_product = 0.0
    best = None
    for order in range(1, max_order + 1):
        k = order - 1
        log_product += sum(math.log2(c + 2 * k) - 1 for c in widths)
        value = log_n + (math.log2(groups) + honest_bits + log_product) / order
        if best is None or value < best[0]:
            best = (value, order)
    return best

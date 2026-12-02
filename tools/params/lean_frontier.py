#!/usr/bin/env python3
"""Source thresholds of the paper's frontier schedules under the Lean constants.

The Lean development (projection-certificates, `FastBool/Main.lean`) proves
soundness with the per-stage small-ball bound min(1, (21/40)^c e^{3u}), a
collapse term eps = 1 - prod_i (1 - 2^-c_i), and the fan-in condition
f_i (tau_{i-1} - 1) <= (q - 1) / 2 with tau_i = 2^{L-i} floor(sqrt C) + 1.
This script applies the same tail computation to every row of the paper's
frontier table (Table 1) on a geometric grid, using `geometric_reference`
from the Lean repository's `scripts/fastbool_certificate.py`, and reports
log2 Q0 = log2((C + 1) / eta) together with the fan-in margin for p64.

Only the selected schedule (4 chains, widths (43,43,43,43,40)) has a Lean
certificate; the other rows are computed here, not checked in Lean.

Usage: lean_frontier.py LEAN_REPO [--ratio NUM/DEN]
"""

import argparse
import importlib.util
import math
import sys
from fractions import Fraction

P64 = 2**64 - 59
N = 2**30
MOMENT_ORDER = 20

# (chains, widths, radix exponents) of Table 1 at n = 2^30.
ROWS = [
    (10, (24,) * 9 + (16,), (14, 6, 3, 1, 1, 1, 1, 1, 1, 1)),
    (5, (35, 35, 35, 32), (15, 5, 5, 5)),
    (4, (43, 43, 43, 43, 40), (15, 5, 4, 3, 3)),
    (2, (80, 80, 80), (15, 8, 7)),
    (1, (157, 160), (19, 11)),
]


def honest_cap(widths, g, n, p=MOMENT_ORDER):
    """Smallest C with g n^p prod_i (c_i/2)_p / C^p <= 2^-40."""
    m = Fraction(1)
    for c in widths:
        for j in range(p):
            m *= Fraction(c, 2) + j
    x = g * n**p * m * 2**40
    lo, hi = 1, 1
    while hi**p < x:
        hi *= 2
    while lo < hi:
        mid = (lo + hi) // 2
        if mid**p >= x:
            hi = mid
        else:
            lo = mid + 1
    return lo


def fan_in_margin_bits(widths, exps, cap, q):
    """min_i log2(((q-1)/2) / (f_i (tau_{i-1} - 1)))."""
    L = len(widths)
    root = math.isqrt(cap)
    tau = [2 ** (L - i) * root + 1 for i in range(L + 1)]
    worst = math.inf
    for i in range(L):
        fan = 2 ** exps[i] if i == 0 else widths[i - 1] * 2 ** exps[i]
        worst = min(worst, math.log2(((q - 1) // 2) / (fan * (tau[i] - 1))))
    return worst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lean_repo")
    ap.add_argument("--ratio", default="33/32")
    args = ap.parse_args()
    spec = importlib.util.spec_from_file_location(
        "fbc", f"{args.lean_repo}/scripts/fastbool_certificate.py")
    fbc = importlib.util.module_from_spec(spec)
    sys.modules["fbc"] = fbc
    spec.loader.exec_module(fbc)
    r = Fraction(args.ratio)
    print(f"grid ratio {r}, constants K = {fbc.K}, t = {fbc.T}")
    print("chains | widths | eta | log2 Q0 | tail bits | fan-in margin p64 (bits)")
    for g, widths, exps in ROWS:
        cap = honest_cap(widths, g, N)
        eps = fbc.eps_fraction(widths)
        ref = fbc.geometric_reference(widths, eps, Fraction(1, 1024), r, groups=g)
        assert ref["ok"], (g, widths)
        q0 = (cap + 1) / ref["rho"]
        print(f"{g} | {widths} | {ref['rho']:.2f} | {math.log2(q0):.2f} | "
              f"{ref['bits']:.2f} | {fan_in_margin_bits(widths, exps, cap, P64):.1f}",
              flush=True)


if __name__ == "__main__":
    main()

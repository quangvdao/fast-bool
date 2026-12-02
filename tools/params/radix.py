"""Geometry costs, the per-stage no-overflow bound, and the radix search.

Origin. `costs` and the dynamic program follow
fast-bool-paper/evidence/check_radix_optimization.py (`costs`, `dp_optimum`,
sha256 b33ce4f5...) and `verifier_products` follows dense160_search.py. The
changes: the source size 2^k and the weight theta are parameters, theta may
be a fraction, and every stage has an upper bound on its radix exponent. The
bound comes from the Lean no-overflow lemma (see `overflow_exponent_bounds`).
With no bounds the program returns exactly what `dp_optimum` returns,
including its tie-breaking (objective, then S, then exponents in
lexicographic order).

Radices are powers of two. The source length is n = 2^k and the radices of a
chain multiply to n, so by unique factorization each radix is a power of two.
A radix that is not a power of two needs a padded source; docs/params.md
explains why that does not pay.
"""
from __future__ import annotations

from fractions import Fraction
from math import isqrt


def costs(exponents, groups, widths):
    """(V, S, W): matrix entries, retained nonterminal prefix, forward work after layer 1."""
    n = 1 << sum(exponents)
    previous = 1
    consumed = 0
    public = retained = forward_tail = 0
    for i, (exponent, width) in enumerate(zip(exponents, widths)):
        if i:
            forward_tail += groups * previous * width * (n >> consumed)
        public += groups * previous * width * (1 << exponent)
        consumed += exponent
        if i + 1 < len(widths):
            retained += groups * width * (n >> consumed)
        previous = width
    return public, retained, forward_tail


def verifier_products(groups, widths, exponents):
    """Extension-field products of the cheaper reverse contraction per core."""
    result = 2**exponents[0] - 1
    for i in range(1, len(widths)):
        d = 2**exponents[i]
        result += min(groups * widths[i - 1] * (d - 1),
                      (d - 1) + groups * widths[i - 1] * widths[i])
    return result


def lean_thresholds(cap: int, depth: int) -> list[int]:
    """Thresholds tau_0..tau_L for the no-overflow check.

    tau_i = 2^(L-i) * (2*isqrt(cap) + 1). They satisfy the collapse
    hypothesis 2*(tau_{i+1} - 1) < tau_i, and an accepted output (squared
    norm <= cap) is small at tau_L. Each is at least the collapse threshold
    2^(L-i) * isqrt(cap) + 1 of the Lean proof (`tau` in
    ProjectionCertificates/FastBool/Params.lean of
    https://github.com/quangvdao/projection-certificates), so a schedule that
    passes this check also meets the proof's fan-in condition.
    """
    m = isqrt(cap)
    return [(1 << (depth - i)) * (2 * m + 1) for i in range(depth + 1)]


def overflow_exponent_bounds(q: int, cap: int, widths) -> list[int] | None:
    """Largest radix exponent e_i at each stage with f_i*(tau_i - 1) <= (q-1)/2.

    The fan-in of stage i (0-based) is f_i = c_{i-1} * 2^{e_i}, with c_{-1} = 1,
    and every ternary entry has absolute value at most 1 (bound = 1). This is
    the hypothesis `hfan` of `ctr_mul_eq_mul_ctr` in
    MultiStage/Lemmas/NoOverflow.lean. Returns None when some stage fails even
    with radix 2.
    """
    half = (q - 1) // 2
    tau = lean_thresholds(cap, len(widths))
    bounds = []
    for i in range(len(widths)):
        previous = widths[i - 1] if i else 1
        unit = previous * (tau[i] - 1)
        if 2 * unit > half:
            return None
        e = (half // unit).bit_length() - 1      # largest e with unit*2^e <= half
        assert unit << e <= half < unit << (e + 1)
        bounds.append(e)
    return bounds


def overflow_ledger(q: int, cap: int, widths, exponents) -> dict:
    """Exact per-stage no-overflow check for a chosen geometry."""
    half = (q - 1) // 2
    tau = lean_thresholds(cap, len(widths))
    stages = []
    for i, e in enumerate(exponents):
        previous = widths[i - 1] if i else 1
        fan_in = previous << e
        lhs = fan_in * (tau[i] - 1)
        stages.append({"stage": i, "fan_in": fan_in, "tau": str(tau[i]),
                       "lhs": str(lhs), "ok": lhs <= half})
    return {"rule": "f_i*(tau_i-1) <= (q-1)/2, tau_i = 2^(L-i)*(2*isqrt(cap)+1)",
            "half_q": str(half), "stages": stages,
            "ok": all(s["ok"] for s in stages)}


def optimize(log_n: int, groups: int, widths, theta: Fraction = Fraction(1),
             max_exponents=None):
    """Minimize V + theta*S over exponent vectors with e_i >= 1, sum = log_n.

    `max_exponents[i]` bounds e_i (None means no bound). Returns
    (objective, S, exponents) with objective = den*V + num*S for
    theta = num/den, or None if no exponent vector satisfies the bounds.
    """
    theta = Fraction(theta)
    num, den = theta.numerator, theta.denominator
    depth = len(widths)
    caps = list(max_exponents) if max_exponents else [log_n] * depth
    n = 1 << log_n
    # best[u] = (objective, S, exps) for layers i.. given u bits consumed.
    best = {log_n: (0, 0, ())}
    for i in range(depth - 1, -1, -1):
        previous = widths[i - 1] if i else 1
        public_unit = den * groups * previous * widths[i]
        retained_unit = groups * widths[i] if i + 1 < depth else 0
        layers_after = depth - i - 1
        new = {}
        for used in range(i, log_n - layers_after):
            choice = None
            top = min(caps[i], log_n - used - layers_after)
            for e in range(1, top + 1):
                rest = best.get(used + e)
                if rest is None:
                    continue
                s = retained_unit * (n >> (used + e))
                candidate = (public_unit * (1 << e) + num * s + rest[0], s + rest[1],
                             (e,) + rest[2])
                if choice is None or candidate < choice:
                    choice = candidate
            if choice is not None:
                new[used] = choice
        best = new
    return best.get(0)

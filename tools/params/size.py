"""Stage 2: size a certified topology for one prime q and one source size n = 2^k.

Every check here is an exact integer or Fraction inequality. The q- and
n-dependent checks are:

  paper route (the certified proof, paper Section 3):
    terminal_cap_below_comparison_ceiling   9*C < q^2
    comparison_chain_never_clips            9*Q0*max_k prod_{i<=k} b*c_i <= q^2
    source_threshold_below_modulus          Q0 < q
    canonical_defect_no_wrap                n*Q0 < (q - Q0)^2
  Lean route (MultiStage/Lemmas/NoOverflow.lean), per stage and per radix:
    no_overflow                             c_{i-1}*d_i*(tau_i - 1) <= (q-1)/2

C depends on n (honest moments); Q0 = (C+1)/rho depends on n through C. The
no-overflow bound depends on q, C (through tau), the widths and the radices.
The radix search enforces it when `overflow=True` (the default).
"""
from __future__ import annotations

from fractions import Fraction
import math

from . import exact, radix
from .model import HONEST_BITS, PRIMES, Topology, frac

THETAS = (Fraction(0), Fraction(1, 16), Fraction(1, 4), Fraction(1), Fraction(4),
          Fraction(16), Fraction(1024))


def log2_fraction(x: Fraction) -> float:
    return math.log2(x.numerator) - math.log2(x.denominator)


def max_prefix(widths, b_upper: Fraction) -> Fraction:
    prefix = peak = Fraction(1)
    for c in widths:
        prefix *= b_upper * c
        peak = max(peak, prefix)
    return peak


def topology_checks(top: Topology, rho: Fraction, q: int, log_n: int,
                    s: exact.Scalar = exact.PAPER) -> dict:
    n = 1 << log_n
    cap_cert = exact.joint_energy_cap(log_n, top.widths, top.groups, HONEST_BITS, 256)
    C = cap_cert["cap"]
    order = cap_cert["order"]
    num, den = cap_cert["moment_product_numerator"], cap_cert["moment_product_denominator"]
    # Honest abort: g * 2^40 * n^p * prod (c_i/2)_p <= C^p, i.e. with the stored
    # numerator/denominator form of prod (c_i/2)_p.
    honest_ok = top.groups * 2**HONEST_BITS * n**order * num <= den * C**order
    Q0 = Fraction(C + 1) / rho
    peak = max_prefix(top.widths, s.b_upper)
    checks = {
        "honest_abort_moment_bound": honest_ok,
        "terminal_cap_below_comparison_ceiling": 9 * C < q * q,
        "comparison_chain_never_clips": 9 * Q0 * peak <= q * q,
        "source_threshold_below_modulus": Q0 < q,
        "canonical_defect_no_wrap": Q0 < q and n * Q0 < (q - Q0)**2,
    }
    return {"cap": C, "order": order, "moment_num": num, "moment_den": den,
            "Q0": Q0, "max_prefix": peak, "checks": checks}


def geometry_row(top: Topology, log_n: int, exps, q: int, cap: int, theta) -> dict:
    V, S, W = radix.costs(exps, top.groups, top.widths)
    ledger = radix.overflow_ledger(q, cap, top.widths, exps)
    return {"theta": frac(Fraction(theta)), "radix_exponents": list(exps),
            "R1": top.first_layer_rows, "V": V, "S": S, "W": W,
            "P": radix.verifier_products(top.groups, top.widths, exps),
            "no_overflow": ledger["ok"],
            "overflow_margin_bits": min(
                math.log2(int(ledger["half_q"])) - math.log2(int(st["lhs"]))
                for st in ledger["stages"])}


def size(cert: dict, prime: str, log_n: int, thetas=THETAS, overflow: bool = True) -> dict:
    """Exact sizing record for a certified topology."""
    assert cert["certified"]
    q = PRIMES[prime]
    top = Topology.from_json(cert["topology"])
    rho = Fraction(cert["rho"])
    t = topology_checks(top, rho, q, log_n)
    bounds = radix.overflow_exponent_bounds(q, t["cap"], top.widths) if overflow else None
    geometries = []
    seen = set()
    if not (overflow and bounds is None):
        for theta in thetas:
            result = radix.optimize(log_n, top.groups, top.widths, theta, bounds)
            if result is None:
                continue
            exps = result[2]
            if exps in seen:
                for g in geometries:
                    if tuple(g["radix_exponents"]) == exps:
                        g["thetas"].append(frac(theta))
                continue
            seen.add(exps)
            row = geometry_row(top, log_n, exps, q, t["cap"], theta)
            row["thetas"] = [frac(theta)]
            del row["theta"]
            if overflow:
                assert row["no_overflow"]
            geometries.append(row)
    feasible = all(t["checks"].values()) and bool(geometries)
    return {
        "topology": top.as_json(), "label": top.label(),
        "certificate_hash": cert["hash"],
        "prime": prime, "q": str(q), "log_n": log_n, "n": str(1 << log_n),
        "cap_per_group": str(t["cap"]), "honest_moment_order": t["order"],
        "honest_moment_numerator": str(t["moment_num"]),
        "honest_moment_denominator": str(t["moment_den"]),
        "rho": cert["rho"], "rho_grid_exponent": cert["rho_grid_exponent"],
        "source_threshold_Q0": frac(t["Q0"]),
        "source_threshold_log2_approx": log2_fraction(t["Q0"]),
        "norm_slack_approx": math.sqrt(float(t["Q0"] / (1 << log_n))),
        "comparison_prefix_max": frac(t["max_prefix"]),
        "checks": t["checks"],
        "overflow_enforced": overflow,
        "overflow_exponent_bounds": bounds,
        "overflow_feasible_at_radix_2": (radix.overflow_exponent_bounds(q, t["cap"], top.widths)
                                         is not None),
        "feasible": feasible,
        "geometries": geometries,
    }


def frontier_rows(sized: list[dict], axes=("R1", "V", "S", "W")) -> list[dict]:
    """Exact Pareto set (minimization) over all feasible geometries."""
    rows = []
    for rec in sized:
        if not rec["feasible"]:
            continue
        for g in rec["geometries"]:
            rows.append({"label": rec["label"], "topology": rec["topology"],
                         "certificate_hash": rec["certificate_hash"],
                         "cap_per_group": rec["cap_per_group"],
                         "source_threshold_log2_approx": rec["source_threshold_log2_approx"],
                         **g})
    return pareto(rows, axes)


def pareto(rows: list[dict], axes) -> list[dict]:
    keyed = sorted(rows, key=lambda r: tuple(r[a] for a in axes))
    out = []
    seen = set()
    for r in keyed:
        key = tuple(r[a] for a in axes)
        if key in seen:
            continue
        if any(all(o[a] <= r[a] for a in axes) for o in out):
            continue
        seen.add(key)
        out.append(r)
    return out

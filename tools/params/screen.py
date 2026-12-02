"""Broad float screen of topologies (the investigation). Nothing here is certified.

Search space. g groups with g in GROUPS (the divisors of 160 plus 3, 6, 7,
12), terminal width z = ceil(160/g) so the terminal count g*z is 160..168,
depth L in 2..16, and widths (a, b, ..., b, z): a first layer of width a,
L-2 middle layers of width b, then z. The lower-tail law is symmetric in the
layer order, and soundness is monotone in every width, so for each
(g, L, b) a binary search finds the narrowest feasible first layer a_min.
The screen keeps a in {a_min, a_min+1, a_min+2} and the uniform a = b, for
every b in [floor(140/g), ceil(320/g)] (first-layer rows up to 2x160;
for g >= 32 the range extends to 8z, since nothing narrower passes).

For each kept topology the screen computes, per (prime, n): the float honest
cap, Q0, the q-dependent checks, and radix vectors from the exact DP for each
theta in size.THETAS. Without overflow bounds the DP ignores q; with bounds
it enforces the Lean no-overflow condition for that q. Output: the Pareto
set over (R1, V, S, W) per (route, prime, n, overflow mode), plus a second
Pareto layer, as candidates for exact certification.
"""
from __future__ import annotations

from fractions import Fraction
import json
import math
from multiprocessing import Pool
import time

from . import exact, floatmodel, radix
from .model import HONEST_BITS, LOG_N_RANGE, PRIMES, SOUNDNESS_BITS
from .size import THETAS, pareto

GROUPS = (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 20, 32, 40, 80, 160)
DEPTHS = range(2, 17)
AXES = ("R1", "V", "S", "W")
ROUTES = {"paper": (exact.PAPER, False), "lean": (exact.LEAN, True)}


def width_range(g: int) -> tuple[int, int]:
    z = -(-160 // g)
    hi = -(-320 // g) if g <= 20 else max(-(-320 // g), 8 * z)
    return max(1, 140 // g), hi


def enumerate_group(args) -> list[tuple]:
    """All kept topologies for one g: (g, widths, float exponent)."""
    route, g = args
    s, collapse = ROUTES[route]
    z = -(-160 // g)
    lo, hi = width_range(g)
    hi = max(hi, z)
    B = floatmodel.precision_bits(g, SOUNDNESS_BITS)
    out = []

    def exponent(widths, partial):
        return floatmodel.grid_exponent(s, widths, g, SOUNDNESS_BITS, collapse, partial)

    def search(partial, rest):
        """Smallest feasible first width a in [lo, hi] given the other widths."""
        if exponent((hi,) + rest, partial) is None:
            return None
        left, right = lo, hi
        while left < right:
            mid = (left + right) // 2
            if exponent((mid,) + rest, partial) is None:
                left = mid + 1
            else:
                right = mid
        return left

    def emit(a, rest, partial):
        e = exponent((a,) + rest, partial)
        if e is not None:
            out.append((g, (a,) + rest, e))

    zpart = floatmodel.make_partial(s, (z,), B)
    a_min = search(zpart, (z,))
    if a_min is not None:
        for a in range(a_min, min(hi, a_min + 2) + 1):
            emit(a, (z,), zpart)
    for b in range(lo, hi + 1):
        partial = zpart
        for depth in range(3, max(DEPTHS) + 1):
            partial = partial.extend(s, b, B)
            rest = (b,) * (depth - 2) + (z,)
            a_min = search(partial, rest)
            if a_min is None:
                continue
            keep = set(range(a_min, min(hi, a_min + 2) + 1))
            if b >= a_min:
                keep.add(b)
            for a in sorted(keep):
                emit(a, rest, partial)
    return out


def float_checks(route: str, q: int, log_n: int, widths, log_cap: float, log_rho: float,
                 s: exact.Scalar) -> list[str]:
    """Names of the failed q-dependent topology checks (float, screening only)."""
    lq = math.log2(q)
    lQ0 = log_cap - log_rho
    eps = 1e-9
    failed = []
    if not log_cap + math.log2(9) < 2 * lq - eps:
        failed.append("terminal_cap_below_comparison_ceiling")
    if not lQ0 < lq - eps:
        failed.append("source_threshold_below_modulus")
    elif not log_n + lQ0 < 2 * math.log2(q - 2.0**lQ0) - eps:
        failed.append("canonical_defect_no_wrap")
    if route == "paper":
        peak = prefix = 0.0
        for c in widths:
            prefix += math.log2(float(s.b_upper) * c)
            peak = max(peak, prefix)
        if not math.log2(9) + lQ0 + peak <= 2 * lq - eps:
            failed.append("comparison_chain_never_clips")
    return failed


def evaluate_chunk(args) -> dict:
    """Frontier contributions of a chunk of topologies, for every (prime, n, mode).

    Also returns, under key "p128only", every (topology, n, mode) that passes
    under p128 and fails under p64, with its p128 geometries.
    """
    route, chunk, log_ns = args
    s, _ = ROUTES[route]
    rows: dict[str, list] = {}
    only = []
    for g, widths, e in chunk:
        depth = len(widths)
        log_rho = depth * math.log2(float(s.a)) + e * math.log2(float(s.r))
        for log_n in log_ns:
            if log_n < depth:
                continue
            log_cap, order = floatmodel.float_cap_log2(log_n, widths, g, HONEST_BITS)
            cap = int(2.0**log_cap) + 1
            free = {}
            for theta in THETAS:
                res = radix.optimize(log_n, g, widths, theta)
                free.setdefault(res[2], []).append(theta)
            status = {}
            for prime, q in PRIMES.items():
                failed = float_checks(route, q, log_n, widths, log_cap, log_rho, s)
                bounds = radix.overflow_exponent_bounds(q, cap, widths)
                for mode in ("free", "overflow"):
                    why = list(failed)
                    if mode == "overflow" and bounds is None:
                        why.append("no_overflow")
                    if why:
                        status[(prime, mode)] = (why, None)
                        continue
                    if mode == "free":
                        geoms = list(free)
                    else:
                        geoms = []
                        for exps, thetas in free.items():
                            if all(x <= y for x, y in zip(exps, bounds)):
                                geoms.append(exps)
                            else:
                                for theta in thetas:
                                    res = radix.optimize(log_n, g, widths, theta, bounds)
                                    if res is not None:
                                        geoms.append(res[2])
                    out = []
                    for exps in sorted(set(geoms)):
                        V, S, W = radix.costs(exps, g, widths)
                        out.append({"R1": g * widths[0], "V": V, "S": S, "W": W,
                                    "groups": g, "widths": list(widths),
                                    "exps": list(exps), "rho_exp": e,
                                    "log2Q0": log_cap - log_rho, "log2cap": log_cap})
                    status[(prime, mode)] = ([], out)
                    rows.setdefault(f"{route}|{prime}|{log_n}|{mode}", []).extend(out)
            for mode in ("free", "overflow"):
                why64, _ = status[("p64", mode)]
                why128, geoms128 = status[("p128", mode)]
                if why64 and not why128:
                    only.append({"groups": g, "widths": list(widths), "log_n": log_n,
                                 "mode": mode, "p64_fails": why64, "rows": geoms128,
                                 "log2Q0": log_cap - log_rho})
    result = {k: two_layers(v) for k, v in rows.items()}
    result["p128only"] = only
    return result


def epsilon_gap(row, frontier) -> float:
    """min over frontier points y of max_a y_a/x_a. At most 1: some point of the
    frontier weakly dominates x. Above 1: x is outside the frontier's reach by
    that factor in its best axis."""
    return min(max(y[a] / row[a] for a in AXES) for y in frontier)


def summarize_only(route, only, frontiers) -> list[dict]:
    out = []
    for rec in only:
        n, mode = rec["log_n"], rec["mode"]
        f64 = frontiers.get(f"{route}|p64|{n}|{mode}", [])
        f128 = frontiers.get(f"{route}|p128|{n}|{mode}", [])
        keys128 = {(r["groups"], tuple(r["widths"]), tuple(r["exps"])) for r in f128}
        best = None
        on = []
        for r in rec["rows"]:
            gap = epsilon_gap(r, f64) if f64 else float("inf")
            if best is None or gap > best[0]:
                best = (gap, r)
            if (r["groups"], tuple(r["widths"]), tuple(r["exps"])) in keys128:
                on.append(r["exps"])
        out.append({"groups": rec["groups"], "widths": rec["widths"], "log_n": n,
                    "mode": mode, "p64_fails": rec["p64_fails"], "log2Q0": rec["log2Q0"],
                    "on_p128_frontier_exps": on,
                    "best_gap_vs_p64_frontier": best[0],
                    "best_row": best[1]})
    return out


def two_layers(rows):
    first = pareto(rows, AXES)
    ids = {id(r) for r in first}
    second = pareto([r for r in rows if id(r) not in ids], AXES)
    return first + second


def run(route: str, jobs: int, log_ns, out_path, chunk_size: int = 200) -> dict:
    t0 = time.monotonic()
    with Pool(jobs) as pool:
        lists = pool.map(enumerate_group, [(route, g) for g in GROUPS])
    topologies = [t for lst in lists for t in lst]
    print(f"[{route}] {len(topologies)} topologies kept by the soundness screen "
          f"({time.monotonic() - t0:.1f}s)", flush=True)
    chunks = [(route, topologies[i:i + chunk_size], tuple(log_ns))
              for i in range(0, len(topologies), chunk_size)]
    merged: dict[str, list] = {}
    with Pool(jobs) as pool:
        for i, part in enumerate(pool.imap_unordered(evaluate_chunk, chunks), 1):
            for k, v in part.items():
                merged.setdefault(k, []).extend(v)
            if i % 20 == 0 or i == len(chunks):
                print(f"[{route}] {i}/{len(chunks)} chunks ({time.monotonic() - t0:.1f}s)",
                      flush=True)
    result = {"route": route, "scalar": ROUTES[route][0].as_json(),
              "collapse_term_added": ROUTES[route][1],
              "groups": list(GROUPS), "depths": [min(DEPTHS), max(DEPTHS)],
              "thetas": [str(t) for t in THETAS], "log_ns": list(log_ns),
              "topologies_screened": len(topologies),
              "topologies": [[g, list(w), e] for g, w, e in topologies],
              "frontiers": {}, "second_layer": {}}
    only = merged.pop("p128only", [])
    for k, v in sorted(merged.items()):
        first = pareto(v, AXES)
        ids = {id(r) for r in first}
        result["frontiers"][k] = first
        result["second_layer"][k] = pareto([r for r in v if id(r) not in ids], AXES)
    result["p128_only"] = summarize_only(route, only, result["frontiers"])
    result["seconds"] = time.monotonic() - t0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result) + "\n")
    print(f"[{route}] wrote {out_path} ({result['seconds']:.1f}s)", flush=True)
    return result

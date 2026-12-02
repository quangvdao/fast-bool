"""The certify / size / params / rank / verify commands."""
from __future__ import annotations

from fractions import Fraction
import json
import math
from multiprocessing import Pool
from pathlib import Path
import time

from . import certify, exact, radix
from .model import (LOG_N_RANGE, PRIMES, REPO, TERMINAL_RULE_TEXT, Topology, frac,
                    provenance)
from .size import THETAS, frontier_rows, size

PARAMS_DIR = REPO / "params"
SELECTED = Topology(4, (43, 43, 43, 43, 40))   # the engine's balanced family
SELECTED_THETA = Fraction(1)                     # V + S, as in the engine table
FRONTIER_AXES = ("R1", "V", "S", "W")


def curated_topologies() -> list[Topology]:
    """The 179 topologies of dense160_search.topology_list (copied verbatim)."""
    K = 681 / 1250
    cases = set()
    for g in (1, 2, 4, 5, 8, 10, 16, 20, 32, 40, 80, 160):
        terminal = 160 // g
        for depth in range(2, 7):
            def barrier(h):
                z = 1 - (1 - K**h)**(depth - 1) * (1 - K**terminal)
                if z == 0:
                    z = (depth - 1) * K**h + K**terminal
                return -g * math.log2(z)
            h = next(c for c in range(1, 205) if barrier(c) >= 137.25)
            for prior in {h, h + 4, terminal}:
                if barrier(prior) > 136.05:
                    cases.add((g, (prior,) * (depth - 1) + (terminal,)))
    for g, h, terminal in ((1, 160, 160), (5, 40, 32), (10, 24, 16),
                           (10, 32, 16), (16, 20, 10)):
        for depth in (3, 4, 5, 6, 8, 9, 10):
            cases.add((g, (h,) * (depth - 1) + (terminal,)))
    for g, h, terminal in ((10, 24, 16), (16, 20, 10)):
        for depth in range(11, 17):
            cases.add((g, (h,) * (depth - 1) + (terminal,)))
    for depth in (3, 4, 5, 6):
        for g, first, middle, last in ((5, 36, 40, 32), (5, 32, 40, 32),
                                      (10, 20, 24, 16), (16, 16, 20, 10)):
            cases.add((g, (first,) + (middle,) * (depth - 2) + (last,)))
    return [Topology(g, w) for g, w in sorted(cases, key=lambda z: (len(z[1]), z[0], z[1]))]


# ---------------------------------------------------------------------------
# certify

def _certify_one(top_json):
    top = Topology.from_json(top_json)
    t = time.monotonic()
    cert = certify.load_or_compute(top)
    return top.label(), cert["hash"], cert["certified"], time.monotonic() - t


def certify_many(tops: list[Topology], jobs: int):
    tops = sorted(set(tops), key=lambda t: -t.depth)   # slow (deep) ones first
    results = []
    with Pool(jobs) as pool:
        for i, r in enumerate(pool.imap_unordered(_certify_one, [t.as_json() for t in tops]), 1):
            results.append(r)
            if i % 50 == 0 or i == len(tops):
                ok = sum(1 for x in results if x[2])
                print(f"{i}/{len(tops)} certificates; {ok} certified", flush=True)
    return results


def cmd_certify(args):
    if args.candidates:
        data = json.loads(args.candidates.read_text())
        tops = [Topology.from_json(t) for t in data["topologies"]]
        certify_many(tops, args.jobs)
        return
    cert = certify.load_or_compute(Topology(args.groups, args.widths))
    print(json.dumps({k: v for k, v in cert.items()
                      if k not in ("failure_numerator", "failure_denominator",
                                   "next_failure_numerator", "rho", "provenance")}, indent=1))


def cmd_size(args):
    cert = certify.load_or_compute(Topology(args.groups, args.widths))
    if not cert["certified"]:
        print("not certified:", cert["reason"])
        return
    rec = size(cert, args.prime, args.log_n, overflow=not args.no_overflow)
    rec.pop("source_threshold_Q0")
    rec.pop("rho")
    rec.pop("honest_moment_numerator")
    rec.pop("honest_moment_denominator")
    print(json.dumps(rec, indent=1))


# ---------------------------------------------------------------------------
# candidates

def cmd_candidates(args):
    screen = json.loads(args.screen.read_text())
    seen = set()

    def add(g, widths, why):
        key = (g, tuple(widths))
        if key not in seen:
            seen.add(key)
            out.append({"groups": g, "widths": list(widths), "source": why})
    out = []
    add(SELECTED.groups, SELECTED.widths, "engine balanced family")
    for table in ("frontiers", "second_layer"):
        for key, rows in screen[table].items():
            for r in rows:
                g, w = r["groups"], r["widths"]
                add(g, w, f"screen {table} {key}")
                # Neighbor with a wider first layer, in case the exact
                # certificate rejects the float screen's narrowest choice.
                add(g, [w[0] + 1] + w[1:], f"neighbor of {key}")
    # Shapes feasible only under p128 that reach the screened p128 frontier or
    # escape the p64 frontier: certify them so the exact report can place them.
    for rec in screen.get("p128_only", []):
        if rec["on_p128_frontier_exps"] or rec["best_gap_vs_p64_frontier"] > 1:
            add(rec["groups"], rec["widths"], f"p128-only n={rec['log_n']} {rec['mode']}")
    for top in curated_topologies():
        add(top.groups, top.widths, "dense160 curated list")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"screen": str(args.screen.relative_to(REPO)),
                                       "topologies": out}, indent=0) + "\n")
    print(f"{len(out)} candidate topologies -> {args.output}")


# ---------------------------------------------------------------------------
# params

def certified_pool() -> list[dict]:
    pool = []
    for path in sorted(certify.CERT_DIR.glob("*.json")):
        cert = json.loads(path.read_text())
        if cert.get("certified") and cert["scalar"]["name"] == "paper":
            pool.append(cert)
    return pool


def compact_row(r: dict) -> dict:
    return {k: r[k] for k in ("label", "topology", "certificate_hash", "radix_exponents",
                              "thetas", "R1", "V", "S", "W", "P", "cap_per_group",
                              "source_threshold_log2_approx", "overflow_margin_bits")}


def _params_for(args):
    prime, log_n = args
    pool = certified_pool()
    sized = {}
    sized_free = {}
    for cert in pool:
        sized[cert["hash"]] = size(cert, prime, log_n, overflow=True)
        sized_free[cert["hash"]] = size(cert, prime, log_n, overflow=False)
    front = frontier_rows(list(sized.values()), FRONTIER_AXES)
    front_free = frontier_rows(list(sized_free.values()), FRONTIER_AXES)
    sel_cert = certify.load_or_compute(SELECTED)
    sel = size(sel_cert, prime, log_n, thetas=(SELECTED_THETA,), overflow=True)
    rho_expr = {c["hash"]: c["rho_expression"] for c in pool}
    for r in front + front_free:
        r["rho_expression"] = rho_expr[r["certificate_hash"]]
        r["source_threshold_Q0_expression"] = f"({r['cap_per_group']}+1)/rho"
    record = {
        "schema": "fastbool-params/1",
        "prime": prime, "q": str(PRIMES[prime]), "log_n": log_n, "n": str(1 << log_n),
        "projection_bits": 136, "honest_abort_bits": 40,
        "terminal_rule": TERMINAL_RULE_TEXT,
        "scalar": exact.PAPER.as_json(),
        "selected": {"why": "engine balanced family, radices minimizing V+S under the "
                            "no-overflow bound", **sel},
        "frontier_axes": list(FRONTIER_AXES),
        "frontier": [{**compact_row(r), "rho_expression": r["rho_expression"],
                      "source_threshold_Q0_expression": r["source_threshold_Q0_expression"]}
                     for r in front],
        "pool": {"certified_topologies": len(pool),
                 "feasible_topologies": sum(1 for s in sized.values() if s["feasible"]),
                 "feasible_topologies_without_overflow_check":
                     sum(1 for s in sized_free.values() if s["feasible"]),
                 "thetas": [frac(t) for t in THETAS]},
        "provenance": provenance({"stage": "params", "prime": prime, "log_n": log_n,
                                  "pool": "every certified paper-route certificate in "
                                          "certificates/"}),
    }
    summary = {"prime": prime, "log_n": log_n,
               "frontier": [compact_row(r) for r in front],
               "frontier_without_overflow_check": [compact_row(r) for r in front_free],
               "infeasible": {h: {"label": s["label"],
                                  "failed": [k for k, v in s["checks"].items() if not v]
                                  + ([] if s["geometries"] else ["no_overflow"])}
                              for h, s in sized.items() if not s["feasible"]}}
    return record, summary


def cmd_params(args):
    jobs = [(p, k) for p in PRIMES for k in LOG_N_RANGE]
    summaries = []
    with Pool(args.jobs) as pool:
        for record, summary in pool.imap_unordered(_params_for, jobs):
            path = PARAMS_DIR / record["prime"] / f"n{record['log_n']}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(record, indent=1) + "\n")
            summaries.append(summary)
            print(f"wrote {path.relative_to(REPO)}: {len(record['frontier'])} frontier points, "
                  f"{record['pool']['feasible_topologies']}/{record['pool']['certified_topologies']}"
                  " feasible", flush=True)
    summaries.sort(key=lambda s: (s["prime"], s["log_n"]))
    out = REPO / "results" / "exact-frontiers.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(summaries) + "\n")


# ---------------------------------------------------------------------------
# rank

def cmd_rank(args):
    from .size import pareto
    rec = json.loads((PARAMS_DIR / args.prime / f"n{args.log_n}.json").read_text())
    axes = tuple(args.axes.split(","))
    rows = pareto(rec["frontier"], axes)
    rows.sort(key=lambda r: tuple(r[a] for a in axes))
    if args.limit:
        rows = rows[:args.limit]
    print(f"{args.prime} n=2^{args.log_n}: Pareto set over {axes}, {len(rows)} points")
    print(f"{'topology':28} {'radix exps':26} {'R1':>4} {'V':>12} {'S':>14} {'W':>16} {'log2Q0':>7}")
    for r in rows:
        print(f"{r['label']:28} {str(r['radix_exponents']):26} {r['R1']:>4} {r['V']:>12} "
              f"{r['S']:>14} {r['W']:>16} {r['source_threshold_log2_approx']:>7.2f}")


# ---------------------------------------------------------------------------
# verify

def cmd_verify(args):
    n_cert = 0
    for path in sorted(certify.CERT_DIR.glob("*.json")):
        cert = json.loads(path.read_text())
        assert cert["hash"] == path.stem == certify.certificate_hash(
            Topology.from_json(cert["topology"]))
        if cert.get("certified"):
            g, bits = cert["topology"]["groups"], cert["projection_bits"]
            a, b = int(cert["failure_numerator"]), int(cert["failure_denominator"])
            assert a**g * 2**bits <= b**g
            assert int(cert["next_failure_numerator"])**g * 2**bits > b**g
            assert Fraction(cert["rho"]) == exact.rho_of(
                exact.PAPER, len(cert["topology"]["widths"]), cert["rho_grid_exponent"])
            if args.recompute:
                certify.verify(cert)
        n_cert += 1
    n_files = 0
    for path in sorted(PARAMS_DIR.glob("*/n*.json")):
        rec = json.loads(path.read_text())
        prime, log_n = rec["prime"], rec["log_n"]
        q = PRIMES[prime]
        sel = rec["selected"]
        fresh = size(certify.load(sel["certificate_hash"]), prime, log_n,
                     thetas=(SELECTED_THETA,), overflow=True)
        for key in ("cap_per_group", "source_threshold_Q0", "checks", "geometries", "feasible"):
            assert fresh[key] == sel[key], (path, key)
        assert sel["feasible"]
        for r in rec["frontier"]:
            cert = certify.load(r["certificate_hash"])
            assert cert["certified"]
            top = Topology.from_json(r["topology"])
            fresh = size(cert, prime, log_n, thetas=(), overflow=True)
            assert fresh["cap_per_group"] == r["cap_per_group"]
            assert all(fresh["checks"].values()), (path, r["label"])
            exps = r["radix_exponents"]
            assert sum(exps) == log_n and min(exps) >= 1
            assert list(radix.costs(exps, top.groups, top.widths)) == [r["V"], r["S"], r["W"]]
            assert radix.overflow_ledger(q, int(r["cap_per_group"]), top.widths, exps)["ok"]
        n_files += 1
    print(f"PASS: {n_cert} certificates and {n_files} params files checked exactly"
          + (" (certificates recomputed)" if args.recompute else ""))

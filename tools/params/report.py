"""Investigation report: frontier tables, p128-only shapes, Lean-K estimate.

Reads results/screen-paper.json, results/screen-lean.json (float screens) and
results/exact-frontiers.json (exact sizing of the certified pool), and writes
results/frontier-tables.md and results/p128-only.json. Every number in a
table marked "exact" comes from certified topologies and exact checks; every
number marked "float" is a screening estimate.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import json
import math

from .model import REPO, compact_widths
from .size import pareto

AXES = ("R1", "V", "S", "W")
SHOW_N = (20, 27, 34)


def fmt(x: int) -> str:
    return f"{x:,}"


def label(row) -> str:
    g = row["groups"] if "groups" in row else row["topology"]["groups"]
    w = row["widths"] if "widths" in row else row["topology"]["widths"]
    return f"{g}x{compact_widths(w)}"


def exps(row):
    return row.get("radix_exponents", row.get("exps"))


def gap(row, frontier) -> float:
    return min(max(y[a] / row[a] for a in AXES) for y in frontier) if frontier else math.inf


def key(row):
    return (label(row), tuple(exps(row)))


def frontier_table(rows, mark=None, limit=None) -> list[str]:
    out = ["| topology | radix exponents | R1 | V | S | W | log2 Q0 |" + (" note |" if mark else ""),
           "|---|---|--:|--:|--:|--:|--:|" + ("---|" if mark else "")]
    rows = sorted(rows, key=lambda r: (r["R1"], r["V"], r["S"]))
    for r in rows[:limit] if limit else rows:
        q0 = r.get("source_threshold_log2_approx", r.get("log2Q0"))
        line = (f"| {label(r)} | {','.join(map(str, exps(r)))} | {r['R1']} | {fmt(r['V'])} | "
                f"{fmt(r['S'])} | {fmt(r['W'])} | {q0:.2f} |")
        if mark:
            line += f" {mark(r)} |"
        out.append(line)
    return out


def scalar_summary(front) -> dict:
    """Best values of a few scalar objectives over a frontier (rows are geometries)."""
    def best(f, rows=front):
        rows = list(rows)
        return min(rows, key=f) if rows else None
    out = {}
    out["min R1"] = best(lambda r: (r["R1"], r["V"] + r["S"]))
    out["min V"] = best(lambda r: (r["V"], r["S"]))
    out["min S"] = best(lambda r: (r["S"], r["V"]))
    out["min V+S"] = best(lambda r: r["V"] + r["S"])
    out["min V+S, R1<=172"] = best(lambda r: r["V"] + r["S"], [r for r in front if r["R1"] <= 172])
    out["min V+S, R1<=160"] = best(lambda r: r["V"] + r["S"], [r for r in front if r["R1"] <= 160])
    out["min V+4S"] = best(lambda r: r["V"] + 4 * r["S"])
    return out


def summary_table(fronts: dict[str, list]) -> list[str]:
    names = list(fronts)
    out = ["| objective | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    sums = {k: scalar_summary(v) for k, v in fronts.items()}
    for obj in next(iter(sums.values())):
        cells = []
        for k in names:
            r = sums[k][obj]
            cells.append("none" if r is None else
                         f"{label(r)} [{','.join(map(str, exps(r)))}] R1={r['R1']} "
                         f"V={fmt(r['V'])} S={fmt(r['S'])}")
        out.append(f"| {obj} | " + " | ".join(cells) + " |")
    return out


def relaxed_min(log_n, groups, widths, theta, q=None, cap=None, grid=16):
    """Float lower bound on min V + theta*S over real radices d_i = 2^e_i >= 2.

    Any integer radices with prod d_i >= n, padded or not, cost at least this
    much: shrinking the last radix until prod d_i = n lowers both V and S. With
    q and cap given, each e_i also respects the real-valued no-overflow bound.
    The exponents are searched on a grid of 1/grid, so the bound is exact only
    up to that grid; it is an estimate, not a certified number.
    """
    L = len(widths)
    M = log_n * grid
    upper = [M] * L
    if q is not None:
        from math import isqrt, log2
        half = (q - 1) // 2
        m = isqrt(cap)
        for i in range(L):
            prev = widths[i - 1] if i else 1
            unit = prev * ((1 << (L - i)) * (2 * m + 1) - 1)
            upper[i] = int(math.floor(log2(half / unit) * grid + 1e-9))
    INF = math.inf
    best = [INF] * (M + 1)
    best[0] = 0.0
    for i in range(L):
        prev = widths[i - 1] if i else 1
        nxt = [INF] * (M + 1)
        for u in range(M + 1):
            if best[u] == INF:
                continue
            for e in range(grid, min(upper[i], M - u) + 1):
                v = u + e
                if i == L - 1 and v != M:
                    continue
                cost = groups * prev * widths[i] * 2 ** (e / grid)
                if i + 1 < L:
                    cost += theta * groups * widths[i] * 2 ** ((M - v) / grid)
                c = best[u] + cost
                if c < nxt[v]:
                    nxt[v] = c
        best = nxt
    return best[M]


def relaxation_table(exact) -> list[str]:
    from .model import PRIMES
    out = ["| n | prime | objective | topology | integer radices | integer cost | "
           "real-radix lower bound | max saving |", "|--:|---|---|---|---|--:|--:|--:|"]
    for n in SHOW_N:
        for prime in ("p64", "p128"):
            front = exact[(prime, n)]["frontier"]
            for name, theta in (("V+S", 1), ("V+4S", 4)):
                r = min(front, key=lambda r: r["V"] + theta * r["S"])
                top = r["topology"]
                integer = r["V"] + theta * r["S"]
                lb = relaxed_min(n, top["groups"], top["widths"], theta,
                                 PRIMES[prime], int(r["cap_per_group"]))
                out.append(f"| {n} | {prime} | {name} | {label(r)} | "
                           f"{','.join(map(str, exps(r)))} | {fmt(integer)} | {fmt(round(lb))} | "
                           f"{100 * (1 - lb / integer):.1f}% |")
    return out


def _groupby(rows):
    by = defaultdict(list)
    for r in sorted(rows, key=lambda r: (r["log_n"], r["mode"], -r["best_gap_vs_p64_frontier"])):
        by[(r["log_n"], r["mode"])].append(r)
    return sorted(by.items())


def main():
    res = REPO / "results"
    exact_rows = json.loads((res / "exact-frontiers.json").read_text())
    exact = {(s["prime"], s["log_n"]): s for s in exact_rows}
    screens = {}
    for route in ("paper", "lean"):
        path = res / f"screen-{route}.json"
        if path.exists():
            screens[route] = json.loads(path.read_text())
    lines = ["# FastBool parameter frontiers", "",
             "Generated by `python3 -m tools.params report`. Axes: R1 = first-layer rows "
             "g*c_1, V = matrix entries, S = retained nonterminal prefix entries, "
             "W = forward work after the first layer (all minimized). "
             "Every table row is a Pareto point over (R1, V, S, W).", ""]

    # 1. Exact frontiers, overflow enforced, both primes.
    movement = {}
    for n in SHOW_N:
        for mode, field in (("overflow", "frontier"), ("free", "frontier_without_overflow_check")):
            f64 = exact[("p64", n)][field]
            f128 = exact[("p128", n)][field]
            new = [r for r in f128 if gap(r, f64) > 1]
            movement[(n, mode)] = (f64, f128, new)
    lines += ["## 1. Exact frontiers (certified pool, no-overflow enforced)", ""]
    for n in SHOW_N:
        f64, f128, new = movement[(n, "overflow")]
        k64 = {key(r) for r in f64}
        lines += [f"### n = 2^{n}, p64 ({len(f64)} points)", ""]
        lines += frontier_table(f64)
        lines += ["", f"### n = 2^{n}, p128 ({len(f128)} points)", ""]
        newkeys = {key(r) for r in new}
        lines += frontier_table(f128, mark=lambda r: (
            "p128 only" if key(r) in newkeys else ("" if key(r) in k64 else "dominated-equivalent")))
        lines += [""]

    # 2. Movement summary.
    lines += ["## 2. Does p128 move the exact frontier?", "",
              "A p128 frontier point counts as new when no p64 frontier point is at most "
              "as large on all four axes (multiplicative gap > 1).", "",
              "| n | mode | p64 points | p128 points | new under p128 | largest gap |",
              "|--:|---|--:|--:|--:|--:|"]
    from .model import LOG_N_RANGE
    for n in LOG_N_RANGE:
        for mode, field in (("overflow", "frontier"), ("free", "frontier_without_overflow_check")):
            f64 = exact[("p64", n)][field]
            f128 = exact[("p128", n)][field]
            new = [r for r in f128 if gap(r, f64) > 1]
            g = max((gap(r, f64) for r in new), default=1.0)
            lines.append(f"| {n} | {mode} | {len(f64)} | {len(f128)} | {len(new)} | {g:.4f} |")
    lines += [""]
    for n in SHOW_N:
        for mode in ("overflow", "free"):
            f64, f128, new = movement[(n, mode)]
            if new:
                lines += [f"New p128 points at n = 2^{n} ({mode}):", ""]
                lines += frontier_table(new, mark=lambda r: f"gap {gap(r, f64):.4f}")
                lines += [""]

    # 3. Scalar summaries.
    lines += ["## 3. Best scalarized points (exact, no-overflow enforced)", ""]
    for n in SHOW_N:
        lines += [f"### n = 2^{n}", ""]
        lines += summary_table({"p64": exact[("p64", n)]["frontier"],
                                "p128": exact[("p128", n)]["frontier"]})
        lines += [""]

    # 4. p128-only shapes from the float screen.
    only_out = {}
    if "paper" in screens:
        sp = screens["paper"]
        only = sp["p128_only"]
        # One entry per topology: the n values where it is p128-only, per mode.
        grouped = {}
        for r in only:
            e = grouped.setdefault((r["groups"], tuple(r["widths"])), {
                "topology": label(r), "groups": r["groups"], "widths": r["widths"],
                "p128_only_log_n": {"free": [], "overflow": []}, "p64_fails": [],
                "max_gap_vs_p64_frontier": 0.0, "on_p128_frontier_at": []})
            e["p128_only_log_n"][r["mode"]].append(r["log_n"])
            e["p64_fails"] = sorted(set(e["p64_fails"]) | set(r["p64_fails"]))
            e["max_gap_vs_p64_frontier"] = max(e["max_gap_vs_p64_frontier"],
                                               r["best_gap_vs_p64_frontier"])
            if r["on_p128_frontier_exps"]:
                e["on_p128_frontier_at"].append(
                    {"log_n": r["log_n"], "mode": r["mode"],
                     "radix_exponents": r["on_p128_frontier_exps"]})
        only_out = sorted(grouped.values(), key=lambda e: (e["groups"], e["widths"]))
        lines += ["## 4. Shapes feasible under p128 but not p64 (float screen, paper route)", "",
                  f"The screen kept {sp['topologies_screened']} topologies. The table counts "
                  "(topology, n) pairs that pass every check under p128 and fail under p64. "
                  "`on p128 frontier` counts pairs with a geometry on the screened p128 "
                  "frontier; `escapes p64 frontier` counts pairs whose best geometry is not "
                  "weakly dominated by the screened p64 frontier.", "",
                  "| n | mode | p128-only shapes | failing p64 checks | on p128 frontier | "
                  "escapes p64 frontier | max gap |", "|--:|---|--:|---|--:|--:|--:|"]
        by = defaultdict(list)
        for rec in only:
            by[(rec["log_n"], rec["mode"])].append(rec)
        for (n, mode), recs in sorted(by.items()):
            why = Counter(w for r in recs for w in r["p64_fails"])
            on = sum(1 for r in recs if r["on_p128_frontier_exps"])
            esc = [r for r in recs if r["best_gap_vs_p64_frontier"] > 1]
            mg = max((r["best_gap_vs_p64_frontier"] for r in recs), default=0)
            lines.append(f"| {n} | {mode} | {len(recs)} | "
                         + ", ".join(f"{k} {v}" for k, v in why.most_common())
                         + f" | {on} | {len(esc)} | {mg:.4f} |")
        lines += [""]
        esc = [r for r in only if r["best_gap_vs_p64_frontier"] > 1 and r["log_n"] in SHOW_N]
        esc = [r for (n, m), grp in _groupby(esc) for r in grp[:15]]
        if esc:
            lines += ["The 15 p128-only shapes per (n, mode) that sit farthest outside the p64 "
                      "frontier (float). results/p128-only.json lists every p128-only "
                      "topology.", "",
                      "| n | mode | topology | best geometry | R1 | V | S | W | gap | p64 fails |",
                      "|--:|---|---|---|--:|--:|--:|--:|--:|---|"]
            for r in sorted(esc, key=lambda r: (r["log_n"], r["mode"], -r["best_gap_vs_p64_frontier"])):
                b = r["best_row"]
                lines.append(f"| {r['log_n']} | {r['mode']} | {label(r)} | "
                             f"{','.join(map(str, b['exps']))} | {b['R1']} | {fmt(b['V'])} | "
                             f"{fmt(b['S'])} | {fmt(b['W'])} | {r['best_gap_vs_p64_frontier']:.4f} | "
                             f"{', '.join(r['p64_fails'])} |")
            lines += [""]

    # 5. Lean-route constants (float, uncertified).
    if "lean" in screens and "paper" in screens:
        lines += ["## 5. Uncertified float estimate: K = 21/40, t = 3 instead of K = 681/1250, "
                  "t = 2.5123", "",
                  "Both columns are float screens over the same family; the Lean-K column adds "
                  "the collapse term 2^-c_i per stage and drops the clipping check (that route "
                  "works over the integers once no stage overflows). Neither column is "
                  "certified.", ""]
        for n in SHOW_N:
            for prime in ("p64", "p128"):
                fp = screens["paper"]["frontiers"].get(f"paper|{prime}|{n}|overflow", [])
                fl = screens["lean"]["frontiers"].get(f"lean|{prime}|{n}|overflow", [])
                lines += [f"### n = 2^{n}, {prime}", ""]
                lines += summary_table({"paper K (float)": fp, "Lean K (float)": fl})
                lines += [""]

    # 6. Exact p128-only shapes in the certified pool.
    lines += ["## 6. Certified topologies feasible under p128 but not p64 (exact)", "",
              "| n | topology | p64 failures | best p128 geometry gap vs p64 frontier |",
              "|--:|---|---|--:|"]
    from .model import LOG_N_RANGE as _range
    exact_only = []
    for n in _range:
        bad64 = exact[("p64", n)]["infeasible"]
        bad128 = exact[("p128", n)]["infeasible"]
        f64 = exact[("p64", n)]["frontier"]
        f128 = exact[("p128", n)]["frontier"]
        for h, info in sorted(bad64.items(), key=lambda kv: kv[1]["label"]):
            if h in bad128:
                continue
            rows = [r for r in f128 if r["certificate_hash"] == h]
            g = max((gap(r, f64) for r in rows), default=None)
            exact_only.append({"log_n": n, "certificate_hash": h, "label": info["label"],
                               "p64_failed": info["failed"],
                               "on_p128_frontier": bool(rows), "best_gap": g})
            lines.append(f"| {n} | {info['label']} | {', '.join(info['failed'])} | "
                         + ("not on p128 frontier" if g is None else f"{g:.4f}") + " |")
    lines += [""]

    # 7. Non-power-of-two radices.
    lines += ["## 7. Real-radix relaxation (float estimate)", "",
              "Because n = 2^k and prod d_i = n, every radix is a power of two. A "
              "non-power-of-two radix needs padding to prod d_i >= n. The bound below "
              "lets every d_i be any real number >= 2 with prod d_i = n, which no padded "
              "choice can beat, and keeps the no-overflow bound.", ""]
    lines += relaxation_table(exact)
    lines += [""]

    (res / "frontier-tables.md").write_text("\n".join(lines) + "\n")
    (res / "p128-only.json").write_text(json.dumps({"exact_certified_pool": exact_only,
                                                    "float_screen_paper_route": only_out},
                                                   indent=0) + "\n")
    print("wrote results/frontier-tables.md and results/p128-only.json")

"""Write results/bench/numbers.tex from benchmark JSONL rows.

    python3 tools/bench/make_numbers.py [--out PATH] [ROWS.jsonl ...]

With no row files, reads every results/bench/*.jsonl. Writes
results/bench/numbers.tex unless --out names another path. Each output line is
`\\fbsetnum{KEY}{VALUE}`. Medians, minima (`-lo`) and maxima (`-hi`) are
over the measured repetitions; warmup rows are ignored. Prover times are
in milliseconds with two decimals; verifier times are in milliseconds
with four significant digits (three below 0.1 ms).

The published baseline is whichever of `baseline` (three pattern rounds)
and `baseline4` (four rounds) has the lower median prover time at p64,
n = 2^PHASE_N; `base-pattern-rounds` records the choice, and every `base-*`
key uses that variant. Peak-memory rows (`"memory": true`) give
`fb-peak-mib-P-N` and `base-peak-mib-P-N`: the prover process's maximum
resident set size in MiB, including the byte-per-bit source.
"""

import glob
import json
import math
import os
import re
import statistics
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SIZES = [20, 22, 24, 26, 28, 30, 32, 34]
PRIMES = ["p64", "p128"]
PHASE_N = 30


def load(paths):
    rows = []
    for path in paths:
        with open(path) as f:
            rows += [json.loads(line) for line in f if line.strip()]
    memory = [r for r in rows if r.get("memory")]
    timed = [r for r in rows if not r.get("memory") and not r["warmup"]]
    return timed, memory


def prover(ms):
    return f"{ms:.2f}"


def verifier(ms):
    """Four significant digits, or three below 0.1 ms (the timer resolves
    about 0.04 microseconds), never in scientific notation."""
    if ms <= 0:
        return "0"
    sig = 3 if ms < 0.1 else 4
    decimals = max(sig - 1 - math.floor(math.log10(ms)), 0)
    return f"{ms:.{decimals}f}"


def main(argv):
    out_path = os.path.join(ROOT, "results/bench/numbers.tex")
    if argv[:1] == ["--out"]:
        out_path, argv = argv[1], argv[2:]
    paths = argv or sorted(glob.glob(os.path.join(ROOT, "results/bench/*.jsonl")))
    rows, memory = load(paths)
    groups = {}
    for r in rows:
        groups.setdefault((r["variant"], r["prime"], r["log_n"]), []).append(r)
    for key, group in groups.items():
        commits = {r["commit"] for r in group}
        if len(commits) > 1:
            sys.exit(f"{key} has rows from several commits: {sorted(commits)}")

    out = {}
    first = rows[0]
    out["machine"] = first["machine"]
    match = re.search(r"\d+\.\d+\.\d+", first["rustc"])
    out["rustc"] = match.group(0) if match else first["rustc"]
    out["reps"] = str(min(len(g) for g in groups.values()))

    def times(variant, prime, n, field):
        return [r[field] for r in groups[(variant, prime, n)]]

    def median_prover(variant):
        return statistics.median(times(variant, "p64", PHASE_N, "prover_ms"))

    base = "baseline"
    if ("baseline4", "p64", PHASE_N) in groups and median_prover("baseline4") < median_prover("baseline"):
        base = "baseline4"
    rounds = {r["pattern_rounds"] for r in groups[(base, "p64", PHASE_N)]}
    out["base-pattern-rounds"] = str(rounds.pop())
    comments = [
        f"Baseline median prover at p64 n=2^{PHASE_N}: "
        + ", ".join(
            f"{v} {median_prover(v):.2f} ms"
            for v in ["baseline", "baseline4"]
            if (v, "p64", PHASE_N) in groups
        )
        + f"; publishing {base}."
    ]

    missing = []
    for prime in PRIMES:
        for n in SIZES:
            if ("fastbool", prime, n) not in groups or (base, prime, n) not in groups:
                missing.append(f"{prime} n={n}")
                continue
            medians = {}
            for short, variant in [("fb", "fastbool"), ("base", base)]:
                for role, fmt in [("prover", prover), ("verifier", verifier)]:
                    xs = times(variant, prime, n, f"{role}_ms")
                    stem = f"{short}-{role}-{prime}-{n}"
                    medians[(short, role)] = statistics.median(xs)
                    out[stem] = fmt(statistics.median(xs))
                    out[stem + "-lo"] = fmt(min(xs))
                    out[stem + "-hi"] = fmt(max(xs))
            speedup = medians[("base", "prover")] / medians[("fb", "prover")]
            slowdown = medians[("fb", "verifier")] / medians[("base", "verifier")]
            out[f"prover-speedup-{prime}-{n}"] = f"{speedup:.2f}"
            out[f"verifier-slowdown-{prime}-{n}"] = f"{slowdown:.1f}"

    def phase(variant, side, name):
        g = groups[(variant, "p64", PHASE_N)]
        return statistics.median(r[f"{side}_phases"][name] for r in g)

    for name in ["pack", "sample", "forward", "sumcheck"]:
        out[f"fb-phase-{name}"] = prover(phase("fastbool", "prover", name))
    for name in ["sample", "rest"]:
        out[f"fb-verifier-{name}"] = verifier(phase("fastbool", "verifier", name))
    for name in ["startup", "dense"]:
        out[f"base-phase-{name}"] = prover(phase(base, "prover", name))
    depths = {r["startup_depth"] for r in groups[("fastbool", "p64", PHASE_N)]}
    if len(depths) != 1:
        sys.exit(f"several startup depths at n=2^{PHASE_N}: {depths}")
    out["fb-startup-depth"] = str(depths.pop())

    seconds = [x / 1000 for x in times("oracle", "p64", PHASE_N, "prover_ms")]
    lo, hi = f"{min(seconds):.1f}", f"{max(seconds):.1f}"
    out[f"oracle-seconds-{PHASE_N}"] = lo if lo == hi else f"{lo}--{hi}"

    peaks = {}
    for r in memory:
        peaks.setdefault((r["variant"], r["prime"], r["log_n"]), []).append(r["peak_rss_bytes"])
    for prime in PRIMES:
        for n in SIZES:
            for short, variant in [("fb", "fastbool"), ("base", base)]:
                if (variant, prime, n) in peaks:
                    mib = max(peaks[(variant, prime, n)]) / 2**20
                    out[f"{short}-peak-mib-{prime}-{n}"] = f"{mib:.0f}"

    path = out_path
    with open(path, "w") as f:
        f.write("% Generated by tools/bench/make_numbers.py from:\n")
        for p in paths:
            f.write(f"%   {os.path.relpath(p, ROOT)}\n")
        for c in comments:
            f.write(f"% {c}\n")
        if missing:
            f.write(f"% Not measured: {', '.join(missing)}\n")
        for key, value in out.items():
            f.write(f"\\fbsetnum{{{key}}}{{{value}}}\n")
    print(f"wrote {path} ({len(out)} keys)")
    for c in comments:
        print(c)
    if missing:
        print("not measured:", ", ".join(missing))


if __name__ == "__main__":
    main(sys.argv[1:])

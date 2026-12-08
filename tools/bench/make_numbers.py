"""Write results/bench/numbers.tex from benchmark JSONL rows.

    python3 tools/bench/make_numbers.py [--out PATH] [ROWS.jsonl ...]

With no row files, reads every results/bench/*.jsonl. Writes
results/bench/numbers.tex unless --out names another path. Each output line is
`\\fbsetnum{KEY}{VALUE}`. Medians, minima (`-lo`) and maxima (`-hi`) are
over the measured repetitions; warmup rows are ignored. Prover times are
in milliseconds with two decimals; verifier times are in milliseconds
with four significant digits (three below 0.1 ms).

The published baseline is `baseline`; `base-pattern-rounds` records its
number of pattern rounds at n = 2^PHASE_N. Rows for `baseline3` (three
rounds) at n = 2^PHASE_N only appear in a comment, as the depth check. Peak-memory rows (`"memory": true`) give
`fb-peak-mib-P-N` and `base-peak-mib-P-N`: the prover process's maximum
resident set size in MiB, starting from the packed bit source.

When several row files are given (as arguments, or comma-separated in one
of the options below), a later file replaces the rows of earlier files for
the same variant, prime, size and thread count.

`--backends [LABEL=]ROWS.jsonl`, repeatable, adds a comparison across kernel
backends and machines. LABEL defaults to the rows' backend (sme2, neon,
portable); name it when two files share a backend, such as the portable
code built for two x86 levels. For each label B and prime P it writes, at
n = 2^PHASE_N, `B-fb-prover-P`, `B-base-prover-P` (medians, rounded for
prose), `B-speedup-P`, `B-speedup-P-floor` as a word, `B-fb-verifier-P`,
`B-base-verifier-P` and `B-fb-depth`;
at every size N, `B-fb-prover-P-N`, `B-base-prover-P-N` and
`B-speedup-P-N`; and `B-machine`. It also writes `sizes-B-P.dat` beside
the output, with columns `logn base fb`. The main rows must all use one
backend, which `backend` records.

`--threads [LABEL=]ROWS.jsonl`, repeatable, adds a thread sweep at
n = 2^PHASE_N (a bench built with `--features parallel`). LABEL defaults to
the rows' backend. For each thread count T it writes `B-T-fb-prover-P`,
`B-T-base-prover-P` and `B-T-speedup-P` (baseline over FastBool), plus the
self-speedups `B-fb-scaling-P` and `B-base-scaling-P` from one thread to
the most threads measured, `B-max-threads`. It also writes
`threads-B-P.dat` beside the output: columns `threads base fb`, medians in
milliseconds.

`--sizes-mt [LABEL=]ROWS.jsonl`, repeatable, adds the comparison at every
size with the most threads in those rows: `B-mt-fb-prover-P-N`,
`B-mt-base-prover-P-N` (rounded for prose), `B-mt-speedup-P-N` and
`B-mt-threads`, and writes `sizes-mt-B-P.dat` with columns `logn base fb`.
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
    """Rows from PATHS. A later file replaces the rows of earlier files that
    share its variant, prime, size, thread count and memory flag, so a rerun
    of some sizes can sit on top of a full run."""
    layered = {}
    for path in paths:
        fresh = {}
        with open(path) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    key = (r["variant"], r["prime"], r["log_n"], r.get("threads"), bool(r.get("memory")))
                    fresh.setdefault(key, []).append(r)
        layered.update(fresh)
    rows = [r for group in layered.values() for r in group]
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


def machine_name(name):
    """The CPU name without a trailing core count ("64-Core Processor")."""
    return re.sub(r"\s+\d+-Core Processor$", "", name)


def number_word(k):
    """`k` as a word from zero to ten, as digits above."""
    words = "zero one two three four five six seven eight nine ten".split()
    return words[k] if 0 <= k <= 10 else str(k)


def rounded(ms):
    """A time for prose, with its unit: two significant digits, in
    microseconds below 1 ms, milliseconds below 1 s, and seconds above."""
    if ms <= 0:
        return "0"
    if ms < 1:
        value, unit = ms * 1e3, r"\,\textmu s"
    elif ms < 1e3:
        value, unit = ms, r"\,ms"
    else:
        value, unit = ms / 1e3, r"\,s"
    digits = 1 - math.floor(math.log10(value))
    value = round(value, digits)
    return f"{value:.{max(digits, 0)}f}{unit}"


def main(argv):
    out_path = os.path.join(ROOT, "results/bench/numbers.tex")
    backend_paths = []
    threads_paths = []
    sizes_mt_paths = []
    while argv[:1] in (["--out"], ["--backends"], ["--threads"], ["--sizes-mt"]):
        if argv[0] == "--out":
            out_path = argv[1]
        elif argv[0] == "--backends":
            backend_paths.append(argv[1])
        elif argv[0] == "--threads":
            threads_paths.append(argv[1])
        else:
            sizes_mt_paths.append(argv[1])
        argv = argv[2:]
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
    backends = {r.get("backend") for r in rows}
    if len(backends) != 1:
        sys.exit(f"the main rows use several backends: {sorted(map(str, backends))}")
    out["backend"] = str(backends.pop())
    out["machine"] = machine_name(first["machine"])
    match = re.search(r"\d+\.\d+\.\d+", first["rustc"])
    out["rustc"] = match.group(0) if match else first["rustc"]
    out["reps"] = str(min(len(g) for g in groups.values()))
    # Repetitions at the headline size, which may pool several runs.
    out[f"reps-{PHASE_N}"] = str(len(groups[("fastbool", "p64", PHASE_N)]))
    # The largest relative deviation of one repetition from its median, over
    # both provers and primes from n = 2^PHASE_N on.
    spread = max(
        abs(r["prover_ms"] / statistics.median(x["prover_ms"] for x in g) - 1)
        for (variant, _, n), g in groups.items()
        if variant in ("fastbool", "baseline") and n >= PHASE_N
        for r in g
    )
    out["max-deviation-percent"] = f"{math.ceil(100 * spread)}"

    def times(variant, prime, n, field):
        return [r[field] for r in groups[(variant, prime, n)]]

    def median_prover(variant):
        return statistics.median(times(variant, "p64", PHASE_N, "prover_ms"))

    base = "baseline"
    rounds = {r["pattern_rounds"] for r in groups[(base, "p64", PHASE_N)]}
    out["base-pattern-rounds"] = str(rounds.pop())
    comments = [
        f"Baseline median prover at p64 n=2^{PHASE_N}: "
        + ", ".join(
            f"{v} {median_prover(v):.2f} ms"
            for v in ["baseline", "baseline3"]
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
                    out[stem + "-rounded"] = rounded(statistics.median(xs))
            speedup = medians[("base", "prover")] / medians[("fb", "prover")]
            slowdown = medians[("fb", "verifier")] / medians[("base", "verifier")]
            out[f"prover-speedup-{prime}-{n}"] = f"{speedup:.2f}"
            out[f"prover-speedup-{prime}-{n}-rounded"] = f"{speedup:.1f}"
            out[f"verifier-slowdown-{prime}-{n}"] = f"{slowdown:.1f}"
            # For prose such as "more than six times faster".
            out[f"prover-speedup-{prime}-{n}-floor"] = number_word(math.floor(speedup))

    out_dir = os.path.dirname(os.path.abspath(out_path))
    sizes_dat = {prime: {} for prime in PRIMES}
    for prime in PRIMES:
        for n in SIZES:
            if ("fastbool", prime, n) in groups and (base, prime, n) in groups:
                sizes_dat[prime][n] = [
                    statistics.median(times(base, prime, n, "prover_ms")),
                    statistics.median(times("fastbool", prime, n, "prover_ms")),
                ]

    def phase(variant, side, name):
        g = groups[(variant, "p64", PHASE_N)]
        return statistics.median(r[f"{side}_phases"][name] for r in g)

    for name in ["pack", "sample", "forward", "sumcheck"]:
        out[f"fb-phase-{name}"] = prover(phase("fastbool", "prover", name))
    for name in ["weight", "sample", "rest"]:
        if name in groups[("fastbool", "p64", PHASE_N)][0]["verifier_phases"]:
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

    def labeled(spec):
        label, _, path = spec.rpartition("=")
        path = path.split(",")
        extra, _ = load(path)
        if not label:
            labels = {r["backend"] for r in extra}
            if len(labels) != 1:
                sys.exit(f"{path} has several backends {sorted(labels)}; name a label")
            label = labels.pop()
        return label, path, extra

    for spec in backend_paths:
        label, path, extra = labeled(spec)
        by = {}
        for r in extra:
            by.setdefault((r["variant"], r["prime"], r["log_n"]), []).append(r)
        out[f"{label}-machine"] = machine_name(extra[0]["machine"])
        match = re.search(r"\d+\.\d+\.\d+", extra[0]["rustc"])
        out[f"{label}-rustc"] = match.group(0) if match else extra[0]["rustc"]
        for prime in PRIMES:
            lines = ["logn base fb"]
            for n in SIZES:
                if ("fastbool", prime, n) not in by or ("baseline", prime, n) not in by:
                    continue
                fb = statistics.median(r["prover_ms"] for r in by[("fastbool", prime, n)])
                base_ms = statistics.median(r["prover_ms"] for r in by[("baseline", prime, n)])
                out[f"{label}-fb-prover-{prime}-{n}"] = rounded(fb)
                out[f"{label}-base-prover-{prime}-{n}"] = rounded(base_ms)
                out[f"{label}-speedup-{prime}-{n}"] = f"{base_ms / fb:.1f}"
                lines.append(f"{n} {base_ms:.3f} {fb:.3f}")
                if n == PHASE_N:
                    out[f"{label}-fb-prover-{prime}"] = rounded(fb)
                    out[f"{label}-base-prover-{prime}"] = rounded(base_ms)
                    out[f"{label}-speedup-{prime}"] = f"{base_ms / fb:.1f}"
                    out[f"{label}-speedup-{prime}-floor"] = number_word(math.floor(base_ms / fb))
                    for short, variant in [("fb", "fastbool"), ("base", "baseline")]:
                        ms = statistics.median(r["verifier_ms"] for r in by[(variant, prime, n)])
                        out[f"{label}-{short}-verifier-{prime}"] = verifier(ms)
                    depths = {r["startup_depth"] for r in by[("fastbool", prime, n)]}
                    out[f"{label}-fb-depth"] = number_word(depths.pop())
            with open(os.path.join(out_dir, f"sizes-{label}-{prime}.dat"), "w") as f:
                f.write("\n".join(lines) + "\n")
        paths = paths + path

    for spec in threads_paths:
        label, path, extra = labeled(spec)
        by = {}
        by_v = {}
        for r in extra:
            if r["log_n"] == PHASE_N:
                by.setdefault((r["variant"], r["prime"], r["threads"]), []).append(r["prover_ms"])
                by_v.setdefault((r["variant"], r["prime"], r["threads"]), []).append(r["verifier_ms"])
        counts = sorted({t for (_, _, t) in by})
        out[f"{label}-max-threads"] = str(counts[-1])
        for prime in PRIMES:
            lines = ["threads base fb"]
            med = {}
            for t in counts:
                if ("fastbool", prime, t) not in by or ("baseline", prime, t) not in by:
                    continue
                fb = statistics.median(by[("fastbool", prime, t)])
                base_ms = statistics.median(by[("baseline", prime, t)])
                med[t] = (base_ms, fb)
                out[f"{label}-{t}-fb-prover-{prime}"] = rounded(fb)
                out[f"{label}-{t}-base-prover-{prime}"] = rounded(base_ms)
                out[f"{label}-{t}-speedup-{prime}"] = f"{base_ms / fb:.1f}"
                out[f"{label}-{t}-fb-verifier-{prime}"] = verifier(
                    statistics.median(by_v[("fastbool", prime, t)])
                )
                lines.append(f"{t} {base_ms:.2f} {fb:.2f}")
            lo, hi = counts[0], counts[-1]
            if lo in med and hi in med:
                out[f"{label}-base-scaling-{prime}"] = f"{med[lo][0] / med[hi][0]:.1f}"
                out[f"{label}-fb-scaling-{prime}"] = f"{med[lo][1] / med[hi][1]:.1f}"
            with open(os.path.join(out_dir, f"threads-{label}-{prime}.dat"), "w") as f:
                f.write("\n".join(lines) + "\n")
        paths = paths + path

    for spec in sizes_mt_paths:
        label, path, extra = labeled(spec)
        most = max(r["threads"] for r in extra)
        by = {}
        for r in extra:
            if r["threads"] == most:
                by.setdefault((r["variant"], r["prime"], r["log_n"]), []).append(r["prover_ms"])
        out[f"{label}-mt-threads"] = str(most)
        for prime in PRIMES:
            lines = ["logn base fb"]
            for n in SIZES:
                keys = [("baseline", prime, n), ("fastbool", prime, n)]
                if any(k not in by for k in keys):
                    continue
                base_mt = statistics.median(by[keys[0]])
                fb_mt = statistics.median(by[keys[1]])
                out[f"{label}-mt-fb-prover-{prime}-{n}"] = rounded(fb_mt)
                out[f"{label}-mt-base-prover-{prime}-{n}"] = rounded(base_mt)
                out[f"{label}-mt-speedup-{prime}-{n}"] = f"{base_mt / fb_mt:.1f}"
                lines.append(f"{n} {base_mt:.3f} {fb_mt:.3f}")
            with open(os.path.join(out_dir, f"sizes-mt-{label}-{prime}.dat"), "w") as f:
                f.write("\n".join(lines) + "\n")
        paths = paths + path

    for prime in PRIMES:
        header = "logn base fb"
        lines = [header] + [
            f"{n} " + " ".join(f"{v:.3f}" for v in vals)
            for n, vals in sorted(sizes_dat[prime].items())
        ]
        with open(os.path.join(out_dir, f"sizes-{prime}.dat"), "w") as f:
            f.write("\n".join(lines) + "\n")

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

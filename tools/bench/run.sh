#!/bin/sh
# Run the FastBool benchmarks: one process per (n, prime), largest last,
# then one peak-memory process per (n, prime, prover variant).
#
#   tools/bench/run.sh OUT.jsonl COMMIT [N ...]
#
# Appends JSONL rows to OUT.jsonl and, per process, the start time,
# `uptime`, the busiest processes, any running `lake build` and
# `/usr/bin/time -l` output to OUT.log. Build first with
# `cargo build --release -p fastbool-bench`.
#
# Each process holds the Lean build lock (LOCK, default
# /tmp/projection-certificates-build.lock) while it runs, so no Lean build
# that takes the lock overlaps a measurement.
set -u
out=$1
commit=$2
shift 2
sizes=${*:-20 22 24 26 28 30 32 34}
bin=${FASTBOOL_BENCH_BIN:-target/release/fastbool-bench}
lock=${LOCK:-/tmp/projection-certificates-build.lock}
oracle_n=${ORACLE_N:-30}
log=${out%.jsonl}.log

header() {
  {
    echo "== $1 $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    uptime
    ps -Ao pcpu,comm -r | head -5
    echo "lake builds: $(pgrep -fl 'lake build' | wc -l | tr -d ' ')"
  } >> "$log"
}

for n in $sizes; do
  for prime in p64 p128; do
    # baseline is the published four-round baseline; baseline3 (three
    # rounds) and the oracle run only at the headline size.
    variants=fastbool,baseline
    memory="fastbool baseline"
    if [ "$n" = "$oracle_n" ]; then
      variants=$variants,baseline3,oracle
      memory="$memory baseline3"
    fi
    header "$prime n=$n"
    if ! /usr/bin/lockf "$lock" /usr/bin/time -l "$bin" --prime "$prime" \
        --log-n "$n" --variants "$variants" --commit "$commit" \
        >> "$out" 2>> "$log"; then
      echo "FAILED $prime n=$n" >> "$log"
    fi
    for variant in $memory; do
      header "memory $variant $prime n=$n"
      if ! /usr/bin/lockf "$lock" /usr/bin/time -l "$bin" --prime "$prime" \
          --log-n "$n" --variants "$variant" --memory 1 --commit "$commit" \
          >> "$out" 2>> "$log"; then
        echo "FAILED memory $variant $prime n=$n" >> "$log"
      fi
    done
  done
done
echo "== done $(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$log"

#!/bin/sh
# Run the FastBool benchmarks: one process per (n, prime), largest last.
#
#   tools/bench/run.sh OUT.jsonl COMMIT [N ...]
#
# Appends JSONL rows to OUT.jsonl and, per process, the start time,
# `uptime`, the busiest processes and `/usr/bin/time -l` output to
# OUT.log. Build first with `cargo build --release -p fastbool-bench`.
set -u
out=$1
commit=$2
shift 2
sizes=${*:-20 22 24 26 27 28 30 32 34}
bin=${FASTBOOL_BENCH_BIN:-target/release/fastbool-bench}
log=${out%.jsonl}.log
for n in $sizes; do
  for prime in p64 p128; do
    variants=fastbool,baseline
    if [ "$n" = 27 ]; then variants=fastbool,baseline,oracle; fi
    {
      echo "== $prime n=$n $(date -u +%Y-%m-%dT%H:%M:%SZ)"
      uptime
      ps -Ao pcpu,comm -r | head -5
    } >> "$log"
    if ! /usr/bin/time -l "$bin" --prime "$prime" --log-n "$n" \
        --variants "$variants" --commit "$commit" >> "$out" 2>> "$log"; then
      echo "FAILED $prime n=$n" >> "$log"
    fi
  done
done
echo "== done $(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$log"

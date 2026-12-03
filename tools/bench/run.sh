#!/bin/sh
# Run the FastBool benchmarks: one process per (n, prime), largest last,
# then one peak-memory process per (n, prime, prover variant).
#
#   tools/bench/run.sh OUT.jsonl COMMIT [N ...]
#
# Appends JSONL rows to OUT.jsonl and, per process, the start time,
# `uptime`, the busiest processes, any running `lake build` and the output
# of `/usr/bin/time` (`-l` on macOS, `-v` on Linux) to OUT.log. Build first
# with `cargo build --release -p fastbool-bench`.
#
# The provers run on one thread unless the bench is built with
# `--features parallel`; RAYON_NUM_THREADS then sets the thread count, and
# each row records it as "threads".
#
# Each process holds the Lean build lock (LOCK, default
# /tmp/projection-certificates-build.lock) while it runs, so no Lean build
# that takes the lock overlaps a measurement. The lock uses `lockf` on
# macOS and `flock` on Linux. On Linux, CPU=N pins every process to core N
# with `taskset`.
#
# EXTRA (default baseline3,oracle) lists the variants added at n = 2^ORACLE_N;
# set it empty to run only fastbool and baseline there. MEMORY=0 skips the
# peak-memory processes, for a run that only compares backends.
set -u
out=$1
commit=$2
shift 2
sizes=${*:-20 22 24 26 28 30 32 34}
bin=${FASTBOOL_BENCH_BIN:-target/release/fastbool-bench}
lock=${LOCK:-/tmp/projection-certificates-build.lock}
oracle_n=${ORACLE_N:-30}
extra=${EXTRA-baseline3,oracle}
memory_runs=${MEMORY:-1}
log=${out%.jsonl}.log

# Platform wrappers: the lock, resource usage, and the optional pinning.
if [ "$(uname -s)" = Darwin ]; then
  wrap="/usr/bin/lockf $lock /usr/bin/time -l"
  busiest() { ps -Ao pcpu,comm -r | head -5; }
else
  wrap="flock $lock /usr/bin/time -v"
  if [ -n "${CPU:-}" ]; then
    wrap="$wrap taskset -c $CPU"
  fi
  busiest() { ps -eo pcpu,comm --sort=-pcpu | head -5; }
fi

header() {
  {
    echo "== $1 $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    uptime
    busiest
    echo "lake builds: $(pgrep -fl 'lake build' | wc -l | tr -d ' ')"
  } >> "$log"
}

for n in $sizes; do
  for prime in p64 p128; do
    # baseline is the published baseline; baseline3 (three rounds at every
    # size) and the oracle run only at the headline size.
    variants=fastbool,baseline
    memory="fastbool baseline"
    if [ "$n" = "$oracle_n" ] && [ -n "$extra" ]; then
      variants=$variants,$extra
      case ",$extra," in *,baseline3,*) memory="$memory baseline3" ;; esac
    fi
    if [ "$memory_runs" = 0 ]; then
      memory=""
    fi
    header "$prime n=$n"
    if ! $wrap "$bin" --prime "$prime" \
        --log-n "$n" --variants "$variants" --commit "$commit" \
        >> "$out" 2>> "$log"; then
      echo "FAILED $prime n=$n" >> "$log"
    fi
    for variant in $memory; do
      header "memory $variant $prime n=$n"
      if ! $wrap "$bin" --prime "$prime" \
          --log-n "$n" --variants "$variant" --memory 1 --commit "$commit" \
          >> "$out" 2>> "$log"; then
        echo "FAILED memory $variant $prime n=$n" >> "$log"
      fi
    done
  done
done
echo "== done $(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$log"

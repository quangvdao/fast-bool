#!/bin/sh
# Writes results/bench/numbers.tex and the .dat files for the paper.
# All single-thread, thread-sweep, and 8-thread runs come from commit 42394d3.
# OUT_DIR moves the output.
set -eu
cd "$(dirname "$0")/../.."
r=results/bench
out=${OUT_DIR:-$r}/numbers.tex
c=42394d3
exec python3 tools/bench/make_numbers.py --out "$out" \
  --backends sme2=$r/run-sme2-$c.jsonl \
  --backends neon=$r/run-neon-$c.jsonl \
  --backends apple-portable=$r/run-apple-portable-$c.jsonl \
  --backends avx512=$r/run-avx512-$c.jsonl \
  --backends avx2=$r/run-avx2-$c.jsonl \
  --backends x86-portable=$r/run-x86-portable-$c.jsonl \
  --threads sme2=$r/threads-sme2-$c.jsonl --sizes-mt sme2=$r/sizes-mt-sme2-$c.jsonl \
  --threads avx512=$r/threads-avx512-$c.jsonl --sizes-mt avx512=$r/sizes-mt-avx512-$c.jsonl \
  $r/run-sme2-$c.jsonl

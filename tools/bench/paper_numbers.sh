#!/bin/sh
# Writes results/bench/numbers.tex and the .dat files for the paper.
# Single-thread runs come from 6e2d7b7, except Apple portable from d7aa351
# (its code paths are identical in both commits); the thread sweeps and the
# 8-thread runs come from d7aa351. OUT_DIR moves the output.
set -eu
cd "$(dirname "$0")/../.."
r=results/bench
out=${OUT_DIR:-$r}/numbers.tex
exec python3 tools/bench/make_numbers.py --out "$out" \
  --backends sme2=$r/run-sme2-6e2d7b7.jsonl \
  --backends neon=$r/run-neon-6e2d7b7.jsonl \
  --backends apple-portable=$r/run-apple-portable-d7aa351.jsonl \
  --backends avx512=$r/run-avx512-6e2d7b7.jsonl \
  --backends avx2=$r/run-avx2-6e2d7b7.jsonl \
  --backends x86-portable=$r/run-x86-portable-6e2d7b7.jsonl \
  --threads sme2=$r/threads-sme2-d7aa351.jsonl --sizes-mt sme2=$r/sizes-mt-sme2-d7aa351.jsonl \
  --threads avx512=$r/threads-avx512-d7aa351.jsonl --sizes-mt avx512=$r/sizes-mt-avx512-d7aa351.jsonl \
  $r/run-sme2-6e2d7b7.jsonl

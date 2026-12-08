# fast-bool

Rust implementation, SIMD kernels, exact parameter certifier, and benchmark
harness for [*FastBool: Efficient Booleanity Checking via Structured Modular
Projections*](fast-bool.pdf) by Quang Dao.

FastBool proves that a committed vector over a prime field of 50 bits or more
consists of bits. It replaces the standard eq-weighted zero-check with an
unweighted integer lift (`sum_a s(a)(s(a) - 1) = 0`) paired with an Aerie-style
structured ternary projection check that rules out wraparound modulo the prime.
Without per-entry equality weights, the prover answers up to nine early
sumcheck rounds directly from packed-bit Hamming distances instead of switching
to field arithmetic after five rounds.

At `n = 2^30` over the 64-bit prime `2^64 - 59` (excluding commitment and
opening), FastBool proves Booleanity in 80 ms on one Apple M4 Max core with
SME2, 7.8x faster than an optimized eq-weighted baseline (630 ms), with
187 MiB peak memory instead of 823 MiB. It is 1.3x faster on Apple Silicon NEON
and 1.7x faster on AMD EPYC AVX-512. Its single-threaded verifier takes 650 us
instead of 20 us on the M4 Max (staying below 1 ms up to `n = 2^34`, where it
takes 0.79 ms) and 0.96 ms on AMD EPYC AVX-512 (1.13 ms at `n = 2^34`). See
[fast-bool.pdf](fast-bool.pdf) for the full analysis and evaluation.

The Lean formalization of the projection soundness and completeness proofs
lives in the separate
[`projection-certificates`](https://github.com/quangvdao/projection-certificates)
repository.

**Artifact status:** This repository is a research prototype accompanying
[fast-bool.pdf](fast-bool.pdf). It has not undergone an external security audit,
and it does not include a production polynomial commitment scheme
(`fastbool::MockCommitment` is for tests).

## Prerequisites

- **Rust 1.89 or later** (`rust-version = "1.89"`; `rust-toolchain.toml` pins
  stable with `clippy` and `rustfmt`).
- **Python 3** (standard library only) if you regenerate the paper's LaTeX
  macros and plot data with `tools/bench/paper_numbers.sh`.
- **Platform:** Portable Rust kernels run on any 64-bit target. Runtime
  dispatch enables architecture-specific kernels on Apple Silicon (AArch64 NEON
  and macOS SME2 with 512-bit streaming vectors) and x86-64 (AVX2 with
  POPCNT/BMI2, and AVX-512F/BW/DQ/VL/VPOPCNTDQ/VNNI/BITALG/VBMI plus IFMA).

## Quick start

1. Run the workspace test suite across all features:

   ```sh
   cargo test --workspace --all-features
   ```

   This runs field arithmetic tests (cross-checked against `jolt-field`),
   backend equivalence tests, exact parameter tests, and protocol/transcript
   tests (`--offline` works once Cargo has cached dependencies).

2. Time FastBool against the optimized baseline on `n = 2^20` over the 64-bit
   prime:

   ```sh
   cargo run --release -p fastbool-bench -- --prime p64 --log-n 20 --reps 3
   ```

   The command prints one JSONL row per warmup and measured repetition for each
   variant (`fastbool` and `baseline`) with phase timings, the selected
   backend, and a `claim_hash` that matches across backends. Pass
   `--features parallel` and set `RAYON_NUM_THREADS=8` to benchmark
   multi-threaded execution.

3. Recheck every shipped certificate and parameter file under `certificates/`
   and `params/`:

   ```sh
   cargo run --release -p fastbool-params -- verify
   ```

   Expected output: `verified 590 certificates and 30 params files`. Add
   `--recompute` to recompute every lower-tail CDF from scratch.

## Repository layout

| Path | Contents |
| --- | --- |
| `crates/fastbool` | Core prover and verifier (`sumcheck`, `baseline`, `projection`, `forward`, `params`, `transcript`, `io_pattern`, optional `spongefish` adapter) |
| `crates/fastbool-field` | Prime fields `Fp64` (`2^64 - 59`) with quadratic extension `Ext2` (`Fp64[u]/(u^2 - 2)`), and `Fp128` (`2^128 - 1780711455`) |
| `crates/fastbool-kernels` | Portable reference and bit-plane/table kernels plus runtime-dispatched NEON, SME2, AVX2, AVX-512, and AVX-512 IFMA backends |
| `crates/fastbool-params` | Exact lower-tail certifier, prime- and size-aware parameter sizer, Pareto search, and `fastbool-params` CLI |
| `crates/fastbool-bench` | JSONL timing and peak-RSS harness (`fastbool-bench`) |
| `certificates/`, `params/` | Shipped topology certificates and pre-sized parameter files for `p64` and `p128` (`n = 2^20` to `2^34`) |
| `docs/params.md` | Parameter constraints, Pareto frontiers, and regeneration guide |
| `results/bench/`, `tools/bench/` | Recorded commit `8774294` benchmark datasets, `numbers.tex`, and reproduction scripts |
| [fast-bool.pdf](fast-bool.pdf) | Latest compiled PDF of the paper |

## Backends, features, and environment variables

### Cargo features

- `parallel` (off by default on `fastbool`, `fastbool-kernels`, and
  `fastbool-bench`; on by default on `fastbool-params`): enables Rayon
  parallelism across chunks.
- `spongefish` (on `fastbool`): enables `fastbool::spongefish` for
  [spongefish](https://github.com/arkworks-rs/spongefish) 0.9.

### Runtime backend dispatch

`fastbool_kernels::backend()` picks the first available backend in this order:

1. An explicit override set with `fastbool_kernels::force_backend`.
2. The `FASTBOOL_BACKEND` environment variable (`sme2`, `neon`, `avx512`,
   `avx2`, `portable`, or `reference`).
3. The fastest backend supported by the CPU at runtime.

### Environment variables

| Variable | Effect |
| --- | --- |
| `FASTBOOL_BACKEND` | Forces a specific kernel backend (`sme2`, `neon`, `avx512`, `avx2`, `portable`, `reference`). Panics if the machine does not support the named backend. |
| `FASTBOOL_NO_SME` | Disables macOS SME2 detection when set (any value). |
| `RAYON_NUM_THREADS` | Sets the Rayon thread count when built with `--features parallel`. |
| `FASTBOOL_PARAMS_COMMIT` | Overrides the provenance commit recorded by `fastbool-params` outside a Git checkout. |

## Using FastBool inside another proof system

The FastBool prover and verifier, and the baseline, accept any
`fastbool::Transcript`, so a host proof system can run them inside its own
Fiat-Shamir transcript. `fastbool::Shake256Transcript` is the built-in
implementation.

A host implements two byte-level methods. The trait provides the rest:
absorbing field elements by their canonical encodings, and drawing base or
extension field challenges by rejection sampling. A host that absorbs or
samples field elements natively can override those methods.

```rust
use fastbool::Transcript;

/// FastBool's view of the host transcript.
struct ForFastBool<'a>(&'a mut HostTranscript);

impl Transcript for ForFastBool<'_> {
    fn absorb(&mut self, label: &[u8], message: &[u8]) {
        self.0.append_message(label, message);
    }

    fn challenge_bytes(&mut self, label: &[u8], out: &mut [u8]) {
        self.0.challenge(label, out);
    }
}

// Then, on each side:
// sumcheck::prove_reduction::<P64>(&params, &witness, &commitment, startup,
//                                  &mut ForFastBool(&mut host))
// sumcheck::verify_reduction::<P64>(&params, &commitment, &proof,
//                                   &mut ForFastBool(&mut host))
```

The module documentation of `fastbool::transcript` has a complete, tested
version of this example and states what the host transcript must guarantee:

- The host absorbs the witness commitment before FastBool draws the projection
  seed. FastBool absorbs the `commitment` bytes it receives right before the
  seed, so those bytes must identify the commitment that is later opened.
- The host absorbs every prover message, in order, before drawing the next
  challenge.
- Each challenge depends on everything absorbed and squeezed before it and is
  indistinguishable from uniform bytes.
- Labels and lengths are bound unambiguously so that messages under different
  labels never collide.

`fastbool::io_pattern::IoPattern` lists every transcript operation FastBool
performs, with labels and sizes, from the parameters alone. Hosts that declare
their transcript up front or bind the protocol shape into a session identifier
can use it.

### spongefish

With the `spongefish` feature enabled, `fastbool::spongefish` adapts
[spongefish](https://github.com/arkworks-rs/spongefish) 0.9.
`SpongefishTranscript::new(&mut state)` wraps a `spongefish::ProverState` or
`spongefish::VerifierState`, and `fastbool::spongefish::session_tag` builds a
session tag that binds `IoPattern`. The adapter absorbs FastBool's messages as
spongefish public messages so they travel in `ReductionProof` alongside the
NARG string rather than inside it. The `fastbool::spongefish` module
documentation explains this choice and includes a tested example.

## Reproducing the paper's benchmarks and parameters

1. Build `fastbool-bench` in release mode:

   ```sh
   cargo build --release -p fastbool-bench
   ```

   Add `--features parallel` for multi-threaded sweeps.

2. Run the size sweep with `tools/bench/run.sh`:

   ```sh
   tools/bench/run.sh results/bench/my-run.jsonl "$(git rev-parse --short HEAD)" 20 22 24 26 28 30
   ```

   Without explicit sizes, `run.sh` runs `20 22 24 26 28 30 32 34`. Running
   `log_n = 34` generates a 16 GiB byte-per-bit witness before packing; pass
   `MEMORY=0` to skip the separate peak-RSS processes.

3. Regenerate `results/bench/numbers.tex` and the `.dat` files from the
   recorded commit `8774294` datasets:

   ```sh
   tools/bench/paper_numbers.sh
   ```

   Set `OUT_DIR` to write the generated files into another directory.

For certifying topologies, sizing custom primes, or regenerating
`certificates/` and `params/`, see [docs/params.md](docs/params.md).

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your
option. The accompanying paper [fast-bool.pdf](fast-bool.pdf) is licensed under
CC BY 4.0.

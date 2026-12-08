# fast-bool

Optimized kernels for FastBool, a Booleanity check for sumcheck-based proof
systems that uses an integer lift and structured ternary projections in place
of the eq-weighted check.

This repository holds:

- a portable reference implementation and per-architecture kernels
  (NEON, SME2, AVX2, AVX-512);
- the exact parameter certification and sizing tool (`fastbool-params`);
- the benchmark harness behind the paper's tables (`fastbool-bench` and
  `tools/bench`).

The Lean soundness and completeness proofs live in the separate
[`projection-certificates`](https://github.com/quangvdao/projection-certificates)
repository.

## Using FastBool inside another proof system

The FastBool prover and verifier, and the baseline, take any
`fastbool::Transcript`, so a host proof system can run them inside its own
Fiat-Shamir transcript. The crate's own transcript, `Shake256Transcript`, is
one implementation of the trait.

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
version of this example and lists what the host transcript must guarantee:

- The commitment to the witness is absorbed before FastBool draws the
  projection seed. FastBool absorbs the `commitment` bytes it is given just
  before the seed, so those bytes must identify the commitment that is later
  opened.
- Every prover message is absorbed, in order, before the next challenge.
- Each challenge depends on everything absorbed and squeezed before it, and
  is indistinguishable from uniform bytes.
- Labels and lengths are bound into the transcript unambiguously, so that
  messages under different labels never collide.

`fastbool::io_pattern::IoPattern` lists every transcript call FastBool makes,
with labels and sizes, from the parameters alone. Hosts that declare their
transcript up front, or bind the protocol shape into a session identifier,
can use it.

### spongefish

With the `spongefish` cargo feature, `fastbool::spongefish` adapts
[spongefish](https://github.com/arkworks-rs/spongefish) 0.9 (which needs
Rust 1.88 or later). `SpongefishTranscript::new(&mut state)` wraps a
`spongefish::ProverState` on the prover side or a `spongefish::VerifierState`
on the verifier side, and `fastbool::spongefish::session_tag` builds a
session tag that binds the FastBool I/O pattern. The adapter absorbs FastBool's messages
as spongefish public messages, so they travel in FastBool's proof struct next
to the NARG string rather than inside it. The module documentation explains
this choice and has a tested example.

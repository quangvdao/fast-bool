//! Run FastBool inside a [spongefish](https://github.com/arkworks-rs/spongefish)
//! transcript (requires the `spongefish` feature).
//!
//! [`SpongefishTranscript`] wraps any [`spongefish::Transcript`]: a
//! [`spongefish::ProverState`] on the prover side or a
//! [`spongefish::VerifierState`] on the verifier side. It implements this
//! crate's [`Transcript`], so the FastBool prover and verifier run unchanged
//! on the host's sponge.
//!
//! # How the adapter maps operations
//!
//! - [`Transcript::absorb`] sends the label and then the message as two
//!   [`spongefish::LengthPrefixed`] public messages. The length prefixes
//!   make the encoding prefix-free, as spongefish's codec rules require.
//! - [`Transcript::challenge_bytes`] absorbs the request `label || len` the
//!   same way, under the label `"challenge"`, and then squeezes `len` bytes
//!   as verifier messages.
//! - Field challenges use the provided rejection sampling on top of
//!   `challenge_bytes`.
//!
//! # Prover messages travel beside the NARG string
//!
//! Spongefish separates prover messages, which the prover writes into the
//! NARG string and the verifier reads back from it, from public messages,
//! which both sides absorb and neither writes. The FastBool verifier takes
//! the prover's messages as a [`crate::ReductionProof`] value and checks
//! them itself, so the adapter absorbs every FastBool message as a public
//! message, on both sides. One adapter type then serves the prover and the
//! verifier, and [`Transcript`] stays a two-method trait that any host can
//! implement.
//!
//! Soundness does not change: Fiat-Shamir needs every prover message bound
//! into the sponge, in order, before the next challenge, and the adapter
//! does exactly that. What changes is where the messages live. The NARG
//! string holds only the host's own prover messages, and the host must send
//! the [`crate::ReductionProof`] alongside it and hand the verifier the same
//! value. If the host serializes that proof, its decoder must reject
//! non-canonical field encodings, so that one proof has one encoding.
//!
//! # Session identifiers
//!
//! Spongefish 0.9 has no separate IO pattern: a transcript starts from a
//! session identifier and an instance, and the session identifier must pin
//! the protocol, its message sizes and its codecs. [`session_tag`] builds a
//! tag from the host application's tag and the [`IoPattern`] of the
//! FastBool run, so the derived identifier changes whenever the parameters,
//! the prime or this adapter's encoding change. A host that embeds FastBool
//! in a larger protocol can instead append [`IoPattern::encode`] to its own
//! tag.
//!
//! # Example
//!
//! ```
//! use fastbool::field::P64;
//! use fastbool::io_pattern::IoPattern;
//! use fastbool::spongefish::{session_tag, SpongefishTranscript};
//! use fastbool::{sumcheck, BitVec, Parameters, Witness};
//! use spongefish::{LengthPrefixed, Narg, ProverState, VerifierState};
//!
//! let params = Parameters::balanced(10).unwrap();
//! let bits: Vec<u8> = (0..1u32 << 10).map(|i| (i.count_ones() % 2) as u8).collect();
//! let witness = Witness::Bits(BitVec::from_bits(&bits).unwrap());
//! let commitment = [7u8; 32]; // the host's commitment to the witness
//!
//! let pattern = IoPattern::fastbool::<P64>(&params, commitment.len());
//! let session = Narg::derive_session_id(&session_tag(b"my-app-v1", &pattern));
//! let parameters = params.encode();
//! let instance = LengthPrefixed(parameters.as_slice());
//!
//! // Prover.
//! let mut prover_state: ProverState = ProverState::new(&session, &instance);
//! let (proof, claim) = sumcheck::prove_reduction::<P64>(
//!     &params,
//!     &witness,
//!     &commitment,
//!     params.default_startup(),
//!     &mut SpongefishTranscript::new(&mut prover_state),
//! )
//! .unwrap();
//! let narg = prover_state.into_narg_string();
//!
//! // Verifier: the same session and instance, the NARG string and the proof.
//! let mut verifier_state: VerifierState = VerifierState::new(&session, &instance, &narg);
//! let checked = sumcheck::verify_reduction::<P64>(
//!     &params,
//!     &commitment,
//!     &proof,
//!     &mut SpongefishTranscript::new(&mut verifier_state),
//! )
//! .unwrap();
//! verifier_state.check_eof().unwrap();
//! assert_eq!(claim, checked);
//! ```
use crate::io_pattern::IoPattern;
use crate::transcript::Transcript;
use ::spongefish::LengthPrefixed;

/// Version of the adapter's encoding, bound into [`session_tag`].
const ADAPTER: &[u8] = b"fastbool-spongefish-v1";

/// A [`Transcript`] over a spongefish prover or verifier state.
pub struct SpongefishTranscript<'a, S: ?Sized> {
    state: &'a mut S,
}

impl<'a, S: ::spongefish::Transcript + ?Sized> SpongefishTranscript<'a, S> {
    /// Wrap a spongefish transcript, such as a
    /// [`spongefish::ProverState`] or a [`spongefish::VerifierState`].
    pub fn new(state: &'a mut S) -> Self {
        Self { state }
    }

    /// The wrapped state.
    pub fn into_inner(self) -> &'a mut S {
        self.state
    }
}

impl<S: ::spongefish::Transcript + ?Sized> Transcript for SpongefishTranscript<'_, S> {
    fn absorb(&mut self, label: &[u8], message: &[u8]) {
        self.state.public_message(&LengthPrefixed(label));
        self.state.public_message(&LengthPrefixed(message));
    }

    fn challenge_bytes(&mut self, label: &[u8], out: &mut [u8]) {
        let mut request = label.to_vec();
        request.extend_from_slice(&(out.len() as u64).to_le_bytes());
        self.absorb(b"challenge", &request);
        // Squeezes continue one output stream, so 32-byte blocks and then
        // single bytes give the same bytes as one squeeze of `out.len()`.
        let mut blocks = out.chunks_exact_mut(32);
        for block in &mut blocks {
            block.copy_from_slice(&self.state.verifier_message::<[u8; 32]>());
        }
        for byte in blocks.into_remainder() {
            *byte = self.state.verifier_message::<u8>();
        }
    }
}

/// A session tag for a spongefish transcript that runs FastBool: the
/// adapter's version, the length-prefixed `application` tag, then
/// [`IoPattern::encode`]. Derive the session identifier from it with
/// [`spongefish::Narg::derive_session_id`] or
/// [`spongefish::derive_session_id`].
pub fn session_tag(application: &[u8], pattern: &IoPattern) -> Vec<u8> {
    let mut tag = ADAPTER.to_vec();
    tag.extend_from_slice(&(application.len() as u64).to_le_bytes());
    tag.extend_from_slice(application);
    tag.extend_from_slice(&pattern.encode());
    tag
}

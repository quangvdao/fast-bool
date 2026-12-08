//! The sequence of transcript operations FastBool performs.
//!
//! Some Fiat-Shamir libraries ask the protocol to declare its operations up
//! front, or require the session identifier to pin the protocol and its
//! message sizes. [`IoPattern::fastbool`] and [`IoPattern::baseline`] list
//! those operations from the parameters alone, and [`IoPattern::encode`]
//! turns the list into bytes a host can put in its session identifier or
//! protocol tag.
//!
//! The pattern covers the reduction only. A commitment scheme's
//! [`crate::Commitment::open`] and [`crate::Commitment::verify`] may use the
//! transcript afterwards; their operations belong to the scheme.
use crate::params::Parameters;
use fastbool_field::{ExtensionField, Field, Prime, PrimeField};

/// One call FastBool makes on its [`crate::Transcript`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Operation {
    /// [`crate::Transcript::absorb`] (or `absorb_fields`) of a message of
    /// `bytes` bytes.
    Absorb {
        /// The label.
        label: &'static [u8],
        /// The message length in bytes.
        bytes: usize,
    },
    /// [`crate::Transcript::challenge_bytes`] for `bytes` bytes.
    ChallengeBytes {
        /// The label.
        label: &'static [u8],
        /// The number of bytes.
        bytes: usize,
    },
    /// [`crate::Transcript::challenge_vector`] (or `challenge`) for `count`
    /// elements of the challenge field. The provided method squeezes
    /// `count * DEGREE * BYTES` bytes, and more only after a rejection.
    Challenges {
        /// The label.
        label: &'static [u8],
        /// The number of challenge field elements.
        count: usize,
    },
}

/// The transcript operations of one run, in order, for one prime.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IoPattern {
    /// [`Prime::NAME`].
    pub prime: &'static str,
    /// The base field modulus.
    pub modulus: u128,
    /// The degree of the challenge field over the base field.
    pub degree: usize,
    /// The operations, in the order FastBool performs them.
    pub operations: Vec<Operation>,
}

impl IoPattern {
    fn new<P: Prime>() -> Self {
        Self {
            prime: P::NAME,
            modulus: <P::F as PrimeField>::MODULUS,
            degree: <P::E as ExtensionField<P::F>>::DEGREE,
            operations: Vec::new(),
        }
    }

    fn absorb(&mut self, label: &'static [u8], bytes: usize) {
        self.operations.push(Operation::Absorb { label, bytes });
    }

    fn challenges(&mut self, label: &'static [u8], count: usize) {
        self.operations.push(Operation::Challenges { label, count });
    }

    /// The operations of [`crate::sumcheck::prove_reduction`] and
    /// [`crate::sumcheck::verify_reduction`] with a commitment of
    /// `commitment_bytes` bytes.
    pub fn fastbool<P: Prime>(parameters: &Parameters, commitment_bytes: usize) -> Self {
        let element = <P::E as Field>::ENCODED_BYTES;
        let mut p = Self::new::<P>();
        p.absorb(
            b"fastbool-parameters",
            parameters.encode().len() + crate::FIELD_TAG_BYTES + 1,
        );
        p.absorb(b"commitment", commitment_bytes);
        p.operations.push(Operation::ChallengeBytes {
            label: b"projection-seed",
            bytes: 32,
        });
        p.absorb(b"projection-attempt", 1);
        let outputs = parameters.outputs();
        p.absorb(b"outputs", outputs * 4);
        p.challenges(b"output-weights", outputs);
        for _ in 0..parameters.log_n {
            p.absorb(b"round", 2 * element);
            p.challenges(b"round-challenge", 1);
        }
        p.absorb(b"terminal", element);
        p
    }

    /// The operations of the baseline zero-check
    /// ([`crate::baseline::prove_reduction`] and
    /// [`crate::baseline::verify_reduction`]) for length `2^log_n` and a
    /// commitment of `commitment_bytes` bytes.
    pub fn baseline<P: Prime>(log_n: usize, commitment_bytes: usize) -> Self {
        let element = <P::E as Field>::ENCODED_BYTES;
        let mut p = Self::new::<P>();
        p.absorb(b"baseline-parameters", 8 + crate::FIELD_TAG_BYTES);
        p.absorb(b"commitment", commitment_bytes);
        p.challenges(b"baseline-tau", log_n);
        for _ in 0..log_n {
            p.absorb(b"round", 3 * element);
            p.challenges(b"round-challenge", 1);
        }
        p.absorb(b"terminal", element);
        p
    }

    /// An unambiguous encoding: a version tag, the prime, then each
    /// operation as a kind byte, the length-prefixed label and its size,
    /// with 8-byte little-endian integers.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = b"fastbool-io-pattern-v1".to_vec();
        let push = |out: &mut Vec<u8>, x: usize| out.extend_from_slice(&(x as u64).to_le_bytes());
        push(&mut out, self.prime.len());
        out.extend_from_slice(self.prime.as_bytes());
        out.extend_from_slice(&self.modulus.to_le_bytes());
        push(&mut out, self.degree);
        push(&mut out, self.operations.len());
        for op in &self.operations {
            let (kind, label, size) = match *op {
                Operation::Absorb { label, bytes } => (b'A', label, bytes),
                Operation::ChallengeBytes { label, bytes } => (b'B', label, bytes),
                Operation::Challenges { label, count } => (b'C', label, count),
            };
            out.push(kind);
            push(&mut out, label.len());
            out.extend_from_slice(label);
            push(&mut out, size);
        }
        out
    }
}

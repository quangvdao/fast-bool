//! FastBool: prove that a committed vector `s` lies in `{0,1}^n`.
//!
//! The prover commits to `s`. The verifier's seed expands, with AES-128-CTR,
//! into a structured ternary projection `Pi` ([`projection`]). The prover
//! sends `y = Pi s` ([`forward`]), and the verifier checks that each group of
//! `y` has a small centered norm. With output weights `lambda`, one fused
//! sumcheck ([`sumcheck`]) proves
//!
//! ```text
//! <lambda, y> = sum_i s_i (s_i - 1) + s_i w_lambda(i),   w_lambda = Pi^T lambda,
//! ```
//!
//! and the verifier evaluates the multilinear extension of `w_lambda` at the
//! final point straight from the seed. The first rounds use Hamming-distance
//! tables of the packed source instead of field arithmetic.
//!
//! [`baseline`] is the usual eq-weighted Booleanity check, for comparison.
//!
//! The prover and verifier run on any Fiat-Shamir [`Transcript`], so a host
//! proof system can run FastBool inside its own transcript ([`transcript`]
//! states what the host transcript must guarantee). [`Shake256Transcript`]
//! is the default. With the `spongefish` feature, the `spongefish` module
//! adapts spongefish prover and verifier states.
//!
//! Everything is generic over [`fastbool_field::Prime`]: `P64` (challenges
//! in a quadratic extension) or `P128` (challenges in the base field).
//!
//! Address convention: a source index is `a_0 + d_0 (a_1 + d_1 (...))`, so
//! the first projection core reads the fastest address digits. Sumcheck
//! rounds bind address bits from the most significant down, and a point
//! lists its coordinates in binding order.
pub mod baseline;
pub mod forward;
pub mod io_pattern;
pub mod opening;
pub mod params;
pub mod projection;
#[cfg(feature = "spongefish")]
pub mod spongefish;
pub mod sumcheck;
pub mod timing;
pub mod transcript;
pub mod witness;

pub use fastbool_field as field;
pub use fastbool_kernels as kernels;
pub use opening::{Commitment, MockCommitment};
pub use params::Parameters;
pub use projection::Projection;
pub use sumcheck::{OpeningClaim, Proof, ReductionProof, MAX_PROJECTION_ATTEMPTS};
pub use timing::Timings;
pub use transcript::{Shake256Transcript, Transcript};
pub use witness::{BitVec, Witness};

/// Why a proof, parameter set or input was rejected.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// The parameters are malformed or fail a soundness inequality.
    Parameters(String),
    /// An input has the wrong shape for the parameters.
    Input(String),
    /// A group of revealed outputs exceeds the norm cap.
    NormTooLarge {
        /// Index of the first group over the cap.
        group: usize,
    },
    /// The proof has the wrong number of rounds or outputs.
    ProofShape(String),
    /// The final sumcheck claim does not match the terminal identity.
    TerminalMismatch,
    /// The commitment opening failed.
    Opening(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Parameters(m) => write!(f, "invalid parameters: {m}"),
            Error::Input(m) => write!(f, "invalid input: {m}"),
            Error::NormTooLarge { group } => write!(f, "output group {group} exceeds the norm cap"),
            Error::ProofShape(m) => write!(f, "malformed proof: {m}"),
            Error::TerminalMismatch => write!(f, "final sumcheck claim does not match"),
            Error::Opening(m) => write!(f, "opening rejected: {m}"),
        }
    }
}

impl std::error::Error for Error {}

/// `2^k`, or `None` when it does not fit in a `usize`.
pub(crate) fn pow2(k: usize) -> Option<usize> {
    u32::try_from(k).ok().and_then(|k| 1usize.checked_shl(k))
}

/// Length of [`field_tag`].
pub(crate) const FIELD_TAG_BYTES: usize = 24;

/// Bytes that bind the fields of `P` into a transcript: the base field's
/// modulus and the challenge field's extension degree.
pub(crate) fn field_tag<P: fastbool_field::Prime>() -> [u8; FIELD_TAG_BYTES] {
    use fastbool_field::{ExtensionField, PrimeField};
    let mut tag = [0u8; FIELD_TAG_BYTES];
    tag[..16].copy_from_slice(&<P::F as PrimeField>::MODULUS.to_le_bytes());
    tag[16..].copy_from_slice(&(<P::E as ExtensionField<P::F>>::DEGREE as u64).to_le_bytes());
    tag
}

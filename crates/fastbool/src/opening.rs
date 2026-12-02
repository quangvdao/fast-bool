//! The interface a polynomial commitment must provide, and a mock.
//!
//! FastBool reduces Booleanity to one evaluation claim `s~(point) = value`.
//! A [`Commitment`] binds the prover to `s` before the projection seed is
//! drawn and later proves that claim.
use crate::sumcheck::OpeningClaim;
use crate::transcript::Transcript;
use crate::witness::Witness;
use crate::Error;
use fastbool_field::{Field, Prime};
use sha3::digest::{ExtendableOutput, Update, XofReader};
use sha3::Shake256;
use std::fmt::Debug;

/// A multilinear polynomial commitment to `s`.
pub trait Commitment<P: Prime> {
    /// What the verifier receives up front.
    type Commitment: Clone + Debug;
    /// What the prover keeps to open later.
    type State;
    /// The evaluation proof.
    type Opening: Clone + Debug;

    /// Commit to `s`.
    fn commit(&self, witness: &Witness<P::F>) -> (Self::Commitment, Self::State);

    /// The bytes absorbed into the transcript before the seed is drawn.
    fn commitment_bytes(commitment: &Self::Commitment) -> Vec<u8>;

    /// Prove `s~(claim.point) = claim.value`.
    fn open(
        &self,
        state: &Self::State,
        claim: &OpeningClaim<P::E>,
        transcript: &mut impl Transcript,
    ) -> Self::Opening;

    /// Check an opening.
    fn verify(
        &self,
        commitment: &Self::Commitment,
        claim: &OpeningClaim<P::E>,
        opening: &Self::Opening,
        transcript: &mut impl Transcript,
    ) -> Result<(), Error>;
}

/// A test-only commitment: a SHAKE256 digest of `s`, opened by revealing
/// all of `s`. It is binding but neither hiding nor succinct.
#[derive(Clone, Copy, Debug, Default)]
pub struct MockCommitment;

fn digest<F: Field>(witness: &Witness<F>) -> [u8; 32] {
    let mut hasher = Shake256::default();
    match witness {
        Witness::Bits(bits) => {
            hasher.update(b"bits");
            for w in bits.words() {
                hasher.update(&w.to_le_bytes());
            }
        }
        Witness::Values(values) => {
            hasher.update(b"values");
            let mut body = Vec::new();
            for &v in values {
                v.encode(&mut body);
            }
            hasher.update(&body);
        }
    }
    let mut out = [0u8; 32];
    hasher.finalize_xof().read(&mut out);
    out
}

impl<P: Prime> Commitment<P> for MockCommitment {
    type Commitment = [u8; 32];
    type State = Witness<P::F>;
    type Opening = Witness<P::F>;

    fn commit(&self, witness: &Witness<P::F>) -> ([u8; 32], Witness<P::F>) {
        (digest(witness), witness.clone())
    }

    fn commitment_bytes(commitment: &[u8; 32]) -> Vec<u8> {
        commitment.to_vec()
    }

    fn open(
        &self,
        state: &Witness<P::F>,
        _claim: &OpeningClaim<P::E>,
        _transcript: &mut impl Transcript,
    ) -> Witness<P::F> {
        state.clone()
    }

    fn verify(
        &self,
        commitment: &[u8; 32],
        claim: &OpeningClaim<P::E>,
        opening: &Witness<P::F>,
        _transcript: &mut impl Transcript,
    ) -> Result<(), Error> {
        if opening.len() != 1usize << claim.point.len() || digest(opening) != *commitment {
            return Err(Error::Opening(
                "opening does not match the commitment".into(),
            ));
        }
        if opening.evaluate(&claim.point) != claim.value {
            return Err(Error::Opening("evaluation does not match the claim".into()));
        }
        Ok(())
    }
}

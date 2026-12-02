//! Fiat-Shamir transcript over SHAKE256.
//!
//! Every message is framed as `len(label) || label || len(body) || body`
//! with 8-byte little-endian lengths. A challenge first absorbs a framed
//! request naming it, then reads from a copy of the state, so each challenge
//! depends on everything before it, including earlier challenge requests.
//! Field challenges use rejection sampling on [`PrimeField::BYTES`]-byte
//! little-endian words.
//!
//! # Differences from the Aerie engine
//!
//! The Aerie FastBool engine draws no challenges itself; its experiment
//! transcript uses the same framing but differs in three ways, so proofs
//! are not byte-compatible:
//!
//! - it starts from the tag `aerie-booleanity-playground-v1`;
//! - a single challenge hashes a call counter into a copy of the state
//!   without absorbing a request, then expands a 32-byte seed with a fresh
//!   SHAKE256 instance;
//! - its challenge vectors absorb `challenge-vector-request-v1` and read a
//!   stream tagged `aerie-booleanity-challenge-vector-stream-v1`.
//!
//! The projection sampler keeps Aerie's domain strings, so a given seed
//! yields the same matrix in both implementations, and replaying the same
//! challenges gives the same outputs, round messages and final values.
use fastbool_field::{ExtensionField, Field, PrimeField};
use sha3::digest::{ExtendableOutput, Update, XofReader};
use sha3::Shake256;

/// Protocol tag absorbed first.
const TAG: &[u8] = b"fastbool-transcript-v1";

/// A running Fiat-Shamir transcript.
#[derive(Clone)]
pub struct Transcript {
    state: Shake256,
}

impl Transcript {
    /// Start a transcript for an application `domain`.
    pub fn new(domain: &[u8]) -> Self {
        let mut state = Shake256::default();
        state.update(TAG);
        let mut t = Self { state };
        t.absorb(b"domain", domain);
        t
    }

    /// Absorb one framed message.
    pub fn absorb(&mut self, label: &[u8], body: &[u8]) {
        self.state.update(&(label.len() as u64).to_le_bytes());
        self.state.update(label);
        self.state.update(&(body.len() as u64).to_le_bytes());
        self.state.update(body);
    }

    /// Absorb field elements by their canonical encodings.
    pub fn absorb_fields<F: Field>(&mut self, label: &[u8], values: &[F]) {
        let mut body = Vec::with_capacity(values.len() * F::ENCODED_BYTES);
        for &v in values {
            v.encode(&mut body);
        }
        self.absorb(label, &body);
    }

    /// A stream of challenge bytes for the request `label || count`.
    fn reader(&mut self, label: &[u8], count: u64) -> impl XofReader {
        let mut request = label.to_vec();
        request.extend_from_slice(&count.to_le_bytes());
        self.absorb(b"challenge", &request);
        let mut fork = self.state.clone();
        fork.update(b"squeeze");
        fork.finalize_xof()
    }

    /// 32 challenge bytes.
    pub fn challenge_bytes(&mut self, label: &[u8]) -> [u8; 32] {
        let mut out = [0u8; 32];
        self.reader(label, 32).read(&mut out);
        out
    }

    /// `count` independent challenges in `E`, each built from `E::DEGREE`
    /// rejection-sampled coordinates in `F`.
    pub fn challenge_vector<F: PrimeField, E: ExtensionField<F>>(
        &mut self,
        label: &[u8],
        count: usize,
    ) -> Vec<E> {
        let mut reader = self.reader(label, count as u64);
        let mut word = vec![0u8; F::BYTES];
        let mut coords = Vec::with_capacity(E::DEGREE);
        (0..count)
            .map(|_| {
                coords.clear();
                while coords.len() < E::DEGREE {
                    reader.read(&mut word);
                    if let Some(x) = F::from_canonical_le_bytes(&word) {
                        coords.push(x);
                    }
                }
                E::from_base_coeffs(&coords)
            })
            .collect()
    }

    /// One challenge in `E`.
    pub fn challenge<F: PrimeField, E: ExtensionField<F>>(&mut self, label: &[u8]) -> E {
        self.challenge_vector::<F, E>(label, 1)[0]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fastbool_field::{Ext2, Fp128, Fp64};

    #[test]
    fn challenges_depend_on_history_and_labels() {
        let mut a = Transcript::new(b"test");
        let mut b = Transcript::new(b"test");
        assert_eq!(a.challenge_bytes(b"x"), b.challenge_bytes(b"x"));
        assert_ne!(a.challenge_bytes(b"x"), a.clone().challenge_bytes(b"y"));
        let first = a.challenge_bytes(b"x");
        assert_ne!(first, a.challenge_bytes(b"x"));
        b.absorb(b"m", b"1");
        assert_ne!(
            a.challenge::<Fp64, Ext2>(b"r"),
            b.challenge::<Fp64, Ext2>(b"r")
        );
        let v = a.challenge_vector::<Fp128, Fp128>(b"v", 5);
        assert_eq!(v.len(), 5);
        assert_ne!(v[0], v[1]);
    }
}

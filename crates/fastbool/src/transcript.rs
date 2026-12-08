//! The Fiat-Shamir transcript that FastBool runs on.
//!
//! The prover and verifier take any [`Transcript`], so a host proof system
//! can run FastBool inside its own transcript. [`Shake256Transcript`] is the
//! transcript this crate uses on its own. With the `spongefish` feature, the
//! `spongefish` module adapts a spongefish prover or verifier state.
//!
//! # The trait
//!
//! A host implements two byte-level methods: [`Transcript::absorb`] takes a
//! labeled message, and [`Transcript::challenge_bytes`] fills a buffer with
//! labeled challenge bytes. The provided methods build everything FastBool
//! needs on top of them:
//!
//! - [`Transcript::absorb_fields`] absorbs field elements by their
//!   canonical little-endian encodings ([`Field::encode`]);
//! - [`Transcript::challenge_vector`] and [`Transcript::challenge`] draw
//!   challenges in the base field or its extension by rejection sampling on
//!   [`PrimeField::BYTES`]-byte little-endian words.
//!
//! A host that absorbs or samples field elements natively may override the
//! provided methods, as long as the overrides meet the requirements below.
//! [`Shake256Transcript`] overrides [`Transcript::challenge_vector`] to read
//! one stream per request.
//!
//! # What a host transcript must guarantee
//!
//! FastBool is sound in the random oracle model only if the transcript
//! behaves as follows.
//!
//! 1. **The commitment comes first.** The prover must be bound to `s`
//!    before the projection is known. FastBool absorbs the parameters and the
//!    `commitment` bytes it is given and then draws the projection seed with
//!    `challenge_bytes(b"projection-seed", ..)`. Those bytes must determine
//!    the commitment that the opening is later checked against. A host that
//!    has already absorbed its commitment must still pass bytes that
//!    identify it.
//! 2. **Messages are absorbed in order.** Every prover message reaches the
//!    transcript, in protocol order, before the next challenge is drawn.
//!    `absorb` must take effect immediately: an implementation must not
//!    buffer, drop or reorder messages.
//! 3. **Challenges depend on the full history.** The output of
//!    `challenge_bytes` must be a random-oracle function of everything
//!    absorbed so far, including labels, message lengths and earlier
//!    challenge requests. Two calls in a row, even with the same label, must
//!    return independent bytes, and the bytes must be indistinguishable from
//!    uniform: the provided field methods rely on it.
//! 4. **Labels separate domains.** The transcript must encode each
//!    `(label, message)` pair unambiguously, for example by prefixing the
//!    label and the message with their lengths, so that no sequence of
//!    absorbs collides with another. A challenge should bind its label and
//!    its length. The host's own domain separator (protocol name, instance,
//!    session) must be absorbed before FastBool starts.
//!
//! An override of a provided method must keep its guarantees: field
//! encodings must be injective, and field challenges must be uniform or
//! statistically close to uniform.
//!
//! [`crate::io_pattern::IoPattern`] lists the operations FastBool performs, for
//! hosts that must declare them up front.
//!
//! # Example: wrapping a host transcript
//!
//! A host with its own transcript type writes a thin adapter. Here the host
//! transcript is a toy SHAKE256 hash chain standing in for the real one.
//!
//! ```
//! use fastbool::field::P64;
//! use fastbool::{sumcheck, BitVec, MockCommitment, Parameters, Transcript, Witness};
//! use sha3::digest::{ExtendableOutput, Update, XofReader};
//!
//! /// The host's transcript.
//! #[derive(Clone, Default)]
//! struct HostTranscript(sha3::Shake256);
//!
//! impl HostTranscript {
//!     fn append_message(&mut self, label: &[u8], message: &[u8]) {
//!         for part in [label, message] {
//!             self.0.update(&(part.len() as u64).to_le_bytes());
//!             self.0.update(part);
//!         }
//!     }
//!
//!     fn challenge(&mut self, label: &[u8], out: &mut [u8]) {
//!         self.append_message(b"challenge", &[label, &(out.len() as u64).to_le_bytes()].concat());
//!         self.0.clone().finalize_xof().read(out);
//!     }
//! }
//!
//! /// The adapter FastBool sees.
//! struct ForFastBool<'a>(&'a mut HostTranscript);
//!
//! impl Transcript for ForFastBool<'_> {
//!     fn absorb(&mut self, label: &[u8], message: &[u8]) {
//!         self.0.append_message(label, message);
//!     }
//!
//!     fn challenge_bytes(&mut self, label: &[u8], out: &mut [u8]) {
//!         self.0.challenge(label, out);
//!     }
//! }
//!
//! let params = Parameters::balanced(10).unwrap();
//! let bits: Vec<u8> = (0..1u32 << 10).map(|i| (i.count_ones() % 2) as u8).collect();
//! let witness = Witness::Bits(BitVec::from_bits(&bits).unwrap());
//!
//! let mut host = HostTranscript::default();
//! host.append_message(b"host-protocol", b"example-v1");
//! let mut verifier_host = host.clone();
//!
//! let proof = sumcheck::prove::<P64, _>(
//!     &params,
//!     &witness,
//!     &MockCommitment,
//!     &mut ForFastBool(&mut host),
//! )
//! .unwrap();
//! let mut verifier = ForFastBool(&mut verifier_host);
//! sumcheck::verify::<P64, _>(&params, &proof, &MockCommitment, &mut verifier).unwrap();
//! ```
use fastbool_field::{ExtensionField, Field, PrimeField};
use sha3::digest::{ExtendableOutput, Update, XofReader};
use sha3::Shake256;

/// A Fiat-Shamir transcript that FastBool can run on.
///
/// See the [module documentation](self) for the guarantees an
/// implementation must give.
pub trait Transcript {
    /// Absorb one labeled message.
    fn absorb(&mut self, label: &[u8], message: &[u8]);

    /// Fill `out` with challenge bytes for the request `label`.
    fn challenge_bytes(&mut self, label: &[u8], out: &mut [u8]);

    /// Absorb field elements by their canonical encodings, concatenated
    /// into one message.
    fn absorb_fields<F: Field>(&mut self, label: &[u8], values: &[F]) {
        let mut message = Vec::with_capacity(values.len() * F::ENCODED_BYTES);
        for &v in values {
            v.encode(&mut message);
        }
        self.absorb(label, &message);
    }

    /// `count` independent challenges in `E`, each built from `E::DEGREE`
    /// coordinates in `F`.
    ///
    /// The provided method draws all `count * E::DEGREE` words of
    /// [`PrimeField::BYTES`] bytes with one call to
    /// [`Transcript::challenge_bytes`] and keeps the words below the modulus,
    /// in order. If it rejects any, it draws the missing words with another
    /// call under the same label, until it has enough.
    fn challenge_vector<F: PrimeField, E: ExtensionField<F>>(
        &mut self,
        label: &[u8],
        count: usize,
    ) -> Vec<E> {
        let needed = count * E::DEGREE;
        let mut coords = Vec::with_capacity(needed);
        let mut words = Vec::new();
        while coords.len() < needed {
            words.resize((needed - coords.len()) * F::BYTES, 0);
            self.challenge_bytes(label, &mut words);
            coords.extend(
                words
                    .chunks_exact(F::BYTES)
                    .filter_map(F::from_canonical_le_bytes),
            );
        }
        coords
            .chunks_exact(E::DEGREE)
            .map(E::from_base_coeffs)
            .collect()
    }

    /// One challenge in `E`.
    fn challenge<F: PrimeField, E: ExtensionField<F>>(&mut self, label: &[u8]) -> E {
        self.challenge_vector::<F, E>(label, 1)[0]
    }
}

/// Protocol tag absorbed first by [`Shake256Transcript`].
const TAG: &[u8] = b"fastbool-transcript-v1";

/// The default transcript: a running SHAKE256 state.
///
/// Every message is framed as `len(label) || label || len(body) || body`
/// with 8-byte little-endian lengths. A challenge request for `out.len()`
/// bytes (or `count` field elements) first absorbs the framed message
/// `("challenge", label || len)`, then reads from a copy of the state, so
/// each challenge depends on everything before it, including earlier
/// challenge requests. A field challenge reads one stream and rejection
/// samples [`PrimeField::BYTES`]-byte little-endian words from it.
#[derive(Clone)]
pub struct Shake256Transcript {
    state: Shake256,
}

impl Shake256Transcript {
    /// Start a transcript for an application `domain`.
    pub fn new(domain: &[u8]) -> Self {
        let mut state = Shake256::default();
        state.update(TAG);
        let mut t = Self { state };
        t.absorb(b"domain", domain);
        t
    }

    /// A stream of challenge bytes for the request `label || count`.
    fn reader(&mut self, label: &[u8], count: u64) -> impl XofReader {
        self.state.update(&(b"challenge".len() as u64).to_le_bytes());
        self.state.update(b"challenge");
        self.state.update(&((label.len() + 8) as u64).to_le_bytes());
        self.state.update(label);
        self.state.update(&count.to_le_bytes());
        let mut fork = self.state.clone();
        fork.update(b"squeeze");
        fork.finalize_xof()
    }
}

impl Transcript for Shake256Transcript {
    fn absorb(&mut self, label: &[u8], message: &[u8]) {
        self.state.update(&(label.len() as u64).to_le_bytes());
        self.state.update(label);
        self.state.update(&(message.len() as u64).to_le_bytes());
        self.state.update(message);
    }

    fn challenge_bytes(&mut self, label: &[u8], out: &mut [u8]) {
        self.reader(label, out.len() as u64).read(out);
    }

    fn challenge<F: PrimeField, E: ExtensionField<F>>(&mut self, label: &[u8]) -> E {
        let mut reader = self.reader(label, 1);
        if F::BYTES <= 32 && E::DEGREE <= 4 {
            let mut word = [0u8; 32];
            let mut coords = [F::ZERO; 4];
            let mut filled = 0;
            while filled < E::DEGREE {
                reader.read(&mut word[..F::BYTES]);
                if let Some(x) = F::from_canonical_le_bytes(&word[..F::BYTES]) {
                    coords[filled] = x;
                    filled += 1;
                }
            }
            return E::from_base_coeffs(&coords[..E::DEGREE]);
        }
        let mut word = vec![0u8; F::BYTES];
        let mut coords = Vec::with_capacity(E::DEGREE);
        while coords.len() < E::DEGREE {
            reader.read(&mut word);
            if let Some(x) = F::from_canonical_le_bytes(&word) {
                coords.push(x);
            }
        }
        E::from_base_coeffs(&coords)
    }

    /// Reads one stream for the whole request `label || count` and fills
    /// each challenge's coordinates in turn.
    fn challenge_vector<F: PrimeField, E: ExtensionField<F>>(
        &mut self,
        label: &[u8],
        count: usize,
    ) -> Vec<E> {
        let mut reader = self.reader(label, count as u64);
        if F::BYTES <= 32 && E::DEGREE <= 4 {
            let mut word = [0u8; 32];
            let mut coords = [F::ZERO; 4];
            return (0..count)
                .map(|_| {
                    let mut filled = 0;
                    while filled < E::DEGREE {
                        reader.read(&mut word[..F::BYTES]);
                        if let Some(x) = F::from_canonical_le_bytes(&word[..F::BYTES]) {
                            coords[filled] = x;
                            filled += 1;
                        }
                    }
                    E::from_base_coeffs(&coords[..E::DEGREE])
                })
                .collect();
        }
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use fastbool_field::{Ext2, Fp128, Fp64};

    fn bytes(t: &mut impl Transcript, label: &[u8]) -> [u8; 32] {
        let mut out = [0u8; 32];
        t.challenge_bytes(label, &mut out);
        out
    }

    #[test]
    fn challenges_depend_on_history_and_labels() {
        let mut a = Shake256Transcript::new(b"test");
        let mut b = Shake256Transcript::new(b"test");
        assert_eq!(bytes(&mut a, b"x"), bytes(&mut b, b"x"));
        assert_ne!(bytes(&mut a, b"x"), bytes(&mut a.clone(), b"y"));
        let first = bytes(&mut a, b"x");
        assert_ne!(first, bytes(&mut a, b"x"));
        b.absorb(b"m", b"1");
        assert_ne!(
            a.challenge::<Fp64, Ext2>(b"r"),
            b.challenge::<Fp64, Ext2>(b"r")
        );
        let v = a.challenge_vector::<Fp128, Fp128>(b"v", 5);
        assert_eq!(v.len(), 5);
        assert_ne!(v[0], v[1]);
    }

    /// A host that supplies only the two required methods, with a fixed
    /// byte stream that begins with a non-canonical word.
    struct Fixed(Vec<u8>, usize);

    impl Transcript for Fixed {
        fn absorb(&mut self, _: &[u8], _: &[u8]) {}

        fn challenge_bytes(&mut self, _: &[u8], out: &mut [u8]) {
            out.copy_from_slice(&self.0[self.1..self.1 + out.len()]);
            self.1 += out.len();
        }
    }

    #[test]
    fn provided_challenges_reject_non_canonical_words() {
        let mut stream = vec![0xff; 8];
        for x in 1..=4u64 {
            stream.extend_from_slice(&x.to_le_bytes());
        }
        let mut t = Fixed(stream, 0);
        let v = t.challenge_vector::<Fp64, Ext2>(b"v", 2);
        let ext = |x, y| Ext2::from_base_coeffs(&[Fp64::from_u64(x), Fp64::from_u64(y)]);
        assert_eq!(v, [ext(1, 2), ext(3, 4)]);
        assert_eq!(t.1, 40);
        assert!(t.challenge_vector::<Fp64, Ext2>(b"v", 0).is_empty());
    }
}

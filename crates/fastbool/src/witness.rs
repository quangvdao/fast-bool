//! The committed vector `s`.
use crate::Error;
use fastbool_field::{ExtensionField, Field, PrimeField};

/// A packed bit vector: bit `i` is `(words[i / 64] >> (i % 64)) & 1`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BitVec {
    words: Vec<u64>,
    len: usize,
}

impl BitVec {
    /// Wrap `words` as a vector of `len` bits. `len` must be a multiple of 64
    /// that matches the word count.
    pub fn from_words(words: Vec<u64>, len: usize) -> Result<Self, Error> {
        if !len.is_multiple_of(64) || words.len() != len / 64 {
            return Err(Error::Input(
                "bit length must be 64 times the word count".into(),
            ));
        }
        Ok(Self { words, len })
    }

    /// Pack bits given one per byte (each 0 or 1).
    pub fn from_bits(bits: &[u8]) -> Result<Self, Error> {
        let mut words = vec![0u64; bits.len().div_ceil(64)];
        for (i, &b) in bits.iter().enumerate() {
            if b > 1 {
                return Err(Error::Input(format!("entry {i} is {b}, not a bit")));
            }
            words[i / 64] |= u64::from(b) << (i % 64);
        }
        Self::from_words(words, bits.len())
    }

    /// Pack bits given one per byte (each 0 or 1), with the fast kernel.
    /// `bytes.len()` must be a multiple of 64.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, Error> {
        if !bytes.len().is_multiple_of(64) {
            return Err(Error::Input("bit length must be a multiple of 64".into()));
        }
        let words = fastbool_kernels::dispatch::pack_bytes(bytes)
            .ok_or_else(|| Error::Input("an entry is not a bit".into()))?;
        Self::from_words(words, bytes.len())
    }

    /// The packed words.
    pub fn words(&self) -> &[u64] {
        &self.words
    }

    /// The number of bits.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether there are no bits.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Bit `i`.
    pub fn bit(&self, i: usize) -> bool {
        fastbool_kernels::reference::bit(&self.words, i)
    }
}

/// The prover's vector `s`.
///
/// An honest witness is [`Witness::Bits`], which allows the Hamming startup.
/// [`Witness::Values`] holds arbitrary field elements, so tests can show that
/// a non-Boolean `s` is rejected.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Witness<F> {
    /// A Boolean vector.
    Bits(BitVec),
    /// Arbitrary field elements.
    Values(Vec<F>),
}

impl<F: PrimeField> Witness<F> {
    /// The length `n`.
    pub fn len(&self) -> usize {
        match self {
            Witness::Bits(b) => b.len(),
            Witness::Values(v) => v.len(),
        }
    }

    /// Whether `n = 0`.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Entry `i` as a field element.
    pub fn value(&self, i: usize) -> F {
        match self {
            Witness::Bits(b) => F::from_u64(u64::from(b.bit(i))),
            Witness::Values(v) => v[i],
        }
    }

    /// The multilinear extension at `point` (most significant bit first),
    /// by folding a full table. O(n); for tests and the mock commitment.
    pub fn evaluate<E: ExtensionField<F>>(&self, point: &[E]) -> E {
        assert_eq!(
            crate::pow2(point.len()),
            Some(self.len()),
            "point length does not match the witness"
        );
        let mut table: Vec<E> = (0..self.len()).map(|i| E::from(self.value(i))).collect();
        for &r in point {
            crate::sumcheck::fold_top(&mut table, r);
        }
        table[0]
    }
}

impl<F: Field> From<BitVec> for Witness<F> {
    fn from(bits: BitVec) -> Self {
        Witness::Bits(bits)
    }
}

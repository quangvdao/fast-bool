//! Prime fields for FastBool.
//!
//! - [`Fp64`]: `p = 2^64 - 59`. Its challenges live in [`Ext2`], the
//!   quadratic extension `Fp64[u] / (u^2 - 2)`.
//! - [`Fp128`]: `p = 2^128 - 1780711455`. Its challenges live in the base
//!   field.
//!
//! The protocol is generic over [`Prime`], which pairs a base field with its
//! challenge field. [`P64`] and [`P128`] are the two instances.
//!
//! Every type stores the canonical representative, so `==` is field equality.
use std::fmt::Debug;
use std::hash::Hash;
use std::ops::{Add, AddAssign, Mul, MulAssign, Neg, Sub, SubAssign};

mod ext2;
mod fp128;
mod fp64;

pub use ext2::{Ext2, Ext2Acc};
pub use fp128::{Fp128, Fp128Acc, Fp128Wide};
pub use fp64::{Fp64, Fp64Acc};

/// Arithmetic shared by base and extension fields.
pub trait Field:
    Copy
    + Debug
    + Default
    + Eq
    + Hash
    + Send
    + Sync
    + 'static
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Neg<Output = Self>
    + AddAssign
    + SubAssign
    + MulAssign
{
    /// The additive identity.
    const ZERO: Self;
    /// The multiplicative identity.
    const ONE: Self;
    /// Length of [`Field::encode`] output in bytes.
    const ENCODED_BYTES: usize;

    /// The image of an unsigned integer.
    fn from_u64(x: u64) -> Self;

    /// The image of a signed integer.
    fn from_i64(x: i64) -> Self {
        let magnitude = Self::from_u64(x.unsigned_abs());
        if x < 0 {
            -magnitude
        } else {
            magnitude
        }
    }

    /// `self * self`.
    fn square(self) -> Self {
        self * self
    }

    /// `self^exponent` by square and multiply.
    fn pow(self, exponent: u128) -> Self {
        let mut result = Self::ONE;
        for bit in (0..128 - exponent.leading_zeros()).rev() {
            result = result.square();
            if (exponent >> bit) & 1 == 1 {
                result *= self;
            }
        }
        result
    }

    /// The multiplicative inverse, or `None` for zero.
    fn inverse(self) -> Option<Self>;

    /// Whether `self` is zero.
    fn is_zero(self) -> bool {
        self == Self::ZERO
    }

    /// Append the canonical little-endian encoding to `out`.
    fn encode(self, out: &mut Vec<u8>);

    /// An unreduced sum of elements, for long sums of additions.
    type Wide: Copy + Default + Debug + Send + Sync;
    /// An unreduced sum of products, for long dot products.
    type Acc: Copy + Default + Debug + Send + Sync;

    /// `wide += x` without reduction.
    fn wide_add(wide: &mut Self::Wide, x: Self);
    /// The field value of a wide sum.
    fn wide_value(wide: Self::Wide) -> Self;

    /// `acc += a * b` without reduction.
    fn acc_product(acc: &mut Self::Acc, a: Self, b: Self);
    /// `acc += a^2` without reduction.
    #[inline]
    fn acc_square(acc: &mut Self::Acc, a: Self) {
        Self::acc_product(acc, a, a);
    }
    /// `(a + b) + (c + d)` with a single final reduction.
    #[inline(always)]
    fn sum4(a: Self, b: Self, c: Self, d: Self) -> Self {
        (a + b) + (c + d)
    }
    /// `(a + b) - (c + d)` with a single final reduction.
    #[inline(always)]
    fn sum2_sub2(a: Self, b: Self, c: Self, d: Self) -> Self {
        (a - c) + (b - d)
    }
    /// `acc += k * a` without reduction, for `|k| < 2^32`.
    fn acc_scaled(acc: &mut Self::Acc, a: Self, k: i64);
    /// `acc += other`.
    fn acc_merge(acc: &mut Self::Acc, other: Self::Acc);
    /// The field value of an accumulator.
    fn acc_value(acc: Self::Acc) -> Self;

    /// `x + r (y - x)`, the multilinear fold of a pair. A field may
    /// override it to reduce fewer times.
    #[inline(always)]
    fn fold_pair(x: Self, y: Self, r: Self) -> Self {
        x + r * (y - x)
    }

    /// The canonical representative as four little-endian 32-bit limbs
    /// (an extension element lists its coordinates in order), for vector
    /// kernels that add table entries limb by limb.
    fn to_limbs(self) -> [u32; 4];
    /// Undo lane-wise addition of limbs: if `sums` adds the limbs of at
    /// most `2^32` elements, this is the sum of those elements.
    fn from_limb_sums(sums: [u64; 4]) -> Self;
}

/// Every wide sum and accumulator in this crate stays exact for at least
/// this many terms.
pub const ACC_TERMS: u64 = 1 << 32;

/// A prime field `Z / pZ` with `p < 2^128`.
pub trait PrimeField: Field {
    /// The modulus `p`.
    const MODULUS: u128;
    /// Bytes read per rejection-sampling attempt.
    const BYTES: usize;

    /// The canonical representative in `[0, p)`.
    fn to_canonical_u128(self) -> u128;

    /// The residue of `x` modulo `p`.
    fn from_u128(x: u128) -> Self;

    /// `Some(x)` when the little-endian integer in `bytes` (exactly
    /// [`PrimeField::BYTES`] long) is below `p`, and `None` otherwise.
    fn from_canonical_le_bytes(bytes: &[u8]) -> Option<Self>;

    /// The representative in `(-p/2, p/2]` as a signed integer.
    fn centered(self) -> i128 {
        let v = self.to_canonical_u128();
        if v > Self::MODULUS / 2 {
            -((Self::MODULUS - v) as i128)
        } else {
            v as i128
        }
    }
}

/// A finite extension of `F`, or `F` itself.
pub trait ExtensionField<F: PrimeField>: Field + From<F> {
    /// Degree over `F`.
    const DEGREE: usize;

    /// Multiply by a base field element.
    fn mul_base(self, x: F) -> Self;

    /// Build an element from its `DEGREE` coordinates.
    fn from_base_coeffs(coeffs: &[F]) -> Self;
}

/// A base field paired with the field its challenges are drawn from.
pub trait Prime: Copy + Debug + Eq + Send + Sync + 'static {
    /// The base field: witness, projection outputs and commitments.
    type F: PrimeField;
    /// The challenge field: sumcheck points, output weights and folds.
    type E: ExtensionField<Self::F>;
    /// A short name for reports, such as `"p64"`.
    const NAME: &'static str;
}

/// `p = 2^64 - 59` with challenges in [`Ext2`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct P64;

impl Prime for P64 {
    type F = Fp64;
    type E = Ext2;
    const NAME: &'static str = "p64";
}

/// `p = 2^128 - 1780711455` with challenges in the base field.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct P128;

impl Prime for P128 {
    type F = Fp128;
    type E = Fp128;
    const NAME: &'static str = "p128";
}

/// Implement the assigning operators and `Neg`-free conveniences from the
/// binary operators of a `Copy` field type.
macro_rules! assign_ops {
    ($t:ty) => {
        impl ::std::ops::AddAssign for $t {
            #[inline]
            fn add_assign(&mut self, rhs: Self) {
                *self = *self + rhs;
            }
        }
        impl ::std::ops::SubAssign for $t {
            #[inline]
            fn sub_assign(&mut self, rhs: Self) {
                *self = *self - rhs;
            }
        }
        impl ::std::ops::MulAssign for $t {
            #[inline]
            fn mul_assign(&mut self, rhs: Self) {
                *self = *self * rhs;
            }
        }
    };
}
pub(crate) use assign_ops;

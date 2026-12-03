//! `Fp64`: integers modulo `p = 2^64 - 59`.
//!
//! Reduction uses `2^64 = 59 (mod p)`: a 128-bit product `hi * 2^64 + lo`
//! is congruent to `lo + 59 * hi`, folded twice and then canonicalized.
use crate::{assign_ops, ExtensionField, Field, PrimeField};
use std::ops::{Add, Mul, Neg, Sub};

/// `2^64 - p`.
const C: u64 = 59;
/// The modulus `2^64 - 59`.
pub const MODULUS: u64 = 0u64.wrapping_sub(C);

/// An element of `Z / (2^64 - 59)`, stored canonically.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Fp64(u64);

impl Fp64 {
    /// The element with canonical value `x`, or `None` when `x >= p`.
    pub const fn new(x: u64) -> Option<Self> {
        if x < MODULUS {
            Some(Self(x))
        } else {
            None
        }
    }

    /// The canonical representative in `[0, p)`.
    pub const fn value(self) -> u64 {
        self.0
    }

    /// Reduce any 128-bit integer modulo `p`.
    #[inline]
    pub fn reduce_u128(x: u128) -> Self {
        // First fold: x < 2^128 becomes t < 60 * 2^64.
        let t = (x as u64) as u128 + u128::from(C) * (x >> 64);
        // Second fold: t_hi <= 59, so C * t_hi <= 3481.
        let (s, carry) = (t as u64).overflowing_add(C * (t >> 64) as u64);
        // If carry, true sum = s + 2^64 = s + C (mod p) with s < 3481.
        // If !carry and s >= p = 2^64 - C, then s + C wraps to s - p.
        let (r, carry2) = s.overflowing_add(C);
        Self(if carry || carry2 { r } else { s })
    }
}

impl Add for Fp64 {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        let (s, carry) = self.0.overflowing_add(rhs.0);
        let (r, carry2) = s.overflowing_add(C);
        Self(if carry || carry2 { r } else { s })
    }
}

impl Sub for Fp64 {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        let (d, borrow) = self.0.overflowing_sub(rhs.0);
        // On borrow, d = a - b + 2^64 > C and the answer is d - C = a - b + p.
        Self(d.wrapping_sub(if borrow { C } else { 0 }))
    }
}

impl Neg for Fp64 {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self::ZERO - self
    }
}

impl Mul for Fp64 {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self::reduce_u128(u128::from(self.0) * u128::from(rhs.0))
    }
}

assign_ops!(Fp64);

impl Field for Fp64 {
    const ZERO: Self = Self(0);
    const ONE: Self = Self(1);
    const ENCODED_BYTES: usize = 8;

    #[inline]
    fn from_u64(x: u64) -> Self {
        Self(if x >= MODULUS { x - MODULUS } else { x })
    }

    fn inverse(self) -> Option<Self> {
        if self.is_zero() {
            None
        } else {
            Some(self.pow(u128::from(MODULUS - 2)))
        }
    }

    fn encode(self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.0.to_le_bytes());
    }

    type Wide = u128;
    type Acc = Fp64Acc;

    #[inline(always)]
    fn wide_add(wide: &mut u128, x: Self) {
        *wide += u128::from(x.0);
    }

    #[inline(always)]
    fn wide_value(wide: u128) -> Self {
        Self::reduce_u128(wide)
    }

    #[inline(always)]
    fn acc_product(acc: &mut Fp64Acc, a: Self, b: Self) {
        acc.add_wide(u128::from(a.0) * u128::from(b.0));
    }

    #[inline(always)]
    fn acc_scaled(acc: &mut Fp64Acc, a: Self, k: i64) {
        let a = if k < 0 { -a } else { a };
        acc.add_wide(u128::from(a.0) * u128::from(k.unsigned_abs()));
    }

    #[inline(always)]
    fn acc_merge(acc: &mut Fp64Acc, other: Fp64Acc) {
        let (s, carry) = acc.lo.overflowing_add(other.lo);
        acc.lo = s;
        acc.hi = acc.hi + other.hi + u64::from(carry);
    }

    #[inline(always)]
    fn acc_value(acc: Fp64Acc) -> Self {
        acc.value()
    }

    #[inline(always)]
    fn to_limbs(self) -> [u32; 4] {
        [self.0 as u32, (self.0 >> 32) as u32, 0, 0]
    }

    #[inline(always)]
    fn from_limb_sums(sums: [u64; 4]) -> Self {
        Self::reduce_u128(u128::from(sums[0]) + (u128::from(sums[1]) << 32))
    }
}

/// An unreduced sum `lo + 2^128 hi` of 128-bit products, in three 64-bit
/// limbs so that `2^64` terms cannot overflow and hot loops stay in registers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Fp64Acc {
    /// Sum modulo `2^128`.
    pub lo: u128,
    /// Number of `2^128` wraps.
    pub hi: u64,
}

impl Fp64Acc {
    /// Add a 128-bit integer.
    #[inline(always)]
    pub fn add_wide(&mut self, x: u128) {
        let (s, carry) = self.lo.overflowing_add(x);
        self.lo = s;
        self.hi += u64::from(carry);
    }

    /// Add a 64-bit integer.
    #[inline(always)]
    pub fn add_u64(&mut self, x: u64) {
        self.add_wide(u128::from(x));
    }

    /// The residue of `lo + 2^128 hi`, using `2^128 = 59^2 (mod p)`.
    #[inline]
    pub fn value(self) -> Fp64 {
        Fp64::reduce_u128(self.lo)
            + Fp64::reduce_u128(u128::from(self.hi) * u128::from(C * C))
    }
}

impl PrimeField for Fp64 {
    const MODULUS: u128 = MODULUS as u128;
    const BYTES: usize = 8;

    fn to_canonical_u128(self) -> u128 {
        u128::from(self.0)
    }

    fn from_u128(x: u128) -> Self {
        Self::reduce_u128(x)
    }

    fn from_canonical_le_bytes(bytes: &[u8]) -> Option<Self> {
        Self::new(u64::from_le_bytes(bytes.try_into().ok()?))
    }
}

/// `Fp64` is its own degree-one extension, for code that wants base-field
/// challenges.
impl ExtensionField<Fp64> for Fp64 {
    const DEGREE: usize = 1;

    fn mul_base(self, x: Fp64) -> Self {
        self * x
    }

    fn from_base_coeffs(coeffs: &[Fp64]) -> Self {
        coeffs[0]
    }
}

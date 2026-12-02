//! `Ext2`: the quadratic extension `Fp64[u] / (u^2 - 2)`.
//!
//! Since `p = 2^64 - 59 = 5 (mod 8)`, 2 is not a square mod p and this is a
//! field. It matches jolt-field's `Ext2<Prime64Offset59>`.
use crate::{assign_ops, ExtensionField, Field, Fp64};
use std::ops::{Add, Mul, Neg, Sub};

/// `c0 + c1 * u` with `u^2 = 2`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Ext2 {
    /// The coordinate of 1.
    pub c0: Fp64,
    /// The coordinate of `u`.
    pub c1: Fp64,
}

impl Ext2 {
    /// `c0 + c1 * u`.
    pub const fn new(c0: Fp64, c1: Fp64) -> Self {
        Self { c0, c1 }
    }

    /// The conjugate `c0 - c1 * u`.
    pub fn conjugate(self) -> Self {
        Self::new(self.c0, -self.c1)
    }

    /// The norm `c0^2 - 2 c1^2`, which lies in the base field.
    pub fn norm(self) -> Fp64 {
        let c1_sq = self.c1.square();
        self.c0.square() - (c1_sq + c1_sq)
    }
}

impl From<Fp64> for Ext2 {
    fn from(x: Fp64) -> Self {
        Self::new(x, Fp64::ZERO)
    }
}

impl Add for Ext2 {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self::new(self.c0 + rhs.c0, self.c1 + rhs.c1)
    }
}

impl Sub for Ext2 {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.c0 - rhs.c0, self.c1 - rhs.c1)
    }
}

impl Neg for Ext2 {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self::new(-self.c0, -self.c1)
    }
}

impl Mul for Ext2 {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        // (a0 + a1 u)(b0 + b1 u) = a0 b0 + 2 a1 b1 + (a0 b1 + a1 b0) u.
        let a1b1 = self.c1 * rhs.c1;
        Self::new(
            self.c0 * rhs.c0 + a1b1 + a1b1,
            self.c0 * rhs.c1 + self.c1 * rhs.c0,
        )
    }
}

assign_ops!(Ext2);

impl Field for Ext2 {
    const ZERO: Self = Self::new(Fp64::ZERO, Fp64::ZERO);
    const ONE: Self = Self::new(Fp64::ONE, Fp64::ZERO);
    const ENCODED_BYTES: usize = 16;

    fn from_u64(x: u64) -> Self {
        Fp64::from_u64(x).into()
    }

    fn inverse(self) -> Option<Self> {
        // 1 / z = conj(z) / norm(z).
        let inv = self.norm().inverse()?;
        Some(self.conjugate().mul_base(inv))
    }

    /// `c0` then `c1`, each as 8 little-endian bytes (the Aerie layout).
    fn encode(self, out: &mut Vec<u8>) {
        self.c0.encode(out);
        self.c1.encode(out);
    }
}

impl ExtensionField<Fp64> for Ext2 {
    const DEGREE: usize = 2;

    #[inline]
    fn mul_base(self, x: Fp64) -> Self {
        Self::new(self.c0 * x, self.c1 * x)
    }

    fn from_base_coeffs(coeffs: &[Fp64]) -> Self {
        Self::new(coeffs[0], coeffs[1])
    }
}

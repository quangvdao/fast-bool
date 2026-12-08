//! `Ext2`: the quadratic extension `Fp64[u] / (u^2 - 2)`.
//!
//! Since `p = 2^64 - 59 = 5 (mod 8)`, 2 is not a square mod p and this is a
//! field. It matches jolt-field's `Ext2<Prime64Offset59>`.
use crate::{assign_ops, ExtensionField, Field, Fp64, Fp64Acc};
use std::ops::{Add, Mul, Neg, Sub};

/// `c0 + c1 * u` with `u^2 = 2`.
#[repr(C)]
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

/// Unreduced sum mod `p = 2^64 - 59` returning a 64-bit representative in `[0, 2^64)`.
/// Safe when `a < 2^64` and `b < p` (so `a + b < 2^65 - 59`, hence wrap + 59 < 2^64).
#[inline(always)]
fn add_u64_mod(a: u64, b: u64) -> u64 {
    let (s, carry) = a.overflowing_add(b);
    s.wrapping_add(if carry { 59 } else { 0 })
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

    /// `c0` then `c1`, each as 8 little-endian bytes.
    fn encode(self, out: &mut Vec<u8>) {
        self.c0.encode(out);
        self.c1.encode(out);
    }

    /// `(a + b u)^2 = a^2 + 2 b^2 + 2 a b u`, with
    /// `a^2 + 2 b^2 = (a + b)(a + 2 b) - 3 a b`: two base multiplications.
    #[inline]
    fn square(self) -> Self {
        let (a, b) = (self.c0.value(), self.c1.value());
        let ab = Fp64::reduce_u128(u128::from(a) * u128::from(b));
        let ab2 = ab + ab;
        let apb = add_u64_mod(a, b);
        let ap2b = add_u64_mod(apb, b);
        let prod = Fp64::reduce_u128(u128::from(apb) * u128::from(ap2b));
        Self::new(prod - (ab2 + ab), ab2)
    }

    type Wide = [u128; 2];
    type Acc = Ext2Acc;

    #[inline(always)]
    fn wide_add(wide: &mut [u128; 2], x: Self) {
        wide[0] += u128::from(x.c0.value());
        wide[1] += u128::from(x.c1.value());
    }

    #[inline(always)]
    fn wide_value(wide: [u128; 2]) -> Self {
        Self::new(Fp64::reduce_u128(wide[0]), Fp64::reduce_u128(wide[1]))
    }

    #[inline(always)]
    fn acc_product(acc: &mut Ext2Acc, x: Self, y: Self) {
        // Karatsuba: 3 base products and 3 192-bit accumulator updates.
        let (x0, x1) = (x.c0.value(), x.c1.value());
        let (y0, y1) = (y.c0.value(), y.c1.value());
        let xs = add_u64_mod(x0, x1);
        let ys = add_u64_mod(y0, y1);
        acc.prod0.add_wide(u128::from(x0) * u128::from(y0));
        acc.two.add_wide(u128::from(x1) * u128::from(y1));
        acc.u.add_wide(u128::from(xs) * u128::from(ys));
    }

    #[inline(always)]
    fn acc_square(acc: &mut Ext2Acc, x: Self) {
        let (a, b) = (x.c0.value(), x.c1.value());
        let s = add_u64_mod(a, b);
        let sb = add_u64_mod(s, b);
        acc.one.add_wide(u128::from(s) * u128::from(sb));
        acc.cross.add_wide(u128::from(a) * u128::from(b));
    }

    #[inline(always)]
    fn acc_scaled(acc: &mut Ext2Acc, x: Self, k: i64) {
        Fp64::acc_scaled(&mut acc.one, x.c0, k);
        Fp64::acc_scaled(&mut acc.u, x.c1, k);
    }

    #[inline(always)]
    fn acc_merge(acc: &mut Ext2Acc, other: Ext2Acc) {
        Fp64::acc_merge(&mut acc.one, other.one);
        Fp64::acc_merge(&mut acc.prod0, other.prod0);
        Fp64::acc_merge(&mut acc.two, other.two);
        Fp64::acc_merge(&mut acc.u, other.u);
        Fp64::acc_merge(&mut acc.cross, other.cross);
    }

    #[inline]
    fn acc_value(acc: Ext2Acc) -> Self {
        let one = acc.one.value();
        let prod0 = acc.prod0.value();
        let two = acc.two.value();
        let u = acc.u.value();
        let cross = acc.cross.value();
        let cross2 = cross + cross;
        Self::new(
            one + prod0 + two + two - (cross2 + cross),
            u - prod0 - two + cross2,
        )
    }

    #[inline(always)]
    fn to_limbs(self) -> [u32; 4] {
        let [a, b, _, _] = self.c0.to_limbs();
        let [c, d, _, _] = self.c1.to_limbs();
        [a, b, c, d]
    }

    #[inline(always)]
    fn from_limb_sums(sums: [u64; 4]) -> Self {
        Self::new(
            Fp64::from_limb_sums([sums[0], sums[1], 0, 0]),
            Fp64::from_limb_sums([sums[2], sums[3], 0, 0]),
        )
    }

    /// Each coordinate of `x + r (y - x)` is a base element plus a sum of
    /// two products. Accumulate all three in 128 bits and reduce once:
    /// `c0 = x0 + r0 d0 + 2 r1 d1` and `c1 = x1 + r0 d1 + r1 d0`.
    #[inline(always)]
    fn fold_pair(x: Self, y: Self, r: Self) -> Self {
        let d = y - x;
        let r1_twice = r.c1 + r.c1;
        let fused_dot = |base: Fp64, a: Fp64, b: Fp64, c: Fp64, e: Fp64| {
            // base + a*b <= (p - 1) * p < 2^128, so no overflow here.
            let p = u128::from(a.value()) * u128::from(b.value()) + u128::from(base.value());
            let q = u128::from(c.value()) * u128::from(e.value());
            let (s, carry) = p.overflowing_add(q);
            // If carry, p + q - 2^128 < 2^128 - 239 * 2^64, so (s >> 64) + 59
            // cannot overflow u64, and 59 * 2^64 = 2^128 (mod p).
            let s_hi = (s >> 64) as u64 + if carry { 59 } else { 0 };
            Fp64::reduce_u128((s as u64) as u128 | (u128::from(s_hi) << 64))
        };
        Self::new(
            fused_dot(x.c0, r.c0, d.c0, r1_twice, d.c1),
            fused_dot(x.c1, r.c0, d.c1, r.c1, d.c0),
        )
    }
}

/// An unreduced `Ext2` sum of products: the value is
/// `one + prod0 + 2 two - 3 cross + (u - prod0 - two + 2 cross) u`.
/// Karatsuba products add `a0 b0` to `prod0`, `a1 b1` to `two`, and
/// `(a0 + a1)(b0 + b1)` to `u`. Squares add `(a + b)(a + 2 b)` to `one` and
/// `a b` to `cross`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Ext2Acc {
    /// Direct terms of the coordinate of 1 (squares, scaled sums, IFMA flushes).
    pub one: Fp64Acc,
    /// `a0 b0` terms of Karatsuba products.
    pub prod0: Fp64Acc,
    /// `a1 b1` terms of Karatsuba products (weight `2 - u`).
    pub two: Fp64Acc,
    /// Terms of the coordinate of `u` (including Karatsuba `(a0 + a1)(b0 + b1)`).
    pub u: Fp64Acc,
    /// Cross terms `a b` of squares.
    pub cross: Fp64Acc,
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

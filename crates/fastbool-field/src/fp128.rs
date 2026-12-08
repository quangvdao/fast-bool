//! `Fp128`: integers modulo `p = 2^128 - 1780711455` (`C = 0x6A23801F`).
//!
//! Ported from jolt-field's portable `Fp128<P>` (crates/jolt-field/src/
//! solinas/fp128.rs and fp128/add_sub.rs at a16z/jolt rev 1976ced), which is
//! dual licensed MIT OR Apache-2.0, "Copyright (c) a16z. Copyright (c)
//! Microsoft Corporation." per the Jolt license files. The port keeps the
//! portable Rust paths only, fixes the offset to `C = 1780711455` (the field
//! jolt-field and Akita call `Prime128Offset6A23801F`), and drops the
//! assembly kernels, accumulators and encodings.
//!
//! Reduction is Solinas style with no Montgomery form: a 256-bit product is
//! folded twice through `2^128 = C (mod p)` and canonicalized with one
//! conditional add. `C < 2^32` keeps every fold term inside two limbs.
use crate::{assign_ops, ExtensionField, Field, PrimeField};
use std::ops::{Add, Mul, Neg, Sub};

/// `2^128 - p`.
const C: u64 = 0x6A23_801F;
/// The modulus `2^128 - 1780711455`.
pub const MODULUS: u128 = 0u128.wrapping_sub(C as u128);

const _: () = assert!(C == 1_780_711_455);
const _: () = assert!((C as u128) * (C as u128 + 1) < MODULUS);

/// An element of `Z / (2^128 - 1780711455)`, stored canonically as
/// little-endian limbs `[lo, hi]`.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Fp128([u64; 2]);

#[inline(always)]
const fn split(x: u128) -> [u64; 2] {
    [x as u64, (x >> 64) as u64]
}

#[inline(always)]
const fn join(x: [u64; 2]) -> u128 {
    x[0] as u128 | (x[1] as u128) << 64
}

#[inline(always)]
fn mul64_wide(a: u64, b: u64) -> (u64, u64) {
    let product = u128::from(a) * u128::from(b);
    (product as u64, (product >> 64) as u64)
}

impl Fp128 {
    /// The element with canonical value `x`, or `None` when `x >= p`.
    pub const fn new(x: u128) -> Option<Self> {
        if x < MODULUS {
            Some(Self(split(x)))
        } else {
            None
        }
    }

    /// The canonical representative in `[0, p)`.
    pub const fn value(self) -> u128 {
        join(self.0)
    }

    /// Reduce `[t0, t1] + t2 * 2^128` into `[0, p)` when `C * t2 < 2^64`
    /// (holds for every `t2 <= 2^33`).
    #[inline(always)]
    fn fold2_small(t0: u64, t1: u64, t2: u64) -> [u64; 2] {
        debug_assert!(u128::from(C) * u128::from(t2) < (1u128 << 64));
        let ct2 = C.wrapping_mul(t2);
        let (s0, c0) = t0.overflowing_add(ct2);
        let (s1, overflow) = t1.overflowing_add(u64::from(c0));
        let (r0, c2) = s0.overflowing_add(C);
        let (r1, carry) = s1.overflowing_add(u64::from(c2));
        if overflow | carry { [r0, r1] } else { [s0, s1] }
    }

    /// Reduce a 256-bit value `[r0, r1, r2, r3]`.
    ///
    /// First fold: `t = [r0, r1] + C * [r2, r3] < (C + 1) * 2^128`, so the
    /// third limb `t2` is at most `C` and `C * t2 < 2^62 < 2^64`.
    #[inline(always)]
    fn reduce_4(r0: u64, r1: u64, r2: u64, r3: u64) -> [u64; 2] {
        let (cr2_lo, cr2_hi) = mul64_wide(C, r2);
        let (cr3_lo, cr3_hi) = mul64_wide(C, r3);

        let t0_sum = u128::from(r0) + u128::from(cr2_lo);
        let t0 = t0_sum as u64;
        let carry = (t0_sum >> 64) as u64;

        let t1_sum = u128::from(r1) + u128::from(cr2_hi) + u128::from(cr3_lo) + u128::from(carry);
        let t1 = t1_sum as u64;

        let t2_sum = u128::from(cr3_hi) + (t1_sum >> 64);
        debug_assert_eq!(t2_sum >> 64, 0);

        Self::fold2_small(t0, t1, t2_sum as u64)
    }

    /// Reduce `[x0, x1] + [r0, r1, r2, r3]` into `[0, p)`.
    ///
    /// First fold gives `t < (C + 2) * 2^128`, so `t2 <= C + 1` and
    /// `C * t2 < 2^62 < 2^64`.
    #[inline(always)]
    fn reduce_4_add(x: [u64; 2], r: [u64; 4]) -> [u64; 2] {
        let (cr2_lo, cr2_hi) = mul64_wide(C, r[2]);
        let (cr3_lo, cr3_hi) = mul64_wide(C, r[3]);

        let t0_sum = u128::from(x[0]) + u128::from(r[0]) + u128::from(cr2_lo);
        let t0 = t0_sum as u64;
        let carry = (t0_sum >> 64) as u64;

        let t1_sum = u128::from(x[1])
            + u128::from(r[1])
            + u128::from(cr2_hi)
            + u128::from(cr3_lo)
            + u128::from(carry);
        let t1 = t1_sum as u64;

        let t2_sum = u128::from(cr3_hi) + (t1_sum >> 64);
        debug_assert_eq!(t2_sum >> 64, 0);

        Self::fold2_small(t0, t1, t2_sum as u64)
    }

    /// 128-bit square -> 256-bit product with three 64x64 multiplies.
    #[inline(always)]
    fn square_wide(a: [u64; 2]) -> [u64; 4] {
        let p00 = u128::from(a[0]) * u128::from(a[0]);
        let p01 = u128::from(a[0]) * u128::from(a[1]);
        let p11 = u128::from(a[1]) * u128::from(a[1]);
        let cross_lo = (p01 as u64) << 1;
        let cross_mid = (p01 >> 63) as u64;
        let cross_hi = (p01 >> 127) as u64;
        let row1 = u128::from((p00 >> 64) as u64) + u128::from(cross_lo);
        let row2 = u128::from(cross_mid) + u128::from(p11 as u64) + (row1 >> 64);
        let row3 = u128::from((p11 >> 64) as u64) + u128::from(cross_hi) + (row2 >> 64);
        debug_assert_eq!(row3 >> 64, 0);
        [p00 as u64, row1 as u64, row2 as u64, row3 as u64]
    }

    /// Schoolbook 128 x 128 -> 256-bit product, with no reduction.
    #[inline(always)]
    fn mul_wide(a: [u64; 2], b: [u64; 2]) -> [u64; 4] {
        let (p00_lo, p00_hi) = mul64_wide(a[0], b[0]);
        let (p01_lo, p01_hi) = mul64_wide(a[0], b[1]);
        let (p10_lo, p10_hi) = mul64_wide(a[1], b[0]);
        let (p11_lo, p11_hi) = mul64_wide(a[1], b[1]);

        let row1 = u128::from(p00_hi) + u128::from(p01_lo) + u128::from(p10_lo);
        let row2 = u128::from(p01_hi) + u128::from(p10_hi) + u128::from(p11_lo) + (row1 >> 64);
        let row3 = u128::from(p11_hi) + (row2 >> 64);
        debug_assert_eq!(row3 >> 64, 0);

        [p00_lo, row1 as u64, row2 as u64, row3 as u64]
    }

    /// Reduce any 128-bit integer modulo `p`.
    #[inline]
    pub fn reduce_u128(x: u128) -> Self {
        let (r, carry) = x.overflowing_add(u128::from(C));
        Self(split(if carry { r } else { x }))
    }
}

impl Add for Fp128 {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        let (a, b) = (self.0, rhs.0);
        let (s0, c0) = a[0].overflowing_add(b[0]);
        let (s1a, c1a) = a[1].overflowing_add(b[1]);
        let (s1, c1b) = s1a.overflowing_add(u64::from(c0));
        let overflow = c1a | c1b;
        let (r0, c2) = s0.overflowing_add(C);
        let (r1, carry) = s1.overflowing_add(u64::from(c2));
        Self(if overflow | carry { [r0, r1] } else { [s0, s1] })
    }
}

impl Sub for Fp128 {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        let (diff, borrow) = join(self.0).overflowing_sub(join(rhs.0));
        let adj = if borrow { u128::from(C) } else { 0 };
        Self(split(diff.wrapping_sub(adj)))
    }
}

impl Neg for Fp128 {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self::ZERO - self
    }
}

impl Mul for Fp128 {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        let [r0, r1, r2, r3] = Self::mul_wide(self.0, rhs.0);
        Self(Self::reduce_4(r0, r1, r2, r3))
    }
}

assign_ops!(Fp128);

impl Field for Fp128 {
    const ZERO: Self = Self([0, 0]);
    const ONE: Self = Self([1, 0]);
    const ENCODED_BYTES: usize = 16;

    #[inline]
    fn from_u64(x: u64) -> Self {
        Self([x, 0])
    }

    fn inverse(self) -> Option<Self> {
        if self.is_zero() {
            None
        } else {
            Some(self.pow(MODULUS - 2))
        }
    }

    fn encode(self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.value().to_le_bytes());
    }

    type Wide = Fp128Wide;
    type Acc = Fp128Acc;

    #[inline(always)]
    fn wide_add(wide: &mut Fp128Wide, x: Self) {
        let (s, carry) = wide.lo.overflowing_add(x.value());
        wide.lo = s;
        wide.carries += u64::from(carry);
    }

    #[inline(always)]
    fn wide_value(wide: Fp128Wide) -> Self {
        // carries * 2^128 = carries * C (mod p).
        Self::reduce_u128(wide.lo) + Self::reduce_u128(u128::from(wide.carries) * u128::from(C))
    }

    #[inline(always)]
    fn sum4(a: Self, b: Self, c: Self, d: Self) -> Self {
        let (s01, c01) = join(a.0).overflowing_add(join(b.0));
        let (s23, c23) = join(c.0).overflowing_add(join(d.0));
        let (s, c4) = s01.overflowing_add(s23);
        let carry = u64::from(c01) + u64::from(c23) + u64::from(c4);
        Self(Self::fold2_small(s as u64, (s >> 64) as u64, carry))
    }

    #[inline(always)]
    fn sum2_sub2(a: Self, b: Self, c: Self, d: Self) -> Self {
        let (s01, c01) = join(a.0).overflowing_add(join(b.0));
        let (s23, c23) = (MODULUS - join(c.0)).overflowing_add(MODULUS - join(d.0));
        let (s, c4) = s01.overflowing_add(s23);
        let carry = u64::from(c01) + u64::from(c23) + u64::from(c4);
        Self(Self::fold2_small(s as u64, (s >> 64) as u64, carry))
    }

    #[inline]
    fn square(self) -> Self {
        let [r0, r1, r2, r3] = Self::square_wide(self.0);
        Self(Self::reduce_4(r0, r1, r2, r3))
    }

    #[inline(always)]
    fn acc_product(acc: &mut Fp128Acc, a: Self, b: Self) {
        acc.add(Self::mul_wide(a.0, b.0));
    }

    #[inline(always)]
    fn acc_square(acc: &mut Fp128Acc, a: Self) {
        acc.add(Self::square_wide(a.0));
    }

    #[inline(always)]
    fn acc_scaled(acc: &mut Fp128Acc, a: Self, k: i64) {
        let a = if k < 0 { -a } else { a };
        let m = u128::from(k.unsigned_abs());
        let p0 = u128::from(a.0[0]) * m;
        let p1 = u128::from(a.0[1]) * m + (p0 >> 64);
        acc.add([p0 as u64, p1 as u64, (p1 >> 64) as u64, 0]);
    }

    #[inline(always)]
    fn acc_merge(acc: &mut Fp128Acc, other: Fp128Acc) {
        let (lo, c0) = acc.lo.overflowing_add(other.lo);
        acc.lo = lo;
        acc.lo_carries += other.lo_carries + u64::from(c0);
        let (hi, c1) = acc.hi.overflowing_add(other.hi);
        acc.hi = hi;
        acc.hi_carries += other.hi_carries + u64::from(c1);
    }

    #[inline]
    fn acc_value(acc: Fp128Acc) -> Self {
        // Total = lo + (hi + lo_carries) * 2^128 + hi_carries * 2^256.
        let (hi, c) = acc.hi.overflowing_add(u128::from(acc.lo_carries));
        let top = acc.hi_carries + u64::from(c);
        let [r0, r1] = split(acc.lo);
        let [r2, r3] = split(hi);
        let low = Self(Self::reduce_4(r0, r1, r2, r3));
        // top * 2^256 = top * C^2 (mod p).
        let c2 = Self::from_u64(C) * Self::from_u64(C);
        low + Self::from_u64(top) * c2
    }

    #[inline(always)]
    fn to_limbs(self) -> [u32; 4] {
        let [lo, hi] = self.0;
        [lo as u32, (lo >> 32) as u32, hi as u32, (hi >> 32) as u32]
    }

    #[inline(always)]
    fn from_limb_sums(sums: [u64; 4]) -> Self {
        // Each half is below 2^97; the total is below 2^162.
        let low = u128::from(sums[0]) + (u128::from(sums[1]) << 32);
        let high = u128::from(sums[2]) + (u128::from(sums[3]) << 32);
        let t = (low >> 64) + high;
        Self(Self::reduce_4(low as u64, t as u64, (t >> 64) as u64, 0))
    }

    #[inline(always)]
    fn fold_pair(x: Self, y: Self, r: Self) -> Self {
        let d = y - x;
        Self(Self::reduce_4_add(x.0, Self::mul_wide(r.0, d.0)))
    }
}

/// An unreduced sum of `Fp128` elements: `lo + 2^128 carries`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Fp128Wide {
    /// The sum modulo `2^128`.
    pub lo: u128,
    /// The number of wraps.
    pub carries: u64,
}

/// An unreduced sum of 256-bit products:
/// `lo + (hi + lo_carries) * 2^128 + hi_carries * 2^256`.
///
/// Keeping the low and high 128-bit halves independent avoids a 256-bit carry
/// chain (which triggers NZCV save/restore on AArch64) and exposes ILP.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Fp128Acc {
    /// Sum of the low 128-bit halves modulo `2^128`.
    pub lo: u128,
    /// Sum of the high 128-bit halves modulo `2^128`.
    pub hi: u128,
    /// Carries out of `lo` (weight `2^128`).
    pub lo_carries: u64,
    /// Carries out of `hi` (weight `2^256`).
    pub hi_carries: u64,
}

impl Fp128Acc {
    #[inline(always)]
    fn add(&mut self, x: [u64; 4]) {
        let (lo, c0) = self.lo.overflowing_add(join([x[0], x[1]]));
        self.lo = lo;
        self.lo_carries += u64::from(c0);
        let (hi, c1) = self.hi.overflowing_add(join([x[2], x[3]]));
        self.hi = hi;
        self.hi_carries += u64::from(c1);
    }
}

impl PrimeField for Fp128 {
    const MODULUS: u128 = MODULUS;
    const BYTES: usize = 16;

    fn to_canonical_u128(self) -> u128 {
        self.value()
    }

    fn from_u128(x: u128) -> Self {
        Self::reduce_u128(x)
    }

    fn from_canonical_le_bytes(bytes: &[u8]) -> Option<Self> {
        Self::new(u128::from_le_bytes(bytes.try_into().ok()?))
    }
}

/// Challenges for `Fp128` live in the base field.
impl ExtensionField<Fp128> for Fp128 {
    const DEGREE: usize = 1;

    #[inline]
    fn mul_base(self, x: Fp128) -> Self {
        self * x
    }

    fn from_base_coeffs(coeffs: &[Fp128]) -> Self {
        coeffs[0]
    }
}

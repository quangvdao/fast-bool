//! x86-64 AVX-512 IFMA (`vpmadd52`) vectorized field kernels for [`Ext2`] and
//! [`Fp128`].
//!
//! Processes 8 field elements in parallel per ZMM register using 52-bit limb
//! representations (`Ext2`: two 52-bit limbs per `Fp64` coordinate; `Fp128`:
//! three 52-bit limbs), with lazy unreduced accumulation across 1024-element
//! blocks. Shared by both FastBool (`fold`, `defect_coefficients`,
//! `fold_defect`, `weighted_defect_coefficients`) and Baseline
//! (`eq_weighted_q2_blocks`, `fold_eq_weighted_q2_blocks`,
//! `eq_weighted_defect`, `fold_eq_weighted_defect`, `fold`, and split-table
//! pair-round kernels).
use crate::par;
use fastbool_field::{Ext2, Ext2Acc, Field, Fp128, Fp128Acc, Fp64, Fp64Acc};
use std::any::TypeId;
use std::arch::x86_64::*;
use std::sync::OnceLock;

/// Whether this CPU supports AVX-512 IFMA in addition to the AVX-512 baseline.
pub fn available() -> bool {
    static AVAILABLE: OnceLock<bool> = OnceLock::new();
    *AVAILABLE.get_or_init(|| {
        crate::avx512::available() && std::arch::is_x86_feature_detected!("avx512ifma")
    })
}

/// Whether the current backend is `Avx512`, IFMA is available, and `E` is
/// `Ext2` or `Fp128`.
#[inline]
pub fn enabled_for<E: Field>() -> bool {
    crate::dispatch::backend() == crate::Backend::Avx512
        && available()
        && (TypeId::of::<E>() == TypeId::of::<Ext2>()
            || TypeId::of::<E>() == TypeId::of::<Fp128>())
}

// ============================================================================
// Common ZMM load/store deinterleave helpers for 16-byte elements (8 per pair)
// ============================================================================

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512ifma")]
#[inline]
unsafe fn load8_pairs(ptr: *const u64) -> (__m512i, __m512i) {
    let ev = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
    let od = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);
    // SAFETY: caller ensures `ptr` addresses 16 readable `u64`s (8 16-byte elements).
    let (a, b) = unsafe {
        (
            _mm512_loadu_si512(ptr.cast()),
            _mm512_loadu_si512(ptr.add(8).cast()),
        )
    };
    (
        _mm512_permutex2var_epi64(a, ev, b),
        _mm512_permutex2var_epi64(a, od, b),
    )
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512ifma")]
#[inline]
unsafe fn store8_pairs(ptr: *mut u64, c0: __m512i, c1: __m512i) {
    let il0 = _mm512_setr_epi64(0, 8, 1, 9, 2, 10, 3, 11);
    let il1 = _mm512_setr_epi64(4, 12, 5, 13, 6, 14, 7, 15);
    // SAFETY: caller ensures `ptr` addresses 16 writable `u64`s (8 16-byte elements).
    unsafe {
        _mm512_storeu_si512(ptr.cast(), _mm512_permutex2var_epi64(c0, il0, c1));
        _mm512_storeu_si512(ptr.add(8).cast(), _mm512_permutex2var_epi64(c0, il1, c1));
    }
}

/// Gather 8 16-byte elements from a 256-entry L1D-resident table.
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512ifma")]
#[inline]
unsafe fn gather8_raw(table: *const u64, ids: [usize; 8]) -> (__m512i, __m512i) {
    // SAFETY: `ids[j] < 256`, and `table` points to 256 16-byte elements (512 `u64`s).
    unsafe {
        let e0 = _mm_loadu_si128(table.add(2 * ids[0]).cast());
        let e1 = _mm_loadu_si128(table.add(2 * ids[1]).cast());
        let e2 = _mm_loadu_si128(table.add(2 * ids[2]).cast());
        let e3 = _mm_loadu_si128(table.add(2 * ids[3]).cast());
        let e4 = _mm_loadu_si128(table.add(2 * ids[4]).cast());
        let e5 = _mm_loadu_si128(table.add(2 * ids[5]).cast());
        let e6 = _mm_loadu_si128(table.add(2 * ids[6]).cast());
        let e7 = _mm_loadu_si128(table.add(2 * ids[7]).cast());
        let y01 = _mm256_inserti128_si256(_mm256_castsi128_si256(e0), e1, 1);
        let y23 = _mm256_inserti128_si256(_mm256_castsi128_si256(e2), e3, 1);
        let y45 = _mm256_inserti128_si256(_mm256_castsi128_si256(e4), e5, 1);
        let y67 = _mm256_inserti128_si256(_mm256_castsi128_si256(e6), e7, 1);
        (
            _mm512_inserti64x4(_mm512_castsi256_si512(y01), y23, 1),
            _mm512_inserti64x4(_mm512_castsi256_si512(y45), y67, 1),
        )
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512ifma")]
#[inline]
unsafe fn gather8_table(table: *const u64, ids: [usize; 8]) -> (__m512i, __m512i) {
    let ev = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
    let od = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);
    let (z03, z47) = gather8_raw(table, ids);
    (
        _mm512_permutex2var_epi64(z03, ev, z47),
        _mm512_permutex2var_epi64(z03, od, z47),
    )
}

// ============================================================================
// Fp64 / Ext2 8-wide IFMA primitives
// ============================================================================

const MASK52_I64: i64 = 0x000F_FFFF_FFFF_FFFFu64 as i64;
const P64_I64: i64 = 0u64.wrapping_sub(59) as i64;

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512ifma")]
#[inline]
unsafe fn add_fp64(a: __m512i, b: __m512i) -> __m512i {
    let c59 = _mm512_set1_epi64(59);
    let p64 = _mm512_set1_epi64(P64_I64);
    let s = _mm512_add_epi64(a, b);
    let carry = _mm512_cmplt_epu64_mask(s, a);
    let ge_p = _mm512_cmpge_epu64_mask(s, p64);
    _mm512_mask_add_epi64(s, carry | ge_p, s, c59)
}

/// Unreduced `Fp64` sum in `[0, 2^64)`, valid whenever at least one operand is `< p`.
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512ifma")]
#[inline]
unsafe fn add_fp64_unreduced(a: __m512i, b: __m512i) -> __m512i {
    let c59 = _mm512_set1_epi64(59);
    let s = _mm512_add_epi64(a, b);
    let carry = _mm512_cmplt_epu64_mask(s, a);
    _mm512_mask_add_epi64(s, carry, s, c59)
}

/// Sum four canonical `Fp64` lanes into one canonical `Fp64` lane with a single
/// final canonicalization instead of three.
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512ifma")]
#[inline]
unsafe fn sum4_fp64(a: __m512i, b: __m512i, c: __m512i, d: __m512i) -> __m512i {
    let c59 = _mm512_set1_epi64(59);
    let p64 = _mm512_set1_epi64(P64_I64);
    let s0 = add_fp64_unreduced(a, b);
    let s1 = add_fp64_unreduced(s0, c);
    let s2 = add_fp64_unreduced(s1, d);
    let ge_p = _mm512_cmpge_epu64_mask(s2, p64);
    _mm512_mask_add_epi64(s2, ge_p, s2, c59)
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512ifma")]
#[inline]
unsafe fn sub_fp64(a: __m512i, b: __m512i) -> __m512i {
    let c59 = _mm512_set1_epi64(59);
    let d = _mm512_sub_epi64(a, b);
    let borrow = _mm512_cmplt_epu64_mask(a, b);
    _mm512_mask_sub_epi64(d, borrow, d, c59)
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512ifma")]
#[inline]
unsafe fn reduce_fp64_limbs(p0: __m512i, p1: __m512i, p2: __m512i) -> __m512i {
    // Valid when p0 < 2^60, p1 < 2^57, p2 < 2^30 (holds for 1..4 products + base),
    // so q1 < 2^58, hi64 = q1 >> 12 < 2^46, and hi64 * 59 < 2^52 fits madd52lo.
    let mask52 = _mm512_set1_epi64(MASK52_I64);
    let c_shl40 = _mm512_set1_epi64((59u64 << 40) as i64);
    let c59 = _mm512_set1_epi64(59);
    let p64 = _mm512_set1_epi64(P64_I64);
    let zero = _mm512_setzero_si512();
    let q0 = _mm512_madd52lo_epu64(p0, p2, c_shl40);
    let q1 = _mm512_madd52hi_epu64(p1, p2, c_shl40);
    let q1 = _mm512_add_epi64(q1, _mm512_srli_epi64(q0, 52));
    let lo64 = _mm512_or_si512(_mm512_and_si512(q0, mask52), _mm512_slli_epi64(q1, 52));
    let hi64 = _mm512_srli_epi64(q1, 12);
    debug_assert_eq!(
        _mm512_cmpge_epu64_mask(hi64, _mm512_set1_epi64(1i64 << 46)),
        0,
        "reduce_fp64_limbs overflow: hi64 >= 2^46"
    );
    // hi64 < 2^46 -> hi64 * 59 < 2^52 -> madd52lo is exact.
    let fold = _mm512_madd52lo_epu64(zero, hi64, c59);
    let sum = _mm512_add_epi64(lo64, fold);
    let carry = _mm512_cmplt_epu64_mask(sum, lo64);
    let ge_p = _mm512_cmpge_epu64_mask(sum, p64);
    _mm512_mask_add_epi64(sum, carry | ge_p, sum, c59)
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512ifma")]
#[inline]
unsafe fn mul_fp64_acc(
    mut p0: __m512i,
    mut p1: __m512i,
    mut p2: __m512i,
    a0: __m512i,
    a1: __m512i,
    b0: __m512i,
    b1: __m512i,
) -> (__m512i, __m512i, __m512i) {
    p0 = _mm512_madd52lo_epu64(p0, a0, b0);
    p1 = _mm512_madd52hi_epu64(p1, a0, b0);
    p1 = _mm512_madd52lo_epu64(p1, a0, b1);
    p1 = _mm512_madd52lo_epu64(p1, a1, b0);
    p2 = _mm512_madd52hi_epu64(p2, a0, b1);
    p2 = _mm512_madd52hi_epu64(p2, a1, b0);
    p2 = _mm512_madd52lo_epu64(p2, a1, b1);
    (p0, p1, p2)
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512ifma")]
#[inline]
unsafe fn mul_fp64(a: __m512i, b: __m512i) -> __m512i {
    let mask52 = _mm512_set1_epi64(MASK52_I64);
    let zero = _mm512_setzero_si512();
    let a0 = _mm512_and_si512(a, mask52);
    let a1 = _mm512_srli_epi64(a, 52);
    let b0 = _mm512_and_si512(b, mask52);
    let b1 = _mm512_srli_epi64(b, 52);
    let (p0, p1, p2) = mul_fp64_acc(zero, zero, zero, a0, a1, b0, b1);
    reduce_fp64_limbs(p0, p1, p2)
}

/// 8 canonical `Ext2` squares: `(a + b u)^2 = (a + b)(a + 2b) - 3ab + (2ab) u`.
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512ifma")]
#[inline]
unsafe fn square8_ext2(a: __m512i, b: __m512i) -> (__m512i, __m512i) {
    let ab = mul_fp64(a, b);
    let ab2 = add_fp64(ab, ab);
    let ab3 = add_fp64(ab2, ab);
    let apb = add_fp64_unreduced(a, b);
    let ap2b = add_fp64_unreduced(apb, b);
    let prod = mul_fp64(apb, ap2b);
    (sub_fp64(prod, ab3), ab2)
}

/// 8 `Ext2` squares returning `(s0, s1, s0 + s1)` directly for Karatsuba
/// [`Ext2ProdAcc::add_product_with_sum`]: `s0 + s1 = prod - ab` executes in
/// parallel with `s0 = prod - 3*ab` without waiting for `s0`.
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512ifma")]
#[inline]
unsafe fn square8_ext2_with_sum(a: __m512i, b: __m512i) -> (__m512i, __m512i, __m512i) {
    let ab = mul_fp64(a, b);
    let ab2 = add_fp64(ab, ab);
    let ab3 = add_fp64(ab2, ab);
    let apb = add_fp64_unreduced(a, b);
    let ap2b = add_fp64_unreduced(apb, b);
    let prod = mul_fp64(apb, ap2b);
    (sub_fp64(prod, ab3), ab2, sub_fp64(prod, ab))
}

/// 8 canonical `Ext2` products.
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512ifma")]
#[inline]
unsafe fn mul8_ext2(a0: __m512i, a1: __m512i, b0: __m512i, b1: __m512i) -> (__m512i, __m512i) {
    let mask52 = _mm512_set1_epi64(MASK52_I64);
    let zero = _mm512_setzero_si512();
    let a1_2 = add_fp64(a1, a1);
    let a0_l = _mm512_and_si512(a0, mask52);
    let a0_h = _mm512_srli_epi64(a0, 52);
    let a1_l = _mm512_and_si512(a1, mask52);
    let a1_h = _mm512_srli_epi64(a1, 52);
    let a12_l = _mm512_and_si512(a1_2, mask52);
    let a12_h = _mm512_srli_epi64(a1_2, 52);
    let b0_l = _mm512_and_si512(b0, mask52);
    let b0_h = _mm512_srli_epi64(b0, 52);
    let b1_l = _mm512_and_si512(b1, mask52);
    let b1_h = _mm512_srli_epi64(b1, 52);

    let (p0, p1, p2) = mul_fp64_acc(zero, zero, zero, a0_l, a0_h, b0_l, b0_h);
    let (p0, p1, p2) = mul_fp64_acc(p0, p1, p2, a12_l, a12_h, b1_l, b1_h);
    let out0 = reduce_fp64_limbs(p0, p1, p2);

    let (q0, q1, q2) = mul_fp64_acc(zero, zero, zero, a0_l, a0_h, b1_l, b1_h);
    let (q0, q1, q2) = mul_fp64_acc(q0, q1, q2, a1_l, a1_h, b0_l, b0_h);
    let out1 = reduce_fp64_limbs(q0, q1, q2);
    (out0, out1)
}

#[derive(Clone, Copy)]
struct Ext2FoldConsts {
    r0_l: __m512i,
    r0_h: __m512i,
    r1_l: __m512i,
    r1_h: __m512i,
}

impl Ext2FoldConsts {
    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512ifma")]
    #[inline]
    unsafe fn new(r: Ext2) -> Self {
        let mask52 = 0x000F_FFFF_FFFF_FFFFu64;
        let r0 = r.c0.value();
        let r1 = r.c1.value();
        Self {
            r0_l: _mm512_set1_epi64((r0 & mask52) as i64),
            r0_h: _mm512_set1_epi64((r0 >> 52) as i64),
            r1_l: _mm512_set1_epi64((r1 & mask52) as i64),
            r1_h: _mm512_set1_epi64((r1 >> 52) as i64),
        }
    }
}

/// 8-lane `Ext2` fold `x + r * (y - x)` with pre-split challenge limbs `rc`.
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512ifma")]
#[inline]
unsafe fn fold8_ext2(
    x0: __m512i,
    x1: __m512i,
    y0: __m512i,
    y1: __m512i,
    rc: &Ext2FoldConsts,
) -> (__m512i, __m512i) {
    let mask52 = _mm512_set1_epi64(MASK52_I64);
    let zero = _mm512_setzero_si512();
    let d0 = sub_fp64(y0, x0);
    let d1 = sub_fp64(y1, x1);
    let d0_l = _mm512_and_si512(d0, mask52);
    let d0_h = _mm512_srli_epi64(d0, 52);
    let d1_l = _mm512_and_si512(d1, mask52);
    let d1_h = _mm512_srli_epi64(d1, 52);

    let (p0, p1, p2) = mul_fp64_acc(
        _mm512_and_si512(x0, mask52),
        _mm512_srli_epi64(x0, 52),
        zero,
        rc.r0_l,
        rc.r0_h,
        d0_l,
        d0_h,
    );
    let (a0, a1, a2) = mul_fp64_acc(zero, zero, zero, rc.r1_l, rc.r1_h, d1_l, d1_h);
    let p0 = _mm512_add_epi64(p0, _mm512_slli_epi64(a0, 1));
    let p1 = _mm512_add_epi64(p1, _mm512_slli_epi64(a1, 1));
    let p2 = _mm512_add_epi64(p2, _mm512_slli_epi64(a2, 1));
    let out0 = reduce_fp64_limbs(p0, p1, p2);

    let (q0, q1, q2) = mul_fp64_acc(
        _mm512_and_si512(x1, mask52),
        _mm512_srli_epi64(x1, 52),
        zero,
        rc.r0_l,
        rc.r0_h,
        d1_l,
        d1_h,
    );
    let (q0, q1, q2) = mul_fp64_acc(q0, q1, q2, rc.r1_l, rc.r1_h, d0_l, d0_h);
    let out1 = reduce_fp64_limbs(q0, q1, q2);
    (out0, out1)
}

/// Unreduced 8-lane `Fp64` accumulator in 52-bit limbs. Safe for up to 128
/// `add_double_prod` (256 products) per lane before flushing into `Fp64Acc`.
struct Fp64IfmaAcc {
    p0: __m512i,
    p1: __m512i,
    p2: __m512i,
}

impl Fp64IfmaAcc {
    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512ifma")]
    #[inline]
    unsafe fn zero() -> Self {
        let z = _mm512_setzero_si512();
        Self { p0: z, p1: z, p2: z }
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512ifma")]
    #[inline]
    unsafe fn add_prod(&mut self, a0: __m512i, a1: __m512i, b0: __m512i, b1: __m512i) {
        let (p0, p1, p2) = mul_fp64_acc(self.p0, self.p1, self.p2, a0, a1, b0, b1);
        self.p0 = p0;
        self.p1 = p1;
        self.p2 = p2;
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512ifma")]
    #[cold]
    #[inline(never)]
    unsafe fn flush_into(&mut self, dst: &mut Fp64Acc) {
        let mut a0 = [0u64; 8];
        let mut a1 = [0u64; 8];
        let mut a2 = [0u64; 8];
        // SAFETY: local arrays hold 8 `u64`s (64 bytes).
        unsafe {
            _mm512_storeu_si512(a0.as_mut_ptr().cast(), self.p0);
            _mm512_storeu_si512(a1.as_mut_ptr().cast(), self.p1);
            _mm512_storeu_si512(a2.as_mut_ptr().cast(), self.p2);
        }
        const C_SHL40: u128 = 59u128 << 40;
        for lane in 0..8 {
            // a0 < 2^62, a1 < 2^63 -> a0 + (a1 << 52) < 2^116 < 2^128.
            dst.add_wide(u128::from(a0[lane]) + (u128::from(a1[lane]) << 52));
            // 2^104 = 59 * 2^40 (mod p); a2 < 2^38 -> product < 2^84 < 2^128.
            dst.add_wide(u128::from(a2[lane]) * C_SHL40);
        }
        let z = _mm512_setzero_si512();
        self.p0 = z;
        self.p1 = z;
        self.p2 = z;
    }
}

/// Unreduced 8-lane `Ext2` Karatsuba product accumulator (3 `Fp64` products =
/// 21 IFMAs per product instead of 28; combines once per 1,024-element flush).
/// Flush every <= 256 calls to `add_product`.
struct Ext2ProdAcc {
    c00: Fp64IfmaAcc,
    c11: Fp64IfmaAcc,
    cs: Fp64IfmaAcc,
}

impl Ext2ProdAcc {
    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512ifma")]
    #[inline]
    unsafe fn zero() -> Self {
        Self {
            c00: Fp64IfmaAcc::zero(),
            c11: Fp64IfmaAcc::zero(),
            cs: Fp64IfmaAcc::zero(),
        }
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512ifma")]
    #[inline]
    unsafe fn add_product(&mut self, w0: __m512i, w1: __m512i, s0: __m512i, s1: __m512i) {
        let ss = add_fp64_unreduced(s0, s1);
        self.add_product_with_sum(w0, w1, s0, s1, ss);
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512ifma")]
    #[inline]
    unsafe fn add_product_with_sum(
        &mut self,
        w0: __m512i,
        w1: __m512i,
        s0: __m512i,
        s1: __m512i,
        ss: __m512i,
    ) {
        let mask52 = _mm512_set1_epi64(MASK52_I64);
        let ws = add_fp64_unreduced(w0, w1);
        self.c00.add_prod(
            _mm512_and_si512(w0, mask52),
            _mm512_srli_epi64(w0, 52),
            _mm512_and_si512(s0, mask52),
            _mm512_srli_epi64(s0, 52),
        );
        self.c11.add_prod(
            _mm512_and_si512(w1, mask52),
            _mm512_srli_epi64(w1, 52),
            _mm512_and_si512(s1, mask52),
            _mm512_srli_epi64(s1, 52),
        );
        self.cs.add_prod(
            _mm512_and_si512(ws, mask52),
            _mm512_srli_epi64(ws, 52),
            _mm512_and_si512(ss, mask52),
            _mm512_srli_epi64(ss, 52),
        );
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512ifma")]
    #[cold]
    #[inline(never)]
    unsafe fn flush_into(&mut self, dst: &mut Ext2Acc) {
        let mut a00 = Fp64Acc::default();
        let mut a11 = Fp64Acc::default();
        let mut a_s = Fp64Acc::default();
        self.c00.flush_into(&mut a00);
        self.c11.flush_into(&mut a11);
        self.cs.flush_into(&mut a_s);
        let s00 = Fp64::acc_value(a00);
        let s11 = Fp64::acc_value(a11);
        let ss = Fp64::acc_value(a_s);
        let c0 = s00 + s11 + s11;
        let c1 = ss - s00 - s11;
        dst.one.add_wide(u128::from(c0.value()));
        dst.u.add_wide(u128::from(c1.value()));
    }
}

/// Unreduced 8-lane `Ext2` square accumulator (`(a+b)(a+2b)` into `one`, `a*b` into `cross`).
/// Flush every <= 256 calls to `add_square`.
struct Ext2SquareAcc {
    one: Fp64IfmaAcc,
    cross: Fp64IfmaAcc,
}

impl Ext2SquareAcc {
    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512ifma")]
    #[inline]
    unsafe fn zero() -> Self {
        Self {
            one: Fp64IfmaAcc::zero(),
            cross: Fp64IfmaAcc::zero(),
        }
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512ifma")]
    #[inline]
    unsafe fn add_square(&mut self, a: __m512i, b: __m512i) {
        let mask52 = _mm512_set1_epi64(MASK52_I64);
        let s = add_fp64(a, b);
        let sb = add_fp64(s, b);
        self.one.add_prod(
            _mm512_and_si512(s, mask52),
            _mm512_srli_epi64(s, 52),
            _mm512_and_si512(sb, mask52),
            _mm512_srli_epi64(sb, 52),
        );
        self.cross.add_prod(
            _mm512_and_si512(a, mask52),
            _mm512_srli_epi64(a, 52),
            _mm512_and_si512(b, mask52),
            _mm512_srli_epi64(b, 52),
        );
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512ifma")]
    #[cold]
    #[inline(never)]
    unsafe fn flush_into(&mut self, dst: &mut Ext2Acc) {
        self.one.flush_into(&mut dst.one);
        self.cross.flush_into(&mut dst.cross);
    }
}

// ============================================================================
// Fp128 8-wide IFMA primitives
// ============================================================================

const C128_I64: i64 = 0x6A23_801Fi64;
const P128_LO_I64: i64 = 0u64.wrapping_sub(0x6A23_801F) as i64;
const MASK40_I64: i64 = 0x00FF_FFFF_FFFFu64 as i64;
const MASK24_I64: i64 = 0x00FF_FFFFi64;

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512ifma")]
#[inline]
unsafe fn add_fp128(
    a_lo: __m512i,
    a_hi: __m512i,
    b_lo: __m512i,
    b_hi: __m512i,
) -> (__m512i, __m512i) {
    let c128 = _mm512_set1_epi64(C128_I64);
    let p_lo = _mm512_set1_epi64(P128_LO_I64);
    let ones_all = _mm512_set1_epi64(-1);
    let one = _mm512_set1_epi64(1);
    let s_lo = _mm512_add_epi64(a_lo, b_lo);
    let c0 = _mm512_cmplt_epu64_mask(s_lo, a_lo);
    let t_hi = _mm512_add_epi64(a_hi, b_hi);
    let c1a = _mm512_cmplt_epu64_mask(t_hi, a_hi);
    let s_hi = _mm512_mask_add_epi64(t_hi, c0, t_hi, one);
    let c1b = c0 & _mm512_cmpeq_epi64_mask(t_hi, ones_all);
    let overflow = c1a | c1b;
    let ge_p = _mm512_cmpeq_epi64_mask(s_hi, ones_all) & _mm512_cmpge_epu64_mask(s_lo, p_lo);
    let adj = overflow | ge_p;
    let r_lo = _mm512_mask_add_epi64(s_lo, adj, s_lo, c128);
    let c2 = adj & _mm512_cmplt_epu64_mask(r_lo, s_lo);
    let r_hi = _mm512_mask_add_epi64(s_hi, c2, s_hi, one);
    (r_lo, r_hi)
}


/// Sum four canonical `Fp128` vectors `(p + q + u + z)` with a single modular
/// reduction instead of three sequential `add_fp128` reductions.
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512ifma")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn sum4_fp128(
    p_lo: __m512i,
    p_hi: __m512i,
    q_lo: __m512i,
    q_hi: __m512i,
    u_lo: __m512i,
    u_hi: __m512i,
    z_lo: __m512i,
    z_hi: __m512i,
) -> (__m512i, __m512i) {
    let c128 = _mm512_set1_epi64(C128_I64);
    let p_lo_const = _mm512_set1_epi64(P128_LO_I64);
    let ones_all = _mm512_set1_epi64(-1);
    let one = _mm512_set1_epi64(1);
    let zero = _mm512_setzero_si512();

    let s0_lo = _mm512_add_epi64(p_lo, q_lo);
    let c0 = _mm512_cmplt_epu64_mask(s0_lo, p_lo);
    let s1_lo = _mm512_add_epi64(u_lo, z_lo);
    let c1 = _mm512_cmplt_epu64_mask(s1_lo, u_lo);
    let s_lo = _mm512_add_epi64(s0_lo, s1_lo);
    let c2 = _mm512_cmplt_epu64_mask(s_lo, s0_lo);
    let mut c_lo = _mm512_maskz_set1_epi64(c0, 1);
    c_lo = _mm512_mask_add_epi64(c_lo, c1, c_lo, one);
    c_lo = _mm512_mask_add_epi64(c_lo, c2, c_lo, one);

    let t0_hi = _mm512_add_epi64(p_hi, q_hi);
    let k0 = _mm512_cmplt_epu64_mask(t0_hi, p_hi);
    let t1_hi = _mm512_add_epi64(u_hi, z_hi);
    let k1 = _mm512_cmplt_epu64_mask(t1_hi, u_hi);
    let t2_hi = _mm512_add_epi64(t0_hi, t1_hi);
    let k2 = _mm512_cmplt_epu64_mask(t2_hi, t0_hi);
    let s_hi = _mm512_add_epi64(t2_hi, c_lo);
    let k3 = _mm512_cmplt_epu64_mask(s_hi, t2_hi);
    let mut c_hi = _mm512_maskz_set1_epi64(k0, 1);
    c_hi = _mm512_mask_add_epi64(c_hi, k1, c_hi, one);
    c_hi = _mm512_mask_add_epi64(c_hi, k2, c_hi, one);
    c_hi = _mm512_mask_add_epi64(c_hi, k3, c_hi, one);

    // c_hi in 0..=3, so c_hi * C128 < 2^33 fits in u64.
    let fold = _mm512_madd52lo_epu64(zero, c_hi, c128);
    let r_lo = _mm512_add_epi64(s_lo, fold);
    let cf = _mm512_cmplt_epu64_mask(r_lo, s_lo);
    let r_hi = _mm512_mask_add_epi64(s_hi, cf, s_hi, one);
    let ov = cf & _mm512_cmpeq_epi64_mask(s_hi, ones_all);
    let ge_p = _mm512_cmpeq_epi64_mask(r_hi, ones_all) & _mm512_cmpge_epu64_mask(r_lo, p_lo_const);
    let adj = ov | ge_p;
    let out_lo = _mm512_mask_add_epi64(r_lo, adj, r_lo, c128);
    let c2 = adj & _mm512_cmplt_epu64_mask(out_lo, r_lo);
    let out_hi = _mm512_mask_add_epi64(r_hi, c2, r_hi, one);
    (out_lo, out_hi)
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512ifma")]
#[inline]
unsafe fn sub_fp128(
    a_lo: __m512i,
    a_hi: __m512i,
    b_lo: __m512i,
    b_hi: __m512i,
) -> (__m512i, __m512i) {
    let c128 = _mm512_set1_epi64(C128_I64);
    let one = _mm512_set1_epi64(1);
    let zero = _mm512_setzero_si512();
    let d_lo = _mm512_sub_epi64(a_lo, b_lo);
    let bw0 = _mm512_cmplt_epu64_mask(a_lo, b_lo);
    let t_hi = _mm512_sub_epi64(a_hi, b_hi);
    let bw1a = _mm512_cmplt_epu64_mask(a_hi, b_hi);
    let d_hi = _mm512_mask_sub_epi64(t_hi, bw0, t_hi, one);
    let bw1b = bw0 & _mm512_cmpeq_epi64_mask(t_hi, zero);
    let borrow = bw1a | bw1b;
    let r_lo = _mm512_mask_sub_epi64(d_lo, borrow, d_lo, c128);
    let bw2 = borrow & _mm512_cmplt_epu64_mask(d_lo, c128);
    let r_hi = _mm512_mask_sub_epi64(d_hi, bw2, d_hi, one);
    (r_lo, r_hi)
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512ifma")]
#[inline]
unsafe fn split_fp128(lo: __m512i, hi: __m512i) -> (__m512i, __m512i, __m512i) {
    let mask52 = _mm512_set1_epi64(MASK52_I64);
    let mask40 = _mm512_set1_epi64(MASK40_I64);
    let a0 = _mm512_and_si512(lo, mask52);
    let a1 = _mm512_or_si512(
        _mm512_srli_epi64(lo, 52),
        _mm512_slli_epi64(_mm512_and_si512(hi, mask40), 12),
    );
    let a2 = _mm512_srli_epi64(hi, 40);
    (a0, a1, a2)
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512ifma")]
#[inline]
unsafe fn reduce_fp128_limbs(
    p0: __m512i,
    p1: __m512i,
    p2: __m512i,
    p3: __m512i,
    p4: __m512i,
) -> (__m512i, __m512i) {
    // Valid for a single product or x + r * d (total / 2^128 < 2^128).
    let mask52 = _mm512_set1_epi64(MASK52_I64);
    let mask24 = _mm512_set1_epi64(MASK24_I64);
    let c128 = _mm512_set1_epi64(C128_I64);
    let p_lo = _mm512_set1_epi64(P128_LO_I64);
    let ones_all = _mm512_set1_epi64(-1);
    let one = _mm512_set1_epi64(1);
    let zero = _mm512_setzero_si512();

    let r0 = _mm512_and_si512(p0, mask52);
    let p1 = _mm512_add_epi64(p1, _mm512_srli_epi64(p0, 52));
    let r1 = _mm512_and_si512(p1, mask52);
    let p2 = _mm512_add_epi64(p2, _mm512_srli_epi64(p1, 52));
    let r2 = _mm512_and_si512(p2, mask52);
    let p3 = _mm512_add_epi64(p3, _mm512_srli_epi64(p2, 52));
    let r3 = _mm512_and_si512(p3, mask52);
    let p4 = _mm512_add_epi64(p4, _mm512_srli_epi64(p3, 52));

    let lo2 = _mm512_and_si512(r2, mask24);
    let h0 = _mm512_or_si512(
        _mm512_srli_epi64(r2, 24),
        _mm512_slli_epi64(_mm512_and_si512(r3, mask24), 28),
    );
    let h1 = _mm512_or_si512(
        _mm512_srli_epi64(r3, 24),
        _mm512_slli_epi64(_mm512_and_si512(p4, mask24), 28),
    );
    let h2 = _mm512_srli_epi64(p4, 24);

    let t0 = _mm512_madd52lo_epu64(r0, h0, c128);
    let t1 = _mm512_madd52hi_epu64(r1, h0, c128);
    let t1 = _mm512_madd52lo_epu64(t1, h1, c128);
    let t2 = _mm512_madd52hi_epu64(lo2, h1, c128);
    let t2 = _mm512_madd52lo_epu64(t2, h2, c128);
    let t3 = _mm512_madd52hi_epu64(zero, h2, c128);

    let s0 = _mm512_and_si512(t0, mask52);
    let t1 = _mm512_add_epi64(t1, _mm512_srli_epi64(t0, 52));
    let s1 = _mm512_and_si512(t1, mask52);
    let t2 = _mm512_add_epi64(t2, _mm512_srli_epi64(t1, 52));
    let s2 = _mm512_and_si512(t2, mask52);
    let t3 = _mm512_add_epi64(t3, _mm512_srli_epi64(t2, 52));

    let q_top = _mm512_add_epi64(_mm512_srli_epi64(s2, 24), _mm512_slli_epi64(t3, 28));
    let lo0 = _mm512_or_si512(s0, _mm512_slli_epi64(s1, 52));
    let hi0 = _mm512_or_si512(
        _mm512_srli_epi64(s1, 12),
        _mm512_slli_epi64(_mm512_and_si512(s2, mask24), 40),
    );

    let fold = _mm512_mul_epu32(q_top, c128);
    let lo1 = _mm512_add_epi64(lo0, fold);
    let c0 = _mm512_cmplt_epu64_mask(lo1, lo0);
    let hi1 = _mm512_mask_add_epi64(hi0, c0, hi0, one);
    let overflow = _mm512_cmplt_epu64_mask(hi1, hi0);
    let ge_p = _mm512_cmpeq_epi64_mask(hi1, ones_all) & _mm512_cmpge_epu64_mask(lo1, p_lo);
    let adj = overflow | ge_p;
    let lo2 = _mm512_mask_add_epi64(lo1, adj, lo1, c128);
    let c2 = adj & _mm512_cmplt_epu64_mask(lo2, lo1);
    let hi2 = _mm512_mask_add_epi64(hi1, c2, hi1, one);
    (lo2, hi2)
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512ifma")]
#[inline]
unsafe fn square8_fp128(lo: __m512i, hi: __m512i) -> (__m512i, __m512i) {
    let zero = _mm512_setzero_si512();
    let (a0, a1, a2) = split_fp128(lo, hi);
    let a2_2 = _mm512_add_epi64(a2, a2);
    let p0 = _mm512_madd52lo_epu64(zero, a0, a0);
    let p1 = _mm512_madd52hi_epu64(zero, a0, a0);
    let t1l = _mm512_madd52lo_epu64(zero, a0, a1);
    let p1 = _mm512_add_epi64(p1, _mm512_add_epi64(t1l, t1l));
    let t1h = _mm512_madd52hi_epu64(zero, a0, a1);
    let p2 = _mm512_add_epi64(t1h, t1h);
    let p2 = _mm512_madd52lo_epu64(p2, a1, a1);
    let p2 = _mm512_madd52lo_epu64(p2, a0, a2_2);
    let p3 = _mm512_madd52hi_epu64(zero, a1, a1);
    let p3 = _mm512_madd52hi_epu64(p3, a0, a2_2);
    let p3 = _mm512_madd52lo_epu64(p3, a1, a2_2);
    let p4 = _mm512_madd52hi_epu64(zero, a1, a2_2);
    let p4 = _mm512_madd52lo_epu64(p4, a2, a2);
    reduce_fp128_limbs(p0, p1, p2, p3, p4)
}


/// Reduce five 52-bit-weighted limbs to three limbs `(u0, u1, u2)` with
/// `u0, u1 < 2^52` and `u2 <= 2^24`, feeding directly into `add_product_limbs`
/// without repacking into `(lo, hi)` or running a final `ge_p` reduction.
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512ifma")]
#[inline]
unsafe fn reduce_fp128_to_limbs(
    p0: __m512i,
    p1: __m512i,
    p2: __m512i,
    p3: __m512i,
    p4: __m512i,
) -> (__m512i, __m512i, __m512i) {
    let mask52 = _mm512_set1_epi64(MASK52_I64);
    let mask24 = _mm512_set1_epi64(MASK24_I64);
    let c128 = _mm512_set1_epi64(C128_I64);
    let zero = _mm512_setzero_si512();

    let r0 = _mm512_and_si512(p0, mask52);
    let p1 = _mm512_add_epi64(p1, _mm512_srli_epi64(p0, 52));
    let r1 = _mm512_and_si512(p1, mask52);
    let p2 = _mm512_add_epi64(p2, _mm512_srli_epi64(p1, 52));
    let r2 = _mm512_and_si512(p2, mask52);
    let p3 = _mm512_add_epi64(p3, _mm512_srli_epi64(p2, 52));
    let r3 = _mm512_and_si512(p3, mask52);
    let p4 = _mm512_add_epi64(p4, _mm512_srli_epi64(p3, 52));

    let lo2 = _mm512_and_si512(r2, mask24);
    let h0 = _mm512_or_si512(
        _mm512_srli_epi64(r2, 24),
        _mm512_slli_epi64(_mm512_and_si512(r3, mask24), 28),
    );
    let h1 = _mm512_or_si512(
        _mm512_srli_epi64(r3, 24),
        _mm512_slli_epi64(_mm512_and_si512(p4, mask24), 28),
    );
    let h2 = _mm512_srli_epi64(p4, 24);

    let t0 = _mm512_madd52lo_epu64(r0, h0, c128);
    let t1 = _mm512_madd52hi_epu64(r1, h0, c128);
    let t1 = _mm512_madd52lo_epu64(t1, h1, c128);
    let t2 = _mm512_madd52hi_epu64(lo2, h1, c128);
    let t2 = _mm512_madd52lo_epu64(t2, h2, c128);
    let t3 = _mm512_madd52hi_epu64(zero, h2, c128);

    let s0 = _mm512_and_si512(t0, mask52);
    let t1 = _mm512_add_epi64(t1, _mm512_srli_epi64(t0, 52));
    let s1 = _mm512_and_si512(t1, mask52);
    let t2 = _mm512_add_epi64(t2, _mm512_srli_epi64(t1, 52));
    let s2 = _mm512_and_si512(t2, mask52);
    let t3 = _mm512_add_epi64(t3, _mm512_srli_epi64(t2, 52));

    let q_top = _mm512_add_epi64(_mm512_srli_epi64(s2, 24), _mm512_slli_epi64(t3, 28));
    let u0_raw = _mm512_madd52lo_epu64(s0, q_top, c128);
    let u1_raw = _mm512_madd52hi_epu64(s1, q_top, c128);
    let u1_raw = _mm512_add_epi64(u1_raw, _mm512_srli_epi64(u0_raw, 52));
    let u0 = _mm512_and_si512(u0_raw, mask52);
    let u2 = _mm512_add_epi64(_mm512_and_si512(s2, mask24), _mm512_srli_epi64(u1_raw, 52));
    let u1 = _mm512_and_si512(u1_raw, mask52);
    (u0, u1, u2)
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512ifma")]
#[inline]
unsafe fn square8_fp128_limbs(lo: __m512i, hi: __m512i) -> (__m512i, __m512i, __m512i) {
    let zero = _mm512_setzero_si512();
    let (a0, a1, a2) = split_fp128(lo, hi);
    let a2_2 = _mm512_add_epi64(a2, a2);
    let p0 = _mm512_madd52lo_epu64(zero, a0, a0);
    let p1 = _mm512_madd52hi_epu64(zero, a0, a0);
    let t1l = _mm512_madd52lo_epu64(zero, a0, a1);
    let p1 = _mm512_add_epi64(p1, _mm512_add_epi64(t1l, t1l));
    let t1h = _mm512_madd52hi_epu64(zero, a0, a1);
    let p2 = _mm512_add_epi64(t1h, t1h);
    let p2 = _mm512_madd52lo_epu64(p2, a1, a1);
    let p2 = _mm512_madd52lo_epu64(p2, a0, a2_2);
    let p3 = _mm512_madd52hi_epu64(zero, a1, a1);
    let p3 = _mm512_madd52hi_epu64(p3, a0, a2_2);
    let p3 = _mm512_madd52lo_epu64(p3, a1, a2_2);
    let p4 = _mm512_madd52hi_epu64(zero, a1, a2_2);
    let p4 = _mm512_madd52lo_epu64(p4, a2, a2);
    reduce_fp128_to_limbs(p0, p1, p2, p3, p4)
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512ifma")]
#[inline]
unsafe fn mul8_fp128(
    a_lo: __m512i,
    a_hi: __m512i,
    b_lo: __m512i,
    b_hi: __m512i,
) -> (__m512i, __m512i) {
    let zero = _mm512_setzero_si512();
    let (a0, a1, a2) = split_fp128(a_lo, a_hi);
    let (b0, b1, b2) = split_fp128(b_lo, b_hi);
    let p0 = _mm512_madd52lo_epu64(zero, a0, b0);
    let p1 = _mm512_madd52hi_epu64(zero, a0, b0);
    let p1 = _mm512_madd52lo_epu64(p1, a0, b1);
    let p1 = _mm512_madd52lo_epu64(p1, a1, b0);
    let p2 = _mm512_madd52hi_epu64(zero, a0, b1);
    let p2 = _mm512_madd52hi_epu64(p2, a1, b0);
    let p2 = _mm512_madd52lo_epu64(p2, a0, b2);
    let p2 = _mm512_madd52lo_epu64(p2, a1, b1);
    let p2 = _mm512_madd52lo_epu64(p2, a2, b0);
    let p3 = _mm512_madd52hi_epu64(zero, a0, b2);
    let p3 = _mm512_madd52hi_epu64(p3, a1, b1);
    let p3 = _mm512_madd52hi_epu64(p3, a2, b0);
    let p3 = _mm512_madd52lo_epu64(p3, a1, b2);
    let p3 = _mm512_madd52lo_epu64(p3, a2, b1);
    let p4 = _mm512_madd52hi_epu64(zero, a1, b2);
    let p4 = _mm512_madd52hi_epu64(p4, a2, b1);
    let p4 = _mm512_madd52lo_epu64(p4, a2, b2);
    reduce_fp128_limbs(p0, p1, p2, p3, p4)
}

#[derive(Clone, Copy)]
struct Fp128FoldConsts {
    r0: __m512i,
    r1: __m512i,
    r2: __m512i,
}

impl Fp128FoldConsts {
    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512ifma")]
    #[inline]
    unsafe fn new(r: Fp128) -> Self {
        let rv = r.value();
        let lo = rv as u64;
        let hi = (rv >> 64) as u64;
        Self {
            r0: _mm512_set1_epi64((lo & 0x000F_FFFF_FFFF_FFFF) as i64),
            r1: _mm512_set1_epi64(((lo >> 52) | ((hi & 0x00FF_FFFF_FFFF) << 12)) as i64),
            r2: _mm512_set1_epi64((hi >> 40) as i64),
        }
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512ifma")]
#[inline]
unsafe fn fold8_fp128(
    x_lo: __m512i,
    x_hi: __m512i,
    y_lo: __m512i,
    y_hi: __m512i,
    rc: &Fp128FoldConsts,
) -> (__m512i, __m512i) {
    let zero = _mm512_setzero_si512();
    let (d_lo, d_hi) = sub_fp128(y_lo, y_hi, x_lo, x_hi);
    let (d0, d1, d2) = split_fp128(d_lo, d_hi);
    let (x0, x1, x2) = split_fp128(x_lo, x_hi);

    let p0 = _mm512_madd52lo_epu64(x0, rc.r0, d0);
    let p1 = _mm512_madd52hi_epu64(x1, rc.r0, d0);
    let p1 = _mm512_madd52lo_epu64(p1, rc.r0, d1);
    let p1 = _mm512_madd52lo_epu64(p1, rc.r1, d0);

    let p2 = _mm512_madd52hi_epu64(x2, rc.r0, d1);
    let p2 = _mm512_madd52hi_epu64(p2, rc.r1, d0);
    let p2 = _mm512_madd52lo_epu64(p2, rc.r0, d2);
    let p2 = _mm512_madd52lo_epu64(p2, rc.r1, d1);
    let p2 = _mm512_madd52lo_epu64(p2, rc.r2, d0);

    let p3 = _mm512_madd52hi_epu64(zero, rc.r0, d2);
    let p3 = _mm512_madd52hi_epu64(p3, rc.r1, d1);
    let p3 = _mm512_madd52hi_epu64(p3, rc.r2, d0);
    let p3 = _mm512_madd52lo_epu64(p3, rc.r1, d2);
    let p3 = _mm512_madd52lo_epu64(p3, rc.r2, d1);

    let p4 = _mm512_madd52hi_epu64(zero, rc.r1, d2);
    let p4 = _mm512_madd52hi_epu64(p4, rc.r2, d1);
    let p4 = _mm512_madd52lo_epu64(p4, rc.r2, d2);

    reduce_fp128_limbs(p0, p1, p2, p3, p4)
}

/// Unreduced 8-lane `Fp128` accumulator in five 52-bit-weighted limbs.
/// Flush every <= 128 terms into scalar `Fp128Acc`.
struct Fp128IfmaAcc {
    p0: __m512i,
    p1: __m512i,
    p2: __m512i,
    p3: __m512i,
    p4: __m512i,
}

impl Fp128IfmaAcc {
    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512ifma")]
    #[inline]
    unsafe fn zero() -> Self {
        let z = _mm512_setzero_si512();
        Self {
            p0: z,
            p1: z,
            p2: z,
            p3: z,
            p4: z,
        }
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512ifma")]
    #[inline]
    unsafe fn add_product_limbs(
        &mut self,
        a_lo: __m512i,
        a_hi: __m512i,
        b0: __m512i,
        b1: __m512i,
        b2: __m512i,
    ) {
        let (a0, a1, a2) = split_fp128(a_lo, a_hi);
        self.p0 = _mm512_madd52lo_epu64(self.p0, a0, b0);
        self.p1 = _mm512_madd52hi_epu64(self.p1, a0, b0);
        self.p1 = _mm512_madd52lo_epu64(self.p1, a0, b1);
        self.p1 = _mm512_madd52lo_epu64(self.p1, a1, b0);
        self.p2 = _mm512_madd52hi_epu64(self.p2, a0, b1);
        self.p2 = _mm512_madd52hi_epu64(self.p2, a1, b0);
        self.p2 = _mm512_madd52lo_epu64(self.p2, a0, b2);
        self.p2 = _mm512_madd52lo_epu64(self.p2, a1, b1);
        self.p2 = _mm512_madd52lo_epu64(self.p2, a2, b0);
        self.p3 = _mm512_madd52hi_epu64(self.p3, a0, b2);
        self.p3 = _mm512_madd52hi_epu64(self.p3, a1, b1);
        self.p3 = _mm512_madd52hi_epu64(self.p3, a2, b0);
        self.p3 = _mm512_madd52lo_epu64(self.p3, a1, b2);
        self.p3 = _mm512_madd52lo_epu64(self.p3, a2, b1);
        self.p4 = _mm512_madd52hi_epu64(self.p4, a1, b2);
        self.p4 = _mm512_madd52hi_epu64(self.p4, a2, b1);
        self.p4 = _mm512_madd52lo_epu64(self.p4, a2, b2);
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512ifma")]
    #[inline]
    unsafe fn add_product(&mut self, a_lo: __m512i, a_hi: __m512i, b_lo: __m512i, b_hi: __m512i) {
        let (a0, a1, a2) = split_fp128(a_lo, a_hi);
        let (b0, b1, b2) = split_fp128(b_lo, b_hi);
        self.p0 = _mm512_madd52lo_epu64(self.p0, a0, b0);
        self.p1 = _mm512_madd52hi_epu64(self.p1, a0, b0);
        self.p1 = _mm512_madd52lo_epu64(self.p1, a0, b1);
        self.p1 = _mm512_madd52lo_epu64(self.p1, a1, b0);
        self.p2 = _mm512_madd52hi_epu64(self.p2, a0, b1);
        self.p2 = _mm512_madd52hi_epu64(self.p2, a1, b0);
        self.p2 = _mm512_madd52lo_epu64(self.p2, a0, b2);
        self.p2 = _mm512_madd52lo_epu64(self.p2, a1, b1);
        self.p2 = _mm512_madd52lo_epu64(self.p2, a2, b0);
        self.p3 = _mm512_madd52hi_epu64(self.p3, a0, b2);
        self.p3 = _mm512_madd52hi_epu64(self.p3, a1, b1);
        self.p3 = _mm512_madd52hi_epu64(self.p3, a2, b0);
        self.p3 = _mm512_madd52lo_epu64(self.p3, a1, b2);
        self.p3 = _mm512_madd52lo_epu64(self.p3, a2, b1);
        self.p4 = _mm512_madd52hi_epu64(self.p4, a1, b2);
        self.p4 = _mm512_madd52hi_epu64(self.p4, a2, b1);
        self.p4 = _mm512_madd52lo_epu64(self.p4, a2, b2);
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512ifma")]
    #[inline]
    unsafe fn add_square(&mut self, a_lo: __m512i, a_hi: __m512i) {
        let zero = _mm512_setzero_si512();
        let (a0, a1, a2) = split_fp128(a_lo, a_hi);
        let a2_2 = _mm512_add_epi64(a2, a2);
        self.p0 = _mm512_madd52lo_epu64(self.p0, a0, a0);
        self.p1 = _mm512_madd52hi_epu64(self.p1, a0, a0);
        let t1l = _mm512_madd52lo_epu64(zero, a0, a1);
        self.p1 = _mm512_add_epi64(self.p1, _mm512_add_epi64(t1l, t1l));
        let t1h = _mm512_madd52hi_epu64(zero, a0, a1);
        self.p2 = _mm512_add_epi64(self.p2, _mm512_add_epi64(t1h, t1h));
        self.p2 = _mm512_madd52lo_epu64(self.p2, a1, a1);
        self.p2 = _mm512_madd52lo_epu64(self.p2, a0, a2_2);
        self.p3 = _mm512_madd52hi_epu64(self.p3, a1, a1);
        self.p3 = _mm512_madd52hi_epu64(self.p3, a0, a2_2);
        self.p3 = _mm512_madd52lo_epu64(self.p3, a1, a2_2);
        self.p4 = _mm512_madd52hi_epu64(self.p4, a1, a2_2);
        self.p4 = _mm512_madd52lo_epu64(self.p4, a2, a2);
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512ifma")]
    #[cold]
    #[inline(never)]
    unsafe fn flush_into(&mut self, dst: &mut Fp128Acc) {
        let mut a0 = [0u64; 8];
        let mut a1 = [0u64; 8];
        let mut a2 = [0u64; 8];
        let mut a3 = [0u64; 8];
        let mut a4 = [0u64; 8];
        // SAFETY: local arrays hold 8 `u64`s (64 bytes).
        unsafe {
            _mm512_storeu_si512(a0.as_mut_ptr().cast(), self.p0);
            _mm512_storeu_si512(a1.as_mut_ptr().cast(), self.p1);
            _mm512_storeu_si512(a2.as_mut_ptr().cast(), self.p2);
            _mm512_storeu_si512(a3.as_mut_ptr().cast(), self.p3);
            _mm512_storeu_si512(a4.as_mut_ptr().cast(), self.p4);
        }
        for lane in 0..8 {
            // Exact bit-position decomposition:
            // a0 * 2^0 + a1 * 2^52 + a2 * 2^104 + a3 * 2^156 + a4 * 2^208
            let lo_part = u128::from(a0[lane]) + (u128::from(a1[lane]) << 52);
            let (s, c0) = dst.lo.overflowing_add(lo_part);
            let (s, c1) = s.overflowing_add(u128::from(a2[lane] & 0x00FF_FFFF) << 104);
            dst.lo = s;
            dst.lo_carries += u64::from(c0) + u64::from(c1);

            let hi_part = u128::from(a2[lane] >> 24) + (u128::from(a3[lane]) << 28);
            let (h, c2) = dst.hi.overflowing_add(hi_part);
            let (h, c3) = h.overflowing_add(u128::from(a4[lane] & 0xFFFF_FFFF_FFFF) << 80);
            dst.hi = h;
            dst.hi_carries += u64::from(c2) + u64::from(c3) + (a4[lane] >> 48);
        }
        let z = _mm512_setzero_si512();
        self.p0 = z;
        self.p1 = z;
        self.p2 = z;
        self.p3 = z;
        self.p4 = z;
    }
}

/// 8-lane unreduced linear sum of `Ext2` or `Fp128` elements.
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512ifma")]
#[inline]
unsafe fn flush_linear_ext2(s0: __m512i, s1: __m512i, c0: __m512i, c1: __m512i) -> [u128; 2] {
    let mut b0 = [0u64; 8];
    let mut b1 = [0u64; 8];
    let mut k0 = [0u64; 8];
    let mut k1 = [0u64; 8];
    // SAFETY: local arrays hold 8 `u64`s.
    unsafe {
        _mm512_storeu_si512(b0.as_mut_ptr().cast(), s0);
        _mm512_storeu_si512(b1.as_mut_ptr().cast(), s1);
        _mm512_storeu_si512(k0.as_mut_ptr().cast(), c0);
        _mm512_storeu_si512(k1.as_mut_ptr().cast(), c1);
    }
    let mut w = [0u128; 2];
    for lane in 0..8 {
        w[0] += u128::from(b0[lane]) + (u128::from(k0[lane]) << 64);
        w[1] += u128::from(b1[lane]) + (u128::from(k1[lane]) << 64);
    }
    w
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512ifma")]
#[inline]
unsafe fn flush_linear_fp128(
    lo: __m512i,
    hi: __m512i,
    c0: __m512i,
    c1: __m512i,
) -> fastbool_field::Fp128Wide {
    let mut blo = [0u64; 8];
    let mut bhi = [0u64; 8];
    let mut bc0 = [0u64; 8];
    let mut bc1 = [0u64; 8];
    // SAFETY: local arrays hold 8 `u64`s.
    unsafe {
        _mm512_storeu_si512(blo.as_mut_ptr().cast(), lo);
        _mm512_storeu_si512(bhi.as_mut_ptr().cast(), hi);
        _mm512_storeu_si512(bc0.as_mut_ptr().cast(), c0);
        _mm512_storeu_si512(bc1.as_mut_ptr().cast(), c1);
    }
    let mut wide = fastbool_field::Fp128Wide::default();
    for lane in 0..8 {
        let lo_val = u128::from(blo[lane]);
        let hi_val = u128::from(bhi[lane]) + u128::from(bc0[lane]);
        let (s, wrap0) = wide.lo.overflowing_add(lo_val);
        let (s, wrap1) = s.overflowing_add(hi_val << 64);
        wide.lo = s;
        wide.carries += u64::from(wrap0) + u64::from(wrap1) + (hi_val >> 64) as u64 + bc1[lane];
    }
    wide
}

// ============================================================================
// High-level kernels (shared by FastBool and Baseline)
// ============================================================================

/// Vectorized slice fold `lo[i] = lo[i] + r * (hi[i] - lo[i])`.
pub fn fold_slice<E: Field>(lo: &mut [E], hi: &[E], r: E) {
    assert_eq!(lo.len(), hi.len());
    if TypeId::of::<E>() == TypeId::of::<Ext2>() {
        // SAFETY: `TypeId` confirmed `E == Ext2` and caller verified IFMA availability.
        unsafe {
            let lo = std::slice::from_raw_parts_mut(lo.as_mut_ptr().cast::<Ext2>(), lo.len());
            let hi = std::slice::from_raw_parts(hi.as_ptr().cast::<Ext2>(), hi.len());
            let r = *(&raw const r).cast::<Ext2>();
            fold_slice_ext2(lo, hi, r);
        }
    } else if TypeId::of::<E>() == TypeId::of::<Fp128>() {
        // SAFETY: `TypeId` confirmed `E == Fp128` and caller verified IFMA availability.
        unsafe {
            let lo = std::slice::from_raw_parts_mut(lo.as_mut_ptr().cast::<Fp128>(), lo.len());
            let hi = std::slice::from_raw_parts(hi.as_ptr().cast::<Fp128>(), hi.len());
            let r = *(&raw const r).cast::<Fp128>();
            fold_slice_fp128(lo, hi, r);
        }
    } else {
        unreachable!("called only when enabled_for::<E>()")
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512ifma")]
unsafe fn fold_slice_ext2(lo: &mut [Ext2], hi: &[Ext2], r: Ext2) {
    let rc = Ext2FoldConsts::new(r);
    let n = lo.len();
    let lp = lo.as_mut_ptr().cast::<u64>();
    let hp = hi.as_ptr().cast::<u64>();
    let mut i = 0;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` guarantees 8 readable/writable elements at offset `i`.
        unsafe {
            let (x0, x1) = load8_pairs(lp.add(2 * i));
            let (y0, y1) = load8_pairs(hp.add(2 * i));
            let (o0, o1) = fold8_ext2(x0, x1, y0, y1, &rc);
            store8_pairs(lp.add(2 * i), o0, o1);
        }
        i += 8;
    }
    while i < n {
        lo[i] = Ext2::fold_pair(lo[i], hi[i], r);
        i += 1;
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512ifma")]
unsafe fn fold_slice_fp128(lo: &mut [Fp128], hi: &[Fp128], r: Fp128) {
    let rc = Fp128FoldConsts::new(r);
    let n = lo.len();
    let lp = lo.as_mut_ptr().cast::<u64>();
    let hp = hi.as_ptr().cast::<u64>();
    let mut i = 0;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` guarantees 8 readable/writable elements at offset `i`.
        unsafe {
            let (x_lo, x_hi) = load8_pairs(lp.add(2 * i));
            let (y_lo, y_hi) = load8_pairs(hp.add(2 * i));
            let (o_lo, o_hi) = fold8_fp128(x_lo, x_hi, y_lo, y_hi, &rc);
            store8_pairs(lp.add(2 * i), o_lo, o_hi);
        }
        i += 8;
    }
    while i < n {
        lo[i] = Fp128::fold_pair(lo[i], hi[i], r);
        i += 1;
    }
}

/// Vectorized `defect_coefficients` chunk (`sum x(x-1)`, `sum (y-x)^2`).
pub fn defect_chunk<E: Field>(lo: &[E], hi: &[E]) -> (E, E) {
    assert_eq!(lo.len(), hi.len());
    if TypeId::of::<E>() == TypeId::of::<Ext2>() {
        // SAFETY: `TypeId` confirmed `E == Ext2` and the caller checked IFMA support.
        unsafe {
            let lo = std::slice::from_raw_parts(lo.as_ptr().cast::<Ext2>(), lo.len());
            let hi = std::slice::from_raw_parts(hi.as_ptr().cast::<Ext2>(), hi.len());
            let (c0, c2) = defect_chunk_ext2(lo, hi);
            (*(&raw const c0).cast::<E>(), *(&raw const c2).cast::<E>())
        }
    } else if TypeId::of::<E>() == TypeId::of::<Fp128>() {
        // SAFETY: `TypeId` confirmed `E == Fp128` and the caller checked IFMA support.
        unsafe {
            let lo = std::slice::from_raw_parts(lo.as_ptr().cast::<Fp128>(), lo.len());
            let hi = std::slice::from_raw_parts(hi.as_ptr().cast::<Fp128>(), hi.len());
            let (c0, c2) = defect_chunk_fp128(lo, hi);
            (*(&raw const c0).cast::<E>(), *(&raw const c2).cast::<E>())
        }
    } else {
        unreachable!("called only when enabled_for::<E>()")
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512ifma")]
unsafe fn defect_chunk_ext2(lo: &[Ext2], hi: &[Ext2]) -> (Ext2, Ext2) {
    let n = lo.len();
    let lp = lo.as_ptr().cast::<u64>();
    let hp = hi.as_ptr().cast::<u64>();
    let one = _mm512_set1_epi64(1);
    let mut sq_tot = Ext2Acc::default();
    let mut dl_tot = Ext2Acc::default();
    let mut sq_v = Ext2SquareAcc::zero();
    let mut dl_v = Ext2SquareAcc::zero();
    let mut lin0 = _mm512_setzero_si512();
    let mut lin1 = _mm512_setzero_si512();
    let mut c0 = _mm512_setzero_si512();
    let mut c1 = _mm512_setzero_si512();
    let mut i = 0;
    let mut step = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` guarantees 8 readable elements at offset `i`.
        let ((x0, x1), (y0, y1)) = unsafe { (load8_pairs(lp.add(2 * i)), load8_pairs(hp.add(2 * i))) };
        let s0 = _mm512_add_epi64(lin0, x0);
        c0 = _mm512_mask_add_epi64(c0, _mm512_cmplt_epu64_mask(s0, lin0), c0, one);
        lin0 = s0;
        let s1 = _mm512_add_epi64(lin1, x1);
        c1 = _mm512_mask_add_epi64(c1, _mm512_cmplt_epu64_mask(s1, lin1), c1, one);
        lin1 = s1;
        sq_v.add_square(x0, x1);
        dl_v.add_square(sub_fp64(y0, x0), sub_fp64(y1, x1));
        i += 8;
        step += 1;
        if step == 128 {
            sq_v.flush_into(&mut sq_tot);
            dl_v.flush_into(&mut dl_tot);
            step = 0;
        }
    }
    sq_v.flush_into(&mut sq_tot);
    dl_v.flush_into(&mut dl_tot);
    let mut linear = flush_linear_ext2(lin0, lin1, c0, c1);
    while i < n {
        let (x, y) = (lo[i], hi[i]);
        Ext2::acc_square(&mut sq_tot, x);
        Ext2::wide_add(&mut linear, x);
        Ext2::acc_square(&mut dl_tot, y - x);
        i += 1;
    }
    (
        Ext2::acc_value(sq_tot) - Ext2::wide_value(linear),
        Ext2::acc_value(dl_tot),
    )
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512ifma")]
unsafe fn defect_chunk_fp128(lo: &[Fp128], hi: &[Fp128]) -> (Fp128, Fp128) {
    let n = lo.len();
    let lp = lo.as_ptr().cast::<u64>();
    let hp = hi.as_ptr().cast::<u64>();
    let one = _mm512_set1_epi64(1);
    let mut sq_tot = Fp128Acc::default();
    let mut dl_tot = Fp128Acc::default();
    let mut sq_v = Fp128IfmaAcc::zero();
    let mut dl_v = Fp128IfmaAcc::zero();
    let mut lin_lo = _mm512_setzero_si512();
    let mut lin_hi = _mm512_setzero_si512();
    let mut c0 = _mm512_setzero_si512();
    let mut c1 = _mm512_setzero_si512();
    let mut i = 0;
    let mut step = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` guarantees 8 readable elements at offset `i`.
        let ((x_lo, x_hi), (y_lo, y_hi)) =
            unsafe { (load8_pairs(lp.add(2 * i)), load8_pairs(hp.add(2 * i))) };
        let sl = _mm512_add_epi64(lin_lo, x_lo);
        c0 = _mm512_mask_add_epi64(c0, _mm512_cmplt_epu64_mask(sl, lin_lo), c0, one);
        lin_lo = sl;
        let sh = _mm512_add_epi64(lin_hi, x_hi);
        c1 = _mm512_mask_add_epi64(c1, _mm512_cmplt_epu64_mask(sh, lin_hi), c1, one);
        lin_hi = sh;
        sq_v.add_square(x_lo, x_hi);
        let (d_lo, d_hi) = sub_fp128(y_lo, y_hi, x_lo, x_hi);
        dl_v.add_square(d_lo, d_hi);
        i += 8;
        step += 1;
        if step == 128 {
            sq_v.flush_into(&mut sq_tot);
            dl_v.flush_into(&mut dl_tot);
            step = 0;
        }
    }
    sq_v.flush_into(&mut sq_tot);
    dl_v.flush_into(&mut dl_tot);
    let mut linear = flush_linear_fp128(lin_lo, lin_hi, c0, c1);
    while i < n {
        let (x, y) = (lo[i], hi[i]);
        Fp128::acc_square(&mut sq_tot, x);
        Fp128::wide_add(&mut linear, x);
        Fp128::acc_square(&mut dl_tot, y - x);
        i += 1;
    }
    (
        Fp128::acc_value(sq_tot) - Fp128::wide_value(linear),
        Fp128::acc_value(dl_tot),
    )
}

/// Vectorized `fold_defect` chunk for FastBool.
pub fn fold_defect_chunk<E: Field>(a: &mut [E], b: &mut [E], c: &[E], d: &[E], r: E) -> (E, E) {
    let n = a.len();
    assert!(b.len() == n && c.len() == n && d.len() == n);
    if TypeId::of::<E>() == TypeId::of::<Ext2>() {
        // SAFETY: `TypeId` confirmed `E == Ext2` and the caller checked IFMA support.
        unsafe {
            let a = std::slice::from_raw_parts_mut(a.as_mut_ptr().cast::<Ext2>(), n);
            let b = std::slice::from_raw_parts_mut(b.as_mut_ptr().cast::<Ext2>(), n);
            let c = std::slice::from_raw_parts(c.as_ptr().cast::<Ext2>(), n);
            let d = std::slice::from_raw_parts(d.as_ptr().cast::<Ext2>(), n);
            let r = *(&raw const r).cast::<Ext2>();
            let (c0, c2) = fold_defect_chunk_ext2(a, b, c, d, r);
            (*(&raw const c0).cast::<E>(), *(&raw const c2).cast::<E>())
        }
    } else if TypeId::of::<E>() == TypeId::of::<Fp128>() {
        // SAFETY: `TypeId` confirmed `E == Fp128` and the caller checked IFMA support.
        unsafe {
            let a = std::slice::from_raw_parts_mut(a.as_mut_ptr().cast::<Fp128>(), n);
            let b = std::slice::from_raw_parts_mut(b.as_mut_ptr().cast::<Fp128>(), n);
            let c = std::slice::from_raw_parts(c.as_ptr().cast::<Fp128>(), n);
            let d = std::slice::from_raw_parts(d.as_ptr().cast::<Fp128>(), n);
            let r = *(&raw const r).cast::<Fp128>();
            let (c0, c2) = fold_defect_chunk_fp128(a, b, c, d, r);
            (*(&raw const c0).cast::<E>(), *(&raw const c2).cast::<E>())
        }
    } else {
        unreachable!("called only when enabled_for::<E>()")
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512ifma")]
unsafe fn fold_defect_chunk_ext2(
    a: &mut [Ext2],
    b: &mut [Ext2],
    c: &[Ext2],
    d: &[Ext2],
    r: Ext2,
) -> (Ext2, Ext2) {
    let n = a.len();
    let rc = Ext2FoldConsts::new(r);
    let ap = a.as_mut_ptr().cast::<u64>();
    let bp = b.as_mut_ptr().cast::<u64>();
    let cp = c.as_ptr().cast::<u64>();
    let dp = d.as_ptr().cast::<u64>();
    let one = _mm512_set1_epi64(1);
    let mut sq_tot = Ext2Acc::default();
    let mut dl_tot = Ext2Acc::default();
    let mut sq_v = Ext2SquareAcc::zero();
    let mut dl_v = Ext2SquareAcc::zero();
    let mut lin0 = _mm512_setzero_si512();
    let mut lin1 = _mm512_setzero_si512();
    let mut k0 = _mm512_setzero_si512();
    let mut k1 = _mm512_setzero_si512();
    let mut i = 0;
    let mut step = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` keeps all four slices in bounds.
        let ((l0, l1), (r0, r1)) = unsafe {
            let (a0, a1) = load8_pairs(ap.add(2 * i));
            let (c0, c1) = load8_pairs(cp.add(2 * i));
            let (l0, l1) = fold8_ext2(a0, a1, c0, c1, &rc);
            store8_pairs(ap.add(2 * i), l0, l1);
            let (b0, b1) = load8_pairs(bp.add(2 * i));
            let (d0, d1) = load8_pairs(dp.add(2 * i));
            let (r0, r1) = fold8_ext2(b0, b1, d0, d1, &rc);
            store8_pairs(bp.add(2 * i), r0, r1);
            ((l0, l1), (r0, r1))
        };
        let s0 = _mm512_add_epi64(lin0, l0);
        k0 = _mm512_mask_add_epi64(k0, _mm512_cmplt_epu64_mask(s0, lin0), k0, one);
        lin0 = s0;
        let s1 = _mm512_add_epi64(lin1, l1);
        k1 = _mm512_mask_add_epi64(k1, _mm512_cmplt_epu64_mask(s1, lin1), k1, one);
        lin1 = s1;
        sq_v.add_square(l0, l1);
        dl_v.add_square(sub_fp64(r0, l0), sub_fp64(r1, l1));
        i += 8;
        step += 1;
        if step == 128 {
            sq_v.flush_into(&mut sq_tot);
            dl_v.flush_into(&mut dl_tot);
            step = 0;
        }
    }
    sq_v.flush_into(&mut sq_tot);
    dl_v.flush_into(&mut dl_tot);
    let mut linear = flush_linear_ext2(lin0, lin1, k0, k1);
    while i < n {
        let left = Ext2::fold_pair(a[i], c[i], r);
        let right = Ext2::fold_pair(b[i], d[i], r);
        a[i] = left;
        b[i] = right;
        Ext2::acc_square(&mut sq_tot, left);
        Ext2::wide_add(&mut linear, left);
        Ext2::acc_square(&mut dl_tot, right - left);
        i += 1;
    }
    (
        Ext2::acc_value(sq_tot) - Ext2::wide_value(linear),
        Ext2::acc_value(dl_tot),
    )
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512ifma")]
unsafe fn fold_defect_chunk_fp128(
    a: &mut [Fp128],
    b: &mut [Fp128],
    c: &[Fp128],
    d: &[Fp128],
    r: Fp128,
) -> (Fp128, Fp128) {
    let n = a.len();
    let rc = Fp128FoldConsts::new(r);
    let ap = a.as_mut_ptr().cast::<u64>();
    let bp = b.as_mut_ptr().cast::<u64>();
    let cp = c.as_ptr().cast::<u64>();
    let dp = d.as_ptr().cast::<u64>();
    let one = _mm512_set1_epi64(1);
    let mut sq_tot = Fp128Acc::default();
    let mut dl_tot = Fp128Acc::default();
    let mut sq_v = Fp128IfmaAcc::zero();
    let mut dl_v = Fp128IfmaAcc::zero();
    let mut lin_lo = _mm512_setzero_si512();
    let mut lin_hi = _mm512_setzero_si512();
    let mut k0 = _mm512_setzero_si512();
    let mut k1 = _mm512_setzero_si512();
    let mut i = 0;
    let mut step = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` keeps all four slices in bounds.
        let ((l_lo, l_hi), (r_lo, r_hi)) = unsafe {
            let (a_lo, a_hi) = load8_pairs(ap.add(2 * i));
            let (c_lo, c_hi) = load8_pairs(cp.add(2 * i));
            let (l_lo, l_hi) = fold8_fp128(a_lo, a_hi, c_lo, c_hi, &rc);
            store8_pairs(ap.add(2 * i), l_lo, l_hi);
            let (b_lo, b_hi) = load8_pairs(bp.add(2 * i));
            let (d_lo, d_hi) = load8_pairs(dp.add(2 * i));
            let (r_lo, r_hi) = fold8_fp128(b_lo, b_hi, d_lo, d_hi, &rc);
            store8_pairs(bp.add(2 * i), r_lo, r_hi);
            ((l_lo, l_hi), (r_lo, r_hi))
        };
        let sl = _mm512_add_epi64(lin_lo, l_lo);
        k0 = _mm512_mask_add_epi64(k0, _mm512_cmplt_epu64_mask(sl, lin_lo), k0, one);
        lin_lo = sl;
        let sh = _mm512_add_epi64(lin_hi, l_hi);
        k1 = _mm512_mask_add_epi64(k1, _mm512_cmplt_epu64_mask(sh, lin_hi), k1, one);
        lin_hi = sh;
        sq_v.add_square(l_lo, l_hi);
        let (df_lo, df_hi) = sub_fp128(r_lo, r_hi, l_lo, l_hi);
        dl_v.add_square(df_lo, df_hi);
        i += 8;
        step += 1;
        if step == 128 {
            sq_v.flush_into(&mut sq_tot);
            dl_v.flush_into(&mut dl_tot);
            step = 0;
        }
    }
    sq_v.flush_into(&mut sq_tot);
    dl_v.flush_into(&mut dl_tot);
    let mut linear = flush_linear_fp128(lin_lo, lin_hi, k0, k1);
    while i < n {
        let left = Fp128::fold_pair(a[i], c[i], r);
        let right = Fp128::fold_pair(b[i], d[i], r);
        a[i] = left;
        b[i] = right;
        Fp128::acc_square(&mut sq_tot, left);
        Fp128::wide_add(&mut linear, left);
        Fp128::acc_square(&mut dl_tot, right - left);
        i += 1;
    }
    (
        Fp128::acc_value(sq_tot) - Fp128::wide_value(linear),
        Fp128::acc_value(dl_tot),
    )
}

/// Vectorized inner block `sum_i low[i] * (hi[i] - lo[i])^2` for Baseline.
pub fn eq_q2_block<E: Field>(lo: &[E], hi: &[E], low: &[E]) -> E {
    let n = low.len();
    assert!(lo.len() == n && hi.len() == n);
    if TypeId::of::<E>() == TypeId::of::<Ext2>() {
        // SAFETY: `TypeId` confirmed `E == Ext2` and the caller checked IFMA support.
        unsafe {
            let lo = std::slice::from_raw_parts(lo.as_ptr().cast::<Ext2>(), n);
            let hi = std::slice::from_raw_parts(hi.as_ptr().cast::<Ext2>(), n);
            let low = std::slice::from_raw_parts(low.as_ptr().cast::<Ext2>(), n);
            let v = eq_q2_block_ext2(lo, hi, low);
            *(&raw const v).cast::<E>()
        }
    } else if TypeId::of::<E>() == TypeId::of::<Fp128>() {
        // SAFETY: `TypeId` confirmed `E == Fp128` and the caller checked IFMA support.
        unsafe {
            let lo = std::slice::from_raw_parts(lo.as_ptr().cast::<Fp128>(), n);
            let hi = std::slice::from_raw_parts(hi.as_ptr().cast::<Fp128>(), n);
            let low = std::slice::from_raw_parts(low.as_ptr().cast::<Fp128>(), n);
            let v = eq_q2_block_fp128(lo, hi, low);
            *(&raw const v).cast::<E>()
        }
    } else {
        unreachable!("called only when enabled_for::<E>()")
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512ifma")]
unsafe fn eq_q2_block_ext2(lo: &[Ext2], hi: &[Ext2], low: &[Ext2]) -> Ext2 {
    let n = low.len();
    let lp = lo.as_ptr().cast::<u64>();
    let hp = hi.as_ptr().cast::<u64>();
    let wp = low.as_ptr().cast::<u64>();
    let mut tot = Ext2Acc::default();
    let mut acc = Ext2ProdAcc::zero();
    let mut i = 0;
    let mut step = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n`.
        let ((x0, x1), (y0, y1), (w0, w1)) = unsafe {
            (
                load8_pairs(lp.add(2 * i)),
                load8_pairs(hp.add(2 * i)),
                load8_pairs(wp.add(2 * i)),
            )
        };
        let (s0, s1, ss) = square8_ext2_with_sum(sub_fp64(y0, x0), sub_fp64(y1, x1));
        acc.add_product_with_sum(w0, w1, s0, s1, ss);
        i += 8;
        step += 1;
        if step == 128 {
            acc.flush_into(&mut tot);
            step = 0;
        }
    }
    acc.flush_into(&mut tot);
    while i < n {
        let d = hi[i] - lo[i];
        Ext2::acc_product(&mut tot, low[i], d.square());
        i += 1;
    }
    Ext2::acc_value(tot)
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512ifma")]
unsafe fn eq_q2_block_fp128(lo: &[Fp128], hi: &[Fp128], low: &[Fp128]) -> Fp128 {
    let n = low.len();
    let lp = lo.as_ptr().cast::<u64>();
    let hp = hi.as_ptr().cast::<u64>();
    let wp = low.as_ptr().cast::<u64>();
    let mut tot = Fp128Acc::default();
    let mut acc = Fp128IfmaAcc::zero();
    let mut i = 0;
    let mut step = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n`.
        let ((x_lo, x_hi), (y_lo, y_hi), (w_lo, w_hi)) = unsafe {
            (
                load8_pairs(lp.add(2 * i)),
                load8_pairs(hp.add(2 * i)),
                load8_pairs(wp.add(2 * i)),
            )
        };
        let (d_lo, d_hi) = sub_fp128(y_lo, y_hi, x_lo, x_hi);
        let (s0, s1, s2) = square8_fp128_limbs(d_lo, d_hi);
        acc.add_product_limbs(w_lo, w_hi, s0, s1, s2);
        i += 8;
        step += 1;
        if step == 128 {
            acc.flush_into(&mut tot);
            step = 0;
        }
    }
    acc.flush_into(&mut tot);
    while i < n {
        let d = hi[i] - lo[i];
        Fp128::acc_product(&mut tot, low[i], d.square());
        i += 1;
    }
    Fp128::acc_value(tot)
}

/// Vectorized fused `fold` + `eq_q2_block` for Baseline dense rounds.
pub fn fold_eq_q2_block<E: Field>(
    a: &mut [E],
    b: &mut [E],
    c: &[E],
    d: &[E],
    low: &[E],
    r: E,
) -> E {
    let n = low.len();
    assert!(a.len() == n && b.len() == n && c.len() == n && d.len() == n);
    if TypeId::of::<E>() == TypeId::of::<Ext2>() {
        // SAFETY: `TypeId` confirmed `E == Ext2` and the caller checked IFMA support.
        unsafe {
            let a = std::slice::from_raw_parts_mut(a.as_mut_ptr().cast::<Ext2>(), n);
            let b = std::slice::from_raw_parts_mut(b.as_mut_ptr().cast::<Ext2>(), n);
            let c = std::slice::from_raw_parts(c.as_ptr().cast::<Ext2>(), n);
            let d = std::slice::from_raw_parts(d.as_ptr().cast::<Ext2>(), n);
            let low = std::slice::from_raw_parts(low.as_ptr().cast::<Ext2>(), n);
            let r = *(&raw const r).cast::<Ext2>();
            let v = fold_eq_q2_block_ext2(a, b, c, d, low, r);
            *(&raw const v).cast::<E>()
        }
    } else if TypeId::of::<E>() == TypeId::of::<Fp128>() {
        // SAFETY: `TypeId` confirmed `E == Fp128` and the caller checked IFMA support.
        unsafe {
            let a = std::slice::from_raw_parts_mut(a.as_mut_ptr().cast::<Fp128>(), n);
            let b = std::slice::from_raw_parts_mut(b.as_mut_ptr().cast::<Fp128>(), n);
            let c = std::slice::from_raw_parts(c.as_ptr().cast::<Fp128>(), n);
            let d = std::slice::from_raw_parts(d.as_ptr().cast::<Fp128>(), n);
            let low = std::slice::from_raw_parts(low.as_ptr().cast::<Fp128>(), n);
            let r = *(&raw const r).cast::<Fp128>();
            let v = fold_eq_q2_block_fp128(a, b, c, d, low, r);
            *(&raw const v).cast::<E>()
        }
    } else {
        unreachable!("called only when enabled_for::<E>()")
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512ifma")]
unsafe fn fold_eq_q2_block_ext2(
    a: &mut [Ext2],
    b: &mut [Ext2],
    c: &[Ext2],
    d: &[Ext2],
    low: &[Ext2],
    r: Ext2,
) -> Ext2 {
    let n = low.len();
    let rc = Ext2FoldConsts::new(r);
    let ap = a.as_mut_ptr().cast::<u64>();
    let bp = b.as_mut_ptr().cast::<u64>();
    let cp = c.as_ptr().cast::<u64>();
    let dp = d.as_ptr().cast::<u64>();
    let wp = low.as_ptr().cast::<u64>();
    let mut tot = Ext2Acc::default();
    let mut i = 0;
    while i + 8 <= n {
        let end = (i + 1024).min(n & !7);
        let mut acc = Ext2ProdAcc::zero();
        while i < end {
            // SAFETY: `i + 8 <= n`.
            let ((l0, l1), (r0, r1), (w0, w1)) = unsafe {
                let (a0, a1) = load8_pairs(ap.add(2 * i));
                let (c0, c1) = load8_pairs(cp.add(2 * i));
                let (l0, l1) = fold8_ext2(a0, a1, c0, c1, &rc);
                store8_pairs(ap.add(2 * i), l0, l1);
                let (b0, b1) = load8_pairs(bp.add(2 * i));
                let (d0, d1) = load8_pairs(dp.add(2 * i));
                let (r0, r1) = fold8_ext2(b0, b1, d0, d1, &rc);
                store8_pairs(bp.add(2 * i), r0, r1);
                let (w0, w1) = load8_pairs(wp.add(2 * i));
                ((l0, l1), (r0, r1), (w0, w1))
            };
            let (s0, s1, ss) = square8_ext2_with_sum(sub_fp64(r0, l0), sub_fp64(r1, l1));
            acc.add_product_with_sum(w0, w1, s0, s1, ss);
            i += 8;
        }
        acc.flush_into(&mut tot);
    }
    while i < n {
        let left = Ext2::fold_pair(a[i], c[i], r);
        let right = Ext2::fold_pair(b[i], d[i], r);
        a[i] = left;
        b[i] = right;
        let diff = right - left;
        Ext2::acc_product(&mut tot, low[i], diff.square());
        i += 1;
    }
    Ext2::acc_value(tot)
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512ifma")]
unsafe fn fold_eq_q2_block_fp128(
    a: &mut [Fp128],
    b: &mut [Fp128],
    c: &[Fp128],
    d: &[Fp128],
    low: &[Fp128],
    r: Fp128,
) -> Fp128 {
    let n = low.len();
    let rc = Fp128FoldConsts::new(r);
    let ap = a.as_mut_ptr().cast::<u64>();
    let bp = b.as_mut_ptr().cast::<u64>();
    let cp = c.as_ptr().cast::<u64>();
    let dp = d.as_ptr().cast::<u64>();
    let wp = low.as_ptr().cast::<u64>();
    let mut tot = Fp128Acc::default();
    let mut i = 0;
    while i + 8 <= n {
        let end = (i + 1024).min(n & !7);
        let mut acc = Fp128IfmaAcc::zero();
        while i < end {
            // SAFETY: `i + 8 <= n`.
            let ((l_lo, l_hi), (r_lo, r_hi), (w_lo, w_hi)) = unsafe {
                let (a_lo, a_hi) = load8_pairs(ap.add(2 * i));
                let (c_lo, c_hi) = load8_pairs(cp.add(2 * i));
                let (l_lo, l_hi) = fold8_fp128(a_lo, a_hi, c_lo, c_hi, &rc);
                store8_pairs(ap.add(2 * i), l_lo, l_hi);
                let (b_lo, b_hi) = load8_pairs(bp.add(2 * i));
                let (d_lo, d_hi) = load8_pairs(dp.add(2 * i));
                let (r_lo, r_hi) = fold8_fp128(b_lo, b_hi, d_lo, d_hi, &rc);
                store8_pairs(bp.add(2 * i), r_lo, r_hi);
                let (w_lo, w_hi) = load8_pairs(wp.add(2 * i));
                ((l_lo, l_hi), (r_lo, r_hi), (w_lo, w_hi))
            };
            let (df_lo, df_hi) = sub_fp128(r_lo, r_hi, l_lo, l_hi);
            let (s0, s1, s2) = square8_fp128_limbs(df_lo, df_hi);
            acc.add_product_limbs(w_lo, w_hi, s0, s1, s2);
            i += 8;
        }
        acc.flush_into(&mut tot);
    }
    while i < n {
        let left = Fp128::fold_pair(a[i], c[i], r);
        let right = Fp128::fold_pair(b[i], d[i], r);
        a[i] = left;
        b[i] = right;
        let diff = right - left;
        Fp128::acc_product(&mut tot, low[i], diff.square());
        i += 1;
    }
    Fp128::acc_value(tot)
}

/// Vectorized inner block of `eq_weighted_defect` (`linear == false`: returns `(q0, q2)`).
pub fn eq_defect_block<E: Field>(lo: &[E], hi: &[E], low: &[E]) -> (E, E) {
    let n = low.len();
    assert!(lo.len() == n && hi.len() == n);
    if TypeId::of::<E>() == TypeId::of::<Ext2>() {
        // SAFETY: `TypeId` confirmed `E == Ext2` and the caller checked IFMA support.
        unsafe {
            let lo = std::slice::from_raw_parts(lo.as_ptr().cast::<Ext2>(), n);
            let hi = std::slice::from_raw_parts(hi.as_ptr().cast::<Ext2>(), n);
            let low = std::slice::from_raw_parts(low.as_ptr().cast::<Ext2>(), n);
            let (q0, q2) = eq_defect_block_ext2(lo, hi, low);
            (*(&raw const q0).cast::<E>(), *(&raw const q2).cast::<E>())
        }
    } else if TypeId::of::<E>() == TypeId::of::<Fp128>() {
        // SAFETY: `TypeId` confirmed `E == Fp128` and the caller checked IFMA support.
        unsafe {
            let lo = std::slice::from_raw_parts(lo.as_ptr().cast::<Fp128>(), n);
            let hi = std::slice::from_raw_parts(hi.as_ptr().cast::<Fp128>(), n);
            let low = std::slice::from_raw_parts(low.as_ptr().cast::<Fp128>(), n);
            let (q0, q2) = eq_defect_block_fp128(lo, hi, low);
            (*(&raw const q0).cast::<E>(), *(&raw const q2).cast::<E>())
        }
    } else {
        unreachable!("called only when enabled_for::<E>()")
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512ifma")]
unsafe fn eq_defect_block_ext2(lo: &[Ext2], hi: &[Ext2], low: &[Ext2]) -> (Ext2, Ext2) {
    let n = low.len();
    let lp = lo.as_ptr().cast::<u64>();
    let hp = hi.as_ptr().cast::<u64>();
    let wp = low.as_ptr().cast::<u64>();
    let mut t0 = Ext2Acc::default();
    let mut t2 = Ext2Acc::default();
    let mut a0 = Ext2ProdAcc::zero();
    let mut a2 = Ext2ProdAcc::zero();
    let mut i = 0;
    let mut step = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n`.
        let ((x0, x1), (y0, y1), (w0, w1)) = unsafe {
            (
                load8_pairs(lp.add(2 * i)),
                load8_pairs(hp.add(2 * i)),
                load8_pairs(wp.add(2 * i)),
            )
        };
        let (sx0, sx1) = square8_ext2(x0, x1);
        a0.add_product(w0, w1, sub_fp64(sx0, x0), sub_fp64(sx1, x1));
        let (sd0, sd1, sds) = square8_ext2_with_sum(sub_fp64(y0, x0), sub_fp64(y1, x1));
        a2.add_product_with_sum(w0, w1, sd0, sd1, sds);
        i += 8;
        step += 1;
        if step == 128 {
            a0.flush_into(&mut t0);
            a2.flush_into(&mut t2);
            step = 0;
        }
    }
    a0.flush_into(&mut t0);
    a2.flush_into(&mut t2);
    while i < n {
        let (x, y, w) = (lo[i], hi[i], low[i]);
        let d = y - x;
        Ext2::acc_product(&mut t0, w, x.square() - x);
        Ext2::acc_product(&mut t2, w, d.square());
        i += 1;
    }
    (Ext2::acc_value(t0), Ext2::acc_value(t2))
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512ifma")]
unsafe fn eq_defect_block_fp128(lo: &[Fp128], hi: &[Fp128], low: &[Fp128]) -> (Fp128, Fp128) {
    let n = low.len();
    let lp = lo.as_ptr().cast::<u64>();
    let hp = hi.as_ptr().cast::<u64>();
    let wp = low.as_ptr().cast::<u64>();
    let mut t0 = Fp128Acc::default();
    let mut t2 = Fp128Acc::default();
    let mut a0 = Fp128IfmaAcc::zero();
    let mut a2 = Fp128IfmaAcc::zero();
    let mut i = 0;
    let mut step = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n`.
        let ((x_lo, x_hi), (y_lo, y_hi), (w_lo, w_hi)) = unsafe {
            (
                load8_pairs(lp.add(2 * i)),
                load8_pairs(hp.add(2 * i)),
                load8_pairs(wp.add(2 * i)),
            )
        };
        let (sx_lo, sx_hi) = square8_fp128(x_lo, x_hi);
        let (dx_lo, dx_hi) = sub_fp128(sx_lo, sx_hi, x_lo, x_hi);
        a0.add_product(w_lo, w_hi, dx_lo, dx_hi);
        let (df_lo, df_hi) = sub_fp128(y_lo, y_hi, x_lo, x_hi);
        let (sd_lo, sd_hi) = square8_fp128(df_lo, df_hi);
        a2.add_product(w_lo, w_hi, sd_lo, sd_hi);
        i += 8;
        step += 1;
        if step == 128 {
            a0.flush_into(&mut t0);
            a2.flush_into(&mut t2);
            step = 0;
        }
    }
    a0.flush_into(&mut t0);
    a2.flush_into(&mut t2);
    while i < n {
        let (x, y, w) = (lo[i], hi[i], low[i]);
        let d = y - x;
        Fp128::acc_product(&mut t0, w, x.square() - x);
        Fp128::acc_product(&mut t2, w, d.square());
        i += 1;
    }
    (Fp128::acc_value(t0), Fp128::acc_value(t2))
}

/// Vectorized fused `fold` + `eq_defect_block` (`linear == false`).
pub fn fold_eq_defect_block<E: Field>(
    a: &mut [E],
    b: &mut [E],
    c: &[E],
    d: &[E],
    low: &[E],
    r: E,
) -> (E, E) {
    let n = low.len();
    assert!(a.len() == n && b.len() == n && c.len() == n && d.len() == n);
    if TypeId::of::<E>() == TypeId::of::<Ext2>() {
        // SAFETY: `TypeId` confirmed `E == Ext2` and the caller checked IFMA support.
        unsafe {
            let a = std::slice::from_raw_parts_mut(a.as_mut_ptr().cast::<Ext2>(), n);
            let b = std::slice::from_raw_parts_mut(b.as_mut_ptr().cast::<Ext2>(), n);
            let c = std::slice::from_raw_parts(c.as_ptr().cast::<Ext2>(), n);
            let d = std::slice::from_raw_parts(d.as_ptr().cast::<Ext2>(), n);
            let low = std::slice::from_raw_parts(low.as_ptr().cast::<Ext2>(), n);
            let r = *(&raw const r).cast::<Ext2>();
            let (q0, q2) = fold_eq_defect_block_ext2(a, b, c, d, low, r);
            (*(&raw const q0).cast::<E>(), *(&raw const q2).cast::<E>())
        }
    } else if TypeId::of::<E>() == TypeId::of::<Fp128>() {
        // SAFETY: `TypeId` confirmed `E == Fp128` and the caller checked IFMA support.
        unsafe {
            let a = std::slice::from_raw_parts_mut(a.as_mut_ptr().cast::<Fp128>(), n);
            let b = std::slice::from_raw_parts_mut(b.as_mut_ptr().cast::<Fp128>(), n);
            let c = std::slice::from_raw_parts(c.as_ptr().cast::<Fp128>(), n);
            let d = std::slice::from_raw_parts(d.as_ptr().cast::<Fp128>(), n);
            let low = std::slice::from_raw_parts(low.as_ptr().cast::<Fp128>(), n);
            let r = *(&raw const r).cast::<Fp128>();
            let (q0, q2) = fold_eq_defect_block_fp128(a, b, c, d, low, r);
            (*(&raw const q0).cast::<E>(), *(&raw const q2).cast::<E>())
        }
    } else {
        unreachable!("called only when enabled_for::<E>()")
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512ifma")]
unsafe fn fold_eq_defect_block_ext2(
    a: &mut [Ext2],
    b: &mut [Ext2],
    c: &[Ext2],
    d: &[Ext2],
    low: &[Ext2],
    r: Ext2,
) -> (Ext2, Ext2) {
    let n = low.len();
    let rc = Ext2FoldConsts::new(r);
    let ap = a.as_mut_ptr().cast::<u64>();
    let bp = b.as_mut_ptr().cast::<u64>();
    let cp = c.as_ptr().cast::<u64>();
    let dp = d.as_ptr().cast::<u64>();
    let wp = low.as_ptr().cast::<u64>();
    let mut t0 = Ext2Acc::default();
    let mut t2 = Ext2Acc::default();
    let mut a0 = Ext2ProdAcc::zero();
    let mut a2 = Ext2ProdAcc::zero();
    let mut i = 0;
    let mut step = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n`.
        let ((l0, l1), (r0, r1), (w0, w1)) = unsafe {
            let (x0, x1) = load8_pairs(ap.add(2 * i));
            let (z0, z1) = load8_pairs(cp.add(2 * i));
            let (l0, l1) = fold8_ext2(x0, x1, z0, z1, &rc);
            store8_pairs(ap.add(2 * i), l0, l1);
            let (y0, y1) = load8_pairs(bp.add(2 * i));
            let (u0, u1) = load8_pairs(dp.add(2 * i));
            let (r0, r1) = fold8_ext2(y0, y1, u0, u1, &rc);
            store8_pairs(bp.add(2 * i), r0, r1);
            let (w0, w1) = load8_pairs(wp.add(2 * i));
            ((l0, l1), (r0, r1), (w0, w1))
        };
        let (sl0, sl1) = square8_ext2(l0, l1);
        a0.add_product(w0, w1, sub_fp64(sl0, l0), sub_fp64(sl1, l1));
        let (sd0, sd1, sds) = square8_ext2_with_sum(sub_fp64(r0, l0), sub_fp64(r1, l1));
        a2.add_product_with_sum(w0, w1, sd0, sd1, sds);
        i += 8;
        step += 1;
        if step == 128 {
            a0.flush_into(&mut t0);
            a2.flush_into(&mut t2);
            step = 0;
        }
    }
    a0.flush_into(&mut t0);
    a2.flush_into(&mut t2);
    while i < n {
        let left = Ext2::fold_pair(a[i], c[i], r);
        let right = Ext2::fold_pair(b[i], d[i], r);
        a[i] = left;
        b[i] = right;
        let diff = right - left;
        Ext2::acc_product(&mut t0, low[i], left.square() - left);
        Ext2::acc_product(&mut t2, low[i], diff.square());
        i += 1;
    }
    (Ext2::acc_value(t0), Ext2::acc_value(t2))
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512ifma")]
unsafe fn fold_eq_defect_block_fp128(
    a: &mut [Fp128],
    b: &mut [Fp128],
    c: &[Fp128],
    d: &[Fp128],
    low: &[Fp128],
    r: Fp128,
) -> (Fp128, Fp128) {
    let n = low.len();
    let rc = Fp128FoldConsts::new(r);
    let ap = a.as_mut_ptr().cast::<u64>();
    let bp = b.as_mut_ptr().cast::<u64>();
    let cp = c.as_ptr().cast::<u64>();
    let dp = d.as_ptr().cast::<u64>();
    let wp = low.as_ptr().cast::<u64>();
    let mut t0 = Fp128Acc::default();
    let mut t2 = Fp128Acc::default();
    let mut a0 = Fp128IfmaAcc::zero();
    let mut a2 = Fp128IfmaAcc::zero();
    let mut i = 0;
    let mut step = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n`.
        let ((l_lo, l_hi), (r_lo, r_hi), (w_lo, w_hi)) = unsafe {
            let (x_lo, x_hi) = load8_pairs(ap.add(2 * i));
            let (z_lo, z_hi) = load8_pairs(cp.add(2 * i));
            let (l_lo, l_hi) = fold8_fp128(x_lo, x_hi, z_lo, z_hi, &rc);
            store8_pairs(ap.add(2 * i), l_lo, l_hi);
            let (y_lo, y_hi) = load8_pairs(bp.add(2 * i));
            let (u_lo, u_hi) = load8_pairs(dp.add(2 * i));
            let (r_lo, r_hi) = fold8_fp128(y_lo, y_hi, u_lo, u_hi, &rc);
            store8_pairs(bp.add(2 * i), r_lo, r_hi);
            let (w_lo, w_hi) = load8_pairs(wp.add(2 * i));
            ((l_lo, l_hi), (r_lo, r_hi), (w_lo, w_hi))
        };
        let (sl_lo, sl_hi) = square8_fp128(l_lo, l_hi);
        let (dl_lo, dl_hi) = sub_fp128(sl_lo, sl_hi, l_lo, l_hi);
        a0.add_product(w_lo, w_hi, dl_lo, dl_hi);
        let (df_lo, df_hi) = sub_fp128(r_lo, r_hi, l_lo, l_hi);
        let (sd_lo, sd_hi) = square8_fp128(df_lo, df_hi);
        a2.add_product(w_lo, w_hi, sd_lo, sd_hi);
        i += 8;
        step += 1;
        if step == 128 {
            a0.flush_into(&mut t0);
            a2.flush_into(&mut t2);
            step = 0;
        }
    }
    a0.flush_into(&mut t0);
    a2.flush_into(&mut t2);
    while i < n {
        let left = Fp128::fold_pair(a[i], c[i], r);
        let right = Fp128::fold_pair(b[i], d[i], r);
        a[i] = left;
        b[i] = right;
        let diff = right - left;
        Fp128::acc_product(&mut t0, low[i], left.square() - left);
        Fp128::acc_product(&mut t2, low[i], diff.square());
        i += 1;
    }
    (Fp128::acc_value(t0), Fp128::acc_value(t2))
}

/// Vectorized Baseline Round 4 `s_blocks` inner block using L1D-resident 8+8
/// split tables `t_lo[256]`, `t_hi[256]`.
pub fn pair_q2_split16_block<E: Field>(
    ls: &[u16],
    hs: &[u16],
    low: &[E],
    t_lo: &[E; 256],
    t_hi: &[E; 256],
) -> E {
    let n = low.len();
    assert!(ls.len() == n && hs.len() == n);
    if TypeId::of::<E>() == TypeId::of::<Ext2>() {
        // SAFETY: `TypeId` confirmed `E == Ext2` and the caller checked IFMA support.
        unsafe {
            let low = std::slice::from_raw_parts(low.as_ptr().cast::<Ext2>(), n);
            let t_lo: &[Ext2; 256] = &*(t_lo.as_ptr().cast());
            let t_hi: &[Ext2; 256] = &*(t_hi.as_ptr().cast());
            let v = pair_q2_split16_ext2(ls, hs, low, t_lo, t_hi);
            *(&raw const v).cast::<E>()
        }
    } else if TypeId::of::<E>() == TypeId::of::<Fp128>() {
        // SAFETY: `TypeId` confirmed `E == Fp128` and the caller checked IFMA support.
        unsafe {
            let low = std::slice::from_raw_parts(low.as_ptr().cast::<Fp128>(), n);
            let t_lo: &[Fp128; 256] = &*(t_lo.as_ptr().cast());
            let t_hi: &[Fp128; 256] = &*(t_hi.as_ptr().cast());
            let v = pair_q2_split16_fp128(ls, hs, low, t_lo, t_hi);
            *(&raw const v).cast::<E>()
        }
    } else {
        unreachable!("called only when enabled_for::<E>()")
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512ifma")]
unsafe fn pair_q2_split16_ext2(
    ls: &[u16],
    hs: &[u16],
    low: &[Ext2],
    t_lo: &[Ext2; 256],
    t_hi: &[Ext2; 256],
) -> Ext2 {
    let n = low.len();
    let lsp = ls.as_ptr();
    let hsp = hs.as_ptr();
    let tlp = t_lo.as_ptr().cast::<u64>();
    let thp = t_hi.as_ptr().cast::<u64>();
    let wp = low.as_ptr().cast::<u64>();
    let mut tot = Ext2Acc::default();
    let mut i = 0;
    while i + 8 <= n {
        let end = (i + 1024).min(n & !7);
        let mut acc = Ext2ProdAcc::zero();
        while i < end {
            // SAFETY: `i + 8 <= n` and table indices < 256.
            let ((hl_a, hl_b), (ll_a, ll_b), (hh_a, hh_b), (lh_a, lh_b), (w0, w1)) = unsafe {
                let mut ll = [0usize; 8];
                let mut lh = [0usize; 8];
                let mut hl = [0usize; 8];
                let mut hh = [0usize; 8];
                for j in 0..8 {
                    let l = usize::from(*lsp.add(i + j));
                    let h = usize::from(*hsp.add(i + j));
                    ll[j] = l & 0xFF;
                    lh[j] = l >> 8;
                    hl[j] = h & 0xFF;
                    hh[j] = h >> 8;
                }
                (
                    gather8_raw(tlp, hl),
                    gather8_raw(tlp, ll),
                    gather8_raw(thp, hh),
                    gather8_raw(thp, lh),
                    load8_pairs(wp.add(2 * i)),
                )
            };
            let da = add_fp64(sub_fp64(hl_a, ll_a), sub_fp64(hh_a, lh_a));
            let db = add_fp64(sub_fp64(hl_b, ll_b), sub_fp64(hh_b, lh_b));
            let ev = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
            let od = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);
            let d0 = _mm512_permutex2var_epi64(da, ev, db);
            let d1 = _mm512_permutex2var_epi64(da, od, db);
            let (s0, s1, ss) = square8_ext2_with_sum(d0, d1);
            acc.add_product_with_sum(w0, w1, s0, s1, ss);
            i += 8;
        }
        acc.flush_into(&mut tot);
    }
    while i < n {
        let (lu, hu) = (usize::from(ls[i]), usize::from(hs[i]));
        let d = (t_lo[hu & 0xFF] - t_lo[lu & 0xFF]) + (t_hi[hu >> 8] - t_hi[lu >> 8]);
        Ext2::acc_product(&mut tot, low[i], d.square());
        i += 1;
    }
    Ext2::acc_value(tot)
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512ifma")]
unsafe fn pair_q2_split16_fp128(
    ls: &[u16],
    hs: &[u16],
    low: &[Fp128],
    t_lo: &[Fp128; 256],
    t_hi: &[Fp128; 256],
) -> Fp128 {
    let n = low.len();
    let lsp = ls.as_ptr();
    let hsp = hs.as_ptr();
    let tlp = t_lo.as_ptr().cast::<u64>();
    let thp = t_hi.as_ptr().cast::<u64>();
    let wp = low.as_ptr().cast::<u64>();
    let mut tot = Fp128Acc::default();
    let mut i = 0;
    while i + 8 <= n {
        let end = (i + 1024).min(n & !7);
        let mut acc = Fp128IfmaAcc::zero();
        while i < end {
            // SAFETY: `i + 8 <= n` and table indices < 256.
            let ((hl_l, hl_h), (ll_l, ll_h), (hh_l, hh_h), (lh_l, lh_h), (w_l, w_h)) = unsafe {
                let mut ll = [0usize; 8];
                let mut lh = [0usize; 8];
                let mut hl = [0usize; 8];
                let mut hh = [0usize; 8];
                for j in 0..8 {
                    let l = usize::from(*lsp.add(i + j));
                    let h = usize::from(*hsp.add(i + j));
                    ll[j] = l & 0xFF;
                    lh[j] = l >> 8;
                    hl[j] = h & 0xFF;
                    hh[j] = h >> 8;
                }
                (
                    gather8_table(tlp, hl),
                    gather8_table(tlp, ll),
                    gather8_table(thp, hh),
                    gather8_table(thp, lh),
                    load8_pairs(wp.add(2 * i)),
                )
            };
            let (dl_l, dl_h) = sub_fp128(hl_l, hl_h, ll_l, ll_h);
            let (dh_l, dh_h) = sub_fp128(hh_l, hh_h, lh_l, lh_h);
            let (d_l, d_h) = add_fp128(dl_l, dl_h, dh_l, dh_h);
            let (s0, s1, s2) = square8_fp128_limbs(d_l, d_h);
            acc.add_product_limbs(w_l, w_h, s0, s1, s2);
            i += 8;
        }
        acc.flush_into(&mut tot);
    }
    while i < n {
        let (lu, hu) = (usize::from(ls[i]), usize::from(hs[i]));
        let d = (t_lo[hu & 0xFF] - t_lo[lu & 0xFF]) + (t_hi[hu >> 8] - t_hi[lu >> 8]);
        Fp128::acc_product(&mut tot, low[i], d.square());
        i += 1;
    }
    Fp128::acc_value(tot)
}

/// Vectorized Baseline Round 4->5 fused `xs` creation + Round 5 `eq_q2` inner
/// block, writing directly into `xlo` and `xhi` sinks (zero pre-zeroing or
/// intermediate copies).
#[allow(clippy::too_many_arguments)]
pub fn pair_fold_q2_split16_block<E: Field>(
    l0s: &[u16],
    h0s: &[u16],
    l1s: &[u16],
    h1s: &[u16],
    low: &[E],
    l_lo: &[E; 256],
    l_hi: &[E; 256],
    r_lo: &[E; 256],
    r_hi: &[E; 256],
    xlo: &mut par::Sink<'_, E>,
    xhi: &mut par::Sink<'_, E>,
) -> E {
    let n = low.len();
    assert!(l0s.len() == n && h0s.len() == n && l1s.len() == n && h1s.len() == n);
    if TypeId::of::<E>() == TypeId::of::<Ext2>() {
        let dst0 = xlo.spare_ptr_mut(n).cast::<Ext2>();
        let dst1 = xhi.spare_ptr_mut(n).cast::<Ext2>();
        // SAFETY: `TypeId` confirmed `E == Ext2`, `dst0`/`dst1` have room for `n` elements,
        // and `pair_fold_q2_split16_ext2` writes all `n` slots before we advance.
        unsafe {
            let low = std::slice::from_raw_parts(low.as_ptr().cast::<Ext2>(), n);
            let l_lo: &[Ext2; 256] = &*(l_lo.as_ptr().cast());
            let l_hi: &[Ext2; 256] = &*(l_hi.as_ptr().cast());
            let r_lo: &[Ext2; 256] = &*(r_lo.as_ptr().cast());
            let r_hi: &[Ext2; 256] = &*(r_hi.as_ptr().cast());
            let v = pair_fold_q2_split16_ext2(
                l0s, h0s, l1s, h1s, low, l_lo, l_hi, r_lo, r_hi, dst0, dst1,
            );
            xlo.advance(n);
            xhi.advance(n);
            *(&raw const v).cast::<E>()
        }
    } else if TypeId::of::<E>() == TypeId::of::<Fp128>() {
        let dst0 = xlo.spare_ptr_mut(n).cast::<Fp128>();
        let dst1 = xhi.spare_ptr_mut(n).cast::<Fp128>();
        // SAFETY: `TypeId` confirmed `E == Fp128`, `dst0`/`dst1` have room for `n` elements,
        // and `pair_fold_q2_split16_fp128` writes all `n` slots before we advance.
        unsafe {
            let low = std::slice::from_raw_parts(low.as_ptr().cast::<Fp128>(), n);
            let l_lo: &[Fp128; 256] = &*(l_lo.as_ptr().cast());
            let l_hi: &[Fp128; 256] = &*(l_hi.as_ptr().cast());
            let r_lo: &[Fp128; 256] = &*(r_lo.as_ptr().cast());
            let r_hi: &[Fp128; 256] = &*(r_hi.as_ptr().cast());
            let v = pair_fold_q2_split16_fp128(
                l0s, h0s, l1s, h1s, low, l_lo, l_hi, r_lo, r_hi, dst0, dst1,
            );
            xlo.advance(n);
            xhi.advance(n);
            *(&raw const v).cast::<E>()
        }
    } else {
        unreachable!("called only when enabled_for::<E>()")
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512ifma")]
#[allow(clippy::too_many_arguments)]
unsafe fn pair_fold_q2_split16_ext2(
    l0s: &[u16],
    h0s: &[u16],
    l1s: &[u16],
    h1s: &[u16],
    low: &[Ext2],
    l_lo: &[Ext2; 256],
    l_hi: &[Ext2; 256],
    r_lo: &[Ext2; 256],
    r_hi: &[Ext2; 256],
    dst0: *mut Ext2,
    dst1: *mut Ext2,
) -> Ext2 {
    let n = low.len();
    let l0p = l0s.as_ptr();
    let h0p = h0s.as_ptr();
    let l1p = l1s.as_ptr();
    let h1p = h1s.as_ptr();
    let llp = l_lo.as_ptr().cast::<u64>();
    let lhp = l_hi.as_ptr().cast::<u64>();
    let rlp = r_lo.as_ptr().cast::<u64>();
    let rhp = r_hi.as_ptr().cast::<u64>();
    let wp = low.as_ptr().cast::<u64>();
    let d0p = dst0.cast::<u64>();
    let d1p = dst1.cast::<u64>();
    let mut tot = Ext2Acc::default();
    let mut i = 0;
    while i + 8 <= n {
        let end = (i + 1024).min(n & !7);
        let mut acc = Ext2ProdAcc::zero();
        while i < end {
            // SAFETY: `i + 8 <= n`, table indices < 256, `d0p`/`d1p` address `2 * n` writable u64s.
            let (da, db, w0, w1) = unsafe {
                let mut a_ll = [0usize; 8];
                let mut a_lh = [0usize; 8];
                let mut a_rl = [0usize; 8];
                let mut a_rh = [0usize; 8];
                for j in 0..8 {
                    let l0 = usize::from(*l0p.add(i + j));
                    let h0 = usize::from(*h0p.add(i + j));
                    a_ll[j] = l0 & 0xFF;
                    a_lh[j] = l0 >> 8;
                    a_rl[j] = h0 & 0xFF;
                    a_rh[j] = h0 >> 8;
                }
                let (pa, pb) = gather8_raw(llp, a_ll);
                let (qa, qb) = gather8_raw(lhp, a_lh);
                let (ua, ub) = gather8_raw(rlp, a_rl);
                let (za, zb) = gather8_raw(rhp, a_rh);
                let v0a = sum4_fp64(pa, qa, ua, za);
                let v0b = sum4_fp64(pb, qb, ub, zb);
                _mm512_storeu_si512(d0p.add(2 * i).cast(), v0a);
                _mm512_storeu_si512(d0p.add(2 * i + 8).cast(), v0b);

                let mut b_ll = [0usize; 8];
                let mut b_lh = [0usize; 8];
                let mut b_rl = [0usize; 8];
                let mut b_rh = [0usize; 8];
                for j in 0..8 {
                    let l1 = usize::from(*l1p.add(i + j));
                    let h1 = usize::from(*h1p.add(i + j));
                    b_ll[j] = l1 & 0xFF;
                    b_lh[j] = l1 >> 8;
                    b_rl[j] = h1 & 0xFF;
                    b_rh[j] = h1 >> 8;
                }
                let (pa, pb) = gather8_raw(llp, b_ll);
                let (qa, qb) = gather8_raw(lhp, b_lh);
                let (ua, ub) = gather8_raw(rlp, b_rl);
                let (za, zb) = gather8_raw(rhp, b_rh);
                let v1a = sum4_fp64(pa, qa, ua, za);
                let v1b = sum4_fp64(pb, qb, ub, zb);
                _mm512_storeu_si512(d1p.add(2 * i).cast(), v1a);
                _mm512_storeu_si512(d1p.add(2 * i + 8).cast(), v1b);

                let (w0, w1) = load8_pairs(wp.add(2 * i));
                (sub_fp64(v1a, v0a), sub_fp64(v1b, v0b), w0, w1)
            };
            let ev = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
            let od = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);
            let (s0, s1, ss) = square8_ext2_with_sum(
                _mm512_permutex2var_epi64(da, ev, db),
                _mm512_permutex2var_epi64(da, od, db),
            );
            acc.add_product_with_sum(w0, w1, s0, s1, ss);
            i += 8;
        }
        acc.flush_into(&mut tot);
    }
    while i < n {
        let (l0, h0) = (usize::from(l0s[i]), usize::from(h0s[i]));
        let (l1, h1) = (usize::from(l1s[i]), usize::from(h1s[i]));
        let v0 = (l_lo[l0 & 0xFF] + l_hi[l0 >> 8]) + (r_lo[h0 & 0xFF] + r_hi[h0 >> 8]);
        let v1 = (l_lo[l1 & 0xFF] + l_hi[l1 >> 8]) + (r_lo[h1 & 0xFF] + r_hi[h1 >> 8]);
        // SAFETY: `i < n` and `dst0`/`dst1` have `n` writable slots.
        unsafe {
            dst0.add(i).write(v0);
            dst1.add(i).write(v1);
        }
        let diff = v1 - v0;
        Ext2::acc_product(&mut tot, low[i], diff.square());
        i += 1;
    }
    Ext2::acc_value(tot)
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512ifma")]
#[allow(clippy::too_many_arguments)]
unsafe fn pair_fold_q2_split16_fp128(
    l0s: &[u16],
    h0s: &[u16],
    l1s: &[u16],
    h1s: &[u16],
    low: &[Fp128],
    l_lo: &[Fp128; 256],
    l_hi: &[Fp128; 256],
    r_lo: &[Fp128; 256],
    r_hi: &[Fp128; 256],
    dst0: *mut Fp128,
    dst1: *mut Fp128,
) -> Fp128 {
    let n = low.len();
    let l0p = l0s.as_ptr();
    let h0p = h0s.as_ptr();
    let l1p = l1s.as_ptr();
    let h1p = h1s.as_ptr();
    let llp = l_lo.as_ptr().cast::<u64>();
    let lhp = l_hi.as_ptr().cast::<u64>();
    let rlp = r_lo.as_ptr().cast::<u64>();
    let rhp = r_hi.as_ptr().cast::<u64>();
    let wp = low.as_ptr().cast::<u64>();
    let d0p = dst0.cast::<u64>();
    let d1p = dst1.cast::<u64>();
    let mut tot = Fp128Acc::default();
    let mut i = 0;
    while i + 8 <= n {
        let end = (i + 1024).min(n & !7);
        let mut acc = Fp128IfmaAcc::zero();
        while i < end {
            // SAFETY: `i + 8 <= n`, table indices < 256, `d0p`/`d1p` address `2 * n` writable u64s.
            let (v0_l, v0_h, v1_l, v1_h, w_l, w_h) = unsafe {
                let mut a_ll = [0usize; 8];
                let mut a_lh = [0usize; 8];
                let mut a_rl = [0usize; 8];
                let mut a_rh = [0usize; 8];
                for j in 0..8 {
                    let l0 = usize::from(*l0p.add(i + j));
                    let h0 = usize::from(*h0p.add(i + j));
                    a_ll[j] = l0 & 0xFF;
                    a_lh[j] = l0 >> 8;
                    a_rl[j] = h0 & 0xFF;
                    a_rh[j] = h0 >> 8;
                }
                let (p_l, p_h) = gather8_table(llp, a_ll);
                let (q_l, q_h) = gather8_table(lhp, a_lh);
                let (u_l, u_h) = gather8_table(rlp, a_rl);
                let (z_l, z_h) = gather8_table(rhp, a_rh);
                let (v0_l, v0_h) = sum4_fp128(p_l, p_h, q_l, q_h, u_l, u_h, z_l, z_h);
                store8_pairs(d0p.add(2 * i), v0_l, v0_h);

                let mut b_ll = [0usize; 8];
                let mut b_lh = [0usize; 8];
                let mut b_rl = [0usize; 8];
                let mut b_rh = [0usize; 8];
                for j in 0..8 {
                    let l1 = usize::from(*l1p.add(i + j));
                    let h1 = usize::from(*h1p.add(i + j));
                    b_ll[j] = l1 & 0xFF;
                    b_lh[j] = l1 >> 8;
                    b_rl[j] = h1 & 0xFF;
                    b_rh[j] = h1 >> 8;
                }
                let (p_l, p_h) = gather8_table(llp, b_ll);
                let (q_l, q_h) = gather8_table(lhp, b_lh);
                let (u_l, u_h) = gather8_table(rlp, b_rl);
                let (z_l, z_h) = gather8_table(rhp, b_rh);
                let (v1_l, v1_h) = sum4_fp128(p_l, p_h, q_l, q_h, u_l, u_h, z_l, z_h);
                store8_pairs(d1p.add(2 * i), v1_l, v1_h);

                let (w_l, w_h) = load8_pairs(wp.add(2 * i));
                (v0_l, v0_h, v1_l, v1_h, w_l, w_h)
            };
            let (d_l, d_h) = sub_fp128(v1_l, v1_h, v0_l, v0_h);
            let (s0, s1, s2) = square8_fp128_limbs(d_l, d_h);
            acc.add_product_limbs(w_l, w_h, s0, s1, s2);
            i += 8;
        }
        acc.flush_into(&mut tot);
    }
    while i < n {
        let (l0, h0) = (usize::from(l0s[i]), usize::from(h0s[i]));
        let (l1, h1) = (usize::from(l1s[i]), usize::from(h1s[i]));
        let v0 = (l_lo[l0 & 0xFF] + l_hi[l0 >> 8]) + (r_lo[h0 & 0xFF] + r_hi[h0 >> 8]);
        let v1 = (l_lo[l1 & 0xFF] + l_hi[l1 >> 8]) + (r_lo[h1 & 0xFF] + r_hi[h1 >> 8]);
        // SAFETY: `i < n` and `dst0`/`dst1` have `n` writable slots.
        unsafe {
            dst0.add(i).write(v0);
            dst1.add(i).write(v1);
        }
        let diff = v1 - v0;
        Fp128::acc_product(&mut tot, low[i], diff.square());
        i += 1;
    }
    Fp128::acc_value(tot)
}

/// Vectorized Baseline Round 3 `s_blocks` inner block using the 256-entry
/// L1D-resident table for 8-bit patterns (and 4-round `histogram_round_q` `j = 3`).
pub fn pair_q2_u8_block<E: Field>(ls: &[u8], hs: &[u8], low: &[E], table: &[E; 256]) -> E {
    let n = low.len();
    assert!(ls.len() == n && hs.len() == n);
    if TypeId::of::<E>() == TypeId::of::<Ext2>() {
        // SAFETY: `TypeId` confirmed `E == Ext2` and the caller checked IFMA support.
        unsafe {
            let low = std::slice::from_raw_parts(low.as_ptr().cast::<Ext2>(), n);
            let table: &[Ext2; 256] = &*(table.as_ptr().cast());
            let v = pair_q2_u8_ext2(ls, hs, low, table);
            *(&raw const v).cast::<E>()
        }
    } else if TypeId::of::<E>() == TypeId::of::<Fp128>() {
        // SAFETY: `TypeId` confirmed `E == Fp128` and the caller checked IFMA support.
        unsafe {
            let low = std::slice::from_raw_parts(low.as_ptr().cast::<Fp128>(), n);
            let table: &[Fp128; 256] = &*(table.as_ptr().cast());
            let v = pair_q2_u8_fp128(ls, hs, low, table);
            *(&raw const v).cast::<E>()
        }
    } else {
        unreachable!("called only when enabled_for::<E>()")
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512ifma")]
unsafe fn pair_q2_u8_ext2(ls: &[u8], hs: &[u8], low: &[Ext2], table: &[Ext2; 256]) -> Ext2 {
    let n = low.len();
    let lsp = ls.as_ptr();
    let hsp = hs.as_ptr();
    let tp = table.as_ptr().cast::<u64>();
    let wp = low.as_ptr().cast::<u64>();
    let mut tot = Ext2Acc::default();
    let mut i = 0;
    while i + 8 <= n {
        let end = (i + 1024).min(n & !7);
        let mut acc = Ext2ProdAcc::zero();
        while i < end {
            // SAFETY: `i + 8 <= n` and u8 indices < 256.
            let ((ha, hb), (la, lb), (w0, w1)) = unsafe {
                let mut l_id = [0usize; 8];
                let mut h_id = [0usize; 8];
                for j in 0..8 {
                    l_id[j] = usize::from(*lsp.add(i + j));
                    h_id[j] = usize::from(*hsp.add(i + j));
                }
                (
                    gather8_raw(tp, h_id),
                    gather8_raw(tp, l_id),
                    load8_pairs(wp.add(2 * i)),
                )
            };
            let da = sub_fp64(ha, la);
            let db = sub_fp64(hb, lb);
            let ev = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
            let od = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);
            let d0 = _mm512_permutex2var_epi64(da, ev, db);
            let d1 = _mm512_permutex2var_epi64(da, od, db);
            let (s0, s1, ss) = square8_ext2_with_sum(d0, d1);
            acc.add_product_with_sum(w0, w1, s0, s1, ss);
            i += 8;
        }
        acc.flush_into(&mut tot);
    }
    while i < n {
        let d = table[usize::from(hs[i])] - table[usize::from(ls[i])];
        Ext2::acc_product(&mut tot, low[i], d.square());
        i += 1;
    }
    Ext2::acc_value(tot)
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512ifma")]
unsafe fn pair_q2_u8_fp128(ls: &[u8], hs: &[u8], low: &[Fp128], table: &[Fp128; 256]) -> Fp128 {
    let n = low.len();
    let lsp = ls.as_ptr();
    let hsp = hs.as_ptr();
    let tp = table.as_ptr().cast::<u64>();
    let wp = low.as_ptr().cast::<u64>();
    let mut tot = Fp128Acc::default();
    let mut i = 0;
    while i + 8 <= n {
        let end = (i + 1024).min(n & !7);
        let mut acc = Fp128IfmaAcc::zero();
        while i < end {
            // SAFETY: `i + 8 <= n` and u8 indices < 256.
            let ((hl, hh), (ll, lh), (w_l, w_h)) = unsafe {
                let mut l_id = [0usize; 8];
                let mut h_id = [0usize; 8];
                for j in 0..8 {
                    l_id[j] = usize::from(*lsp.add(i + j));
                    h_id[j] = usize::from(*hsp.add(i + j));
                }
                (
                    gather8_table(tp, h_id),
                    gather8_table(tp, l_id),
                    load8_pairs(wp.add(2 * i)),
                )
            };
            let (d_l, d_h) = sub_fp128(hl, hh, ll, lh);
            let (s0, s1, s2) = square8_fp128_limbs(d_l, d_h);
            acc.add_product_limbs(w_l, w_h, s0, s1, s2);
            i += 8;
        }
        acc.flush_into(&mut tot);
    }
    while i < n {
        let d = table[usize::from(hs[i])] - table[usize::from(ls[i])];
        Fp128::acc_product(&mut tot, low[i], d.square());
        i += 1;
    }
    Fp128::acc_value(tot)
}

/// Vectorized Baseline Round 3->4 fused `xs` creation + Round 4 `eq_q2` inner
/// block for 8-bit patterns.
#[allow(clippy::too_many_arguments)]
pub fn pair_fold_q2_u8_block<E: Field>(
    l0s: &[u8],
    h0s: &[u8],
    l1s: &[u8],
    h1s: &[u8],
    low: &[E],
    left: &[E; 256],
    right: &[E; 256],
    xlo: &mut par::Sink<'_, E>,
    xhi: &mut par::Sink<'_, E>,
) -> E {
    let n = low.len();
    assert!(l0s.len() == n && h0s.len() == n && l1s.len() == n && h1s.len() == n);
    if TypeId::of::<E>() == TypeId::of::<Ext2>() {
        let dst0 = xlo.spare_ptr_mut(n).cast::<Ext2>();
        let dst1 = xhi.spare_ptr_mut(n).cast::<Ext2>();
        // SAFETY: `TypeId` confirmed `E == Ext2` and sinks have room for `n` elements.
        unsafe {
            let low = std::slice::from_raw_parts(low.as_ptr().cast::<Ext2>(), n);
            let left: &[Ext2; 256] = &*(left.as_ptr().cast());
            let right: &[Ext2; 256] = &*(right.as_ptr().cast());
            let v = pair_fold_q2_u8_ext2(l0s, h0s, l1s, h1s, low, left, right, dst0, dst1);
            xlo.advance(n);
            xhi.advance(n);
            *(&raw const v).cast::<E>()
        }
    } else if TypeId::of::<E>() == TypeId::of::<Fp128>() {
        let dst0 = xlo.spare_ptr_mut(n).cast::<Fp128>();
        let dst1 = xhi.spare_ptr_mut(n).cast::<Fp128>();
        // SAFETY: `TypeId` confirmed `E == Fp128` and sinks have room for `n` elements.
        unsafe {
            let low = std::slice::from_raw_parts(low.as_ptr().cast::<Fp128>(), n);
            let left: &[Fp128; 256] = &*(left.as_ptr().cast());
            let right: &[Fp128; 256] = &*(right.as_ptr().cast());
            let v = pair_fold_q2_u8_fp128(l0s, h0s, l1s, h1s, low, left, right, dst0, dst1);
            xlo.advance(n);
            xhi.advance(n);
            *(&raw const v).cast::<E>()
        }
    } else {
        unreachable!("called only when enabled_for::<E>()")
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512ifma")]
#[allow(clippy::too_many_arguments)]
unsafe fn pair_fold_q2_u8_ext2(
    l0s: &[u8],
    h0s: &[u8],
    l1s: &[u8],
    h1s: &[u8],
    low: &[Ext2],
    left: &[Ext2; 256],
    right: &[Ext2; 256],
    dst0: *mut Ext2,
    dst1: *mut Ext2,
) -> Ext2 {
    let n = low.len();
    let l0p = l0s.as_ptr();
    let h0p = h0s.as_ptr();
    let l1p = l1s.as_ptr();
    let h1p = h1s.as_ptr();
    let lp = left.as_ptr().cast::<u64>();
    let rp = right.as_ptr().cast::<u64>();
    let wp = low.as_ptr().cast::<u64>();
    let d0p = dst0.cast::<u64>();
    let d1p = dst1.cast::<u64>();
    let mut tot = Ext2Acc::default();
    let mut i = 0;
    while i + 8 <= n {
        let end = (i + 1024).min(n & !7);
        let mut acc = Ext2ProdAcc::zero();
        while i < end {
            // SAFETY: `i + 8 <= n`, u8 indices < 256, `d0p`/`d1p` have `2 * n` writable u64s.
            let (da, db, w0, w1) = unsafe {
                let mut a_l = [0usize; 8];
                let mut a_r = [0usize; 8];
                for j in 0..8 {
                    a_l[j] = usize::from(*l0p.add(i + j));
                    a_r[j] = usize::from(*h0p.add(i + j));
                }
                let (pa, pb) = gather8_raw(lp, a_l);
                let (ua, ub) = gather8_raw(rp, a_r);
                let v0a = add_fp64(pa, ua);
                let v0b = add_fp64(pb, ub);
                _mm512_storeu_si512(d0p.add(2 * i).cast(), v0a);
                _mm512_storeu_si512(d0p.add(2 * i + 8).cast(), v0b);

                let mut b_l = [0usize; 8];
                let mut b_r = [0usize; 8];
                for j in 0..8 {
                    b_l[j] = usize::from(*l1p.add(i + j));
                    b_r[j] = usize::from(*h1p.add(i + j));
                }
                let (pa, pb) = gather8_raw(lp, b_l);
                let (ua, ub) = gather8_raw(rp, b_r);
                let v1a = add_fp64(pa, ua);
                let v1b = add_fp64(pb, ub);
                _mm512_storeu_si512(d1p.add(2 * i).cast(), v1a);
                _mm512_storeu_si512(d1p.add(2 * i + 8).cast(), v1b);

                let (w0, w1) = load8_pairs(wp.add(2 * i));
                (sub_fp64(v1a, v0a), sub_fp64(v1b, v0b), w0, w1)
            };
            let ev = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
            let od = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);
            let (s0, s1, ss) = square8_ext2_with_sum(
                _mm512_permutex2var_epi64(da, ev, db),
                _mm512_permutex2var_epi64(da, od, db),
            );
            acc.add_product_with_sum(w0, w1, s0, s1, ss);
            i += 8;
        }
        acc.flush_into(&mut tot);
    }
    while i < n {
        let v0 = left[usize::from(l0s[i])] + right[usize::from(h0s[i])];
        let v1 = left[usize::from(l1s[i])] + right[usize::from(h1s[i])];
        // SAFETY: `i < n` and `dst0`/`dst1` have `n` writable slots.
        unsafe {
            dst0.add(i).write(v0);
            dst1.add(i).write(v1);
        }
        let diff = v1 - v0;
        Ext2::acc_product(&mut tot, low[i], diff.square());
        i += 1;
    }
    Ext2::acc_value(tot)
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512ifma")]
#[allow(clippy::too_many_arguments)]
unsafe fn pair_fold_q2_u8_fp128(
    l0s: &[u8],
    h0s: &[u8],
    l1s: &[u8],
    h1s: &[u8],
    low: &[Fp128],
    left: &[Fp128; 256],
    right: &[Fp128; 256],
    dst0: *mut Fp128,
    dst1: *mut Fp128,
) -> Fp128 {
    let n = low.len();
    let l0p = l0s.as_ptr();
    let h0p = h0s.as_ptr();
    let l1p = l1s.as_ptr();
    let h1p = h1s.as_ptr();
    let lp = left.as_ptr().cast::<u64>();
    let rp = right.as_ptr().cast::<u64>();
    let wp = low.as_ptr().cast::<u64>();
    let d0p = dst0.cast::<u64>();
    let d1p = dst1.cast::<u64>();
    let mut tot = Fp128Acc::default();
    let mut i = 0;
    while i + 8 <= n {
        let end = (i + 1024).min(n & !7);
        let mut acc = Fp128IfmaAcc::zero();
        while i < end {
            // SAFETY: `i + 8 <= n`, u8 indices < 256, `d0p`/`d1p` have `2 * n` writable u64s.
            let (v0_l, v0_h, v1_l, v1_h, w_l, w_h) = unsafe {
                let mut a_l = [0usize; 8];
                let mut a_r = [0usize; 8];
                for j in 0..8 {
                    a_l[j] = usize::from(*l0p.add(i + j));
                    a_r[j] = usize::from(*h0p.add(i + j));
                }
                let (p_l, p_h) = gather8_table(lp, a_l);
                let (u_l, u_h) = gather8_table(rp, a_r);
                let (v0_l, v0_h) = add_fp128(p_l, p_h, u_l, u_h);
                store8_pairs(d0p.add(2 * i), v0_l, v0_h);

                let mut b_l = [0usize; 8];
                let mut b_r = [0usize; 8];
                for j in 0..8 {
                    b_l[j] = usize::from(*l1p.add(i + j));
                    b_r[j] = usize::from(*h1p.add(i + j));
                }
                let (p_l, p_h) = gather8_table(lp, b_l);
                let (u_l, u_h) = gather8_table(rp, b_r);
                let (v1_l, v1_h) = add_fp128(p_l, p_h, u_l, u_h);
                store8_pairs(d1p.add(2 * i), v1_l, v1_h);

                let (w_l, w_h) = load8_pairs(wp.add(2 * i));
                (v0_l, v0_h, v1_l, v1_h, w_l, w_h)
            };
            let (d_l, d_h) = sub_fp128(v1_l, v1_h, v0_l, v0_h);
            let (s0, s1, s2) = square8_fp128_limbs(d_l, d_h);
            acc.add_product_limbs(w_l, w_h, s0, s1, s2);
            i += 8;
        }
        acc.flush_into(&mut tot);
    }
    while i < n {
        let v0 = left[usize::from(l0s[i])] + right[usize::from(h0s[i])];
        let v1 = left[usize::from(l1s[i])] + right[usize::from(h1s[i])];
        // SAFETY: `i < n` and `dst0`/`dst1` have `n` writable slots.
        unsafe {
            dst0.add(i).write(v0);
            dst1.add(i).write(v1);
        }
        let diff = v1 - v0;
        Fp128::acc_product(&mut tot, low[i], diff.square());
        i += 1;
    }
    Fp128::acc_value(tot)
}

/// Vectorized `weighted_defect_coefficients` chunk for FastBool level 0.
pub fn weighted_defect_chunk<E: Field>(
    x_lo: &[E],
    x_hi: &[E],
    c_lo: &[E],
    c_hi: &[E],
) -> (E, E) {
    let n = x_lo.len();
    assert!(x_hi.len() == n && c_lo.len() == n && c_hi.len() == n);
    if TypeId::of::<E>() == TypeId::of::<Ext2>() {
        // SAFETY: `TypeId` confirmed `E == Ext2` and the caller checked IFMA support.
        unsafe {
            let x_lo = std::slice::from_raw_parts(x_lo.as_ptr().cast::<Ext2>(), n);
            let x_hi = std::slice::from_raw_parts(x_hi.as_ptr().cast::<Ext2>(), n);
            let c_lo = std::slice::from_raw_parts(c_lo.as_ptr().cast::<Ext2>(), n);
            let c_hi = std::slice::from_raw_parts(c_hi.as_ptr().cast::<Ext2>(), n);
            let (q0, q2) = weighted_defect_ext2(x_lo, x_hi, c_lo, c_hi);
            (*(&raw const q0).cast::<E>(), *(&raw const q2).cast::<E>())
        }
    } else if TypeId::of::<E>() == TypeId::of::<Fp128>() {
        // SAFETY: `TypeId` confirmed `E == Fp128` and the caller checked IFMA support.
        unsafe {
            let x_lo = std::slice::from_raw_parts(x_lo.as_ptr().cast::<Fp128>(), n);
            let x_hi = std::slice::from_raw_parts(x_hi.as_ptr().cast::<Fp128>(), n);
            let c_lo = std::slice::from_raw_parts(c_lo.as_ptr().cast::<Fp128>(), n);
            let c_hi = std::slice::from_raw_parts(c_hi.as_ptr().cast::<Fp128>(), n);
            let (q0, q2) = weighted_defect_fp128(x_lo, x_hi, c_lo, c_hi);
            (*(&raw const q0).cast::<E>(), *(&raw const q2).cast::<E>())
        }
    } else {
        unreachable!("called only when enabled_for::<E>()")
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512ifma")]
unsafe fn weighted_defect_ext2(
    x_lo: &[Ext2],
    x_hi: &[Ext2],
    c_lo: &[Ext2],
    c_hi: &[Ext2],
) -> (Ext2, Ext2) {
    let n = x_lo.len();
    let xlp = x_lo.as_ptr().cast::<u64>();
    let xhp = x_hi.as_ptr().cast::<u64>();
    let clp = c_lo.as_ptr().cast::<u64>();
    let chp = c_hi.as_ptr().cast::<u64>();
    let one = _mm512_set1_epi64(1);
    let mut t0 = Ext2Acc::default();
    let mut t2 = Ext2Acc::default();
    let mut a0 = Ext2ProdAcc::zero();
    let mut a2 = Ext2ProdAcc::zero();
    let mut lin0 = _mm512_setzero_si512();
    let mut lin1 = _mm512_setzero_si512();
    let mut k0 = _mm512_setzero_si512();
    let mut k1 = _mm512_setzero_si512();
    let mut i = 0;
    let mut step = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n`.
        let ((x0, x1), (y0, y1), (ca0, ca1), (cb0, cb1)) = unsafe {
            (
                load8_pairs(xlp.add(2 * i)),
                load8_pairs(xhp.add(2 * i)),
                load8_pairs(clp.add(2 * i)),
                load8_pairs(chp.add(2 * i)),
            )
        };
        let s0 = _mm512_add_epi64(lin0, x0);
        k0 = _mm512_mask_add_epi64(k0, _mm512_cmplt_epu64_mask(s0, lin0), k0, one);
        lin0 = s0;
        let s1 = _mm512_add_epi64(lin1, x1);
        k1 = _mm512_mask_add_epi64(k1, _mm512_cmplt_epu64_mask(s1, lin1), k1, one);
        lin1 = s1;
        // x * (x + c) and dx * (dx + dc)
        a0.add_product(x0, x1, add_fp64(x0, ca0), add_fp64(x1, ca1));
        let dx0 = sub_fp64(y0, x0);
        let dx1 = sub_fp64(y1, x1);
        let dc0 = sub_fp64(cb0, ca0);
        let dc1 = sub_fp64(cb1, ca1);
        a2.add_product(dx0, dx1, add_fp64(dx0, dc0), add_fp64(dx1, dc1));
        i += 8;
        step += 1;
        if step == 128 {
            a0.flush_into(&mut t0);
            a2.flush_into(&mut t2);
            step = 0;
        }
    }
    a0.flush_into(&mut t0);
    a2.flush_into(&mut t2);
    let mut linear = flush_linear_ext2(lin0, lin1, k0, k1);
    while i < n {
        let x = x_lo[i];
        let dx = x_hi[i] - x;
        let dc = c_hi[i] - c_lo[i];
        Ext2::acc_square(&mut t0, x);
        Ext2::acc_product(&mut t0, x, c_lo[i]);
        Ext2::wide_add(&mut linear, x);
        Ext2::acc_square(&mut t2, dx);
        Ext2::acc_product(&mut t2, dx, dc);
        i += 1;
    }
    let _ = mul8_ext2; // keep helper available if needed
    (
        Ext2::acc_value(t0) - Ext2::wide_value(linear),
        Ext2::acc_value(t2),
    )
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512ifma")]
unsafe fn weighted_defect_fp128(
    x_lo: &[Fp128],
    x_hi: &[Fp128],
    c_lo: &[Fp128],
    c_hi: &[Fp128],
) -> (Fp128, Fp128) {
    let n = x_lo.len();
    let xlp = x_lo.as_ptr().cast::<u64>();
    let xhp = x_hi.as_ptr().cast::<u64>();
    let clp = c_lo.as_ptr().cast::<u64>();
    let chp = c_hi.as_ptr().cast::<u64>();
    let one = _mm512_set1_epi64(1);
    let mut t0 = Fp128Acc::default();
    let mut t2 = Fp128Acc::default();
    let mut a0 = Fp128IfmaAcc::zero();
    let mut a2 = Fp128IfmaAcc::zero();
    let mut lin_lo = _mm512_setzero_si512();
    let mut lin_hi = _mm512_setzero_si512();
    let mut k0 = _mm512_setzero_si512();
    let mut k1 = _mm512_setzero_si512();
    let mut i = 0;
    let mut step = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n`.
        let ((xl, xh), (yl, yh), (cal, cah), (cbl, cbh)) = unsafe {
            (
                load8_pairs(xlp.add(2 * i)),
                load8_pairs(xhp.add(2 * i)),
                load8_pairs(clp.add(2 * i)),
                load8_pairs(chp.add(2 * i)),
            )
        };
        let sl = _mm512_add_epi64(lin_lo, xl);
        k0 = _mm512_mask_add_epi64(k0, _mm512_cmplt_epu64_mask(sl, lin_lo), k0, one);
        lin_lo = sl;
        let sh = _mm512_add_epi64(lin_hi, xh);
        k1 = _mm512_mask_add_epi64(k1, _mm512_cmplt_epu64_mask(sh, lin_hi), k1, one);
        lin_hi = sh;
        let (xc_l, xc_h) = add_fp128(xl, xh, cal, cah);
        a0.add_product(xl, xh, xc_l, xc_h);
        let (dx_l, dx_h) = sub_fp128(yl, yh, xl, xh);
        let (dc_l, dc_h) = sub_fp128(cbl, cbh, cal, cah);
        let (dxdc_l, dxdc_h) = add_fp128(dx_l, dx_h, dc_l, dc_h);
        a2.add_product(dx_l, dx_h, dxdc_l, dxdc_h);
        i += 8;
        step += 1;
        if step == 128 {
            a0.flush_into(&mut t0);
            a2.flush_into(&mut t2);
            step = 0;
        }
    }
    a0.flush_into(&mut t0);
    a2.flush_into(&mut t2);
    let mut linear = flush_linear_fp128(lin_lo, lin_hi, k0, k1);
    while i < n {
        let x = x_lo[i];
        let dx = x_hi[i] - x;
        let dc = c_hi[i] - c_lo[i];
        Fp128::acc_square(&mut t0, x);
        Fp128::acc_product(&mut t0, x, c_lo[i]);
        Fp128::wide_add(&mut linear, x);
        Fp128::acc_square(&mut t2, dx);
        Fp128::acc_product(&mut t2, dx, dc);
        i += 1;
    }
    let _ = mul8_fp128; // keep helper available if needed
    (
        Fp128::acc_value(t0) - Fp128::wide_value(linear),
        Fp128::acc_value(t2),
    )
}

// ============================================================================
// Dot product kernels (`field::dot` and batched upper-core `dot_rows`)
// ============================================================================

/// `sum_i a[i] * b[i]` with 8-wide AVX-512 IFMA (`Ext2` or `Fp128`).
pub fn dot_slice<E: Field>(a: &[E], b: &[E]) -> E {
    assert_eq!(a.len(), b.len());
    if TypeId::of::<E>() == TypeId::of::<Ext2>() {
        // SAFETY: `E` is `Ext2`; caller checks `enabled_for::<E>()`.
        unsafe {
            let a = std::slice::from_raw_parts(a.as_ptr().cast::<Ext2>(), a.len());
            let b = std::slice::from_raw_parts(b.as_ptr().cast::<Ext2>(), b.len());
            let r = dot_ext2_inner(a, b);
            return std::mem::transmute_copy(&r);
        }
    }
    if TypeId::of::<E>() == TypeId::of::<Fp128>() {
        // SAFETY: `E` is `Fp128`; caller checks `enabled_for::<E>()`.
        unsafe {
            let a = std::slice::from_raw_parts(a.as_ptr().cast::<Fp128>(), a.len());
            let b = std::slice::from_raw_parts(b.as_ptr().cast::<Fp128>(), b.len());
            let r = dot_fp128_inner(a, b);
            return std::mem::transmute_copy(&r);
        }
    }
    unreachable!("avx512_ifma::dot_slice called for unsupported field");
}

/// For each row of length `eq.len()` in `rows`, append `dot(row, eq)` to `out`.
///
/// Processes 8 rows in parallel per lane so short rows (`radix = 8, 16, 32`)
/// share broadcasted `eq[a]` limbs with zero horizontal lane reductions.
pub fn dot_rows<E: Field>(rows: &[E], eq: &[E], out: &mut Vec<E>) {
    let radix = eq.len();
    assert!(radix > 0 && rows.len().is_multiple_of(radix));
    let n_rows = rows.len() / radix;
    out.reserve(n_rows);
    if TypeId::of::<E>() == TypeId::of::<Ext2>() {
        // SAFETY: `E` is `Ext2`; caller checks `enabled_for::<E>()`.
        unsafe {
            let rows = std::slice::from_raw_parts(rows.as_ptr().cast::<Ext2>(), rows.len());
            let eq = std::slice::from_raw_parts(eq.as_ptr().cast::<Ext2>(), eq.len());
            dot_rows_ext2_inner(rows, eq, |v| out.push(std::mem::transmute_copy(&v)));
            return;
        }
    }
    if TypeId::of::<E>() == TypeId::of::<Fp128>() {
        // SAFETY: `E` is `Fp128`; caller checks `enabled_for::<E>()`.
        unsafe {
            let rows = std::slice::from_raw_parts(rows.as_ptr().cast::<Fp128>(), rows.len());
            let eq = std::slice::from_raw_parts(eq.as_ptr().cast::<Fp128>(), eq.len());
            dot_rows_fp128_inner(rows, eq, |v| out.push(std::mem::transmute_copy(&v)));
            return;
        }
    }
    unreachable!("avx512_ifma::dot_rows called for unsupported field");
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512ifma")]
unsafe fn dot_ext2_inner(a: &[Ext2], b: &[Ext2]) -> Ext2 {
    let n = a.len();
    let ap = a.as_ptr().cast::<u64>();
    let bp = b.as_ptr().cast::<u64>();
    let mut scalar = Ext2Acc::default();
    let mut vec_acc = Ext2ProdAcc::zero();
    let mut i = 0usize;
    let mut step = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n`.
        let ((a0, a1), (b0, b1)) = unsafe { (load8_pairs(ap.add(2 * i)), load8_pairs(bp.add(2 * i))) };
        vec_acc.add_product(a0, a1, b0, b1);
        i += 8;
        step += 1;
        if step == 128 {
            vec_acc.flush_into(&mut scalar);
            step = 0;
        }
    }
    if step > 0 {
        vec_acc.flush_into(&mut scalar);
    }
    while i < n {
        Ext2::acc_product(&mut scalar, a[i], b[i]);
        i += 1;
    }
    Ext2::acc_value(scalar)
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512ifma")]
unsafe fn dot_fp128_inner(a: &[Fp128], b: &[Fp128]) -> Fp128 {
    let n = a.len();
    let ap = a.as_ptr().cast::<u64>();
    let bp = b.as_ptr().cast::<u64>();
    let mut scalar = Fp128Acc::default();
    let mut vec_acc = Fp128IfmaAcc::zero();
    let mut i = 0usize;
    let mut step = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n`.
        let ((al, ah), (bl, bh)) = unsafe { (load8_pairs(ap.add(2 * i)), load8_pairs(bp.add(2 * i))) };
        vec_acc.add_product(al, ah, bl, bh);
        i += 8;
        step += 1;
        if step == 128 {
            vec_acc.flush_into(&mut scalar);
            step = 0;
        }
    }
    if step > 0 {
        vec_acc.flush_into(&mut scalar);
    }
    while i < n {
        Fp128::acc_product(&mut scalar, a[i], b[i]);
        i += 1;
    }
    Fp128::acc_value(scalar)
}

/// Gather one 16-byte element at offset `a` from 8 strided rows starting at `base`.
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512ifma")]
#[inline]
unsafe fn load8_strided_pairs(base: *const u64, stride_u64: usize, a: usize) -> (__m512i, __m512i) {
    let ev = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
    let od = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);
    // SAFETY: caller ensures all 8 rows have at least `a + 1` elements.
    let (z03, z47) = unsafe {
        let off = 2 * a;
        let e0 = _mm_loadu_si128(base.add(off).cast());
        let e1 = _mm_loadu_si128(base.add(stride_u64 + off).cast());
        let e2 = _mm_loadu_si128(base.add(2 * stride_u64 + off).cast());
        let e3 = _mm_loadu_si128(base.add(3 * stride_u64 + off).cast());
        let e4 = _mm_loadu_si128(base.add(4 * stride_u64 + off).cast());
        let e5 = _mm_loadu_si128(base.add(5 * stride_u64 + off).cast());
        let e6 = _mm_loadu_si128(base.add(6 * stride_u64 + off).cast());
        let e7 = _mm_loadu_si128(base.add(7 * stride_u64 + off).cast());
        let y01 = _mm256_inserti128_si256(_mm256_castsi128_si256(e0), e1, 1);
        let y23 = _mm256_inserti128_si256(_mm256_castsi128_si256(e2), e3, 1);
        let y45 = _mm256_inserti128_si256(_mm256_castsi128_si256(e4), e5, 1);
        let y67 = _mm256_inserti128_si256(_mm256_castsi128_si256(e6), e7, 1);
        (
            _mm512_inserti64x4(_mm512_castsi256_si512(y01), y23, 1),
            _mm512_inserti64x4(_mm512_castsi256_si512(y45), y67, 1),
        )
    };
    (
        _mm512_permutex2var_epi64(z03, ev, z47),
        _mm512_permutex2var_epi64(z03, od, z47),
    )
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512ifma")]
unsafe fn flush_fp64_lanes(acc: &mut Fp64IfmaAcc, dst: &mut [Fp64Acc; 8]) {
    let mut a0 = [0u64; 8];
    let mut a1 = [0u64; 8];
    let mut a2 = [0u64; 8];
    // SAFETY: local 64-byte arrays.
    unsafe {
        _mm512_storeu_si512(a0.as_mut_ptr().cast(), acc.p0);
        _mm512_storeu_si512(a1.as_mut_ptr().cast(), acc.p1);
        _mm512_storeu_si512(a2.as_mut_ptr().cast(), acc.p2);
    }
    const C_SHL40: u128 = 59u128 << 40;
    for lane in 0..8 {
        dst[lane].add_wide(u128::from(a0[lane]) + (u128::from(a1[lane]) << 52));
        dst[lane].add_wide(u128::from(a2[lane]) * C_SHL40);
    }
    let z = _mm512_setzero_si512();
    acc.p0 = z;
    acc.p1 = z;
    acc.p2 = z;
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512ifma")]
unsafe fn dot_rows_ext2_inner(rows: &[Ext2], eq: &[Ext2], mut emit: impl FnMut(Ext2)) {
    let radix = eq.len();
    let n_rows = rows.len() / radix;
    let rp = rows.as_ptr().cast::<u64>();
    let stride_u64 = 2 * radix;
    let mut r = 0usize;
    while r + 8 <= n_rows {
        // SAFETY: `r + 8 <= n_rows`.
        let base = unsafe { rp.add(r * stride_u64) };
        let mut prod = Ext2ProdAcc::zero();
        let mut s00 = [Fp64Acc::default(); 8];
        let mut s11 = [Fp64Acc::default(); 8];
        let mut ss = [Fp64Acc::default(); 8];
        let mut step = 0usize;
        for (a, &e) in eq.iter().enumerate() {
            let (x0, x1) = load8_strided_pairs(base, stride_u64, a);
            let e0 = _mm512_set1_epi64(e.c0.value() as i64);
            let e1 = _mm512_set1_epi64(e.c1.value() as i64);
            let es = _mm512_set1_epi64((e.c0 + e.c1).value() as i64);
            prod.add_product_with_sum(x0, x1, e0, e1, es);
            step += 1;
            if step == 128 {
                flush_fp64_lanes(&mut prod.c00, &mut s00);
                flush_fp64_lanes(&mut prod.c11, &mut s11);
                flush_fp64_lanes(&mut prod.cs, &mut ss);
                step = 0;
            }
        }
        if step > 0 {
            flush_fp64_lanes(&mut prod.c00, &mut s00);
            flush_fp64_lanes(&mut prod.c11, &mut s11);
            flush_fp64_lanes(&mut prod.cs, &mut ss);
        }
        for lane in 0..8 {
            let v00 = Fp64::acc_value(s00[lane]);
            let v11 = Fp64::acc_value(s11[lane]);
            let vs = Fp64::acc_value(ss[lane]);
            emit(Ext2::new(v00 + v11 + v11, vs - v00 - v11));
        }
        r += 8;
    }
    while r < n_rows {
        emit(dot_ext2_inner(&rows[r * radix..(r + 1) * radix], eq));
        r += 1;
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512ifma")]
unsafe fn flush_fp128_lanes(acc: &mut Fp128IfmaAcc, dst: &mut [Fp128Acc; 8]) {
    let mut a0 = [0u64; 8];
    let mut a1 = [0u64; 8];
    let mut a2 = [0u64; 8];
    let mut a3 = [0u64; 8];
    let mut a4 = [0u64; 8];
    // SAFETY: local 64-byte arrays.
    unsafe {
        _mm512_storeu_si512(a0.as_mut_ptr().cast(), acc.p0);
        _mm512_storeu_si512(a1.as_mut_ptr().cast(), acc.p1);
        _mm512_storeu_si512(a2.as_mut_ptr().cast(), acc.p2);
        _mm512_storeu_si512(a3.as_mut_ptr().cast(), acc.p3);
        _mm512_storeu_si512(a4.as_mut_ptr().cast(), acc.p4);
    }
    for lane in 0..8 {
        let d = &mut dst[lane];
        let lo_part = u128::from(a0[lane]) + (u128::from(a1[lane]) << 52);
        let (s, c0) = d.lo.overflowing_add(lo_part);
        let (s, c1) = s.overflowing_add(u128::from(a2[lane] & 0x00FF_FFFF) << 104);
        d.lo = s;
        d.lo_carries += u64::from(c0) + u64::from(c1);

        let hi_part = u128::from(a2[lane] >> 24) + (u128::from(a3[lane]) << 28);
        let (h, c2) = d.hi.overflowing_add(hi_part);
        let (h, c3) = h.overflowing_add(u128::from(a4[lane] & 0xFFFF_FFFF_FFFF) << 80);
        d.hi = h;
        d.hi_carries += u64::from(c2) + u64::from(c3) + (a4[lane] >> 48);
    }
    let z = _mm512_setzero_si512();
    acc.p0 = z;
    acc.p1 = z;
    acc.p2 = z;
    acc.p3 = z;
    acc.p4 = z;
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512ifma")]
unsafe fn dot_rows_fp128_inner(rows: &[Fp128], eq: &[Fp128], mut emit: impl FnMut(Fp128)) {
    let radix = eq.len();
    let n_rows = rows.len() / radix;
    let rp = rows.as_ptr().cast::<u64>();
    let stride_u64 = 2 * radix;
    let mut r = 0usize;
    while r + 8 <= n_rows {
        // SAFETY: `r + 8 <= n_rows`.
        let base = unsafe { rp.add(r * stride_u64) };
        let mut acc = Fp128IfmaAcc::zero();
        let mut dst = [Fp128Acc::default(); 8];
        let mut step = 0usize;
        for (a, &e) in eq.iter().enumerate() {
            let (xl, xh) = load8_strided_pairs(base, stride_u64, a);
            let ec = Fp128FoldConsts::new(e);
            acc.add_product_limbs(xl, xh, ec.r0, ec.r1, ec.r2);
            step += 1;
            if step == 128 {
                flush_fp128_lanes(&mut acc, &mut dst);
                step = 0;
            }
        }
        if step > 0 {
            flush_fp128_lanes(&mut acc, &mut dst);
        }
        for lane in 0..8 {
            emit(Fp128::acc_value(dst[lane]));
        }
        r += 8;
    }
    while r < n_rows {
        emit(dot_fp128_inner(&rows[r * radix..(r + 1) * radix], eq));
        r += 1;
    }
}

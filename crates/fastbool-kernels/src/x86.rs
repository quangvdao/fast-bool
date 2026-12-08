//! Kernels shared by the x86 vector backends.
use fastbool_field::Field;
use std::arch::x86_64::{_mm_prefetch, _MM_HINT_ET0};

/// Software-prefetched 16-bit pattern histogram accumulation for Baseline.
///
/// Prefetches `bins[class(patterns[i + DIST])]` ahead of the random RMW to
/// hide L2/L3 latency on the 32,768-bin histogram.
pub(crate) fn histogram_add_u16<E: Field>(patterns: &[u16], weights: &[E], bins: &mut [E::Wide]) {
    assert_eq!(patterns.len(), weights.len());
    assert!(bins.len() >= 32768);
    const DIST: usize = 24;
    let n = patterns.len();
    let pp = patterns.as_ptr();
    let wp = weights.as_ptr();
    let bp = bins.as_mut_ptr();
    let head = n.saturating_sub(DIST);
    for i in 0..head {
        // SAFETY: `i + DIST < n`, `idx < 32768 <= bins.len()`, and `_mm_prefetch`
        // with `_MM_HINT_ET0` (PREFETCHW) is advisory for RMW targets.
        unsafe {
            let pf_p = *pp.add(i + DIST);
            let pf_idx = usize::from(pf_p.min(!pf_p));
            _mm_prefetch(bp.add(pf_idx).cast(), _MM_HINT_ET0);
            let p = *pp.add(i);
            let idx = usize::from(p.min(!p));
            E::wide_add(&mut *bp.add(idx), *wp.add(i));
        }
    }
    for i in head..n {
        // SAFETY: `i < n` and `idx < 32768 <= bins.len()`.
        unsafe {
            let p = *pp.add(i);
            let idx = usize::from(p.min(!p));
            E::wide_add(&mut *bp.add(idx), *wp.add(i));
        }
    }
}

/// Software-prefetched 16-bit pattern histogram accumulation directly into
/// canonical field bins (`32,768 * 16 B = 512 KiB`, half the L2 footprint of
/// `[E::Wide; 32768]`).
///
/// For `Ext2` and `Fp128`, accumulates unreduced representatives in `[0, 2^64)`
/// / `[0, 2^128)` (same 512 KiB footprint, half the ALU ops per random RMW)
/// and canonicalizes the 32,768 bins once at the end.
pub(crate) fn histogram_add_u16_direct<E: Field>(patterns: &[u16], weights: &[E], bins: &mut [E]) {
    assert_eq!(patterns.len(), weights.len());
    assert!(bins.len() >= 32768);
    if std::any::TypeId::of::<E>() == std::any::TypeId::of::<fastbool_field::Ext2>() {
        // SAFETY: `TypeId` confirmed `E == Ext2` (`repr(C)`, two `u64`s, align 8).
        unsafe {
            let ws = std::slice::from_raw_parts(
                weights.as_ptr().cast::<fastbool_field::Ext2>(),
                weights.len(),
            );
            let bs = std::slice::from_raw_parts_mut(bins.as_mut_ptr().cast::<[u64; 2]>(), 32768);
            histogram_add_u16_unreduced_ext2(patterns, ws, bs);
        }
        return;
    }
    if std::any::TypeId::of::<E>() == std::any::TypeId::of::<fastbool_field::Fp128>() {
        // SAFETY: `TypeId` confirmed `E == Fp128` (`repr(transparent)` over `[u64; 2]`, align 8).
        unsafe {
            let ws = std::slice::from_raw_parts(
                weights.as_ptr().cast::<fastbool_field::Fp128>(),
                weights.len(),
            );
            let bs = std::slice::from_raw_parts_mut(bins.as_mut_ptr().cast::<[u64; 2]>(), 32768);
            histogram_add_u16_unreduced_fp128(patterns, ws, bs);
        }
        return;
    }
    const DIST: usize = 24;
    let n = patterns.len();
    let pp = patterns.as_ptr();
    let wp = weights.as_ptr();
    let bp = bins.as_mut_ptr();
    let head = n.saturating_sub(DIST);
    for i in 0..head {
        // SAFETY: `i + DIST < n`, `idx < 32768 <= bins.len()`, and PREFETCHW is advisory.
        unsafe {
            let pf_p = *pp.add(i + DIST);
            let pf_idx = usize::from(pf_p.min(!pf_p));
            _mm_prefetch(bp.add(pf_idx).cast(), _MM_HINT_ET0);
            let p = *pp.add(i);
            let idx = usize::from(p.min(!p));
            *bp.add(idx) += *wp.add(i);
        }
    }
    for i in head..n {
        // SAFETY: `i < n` and `idx < 32768 <= bins.len()`.
        unsafe {
            let p = *pp.add(i);
            let idx = usize::from(p.min(!p));
            *bp.add(idx) += *wp.add(i);
        }
    }
}

fn histogram_add_u16_unreduced_ext2(
    patterns: &[u16],
    weights: &[fastbool_field::Ext2],
    bins: &mut [[u64; 2]],
) {
    const DIST: usize = 24;
    const C: u64 = 59;
    const MOD: u64 = <fastbool_field::Fp64 as fastbool_field::PrimeField>::MODULUS as u64;
    let n = patterns.len();
    let pp = patterns.as_ptr();
    let wp = weights.as_ptr();
    let bp = bins.as_mut_ptr();
    let head = n.saturating_sub(DIST);
    for i in 0..head {
        // SAFETY: `i + DIST < n`, `idx < 32768 <= bins.len()`, and PREFETCHW is advisory.
        unsafe {
            let pf_p = *pp.add(i + DIST);
            let pf_idx = usize::from(pf_p.min(!pf_p));
            _mm_prefetch(bp.add(pf_idx).cast(), _MM_HINT_ET0);
            let p = *pp.add(i);
            let idx = usize::from(p.min(!p));
            let bin = &mut *bp.add(idx);
            let w = *wp.add(i);
            let (s0, c0) = bin[0].overflowing_add(w.c0.value());
            bin[0] = s0.wrapping_add(if c0 { C } else { 0 });
            let (s1, c1) = bin[1].overflowing_add(w.c1.value());
            bin[1] = s1.wrapping_add(if c1 { C } else { 0 });
        }
    }
    for i in head..n {
        // SAFETY: `i < n` and `idx < 32768 <= bins.len()`.
        unsafe {
            let p = *pp.add(i);
            let idx = usize::from(p.min(!p));
            let bin = &mut *bp.add(idx);
            let w = *wp.add(i);
            let (s0, c0) = bin[0].overflowing_add(w.c0.value());
            bin[0] = s0.wrapping_add(if c0 { C } else { 0 });
            let (s1, c1) = bin[1].overflowing_add(w.c1.value());
            bin[1] = s1.wrapping_add(if c1 { C } else { 0 });
        }
    }
    for bin in bins.iter_mut() {
        if bin[0] >= MOD {
            bin[0] -= MOD;
        }
        if bin[1] >= MOD {
            bin[1] -= MOD;
        }
    }
}

fn histogram_add_u16_unreduced_fp128(
    patterns: &[u16],
    weights: &[fastbool_field::Fp128],
    bins: &mut [[u64; 2]],
) {
    const DIST: usize = 24;
    const C: u128 = 0x6A23_801F;
    const MOD: u128 = <fastbool_field::Fp128 as fastbool_field::PrimeField>::MODULUS;
    let n = patterns.len();
    let pp = patterns.as_ptr();
    let wp = weights.as_ptr();
    let bp = bins.as_mut_ptr();
    let head = n.saturating_sub(DIST);
    for i in 0..head {
        // SAFETY: `i + DIST < n`, `idx < 32768 <= bins.len()`, and PREFETCHW is advisory.
        unsafe {
            let pf_p = *pp.add(i + DIST);
            let pf_idx = usize::from(pf_p.min(!pf_p));
            _mm_prefetch(bp.add(pf_idx).cast(), _MM_HINT_ET0);
            let p = *pp.add(i);
            let idx = usize::from(p.min(!p));
            let bin = &mut *bp.add(idx);
            let cur = u128::from(bin[0]) | (u128::from(bin[1]) << 64);
            let (s, carry) = cur.overflowing_add((*wp.add(i)).value());
            let next = s.wrapping_add(if carry { C } else { 0 });
            bin[0] = next as u64;
            bin[1] = (next >> 64) as u64;
        }
    }
    for i in head..n {
        // SAFETY: `i < n` and `idx < 32768 <= bins.len()`.
        unsafe {
            let p = *pp.add(i);
            let idx = usize::from(p.min(!p));
            let bin = &mut *bp.add(idx);
            let cur = u128::from(bin[0]) | (u128::from(bin[1]) << 64);
            let (s, carry) = cur.overflowing_add((*wp.add(i)).value());
            let next = s.wrapping_add(if carry { C } else { 0 });
            bin[0] = next as u64;
            bin[1] = (next >> 64) as u64;
        }
    }
    for bin in bins.iter_mut() {
        let cur = u128::from(bin[0]) | (u128::from(bin[1]) << 64);
        if cur >= MOD {
            let red = cur - MOD;
            bin[0] = red as u64;
            bin[1] = (red >> 64) as u64;
        }
    }
}

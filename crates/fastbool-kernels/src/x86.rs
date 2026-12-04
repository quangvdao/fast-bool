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
pub(crate) fn histogram_add_u16_direct<E: Field>(patterns: &[u16], weights: &[E], bins: &mut [E]) {
    assert_eq!(patterns.len(), weights.len());
    assert!(bins.len() >= 32768);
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

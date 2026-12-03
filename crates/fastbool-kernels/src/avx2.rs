//! Integer and bit kernels for x86-64 CPUs with AVX2, POPCNT and BMI2.
use crate::par;
use std::arch::x86_64::*;
use std::sync::atomic::{AtomicBool, Ordering};

pub(crate) fn available() -> bool {
    is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("popcnt")
        && is_x86_feature_detected!("bmi2")
}

pub(crate) fn pack_bytes(bytes: &[u8]) -> Option<Vec<u64>> {
    let len = bytes.len().div_ceil(64);
    let bad = AtomicBool::new(false);
    let words = par::collect(len, par::chunk_len(len, 1 << 12, 1), |range, out| {
        let src = &bytes[range.start * 64..bytes.len().min(range.end * 64)];
        // SAFETY: Dispatch selects this backend only on CPUs with AVX2.
        if unsafe { pack_chunk(src, out) } {
            bad.store(true, Ordering::Relaxed);
        }
    });
    (!bad.into_inner()).then_some(words)
}

#[target_feature(enable = "avx2")]
unsafe fn pack_chunk(src: &[u8], out: &mut par::Sink<'_, u64>) -> bool {
    let mut seen = _mm256_setzero_si256();
    let (words, tail) = src.as_chunks::<64>();
    for word in words {
        // SAFETY: Both 32-byte unaligned loads lie inside the 64-byte word.
        let (lo, hi) = unsafe {
            (
                _mm256_loadu_si256(word.as_ptr().cast()),
                _mm256_loadu_si256(word.as_ptr().add(32).cast()),
            )
        };
        seen = _mm256_or_si256(seen, _mm256_or_si256(lo, hi));
        let lo = _mm256_movemask_epi8(_mm256_slli_epi16::<7>(lo)) as u32;
        let hi = _mm256_movemask_epi8(_mm256_slli_epi16::<7>(hi)) as u32;
        out.push(u64::from(lo) | (u64::from(hi) << 32));
    }
    let mut high = 0;
    if !tail.is_empty() {
        let mut word = 0;
        for (i, &b) in tail.iter().enumerate() {
            high |= b;
            word |= u64::from(b & 1) << i;
        }
        out.push(word);
    }
    high > 1 || _mm256_testz_si256(seen, _mm256_set1_epi8(-2)) == 0
}

pub(crate) fn gather_patterns16(bytes: &[u8]) -> Option<Vec<u16>> {
    let stride = bytes.len() / 16;
    if !stride.is_multiple_of(32) {
        return crate::bits::gather_patterns16(bytes);
    }
    let bad = AtomicBool::new(false);
    let out = par::collect(
        stride,
        par::chunk_len(stride, 1 << 14, 32),
        |range, sink| {
            // SAFETY: The backend check covers AVX2. The range covers whole 32-byte
            // groups within each of the 16 rows of length stride.
            if unsafe { gather_chunk(bytes, stride, range, sink) } {
                bad.store(true, Ordering::Relaxed);
            }
        },
    );
    (!bad.into_inner()).then_some(out)
}

#[target_feature(enable = "avx2")]
unsafe fn gather_chunk(
    bytes: &[u8],
    stride: usize,
    range: std::ops::Range<usize>,
    sink: &mut par::Sink<'_, u16>,
) -> bool {
    const TILE: usize = 32;
    let zero = _mm256_setzero_si256();
    let mut seen = zero;
    for start in (range.clone()).step_by(TILE * 32) {
        let nvec = (range.end - start).min(TILE * 32) / 32;
        let mut nibbles = [[zero; TILE]; 4];
        // Read four streams at a time to limit cache conflicts at power-of-two strides.
        for (group, tile) in nibbles.iter_mut().enumerate() {
            for (v, value) in tile[..nvec].iter_mut().enumerate() {
                let at = 4 * group * stride + start + v * 32;
                let mut nibble = zero;
                for row in (0..4).rev() {
                    // SAFETY: The last vector ends within its row and row + 4*group < 16.
                    let x =
                        unsafe { _mm256_loadu_si256(bytes.as_ptr().add(at + row * stride).cast()) };
                    seen = _mm256_or_si256(seen, x);
                    nibble = _mm256_or_si256(_mm256_add_epi8(nibble, nibble), x);
                }
                *value = nibble;
            }
        }
        let dst = sink.spare_ptr_mut(nvec * 32);
        for v in 0..nvec {
            let lo = _mm256_or_si256(nibbles[0][v], _mm256_slli_epi16::<4>(nibbles[1][v]));
            let hi = _mm256_or_si256(nibbles[2][v], _mm256_slli_epi16::<4>(nibbles[3][v]));
            let a = _mm256_unpacklo_epi8(lo, hi);
            let b = _mm256_unpackhi_epi8(lo, hi);
            // SAFETY: Each iteration initializes its own 32 u16 slots within the reservation.
            unsafe {
                _mm256_storeu_si256(
                    dst.add(32 * v).cast(),
                    _mm256_permute2x128_si256::<0x20>(a, b),
                );
                _mm256_storeu_si256(
                    dst.add(32 * v + 16).cast(),
                    _mm256_permute2x128_si256::<0x31>(a, b),
                );
            }
        }
        // SAFETY: The stores above initialized exactly these slots.
        unsafe { sink.advance(nvec * 32) };
    }
    _mm256_testz_si256(seen, _mm256_set1_epi8(-2)) == 0
}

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
    let mut seen = _mm256_setzero_si256();
    for start in range.clone().step_by(64) {
        let vectors = (range.end - start).min(64) / 32;
        let dst = sink.spare_ptr_mut(32 * vectors);
        let mut low = [_mm256_setzero_si256(); 2];
        // Read one cache line from each of eight rows before accessing the
        // other eight rows, which map to the same cache sets at power-of-two strides.
        for half in 0..2 {
            for (v, lo) in low[..vectors].iter_mut().enumerate() {
                let at = 8 * half * stride + start + 32 * v;
                let load = |row: usize| {
                    // SAFETY: row < 8 at every call. Each vector lies entirely
                    // in row (8 * half + row) of the input.
                    unsafe { _mm256_loadu_si256(bytes.as_ptr().add(at + row * stride).cast()) }
                };
                let [a, b, c, d, e, f, g, h] = std::array::from_fn(load);
                let or = _mm256_or_si256;
                seen = or(seen, or(or(or(a, b), or(c, d)), or(or(e, f), or(g, h))));
                let ab = or(a, _mm256_slli_epi16::<1>(b));
                let cd = or(_mm256_slli_epi16::<2>(c), _mm256_slli_epi16::<3>(d));
                let ef = or(_mm256_slli_epi16::<4>(e), _mm256_slli_epi16::<5>(f));
                let gh = or(_mm256_slli_epi16::<6>(g), _mm256_slli_epi16::<7>(h));
                let bits = or(or(ab, cd), or(ef, gh));
                if half == 0 {
                    *lo = bits;
                } else {
                    let a = _mm256_unpacklo_epi8(*lo, bits);
                    let b = _mm256_unpackhi_epi8(*lo, bits);
                    // SAFETY: Each v initializes 32 u16 slots in the reservation.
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
            }
        }
        // SAFETY: The second pass initialized every reserved slot.
        unsafe { sink.advance(vectors * 32) };
    }
    _mm256_testz_si256(seen, _mm256_set1_epi8(-2)) == 0
}

pub(crate) fn first_layer_planes(
    planes: &crate::planes::TernaryPlanes,
    source: &[u64],
    out: &mut [i64],
) {
    crate::planes::first_layer_words(planes, source, out, |x, inactive, negative| {
        // SAFETY: Dispatch checks AVX2 and POPCNT before calling this backend.
        unsafe { count_words::<true>(x, negative, inactive) as i64 }
    });
}

pub(crate) fn xor_gram(blocks: &[&[u64]]) -> Vec<u64> {
    crate::bits::xor_gram_words(blocks, |x, y| {
        // SAFETY: Dispatch checks AVX2 and POPCNT before calling this backend.
        unsafe { count_words::<false>(x, y, &[]) }
    })
}

/// Count ones in x XOR y, optionally clearing inactive bits of x first.
#[target_feature(enable = "avx2,popcnt")]
unsafe fn count_words<const MASKED: bool>(x: &[u64], y: &[u64], inactive: &[u64]) -> u64 {
    assert_eq!(x.len(), y.len());
    assert!(!MASKED || x.len() == inactive.len());
    let nibble = _mm256_set1_epi8(15);
    let lut = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
    ));
    let zero = _mm256_setzero_si256();
    let mut sums = zero;
    let words = x.len() / 4 * 4;
    // Sixteen vectors contribute at most 128 to each byte before widening.
    for start in (0..words).step_by(64) {
        let mut bytes = zero;
        for at in (start..words.min(start + 64)).step_by(4) {
            // SAFETY: The loop visits complete four-word groups in each input.
            let bits = unsafe {
                let mut v = _mm256_loadu_si256(x.as_ptr().add(at).cast());
                if MASKED {
                    v = _mm256_andnot_si256(
                        _mm256_loadu_si256(inactive.as_ptr().add(at).cast()),
                        v,
                    );
                }
                _mm256_xor_si256(v, _mm256_loadu_si256(y.as_ptr().add(at).cast()))
            };
            let lo = _mm256_and_si256(bits, nibble);
            let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(bits), nibble);
            bytes = _mm256_add_epi8(
                bytes,
                _mm256_add_epi8(_mm256_shuffle_epi8(lut, lo), _mm256_shuffle_epi8(lut, hi)),
            );
        }
        sums = _mm256_add_epi64(sums, _mm256_sad_epu8(bytes, zero));
    }
    // SAFETY: Both types consist of exactly 256 initialized bits.
    let lanes: [u64; 4] = unsafe { std::mem::transmute(sums) };
    let mut total: u64 = lanes.into_iter().sum();
    for at in words..x.len() {
        let v = if MASKED { x[at] & !inactive[at] } else { x[at] };
        total += u64::from((v ^ y[at]).count_ones());
    }
    total
}

pub(crate) fn dense_layer_i64(
    groups: usize,
    c_in: usize,
    c_out: usize,
    radix: usize,
    coeffs: &[i8],
    input: &[i64],
    out: &mut [i64],
) {
    crate::field::dense_layer_i16_chunks(
        groups,
        c_in,
        c_out,
        radix,
        coeffs,
        input,
        out,
        |remaining, k, stride, coeffs, range, columns| {
            let mut tile = vec![0i16; 4 * stride];
            for g in 0..groups {
                for first in (range.clone()).step_by(4) {
                    let width = (range.end - first).min(4);
                    for (offset, row) in tile.chunks_exact_mut(stride).take(width).enumerate() {
                        for (i, dst) in row[..k].chunks_exact_mut(radix).enumerate() {
                            let at = (g * c_in + i) * remaining + (first + offset) * radix;
                            for (d, &v) in dst.iter_mut().zip(&input[at..at + radix]) {
                                *d = v as i16;
                            }
                        }
                    }
                    for o in g * c_out..(g + 1) * c_out {
                        let c = &coeffs[o * stride..][..stride];
                        // SAFETY: Dispatch verified AVX2. All four rows include the zero padding.
                        let sums = unsafe { dense_dot4(c, &tile) };
                        columns.row(o)[first - range.start..][..width]
                            .copy_from_slice(&sums[..width]);
                    }
                }
            }
        },
    );
}

/// VPMADDWD accumulates adjacent pairs of signed products into i32 lanes.
#[target_feature(enable = "avx2")]
unsafe fn dense_dot4(coeffs: &[i16], tile: &[i16]) -> [i64; 4] {
    let mut sums = [_mm256_setzero_si256(); 4];
    let rows = tile.as_chunks::<16>().0;
    let vectors = coeffs.len() / 16;
    for (i, c) in coeffs.as_chunks::<16>().0.iter().enumerate() {
        // SAFETY: Each array contains 16 i16 values for one unaligned load.
        let c = unsafe { _mm256_loadu_si256(c.as_ptr().cast()) };
        for (r, sum) in sums.iter_mut().enumerate() {
            let row = &rows[r * vectors + i];
            // SAFETY: row contains 32 bytes.
            let x = unsafe { _mm256_loadu_si256(row.as_ptr().cast()) };
            *sum = _mm256_add_epi32(*sum, _mm256_madd_epi16(c, x));
        }
    }
    sums.map(|s| {
        // SAFETY: The vector contains eight initialized i32 lanes.
        let lanes: [i32; 8] = unsafe { std::mem::transmute(s) };
        i64::from(lanes.into_iter().sum::<i32>())
    })
}

pub(crate) fn materialize<E: fastbool_field::Field>(
    words: &[u64],
    n: usize,
    weights: &[E],
) -> Vec<E> {
    crate::field::materialize_with(
        words,
        n,
        weights,
        |words, stride, count, tables, range, out| {
            // SAFETY: Dispatch verifies AVX2 before selecting this kernel.
            unsafe { materialize_chunk(words, stride, count, tables, range, out) }
        },
    )
}

#[target_feature(enable = "avx2")]
unsafe fn materialize_chunk<E: fastbool_field::Field>(
    words: &[u64],
    stride: usize,
    count: usize,
    tables: &[[[u32; 4]; 256]],
    range: std::ops::Range<usize>,
    out: &mut par::Sink<'_, E>,
) {
    let mut masks = vec![[0; 64]; tables.len()];
    for wi in range {
        for (g, mask) in masks.iter_mut().enumerate() {
            let mut rows = [0; 8];
            for (i, row) in rows[..(count - 8 * g).min(8)].iter_mut().enumerate() {
                *row = words[(8 * g + i) * stride + wi];
            }
            *mask = crate::bits::byte_columns(&rows);
        }
        for start in (0..64).step_by(8) {
            let mut sums = [_mm256_setzero_si256(); 8];
            for (indices, table) in masks.iter().zip(tables) {
                for (sum, &index) in sums.iter_mut().zip(&indices[start..start + 8]) {
                    let entry = &table[usize::from(index)];
                    // SAFETY: Each table entry contains four initialized u32 limbs.
                    let limbs = unsafe { _mm_loadu_si128(entry.as_ptr().cast()) };
                    *sum = _mm256_add_epi64(*sum, _mm256_cvtepu32_epi64(limbs));
                }
            }
            for sum in sums {
                // SAFETY: The vector contains the four initialized u64 limb sums in order.
                let limbs = unsafe { std::mem::transmute::<__m256i, [u64; 4]>(sum) };
                out.push(E::from_limb_sums(limbs));
            }
        }
    }
}

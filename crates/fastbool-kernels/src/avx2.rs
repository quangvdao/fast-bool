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
    planes.check();
    let words = planes.words;
    assert!(source.len().is_multiple_of(words));
    let blocks = source.len() / words;
    assert_eq!(Some(out.len()), planes.rows.checked_mul(blocks));
    if blocks == 0 {
        return;
    }
    // SAFETY: Dispatch checks AVX2 and POPCNT before calling this backend.
    unsafe { first_layer_tiled(planes, source, blocks, out) };
}

#[target_feature(enable = "avx2,popcnt")]
unsafe fn first_layer_tiled(
    planes: &crate::planes::TernaryPlanes,
    source: &[u64],
    blocks: usize,
    out: &mut [i64],
) {
    let words = planes.words;
    let rows = planes.rows;
    for (dst, &negative) in out.chunks_exact_mut(blocks).zip(&planes.negative_counts) {
        dst.fill(-(negative as i64));
    }
    let nibble = _mm256_set1_epi8(15);
    let lut = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
    ));
    let zero = _mm256_setzero_si256();
    const L2_PLANE_BYTES: usize = 700 << 10;
    let word_chunk = (L2_PLANE_BYTES / (2 * 8 * rows.max(1)) / 4 * 4)
        .max(4)
        .min(words);

    for w0 in (0..words).step_by(word_chunk) {
        let len = word_chunk.min(words - w0);
        let vec_len = len & !3;
        let mut b = 0;
        while b + 4 <= blocks {
            let sp = [
                source[b * words + w0..].as_ptr(),
                source[(b + 1) * words + w0..].as_ptr(),
                source[(b + 2) * words + w0..].as_ptr(),
                source[(b + 3) * words + w0..].as_ptr(),
            ];
            let mut row = 0;
            while row + 2 <= rows {
                let ap = [
                    planes.inactive[row * words + w0..].as_ptr(),
                    planes.inactive[(row + 1) * words + w0..].as_ptr(),
                ];
                let np = [
                    planes.negative[row * words + w0..].as_ptr(),
                    planes.negative[(row + 1) * words + w0..].as_ptr(),
                ];
                let mut sums = [[zero; 4]; 2];
                for start in (0..vec_len).step_by(64) {
                    let end = vec_len.min(start + 64);
                    let mut bytes = [[zero; 4]; 2];
                    for at in (start..end).step_by(4) {
                        // SAFETY: `at + 4 <= len`, pointers cover `len` words.
                        unsafe {
                            let x0 = _mm256_loadu_si256(sp[0].add(at).cast());
                            let x1 = _mm256_loadu_si256(sp[1].add(at).cast());
                            let x2 = _mm256_loadu_si256(sp[2].add(at).cast());
                            let x3 = _mm256_loadu_si256(sp[3].add(at).cast());
                            let xs = [x0, x1, x2, x3];
                            for r in 0..2 {
                                let a = _mm256_loadu_si256(ap[r].add(at).cast());
                                let n = _mm256_loadu_si256(np[r].add(at).cast());
                                for s in 0..4 {
                                    let bits = _mm256_xor_si256(_mm256_andnot_si256(a, xs[s]), n);
                                    let lo = _mm256_and_si256(bits, nibble);
                                    let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(bits), nibble);
                                    bytes[r][s] = _mm256_add_epi8(
                                        bytes[r][s],
                                        _mm256_add_epi8(
                                            _mm256_shuffle_epi8(lut, lo),
                                            _mm256_shuffle_epi8(lut, hi),
                                        ),
                                    );
                                }
                            }
                        }
                    }
                    for r in 0..2 {
                        for s in 0..4 {
                            sums[r][s] =
                                _mm256_add_epi64(sums[r][s], _mm256_sad_epu8(bytes[r][s], zero));
                        }
                    }
                }
                for r in 0..2 {
                    let dst = &mut out[(row + r) * blocks + b..][..4];
                    for s in 0..4 {
                        // SAFETY: 256-bit vector holds 4 initialized u64 lanes.
                        let lanes: [u64; 4] = unsafe { std::mem::transmute(sums[r][s]) };
                        let mut tot: u64 = lanes.into_iter().sum();
                        for at in vec_len..len {
                            // SAFETY: `at < len`.
                            unsafe {
                                let v = (*sp[s].add(at) & !*ap[r].add(at)) ^ *np[r].add(at);
                                tot += u64::from(v.count_ones());
                            }
                        }
                        dst[s] += tot as i64;
                    }
                }
                row += 2;
            }
            while row < rows {
                let a_slice = &planes.inactive[row * words + w0..][..len];
                let n_slice = &planes.negative[row * words + w0..][..len];
                for s in 0..4 {
                    let x_slice = &source[(b + s) * words + w0..][..len];
                    out[row * blocks + b + s] +=
                        count_words::<true>(x_slice, n_slice, a_slice) as i64;
                }
                row += 1;
            }
            b += 4;
        }
        while b < blocks {
            let x_slice = &source[b * words + w0..][..len];
            for row in 0..rows {
                let a_slice = &planes.inactive[row * words + w0..][..len];
                let n_slice = &planes.negative[row * words + w0..][..len];
                out[row * blocks + b] += count_words::<true>(x_slice, n_slice, a_slice) as i64;
            }
            b += 1;
        }
    }
}

pub(crate) fn xor_gram(blocks: &[&[u64]]) -> Vec<u64> {
    let k = blocks.len();
    if k < 32 || blocks.first().is_none_or(|row| row.len() < 512) {
        return crate::bits::xor_gram_words(blocks, |x, y| {
            // SAFETY: Dispatch checks AVX2 and POPCNT before calling this backend.
            unsafe { count_words::<false>(x, y, &[]) }
        });
    }
    let mut gram = vec![0u64; k * k];
    let Some(first) = blocks.first() else {
        return gram;
    };
    let words = first.len();
    assert!(
        blocks.iter().all(|b| b.len() == words),
        "blocks must have equal length"
    );
    // SAFETY: Dispatch checks AVX2 and POPCNT before calling this backend.
    unsafe { xor_gram_tiled(blocks, words, &mut gram) };
    gram
}

#[target_feature(enable = "avx2,popcnt")]
unsafe fn xor_gram_tiled(blocks: &[&[u64]], words: usize, gram: &mut [u64]) {
    let k = blocks.len();
    let nibble = _mm256_set1_epi8(15);
    let lut = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
    ));
    let zero = _mm256_setzero_si256();
    let chunk = ((768 << 10) / 8 / k.max(1) / 4 * 4).clamp(4, words.max(4));
    for w0 in (0..words).step_by(chunk) {
        let len = chunk.min(words - w0);
        let vec_len = len & !3;
        for u0 in (0..k).step_by(2) {
            let ap = [
                blocks[u0][w0..].as_ptr(),
                blocks[(u0 + 1).min(k - 1)][w0..].as_ptr(),
            ];
            let mut v0 = u0;
            while v0 < k {
                let bp = [
                    blocks[v0][w0..].as_ptr(),
                    blocks[(v0 + 1).min(k - 1)][w0..].as_ptr(),
                    blocks[(v0 + 2).min(k - 1)][w0..].as_ptr(),
                    blocks[(v0 + 3).min(k - 1)][w0..].as_ptr(),
                ];
                let mut sums = [[zero; 4]; 2];
                for start in (0..vec_len).step_by(64) {
                    let end = vec_len.min(start + 64);
                    let mut bytes = [[zero; 4]; 2];
                    for at in (start..end).step_by(4) {
                        // SAFETY: `at + 4 <= len`, pointers cover `len` words.
                        unsafe {
                            let y0 = _mm256_loadu_si256(bp[0].add(at).cast());
                            let y1 = _mm256_loadu_si256(bp[1].add(at).cast());
                            let y2 = _mm256_loadu_si256(bp[2].add(at).cast());
                            let y3 = _mm256_loadu_si256(bp[3].add(at).cast());
                            let ys = [y0, y1, y2, y3];
                            for r in 0..2 {
                                let x = _mm256_loadu_si256(ap[r].add(at).cast());
                                for c in 0..4 {
                                    let bits = _mm256_xor_si256(x, ys[c]);
                                    let lo = _mm256_and_si256(bits, nibble);
                                    let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(bits), nibble);
                                    bytes[r][c] = _mm256_add_epi8(
                                        bytes[r][c],
                                        _mm256_add_epi8(
                                            _mm256_shuffle_epi8(lut, lo),
                                            _mm256_shuffle_epi8(lut, hi),
                                        ),
                                    );
                                }
                            }
                        }
                    }
                    for r in 0..2 {
                        for c in 0..4 {
                            sums[r][c] =
                                _mm256_add_epi64(sums[r][c], _mm256_sad_epu8(bytes[r][c], zero));
                        }
                    }
                }
                for r in 0..2 {
                    for c in 0..4 {
                        let (u, v) = (u0 + r, v0 + c);
                        if u < v && v < k {
                            // SAFETY: 256-bit vector holds 4 initialized u64 lanes.
                            let lanes: [u64; 4] = unsafe { std::mem::transmute(sums[r][c]) };
                            let mut tot: u64 = lanes.into_iter().sum();
                            for at in vec_len..len {
                                // SAFETY: `at < len`.
                                unsafe {
                                    tot +=
                                        u64::from((*ap[r].add(at) ^ *bp[c].add(at)).count_ones());
                                }
                            }
                            gram[u * k + v] += tot;
                        }
                    }
                }
                v0 += 4;
            }
        }
    }
    for u in 0..k {
        for v in u + 1..k {
            gram[v * k + u] = gram[u * k + v];
        }
    }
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

/// AVX2 `vpmuldq` (`i32 x i32 -> i64`) path for [`crate::field::prefix_contract`].
pub(crate) fn prefix_contract_signed_chunk<E: fastbool_field::Field>(
    prefix: &[i64],
    radix: usize,
    w_shifted: &[[i32; 4]],
    ch_range: std::ops::Range<usize>,
    h: &mut par::Sink<'_, E>,
) {
    // SAFETY: Caller only invokes this under `Backend::Avx2`.
    unsafe { prefix_contract_signed_inner(prefix, radix, w_shifted, ch_range, h) }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn emit_signed_vec4<E: fastbool_field::Field>(
    s0: __m256i,
    s1: __m256i,
    s2: __m256i,
    s3: __m256i,
    sp: __m256i,
    h: &mut par::Sink<'_, E>,
) {
    // SAFETY: each __m256i holds four initialized i64 lanes.
    let [b0, b1, b2, b3, bp] =
        [s0, s1, s2, s3, sp].map(|v| unsafe { std::mem::transmute::<__m256i, [i64; 4]>(v) });
    for k in 0..4 {
        let bias = bp[k] << 31;
        let raw = [b0[k] + bias, b1[k] + bias, b2[k] + bias, b3[k] + bias];
        let mut pos = [0u64; 4];
        let mut neg = [0u64; 4];
        for i in 0..4 {
            if raw[i] >= 0 {
                pos[i] = raw[i] as u64;
            } else {
                neg[i] = raw[i].unsigned_abs();
            }
        }
        h.push(E::from_limb_sums(pos) - E::from_limb_sums(neg));
    }
}

#[target_feature(enable = "avx2")]
unsafe fn prefix_contract_signed_inner<E: fastbool_field::Field>(
    prefix: &[i64],
    radix: usize,
    w_shifted: &[[i32; 4]],
    ch_range: std::ops::Range<usize>,
    h: &mut par::Sink<'_, E>,
) {
    let tail = w_shifted.len();
    if radix == 8 {
        for ch in ch_range {
            let mut s0a = _mm256_setzero_si256();
            let mut s1a = _mm256_setzero_si256();
            let mut s2a = _mm256_setzero_si256();
            let mut s3a = _mm256_setzero_si256();
            let mut spa = _mm256_setzero_si256();
            let mut s0b = _mm256_setzero_si256();
            let mut s1b = _mm256_setzero_si256();
            let mut s2b = _mm256_setzero_si256();
            let mut s3b = _mm256_setzero_si256();
            let mut spb = _mm256_setzero_si256();
            // SAFETY: `prefix.len() == channels * tail * 8`.
            let base = unsafe { prefix.as_ptr().add(ch * tail * 8) };
            for (t, &ws) in w_shifted.iter().enumerate() {
                // SAFETY: `t < tail`.
                let (pa, pb) = unsafe {
                    (
                        _mm256_loadu_si256(base.add(t * 8).cast()),
                        _mm256_loadu_si256(base.add(t * 8 + 4).cast()),
                    )
                };
                let l0 = _mm256_set1_epi64x(i64::from(ws[0]));
                let l1 = _mm256_set1_epi64x(i64::from(ws[1]));
                let l2 = _mm256_set1_epi64x(i64::from(ws[2]));
                let l3 = _mm256_set1_epi64x(i64::from(ws[3]));
                spa = _mm256_add_epi64(spa, pa);
                s0a = _mm256_add_epi64(s0a, _mm256_mul_epi32(l0, pa));
                s1a = _mm256_add_epi64(s1a, _mm256_mul_epi32(l1, pa));
                s2a = _mm256_add_epi64(s2a, _mm256_mul_epi32(l2, pa));
                s3a = _mm256_add_epi64(s3a, _mm256_mul_epi32(l3, pa));
                spb = _mm256_add_epi64(spb, pb);
                s0b = _mm256_add_epi64(s0b, _mm256_mul_epi32(l0, pb));
                s1b = _mm256_add_epi64(s1b, _mm256_mul_epi32(l1, pb));
                s2b = _mm256_add_epi64(s2b, _mm256_mul_epi32(l2, pb));
                s3b = _mm256_add_epi64(s3b, _mm256_mul_epi32(l3, pb));
            }
            emit_signed_vec4(s0a, s1a, s2a, s3a, spa, h);
            emit_signed_vec4(s0b, s1b, s2b, s3b, spb, h);
        }
        return;
    }
    let vecs = radix / 4;
    let rem = radix % 4;
    let mut s0 = vec![_mm256_setzero_si256(); vecs];
    let mut s1 = vec![_mm256_setzero_si256(); vecs];
    let mut s2 = vec![_mm256_setzero_si256(); vecs];
    let mut s3 = vec![_mm256_setzero_si256(); vecs];
    let mut sp = vec![_mm256_setzero_si256(); vecs];
    for ch in ch_range {
        s0.fill(_mm256_setzero_si256());
        s1.fill(_mm256_setzero_si256());
        s2.fill(_mm256_setzero_si256());
        s3.fill(_mm256_setzero_si256());
        sp.fill(_mm256_setzero_si256());
        let mut r0 = [0i64; 4];
        let mut r1 = [0i64; 4];
        let mut r2 = [0i64; 4];
        let mut r3 = [0i64; 4];
        let mut rp = [0i64; 4];
        for (t, &ws) in w_shifted.iter().enumerate() {
            let row = &prefix[(ch * tail + t) * radix..][..radix];
            let l0 = _mm256_set1_epi64x(i64::from(ws[0]));
            let l1 = _mm256_set1_epi64x(i64::from(ws[1]));
            let l2 = _mm256_set1_epi64x(i64::from(ws[2]));
            let l3 = _mm256_set1_epi64x(i64::from(ws[3]));
            let ptr = row.as_ptr();
            for v in 0..vecs {
                // SAFETY: `4 * (v + 1) <= radix`.
                let p = unsafe { _mm256_loadu_si256(ptr.add(4 * v).cast()) };
                sp[v] = _mm256_add_epi64(sp[v], p);
                s0[v] = _mm256_add_epi64(s0[v], _mm256_mul_epi32(l0, p));
                s1[v] = _mm256_add_epi64(s1[v], _mm256_mul_epi32(l1, p));
                s2[v] = _mm256_add_epi64(s2[v], _mm256_mul_epi32(l2, p));
                s3[v] = _mm256_add_epi64(s3[v], _mm256_mul_epi32(l3, p));
            }
            for r in 0..rem {
                let p = row[4 * vecs + r];
                rp[r] += p;
                r0[r] += i64::from(ws[0]) * p;
                r1[r] += i64::from(ws[1]) * p;
                r2[r] += i64::from(ws[2]) * p;
                r3[r] += i64::from(ws[3]) * p;
            }
        }
        for v in 0..vecs {
            emit_signed_vec4(s0[v], s1[v], s2[v], s3[v], sp[v], h);
        }
        for r in 0..rem {
            let bias = rp[r] << 31;
            let raw = [r0[r] + bias, r1[r] + bias, r2[r] + bias, r3[r] + bias];
            let mut pos = [0u64; 4];
            let mut neg = [0u64; 4];
            for i in 0..4 {
                if raw[i] >= 0 {
                    pos[i] = raw[i] as u64;
                } else {
                    neg[i] = raw[i].unsigned_abs();
                }
            }
            h.push(E::from_limb_sums(pos) - E::from_limb_sums(neg));
        }
    }
}

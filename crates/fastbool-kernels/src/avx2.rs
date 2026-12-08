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
    let n_words = words.len();
    let dst = out.spare_ptr_mut(n_words);
    let mut i = 0usize;
    while i + 4 <= n_words {
        // SAFETY: `i + 4 <= n_words` keeps both source and destination in bounds.
        unsafe {
            let p0 = words.as_ptr().add(i).cast::<u8>();
            let p1 = words.as_ptr().add(i + 1).cast::<u8>();
            let p2 = words.as_ptr().add(i + 2).cast::<u8>();
            let p3 = words.as_ptr().add(i + 3).cast::<u8>();
            let (l0, h0) = (_mm256_loadu_si256(p0.cast()), _mm256_loadu_si256(p0.add(32).cast()));
            let (l1, h1) = (_mm256_loadu_si256(p1.cast()), _mm256_loadu_si256(p1.add(32).cast()));
            let (l2, h2) = (_mm256_loadu_si256(p2.cast()), _mm256_loadu_si256(p2.add(32).cast()));
            let (l3, h3) = (_mm256_loadu_si256(p3.cast()), _mm256_loadu_si256(p3.add(32).cast()));
            let o01 = _mm256_or_si256(_mm256_or_si256(l0, h0), _mm256_or_si256(l1, h1));
            let o23 = _mm256_or_si256(_mm256_or_si256(l2, h2), _mm256_or_si256(l3, h3));
            seen = _mm256_or_si256(seen, _mm256_or_si256(o01, o23));
            let w0 = u64::from(_mm256_movemask_epi8(_mm256_slli_epi16::<7>(l0)) as u32)
                | (u64::from(_mm256_movemask_epi8(_mm256_slli_epi16::<7>(h0)) as u32) << 32);
            let w1 = u64::from(_mm256_movemask_epi8(_mm256_slli_epi16::<7>(l1)) as u32)
                | (u64::from(_mm256_movemask_epi8(_mm256_slli_epi16::<7>(h1)) as u32) << 32);
            let w2 = u64::from(_mm256_movemask_epi8(_mm256_slli_epi16::<7>(l2)) as u32)
                | (u64::from(_mm256_movemask_epi8(_mm256_slli_epi16::<7>(h2)) as u32) << 32);
            let w3 = u64::from(_mm256_movemask_epi8(_mm256_slli_epi16::<7>(l3)) as u32)
                | (u64::from(_mm256_movemask_epi8(_mm256_slli_epi16::<7>(h3)) as u32) << 32);
            *dst.add(i) = w0;
            *dst.add(i + 1) = w1;
            *dst.add(i + 2) = w2;
            *dst.add(i + 3) = w3;
        }
        i += 4;
    }
    while i < n_words {
        // SAFETY: `i < n_words`.
        unsafe {
            let p = words.as_ptr().add(i).cast::<u8>();
            let lo = _mm256_loadu_si256(p.cast());
            let hi = _mm256_loadu_si256(p.add(32).cast());
            seen = _mm256_or_si256(seen, _mm256_or_si256(lo, hi));
            let w = u64::from(_mm256_movemask_epi8(_mm256_slli_epi16::<7>(lo)) as u32)
                | (u64::from(_mm256_movemask_epi8(_mm256_slli_epi16::<7>(hi)) as u32) << 32);
            *dst.add(i) = w;
        }
        i += 1;
    }
    // SAFETY: initialized all `n_words` slots.
    unsafe { out.advance(n_words) };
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

pub(crate) fn gather_patterns(bytes: &[u8]) -> Option<Vec<u8>> {
    assert!(
        bytes.len().is_multiple_of(8),
        "input length must be a multiple of 8"
    );
    let stride = bytes.len() / 8;
    if !stride.is_multiple_of(32) {
        return crate::bits::gather_patterns(bytes);
    }
    let bad = AtomicBool::new(false);
    let out = par::collect(
        stride,
        par::chunk_len(stride, 1 << 14, 32),
        |range, sink| {
            // SAFETY: The backend check covers AVX2. The range covers whole 32-byte
            // groups within each of the 8 rows of length stride.
            if unsafe { gather8_chunk(bytes, stride, range, sink) } {
                bad.store(true, Ordering::Relaxed);
            }
        },
    );
    (!bad.into_inner()).then_some(out)
}

#[target_feature(enable = "avx2")]
unsafe fn gather8_chunk(
    bytes: &[u8],
    stride: usize,
    range: std::ops::Range<usize>,
    sink: &mut par::Sink<'_, u8>,
) -> bool {
    let mut seen = _mm256_setzero_si256();
    let len = range.len();
    let dst = sink.spare_ptr_mut(len);
    for off in (0..len).step_by(32) {
        let at = range.start + off;
        let load = |row: usize| {
            // SAFETY: row < 8 and `at + 32 <= stride`.
            unsafe { _mm256_loadu_si256(bytes.as_ptr().add(row * stride + at).cast()) }
        };
        let [a, b, c, d, e, f, g, h] = std::array::from_fn(load);
        let or = _mm256_or_si256;
        seen = or(seen, or(or(or(a, b), or(c, d)), or(or(e, f), or(g, h))));
        let ab = or(a, _mm256_slli_epi16::<1>(b));
        let cd = or(_mm256_slli_epi16::<2>(c), _mm256_slli_epi16::<3>(d));
        let ef = or(_mm256_slli_epi16::<4>(e), _mm256_slli_epi16::<5>(f));
        let gh = or(_mm256_slli_epi16::<6>(g), _mm256_slli_epi16::<7>(h));
        let bits = or(or(ab, cd), or(ef, gh));
        // SAFETY: `off + 32 <= len`.
        unsafe { _mm256_storeu_si256(dst.add(off).cast(), bits) };
    }
    // SAFETY: initialized all `len` bytes.
    unsafe { sink.advance(len) };
    _mm256_testz_si256(seen, _mm256_set1_epi8(-2)) == 0
}

pub(crate) fn gather_patterns16(bytes: &[u8]) -> Option<Vec<u16>> {
    assert!(bytes.len().is_multiple_of(16), "input length must be a multiple of 16");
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

trait FirstLayerAccum: Copy {
    fn init_neg(neg: u64) -> Self;
    fn add_count(&mut self, count: u64);
}

impl FirstLayerAccum for i64 {
    #[inline(always)]
    fn init_neg(neg: u64) -> Self {
        -(neg as i64)
    }

    #[inline(always)]
    fn add_count(&mut self, count: u64) {
        *self += count as i64;
    }
}

impl FirstLayerAccum for i16 {
    #[inline(always)]
    fn init_neg(neg: u64) -> Self {
        -(neg as i32) as i16
    }

    #[inline(always)]
    fn add_count(&mut self, count: u64) {
        *self = (i32::from(*self) + count as i32) as i16;
    }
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

pub(crate) fn first_layer_planes_i16(
    planes: &crate::planes::TernaryPlanes,
    source: &[u64],
    out: &mut [i16],
) {
    planes.check();
    debug_assert!(planes.max_abs_bound() <= i16::MAX as u64);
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

/// Carry-save adder: returns `(carry, sum)` such that `2 * carry + sum == a + b + c` bit-wise.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn csa(a: __m256i, b: __m256i, c: __m256i) -> (__m256i, __m256i) {
    let u = _mm256_xor_si256(a, b);
    let h = _mm256_or_si256(_mm256_and_si256(a, b), _mm256_and_si256(u, c));
    let l = _mm256_xor_si256(u, c);
    (h, l)
}

/// 256-bit nibble-LUT byte popcount summed into four 64-bit lanes via `vpsadbw`.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn popcnt256_sad(v: __m256i, lut: __m256i, nibble: __m256i, zero: __m256i) -> __m256i {
    let lo = _mm256_and_si256(v, nibble);
    let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(v), nibble);
    let bytes = _mm256_add_epi8(_mm256_shuffle_epi8(lut, lo), _mm256_shuffle_epi8(lut, hi));
    _mm256_sad_epu8(bytes, zero)
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum_u64x4(v: __m256i) -> u64 {
    // SAFETY: 256-bit vector holds 4 initialized u64 lanes.
    let lanes: [u64; 4] = unsafe { std::mem::transmute(v) };
    lanes[0] + lanes[1] + lanes[2] + lanes[3]
}

/// 8-vector Harley-Seal popcount for 2 source blocks against 1 `(inactive, negative)` row
/// over `len` words (`vec_len = len & !31`), sharing the plane loads with zero YMM spills.
#[target_feature(enable = "avx2,popcnt")]
unsafe fn first_layer_hs_1x2(
    s0: *const u64,
    s1: *const u64,
    ap: *const u64,
    np: *const u64,
    len: usize,
) -> [u64; 2] {
    let nibble = _mm256_set1_epi8(15);
    let lut = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
    ));
    let zero = _mm256_setzero_si256();
    let mut ones0 = zero;
    let mut twos0 = zero;
    let mut fours0 = zero;
    let mut tot0 = zero;
    let mut ones1 = zero;
    let mut twos1 = zero;
    let mut fours1 = zero;
    let mut tot1 = zero;

    let mut at = 0usize;
    while at + 32 <= len {
        // SAFETY: `at + 32 <= len` covers 8 AVX2 vectors (32 u64s) in every stream.
        unsafe {
            macro_rules! load_pair {
                ($off:expr) => {{
                    let a = _mm256_loadu_si256(ap.add(at + $off).cast());
                    let n = _mm256_loadu_si256(np.add(at + $off).cast());
                    let x0 = _mm256_loadu_si256(s0.add(at + $off).cast());
                    let x1 = _mm256_loadu_si256(s1.add(at + $off).cast());
                    (
                        _mm256_xor_si256(_mm256_andnot_si256(a, x0), n),
                        _mm256_xor_si256(_mm256_andnot_si256(a, x1), n),
                    )
                }};
            }
            let (u0, v0) = load_pair!(0);
            let (u1, v1) = load_pair!(4);
            let (ta0, o0) = csa(ones0, u0, u1);
            ones0 = o0;
            let (ta1, o1) = csa(ones1, v0, v1);
            ones1 = o1;

            let (u2, v2) = load_pair!(8);
            let (u3, v3) = load_pair!(12);
            let (tb0, o0) = csa(ones0, u2, u3);
            ones0 = o0;
            let (tb1, o1) = csa(ones1, v2, v3);
            ones1 = o1;

            let (fa0, t0) = csa(twos0, ta0, tb0);
            twos0 = t0;
            let (fa1, t1) = csa(twos1, ta1, tb1);
            twos1 = t1;

            let (u4, v4) = load_pair!(16);
            let (u5, v5) = load_pair!(20);
            let (tc0, o0) = csa(ones0, u4, u5);
            ones0 = o0;
            let (tc1, o1) = csa(ones1, v4, v5);
            ones1 = o1;

            let (u6, v6) = load_pair!(24);
            let (u7, v7) = load_pair!(28);
            let (td0, o0) = csa(ones0, u6, u7);
            ones0 = o0;
            let (td1, o1) = csa(ones1, v6, v7);
            ones1 = o1;

            let (fb0, t0) = csa(twos0, tc0, td0);
            twos0 = t0;
            let (fb1, t1) = csa(twos1, tc1, td1);
            twos1 = t1;

            let (e0, f0) = csa(fours0, fa0, fb0);
            fours0 = f0;
            let (e1, f1) = csa(fours1, fa1, fb1);
            fours1 = f1;

            tot0 = _mm256_add_epi64(tot0, popcnt256_sad(e0, lut, nibble, zero));
            tot1 = _mm256_add_epi64(tot1, popcnt256_sad(e1, lut, nibble, zero));
        }
        at += 32;
    }

    let mut c0 = 8 * hsum_u64x4(tot0)
        + 4 * hsum_u64x4(popcnt256_sad(fours0, lut, nibble, zero))
        + 2 * hsum_u64x4(popcnt256_sad(twos0, lut, nibble, zero))
        + hsum_u64x4(popcnt256_sad(ones0, lut, nibble, zero));
    let mut c1 = 8 * hsum_u64x4(tot1)
        + 4 * hsum_u64x4(popcnt256_sad(fours1, lut, nibble, zero))
        + 2 * hsum_u64x4(popcnt256_sad(twos1, lut, nibble, zero))
        + hsum_u64x4(popcnt256_sad(ones1, lut, nibble, zero));

    while at < len {
        // SAFETY: `at < len`.
        unsafe {
            let a = *ap.add(at);
            let n = *np.add(at);
            c0 += u64::from(((*s0.add(at) & !a) ^ n).count_ones());
            c1 += u64::from(((*s1.add(at) & !a) ^ n).count_ones());
        }
        at += 1;
    }
    [c0, c1]
}

#[target_feature(enable = "avx2,popcnt")]
unsafe fn first_layer_tiled<T: FirstLayerAccum>(
    planes: &crate::planes::TernaryPlanes,
    source: &[u64],
    blocks: usize,
    out: &mut [T],
) {
    let words = planes.words;
    let rows = planes.rows;
    for (dst, &negative) in out.chunks_exact_mut(blocks).zip(&planes.negative_counts) {
        dst.fill(T::init_neg(negative));
    }
    const L2_PLANE_BYTES: usize = 700 << 10;
    let word_chunk = (L2_PLANE_BYTES / (2 * 8 * rows.max(1)) / 32 * 32)
        .max(32)
        .min(words);

    for w0 in (0..words).step_by(word_chunk) {
        let len = word_chunk.min(words - w0);
        let mut b = 0;
        while b + 2 <= blocks {
            let s0 = source[b * words + w0..].as_ptr();
            let s1 = source[(b + 1) * words + w0..].as_ptr();
            for row in 0..rows {
                let ap = planes.inactive[row * words + w0..].as_ptr();
                let np = planes.negative[row * words + w0..].as_ptr();
                let c = first_layer_hs_1x2(s0, s1, ap, np, len);
                let dst = &mut out[row * blocks + b..][..2];
                dst[0].add_count(c[0]);
                dst[1].add_count(c[1]);
            }
            b += 2;
        }
        while b < blocks {
            let x_slice = &source[b * words + w0..][..len];
            for row in 0..rows {
                let a_slice = &planes.inactive[row * words + w0..][..len];
                let n_slice = &planes.negative[row * words + w0..][..len];
                out[row * blocks + b].add_count(count_words::<true>(x_slice, n_slice, a_slice));
            }
            b += 1;
        }
    }
}

/// 8-vector Harley-Seal Hamming distance from `ap` to two partners `(b0, b1)`
/// over `len` words with zero YMM register spills.
#[target_feature(enable = "avx2,popcnt")]
unsafe fn xor_gram_hs_1x2(ap: *const u64, b0: *const u64, b1: *const u64, len: usize) -> [u64; 2] {
    let nibble = _mm256_set1_epi8(15);
    let lut = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
    ));
    let zero = _mm256_setzero_si256();
    let mut ones0 = zero;
    let mut twos0 = zero;
    let mut fours0 = zero;
    let mut tot0 = zero;
    let mut ones1 = zero;
    let mut twos1 = zero;
    let mut fours1 = zero;
    let mut tot1 = zero;

    let mut at = 0usize;
    while at + 32 <= len {
        // SAFETY: `at + 32 <= len` covers 8 AVX2 vectors (32 u64s) in every stream.
        unsafe {
            macro_rules! load_xor {
                ($off:expr) => {{
                    let a = _mm256_loadu_si256(ap.add(at + $off).cast());
                    let y0 = _mm256_loadu_si256(b0.add(at + $off).cast());
                    let y1 = _mm256_loadu_si256(b1.add(at + $off).cast());
                    (_mm256_xor_si256(a, y0), _mm256_xor_si256(a, y1))
                }};
            }
            let (u0, v0) = load_xor!(0);
            let (u1, v1) = load_xor!(4);
            let (ta0, o0) = csa(ones0, u0, u1);
            ones0 = o0;
            let (ta1, o1) = csa(ones1, v0, v1);
            ones1 = o1;

            let (u2, v2) = load_xor!(8);
            let (u3, v3) = load_xor!(12);
            let (tb0, o0) = csa(ones0, u2, u3);
            ones0 = o0;
            let (tb1, o1) = csa(ones1, v2, v3);
            ones1 = o1;

            let (fa0, t0) = csa(twos0, ta0, tb0);
            twos0 = t0;
            let (fa1, t1) = csa(twos1, ta1, tb1);
            twos1 = t1;

            let (u4, v4) = load_xor!(16);
            let (u5, v5) = load_xor!(20);
            let (tc0, o0) = csa(ones0, u4, u5);
            ones0 = o0;
            let (tc1, o1) = csa(ones1, v4, v5);
            ones1 = o1;

            let (u6, v6) = load_xor!(24);
            let (u7, v7) = load_xor!(28);
            let (td0, o0) = csa(ones0, u6, u7);
            ones0 = o0;
            let (td1, o1) = csa(ones1, v6, v7);
            ones1 = o1;

            let (fb0, t0) = csa(twos0, tc0, td0);
            twos0 = t0;
            let (fb1, t1) = csa(twos1, tc1, td1);
            twos1 = t1;

            let (e0, f0) = csa(fours0, fa0, fb0);
            fours0 = f0;
            let (e1, f1) = csa(fours1, fa1, fb1);
            fours1 = f1;

            tot0 = _mm256_add_epi64(tot0, popcnt256_sad(e0, lut, nibble, zero));
            tot1 = _mm256_add_epi64(tot1, popcnt256_sad(e1, lut, nibble, zero));
        }
        at += 32;
    }

    let mut c0 = 8 * hsum_u64x4(tot0)
        + 4 * hsum_u64x4(popcnt256_sad(fours0, lut, nibble, zero))
        + 2 * hsum_u64x4(popcnt256_sad(twos0, lut, nibble, zero))
        + hsum_u64x4(popcnt256_sad(ones0, lut, nibble, zero));
    let mut c1 = 8 * hsum_u64x4(tot1)
        + 4 * hsum_u64x4(popcnt256_sad(fours1, lut, nibble, zero))
        + 2 * hsum_u64x4(popcnt256_sad(twos1, lut, nibble, zero))
        + hsum_u64x4(popcnt256_sad(ones1, lut, nibble, zero));

    while at < len {
        // SAFETY: `at < len`.
        unsafe {
            let a = *ap.add(at);
            c0 += u64::from((a ^ *b0.add(at)).count_ones());
            c1 += u64::from((a ^ *b1.add(at)).count_ones());
        }
        at += 1;
    }
    [c0, c1]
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
    let chunk = ((768 << 10) / 8 / k.max(1) / 32 * 32).clamp(32, words.max(32));
    for w0 in (0..words).step_by(chunk) {
        let len = chunk.min(words - w0);
        for u in 0..k {
            let ap = blocks[u][w0..].as_ptr();
            let mut v = u + 1;
            while v + 2 <= k {
                let b0 = blocks[v][w0..].as_ptr();
                let b1 = blocks[v + 1][w0..].as_ptr();
                let d = xor_gram_hs_1x2(ap, b0, b1, len);
                gram[u * k + v] += d[0];
                gram[u * k + v + 1] += d[1];
                v += 2;
            }
            if v < k {
                gram[u * k + v] +=
                    count_words::<false>(&blocks[u][w0..w0 + len], &blocks[v][w0..w0 + len], &[]);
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
        |remaining, _k, stride, coeffs, range, columns| {
            let mut tile = vec![0i16; 4 * stride];
            for g in 0..groups {
                for first in (range.clone()).step_by(4) {
                    let width = (range.end - first).min(4);
                    for i in 0..c_in {
                        let base = (g * c_in + i) * remaining + first * radix;
                        for offset in 0..width {
                            let src = &input[base + offset * radix..][..radix];
                            let dst = &mut tile[offset * stride + i * radix..][..radix];
                            for (d, &v) in dst.iter_mut().zip(src) {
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

pub(crate) fn dense_layer_i16_to_i64(
    groups: usize,
    c_in: usize,
    c_out: usize,
    radix: usize,
    coeffs: &[i8],
    input: &[i16],
    out: &mut [i64],
) {
    crate::field::dense_layer_i16_input_chunks(
        groups,
        c_in,
        c_out,
        radix,
        coeffs,
        input,
        out,
        |remaining, _k, stride, coeffs, range, columns| {
            let mut tile = vec![0i16; 4 * stride];
            for g in 0..groups {
                for first in (range.clone()).step_by(4) {
                    let width = (range.end - first).min(4);
                    for i in 0..c_in {
                        let base = (g * c_in + i) * remaining + first * radix;
                        for offset in 0..width {
                            let src = &input[base + offset * radix..][..radix];
                            tile[offset * stride + i * radix..][..radix].copy_from_slice(src);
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
    const TW: usize = 8;
    let groups = tables.len();
    let mut masks = vec![[0u8; 64]; TW * groups];
    let mut wi0 = range.start;
    while wi0 < range.end {
        let tw = TW.min(range.end - wi0);
        for g in 0..groups {
            let row_count = (count - 8 * g).min(8);
            for dw in 0..tw {
                let mut rows = [0u64; 8];
                for (i, row) in rows[..row_count].iter_mut().enumerate() {
                    *row = words[(8 * g + i) * stride + wi0 + dw];
                }
                masks[dw * groups + g] = crate::bits::byte_columns(&rows);
            }
        }
        for dw in 0..tw {
            let mslice = &masks[dw * groups..(dw + 1) * groups];
            for start in (0..64).step_by(8) {
                let mut sums = [_mm256_setzero_si256(); 8];
                for (indices, table) in mslice.iter().zip(tables) {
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
        wi0 += tw;
    }
}

/// Accumulate `lut[row[k]]` 4x`u32` limbs into `acc[k]` 4x`u64` using AVX2 `vpmovzxdq`.
#[target_feature(enable = "avx2")]
unsafe fn accum_selector_limb_tile_inner(
    acc: &mut [[u64; 4]],
    row: &[u8],
    lut: &[[u32; 4]; 256],
) {
    let n = acc.len();
    let ap = acc.as_mut_ptr();
    let rp = row.as_ptr();
    let lp = lut.as_ptr();
    let mut k = 0usize;
    while k + 2 <= n {
        // SAFETY: `k + 1 < n == acc.len() == row.len()` and `lut` has 256 entries.
        unsafe {
            let b0 = usize::from(*rp.add(k));
            let b1 = usize::from(*rp.add(k + 1));
            let v0 = _mm256_cvtepu32_epi64(_mm_loadu_si128(lp.add(b0).cast()));
            let v1 = _mm256_cvtepu32_epi64(_mm_loadu_si128(lp.add(b1).cast()));
            let a0 = _mm256_loadu_si256(ap.add(k).cast());
            let a1 = _mm256_loadu_si256(ap.add(k + 1).cast());
            _mm256_storeu_si256(ap.add(k).cast(), _mm256_add_epi64(a0, v0));
            _mm256_storeu_si256(ap.add(k + 1).cast(), _mm256_add_epi64(a1, v1));
        }
        k += 2;
    }
    if k < n {
        // SAFETY: `k < n`.
        unsafe {
            let b0 = usize::from(*rp.add(k));
            let v0 = _mm256_cvtepu32_epi64(_mm_loadu_si128(lp.add(b0).cast()));
            let a0 = _mm256_loadu_si256(ap.add(k).cast());
            _mm256_storeu_si256(ap.add(k).cast(), _mm256_add_epi64(a0, v0));
        }
    }
}

/// Accumulate `luts.len()` selector rows of stride `stride` starting at column
/// `start` into `acc[..len]` in 4-row batches, keeping 4 `[u64; 4]` accumulators
/// in YMM registers across each batch.
pub(crate) fn accum_selector_limb_rows(
    acc: &mut [[u64; 4]],
    bytes: &[u8],
    stride: usize,
    start: usize,
    luts: &[[[u32; 4]; 256]],
) {
    let gb_len = luts.len();
    assert!(start + acc.len() <= stride);
    assert!(bytes.len() >= gb_len * stride);
    if gb_len == 0 {
        acc.fill([0u64; 4]);
        return;
    }
    let mut gb = 0usize;
    while gb + 4 <= gb_len {
        // SAFETY: caller only invokes this under AVX2; bounds asserted above.
        unsafe {
            accum_selector_batch4_inner(acc, bytes, stride, start, gb, luts, gb == 0);
        }
        gb += 4;
    }
    if gb == 0 {
        acc.fill([0u64; 4]);
    }
    while gb < gb_len {
        let row = &bytes[gb * stride + start..][..acc.len()];
        // SAFETY: caller only invokes this under AVX2.
        unsafe { accum_selector_limb_tile_inner(acc, row, &luts[gb]) };
        gb += 1;
    }
}

#[target_feature(enable = "avx2")]
unsafe fn accum_selector_batch4_inner(
    acc: &mut [[u64; 4]],
    bytes: &[u8],
    stride: usize,
    start: usize,
    gb0: usize,
    luts: &[[[u32; 4]; 256]],
    first: bool,
) {
    let n = acc.len();
    let ap = acc.as_mut_ptr();
    // SAFETY: `gb0 + 4 <= luts.len()` and `bytes.len() >= luts.len() * stride`.
    let (rps, lps) = unsafe {
        (
            [
                bytes.as_ptr().add(gb0 * stride + start),
                bytes.as_ptr().add((gb0 + 1) * stride + start),
                bytes.as_ptr().add((gb0 + 2) * stride + start),
                bytes.as_ptr().add((gb0 + 3) * stride + start),
            ],
            [
                luts[gb0].as_ptr(),
                luts[gb0 + 1].as_ptr(),
                luts[gb0 + 2].as_ptr(),
                luts[gb0 + 3].as_ptr(),
            ],
        )
    };
    let mut k = 0usize;
    while k + 4 <= n {
        // SAFETY: `k + 4 <= n == acc.len()`, `start + n <= stride`, `lps[j]` has 256 entries.
        unsafe {
            let (mut a0, mut a1, mut a2, mut a3) = if first {
                let z = _mm256_setzero_si256();
                (z, z, z, z)
            } else {
                (
                    _mm256_loadu_si256(ap.add(k).cast()),
                    _mm256_loadu_si256(ap.add(k + 1).cast()),
                    _mm256_loadu_si256(ap.add(k + 2).cast()),
                    _mm256_loadu_si256(ap.add(k + 3).cast()),
                )
            };
            for j in 0..4 {
                let w = rps[j].add(k).cast::<u32>().read_unaligned();
                let lp = lps[j];
                a0 = _mm256_add_epi64(
                    a0,
                    _mm256_cvtepu32_epi64(_mm_loadu_si128(lp.add((w & 0xFF) as usize).cast())),
                );
                a1 = _mm256_add_epi64(
                    a1,
                    _mm256_cvtepu32_epi64(_mm_loadu_si128(
                        lp.add(((w >> 8) & 0xFF) as usize).cast(),
                    )),
                );
                a2 = _mm256_add_epi64(
                    a2,
                    _mm256_cvtepu32_epi64(_mm_loadu_si128(
                        lp.add(((w >> 16) & 0xFF) as usize).cast(),
                    )),
                );
                a3 = _mm256_add_epi64(
                    a3,
                    _mm256_cvtepu32_epi64(_mm_loadu_si128(lp.add((w >> 24) as usize).cast())),
                );
            }
            _mm256_storeu_si256(ap.add(k).cast(), a0);
            _mm256_storeu_si256(ap.add(k + 1).cast(), a1);
            _mm256_storeu_si256(ap.add(k + 2).cast(), a2);
            _mm256_storeu_si256(ap.add(k + 3).cast(), a3);
        }
        k += 4;
    }
    while k < n {
        // SAFETY: `k < n`.
        unsafe {
            let mut a0 = if first {
                _mm256_setzero_si256()
            } else {
                _mm256_loadu_si256(ap.add(k).cast())
            };
            for j in 0..4 {
                let b0 = usize::from(*rps[j].add(k));
                a0 = _mm256_add_epi64(
                    a0,
                    _mm256_cvtepu32_epi64(_mm_loadu_si128(lps[j].add(b0).cast())),
                );
            }
            _mm256_storeu_si256(ap.add(k).cast(), a0);
        }
        k += 1;
    }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn load4_i64_avx2(ptr: *const i64) -> __m256i {
    // SAFETY: caller guarantees 4 readable `i64`s at `ptr`.
    unsafe { _mm256_loadu_si256(ptr.cast()) }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn load4_i16_avx2(ptr: *const i16) -> __m256i {
    // SAFETY: caller guarantees 4 readable `i16`s (8 bytes) at `ptr`.
    unsafe { _mm256_cvtepi16_epi64(_mm_loadl_epi64(ptr.cast())) }
}

trait Avx2PrefixElem: Copy {
    unsafe fn load4(ptr: *const Self) -> __m256i;
    fn to_i64(self) -> i64;
}

impl Avx2PrefixElem for i64 {
    #[inline]
    unsafe fn load4(ptr: *const Self) -> __m256i {
        // SAFETY: caller ensures AVX2 and 4 readable elements at `ptr`.
        unsafe { load4_i64_avx2(ptr) }
    }

    #[inline(always)]
    fn to_i64(self) -> i64 {
        self
    }
}

impl Avx2PrefixElem for i16 {
    #[inline]
    unsafe fn load4(ptr: *const Self) -> __m256i {
        // SAFETY: caller ensures AVX2 and 4 readable elements at `ptr`.
        unsafe { load4_i16_avx2(ptr) }
    }

    #[inline(always)]
    fn to_i64(self) -> i64 {
        i64::from(self)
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

/// AVX2 `vpmovsxwq` + `vpmuldq` path for [`crate::field::prefix_contract_i16`].
pub(crate) fn prefix_contract_i16_signed_chunk<E: fastbool_field::Field>(
    prefix: &[i16],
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
unsafe fn prefix_contract_signed_inner<T: Avx2PrefixElem, E: fastbool_field::Field>(
    prefix: &[T],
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
                let (pa, pb) = unsafe { (T::load4(base.add(t * 8)), T::load4(base.add(t * 8 + 4))) };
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
    const T_BLOCK: usize = 32;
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
        // SAFETY: `prefix.len() == channels * tail * radix`.
        let base = unsafe { prefix.as_ptr().add(ch * tail * radix) };
        let mut t0 = 0usize;
        while t0 < tail {
            let t1 = (t0 + T_BLOCK).min(tail);
            let mut v = 0usize;
            while v + 2 <= vecs {
                let (mut s0a, mut s1a, mut s2a, mut s3a, mut spa) =
                    (s0[v], s1[v], s2[v], s3[v], sp[v]);
                let (mut s0b, mut s1b, mut s2b, mut s3b, mut spb) =
                    (s0[v + 1], s1[v + 1], s2[v + 1], s3[v + 1], sp[v + 1]);
                let a_off = 4 * v;
                for (dt, &ws) in w_shifted[t0..t1].iter().enumerate() {
                    let t = t0 + dt;
                    // SAFETY: `t < tail` and `a_off + 8 <= radix`.
                    let (pa, pb) = unsafe {
                        let ptr = base.add(t * radix + a_off);
                        (T::load4(ptr), T::load4(ptr.add(4)))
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
                s0[v] = s0a;
                s1[v] = s1a;
                s2[v] = s2a;
                s3[v] = s3a;
                sp[v] = spa;
                s0[v + 1] = s0b;
                s1[v + 1] = s1b;
                s2[v + 1] = s2b;
                s3[v + 1] = s3b;
                sp[v + 1] = spb;
                v += 2;
            }
            if v < vecs {
                let (mut s0a, mut s1a, mut s2a, mut s3a, mut spa) =
                    (s0[v], s1[v], s2[v], s3[v], sp[v]);
                let a_off = 4 * v;
                for (dt, &ws) in w_shifted[t0..t1].iter().enumerate() {
                    let t = t0 + dt;
                    // SAFETY: `t < tail` and `a_off + 4 <= radix`.
                    let pa = unsafe { T::load4(base.add(t * radix + a_off)) };
                    let l0 = _mm256_set1_epi64x(i64::from(ws[0]));
                    let l1 = _mm256_set1_epi64x(i64::from(ws[1]));
                    let l2 = _mm256_set1_epi64x(i64::from(ws[2]));
                    let l3 = _mm256_set1_epi64x(i64::from(ws[3]));
                    spa = _mm256_add_epi64(spa, pa);
                    s0a = _mm256_add_epi64(s0a, _mm256_mul_epi32(l0, pa));
                    s1a = _mm256_add_epi64(s1a, _mm256_mul_epi32(l1, pa));
                    s2a = _mm256_add_epi64(s2a, _mm256_mul_epi32(l2, pa));
                    s3a = _mm256_add_epi64(s3a, _mm256_mul_epi32(l3, pa));
                }
                s0[v] = s0a;
                s1[v] = s1a;
                s2[v] = s2a;
                s3[v] = s3a;
                sp[v] = spa;
            }
            if rem > 0 {
                for (dt, &ws) in w_shifted[t0..t1].iter().enumerate() {
                    let row = &prefix[(ch * tail + t0 + dt) * radix + 4 * vecs..][..rem];
                    for r in 0..rem {
                        let p = row[r].to_i64();
                        rp[r] += p;
                        r0[r] += i64::from(ws[0]) * p;
                        r1[r] += i64::from(ws[1]) * p;
                        r2[r] += i64::from(ws[2]) * p;
                        r3[r] += i64::from(ws[3]) * p;
                    }
                }
            }
            t0 = t1;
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

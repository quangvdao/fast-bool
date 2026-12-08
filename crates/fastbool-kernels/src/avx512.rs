//! x86-64 AVX-512 kernels for the integer, bit, and materialize hot loops.
//!
//! Runtime feature detection gates every entry point; the required baseline
//! for [`crate::Backend::Avx512`] is `avx512f`, `avx512bw`, `avx512dq`,
//! `avx512vl`, `avx512vpopcntdq`, `avx512vnni`, `avx512bitalg`, and
//! `avx512vbmi` (present on AMD Zen 4+ and Intel Ice Lake+).
use crate::par;
use crate::planes::TernaryPlanes;
use fastbool_field::{Ext2, Field, Fp128, Fp64, PrimeField};
use std::any::TypeId;
use std::arch::x86_64::*;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;

/// Whether this CPU supports the AVX-512 feature set used by this backend.
pub fn available() -> bool {
    static AVAILABLE: OnceLock<bool> = OnceLock::new();
    *AVAILABLE.get_or_init(|| {
        std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512dq")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("avx512vpopcntdq")
            && std::arch::is_x86_feature_detected!("avx512vnni")
            && std::arch::is_x86_feature_detected!("avx512bitalg")
            && std::arch::is_x86_feature_detected!("avx512vbmi")
    })
}

/// [`crate::bits::pack_bytes`] with AVX-512 BW: packs 64 `{0, 1}` bytes into
/// one `u64` word via `vptestmb`, unrolled fourfold.
pub fn pack_bytes(bytes: &[u8]) -> Option<Vec<u64>> {
    let len = bytes.len().div_ceil(64);
    let bad = AtomicBool::new(false);
    let words = par::collect(len, par::chunk_len(len, 1 << 12, 4), |range, out| {
        let src = &bytes[range.start * 64..bytes.len().min(range.end * 64)];
        // SAFETY: `available()` verified AVX-512F and AVX-512BW.
        let invalid = unsafe { pack_bytes_chunk(src, out) };
        if invalid {
            bad.store(true, Ordering::Relaxed);
        }
    });
    (!bad.into_inner()).then_some(words)
}

#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn pack_bytes_chunk(src: &[u8], out: &mut par::Sink<'_, u64>) -> bool {
    let ones = _mm512_set1_epi8(1);
    let high_mask = _mm512_set1_epi8(0xFEu8 as i8);
    let mut bad0 = _mm512_setzero_si512();
    let mut bad1 = _mm512_setzero_si512();
    let mut ptr = src.as_ptr();
    let mut rem = src.len();
    let full_words = rem / 64;
    let dst = out.spare_ptr_mut(full_words);
    let mut wi = 0usize;
    while rem >= 512 {
        // SAFETY: `rem >= 512` guarantees 512 readable bytes at `ptr` and 8 writable `u64`s at `dst + wi`.
        unsafe {
            let v0 = _mm512_loadu_si512(ptr.cast());
            let v1 = _mm512_loadu_si512(ptr.add(64).cast());
            let v2 = _mm512_loadu_si512(ptr.add(128).cast());
            let v3 = _mm512_loadu_si512(ptr.add(192).cast());
            let v4 = _mm512_loadu_si512(ptr.add(256).cast());
            let v5 = _mm512_loadu_si512(ptr.add(320).cast());
            let v6 = _mm512_loadu_si512(ptr.add(384).cast());
            let v7 = _mm512_loadu_si512(ptr.add(448).cast());
            bad0 = _mm512_or_si512(
                bad0,
                _mm512_or_si512(_mm512_or_si512(v0, v1), _mm512_or_si512(v2, v3)),
            );
            bad1 = _mm512_or_si512(
                bad1,
                _mm512_or_si512(_mm512_or_si512(v4, v5), _mm512_or_si512(v6, v7)),
            );
            *dst.add(wi) = _mm512_test_epi8_mask(v0, ones);
            *dst.add(wi + 1) = _mm512_test_epi8_mask(v1, ones);
            *dst.add(wi + 2) = _mm512_test_epi8_mask(v2, ones);
            *dst.add(wi + 3) = _mm512_test_epi8_mask(v3, ones);
            *dst.add(wi + 4) = _mm512_test_epi8_mask(v4, ones);
            *dst.add(wi + 5) = _mm512_test_epi8_mask(v5, ones);
            *dst.add(wi + 6) = _mm512_test_epi8_mask(v6, ones);
            *dst.add(wi + 7) = _mm512_test_epi8_mask(v7, ones);
            ptr = ptr.add(512);
        }
        wi += 8;
        rem -= 512;
    }
    while rem >= 64 {
        // SAFETY: `rem >= 64` guarantees 64 readable bytes at `ptr` and 1 writable `u64` at `dst + wi`.
        unsafe {
            let v = _mm512_loadu_si512(ptr.cast());
            bad0 = _mm512_or_si512(bad0, v);
            *dst.add(wi) = _mm512_test_epi8_mask(v, ones);
            ptr = ptr.add(64);
        }
        wi += 1;
        rem -= 64;
    }
    // SAFETY: initialized all `full_words` slots starting at `dst`.
    unsafe { out.advance(full_words) };
    let mut invalid = _mm512_test_epi8_mask(_mm512_or_si512(bad0, bad1), high_mask) != 0;
    if rem > 0 {
        // SAFETY: `ptr` points to the final `rem` bytes of `src`.
        let tail = unsafe { std::slice::from_raw_parts(ptr, rem) };
        let mut word = 0u64;
        let mut tail_bad = 0u8;
        for (i, &b) in tail.iter().enumerate() {
            tail_bad |= b;
            word |= u64::from(b & 1) << i;
        }
        out.push(word);
        invalid |= (tail_bad & 0xFE) != 0;
    }
    invalid
}

/// [`crate::bits::gather_patterns`] with AVX-512 BW, processing four slice
/// streams per pass over an L1-resident tile.
pub fn gather_patterns(bytes: &[u8]) -> Option<Vec<u8>> {
    assert!(
        bytes.len().is_multiple_of(8),
        "input length must be a multiple of 8"
    );
    let tail = bytes.len() / 8;
    if !tail.is_multiple_of(64) {
        return crate::bits::gather_patterns(bytes);
    }
    let bad = AtomicBool::new(false);
    let chunk = par::chunk_len(tail, 1 << 14, 64);
    let out = par::collect(tail, chunk, |range, sink| {
        // SAFETY: `available()` verified AVX-512F and BW, and `tail % 64 == 0`.
        let invalid = unsafe { gather8_chunk(bytes, tail, range.start, range.len(), sink) };
        if invalid {
            bad.store(true, Ordering::Relaxed);
        }
    });
    (!bad.into_inner()).then_some(out)
}

#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn gather8_chunk(
    bytes: &[u8],
    tail: usize,
    start: usize,
    len: usize,
    sink: &mut par::Sink<'_, u8>,
) -> bool {
    const TILE_VECS: usize = 16;
    const TILE_ELEMS: usize = TILE_VECS * 64;
    let src = bytes.as_ptr();
    let high_mask = _mm512_set1_epi8(0xFEu8 as i8);
    let mut bad = _mm512_setzero_si512();
    let mut lo_buf = [_mm512_setzero_si512(); TILE_VECS];
    let dst_base = sink.spare_ptr_mut(len);

    let mut off = 0;
    while off < len {
        let count = (len - off).min(TILE_ELEMS);
        let vecs = count / 64;
        let base = start + off;
        for j in 0..vecs {
            let t = base + 64 * j;
            // SAFETY: `u < 8` and `t + 64 <= tail`.
            unsafe {
                let v0 = _mm512_loadu_si512(src.add(t).cast());
                let v1 = _mm512_loadu_si512(src.add(tail + t).cast());
                let v2 = _mm512_loadu_si512(src.add(2 * tail + t).cast());
                let v3 = _mm512_loadu_si512(src.add(3 * tail + t).cast());
                bad = _mm512_or_si512(
                    bad,
                    _mm512_ternarylogic_epi32(v0, v1, _mm512_or_si512(v2, v3), 0xFE),
                );
                let t01 = _mm512_or_si512(v0, _mm512_slli_epi16(v1, 1));
                let t23 = _mm512_or_si512(_mm512_slli_epi16(v2, 2), _mm512_slli_epi16(v3, 3));
                lo_buf[j] = _mm512_or_si512(t01, t23);
            }
        }
        // SAFETY: `off + 64 * vecs <= len`.
        let out_ptr = unsafe { dst_base.add(off) };
        for j in 0..vecs {
            let t = base + 64 * j;
            // SAFETY: same bounds as pass 1.
            unsafe {
                let v4 = _mm512_loadu_si512(src.add(4 * tail + t).cast());
                let v5 = _mm512_loadu_si512(src.add(5 * tail + t).cast());
                let v6 = _mm512_loadu_si512(src.add(6 * tail + t).cast());
                let v7 = _mm512_loadu_si512(src.add(7 * tail + t).cast());
                bad = _mm512_or_si512(
                    bad,
                    _mm512_ternarylogic_epi32(v4, v5, _mm512_or_si512(v6, v7), 0xFE),
                );
                let t45 = _mm512_or_si512(_mm512_slli_epi16(v4, 4), _mm512_slli_epi16(v5, 5));
                let t67 = _mm512_or_si512(_mm512_slli_epi16(v6, 6), _mm512_slli_epi16(v7, 7));
                let res = _mm512_ternarylogic_epi32(lo_buf[j], t45, t67, 0xFE);
                _mm512_storeu_si512(out_ptr.add(64 * j).cast(), res);
            }
        }
        off += count;
    }
    // SAFETY: initialized all `len` bytes in `dst_base`.
    unsafe { sink.advance(len) };
    _mm512_test_epi8_mask(bad, high_mask) != 0
}

/// [`crate::bits::gather_patterns16`] with AVX-512 BW + VBMI.
///
/// Processes four slice streams per pass over an L1-resident tile so that
/// power-of-two slice strides do not thrash an 8-way L1D cache.
pub fn gather_patterns16(bytes: &[u8]) -> Option<Vec<u16>> {
    assert!(bytes.len().is_multiple_of(16), "input length must be a multiple of 16");
    let tail = bytes.len() / 16;
    if !tail.is_multiple_of(64) {
        return crate::bits::gather_patterns16(bytes);
    }
    let bad = AtomicBool::new(false);
    let chunk = par::chunk_len(tail, 1 << 14, 64);
    let out = par::collect(tail, chunk, |range, sink| {
        // SAFETY: `available()` verified AVX-512F, BW, and VBMI, and `tail % 64 == 0`.
        let invalid = unsafe { gather16_chunk(bytes, tail, range.start, range.len(), sink) };
        if invalid {
            bad.store(true, Ordering::Relaxed);
        }
    });
    (!bad.into_inner()).then_some(out)
}

#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
unsafe fn gather16_chunk(
    bytes: &[u8],
    tail: usize,
    start: usize,
    len: usize,
    sink: &mut par::Sink<'_, u16>,
) -> bool {
    const TILE_VECS: usize = 16; // 16 * 64 = 1024 positions (1 KiB per byte plane)
    const TILE_ELEMS: usize = TILE_VECS * 64;
    let src = bytes.as_ptr();
    let high_mask = _mm512_set1_epi8(0xFEu8 as i8);
    let idx_lo: __m512i = {
        let mut arr = [0u8; 64];
        for i in 0..32 {
            arr[2 * i] = i as u8;
            arr[2 * i + 1] = (64 + i) as u8;
        }
        // SAFETY: `arr` is 64 valid bytes.
        unsafe { _mm512_loadu_si512(arr.as_ptr().cast()) }
    };
    let idx_hi: __m512i = {
        let mut arr = [0u8; 64];
        for i in 0..32 {
            arr[2 * i] = (32 + i) as u8;
            arr[2 * i + 1] = (96 + i) as u8;
        }
        // SAFETY: `arr` is 64 valid bytes.
        unsafe { _mm512_loadu_si512(arr.as_ptr().cast()) }
    };
    let mut bad = _mm512_setzero_si512();
    let mut lo_buf = [_mm512_setzero_si512(); TILE_VECS];
    let mut hi_buf = [_mm512_setzero_si512(); TILE_VECS];
    let dst_base = sink.spare_ptr_mut(len).cast::<u8>();

    let mut off = 0;
    while off < len {
        let count = (len - off).min(TILE_ELEMS);
        let vecs = count / 64;
        let base = start + off;

        for j in 0..vecs {
            let t = base + 64 * j;
            // SAFETY: `u < 16` and `t + 64 <= tail`, so `u * tail + t + 64 <= bytes.len()`.
            unsafe {
                let v0 = _mm512_loadu_si512(src.add(t).cast());
                let v1 = _mm512_loadu_si512(src.add(tail + t).cast());
                let v2 = _mm512_loadu_si512(src.add(2 * tail + t).cast());
                let v3 = _mm512_loadu_si512(src.add(3 * tail + t).cast());
                bad = _mm512_or_si512(
                    bad,
                    _mm512_ternarylogic_epi32(v0, v1, _mm512_or_si512(v2, v3), 0xFE),
                );
                let t01 = _mm512_or_si512(v0, _mm512_slli_epi16(v1, 1));
                let t23 = _mm512_or_si512(_mm512_slli_epi16(v2, 2), _mm512_slli_epi16(v3, 3));
                lo_buf[j] = _mm512_or_si512(t01, t23);
            }
        }
        for j in 0..vecs {
            let t = base + 64 * j;
            // SAFETY: same bounds as pass 1.
            unsafe {
                let v4 = _mm512_loadu_si512(src.add(4 * tail + t).cast());
                let v5 = _mm512_loadu_si512(src.add(5 * tail + t).cast());
                let v6 = _mm512_loadu_si512(src.add(6 * tail + t).cast());
                let v7 = _mm512_loadu_si512(src.add(7 * tail + t).cast());
                bad = _mm512_or_si512(
                    bad,
                    _mm512_ternarylogic_epi32(v4, v5, _mm512_or_si512(v6, v7), 0xFE),
                );
                let t45 = _mm512_or_si512(_mm512_slli_epi16(v4, 4), _mm512_slli_epi16(v5, 5));
                let t67 = _mm512_or_si512(_mm512_slli_epi16(v6, 6), _mm512_slli_epi16(v7, 7));
                lo_buf[j] = _mm512_ternarylogic_epi32(lo_buf[j], t45, t67, 0xFE);
            }
        }
        for j in 0..vecs {
            let t = base + 64 * j;
            // SAFETY: same bounds as pass 1.
            unsafe {
                let v8 = _mm512_loadu_si512(src.add(8 * tail + t).cast());
                let v9 = _mm512_loadu_si512(src.add(9 * tail + t).cast());
                let v10 = _mm512_loadu_si512(src.add(10 * tail + t).cast());
                let v11 = _mm512_loadu_si512(src.add(11 * tail + t).cast());
                bad = _mm512_or_si512(
                    bad,
                    _mm512_ternarylogic_epi32(v8, v9, _mm512_or_si512(v10, v11), 0xFE),
                );
                let t89 = _mm512_or_si512(v8, _mm512_slli_epi16(v9, 1));
                let tab = _mm512_or_si512(_mm512_slli_epi16(v10, 2), _mm512_slli_epi16(v11, 3));
                hi_buf[j] = _mm512_or_si512(t89, tab);
            }
        }
        // SAFETY: `2 * off + 128 * vecs <= 2 * len`.
        let out_ptr = unsafe { dst_base.add(2 * off) };
        for j in 0..vecs {
            let t = base + 64 * j;
            // SAFETY: same bounds as pass 1 and `out_ptr + 128 * (j + 1) <= dst_base + 2 * len`.
            unsafe {
                let v12 = _mm512_loadu_si512(src.add(12 * tail + t).cast());
                let v13 = _mm512_loadu_si512(src.add(13 * tail + t).cast());
                let v14 = _mm512_loadu_si512(src.add(14 * tail + t).cast());
                let v15 = _mm512_loadu_si512(src.add(15 * tail + t).cast());
                bad = _mm512_or_si512(
                    bad,
                    _mm512_ternarylogic_epi32(v12, v13, _mm512_or_si512(v14, v15), 0xFE),
                );
                let tcd = _mm512_or_si512(_mm512_slli_epi16(v12, 4), _mm512_slli_epi16(v13, 5));
                let tef = _mm512_or_si512(_mm512_slli_epi16(v14, 6), _mm512_slli_epi16(v15, 7));
                let hi = _mm512_ternarylogic_epi32(hi_buf[j], tcd, tef, 0xFE);
                let lo = lo_buf[j];
                let o0 = _mm512_permutex2var_epi8(lo, idx_lo, hi);
                let o1 = _mm512_permutex2var_epi8(lo, idx_hi, hi);
                _mm512_storeu_si512(out_ptr.add(128 * j).cast(), o0);
                _mm512_storeu_si512(out_ptr.add(128 * j + 64).cast(), o1);
            }
        }
        off += count;
    }
    // SAFETY: initialized all `len` u16 slots in `dst_base`.
    unsafe { sink.advance(len) };
    _mm512_test_epi8_mask(bad, high_mask) != 0
}

/// Horizontal sum of the eight 64-bit lanes of a ZMM register.
#[target_feature(enable = "avx512f,avx512vl")]
#[inline]
unsafe fn reduce_add_u64(v: __m512i) -> u64 {
    let lo256 = _mm512_castsi512_si256(v);
    let hi256 = _mm512_extracti64x4_epi64(v, 1);
    let s256 = _mm256_add_epi64(lo256, hi256);
    let lo128 = _mm256_castsi256_si128(s256);
    let hi128 = _mm256_extracti128_si256(s256, 1);
    let s128 = _mm_add_epi64(lo128, hi128);
    let hi64 = _mm_unpackhi_epi64(s128, s128);
    _mm_cvtsi128_si64(_mm_add_epi64(s128, hi64)) as u64
}

/// Horizontal sum of four ZMM registers of eight 64-bit lanes each, in parallel.
#[target_feature(enable = "avx512f,avx512vl")]
#[inline]
unsafe fn reduce_add_4_u64(v0: __m512i, v1: __m512i, v2: __m512i, v3: __m512i) -> [u64; 4] {
    let a0 = _mm256_add_epi64(_mm512_castsi512_si256(v0), _mm512_extracti64x4_epi64(v0, 1));
    let a1 = _mm256_add_epi64(_mm512_castsi512_si256(v1), _mm512_extracti64x4_epi64(v1, 1));
    let a2 = _mm256_add_epi64(_mm512_castsi512_si256(v2), _mm512_extracti64x4_epi64(v2, 1));
    let a3 = _mm256_add_epi64(_mm512_castsi512_si256(v3), _mm512_extracti64x4_epi64(v3, 1));
    let s01 = _mm256_add_epi64(_mm256_unpacklo_epi64(a0, a1), _mm256_unpackhi_epi64(a0, a1));
    let s23 = _mm256_add_epi64(_mm256_unpacklo_epi64(a2, a3), _mm256_unpackhi_epi64(a2, a3));
    let lo = _mm256_permute2x128_si256::<0x20>(s01, s23);
    let hi = _mm256_permute2x128_si256::<0x31>(s01, s23);
    let res = _mm256_add_epi64(lo, hi);
    let mut out = [0u64; 4];
    // SAFETY: `out` is 32 valid bytes.
    unsafe { _mm256_storeu_si256(out.as_mut_ptr().cast(), res) };
    out
}

/// `R x S` grid of `popcount((x & !inactive) ^ negative)` over `len` words
/// using AVX-512 `vpternlogq` (0x9A) + `vpopcntq` + `vpaddq`.
///
/// Enabling `avx512vl` allows all 32 ZMM registers to hold accumulators
/// without spilling through `xmm0..15` during initialization or reduction.
#[target_feature(enable = "avx512f,avx512vl,avx512vpopcntdq")]
unsafe fn first_layer_grid<const R: usize, const S: usize>(
    sources: [*const u64; S],
    inactive: [*const u64; R],
    negative: [*const u64; R],
    len: usize,
) -> [[u64; S]; R] {
    let mut acc = [[_mm512_setzero_si512(); S]; R];
    let mut w = 0usize;
    while w + 8 <= len {
        // SAFETY: `w + 8 <= len` guarantees 8 valid `u64` words at each pointer + `w`.
        unsafe {
            let a: [__m512i; R] =
                std::array::from_fn(|r| _mm512_loadu_si512(inactive[r].add(w).cast()));
            let n: [__m512i; R] =
                std::array::from_fn(|r| _mm512_loadu_si512(negative[r].add(w).cast()));
            for s in 0..S {
                let x = _mm512_loadu_si512(sources[s].add(w).cast());
                for r in 0..R {
                    // (x & !a) ^ n has truth table 0x9A for (A=x, B=a, C=n).
                    let signed = _mm512_ternarylogic_epi64(x, a[r], n[r], 0x9A);
                    acc[r][s] = _mm512_add_epi64(acc[r][s], _mm512_popcnt_epi64(signed));
                }
            }
        }
        w += 8;
    }
    let mut counts = [[0u64; S]; R];
    if S == 8 {
        for r in 0..R {
            let lo = reduce_add_4_u64(acc[r][0], acc[r][1], acc[r][2], acc[r][3]);
            let hi = reduce_add_4_u64(acc[r][4], acc[r][5], acc[r][6], acc[r][7]);
            counts[r][0..4].copy_from_slice(&lo);
            counts[r][4..8].copy_from_slice(&hi);
        }
    } else {
        for r in 0..R {
            for s in 0..S {
                counts[r][s] = reduce_add_u64(acc[r][s]);
            }
        }
    }
    while w < len {
        // SAFETY: `w < len` is within every pointer's slice.
        unsafe {
            for r in 0..R {
                let a = *inactive[r].add(w);
                let n = *negative[r].add(w);
                for s in 0..S {
                    let x = *sources[s].add(w);
                    counts[r][s] += u64::from(((x & !a) ^ n).count_ones());
                }
            }
        }
        w += 1;
    }
    counts
}

/// `R x S` grid of `popcount((x & !inactive) ^ negative)` over `len` words
/// reading pre-packed contiguous source ZMMs `[w_vec * S + s]` to eliminate
/// power-of-two L1D cache-set conflicts across the `S` source streams.
#[target_feature(enable = "avx512f,avx512vl,avx512vpopcntdq")]
unsafe fn first_layer_grid_packed<const R: usize, const S: usize>(
    src_pack: &[__m512i],
    sources: [*const u64; S],
    inactive: [*const u64; R],
    negative: [*const u64; R],
    len: usize,
) -> [[u64; S]; R] {
    let mut acc = [[_mm512_setzero_si512(); S]; R];
    let vec_steps = len / 8;
    let sp = src_pack.as_ptr();
    for wv in 0..vec_steps {
        let w = wv * 8;
        // SAFETY: `w + 8 <= len` and `wv * S + S <= src_pack.len()`.
        unsafe {
            let a: [__m512i; R] =
                std::array::from_fn(|r| _mm512_loadu_si512(inactive[r].add(w).cast()));
            let n: [__m512i; R] =
                std::array::from_fn(|r| _mm512_loadu_si512(negative[r].add(w).cast()));
            let xp = sp.add(wv * S);
            for s in 0..S {
                let x = *xp.add(s);
                for r in 0..R {
                    // (x & !a) ^ n has truth table 0x9A for (A=x, B=a, C=n).
                    let signed = _mm512_ternarylogic_epi64(x, a[r], n[r], 0x9A);
                    acc[r][s] = _mm512_add_epi64(acc[r][s], _mm512_popcnt_epi64(signed));
                }
            }
        }
    }
    let mut counts = [[0u64; S]; R];
    if S == 8 {
        for r in 0..R {
            let lo = reduce_add_4_u64(acc[r][0], acc[r][1], acc[r][2], acc[r][3]);
            let hi = reduce_add_4_u64(acc[r][4], acc[r][5], acc[r][6], acc[r][7]);
            counts[r][0..4].copy_from_slice(&lo);
            counts[r][4..8].copy_from_slice(&hi);
        }
    } else {
        for r in 0..R {
            for s in 0..S {
                counts[r][s] = reduce_add_u64(acc[r][s]);
            }
        }
    }
    let mut w = vec_steps * 8;
    while w < len {
        // SAFETY: `w < len` is within every pointer's slice.
        unsafe {
            for r in 0..R {
                let a = *inactive[r].add(w);
                let n = *negative[r].add(w);
                for s in 0..S {
                    let x = *sources[s].add(w);
                    counts[r][s] += u64::from(((x & !a) ^ n).count_ones());
                }
            }
        }
        w += 1;
    }
    counts
}

/// Pack 8 source streams `[0..vec_steps * 8]` into contiguous `[wv * 8 + s]` ZMMs.
#[target_feature(enable = "avx512f")]
unsafe fn pack_source_strip8(sources: [*const u64; 8], vec_steps: usize, dst: &mut [__m512i]) {
    let dp = dst.as_mut_ptr();
    for (s, &sp) in sources.iter().enumerate() {
        for wv in 0..vec_steps {
            // SAFETY: caller guarantees `sp` covers `vec_steps * 8` words and `dst.len() >= vec_steps * 8`.
            unsafe {
                *dp.add(wv * 8 + s) = _mm512_loadu_si512(sp.add(wv * 8).cast());
            }
        }
    }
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

/// See [`crate::planes::first_layer_planes`], accelerated with 2x8 AVX-512
/// `vpternlogq` + `vpopcntq` tiles over L1-packed source strips.
pub fn first_layer_planes(planes: &TernaryPlanes, source: &[u64], out: &mut [i64]) {
    planes.check();
    let words = planes.words;
    assert!(words > 0 && source.len().is_multiple_of(words));
    let blocks = source.len() / words;
    assert_eq!(out.len(), planes.rows * blocks);
    // SAFETY: `out` owns `planes.rows * blocks` contiguous `i64`s with stride `blocks`.
    unsafe { first_layer_planes_strided(planes, source, out.as_mut_ptr(), blocks, blocks) };
}

/// See [`crate::planes::first_layer_planes_i16`], accelerated with 2x8 AVX-512
/// `vpternlogq` + `vpopcntq` tiles over L1-packed source strips.
pub fn first_layer_planes_i16(planes: &TernaryPlanes, source: &[u64], out: &mut [i16]) {
    planes.check();
    assert!(
        planes.max_abs_bound() <= i16::MAX as u64,
        "AVX-512 first_layer_planes_i16 requires max_abs_bound <= i16::MAX"
    );
    let words = planes.words;
    assert!(words > 0 && source.len().is_multiple_of(words));
    let blocks = source.len() / words;
    assert_eq!(out.len(), planes.rows * blocks);
    // SAFETY: `out` owns `planes.rows * blocks` contiguous `i16`s with stride `blocks`.
    unsafe { first_layer_planes_strided(planes, source, out.as_mut_ptr(), blocks, blocks) };
}

/// Write a column chunk of the first layer directly into `columns` without
/// a temporary buffer or copy.
pub(crate) fn first_layer_planes_columns(
    planes: &TernaryPlanes,
    source: &[u64],
    columns: &mut par::Columns<'_, i64>,
) {
    planes.check();
    let words = planes.words;
    assert!(words > 0 && source.len().is_multiple_of(words));
    let blocks = source.len() / words;
    assert_eq!(columns.rows(), planes.rows);
    assert_eq!(columns.len(), blocks);
    if planes.rows == 0 || blocks == 0 {
        return;
    }
    let stride = columns.row_stride();
    let base = columns.row_ptr_mut(0);
    // SAFETY: `columns` exclusively owns `blocks` columns of every row at stride `stride`.
    unsafe { first_layer_planes_strided(planes, source, base, blocks, stride) };
}

/// Write a column chunk of the first layer directly into `i16` `columns`.
pub(crate) fn first_layer_planes_columns_i16(
    planes: &TernaryPlanes,
    source: &[u64],
    columns: &mut par::Columns<'_, i16>,
) {
    planes.check();
    debug_assert!(planes.max_abs_bound() <= i16::MAX as u64);
    let words = planes.words;
    assert!(words > 0 && source.len().is_multiple_of(words));
    let blocks = source.len() / words;
    assert_eq!(columns.rows(), planes.rows);
    assert_eq!(columns.len(), blocks);
    if planes.rows == 0 || blocks == 0 {
        return;
    }
    let stride = columns.row_stride();
    let base = columns.row_ptr_mut(0);
    // SAFETY: `columns` exclusively owns `blocks` columns of every row at stride `stride`.
    unsafe { first_layer_planes_strided(planes, source, base, blocks, stride) };
}

unsafe fn first_layer_planes_strided<T: FirstLayerAccum>(
    planes: &TernaryPlanes,
    source: &[u64],
    dst_base: *mut T,
    blocks: usize,
    dst_stride: usize,
) {
    let words = planes.words;
    let rows = planes.rows;
    if rows == 0 || blocks == 0 {
        return;
    }
    for row in 0..rows {
        let init = T::init_neg(planes.negative_counts[row]);
        // SAFETY: caller grants exclusive access to `[row * dst_stride .. + blocks]`.
        unsafe {
            std::slice::from_raw_parts_mut(dst_base.add(row * dst_stride), blocks).fill(init);
        }
    }
    const L2_PLANE_BYTES: usize = 700 << 10;
    // Cap at 256 words so the 8-stream packed source buffer stays <= 16 KiB (L1D-hot).
    let word_chunk = (L2_PLANE_BYTES / (2 * 8 * rows.max(1)) / 8 * 8)
        .clamp(8, 256)
        .min(words);
    // SAFETY: `available()` verified AVX-512F.
    let mut src_pack = vec![unsafe { _mm512_setzero_si512() }; (word_chunk / 8).max(1) * 8];

    for w0 in (0..words).step_by(word_chunk) {
        let len = word_chunk.min(words - w0);
        let vec_steps = len / 8;
        let mut b = 0;
        while b + 8 <= blocks {
            let sources: [*const u64; 8] =
                std::array::from_fn(|s| source[(b + s) * words + w0..].as_ptr());
            if vec_steps > 0 {
                // SAFETY: `available()` verified AVX-512F, and `src_pack.len() >= vec_steps * 8`.
                unsafe { pack_source_strip8(sources, vec_steps, &mut src_pack) };
            }
            let mut row = 0;
            while row + 2 <= rows {
                let inactive: [*const u64; 2] =
                    std::array::from_fn(|r| planes.inactive[(row + r) * words + w0..].as_ptr());
                let negative: [*const u64; 2] =
                    std::array::from_fn(|r| planes.negative[(row + r) * words + w0..].as_ptr());
                // SAFETY: `available()` verified AVX-512F + VL + VPOPCNTDQ, and slices cover `len`.
                let c = unsafe {
                    first_layer_grid_packed::<2, 8>(&src_pack, sources, inactive, negative, len)
                };
                for r in 0..2 {
                    // SAFETY: caller grants exclusive access to `[(row + r) * dst_stride + b .. + 8]`.
                    unsafe {
                        let dst = dst_base.add((row + r) * dst_stride + b);
                        for s in 0..8 {
                            (*dst.add(s)).add_count(c[r][s]);
                        }
                    }
                }
                row += 2;
            }
            while row < rows {
                let inactive = [planes.inactive[row * words + w0..].as_ptr()];
                let negative = [planes.negative[row * words + w0..].as_ptr()];
                // SAFETY: same as above.
                let c = unsafe {
                    first_layer_grid_packed::<1, 8>(&src_pack, sources, inactive, negative, len)
                };
                // SAFETY: same as above.
                unsafe {
                    let dst = dst_base.add(row * dst_stride + b);
                    for s in 0..8 {
                        (*dst.add(s)).add_count(c[0][s]);
                    }
                }
                row += 1;
            }
            b += 8;
        }
        while b < blocks {
            let sources = [source[b * words + w0..].as_ptr()];
            let mut row = 0;
            while row + 4 <= rows {
                let inactive: [*const u64; 4] =
                    std::array::from_fn(|r| planes.inactive[(row + r) * words + w0..].as_ptr());
                let negative: [*const u64; 4] =
                    std::array::from_fn(|r| planes.negative[(row + r) * words + w0..].as_ptr());
                // SAFETY: same as above.
                let c = unsafe { first_layer_grid::<4, 1>(sources, inactive, negative, len) };
                for r in 0..4 {
                    // SAFETY: caller grants exclusive access to `[(row + r) * dst_stride + b]`.
                    unsafe { (*dst_base.add((row + r) * dst_stride + b)).add_count(c[r][0]) };
                }
                row += 4;
            }
            while row < rows {
                let inactive = [planes.inactive[row * words + w0..].as_ptr()];
                let negative = [planes.negative[row * words + w0..].as_ptr()];
                // SAFETY: same as above.
                let c = unsafe { first_layer_grid::<1, 1>(sources, inactive, negative, len) };
                // SAFETY: caller grants exclusive access to `[row * dst_stride + b]`.
                unsafe { (*dst_base.add(row * dst_stride + b)).add_count(c[0][0]) };
                row += 1;
            }
            b += 1;
        }
    }
}

/// `R x C` tile of Hamming distances over `len` words using AVX-512 `vpxorq` +
/// `vpopcntq` + `vpaddq`.
#[target_feature(enable = "avx512f,avx512vl,avx512vpopcntdq")]
unsafe fn xor_gram_tile<const R: usize, const C: usize>(
    a: [*const u64; R],
    b: [*const u64; C],
    len: usize,
) -> [[u64; C]; R] {
    let mut acc = [[_mm512_setzero_si512(); C]; R];
    let mut w = 0usize;
    while w + 8 <= len {
        // SAFETY: `w + 8 <= len` guarantees 8 valid `u64` words at each pointer + `w`.
        unsafe {
            let av: [__m512i; R] =
                std::array::from_fn(|r| _mm512_loadu_si512(a[r].add(w).cast()));
            for c in 0..C {
                let bv = _mm512_loadu_si512(b[c].add(w).cast());
                for r in 0..R {
                    let x = _mm512_xor_si512(av[r], bv);
                    acc[r][c] = _mm512_add_epi64(acc[r][c], _mm512_popcnt_epi64(x));
                }
            }
        }
        w += 8;
    }
    let mut out = [[0u64; C]; R];
    for r in 0..R {
        for c in 0..C {
            out[r][c] = reduce_add_u64(acc[r][c]);
        }
    }
    while w < len {
        // SAFETY: `w < len` is within every pointer's slice.
        unsafe {
            for r in 0..R {
                let x = *a[r].add(w);
                for c in 0..C {
                    out[r][c] += u64::from((x ^ *b[c].add(w)).count_ones());
                }
            }
        }
        w += 1;
    }
    out
}

/// See [`crate::reference::xor_gram`], accelerated with zero-spill 4x5 AVX-512
/// `vpxorq` + `vpopcntq` tiles over L2-sized word chunks.
pub fn xor_gram(blocks: &[&[u64]]) -> Vec<u64> {
    const CHUNK_BYTES: usize = 768 << 10;
    let k = blocks.len();
    let mut gram = vec![0u64; k * k];
    let Some(first) = blocks.first() else {
        return gram;
    };
    let words = first.len();
    assert!(blocks.iter().all(|b| b.len() == words));
    let chunk = (CHUNK_BYTES / (8 * k.max(1)) / 8 * 8).clamp(8, words.max(8));
    for start in (0..words).step_by(chunk) {
        let len = chunk.min(words - start);
        for u0 in (0..k).step_by(4) {
            let a: [*const u64; 4] =
                std::array::from_fn(|r| blocks[(u0 + r).min(k - 1)][start..].as_ptr());
            let mut v0 = u0;
            while v0 < k {
                let b: [*const u64; 5] =
                    std::array::from_fn(|c| blocks[(v0 + c).min(k - 1)][start..].as_ptr());
                // SAFETY: `available()` verified AVX-512F + VL + VPOPCNTDQ, and slices cover `len`.
                let d = unsafe { xor_gram_tile::<4, 5>(a, b, len) };
                for r in 0..4 {
                    for c in 0..5 {
                        let (u, v) = (u0 + r, v0 + c);
                        if u < v && v < k {
                            gram[u * k + v] += d[r][c];
                        }
                    }
                }
                v0 += 5;
            }
        }
    }
    for u in 0..k {
        for v in u + 1..k {
            gram[v * k + u] = gram[u * k + v];
        }
    }
    gram
}

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn narrow_i64_to_i16_avx512(src: &[i64], dst: &mut [i16]) {
    let n = src.len();
    let mut a = 0;
    while a + 8 <= n {
        // SAFETY: `a + 8 <= n` keeps both slices in bounds.
        unsafe {
            let v = _mm512_loadu_si512(src.as_ptr().add(a).cast());
            let narrow = _mm512_cvtepi64_epi16(v);
            _mm_storeu_si128(dst.as_mut_ptr().add(a).cast(), narrow);
        }
        a += 8;
    }
    while a < n {
        dst[a] = src[a] as i16;
        a += 1;
    }
}

trait Avx512DenseSample: Copy + Sync {
    unsafe fn copy_to_i16(src: &[Self], dst: &mut [i16]);
}

impl Avx512DenseSample for i64 {
    #[inline]
    unsafe fn copy_to_i16(src: &[Self], dst: &mut [i16]) {
        // SAFETY: caller verified AVX-512F.
        unsafe { narrow_i64_to_i16_avx512(src, dst) };
    }
}

impl Avx512DenseSample for i16 {
    #[inline]
    unsafe fn copy_to_i16(src: &[Self], dst: &mut [i16]) {
        dst.copy_from_slice(src);
    }
}

/// See [`crate::field::dense_layer_i64`], accelerated with AVX-512 VNNI
/// `vpdpwssd` on 4x4 tiles when inputs fit in `i16` and partial sums fit in `i32`.
pub fn dense_layer_i64(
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
        |remaining, k, k_pad, c_mat, range, columns| {
            // SAFETY: Dispatch verified AVX-512F, BW, VL and VNNI.
            unsafe {
                dense_layer_i16_chunk(
                    groups, c_in, c_out, radix, remaining, k, k_pad, c_mat, input, range, columns,
                )
            }
        },
    );
}

/// [`dense_layer_i64`] reading `i16` inputs directly.
pub fn dense_layer_i16_to_i64(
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
        |remaining, k, k_pad, c_mat, range, columns| {
            // SAFETY: Dispatch verified AVX-512F, BW, VL and VNNI.
            unsafe {
                dense_layer_i16_chunk(
                    groups, c_in, c_out, radix, remaining, k, k_pad, c_mat, input, range, columns,
                )
            }
        },
    );
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
#[allow(clippy::too_many_arguments)]
unsafe fn dense_layer_i16_chunk<T: Avx512DenseSample>(
    groups: usize,
    c_in: usize,
    c_out: usize,
    radix: usize,
    remaining: usize,
    k: usize,
    k_pad: usize,
    c_mat: &[i16],
    input: &[T],
    range: std::ops::Range<usize>,
    columns: &mut par::Columns<'_, i64>,
) {
    let mut x_tile = vec![0i16; 4 * k_pad];
    let pack_row = |dst: &mut [i16], g: usize, rem: usize| {
        for i in 0..c_in {
            let src = &input[(g * c_in + i) * remaining + rem * radix..][..radix];
            let d = &mut dst[i * radix..][..radix];
            // SAFETY: AVX-512F is enabled on this function.
            unsafe { T::copy_to_i16(src, d) };
        }
    };
    for g in 0..groups {
        let c_group = &c_mat[g * c_out * k_pad..];
        let mut rem = range.start;
        while rem + 4 <= range.end {
            for i in 0..c_in {
                let base = (g * c_in + i) * remaining + rem * radix;
                for r in 0..4 {
                    let src = &input[base + r * radix..][..radix];
                    let d = &mut x_tile[r * k_pad + i * radix..][..radix];
                    // SAFETY: AVX-512F is enabled on this function.
                    unsafe { T::copy_to_i16(src, d) };
                }
            }
            let xp = [
                x_tile.as_ptr(),
                x_tile.as_ptr().wrapping_add(k_pad),
                x_tile.as_ptr().wrapping_add(2 * k_pad),
                x_tile.as_ptr().wrapping_add(3 * k_pad),
            ];
            let off = rem - range.start;
            let mut o = 0;
            while o + 4 <= c_out {
                let cp = [
                    c_group.as_ptr().wrapping_add(o * k_pad),
                    c_group.as_ptr().wrapping_add((o + 1) * k_pad),
                    c_group.as_ptr().wrapping_add((o + 2) * k_pad),
                    c_group.as_ptr().wrapping_add((o + 3) * k_pad),
                ];
                let mut a = [[_mm512_setzero_si512(); 4]; 4];
                let mut p = 0;
                while p < k_pad {
                    // SAFETY: `k_pad` is a multiple of 32 and each pointer addresses `k_pad` i16s.
                    unsafe {
                        let xv0 = _mm512_loadu_si512(xp[0].add(p).cast());
                        let xv1 = _mm512_loadu_si512(xp[1].add(p).cast());
                        let xv2 = _mm512_loadu_si512(xp[2].add(p).cast());
                        let xv3 = _mm512_loadu_si512(xp[3].add(p).cast());
                        let xv = [xv0, xv1, xv2, xv3];
                        for oi in 0..4 {
                            let cv = _mm512_loadu_si512(cp[oi].add(p).cast());
                            for ri in 0..4 {
                                a[oi][ri] = _mm512_dpwssd_epi32(a[oi][ri], cv, xv[ri]);
                            }
                        }
                    }
                    p += 32;
                }
                for oi in 0..4 {
                    let dst = &mut columns.row(g * c_out + o + oi)[off..][..4];
                    for ri in 0..4 {
                        dst[ri] = i64::from(_mm512_reduce_add_epi32(a[oi][ri]));
                    }
                }
                o += 4;
            }
            while o < c_out {
                let cp = c_group.as_ptr().wrapping_add(o * k_pad);
                let mut a = [_mm512_setzero_si512(); 4];
                let mut p = 0;
                while p < k_pad {
                    // SAFETY: `cp` and `xp` each hold `k_pad` i16s.
                    unsafe {
                        let cv = _mm512_loadu_si512(cp.add(p).cast());
                        for ri in 0..4 {
                            let xv = _mm512_loadu_si512(xp[ri].add(p).cast());
                            a[ri] = _mm512_dpwssd_epi32(a[ri], cv, xv);
                        }
                    }
                    p += 32;
                }
                let dst = &mut columns.row(g * c_out + o)[off..][..4];
                for ri in 0..4 {
                    dst[ri] = i64::from(_mm512_reduce_add_epi32(a[ri]));
                }
                o += 1;
            }
            rem += 4;
        }
        while rem < range.end {
            pack_row(&mut x_tile[..k], g, rem);
            let x0 = x_tile.as_ptr();
            let off = rem - range.start;
            for o in 0..c_out {
                let cp = c_group.as_ptr().wrapping_add(o * k_pad);
                let mut acc = _mm512_setzero_si512();
                let mut p = 0;
                while p < k_pad {
                    // SAFETY: `cp` and `x0` hold `k_pad` i16s.
                    unsafe {
                        let cv = _mm512_loadu_si512(cp.add(p).cast());
                        let xv = _mm512_loadu_si512(x0.add(p).cast());
                        acc = _mm512_dpwssd_epi32(acc, cv, xv);
                    }
                    p += 32;
                }
                columns.row(g * c_out + o)[off] = i64::from(_mm512_reduce_add_epi32(acc));
            }
            rem += 1;
        }
    }
}

/// [`crate::bits::byte_columns`] with AVX-512 VBMI + BITALG: transposes an
/// 8x64 bit matrix using two `vpermb` shuffles and eight `vpshufbitqmb` ops.
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512bitalg")]
#[inline]
unsafe fn byte_columns_inner(rows: &[u64; 8]) -> [u8; 64] {
    let byte_transpose_idx: [u8; 64] = std::array::from_fn(|i| {
        let q = i / 8;
        let u = i % 8;
        (u * 8 + q) as u8
    });
    let bit_idx0: [u8; 64] = std::array::from_fn(|i| ((i % 8) * 8) as u8);
    // SAFETY: local arrays are 64 valid bytes.
    unsafe {
        let raw = _mm512_loadu_si512(rows.as_ptr().cast());
        let tr = _mm512_loadu_si512(byte_transpose_idx.as_ptr().cast());
        let grouped = _mm512_permutexvar_epi8(tr, raw);
        let ones = _mm512_set1_epi8(1);
        let mut idx = _mm512_loadu_si512(bit_idx0.as_ptr().cast());
        let mut masks = [0u64; 8];
        for m in &mut masks {
            *m = _mm512_bitshuffle_epi64_mask(grouped, idx);
            idx = _mm512_add_epi8(idx, ones);
        }
        let packed = _mm512_loadu_si512(masks.as_ptr().cast());
        let ordered = _mm512_permutexvar_epi8(tr, packed);
        let mut out = [0u8; 64];
        _mm512_storeu_si512(out.as_mut_ptr().cast(), ordered);
        out
    }
}

/// [`crate::bits::byte_columns`] with AVX-512 VBMI + BITALG.
#[cfg(test)]
#[inline]
pub fn byte_columns(rows: &[u64; 8]) -> [u8; 64] {
    assert!(available(), "AVX-512 backend is not available");
    // SAFETY: `available()` verified AVX-512F, BW, VBMI, and BITALG.
    unsafe { byte_columns_inner(rows) }
}

/// Pack `weights` into `[groups4][16]` `i32` words for AVX-512 VNNI `vpdpbusd`.
fn pack_weights_vnni<E: Field>(weights: &[E]) -> Vec<i32> {
    let g4 = weights.len().div_ceil(4);
    let mut out = vec![0i32; g4 * 16];
    for g in 0..g4 {
        let mut bs = [[0u8; 16]; 4];
        for r in 0..4 {
            if 4 * g + r < weights.len() {
                let limbs = weights[4 * g + r].to_limbs();
                for k in 0..4 {
                    bs[r][4 * k..4 * k + 4].copy_from_slice(&limbs[k].to_le_bytes());
                }
            }
        }
        for b in 0..16 {
            out[g * 16 + b] = i32::from_le_bytes([bs[0][b], bs[1][b], bs[2][b], bs[3][b]]);
        }
    }
    out
}

/// Reduce 16 negated byte-plane `i32` accumulators into 16 canonical [`Ext2`] values.
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
#[inline]
unsafe fn reduce16_ext2(acc: &[__m512i; 16], dst: *mut Ext2) {
    let zero = _mm512_setzero_si512();
    // Negate and pair adjacent byte planes in 32-bit lanes:
    // for `count <= 65536`, `pos[b] <= 65536 * 255 < 2^24`, so
    // `pos[2k] + (pos[2k+1] << 8) < 2^32` fits in `u32` without overflow.
    let mut pair = [zero; 8];
    for k in 0..8 {
        let lo = _mm512_sub_epi32(zero, acc[2 * k]);
        let hi = _mm512_sub_epi32(zero, acc[2 * k + 1]);
        pair[k] = _mm512_add_epi32(lo, _mm512_slli_epi32(hi, 8));
    }
    let mask32 = _mm512_set1_epi64(0xFFFF_FFFF);
    let c59 = _mm512_set1_epi64(59);
    let p64 = _mm512_set1_epi64(0u64.wrapping_sub(59) as i64);
    let out_lo_idx = _mm512_setr_epi64(0, 8, 1, 9, 2, 10, 3, 11);
    let out_hi_idx = _mm512_setr_epi64(4, 12, 5, 13, 6, 14, 7, 15);

    for half in 0..2 {
        let mut p = [zero; 8];
        for k in 0..8 {
            let v256 = if half == 0 {
                _mm512_castsi512_si256(pair[k])
            } else {
                _mm512_extracti64x4_epi64(pair[k], 1)
            };
            p[k] = _mm512_cvtepu32_epi64(v256);
        }
        let mut coords = [zero; 2];
        for coord in 0..2 {
            let b = coord * 4;
            let lo = _mm512_add_epi64(p[b], _mm512_slli_epi64(p[b + 1], 16));
            let hi = _mm512_add_epi64(p[b + 2], _mm512_slli_epi64(p[b + 3], 16));
            let mid = _mm512_add_epi64(_mm512_srli_epi64(lo, 32), hi);
            let lo64 = _mm512_or_si512(_mm512_and_si512(lo, mask32), _mm512_slli_epi64(mid, 32));
            let hi64 = _mm512_srli_epi64(mid, 32);
            let fold = _mm512_mul_epu32(hi64, c59);
            let sum = _mm512_add_epi64(lo64, fold);
            let carry = _mm512_cmplt_epu64_mask(sum, lo64);
            let ge_p = _mm512_cmpge_epu64_mask(sum, p64);
            coords[coord] = _mm512_mask_add_epi64(sum, carry | ge_p, sum, c59);
        }
        let o0 = _mm512_permutex2var_epi64(coords[0], out_lo_idx, coords[1]);
        let o1 = _mm512_permutex2var_epi64(coords[0], out_hi_idx, coords[1]);
        // SAFETY: `dst` addresses 16 writable `Ext2` values.
        unsafe {
            _mm512_storeu_si512(dst.add(half * 8).cast(), o0);
            _mm512_storeu_si512(dst.add(half * 8 + 4).cast(), o1);
        }
    }
}

/// Reduce 16 negated byte-plane `i32` accumulators into 16 canonical [`Fp128`] values.
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
#[inline]
unsafe fn reduce16_fp128(acc: &[__m512i; 16], dst: *mut Fp128) {
    let zero = _mm512_setzero_si512();
    let mut pair = [zero; 8];
    for k in 0..8 {
        let lo = _mm512_sub_epi32(zero, acc[2 * k]);
        let hi = _mm512_sub_epi32(zero, acc[2 * k + 1]);
        pair[k] = _mm512_add_epi32(lo, _mm512_slli_epi32(hi, 8));
    }
    let mask32 = _mm512_set1_epi64(0xFFFF_FFFF);
    let c128 = _mm512_set1_epi64(0x6A23_801Fi64);
    let p_lo = _mm512_set1_epi64(0u64.wrapping_sub(0x6A23_801F) as i64);
    let ones_all = _mm512_set1_epi64(-1);
    let one = _mm512_set1_epi64(1);
    let out_lo_idx = _mm512_setr_epi64(0, 8, 1, 9, 2, 10, 3, 11);
    let out_hi_idx = _mm512_setr_epi64(4, 12, 5, 13, 6, 14, 7, 15);

    for half in 0..2 {
        let mut p = [zero; 8];
        for k in 0..8 {
            let v256 = if half == 0 {
                _mm512_castsi512_si256(pair[k])
            } else {
                _mm512_extracti64x4_epi64(pair[k], 1)
            };
            p[k] = _mm512_cvtepu32_epi64(v256);
        }
        let l0 = _mm512_add_epi64(p[0], _mm512_slli_epi64(p[1], 16));
        let l1 = _mm512_add_epi64(p[2], _mm512_slli_epi64(p[3], 16));
        let l2 = _mm512_add_epi64(p[4], _mm512_slli_epi64(p[5], 16));
        let l3 = _mm512_add_epi64(p[6], _mm512_slli_epi64(p[7], 16));

        let mid0 = _mm512_add_epi64(_mm512_srli_epi64(l0, 32), l1);
        let lo0 = _mm512_or_si512(_mm512_and_si512(l0, mask32), _mm512_slli_epi64(mid0, 32));
        let mid1 = _mm512_add_epi64(_mm512_srli_epi64(mid0, 32), l2);
        let mid2 = _mm512_add_epi64(_mm512_srli_epi64(mid1, 32), l3);
        let hi0 = _mm512_or_si512(_mm512_and_si512(mid1, mask32), _mm512_slli_epi64(mid2, 32));
        let top = _mm512_srli_epi64(mid2, 32);

        // For count <= 65536, top < 2^17 and C < 2^31, so top * C < 2^48 < 2^64.
        let fold = _mm512_mul_epu32(top, c128);
        let lo1 = _mm512_add_epi64(lo0, fold);
        let c0 = _mm512_cmplt_epu64_mask(lo1, lo0);
        let hi1 = _mm512_mask_add_epi64(hi0, c0, hi0, one);
        let overflow = _mm512_cmplt_epu64_mask(hi1, hi0);
        let ge_p = _mm512_cmpeq_epi64_mask(hi1, ones_all) & _mm512_cmpge_epu64_mask(lo1, p_lo);
        let adj = overflow | ge_p;
        let lo2 = _mm512_mask_add_epi64(lo1, adj, lo1, c128);
        let c2 = _mm512_cmplt_epu64_mask(lo2, lo1);
        let hi2 = _mm512_mask_add_epi64(hi1, c2, hi1, one);

        let o0 = _mm512_permutex2var_epi64(lo2, out_lo_idx, hi2);
        let o1 = _mm512_permutex2var_epi64(lo2, out_hi_idx, hi2);
        // SAFETY: `dst` addresses 16 writable `Fp128` values.
        unsafe {
            _mm512_storeu_si512(dst.add(half * 8).cast(), o0);
            _mm512_storeu_si512(dst.add(half * 8 + 4).cast(), o1);
        }
    }
}

/// VNNI `vpdpbusd` materialize kernel for `Ext2` (`IS_EXT2 = true`) and `Fp128`
/// (`IS_EXT2 = false`). Expands 4 rows' bits via `vpmovm2b` into `{0, -1}`
/// bytes and accumulates 16 byte-planes in registers with zero random table lookups.
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")]
#[allow(clippy::too_many_arguments)]
unsafe fn materialize_vnni_chunk<const IS_EXT2: bool, E: Field>(
    words: &[u64],
    tail_words: usize,
    count: usize,
    w_pack: &[i32],
    start_word: usize,
    n_words: usize,
    dst: &mut [std::mem::MaybeUninit<E>],
) {
    const TW: usize = 4; // 4 words = 256 bits per row; keeps bits_buf L1-resident for k <= 7
    let g4 = count.div_ceil(4);
    let zero_row = if count < g4 * 4 {
        vec![0u64; tail_words]
    } else {
        Vec::new()
    };
    let row_ptrs: Vec<*const u64> = (0..g4 * 4)
        .map(|u| {
            if u < count {
                words[u * tail_words..].as_ptr()
            } else {
                zero_row.as_ptr()
            }
        })
        .collect();
    let mut bits_buf = vec![_mm512_setzero_si512(); TW * 4 * g4];
    let mut nonzero = vec![false; TW * g4];

    for off_w in (0..n_words).step_by(TW) {
        let tw = TW.min(n_words - off_w);
        let w0 = start_word + off_w;
        for g in 0..g4 {
            // SAFETY: `w0 + tw <= tail_words` and every row pointer addresses `tail_words` words.
            unsafe {
                let p0 = row_ptrs[4 * g].add(w0);
                let p1 = row_ptrs[4 * g + 1].add(w0);
                let p2 = row_ptrs[4 * g + 2].add(w0);
                let p3 = row_ptrs[4 * g + 3].add(w0);
                for dw in 0..tw {
                    let w_0 = *p0.add(dw);
                    let w_1 = *p1.add(dw);
                    let w_2 = *p2.add(dw);
                    let w_3 = *p3.add(dw);
                    let any = (w_0 | w_1 | w_2 | w_3) != 0;
                    nonzero[dw * g4 + g] = any;
                    if !any {
                        continue;
                    }
                    let m0 = _mm512_movm_epi8(w_0);
                    let m1 = _mm512_movm_epi8(w_1);
                    let m2 = _mm512_movm_epi8(w_2);
                    let m3 = _mm512_movm_epi8(w_3);
                    let u01_lo = _mm512_unpacklo_epi8(m0, m1);
                    let u01_hi = _mm512_unpackhi_epi8(m0, m1);
                    let u23_lo = _mm512_unpacklo_epi8(m2, m3);
                    let u23_hi = _mm512_unpackhi_epi8(m2, m3);
                    let p_0 = _mm512_unpacklo_epi16(u01_lo, u23_lo);
                    let p_1 = _mm512_unpackhi_epi16(u01_lo, u23_lo);
                    let p_2 = _mm512_unpacklo_epi16(u01_hi, u23_hi);
                    let p_3 = _mm512_unpackhi_epi16(u01_hi, u23_hi);
                    let t0 = _mm512_shuffle_i64x2(p_0, p_1, 0x44);
                    let t1 = _mm512_shuffle_i64x2(p_2, p_3, 0x44);
                    let t2 = _mm512_shuffle_i64x2(p_0, p_1, 0xEE);
                    let t3 = _mm512_shuffle_i64x2(p_2, p_3, 0xEE);
                    let qbase = dw * 4;
                    bits_buf[qbase * g4 + g] = _mm512_shuffle_i64x2(t0, t1, 0x88);
                    bits_buf[(qbase + 1) * g4 + g] = _mm512_shuffle_i64x2(t0, t1, 0xDD);
                    bits_buf[(qbase + 2) * g4 + g] = _mm512_shuffle_i64x2(t2, t3, 0x88);
                    bits_buf[(qbase + 3) * g4 + g] = _mm512_shuffle_i64x2(t2, t3, 0xDD);
                }
            }
        }
        // SAFETY: `off_w * 64 + tw * 64 <= dst.len()`.
        let dst_base = unsafe { dst.as_mut_ptr().add(off_w * 64) };
        for dw in 0..tw {
            let nz_row = &nonzero[dw * g4..(dw + 1) * g4];
            for q in 0..4 {
                let mut acc = [_mm512_setzero_si512(); 16];
                // SAFETY: `dw * 4 + q < TW * 4`, so `(dw * 4 + q) * g4 + g < bits_buf.len()`.
                let bp = unsafe { bits_buf.as_ptr().add((dw * 4 + q) * g4) };
                for (g, &live) in nz_row.iter().enumerate() {
                    if !live {
                        continue;
                    }
                    // SAFETY: `g < g4` and `w_pack.len() == g4 * 16`.
                    unsafe {
                        let bv = *bp.add(g);
                        let wp = w_pack.as_ptr().add(g * 16);
                        for b in 0..16 {
                            let wv = _mm512_set1_epi32(*wp.add(b));
                            acc[b] = _mm512_dpbusd_epi32(acc[b], wv, bv);
                        }
                    }
                }
                // SAFETY: `dst_base` has room for `tw * 64` elements; `dw * 64 + q * 16 + 16 <= tw * 64`.
                unsafe {
                    let out_p = dst_base.add(dw * 64 + q * 16);
                    if IS_EXT2 {
                        reduce16_ext2(&acc, out_p.cast());
                    } else {
                        reduce16_fp128(&acc, out_p.cast());
                    }
                }
            }
        }
    }
}

/// 64-byte aligned 16-plane table for one 6-weight group of `vpermb` materialize.
#[repr(C, align(64))]
struct VpermbGroup([[u8; 64]; 16]);

/// Pack `weights` in groups of 6 into 64-byte aligned subset-sum tables per
/// byte plane (`[g][byte_plane]`, 16 byte planes per 6-weight group).
fn pack_tables_vpermb<E: Field>(weights: &[E]) -> Vec<VpermbGroup> {
    let g6 = weights.len().div_ceil(6);
    let mut out = Vec::with_capacity(g6);
    for g in 0..g6 {
        let base = g * 6;
        let len = (weights.len() - base).min(6);
        let mut sums = [E::ZERO; 64];
        for m in 1..(1usize << len) {
            sums[m] = sums[m & (m - 1)] + weights[base + m.trailing_zeros() as usize];
        }
        let mut planes = [[0u8; 64]; 16];
        for (m, s) in sums.iter().enumerate() {
            let limbs = s.to_limbs();
            let mut bytes = [0u8; 16];
            for l in 0..4 {
                bytes[4 * l..4 * l + 4].copy_from_slice(&limbs[l].to_le_bytes());
            }
            for b in 0..16 {
                planes[b][m] = bytes[b];
            }
        }
        out.push(VpermbGroup(planes));
    }
    out
}

/// Accumulate 8 byte planes (`b0..b0+8`) across all `g6` 6-bit groups into 8
/// even-position and 8 odd-position `u16` ZMM accumulators (16 ZMMs total).
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vbmi")]
#[inline]
unsafe fn accum8_planes_vpermb(
    idxs: &[__m512i],
    tables: &[VpermbGroup],
    b0: usize,
) -> ([__m512i; 8], [__m512i; 8]) {
    let mask_00ff = _mm512_set1_epi16(0x00FF);
    let mut e0 = _mm512_setzero_si512();
    let mut o0 = _mm512_setzero_si512();
    let mut e1 = _mm512_setzero_si512();
    let mut o1 = _mm512_setzero_si512();
    let mut e2 = _mm512_setzero_si512();
    let mut o2 = _mm512_setzero_si512();
    let mut e3 = _mm512_setzero_si512();
    let mut o3 = _mm512_setzero_si512();
    let mut e4 = _mm512_setzero_si512();
    let mut o4 = _mm512_setzero_si512();
    let mut e5 = _mm512_setzero_si512();
    let mut o5 = _mm512_setzero_si512();
    let mut e6 = _mm512_setzero_si512();
    let mut o6 = _mm512_setzero_si512();
    let mut e7 = _mm512_setzero_si512();
    let mut o7 = _mm512_setzero_si512();

    for (idx, t) in idxs.iter().zip(tables) {
        let idx = *idx;
        // SAFETY: each `t[b]` is a 64-byte aligned array.
        unsafe {
            let x0 = _mm512_permutexvar_epi8(idx, _mm512_load_si512(t.0[b0].as_ptr().cast()));
            e0 = _mm512_add_epi16(e0, _mm512_and_si512(x0, mask_00ff));
            o0 = _mm512_add_epi16(o0, _mm512_srli_epi16(x0, 8));
            let x1 = _mm512_permutexvar_epi8(idx, _mm512_load_si512(t.0[b0 + 1].as_ptr().cast()));
            e1 = _mm512_add_epi16(e1, _mm512_and_si512(x1, mask_00ff));
            o1 = _mm512_add_epi16(o1, _mm512_srli_epi16(x1, 8));
            let x2 = _mm512_permutexvar_epi8(idx, _mm512_load_si512(t.0[b0 + 2].as_ptr().cast()));
            e2 = _mm512_add_epi16(e2, _mm512_and_si512(x2, mask_00ff));
            o2 = _mm512_add_epi16(o2, _mm512_srli_epi16(x2, 8));
            let x3 = _mm512_permutexvar_epi8(idx, _mm512_load_si512(t.0[b0 + 3].as_ptr().cast()));
            e3 = _mm512_add_epi16(e3, _mm512_and_si512(x3, mask_00ff));
            o3 = _mm512_add_epi16(o3, _mm512_srli_epi16(x3, 8));
            let x4 = _mm512_permutexvar_epi8(idx, _mm512_load_si512(t.0[b0 + 4].as_ptr().cast()));
            e4 = _mm512_add_epi16(e4, _mm512_and_si512(x4, mask_00ff));
            o4 = _mm512_add_epi16(o4, _mm512_srli_epi16(x4, 8));
            let x5 = _mm512_permutexvar_epi8(idx, _mm512_load_si512(t.0[b0 + 5].as_ptr().cast()));
            e5 = _mm512_add_epi16(e5, _mm512_and_si512(x5, mask_00ff));
            o5 = _mm512_add_epi16(o5, _mm512_srli_epi16(x5, 8));
            let x6 = _mm512_permutexvar_epi8(idx, _mm512_load_si512(t.0[b0 + 6].as_ptr().cast()));
            e6 = _mm512_add_epi16(e6, _mm512_and_si512(x6, mask_00ff));
            o6 = _mm512_add_epi16(o6, _mm512_srli_epi16(x6, 8));
            let x7 = _mm512_permutexvar_epi8(idx, _mm512_load_si512(t.0[b0 + 7].as_ptr().cast()));
            e7 = _mm512_add_epi16(e7, _mm512_and_si512(x7, mask_00ff));
            o7 = _mm512_add_epi16(o7, _mm512_srli_epi16(x7, 8));
        }
    }
    ([e0, e1, e2, e3, e4, e5, e6, e7], [o0, o1, o2, o3, o4, o5, o6, o7])
}

/// Extract 128-bit quarter `q` (8 `u16`s) from a ZMM and zero-extend to 8 `u64`s.
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
#[inline]
unsafe fn ext_q_u16_to_u64(v: __m512i, q: usize) -> __m512i {
    let x128 = match q {
        0 => _mm512_castsi512_si128(v),
        1 => _mm512_extracti32x4_epi32(v, 1),
        2 => _mm512_extracti32x4_epi32(v, 2),
        _ => _mm512_extracti32x4_epi32(v, 3),
    };
    _mm512_cvtepu16_epi64(x128)
}

/// Reduce 8 `u16` byte-plane sums (for 8 lanes) to 8 canonical `Fp64` values.
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
#[inline]
unsafe fn reduce8_fp64_from_planes(planes: &[__m512i; 8], q: usize) -> __m512i {
    let mask32 = _mm512_set1_epi64(0xFFFF_FFFF);
    let c59 = _mm512_set1_epi64(59);
    let p64 = _mm512_set1_epi64(0u64.wrapping_sub(59) as i64);
    let b0 = ext_q_u16_to_u64(planes[0], q);
    let b1 = ext_q_u16_to_u64(planes[1], q);
    let b2 = ext_q_u16_to_u64(planes[2], q);
    let b3 = ext_q_u16_to_u64(planes[3], q);
    let b4 = ext_q_u16_to_u64(planes[4], q);
    let b5 = ext_q_u16_to_u64(planes[5], q);
    let b6 = ext_q_u16_to_u64(planes[6], q);
    let b7 = ext_q_u16_to_u64(planes[7], q);

    let p0 = _mm512_add_epi64(b0, _mm512_slli_epi64(b1, 8));
    let p1 = _mm512_add_epi64(b2, _mm512_slli_epi64(b3, 8));
    let p2 = _mm512_add_epi64(b4, _mm512_slli_epi64(b5, 8));
    let p3 = _mm512_add_epi64(b6, _mm512_slli_epi64(b7, 8));

    let lo = _mm512_add_epi64(p0, _mm512_slli_epi64(p1, 16));
    let hi = _mm512_add_epi64(p2, _mm512_slli_epi64(p3, 16));
    let mid = _mm512_add_epi64(_mm512_srli_epi64(lo, 32), hi);
    let lo64 = _mm512_or_si512(_mm512_and_si512(lo, mask32), _mm512_slli_epi64(mid, 32));
    let hi64 = _mm512_srli_epi64(mid, 32);
    let fold = _mm512_mul_epu32(hi64, c59);
    let sum = _mm512_add_epi64(lo64, fold);
    let carry = _mm512_cmplt_epu64_mask(sum, lo64);
    let ge_p = _mm512_cmpge_epu64_mask(sum, p64);
    _mm512_mask_add_epi64(sum, carry | ge_p, sum, c59)
}

/// Reduce 16 `u16` byte-plane sums (8 low + 8 high) for 8 lanes to 8 canonical `Fp128` values `(lo, hi)`.
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
#[inline]
unsafe fn reduce8_fp128_from_planes(
    lo_planes: &[__m512i; 8],
    hi_planes: &[__m512i; 8],
    q: usize,
) -> (__m512i, __m512i) {
    let mask32 = _mm512_set1_epi64(0xFFFF_FFFF);
    let c128 = _mm512_set1_epi64(0x6A23_801Fi64);
    let p_lo = _mm512_set1_epi64(0u64.wrapping_sub(0x6A23_801F) as i64);
    let ones_all = _mm512_set1_epi64(-1);
    let one = _mm512_set1_epi64(1);

    let b0 = ext_q_u16_to_u64(lo_planes[0], q);
    let b1 = ext_q_u16_to_u64(lo_planes[1], q);
    let b2 = ext_q_u16_to_u64(lo_planes[2], q);
    let b3 = ext_q_u16_to_u64(lo_planes[3], q);
    let b4 = ext_q_u16_to_u64(lo_planes[4], q);
    let b5 = ext_q_u16_to_u64(lo_planes[5], q);
    let b6 = ext_q_u16_to_u64(lo_planes[6], q);
    let b7 = ext_q_u16_to_u64(lo_planes[7], q);
    let l0 = _mm512_add_epi64(
        _mm512_add_epi64(b0, _mm512_slli_epi64(b1, 8)),
        _mm512_slli_epi64(_mm512_add_epi64(b2, _mm512_slli_epi64(b3, 8)), 16),
    );
    let l1 = _mm512_add_epi64(
        _mm512_add_epi64(b4, _mm512_slli_epi64(b5, 8)),
        _mm512_slli_epi64(_mm512_add_epi64(b6, _mm512_slli_epi64(b7, 8)), 16),
    );

    let b8 = ext_q_u16_to_u64(hi_planes[0], q);
    let b9 = ext_q_u16_to_u64(hi_planes[1], q);
    let b10 = ext_q_u16_to_u64(hi_planes[2], q);
    let b11 = ext_q_u16_to_u64(hi_planes[3], q);
    let b12 = ext_q_u16_to_u64(hi_planes[4], q);
    let b13 = ext_q_u16_to_u64(hi_planes[5], q);
    let b14 = ext_q_u16_to_u64(hi_planes[6], q);
    let b15 = ext_q_u16_to_u64(hi_planes[7], q);
    let l2 = _mm512_add_epi64(
        _mm512_add_epi64(b8, _mm512_slli_epi64(b9, 8)),
        _mm512_slli_epi64(_mm512_add_epi64(b10, _mm512_slli_epi64(b11, 8)), 16),
    );
    let l3 = _mm512_add_epi64(
        _mm512_add_epi64(b12, _mm512_slli_epi64(b13, 8)),
        _mm512_slli_epi64(_mm512_add_epi64(b14, _mm512_slli_epi64(b15, 8)), 16),
    );

    let mid0 = _mm512_add_epi64(_mm512_srli_epi64(l0, 32), l1);
    let lo0 = _mm512_or_si512(_mm512_and_si512(l0, mask32), _mm512_slli_epi64(mid0, 32));
    let mid1 = _mm512_add_epi64(_mm512_srli_epi64(mid0, 32), l2);
    let mid2 = _mm512_add_epi64(_mm512_srli_epi64(mid1, 32), l3);
    let hi0 = _mm512_or_si512(_mm512_and_si512(mid1, mask32), _mm512_slli_epi64(mid2, 32));
    let top = _mm512_srli_epi64(mid2, 32);

    // For count <= 1536 (g6 <= 256), top < 512 and top * C128 < 2^40 < 2^64.
    let fold = _mm512_mul_epu32(top, c128);
    let lo1 = _mm512_add_epi64(lo0, fold);
    let c0 = _mm512_cmplt_epu64_mask(lo1, lo0);
    let hi1 = _mm512_mask_add_epi64(hi0, c0, hi0, one);
    let overflow = _mm512_cmplt_epu64_mask(hi1, hi0);
    let ge_p = _mm512_cmpeq_epi64_mask(hi1, ones_all) & _mm512_cmpge_epu64_mask(lo1, p_lo);
    let adj = overflow | ge_p;
    let lo2 = _mm512_mask_add_epi64(lo1, adj, lo1, c128);
    let c2 = _mm512_cmplt_epu64_mask(lo2, lo1);
    let hi2 = _mm512_mask_add_epi64(hi1, c2, hi1, one);
    (lo2, hi2)
}

/// Store 16 interleaved `(c0, c1)` elements given even-position `(e0, e1)` and
/// odd-position `(o0, o1)` 8-lane vectors.
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[inline]
unsafe fn store16_even_odd(
    e0: __m512i,
    o0: __m512i,
    e1: __m512i,
    o1: __m512i,
    dst: *mut u64,
) {
    let eo_lo = _mm512_setr_epi64(0, 8, 1, 9, 2, 10, 3, 11);
    let eo_hi = _mm512_setr_epi64(4, 12, 5, 13, 6, 14, 7, 15);
    let c0_lo = _mm512_permutex2var_epi64(e0, eo_lo, o0);
    let c0_hi = _mm512_permutex2var_epi64(e0, eo_hi, o0);
    let c1_lo = _mm512_permutex2var_epi64(e1, eo_lo, o1);
    let c1_hi = _mm512_permutex2var_epi64(e1, eo_hi, o1);
    let s0 = _mm512_permutex2var_epi64(c0_lo, eo_lo, c1_lo);
    let s1 = _mm512_permutex2var_epi64(c0_lo, eo_hi, c1_lo);
    let s2 = _mm512_permutex2var_epi64(c0_hi, eo_lo, c1_hi);
    let s3 = _mm512_permutex2var_epi64(c0_hi, eo_hi, c1_hi);
    // SAFETY: caller guarantees 32 writable `u64`s (16 16-byte elements) at `dst`.
    unsafe {
        _mm512_storeu_si512(dst.cast(), s0);
        _mm512_storeu_si512(dst.add(8).cast(), s1);
        _mm512_storeu_si512(dst.add(16).cast(), s2);
        _mm512_storeu_si512(dst.add(24).cast(), s3);
    }
}

/// AVX-512 VBMI `vpermb` 6-bit materialize kernel for `Ext2` (`IS_EXT2 = true`)
/// and `Fp128` (`IS_EXT2 = false`), valid for `count <= 1536` (`g6 <= 256`).
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vbmi")]
#[allow(clippy::too_many_arguments)]
unsafe fn materialize_vpermb6_chunk<const IS_EXT2: bool, E: Field>(
    words: &[u64],
    tail_words: usize,
    count: usize,
    tables: &[VpermbGroup],
    start_word: usize,
    n_words: usize,
    dst: &mut [std::mem::MaybeUninit<E>],
) {
    const TW: usize = 8;
    let g6 = tables.len();
    let zero_row = if count < g6 * 6 {
        vec![0u64; tail_words]
    } else {
        Vec::new()
    };
    let row_ptrs: Vec<*const u64> = (0..g6 * 6)
        .map(|u| {
            if u < count {
                words[u * tail_words..].as_ptr()
            } else {
                zero_row.as_ptr()
            }
        })
        .collect();
    let mut idx_buf = vec![_mm512_setzero_si512(); TW * g6];
    let c1 = _mm512_set1_epi8(1);
    let c2 = _mm512_set1_epi8(2);
    let c4 = _mm512_set1_epi8(4);
    let c8 = _mm512_set1_epi8(8);
    let c16 = _mm512_set1_epi8(16);
    let c32 = _mm512_set1_epi8(32);

    for off_w in (0..n_words).step_by(TW) {
        let tw = TW.min(n_words - off_w);
        let w0 = start_word + off_w;
        for g in 0..g6 {
            // SAFETY: `w0 + tw <= tail_words` and every row pointer addresses `tail_words` words.
            unsafe {
                let p0 = row_ptrs[6 * g].add(w0);
                let p1 = row_ptrs[6 * g + 1].add(w0);
                let p2 = row_ptrs[6 * g + 2].add(w0);
                let p3 = row_ptrs[6 * g + 3].add(w0);
                let p4 = row_ptrs[6 * g + 4].add(w0);
                let p5 = row_ptrs[6 * g + 5].add(w0);
                for dw in 0..tw {
                    let mut idx = _mm512_maskz_mov_epi8(*p0.add(dw), c1);
                    idx = _mm512_mask_add_epi8(idx, *p1.add(dw), idx, c2);
                    idx = _mm512_mask_add_epi8(idx, *p2.add(dw), idx, c4);
                    idx = _mm512_mask_add_epi8(idx, *p3.add(dw), idx, c8);
                    idx = _mm512_mask_add_epi8(idx, *p4.add(dw), idx, c16);
                    idx = _mm512_mask_add_epi8(idx, *p5.add(dw), idx, c32);
                    idx_buf[dw * g6 + g] = idx;
                }
            }
        }
        // SAFETY: `off_w * 64 + tw * 64 <= dst.len()`.
        let dst_base = unsafe { dst.as_mut_ptr().add(off_w * 64).cast::<u64>() };
        for dw in 0..tw {
            let idxs = &idx_buf[dw * g6..(dw + 1) * g6];
            // SAFETY: `dw * 64 + 64 <= tw * 64`, so `out_p` addresses 64 writable 16-byte elements.
            let out_p = unsafe { dst_base.add(dw * 128) };
            let (ev_lo, od_lo) = accum8_planes_vpermb(idxs, tables, 0);
            if IS_EXT2 {
                let mut e0 = [_mm512_setzero_si512(); 4];
                let mut o0 = [_mm512_setzero_si512(); 4];
                for q in 0..4 {
                    e0[q] = reduce8_fp64_from_planes(&ev_lo, q);
                    o0[q] = reduce8_fp64_from_planes(&od_lo, q);
                }
                let (ev_hi, od_hi) = accum8_planes_vpermb(idxs, tables, 8);
                for q in 0..4 {
                    let e1 = reduce8_fp64_from_planes(&ev_hi, q);
                    let o1 = reduce8_fp64_from_planes(&od_hi, q);
                    // SAFETY: `q * 32 + 32 <= 128` u64s.
                    unsafe { store16_even_odd(e0[q], o0[q], e1, o1, out_p.add(q * 32)) };
                }
            } else {
                let (ev_hi, od_hi) = accum8_planes_vpermb(idxs, tables, 8);
                for q in 0..4 {
                    let (el, eh) = reduce8_fp128_from_planes(&ev_lo, &ev_hi, q);
                    let (ol, oh) = reduce8_fp128_from_planes(&od_lo, &od_hi, q);
                    // SAFETY: `q * 32 + 32 <= 128` u64s.
                    unsafe { store16_even_odd(el, ol, eh, oh, out_p.add(q * 32)) };
                }
            }
        }
    }
}

/// See [`crate::reference::materialize`]. Uses AVX-512 VBMI `vpermb` 6-bit
/// subset tables for `Ext2` and `Fp128` (`weights.len() <= 1536`), VNNI
/// `vpdpbusd` for larger counts (`<= 65536`), and 8-bit LUTs otherwise.
pub fn materialize<E: Field>(words: &[u64], n: usize, weights: &[E]) -> Vec<E> {
    let count = weights.len();
    assert!(count > 0 && n.is_multiple_of(count));
    let tail = n / count;
    assert!(tail.is_multiple_of(64), "materialize needs whole-word blocks");
    assert!(words.len() * 64 >= n);
    let tail_words = tail / 64;
    let is_ext2 = TypeId::of::<E>() == TypeId::of::<Ext2>();
    let is_fp128 = TypeId::of::<E>() == TypeId::of::<Fp128>();
    if (is_ext2 || is_fp128) && count <= 1536 {
        let tables = pack_tables_vpermb(weights);
        let mut xs: Vec<E> = Vec::with_capacity(tail);
        let chunk = par::chunk_len(tail, 64 * 16, 64 * 8);
        par::chunks_mut(
            &mut xs.spare_capacity_mut()[..tail],
            chunk,
            || (),
            |start_elem, dst| {
                // SAFETY: `available()` verified AVX-512F, BW, DQ, VL, and VBMI,
                // and `materialize_vpermb6_chunk` initializes every slot in `dst`.
                unsafe {
                    if is_ext2 {
                        materialize_vpermb6_chunk::<true, E>(
                            words,
                            tail_words,
                            count,
                            &tables,
                            start_elem / 64,
                            dst.len() / 64,
                            dst,
                        );
                    } else {
                        materialize_vpermb6_chunk::<false, E>(
                            words,
                            tail_words,
                            count,
                            &tables,
                            start_elem / 64,
                            dst.len() / 64,
                            dst,
                        );
                    }
                }
            },
            |(), ()| (),
        );
        // SAFETY: every chunk wrote all of its `dst` slots in `0..tail`.
        unsafe { xs.set_len(tail) };
        return xs;
    }
    if (is_ext2 || is_fp128) && count <= 65536 {
        let w_pack = pack_weights_vnni(weights);
        let mut xs: Vec<E> = Vec::with_capacity(tail);
        let chunk = par::chunk_len(tail, 64 * 16, 64 * 4);
        par::chunks_mut(
            &mut xs.spare_capacity_mut()[..tail],
            chunk,
            || (),
            |start_elem, dst| {
                // SAFETY: `available()` verified AVX-512F, BW, DQ, VL, and VNNI,
                // and `materialize_vnni_chunk` initializes every slot in `dst`.
                unsafe {
                    if is_ext2 {
                        materialize_vnni_chunk::<true, E>(
                            words,
                            tail_words,
                            count,
                            &w_pack,
                            start_elem / 64,
                            dst.len() / 64,
                            dst,
                        );
                    } else {
                        materialize_vnni_chunk::<false, E>(
                            words,
                            tail_words,
                            count,
                            &w_pack,
                            start_elem / 64,
                            dst.len() / 64,
                            dst,
                        );
                    }
                }
            },
            |(), ()| (),
        );
        // SAFETY: every chunk wrote all of its `dst` slots in `0..tail`.
        unsafe { xs.set_len(tail) };
        return xs;
    }

    const TILE_WORDS: usize = 64;
    let tables: Vec<[[u32; 4]; 256]> = weights
        .chunks(8)
        .map(|w| {
            let mut sums = [E::ZERO; 256];
            for m in 1..(1usize << w.len()) {
                sums[m] = sums[m & (m - 1)] + w[m.trailing_zeros() as usize];
            }
            sums.map(E::to_limbs)
        })
        .collect();
    let chunk = par::chunk_len(tail, 64 * TILE_WORDS, 64 * TILE_WORDS);
    par::collect(tail, chunk, |range, xs| {
        // SAFETY: `available()` verified AVX-512F, BW, VL, VBMI, and BITALG.
        unsafe {
            materialize_words_lut(
                words,
                tail_words,
                count,
                &tables,
                range.start / 64..range.end / 64,
                xs,
            );
        }
    })
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bitalg")]
unsafe fn materialize_words_lut<E: Field>(
    words: &[u64],
    tail_words: usize,
    count: usize,
    tables: &[[[u32; 4]; 256]],
    range: std::ops::Range<usize>,
    xs: &mut par::Sink<'_, E>,
) {
    const TILE_WORDS: usize = 64;
    let groups = tables.len();
    let mut masks = vec![[0u8; 64]; groups * TILE_WORDS];
    let mut nonzero = vec![false; groups * TILE_WORDS];
    let mut live = Vec::with_capacity(groups);
    for first in range.clone().step_by(TILE_WORDS) {
        let tile_words = TILE_WORDS.min(range.end - first);
        for g in 0..groups {
            let row_count = (count - 8 * g).min(8);
            for lw in 0..tile_words {
                let mut rows = [0u64; 8];
                for (k, row) in rows.iter_mut().enumerate().take(row_count) {
                    *row = words[(8 * g + k) * tail_words + first + lw];
                }
                let any = rows != [0; 8];
                nonzero[g * TILE_WORDS + lw] = any;
                if any {
                    // SAFETY: target features enabled on this function.
                    masks[g * TILE_WORDS + lw] = unsafe { byte_columns_inner(&rows) };
                }
            }
        }
        for lw in 0..tile_words {
            live.clear();
            live.extend((0..groups).filter(|&g| nonzero[g * TILE_WORDS + lw]));
            for base in (0..64).step_by(16) {
                let mut sums = [_mm256_setzero_si256(); 16];
                for &g in &live {
                    let table = tables[g].as_ptr();
                    let ids = &masks[g * TILE_WORDS + lw][base..base + 16];
                    for j in 0..16 {
                        // SAFETY: `ids[j]` is a `u8` in `0..256`, valid in `tables[g]`.
                        let v = unsafe {
                            _mm256_cvtepu32_epi64(_mm_loadu_si128(
                                table.add(usize::from(ids[j])).cast(),
                            ))
                        };
                        sums[j] = _mm256_add_epi64(sums[j], v);
                    }
                }
                for s in sums {
                    let mut limbs = [0u64; 4];
                    // SAFETY: `limbs` is 32 valid bytes.
                    unsafe { _mm256_storeu_si256(limbs.as_mut_ptr().cast(), s) };
                    xs.push(E::from_limb_sums(limbs));
                }
            }
        }
    }
}

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn load8_i64_avx512(ptr: *const i64) -> __m512i {
    // SAFETY: caller guarantees 8 readable `i64`s at `ptr`.
    unsafe { _mm512_loadu_si512(ptr.cast()) }
}

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn load8_i16_avx512(ptr: *const i16) -> __m512i {
    // SAFETY: caller guarantees 8 readable `i16`s (16 bytes) at `ptr`.
    unsafe { _mm512_cvtepi16_epi64(_mm_loadu_si128(ptr.cast())) }
}

trait Avx512PrefixElem: Copy {
    unsafe fn load8(ptr: *const Self) -> __m512i;
    fn to_i64(self) -> i64;
}

impl Avx512PrefixElem for i64 {
    #[inline]
    unsafe fn load8(ptr: *const Self) -> __m512i {
        // SAFETY: caller ensures AVX-512F and 8 readable elements at `ptr`.
        unsafe { load8_i64_avx512(ptr) }
    }

    #[inline(always)]
    fn to_i64(self) -> i64 {
        self
    }
}

impl Avx512PrefixElem for i16 {
    #[inline]
    unsafe fn load8(ptr: *const Self) -> __m512i {
        // SAFETY: caller ensures AVX-512F and 8 readable elements at `ptr`.
        unsafe { load8_i16_avx512(ptr) }
    }

    #[inline(always)]
    fn to_i64(self) -> i64 {
        i64::from(self)
    }
}

/// AVX-512 `vpmuldq` (`i32 x i32 -> i64`) path for [`crate::field::prefix_contract`]
/// when `radix` is a multiple of 8 and inputs satisfy the signed-limb range bound.
pub fn prefix_contract_signed_chunk<E: Field>(
    prefix: &[i64],
    radix: usize,
    w_shifted: &[[i32; 4]],
    ch_range: std::ops::Range<usize>,
    h: &mut par::Sink<'_, E>,
) {
    // SAFETY: caller only invokes this under `Backend::Avx512`, which verified AVX-512F.
    unsafe {
        prefix_contract_signed_inner(prefix, radix, w_shifted, ch_range, h);
    }
}

/// AVX-512 `vpmovsxwq` + `vpmuldq` path for [`crate::field::prefix_contract_i16`].
pub fn prefix_contract_i16_signed_chunk<E: Field>(
    prefix: &[i16],
    radix: usize,
    w_shifted: &[[i32; 4]],
    ch_range: std::ops::Range<usize>,
    h: &mut par::Sink<'_, E>,
) {
    // SAFETY: caller only invokes this under `Backend::Avx512`, which verified AVX-512F.
    unsafe {
        prefix_contract_signed_inner(prefix, radix, w_shifted, ch_range, h);
    }
}

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn emit_signed_vec8<E: Field>(
    s0: __m512i,
    s1: __m512i,
    s2: __m512i,
    s3: __m512i,
    sp: __m512i,
    h: &mut par::Sink<'_, E>,
) {
    let mut b0 = [0i64; 8];
    let mut b1 = [0i64; 8];
    let mut b2 = [0i64; 8];
    let mut b3 = [0i64; 8];
    let mut bp = [0i64; 8];
    // SAFETY: local arrays hold 8 `i64`s (64 bytes).
    unsafe {
        _mm512_storeu_si512(b0.as_mut_ptr().cast(), s0);
        _mm512_storeu_si512(b1.as_mut_ptr().cast(), s1);
        _mm512_storeu_si512(b2.as_mut_ptr().cast(), s2);
        _mm512_storeu_si512(b3.as_mut_ptr().cast(), s3);
        _mm512_storeu_si512(bp.as_mut_ptr().cast(), sp);
    }
    for k in 0..8 {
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

#[target_feature(enable = "avx512f")]
unsafe fn prefix_contract_signed_inner<T: Avx512PrefixElem, E: Field>(
    prefix: &[T],
    radix: usize,
    w_shifted: &[[i32; 4]],
    ch_range: std::ops::Range<usize>,
    h: &mut par::Sink<'_, E>,
) {
    let tail = w_shifted.len();
    if radix == 8 {
        for ch in ch_range {
            let mut s0 = _mm512_setzero_si512();
            let mut s1 = _mm512_setzero_si512();
            let mut s2 = _mm512_setzero_si512();
            let mut s3 = _mm512_setzero_si512();
            let mut sp = _mm512_setzero_si512();
            // SAFETY: `prefix.len() == channels * tail * 8`.
            let base = unsafe { prefix.as_ptr().add(ch * tail * 8) };
            for (t, &ws) in w_shifted.iter().enumerate() {
                // SAFETY: `t < tail`, so `t * 8 + 8 <= tail * 8`.
                let p = unsafe { T::load8(base.add(t * 8)) };
                let l0 = _mm512_set1_epi64(i64::from(ws[0]));
                let l1 = _mm512_set1_epi64(i64::from(ws[1]));
                let l2 = _mm512_set1_epi64(i64::from(ws[2]));
                let l3 = _mm512_set1_epi64(i64::from(ws[3]));
                sp = _mm512_add_epi64(sp, p);
                s0 = _mm512_add_epi64(s0, _mm512_mul_epi32(l0, p));
                s1 = _mm512_add_epi64(s1, _mm512_mul_epi32(l1, p));
                s2 = _mm512_add_epi64(s2, _mm512_mul_epi32(l2, p));
                s3 = _mm512_add_epi64(s3, _mm512_mul_epi32(l3, p));
            }
            emit_signed_vec8(s0, s1, s2, s3, sp, h);
        }
        return;
    }
    if radix == 16 {
        for ch in ch_range {
            let mut s0a = _mm512_setzero_si512();
            let mut s1a = _mm512_setzero_si512();
            let mut s2a = _mm512_setzero_si512();
            let mut s3a = _mm512_setzero_si512();
            let mut spa = _mm512_setzero_si512();
            let mut s0b = _mm512_setzero_si512();
            let mut s1b = _mm512_setzero_si512();
            let mut s2b = _mm512_setzero_si512();
            let mut s3b = _mm512_setzero_si512();
            let mut spb = _mm512_setzero_si512();
            // SAFETY: `prefix.len() == channels * tail * 16`.
            let base = unsafe { prefix.as_ptr().add(ch * tail * 16) };
            for (t, &ws) in w_shifted.iter().enumerate() {
                // SAFETY: `t < tail`, so `t * 16 + 16 <= tail * 16`.
                let (pa, pb) = unsafe { (T::load8(base.add(t * 16)), T::load8(base.add(t * 16 + 8))) };
                let l0 = _mm512_set1_epi64(i64::from(ws[0]));
                let l1 = _mm512_set1_epi64(i64::from(ws[1]));
                let l2 = _mm512_set1_epi64(i64::from(ws[2]));
                let l3 = _mm512_set1_epi64(i64::from(ws[3]));
                spa = _mm512_add_epi64(spa, pa);
                s0a = _mm512_add_epi64(s0a, _mm512_mul_epi32(l0, pa));
                s1a = _mm512_add_epi64(s1a, _mm512_mul_epi32(l1, pa));
                s2a = _mm512_add_epi64(s2a, _mm512_mul_epi32(l2, pa));
                s3a = _mm512_add_epi64(s3a, _mm512_mul_epi32(l3, pa));
                spb = _mm512_add_epi64(spb, pb);
                s0b = _mm512_add_epi64(s0b, _mm512_mul_epi32(l0, pb));
                s1b = _mm512_add_epi64(s1b, _mm512_mul_epi32(l1, pb));
                s2b = _mm512_add_epi64(s2b, _mm512_mul_epi32(l2, pb));
                s3b = _mm512_add_epi64(s3b, _mm512_mul_epi32(l3, pb));
            }
            emit_signed_vec8(s0a, s1a, s2a, s3a, spa, h);
            emit_signed_vec8(s0b, s1b, s2b, s3b, spb, h);
        }
        return;
    }
    const T_BLOCK: usize = 32;
    let vecs = radix / 8;
    let mut s0 = vec![_mm512_setzero_si512(); vecs];
    let mut s1 = vec![_mm512_setzero_si512(); vecs];
    let mut s2 = vec![_mm512_setzero_si512(); vecs];
    let mut s3 = vec![_mm512_setzero_si512(); vecs];
    let mut sp = vec![_mm512_setzero_si512(); vecs];
    let rem = radix % 8;

    for ch in ch_range {
        s0.fill(_mm512_setzero_si512());
        s1.fill(_mm512_setzero_si512());
        s2.fill(_mm512_setzero_si512());
        s3.fill(_mm512_setzero_si512());
        sp.fill(_mm512_setzero_si512());
        let mut rem_s0 = [0i64; 8];
        let mut rem_s1 = [0i64; 8];
        let mut rem_s2 = [0i64; 8];
        let mut rem_s3 = [0i64; 8];
        let mut rem_sp = [0i64; 8];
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
                let a_off = 8 * v;
                for (dt, &ws) in w_shifted[t0..t1].iter().enumerate() {
                    let t = t0 + dt;
                    // SAFETY: `t < tail` and `a_off + 16 <= radix`.
                    let (pa, pb) = unsafe {
                        let rp = base.add(t * radix + a_off);
                        (T::load8(rp), T::load8(rp.add(8)))
                    };
                    let l0 = _mm512_set1_epi64(i64::from(ws[0]));
                    let l1 = _mm512_set1_epi64(i64::from(ws[1]));
                    let l2 = _mm512_set1_epi64(i64::from(ws[2]));
                    let l3 = _mm512_set1_epi64(i64::from(ws[3]));
                    spa = _mm512_add_epi64(spa, pa);
                    s0a = _mm512_add_epi64(s0a, _mm512_mul_epi32(l0, pa));
                    s1a = _mm512_add_epi64(s1a, _mm512_mul_epi32(l1, pa));
                    s2a = _mm512_add_epi64(s2a, _mm512_mul_epi32(l2, pa));
                    s3a = _mm512_add_epi64(s3a, _mm512_mul_epi32(l3, pa));
                    spb = _mm512_add_epi64(spb, pb);
                    s0b = _mm512_add_epi64(s0b, _mm512_mul_epi32(l0, pb));
                    s1b = _mm512_add_epi64(s1b, _mm512_mul_epi32(l1, pb));
                    s2b = _mm512_add_epi64(s2b, _mm512_mul_epi32(l2, pb));
                    s3b = _mm512_add_epi64(s3b, _mm512_mul_epi32(l3, pb));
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
                let a_off = 8 * v;
                for (dt, &ws) in w_shifted[t0..t1].iter().enumerate() {
                    let t = t0 + dt;
                    // SAFETY: `t < tail` and `a_off + 8 <= radix`.
                    let pa = unsafe { T::load8(base.add(t * radix + a_off)) };
                    let l0 = _mm512_set1_epi64(i64::from(ws[0]));
                    let l1 = _mm512_set1_epi64(i64::from(ws[1]));
                    let l2 = _mm512_set1_epi64(i64::from(ws[2]));
                    let l3 = _mm512_set1_epi64(i64::from(ws[3]));
                    spa = _mm512_add_epi64(spa, pa);
                    s0a = _mm512_add_epi64(s0a, _mm512_mul_epi32(l0, pa));
                    s1a = _mm512_add_epi64(s1a, _mm512_mul_epi32(l1, pa));
                    s2a = _mm512_add_epi64(s2a, _mm512_mul_epi32(l2, pa));
                    s3a = _mm512_add_epi64(s3a, _mm512_mul_epi32(l3, pa));
                }
                s0[v] = s0a;
                s1[v] = s1a;
                s2[v] = s2a;
                s3[v] = s3a;
                sp[v] = spa;
            }
            if rem > 0 {
                for (dt, &ws) in w_shifted[t0..t1].iter().enumerate() {
                    let row = &prefix[(ch * tail + t0 + dt) * radix + 8 * vecs..][..rem];
                    for r in 0..rem {
                        let p = row[r].to_i64();
                        rem_sp[r] += p;
                        rem_s0[r] += i64::from(ws[0]) * p;
                        rem_s1[r] += i64::from(ws[1]) * p;
                        rem_s2[r] += i64::from(ws[2]) * p;
                        rem_s3[r] += i64::from(ws[3]) * p;
                    }
                }
            }
            t0 = t1;
        }

        for v in 0..vecs {
            emit_signed_vec8(s0[v], s1[v], s2[v], s3[v], sp[v], h);
        }
        for r in 0..rem {
            let bias = rem_sp[r] << 31;
            let raw = [
                rem_s0[r] + bias,
                rem_s1[r] + bias,
                rem_s2[r] + bias,
                rem_s3[r] + bias,
            ];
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

// ============================================================================
// AVX-512 VBMI byte-limb nibble-LUT selector contraction (`Ext2` and `Fp128`)
// ============================================================================

/// Whether AVX-512 VBMI byte-limb selector contraction supports `E`.
#[inline]
pub(crate) fn selector_byte_supported<E: Field>() -> bool {
    TypeId::of::<E>() == TypeId::of::<Ext2>() || TypeId::of::<E>() == TypeId::of::<Fp128>()
}

/// Convert an `Ext2` or `Fp128` into its 16 little-endian canonical bytes.
#[inline(always)]
fn field_to_le16<E: Field>(x: E) -> [u8; 16] {
    if TypeId::of::<E>() == TypeId::of::<Ext2>() {
        // SAFETY: `E` is `Ext2`.
        let v: Ext2 = unsafe { std::mem::transmute_copy(&x) };
        let mut out = [0u8; 16];
        out[..8].copy_from_slice(&v.c0.value().to_le_bytes());
        out[8..].copy_from_slice(&v.c1.value().to_le_bytes());
        out
    } else {
        // SAFETY: caller checked `selector_byte_supported::<E>()`, so `E` is `Fp128`.
        let v: Fp128 = unsafe { std::mem::transmute_copy(&x) };
        v.value().to_le_bytes()
    }
}

/// Transpose 16 rows of `[lo[i]: 16B, hi[i]: 16B]` into 16 byte-limb tables `[u8; 32]`.
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
#[inline]
unsafe fn transpose_nibble_luts(lo: &[[u8; 16]; 16], hi: &[[u8; 16]; 16]) -> [[u8; 32]; 16] {
    let mut a = [_mm256_setzero_si256(); 16];
    for i in 0..16 {
        // SAFETY: `lo[i]` and `hi[i]` are 16-byte arrays.
        unsafe {
            let l = _mm_loadu_si128(lo[i].as_ptr().cast());
            let h = _mm_loadu_si128(hi[i].as_ptr().cast());
            a[i] = _mm256_inserti128_si256(_mm256_castsi128_si256(l), h, 1);
        }
    }
    let mut b = [_mm256_setzero_si256(); 16];
    for k in 0..8 {
        b[2 * k] = _mm256_unpacklo_epi8(a[2 * k], a[2 * k + 1]);
        b[2 * k + 1] = _mm256_unpackhi_epi8(a[2 * k], a[2 * k + 1]);
    }
    let mut c = [_mm256_setzero_si256(); 16];
    for k in 0..4 {
        for h in 0..2 {
            c[4 * k + 2 * h] = _mm256_unpacklo_epi16(b[4 * k + h], b[4 * k + 2 + h]);
            c[4 * k + 2 * h + 1] = _mm256_unpackhi_epi16(b[4 * k + h], b[4 * k + 2 + h]);
        }
    }
    let mut d = [_mm256_setzero_si256(); 16];
    for k in 0..2 {
        for q in 0..4 {
            d[8 * k + 2 * q] = _mm256_unpacklo_epi32(c[8 * k + q], c[8 * k + 4 + q]);
            d[8 * k + 2 * q + 1] = _mm256_unpackhi_epi32(c[8 * k + q], c[8 * k + 4 + q]);
        }
    }
    let mut out = [[0u8; 32]; 16];
    for m in 0..8 {
        let o0 = _mm256_unpacklo_epi64(d[m], d[8 + m]);
        let o1 = _mm256_unpackhi_epi64(d[m], d[8 + m]);
        // SAFETY: `out[2*m]` and `out[2*m + 1]` are 32-byte arrays.
        unsafe {
            _mm256_storeu_si256(out[2 * m].as_mut_ptr().cast(), o0);
            _mm256_storeu_si256(out[2 * m + 1].as_mut_ptr().cast(), o1);
        }
    }
    out
}

/// Build 512-byte (`16 x [u8; 32]`) nibble LUTs for one group's boundary slice
/// of length `c_out`, appending `c_out.div_ceil(4)` entries to `out`.
pub(crate) fn selector_byte_luts_group<E: Field>(
    c_out: usize,
    boundary: &[E],
    out: &mut Vec<[[u8; 32]; 16]>,
) {
    assert_eq!(boundary.len(), c_out);
    let blocks = c_out.div_ceil(4);
    out.reserve(blocks);
    let zero_b = [0u8; 16];
    let nibble_bytes = |x: E, y: E| -> [[u8; 16]; 16] {
        let nx = -x;
        let ny = -y;
        let px = field_to_le16(x);
        let mx = field_to_le16(nx);
        let py = field_to_le16(y);
        let my = field_to_le16(ny);
        let px_py = field_to_le16(x + y);
        let mx_py = field_to_le16(nx + y);
        let px_my = field_to_le16(x + ny);
        let mx_my = field_to_le16(nx + ny);
        [
            zero_b, px, mx, zero_b, py, px_py, mx_py, py, my, px_my, mx_my, my, zero_b, px, mx,
            zero_b,
        ]
    };
    for block in 0..blocks {
        let o0 = 4 * block;
        let b0 = if o0 < c_out { boundary[o0] } else { E::ZERO };
        let b1 = if o0 + 1 < c_out { boundary[o0 + 1] } else { E::ZERO };
        let b2 = if o0 + 2 < c_out { boundary[o0 + 2] } else { E::ZERO };
        let b3 = if o0 + 3 < c_out { boundary[o0 + 3] } else { E::ZERO };
        let lo = nibble_bytes(b0, b1);
        let hi = nibble_bytes(b2, b3);
        // SAFETY: caller checks `Backend::Avx512` (which includes AVX-512F/BW/DQ/VL).
        out.push(unsafe { transpose_nibble_luts(&lo, &hi) });
    }
}

/// Build 512-byte nibble LUTs for every `(group, block)` pair.
pub(crate) fn selector_byte_luts<E: Field>(
    groups: usize,
    c_out: usize,
    boundary: &[E],
) -> Vec<[[u8; 32]; 16]> {
    assert_eq!(boundary.len(), groups * c_out);
    let mut out = Vec::with_capacity(groups * c_out.div_ceil(4));
    for g in 0..groups {
        selector_byte_luts_group(c_out, &boundary[g * c_out..(g + 1) * c_out], &mut out);
    }
    out
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
#[inline]
unsafe fn pack4_u16_to_u64(a: __m512i, b: __m512i, c: __m512i, d: __m512i) -> [__m512i; 4] {
    let ab_lo = _mm512_unpacklo_epi16(a, b);
    let ab_hi = _mm512_unpackhi_epi16(a, b);
    let cd_lo = _mm512_unpacklo_epi16(c, d);
    let cd_hi = _mm512_unpackhi_epi16(c, d);
    [
        _mm512_unpacklo_epi32(ab_lo, cd_lo),
        _mm512_unpackhi_epi32(ab_lo, cd_lo),
        _mm512_unpacklo_epi32(ab_hi, cd_hi),
        _mm512_unpackhi_epi32(ab_hi, cd_hi),
    ]
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
#[inline]
unsafe fn transpose4x4_128_store(r: [__m512i; 4], out: *mut u64) {
    let t0 = _mm512_shuffle_i64x2::<0x44>(r[0], r[1]);
    let t1 = _mm512_shuffle_i64x2::<0xEE>(r[0], r[1]);
    let t2 = _mm512_shuffle_i64x2::<0x44>(r[2], r[3]);
    let t3 = _mm512_shuffle_i64x2::<0xEE>(r[2], r[3]);
    // SAFETY: caller ensures `out` addresses 32 writable `u64`s.
    unsafe {
        _mm512_storeu_si512(out.cast(), _mm512_shuffle_i64x2::<0x88>(t0, t2));
        _mm512_storeu_si512(out.add(8).cast(), _mm512_shuffle_i64x2::<0xDD>(t0, t2));
        _mm512_storeu_si512(out.add(16).cast(), _mm512_shuffle_i64x2::<0x88>(t1, t3));
        _mm512_storeu_si512(out.add(24).cast(), _mm512_shuffle_i64x2::<0xDD>(t1, t3));
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
#[inline]
unsafe fn reduce8_to_32_fp64(acc: &[__m512i; 8], out: &mut [u64; 32]) {
    let ev = pack4_u16_to_u64(acc[0], acc[2], acc[4], acc[6]);
    let od = pack4_u16_to_u64(acc[1], acc[3], acc[5], acc[7]);
    let p_vec = _mm512_set1_epi64(<Fp64 as PrimeField>::MODULUS as i64);
    let c59 = _mm512_set1_epi64(59);
    let one = _mm512_set1_epi64(1);
    let mut r = [_mm512_setzero_si512(); 4];
    for j in 0..4 {
        let od_lo = _mm512_slli_epi64::<8>(od[j]);
        let od_hi = _mm512_srli_epi64::<56>(od[j]);
        let lo = _mm512_add_epi64(ev[j], od_lo);
        let c0 = _mm512_cmpgt_epu64_mask(ev[j], lo);
        let hi = _mm512_mask_add_epi64(od_hi, c0, od_hi, one);
        let fold = _mm512_mullo_epi64(hi, c59);
        let v0 = _mm512_add_epi64(lo, fold);
        let c1 = _mm512_cmpgt_epu64_mask(lo, v0);
        let v1 = _mm512_mask_add_epi64(v0, c1, v0, c59);
        let g = _mm512_cmpge_epu64_mask(v1, p_vec);
        r[j] = _mm512_mask_sub_epi64(v1, g, v1, p_vec);
    }
    transpose4x4_128_store(r, out.as_mut_ptr());
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
#[inline]
unsafe fn reduce16_to_32_fp128(acc: &[__m512i; 16], out: &mut [Fp128; 32]) {
    const C128_I64: i64 = 0x6A23_801Fi64;
    const P128_LO_I64: i64 = 0u64.wrapping_sub(0x6A23_801F) as i64;
    let ev_lo = pack4_u16_to_u64(acc[0], acc[2], acc[4], acc[6]);
    let od_lo = pack4_u16_to_u64(acc[1], acc[3], acc[5], acc[7]);
    let ev_hi = pack4_u16_to_u64(acc[8], acc[10], acc[12], acc[14]);
    let od_hi = pack4_u16_to_u64(acc[9], acc[11], acc[13], acc[15]);
    let c128 = _mm512_set1_epi64(C128_I64);
    let p_lo = _mm512_set1_epi64(P128_LO_I64);
    let ones_all = _mm512_set1_epi64(-1);
    let one = _mm512_set1_epi64(1);
    let mut r_lo = [_mm512_setzero_si512(); 4];
    let mut r_hi = [_mm512_setzero_si512(); 4];
    for j in 0..4 {
        let lo0 = _mm512_add_epi64(ev_lo[j], _mm512_slli_epi64::<8>(od_lo[j]));
        let c0 = _mm512_cmplt_epu64_mask(lo0, ev_lo[j]);
        let hi_carry = _mm512_mask_add_epi64(
            _mm512_srli_epi64::<56>(od_lo[j]),
            c0,
            _mm512_srli_epi64::<56>(od_lo[j]),
            one,
        );
        let hi1 = _mm512_add_epi64(ev_hi[j], _mm512_slli_epi64::<8>(od_hi[j]));
        let c1 = _mm512_cmplt_epu64_mask(hi1, ev_hi[j]);
        let hi0 = _mm512_add_epi64(hi1, hi_carry);
        let c2 = _mm512_cmplt_epu64_mask(hi0, hi1);
        let top0 = _mm512_srli_epi64::<56>(od_hi[j]);
        let top1 = _mm512_mask_add_epi64(top0, c1, top0, one);
        let top = _mm512_mask_add_epi64(top1, c2, top1, one); // <= 257
        let fold = _mm512_mul_epu32(top, c128); // <= 257 * C128 < 2^39
        let lo1 = _mm512_add_epi64(lo0, fold);
        let cf = _mm512_cmplt_epu64_mask(lo1, lo0);
        let hi2 = _mm512_mask_add_epi64(hi0, cf, hi0, one);
        let ov = cf & _mm512_cmpeq_epi64_mask(hi0, ones_all);
        let ge_p = _mm512_cmpeq_epi64_mask(hi2, ones_all) & _mm512_cmpge_epu64_mask(lo1, p_lo);
        let adj = ov | ge_p;
        let lo2 = _mm512_mask_add_epi64(lo1, adj, lo1, c128);
        let c3 = adj & _mm512_cmplt_epu64_mask(lo2, lo1);
        let hi3 = _mm512_mask_add_epi64(hi2, c3, hi2, one);
        r_lo[j] = lo2;
        r_hi[j] = hi3;
    }
    let mut lo_arr = [0u64; 32];
    let mut hi_arr = [0u64; 32];
    transpose4x4_128_store(r_lo, lo_arr.as_mut_ptr());
    transpose4x4_128_store(r_hi, hi_arr.as_mut_ptr());
    for i in 0..32 {
        // SAFETY: `[lo, hi]` is in `[0, p)` and `Fp128` is a `#[repr(transparent)]` `[u64; 2]`.
        out[i] = unsafe { std::mem::transmute_copy(&[lo_arr[i], hi_arr[i]]) };
    }
}

/// Accumulate `<= 128` rows of 32 selector bytes into `16` `u16` byte-limb vectors
/// in canonical element order `0..32`.
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vbmi")]
#[inline]
unsafe fn accum_32_vpermb(
    bytes: &[u8],
    stride: usize,
    offset: usize,
    luts: &[[[u8; 32]; 16]],
) -> [__m512i; 16] {
    debug_assert!(luts.len() <= 128);
    let mut acc = [_mm512_setzero_si512(); 16];
    let mask_lo = _mm256_set1_epi8(0x0F);
    let hi_bias = _mm256_set1_epi8(0x10);
    let ones = _mm512_set1_epi8(1);
    for (gb, lut) in luts.iter().enumerate() {
        // SAFETY: caller ensures `bytes.len() >= (gb + 1) * stride` and `offset + 32 <= stride`.
        let raw = unsafe { _mm256_loadu_si256(bytes.as_ptr().add(gb * stride + offset).cast()) };
        let lo = _mm256_and_si256(raw, mask_lo);
        let hi = _mm256_or_si256(
            _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_lo),
            hi_bias,
        );
        let u_lo = _mm256_unpacklo_epi8(lo, hi);
        let u_hi = _mm256_unpackhi_epi8(lo, hi);
        let idx = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(u_lo), u_hi);
        for p in 0..16 {
            // SAFETY: `lut[p]` is 32 bytes; `idx` bytes are in `0..32`.
            let tbl = _mm512_castsi256_si512(unsafe { _mm256_loadu_si256(lut[p].as_ptr().cast()) });
            let v = _mm512_permutexvar_epi8(idx, tbl);
            acc[p] = _mm512_add_epi16(acc[p], _mm512_maddubs_epi16(v, ones));
        }
    }
    for v in &mut acc {
        *v = _mm512_shuffle_i64x2::<0xD8>(*v, *v);
    }
    acc
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vbmi")]
unsafe fn contract_32_chunk<E: Field>(
    bytes: &[u8],
    stride: usize,
    offset: usize,
    luts: &[[[u8; 32]; 16]],
    out: &mut [E; 32],
) {
    let is_ext2 = TypeId::of::<E>() == TypeId::of::<Ext2>();
    let mut first = true;
    for (chunk_idx, lut_chunk) in luts.chunks(128).enumerate() {
        let base_gb = chunk_idx * 128;
        let sub_bytes = &bytes[base_gb * stride..];
        let acc = accum_32_vpermb(sub_bytes, stride, offset, lut_chunk);
        if is_ext2 {
            let mut c0 = [0u64; 32];
            let mut c1 = [0u64; 32];
            reduce8_to_32_fp64(acc[0..8].try_into().unwrap(), &mut c0);
            reduce8_to_32_fp64(acc[8..16].try_into().unwrap(), &mut c1);
            for i in 0..32 {
                let v = Ext2::new(Fp64::from_u64(c0[i]), Fp64::from_u64(c1[i]));
                // SAFETY: `E` is `Ext2`.
                let e: E = unsafe { std::mem::transmute_copy(&v) };
                if first {
                    out[i] = e;
                } else {
                    out[i] += e;
                }
            }
        } else {
            let mut tmp = [Fp128::ZERO; 32];
            reduce16_to_32_fp128(&acc, &mut tmp);
            for i in 0..32 {
                // SAFETY: `E` is `Fp128`.
                let e: E = unsafe { std::mem::transmute_copy(&tmp[i]) };
                if first {
                    out[i] = e;
                } else {
                    out[i] += e;
                }
            }
        }
        first = false;
    }
    if first {
        out.fill(E::ZERO);
    }
}

/// Contract `luts.len()` selector rows of stride `stride` starting at column
/// `offset` for `out.len()` elements into `out` using AVX-512 VBMI nibble LUTs.
pub(crate) fn contract_byte_luts_slice<E: Field>(
    bytes: &[u8],
    stride: usize,
    offset: usize,
    luts: &[[[u8; 32]; 16]],
    out: &mut [E],
) {
    let len = out.len();
    assert!(offset + len <= stride);
    assert!(bytes.len() >= luts.len() * stride);
    let mut off = 0usize;
    while off + 32 <= len {
        let dst: &mut [E; 32] = (&mut out[off..off + 32]).try_into().unwrap();
        // SAFETY: caller checked `Backend::Avx512` and `selector_byte_supported::<E>()`.
        unsafe { contract_32_chunk(bytes, stride, offset + off, luts, dst) };
        off += 32;
    }
    let rem = len - off;
    if rem > 0 {
        let mut pad = vec![0u8; luts.len() * 32];
        for gb in 0..luts.len() {
            pad[gb * 32..gb * 32 + rem]
                .copy_from_slice(&bytes[gb * stride + offset + off..gb * stride + offset + len]);
        }
        let mut tail = [E::ZERO; 32];
        // SAFETY: `pad` has `luts.len() * 32` bytes.
        unsafe { contract_32_chunk(&pad, 32, 0, luts, &mut tail) };
        out[off..len].copy_from_slice(&tail[..rem]);
    }
}

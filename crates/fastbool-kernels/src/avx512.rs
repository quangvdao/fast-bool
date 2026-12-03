#![allow(clippy::incompatible_msrv)]
//! x86-64 AVX-512 kernels for the integer, bit, and materialize hot loops.
//!
//! Runtime feature detection gates every entry point; the required baseline
//! for [`crate::Backend::Avx512`] is `avx512f`, `avx512bw`, `avx512dq`,
//! `avx512vl`, `avx512vpopcntdq`, `avx512vnni`, `avx512bitalg`, and
//! `avx512vbmi` (present on AMD Zen 4+ and Intel Ice Lake+).
use crate::par;
use crate::planes::TernaryPlanes;
use fastbool_field::Field;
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
    while rem >= 256 {
        // SAFETY: `rem >= 256` guarantees 256 readable bytes at `ptr`.
        let (v0, v1, v2, v3) = unsafe {
            (
                _mm512_loadu_si512(ptr.cast()),
                _mm512_loadu_si512(ptr.add(64).cast()),
                _mm512_loadu_si512(ptr.add(128).cast()),
                _mm512_loadu_si512(ptr.add(192).cast()),
            )
        };
        bad0 = _mm512_or_si512(bad0, _mm512_or_si512(v0, v1));
        bad1 = _mm512_or_si512(bad1, _mm512_or_si512(v2, v3));
        out.push(_mm512_test_epi8_mask(v0, ones));
        out.push(_mm512_test_epi8_mask(v1, ones));
        out.push(_mm512_test_epi8_mask(v2, ones));
        out.push(_mm512_test_epi8_mask(v3, ones));
        // SAFETY: advancing by 256 stays within `src`.
        ptr = unsafe { ptr.add(256) };
        rem -= 256;
    }
    while rem >= 64 {
        // SAFETY: `rem >= 64` guarantees 64 readable bytes at `ptr`.
        let v = unsafe { _mm512_loadu_si512(ptr.cast()) };
        bad0 = _mm512_or_si512(bad0, v);
        out.push(_mm512_test_epi8_mask(v, ones));
        // SAFETY: advancing by 64 stays within `src`.
        ptr = unsafe { ptr.add(64) };
        rem -= 64;
    }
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

/// [`crate::bits::gather_patterns16`] with AVX-512 BW + VBMI.
///
/// Processes four slice streams per pass over an L1-resident tile so that
/// power-of-two slice strides do not thrash an 8-way L1D cache.
pub fn gather_patterns16(bytes: &[u8]) -> Option<Vec<u16>> {
    let tail = bytes.len() / 16;
    if tail % 64 != 0 {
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
    const TILE_VECS: usize = 32; // 32 * 64 = 2048 positions (2 KiB per byte plane)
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
    let mut out_tile = [0u16; TILE_ELEMS];

    let mut off = 0;
    while off < len {
        let count = (len - off).min(TILE_ELEMS);
        let vecs = count / 64;
        let base = start + off;

        // Pass 1: slices 0..4 -> low nibble of lo_buf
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
                    _mm512_or_si512(_mm512_or_si512(v0, v1), _mm512_or_si512(v2, v3)),
                );
                let mut acc = _mm512_add_epi8(v3, v3);
                acc = _mm512_add_epi8(acc, v2);
                acc = _mm512_add_epi8(acc, acc);
                acc = _mm512_add_epi8(acc, v1);
                acc = _mm512_add_epi8(acc, acc);
                lo_buf[j] = _mm512_add_epi8(acc, v0);
            }
        }
        // Pass 2: slices 4..8 -> high nibble of lo_buf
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
                    _mm512_or_si512(_mm512_or_si512(v4, v5), _mm512_or_si512(v6, v7)),
                );
                let mut acc = _mm512_add_epi8(v7, v7);
                acc = _mm512_add_epi8(acc, v6);
                acc = _mm512_add_epi8(acc, acc);
                acc = _mm512_add_epi8(acc, v5);
                acc = _mm512_add_epi8(acc, acc);
                acc = _mm512_add_epi8(acc, v4);
                // Each byte of `acc` is in 0..16, so shifting u16 lanes by 4 has no cross-byte carry.
                lo_buf[j] = _mm512_or_si512(lo_buf[j], _mm512_slli_epi16(acc, 4));
            }
        }
        // Pass 3: slices 8..12 -> low nibble of hi_buf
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
                    _mm512_or_si512(_mm512_or_si512(v8, v9), _mm512_or_si512(v10, v11)),
                );
                let mut acc = _mm512_add_epi8(v11, v11);
                acc = _mm512_add_epi8(acc, v10);
                acc = _mm512_add_epi8(acc, acc);
                acc = _mm512_add_epi8(acc, v9);
                acc = _mm512_add_epi8(acc, acc);
                hi_buf[j] = _mm512_add_epi8(acc, v8);
            }
        }
        // Pass 4: slices 12..16 -> high nibble of hi_buf, interleave lo+hi, store.
        let out_ptr = out_tile.as_mut_ptr().cast::<u8>();
        for j in 0..vecs {
            let t = base + 64 * j;
            // SAFETY: same bounds as pass 1, and `128 * (j + 1) <= 2 * TILE_ELEMS`.
            unsafe {
                let v12 = _mm512_loadu_si512(src.add(12 * tail + t).cast());
                let v13 = _mm512_loadu_si512(src.add(13 * tail + t).cast());
                let v14 = _mm512_loadu_si512(src.add(14 * tail + t).cast());
                let v15 = _mm512_loadu_si512(src.add(15 * tail + t).cast());
                bad = _mm512_or_si512(
                    bad,
                    _mm512_or_si512(_mm512_or_si512(v12, v13), _mm512_or_si512(v14, v15)),
                );
                let mut acc = _mm512_add_epi8(v15, v15);
                acc = _mm512_add_epi8(acc, v14);
                acc = _mm512_add_epi8(acc, acc);
                acc = _mm512_add_epi8(acc, v13);
                acc = _mm512_add_epi8(acc, acc);
                acc = _mm512_add_epi8(acc, v12);
                let hi = _mm512_or_si512(hi_buf[j], _mm512_slli_epi16(acc, 4));
                let lo = lo_buf[j];
                let o0 = _mm512_permutex2var_epi8(lo, idx_lo, hi);
                let o1 = _mm512_permutex2var_epi8(lo, idx_hi, hi);
                _mm512_storeu_si512(out_ptr.add(128 * j).cast(), o0);
                _mm512_storeu_si512(out_ptr.add(128 * j + 64).cast(), o1);
            }
        }
        sink.extend(out_tile[..count].iter().copied());
        off += count;
    }
    _mm512_test_epi8_mask(bad, high_mask) != 0
}

/// Horizontal sum of the eight 64-bit lanes of a ZMM register.
#[target_feature(enable = "avx512f")]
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

/// `R x S` grid of `popcount((x & !inactive) ^ negative)` over `len` words
/// using AVX-512 `vpternlogq` (0x9A) + `vpopcntq` + `vpaddq`.
///
/// # Safety
/// The CPU must support `avx512f` and `avx512vpopcntdq`, and every pointer
/// must address at least `len` readable `u64` words.
#[target_feature(enable = "avx512f,avx512vpopcntdq")]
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
    for r in 0..R {
        for s in 0..S {
            counts[r][s] = reduce_add_u64(acc[r][s]);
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

/// See [`crate::planes::first_layer_planes`], accelerated with AVX-512
/// `vpternlogq` + `vpopcntq`.
pub fn first_layer_planes(planes: &TernaryPlanes, source: &[u64], out: &mut [i64]) {
    planes.check();
    let words = planes.words;
    assert!(words > 0 && source.len() % words == 0);
    let blocks = source.len() / words;
    let rows = planes.rows;
    assert_eq!(out.len(), rows * blocks);
    for (row, dst) in out.chunks_mut(blocks.max(1)).enumerate() {
        dst.fill(-(planes.negative_counts[row] as i64));
    }
    // Keep both planes of all rows for one word chunk inside Zen 4 L2 (1 MiB).
    const L2_PLANE_BYTES: usize = 700 << 10;
    let word_chunk = (L2_PLANE_BYTES / (2 * 8 * rows.max(1)) / 8 * 8)
        .max(8)
        .min(words);

    for w0 in (0..words).step_by(word_chunk) {
        let len = word_chunk.min(words - w0);
        let mut b = 0;
        while b + 8 <= blocks {
            let sources: [*const u64; 8] =
                std::array::from_fn(|s| source[(b + s) * words + w0..].as_ptr());
            let mut row = 0;
            while row + 3 <= rows {
                let inactive: [*const u64; 3] =
                    std::array::from_fn(|r| planes.inactive[(row + r) * words + w0..].as_ptr());
                let negative: [*const u64; 3] =
                    std::array::from_fn(|r| planes.negative[(row + r) * words + w0..].as_ptr());
                // SAFETY: `available()` verified AVX-512F + VPOPCNTDQ, and slices cover `len`.
                let c = unsafe { first_layer_grid::<3, 8>(sources, inactive, negative, len) };
                for r in 0..3 {
                    let dst = &mut out[(row + r) * blocks + b..][..8];
                    for s in 0..8 {
                        dst[s] += c[r][s] as i64;
                    }
                }
                row += 3;
            }
            while row < rows {
                let inactive = [planes.inactive[row * words + w0..].as_ptr()];
                let negative = [planes.negative[row * words + w0..].as_ptr()];
                // SAFETY: same as above.
                let c = unsafe { first_layer_grid::<1, 8>(sources, inactive, negative, len) };
                let dst = &mut out[row * blocks + b..][..8];
                for s in 0..8 {
                    dst[s] += c[0][s] as i64;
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
                    out[(row + r) * blocks + b] += c[r][0] as i64;
                }
                row += 4;
            }
            while row < rows {
                let inactive = [planes.inactive[row * words + w0..].as_ptr()];
                let negative = [planes.negative[row * words + w0..].as_ptr()];
                // SAFETY: same as above.
                let c = unsafe { first_layer_grid::<1, 1>(sources, inactive, negative, len) };
                out[row * blocks + b] += c[0][0] as i64;
                row += 1;
            }
            b += 1;
        }
    }
}

/// `R x C` tile of Hamming distances over `len` words using AVX-512 `vpxorq` +
/// `vpopcntq` + `vpaddq`.
#[target_feature(enable = "avx512f,avx512vpopcntdq")]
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

/// See [`crate::reference::xor_gram`], accelerated with 4x6 AVX-512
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
                let b: [*const u64; 6] =
                    std::array::from_fn(|c| blocks[(v0 + c).min(k - 1)][start..].as_ptr());
                // SAFETY: `available()` verified AVX-512F + VPOPCNTDQ, and slices cover `len`.
                let d = unsafe { xor_gram_tile::<4, 6>(a, b, len) };
                for r in 0..4 {
                    for c in 0..6 {
                        let (u, v) = (u0 + r, v0 + c);
                        if u < v && v < k {
                            gram[u * k + v] += d[r][c];
                        }
                    }
                }
                v0 += 6;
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
    let k = c_in * radix;
    let bound = par::map_reduce(
        input.len(),
        par::chunk_len(input.len(), 1 << 14, 1),
        || 0,
        |range| {
            input[range]
                .iter()
                .map(|x| x.unsigned_abs())
                .max()
                .unwrap_or(0)
        },
        u64::max,
    );
    if bound > i16::MAX as u64 || (bound as u128) * (k as u128) >= 1 << 31 {
        return crate::field::dense_layer_i64(groups, c_in, c_out, radix, coeffs, input, out);
    }
    assert_eq!(coeffs.len(), groups * c_out * k);
    let remaining = input.len() / (groups * c_in);
    assert_eq!(input.len(), groups * c_in * remaining);
    assert!(remaining % radix == 0, "partial input block");
    let next = remaining / radix;
    assert_eq!(out.len(), groups * c_out * next);
    let k_pad = k.next_multiple_of(32);
    let mut c_mat = vec![0i16; groups * c_out * k_pad];
    for g in 0..groups {
        for o in 0..c_out {
            let src = &coeffs[(g * c_out + o) * k..][..k];
            let dst = &mut c_mat[(g * c_out + o) * k_pad..][..k];
            for (d, &c) in dst.iter_mut().zip(src) {
                *d = i16::from(c);
            }
        }
    }
    par::column_chunks(
        out,
        groups * c_out,
        next,
        par::chunk_len(next, 16, 4),
        |range, columns| {
            // SAFETY: `available()` verified AVX-512F, BW, and VNNI.
            unsafe {
                dense_layer_i16_chunk(
                    groups, c_in, c_out, radix, remaining, k, k_pad, &c_mat, input, range, columns,
                );
            }
        },
    );
}

#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
#[allow(clippy::too_many_arguments)]
unsafe fn dense_layer_i16_chunk(
    groups: usize,
    c_in: usize,
    c_out: usize,
    radix: usize,
    remaining: usize,
    k: usize,
    k_pad: usize,
    c_mat: &[i16],
    input: &[i64],
    range: std::ops::Range<usize>,
    columns: &mut par::Columns<'_, i64>,
) {
    let mut x_tile = vec![0i16; 4 * k_pad];
    let pack_row = |dst: &mut [i16], g: usize, rem: usize| {
        for i in 0..c_in {
            let src = &input[(g * c_in + i) * remaining + rem * radix..][..radix];
            let d = &mut dst[i * radix..][..radix];
            let mut a = 0;
            while a + 8 <= radix {
                // SAFETY: `a + 8 <= radix` keeps both slices in bounds.
                unsafe {
                    let v = _mm512_loadu_si512(src.as_ptr().add(a).cast());
                    let narrow = _mm512_cvtepi64_epi16(v);
                    _mm_storeu_si128(d.as_mut_ptr().add(a).cast(), narrow);
                }
                a += 8;
            }
            while a < radix {
                d[a] = src[a] as i16;
                a += 1;
            }
        }
    };
    for g in 0..groups {
        let c_group = &c_mat[g * c_out * k_pad..];
        let mut rem = range.start;
        while rem + 4 <= range.end {
            for r in 0..4 {
                pack_row(&mut x_tile[r * k_pad..][..k], g, rem + r);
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
        // Qword q of `grouped` holds [byte_q(rows[0]), ..., byte_q(rows[7])].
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
pub fn byte_columns(rows: &[u64; 8]) -> [u8; 64] {
    assert!(available(), "AVX-512 backend is not available");
    // SAFETY: `available()` verified AVX-512F, BW, VBMI, and BITALG.
    unsafe { byte_columns_inner(rows) }
}

/// See [`crate::reference::materialize`], accelerated with AVX-512 BITALG
/// bit-matrix transpose and AVX-512VL widening `u32 -> u64` table accumulation.
pub fn materialize<E: Field>(words: &[u64], n: usize, weights: &[E]) -> Vec<E> {
    const TILE_WORDS: usize = 64;
    let count = weights.len();
    assert!(count > 0 && n % count == 0);
    let tail = n / count;
    assert!(tail % 64 == 0, "materialize needs whole-word blocks");
    assert!(words.len() * 64 >= n);
    let tail_words = tail / 64;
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
            materialize_words(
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
unsafe fn materialize_words<E: Field>(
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

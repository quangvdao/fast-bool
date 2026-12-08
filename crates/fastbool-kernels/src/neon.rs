//! AArch64 NEON kernels for the integer hot loops: the first projection
//! layer and the Hamming distances of the early rounds.
//!
//! Byte-lane popcount accumulators are flushed every 31 vectors, so a lane never exceeds `31 * 8 = 248`.
use crate::planes::TernaryPlanes;
use fastbool_field::{Ext2, Field, Fp128, Fp64};
use std::any::TypeId;
use std::arch::aarch64::*;

/// Whether the SHA3 extension (for `BCAX`) is present.
pub fn sha3_available() -> bool {
    std::arch::is_aarch64_feature_detected!("sha3")
}

/// Rows-by-sources grid of `popcount((x & !inactive) ^ negative)` over
/// `len` words, with `BCAX` computing `negative ^ (x & !inactive)`.
/// Flushes byte accumulators into `uint16x8_t` with `vpadalq_u8` every 31
/// vectors and reduces horizontally to `u64` only every 128 strips (or end).
///
/// # Safety
/// The CPU must support SHA3, and every pointer must address `len` words.
#[target_feature(enable = "sha3")]
unsafe fn grid_sha3<const R: usize, const S: usize>(
    sources: [*const u64; S],
    inactive: [*const u64; R],
    negative: [*const u64; R],
    len: usize,
) -> [[u64; S]; R] {
    let mut counts = [[0u64; S]; R];
    let mut word = 0;
    // SAFETY: Each input pointer addresses len readable words. The caller checked SHA3.
    // Each vector load reads a complete pair. The scalar tail reads the last word.
    unsafe {
        while word + 2 <= len {
            let mut tot = [[vdupq_n_u16(0); S]; R];
            let mut strips = 0usize;
            while word + 2 <= len && strips < 128 {
                let vectors = ((len - word) / 2).min(31);
                let mut bytes = [[vdupq_n_u8(0); S]; R];
                for _ in 0..vectors {
                    let x: [uint64x2_t; S] =
                        std::array::from_fn(|s| vld1q_u64(sources[s].add(word)));
                    for r in 0..R {
                        let a = vld1q_u64(inactive[r].add(word));
                        let n = vld1q_u64(negative[r].add(word));
                        for s in 0..S {
                            let signed = vbcaxq_u64(n, x[s], a);
                            bytes[r][s] =
                                vaddq_u8(bytes[r][s], vcntq_u8(vreinterpretq_u8_u64(signed)));
                        }
                    }
                    word += 2;
                }
                for r in 0..R {
                    for s in 0..S {
                        tot[r][s] = vpadalq_u8(tot[r][s], bytes[r][s]);
                    }
                }
                strips += 1;
            }
            for r in 0..R {
                for s in 0..S {
                    counts[r][s] += u64::from(vaddlvq_u16(tot[r][s]));
                }
            }
        }
        if word < len {
            for r in 0..R {
                for s in 0..S {
                    let x = *sources[s].add(word);
                    let v = (x & !*inactive[r].add(word)) ^ *negative[r].add(word);
                    counts[r][s] += u64::from(v.count_ones());
                }
            }
        }
    }
    counts
}

/// The same grid with `BIC` + `EOR`: for CPUs without SHA3.
///
/// # Safety
/// Every pointer must address `len` words.
unsafe fn grid_plain<const R: usize, const S: usize>(
    sources: [*const u64; S],
    inactive: [*const u64; R],
    negative: [*const u64; R],
    len: usize,
) -> [[u64; S]; R] {
    let mut counts = [[0u64; S]; R];
    let mut word = 0;
    // SAFETY: Each input pointer addresses len readable words.
    // Each vector load reads a complete pair. The scalar tail reads the last word.
    unsafe {
        while word + 2 <= len {
            let mut tot = [[vdupq_n_u16(0); S]; R];
            let mut strips = 0usize;
            while word + 2 <= len && strips < 128 {
                let vectors = ((len - word) / 2).min(31);
                let mut bytes = [[vdupq_n_u8(0); S]; R];
                for _ in 0..vectors {
                    let x: [uint64x2_t; S] =
                        std::array::from_fn(|s| vld1q_u64(sources[s].add(word)));
                    for r in 0..R {
                        let a = vld1q_u64(inactive[r].add(word));
                        let n = vld1q_u64(negative[r].add(word));
                        for s in 0..S {
                            let signed = veorq_u64(vbicq_u64(x[s], a), n);
                            bytes[r][s] =
                                vaddq_u8(bytes[r][s], vcntq_u8(vreinterpretq_u8_u64(signed)));
                        }
                    }
                    word += 2;
                }
                for r in 0..R {
                    for s in 0..S {
                        tot[r][s] = vpadalq_u8(tot[r][s], bytes[r][s]);
                    }
                }
                strips += 1;
            }
            for r in 0..R {
                for s in 0..S {
                    counts[r][s] += u64::from(vaddlvq_u16(tot[r][s]));
                }
            }
        }
        if word < len {
            for r in 0..R {
                for s in 0..S {
                    let x = *sources[s].add(word);
                    let v = (x & !*inactive[r].add(word)) ^ *negative[r].add(word);
                    counts[r][s] += u64::from(v.count_ones());
                }
            }
        }
    }
    counts
}

trait FirstLayerOut: Copy {
    fn from_count(count: u64, neg_count: u64) -> Self;
}

impl FirstLayerOut for i64 {
    #[inline(always)]
    fn from_count(count: u64, neg_count: u64) -> Self {
        count as i64 - neg_count as i64
    }
}

impl FirstLayerOut for i16 {
    #[inline(always)]
    fn from_count(count: u64, neg_count: u64) -> Self {
        (count as i64 - neg_count as i64) as i16
    }
}

/// One tile of the first layer: rows `row..row + R`, blocks `b..b + S`,
/// writing into `dst_base[(row + r) * dst_stride + b + s]`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn tile_strided<T: FirstLayerOut, const R: usize, const S: usize>(
    planes: &TernaryPlanes,
    source: &[u64],
    dst_base: *mut T,
    dst_stride: usize,
    row: usize,
    b: usize,
    sha3: bool,
) {
    let words = planes.words;
    assert!(row + R <= planes.rows && (b + S) * words <= source.len());
    let sources: [*const u64; S] = std::array::from_fn(|s| source[(b + s) * words..].as_ptr());
    let inactive: [*const u64; R] =
        std::array::from_fn(|r| planes.inactive[(row + r) * words..].as_ptr());
    let negative: [*const u64; R] =
        std::array::from_fn(|r| planes.negative[(row + r) * words..].as_ptr());
    // SAFETY: the assertion above keeps every row and block inside its
    // slice; SHA3 is used only when detected.
    let counts = unsafe {
        if sha3 {
            grid_sha3::<R, S>(sources, inactive, negative, words)
        } else {
            grid_plain::<R, S>(sources, inactive, negative, words)
        }
    };
    for r in 0..R {
        let neg_count = planes.negative_counts[row + r];
        for s in 0..S {
            // SAFETY: caller grants exclusive access to `[(row + r) * dst_stride + b + s]`.
            unsafe {
                *dst_base.add((row + r) * dst_stride + b + s) =
                    T::from_count(counts[r][s], neg_count);
            }
        }
    }
}

/// See [`crate::planes::first_layer_planes`]. Tiles of two rows by eight
/// source blocks share each mask load across eight blocks.
pub fn first_layer_planes(planes: &TernaryPlanes, source: &[u64], out: &mut [i64]) {
    planes.check();
    let words = planes.words;
    assert!(words > 0 && source.len().is_multiple_of(words));
    let blocks = source.len() / words;
    assert_eq!(out.len(), planes.rows * blocks);
    // SAFETY: `out` owns `planes.rows * blocks` contiguous `i64`s at stride `blocks`.
    unsafe { first_layer_planes_strided(planes, source, out.as_mut_ptr(), blocks, blocks) };
}

/// See [`crate::planes::first_layer_planes_i16`].
pub fn first_layer_planes_i16(planes: &TernaryPlanes, source: &[u64], out: &mut [i16]) {
    planes.check();
    assert!(
        planes.max_abs_bound() <= i16::MAX as u64,
        "NEON first_layer_planes_i16 requires max_abs_bound <= i16::MAX"
    );
    let words = planes.words;
    assert!(words > 0 && source.len().is_multiple_of(words));
    let blocks = source.len() / words;
    assert_eq!(out.len(), planes.rows * blocks);
    // SAFETY: `out` owns `planes.rows * blocks` contiguous `i16`s at stride `blocks`.
    unsafe { first_layer_planes_strided_i16(planes, source, out.as_mut_ptr(), blocks, blocks) };
}

/// Write a column chunk of the first layer directly into `i16` `columns`.
pub(crate) fn first_layer_planes_columns_i16(
    planes: &TernaryPlanes,
    source: &[u64],
    columns: &mut crate::par::Columns<'_, i16>,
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
    unsafe { first_layer_planes_strided_i16(planes, source, base, blocks, stride) };
}

/// Strided NEON first layer writing `blocks` columns of `planes.rows` rows
/// directly into `dst_base[row * dst_stride + col]`.
///
/// # Safety
/// Caller must grant exclusive write access to `dst_base[row * dst_stride + col]`
/// for all `row < planes.rows` and `col < blocks`.
pub(crate) unsafe fn first_layer_planes_strided(
    planes: &TernaryPlanes,
    source: &[u64],
    dst_base: *mut i64,
    blocks: usize,
    dst_stride: usize,
) {
    // SAFETY: caller upholds `dst_base` access contract.
    unsafe { first_layer_planes_strided_impl(planes, source, dst_base, blocks, dst_stride) };
}

/// Strided NEON first layer writing exact `i16` outputs directly into
/// `dst_base[row * dst_stride + col]`.
///
/// # Safety
/// Caller must grant exclusive write access to `dst_base[row * dst_stride + col]`
/// for all `row < planes.rows` and `col < blocks`, and ensure
/// `planes.max_abs_bound() <= i16::MAX as u64`.
pub(crate) unsafe fn first_layer_planes_strided_i16(
    planes: &TernaryPlanes,
    source: &[u64],
    dst_base: *mut i16,
    blocks: usize,
    dst_stride: usize,
) {
    debug_assert!(planes.max_abs_bound() <= i16::MAX as u64);
    // SAFETY: caller upholds `dst_base` access contract.
    unsafe { first_layer_planes_strided_impl(planes, source, dst_base, blocks, dst_stride) };
}

unsafe fn first_layer_planes_strided_impl<T: FirstLayerOut>(
    planes: &TernaryPlanes,
    source: &[u64],
    dst_base: *mut T,
    blocks: usize,
    dst_stride: usize,
) {
    planes.check();
    let words = planes.words;
    assert!(words > 0 && source.len() == blocks * words);
    let sha3 = sha3_available();
    let row_pairs = planes.rows / 2;
    let mut b = 0;
    while b < blocks {
        if b + 8 <= blocks {
            for rp in 0..row_pairs {
                // SAFETY: caller guarantees exclusive access to all rows and `b..b+8`.
                unsafe {
                    tile_strided::<T, 2, 8>(planes, source, dst_base, dst_stride, 2 * rp, b, sha3)
                };
            }
            if planes.rows % 2 == 1 {
                // SAFETY: same as above.
                unsafe {
                    tile_strided::<T, 1, 8>(
                        planes,
                        source,
                        dst_base,
                        dst_stride,
                        planes.rows - 1,
                        b,
                        sha3,
                    );
                }
            }
            b += 8;
            continue;
        }
        let pair = b + 2 <= blocks;
        for rp in 0..row_pairs {
            // SAFETY: caller guarantees exclusive access to all rows and `b..b+(1|2)`.
            unsafe {
                if pair {
                    tile_strided::<T, 2, 2>(planes, source, dst_base, dst_stride, 2 * rp, b, sha3);
                } else {
                    tile_strided::<T, 2, 1>(planes, source, dst_base, dst_stride, 2 * rp, b, sha3);
                }
            }
        }
        if planes.rows % 2 == 1 {
            let row = planes.rows - 1;
            // SAFETY: same as above.
            unsafe {
                tile_strided::<T, 1, 1>(planes, source, dst_base, dst_stride, row, b, sha3);
                if pair {
                    tile_strided::<T, 1, 1>(planes, source, dst_base, dst_stride, row, b + 1, sha3);
                }
            }
        }
        b += if pair { 2 } else { 1 };
    }
}

/// Hamming distances from `a` to four partners, sharing the load of `a`.
pub fn xor_popcount_four(a: &[u64], partners: [&[u64]; 4]) -> [u64; 4] {
    assert!(partners.iter().all(|b| b.len() == a.len()));
    let mut result = [0u64; 4];
    let mut i = 0;
    // SAFETY: NEON is mandatory on AArch64; loads read words i and i + 1
    // only while i + 2 <= len, and lengths match.
    unsafe {
        while i + 2 <= a.len() {
            let count = ((a.len() - i) / 2).min(31);
            let mut acc = [vdupq_n_u8(0); 4];
            for _ in 0..count {
                let x = vld1q_u64(a.as_ptr().add(i));
                for j in 0..4 {
                    let y = vld1q_u64(partners[j].as_ptr().add(i));
                    acc[j] = vaddq_u8(acc[j], vcntq_u8(vreinterpretq_u8_u64(veorq_u64(x, y))));
                }
                i += 2;
            }
            for j in 0..4 {
                result[j] += u64::from(vaddlvq_u8(acc[j]));
            }
        }
    }
    if i < a.len() {
        for j in 0..4 {
            result[j] += u64::from((a[i] ^ partners[j][i]).count_ones());
        }
    }
    result
}

/// 4x4 block of Hamming distances over `len` words, sharing each load across
/// four partners and accumulating pairwise popcounts directly into 16-bit lanes.
///
/// # Safety
/// Every pointer in `a` and `b` must address `len` readable `u64` words.
#[inline(never)]
unsafe fn xor_gram_tile4x4(a: [*const u64; 4], b: [*const u64; 4], len: usize) -> [[u64; 4]; 4] {
    let mut out = [[0u64; 4]; 4];
    let mut i = 0usize;
    // SAFETY: Each input pointer addresses len readable words.
    // Each vector load reads a complete pair. The scalar tail reads the last word.
    unsafe {
        while i + 2 <= len {
            let mut tot = [[vdupq_n_u16(0); 4]; 4];
            // Each widening pair adds at most 16 to a 16-bit lane.
            let vectors = ((len - i) / 2).min(4095);
            for _ in 0..vectors {
                let y0 = vld1q_u64(b[0].add(i));
                let y1 = vld1q_u64(b[1].add(i));
                let y2 = vld1q_u64(b[2].add(i));
                let y3 = vld1q_u64(b[3].add(i));
                let y = [y0, y1, y2, y3];
                for r in 0..4 {
                    let x = vld1q_u64(a[r].add(i));
                    for c in 0..4 {
                        tot[r][c] = vpadalq_u8(
                            tot[r][c],
                            vcntq_u8(vreinterpretq_u8_u64(veorq_u64(x, y[c]))),
                        );
                    }
                }
                i += 2;
            }
            for r in 0..4 {
                for c in 0..4 {
                    out[r][c] += u64::from(vaddlvq_u16(tot[r][c]));
                }
            }
        }
        if i < len {
            for r in 0..4 {
                let x = *a[r].add(i);
                for c in 0..4 {
                    out[r][c] += u64::from((x ^ *b[c].add(i)).count_ones());
                }
            }
        }
    }
    out
}

/// See [`crate::reference::xor_gram`]. Processes L2-sized word chunks with
/// 4x4 NEON tiles (0.5 loads per product, single DRAM pass over all blocks)
/// and skips the zero diagonal.
pub fn xor_gram(blocks: &[&[u64]]) -> Vec<u64> {
    const CHUNK_BYTES: usize = 2 << 20;
    let k = blocks.len();
    let mut gram = vec![0u64; k * k];
    let Some(first) = blocks.first() else {
        return gram;
    };
    let words = first.len();
    assert!(blocks.iter().all(|b| b.len() == words));
    let chunk = (CHUNK_BYTES / (8 * k.max(1)) / 62 * 62).clamp(62, words.max(62));
    for start in (0..words).step_by(chunk) {
        let len = chunk.min(words - start);
        for u0 in (0..k).step_by(4) {
            let a: [*const u64; 4] =
                std::array::from_fn(|r| blocks[(u0 + r).min(k - 1)][start..].as_ptr());
            for v0 in (u0..k).step_by(4) {
                let b: [*const u64; 4] =
                    std::array::from_fn(|c| blocks[(v0 + c).min(k - 1)][start..].as_ptr());
                // SAFETY: every block has `words` elements and `start + len <= words`.
                let d = unsafe { xor_gram_tile4x4(a, b, len) };
                for r in 0..4 {
                    for c in 0..4 {
                        let (u, v) = (u0 + r, v0 + c);
                        if u < v && v < k {
                            gram[u * k + v] += d[r][c];
                        }
                    }
                }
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

/// Transpose two independent 8-by-8 bit matrices held in 64-bit lanes.
#[inline(always)]
fn bit_transpose(mut x: uint64x2_t) -> uint64x2_t {
    // SAFETY: NEON is part of the AArch64 baseline; no memory access.
    unsafe {
        let t = vandq_u64(
            veorq_u64(x, vshrq_n_u64::<7>(x)),
            vdupq_n_u64(0x00aa_00aa_00aa_00aa),
        );
        x = veorq_u64(x, veorq_u64(t, vshlq_n_u64::<7>(t)));
        let t = vandq_u64(
            veorq_u64(x, vshrq_n_u64::<14>(x)),
            vdupq_n_u64(0x0000_cccc_0000_cccc),
        );
        x = veorq_u64(x, veorq_u64(t, vshlq_n_u64::<14>(t)));
        let t = vandq_u64(
            veorq_u64(x, vshrq_n_u64::<28>(x)),
            vdupq_n_u64(0x0000_0000_f0f0_f0f0),
        );
        veorq_u64(x, veorq_u64(t, vshlq_n_u64::<28>(t)))
    }
}

/// [`crate::bits::byte_columns`] with NEON: interleave the rows' bytes,
/// then transpose each byte column's 8-by-8 bit matrix.
#[inline]
pub fn byte_columns(rows: &[u64; 8]) -> [u8; 64] {
    // SAFETY: NEON is part of the AArch64 baseline; the only memory access
    // stores 64 bytes into `out`.
    unsafe {
        let p = rows.as_ptr().cast::<u8>();
        let table = uint8x16x4_t(
            vld1q_u8(p),
            vld1q_u8(p.add(16)),
            vld1q_u8(p.add(32)),
            vld1q_u8(p.add(48)),
        );
        let first = vld1q_u8([0, 8, 16, 24, 32, 40, 48, 56, 1, 9, 17, 25, 33, 41, 49, 57].as_ptr());
        let mut out = [0u8; 64];
        for j in 0..4 {
            let cols = vqtbl4q_u8(table, vaddq_u8(first, vdupq_n_u8(2 * j as u8)));
            let masks = bit_transpose(vreinterpretq_u64_u8(cols));
            vst1q_u8(out.as_mut_ptr().add(16 * j), vreinterpretq_u8_u64(masks));
        }
        out
    }
}

/// Build 8-bit subset-sum limb tables for [`materialize`].
fn materialize_tables<E: Field>(weights: &[E]) -> (Vec<[[u32; 4]; 256]>, bool) {
    let groups = weights.len().div_ceil(8);
    let ext2 = std::any::TypeId::of::<E>() == std::any::TypeId::of::<fastbool_field::Ext2>();
    let fp128 = std::any::TypeId::of::<E>() == std::any::TypeId::of::<fastbool_field::Fp128>();
    let vector_reduce = (ext2 || fp128) && groups <= (1 << 26);
    let tables = weights
        .chunks(8)
        .map(|w| {
            let mut sums = [E::ZERO; 256];
            for m in 1..(1usize << w.len()) {
                sums[m] = sums[m & (m - 1)] + w[m.trailing_zeros() as usize];
            }
            sums.map(|x| {
                let [a, b, c, d] = x.to_limbs();
                if vector_reduce {
                    [a, c, b, d]
                } else {
                    [a, b, c, d]
                }
            })
        })
        .collect();
    (tables, vector_reduce)
}

/// Fill `dst` (`n_words * 64` uninitialized elements) for source words
/// `start_word..start_word + n_words` using precomputed NEON subset-sum tables.
#[allow(clippy::too_many_arguments)]
fn materialize_words_slice<E: Field>(
    words: &[u64],
    tail_words: usize,
    count: usize,
    tables: &[[[u32; 4]; 256]],
    vector_reduce: bool,
    start_word: usize,
    n_words: usize,
    dst: &mut [std::mem::MaybeUninit<E>],
    masks: &mut [[u8; 64]],
    nonzero: &mut [bool],
    live: &mut Vec<usize>,
) {
    const TILE_WORDS: usize = 64;
    let groups = tables.len();
    let ext2 = std::any::TypeId::of::<E>() == std::any::TypeId::of::<fastbool_field::Ext2>();
    assert_eq!(dst.len(), n_words * 64);
    let mut out_idx = 0usize;
    let words_range = start_word..start_word + n_words;
    for first in words_range.clone().step_by(TILE_WORDS) {
        let tile_words = TILE_WORDS.min(words_range.end - first);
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
                    masks[g * TILE_WORDS + lw] = byte_columns(&rows);
                }
            }
        }
        for lw in 0..tile_words {
            live.clear();
            live.extend((0..groups).filter(|&g| nonzero[g * TILE_WORDS + lw]));
            for byte in 0..8 {
                // SAFETY: NEON is part of the AArch64 baseline. Every table
                // index is a byte, so `4 * index + 4 <= 1024` limbs stay
                // inside the group's table.
                unsafe {
                    let mut lo = [vdupq_n_u64(0); 8];
                    let mut hi = [vdupq_n_u64(0); 8];
                    for &g in live.iter() {
                        let table = tables[g].as_ptr().cast::<u32>();
                        let m = &masks[g * TILE_WORDS + lw][8 * byte..8 * byte + 8];
                        for j in 0..8 {
                            let x = vld1q_u32(table.add(4 * usize::from(m[j])));
                            lo[j] = vaddw_u32(lo[j], vget_low_u32(x));
                            hi[j] = vaddw_high_u32(hi[j], x);
                        }
                    }
                    if vector_reduce {
                        for j in 0..8 {
                            let low = vaddq_u64(lo[j], vshlq_n_u64::<32>(hi[j]));
                            let carry = vsubq_u64(vshrq_n_u64::<32>(hi[j]), vcltq_u64(low, lo[j]));
                            if ext2 {
                                let fold = vmull_n_u32(vmovn_u64(carry), 59);
                                let sum = vaddq_u64(low, fold);
                                let reduced = vaddq_u64(sum, vdupq_n_u64(59));
                                let adjust = vorrq_u64(vcltq_u64(sum, low), vcltq_u64(reduced, sum));
                                let result = vbslq_u64(adjust, reduced, sum);
                                dst[out_idx].write(std::mem::transmute_copy(&result));
                            } else {
                                let low_word = vgetq_lane_u64::<0>(low);
                                let (high_word, wrap) = vgetq_lane_u64::<1>(low)
                                    .overflowing_add(vgetq_lane_u64::<0>(carry));
                                let excess = vgetq_lane_u64::<1>(carry) + u64::from(wrap);
                                let value = u128::from(low_word) | (u128::from(high_word) << 64);
                                let c = 0x6a23_801f_u128;
                                let (sum, wrap) = value.overflowing_add(u128::from(excess) * c);
                                let (reduced, canonicalize) = sum.overflowing_add(c);
                                let result = if wrap || canonicalize { reduced } else { sum };
                                dst[out_idx].write(std::mem::transmute_copy(&[
                                    result as u64,
                                    (result >> 64) as u64,
                                ]));
                            }
                            out_idx += 1;
                        }
                        continue;
                    }
                    for j in 0..8 {
                        dst[out_idx].write(E::from_limb_sums([
                            vgetq_lane_u64::<0>(lo[j]),
                            vgetq_lane_u64::<1>(lo[j]),
                            vgetq_lane_u64::<0>(hi[j]),
                            vgetq_lane_u64::<1>(hi[j]),
                        ]));
                        out_idx += 1;
                    }
                }
            }
        }
    }
    debug_assert_eq!(out_idx, dst.len());
}

/// See [`crate::reference::materialize`]; needs `n / weights.len()` to be a
/// multiple of 64.
pub fn materialize<E: Field>(words: &[u64], n: usize, weights: &[E]) -> Vec<E> {
    const TILE_WORDS: usize = 64;
    let count = weights.len();
    assert!(count > 0 && n.is_multiple_of(count));
    let tail = n / count;
    assert!(tail.is_multiple_of(64), "materialize needs whole-word blocks");
    assert!(words.len() * 64 >= n);
    let tail_words = tail / 64;
    let (tables, vector_reduce) = materialize_tables(weights);
    let groups = tables.len();
    let mut xs = Vec::<E>::with_capacity(tail);
    let chunk = crate::par::chunk_len(tail, 64 * TILE_WORDS, 64 * TILE_WORDS);
    crate::par::chunks_mut(
        &mut xs.spare_capacity_mut()[..tail],
        chunk,
        || (),
        |start_elem, dst| {
            let mut masks = vec![[0u8; 64]; groups * TILE_WORDS];
            let mut nonzero = vec![false; groups * TILE_WORDS];
            let mut live = Vec::with_capacity(groups);
            materialize_words_slice(
                words,
                tail_words,
                count,
                &tables,
                vector_reduce,
                start_elem / 64,
                dst.len() / 64,
                dst,
                &mut masks,
                &mut nonzero,
                &mut live,
            );
        },
        |(), ()| (),
    );
    // SAFETY: `materialize_words_slice` initialized every slot in `0..tail`.
    unsafe { xs.set_len(tail) };
    xs
}

/// [`crate::bits::gather_patterns`] with NEON: each step loads 16 bytes
/// from each of the 8 slices and writes 16 patterns.
pub fn gather_patterns(bytes: &[u8]) -> Option<Vec<u8>> {
    assert!(
        bytes.len().is_multiple_of(8),
        "input length must be a multiple of 8"
    );
    let tail = bytes.len() / 8;
    if !tail.is_multiple_of(16) {
        return crate::bits::gather_patterns(bytes);
    }
    let mut out = vec![0u8; tail];
    let bad = crate::par::chunks_mut(
        &mut out,
        crate::par::chunk_len(tail, 1 << 14, 16),
        || 0,
        |start, out| {
            let src = bytes.as_ptr();
            let dst = out.as_mut_ptr();
            // SAFETY: NEON is part of the AArch64 baseline. Each load reads
            // bytes `u * tail + t .. u * tail + t + 16` with `u < 8` and
            // `t + 16 <= tail`, inside `bytes`. Each store writes 16 bytes into `out`.
            unsafe {
                let mut bad = vdupq_n_u8(0);
                for i in (0..out.len()).step_by(16) {
                    let t = start + i;
                    let mut lo = vld1q_u8(src.add(t));
                    bad = vorrq_u8(bad, lo);
                    for u in 1..8 {
                        let x = vld1q_u8(src.add(u * tail + t));
                        bad = vorrq_u8(bad, x);
                        lo = vorrq_u8(lo, vshlq_u8(x, vdupq_n_s8(u as i8)));
                    }
                    vst1q_u8(dst.add(i), lo);
                }
                vmaxvq_u8(bad)
            }
        },
        u8::max,
    );
    (bad <= 1).then_some(out)
}

/// Software-prefetched 16-bit pattern histogram accumulation on AArch64.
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
        // SAFETY: `i + DIST < n`, `idx < 32768 <= bins.len()`, and `prfm` is advisory.
        unsafe {
            let pf_p = *pp.add(i + DIST);
            let pf_idx = usize::from(pf_p.min(!pf_p));
            let pf_ptr = bp.add(pf_idx);
            std::arch::asm!(
                "prfm pstl1keep, [{p}]",
                p = in(reg) pf_ptr,
                options(nostack, preserves_flags),
            );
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

/// Direct 16-bit pattern histogram accumulation on AArch64 (`512 KiB` working set).
///
/// Accumulates unreduced representatives in `[0, 2^64)` (`Ext2`, no `prfm`) or
/// `[0, 2^128)` (`Fp128`, with `prfm pstl1keep`) and canonicalizes the 32,768
/// bins once at the end.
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
        // SAFETY: `i + DIST < n`, `idx < 32768 <= bins.len()`, and `prfm` is advisory.
        unsafe {
            let pf_p = *pp.add(i + DIST);
            let pf_idx = usize::from(pf_p.min(!pf_p));
            let pf_ptr = bp.add(pf_idx);
            std::arch::asm!(
                "prfm pstl1keep, [{p}]",
                p = in(reg) pf_ptr,
                options(nostack, preserves_flags),
            );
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
    const C: u64 = 59;
    const MOD: u64 = <fastbool_field::Fp64 as fastbool_field::PrimeField>::MODULUS as u64;
    let n = patterns.len();
    let pp = patterns.as_ptr();
    let wp = weights.as_ptr();
    let bp = bins.as_mut_ptr();
    for i in 0..n {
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
        // SAFETY: `i + DIST < n`, `idx < 32768 <= bins.len()`, and `prfm` is advisory.
        unsafe {
            let pf_p = *pp.add(i + DIST);
            let pf_idx = usize::from(pf_p.min(!pf_p));
            let pf_ptr = bp.add(pf_idx);
            std::arch::asm!(
                "prfm pstl1keep, [{p}]",
                p = in(reg) pf_ptr,
                options(nostack, preserves_flags),
            );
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

/// [`crate::bits::gather_patterns16`] with NEON: each step loads 16 bytes
/// from each of the 16 slices and writes 16 patterns.
pub fn gather_patterns16(bytes: &[u8]) -> Option<Vec<u16>> {
    assert!(bytes.len().is_multiple_of(16), "input length must be a multiple of 16");
    let tail = bytes.len() / 16;
    if !tail.is_multiple_of(16) {
        return crate::bits::gather_patterns16(bytes);
    }
    let mut out = vec![0u16; tail];
    let bad = crate::par::chunks_mut(
        &mut out,
        crate::par::chunk_len(tail, 1 << 14, 16),
        || 0,
        |start, out| {
            let src = bytes.as_ptr();
            let dst = out.as_mut_ptr().cast::<u8>();
            // SAFETY: NEON is part of the AArch64 baseline. Each load reads
            // bytes `u * tail + t .. u * tail + t + 16` with `u < 16` and
            // `t + 16 <= tail`, inside `bytes`. Each store writes the 32
            // bytes of `out[t..t + 16]`, inside this chunk. Interleaving
            // `lo` and `hi` gives little-endian `u16` patterns.
            unsafe {
                let mut bad = vdupq_n_u8(0);
                for i in (0..out.len()).step_by(16) {
                    let t = start + i;
                    let mut lo = vdupq_n_u8(0);
                    let mut hi = vdupq_n_u8(0);
                    for u in 0..8 {
                        let x = vld1q_u8(src.add(u * tail + t));
                        let y = vld1q_u8(src.add((u + 8) * tail + t));
                        bad = vorrq_u8(bad, vorrq_u8(x, y));
                        let shift = vdupq_n_s8(u as i8);
                        lo = vorrq_u8(lo, vshlq_u8(x, shift));
                        hi = vorrq_u8(hi, vshlq_u8(y, shift));
                    }
                    vst2q_u8(dst.add(2 * i), uint8x16x2_t(lo, hi));
                }
                vmaxvq_u8(bad)
            }
        },
        u8::max,
    );
    (bad <= 1).then_some(out)
}

/// [`crate::bits::pack_bytes`] with NEON: packs 256 bytes into four 64-bit
/// words per step with `vshlq_u8`, three stages of `vpaddq_u8`, and direct
/// `vst1q_u64` stores.
pub fn pack_bytes(bytes: &[u8]) -> Option<Vec<u64>> {
    use std::sync::atomic::{AtomicBool, Ordering};
    let len = bytes.len().div_ceil(64);
    let bad = AtomicBool::new(false);
    let words = crate::par::collect(len, crate::par::chunk_len(len, 1 << 12, 4), |range, out| {
        let src = &bytes[range.start * 64..bytes.len().min(range.end * 64)];
        let pairs = src.len() / 128;
        let dst = out.spare_ptr_mut(pairs * 2);
        // SAFETY: NEON is part of the AArch64 baseline. The loop reads
        // `128 * pairs <= src.len()` bytes from `src` and writes `2 * pairs`
        // `u64` words starting at `dst`.
        let mut bad_max = unsafe {
            let shifts = vld1q_s8([0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7].as_ptr());
            let mut bad0 = vdupq_n_u8(0);
            let mut bad1 = vdupq_n_u8(0);
            let mut sp = src.as_ptr();
            let mut dp = dst;
            let mut p = 0usize;
            while p + 2 <= pairs {
                let v0 = vld1q_u8(sp);
                let v1 = vld1q_u8(sp.add(16));
                let v2 = vld1q_u8(sp.add(32));
                let v3 = vld1q_u8(sp.add(48));
                let v4 = vld1q_u8(sp.add(64));
                let v5 = vld1q_u8(sp.add(80));
                let v6 = vld1q_u8(sp.add(96));
                let v7 = vld1q_u8(sp.add(112));
                let u0 = vld1q_u8(sp.add(128));
                let u1 = vld1q_u8(sp.add(144));
                let u2 = vld1q_u8(sp.add(160));
                let u3 = vld1q_u8(sp.add(176));
                let u4 = vld1q_u8(sp.add(192));
                let u5 = vld1q_u8(sp.add(208));
                let u6 = vld1q_u8(sp.add(224));
                let u7 = vld1q_u8(sp.add(240));
                sp = sp.add(256);

                let b0 = vorrq_u8(vorrq_u8(v0, v1), vorrq_u8(v2, v3));
                let b1 = vorrq_u8(vorrq_u8(v4, v5), vorrq_u8(v6, v7));
                let b2 = vorrq_u8(vorrq_u8(u0, u1), vorrq_u8(u2, u3));
                let b3 = vorrq_u8(vorrq_u8(u4, u5), vorrq_u8(u6, u7));
                bad0 = vorrq_u8(bad0, vorrq_u8(b0, b2));
                bad1 = vorrq_u8(bad1, vorrq_u8(b1, b3));

                let p01 = vpaddq_u8(vshlq_u8(v0, shifts), vshlq_u8(v1, shifts));
                let p23 = vpaddq_u8(vshlq_u8(v2, shifts), vshlq_u8(v3, shifts));
                let p45 = vpaddq_u8(vshlq_u8(v4, shifts), vshlq_u8(v5, shifts));
                let p67 = vpaddq_u8(vshlq_u8(v6, shifts), vshlq_u8(v7, shifts));
                let packed0 = vreinterpretq_u64_u8(vpaddq_u8(
                    vpaddq_u8(p01, p23),
                    vpaddq_u8(p45, p67),
                ));

                let q01 = vpaddq_u8(vshlq_u8(u0, shifts), vshlq_u8(u1, shifts));
                let q23 = vpaddq_u8(vshlq_u8(u2, shifts), vshlq_u8(u3, shifts));
                let q45 = vpaddq_u8(vshlq_u8(u4, shifts), vshlq_u8(u5, shifts));
                let q67 = vpaddq_u8(vshlq_u8(u6, shifts), vshlq_u8(u7, shifts));
                let packed1 = vreinterpretq_u64_u8(vpaddq_u8(
                    vpaddq_u8(q01, q23),
                    vpaddq_u8(q45, q67),
                ));

                vst1q_u64(dp, packed0);
                vst1q_u64(dp.add(2), packed1);
                dp = dp.add(4);
                p += 2;
            }
            if p < pairs {
                let v0 = vld1q_u8(sp);
                let v1 = vld1q_u8(sp.add(16));
                let v2 = vld1q_u8(sp.add(32));
                let v3 = vld1q_u8(sp.add(48));
                let v4 = vld1q_u8(sp.add(64));
                let v5 = vld1q_u8(sp.add(80));
                let v6 = vld1q_u8(sp.add(96));
                let v7 = vld1q_u8(sp.add(112));
                bad0 = vorrq_u8(bad0, vorrq_u8(vorrq_u8(v0, v1), vorrq_u8(v2, v3)));
                bad1 = vorrq_u8(bad1, vorrq_u8(vorrq_u8(v4, v5), vorrq_u8(v6, v7)));
                let p01 = vpaddq_u8(vshlq_u8(v0, shifts), vshlq_u8(v1, shifts));
                let p23 = vpaddq_u8(vshlq_u8(v2, shifts), vshlq_u8(v3, shifts));
                let p45 = vpaddq_u8(vshlq_u8(v4, shifts), vshlq_u8(v5, shifts));
                let p67 = vpaddq_u8(vshlq_u8(v6, shifts), vshlq_u8(v7, shifts));
                let packed = vreinterpretq_u64_u8(vpaddq_u8(
                    vpaddq_u8(p01, p23),
                    vpaddq_u8(p45, p67),
                ));
                vst1q_u64(dp, packed);
            }
            vmaxvq_u8(vorrq_u8(bad0, bad1))
        };
        // SAFETY: initialized all `pairs * 2` u64 slots at `dst`.
        unsafe { out.advance(pairs * 2) };
        let rest = &src[pairs * 128..];
        for chunk in rest.chunks(64) {
            let mut word = 0u64;
            for (i, &b) in chunk.iter().enumerate() {
                bad_max |= b;
                word |= u64::from(b & 1) << i;
            }
            out.push(word);
        }
        if bad_max > 1 {
            bad.store(true, Ordering::Relaxed);
        }
    });
    (!bad.into_inner()).then_some(words)
}

trait NeonDenseSample: Copy + Sync {
    fn copy_to_i16(src: &[Self], dst: &mut [i16]);
}

impl NeonDenseSample for i64 {
    #[inline(always)]
    fn copy_to_i16(src: &[Self], dst: &mut [i16]) {
        for (d, &x) in dst.iter_mut().zip(src) {
            *d = x as i16;
        }
    }
}

impl NeonDenseSample for i16 {
    #[inline(always)]
    fn copy_to_i16(src: &[Self], dst: &mut [i16]) {
        dst.copy_from_slice(src);
    }
}

/// See [`crate::field::dense_layer_i64`], accelerated with NEON `vmlal_s16`
/// on 4x4 tiles when inputs fit in `i16` and partial sums fit in `i32`.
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
    let bound = crate::par::map_reduce(
        input.len(),
        crate::par::chunk_len(input.len(), 1 << 14, 1),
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
    dense_layer_neon_impl(groups, c_in, c_out, radix, coeffs, input, out);
}

/// [`dense_layer_i64`] reading `i16` inputs directly. Skips the input range
/// scan whenever `32_768 * c_in * radix < 2^31`.
pub fn dense_layer_i16_to_i64(
    groups: usize,
    c_in: usize,
    c_out: usize,
    radix: usize,
    coeffs: &[i8],
    input: &[i16],
    out: &mut [i64],
) {
    let k = c_in * radix;
    if 32_768u128 * (k as u128) >= (1u128 << 31) {
        let bound = crate::par::map_reduce(
            input.len(),
            crate::par::chunk_len(input.len(), 1 << 14, 1),
            || 0,
            |range| {
                input[range]
                    .iter()
                    .map(|x| u64::from(x.unsigned_abs()))
                    .max()
                    .unwrap_or(0)
            },
            u64::max,
        );
        if (bound as u128) * (k as u128) >= (1u128 << 31) {
            return crate::field::dense_layer_i16_to_i64(
                groups, c_in, c_out, radix, coeffs, input, out,
            );
        }
    }
    dense_layer_neon_impl(groups, c_in, c_out, radix, coeffs, input, out);
}

fn dense_layer_neon_impl<T: NeonDenseSample>(
    groups: usize,
    c_in: usize,
    c_out: usize,
    radix: usize,
    coeffs: &[i8],
    input: &[T],
    out: &mut [i64],
) {
    let k = c_in * radix;
    assert_eq!(coeffs.len(), groups * c_out * k);
    let remaining = input.len() / (groups * c_in);
    assert_eq!(input.len(), groups * c_in * remaining);
    assert!(remaining.is_multiple_of(radix), "partial input block");
    let next = remaining / radix;
    assert_eq!(out.len(), groups * c_out * next);
    let k_pad = k.next_multiple_of(8);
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
    crate::par::column_chunks(
        out,
        groups * c_out,
        next,
        crate::par::chunk_len(next, 16, 4),
        |range, columns| {
            let mut x_tile = vec![0i16; 4 * k_pad];
            for g in 0..groups {
                let c_group = &c_mat[g * c_out * k_pad..];
                let mut rem = range.start;
                while rem + 4 <= range.end {
                    for i in 0..c_in {
                        let base = (g * c_in + i) * remaining + rem * radix;
                        for r in 0..4 {
                            let src = &input[base + r * radix..][..radix];
                            let dst = &mut x_tile[r * k_pad + i * radix..][..radix];
                            T::copy_to_i16(src, dst);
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
                        // SAFETY: NEON is mandatory on AArch64; `k_pad` is a multiple of 8
                        // and every pointer addresses `k_pad` valid `i16` elements.
                        let sums = unsafe {
                            let mut a = [[vdupq_n_s32(0); 4]; 4];
                            let mut p = 0;
                            while p < k_pad {
                                let xv0 = vld1q_s16(xp[0].add(p));
                                let xv1 = vld1q_s16(xp[1].add(p));
                                let xv2 = vld1q_s16(xp[2].add(p));
                                let xv3 = vld1q_s16(xp[3].add(p));
                                let xlo = [
                                    vget_low_s16(xv0),
                                    vget_low_s16(xv1),
                                    vget_low_s16(xv2),
                                    vget_low_s16(xv3),
                                ];
                                let xfull = [xv0, xv1, xv2, xv3];
                                for oi in 0..4 {
                                    let cv = vld1q_s16(cp[oi].add(p));
                                    let clo = vget_low_s16(cv);
                                    for ri in 0..4 {
                                        let t = vmlal_s16(a[oi][ri], clo, xlo[ri]);
                                        a[oi][ri] = vmlal_high_s16(t, cv, xfull[ri]);
                                    }
                                }
                                p += 8;
                            }
                            let mut res = [[0i64; 4]; 4];
                            for oi in 0..4 {
                                for ri in 0..4 {
                                    res[oi][ri] = i64::from(vaddvq_s32(a[oi][ri]));
                                }
                            }
                            res
                        };
                        for (oi, row) in sums.iter().enumerate() {
                            columns.row(g * c_out + o + oi)[off..][..4].copy_from_slice(row);
                        }
                        o += 4;
                    }
                    while o < c_out {
                        let cp = c_group.as_ptr().wrapping_add(o * k_pad);
                        // SAFETY: `cp` and `xp[0..4]` each hold `k_pad` valid `i16` elements.
                        let sums = unsafe {
                            let mut a = [vdupq_n_s32(0); 4];
                            let mut p = 0;
                            while p < k_pad {
                                let cv = vld1q_s16(cp.add(p));
                                let clo = vget_low_s16(cv);
                                for ri in 0..4 {
                                    let xv = vld1q_s16(xp[ri].add(p));
                                    let t = vmlal_s16(a[ri], clo, vget_low_s16(xv));
                                    a[ri] = vmlal_high_s16(t, cv, xv);
                                }
                                p += 8;
                            }
                            [
                                i64::from(vaddvq_s32(a[0])),
                                i64::from(vaddvq_s32(a[1])),
                                i64::from(vaddvq_s32(a[2])),
                                i64::from(vaddvq_s32(a[3])),
                            ]
                        };
                        columns.row(g * c_out + o)[off..][..4].copy_from_slice(&sums);
                        o += 1;
                    }
                    rem += 4;
                }
                while rem < range.end {
                    let dst_row = &mut x_tile[..k];
                    for i in 0..c_in {
                        let src = &input[(g * c_in + i) * remaining + rem * radix..][..radix];
                        T::copy_to_i16(src, &mut dst_row[i * radix..][..radix]);
                    }
                    let x0 = &x_tile[..k_pad];
                    let off = rem - range.start;
                    for o in 0..c_out {
                        let co = &c_group[o * k_pad..][..k_pad];
                        let s: i32 = co
                            .iter()
                            .zip(x0)
                            .map(|(&c, &x)| i32::from(c) * i32::from(x))
                            .sum();
                        columns.row(g * c_out + o)[off] = i64::from(s);
                    }
                    rem += 1;
                }
            }
        },
    );
}

/// Accumulate `lut[row[k]]` 4x`u32` limbs into `acc[k]` 4x`u64` using NEON widening adds.
pub(crate) fn accum_selector_limb_tile(
    acc: &mut [[u64; 4]],
    row: &[u8],
    lut: &[[u32; 4]; 256],
) {
    assert_eq!(acc.len(), row.len());
    let n = acc.len();
    let ap = acc.as_mut_ptr().cast::<u64>();
    let rp = row.as_ptr();
    let lp = lut.as_ptr().cast::<u32>();
    let mut k = 0usize;
    // SAFETY: NEON is mandatory on AArch64; `k < n == acc.len() == row.len()`
    // and every `row` byte indexes into the 256-entry `lut`.
    unsafe {
        while k + 2 <= n {
            let b0 = usize::from(*rp.add(k));
            let b1 = usize::from(*rp.add(k + 1));
            let v0 = vld1q_u32(lp.add(4 * b0));
            let v1 = vld1q_u32(lp.add(4 * b1));
            let a0_lo = vld1q_u64(ap.add(4 * k));
            let a0_hi = vld1q_u64(ap.add(4 * k + 2));
            let a1_lo = vld1q_u64(ap.add(4 * (k + 1)));
            let a1_hi = vld1q_u64(ap.add(4 * (k + 1) + 2));
            vst1q_u64(ap.add(4 * k), vaddw_u32(a0_lo, vget_low_u32(v0)));
            vst1q_u64(ap.add(4 * k + 2), vaddw_high_u32(a0_hi, v0));
            vst1q_u64(ap.add(4 * (k + 1)), vaddw_u32(a1_lo, vget_low_u32(v1)));
            vst1q_u64(ap.add(4 * (k + 1) + 2), vaddw_high_u32(a1_hi, v1));
            k += 2;
        }
        if k < n {
            let b0 = usize::from(*rp.add(k));
            let v0 = vld1q_u32(lp.add(4 * b0));
            let a0_lo = vld1q_u64(ap.add(4 * k));
            let a0_hi = vld1q_u64(ap.add(4 * k + 2));
            vst1q_u64(ap.add(4 * k), vaddw_u32(a0_lo, vget_low_u32(v0)));
            vst1q_u64(ap.add(4 * k + 2), vaddw_high_u32(a0_hi, v0));
        }
    }
}

/// Accumulate `B` selector rows at once into `acc[..len]`, keeping 4 elements
/// in 8 NEON `uint64x2_t` registers so `acc` is loaded and stored once per batch.
unsafe fn accum_selector_batch_neon<const B: usize>(
    acc: &mut [[u64; 4]],
    bytes: &[u8],
    stride: usize,
    start: usize,
    gb0: usize,
    luts: &[[[u32; 4]; 256]],
    first: bool,
) {
    let n = acc.len();
    let ap = acc.as_mut_ptr().cast::<u64>();
    let mut rps = [std::ptr::null::<u8>(); B];
    let mut lps = [std::ptr::null::<u32>(); B];
    // SAFETY: caller ensures `gb0 + B <= luts.len()`, `start + n <= stride`,
    // and `bytes.len() >= luts.len() * stride`.
    unsafe {
        for j in 0..B {
            rps[j] = bytes.as_ptr().add((gb0 + j) * stride + start);
            lps[j] = luts[gb0 + j].as_ptr().cast::<u32>();
        }
        let mut k = 0usize;
        while k + 4 <= n {
            let (mut a0l, mut a0h, mut a1l, mut a1h, mut a2l, mut a2h, mut a3l, mut a3h) = if first
            {
                let z = vdupq_n_u64(0);
                (z, z, z, z, z, z, z, z)
            } else {
                (
                    vld1q_u64(ap.add(4 * k)),
                    vld1q_u64(ap.add(4 * k + 2)),
                    vld1q_u64(ap.add(4 * (k + 1))),
                    vld1q_u64(ap.add(4 * (k + 1) + 2)),
                    vld1q_u64(ap.add(4 * (k + 2))),
                    vld1q_u64(ap.add(4 * (k + 2) + 2)),
                    vld1q_u64(ap.add(4 * (k + 3))),
                    vld1q_u64(ap.add(4 * (k + 3) + 2)),
                )
            };
            for j in 0..B {
                let w = rps[j].add(k).cast::<u32>().read_unaligned();
                let lp = lps[j];
                let v0 = vld1q_u32(lp.add(4 * ((w & 0xFF) as usize)));
                let v1 = vld1q_u32(lp.add(4 * (((w >> 8) & 0xFF) as usize)));
                let v2 = vld1q_u32(lp.add(4 * (((w >> 16) & 0xFF) as usize)));
                let v3 = vld1q_u32(lp.add(4 * ((w >> 24) as usize)));
                a0l = vaddw_u32(a0l, vget_low_u32(v0));
                a0h = vaddw_high_u32(a0h, v0);
                a1l = vaddw_u32(a1l, vget_low_u32(v1));
                a1h = vaddw_high_u32(a1h, v1);
                a2l = vaddw_u32(a2l, vget_low_u32(v2));
                a2h = vaddw_high_u32(a2h, v2);
                a3l = vaddw_u32(a3l, vget_low_u32(v3));
                a3h = vaddw_high_u32(a3h, v3);
            }
            vst1q_u64(ap.add(4 * k), a0l);
            vst1q_u64(ap.add(4 * k + 2), a0h);
            vst1q_u64(ap.add(4 * (k + 1)), a1l);
            vst1q_u64(ap.add(4 * (k + 1) + 2), a1h);
            vst1q_u64(ap.add(4 * (k + 2)), a2l);
            vst1q_u64(ap.add(4 * (k + 2) + 2), a2h);
            vst1q_u64(ap.add(4 * (k + 3)), a3l);
            vst1q_u64(ap.add(4 * (k + 3) + 2), a3h);
            k += 4;
        }
        while k < n {
            let (mut a0l, mut a0h) = if first {
                (vdupq_n_u64(0), vdupq_n_u64(0))
            } else {
                (vld1q_u64(ap.add(4 * k)), vld1q_u64(ap.add(4 * k + 2)))
            };
            for j in 0..B {
                let v0 = vld1q_u32(lps[j].add(4 * usize::from(*rps[j].add(k))));
                a0l = vaddw_u32(a0l, vget_low_u32(v0));
                a0h = vaddw_high_u32(a0h, v0);
            }
            vst1q_u64(ap.add(4 * k), a0l);
            vst1q_u64(ap.add(4 * k + 2), a0h);
            k += 1;
        }
    }
}

/// Accumulate `luts.len()` selector rows of stride `stride` starting at column
/// `start` into `acc[..len]` in 8-row and 4-row NEON batches.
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
    while gb + 8 <= gb_len {
        // SAFETY: NEON is mandatory on AArch64; bounds asserted above.
        unsafe { accum_selector_batch_neon::<8>(acc, bytes, stride, start, gb, luts, gb == 0) };
        gb += 8;
    }
    while gb + 4 <= gb_len {
        // SAFETY: NEON is mandatory on AArch64; bounds asserted above.
        unsafe { accum_selector_batch_neon::<4>(acc, bytes, stride, start, gb, luts, gb == 0) };
        gb += 4;
    }
    if gb == 0 {
        acc.fill([0u64; 4]);
    }
    while gb < gb_len {
        let row = &bytes[gb * stride + start..][..acc.len()];
        accum_selector_limb_tile(acc, row, &luts[gb]);
        gb += 1;
    }
}

/// Whether NEON byte-limb nibble-LUT contraction supports `E`.
#[inline]
pub(crate) fn selector_byte_supported<E: Field>() -> bool {
    TypeId::of::<E>() == TypeId::of::<Ext2>() || TypeId::of::<E>() == TypeId::of::<Fp128>()
}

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
        let mut tbl = [[0u8; 32]; 16];
        for i in 0..16 {
            for p in 0..16 {
                tbl[p][i] = lo[i][p];
                tbl[p][16 + i] = hi[i][p];
            }
        }
        out.push(tbl);
    }
}

/// Accumulate `<= 128` rows of 16 selector bytes for 8 byte-limbs `limb_base..limb_base+8`
/// using NEON `vqtbl2q_u8 + vpadalq_u8`.
#[inline]
unsafe fn accum_16_half_neon(
    bytes: &[u8],
    stride: usize,
    offset: usize,
    luts: &[[[u8; 32]; 16]],
    limb_base: usize,
) -> ([[u16; 8]; 8], [[u16; 8]; 8]) {
    debug_assert!(luts.len() <= 128);
    // SAFETY: NEON is mandatory on AArch64; caller ensures `offset + 16 <= stride`
    // and `bytes.len() >= luts.len() * stride`.
    unsafe {
        let mask_lo = vdupq_n_u8(0x0F);
        let hi_bias = vdupq_n_u8(0x10);
        let mut a0 = [vdupq_n_u16(0); 8];
        let mut a1 = [vdupq_n_u16(0); 8];
        for (gb, lut) in luts.iter().enumerate() {
            let raw = vld1q_u8(bytes.as_ptr().add(gb * stride + offset));
            let lo = vandq_u8(raw, mask_lo);
            let hi = vorrq_u8(vshrq_n_u8::<4>(raw), hi_bias);
            let idx0 = vzip1q_u8(lo, hi);
            let idx1 = vzip2q_u8(lo, hi);
            for p in 0..8 {
                let tbl = vld1q_u8_x2(lut[limb_base + p].as_ptr());
                a0[p] = vpadalq_u8(a0[p], vqtbl2q_u8(tbl, idx0));
                a1[p] = vpadalq_u8(a1[p], vqtbl2q_u8(tbl, idx1));
            }
        }
        let mut s0 = [[0u16; 8]; 8];
        let mut s1 = [[0u16; 8]; 8];
        for p in 0..8 {
            vst1q_u16(s0[p].as_mut_ptr(), a0[p]);
            vst1q_u16(s1[p].as_mut_ptr(), a1[p]);
        }
        (s0, s1)
    }
}

#[inline(always)]
fn reassemble_fp64_from_bytes(s: &[[u16; 8]; 8], i: usize) -> Fp64 {
    let ev = u64::from(s[0][i])
        | (u64::from(s[2][i]) << 16)
        | (u64::from(s[4][i]) << 32)
        | (u64::from(s[6][i]) << 48);
    let od = u64::from(s[1][i])
        | (u64::from(s[3][i]) << 16)
        | (u64::from(s[5][i]) << 32)
        | (u64::from(s[7][i]) << 48);
    let sum = u128::from(ev) + (u128::from(od) << 8);
    let (v, c) = (sum as u64).overflowing_add(((sum >> 64) as u64) * 59);
    let v = if c { v.wrapping_add(59) } else { v };
    Fp64::from_u64(v)
}

#[inline(always)]
fn reassemble_fp128_from_bytes(lo: &[[u16; 8]; 8], hi: &[[u16; 8]; 8], i: usize) -> Fp128 {
    const C128: u128 = 0x6A23_801F;
    let ev_lo = u64::from(lo[0][i])
        | (u64::from(lo[2][i]) << 16)
        | (u64::from(lo[4][i]) << 32)
        | (u64::from(lo[6][i]) << 48);
    let od_lo = u64::from(lo[1][i])
        | (u64::from(lo[3][i]) << 16)
        | (u64::from(lo[5][i]) << 32)
        | (u64::from(lo[7][i]) << 48);
    let ev_hi = u64::from(hi[0][i])
        | (u64::from(hi[2][i]) << 16)
        | (u64::from(hi[4][i]) << 32)
        | (u64::from(hi[6][i]) << 48);
    let od_hi = u64::from(hi[1][i])
        | (u64::from(hi[3][i]) << 16)
        | (u64::from(hi[5][i]) << 32)
        | (u64::from(hi[7][i]) << 48);
    let (lo0, c0) = ev_lo.overflowing_add(od_lo << 8);
    let hi_carry = (od_lo >> 56) + u64::from(c0);
    let (hi1, c1) = ev_hi.overflowing_add(od_hi << 8);
    let (hi0, c2) = hi1.overflowing_add(hi_carry);
    let top = (od_hi >> 56) + u64::from(c1) + u64::from(c2);
    let value = u128::from(lo0) | (u128::from(hi0) << 64);
    let (sum, wrap) = value.overflowing_add(u128::from(top) * C128);
    let (reduced, canonicalize) = sum.overflowing_add(C128);
    let res = if wrap || canonicalize { reduced } else { sum };
    // SAFETY: `res < p` and `Fp128` is `#[repr(transparent)]` `[u64; 2]`.
    unsafe { std::mem::transmute_copy(&[res as u64, (res >> 64) as u64]) }
}

/// Contract `luts.len()` selector rows of stride `stride` starting at column
/// `offset` for `out.len()` elements into `out` using NEON nibble LUTs.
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
    let is_ext2 = TypeId::of::<E>() == TypeId::of::<Ext2>();
    let run16 = |src: &[u8], s: usize, off: usize, dst: &mut [E; 16]| {
        let mut first = true;
        for (chunk_idx, lut_chunk) in luts.chunks(128).enumerate() {
            let sub = &src[chunk_idx * 128 * s..];
            // SAFETY: NEON is mandatory on AArch64; `off + 16 <= s`.
            let ((lo0, lo1), (hi0, hi1)) = unsafe {
                (
                    accum_16_half_neon(sub, s, off, lut_chunk, 0),
                    accum_16_half_neon(sub, s, off, lut_chunk, 8),
                )
            };
            for i in 0..8 {
                let (e0, e1): (E, E) = if is_ext2 {
                    let v0 = Ext2::new(
                        reassemble_fp64_from_bytes(&lo0, i),
                        reassemble_fp64_from_bytes(&hi0, i),
                    );
                    let v1 = Ext2::new(
                        reassemble_fp64_from_bytes(&lo1, i),
                        reassemble_fp64_from_bytes(&hi1, i),
                    );
                    // SAFETY: `E` is `Ext2`.
                    unsafe { (std::mem::transmute_copy(&v0), std::mem::transmute_copy(&v1)) }
                } else {
                    let v0 = reassemble_fp128_from_bytes(&lo0, &hi0, i);
                    let v1 = reassemble_fp128_from_bytes(&lo1, &hi1, i);
                    // SAFETY: `E` is `Fp128`.
                    unsafe { (std::mem::transmute_copy(&v0), std::mem::transmute_copy(&v1)) }
                };
                if first {
                    dst[i] = e0;
                    dst[8 + i] = e1;
                } else {
                    dst[i] += e0;
                    dst[8 + i] += e1;
                }
            }
            first = false;
        }
        if first {
            dst.fill(E::ZERO);
        }
    };
    let mut off = 0usize;
    while off + 16 <= len {
        let dst: &mut [E; 16] = (&mut out[off..off + 16]).try_into().unwrap();
        run16(bytes, stride, offset + off, dst);
        off += 16;
    }
    let rem = len - off;
    if rem > 0 {
        let mut pad = vec![0u8; luts.len() * 16];
        for gb in 0..luts.len() {
            pad[gb * 16..gb * 16 + rem]
                .copy_from_slice(&bytes[gb * stride + offset + off..gb * stride + offset + len]);
        }
        let mut tail = [E::ZERO; 16];
        run16(&pad, 16, 0, &mut tail);
        out[off..len].copy_from_slice(&tail[..rem]);
    }
}

#[inline]
fn emit_signed_scalar<E: Field>(
    s0: i64,
    s1: i64,
    s2: i64,
    s3: i64,
    sp: i64,
    h: &mut crate::par::Sink<'_, E>,
) {
    let bias = sp << 31;
    let raw = [s0 + bias, s1 + bias, s2 + bias, s3 + bias];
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

#[inline]
unsafe fn emit_signed_vec2<E: Field>(
    s0: int64x2_t,
    s1: int64x2_t,
    s2: int64x2_t,
    s3: int64x2_t,
    sp: int64x2_t,
    h: &mut crate::par::Sink<'_, E>,
) {
    emit_signed_scalar(
        vgetq_lane_s64::<0>(s0),
        vgetq_lane_s64::<0>(s1),
        vgetq_lane_s64::<0>(s2),
        vgetq_lane_s64::<0>(s3),
        vgetq_lane_s64::<0>(sp),
        h,
    );
    emit_signed_scalar(
        vgetq_lane_s64::<1>(s0),
        vgetq_lane_s64::<1>(s1),
        vgetq_lane_s64::<1>(s2),
        vgetq_lane_s64::<1>(s3),
        vgetq_lane_s64::<1>(sp),
        h,
    );
}

/// Accumulate 8 `i64` prefix lanes (fitting in `i32`) across `t_range` using
/// NEON `smlal`/`smlal2` with zero register spills (20 accumulator vectors).
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn prefix_accum8(
    base: *const i64,
    radix: usize,
    a_off: usize,
    w_shifted: &[[i32; 4]],
    t_range: std::ops::Range<usize>,
    s0: &mut [int64x2_t; 4],
    s1: &mut [int64x2_t; 4],
    s2: &mut [int64x2_t; 4],
    s3: &mut [int64x2_t; 4],
    sp: &mut [int64x2_t; 4],
) {
    let (mut a00, mut a01, mut a02, mut a03) = (s0[0], s0[1], s0[2], s0[3]);
    let (mut a10, mut a11, mut a12, mut a13) = (s1[0], s1[1], s1[2], s1[3]);
    let (mut a20, mut a21, mut a22, mut a23) = (s2[0], s2[1], s2[2], s2[3]);
    let (mut a30, mut a31, mut a32, mut a33) = (s3[0], s3[1], s3[2], s3[3]);
    let (mut ap0, mut ap1, mut ap2, mut ap3) = (sp[0], sp[1], sp[2], sp[3]);
    let wp = w_shifted.as_ptr();
    for t in t_range {
        // SAFETY: caller guarantees `base + t * radix + a_off + 8` and `wp + t` are in bounds.
        unsafe {
            let row = base.add(t * radix + a_off);
            let wv = vld1q_s32((*wp.add(t)).as_ptr());
            let p0 = vld1q_s64(row);
            let p1 = vld1q_s64(row.add(2));
            let p2 = vld1q_s64(row.add(4));
            let p3 = vld1q_s64(row.add(6));
            ap0 = vaddq_s64(ap0, p0);
            ap1 = vaddq_s64(ap1, p1);
            ap2 = vaddq_s64(ap2, p2);
            ap3 = vaddq_s64(ap3, p3);
            let q01 = vuzp1q_s32(vreinterpretq_s32_s64(p0), vreinterpretq_s32_s64(p1));
            let q23 = vuzp1q_s32(vreinterpretq_s32_s64(p2), vreinterpretq_s32_s64(p3));
            let q0 = vget_low_s32(q01);
            let q2 = vget_low_s32(q23);
            a00 = vmlal_laneq_s32::<0>(a00, q0, wv);
            a01 = vmlal_high_laneq_s32::<0>(a01, q01, wv);
            a02 = vmlal_laneq_s32::<0>(a02, q2, wv);
            a03 = vmlal_high_laneq_s32::<0>(a03, q23, wv);

            a10 = vmlal_laneq_s32::<1>(a10, q0, wv);
            a11 = vmlal_high_laneq_s32::<1>(a11, q01, wv);
            a12 = vmlal_laneq_s32::<1>(a12, q2, wv);
            a13 = vmlal_high_laneq_s32::<1>(a13, q23, wv);

            a20 = vmlal_laneq_s32::<2>(a20, q0, wv);
            a21 = vmlal_high_laneq_s32::<2>(a21, q01, wv);
            a22 = vmlal_laneq_s32::<2>(a22, q2, wv);
            a23 = vmlal_high_laneq_s32::<2>(a23, q23, wv);

            a30 = vmlal_laneq_s32::<3>(a30, q0, wv);
            a31 = vmlal_high_laneq_s32::<3>(a31, q01, wv);
            a32 = vmlal_laneq_s32::<3>(a32, q2, wv);
            a33 = vmlal_high_laneq_s32::<3>(a33, q23, wv);
        }
    }
    *s0 = [a00, a01, a02, a03];
    *s1 = [a10, a11, a12, a13];
    *s2 = [a20, a21, a22, a23];
    *s3 = [a30, a31, a32, a33];
    *sp = [ap0, ap1, ap2, ap3];
}

/// NEON `smlal`/`smlal2` (`i32 x i32 -> i64`) path for [`crate::field::prefix_contract`],
/// register-tiled by 8 `a`-lanes and cache-blocked over `t` to prevent register spills
/// and cache-line re-reads at large `radix` (e.g., `radix = 64`).
pub(crate) fn prefix_contract_signed_chunk<E: Field>(
    prefix: &[i64],
    radix: usize,
    w_shifted: &[[i32; 4]],
    ch_range: std::ops::Range<usize>,
    h: &mut crate::par::Sink<'_, E>,
) {
    let tail = w_shifted.len();
    // SAFETY: NEON is mandatory on AArch64; `prefix.len() == channels * tail * radix`.
    unsafe {
        if radix == 8 {
            let zero = vdupq_n_s64(0);
            for ch in ch_range {
                let mut s0 = [zero; 4];
                let mut s1 = [zero; 4];
                let mut s2 = [zero; 4];
                let mut s3 = [zero; 4];
                let mut sp = [zero; 4];
                let base = prefix.as_ptr().add(ch * tail * 8);
                prefix_accum8(
                    base, 8, 0, w_shifted, 0..tail, &mut s0, &mut s1, &mut s2, &mut s3, &mut sp,
                );
                for k in 0..4 {
                    emit_signed_vec2(s0[k], s1[k], s2[k], s3[k], sp[k], h);
                }
            }
            return;
        }
        const T_BLOCK: usize = 128;
        let vecs8 = radix / 8;
        let rem = radix % 8;
        let zero = vdupq_n_s64(0);
        let mut s0 = vec![[zero; 4]; vecs8];
        let mut s1 = vec![[zero; 4]; vecs8];
        let mut s2 = vec![[zero; 4]; vecs8];
        let mut s3 = vec![[zero; 4]; vecs8];
        let mut sp = vec![[zero; 4]; vecs8];
        for ch in ch_range {
            s0.fill([zero; 4]);
            s1.fill([zero; 4]);
            s2.fill([zero; 4]);
            s3.fill([zero; 4]);
            sp.fill([zero; 4]);
            let mut rem_s0 = [0i64; 8];
            let mut rem_s1 = [0i64; 8];
            let mut rem_s2 = [0i64; 8];
            let mut rem_s3 = [0i64; 8];
            let mut rem_sp = [0i64; 8];
            let base = prefix.as_ptr().add(ch * tail * radix);
            let mut t0 = 0usize;
            while t0 < tail {
                let t1 = (t0 + T_BLOCK).min(tail);
                for v in 0..vecs8 {
                    prefix_accum8(
                        base,
                        radix,
                        8 * v,
                        w_shifted,
                        t0..t1,
                        &mut s0[v],
                        &mut s1[v],
                        &mut s2[v],
                        &mut s3[v],
                        &mut sp[v],
                    );
                }
                if rem > 0 {
                    for (t, &ws) in w_shifted[t0..t1].iter().enumerate() {
                        let row = &prefix[(ch * tail + t0 + t) * radix + 8 * vecs8..][..rem];
                        for r in 0..rem {
                            let p = row[r];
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
            for v in 0..vecs8 {
                for k in 0..4 {
                    emit_signed_vec2(s0[v][k], s1[v][k], s2[v][k], s3[v][k], sp[v][k], h);
                }
            }
            for r in 0..rem {
                emit_signed_scalar(rem_s0[r], rem_s1[r], rem_s2[r], rem_s3[r], rem_sp[r], h);
            }
        }
    }
}

/// Accumulate 8 `i16` prefix lanes across `t_range` using a single `vld1q_s16`
/// load + `vmovl_s16`/`vmovl_high_s16` + NEON `smlal`/`smlal2`.
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn prefix_accum8_i16(
    base: *const i16,
    radix: usize,
    a_off: usize,
    w_shifted: &[[i32; 4]],
    t_range: std::ops::Range<usize>,
    s0: &mut [int64x2_t; 4],
    s1: &mut [int64x2_t; 4],
    s2: &mut [int64x2_t; 4],
    s3: &mut [int64x2_t; 4],
    sp: &mut [int64x2_t; 4],
) {
    let (mut a00, mut a01, mut a02, mut a03) = (s0[0], s0[1], s0[2], s0[3]);
    let (mut a10, mut a11, mut a12, mut a13) = (s1[0], s1[1], s1[2], s1[3]);
    let (mut a20, mut a21, mut a22, mut a23) = (s2[0], s2[1], s2[2], s2[3]);
    let (mut a30, mut a31, mut a32, mut a33) = (s3[0], s3[1], s3[2], s3[3]);
    let (mut ap0, mut ap1, mut ap2, mut ap3) = (sp[0], sp[1], sp[2], sp[3]);
    let wp = w_shifted.as_ptr();
    for t in t_range {
        // SAFETY: caller guarantees `base + t * radix + a_off + 8` and `wp + t` are in bounds.
        unsafe {
            let row = base.add(t * radix + a_off);
            let wv = vld1q_s32((*wp.add(t)).as_ptr());
            let p16 = vld1q_s16(row);
            let q01 = vmovl_s16(vget_low_s16(p16));
            let q23 = vmovl_high_s16(p16);
            let q0 = vget_low_s32(q01);
            let q2 = vget_low_s32(q23);
            ap0 = vaddw_s32(ap0, q0);
            ap1 = vaddw_high_s32(ap1, q01);
            ap2 = vaddw_s32(ap2, q2);
            ap3 = vaddw_high_s32(ap3, q23);

            a00 = vmlal_laneq_s32::<0>(a00, q0, wv);
            a01 = vmlal_high_laneq_s32::<0>(a01, q01, wv);
            a02 = vmlal_laneq_s32::<0>(a02, q2, wv);
            a03 = vmlal_high_laneq_s32::<0>(a03, q23, wv);

            a10 = vmlal_laneq_s32::<1>(a10, q0, wv);
            a11 = vmlal_high_laneq_s32::<1>(a11, q01, wv);
            a12 = vmlal_laneq_s32::<1>(a12, q2, wv);
            a13 = vmlal_high_laneq_s32::<1>(a13, q23, wv);

            a20 = vmlal_laneq_s32::<2>(a20, q0, wv);
            a21 = vmlal_high_laneq_s32::<2>(a21, q01, wv);
            a22 = vmlal_laneq_s32::<2>(a22, q2, wv);
            a23 = vmlal_high_laneq_s32::<2>(a23, q23, wv);

            a30 = vmlal_laneq_s32::<3>(a30, q0, wv);
            a31 = vmlal_high_laneq_s32::<3>(a31, q01, wv);
            a32 = vmlal_laneq_s32::<3>(a32, q2, wv);
            a33 = vmlal_high_laneq_s32::<3>(a33, q23, wv);
        }
    }
    *s0 = [a00, a01, a02, a03];
    *s1 = [a10, a11, a12, a13];
    *s2 = [a20, a21, a22, a23];
    *s3 = [a30, a31, a32, a33];
    *sp = [ap0, ap1, ap2, ap3];
}

/// NEON `smlal`/`smlal2` path for [`crate::field::prefix_contract_i16`].
pub(crate) fn prefix_contract_i16_signed_chunk<E: Field>(
    prefix: &[i16],
    radix: usize,
    w_shifted: &[[i32; 4]],
    ch_range: std::ops::Range<usize>,
    h: &mut crate::par::Sink<'_, E>,
) {
    let tail = w_shifted.len();
    // SAFETY: NEON is mandatory on AArch64; `prefix.len() == channels * tail * radix`.
    unsafe {
        if radix == 8 {
            let zero = vdupq_n_s64(0);
            for ch in ch_range {
                let mut s0 = [zero; 4];
                let mut s1 = [zero; 4];
                let mut s2 = [zero; 4];
                let mut s3 = [zero; 4];
                let mut sp = [zero; 4];
                let base = prefix.as_ptr().add(ch * tail * 8);
                prefix_accum8_i16(
                    base, 8, 0, w_shifted, 0..tail, &mut s0, &mut s1, &mut s2, &mut s3, &mut sp,
                );
                for k in 0..4 {
                    emit_signed_vec2(s0[k], s1[k], s2[k], s3[k], sp[k], h);
                }
            }
            return;
        }
        const T_BLOCK: usize = 128;
        let vecs8 = radix / 8;
        let rem = radix % 8;
        let zero = vdupq_n_s64(0);
        let mut s0 = vec![[zero; 4]; vecs8];
        let mut s1 = vec![[zero; 4]; vecs8];
        let mut s2 = vec![[zero; 4]; vecs8];
        let mut s3 = vec![[zero; 4]; vecs8];
        let mut sp = vec![[zero; 4]; vecs8];
        for ch in ch_range {
            s0.fill([zero; 4]);
            s1.fill([zero; 4]);
            s2.fill([zero; 4]);
            s3.fill([zero; 4]);
            sp.fill([zero; 4]);
            let mut rem_s0 = [0i64; 8];
            let mut rem_s1 = [0i64; 8];
            let mut rem_s2 = [0i64; 8];
            let mut rem_s3 = [0i64; 8];
            let mut rem_sp = [0i64; 8];
            let base = prefix.as_ptr().add(ch * tail * radix);
            let mut t0 = 0usize;
            while t0 < tail {
                let t1 = (t0 + T_BLOCK).min(tail);
                for v in 0..vecs8 {
                    prefix_accum8_i16(
                        base,
                        radix,
                        8 * v,
                        w_shifted,
                        t0..t1,
                        &mut s0[v],
                        &mut s1[v],
                        &mut s2[v],
                        &mut s3[v],
                        &mut sp[v],
                    );
                }
                if rem > 0 {
                    for (t, &ws) in w_shifted[t0..t1].iter().enumerate() {
                        let row = &prefix[(ch * tail + t0 + t) * radix + 8 * vecs8..][..rem];
                        for r in 0..rem {
                            let p = i64::from(row[r]);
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
            for v in 0..vecs8 {
                for k in 0..4 {
                    emit_signed_vec2(s0[v][k], s1[v][k], s2[v][k], s3[v][k], sp[v][k], h);
                }
            }
            for r in 0..rem {
                emit_signed_scalar(rem_s0[r], rem_s1[r], rem_s2[r], rem_s3[r], rem_sp[r], h);
            }
        }
    }
}

//! AArch64 NEON kernels for the integer hot loops: the first projection
//! layer and the Hamming distances of the early rounds.
//!
//! Byte-lane popcount accumulators are flushed every 31 vectors, so a lane never exceeds `31 * 8 = 248`.
use crate::planes::TernaryPlanes;
use fastbool_field::Field;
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

/// One tile of the first layer: rows `row..row + R`, blocks `b..b + S`.
#[inline(always)]
fn tile<const R: usize, const S: usize>(
    planes: &TernaryPlanes,
    source: &[u64],
    blocks: usize,
    row: usize,
    b: usize,
    sha3: bool,
    out: &mut [i64],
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
        let bias = planes.negative_counts[row + r] as i64;
        for s in 0..S {
            out[(row + r) * blocks + b + s] = counts[r][s] as i64 - bias;
        }
    }
}

/// See [`crate::planes::first_layer_planes`]. Tiles of two rows by two
/// source blocks share each mask load across both blocks; the block pair
/// stays in L1 while every row pair streams past it.
pub fn first_layer_planes(planes: &TernaryPlanes, source: &[u64], out: &mut [i64]) {
    planes.check();
    let words = planes.words;
    assert!(words > 0 && source.len().is_multiple_of(words));
    let blocks = source.len() / words;
    assert_eq!(out.len(), planes.rows * blocks);
    let sha3 = sha3_available();
    let row_pairs = planes.rows / 2;
    let mut b = 0;
    while b < blocks {
        if b + 8 <= blocks {
            for rp in 0..row_pairs {
                tile::<2, 8>(planes, source, blocks, 2 * rp, b, sha3, out);
            }
            if planes.rows % 2 == 1 {
                tile::<1, 8>(planes, source, blocks, planes.rows - 1, b, sha3, out);
            }
            b += 8;
            continue;
        }
        let pair = b + 2 <= blocks;
        for rp in 0..row_pairs {
            if pair {
                tile::<2, 2>(planes, source, blocks, 2 * rp, b, sha3, out);
            } else {
                tile::<2, 1>(planes, source, blocks, 2 * rp, b, sha3, out);
            }
        }
        if planes.rows % 2 == 1 {
            let row = planes.rows - 1;
            tile::<1, 1>(planes, source, blocks, row, b, sha3, out);
            if pair {
                tile::<1, 1>(planes, source, blocks, row, b + 1, sha3, out);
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

/// See [`crate::reference::materialize`]; needs `n / weights.len()` to be a
/// multiple of 64.
///
/// Like [`crate::field::materialize`] it sums one subset-table entry per
/// group of eight weights, but stores each table entry as four 32-bit
/// limbs and adds them with widening vector adds into 64-bit lanes, then
/// rebuilds each output once with [`Field::from_limb_sums`]. A tile first
/// transposes 64 words of every group's rows, then sums group by group.
pub fn materialize<E: Field>(words: &[u64], n: usize, weights: &[E]) -> Vec<E> {
    const TILE_WORDS: usize = 64;
    let count = weights.len();
    assert!(count > 0 && n.is_multiple_of(count));
    let tail = n / count;
    assert!(tail.is_multiple_of(64), "materialize needs whole-word blocks");
    assert!(words.len() * 64 >= n);
    let tail_words = tail / 64;
    let groups = count.div_ceil(8);
    let ext2 = std::any::TypeId::of::<E>() == std::any::TypeId::of::<fastbool_field::Ext2>();
    let fp128 = std::any::TypeId::of::<E>() == std::any::TypeId::of::<fastbool_field::Fp128>();
    let vector_reduce = (ext2 || fp128) && groups <= (1 << 26);
    let tables: Vec<[[u32; 4]; 256]> = weights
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
    let chunk = crate::par::chunk_len(tail, 64 * TILE_WORDS, 64 * TILE_WORDS);
    crate::par::collect(tail, chunk, |range, xs| {
        let mut masks = vec![[0u8; 64]; groups * TILE_WORDS];
        let mut nonzero = vec![false; groups * TILE_WORDS];
        let mut live = Vec::with_capacity(groups);
        let words_range = range.start / 64..range.end / 64;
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
                        for &g in &live {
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
                                // Each lane sums the low and high 32-bit halves of a
                                // 64-bit limb. Its carry is at most the group count.
                                let low = vaddq_u64(lo[j], vshlq_n_u64::<32>(hi[j]));
                                let carry =
                                    vsubq_u64(vshrq_n_u64::<32>(hi[j]), vcltq_u64(low, lo[j]));
                                if ext2 {
                                    let fold = vmull_n_u32(vmovn_u64(carry), 59);
                                    let sum = vaddq_u64(low, fold);
                                    let reduced = vaddq_u64(sum, vdupq_n_u64(59));
                                    let adjust =
                                        vorrq_u64(vcltq_u64(sum, low), vcltq_u64(reduced, sum));
                                    let result = vbslq_u64(adjust, reduced, sum);
                                    // Ext2 is repr(C) with two transparent canonical Fp64 limbs.
                                    xs.push(std::mem::transmute_copy(&result));
                                } else {
                                    let low_word = vgetq_lane_u64::<0>(low);
                                    let (high_word, wrap) = vgetq_lane_u64::<1>(low)
                                        .overflowing_add(vgetq_lane_u64::<0>(carry));
                                    let excess = vgetq_lane_u64::<1>(carry) + u64::from(wrap);
                                    let value =
                                        u128::from(low_word) | (u128::from(high_word) << 64);
                                    // excess <= 2^26+1, so this product fits in one word.
                                    let c = 0x6a23_801f_u128;
                                    let (sum, wrap) = value.overflowing_add(u128::from(excess) * c);
                                    let (reduced, canonicalize) = sum.overflowing_add(c);
                                    let result = if wrap || canonicalize { reduced } else { sum };
                                    // Fp128 stores its canonical low and high words in this order.
                                    xs.push(std::mem::transmute_copy(&[
                                        result as u64,
                                        (result >> 64) as u64,
                                    ]));
                                }
                            }
                            continue;
                        }
                        for j in 0..8 {
                            xs.push(E::from_limb_sums([
                                vgetq_lane_u64::<0>(lo[j]),
                                vgetq_lane_u64::<1>(lo[j]),
                                vgetq_lane_u64::<0>(hi[j]),
                                vgetq_lane_u64::<1>(hi[j]),
                            ]));
                        }
                    }
                }
            }
        }
    })
}

/// [`crate::bits::gather_patterns16`] with NEON: each step loads 16 bytes
/// from each of the 16 slices and writes 16 patterns.
pub fn gather_patterns16(bytes: &[u8]) -> Option<Vec<u16>> {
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

/// [`crate::bits::pack_bytes`] with NEON: packs 128 bytes into two 64-bit
/// words per step with `vshlq_u8` and three stages of `vpaddq_u8`.
pub fn pack_bytes(bytes: &[u8]) -> Option<Vec<u64>> {
    use std::sync::atomic::{AtomicBool, Ordering};
    let len = bytes.len().div_ceil(64);
    let bad = AtomicBool::new(false);
    let words = crate::par::collect(len, crate::par::chunk_len(len, 1 << 12, 2), |range, out| {
        let src = &bytes[range.start * 64..bytes.len().min(range.end * 64)];
        let pairs = src.len() / 128;
        // SAFETY: NEON is part of the AArch64 baseline. The loop reads
        // `128 * pairs <= src.len()` bytes from `src`.
        let mut bad_max = unsafe {
            let shifts = vld1q_s8([0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7].as_ptr());
            let mut bad0 = vdupq_n_u8(0);
            let mut bad1 = vdupq_n_u8(0);
            let mut sp = src.as_ptr();
            for _ in 0..pairs {
                let v0 = vld1q_u8(sp);
                let v1 = vld1q_u8(sp.add(16));
                let v2 = vld1q_u8(sp.add(32));
                let v3 = vld1q_u8(sp.add(48));
                let v4 = vld1q_u8(sp.add(64));
                let v5 = vld1q_u8(sp.add(80));
                let v6 = vld1q_u8(sp.add(96));
                let v7 = vld1q_u8(sp.add(112));
                sp = sp.add(128);

                bad0 = vorrq_u8(bad0, vorrq_u8(vorrq_u8(v0, v1), vorrq_u8(v2, v3)));
                bad1 = vorrq_u8(bad1, vorrq_u8(vorrq_u8(v4, v5), vorrq_u8(v6, v7)));

                let s0 = vshlq_u8(v0, shifts);
                let s1 = vshlq_u8(v1, shifts);
                let s2 = vshlq_u8(v2, shifts);
                let s3 = vshlq_u8(v3, shifts);
                let s4 = vshlq_u8(v4, shifts);
                let s5 = vshlq_u8(v5, shifts);
                let s6 = vshlq_u8(v6, shifts);
                let s7 = vshlq_u8(v7, shifts);

                let p01 = vpaddq_u8(s0, s1);
                let p23 = vpaddq_u8(s2, s3);
                let p45 = vpaddq_u8(s4, s5);
                let p67 = vpaddq_u8(s6, s7);

                let q03 = vpaddq_u8(p01, p23);
                let q47 = vpaddq_u8(p45, p67);

                let packed = vreinterpretq_u64_u8(vpaddq_u8(q03, q47));
                out.push(vgetq_lane_u64::<0>(packed));
                out.push(vgetq_lane_u64::<1>(packed));
            }
            vmaxvq_u8(vorrq_u8(bad0, bad1))
        };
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
                    for r in 0..4 {
                        let dst_row = &mut x_tile[r * k_pad..][..k];
                        for i in 0..c_in {
                            let src =
                                &input[(g * c_in + i) * remaining + (rem + r) * radix..][..radix];
                            for (d, &x) in dst_row[i * radix..][..radix].iter_mut().zip(src) {
                                *d = x as i16;
                            }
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
                        for (d, &x) in dst_row[i * radix..][..radix].iter_mut().zip(src) {
                            *d = x as i16;
                        }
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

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
    unsafe {
        while word + 2 <= len {
            let vectors = ((len - word) / 2).min(31);
            let mut bytes = [[vdupq_n_u8(0); S]; R];
            for _ in 0..vectors {
                let x: [uint64x2_t; S] = std::array::from_fn(|s| vld1q_u64(sources[s].add(word)));
                for r in 0..R {
                    let a = vld1q_u64(inactive[r].add(word));
                    let n = vld1q_u64(negative[r].add(word));
                    for s in 0..S {
                        let signed = vbcaxq_u64(n, x[s], a);
                        bytes[r][s] = vaddq_u8(bytes[r][s], vcntq_u8(vreinterpretq_u8_u64(signed)));
                    }
                }
                word += 2;
            }
            for r in 0..R {
                for s in 0..S {
                    counts[r][s] += u64::from(vaddlvq_u8(bytes[r][s]));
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

/// The same grid with `AND`, `BIC`-free `EOR`: for CPUs without SHA3.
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
    unsafe {
        while word + 2 <= len {
            let vectors = ((len - word) / 2).min(31);
            let mut bytes = [[vdupq_n_u8(0); S]; R];
            for _ in 0..vectors {
                let x: [uint64x2_t; S] = std::array::from_fn(|s| vld1q_u64(sources[s].add(word)));
                for r in 0..R {
                    let a = vld1q_u64(inactive[r].add(word));
                    let n = vld1q_u64(negative[r].add(word));
                    for s in 0..S {
                        let signed = veorq_u64(vbicq_u64(x[s], a), n);
                        bytes[r][s] = vaddq_u8(bytes[r][s], vcntq_u8(vreinterpretq_u8_u64(signed)));
                    }
                }
                word += 2;
            }
            for r in 0..R {
                for s in 0..S {
                    counts[r][s] += u64::from(vaddlvq_u8(bytes[r][s]));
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
    let words = planes.words;
    assert!(words > 0 && source.len() % words == 0);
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

/// See [`crate::reference::xor_gram`].
pub fn xor_gram(blocks: &[&[u64]]) -> Vec<u64> {
    let k = blocks.len();
    let mut gram = vec![0u64; k * k];
    for u in 0..k {
        let mut v = u;
        while v < k {
            let partners: [&[u64]; 4] = std::array::from_fn(|j| blocks[(v + j).min(k - 1)]);
            let d = xor_popcount_four(blocks[u], partners);
            for j in 0..4.min(k - v) {
                gram[u * k + v + j] = d[j];
                gram[(v + j) * k + u] = d[j];
            }
            v += 4;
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
        let r: [uint8x8_t; 8] = std::array::from_fn(|i| vreinterpret_u8_u64(vdup_n_u64(rows[i])));
        let mut a = [vdup_n_u8(0); 8];
        for p in 0..4 {
            let z = vtrn_u8(r[2 * p], r[2 * p + 1]);
            a[2 * p] = z.0;
            a[2 * p + 1] = z.1;
        }
        let mut b = [vdup_n_u16(0); 8];
        for base in [0, 4] {
            for j in 0..2 {
                let z = vtrn_u16(
                    vreinterpret_u16_u8(a[base + j]),
                    vreinterpret_u16_u8(a[base + j + 2]),
                );
                b[base + j] = z.0;
                b[base + j + 2] = z.1;
            }
        }
        let mut cols = [vdup_n_u64(0); 8];
        for j in 0..4 {
            let z = vtrn_u32(vreinterpret_u32_u16(b[j]), vreinterpret_u32_u16(b[j + 4]));
            cols[j] = vreinterpret_u64_u32(z.0);
            cols[j + 4] = vreinterpret_u64_u32(z.1);
        }
        let mut out = [0u8; 64];
        for j in 0..4 {
            let masks = bit_transpose(vcombine_u64(cols[2 * j], cols[2 * j + 1]));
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
    assert!(count > 0 && n % count == 0);
    let tail = n / count;
    assert!(tail % 64 == 0, "materialize needs whole-word blocks");
    assert!(words.len() * 64 >= n);
    let tail_words = tail / 64;
    let groups = count.div_ceil(8);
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
    if tail % 16 != 0 {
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

//! AArch64 NEON kernels for the integer hot loops.
//!
//! Ported from the Aerie FastBool engine (`simd_projection.rs` and
//! `simd_hamming.rs`). Byte-lane popcount accumulators are flushed every 31
//! vectors, so a lane never exceeds `31 * 8 = 248`.
use crate::planes::TernaryPlanes;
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

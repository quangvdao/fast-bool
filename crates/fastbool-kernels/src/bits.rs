//! Bit packing and 8x8 bit transposes, in portable Rust.
//!
//! These run on every backend: the multiply-and-shift packing and the
//! delta-swap transpose are already branch free and fast on AArch64.
use crate::par;
use std::sync::atomic::{AtomicBool, Ordering};

/// Pack a byte-per-bit source into words: bit `i` of the result is byte
/// `i`. Returns `None` when a byte is not 0 or 1.
///
/// Eight bytes `b_0..b_7` in `{0, 1}` read as a little-endian `u64` x have
/// `(x * 0x0102_0408_1020_4080) >> 56 = sum_i b_i 2^i`: the product term
/// of byte `i` and constant byte `7 - i` lands at bit `56 + i`, and no two
/// terms share a position, so nothing carries into the top byte.
pub fn pack_bytes(bytes: &[u8]) -> Option<Vec<u64>> {
    const MAGIC: u64 = 0x0102_0408_1020_4080;
    const HIGH: u64 = 0xFEFE_FEFE_FEFE_FEFE;
    let len = bytes.len().div_ceil(64);
    let bad = AtomicBool::new(false);
    let words = par::collect(len, par::chunk_len(len, 1 << 12, 1), |range, words| {
        let src = &bytes[range.start * 64..bytes.len().min(range.end * 64)];
        let (chunks, rest) = src.as_chunks::<64>();
        let mut high = 0u64;
        for chunk in chunks {
            let mut word = 0u64;
            for (k, eight) in chunk.as_chunks::<8>().0.iter().enumerate() {
                let x = u64::from_le_bytes(*eight);
                high |= x & HIGH;
                word |= (x.wrapping_mul(MAGIC) >> 56) << (8 * k);
            }
            words.push(word);
        }
        if !rest.is_empty() {
            let mut word = 0u64;
            for (i, &b) in rest.iter().enumerate() {
                high |= u64::from(b & 0xFE);
                word |= u64::from(b & 1) << i;
            }
            words.push(word);
        }
        if high != 0 {
            bad.store(true, Ordering::Relaxed);
        }
    });
    (!bad.into_inner()).then_some(words)
}

/// Transpose an 8x8 bit matrix: bit `j` of byte `i` moves to bit `i` of
/// byte `j`. Three delta swaps exchange off-diagonal 1-, 2- and 4-bit
/// blocks.
#[inline(always)]
pub fn transpose8(mut x: u64) -> u64 {
    for (shift, mask) in [
        (7, 0x00aa_00aa_00aa_00aa_u64),
        (14, 0x0000_cccc_0000_cccc),
        (28, 0x0000_0000_f0f0_f0f0),
    ] {
        let swap = (x ^ (x >> shift)) & mask;
        x ^= swap ^ (swap << shift);
    }
    x
}

/// The eight bit planes of 64 bytes: bit `a` of `planes[k]` is bit `k` of
/// `bytes[a]`.
#[inline]
pub fn bit_planes64(bytes: &[u8]) -> [u64; 8] {
    assert_eq!(bytes.len(), 64);
    let mut planes = [0u64; 8];
    for (m, eight) in bytes.as_chunks::<8>().0.iter().enumerate() {
        let t = transpose8(u64::from_le_bytes(*eight));
        for (k, plane) in planes.iter_mut().enumerate() {
            *plane |= ((t >> (8 * k)) & 0xFF) << (8 * m);
        }
    }
    planes
}

/// Bytes of block words that one pass of [`xor_gram`] keeps hot: every
/// block over one range of words, small enough for a per-core L2 cache.
#[cfg(not(target_arch = "x86_64"))]
const GRAM_CHUNK_BYTES: usize = 1 << 20;

/// See [`crate::reference::xor_gram`].
///
/// The loops read each block once. The outer loop splits the words into
/// ranges whose slices, over all blocks, fit in L2. Within a range, tiles
/// of four blocks by four blocks on or above the diagonal share each load
/// across four distances, and the compiler vectorizes the word loop of a
/// tile. The lower triangle is copied from the upper one at the end.
/// Multi-strip 4x4 Hamming distance over up to 256 strips of 31 16-byte
/// vectors. Accumulates bytes in SIMD registers (`eor` + `cnt` + `add`) and
/// widens into `[u16; 16]` (`uaddw.8h`) once per 31 vectors.
#[inline(never)]
#[cfg(not(target_arch = "x86_64"))]
fn xor_gram_strips_4x4(
    a: &[[[[u8; 16]; 31]; 4]],
    c: &[[[[u8; 16]; 31]; 4]],
    last_steps: usize,
) -> [[u64; 4]; 4] {
    let n = a.len().min(c.len());
    debug_assert!(n <= 128);
    let mut tot = [[[0u16; 8]; 4]; 4];
    for st in 0..n {
        let steps = if st + 1 == n { last_steps.min(31) } else { 31 };
        let mut acc = [[[0u8; 16]; 4]; 4];
        for s in 0..steps {
            for i in 0..4 {
                let av = a[st][i][s];
                for j in 0..4 {
                    let cv = c[st][j][s];
                    let out = &mut acc[i][j];
                    for lane in 0..16 {
                        out[lane] += (av[lane] ^ cv[lane]).count_ones() as u8;
                    }
                }
            }
        }
        for i in 0..4 {
            for j in 0..4 {
                for lane in 0..8 {
                    tot[i][j][lane] +=
                        u16::from(acc[i][j][2 * lane]) + u16::from(acc[i][j][2 * lane + 1]);
                }
            }
        }
    }
    let mut d = [[0u64; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            d[i][j] = tot[i][j].iter().map(|&v| u64::from(v)).sum();
        }
    }
    d
}

/// See [`crate::reference::xor_gram`].
#[cfg(not(target_arch = "x86_64"))]
pub fn xor_gram(blocks: &[&[u64]]) -> Vec<u64> {
    let k = blocks.len();
    let mut gram = vec![0u64; k * k];
    let Some(first) = blocks.first() else {
        return gram;
    };
    let words = first.len();
    assert!(blocks.iter().all(|b| b.len() == words), "blocks must have equal length");
    let pairs = words / 2;
    let strips = pairs.div_ceil(31);
    let quads = k.div_ceil(4);
    // Keep packed quads inside GRAM_CHUNK_BYTES and at most 256 strips so u16 never overflows.
    let strip_chunk = (GRAM_CHUNK_BYTES / (quads.max(1) * 4 * 31 * 16))
        .clamp(1, 128)
        .min(strips.max(1));
    let mut packed = vec![[[[0u8; 16]; 31]; 4]; quads * strip_chunk];
    let mut st0 = 0;
    while st0 < strips {
        let st_len = strip_chunk.min(strips - st0);
        let last_steps = (pairs - (st0 + st_len - 1) * 31).min(31);
        for q in 0..quads {
            for ds in 0..st_len {
                let st = st0 + ds;
                let p0 = st * 31;
                let steps = (pairs - p0).min(31);
                let tile = &mut packed[q * st_len + ds];
                for i in 0..4 {
                    let row = blocks[(4 * q + i).min(k - 1)];
                    for step in 0..steps {
                        let w = 2 * (p0 + step);
                        tile[i][step][..8].copy_from_slice(&row[w].to_le_bytes());
                        tile[i][step][8..].copy_from_slice(&row[w + 1].to_le_bytes());
                    }
                }
            }
        }
        for qa in 0..quads {
            for qb in qa..quads {
                let d = xor_gram_strips_4x4(
                    &packed[qa * st_len..(qa + 1) * st_len],
                    &packed[qb * st_len..(qb + 1) * st_len],
                    last_steps,
                );
                for i in 0..4 {
                    for j in 0..4 {
                        let (u, v) = (4 * qa + i, 4 * qb + j);
                        if u < v && v < k {
                            gram[u * k + v] += d[i][j];
                        }
                    }
                }
            }
        }
        st0 += st_len;
    }
    if words % 2 == 1 {
        let tw = words - 1;
        for u in 0..k {
            let xu = blocks[u][tw];
            for v in u + 1..k {
                gram[u * k + v] += u64::from((xu ^ blocks[v][tw]).count_ones());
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

/// Byte patterns of eight words: bit `u` of `out[p]` is bit `p` of
/// `rows[u]`.
#[inline]
pub fn byte_columns(rows: &[u64; 8]) -> [u8; 64] {
    let mut out = [0u8; 64];
    for k in 0..8 {
        let mut x = 0u64;
        for (u, &row) in rows.iter().enumerate() {
            x |= ((row >> (8 * k)) & 0xFF) << (8 * u);
        }
        out[8 * k..8 * k + 8].copy_from_slice(&transpose8(x).to_le_bytes());
    }
    out
}

/// Gather 8-bit patterns from a byte-per-bit source of length `n`, split
/// into 8 slices of `n / 8`: bit `u` of `out[t]` is `bytes[u * n / 8 + t]`.
/// Returns `None` if a byte is not 0 or 1. `n` must be a multiple of 64.
pub fn gather_patterns(bytes: &[u8]) -> Option<Vec<u8>> {
    assert!(bytes.len().is_multiple_of(64), "input length must be a multiple of 64");
    let tail = bytes.len() / 8;
    let mut out = vec![0u8; tail];
    let bad = par::chunks_mut(
        &mut out,
        par::chunk_len(tail, 1 << 14, 8),
        || 0u64,
        |start, out| {
            let lane = |slice: usize, t: usize| {
                let at = slice * tail + t;
                u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap())
            };
            let mut bad = 0u64;
            for (i, chunk) in out.as_chunks_mut::<8>().0.iter_mut().enumerate() {
                let t = start + 8 * i;
                let mut acc = 0u64;
                for u in 0..8 {
                    let x = lane(u, t);
                    bad |= x;
                    // Bytes are 0 or 1, so shifts by at most 7 stay inside each byte.
                    acc |= x << u;
                }
                chunk.copy_from_slice(&acc.to_le_bytes());
            }
            bad
        },
        |a, b| a | b,
    );
    (bad & 0xFEFE_FEFE_FEFE_FEFE == 0).then_some(out)
}

/// [`gather_patterns`] over the top four address bits: bit `u` of
/// `out[t]` is `bytes[u * n / 16 + t]`, for `u < 16`. `n` must be a
/// multiple of 128.
pub fn gather_patterns16(bytes: &[u8]) -> Option<Vec<u16>> {
    assert!(bytes.len().is_multiple_of(128), "input length must be a multiple of 128");
    let tail = bytes.len() / 16;
    let mut out = vec![0u16; tail];
    let bad = par::chunks_mut(
        &mut out,
        par::chunk_len(tail, 1 << 14, 8),
        || 0,
        |start, out| gather16_range(bytes, tail, start, out),
        |a, b| a | b,
    );
    (bad & 0xFEFE_FEFE_FEFE_FEFE == 0).then_some(out)
}

/// The patterns `start..start + out.len()` of [`gather_patterns16`], and
/// the OR of the bytes read. A plain function rather than a closure, so
/// that the compiler keeps `bytes` in registers.
fn gather16_range(bytes: &[u8], tail: usize, start: usize, out: &mut [u16]) -> u64 {
    let lane = |slice: usize, t: usize| {
        let at = slice * tail + t;
        u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap())
    };
    let mut bad = 0u64;
    for (t, chunk) in out.as_chunks_mut::<8>().0.iter_mut().enumerate() {
        let t = start + 8 * t;
        let (mut lo, mut hi) = (0u64, 0u64);
        for u in 0..8 {
            let (x, y) = (lane(u, t), lane(u + 8, t));
            bad |= x | y;
            lo |= x << u;
            hi |= y << u;
        }
        for (k, p) in chunk.iter_mut().enumerate() {
            *p = u16::from((lo >> (8 * k)) as u8) | (u16::from((hi >> (8 * k)) as u8) << 8);
        }
    }
    bad
}

/// [`gather_patterns16`] from packed bits. `n / 16` must be a multiple of 64.
pub fn gather_patterns16_packed(words: &[u64], n: usize) -> Vec<u16> {
    let tail_words = n / 16 / 64;
    let mut out = vec![0u16; n / 16];
    par::chunks_mut(
        &mut out,
        par::chunk_len(n / 16, 1 << 14, 64),
        || (),
        |start, out| {
            for (j, out) in out.as_chunks_mut::<64>().0.iter_mut().enumerate() {
                let wi = start / 64 + j;
                let low: [u64; 8] = std::array::from_fn(|u| words[u * tail_words + wi]);
                let high: [u64; 8] = std::array::from_fn(|u| words[(u + 8) * tail_words + wi]);
                let (low, high) = (byte_columns(&low), byte_columns(&high));
                for (k, p) in out.iter_mut().enumerate() {
                    *p = u16::from(low[k]) | (u16::from(high[k]) << 8);
                }
            }
        },
        |(), ()| (),
    );
    out
}

/// [`gather_patterns`] from packed bits: bit `u` of `out[t]` is bit
/// `u * n / 8 + t` of `words`. `n / 8` must be a multiple of 64.
pub fn gather_patterns_packed(words: &[u64], n: usize) -> Vec<u8> {
    let tail_words = n / 8 / 64;
    let mut out = vec![0u8; n / 8];
    for wi in 0..tail_words {
        let rows: [u64; 8] = std::array::from_fn(|u| words[u * tail_words + wi]);
        out[wi * 64..][..64].copy_from_slice(&byte_columns(&rows));
    }
    out
}

/// Count pairwise distances in native words on x86.
#[cfg(target_arch = "x86_64")]
pub fn xor_gram(blocks: &[&[u64]]) -> Vec<u64> {
    #[cfg(not(target_feature = "popcnt"))]
    {
        xor_gram_words(blocks, |a, b| count_xor_words::<false>(a, b, &[]))
    }
    #[cfg(target_feature = "popcnt")]
    {
        xor_gram_words(blocks, |a, b| {
            a.iter().zip(b).map(|(&x, &y)| u64::from((x ^ y).count_ones())).sum()
        })
    }
}

/// A carry-save adder adds three one-bit digits at each bit position.
#[cfg(all(target_arch = "x86_64", not(target_feature = "popcnt")))]
#[inline(always)]
fn carry(low: &mut u64, a: u64, b: u64) -> u64 {
    let ab = a ^ b;
    let high = (a & b) | (*low & ab);
    *low ^= ab;
    high
}

/// Sum word popcounts on CPUs without a compile-time POPCNT guarantee.
/// Four binary counters run side by side. For every sixteen input words
/// per counter, only the carry out of the eights plane needs a popcount.
#[cfg(all(target_arch = "x86_64", not(target_feature = "popcnt")))]
pub(crate) fn count_xor_words<const MASKED: bool>(x: &[u64], y: &[u64], inactive: &[u64]) -> u64 {
    assert_eq!(x.len(), y.len());
    assert!(!MASKED || inactive.len() == x.len());
    let (blocks, tail) = x.as_chunks::<64>();
    let (rhs, rhs_tail) = y.as_chunks::<64>();
    let masks = inactive.as_chunks::<64>().0;
    let mut planes = [[0u64; 4]; 4];
    let mut sixteens = [0u64; 4];
    for (block, (x, y)) in blocks.iter().zip(rhs).enumerate() {
        let mask = if MASKED { &masks[block] } else { x };
        for lane in 0..4 {
            let word = |k: usize| {
                let i = 4 * k + lane;
                (if MASKED { x[i] & !mask[i] } else { x[i] }) ^ y[i]
            };
            let mut eights = [0; 2];
            for (half, eight) in eights.iter_mut().enumerate() {
                let k = half * 8;
                let t0 = carry(&mut planes[0][lane], word(k), word(k + 1));
                let t1 = carry(&mut planes[0][lane], word(k + 2), word(k + 3));
                let f0 = carry(&mut planes[1][lane], t0, t1);
                let t2 = carry(&mut planes[0][lane], word(k + 4), word(k + 5));
                let t3 = carry(&mut planes[0][lane], word(k + 6), word(k + 7));
                let f1 = carry(&mut planes[1][lane], t2, t3);
                *eight = carry(&mut planes[2][lane], f0, f1);
            }
            sixteens[lane] += u64::from(carry(&mut planes[3][lane], eights[0], eights[1]).count_ones());
        }
    }
    let mut count = 16 * sixteens.iter().sum::<u64>();
    for (i, plane) in planes.iter().enumerate() {
        count += plane.iter().map(|w| u64::from(w.count_ones())).sum::<u64>() << i;
    }
    for (i, (&x, &y)) in tail.iter().zip(rhs_tail).enumerate() {
        let v = if MASKED { x & !inactive[blocks.len() * 64 + i] } else { x };
        count += u64::from((v ^ y).count_ones());
    }
    count
}

#[cfg(target_arch = "x86_64")]
pub(crate) fn xor_gram_words(
    blocks: &[&[u64]],
    distance: impl Fn(&[u64], &[u64]) -> u64,
) -> Vec<u64> {
    let k = blocks.len();
    let words = blocks.first().map_or(0, |b| b.len());
    assert!(blocks.iter().all(|b| b.len() == words), "blocks must have equal length");
    let mut gram = vec![0; k * k];
    let chunk = ((768 << 10) / 8 / k.max(1)).max(1);
    for start in (0..words).step_by(chunk) {
        let end = (start + chunk).min(words);
        for (u, &row) in blocks.iter().enumerate() {
            for v in u + 1..k {
                gram[u * k + v] += distance(&row[start..end], &blocks[v][start..end]);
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

#[cfg(test)]
mod tests {
    #[test]
    fn patterns_from_bytes_and_words_agree() {
        let n = 4096;
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let bytes: Vec<u8> = (0..n)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state & 1) as u8
            })
            .collect();
        let patterns = super::gather_patterns(&bytes).unwrap();
        for (t, &p) in patterns.iter().enumerate() {
            for u in 0..8 {
                assert_eq!((p >> u) & 1, bytes[u * n / 8 + t]);
            }
        }
        let words = super::pack_bytes(&bytes).unwrap();
        assert_eq!(super::gather_patterns_packed(&words, n), patterns);
        let wide = super::gather_patterns16(&bytes).unwrap();
        for (t, &p) in wide.iter().enumerate() {
            for u in 0..16 {
                assert_eq!(((p >> u) & 1) as u8, bytes[u * n / 16 + t]);
            }
        }
        assert_eq!(super::gather_patterns16_packed(&words, n), wide);
        let mut bad = bytes.clone();
        bad[3000] = 2;
        assert!(super::gather_patterns(&bad).is_none());
        assert!(super::gather_patterns16(&bad).is_none());
    }

    use super::*;

    fn bytes(len: usize, seed: u64) -> Vec<u8> {
        let mut s = seed | 1;
        (0..len)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 11) as u8
            })
            .collect()
    }

    #[test]
    fn packing_matches_bit_loop_and_rejects_non_bits() {
        for len in [0, 1, 7, 8, 63, 64, 65, 200, 4096] {
            let bits: Vec<u8> = bytes(len, len as u64 + 3).iter().map(|b| b & 1).collect();
            let words = pack_bytes(&bits).unwrap();
            assert_eq!(words.len(), len.div_ceil(64));
            for (i, &b) in bits.iter().enumerate() {
                assert_eq!((words[i / 64] >> (i % 64)) & 1, u64::from(b));
            }
            for pos in [0, len / 2, len.saturating_sub(1)] {
                if len == 0 {
                    continue;
                }
                let mut bad = bits.clone();
                for value in [2u8, 3, 128, 255] {
                    bad[pos] = value;
                    assert!(pack_bytes(&bad).is_none());
                }
            }
        }
    }

    #[test]
    fn transposes_match_bit_loops() {
        let data = bytes(64, 9);
        let planes = bit_planes64(&data);
        for (a, &byte) in data.iter().enumerate() {
            for k in 0..8 {
                assert_eq!((planes[k] >> a) & 1, u64::from((byte >> k) & 1));
            }
        }
        let rows: [u64; 8] = std::array::from_fn(|u| {
            u64::from_le_bytes(data[8 * u..8 * u + 8].try_into().unwrap())
        });
        let cols = byte_columns(&rows);
        for p in 0..64 {
            for u in 0..8 {
                assert_eq!(u64::from((cols[p] >> u) & 1), (rows[u] >> p) & 1);
            }
        }
    }
}

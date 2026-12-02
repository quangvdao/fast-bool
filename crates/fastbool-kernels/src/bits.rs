//! Bit packing and 8x8 bit transposes, in portable Rust.
//!
//! These run on every backend: the multiply-and-shift packing and the
//! delta-swap transpose are already branch free and fast on AArch64.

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
    let mut words = Vec::with_capacity(bytes.len().div_ceil(64));
    let mut chunks = bytes.chunks_exact(64);
    for chunk in &mut chunks {
        let mut word = 0u64;
        let mut bad = 0u64;
        for (k, eight) in chunk.chunks_exact(8).enumerate() {
            let x = u64::from_le_bytes(eight.try_into().expect("eight bytes"));
            bad |= x & HIGH;
            word |= (x.wrapping_mul(MAGIC) >> 56) << (8 * k);
        }
        if bad != 0 {
            return None;
        }
        words.push(word);
    }
    let rest = chunks.remainder();
    if !rest.is_empty() {
        let mut word = 0u64;
        for (i, &b) in rest.iter().enumerate() {
            if b > 1 {
                return None;
            }
            word |= u64::from(b) << i;
        }
        words.push(word);
    }
    Some(words)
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
    for (m, eight) in bytes.chunks_exact(8).enumerate() {
        let t = transpose8(u64::from_le_bytes(eight.try_into().expect("eight bytes")));
        for (k, plane) in planes.iter_mut().enumerate() {
            *plane |= ((t >> (8 * k)) & 0xFF) << (8 * m);
        }
    }
    planes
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

#[cfg(test)]
mod tests {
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

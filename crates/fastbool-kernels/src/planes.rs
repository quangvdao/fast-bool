//! Ternary rows as bit planes, and the selector-byte encoding they come
//! from.
//!
//! A selector byte encodes four ternary coefficients: coefficient `j` is
//! `bit(2j) - bit(2j + 1)`. A core with `c_out` outputs stores one byte per
//! block of four outputs, laid out `[group][block][input][address]`.
use crate::bits::bit_planes64;

/// Coefficient `j` (`0..4`) of a selector byte.
#[inline(always)]
pub fn selector_coefficient(byte: u8, j: usize) -> i8 {
    ((byte >> (2 * j)) & 1) as i8 - ((byte >> (2 * j + 1)) & 1) as i8
}

/// Expand selector bytes into `i8` coefficients laid out
/// `[group][output][input][address]`.
pub fn selectors_to_coeffs(
    bytes: &[u8],
    groups: usize,
    c_out: usize,
    c_in: usize,
    radix: usize,
) -> Vec<i8> {
    let blocks = c_out.div_ceil(4);
    assert_eq!(bytes.len(), groups * blocks * c_in * radix);
    let mut coeffs = vec![0i8; groups * c_out * c_in * radix];
    for g in 0..groups {
        for o in 0..c_out {
            let (block, j) = (o / 4, o % 4);
            let src = &bytes[(g * blocks + block) * c_in * radix..][..c_in * radix];
            let dst = &mut coeffs[(g * c_out + o) * c_in * radix..][..c_in * radix];
            for (c, &b) in dst.iter_mut().zip(src) {
                *c = selector_coefficient(b, j);
            }
        }
    }
    coeffs
}

/// Rows of ternary coefficients over `radix` addresses (a multiple of 64),
/// as bit planes.
///
/// For a source word `x`, `popcount((x & !inactive) ^ negative)` counts the
/// `+1` entries hit by `x` plus the `-1` entries missed by `x`, so
/// subtracting `negative_counts` gives the signed sum.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TernaryPlanes {
    /// Number of rows.
    pub rows: usize,
    /// Words per row, `radix / 64`.
    pub words: usize,
    /// `!(coefficient != 0)`, row-major.
    pub inactive: Vec<u64>,
    /// `coefficient == -1`, row-major.
    pub negative: Vec<u64>,
    /// Number of `-1` entries per row.
    pub negative_counts: Vec<u64>,
}

impl TernaryPlanes {
    /// Planes of `coeffs` (`rows * radix` entries in `{-1, 0, 1}`).
    pub fn from_coeffs(coeffs: &[i8], radix: usize) -> Self {
        assert!(radix > 0 && radix % 64 == 0 && coeffs.len() % radix == 0);
        let rows = coeffs.len() / radix;
        let words = radix / 64;
        let mut inactive = vec![!0u64; rows * words];
        let mut negative = vec![0u64; rows * words];
        for (i, &c) in coeffs.iter().enumerate() {
            let (row, a) = (i / radix, i % radix);
            let w = row * words + a / 64;
            match c {
                1 => inactive[w] &= !(1 << (a % 64)),
                -1 => {
                    inactive[w] &= !(1 << (a % 64));
                    negative[w] |= 1 << (a % 64);
                }
                0 => {}
                _ => panic!("coefficient {c} is not ternary"),
            }
        }
        Self::finish(rows, words, inactive, negative)
    }

    /// Planes of a first core (one input channel) straight from its
    /// selector bytes, without forming `i8` coefficients. Rows are
    /// `[group][output]`.
    pub fn from_selectors(bytes: &[u8], groups: usize, c_out: usize, radix: usize) -> Self {
        assert!(radix > 0 && radix % 64 == 0);
        let blocks = c_out.div_ceil(4);
        assert_eq!(bytes.len(), groups * blocks * radix);
        let rows = groups * c_out;
        let words = radix / 64;
        let mut inactive = vec![0u64; rows * words];
        let mut negative = vec![0u64; rows * words];
        for g in 0..groups {
            for block in 0..blocks {
                let src = &bytes[(g * blocks + block) * radix..][..radix];
                let lanes = (c_out - 4 * block).min(4);
                for (w, chunk) in src.chunks_exact(64).enumerate() {
                    let p = bit_planes64(chunk);
                    for j in 0..lanes {
                        let row = g * c_out + 4 * block + j;
                        let (plus, minus) = (p[2 * j], p[2 * j + 1]);
                        inactive[row * words + w] = !(plus ^ minus);
                        negative[row * words + w] = minus & !plus;
                    }
                }
            }
        }
        Self::finish(rows, words, inactive, negative)
    }

    fn finish(rows: usize, words: usize, inactive: Vec<u64>, negative: Vec<u64>) -> Self {
        let negative_counts = negative
            .chunks(words)
            .map(|row| row.iter().map(|w| u64::from(w.count_ones())).sum())
            .collect();
        Self {
            rows,
            words,
            inactive,
            negative,
            negative_counts,
        }
    }

    /// The `+1` plane, `!inactive & !negative`.
    pub fn positive(&self) -> Vec<u64> {
        self.inactive
            .iter()
            .zip(&self.negative)
            .map(|(&i, &n)| !i & !n)
            .collect()
    }
}

/// Bytes of plane words that one pass of [`first_layer_planes`] keeps hot:
/// both planes of every row over one range of words. 768 KiB fits the
/// per-core L2 cache of current x86 server cores.
const PLANE_CHUNK_BYTES: usize = 768 << 10;

/// First layer from planes, portable: `out[row * blocks + b]` is row `row`
/// dotted with source block `b` (`blocks = source.len() / words`).
///
/// The loops read the source once. The outer loop splits the words of a
/// row into ranges whose planes, over all rows, fit in L2. Within a range,
/// tiles of four rows by four source blocks share each load of a source
/// word across four rows and each load of a plane word across four blocks,
/// and the compiler vectorizes the word loop of a tile.
pub fn first_layer_planes(planes: &TernaryPlanes, source: &[u64], out: &mut [i64]) {
    let words = planes.words;
    assert!(words > 0 && source.len() % words == 0);
    let blocks = source.len() / words;
    let rows = planes.rows;
    assert_eq!(out.len(), rows * blocks);
    for (row, out) in out.chunks_mut(blocks.max(1)).enumerate() {
        out.fill(-(planes.negative_counts[row] as i64));
    }
    let chunk = (PLANE_CHUNK_BYTES / (16 * rows.max(1)) / 8 * 8).clamp(8, words.max(8));
    for first in (0..words).step_by(chunk) {
        let len = chunk.min(words - first);
        let range = Range { first, len };
        let mut b = 0;
        while b < blocks {
            let s = if b + 4 <= blocks { 4 } else { 1 };
            let mut row = 0;
            while row < rows {
                let r = if row + 4 <= rows { 4 } else { 1 };
                match (r, s) {
                    (4, 4) => tile::<4, 4>(planes, source, blocks, row, b, range, out),
                    (4, 1) => tile::<4, 1>(planes, source, blocks, row, b, range, out),
                    (1, 4) => tile::<1, 4>(planes, source, blocks, row, b, range, out),
                    _ => tile::<1, 1>(planes, source, blocks, row, b, range, out),
                }
                row += r;
            }
            b += s;
        }
    }
}

/// A range of words within each row and block.
#[derive(Clone, Copy)]
struct Range {
    first: usize,
    len: usize,
}

/// Add the counts of rows `row..row + R` against blocks `b..b + S` over
/// the words in `range` to `out`.
#[inline(always)]
fn tile<const R: usize, const S: usize>(
    planes: &TernaryPlanes,
    source: &[u64],
    blocks: usize,
    row: usize,
    b: usize,
    range: Range,
    out: &mut [i64],
) {
    let (words, len) = (planes.words, range.len);
    let x: [&[u64]; S] = std::array::from_fn(|s| &source[(b + s) * words + range.first..][..len]);
    let inactive: [&[u64]; R] =
        std::array::from_fn(|r| &planes.inactive[(row + r) * words + range.first..][..len]);
    let negative: [&[u64]; R] =
        std::array::from_fn(|r| &planes.negative[(row + r) * words + range.first..][..len]);
    let mut counts = [[0u64; S]; R];
    for k in 0..len {
        for r in 0..R {
            let (a, n) = (inactive[r][k], negative[r][k]);
            for s in 0..S {
                counts[r][s] += u64::from(((x[s][k] & !a) ^ n).count_ones());
            }
        }
    }
    for r in 0..R {
        for s in 0..S {
            out[(row + r) * blocks + b + s] += counts[r][s] as i64;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selector_planes_match_coefficient_planes() {
        let (groups, c_out, radix) = (3usize, 7usize, 128usize);
        let blocks = c_out.div_ceil(4);
        let bytes: Vec<u8> = (0..groups * blocks * radix)
            .map(|i| (i as u32).wrapping_mul(2_654_435_761).rotate_right(13) as u8)
            .collect();
        let coeffs = selectors_to_coeffs(&bytes, groups, c_out, 1, radix);
        assert_eq!(
            TernaryPlanes::from_selectors(&bytes, groups, c_out, radix),
            TernaryPlanes::from_coeffs(&coeffs, radix)
        );
    }
}

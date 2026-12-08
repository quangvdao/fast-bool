//! Ternary rows as bit planes, and the selector-byte encoding they come
//! from.
//!
//! A selector byte encodes four ternary coefficients: coefficient `j` is
//! `bit(2j) - bit(2j + 1)`. A core with `c_out` outputs stores one byte per
//! block of four outputs, laid out `[group][block][input][address]`.
use crate::bits::bit_planes64;

/// Coefficient `j` (`0..4`) of a selector byte.
#[inline(always)]
pub const fn selector_coefficient(byte: u8, j: usize) -> i8 {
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
    /// Check that the public fields agree: `rows` rows of `words` words in
    /// each plane, and one negative count per row. The kernels index the
    /// planes by `rows` and `words` without further checks.
    ///
    /// # Panics
    ///
    /// Panics if they do not.
    pub fn check(&self) {
        let len = self.rows.checked_mul(self.words);
        assert!(
            self.words > 0
                && len == Some(self.inactive.len())
                && len == Some(self.negative.len())
                && self.negative_counts.len() == self.rows,
            "inconsistent ternary planes"
        );
    }

    /// Planes of `coeffs` (`rows * radix` entries in `{-1, 0, 1}`).
    pub fn from_coeffs(coeffs: &[i8], radix: usize) -> Self {
        assert!(radix > 0 && radix.is_multiple_of(64) && coeffs.len().is_multiple_of(radix));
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
        assert!(radix > 0 && radix.is_multiple_of(64));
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
                for (w, chunk) in src.as_chunks::<64>().0.iter().enumerate() {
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

    /// Tight worst-case bound `max_row max(pos_count(row), neg_count(row))` on
    /// `|dot(row, s)|` over all Boolean vectors `s in {0, 1}^{radix}`.
    pub fn max_abs_bound(&self) -> u64 {
        self.check();
        let mut bound = 0u64;
        for row in 0..self.rows {
            let base = row * self.words;
            let pos: u64 = self.inactive[base..base + self.words]
                .iter()
                .zip(&self.negative[base..base + self.words])
                .map(|(&i, &n)| u64::from((!i & !n).count_ones()))
                .sum();
            let neg = self.negative_counts[row];
            bound = bound.max(pos).max(neg);
        }
        bound
    }
}

trait FirstLayerOut: Copy {
    fn init_neg(neg: u64) -> Self;
    fn add_count(&mut self, count: u64);
}

impl FirstLayerOut for i64 {
    #[inline(always)]
    fn init_neg(neg: u64) -> Self {
        -(neg as i64)
    }

    #[inline(always)]
    fn add_count(&mut self, count: u64) {
        *self += count as i64;
    }
}

impl FirstLayerOut for i16 {
    #[inline(always)]
    fn init_neg(neg: u64) -> Self {
        -(neg as i32) as i16
    }

    #[inline(always)]
    fn add_count(&mut self, count: u64) {
        // Every partial sum lies in [-neg_count, +pos_count] ⊆ [-i16::MAX, i16::MAX],
        // while a single chunk increment can exceed i16::MAX (up to 65,534); accumulate in i32.
        *self = (i32::from(*self) + count as i32) as i16;
    }
}

/// Bytes of plane words that one pass of [`first_layer_planes`] keeps hot:
/// both planes of every row over one range of words. 768 KiB fits the
/// per-core L2 cache of current x86 server cores.
#[cfg(not(target_arch = "x86_64"))]
const PLANE_CHUNK_BYTES: usize = 2 << 20;

/// First layer from planes, portable: `out[row * blocks + b]` is row `row`
/// dotted with source block `b` (`blocks = source.len() / words`).
///
/// The loops read the source once. The outer loop splits the words of a
/// row into ranges whose planes, over all rows, fit in L2. Within a range,
/// tiles of four rows by four source blocks share each load of a source
/// word across four rows and each load of a plane word across four blocks,
/// and the compiler vectorizes the word loop of a tile.
#[inline(always)]
#[cfg(not(target_arch = "x86_64"))]
fn pack_strip_u64_to_bytes16(src: &[u64], dst: &mut [[u8; 16]; 31], steps: usize) {
    for step in 0..steps {
        let lo = src[2 * step].to_le_bytes();
        let hi = src[2 * step + 1].to_le_bytes();
        dst[step][..8].copy_from_slice(&lo);
        dst[step][8..].copy_from_slice(&hi);
    }
}

/// Multi-strip 2x8 popcount over up to 256 strips of 31 16-byte vectors.
/// Byte lanes accumulate in SIMD registers (`bcax`/`bic+eor` + `cnt` + `add`)
/// and widen into `[u16; 16]` (`uaddw.8h`) once per 31 vectors, avoiding
/// per-strip scalar reductions.
#[inline(never)]
#[cfg(not(target_arch = "x86_64"))]
fn tile_strips_2x8(
    inact: &[[[[u8; 16]; 31]; 2]],
    neg: &[[[[u8; 16]; 31]; 2]],
    x: &[[[[u8; 16]; 31]; 8]],
    last_steps: usize,
) -> [[u64; 8]; 2] {
    let n = inact.len().min(neg.len()).min(x.len());
    debug_assert!(n <= 128);
    let mut tot = [[[0u16; 8]; 8]; 2];
    for st in 0..n {
        let steps = if st + 1 == n { last_steps.min(31) } else { 31 };
        let mut acc = [[[0u8; 16]; 8]; 2];
        for s in 0..steps {
            for r in 0..2 {
                let av = inact[st][r][s];
                let nv = neg[st][r][s];
                for j in 0..8 {
                    let xv = x[st][j][s];
                    let out = &mut acc[r][j];
                    for lane in 0..16 {
                        out[lane] += ((xv[lane] & !av[lane]) ^ nv[lane]).count_ones() as u8;
                    }
                }
            }
        }
        for r in 0..2 {
            for j in 0..8 {
                for lane in 0..8 {
                    tot[r][j][lane] +=
                        u16::from(acc[r][j][2 * lane]) + u16::from(acc[r][j][2 * lane + 1]);
                }
            }
        }
    }
    let mut counts = [[0u64; 8]; 2];
    for r in 0..2 {
        for j in 0..8 {
            counts[r][j] = tot[r][j].iter().map(|&v| u64::from(v)).sum();
        }
    }
    counts
}

/// First layer from planes, portable: `out[row * blocks + b]` is row `row`
/// dotted with source block `b` (`blocks = source.len() / words`).
#[cfg(not(target_arch = "x86_64"))]
pub fn first_layer_planes(planes: &TernaryPlanes, source: &[u64], out: &mut [i64]) {
    first_layer_planes_impl(planes, source, out);
}

/// [`first_layer_planes`] writing exact `i16` outputs.
///
/// # Panics
///
/// Panics if `planes.max_abs_bound() > i16::MAX as u64`.
#[cfg(not(target_arch = "x86_64"))]
pub fn first_layer_planes_i16(planes: &TernaryPlanes, source: &[u64], out: &mut [i16]) {
    assert!(
        planes.max_abs_bound() <= i16::MAX as u64,
        "first_layer_planes_i16 requires max_abs_bound <= i16::MAX"
    );
    first_layer_planes_impl(planes, source, out);
}

#[cfg(not(target_arch = "x86_64"))]
pub(crate) fn first_layer_planes_i16_checked(
    planes: &TernaryPlanes,
    source: &[u64],
    out: &mut [i16],
) {
    debug_assert!(planes.max_abs_bound() <= i16::MAX as u64);
    first_layer_planes_impl(planes, source, out);
}

#[cfg(not(target_arch = "x86_64"))]
fn first_layer_planes_impl<T: FirstLayerOut>(
    planes: &TernaryPlanes,
    source: &[u64],
    out: &mut [T],
) {
    planes.check();
    let words = planes.words;
    assert!(words > 0 && source.len().is_multiple_of(words));
    let blocks = source.len() / words;
    let rows = planes.rows;
    assert_eq!(out.len(), rows * blocks);
    for (row, out) in out.chunks_mut(blocks.max(1)).enumerate() {
        out.fill(T::init_neg(planes.negative_counts[row]));
    }
    let pairs = words / 2;
    let row_pairs = rows / 2;
    let strips = pairs.div_ceil(31);
    // Keep packed planes inside PLANE_CHUNK_BYTES and at most 256 strips so u16 never overflows.
    let strip_chunk = (PLANE_CHUNK_BYTES / (2 * rows.max(1) * 31 * 16))
        .clamp(1, 128)
        .min(strips.max(1));
    let mut inact_tiles = vec![[[[0u8; 16]; 31]; 2]; row_pairs * strip_chunk];
    let mut neg_tiles = vec![[[[0u8; 16]; 31]; 2]; row_pairs * strip_chunk];
    let mut x_tiles = vec![[[[0u8; 16]; 31]; 8]; strip_chunk];
    let mut st0 = 0;
    while st0 < strips {
        let st_len = strip_chunk.min(strips - st0);
        let last_steps = (pairs - (st0 + st_len - 1) * 31).min(31);
        for rp in 0..row_pairs {
            for ds in 0..st_len {
                let st = st0 + ds;
                let p0 = st * 31;
                let steps = (pairs - p0).min(31);
                let dst_i = &mut inact_tiles[rp * st_len + ds];
                let dst_n = &mut neg_tiles[rp * st_len + ds];
                for r in 0..2 {
                    let row = 2 * rp + r;
                    let off = row * words + 2 * p0;
                    pack_strip_u64_to_bytes16(&planes.inactive[off..], &mut dst_i[r], steps);
                    pack_strip_u64_to_bytes16(&planes.negative[off..], &mut dst_n[r], steps);
                }
            }
        }
        let mut b = 0;
        while b + 8 <= blocks {
            for ds in 0..st_len {
                let st = st0 + ds;
                let p0 = st * 31;
                let steps = (pairs - p0).min(31);
                for j in 0..8 {
                    let off = (b + j) * words + 2 * p0;
                    pack_strip_u64_to_bytes16(&source[off..], &mut x_tiles[ds][j], steps);
                }
            }
            for rp in 0..row_pairs {
                let c = tile_strips_2x8(
                    &inact_tiles[rp * st_len..(rp + 1) * st_len],
                    &neg_tiles[rp * st_len..(rp + 1) * st_len],
                    &x_tiles[..st_len],
                    last_steps,
                );
                for r in 0..2 {
                    let row = 2 * rp + r;
                    for j in 0..8 {
                        out[row * blocks + b + j].add_count(c[r][j]);
                    }
                }
            }
            b += 8;
        }
        st0 += st_len;
    }
    let done_b = (blocks / 8) * 8;
    let full_rows = row_pairs * 2;
    if full_rows < rows {
        let row = full_rows;
        for b in 0..done_b {
            let mut c = 0u64;
            for k in 0..2 * pairs {
                let x = source[b * words + k];
                let a = planes.inactive[row * words + k];
                let n = planes.negative[row * words + k];
                c += u64::from(((x & !a) ^ n).count_ones());
            }
            out[row * blocks + b].add_count(c);
        }
    }
    for b in done_b..blocks {
        for row in 0..rows {
            let mut c = 0u64;
            for k in 0..2 * pairs {
                let x = source[b * words + k];
                let a = planes.inactive[row * words + k];
                let n = planes.negative[row * words + k];
                c += u64::from(((x & !a) ^ n).count_ones());
            }
            out[row * blocks + b].add_count(c);
        }
    }
    if words % 2 == 1 {
        let tw = words - 1;
        for row in 0..rows {
            let a = planes.inactive[row * words + tw];
            let n = planes.negative[row * words + tw];
            for b in 0..blocks {
                let x = source[b * words + tw];
                out[row * blocks + b].add_count(u64::from(((x & !a) ^ n).count_ones()));
            }
        }
    }
}

/// Evaluate each signed projection by counting bits in native words.
#[cfg(target_arch = "x86_64")]
pub fn first_layer_planes(planes: &TernaryPlanes, source: &[u64], out: &mut [i64]) {
    first_layer_words_impl(planes, source, out, count_native_words);
}

/// [`first_layer_planes`] writing exact `i16` outputs.
///
/// # Panics
///
/// Panics if `planes.max_abs_bound() > i16::MAX as u64`.
#[cfg(target_arch = "x86_64")]
pub fn first_layer_planes_i16(planes: &TernaryPlanes, source: &[u64], out: &mut [i16]) {
    assert!(
        planes.max_abs_bound() <= i16::MAX as u64,
        "first_layer_planes_i16 requires max_abs_bound <= i16::MAX"
    );
    first_layer_words_impl(planes, source, out, count_native_words);
}

#[cfg(target_arch = "x86_64")]
pub(crate) fn first_layer_planes_i16_checked(
    planes: &TernaryPlanes,
    source: &[u64],
    out: &mut [i16],
) {
    debug_assert!(planes.max_abs_bound() <= i16::MAX as u64);
    first_layer_words_impl(planes, source, out, count_native_words);
}

#[cfg(target_arch = "x86_64")]
fn count_native_words(x: &[u64], inactive: &[u64], negative: &[u64]) -> u64 {
    #[cfg(not(target_feature = "popcnt"))]
    {
        crate::bits::count_xor_words::<true>(x, negative, inactive)
    }
    #[cfg(target_feature = "popcnt")]
    {
        x.iter()
            .zip(inactive)
            .zip(negative)
            .map(|((&x, &a), &n)| u64::from(((x & !a) ^ n).count_ones()))
            .sum()
    }
}

#[cfg(target_arch = "x86_64")]
fn first_layer_words_impl<T: FirstLayerOut>(
    planes: &TernaryPlanes,
    source: &[u64],
    out: &mut [T],
    count: impl Fn(&[u64], &[u64], &[u64]) -> u64,
) {
    planes.check();
    let words = planes.words;
    assert!(source.len().is_multiple_of(words));
    let blocks = source.len() / words;
    assert_eq!(Some(out.len()), planes.rows.checked_mul(blocks));
    if blocks == 0 {
        return;
    }
    for (dst, &negative) in out.chunks_exact_mut(blocks).zip(&planes.negative_counts) {
        dst.fill(T::init_neg(negative));
    }
    // Eight source slices and both planes of one row fit in 40 KiB at
    // the largest word chunk. Each plane load serves eight projections.
    let chunk = words.min(512);
    for start in (0..words).step_by(chunk) {
        let end = (start + chunk).min(words);
        for first in (0..blocks).step_by(8) {
            let width = 8.min(blocks - first);
            for row in 0..planes.rows {
                let range = row * words + start..row * words + end;
                let inactive = &planes.inactive[range.clone()];
                let negative = &planes.negative[range];
                let dst = &mut out[row * blocks + first..][..width];
                for (j, sum) in dst.iter_mut().enumerate() {
                    let offset = (first + j) * words;
                    sum.add_count(count(&source[offset + start..offset + end], inactive, negative));
                }
            }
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

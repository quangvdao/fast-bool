//! Portable reference definitions of the FastBool hot loops.
//!
//! These functions define what every backend must compute. They favor
//! clarity over speed. With the `parallel` feature they split their output
//! across rayon threads; the result is identical either way.
//!
//! Bit layout: bit `i` of a packed source is `(words[i / 64] >> (i % 64)) & 1`.
//! A ternary coefficient is an `i8` in `{-1, 0, 1}`.
use fastbool_field::{ExtensionField, Field, PrimeField};
use std::ops::{AddAssign, SubAssign};

#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// Bit `i` of a packed source.
#[inline]
pub fn bit(words: &[u64], i: usize) -> bool {
    (words[i / 64] >> (i % 64)) & 1 == 1
}

/// Apply `f` to each `chunk`-sized piece of `out` with its index, in
/// parallel when the `parallel` feature is on.
fn for_each_chunk<T: Send>(out: &mut [T], chunk: usize, f: impl Fn(usize, &mut [T]) + Sync + Send) {
    #[cfg(feature = "parallel")]
    out.par_chunks_mut(chunk)
        .enumerate()
        .for_each(|(i, piece)| f(i, piece));
    #[cfg(not(feature = "parallel"))]
    out.chunks_mut(chunk)
        .enumerate()
        .for_each(|(i, piece)| f(i, piece));
}

/// Split one ternary row into the bit masks of its `+1` and `-1` entries.
fn ternary_masks(row: &[i8]) -> (Vec<u64>, Vec<u64>) {
    let words = row.len().div_ceil(64);
    let mut positive = vec![0u64; words];
    let mut negative = vec![0u64; words];
    for (a, &c) in row.iter().enumerate() {
        match c {
            1 => positive[a / 64] |= 1 << (a % 64),
            -1 => negative[a / 64] |= 1 << (a % 64),
            0 => {}
            _ => panic!("coefficient {c} is not ternary"),
        }
    }
    (positive, negative)
}

/// Pack a byte-per-bit source into words (bit `i` is byte `i`), or `None`
/// if a byte is not 0 or 1.
pub fn pack_bytes(bytes: &[u8]) -> Option<Vec<u64>> {
    let mut words = vec![0u64; bytes.len().div_ceil(64)];
    for (i, &b) in bytes.iter().enumerate() {
        if b > 1 {
            return None;
        }
        words[i / 64] |= u64::from(b) << (i % 64);
    }
    Some(words)
}

/// First projection layer: a binary source times ternary rows.
///
/// The source has `n` bits split into `n / radix` blocks of `radix`
/// consecutive bits. `coeffs` holds `rows` rows of `radix` coefficients.
/// Writes `out[row * blocks + b] = sum_a coeffs[row * radix + a] *
/// bit(b * radix + a)` for `blocks = n / radix`.
///
/// When `radix` is a multiple of 64 the sum is a difference of popcounts:
/// `popcount(block & positive) - popcount(block & negative)`.
pub fn first_layer(words: &[u64], n: usize, radix: usize, coeffs: &[i8], out: &mut [i64]) {
    assert!(radix > 0 && n.is_multiple_of(radix) && coeffs.len().is_multiple_of(radix));
    let blocks = n / radix;
    assert_eq!(out.len(), coeffs.len() / radix * blocks);
    for_each_chunk(out, blocks, |row, out| {
        let coefficients = &coeffs[row * radix..(row + 1) * radix];
        if radix.is_multiple_of(64) {
            let (positive, negative) = ternary_masks(coefficients);
            let row_words = radix / 64;
            for (b, value) in out.iter_mut().enumerate() {
                let block = &words[b * row_words..(b + 1) * row_words];
                let mut sum = 0i64;
                for ((&x, &pos), &neg) in block.iter().zip(&positive).zip(&negative) {
                    sum += i64::from((x & pos).count_ones()) - i64::from((x & neg).count_ones());
                }
                *value = sum;
            }
        } else {
            for (b, value) in out.iter_mut().enumerate() {
                *value = coefficients
                    .iter()
                    .enumerate()
                    .filter(|&(a, _)| bit(words, b * radix + a))
                    .map(|(_, &c)| i64::from(c))
                    .sum();
            }
        }
    });
}

/// One dense projection layer over grouped channels.
///
/// The input has `groups * c_in` channels of `remaining` values each, laid
/// out `[group][input channel][address]`, where an address splits as
/// `rem * radix + a` with `a` the fastest index. `coeffs` is laid out
/// `[group][output channel][input channel][a]`. Writes
///
/// ```text
/// out[(g * c_out + o) * next + rem]
///     = sum_{i, a} coeffs[((g * c_out + o) * c_in + i) * radix + a]
///                  * input[(g * c_in + i) * remaining + rem * radix + a]
/// ```
///
/// with `next = remaining / radix`. `T` is `i64` for exact integer layers
/// or a field element for arbitrary sources.
pub fn dense_layer<T>(
    groups: usize,
    c_in: usize,
    c_out: usize,
    radix: usize,
    coeffs: &[i8],
    input: &[T],
    out: &mut [T],
) where
    T: Copy + Default + AddAssign + SubAssign + Send + Sync,
{
    assert_eq!(coeffs.len(), groups * c_out * c_in * radix);
    assert_eq!(input.len() % (groups * c_in), 0);
    let remaining = input.len() / (groups * c_in);
    assert_eq!(remaining % radix, 0);
    let next = remaining / radix;
    assert_eq!(out.len(), groups * c_out * next);
    for_each_chunk(out, next, |channel, out| {
        let g = channel / c_out;
        for (rem, value) in out.iter_mut().enumerate() {
            let mut sum = T::default();
            for i in 0..c_in {
                let row = &coeffs[(channel * c_in + i) * radix..][..radix];
                let source = &input[(g * c_in + i) * remaining + rem * radix..][..radix];
                for (&c, &x) in row.iter().zip(source) {
                    match c {
                        1 => sum += x,
                        -1 => sum -= x,
                        _ => {}
                    }
                }
            }
            *value = sum;
        }
    });
}

/// [`dense_layer`] reading `i16` inputs and accumulating into `i64`.
pub fn dense_layer_i16_to_i64(
    groups: usize,
    c_in: usize,
    c_out: usize,
    radix: usize,
    coeffs: &[i8],
    input: &[i16],
    out: &mut [i64],
) {
    assert_eq!(coeffs.len(), groups * c_out * c_in * radix);
    assert_eq!(input.len() % (groups * c_in), 0);
    let remaining = input.len() / (groups * c_in);
    assert_eq!(remaining % radix, 0);
    let next = remaining / radix;
    assert_eq!(out.len(), groups * c_out * next);
    for_each_chunk(out, next, |channel, out| {
        let g = channel / c_out;
        for (rem, value) in out.iter_mut().enumerate() {
            let mut sum = 0i64;
            for i in 0..c_in {
                let row = &coeffs[(channel * c_in + i) * radix..][..radix];
                let source = &input[(g * c_in + i) * remaining + rem * radix..][..radix];
                for (&c, &x) in row.iter().zip(source) {
                    match c {
                        1 => sum += i64::from(x),
                        -1 => sum -= i64::from(x),
                        _ => {}
                    }
                }
            }
            *value = sum;
        }
    });
}

/// XOR Gram matrix of equal-length bit blocks.
///
/// Returns the `k x k` row-major matrix with entry `(u, v)` equal to the
/// Hamming distance `popcount(block_u xor block_v)`.
pub fn xor_gram(blocks: &[&[u64]]) -> Vec<u64> {
    let k = blocks.len();
    let mut gram = vec![0u64; k * k];
    for_each_chunk(&mut gram, k.max(1), |u, row| {
        for (v, entry) in row.iter_mut().enumerate() {
            *entry = blocks[u]
                .iter()
                .zip(blocks[v])
                .map(|(&x, &y)| u64::from((x ^ y).count_ones()))
                .sum();
        }
    });
    gram
}

/// Hamming startup tables for the first `startup` sumcheck rounds.
///
/// Split the `n`-bit source into `2^startup` equal blocks by its top address
/// bits. Entry `j` (for `j < startup`) is the `2^(j+1) x 2^(j+1)` matrix of
/// Hamming distances between the blocks of the top `j + 1` address bits.
/// The deepest table is the XOR Gram of the `2^startup` blocks; a shallower
/// block is the concatenation of two children, so its distances are sums:
/// `parent(u, v) = child(2u, 2v) + child(2u + 1, 2v + 1)`.
///
/// Each block must be a whole number of words: `n / 2^startup` must be a
/// multiple of 64.
pub fn hamming_tables(words: &[u64], n: usize, startup: usize) -> Vec<Vec<u64>> {
    hamming_tables_with(words, n, startup, xor_gram)
}

/// [`hamming_tables`] with the deepest table from `gram`.
pub fn hamming_tables_with(
    words: &[u64],
    n: usize,
    startup: usize,
    gram: impl Fn(&[&[u64]]) -> Vec<u64>,
) -> Vec<Vec<u64>> {
    if startup == 0 {
        return Vec::new();
    }
    let slices = 1usize << startup;
    assert!(n.is_multiple_of(64 * slices), "startup blocks must be whole words");
    let block_words = n / slices / 64;
    let blocks: Vec<&[u64]> = words[..n / 64].chunks(block_words).collect();
    let mut tables = vec![gram(&blocks)];
    let mut size = slices;
    while size > 2 {
        let child = tables.last().expect("deepest table");
        let parent_size = size / 2;
        let mut parent = vec![0u64; parent_size * parent_size];
        for u in 0..parent_size {
            for v in 0..parent_size {
                parent[u * parent_size + v] =
                    child[2 * u * size + 2 * v] + child[(2 * u + 1) * size + 2 * v + 1];
            }
        }
        tables.push(parent);
        size = parent_size;
    }
    tables.reverse();
    tables
}

/// Constant and quadratic coefficients of one Hamming startup round.
///
/// After binding `j` top address bits with equality weights `weights`
/// (`2^j` entries, which sum to one), the folded source restricted to the
/// current bit `z` is `x_z = sum_u weights[u] * X_{2u + z}` where `X_v` are
/// the blocks of the top `j + 1` bits. For Boolean blocks,
///
/// ```text
/// c0 = sum_t x_0 (x_0 - 1)    = - sum_{u < v} w_u w_v d(2u, 2v)
/// c2 = sum_t (x_1 - x_0)^2    =   sum_u w_u^2 d(2u, 2u + 1)
///      + sum_{u < v} w_u w_v [d(2u+1, 2v) + d(2u, 2v+1) - d(2u+1, 2v+1) - d(2u, 2v)]
/// ```
///
/// where `d` is the Hamming distance from `table` (`2^(j+1)` slices).
pub fn hamming_round<F: PrimeField, E: ExtensionField<F>>(table: &[u64], weights: &[E]) -> (E, E) {
    let b = weights.len();
    let slices = 2 * b;
    assert_eq!(table.len(), slices * slices);
    let mut c0 = E::ZERO;
    let mut c2 = E::ZERO;
    // Factor `weights[u]` out of the inner `v` loop so the quadratic term uses
    // O(b) full field multiplications instead of O(b^2), and accumulate the
    // small-integer distance weights lazily via `acc_scaled`.
    for u in 0..b {
        let wu = weights[u];
        let row0 = &table[(2 * u) * slices..][..slices];
        let row1 = &table[(2 * u + 1) * slices..][..slices];
        let mut s0 = E::Acc::default();
        let mut s2 = E::Acc::default();
        for (v, &wv) in weights.iter().enumerate().skip(u + 1) {
            let d00 = row0[2 * v] as i64;
            let d10 = row1[2 * v] as i64;
            let d01 = row0[2 * v + 1] as i64;
            let d11 = row1[2 * v + 1] as i64;
            E::acc_scaled(&mut s0, wv, d00);
            E::acc_scaled(&mut s2, wv, d10 + d01 - d11 - d00);
        }
        c0 -= wu * E::acc_value(s0);
        let diag = wu.mul_base(F::from_u64(row0[2 * u + 1]));
        c2 += wu * (diag + E::acc_value(s2));
    }
    (c0, c2)
}

/// Fold the top address bits of a Boolean source into field values.
///
/// Splits the `n`-bit source into `weights.len()` equal blocks and returns
/// `xs[t] = sum_u weights[u] * bit(u * tail + t)` with `tail = n /
/// weights.len()`.
pub fn materialize<E: Field>(words: &[u64], n: usize, weights: &[E]) -> Vec<E> {
    assert!(!weights.is_empty() && n.is_multiple_of(weights.len()));
    let tail = n / weights.len();
    let mut xs = vec![E::ZERO; tail];
    const CHUNK: usize = 4096;
    for_each_chunk(&mut xs, CHUNK, |chunk, out| {
        for (u, &w) in weights.iter().enumerate() {
            for (offset, x) in out.iter_mut().enumerate() {
                if bit(words, u * tail + chunk * CHUNK + offset) {
                    *x += w;
                }
            }
        }
    });
    xs
}

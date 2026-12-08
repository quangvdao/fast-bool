//! Field-arithmetic hot loops, generic over the field.
//!
//! These keep long sums unreduced through [`Field::Wide`] and
//! [`Field::Acc`] and reduce once per output. They are portable Rust and
//! serve every backend; [`crate::reference`] holds the plain definitions
//! they are tested against. The loops over long tables split them into
//! chunks with [`crate::par`].
use crate::bits::byte_columns;
use crate::par;
use crate::planes::selector_coefficient;
use fastbool_field::{ExtensionField, Field, PrimeField};
use std::ops::Range;

/// See [`crate::reference::materialize`]. Splits the weights into groups of
/// eight, tabulates the 256 subset sums of each group, and builds each
/// output from one table entry per group, indexed by the byte of source
/// bits at that position. Needs `n / weights.len()` to be a multiple of 64.
///
/// Each table entry is stored as four 32-bit limbs ([`Field::to_limbs`]).
/// An output adds the limbs of its entries into four 64-bit sums, which the
/// compiler vectorizes, and is rebuilt once with [`Field::from_limb_sums`].
/// A tile first transposes 64 words of every group's rows, reading each row
/// sequentially, and then sums group by group.
pub fn materialize<E: Field>(words: &[u64], n: usize, weights: &[E]) -> Vec<E> {
    materialize_with(words, n, weights, materialize_words)
}

pub(crate) fn materialize_with<E: Field>(
    words: &[u64], n: usize, weights: &[E],
    kernel: impl Fn(&[u64], usize, usize, &[[[u32; 4]; 256]], Range<usize>, &mut par::Sink<'_, E>) + Sync,
) -> Vec<E> {
    let count = weights.len();
    assert!(count > 0 && n.is_multiple_of(count));
    let tail = n / count;
    assert!(tail.is_multiple_of(64), "materialize needs whole-word blocks");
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
    let chunk = par::chunk_len(tail, 64 * MATERIALIZE_TILE, 64 * MATERIALIZE_TILE);
    par::collect(tail, chunk, |range, xs| {
        let range = range.start / 64..range.end / 64;
        kernel(words, tail_words, count, &tables, range, xs);
    })
}

/// Words per tile of [`materialize`].
const MATERIALIZE_TILE: usize = 64;

/// The outputs of [`materialize`] for the source words `range` of each row.
///
/// Each tile's outputs go to a small local buffer first and then to `xs`.
/// Written straight to `xs`, they kept the compiler from optimizing the
/// limb sums: 26 ms instead of 17 ms at `n = 2^28` on one M4 Max core.
fn materialize_words<E: Field>(
    words: &[u64],
    tail_words: usize,
    count: usize,
    tables: &[[[u32; 4]; 256]],
    range: Range<usize>,
    xs: &mut par::Sink<'_, E>,
) {
    const TILE_WORDS: usize = MATERIALIZE_TILE;
    let groups = tables.len();
    let mut masks = vec![[0u8; 64]; groups * TILE_WORDS];
    let mut nonzero = vec![false; groups * TILE_WORDS];
    let mut live = Vec::with_capacity(groups);
    let mut tile = Vec::with_capacity(64 * TILE_WORDS);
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
                    masks[g * TILE_WORDS + lw] = byte_columns(&rows);
                }
            }
        }
        for lw in 0..tile_words {
            live.clear();
            live.extend((0..groups).filter(|&g| nonzero[g * TILE_WORDS + lw]));
            // Eight outputs at a time, so their limb sums stay in registers
            // while the loop visits every live group.
            for base in (0..64).step_by(8) {
                let mut sums = [[0u64; 4]; 8];
                for &g in &live {
                    let table = &tables[g];
                    let ids = &masks[g * TILE_WORDS + lw][base..base + 8];
                    for (sum, &m) in sums.iter_mut().zip(ids) {
                        let limbs = table[usize::from(m)];
                        for (s, l) in sum.iter_mut().zip(limbs) {
                            *s += u64::from(l);
                        }
                    }
                }
                tile.extend(sums.into_iter().map(E::from_limb_sums));
            }
        }
        xs.extend(tile.drain(..));
    }
}

/// `(c0, c2)` of the defect `sum_i x_i (x_i - 1)` in the top variable:
/// `c0 = sum x_lo (x_lo - 1)` and `c2 = sum (x_hi - x_lo)^2`.
pub fn defect_coefficients<E: Field>(xs: &[E]) -> (E, E) {
    let half = xs.len() / 2;
    let (lo, hi) = xs.split_at(half);
    par::map_reduce(
        half,
        par::chunk_len(half, MIN_CHUNK, 1),
        zero_pair,
        |range| {
            #[cfg(target_arch = "x86_64")]
            if crate::avx512_ifma::enabled_for::<E>() {
                return crate::avx512_ifma::defect_chunk(&lo[range.clone()], &hi[range]);
            }
            let mut squares = E::Acc::default();
            let mut linear = E::Wide::default();
            let mut deltas = E::Acc::default();
            for (&x, &y) in lo[range.clone()].iter().zip(&hi[range]) {
                E::acc_square(&mut squares, x);
                E::wide_add(&mut linear, x);
                E::acc_square(&mut deltas, y - x);
            }
            (
                E::acc_value(squares) - E::wide_value(linear),
                E::acc_value(deltas),
            )
        },
        add_pair,
    )
}

/// Pieces of a table that one thread folds or sums at a time.
const MIN_CHUNK: usize = 1 << 14;

fn zero_pair<E: Field>() -> (E, E) {
    (E::ZERO, E::ZERO)
}

fn add_pair<E: Field>(a: (E, E), b: (E, E)) -> (E, E) {
    (a.0 + b.0, a.1 + b.1)
}

/// Bind the top variable: `xs[i] <- xs[i] + r (xs[i + half] - xs[i])`.
pub fn fold<E: Field>(xs: &mut Vec<E>, r: E) {
    let half = xs.len() / 2;
    let (lo, hi) = xs.split_at_mut(half);
    let hi = &*hi;
    par::chunks_mut(
        lo,
        par::chunk_len(half, MIN_CHUNK, 1),
        || (),
        |start, piece| {
            #[cfg(target_arch = "x86_64")]
            if crate::avx512_ifma::enabled_for::<E>() {
                crate::avx512_ifma::fold_slice(piece, &hi[start..start + piece.len()], r);
                return;
            }
            for (x, &y) in piece.iter_mut().zip(&hi[start..]) {
                *x = E::fold_pair(*x, y, r);
            }
        },
        |(), ()| (),
    );
    xs.truncate(half);
}

/// [`fold`] followed by [`defect_coefficients`] of the result, in one pass.
///
/// With quarters `[a, b, c, d]`, the fold writes `a + r (c - a)` and
/// `b + r (d - b)`, which are exactly the next round's low and high halves,
/// so each output pair feeds the next coefficients while it is in registers.
pub fn fold_defect<E: Field>(xs: &mut Vec<E>, r: E) -> (E, E) {
    // The quarters below are the next round's halves only when 4 divides
    // the length.
    if xs.len() < 4 || !xs.len().is_multiple_of(4) {
        fold(xs, r);
        return defect_coefficients(xs);
    }
    let quarter = xs.len() / 4;
    let (low, high) = xs.split_at_mut(2 * quarter);
    let (a, b) = low.split_at_mut(quarter);
    let (c, d) = high.split_at(quarter);
    let coefficients = par::zip_chunks_mut(
        a,
        b,
        par::chunk_len(quarter, MIN_CHUNK, 1),
        zero_pair,
        |start, a, b| {
            // Equal lengths let the compiler drop the bounds checks.
            let n = a.len();
            let (b, c, d) = (&mut b[..n], &c[start..][..n], &d[start..][..n]);
            #[cfg(target_arch = "x86_64")]
            if crate::avx512_ifma::enabled_for::<E>() {
                return crate::avx512_ifma::fold_defect_chunk(a, b, c, d, r);
            }
            let mut sq0 = E::Acc::default();
            let mut sq1 = E::Acc::default();
            let mut linear = E::Wide::default();
            let mut dl0 = E::Acc::default();
            let mut dl1 = E::Acc::default();
            let mut i = 0;
            while i + 2 <= n {
                let left0 = E::fold_pair(a[i], c[i], r);
                let right0 = E::fold_pair(b[i], d[i], r);
                let left1 = E::fold_pair(a[i + 1], c[i + 1], r);
                let right1 = E::fold_pair(b[i + 1], d[i + 1], r);
                a[i] = left0;
                b[i] = right0;
                a[i + 1] = left1;
                b[i + 1] = right1;
                E::acc_square(&mut sq0, left0);
                E::acc_square(&mut sq1, left1);
                E::wide_add(&mut linear, left0);
                E::wide_add(&mut linear, left1);
                E::acc_square(&mut dl0, right0 - left0);
                E::acc_square(&mut dl1, right1 - left1);
                i += 2;
            }
            if i < n {
                let left = E::fold_pair(a[i], c[i], r);
                let right = E::fold_pair(b[i], d[i], r);
                a[i] = left;
                b[i] = right;
                E::acc_square(&mut sq0, left);
                E::wide_add(&mut linear, left);
                E::acc_square(&mut dl0, right - left);
            }
            E::acc_merge(&mut sq0, sq1);
            E::acc_merge(&mut dl0, dl1);
            (
                E::acc_value(sq0) - E::wide_value(linear),
                E::acc_value(dl0),
            )
        },
        add_pair,
    );
    xs.truncate(2 * quarter);
    coefficients
}

/// `(q0, q1, q2)` of `q(z) = sum_i eq(i) x_i(z) (x_i(z) - 1)` in the top
/// variable, with `x_i(z) = x_lo + z (x_hi - x_lo)` and the weights split
/// as `eq(i) = high[i / low.len()] * low[i % low.len()]`.
///
/// `q1` costs a third product per pair. Callers that can recover it from
/// the running claim pass `linear = false` and get `q1 = 0`.
pub fn eq_weighted_defect<E: Field>(xs: &[E], high: &[E], low: &[E], linear: bool) -> [E; 3] {
    let half = xs.len() / 2;
    assert_eq!(high.len() * low.len(), half);
    let (lo, hi) = xs.split_at(half);
    let block = low.len();
    let chunk = par::chunk_len(high.len(), MIN_CHUNK.div_ceil(block), 1);
    if !linear {
        return par::map_reduce(
            high.len(),
            chunk,
            || [E::ZERO; 3],
            |range| {
                let mut q = [E::ZERO; 3];
                #[cfg(target_arch = "x86_64")]
                let use_ifma = crate::avx512_ifma::enabled_for::<E>();
                for u in range {
                    let (xs_lo, xs_hi) = (&lo[u * block..][..block], &hi[u * block..][..block]);
                    #[cfg(target_arch = "x86_64")]
                    if use_ifma {
                        let (s0, s2) = crate::avx512_ifma::eq_defect_block(xs_lo, xs_hi, low);
                        let outer = high[u];
                        q[0] += outer * s0;
                        q[2] += outer * s2;
                        continue;
                    }
                    let mut a0 = E::Acc::default();
                    let mut a2 = E::Acc::default();
                    for ((&x, &y), &w) in xs_lo.iter().zip(xs_hi).zip(low) {
                        let d = y - x;
                        E::acc_product(&mut a0, w, x.square() - x);
                        E::acc_product(&mut a2, w, d.square());
                    }
                    let outer = high[u];
                    q[0] += outer * E::acc_value(a0);
                    q[2] += outer * E::acc_value(a2);
                }
                q
            },
            |a, b| [a[0] + b[0], a[1] + b[1], a[2] + b[2]],
        );
    }
    par::map_reduce(
        high.len(),
        chunk,
        || [E::ZERO; 3],
        |range| {
            let mut q = [E::ZERO; 3];
            for u in range {
                let (xs_lo, xs_hi) = (&lo[u * block..][..block], &hi[u * block..][..block]);
                let mut a0 = E::Acc::default();
                let mut a1 = E::Acc::default();
                let mut a2 = E::Acc::default();
                for ((&x, &y), &w) in xs_lo.iter().zip(xs_hi).zip(low) {
                    let d = y - x;
                    E::acc_product(&mut a0, w, x.square() - x);
                    E::acc_product(&mut a1, w, d * (x + x - E::ONE));
                    E::acc_product(&mut a2, w, d.square());
                }
                let outer = high[u];
                q[0] += outer * E::acc_value(a0);
                q[1] += outer * E::acc_value(a1);
                q[2] += outer * E::acc_value(a2);
            }
            q
        },
        |a, b| [a[0] + b[0], a[1] + b[1], a[2] + b[2]],
    )
}

/// Per-block quadratic coefficients `S[b] = sum_t eq_sub(t) (hi[b, t] - lo[b, t])^2`
/// for `b in 0..blocks`, where `eq_sub` is factored as `high[u] * low[v]`.
pub fn eq_weighted_q2_blocks<E: Field>(xs: &[E], high: &[E], low: &[E], blocks: usize) -> Vec<E> {
    let half = xs.len() / 2;
    let sub_high = high.len();
    let block = low.len();
    assert_eq!(blocks * sub_high * block, half);
    let (lo, hi) = xs.split_at(half);
    let total_outer = blocks * sub_high;
    par::map_reduce(
        total_outer,
        par::chunk_len(total_outer, MIN_CHUNK.div_ceil(block), 1),
        || vec![E::ZERO; blocks],
        |range| {
            let mut sums = vec![E::ZERO; blocks];
            #[cfg(target_arch = "x86_64")]
            let use_ifma = crate::avx512_ifma::enabled_for::<E>();
            for idx in range {
                let b = idx / sub_high;
                let u = idx % sub_high;
                let base = idx * block;
                let (xs_lo, xs_hi) = (&lo[base..][..block], &hi[base..][..block]);
                #[cfg(target_arch = "x86_64")]
                if use_ifma {
                    sums[b] += high[u] * crate::avx512_ifma::eq_q2_block(xs_lo, xs_hi, low);
                    continue;
                }
                let mut a0 = E::Acc::default();
                let mut a1 = E::Acc::default();
                let mut i = 0;
                while i + 2 <= block {
                    let d0 = xs_hi[i] - xs_lo[i];
                    let d1 = xs_hi[i + 1] - xs_lo[i + 1];
                    E::acc_product(&mut a0, low[i], d0.square());
                    E::acc_product(&mut a1, low[i + 1], d1.square());
                    i += 2;
                }
                if i < block {
                    let d = xs_hi[i] - xs_lo[i];
                    E::acc_product(&mut a0, low[i], d.square());
                }
                E::acc_merge(&mut a0, a1);
                sums[b] += high[u] * E::acc_value(a0);
            }
            sums
        },
        |mut a, b| {
            for (x, y) in a.iter_mut().zip(b) {
                *x += y;
            }
            a
        },
    )
}

/// [`fold`] followed by [`eq_weighted_q2_blocks`] of the result, in one pass.
///
/// With quarters `[a, b, c, d]`, the fold writes `left = a + r (c - a)` and
/// `right = b + r (d - b)` and accumulates `w * (right - left)^2` while both
/// values are in registers.
pub fn fold_eq_weighted_q2_blocks<E: Field>(
    xs: &mut Vec<E>,
    r: E,
    high: &[E],
    low: &[E],
    blocks: usize,
) -> Vec<E> {
    if xs.len() < 4 || !xs.len().is_multiple_of(4) {
        fold(xs, r);
        return eq_weighted_q2_blocks(xs, high, low, blocks);
    }
    let quarter = xs.len() / 4;
    let sub_high = high.len();
    let block = low.len();
    assert_eq!(blocks * sub_high * block, quarter);
    let (low_half, high_half) = xs.split_at_mut(2 * quarter);
    let (a, b) = low_half.split_at_mut(quarter);
    let (c, d) = high_half.split_at(quarter);
    let total_outer = blocks * sub_high;
    let outer_chunk = par::chunk_len(total_outer, MIN_CHUNK.div_ceil(block), 1);
    let sums = par::zip_chunks_mut(
        a,
        b,
        outer_chunk * block,
        || vec![E::ZERO; blocks],
        |start, a, b| {
            let start_idx = start / block;
            let count = a.len() / block;
            let mut sums = vec![E::ZERO; blocks];
            #[cfg(target_arch = "x86_64")]
            let use_ifma = crate::avx512_ifma::enabled_for::<E>();
            for di in 0..count {
                let idx = start_idx + di;
                let blk = idx / sub_high;
                let u = idx % sub_high;
                let lo_off = di * block;
                let hi_off = start + lo_off;
                let aa = &mut a[lo_off..][..block];
                let bb = &mut b[lo_off..][..block];
                let cc = &c[hi_off..][..block];
                let dd = &d[hi_off..][..block];
                #[cfg(target_arch = "x86_64")]
                if use_ifma {
                    sums[blk] += high[u]
                        * crate::avx512_ifma::fold_eq_q2_block(aa, bb, cc, dd, low, r);
                    continue;
                }
                let mut a0 = E::Acc::default();
                let mut a1 = E::Acc::default();
                let mut i = 0;
                while i + 2 <= block {
                    let l0 = E::fold_pair(aa[i], cc[i], r);
                    let r0 = E::fold_pair(bb[i], dd[i], r);
                    let l1 = E::fold_pair(aa[i + 1], cc[i + 1], r);
                    let r1 = E::fold_pair(bb[i + 1], dd[i + 1], r);
                    aa[i] = l0;
                    bb[i] = r0;
                    aa[i + 1] = l1;
                    bb[i + 1] = r1;
                    let d0 = r0 - l0;
                    let d1 = r1 - l1;
                    E::acc_product(&mut a0, low[i], d0.square());
                    E::acc_product(&mut a1, low[i + 1], d1.square());
                    i += 2;
                }
                if i < block {
                    let left = E::fold_pair(aa[i], cc[i], r);
                    let right = E::fold_pair(bb[i], dd[i], r);
                    aa[i] = left;
                    bb[i] = right;
                    let diff = right - left;
                    E::acc_product(&mut a0, low[i], diff.square());
                }
                E::acc_merge(&mut a0, a1);
                sums[blk] += high[u] * E::acc_value(a0);
            }
            sums
        },
        |mut x, y| {
            for (u, v) in x.iter_mut().zip(y) {
                *u += v;
            }
            x
        },
    );
    xs.truncate(2 * quarter);
    sums
}

/// [`fold`] followed by [`eq_weighted_defect`] of the result, in one pass.
pub fn fold_eq_weighted_defect<E: Field>(
    xs: &mut Vec<E>,
    r: E,
    high: &[E],
    low: &[E],
    linear: bool,
) -> [E; 3] {
    if xs.len() < 4 || !xs.len().is_multiple_of(4) {
        fold(xs, r);
        return eq_weighted_defect(xs, high, low, linear);
    }
    let quarter = xs.len() / 4;
    let block = low.len();
    assert_eq!(high.len() * block, quarter);
    let (low_half, high_half) = xs.split_at_mut(2 * quarter);
    let (a, b) = low_half.split_at_mut(quarter);
    let (c, d) = high_half.split_at(quarter);
    let outer_chunk = par::chunk_len(high.len(), MIN_CHUNK.div_ceil(block), 1);
    let q = par::zip_chunks_mut(
        a,
        b,
        outer_chunk * block,
        || [E::ZERO; 3],
        |start, a, b| {
            let start_u = start / block;
            let count = a.len() / block;
            let mut q = [E::ZERO; 3];
            for du in 0..count {
                let u = start_u + du;
                let lo_off = du * block;
                let hi_off = start + lo_off;
                let aa = &mut a[lo_off..][..block];
                let bb = &mut b[lo_off..][..block];
                let cc = &c[hi_off..][..block];
                let dd = &d[hi_off..][..block];
                if !linear {
                    #[cfg(target_arch = "x86_64")]
                    if crate::avx512_ifma::enabled_for::<E>() {
                        let (s0, s2) =
                            crate::avx512_ifma::fold_eq_defect_block(aa, bb, cc, dd, low, r);
                        let outer = high[u];
                        q[0] += outer * s0;
                        q[2] += outer * s2;
                        continue;
                    }
                    let mut a0a = E::Acc::default();
                    let mut a0b = E::Acc::default();
                    let mut a2a = E::Acc::default();
                    let mut a2b = E::Acc::default();
                    let mut i = 0;
                    while i + 2 <= block {
                        let l0 = E::fold_pair(aa[i], cc[i], r);
                        let r0 = E::fold_pair(bb[i], dd[i], r);
                        let l1 = E::fold_pair(aa[i + 1], cc[i + 1], r);
                        let r1 = E::fold_pair(bb[i + 1], dd[i + 1], r);
                        aa[i] = l0;
                        bb[i] = r0;
                        aa[i + 1] = l1;
                        bb[i + 1] = r1;
                        let d0 = r0 - l0;
                        let d1 = r1 - l1;
                        E::acc_product(&mut a0a, low[i], l0.square() - l0);
                        E::acc_product(&mut a0b, low[i + 1], l1.square() - l1);
                        E::acc_product(&mut a2a, low[i], d0.square());
                        E::acc_product(&mut a2b, low[i + 1], d1.square());
                        i += 2;
                    }
                    if i < block {
                        let left = E::fold_pair(aa[i], cc[i], r);
                        let right = E::fold_pair(bb[i], dd[i], r);
                        aa[i] = left;
                        bb[i] = right;
                        let diff = right - left;
                        E::acc_product(&mut a0a, low[i], left.square() - left);
                        E::acc_product(&mut a2a, low[i], diff.square());
                    }
                    E::acc_merge(&mut a0a, a0b);
                    E::acc_merge(&mut a2a, a2b);
                    let outer = high[u];
                    q[0] += outer * E::acc_value(a0a);
                    q[2] += outer * E::acc_value(a2a);
                } else {
                    let mut a0 = E::Acc::default();
                    let mut a1 = E::Acc::default();
                    let mut a2 = E::Acc::default();
                    for i in 0..block {
                        let left = E::fold_pair(aa[i], cc[i], r);
                        let right = E::fold_pair(bb[i], dd[i], r);
                        aa[i] = left;
                        bb[i] = right;
                        let diff = right - left;
                        E::acc_product(&mut a0, low[i], left.square() - left);
                        E::acc_product(&mut a1, low[i], diff * (left + left - E::ONE));
                        E::acc_product(&mut a2, low[i], diff.square());
                    }
                    let outer = high[u];
                    q[0] += outer * E::acc_value(a0);
                    q[1] += outer * E::acc_value(a1);
                    q[2] += outer * E::acc_value(a2);
                }
            }
            q
        },
        |x, y| [x[0] + y[0], x[1] + y[1], x[2] + y[2]],
    );
    xs.truncate(2 * quarter);
    q
}

/// `(c0, c2)` of `sum_a x_a (x_a - 1 + c_a)` in the top variable, for the
/// rounds inside the first core where `c` is the per-address weight.
pub fn weighted_defect_coefficients<E: Field>(xs: &[E], c: &[E]) -> (E, E) {
    assert_eq!(xs.len(), c.len());
    let half = xs.len() / 2;
    par::map_reduce(
        half,
        par::chunk_len(half, MIN_CHUNK, 1),
        zero_pair,
        |range| {
            #[cfg(target_arch = "x86_64")]
            if crate::avx512_ifma::enabled_for::<E>() {
                return crate::avx512_ifma::weighted_defect_chunk(
                    &xs[range.clone()],
                    &xs[range.start + half..range.end + half],
                    &c[range.clone()],
                    &c[range.start + half..range.end + half],
                );
            }
            let mut c0_a = E::Acc::default();
            let mut c0_b = E::Acc::default();
            let mut linear = E::Wide::default();
            let mut c2_a = E::Acc::default();
            let mut c2_b = E::Acc::default();
            let mut a = range.start;
            while a + 2 <= range.end {
                let x0 = xs[a];
                let x1 = xs[a + 1];
                let dx0 = xs[a + half] - x0;
                let dx1 = xs[a + 1 + half] - x1;
                let ca0 = c[a];
                let ca1 = c[a + 1];
                let dc0 = c[a + half] - ca0;
                let dc1 = c[a + 1 + half] - ca1;
                E::acc_product(&mut c0_a, x0, x0 + ca0);
                E::acc_product(&mut c0_b, x1, x1 + ca1);
                E::wide_add(&mut linear, x0);
                E::wide_add(&mut linear, x1);
                E::acc_product(&mut c2_a, dx0, dx0 + dc0);
                E::acc_product(&mut c2_b, dx1, dx1 + dc1);
                a += 2;
            }
            if a < range.end {
                let x = xs[a];
                let dx = xs[a + half] - x;
                let dc = c[a + half] - c[a];
                E::acc_product(&mut c0_a, x, x + c[a]);
                E::wide_add(&mut linear, x);
                E::acc_product(&mut c2_a, dx, dx + dc);
            }
            E::acc_merge(&mut c0_a, c0_b);
            E::acc_merge(&mut c2_a, c2_b);
            (
                E::acc_value(c0_a) - E::wide_value(linear),
                E::acc_value(c2_a),
            )
        },
        add_pair,
    )
}

/// Fused [`fold`] of both `xs` and `c` followed by [`weighted_defect_coefficients`]
/// of the folded tables, in one pass.
pub fn fold_weighted_defect<E: Field>(xs: &mut Vec<E>, c: &mut Vec<E>, r: E) -> (E, E) {
    assert_eq!(xs.len(), c.len());
    if xs.len() < 4 || !xs.len().is_multiple_of(4) {
        fold(xs, r);
        fold(c, r);
        return weighted_defect_coefficients(xs, c);
    }
    let quarter = xs.len() / 4;
    let (x_low, x_high) = xs.split_at_mut(2 * quarter);
    let (xa, xb) = x_low.split_at_mut(quarter);
    let (xc, xd) = x_high.split_at(quarter);
    let (c_low, c_high) = c.split_at_mut(2 * quarter);
    let (ca, cb) = c_low.split_at_mut(quarter);
    let (cc, cd) = c_high.split_at(quarter);
    let chunk = par::chunk_len(quarter, MIN_CHUNK, 1);
    let coeff = par::zip4_chunks_mut(
        xa,
        xb,
        ca,
        cb,
        chunk,
        || (E::ZERO, E::ZERO),
        |start, xa_c, xb_c, ca_c, cb_c| {
            let len = xa_c.len();
            fold_weighted_defect_chunk(
                xa_c,
                xb_c,
                &xc[start..start + len],
                &xd[start..start + len],
                ca_c,
                cb_c,
                &cc[start..start + len],
                &cd[start..start + len],
                r,
            )
        },
        add_pair,
    );
    xs.truncate(2 * quarter);
    c.truncate(2 * quarter);
    coeff
}

#[allow(clippy::too_many_arguments)]
fn fold_weighted_defect_chunk<E: Field>(
    xa: &mut [E],
    xb: &mut [E],
    xc: &[E],
    xd: &[E],
    ca: &mut [E],
    cb: &mut [E],
    cc: &[E],
    cd: &[E],
    r: E,
) -> (E, E) {
    let n = xa.len();
    #[cfg(target_arch = "x86_64")]
    if crate::avx512_ifma::enabled_for::<E>() {
        crate::avx512_ifma::fold_slice(xa, xc, r);
        crate::avx512_ifma::fold_slice(xb, xd, r);
        crate::avx512_ifma::fold_slice(ca, cc, r);
        crate::avx512_ifma::fold_slice(cb, cd, r);
        return crate::avx512_ifma::weighted_defect_chunk(xa, xb, ca, cb);
    }
    let mut c0_a = E::Acc::default();
    let mut c0_b = E::Acc::default();
    let mut linear = E::Wide::default();
    let mut c2_a = E::Acc::default();
    let mut c2_b = E::Acc::default();
    let mut i = 0;
    while i + 2 <= n {
        let xl0 = E::fold_pair(xa[i], xc[i], r);
        let xr0 = E::fold_pair(xb[i], xd[i], r);
        let cl0 = E::fold_pair(ca[i], cc[i], r);
        let cr0 = E::fold_pair(cb[i], cd[i], r);
        xa[i] = xl0;
        xb[i] = xr0;
        ca[i] = cl0;
        cb[i] = cr0;

        let xl1 = E::fold_pair(xa[i + 1], xc[i + 1], r);
        let xr1 = E::fold_pair(xb[i + 1], xd[i + 1], r);
        let cl1 = E::fold_pair(ca[i + 1], cc[i + 1], r);
        let cr1 = E::fold_pair(cb[i + 1], cd[i + 1], r);
        xa[i + 1] = xl1;
        xb[i + 1] = xr1;
        ca[i + 1] = cl1;
        cb[i + 1] = cr1;

        let dx0 = xr0 - xl0;
        let dc0 = cr0 - cl0;
        let dx1 = xr1 - xl1;
        let dc1 = cr1 - cl1;
        E::acc_product(&mut c0_a, xl0, xl0 + cl0);
        E::acc_product(&mut c0_b, xl1, xl1 + cl1);
        E::wide_add(&mut linear, xl0);
        E::wide_add(&mut linear, xl1);
        E::acc_product(&mut c2_a, dx0, dx0 + dc0);
        E::acc_product(&mut c2_b, dx1, dx1 + dc1);
        i += 2;
    }
    if i < n {
        let xl = E::fold_pair(xa[i], xc[i], r);
        let xr = E::fold_pair(xb[i], xd[i], r);
        let cl = E::fold_pair(ca[i], cc[i], r);
        let cr = E::fold_pair(cb[i], cd[i], r);
        xa[i] = xl;
        xb[i] = xr;
        ca[i] = cl;
        cb[i] = cr;
        let dx = xr - xl;
        let dc = cr - cl;
        E::acc_product(&mut c0_a, xl, xl + cl);
        E::wide_add(&mut linear, xl);
        E::acc_product(&mut c2_a, dx, dx + dc);
    }
    E::acc_merge(&mut c0_a, c0_b);
    E::acc_merge(&mut c2_a, c2_b);
    (
        E::acc_value(c0_a) - E::wide_value(linear),
        E::acc_value(c2_a),
    )
}

/// `sum_i a_i b_i` for the rounds' linear terms.
pub fn dot<E: Field>(a: &[E], b: &[E]) -> E {
    assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    if a.len() >= 8 && crate::avx512_ifma::enabled_for::<E>() {
        return crate::avx512_ifma::dot_slice(a, b);
    }
    let mut acc = E::Acc::default();
    for (&x, &y) in a.iter().zip(b) {
        E::acc_product(&mut acc, x, y);
    }
    E::acc_value(acc)
}

/// For each row of length `eq.len()` in `rows`, append `dot(row, eq)` to `out`.
pub fn dot_rows<E: Field>(rows: &[E], eq: &[E], out: &mut Vec<E>) {
    assert!(!eq.is_empty() && rows.len().is_multiple_of(eq.len()));
    #[cfg(target_arch = "x86_64")]
    if crate::avx512_ifma::enabled_for::<E>() {
        crate::avx512_ifma::dot_rows(rows, eq, out);
        return;
    }
    out.reserve(rows.len() / eq.len());
    for row in rows.chunks_exact(eq.len()) {
        out.push(dot(row, eq));
    }
}

/// Precomputed base-3 selector decode table for [`contract_selectors`].
const SELECTOR_DECODE: [u8; 256] = {
    let mut t = [0u8; 256];
    let mut byte = 0;
    while byte < 256 {
        let mut s = 0u8;
        let mut j = 0;
        while j < 4 {
            let k = 3 - j;
            let c = selector_coefficient(byte as u8, k);
            s = s * 3 + (c + 1) as u8;
            j += 1;
        }
        t[byte] = s;
        byte += 1;
    }
    t
};

/// Build direct 256-entry `[u32; 4]` selector LUTs (4 KiB per block) for one
/// group's boundary slice of length `c_out`, appending to `out`.
fn selector_limb_luts_group<E: Field>(
    c_out: usize,
    boundary: &[E],
    out: &mut Vec<[[u32; 4]; 256]>,
) {
    assert_eq!(boundary.len(), c_out);
    let blocks = c_out.div_ceil(4);
    out.reserve(blocks);
    for block in 0..blocks {
        let b: [E; 4] = std::array::from_fn(|j| {
            let o = 4 * block + j;
            if o < c_out {
                boundary[o]
            } else {
                E::ZERO
            }
        });
        // Incremental base-3 table: 80 additions/subtractions, zero divisions.
        let mut lut81 = [E::ZERO; 81];
        let mut stride = 1usize;
        for &bj in &b {
            for k in 0..stride {
                let v = lut81[k];
                lut81[stride + k] = v;
                lut81[2 * stride + k] = v + bj;
                lut81[k] = v - bj;
            }
            stride *= 3;
        }
        let limbs81: [[u32; 4]; 81] = lut81.map(E::to_limbs);
        out.push(std::array::from_fn(|byte| {
            limbs81[usize::from(SELECTOR_DECODE[byte])]
        }));
    }
}

/// Build direct 256-entry `[u32; 4]` selector LUTs (4 KiB per block) from `boundary`.
fn selector_limb_luts<E: Field>(
    groups: usize,
    c_out: usize,
    boundary: &[E],
) -> Vec<[[u32; 4]; 256]> {
    assert_eq!(boundary.len(), groups * c_out);
    let mut out = Vec::with_capacity(groups * c_out.div_ceil(4));
    for g in 0..groups {
        selector_limb_luts_group(c_out, &boundary[g * c_out..(g + 1) * c_out], &mut out);
    }
    out
}

/// Accumulate `luts.len()` selector rows of stride `stride` starting at column
/// `start` into `acc[..len]`.
#[inline]
fn accum_selector_rows(
    acc: &mut [[u64; 4]],
    bytes: &[u8],
    stride: usize,
    start: usize,
    luts: &[[[u32; 4]; 256]],
) {
    #[cfg(target_arch = "aarch64")]
    if matches!(
        crate::dispatch::backend(),
        crate::Backend::Neon | crate::Backend::Sme2
    ) {
        crate::neon::accum_selector_limb_rows(acc, bytes, stride, start, luts);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if matches!(
        crate::dispatch::backend(),
        crate::Backend::Avx2 | crate::Backend::Avx512
    ) {
        crate::avx2::accum_selector_limb_rows(acc, bytes, stride, start, luts);
        return;
    }
    acc.fill([0u64; 4]);
    let len = acc.len();
    for (gb, lut) in luts.iter().enumerate() {
        let row = &bytes[gb * stride + start..][..len];
        for (w, &byte) in acc.iter_mut().zip(row) {
            let l = lut[usize::from(byte)];
            w[0] += u64::from(l[0]);
            w[1] += u64::from(l[1]);
            w[2] += u64::from(l[2]);
            w[3] += u64::from(l[3]);
        }
    }
}

/// Whether the current backend should use AVX-512 VBMI nibble LUTs for `E`.
#[cfg(target_arch = "x86_64")]
#[inline]
fn use_avx512_byte_luts<E: Field>() -> bool {
    crate::dispatch::backend() == crate::Backend::Avx512
        && crate::avx512::selector_byte_supported::<E>()
}

/// Whether the current backend should use NEON nibble LUTs for narrow rows of `E`.
#[cfg(target_arch = "aarch64")]
#[inline]
fn use_neon_byte_luts<E: Field>(width: usize) -> bool {
    width < 2048
        && matches!(
            crate::dispatch::backend(),
            crate::Backend::Neon | crate::Backend::Sme2
        )
        && crate::neon::selector_byte_supported::<E>()
}

/// Contract a boundary through a core given by its selector bytes.
///
/// `bytes` is laid out `[group][block][input][address]` (see
/// [`crate::planes`]) and `boundary` `[group][output]`. Returns
/// `v[(g * c_in + i) * radix + a] = sum_o boundary[g][o] coeff(g, o, i,
/// a)`, or, with `sum_groups`, `v[i * radix + a]` summed over groups.
pub fn contract_selectors<E: Field>(
    bytes: &[u8],
    groups: usize,
    c_out: usize,
    c_in: usize,
    radix: usize,
    boundary: &[E],
    sum_groups: bool,
) -> Vec<E> {
    let blocks = c_out.div_ceil(4);
    assert_eq!(bytes.len(), groups * blocks * c_in * radix);
    let out_groups = if sum_groups { 1 } else { groups };
    let width = c_in * radix;

    #[cfg(target_arch = "x86_64")]
    if use_avx512_byte_luts::<E>() {
        let luts = crate::avx512::selector_byte_luts(groups, c_out, boundary);
        if sum_groups && width >= 4096 && par::threads() > 1 {
            let chunk = par::chunk_len(width, 2048, 256);
            return par::collect(width, chunk, |range, sink| {
                let mut buf = vec![E::ZERO; range.len()];
                crate::avx512::contract_byte_luts_slice(bytes, width, range.start, &luts, &mut buf);
                sink.extend(buf);
            });
        }
        let mut out = vec![E::ZERO; out_groups * width];
        for og in 0..out_groups {
            let (sub_bytes, sub_luts) = if sum_groups {
                (bytes, &luts[..])
            } else {
                (
                    &bytes[og * blocks * width..(og + 1) * blocks * width],
                    &luts[og * blocks..(og + 1) * blocks],
                )
            };
            crate::avx512::contract_byte_luts_slice(
                sub_bytes,
                width,
                0,
                sub_luts,
                &mut out[og * width..(og + 1) * width],
            );
        }
        return out;
    }

    #[cfg(target_arch = "aarch64")]
    if use_neon_byte_luts::<E>(width) {
        let mut out = vec![E::ZERO; out_groups * width];
        let mut luts = Vec::with_capacity(if sum_groups { groups * blocks } else { blocks });
        if sum_groups {
            for g in 0..groups {
                crate::neon::selector_byte_luts_group(
                    c_out,
                    &boundary[g * c_out..(g + 1) * c_out],
                    &mut luts,
                );
            }
            crate::neon::contract_byte_luts_slice(bytes, width, 0, &luts, &mut out);
        } else {
            for g in 0..groups {
                luts.clear();
                crate::neon::selector_byte_luts_group(
                    c_out,
                    &boundary[g * c_out..(g + 1) * c_out],
                    &mut luts,
                );
                crate::neon::contract_byte_luts_slice(
                    &bytes[g * blocks * width..(g + 1) * blocks * width],
                    width,
                    0,
                    &luts,
                    &mut out[g * width..(g + 1) * width],
                );
            }
        }
        return out;
    }

    let luts = selector_limb_luts(groups, c_out, boundary);
    const TILE: usize = 1024;
    if sum_groups && width >= 4096 && par::threads() > 1 {
        let chunk = par::chunk_len(width, 2048, TILE);
        return par::collect(width, chunk, |range, sink| {
            let mut acc = vec![[0u64; 4]; TILE];
            let mut pos = range.start;
            while pos < range.end {
                let len = TILE.min(range.end - pos);
                let slice = &mut acc[..len];
                accum_selector_rows(slice, bytes, width, pos, &luts);
                for &limbs in slice.iter() {
                    sink.push(E::from_limb_sums(limbs));
                }
                pos += len;
            }
        });
    }
    let mut out = vec![E::ZERO; out_groups * width];
    let mut acc = vec![[0u64; 4]; TILE.min(width)];
    for og in 0..out_groups {
        let (sub_bytes, sub_luts) = if sum_groups {
            (bytes, &luts[..])
        } else {
            (
                &bytes[og * blocks * width..(og + 1) * blocks * width],
                &luts[og * blocks..(og + 1) * blocks],
            )
        };
        for start in (0..width).step_by(TILE) {
            let len = TILE.min(width - start);
            let slice = &mut acc[..len];
            accum_selector_rows(slice, sub_bytes, width, start, sub_luts);
            let dst = &mut out[og * width + start..][..len];
            for (d, &limbs) in dst.iter_mut().zip(slice.iter()) {
                *d = E::from_limb_sums(limbs);
            }
        }
    }
    out
}

/// Contract a core per group (`sum_groups = false`) and immediately dot each
/// `(group, input)` channel of length `radix` with `eq`, avoiding the
/// intermediate `groups * c_in * radix` allocation.
pub fn contract_selectors_dot_groups<E: Field>(
    bytes: &[u8],
    groups: usize,
    c_out: usize,
    c_in: usize,
    radix: usize,
    boundary: &[E],
    eq: &[E],
) -> Vec<E> {
    let blocks = c_out.div_ceil(4);
    let width = c_in * radix;
    assert_eq!(bytes.len(), groups * blocks * width);
    assert_eq!(boundary.len(), groups * c_out);
    assert_eq!(eq.len(), radix);
    let group_stride = blocks * width;
    contract_selectors_dot_groups_streaming(
        groups,
        c_out,
        c_in,
        radix,
        boundary,
        eq,
        || (),
        |_, g, dst| dst.copy_from_slice(&bytes[g * group_stride..(g + 1) * group_stride]),
    )
}

/// Streaming version of [`contract_selectors_dot_groups`]: generates each
/// group's `blocks * c_in * radix` selector bytes on demand into an L1-resident
/// buffer, contracts through that group's boundary, and dots each `radix`-wide
/// channel with `eq`.
#[allow(clippy::too_many_arguments)]
pub fn contract_selectors_dot_groups_streaming<E, S, MakeState, FillGroup>(
    groups: usize,
    c_out: usize,
    c_in: usize,
    radix: usize,
    boundary: &[E],
    eq: &[E],
    make_state: MakeState,
    fill_group: FillGroup,
) -> Vec<E>
where
    E: Field,
    MakeState: Fn() -> S + Sync,
    FillGroup: Fn(&mut S, usize, &mut [u8]) + Sync,
{
    let blocks = c_out.div_ceil(4);
    let width = c_in * radix;
    assert_eq!(boundary.len(), groups * c_out);
    assert_eq!(eq.len(), radix);
    let group_bytes = blocks * width;

    let run_groups = |range: Range<usize>, out: &mut Vec<E>| {
        let mut state = make_state();
        let mut buf = vec![0u8; group_bytes];
        let mut vals = vec![E::ZERO; width];
        #[cfg(target_arch = "x86_64")]
        if use_avx512_byte_luts::<E>() {
            let mut luts = Vec::with_capacity(blocks);
            for g in range {
                fill_group(&mut state, g, &mut buf);
                luts.clear();
                crate::avx512::selector_byte_luts_group(
                    c_out,
                    &boundary[g * c_out..(g + 1) * c_out],
                    &mut luts,
                );
                crate::avx512::contract_byte_luts_slice(&buf, width, 0, &luts, &mut vals);
                dot_rows(&vals, eq, out);
            }
            return;
        }
        #[cfg(target_arch = "aarch64")]
        if use_neon_byte_luts::<E>(width) {
            let mut luts = Vec::with_capacity(blocks);
            for g in range {
                fill_group(&mut state, g, &mut buf);
                luts.clear();
                crate::neon::selector_byte_luts_group(
                    c_out,
                    &boundary[g * c_out..(g + 1) * c_out],
                    &mut luts,
                );
                crate::neon::contract_byte_luts_slice(&buf, width, 0, &luts, &mut vals);
                dot_rows(&vals, eq, out);
            }
            return;
        }
        const TILE: usize = 1024;
        let mut luts = Vec::with_capacity(blocks);
        let mut acc = vec![[0u64; 4]; TILE.min(width)];
        for g in range {
            fill_group(&mut state, g, &mut buf);
            luts.clear();
            selector_limb_luts_group(c_out, &boundary[g * c_out..(g + 1) * c_out], &mut luts);
            for start in (0..width).step_by(TILE) {
                let len = TILE.min(width - start);
                let slice = &mut acc[..len];
                accum_selector_rows(slice, &buf, width, start, &luts);
                for (d, &limbs) in vals[start..start + len].iter_mut().zip(slice.iter()) {
                    *d = E::from_limb_sums(limbs);
                }
            }
            dot_rows(&vals, eq, out);
        }
    };

    if par::threads() > 1 && groups >= 2 && group_bytes >= 8192 {
        let chunk = par::chunk_len(groups, 1, 1);
        return par::collect(groups * c_in, chunk * c_in, |range, sink| {
            let g_start = range.start / c_in;
            let g_end = range.end / c_in;
            let mut local = Vec::with_capacity((g_end - g_start) * c_in);
            run_groups(g_start..g_end, &mut local);
            sink.extend(local);
        });
    }
    let mut out = Vec::with_capacity(groups * c_in);
    run_groups(0..groups, &mut out);
    out
}

/// Choose how many `eq_lo` tiles to batch per super-tile (targeting ~1024
/// addresses for L1D LUT reuse while keeping enough chunks for worker threads).
#[inline]
fn dot_super_tile(eq_hi_len: usize, tile: usize) -> usize {
    let target = (1024 / tile.max(1)).max(1);
    let max_st = if par::threads() > 1 {
        (eq_hi_len / par::threads()).max(1)
    } else {
        eq_hi_len.max(1)
    };
    target.min(max_st).min(eq_hi_len.max(1))
}

/// Contract a first core (`c_in = 1`, `sum_groups = true`) and immediately
/// evaluate its inner product with split equality weights `eq_hi * eq_lo`,
/// avoiding allocation of the `radix`-length vector and sequential `fold_all`.
pub fn contract_selectors_dot<E: Field>(
    bytes: &[u8],
    groups: usize,
    c_out: usize,
    radix: usize,
    boundary: &[E],
    eq_hi: &[E],
    eq_lo: &[E],
) -> E {
    let blocks = c_out.div_ceil(4);
    assert_eq!(bytes.len(), groups * blocks * radix);
    assert_eq!(eq_hi.len() * eq_lo.len(), radix);
    let tile = eq_lo.len();
    let st = dot_super_tile(eq_hi.len(), tile);

    #[cfg(target_arch = "x86_64")]
    if use_avx512_byte_luts::<E>() {
        let luts = crate::avx512::selector_byte_luts(groups, c_out, boundary);
        let run_range = |range: Range<usize>| {
            let mut vals = vec![E::ZERO; tile];
            let mut total = E::ZERO;
            for hi_idx in range {
                let start = hi_idx * tile;
                crate::avx512::contract_byte_luts_slice(bytes, radix, start, &luts, &mut vals);
                total += eq_hi[hi_idx] * dot(&vals, eq_lo);
            }
            total
        };
        if radix >= 4096 && eq_hi.len() > 1 && par::threads() > 1 {
            let chunk = par::chunk_len(eq_hi.len(), 2048usize.div_ceil(tile).max(1), 1);
            return par::map_reduce(eq_hi.len(), chunk, || E::ZERO, run_range, |a, b| a + b);
        }
        return run_range(0..eq_hi.len());
    }

    let luts = selector_limb_luts(groups, c_out, boundary);
    let run_range = |range: Range<usize>| {
        let mut acc = vec![[0u64; 4]; st * tile];
        let mut vals = vec![E::ZERO; tile];
        let mut total = E::ZERO;
        let mut hi0 = range.start;
        while hi0 < range.end {
            let count = st.min(range.end - hi0);
            let len = count * tile;
            let start = hi0 * tile;
            accum_selector_rows(&mut acc[..len], bytes, radix, start, &luts);
            for sub in 0..count {
                let off = sub * tile;
                for (dst, &limbs) in vals.iter_mut().zip(&acc[off..off + tile]) {
                    *dst = E::from_limb_sums(limbs);
                }
                total += eq_hi[hi0 + sub] * dot(&vals, eq_lo);
            }
            hi0 += count;
        }
        total
    };
    if radix >= 4096 && eq_hi.len() > 1 && par::threads() > 1 {
        let chunk = par::chunk_len(eq_hi.len(), 2048usize.div_ceil(tile).max(1), 1);
        par::map_reduce(eq_hi.len(), chunk, || E::ZERO, run_range, |a, b| a + b)
    } else {
        run_range(0..eq_hi.len())
    }
}

/// Streaming version of [`contract_selectors_dot`]: generates each super-tile's
/// selector bytes on demand into a small L1/L2-resident buffer per thread
/// (`gb_len * len` bytes, row stride `len`), avoiding allocating the full core
/// and parallelizing keystream expansion across worker threads.
#[allow(clippy::too_many_arguments)]
pub fn contract_selectors_dot_streaming<E, S, MakeState, FillTile>(
    groups: usize,
    c_out: usize,
    radix: usize,
    boundary: &[E],
    eq_hi: &[E],
    eq_lo: &[E],
    make_state: MakeState,
    fill_tile: FillTile,
) -> E
where
    E: Field,
    MakeState: Fn() -> S + Sync,
    FillTile: Fn(&mut S, usize, usize, usize, &mut [u8]) + Sync,
{
    let blocks = c_out.div_ceil(4);
    let gb_len = groups * blocks;
    assert_eq!(boundary.len(), groups * c_out);
    assert_eq!(eq_hi.len() * eq_lo.len(), radix);
    let tile = eq_lo.len();
    let st = dot_super_tile(eq_hi.len(), tile);

    #[cfg(target_arch = "x86_64")]
    if use_avx512_byte_luts::<E>() {
        let luts = crate::avx512::selector_byte_luts(groups, c_out, boundary);
        let run_range = |range: Range<usize>| {
            let mut state = make_state();
            let mut tile_bytes = vec![0u8; gb_len * st * tile];
            let mut vals = vec![E::ZERO; tile];
            let mut total = E::ZERO;
            let mut hi0 = range.start;
            while hi0 < range.end {
                let count = st.min(range.end - hi0);
                let len = count * tile;
                let start = hi0 * tile;
                let slice = &mut tile_bytes[..gb_len * len];
                fill_tile(&mut state, gb_len, start, len, slice);
                for sub in 0..count {
                    let off = sub * tile;
                    crate::avx512::contract_byte_luts_slice(slice, len, off, &luts, &mut vals);
                    total += eq_hi[hi0 + sub] * dot(&vals, eq_lo);
                }
                hi0 += count;
            }
            total
        };
        if radix >= 4096 && eq_hi.len() > 1 && par::threads() > 1 {
            let chunk = par::chunk_len(eq_hi.len(), 2048usize.div_ceil(tile).max(1), 1);
            return par::map_reduce(eq_hi.len(), chunk, || E::ZERO, run_range, |a, b| a + b);
        }
        return run_range(0..eq_hi.len());
    }

    let luts = selector_limb_luts(groups, c_out, boundary);
    let run_range = |range: Range<usize>| {
        let mut state = make_state();
        let mut tile_bytes = vec![0u8; gb_len * st * tile];
        let mut acc = vec![[0u64; 4]; st * tile];
        let mut vals = vec![E::ZERO; tile];
        let mut total = E::ZERO;
        let mut hi0 = range.start;
        while hi0 < range.end {
            let count = st.min(range.end - hi0);
            let len = count * tile;
            let start = hi0 * tile;
            let slice = &mut tile_bytes[..gb_len * len];
            fill_tile(&mut state, gb_len, start, len, slice);
            accum_selector_rows(&mut acc[..len], slice, len, 0, &luts);
            for sub in 0..count {
                let off = sub * tile;
                for (dst, &limbs) in vals.iter_mut().zip(&acc[off..off + tile]) {
                    *dst = E::from_limb_sums(limbs);
                }
                total += eq_hi[hi0 + sub] * dot(&vals, eq_lo);
            }
            hi0 += count;
        }
        total
    };
    if radix >= 4096 && eq_hi.len() > 1 && par::threads() > 1 {
        let chunk = par::chunk_len(eq_hi.len(), 2048usize.div_ceil(tile).max(1), 1);
        par::map_reduce(eq_hi.len(), chunk, || E::ZERO, run_range, |a, b| a + b)
    } else {
        run_range(0..eq_hi.len())
    }
}

/// Contract an integer prefix laid out `[channel][tail][a]` with weights
/// over `tail`: `h[ch][a] = sum_t weights[t] prefix[ch][t][a]`.
pub fn prefix_contract<F: PrimeField, E: ExtensionField<F>>(
    prefix: &[i64],
    channels: usize,
    radix: usize,
    weights: &[E],
) -> Vec<E> {
    let tail = weights.len();
    assert_eq!(prefix.len(), channels * tail * radix);
    // Chunks of whole channels, each reading at least MIN_CHUNK inputs.
    let min = MIN_CHUNK.div_ceil(tail * radix).max(1);
    let chunk = par::chunk_len(channels, min, 1) * radix;
    // Fast branchless 4-limb signed-multiply path when inputs fit in `i32`
    // and `bound * tail < 2^30`: shifting each u32 limb by -2^31 into `i32`
    // lets LLVM emit `smlal.2d`, keeping `|sum l_i32 * p_i32| < 2^61 < i64::MAX`
    // and `|sum p| < 2^30` so `(sum p) << 31` cannot overflow `i64`.
    let bound = par::map_reduce(
        prefix.len(),
        par::chunk_len(prefix.len(), MIN_CHUNK, 1),
        || 0,
        |range| {
            prefix[range]
                .iter()
                .map(|x| x.unsigned_abs())
                .max()
                .unwrap_or(0)
        },
        u64::max,
    );
    if bound <= i32::MAX as u64 && (bound as u128) * (tail as u128) < (1u128 << 30) {
        let w_shifted: Vec<[i32; 4]> = weights
            .iter()
            .map(|&w| w.to_limbs().map(|l| l.wrapping_sub(1u32 << 31) as i32))
            .collect();
        #[cfg(target_arch = "x86_64")]
        if crate::dispatch::backend() == crate::Backend::Avx512 {
            return par::collect(channels * radix, chunk, |range, h| {
                crate::avx512::prefix_contract_signed_chunk(
                    prefix,
                    radix,
                    &w_shifted,
                    range.start / radix..range.end / radix,
                    h,
                );
            });
        }
        #[cfg(target_arch = "x86_64")]
        if crate::dispatch::backend() == crate::Backend::Avx2 {
            return par::collect(channels * radix, chunk, |range, h| {
                crate::avx2::prefix_contract_signed_chunk(
                    prefix,
                    radix,
                    &w_shifted,
                    range.start / radix..range.end / radix,
                    h,
                );
            });
        }
        #[cfg(target_arch = "aarch64")]
        if matches!(
            crate::dispatch::backend(),
            crate::Backend::Neon | crate::Backend::Sme2
        ) {
            return par::collect(channels * radix, chunk, |range, h| {
                crate::neon::prefix_contract_signed_chunk(
                    prefix,
                    radix,
                    &w_shifted,
                    range.start / radix..range.end / radix,
                    h,
                );
            });
        }
        return par::collect(channels * radix, chunk, |range, h| {
            prefix_contract_signed_chunk(
                prefix,
                radix,
                &w_shifted,
                range.start / radix..range.end / radix,
                h,
            );
        });
    }
    par::collect(channels * radix, chunk, |range, h| {
        let mut acc = vec![E::Acc::default(); radix];
        for ch in range.start / radix..range.end / radix {
            acc.fill(E::Acc::default());
            for (t, &w) in weights.iter().enumerate() {
                let row = &prefix[(ch * tail + t) * radix..][..radix];
                for (x, &p) in acc.iter_mut().zip(row) {
                    E::acc_scaled(x, w, p);
                }
            }
            h.extend(acc.iter().map(|&x| E::acc_value(x)));
        }
    })
}

/// Plain helper so LLVM keeps the shifted weights and accumulators in
/// registers and vectorizes the inner `i32 * i32 -> i64` accumulation.
fn prefix_contract_signed_chunk<E: Field>(
    prefix: &[i64],
    radix: usize,
    w_shifted: &[[i32; 4]],
    ch_range: Range<usize>,
    h: &mut par::Sink<'_, E>,
) {
    let tail = w_shifted.len();
    let mut s0 = vec![0i64; radix];
    let mut s1 = vec![0i64; radix];
    let mut s2 = vec![0i64; radix];
    let mut s3 = vec![0i64; radix];
    let mut sp = vec![0i64; radix];
    let mut row32 = vec![0i32; radix];
    for ch in ch_range {
        s0.fill(0);
        s1.fill(0);
        s2.fill(0);
        s3.fill(0);
        sp.fill(0);
        for (t, &ws) in w_shifted.iter().enumerate() {
            let row = &prefix[(ch * tail + t) * radix..][..radix];
            for (d, &p) in row32.iter_mut().zip(row) {
                *d = p as i32;
            }
            let (l0, l1, l2, l3) = (
                i64::from(ws[0]),
                i64::from(ws[1]),
                i64::from(ws[2]),
                i64::from(ws[3]),
            );
            for a in 0..radix {
                let p = i64::from(row32[a]);
                sp[a] += p;
                s0[a] += l0 * p;
                s1[a] += l1 * p;
                s2[a] += l2 * p;
                s3[a] += l3 * p;
            }
        }
        for a in 0..radix {
            let bias = sp[a] << 31;
            let raw = [s0[a] + bias, s1[a] + bias, s2[a] + bias, s3[a] + bias];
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
    }
}

/// [`prefix_contract`] reading a narrow `i16` prefix layer directly.
///
/// When `32_768 * tail < 2^30` (i.e., `tail < 32_768`), every `i16` input is
/// guaranteed to satisfy the signed-limb range bound without a pre-scan.
pub fn prefix_contract_i16<F: PrimeField, E: ExtensionField<F>>(
    prefix: &[i16],
    channels: usize,
    radix: usize,
    weights: &[E],
) -> Vec<E> {
    let tail = weights.len();
    assert_eq!(prefix.len(), channels * tail * radix);
    let min = MIN_CHUNK.div_ceil(tail * radix).max(1);
    let chunk = par::chunk_len(channels, min, 1) * radix;
    let fits_signed = if 32_768u128 * (tail as u128) < (1u128 << 30) {
        true
    } else {
        let bound = par::map_reduce(
            prefix.len(),
            par::chunk_len(prefix.len(), MIN_CHUNK, 1),
            || 0,
            |range| {
                prefix[range]
                    .iter()
                    .map(|x| u64::from(x.unsigned_abs()))
                    .max()
                    .unwrap_or(0)
            },
            u64::max,
        );
        (bound as u128) * (tail as u128) < (1u128 << 30)
    };
    if fits_signed {
        let w_shifted: Vec<[i32; 4]> = weights
            .iter()
            .map(|&w| w.to_limbs().map(|l| l.wrapping_sub(1u32 << 31) as i32))
            .collect();
        #[cfg(target_arch = "x86_64")]
        if crate::dispatch::backend() == crate::Backend::Avx512 {
            return par::collect(channels * radix, chunk, |range, h| {
                crate::avx512::prefix_contract_i16_signed_chunk(
                    prefix,
                    radix,
                    &w_shifted,
                    range.start / radix..range.end / radix,
                    h,
                );
            });
        }
        #[cfg(target_arch = "x86_64")]
        if crate::dispatch::backend() == crate::Backend::Avx2 {
            return par::collect(channels * radix, chunk, |range, h| {
                crate::avx2::prefix_contract_i16_signed_chunk(
                    prefix,
                    radix,
                    &w_shifted,
                    range.start / radix..range.end / radix,
                    h,
                );
            });
        }
        #[cfg(target_arch = "aarch64")]
        if matches!(
            crate::dispatch::backend(),
            crate::Backend::Neon | crate::Backend::Sme2
        ) {
            return par::collect(channels * radix, chunk, |range, h| {
                crate::neon::prefix_contract_i16_signed_chunk(
                    prefix,
                    radix,
                    &w_shifted,
                    range.start / radix..range.end / radix,
                    h,
                );
            });
        }
        return par::collect(channels * radix, chunk, |range, h| {
            prefix_contract_i16_signed_chunk(
                prefix,
                radix,
                &w_shifted,
                range.start / radix..range.end / radix,
                h,
            );
        });
    }
    par::collect(channels * radix, chunk, |range, h| {
        let mut acc = vec![E::Acc::default(); radix];
        for ch in range.start / radix..range.end / radix {
            acc.fill(E::Acc::default());
            for (t, &w) in weights.iter().enumerate() {
                let row = &prefix[(ch * tail + t) * radix..][..radix];
                for (x, &p) in acc.iter_mut().zip(row) {
                    E::acc_scaled(x, w, i64::from(p));
                }
            }
            h.extend(acc.iter().map(|&x| E::acc_value(x)));
        }
    })
}

fn prefix_contract_i16_signed_chunk<E: Field>(
    prefix: &[i16],
    radix: usize,
    w_shifted: &[[i32; 4]],
    ch_range: Range<usize>,
    h: &mut par::Sink<'_, E>,
) {
    let tail = w_shifted.len();
    let mut s0 = vec![0i64; radix];
    let mut s1 = vec![0i64; radix];
    let mut s2 = vec![0i64; radix];
    let mut s3 = vec![0i64; radix];
    let mut sp = vec![0i64; radix];
    for ch in ch_range {
        s0.fill(0);
        s1.fill(0);
        s2.fill(0);
        s3.fill(0);
        sp.fill(0);
        for (t, &ws) in w_shifted.iter().enumerate() {
            let row = &prefix[(ch * tail + t) * radix..][..radix];
            let (l0, l1, l2, l3) = (
                i64::from(ws[0]),
                i64::from(ws[1]),
                i64::from(ws[2]),
                i64::from(ws[3]),
            );
            for a in 0..radix {
                let p = i64::from(row[a]);
                sp[a] += p;
                s0[a] += l0 * p;
                s1[a] += l1 * p;
                s2[a] += l2 * p;
                s3[a] += l3 * p;
            }
        }
        for a in 0..radix {
            let bias = sp[a] << 31;
            let raw = [s0[a] + bias, s1[a] + bias, s2[a] + bias, s3[a] + bias];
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
    }
}

/// See [`crate::reference::dense_layer`] on `i64`. When every partial sum
/// fits in `i32` (checked from the input range) the dot products run on
/// `i32` lanes over a gathered row of `c_in * radix` inputs; otherwise this
/// falls back to the reference.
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
        par::chunk_len(input.len(), MIN_CHUNK, 1),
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
    if (bound as u128) * (k as u128) >= 1 << 31 {
        return crate::reference::dense_layer(groups, c_in, c_out, radix, coeffs, input, out);
    }
    assert_eq!(coeffs.len(), groups * c_out * k);
    let remaining = input.len() / (groups * c_in);
    assert_eq!(input.len(), groups * c_in * remaining);
    assert!(remaining.is_multiple_of(radix), "partial input block");
    let next = remaining / radix;
    assert_eq!(out.len(), groups * c_out * next);
    if bound <= i16::MAX as u64 {
        dense_layer_i16_tiled(
            groups, c_in, c_out, radix, remaining, next, coeffs, input, out,
        );
        return;
    }
    let wide: Vec<i32> = coeffs.iter().map(|&c| i32::from(c)).collect();
    // Each chunk of `rem` writes its columns of the `[group][output]` rows.
    par::column_chunks(
        out,
        groups * c_out,
        next,
        par::chunk_len(next, 16, 1),
        |range, columns| {
            let mut row = vec![0i32; k];
            for g in 0..groups {
                for rem in range.clone() {
                    for i in 0..c_in {
                        let src = &input[(g * c_in + i) * remaining + rem * radix..][..radix];
                        for (d, &x) in row[i * radix..][..radix].iter_mut().zip(src) {
                            *d = x as i32;
                        }
                    }
                    for o in 0..c_out {
                        let c = &wide[(g * c_out + o) * k..][..k];
                        let s: i32 = c.iter().zip(&row).map(|(&c, &x)| c * x).sum();
                        columns.row(g * c_out + o)[rem - range.start] = i64::from(s);
                    }
                }
            }
        },
    );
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
    let fits_i32 = if 32_768u128 * (k as u128) < (1u128 << 31) {
        true
    } else {
        let bound = par::map_reduce(
            input.len(),
            par::chunk_len(input.len(), MIN_CHUNK, 1),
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
        (bound as u128) * (k as u128) < (1u128 << 31)
    };
    if !fits_i32 {
        return crate::reference::dense_layer_i16_to_i64(
            groups, c_in, c_out, radix, coeffs, input, out,
        );
    }
    assert_eq!(coeffs.len(), groups * c_out * k);
    let remaining = input.len() / (groups * c_in);
    assert_eq!(input.len(), groups * c_in * remaining);
    assert!(remaining.is_multiple_of(radix), "partial input block");
    let next = remaining / radix;
    assert_eq!(out.len(), groups * c_out * next);
    dense_layer_i16_tiled(
        groups, c_in, c_out, radix, remaining, next, coeffs, input, out,
    );
}

trait DenseSample: Copy + Sync {
    fn copy_to_i16(src: &[Self], dst: &mut [i16]);
}

impl DenseSample for i64 {
    #[inline(always)]
    fn copy_to_i16(src: &[Self], dst: &mut [i16]) {
        for (d, &x) in dst.iter_mut().zip(src) {
            *d = x as i16;
        }
    }
}

impl DenseSample for i16 {
    #[inline(always)]
    fn copy_to_i16(src: &[Self], dst: &mut [i16]) {
        dst.copy_from_slice(src);
    }
}

/// 2x4 tiled `i16 x i16 -> i32` dense layer in portable Rust, parallelized over
/// output columns with [`crate::par::column_chunks`].
#[allow(clippy::too_many_arguments)]
fn dense_layer_i16_tiled<T: DenseSample>(
    groups: usize,
    c_in: usize,
    c_out: usize,
    radix: usize,
    remaining: usize,
    next: usize,
    coeffs: &[i8],
    input: &[T],
    out: &mut [i64],
) {
    let k = c_in * radix;
    let c_mat: Vec<i16> = coeffs.iter().map(|&c| i16::from(c)).collect();
    par::column_chunks(
        out,
        groups * c_out,
        next,
        par::chunk_len(next, 16, 4),
        |range, columns| {
            let mut x_tile = vec![0i16; 4 * k];
            for g in 0..groups {
                let c_group = &c_mat[g * c_out * k..];
                let mut rem = range.start;
                while rem + 4 <= range.end {
                    for i in 0..c_in {
                        let base = (g * c_in + i) * remaining + rem * radix;
                        for r in 0..4 {
                            let src = &input[base + r * radix..][..radix];
                            let dst = &mut x_tile[r * k + i * radix..][..radix];
                            T::copy_to_i16(src, dst);
                        }
                    }
                    let x0 = &x_tile[0..k];
                    let x1 = &x_tile[k..2 * k];
                    let x2 = &x_tile[2 * k..3 * k];
                    let x3 = &x_tile[3 * k..4 * k];
                    let off = rem - range.start;
                    let mut o = 0;
                    while o + 2 <= c_out {
                        let c0 = &c_group[o * k..][..k];
                        let c1 = &c_group[(o + 1) * k..][..k];
                        let (mut a00, mut a01, mut a02, mut a03) = (0i32, 0i32, 0i32, 0i32);
                        let (mut a10, mut a11, mut a12, mut a13) = (0i32, 0i32, 0i32, 0i32);
                        for p in 0..k {
                            let k0 = i32::from(c0[p]);
                            let k1 = i32::from(c1[p]);
                            let v0 = i32::from(x0[p]);
                            let v1 = i32::from(x1[p]);
                            let v2 = i32::from(x2[p]);
                            let v3 = i32::from(x3[p]);
                            a00 += k0 * v0;
                            a01 += k0 * v1;
                            a02 += k0 * v2;
                            a03 += k0 * v3;
                            a10 += k1 * v0;
                            a11 += k1 * v1;
                            a12 += k1 * v2;
                            a13 += k1 * v3;
                        }
                        let d0 = &mut columns.row(g * c_out + o)[off..][..4];
                        d0[0] = i64::from(a00);
                        d0[1] = i64::from(a01);
                        d0[2] = i64::from(a02);
                        d0[3] = i64::from(a03);
                        let d1 = &mut columns.row(g * c_out + o + 1)[off..][..4];
                        d1[0] = i64::from(a10);
                        d1[1] = i64::from(a11);
                        d1[2] = i64::from(a12);
                        d1[3] = i64::from(a13);
                        o += 2;
                    }
                    while o < c_out {
                        let c0 = &c_group[o * k..][..k];
                        let (mut a0, mut a1, mut a2, mut a3) = (0i32, 0i32, 0i32, 0i32);
                        for p in 0..k {
                            let k0 = i32::from(c0[p]);
                            a0 += k0 * i32::from(x0[p]);
                            a1 += k0 * i32::from(x1[p]);
                            a2 += k0 * i32::from(x2[p]);
                            a3 += k0 * i32::from(x3[p]);
                        }
                        let d0 = &mut columns.row(g * c_out + o)[off..][..4];
                        d0[0] = i64::from(a0);
                        d0[1] = i64::from(a1);
                        d0[2] = i64::from(a2);
                        d0[3] = i64::from(a3);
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
                    let x0 = &x_tile[..k];
                    let off = rem - range.start;
                    for o in 0..c_out {
                        let co = &c_group[o * k..][..k];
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


/// Prepare padded ternary coefficient rows for x86 signed 16-bit dot products.
/// The input magnitude bound also keeps each dot product within i32.
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn dense_layer_i16_chunks(
    groups: usize, c_in: usize, c_out: usize, radix: usize,
    coeffs: &[i8], input: &[i64], out: &mut [i64],
    kernel: impl Fn(usize, usize, usize, &[i16], Range<usize>, &mut par::Columns<'_, i64>) + Sync,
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
    dense_layer_i16_chunks_inner(
        groups, c_in, c_out, radix, coeffs, input.len(), out, kernel,
    );
}

/// [`dense_layer_i16_chunks`] for `i16` inputs, skipping the range scan when
/// `32_768 * c_in * radix < 2^31`.
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn dense_layer_i16_input_chunks(
    groups: usize, c_in: usize, c_out: usize, radix: usize,
    coeffs: &[i8], input: &[i16], out: &mut [i64],
    kernel: impl Fn(usize, usize, usize, &[i16], Range<usize>, &mut par::Columns<'_, i64>) + Sync,
) {
    let k = c_in * radix;
    if 32_768u128 * (k as u128) >= (1u128 << 31) {
        let bound = par::map_reduce(
            input.len(),
            par::chunk_len(input.len(), 1 << 14, 1),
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
    dense_layer_i16_chunks_inner(
        groups, c_in, c_out, radix, coeffs, input.len(), out, kernel,
    );
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
fn dense_layer_i16_chunks_inner(
    groups: usize, c_in: usize, c_out: usize, radix: usize,
    coeffs: &[i8], input_len: usize, out: &mut [i64],
    kernel: impl Fn(usize, usize, usize, &[i16], Range<usize>, &mut par::Columns<'_, i64>) + Sync,
) {
    let k = c_in * radix;
    assert_eq!(coeffs.len(), groups * c_out * k);
    let remaining = input_len / (groups * c_in);
    assert_eq!(input_len, groups * c_in * remaining);
    assert!(remaining.is_multiple_of(radix), "partial input block");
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
        |range, columns| kernel(remaining, k, k_pad, &c_mat, range, columns),
    );
}

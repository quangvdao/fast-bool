//! Field-arithmetic hot loops, generic over the field.
//!
//! These keep long sums unreduced through [`Field::Wide`] and
//! [`Field::Acc`] and reduce once per output. They are portable Rust and
//! serve every backend; [`crate::reference`] holds the plain definitions
//! they are tested against.
use crate::bits::byte_columns;
use crate::planes::selector_coefficient;
use fastbool_field::{ExtensionField, Field, PrimeField};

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
    let mut xs = Vec::with_capacity(tail);
    let mut masks = vec![[0u8; 64]; groups * TILE_WORDS];
    let mut nonzero = vec![false; groups * TILE_WORDS];
    let mut live = Vec::with_capacity(groups);
    for first in (0..tail_words).step_by(TILE_WORDS) {
        let tile_words = TILE_WORDS.min(tail_words - first);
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
                xs.extend(sums.into_iter().map(E::from_limb_sums));
            }
        }
    }
    xs
}

/// `(c0, c2)` of the defect `sum_i x_i (x_i - 1)` in the top variable:
/// `c0 = sum x_lo (x_lo - 1)` and `c2 = sum (x_hi - x_lo)^2`.
pub fn defect_coefficients<E: Field>(xs: &[E]) -> (E, E) {
    let half = xs.len() / 2;
    let (lo, hi) = xs.split_at(half);
    let mut squares = E::Acc::default();
    let mut linear = E::Wide::default();
    let mut deltas = E::Acc::default();
    for (&x, &y) in lo.iter().zip(hi) {
        E::acc_square(&mut squares, x);
        E::wide_add(&mut linear, x);
        E::acc_square(&mut deltas, y - x);
    }
    (
        E::acc_value(squares) - E::wide_value(linear),
        E::acc_value(deltas),
    )
}

/// Bind the top variable: `xs[i] <- xs[i] + r (xs[i + half] - xs[i])`.
pub fn fold<E: Field>(xs: &mut Vec<E>, r: E) {
    let half = xs.len() / 2;
    let (lo, hi) = xs.split_at_mut(half);
    for (x, &y) in lo.iter_mut().zip(hi.iter()) {
        *x = E::fold_pair(*x, y, r);
    }
    xs.truncate(half);
}

/// [`fold`] followed by [`defect_coefficients`] of the result, in one pass.
///
/// With quarters `[a, b, c, d]`, the fold writes `a + r (c - a)` and
/// `b + r (d - b)`, which are exactly the next round's low and high halves,
/// so each output pair feeds the next coefficients while it is in registers.
pub fn fold_defect<E: Field>(xs: &mut Vec<E>, r: E) -> (E, E) {
    if xs.len() < 4 {
        fold(xs, r);
        return defect_coefficients(xs);
    }
    let quarter = xs.len() / 4;
    let (low, high) = xs.split_at_mut(2 * quarter);
    let (a, b) = low.split_at_mut(quarter);
    let (c, d) = high.split_at(quarter);
    let mut squares = E::Acc::default();
    let mut linear = E::Wide::default();
    let mut deltas = E::Acc::default();
    for i in 0..quarter {
        let left = E::fold_pair(a[i], c[i], r);
        let right = E::fold_pair(b[i], d[i], r);
        a[i] = left;
        b[i] = right;
        E::acc_square(&mut squares, left);
        E::wide_add(&mut linear, left);
        E::acc_square(&mut deltas, right - left);
    }
    xs.truncate(2 * quarter);
    (
        E::acc_value(squares) - E::wide_value(linear),
        E::acc_value(deltas),
    )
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
    let mut q = [E::ZERO; 3];
    for ((xs_lo, xs_hi), &outer) in lo
        .chunks_exact(low.len())
        .zip(hi.chunks_exact(low.len()))
        .zip(high)
    {
        let mut a0 = E::Acc::default();
        let mut a1 = E::Acc::default();
        let mut a2 = E::Acc::default();
        for ((&x, &y), &w) in xs_lo.iter().zip(xs_hi).zip(low) {
            let d = y - x;
            E::acc_product(&mut a0, w, x.square() - x);
            E::acc_product(&mut a2, w, d.square());
            if linear {
                E::acc_product(&mut a1, w, d * (x + x - E::ONE));
            }
        }
        q[0] += outer * E::acc_value(a0);
        q[2] += outer * E::acc_value(a2);
        if linear {
            q[1] += outer * E::acc_value(a1);
        }
    }
    q
}

/// `(c0, c2)` of `sum_a x_a (x_a - 1 + c_a)` in the top variable, for the
/// rounds inside the first core where `c` is the per-address weight.
pub fn weighted_defect_coefficients<E: Field>(xs: &[E], c: &[E]) -> (E, E) {
    assert_eq!(xs.len(), c.len());
    let half = xs.len() / 2;
    let mut c0 = E::Acc::default();
    let mut linear = E::Wide::default();
    let mut c2 = E::Acc::default();
    for a in 0..half {
        let x = xs[a];
        let dx = xs[a + half] - x;
        let dc = c[a + half] - c[a];
        E::acc_square(&mut c0, x);
        E::acc_product(&mut c0, x, c[a]);
        E::wide_add(&mut linear, x);
        E::acc_square(&mut c2, dx);
        E::acc_product(&mut c2, dx, dc);
    }
    (E::acc_value(c0) - E::wide_value(linear), E::acc_value(c2))
}

/// `sum_i a_i b_i` for the rounds' linear terms.
pub fn dot<E: Field>(a: &[E], b: &[E]) -> E {
    assert_eq!(a.len(), b.len());
    let mut acc = E::Acc::default();
    for (&x, &y) in a.iter().zip(b) {
        E::acc_product(&mut acc, x, y);
    }
    E::acc_value(acc)
}

/// Contract a boundary through a core given by its selector bytes.
///
/// `bytes` is laid out `[group][block][input][address]` (see
/// [`crate::planes`]) and `boundary` `[group][output]`. Returns
/// `v[(g * c_in + i) * radix + a] = sum_o boundary[g][o] coeff(g, o, i,
/// a)`, or, with `sum_groups`, `v[i * radix + a]` summed over groups.
///
/// Each block of four outputs gets an 81-entry table of the signed sums of
/// its four boundary values, indexed by the base-3 digits of a selector,
/// so each byte costs one lookup and one unreduced addition.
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
    assert_eq!(boundary.len(), groups * c_out);
    let decode: [u8; 256] = std::array::from_fn(|byte| {
        (0..4).fold(0u8, |s, j| {
            s * 3 + (selector_coefficient(byte as u8, 3 - j) + 1) as u8
        })
    });
    let luts: Vec<[E; 81]> = (0..groups * blocks)
        .map(|gb| {
            let (g, block) = (gb / blocks, gb % blocks);
            let b: [E; 4] = std::array::from_fn(|j| {
                let o = 4 * block + j;
                if o < c_out {
                    boundary[g * c_out + o]
                } else {
                    E::ZERO
                }
            });
            std::array::from_fn(|s| {
                // Digit j (weight 3^j) holds coefficient j plus one.
                let mut v = E::ZERO;
                let mut rest = s;
                for &bj in &b {
                    match rest % 3 {
                        0 => v -= bj,
                        2 => v += bj,
                        _ => {}
                    }
                    rest /= 3;
                }
                v
            })
        })
        .collect();
    let out_groups = if sum_groups { 1 } else { groups };
    let mut out = vec![E::ZERO; out_groups * c_in * radix];
    const TILE: usize = 512;
    let mut wide = vec![E::Wide::default(); TILE.min(radix)];
    for og in 0..out_groups {
        let group_range = if sum_groups { 0..groups } else { og..og + 1 };
        for i in 0..c_in {
            for start in (0..radix).step_by(TILE) {
                let len = TILE.min(radix - start);
                let acc = &mut wide[..len];
                acc.fill(E::Wide::default());
                for g in group_range.clone() {
                    for block in 0..blocks {
                        let lut = &luts[g * blocks + block];
                        let row = &bytes[((g * blocks + block) * c_in + i) * radix + start..][..len];
                        for (w, &byte) in acc.iter_mut().zip(row) {
                            E::wide_add(w, lut[decode[byte as usize] as usize]);
                        }
                    }
                }
                let dst = &mut out[(og * c_in + i) * radix + start..][..len];
                for (d, &w) in dst.iter_mut().zip(acc.iter()) {
                    *d = E::wide_value(w);
                }
            }
        }
    }
    out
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
    let mut h = Vec::with_capacity(channels * radix);
    let mut acc = vec![E::Acc::default(); radix];
    for ch in 0..channels {
        acc.fill(E::Acc::default());
        for (t, &w) in weights.iter().enumerate() {
            let row = &prefix[(ch * tail + t) * radix..][..radix];
            for (x, &p) in acc.iter_mut().zip(row) {
                E::acc_scaled(x, w, p);
            }
        }
        h.extend(acc.iter().map(|&x| E::acc_value(x)));
    }
    h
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
    let bound = input.iter().map(|x| x.unsigned_abs()).max().unwrap_or(0);
    if (bound as u128) * (k as u128) >= 1 << 31 {
        return crate::reference::dense_layer(groups, c_in, c_out, radix, coeffs, input, out);
    }
    assert_eq!(coeffs.len(), groups * c_out * k);
    let remaining = input.len() / (groups * c_in);
    assert_eq!(input.len(), groups * c_in * remaining);
    let next = remaining / radix;
    assert_eq!(out.len(), groups * c_out * next);
    let wide: Vec<i32> = coeffs.iter().map(|&c| i32::from(c)).collect();
    let mut row = vec![0i32; k];
    for g in 0..groups {
        for rem in 0..next {
            for i in 0..c_in {
                let src = &input[(g * c_in + i) * remaining + rem * radix..][..radix];
                for (d, &x) in row[i * radix..][..radix].iter_mut().zip(src) {
                    *d = x as i32;
                }
            }
            for o in 0..c_out {
                let c = &wide[(g * c_out + o) * k..][..k];
                let s: i32 = c.iter().zip(&row).map(|(&c, &x)| c * x).sum();
                out[(g * c_out + o) * next + rem] = i64::from(s);
            }
        }
    }
}

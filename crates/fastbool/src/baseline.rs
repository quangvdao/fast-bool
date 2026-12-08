//! The baseline Booleanity check: an eq-weighted zero-check
//!
//! ```text
//! 0 = sum_a eq(tau, a) s(a) (s(a) - 1),
//! ```
//!
//! for comparison with FastBool. Each round sends the cubic
//! `eq1(tau_j, z) q(z)` scaled by the bound `eq` prefix (Gruen's
//! factoring), where `q` is quadratic.
//!
//! The prover follows the fastest variant we know for a Boolean source:
//!
//! 1. Gather, for each position `t < n / 2^k`, the `2^k`-bit pattern of
//!    the source bits `s[u n / 2^k + t]` over the top `k` address bits `u`
//!    (`k` is 3 or 4).
//! 2. Weight the patterns by `eq` over the remaining bits into a
//!    histogram. `x (x - 1)` is unchanged under `x -> 1 - x`, so a pattern
//!    and its complement share one bin: 128 bins for `k = 3`, 32,768 for
//!    `k = 4`.
//! 3. Answer the first `k` rounds from the histogram, after summing it
//!    down to the endpoint patterns each round reads. For `k = 4` the
//!    prover sums the histogram down one level at a time and takes the
//!    last round's linear coefficient from the running claim.
//! 4. Answer round `k + 1` from pairs of patterns, reading each folded
//!    value and its defect from `2^(2^k)`-entry tables, and fold the pairs
//!    through two more such tables into `n / 2^(k+1)` field elements. The
//!    prover never stores the `n / 2^k` folded values. For `k = 3` without
//!    AVX-512 IFMA, it reads each squared difference of a pair from one
//!    table of `3^8` entries instead.
//! 5. Run the remaining rounds densely with split `eq` tables. The linear
//!    coefficient of `q` follows from the running claim, so each pair costs
//!    two products instead of three.
//! 6. For `MIN_TELESCOPE_DEPTH` to `MAX_TELESCOPE_DEPTH` dense rounds, take the constant
//!    coefficient from per-block defect sums instead of per pair. Folding
//!    `x, y` into `z = (1 - r) x + r y` gives
//!    `z(z - 1) = (1 - r) x(x - 1) + r y(y - 1) - r(1 - r) (y - x)^2`, and
//!    each round already sums `(y - x)^2` per block for its quadratic
//!    coefficient. Sub-block histograms give the first defect sums.
use crate::sumcheck::{eq_table, OpeningClaim};
use crate::timing::Timings;
use crate::transcript::Transcript;
use crate::witness::{BitVec, Witness};
use crate::Error;
use fastbool_field::{Field, Prime};
use fastbool_kernels::{bits, dispatch, field, par};

/// The smallest `log_n` at which the default prover answers four rounds
/// from the pattern histogram (16-bit patterns, 2^15 bins, 65,536-entry
/// table), leaving `n / 16` field elements for the dense rounds. Below it,
/// the prover answers three rounds (8-bit patterns, 128 bins): building and
/// summing down 2^15 bins then costs more than the round it saves. The
/// three-round startup was 1.6 to 2.9 times as fast at `n <= 2^22` on both
/// the EPYC and the M4 Max. At `n = 2^23`, four rounds were 22% faster on the
/// EPYC and 9% slower on the M4 Max; from `n = 2^24`, four rounds were
/// faster on both.
pub const FOUR_ROUND_MIN_LOG_N: usize = 23;

/// Rounds the default prover answers from the pattern histogram for a
/// source of length `2^log_n`.
pub fn pattern_rounds(log_n: usize) -> usize {
    if log_n >= FOUR_ROUND_MIN_LOG_N {
        4
    } else {
        3
    }
}

/// Address bits covered by the inner `eq` table of the dense rounds.
const LOW_BITS: usize = 12;

/// Address bits covered by the inner `eq` table of a histogram with
/// 32,768 bins. Each block of `2^WIDE_LOW_BITS` patterns ends with one
/// multiplication per bin, so blocks much longer than the bin count keep
/// those multiplications rare: at `n = 2^30`, blocks of `2^20` patterns
/// make the histogram about five times faster than blocks of `2^16`.
const WIDE_LOW_BITS: usize = 20;

/// The baseline messages, without the commitment opening.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BaselineProof<P: Prime> {
    /// `(c0, c2, c3)` of each cubic round polynomial; `c1` is implied.
    pub rounds: Vec<[P::E; 3]>,
    /// The claimed `s~(point)`.
    pub terminal: P::E,
}

/// The base-three encoding of the eight 0/1 digits in a byte.
const TERNARY_INDEX: [usize; 256] = {
    let mut codes = [0; 256];
    let mut i = 1;
    while i < 256 {
        codes[i] = 3 * codes[i / 2] + (i & 1);
        i += 1;
    }
    codes
};

/// Differences between two eight-bit subset sums have digits in {-1,0,1}.
/// Tabulate their squares once the pair round has enough lookups to reuse them.
fn squared_differences<E: Field>(weights: &[E]) -> Vec<E> {
    debug_assert_eq!(weights.len(), 8);
    let mut table = vec![E::ZERO; 6561];
    let mut stride = 1;
    for &w in weights {
        for i in 0..stride {
            let v = table[i];
            table[i + 2 * stride] = v + w;
            table[i + stride] = v;
            table[i] = v - w;
        }
        stride *= 3;
    }
    for v in &mut table {
        *v = v.square();
    }
    table
}

/// The bits of `2^k` source slices at one position: `u8` for `k = 3`,
/// `u16` for `k = 4`.
pub trait Pattern: Copy + Send + Sync + Into<usize> {
    /// Rounds the pattern covers.
    const ROUNDS: usize;
    /// The smaller of the pattern and its complement.
    fn class(self) -> usize;
    /// Accumulate `weights[i]` into `bins[patterns[i].class()]`.
    fn accumulate_histogram<E: Field>(patterns: &[Self], weights: &[E], bins: &mut [E::Wide]);
    /// View a pattern slice as `&[u8]` when `Self` is `u8`.
    fn as_u8_slice(_patterns: &[Self]) -> Option<&[u8]> {
        None
    }
    /// View a pattern slice as `&[u16]` when `Self` is `u16`.
    fn as_u16_slice(_patterns: &[Self]) -> Option<&[u16]> {
        None
    }
}

impl Pattern for u8 {
    const ROUNDS: usize = 3;
    #[inline(always)]
    fn class(self) -> usize {
        usize::from(self.min(!self))
    }
    #[inline]
    fn accumulate_histogram<E: Field>(patterns: &[Self], weights: &[E], bins: &mut [E::Wide]) {
        for (&p, &w) in patterns.iter().zip(weights) {
            E::wide_add(&mut bins[p.class()], w);
        }
    }
    #[inline(always)]
    fn as_u8_slice(patterns: &[Self]) -> Option<&[u8]> {
        Some(patterns)
    }
}

impl Pattern for u16 {
    const ROUNDS: usize = 4;
    #[inline(always)]
    fn class(self) -> usize {
        usize::from(self.min(!self))
    }
    #[inline]
    fn accumulate_histogram<E: Field>(patterns: &[Self], weights: &[E], bins: &mut [E::Wide]) {
        dispatch::histogram_add_u16(patterns, weights, bins);
    }
    #[inline(always)]
    fn as_u16_slice(patterns: &[Self]) -> Option<&[u16]> {
        Some(patterns)
    }
}

/// `(1 - t)(1 - r) + t r`.
fn eq1<E: Field>(t: E, r: E) -> E {
    let tr = t * r;
    E::ONE - t - r + tr + tr
}

/// `eq(tau, .)` split into a high and a low table, so that
/// `eq(tau, i) = high[i / low.len()] * low[i % low.len()]`, with at most
/// `2^low_bits` low entries.
fn split_eq<E: Field>(tau: &[E], low_bits: usize) -> (Vec<E>, Vec<E>) {
    let k = tau.len() - low_bits.min(tau.len());
    (eq_table(&tau[..k]), eq_table(&tau[k..]))
}

/// Maximum number of post-pattern rounds whose `q[0]` defect sums are
/// derived by telescoping from sub-block histograms instead of computed
/// per pair.
const MAX_TELESCOPE_DEPTH: usize = 6;

/// Minimum telescoping depth whenever the pair round runs. Without
/// telescoping, the pair round computes the constant coefficient per pair
/// and reads the full `2^(2^k)`-entry table instead of two 256-entry ones.
/// At `n = 2^24` on the EPYC, depth 2 made the baseline about twice as fast
/// as depth 0.
const MIN_TELESCOPE_DEPTH: usize = 2;

/// Sub-block histograms `sub[q][bin]` weighted by `eq(tau_tail[depth..])`
/// over the `2^depth` contiguous blocks of `patterns`, plus the combined
/// histogram `h[bin] = sum_q eq(tau_tail[..depth], q) * sub[q][bin]`.
/// When `depth == 0`, returns `(h, Vec::new())`.
fn histogram_split<E: Field, Pt: Pattern>(
    patterns: &[Pt],
    tau_tail: &[E],
    depth: usize,
) -> (Vec<E>, Vec<E>) {
    let bins = 1usize << ((1 << Pt::ROUNDS) - 1);
    let low_bits = if bins <= 128 {
        LOW_BITS
    } else {
        let per_thread = patterns.len() / (2 * par::threads());
        (per_thread.max(1).ilog2() as usize).clamp(16, WIDE_LOW_BITS)
    };
    if depth == 0 {
        let (high, low) = split_eq(tau_tail, low_bits);
        let block = low.len();
        let h = par::map_reduce(
            high.len(),
            par::chunk_len(high.len(), 1, 1),
            || vec![E::ZERO; bins],
            |range| {
                let mut h = vec![E::ZERO; bins];
                let mut local = vec![E::Wide::default(); bins];
                for u in range {
                    Pt::accumulate_histogram(&patterns[u * block..][..block], &low, &mut local);
                    for (bin, sum) in h.iter_mut().zip(local.iter_mut()) {
                        *bin += high[u] * E::wide_value(*sum);
                        *sum = E::Wide::default();
                    }
                }
                h
            },
            add_vectors,
        );
        return (h, Vec::new());
    }
    let num_sub = 1usize << depth;
    let sub_len = patterns.len() >> depth;
    let top_w = eq_table(&tau_tail[..depth]);
    let (high_sub, low) = split_eq(&tau_tail[depth..], low_bits.min(tau_tail.len() - depth));
    let block = low.len();
    let mut sub_h = vec![E::ZERO; num_sub * bins];
    let chunk_subs = par::chunk_len(num_sub, 1, 1);
    let patterns16 = Pt::as_u16_slice(patterns).filter(|_| high_sub.len() == 1);
    let h = par::chunks_mut(
        &mut sub_h,
        chunk_subs * bins,
        || vec![E::ZERO; bins],
        |start_elem, piece| {
            let start_q = start_elem / bins;
            let count_q = piece.len() / bins;
            let mut h = vec![E::ZERO; bins];
            if let Some(pat16) = patterns16 {
                for (dq, dst) in piece.chunks_exact_mut(bins).enumerate() {
                    let q = start_q + dq;
                    let q_base = q * sub_len;
                    dispatch::histogram_add_u16_direct(&pat16[q_base..][..block], &low, dst);
                    let tw = top_w[q];
                    for (h_bin, &s_bin) in h.iter_mut().zip(dst.iter()) {
                        *h_bin += tw * s_bin;
                    }
                }
                return h;
            }
            let mut local = vec![E::Wide::default(); bins];
            for dq in 0..count_q {
                let q = start_q + dq;
                let dst = &mut piece[dq * bins..(dq + 1) * bins];
                let q_base = q * sub_len;
                if high_sub.len() == 1 {
                    Pt::accumulate_histogram(&patterns[q_base..][..block], &low, &mut local);
                    let tw = top_w[q];
                    for ((h_bin, s_bin), sum) in
                        h.iter_mut().zip(dst.iter_mut()).zip(local.iter_mut())
                    {
                        let val = E::wide_value(*sum);
                        *sum = E::Wide::default();
                        *s_bin = val;
                        *h_bin += tw * val;
                    }
                } else {
                    for (u, &hu) in high_sub.iter().enumerate() {
                        Pt::accumulate_histogram(
                            &patterns[q_base + u * block..][..block],
                            &low,
                            &mut local,
                        );
                        if u == 0 {
                            for (s_bin, sum) in dst.iter_mut().zip(local.iter_mut()) {
                                *s_bin = hu * E::wide_value(*sum);
                                *sum = E::Wide::default();
                            }
                        } else {
                            for (s_bin, sum) in dst.iter_mut().zip(local.iter_mut()) {
                                *s_bin += hu * E::wide_value(*sum);
                                *sum = E::Wide::default();
                            }
                        }
                    }
                    let tw = top_w[q];
                    for (h_bin, &s_bin) in h.iter_mut().zip(dst.iter()) {
                        *h_bin += tw * s_bin;
                    }
                }
            }
            h
        },
        add_vectors,
    );
    (h, sub_h)
}

fn add_vectors<E: Field>(mut a: Vec<E>, b: Vec<E>) -> Vec<E> {
    for (x, y) in a.iter_mut().zip(b) {
        *x += y;
    }
    a
}

/// `(q0, q1, q2)` for pattern round `j = r.len() < k`, given the bound
/// challenges `r` and the weights `tau_mid = tau[j + 1..k]`.
///
/// At round `j` one position of the remaining bits reads only `2^(j + 1)`
/// of the `2^k` slices: the bound prefix and the current bit. So first sum
/// the histogram down to those endpoint patterns, weighted by `eq(tau_mid)`
/// (complementing both endpoints keeps `x (x - 1)`), and only then do field
/// multiplications.
fn histogram_q<E: Field>(h: &[E], rounds: usize, r: &[E], tau_mid: &[E]) -> [E; 3] {
    debug_assert_eq!(r.len() + 1 + tau_mid.len(), rounds);
    let prefix_weights = eq_table(r);
    let mid_weights = eq_table(tau_mid);
    let prefix_len = prefix_weights.len();
    let after = mid_weights.len();
    let endpoint_bits = 2 * prefix_len;
    let mask = (1usize << endpoint_bits) - 1;
    let bins = 1usize << (endpoint_bits - 1);
    let combined;
    let endpoints: &[E] = if after == 1 {
        // In the last pattern round the slice order already is
        // [prefix][current bit].
        h
    } else {
        let mut sum = vec![E::ZERO; bins];
        let mut local = vec![E::Wide::default(); bins];
        for (a, &wa) in mid_weights.iter().enumerate() {
            local.fill(E::Wide::default());
            for (p, &weight) in h.iter().enumerate() {
                let mut e = 0;
                for u in 0..endpoint_bits {
                    e |= ((p >> (u * after + a)) & 1) << u;
                }
                E::wide_add(&mut local[e.min(e ^ mask)], weight);
            }
            for (total, &w) in sum.iter_mut().zip(&local) {
                *total += wa * E::wide_value(w);
            }
        }
        combined = sum;
        &combined
    };
    if prefix_len == 1 {
        // Classes (0, 0) and (1, 0): only the mismatch contributes.
        let mismatch = endpoints[1];
        return [E::ZERO, -mismatch, mismatch];
    }
    let mut values = vec![E::ZERO; 1 << prefix_len];
    for p in 1..values.len() {
        values[p] = values[p & (p - 1)] + prefix_weights[p.trailing_zeros() as usize];
    }
    let mut q = [E::ZERO; 3];
    for (e, &weight) in endpoints.iter().enumerate() {
        if weight.is_zero() {
            continue;
        }
        let (mut xp, mut yp) = (0, 0);
        for u in 0..prefix_len {
            xp |= ((e >> (2 * u)) & 1) << u;
            yp |= ((e >> (2 * u + 1)) & 1) << u;
        }
        let x = values[xp];
        let d = values[yp] - x;
        q[0] += weight * (x.square() - x);
        q[1] += weight * d * (x + x - E::ONE);
        q[2] += weight * d.square();
    }
    q
}

/// Extract even bits (0, 2, 4, 6) of a byte into bits 0..4.
const EVEN4: [u8; 256] = {
    let mut t = [0u8; 256];
    let mut i = 0;
    while i < 256 {
        let b = i as u8;
        t[i] = (b & 1) | ((b >> 1) & 2) | ((b >> 2) & 4) | ((b >> 3) & 8);
        i += 1;
    }
    t
};

/// Extract odd bits (1, 3, 5, 7) of a byte into bits 0..4.
const ODD4: [u8; 256] = {
    let mut t = [0u8; 256];
    let mut i = 0;
    while i < 256 {
        let b = i as u8;
        t[i] = ((b >> 1) & 1) | ((b >> 2) & 2) | ((b >> 3) & 4) | ((b >> 4) & 8);
        i += 1;
    }
    t
};

/// Marginalize a `2m`-bit pattern histogram (`2^(2m-1)` bins) down to an
/// `m`-bit pattern histogram (`2^(m-1)` bins) by contracting the interleaved
/// even/odd bit positions with `[1 - tau_bit, tau_bit]`.
fn collapse_histogram<E: Field>(h: &[E], tau_bit: E) -> Vec<E> {
    let out_bits = (h.len().trailing_zeros() as usize).div_ceil(2);
    let mask = (1usize << out_bits) - 1;
    let out_bins = 1usize << (out_bits - 1);
    let mut loc0 = vec![E::Wide::default(); out_bins];
    let mut loc1 = vec![E::Wide::default(); out_bins];
    if out_bits == 8 {
        for (p, &w) in h.iter().enumerate() {
            let e0 = usize::from(EVEN4[p & 0xFF]) | (usize::from(EVEN4[p >> 8]) << 4);
            let e1 = usize::from(ODD4[p & 0xFF]) | (usize::from(ODD4[p >> 8]) << 4);
            E::wide_add(&mut loc0[e0.min(e0 ^ mask)], w);
            E::wide_add(&mut loc1[e1.min(e1 ^ mask)], w);
        }
    } else {
        for (p, &w) in h.iter().enumerate() {
            let e0 = usize::from(EVEN4[p]);
            let e1 = usize::from(ODD4[p]);
            E::wide_add(&mut loc0[e0.min(e0 ^ mask)], w);
            E::wide_add(&mut loc1[e1.min(e1 ^ mask)], w);
        }
    }
    let w0 = E::ONE - tau_bit;
    let w1 = tau_bit;
    (0..out_bins)
        .map(|i| w0 * E::wide_value(loc0[i]) + w1 * E::wide_value(loc1[i]))
        .collect()
}

/// `(q0, q1, q2)` for pattern round `j = r.len() < k`, given the
/// pre-collapsed endpoint histogram `endpoints` (`2^(2^(j+1) - 1)` bins),
/// the bound challenges `r`, and the running sumcheck state for `q1` recovery.
fn histogram_round_q<E: Field>(endpoints: &[E], r: &[E], prefix: E, claim: E, t: E) -> [E; 3] {
    let Some(inverse) = (r.len() == 3).then(|| (prefix * t).inverse()).flatten() else {
        return histogram_q(endpoints, r.len() + 1, r, &[]);
    };
    let values = subset_sums(&eq_table(r));
    let val_arr: &[E; 256] = values.as_slice().try_into().unwrap();
    let (q0, q2) = par::map_reduce(
        endpoints.len(),
        par::chunk_len(endpoints.len(), 1 << 12, 1),
        || (E::ZERO, E::ZERO),
        |range| {
            let mut xp_sum = [E::Wide::default(); 256];
            let mut xps = [0u8; 256];
            let mut yps = [0u8; 256];
            let mut q2_acc = E::ZERO;
            let mut pos = range.start;
            while pos < range.end {
                let len = (range.end - pos).min(256);
                for k in 0..len {
                    let e = pos + k;
                    let xp = EVEN4[e & 0xFF] | (EVEN4[e >> 8] << 4);
                    let yp = ODD4[e & 0xFF] | (ODD4[e >> 8] << 4);
                    xps[k] = xp;
                    yps[k] = yp;
                    E::wide_add(&mut xp_sum[usize::from(xp)], endpoints[e]);
                }
                q2_acc += dispatch::pair_q2_u8_block(
                    &xps[..len],
                    &yps[..len],
                    &endpoints[pos..pos + len],
                    val_arr,
                );
                pos += len;
            }
            let mut a0 = E::Acc::default();
            for xp in 0..256 {
                let x = val_arr[xp];
                E::acc_product(&mut a0, E::wide_value(xp_sum[xp]), x.square() - x);
            }
            (E::acc_value(a0), q2_acc)
        },
        |(a0, a2), (b0, b2)| (a0 + b0, a2 + b2),
    );
    let q1 = (claim - prefix * q0) * inverse - q2;
    [q0, q1, q2]
}

/// The folded source after the pattern rounds: `xs[t] = sum_u eq(r, u)
/// bit u of patterns[t]`, through a subset-sum table over all patterns.
fn materialize<E: Field, Pt: Pattern>(patterns: &[Pt], r: &[E]) -> Vec<E> {
    let table = pattern_table(r);
    par::collect(
        patterns.len(),
        par::chunk_len(patterns.len(), 1 << 14, 1),
        |range, xs| xs.extend(patterns[range].iter().map(|&p| table[p.into()])),
    )
}

/// `table[p] = sum_u eq(r, u) bit u of p` for every pattern `p`.
fn pattern_table<E: Field>(r: &[E]) -> Vec<E> {
    subset_sums(&eq_table(r))
}

/// All subset sums in bit-mask order, with one addition for each nonzero mask.
fn subset_sums<E: Field>(weights: &[E]) -> Vec<E> {
    let mut table = vec![E::ZERO; 1 << weights.len()];
    fill_subset_sums(weights, &mut table);
    table
}

fn fill_subset_sums<E: Field>(weights: &[E], table: &mut [E]) {
    for (bit, &weight) in weights.iter().enumerate() {
        let half = 1 << bit;
        let (lo, hi) = table[..2 * half].split_at_mut(half);
        for (dst, &x) in hi.iter_mut().zip(lo.iter()) {
            *dst = x + weight;
        }
    }
}

/// The pair round below builds four tables over all `2^(2^k)` patterns, so
/// it pays off only when there are many more patterns than table entries.
/// With fewer than `PAIR_ROUND_RATIO` patterns per entry (`n < 2^23` for
/// `k = 4`), the prover materializes the `n / 2^k` values instead, which
/// was faster at `n <= 2^22` on the M4 Max.
const PAIR_ROUND_RATIO: usize = 8;

/// Both the scalar and IFMA kernels on the EPYC benefit from fusing the
/// next quadratic sum into the fold. The M4 Max runs the two passes faster separately.
const FUSE_DENSE_ROUNDS: bool = cfg!(target_arch = "x86_64");

/// Advance per-block defect sums `D_j` (length `2 * half`) to `D_{j+1}`
/// (length `half`) using the identity for `z = (1 - r) x + r y`:
/// `z(z - 1) = (1 - r) x(x - 1) + r y(y - 1) - r(1 - r) (y - x)^2`.
fn advance_defects<E: Field>(defects: &[E], s_blocks: &[E], r: E) -> Vec<E> {
    let half = s_blocks.len();
    if half <= 1 {
        return Vec::new();
    }
    let one_minus_r = E::ONE - r;
    let r_prod = r * one_minus_r;
    (0..half)
        .map(|u| one_minus_r * defects[u] + r * defects[u + half] - r_prod * s_blocks[u])
        .collect()
}

/// Split a 16-weight table into two 256-entry L1D-resident tables (`lo` for
/// bits `0..8`, `hi` for bits `8..16`) so `table[p] = lo[p & 0xFF] + hi[p >> 8]`.
fn split_pattern_tables<E: Field>(weights: &[E]) -> ([E; 256], [E; 256]) {
    assert_eq!(weights.len(), 16);
    let mut halves = ([E::ZERO; 256], [E::ZERO; 256]);
    fill_subset_sums(&weights[..8], &mut halves.0);
    fill_subset_sums(&weights[8..], &mut halves.1);
    halves
}

/// The first round after the pattern rounds, computed from pairs of pattern
/// IDs, then the remaining rounds over a table of `patterns.len() / 2` field
/// elements. The round reads each value and its defect from a table over all
/// patterns, so the prover never writes the `patterns.len()`-element table
/// that [`materialize`] would. If the claim's linear coefficient cannot be
/// derived (a zero `prefix * tau[j]`), or if there are fewer than
/// `min_patterns` patterns, it falls back to [`materialize`] and the
/// ordinary dense rounds, which give the same messages.
fn dense_patterns<F, E, Pt, T>(
    state: &mut Rounds<'_, E, T>,
    patterns: Vec<Pt>,
    sub_h: Vec<E>,
    telescope_depth: usize,
    min_patterns: usize,
) -> E
where
    F: fastbool_field::PrimeField,
    E: fastbool_field::ExtensionField<F>,
    Pt: Pattern,
    T: Transcript,
{
    let j = state.point.len();
    let t = state.tau[j];
    let inverse = (state.prefix * t).inverse();
    let Some(inverse) = inverse.filter(|_| patterns.len() >= min_patterns) else {
        drop(sub_h);
        let xs = materialize(&patterns, &state.point);
        drop(patterns);
        return state.dense::<F>(xs, Vec::new(), None);
    };
    let (lo, hi) = patterns.split_at(patterns.len() / 2);
    let pairs8 = if Pt::ROUNDS == 3 && dispatch::has_pair_u8_simd::<E>() {
        Pt::as_u8_slice(lo).zip(Pt::as_u8_slice(hi))
    } else {
        None
    };
    let pairs16 = if Pt::ROUNDS == 4 {
        Pt::as_u16_slice(lo).zip(Pt::as_u16_slice(hi))
    } else {
        None
    };

    // For the first pair sum, both machines benefit from two 256-entry
    // tables. Without telescoping, the defect lookup needs the full table.
    let mut weights = eq_table(&state.point);
    let split_t = (pairs16.is_some() && telescope_depth > 0)
        .then(|| split_pattern_tables(&weights));
    let full_table = split_t.is_none().then(|| subset_sums(&weights));

    let (q, next_defects) = if telescope_depth >= 1 {
        let bins = 1usize << ((1 << Pt::ROUNDS) - 1);
        let half_defect: Vec<E> = if let Some((t_lo, t_hi)) = &split_t {
            (0..bins)
                .map(|p| {
                    let x = t_lo[p & 0xFF] + t_hi[p >> 8];
                    x.square() - x
                })
                .collect()
        } else {
            full_table.as_ref().unwrap()[..bins]
                .iter()
                .map(|&x| x.square() - x)
                .collect()
        };
        let num_sub = 1usize << telescope_depth;
        let defects = par::collect(num_sub, par::chunk_len(num_sub, 1, 1), |range, out| {
            for q in range {
                out.push(field::dot(&sub_h[q * bins..(q + 1) * bins], &half_defect));
            }
        });
        drop(sub_h);
        drop(half_defect);
        let half_blocks = num_sub / 2;
        let top_w = eq_table(&state.tau[j + 1..j + telescope_depth]);
        let (high_sub, low) = split_eq(&state.tau[j + telescope_depth..], LOW_BITS);
        let sub_high = high_sub.len();
        let block = low.len();
        let total_outer = half_blocks * sub_high;
        let diff_table = (Pt::ROUNDS == 3 && pairs8.is_none() && lo.len() >= 1 << 15)
            .then(|| squared_differences(&weights));
        let s_blocks = par::map_reduce(
            total_outer,
            par::chunk_len(total_outer, 4, 1),
            || vec![E::ZERO; half_blocks],
            |range| {
                let mut sums = vec![E::ZERO; half_blocks];
                if let (Some((t_lo, t_hi)), Some((lo16, hi16))) = (&split_t, pairs16) {
                    for idx in range {
                        let b = idx / sub_high;
                        let u = idx % sub_high;
                        let base = idx * block;
                        let s2 = dispatch::pair_q2_split16_block(
                            &lo16[base..][..block],
                            &hi16[base..][..block],
                            &low,
                            t_lo,
                            t_hi,
                        );
                        sums[b] += high_sub[u] * s2;
                    }
                } else if let Some((lo8, hi8)) = pairs8 {
                    let table: &[E; 256] =
                        full_table.as_ref().unwrap().as_slice().try_into().unwrap();
                    for idx in range {
                        let b = idx / sub_high;
                        let u = idx % sub_high;
                        let base = idx * block;
                        let s2 = dispatch::pair_q2_u8_block(
                            &lo8[base..][..block],
                            &hi8[base..][..block],
                            &low,
                            table,
                        );
                        sums[b] += high_sub[u] * s2;
                    }
                } else if let Some(squares) = &diff_table {
                    let center = squares.len() / 2;
                    for idx in range {
                        let base = idx * block;
                        let mut a2 = E::Acc::default();
                        let pairs = lo[base..][..block].iter().zip(&hi[base..][..block]);
                        for ((&l, &h), &w) in pairs.zip(&low) {
                            let key = center + TERNARY_INDEX[h.into()] - TERNARY_INDEX[l.into()];
                            E::acc_product(&mut a2, w, squares[key]);
                        }
                        sums[idx / sub_high] += high_sub[idx % sub_high] * E::acc_value(a2);
                    }
                } else {
                    let table = full_table.as_ref().unwrap();
                    for idx in range {
                        let b = idx / sub_high;
                        let u = idx % sub_high;
                        let base = idx * block;
                        let (ls, hs) = (&lo[base..][..block], &hi[base..][..block]);
                        let mut a2 = E::Acc::default();
                        for ((&l, &h), &w) in ls.iter().zip(hs).zip(&low) {
                            let d = table[h.into()] - table[l.into()];
                            E::acc_product(&mut a2, w, d.square());
                        }
                        sums[b] += high_sub[u] * E::acc_value(a2);
                    }
                }
                sums
            },
            add_vectors,
        );
        let q0 = field::dot(&top_w, &defects[..half_blocks]);
        let q2 = field::dot(&top_w, &s_blocks);
        let q1 = (state.claim - state.prefix * q0) * inverse - q2;
        ([q0, q1, q2], Some((defects, s_blocks)))
    } else {
        drop(sub_h);
        let table = full_table.as_ref().unwrap();
        let defect: Vec<_> = table.iter().map(|&x| x.square() - x).collect();
        let (high, low) = split_eq(&state.tau[j + 1..], LOW_BITS);
        let block = low.len();
        let mut q = par::map_reduce(
            high.len(),
            par::chunk_len(high.len(), 4, 1),
            || [E::ZERO; 3],
            |range| {
                let mut q = [E::ZERO; 3];
                for u in range {
                    let (ls, hs) = (&lo[u * block..][..block], &hi[u * block..][..block]);
                    let mut a0 = E::Acc::default();
                    let mut a2 = E::Acc::default();
                    for ((&l, &h), &w) in ls.iter().zip(hs).zip(&low) {
                        let l = l.into();
                        let d = table[h.into()] - table[l];
                        E::acc_product(&mut a0, w, defect[l]);
                        E::acc_product(&mut a2, w, d.square());
                    }
                    q[0] += high[u] * E::acc_value(a0);
                    q[2] += high[u] * E::acc_value(a2);
                }
                q
            },
            |a, b| [a[0] + b[0], a[1] + b[1], a[2] + b[2]],
        );
        q[1] = (state.claim - state.prefix * q[0]) * inverse - q[2];
        (q, None)
    };
    let r = state.send::<F>(q);
    let defects = match next_defects {
        Some((defects, s_blocks)) => advance_defects(&defects, &s_blocks, r),
        None => Vec::new(),
    };
    drop(full_table);
    let right_weights: Vec<_> = weights.iter().map(|&w| r * w).collect();
    for (w, &right) in weights.iter_mut().zip(&right_weights) {
        *w -= right;
    }

    // On x86-64 without AVX-512 IFMA (AVX2 and portable), answering Round 5
    // directly from four pattern quarters using 16 KiB split tables and
    // deferring dense materialization to Round 6 (length `n / 64`, half the
    // memory and zero Round-5 fold multiplications) is ~20% faster. On M4 Max
    // and AVX-512 IFMA, materializing at Round 4->5 (fused on IFMA) is faster.
    let j5 = state.point.len();
    let inv5 = (state.prefix * state.tau[j5]).inverse();
    let defer_r5_enabled =
        cfg!(target_arch = "x86_64") && !dispatch::has_pair_u8_simd::<E>();
    let can_defer_r5 = defer_r5_enabled
        && pairs16.is_some()
        && defects.len() >= 2
        && lo.len() >= 4
        && lo.len().is_multiple_of(2)
        && inv5.is_some();

    if let (Some((lo16, hi16)), Some(inverse5)) = (pairs16.filter(|_| can_defer_r5), inv5) {
        let (l_lo, l_hi) = split_pattern_tables(&weights);
        let (r_lo, r_hi) = split_pattern_tables(&right_weights);
        let half = lo16.len() / 2;
        let (l0s, l1s) = lo16.split_at(half);
        let (h0s, h1s) = hi16.split_at(half);
        let half_blocks = defects.len() / 2;
        let rem_bits = half_blocks.trailing_zeros() as usize;
        let top_w = eq_table(&state.tau[j5 + 1..j5 + 1 + rem_bits]);
        let (high_sub, low5) = split_eq(&state.tau[j5 + 1 + rem_bits..], LOW_BITS);
        let sub_high = high_sub.len();
        let block = low5.len();
        let total_outer = half_blocks * sub_high;
        let s5_blocks = par::map_reduce(
            total_outer,
            par::chunk_len(total_outer, (1usize << 14).div_ceil(block), 1),
            || vec![E::ZERO; half_blocks],
            |range| {
                let mut sums = vec![E::ZERO; half_blocks];
                for idx in range {
                    let b = idx / sub_high;
                    let u = idx % sub_high;
                    let base = idx * block;
                    let s2 = dispatch::pair2_q2_split16_block(
                        &l0s[base..][..block],
                        &h0s[base..][..block],
                        &l1s[base..][..block],
                        &h1s[base..][..block],
                        &low5,
                        &l_lo,
                        &l_hi,
                        &r_lo,
                        &r_hi,
                    );
                    sums[b] += high_sub[u] * s2;
                }
                sums
            },
            add_vectors,
        );
        let q0 = field::dot(&top_w, &defects[..half_blocks]);
        let q2 = field::dot(&top_w, &s5_blocks);
        let q1 = (state.claim - state.prefix * q0) * inverse5 - q2;
        let r5 = state.send::<F>([q0, q1, q2]);
        let defects = advance_defects(&defects, &s5_blocks, r5);
        let one_minus_r5 = E::ONE - r5;
        let w00: Vec<E> = weights.iter().map(|&w| one_minus_r5 * w).collect();
        let w01: Vec<E> = right_weights.iter().map(|&w| one_minus_r5 * w).collect();
        let w10: Vec<E> = weights.iter().map(|&w| r5 * w).collect();
        let w11: Vec<E> = right_weights.iter().map(|&w| r5 * w).collect();
        let (t00_lo, t00_hi) = split_pattern_tables(&w00);
        let (t01_lo, t01_hi) = split_pattern_tables(&w01);
        let (t10_lo, t10_hi) = split_pattern_tables(&w10);
        let (t11_lo, t11_hi) = split_pattern_tables(&w11);
        let xs = par::collect(half, par::chunk_len(half, 1 << 14, 1), |range, xs| {
            for i in range {
                let (l0, h0) = (usize::from(l0s[i]), usize::from(h0s[i]));
                let (l1, h1) = (usize::from(l1s[i]), usize::from(h1s[i]));
                let v0 = E::sum4(
                    t00_lo[l0 & 0xFF],
                    t00_hi[l0 >> 8],
                    t01_lo[h0 & 0xFF],
                    t01_hi[h0 >> 8],
                );
                let v1 = E::sum4(
                    t10_lo[l1 & 0xFF],
                    t10_hi[l1 >> 8],
                    t11_lo[h1 & 0xFF],
                    t11_hi[h1 >> 8],
                );
                xs.push(v0 + v1);
            }
        });
        drop(patterns);
        return state.dense::<F>(xs, defects, None);
    }

    // Fuse `xs` materialization with Round 5's `eq_weighted_q2_blocks` when
    // Round 5 is telescoped, avoiding a full read pass over `xs`.
    let can_fuse_r5 = defects.len() >= 2
        && lo.len() >= 2
        && lo.len().is_multiple_of(2)
        && inv5.is_some();

    let (xs, cached_s5) = if let Some((lo16, hi16)) = pairs16 {
        let (l_lo, l_hi) = split_pattern_tables(&weights);
        let (r_lo, r_hi) = split_pattern_tables(&right_weights);
        if FUSE_DENSE_ROUNDS && can_fuse_r5 {
            let half = lo.len() / 2;
            let half_blocks = defects.len() / 2;
            let rem_bits = half_blocks.trailing_zeros() as usize;
            let (high_sub, low5) = split_eq(&state.tau[j5 + 1 + rem_bits..], LOW_BITS);
            let sub_high = high_sub.len();
            let block = low5.len();
            let total_outer = half_blocks * sub_high;
            let outer_chunk = par::chunk_len(total_outer, (1usize << 14).div_ceil(block), 1);
            let (xs, s5) = par::collect_halves(
                half,
                outer_chunk * block,
                || vec![E::ZERO; half_blocks],
                |range, xlo, xhi| {
                    let start_idx = range.start / block;
                    let count = range.len() / block;
                    let mut sums = vec![E::ZERO; half_blocks];
                    for di in 0..count {
                        let idx = start_idx + di;
                        let blk = idx / sub_high;
                        let u = idx % sub_high;
                        let p0_off = range.start + di * block;
                        let p1_off = half + p0_off;
                        let s2 = dispatch::pair_fold_q2_split16_block(
                            &lo16[p0_off..][..block],
                            &hi16[p0_off..][..block],
                            &lo16[p1_off..][..block],
                            &hi16[p1_off..][..block],
                            &low5,
                            &l_lo,
                            &l_hi,
                            &r_lo,
                            &r_hi,
                            xlo,
                            xhi,
                        );
                        sums[blk] += high_sub[u] * s2;
                    }
                    sums
                },
                add_vectors,
            );
            (xs, Some(s5))
        } else {
            let xs = par::collect(
                lo.len(),
                par::chunk_len(lo.len(), 1 << 14, 1),
                |range, xs| {
                    let pairs = lo[range.clone()].iter().zip(&hi[range]);
                    xs.extend(pairs.map(|(&l, &h)| {
                        let (lu, hu) = (l.into(), h.into());
                        E::sum4(
                            l_lo[lu & 0xFF],
                            l_hi[lu >> 8],
                            r_lo[hu & 0xFF],
                            r_hi[hu >> 8],
                        )
                    }));
                },
            );
            (xs, None)
        }
    } else if let Some((lo8, hi8)) = pairs8.filter(|_| FUSE_DENSE_ROUNDS && can_fuse_r5) {
        let mut left = [E::ZERO; 256];
        let mut right = [E::ZERO; 256];
        fill_subset_sums(&weights, &mut left);
        fill_subset_sums(&right_weights, &mut right);
        let half = lo.len() / 2;
        let half_blocks = defects.len() / 2;
        let rem_bits = half_blocks.trailing_zeros() as usize;
        let (high_sub, low5) = split_eq(&state.tau[j5 + 1 + rem_bits..], LOW_BITS);
        let sub_high = high_sub.len();
        let block = low5.len();
        let total_outer = half_blocks * sub_high;
        let outer_chunk = par::chunk_len(total_outer, (1usize << 14).div_ceil(block), 1);
        let (xs, s5) = par::collect_halves(
            half,
            outer_chunk * block,
            || vec![E::ZERO; half_blocks],
            |range, xlo, xhi| {
                let start_idx = range.start / block;
                let count = range.len() / block;
                let mut sums = vec![E::ZERO; half_blocks];
                for di in 0..count {
                    let idx = start_idx + di;
                    let blk = idx / sub_high;
                    let u = idx % sub_high;
                    let p0_off = range.start + di * block;
                    let p1_off = half + p0_off;
                    let s2 = dispatch::pair_fold_q2_u8_block(
                        &lo8[p0_off..][..block],
                        &hi8[p0_off..][..block],
                        &lo8[p1_off..][..block],
                        &hi8[p1_off..][..block],
                        &low5,
                        &left,
                        &right,
                        xlo,
                        xhi,
                    );
                    sums[blk] += high_sub[u] * s2;
                }
                sums
            },
            add_vectors,
        );
        (xs, Some(s5))
    } else {
        let left = subset_sums(&weights);
        let right = subset_sums(&right_weights);
        let xs = par::collect(
            lo.len(),
            par::chunk_len(lo.len(), 1 << 14, 1),
            |range, xs| {
                let pairs = lo[range.clone()].iter().zip(&hi[range]);
                xs.extend(pairs.map(|(&l, &h)| left[l.into()] + right[h.into()]));
            },
        );
        (xs, None)
    };
    drop(patterns);
    state.dense::<F>(xs, defects, cached_s5)
}

/// Cubic coefficients of `prefix * eq1(t, z) * q(z)`.
fn cubic<E: Field>(prefix: E, t: E, q: [E; 3]) -> [E; 4] {
    let l0 = (E::ONE - t) * prefix;
    let l1 = (t + t - E::ONE) * prefix;
    [
        l0 * q[0],
        l0 * q[1] + l1 * q[0],
        l0 * q[2] + l1 * q[1],
        l1 * q[2],
    ]
}

fn eval_cubic<E: Field>(c: [E; 4], x: E) -> E {
    c[0] + x * (c[1] + x * (c[2] + x * c[3]))
}

/// Absorb the length and commitment before `tau` is drawn.
/// Absorb `log_n`, the field and the commitment.
fn begin<P: Prime>(log_n: usize, commitment: &[u8], transcript: &mut impl Transcript) {
    let mut bound = (log_n as u64).to_le_bytes().to_vec();
    bound.extend_from_slice(&crate::field_tag::<P>());
    transcript.absorb(b"baseline-parameters", &bound);
    transcript.absorb(b"commitment", commitment);
}

/// The prover's running state: messages, point, `eq` prefix and claim.
struct Rounds<'a, E, T> {
    tau: Vec<E>,
    point: Vec<E>,
    rounds: Vec<[E; 3]>,
    prefix: E,
    claim: E,
    transcript: &'a mut T,
}

impl<E: Field, T: Transcript> Rounds<'_, E, T> {
    /// Send the round polynomial for `q` and return the challenge.
    fn send<F: fastbool_field::PrimeField>(&mut self, q: [E; 3]) -> E
    where
        E: fastbool_field::ExtensionField<F>,
    {
        let t = self.tau[self.point.len()];
        let c = cubic(self.prefix, t, q);
        self.transcript.absorb_fields(b"round", &[c[0], c[2], c[3]]);
        let r = self.transcript.challenge::<F, E>(b"round-challenge");
        self.claim = eval_cubic(c, r);
        self.prefix *= eq1(t, r);
        self.rounds.push([c[0], c[2], c[3]]);
        self.point.push(r);
        r
    }

    /// Run the remaining rounds over the dense table `xs`, using per-block
    /// defect sums `defects` (when non-empty) to skip computing `q[0]` and
    /// on x86-64, fusing each fold with the next round's quadratic or defect sum.
    fn dense<F: fastbool_field::PrimeField>(
        &mut self,
        mut xs: Vec<E>,
        mut defects: Vec<E>,
        mut cached_s: Option<Vec<E>>,
    ) -> E
    where
        E: fastbool_field::ExtensionField<F>,
    {
        let mut cached_q: Option<[E; 3]> = None;
        while xs.len() > 1 {
            let j = self.point.len();
            let t = self.tau[j];
            // claim = prefix (q0 + t (q1 + q2)): recover q1 unless prefix t = 0.
            let inverse = (self.prefix * t).inverse();
            let r = if defects.len() >= 2 {
                if let Some(inverse) = inverse {
                    let half_blocks = defects.len() / 2;
                    let rem_bits = half_blocks.trailing_zeros() as usize;
                    let top_w = eq_table(&self.tau[j + 1..j + 1 + rem_bits]);
                    let s_blocks = cached_s.take().unwrap_or_else(|| {
                        let (high_sub, low) = split_eq(&self.tau[j + 1 + rem_bits..], LOW_BITS);
                        field::eq_weighted_q2_blocks(&xs, &high_sub, &low, half_blocks)
                    });
                    let q0 = field::dot(&top_w, &defects[..half_blocks]);
                    let q2 = field::dot(&top_w, &s_blocks);
                    let q1 = (self.claim - self.prefix * q0) * inverse - q2;
                    let r = self.send::<F>([q0, q1, q2]);
                    defects = advance_defects(&defects, &s_blocks, r);
                    r
                } else {
                    cached_s = None;
                    cached_q = None;
                    defects.clear();
                    let (high, low) = split_eq(&self.tau[j + 1..], LOW_BITS);
                    let q = field::eq_weighted_defect(&xs, &high, &low, true);
                    self.send::<F>(q)
                }
            } else {
                cached_s = None;
                defects.clear();
                let mut q = cached_q.take().unwrap_or_else(|| {
                    let (high, low) = split_eq(&self.tau[j + 1..], LOW_BITS);
                    field::eq_weighted_defect(&xs, &high, &low, inverse.is_none())
                });
                if let Some(inverse) = inverse {
                    q[1] = (self.claim - self.prefix * q[0]) * inverse - q[2];
                }
                self.send::<F>(q)
            };
            if FUSE_DENSE_ROUNDS && xs.len() >= 4 {
                let j_next = self.point.len();
                let has_inverse = !self.prefix.is_zero() && !self.tau[j_next].is_zero();
                if defects.len() >= 2 && has_inverse {
                    let half_blocks = defects.len() / 2;
                    let rem_bits = half_blocks.trailing_zeros() as usize;
                    let (high_sub, low) = split_eq(&self.tau[j_next + 1 + rem_bits..], LOW_BITS);
                    cached_s = Some(field::fold_eq_weighted_q2_blocks(
                        &mut xs,
                        r,
                        &high_sub,
                        &low,
                        half_blocks,
                    ));
                } else {
                    defects.clear();
                    let (high, low) = split_eq(&self.tau[j_next + 1..], LOW_BITS);
                    cached_q = Some(field::fold_eq_weighted_defect(
                        &mut xs,
                        r,
                        &high,
                        &low,
                        !has_inverse,
                    ));
                }
            } else {
                field::fold(&mut xs, r);
            }
        }
        xs[0]
    }
}

fn check_length(n: usize, rounds: usize) -> Result<(), Error> {
    // Each of the 2^rounds slices must hold whole 64-bit words.
    if !n.is_power_of_two() || n < 64 << rounds {
        return Err(Error::Input(format!(
            "a {rounds}-round pattern startup needs a power-of-two length of at least {}",
            64 << rounds
        )));
    }
    Ok(())
}

/// Gather the 8-bit patterns of a byte-per-bit source for the 3-round
/// startup (see [`fastbool_kernels::bits::gather_patterns`]).
pub fn patterns_from_bytes(bytes: &[u8]) -> Result<Vec<u8>, Error> {
    check_length(bytes.len(), 3)?;
    dispatch::gather_patterns(bytes).ok_or_else(|| Error::Input("an entry is not a bit".into()))
}

/// Gather the 16-bit patterns of a byte-per-bit source for the 4-round
/// startup (see [`fastbool_kernels::bits::gather_patterns16`]).
pub fn patterns16_from_bytes(bytes: &[u8]) -> Result<Vec<u16>, Error> {
    check_length(bytes.len(), 4)?;
    dispatch::gather_patterns16(bytes).ok_or_else(|| Error::Input("an entry is not a bit".into()))
}

/// Gather the 8-bit patterns of packed bits for the 3-round startup (see
/// [`fastbool_kernels::bits::gather_patterns_packed`]).
pub fn patterns_from_bits(b: &BitVec) -> Result<Vec<u8>, Error> {
    check_length(b.len(), 3)?;
    Ok(bits::gather_patterns_packed(b.words(), b.len()))
}

/// Gather the 16-bit patterns of packed bits for the 4-round startup (see
/// [`fastbool_kernels::bits::gather_patterns16_packed`]).
pub fn patterns16_from_bits(b: &BitVec) -> Result<Vec<u16>, Error> {
    check_length(b.len(), 4)?;
    Ok(bits::gather_patterns16_packed(b.words(), b.len()))
}

/// Prove the zero-check for a source of length `2^log_n` given by its
/// patterns, recording `startup` (histogram and pattern rounds) and `dense`
/// (the round read from pairs of patterns, then the remaining rounds) in
/// `timings`.
pub fn prove_patterns_timed<P: Prime, Pt: Pattern>(
    patterns: Vec<Pt>,
    log_n: usize,
    commitment: &[u8],
    transcript: &mut impl Transcript,
    timings: &mut Timings,
) -> Result<(BaselineProof<P>, OpeningClaim<P::E>), Error> {
    let min_patterns = PAIR_ROUND_RATIO << (1 << Pt::ROUNDS);
    let k = Pt::ROUNDS;
    let bins = 1usize << ((1 << k) - 1);
    let target_low = if bins <= 128 { LOW_BITS } else { WIDE_LOW_BITS };
    let telescope_depth = if patterns.len() >= min_patterns {
        log_n
            .saturating_sub(k)
            .saturating_sub(target_low)
            .clamp(MIN_TELESCOPE_DEPTH, MAX_TELESCOPE_DEPTH)
    } else {
        0
    };
    prove_patterns_with::<P, Pt>(
        patterns,
        log_n,
        commitment,
        transcript,
        timings,
        min_patterns,
        telescope_depth,
    )
}

/// [`prove_patterns_timed`] with explicit `min_patterns` and `telescope_depth`.
fn prove_patterns_with<P: Prime, Pt: Pattern>(
    patterns: Vec<Pt>,
    log_n: usize,
    commitment: &[u8],
    transcript: &mut impl Transcript,
    timings: &mut Timings,
    min_patterns: usize,
    telescope_depth: usize,
) -> Result<(BaselineProof<P>, OpeningClaim<P::E>), Error> {
    let k = Pt::ROUNDS;
    let n =
        crate::pow2(log_n).ok_or_else(|| Error::Input(format!("log_n = {log_n} is too large")))?;
    check_length(n, k)?;
    if patterns.len() != 1 << (log_n - k) {
        return Err(Error::Input("patterns do not match the length".into()));
    }
    let telescope_depth = if patterns.len() >= min_patterns {
        telescope_depth.min(log_n - k)
    } else {
        0
    };
    let (mut state, sub_h) = timings.time("startup", || {
        begin::<P>(log_n, commitment, transcript);
        let tau = transcript.challenge_vector::<P::F, P::E>(b"baseline-tau", log_n);
        let (h, sub_h) = histogram_split(&patterns, &tau[k..], telescope_depth);
        let mut state = Rounds {
            tau,
            point: Vec::with_capacity(log_n),
            rounds: Vec::with_capacity(log_n),
            prefix: P::E::ONE,
            claim: P::E::ZERO,
            transcript,
        };
        if k == 4 {
            let mut levels = Vec::with_capacity(k);
            levels.push(h);
            for j in (0..k - 1).rev() {
                let next = collapse_histogram(levels.last().unwrap(), state.tau[j + 1]);
                levels.push(next);
            }
            levels.reverse();
            for (j, endpoints) in levels.iter().enumerate() {
                let q = histogram_round_q(
                    endpoints,
                    &state.point,
                    state.prefix,
                    state.claim,
                    state.tau[j],
                );
                state.send::<P::F>(q);
            }
        } else {
            for j in 0..k {
                let q = histogram_q(&h, k, &state.point, &state.tau[j + 1..k]);
                state.send::<P::F>(q);
            }
        }
        (state, sub_h)
    });
    let terminal = timings.time("dense", || {
        dense_patterns::<P::F, _, _, _>(&mut state, patterns, sub_h, telescope_depth, min_patterns)
    });
    Ok(finish(state, terminal))
}

/// Gather patterns for a `rounds`-round startup (3 or 4) from a
/// byte-per-bit source and prove; see [`prove_patterns_timed`]. The gather
/// counts as `startup`.
pub fn prove_bytes_timed<P: Prime>(
    bytes: &[u8],
    rounds: usize,
    commitment: &[u8],
    transcript: &mut impl Transcript,
    timings: &mut Timings,
) -> Result<(BaselineProof<P>, OpeningClaim<P::E>), Error> {
    let log_n = bytes.len().trailing_zeros() as usize;
    match rounds {
        3 => {
            let patterns = timings.time("startup", || patterns_from_bytes(bytes))?;
            prove_patterns_timed::<P, u8>(patterns, log_n, commitment, transcript, timings)
        }
        4 => {
            let patterns = timings.time("startup", || patterns16_from_bytes(bytes))?;
            prove_patterns_timed::<P, u16>(patterns, log_n, commitment, transcript, timings)
        }
        _ => Err(Error::Input("the pattern startup has 3 or 4 rounds".into())),
    }
}

fn finish<P: Prime, T: Transcript>(
    state: Rounds<'_, P::E, T>,
    terminal: P::E,
) -> (BaselineProof<P>, OpeningClaim<P::E>) {
    state.transcript.absorb_fields(b"terminal", &[terminal]);
    let claim = OpeningClaim {
        point: state.point,
        value: terminal,
    };
    let proof = BaselineProof {
        rounds: state.rounds,
        terminal,
    };
    (proof, claim)
}

/// Prove the baseline zero-check for a committed witness of length
/// `2^log_n`, with a [`pattern_rounds`]-round startup for a Boolean witness
/// long enough for it; see [`prove_reduction_with`].
pub fn prove_reduction<P: Prime>(
    witness: &Witness<P::F>,
    commitment: &[u8],
    transcript: &mut impl Transcript,
) -> Result<(BaselineProof<P>, OpeningClaim<P::E>), Error> {
    let log_n = witness.len().max(1).ilog2() as usize;
    prove_reduction_with::<P>(witness, pattern_rounds(log_n), commitment, transcript)
}

/// Prove the baseline zero-check with a `rounds`-round pattern startup (3
/// or 4) when the witness is Boolean and has at least `64 * 2^rounds`
/// entries. Any other witness runs densely from the first round. Every
/// path gives the same messages.
pub fn prove_reduction_with<P: Prime>(
    witness: &Witness<P::F>,
    rounds: usize,
    commitment: &[u8],
    transcript: &mut impl Transcript,
) -> Result<(BaselineProof<P>, OpeningClaim<P::E>), Error> {
    let n = witness.len();
    if !n.is_power_of_two() || n < 2 {
        return Err(Error::Input("witness length must be a power of two".into()));
    }
    let log_n = n.trailing_zeros() as usize;
    if let Witness::Bits(b) = witness {
        if check_length(n, rounds).is_ok() {
            let timings = &mut Timings::default();
            match rounds {
                3 => {
                    let patterns = patterns_from_bits(b)?;
                    return prove_patterns_timed::<P, u8>(
                        patterns, log_n, commitment, transcript, timings,
                    );
                }
                4 => {
                    let patterns = patterns16_from_bits(b)?;
                    return prove_patterns_timed::<P, u16>(
                        patterns, log_n, commitment, transcript, timings,
                    );
                }
                _ => return Err(Error::Input("the pattern startup has 3 or 4 rounds".into())),
            }
        }
    }
    prove_dense::<P>(witness, commitment, transcript)
}

/// The baseline with no startup: every round over a dense field table.
pub fn prove_dense<P: Prime>(
    witness: &Witness<P::F>,
    commitment: &[u8],
    transcript: &mut impl Transcript,
) -> Result<(BaselineProof<P>, OpeningClaim<P::E>), Error> {
    let n = witness.len();
    if !n.is_power_of_two() || n < 2 {
        return Err(Error::Input("witness length must be a power of two".into()));
    }
    let log_n = n.trailing_zeros() as usize;
    begin::<P>(log_n, commitment, transcript);
    let tau = transcript.challenge_vector::<P::F, P::E>(b"baseline-tau", log_n);
    let mut state = Rounds {
        tau,
        point: Vec::with_capacity(log_n),
        rounds: Vec::with_capacity(log_n),
        prefix: P::E::ONE,
        claim: P::E::ZERO,
        transcript,
    };
    let xs = (0..n).map(|i| P::E::from(witness.value(i))).collect();
    let terminal = state.dense::<P::F>(xs, Vec::new(), None);
    Ok(finish(state, terminal))
}

/// Verify the baseline zero-check. On success, returns the opening claim
/// the commitment must satisfy; the caller must check it.
pub fn verify_reduction<P: Prime>(
    log_n: usize,
    commitment: &[u8],
    proof: &BaselineProof<P>,
    transcript: &mut impl Transcript,
) -> Result<OpeningClaim<P::E>, Error> {
    // The prover needs n >= 2; accept no proof the prover cannot make.
    if log_n == 0 {
        return Err(Error::Input(
            "the baseline zero-check needs log_n >= 1".into(),
        ));
    }
    if proof.rounds.len() != log_n {
        return Err(Error::ProofShape(format!(
            "{} rounds, expected {log_n}",
            proof.rounds.len()
        )));
    }
    begin::<P>(log_n, commitment, transcript);
    let tau = transcript.challenge_vector::<P::F, P::E>(b"baseline-tau", log_n);
    let mut claim = P::E::ZERO;
    let mut eq = P::E::ONE;
    let mut point = Vec::with_capacity(log_n);
    for (j, &[c0, c2, c3]) in proof.rounds.iter().enumerate() {
        transcript.absorb_fields(b"round", &[c0, c2, c3]);
        let r = transcript.challenge::<P::F, P::E>(b"round-challenge");
        let c1 = claim - c0 - c0 - c2 - c3;
        claim = eval_cubic([c0, c1, c2, c3], r);
        eq *= eq1(tau[j], r);
        point.push(r);
    }
    transcript.absorb_fields(b"terminal", &[proof.terminal]);
    let v = proof.terminal;
    if claim != eq * v * (v - P::E::ONE) {
        return Err(Error::TerminalMismatch);
    }
    Ok(OpeningClaim { point, value: v })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transcript::Shake256Transcript;
    use fastbool_field::{P128, P64};

    #[test]
    fn oversized_log_n_is_an_input_error_not_a_panic() {
        // 2^64 overflows usize; 2^76 used to wrap to 2^12 in release builds
        // and pass the length check.
        for log_n in [64, 76, usize::MAX] {
            let result = prove_patterns_timed::<P64, u8>(
                Vec::new(),
                log_n,
                b"c",
                &mut Shake256Transcript::new(b"t"),
                &mut Timings::default(),
            );
            assert!(matches!(result, Err(Error::Input(_))), "log_n {log_n}");
        }
    }

    #[test]
    fn verifier_rejects_log_n_zero_like_the_prover() {
        let proof = BaselineProof::<P64> {
            rounds: Vec::new(),
            terminal: <P64 as Prime>::E::ZERO,
        };
        let result = verify_reduction::<P64>(0, b"c", &proof, &mut Shake256Transcript::new(b"t"));
        assert!(matches!(result, Err(Error::Input(_))));
        let witness = Witness::<<P64 as Prime>::F>::Values(vec![<P64 as Prime>::F::ZERO]);
        assert!(
            prove_reduction::<P64>(&witness, b"c", &mut Shake256Transcript::new(b"t")).is_err()
        );
    }

    #[test]
    fn transcript_binds_the_field() {
        let seed = |t: &mut Shake256Transcript| {
            let mut out = [0u8; 32];
            t.challenge_bytes(b"x", &mut out);
            out
        };
        let mut a = Shake256Transcript::new(b"t");
        begin::<P64>(10, b"c", &mut a);
        let mut b = Shake256Transcript::new(b"t");
        begin::<P128>(10, b"c", &mut b);
        assert_ne!(seed(&mut a), seed(&mut b));
    }

    /// The pair round and the materialized table give the same proof.
    fn pair_round_matches<P: Prime, Pt: Pattern>(log_n: usize, from: impl Fn(u64) -> Pt) {
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let patterns: Vec<Pt> = (0..1usize << (log_n - Pt::ROUNDS))
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                from(state)
            })
            .collect();
        let prove = |min_patterns, depth| {
            prove_patterns_with::<P, Pt>(
                patterns.clone(),
                log_n,
                b"c",
                &mut Shake256Transcript::new(b"pair-round"),
                &mut Timings::default(),
                min_patterns,
                depth,
            )
            .unwrap()
        };
        let expected = prove(usize::MAX, 0);
        assert_eq!(prove(0, 0), expected, "log_n {log_n} depth 0");
        for depth in [1, 2, 4] {
            if depth <= log_n - Pt::ROUNDS {
                assert_eq!(prove(0, depth), expected, "log_n {log_n} depth {depth}");
            }
        }
    }

    #[test]
    fn pair_round_matches_materialize() {
        for log_n in [10, 13, 16] {
            pair_round_matches::<P64, u16>(log_n, |x| x as u16);
            pair_round_matches::<P128, u16>(log_n, |x| x as u16);
            pair_round_matches::<P64, u8>(log_n - 1, |x| x as u8);
            pair_round_matches::<P128, u8>(log_n - 1, |x| x as u8);
        }
    }
}

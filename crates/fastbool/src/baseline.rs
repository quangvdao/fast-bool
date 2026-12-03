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
//!    down to the endpoint patterns each round reads.
//! 4. Answer round `k + 1` from pairs of patterns, reading each folded
//!    value and its defect from `2^(2^k)`-entry tables, and fold the pairs
//!    through two more such tables into `n / 2^(k+1)` field elements. The
//!    prover never stores the `n / 2^k` folded values.
//! 5. Run the remaining rounds densely with split `eq` tables. The linear
//!    coefficient of `q` follows from the running claim, so each pair costs
//!    two products instead of three.
//! 6. For up to `MAX_TELESCOPE_DEPTH` dense rounds, take the constant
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

/// Rounds answered from the pattern histogram in the default prover: four
/// rounds (16-bit patterns, 2^15 bins, 65,536-entry table), which leave
/// `n / 16` field elements for the dense rounds.
pub const PATTERN_ROUNDS: usize = 4;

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

/// The bits of `2^k` source slices at one position: `u8` for `k = 3`,
/// `u16` for `k = 4`.
pub trait Pattern: Copy + Send + Sync + Into<usize> {
    /// Rounds the pattern covers.
    const ROUNDS: usize;
    /// The smaller of the pattern and its complement.
    fn class(self) -> usize;
}

impl Pattern for u8 {
    const ROUNDS: usize = 3;
    #[inline(always)]
    fn class(self) -> usize {
        usize::from(self.min(!self))
    }
}

impl Pattern for u16 {
    const ROUNDS: usize = 4;
    #[inline(always)]
    fn class(self) -> usize {
        usize::from(self.min(!self))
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
                    for (&p, &w) in patterns[u * block..][..block].iter().zip(&low) {
                        E::wide_add(&mut local[p.class()], w);
                    }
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
    let h = par::chunks_mut(
        &mut sub_h,
        chunk_subs * bins,
        || vec![E::ZERO; bins],
        |start_elem, piece| {
            let start_q = start_elem / bins;
            let count_q = piece.len() / bins;
            let mut h = vec![E::ZERO; bins];
            let mut local = vec![E::Wide::default(); bins];
            for dq in 0..count_q {
                let q = start_q + dq;
                let dst = &mut piece[dq * bins..(dq + 1) * bins];
                let q_base = q * sub_len;
                if high_sub.len() == 1 {
                    for (&p, &w) in patterns[q_base..][..block].iter().zip(&low) {
                        E::wide_add(&mut local[p.class()], w);
                    }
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
                        for (&p, &w) in patterns[q_base + u * block..][..block].iter().zip(&low) {
                            E::wide_add(&mut local[p.class()], w);
                        }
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
    for (bit, &weight) in weights.iter().enumerate() {
        let half = 1 << bit;
        let (lo, hi) = table[..2 * half].split_at_mut(half);
        for (dst, &x) in hi.iter_mut().zip(lo.iter()) {
            *dst = x + weight;
        }
    }
    table
}

/// The pair round below builds four tables over all `2^(2^k)` patterns, so
/// it pays off only when there are many more patterns than table entries.
/// With fewer than `PAIR_ROUND_RATIO` patterns per entry (`n < 2^23` for
/// `k = 4`), the prover materializes the `n / 2^k` values instead, which
/// was faster at `n <= 2^22` on the M4 Max.
const PAIR_ROUND_RATIO: usize = 8;

/// The first round after the pattern rounds, computed from pairs of pattern
/// IDs, then the remaining rounds over a table of `patterns.len() / 2` field
/// elements. The round reads each value and its defect from a table over all
/// patterns, so the prover never writes the `patterns.len()`-element table
/// that [`materialize`] would. If the claim's linear coefficient cannot be
/// derived (a zero `prefix * tau[j]`), or if there are fewer than
/// `min_patterns` patterns, it falls back to [`materialize`] and the
/// ordinary dense rounds, which give the same messages.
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
        return state.dense::<F>(xs, Vec::new());
    };
    let table = pattern_table(&state.point);
    let bins = table.len() / 2;
    let (lo, hi) = patterns.split_at(patterns.len() / 2);
    let (q, next_defects) = if telescope_depth >= 1 {
        // `x(x - 1)` is invariant under `x -> 1 - x`, so `defect[p] = defect[!p]`.
        let half_defect: Vec<E> = table[..bins].iter().map(|&x| x.square() - x).collect();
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
        let s_blocks = par::map_reduce(
            total_outer,
            par::chunk_len(total_outer, 4, 1),
            || vec![E::ZERO; half_blocks],
            |range| {
                let mut sums = vec![E::ZERO; half_blocks];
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
    // Scale the basis weights once, then form all the scaled subset sums by addition.
    drop(table);
    let mut weights = eq_table(&state.point[..j]);
    let right_weights: Vec<_> = weights.iter().map(|&w| r * w).collect();
    for (w, &right) in weights.iter_mut().zip(&right_weights) {
        *w -= right;
    }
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
    drop(patterns);
    state.dense::<F>(xs, defects)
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
fn begin(log_n: usize, commitment: &[u8], transcript: &mut impl Transcript) {
    transcript.absorb(b"baseline-parameters", &(log_n as u64).to_le_bytes());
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
    /// defect sums `defects` (when non-empty) to skip computing `q[0]`.
    fn dense<F: fastbool_field::PrimeField>(&mut self, mut xs: Vec<E>, mut defects: Vec<E>) -> E
    where
        E: fastbool_field::ExtensionField<F>,
    {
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
                    let (high_sub, low) = split_eq(&self.tau[j + 1 + rem_bits..], LOW_BITS);
                    let s_blocks = field::eq_weighted_q2_blocks(&xs, &high_sub, &low, half_blocks);
                    let q0 = field::dot(&top_w, &defects[..half_blocks]);
                    let q2 = field::dot(&top_w, &s_blocks);
                    let q1 = (self.claim - self.prefix * q0) * inverse - q2;
                    let r = self.send::<F>([q0, q1, q2]);
                    defects = advance_defects(&defects, &s_blocks, r);
                    r
                } else {
                    defects.clear();
                    let (high, low) = split_eq(&self.tau[j + 1..], LOW_BITS);
                    let q = field::eq_weighted_defect(&xs, &high, &low, true);
                    self.send::<F>(q)
                }
            } else {
                defects.clear();
                let (high, low) = split_eq(&self.tau[j + 1..], LOW_BITS);
                let mut q = field::eq_weighted_defect(&xs, &high, &low, inverse.is_none());
                if let Some(inverse) = inverse {
                    q[1] = (self.claim - self.prefix * q[0]) * inverse - q[2];
                }
                self.send::<F>(q)
            };
            field::fold(&mut xs, r);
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
    bits::gather_patterns(bytes).ok_or_else(|| Error::Input("an entry is not a bit".into()))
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
            .min(MAX_TELESCOPE_DEPTH)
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
    check_length(1 << log_n, k)?;
    if patterns.len() != 1 << (log_n - k) {
        return Err(Error::Input("patterns do not match the length".into()));
    }
    let telescope_depth = if patterns.len() >= min_patterns {
        telescope_depth.min(log_n - k)
    } else {
        0
    };
    let (mut state, sub_h) = timings.time("startup", || {
        begin(log_n, commitment, transcript);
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
        for j in 0..k {
            let q = histogram_q(&h, k, &state.point, &state.tau[j + 1..k]);
            state.send::<P::F>(q);
        }
        drop(h);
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
/// `2^log_n`, with a [`PATTERN_ROUNDS`]-round startup for a Boolean witness
/// long enough for it; see [`prove_reduction_with`].
pub fn prove_reduction<P: Prime>(
    witness: &Witness<P::F>,
    commitment: &[u8],
    transcript: &mut impl Transcript,
) -> Result<(BaselineProof<P>, OpeningClaim<P::E>), Error> {
    prove_reduction_with::<P>(witness, PATTERN_ROUNDS, commitment, transcript)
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
    begin(log_n, commitment, transcript);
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
    let terminal = state.dense::<P::F>(xs, Vec::new());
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
    if proof.rounds.len() != log_n {
        return Err(Error::ProofShape(format!(
            "{} rounds, expected {log_n}",
            proof.rounds.len()
        )));
    }
    begin(log_n, commitment, transcript);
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

//! The baseline Booleanity check: an eq-weighted zero-check
//!
//! ```text
//! 0 = sum_a eq(tau, a) s(a) (s(a) - 1),
//! ```
//!
//! for comparison with FastBool. It uses cubic rounds, the Gruen factoring
//! of the current `eq` term, and split `eq` tables of about `sqrt(n)` entries.
//! The first four rounds of a Boolean witness read a histogram of 16-bit
//! patterns instead of field values, and then fold the bits once into a
//! dense table of `n / 16` field values.
use crate::sumcheck::{eq_table, fold_top, OpeningClaim};
use crate::transcript::Transcript;
use crate::witness::Witness;
use crate::Error;
use fastbool_field::{Field, Prime};
use fastbool_kernels::dispatch;

/// Rounds that use the bit-pattern histogram.
pub const HISTOGRAM_ROUNDS: usize = 4;

/// The baseline messages, without the commitment opening.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BaselineProof<P: Prime> {
    /// `(c0, c2, c3)` of each cubic round polynomial; `c1` is implied.
    pub rounds: Vec<[P::E; 3]>,
    /// The claimed `s~(point)`.
    pub terminal: P::E,
}

/// `(1 - t)(1 - r) + t r`.
fn eq1<E: Field>(t: E, r: E) -> E {
    let tr = t * r;
    E::ONE - t - r + tr + tr
}

/// `eq(tau, .)` split into a high and a low table, so that
/// `eq(tau, i) = high[i / low.len()] * low[i % low.len()]`.
fn split_eq<E: Field>(tau: &[E]) -> (Vec<E>, Vec<E>) {
    let k = tau.len() / 2;
    (eq_table(&tau[..k]), eq_table(&tau[k..]))
}

/// `(q0, q1, q2)` with `q(z) = sum_i w(i) x_i(z) (x_i(z) - 1)` over a dense
/// table `xs`, where `x_i(z) = xs[i] + z (xs[i + half] - xs[i])`.
fn dense_q<E: Field>(xs: &[E], tau_rest: &[E]) -> [E; 3] {
    let half = xs.len() / 2;
    let (high, low) = split_eq(tau_rest);
    let one = E::ONE;
    let mut q = [E::ZERO; 3];
    for (hi, &wh) in high.iter().enumerate() {
        let mut inner = [E::ZERO; 3];
        for (lo, &wl) in low.iter().enumerate() {
            let i = hi * low.len() + lo;
            let x = xs[i];
            let d = xs[i + half] - x;
            inner[0] += wl * x * (x - one);
            inner[1] += wl * d * (x + x - one);
            inner[2] += wl * d * d;
        }
        for (a, b) in q.iter_mut().zip(inner) {
            *a += wh * b;
        }
    }
    q
}

/// `H[p] = sum_t eq(tau, t)` over the positions `t` whose 16 bits
/// `s[u * tail + t]`, `u < 16`, form the pattern `p` (bit `u` of `p`).
fn histogram<E: Field>(words: &[u64], n: usize, tau: &[E]) -> Vec<E> {
    let tail = n / 16;
    let tail_words = tail / 64;
    let (high, low) = split_eq(tau);
    let mut h = vec![E::ZERO; 1 << 16];
    for wi in 0..tail_words {
        let block: Vec<u64> = (0..16).map(|u| words[u * tail_words + wi]).collect();
        for k in 0..64 {
            let t = wi * 64 + k;
            let mut p = 0usize;
            for (u, &w) in block.iter().enumerate() {
                p |= (((w >> k) & 1) as usize) << u;
            }
            h[p] += high[t / low.len()] * low[t % low.len()];
        }
    }
    h
}

/// `(q0, q1, q2)` for histogram round `j < 4`, given the bound challenges
/// `r` (length `j`) and the weights `tau_mid = tau[j + 1..4]`.
fn histogram_q<E: Field>(h: &[E], r: &[E], tau_mid: &[E]) -> [E; 3] {
    let j = r.len();
    let after = 1usize << (3 - j);
    let eq_r = eq_table(r);
    let eq_mid = eq_table(tau_mid);
    let one = E::ONE;
    let mut q = [E::ZERO; 3];
    for (p, &weight) in h.iter().enumerate() {
        if weight.is_zero() {
            continue;
        }
        let bit = |slice: usize| (p >> slice) & 1 == 1;
        let mut inner = [E::ZERO; 3];
        for (a, &wa) in eq_mid.iter().enumerate() {
            let (mut x0, mut x1) = (E::ZERO, E::ZERO);
            for (u, &e) in eq_r.iter().enumerate() {
                if bit(u * 2 * after + a) {
                    x0 += e;
                }
                if bit(u * 2 * after + after + a) {
                    x1 += e;
                }
            }
            let d = x1 - x0;
            inner[0] += wa * x0 * (x0 - one);
            inner[1] += wa * d * (x0 + x0 - one);
            inner[2] += wa * d * d;
        }
        for (a, b) in q.iter_mut().zip(inner) {
            *a += weight * b;
        }
    }
    q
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
fn begin(log_n: usize, commitment: &[u8], transcript: &mut Transcript) {
    transcript.absorb(b"baseline-parameters", &(log_n as u64).to_le_bytes());
    transcript.absorb(b"commitment", commitment);
}

/// Prove the baseline zero-check for a committed witness of length
/// `2^log_n`. A Boolean witness needs `log_n >= 10` for the histogram
/// startup; a field witness folds densely from the first round.
pub fn prove_reduction<P: Prime>(
    witness: &Witness<P::F>,
    commitment: &[u8],
    transcript: &mut Transcript,
) -> Result<(BaselineProof<P>, OpeningClaim<P::E>), Error> {
    let n = witness.len();
    if !n.is_power_of_two() || n < 2 {
        return Err(Error::Input("witness length must be a power of two".into()));
    }
    let log_n = n.trailing_zeros() as usize;
    begin(log_n, commitment, transcript);
    let tau = transcript.challenge_vector::<P::F, P::E>(b"baseline-tau", log_n);

    let mut point: Vec<P::E> = Vec::with_capacity(log_n);
    let mut rounds = Vec::with_capacity(log_n);
    let mut claim = P::E::ZERO;
    let mut prefix = P::E::ONE;
    let mut send = |q: [P::E; 3], point: &mut Vec<P::E>, transcript: &mut Transcript| {
        let j = point.len();
        let c = cubic(prefix, tau[j], q);
        transcript.absorb_fields(b"round", &[c[0], c[2], c[3]]);
        let r = transcript.challenge::<P::F, P::E>(b"round-challenge");
        claim = eval_cubic(c, r);
        prefix *= eq1(tau[j], r);
        rounds.push([c[0], c[2], c[3]]);
        point.push(r);
        r
    };

    let mut xs: Vec<P::E> = match witness {
        Witness::Bits(bits) if log_n >= 10 => {
            let h = histogram(bits.words(), n, &tau[HISTOGRAM_ROUNDS..]);
            for j in 0..HISTOGRAM_ROUNDS {
                let q = histogram_q(&h, &point, &tau[j + 1..HISTOGRAM_ROUNDS]);
                send(q, &mut point, transcript);
            }
            dispatch::materialize(bits.words(), n, &eq_table(&point))
        }
        _ => (0..n).map(|i| P::E::from(witness.value(i))).collect(),
    };
    while point.len() < log_n {
        let j = point.len();
        let q = dense_q(&xs, &tau[j + 1..]);
        let r = send(q, &mut point, transcript);
        fold_top(&mut xs, r);
    }
    let terminal = xs[0];
    transcript.absorb_fields(b"terminal", &[terminal]);
    let claim = OpeningClaim {
        point,
        value: terminal,
    };
    Ok((BaselineProof { rounds, terminal }, claim))
}

/// Verify the baseline zero-check. On success, returns the opening claim
/// the commitment must satisfy; the caller must check it.
pub fn verify_reduction<P: Prime>(
    log_n: usize,
    commitment: &[u8],
    proof: &BaselineProof<P>,
    transcript: &mut Transcript,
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

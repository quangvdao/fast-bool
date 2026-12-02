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
//! 1. Gather, for each position `t < n / 8`, the 8-bit pattern of the
//!    source bits `s[u n / 8 + t]` over the top three address bits `u`.
//! 2. Weight the patterns by `eq` over the remaining bits into a
//!    histogram. `x (x - 1)` is unchanged under `x -> 1 - x`, so a pattern
//!    and its complement share one of 128 bins.
//! 3. Answer the first three rounds from the histogram, then turn each
//!    pattern into its folded value with one lookup in a 256-entry table.
//! 4. Run the remaining rounds densely with split `eq` tables. The linear
//!    coefficient of `q` follows from the running claim, so each pair costs
//!    two products instead of three.
use crate::sumcheck::{eq_table, OpeningClaim};
use crate::timing::Timings;
use crate::transcript::Transcript;
use crate::witness::Witness;
use crate::Error;
use fastbool_field::{Field, Prime};
use fastbool_kernels::{bits, field};

/// Rounds answered from the pattern histogram.
pub const PATTERN_ROUNDS: usize = 3;

/// Address bits covered by the inner `eq` table of the dense rounds.
const LOW_BITS: usize = 12;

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
/// `eq(tau, i) = high[i / low.len()] * low[i % low.len()]`, with at most
/// `2^LOW_BITS` low entries.
fn split_eq<E: Field>(tau: &[E]) -> (Vec<E>, Vec<E>) {
    let k = tau.len() - LOW_BITS.min(tau.len());
    (eq_table(&tau[..k]), eq_table(&tau[k..]))
}

/// The `eq`-weighted pattern histogram: bin `min(p, !p)` holds the sum of
/// `eq(tau_tail, t)` over the positions `t` with pattern `p`.
fn histogram<E: Field>(patterns: &[u8], tau_tail: &[E]) -> Vec<E> {
    let (high, low) = split_eq(tau_tail);
    let mut h = vec![E::ZERO; 128];
    let mut local = [E::Wide::default(); 128];
    for (block, &outer) in patterns.chunks_exact(low.len()).zip(&high) {
        local.fill(E::Wide::default());
        for (&p, &w) in block.iter().zip(&low) {
            E::wide_add(&mut local[usize::from(p.min(!p))], w);
        }
        for (bin, &sum) in h.iter_mut().zip(&local) {
            *bin += outer * E::wide_value(sum);
        }
    }
    h
}

/// `(q0, q1, q2)` for pattern round `j < 3`, given the bound challenges
/// `r` (length `j`) and the weights `tau_mid = tau[j + 1..3]`.
fn histogram_q<E: Field>(h: &[E], r: &[E], tau_mid: &[E]) -> [E; 3] {
    let after = 1usize << (PATTERN_ROUNDS - 1 - r.len());
    let eq_r = eq_table(r);
    let eq_mid = eq_table(tau_mid);
    let one = E::ONE;
    let mut q = [E::ZERO; 3];
    for (p, &weight) in h.iter().enumerate() {
        if weight.is_zero() {
            continue;
        }
        // Slice index is [bound prefix][current bit][remaining bits].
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

/// The folded source after the pattern rounds: `xs[t] = sum_u eq(r, u)
/// bit u of patterns[t]`, through a 256-entry subset-sum table.
fn materialize<E: Field>(patterns: &[u8], r: &[E]) -> Vec<E> {
    let weights = eq_table(r);
    let mut table = [E::ZERO; 256];
    for p in 1..256 {
        table[p] = table[p & (p - 1)] + weights[p.trailing_zeros() as usize];
    }
    patterns.iter().map(|&p| table[usize::from(p)]).collect()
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

/// The prover's running state: messages, point, `eq` prefix and claim.
struct Rounds<'a, E> {
    tau: Vec<E>,
    point: Vec<E>,
    rounds: Vec<[E; 3]>,
    prefix: E,
    claim: E,
    transcript: &'a mut Transcript,
}

impl<E: Field> Rounds<'_, E> {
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

    /// Run the remaining rounds over the dense table `xs`.
    fn dense<F: fastbool_field::PrimeField>(&mut self, mut xs: Vec<E>) -> E
    where
        E: fastbool_field::ExtensionField<F>,
    {
        while xs.len() > 1 {
            let j = self.point.len();
            let t = self.tau[j];
            let (high, low) = split_eq(&self.tau[j + 1..]);
            // claim = prefix (q0 + t (q1 + q2)): recover q1 unless prefix t = 0.
            let inverse = (self.prefix * t).inverse();
            let mut q = field::eq_weighted_defect(&xs, &high, &low, inverse.is_none());
            if let Some(inverse) = inverse {
                q[1] = (self.claim - self.prefix * q[0]) * inverse - q[2];
            }
            let r = self.send::<F>(q);
            field::fold(&mut xs, r);
        }
        xs[0]
    }
}

/// Gather the 8-bit patterns of a byte-per-bit source (see
/// [`fastbool_kernels::bits::gather_patterns`]). Benchmarks time this as
/// part of the startup.
pub fn patterns_from_bytes(bytes: &[u8]) -> Result<Vec<u8>, Error> {
    let n = bytes.len();
    if !n.is_power_of_two() || n < 512 {
        return Err(Error::Input(
            "the pattern startup needs a power-of-two length of at least 512".into(),
        ));
    }
    bits::gather_patterns(bytes).ok_or_else(|| Error::Input("an entry is not a bit".into()))
}

/// Prove the zero-check for a source of length `2^log_n` given by its
/// patterns, recording `startup` (histogram, pattern rounds and table
/// lookups) and `dense` (the remaining rounds) in `timings`.
pub fn prove_patterns_timed<P: Prime>(
    patterns: Vec<u8>,
    log_n: usize,
    commitment: &[u8],
    transcript: &mut Transcript,
    timings: &mut Timings,
) -> Result<(BaselineProof<P>, OpeningClaim<P::E>), Error> {
    if log_n < 9 || patterns.len() != 1 << (log_n - PATTERN_ROUNDS) {
        return Err(Error::Input("patterns do not match the length".into()));
    }
    let (mut state, xs) = timings.time("startup", || {
        begin(log_n, commitment, transcript);
        let tau = transcript.challenge_vector::<P::F, P::E>(b"baseline-tau", log_n);
        let h = histogram(&patterns, &tau[PATTERN_ROUNDS..]);
        let mut state = Rounds {
            tau,
            point: Vec::with_capacity(log_n),
            rounds: Vec::with_capacity(log_n),
            prefix: P::E::ONE,
            claim: P::E::ZERO,
            transcript,
        };
        for j in 0..PATTERN_ROUNDS {
            let q = histogram_q(&h, &state.point, &state.tau[j + 1..PATTERN_ROUNDS]);
            state.send::<P::F>(q);
        }
        let xs = materialize(&patterns, &state.point);
        drop(patterns);
        (state, xs)
    });
    let terminal = timings.time("dense", || state.dense::<P::F>(xs));
    Ok(finish(state, terminal))
}

/// Gather patterns from a byte-per-bit source and prove; see
/// [`prove_patterns_timed`]. The gather counts as `startup`.
pub fn prove_bytes_timed<P: Prime>(
    bytes: &[u8],
    commitment: &[u8],
    transcript: &mut Transcript,
    timings: &mut Timings,
) -> Result<(BaselineProof<P>, OpeningClaim<P::E>), Error> {
    let patterns = timings.time("startup", || patterns_from_bytes(bytes))?;
    let log_n = bytes.len().trailing_zeros() as usize;
    prove_patterns_timed::<P>(patterns, log_n, commitment, transcript, timings)
}

fn finish<P: Prime>(
    state: Rounds<'_, P::E>,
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
/// `2^log_n`. A Boolean witness of length at least 512 uses the pattern
/// startup; any other witness runs densely from the first round. Both give
/// the same messages.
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
    if let Witness::Bits(b) = witness {
        if log_n >= 9 {
            let patterns = bits::gather_patterns_packed(b.words(), n);
            return prove_patterns_timed::<P>(
                patterns,
                log_n,
                commitment,
                transcript,
                &mut Timings::default(),
            );
        }
    }
    prove_dense::<P>(witness, commitment, transcript)
}

/// The baseline with no startup: every round over a dense field table.
pub fn prove_dense<P: Prime>(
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
    let mut state = Rounds {
        tau,
        point: Vec::with_capacity(log_n),
        rounds: Vec::with_capacity(log_n),
        prefix: P::E::ONE,
        claim: P::E::ZERO,
        transcript,
    };
    let xs = (0..n).map(|i| P::E::from(witness.value(i))).collect();
    let terminal = state.dense::<P::F>(xs);
    Ok(finish(state, terminal))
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

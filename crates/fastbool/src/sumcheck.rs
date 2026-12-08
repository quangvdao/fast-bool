//! The fused FastBool sumcheck: prover, Hamming startup and verifier.
//!
//! The prover shows
//!
//! ```text
//! <lambda, y> = sum_a s(a) (s(a) - 1 + w(a)),   w = Pi^T lambda,
//! ```
//!
//! binding address bits from the most significant down. Each round sends
//! the constant and quadratic coefficients `(c0, c2)` of the round
//! polynomial; the verifier recovers `c1 = claim - 2 c0 - c2`.
//!
//! # How the prover gets the round polynomials
//!
//! Split the sum into the defect `sum s (s - 1)` and the linear part
//! `sum s w`.
//!
//! The linear part never forms `w`. While binding the digits of core `l >
//! 0`, it equals `sum_{ch, a} h[ch][a] c[ch][a]`, where `c` is the boundary
//! (the output weights contracted down to core `l` and folded over the
//! bound bits) and `h` is prefix `l - 1` contracted with the equality
//! weights of the bound bits. Both are multilinear in the bits of core `l`,
//! so the product's round polynomial is exact. At the first core the
//! boundary is summed over groups into a weight per address and multiplies
//! the folded source directly.
//!
//! The defect uses Hamming-distance tables for the first `startup` rounds
//! (see [`fastbool_kernels::reference::hamming_round`]); after them the
//! source is folded once into a dense table of `n / 2^startup` field values.
use crate::forward::{
    check_norms, decode_outputs, encode_outputs, forward, output_bytes, output_claim, Forward,
    Prefixes,
};
use crate::params::Parameters;
use crate::projection::Projection;
use crate::timing::Timings;
use crate::transcript::Transcript;
use crate::witness::{BitVec, Witness};
use crate::Error;
use fastbool_field::{ExtensionField, Field, Prime};
use fastbool_kernels::{dispatch, field};

/// Equality weights of `point`, most significant coordinate first:
/// `out[i] = prod_j (r_j if bit j of i else 1 - r_j)`, bit 0 the top bit.
pub fn eq_table<E: Field>(point: &[E]) -> Vec<E> {
    let size = crate::pow2(point.len()).expect("eq_table: 2^point.len() overflows usize");
    let mut out = Vec::with_capacity(size);
    out.push(E::ONE);
    for &r in point {
        let len = out.len();
        out.resize(2 * len, E::ZERO);
        for i in (0..len).rev() {
            let v = out[i];
            let hi = v * r;
            out[2 * i + 1] = hi;
            out[2 * i] = v - hi;
        }
    }
    out
}

/// Bind the top variable of a table: `t[i] = t[i] + r (t[i + half] - t[i])`.
pub fn fold_top<E: Field>(table: &mut Vec<E>, r: E) {
    field::fold(table, r);
}

/// Bind the top variable inside each of the `table.len() / radix` rows.
fn fold_rows<E: Field>(table: &mut Vec<E>, radix: usize, r: E) {
    let half = radix / 2;
    let rows = table.len() / radix;
    if rows == 1 {
        field::fold(table, r);
        return;
    }
    for row in 0..rows {
        for a in 0..half {
            let lo = table[row * radix + a];
            let hi = table[row * radix + half + a];
            table[row * half + a] = E::fold_pair(lo, hi, r);
        }
    }
    table.truncate(rows * half);
}

/// `c0 + c1 x + c2 x^2`.
pub fn eval_quadratic<E: Field>(c0: E, c1: E, c2: E, x: E) -> E {
    c0 + x * (c1 + x * c2)
}

/// The source table: Hamming tables until `startup` bits are bound, then a
/// dense table of folded values.
enum Source<'a, E> {
    Startup {
        bits: &'a BitVec,
        tables: Vec<Vec<u64>>,
        point: Vec<E>,
    },
    Dense(Vec<E>),
}

/// Round-by-round prover for the fused identity.
///
/// The caller draws every challenge; [`prove_reduction`] drives it with a
/// transcript. This split lets tests replay fixed challenges.
pub struct Prover<'a, P: Prime> {
    projection: &'a Projection,
    forward: &'a Forward<P::F>,
    source: Source<'a, P::E>,
    startup: usize,
    level: usize,
    radix: usize,
    channels: usize,
    c: Vec<P::E>,
    h: Vec<P::E>,
    point: Vec<P::E>,
    /// The defect coefficients of the current dense table, when the last
    /// fold computed them on the way.
    cached: Option<(P::E, P::E)>,
    done: bool,
}

impl<'a, P: Prime> Prover<'a, P> {
    /// Start the prover. `startup` rounds use Hamming tables; it must be 0
    /// for a field witness, at most the address bits above the first core,
    /// and leave blocks of at least 64 bits.
    pub fn new(
        witness: &'a Witness<P::F>,
        projection: &'a Projection,
        forward: &'a Forward<P::F>,
        lambda: &[P::E],
        startup: usize,
    ) -> Result<Self, Error> {
        let n = projection.n();
        let first = &projection.cores[0];
        let above = (n / first.radix).trailing_zeros() as usize;
        if witness.len() != n || forward.len() != projection.cores.len() {
            return Err(Error::Input(
                "witness or forward pass does not match the projection".into(),
            ));
        }
        if lambda.len() != forward.outputs().len() {
            return Err(Error::Input("wrong number of output weights".into()));
        }
        if startup > above || (startup > 0 && !(n >> startup).is_multiple_of(64)) {
            return Err(Error::Input(
                "startup must end before the first core, on word blocks".into(),
            ));
        }
        let source = match witness {
            Witness::Bits(bits) if startup > 0 => Source::Startup {
                bits,
                tables: dispatch::hamming_tables(bits.words(), n, startup),
                point: Vec::new(),
            },
            Witness::Values(_) if startup > 0 => {
                return Err(Error::Input(
                    "the Hamming startup needs a Boolean witness".into(),
                ))
            }
            _ => Source::Dense((0..n).map(|i| P::E::from(witness.value(i))).collect()),
        };
        let top = projection.cores.len() - 1;
        let mut prover = Self {
            projection,
            forward,
            source,
            startup,
            level: top,
            radix: 1,
            channels: 0,
            c: Vec::new(),
            h: Vec::new(),
            point: Vec::new(),
            cached: None,
            done: false,
        };
        prover.enter(top, lambda);
        prover.skip_empty_levels();
        Ok(prover)
    }

    /// Start binding the digits of core `level`, given the boundary from
    /// the core above (or `lambda` at the top).
    fn enter(&mut self, level: usize, boundary: &[P::E]) {
        let core = &self.projection.cores[level];
        self.level = level;
        self.radix = core.radix;
        self.channels = core.groups * core.c_in;
        if level == 0 {
            // One weight per address: sum the groups.
            self.c = core.contract(boundary, true);
            self.h = Vec::new();
        } else {
            self.c = core.contract(boundary, false);
            self.h = prefix_at_point::<P>(
                &self.forward.prefixes,
                level - 1,
                self.channels,
                self.radix,
                &self.point,
            );
        }
    }

    /// Cores with radix 1 bind no bits: pass their boundary straight down.
    fn skip_empty_levels(&mut self) {
        while self.radix == 1 {
            if self.level == 0 {
                self.done = true;
                return;
            }
            let boundary = std::mem::take(&mut self.c);
            self.enter(self.level - 1, &boundary);
        }
    }

    /// Rounds bound so far.
    pub fn round(&self) -> usize {
        self.point.len()
    }

    /// `(c0, c2)` of the current round polynomial.
    pub fn coefficients(&self) -> Result<(P::E, P::E), Error> {
        if self.done {
            return Err(Error::Input("all rounds are bound".into()));
        }
        if self.level == 0 {
            let Source::Dense(xs) = &self.source else {
                return Err(Error::Input(
                    "startup did not finish before the first core".into(),
                ));
            };
            return Ok(self
                .cached
                .unwrap_or_else(|| field::weighted_defect_coefficients(xs, &self.c)));
        }
        let (mut c0, mut c2) = self.defect_coefficients();
        let half = self.radix / 2;
        let (h, c, radix) = (&self.h, &self.c, self.radix);
        let mut a0 = <P::E as Field>::Acc::default();
        let mut a2 = <P::E as Field>::Acc::default();
        for ch in 0..self.channels {
            for a in 0..half {
                let i = ch * radix + a;
                P::E::acc_product(&mut a0, h[i], c[i]);
                P::E::acc_product(&mut a2, h[i + half] - h[i], c[i + half] - c[i]);
            }
        }
        c0 += P::E::acc_value(a0);
        c2 += P::E::acc_value(a2);
        Ok((c0, c2))
    }

    /// `(c0, c2)` of `sum s (s - 1)` for this round.
    fn defect_coefficients(&self) -> (P::E, P::E) {
        match &self.source {
            Source::Startup { tables, point, .. } => {
                dispatch::hamming_round::<P::F, P::E>(&tables[point.len()], &eq_table(point))
            }
            Source::Dense(xs) => self
                .cached
                .unwrap_or_else(|| field::defect_coefficients(xs)),
        }
    }

    /// Bind the current top address bit to `r`.
    pub fn bind(&mut self, r: P::E) -> Result<(), Error> {
        if self.done {
            return Err(Error::Input("all rounds are bound".into()));
        }
        let was_level0 = self.level == 0;
        if !was_level0 {
            fold_rows(&mut self.h, self.radix, r);
            fold_rows(&mut self.c, self.radix, r);
        }
        self.point.push(r);
        self.radix /= 2;
        self.skip_empty_levels();
        self.cached = None;
        if was_level0 {
            if let Source::Dense(xs) = &mut self.source {
                if !self.done {
                    self.cached = Some(field::fold_weighted_defect(xs, &mut self.c, r));
                } else {
                    field::fold(xs, r);
                    field::fold(&mut self.c, r);
                }
            }
            return Ok(());
        }
        // The next round needs the plain defect coefficients only above the
        // first core; compute them while folding when it does.
        let want_defect = !self.done && self.level > 0;
        match &mut self.source {
            Source::Dense(xs) => {
                if want_defect {
                    self.cached = Some(field::fold_defect(xs, r));
                } else {
                    field::fold(xs, r);
                }
            }
            Source::Startup { bits, point, .. } => {
                point.push(r);
                if point.len() == self.startup {
                    let weights = eq_table(point);
                    self.source =
                        Source::Dense(dispatch::materialize(bits.words(), bits.len(), &weights));
                }
            }
        }
        Ok(())
    }

    /// `s~(point)` once every round is bound.
    pub fn terminal(&self) -> Option<P::E> {
        match (&self.source, self.done) {
            (Source::Dense(xs), true) => Some(xs[0]),
            _ => None,
        }
    }
}

/// Contract prefix `layer` (laid out `[channel][tail][a]`) with the
/// equality weights of the bound bits, which index `tail`:
/// `h[ch][a] = sum_t eq(point, t) prefix[ch][t][a]`.
fn prefix_at_point<P: Prime>(
    prefixes: &Prefixes<P::F>,
    layer: usize,
    channels: usize,
    radix: usize,
    point: &[P::E],
) -> Vec<P::E> {
    let weights = eq_table(point);
    match prefixes {
        Prefixes::Ints(layers) => {
            field::prefix_contract::<P::F, P::E>(&layers[layer], channels, radix, &weights)
        }
        Prefixes::Field(layers) => {
            let prefix = &layers[layer];
            let tail = weights.len();
            assert_eq!(prefix.len(), channels * tail * radix);
            let mut h = vec![P::E::ZERO; channels * radix];
            for ch in 0..channels {
                for (t, &w) in weights.iter().enumerate() {
                    let row = &prefix[(ch * tail + t) * radix..][..radix];
                    for (x, &p) in h[ch * radix..][..radix].iter_mut().zip(row) {
                        *x += w.mul_base(p);
                    }
                }
            }
            h
        }
    }
}

/// The verifier's obligation after the reduction: open the committed `s`
/// at `point` and check the value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpeningClaim<E> {
    /// The point, in binding order.
    pub point: Vec<E>,
    /// The claimed `s~(point)`.
    pub value: E,
}

/// The FastBool messages, without the commitment opening.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReductionProof<P: Prime> {
    /// `y = Pi s`, laid out `[group][output]`, each output centered in
    /// `(-q/2, q/2]` and sent as an `i32`.
    pub outputs: Vec<i32>,
    /// `(c0, c2)` per round.
    pub rounds: Vec<[P::E; 2]>,
    /// The claimed `s~(point)`.
    pub terminal: P::E,
}

/// A complete proof: commitment, reduction and opening.
#[derive(Clone, Debug)]
pub struct Proof<P: Prime, C: crate::Commitment<P>> {
    /// The commitment to `s`.
    pub commitment: C::Commitment,
    /// The FastBool messages.
    pub reduction: ReductionProof<P>,
    /// The opening of `s` at the final point.
    pub opening: C::Opening,
}

/// Absorb the parameters, the field and the commitment, then draw the
/// projection seed.
fn begin<P: Prime>(
    parameters: &Parameters,
    commitment: &[u8],
    transcript: &mut impl Transcript,
) -> [u8; 32] {
    let mut bound = parameters.encode();
    bound.extend_from_slice(&crate::field_tag::<P>());
    transcript.absorb(b"fastbool-parameters", &bound);
    transcript.absorb(b"commitment", commitment);
    let mut seed = [0u8; 32];
    transcript.challenge_bytes(b"projection-seed", &mut seed);
    seed
}

/// Prove the FastBool reduction for a committed witness, given the
/// commitment's transcript bytes. Returns the messages and the opening
/// claim the commitment must then satisfy.
pub fn prove_reduction<P: Prime>(
    parameters: &Parameters,
    witness: &Witness<P::F>,
    commitment: &[u8],
    startup: usize,
    transcript: &mut impl Transcript,
) -> Result<(ReductionProof<P>, OpeningClaim<P::E>), Error> {
    prove_reduction_timed(
        parameters,
        witness,
        commitment,
        startup,
        transcript,
        &mut Timings::default(),
    )
}

/// [`prove_reduction`], recording the phases `sample` (seed and matrix),
/// `forward` (projection and norm check) and `sumcheck` (output weights,
/// rounds and terminal) in `timings`.
pub fn prove_reduction_timed<P: Prime>(
    parameters: &Parameters,
    witness: &Witness<P::F>,
    commitment: &[u8],
    startup: usize,
    transcript: &mut impl Transcript,
    timings: &mut Timings,
) -> Result<(ReductionProof<P>, OpeningClaim<P::E>), Error> {
    parameters.validate::<P::F>()?;
    let projection = timings.time("sample", || {
        let seed = begin::<P>(parameters, commitment, transcript);
        Projection::sample(parameters, seed)
    })?;
    let forward = timings.time("forward", || -> Result<_, Error> {
        let forward = forward(&projection, witness)?;
        // An honest prover aborts, rather than sends, outputs over the cap.
        check_norms(parameters, forward.outputs())?;
        Ok(forward)
    })?;
    timings.time("sumcheck", || {
        let outputs = encode_outputs(forward.outputs())?;
        transcript.absorb(b"outputs", &output_bytes(&outputs));
        let lambda = transcript.challenge_vector::<P::F, P::E>(b"output-weights", outputs.len());
        let mut prover = Prover::<P>::new(witness, &projection, &forward, &lambda, startup)?;
        let mut claim = output_claim(forward.outputs(), &lambda);
        let mut rounds = Vec::with_capacity(parameters.log_n);
        for _ in 0..parameters.log_n {
            let (c0, c2) = prover.coefficients()?;
            transcript.absorb_fields(b"round", &[c0, c2]);
            let r = transcript.challenge::<P::F, P::E>(b"round-challenge");
            claim = eval_quadratic(c0, claim - c0 - c0 - c2, c2, r);
            prover.bind(r)?;
            rounds.push([c0, c2]);
        }
        let terminal = prover.terminal().expect("every round is bound");
        transcript.absorb_fields(b"terminal", &[terminal]);
        let proof = ReductionProof {
            outputs,
            rounds,
            terminal,
        };
        let claim = OpeningClaim {
            point: prover.point.clone(),
            value: terminal,
        };
        Ok((proof, claim))
    })
}

/// Verify the FastBool reduction. On success, returns the opening claim
/// the commitment must satisfy; the caller must check it.
pub fn verify_reduction<P: Prime>(
    parameters: &Parameters,
    commitment: &[u8],
    proof: &ReductionProof<P>,
    transcript: &mut impl Transcript,
) -> Result<OpeningClaim<P::E>, Error> {
    verify_reduction_timed(parameters, commitment, proof, transcript, &mut Timings::default())
}

/// [`verify_reduction`], recording `sample` (expanding the matrix from the
/// seed) and `rest` (everything else) in `timings`.
pub fn verify_reduction_timed<P: Prime>(
    parameters: &Parameters,
    commitment: &[u8],
    proof: &ReductionProof<P>,
    transcript: &mut impl Transcript,
    timings: &mut Timings,
) -> Result<OpeningClaim<P::E>, Error> {
    let seed = timings.time("rest", || -> Result<_, Error> {
        parameters.validate::<P::F>()?;
        if proof.rounds.len() != parameters.log_n {
            return Err(Error::ProofShape(format!(
                "{} rounds, expected {}",
                proof.rounds.len(),
                parameters.log_n
            )));
        }
        Ok(begin::<P>(parameters, commitment, transcript))
    })?;
    let projection = timings.time("sample", || Projection::sample(parameters, seed))?;
    timings.time("rest", || {
        let outputs = decode_outputs::<P::F>(&proof.outputs);
        check_norms(parameters, &outputs)?;
        transcript.absorb(b"outputs", &output_bytes(&proof.outputs));
        let lambda = transcript.challenge_vector::<P::F, P::E>(b"output-weights", outputs.len());
        let mut claim = output_claim(&outputs, &lambda);
        let mut point = Vec::with_capacity(parameters.log_n);
        for &[c0, c2] in &proof.rounds {
            transcript.absorb_fields(b"round", &[c0, c2]);
            let r = transcript.challenge::<P::F, P::E>(b"round-challenge");
            claim = eval_quadratic(c0, claim - c0 - c0 - c2, c2, r);
            point.push(r);
        }
        transcript.absorb_fields(b"terminal", &[proof.terminal]);
        let w = projection.weight_eval::<P::F, P::E>(&point, &lambda)?;
        let v = proof.terminal;
        if claim != v * (v - P::E::ONE + w) {
            return Err(Error::TerminalMismatch);
        }
        Ok(OpeningClaim { point, value: v })
    })
}

/// Pack a byte-per-bit source, recording the `pack` phase, and prove the
/// reduction with the default Hamming startup.
pub fn prove_bytes_timed<P: Prime>(
    parameters: &Parameters,
    bytes: &[u8],
    commitment: &[u8],
    transcript: &mut impl Transcript,
    timings: &mut Timings,
) -> Result<(ReductionProof<P>, OpeningClaim<P::E>), Error> {
    let bits = timings.time("pack", || BitVec::from_bytes(bytes))?;
    let witness = Witness::Bits(bits);
    prove_reduction_timed(
        parameters,
        &witness,
        commitment,
        parameters.default_startup(),
        transcript,
        timings,
    )
}

/// Commit to `s`, prove the reduction and open the commitment.
pub fn prove<P: Prime, C: crate::Commitment<P>>(
    parameters: &Parameters,
    witness: &Witness<P::F>,
    scheme: &C,
    transcript: &mut impl Transcript,
) -> Result<Proof<P, C>, Error> {
    let (commitment, state) = scheme.commit(witness);
    let bytes = C::commitment_bytes(&commitment);
    let startup = match witness {
        Witness::Bits(_) => parameters.default_startup(),
        Witness::Values(_) => 0,
    };
    let (reduction, claim) =
        prove_reduction::<P>(parameters, witness, &bytes, startup, transcript)?;
    let opening = scheme.open(&state, &claim, transcript);
    Ok(Proof {
        commitment,
        reduction,
        opening,
    })
}

/// Verify a complete proof, including the opening.
pub fn verify<P: Prime, C: crate::Commitment<P>>(
    parameters: &Parameters,
    proof: &Proof<P, C>,
    scheme: &C,
    transcript: &mut impl Transcript,
) -> Result<(), Error> {
    let bytes = C::commitment_bytes(&proof.commitment);
    let claim = verify_reduction::<P>(parameters, &bytes, &proof.reduction, transcript)?;
    scheme.verify(&proof.commitment, &claim, &proof.opening, transcript)
}

/// `E` from a base-field element; a convenience for callers.
pub fn lift<P: Prime>(x: P::F) -> P::E {
    <P::E as From<P::F>>::from(x)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transcript::Shake256Transcript;
    use fastbool_field::{P128, P64};

    #[test]
    fn projection_seed_binds_the_field() {
        let params = Parameters::balanced(20).unwrap();
        let mut a = Shake256Transcript::new(b"t");
        let mut b = Shake256Transcript::new(b"t");
        assert_ne!(
            begin::<P64>(&params, b"c", &mut a),
            begin::<P128>(&params, b"c", &mut b)
        );
    }
}

//! Round trips, rejection tests and a brute-force check of the prover.
use fastbool::baseline;
use fastbool::field::{Field, Prime, P128, P64};
use fastbool::forward::forward;
use fastbool::sumcheck::{self, fold_top, Prover};
use fastbool::{
    BitVec, Error, MockCommitment, Parameters, Projection, Shake256Transcript, Witness,
};

/// Deterministic pseudo-random bits (splitmix64).
fn random_bits(log_n: usize, seed: u64) -> BitVec {
    let mut state = seed;
    let words = (0..(1usize << log_n) / 64)
        .map(|_| {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        })
        .collect();
    BitVec::from_words(words, 1 << log_n).unwrap()
}

fn transcript() -> Shake256Transcript {
    Shake256Transcript::new(b"fastbool-tests")
}

fn round_trip<P: Prime>(log_n: usize) {
    let params = Parameters::balanced(log_n).unwrap();
    let witness = Witness::Bits(random_bits(log_n, log_n as u64));
    let proof =
        sumcheck::prove::<P, _>(&params, &witness, &MockCommitment, &mut transcript()).unwrap();
    assert_eq!(proof.reduction.rounds.len(), log_n);
    sumcheck::verify::<P, _>(&params, &proof, &MockCommitment, &mut transcript()).unwrap();
}

#[test]
fn round_trips_small() {
    for log_n in 10..=16 {
        round_trip::<P64>(log_n);
        round_trip::<P128>(log_n);
    }
}

#[test]
fn round_trips_log_n_20() {
    round_trip::<P64>(20);
    round_trip::<P128>(20);
}

#[test]
fn every_startup_gives_the_same_proof() {
    let params = Parameters::balanced(14).unwrap();
    let witness = Witness::Bits(random_bits(14, 1));
    let reference =
        sumcheck::prove_reduction::<P64>(&params, &witness, b"c", 0, &mut transcript()).unwrap();
    for startup in 1..=params.default_startup() {
        let other =
            sumcheck::prove_reduction::<P64>(&params, &witness, b"c", startup, &mut transcript())
                .unwrap();
        assert_eq!(reference, other, "startup {startup}");
    }
}

/// Replay fixed challenges and compare every round with a dense
/// computation of `sum s (s - 1 + w)` over folded tables.
fn brute_force<P: Prime>(log_n: usize, startup: usize) {
    let params = Parameters::balanced(log_n).unwrap();
    let projection = Projection::sample(&params, [9; 32]).unwrap();
    let bits = random_bits(log_n, 7);
    let witness = Witness::<P::F>::Bits(bits.clone());
    let fwd = forward(&projection, &witness).unwrap();
    let lambda: Vec<P::E> = (0..params.outputs())
        .map(|i| P::E::from_u64(3 * i as u64 + 1))
        .collect();

    let n = params.n();
    let mut s: Vec<P::E> = (0..n).map(|i| P::E::from_u64(bits.bit(i).into())).collect();
    let mut w: Vec<P::E> = (0..n)
        .map(|i| {
            projection
                .column(i)
                .iter()
                .zip(&lambda)
                .fold(P::E::ZERO, |acc, (&c, &l)| acc + l * P::E::from_i64(c))
        })
        .collect();

    let mut prover = Prover::<P>::new(&witness, &projection, &fwd, &lambda, startup).unwrap();
    for round in 0..log_n {
        let half = s.len() / 2;
        let (mut c0, mut c2) = (P::E::ZERO, P::E::ZERO);
        for i in 0..half {
            let ds = s[i + half] - s[i];
            let dw = w[i + half] - w[i];
            c0 += s[i] * (s[i] - P::E::ONE + w[i]);
            c2 += ds * (ds + dw);
        }
        assert_eq!(prover.coefficients().unwrap(), (c0, c2), "round {round}");
        let r = P::E::from_u64(1000 + 17 * round as u64);
        prover.bind(r).unwrap();
        fold_top(&mut s, r);
        fold_top(&mut w, r);
    }
    assert_eq!(prover.terminal(), Some(s[0]));
}

#[test]
fn prover_matches_brute_force() {
    for log_n in [10, 12, 13] {
        let max = Parameters::balanced(log_n).unwrap().default_startup();
        for startup in [0, 1, max] {
            brute_force::<P64>(log_n, startup);
            brute_force::<P128>(log_n, startup);
        }
    }
}

fn non_boolean<P: Prime>(log_n: usize) {
    let params = Parameters::balanced(log_n).unwrap();
    let bits = random_bits(log_n, 3);
    let mut values: Vec<P::F> = (0..params.n())
        .map(|i| P::F::from_u64(bits.bit(i).into()))
        .collect();
    values[5] = P::F::from_u64(2);
    let witness = Witness::Values(values);
    // An honest prover on a non-Boolean witness either aborts on the norm
    // check or produces a proof the verifier rejects.
    match sumcheck::prove::<P, _>(&params, &witness, &MockCommitment, &mut transcript()) {
        Err(Error::NormTooLarge { .. }) => {}
        Err(e) => panic!("unexpected prover error {e}"),
        Ok(proof) => assert_eq!(
            sumcheck::verify::<P, _>(&params, &proof, &MockCommitment, &mut transcript()),
            Err(Error::TerminalMismatch)
        ),
    }
    let (proof, _) = baseline::prove_reduction::<P>(&witness, b"c", &mut transcript()).unwrap();
    assert_eq!(
        baseline::verify_reduction::<P>(log_n, b"c", &proof, &mut transcript()),
        Err(Error::TerminalMismatch)
    );
}

#[test]
fn non_boolean_witness_is_rejected() {
    for log_n in [10, 14] {
        non_boolean::<P64>(log_n);
        non_boolean::<P128>(log_n);
    }
}

fn tampering<P: Prime>(log_n: usize) {
    let params = Parameters::balanced(log_n).unwrap();
    let witness = Witness::Bits(random_bits(log_n, 11));
    let proof =
        sumcheck::prove::<P, _>(&params, &witness, &MockCommitment, &mut transcript()).unwrap();
    let check = |p: &fastbool::Proof<P, MockCommitment>| {
        sumcheck::verify::<P, _>(&params, p, &MockCommitment, &mut transcript())
    };
    let one = P::E::ONE;

    let mut bad = proof.clone();
    bad.reduction.rounds[3][0] += one;
    assert!(check(&bad).is_err());
    let mut bad = proof.clone();
    bad.reduction.rounds[log_n - 1][1] += one;
    assert!(check(&bad).is_err());
    let mut bad = proof.clone();
    bad.reduction.attempt = 1;
    assert!(check(&bad).is_err());
    let mut bad = proof.clone();
    bad.reduction.attempt = fastbool::MAX_PROJECTION_ATTEMPTS;
    assert!(matches!(check(&bad), Err(Error::ProofShape(_))));
    let mut bad = proof.clone();
    bad.reduction.outputs[0] += 1;
    assert!(check(&bad).is_err());
    // Outputs at the ends of the i32 range exceed the norm cap.
    for extreme in [i32::MAX, i32::MIN] {
        let mut bad = proof.clone();
        bad.reduction.outputs[params.outputs() - 1] = extreme;
        let last_group = params.groups() - 1;
        assert_eq!(check(&bad), Err(Error::NormTooLarge { group: last_group }));
    }
    let mut bad = proof.clone();
    bad.reduction.outputs.pop();
    assert!(matches!(check(&bad), Err(Error::ProofShape(_))));
    let mut bad = proof.clone();
    bad.reduction.terminal += one;
    assert!(check(&bad).is_err());
    let mut bad = proof.clone();
    bad.reduction.rounds.pop();
    assert!(matches!(check(&bad), Err(Error::ProofShape(_))));
    let mut bad = proof.clone();
    bad.commitment[0] ^= 1;
    assert!(check(&bad).is_err());
    let mut bad = proof.clone();
    if let Witness::Bits(b) = &bad.opening {
        let mut words = b.words().to_vec();
        words[0] ^= 1;
        bad.opening = Witness::Bits(BitVec::from_words(words, b.len()).unwrap());
    }
    assert!(matches!(check(&bad), Err(Error::Opening(_))));
    // A different transcript domain changes every challenge.
    assert!(sumcheck::verify::<P, _>(
        &params,
        &proof,
        &MockCommitment,
        &mut Shake256Transcript::new(b"other")
    )
    .is_err());
}

#[test]
fn tampered_proofs_are_rejected() {
    tampering::<P64>(12);
    tampering::<P128>(12);
}

fn baseline_round_trip<P: Prime>(log_n: usize) {
    let bits = random_bits(log_n, 21);
    let witness = Witness::<P::F>::Bits(bits.clone());
    let (proof, claim) = baseline::prove_reduction::<P>(&witness, b"c", &mut transcript()).unwrap();
    let checked = baseline::verify_reduction::<P>(log_n, b"c", &proof, &mut transcript()).unwrap();
    assert_eq!(claim, checked);
    assert_eq!(witness.evaluate(&claim.point), claim.value);

    // The histogram startup and the dense path give the same proof.
    let values = Witness::Values(
        (0..1usize << log_n)
            .map(|i| P::F::from_u64(bits.bit(i).into()))
            .collect(),
    );
    let (dense, _) = baseline::prove_reduction::<P>(&values, b"c", &mut transcript()).unwrap();
    assert_eq!(proof, dense);

    let mut bad = proof.clone();
    bad.rounds[2][2] += P::E::ONE;
    assert!(baseline::verify_reduction::<P>(log_n, b"c", &bad, &mut transcript()).is_err());
}

#[test]
fn baseline_round_trips() {
    for log_n in [10, 11, 14, 16] {
        baseline_round_trip::<P64>(log_n);
        baseline_round_trip::<P128>(log_n);
    }
}

#[test]
fn reduction_claim_matches_the_witness() {
    let params = Parameters::balanced(12).unwrap();
    let witness = Witness::Bits(random_bits(12, 5));
    let (proof, claim) = sumcheck::prove_reduction::<P64>(
        &params,
        &witness,
        b"c",
        params.default_startup(),
        &mut transcript(),
    )
    .unwrap();
    let checked =
        sumcheck::verify_reduction::<P64>(&params, b"c", &proof, &mut transcript()).unwrap();
    assert_eq!(claim, checked);
    assert_eq!(witness.evaluate(&claim.point), claim.value);
}

/// Unpack a bit vector to one byte per bit.
fn to_bytes(bits: &BitVec) -> Vec<u8> {
    (0..bits.len()).map(|i| u8::from(bits.bit(i))).collect()
}

/// Prove from a byte source with the shipped parameters for `2^20`, and
/// check that the verifier accepts and the claim opens to the source.
fn json_round_trip<P: Prime>(json: &[u8]) {
    let params = Parameters::from_json::<P::F>(json).unwrap();
    assert_eq!(params.log_n(), 20);
    let bits = random_bits(20, 33);
    let bytes = to_bytes(&bits);
    let mut timings = fastbool::Timings::default();
    let (proof, claim) =
        sumcheck::prove_bytes_timed::<P>(&params, &bytes, b"c", &mut transcript(), &mut timings)
            .unwrap();
    for phase in ["pack", "sample", "forward", "sumcheck"] {
        assert!(timings.phases.iter().any(|(p, _)| *p == phase), "{phase}");
    }
    let mut verifier_timings = fastbool::Timings::default();
    let checked = sumcheck::verify_reduction_timed::<P>(
        &params,
        b"c",
        &proof,
        &mut transcript(),
        &mut verifier_timings,
    )
    .unwrap();
    assert_eq!(claim, checked);
    let witness = Witness::<P::F>::Bits(bits);
    assert_eq!(witness.evaluate(&claim.point), claim.value);

    let mut bad = proof.clone();
    bad.rounds[10][1] += P::E::ONE;
    assert!(sumcheck::verify_reduction::<P>(&params, b"c", &bad, &mut transcript()).is_err());
}

#[test]
fn shipped_parameters_round_trip_at_log_n_20() {
    json_round_trip::<P64>(include_bytes!("../../../params/p64/n20.json"));
    json_round_trip::<P128>(include_bytes!("../../../params/p128/n20.json"));
}

#[test]
fn shipped_parameters_reject_the_wrong_prime() {
    assert!(Parameters::from_json::<<P128 as Prime>::F>(include_bytes!(
        "../../../params/p64/n20.json"
    ))
    .is_err());
}

fn baseline_from_bytes<P: Prime>(log_n: usize, rounds: usize) {
    let bits = random_bits(log_n, 41);
    let bytes = to_bytes(&bits);
    let mut timings = fastbool::Timings::default();
    let (from_bytes, claim) =
        baseline::prove_bytes_timed::<P>(&bytes, rounds, b"c", &mut transcript(), &mut timings)
            .unwrap();
    let witness = Witness::<P::F>::Bits(bits);
    let (from_bits, _) =
        baseline::prove_reduction_with::<P>(&witness, rounds, b"c", &mut transcript()).unwrap();
    let (dense, _) = baseline::prove_dense::<P>(&witness, b"c", &mut transcript()).unwrap();
    assert_eq!(from_bytes, from_bits, "rounds {rounds}");
    assert_eq!(from_bytes, dense, "rounds {rounds}");
    let checked =
        baseline::verify_reduction::<P>(log_n, b"c", &from_bytes, &mut transcript()).unwrap();
    assert_eq!(claim, checked);
    assert_eq!(witness.evaluate(&claim.point), claim.value);
}

#[test]
fn baseline_inputs_give_the_same_proof() {
    for (log_n, rounds) in [(9, 3), (12, 3), (15, 3), (17, 3), (10, 4), (13, 4), (18, 4)] {
        baseline_from_bytes::<P64>(log_n, rounds);
        baseline_from_bytes::<P128>(log_n, rounds);
    }
    // Long enough that the 4-round histogram spans several outer blocks.
    baseline_from_bytes::<P64>(21, 4);
}

#[test]
fn byte_sources_must_be_boolean() {
    let mut bytes = to_bytes(&random_bits(12, 2));
    bytes[777] = 2;
    assert!(BitVec::from_bytes(&bytes).is_err());
    assert!(baseline::patterns_from_bytes(&bytes).is_err());
    assert!(baseline::patterns16_from_bytes(&bytes).is_err());
    let params = Parameters::balanced(12).unwrap();
    let mut timings = fastbool::Timings::default();
    assert!(sumcheck::prove_bytes_timed::<P64>(
        &params,
        &bytes,
        b"c",
        &mut transcript(),
        &mut timings
    )
    .is_err());
}

#[test]
fn bytes_and_bits_give_the_same_fastbool_proof() {
    let params = Parameters::balanced(14).unwrap();
    let bits = random_bits(14, 8);
    let bytes = to_bytes(&bits);
    let witness = Witness::Bits(bits);
    let (expected, _) = sumcheck::prove_reduction::<P128>(
        &params,
        &witness,
        b"c",
        params.default_startup(),
        &mut transcript(),
    )
    .unwrap();
    let (got, _) = sumcheck::prove_bytes_timed::<P128>(
        &params,
        &bytes,
        b"c",
        &mut transcript(),
        &mut fastbool::Timings::default(),
    )
    .unwrap();
    assert_eq!(expected, got);
}

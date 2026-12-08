//! FastBool through the spongefish adapter.
#![cfg(feature = "spongefish")]
use fastbool::field::{Field, Prime, P128, P64};
use fastbool::io_pattern::IoPattern;
use fastbool::spongefish::{session_tag, SpongefishTranscript};
use fastbool::sumcheck::{self, OpeningClaim};
use fastbool::{BitVec, Error, MockCommitment, Parameters, ReductionProof, Transcript, Witness};
use spongefish::{LengthPrefixed, Narg, ProverState, SessionId, VerifierState};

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

const COMMITMENT: [u8; 32] = [7; 32];

/// The session identifier and encoded instance for FastBool at `params`.
fn session<P: Prime>(params: &Parameters) -> (SessionId, Vec<u8>) {
    let pattern = IoPattern::fastbool::<P>(params, COMMITMENT.len());
    let id = Narg::derive_session_id(&session_tag(b"fastbool-tests", &pattern));
    (id, params.encode())
}

fn prove<P: Prime>(
    params: &Parameters,
    witness: &Witness<P::F>,
) -> (ReductionProof<P>, OpeningClaim<P::E>, Vec<u8>) {
    let (id, instance) = session::<P>(params);
    let mut state: ProverState = ProverState::new(&id, &LengthPrefixed(instance.as_slice()));
    let (proof, claim) = sumcheck::prove_reduction::<P>(
        params,
        witness,
        &COMMITMENT,
        params.default_startup(),
        &mut SpongefishTranscript::new(&mut state),
    )
    .unwrap();
    (proof, claim, state.into_narg_string())
}

fn verify<P: Prime>(
    params: &Parameters,
    proof: &ReductionProof<P>,
    narg: &[u8],
) -> Result<OpeningClaim<P::E>, Error> {
    let (id, instance) = session::<P>(params);
    let mut state: VerifierState =
        VerifierState::new(&id, &LengthPrefixed(instance.as_slice()), narg);
    let claim = sumcheck::verify_reduction::<P>(
        params,
        &COMMITMENT,
        proof,
        &mut SpongefishTranscript::new(&mut state),
    )?;
    state
        .check_eof()
        .map_err(|_| Error::ProofShape("trailing NARG bytes".into()))?;
    Ok(claim)
}

fn round_trip<P: Prime>(log_n: usize) {
    let params = Parameters::balanced(log_n).unwrap();
    let witness = Witness::Bits(random_bits(log_n, 3));
    let (proof, claim, narg) = prove::<P>(&params, &witness);
    // FastBool's messages travel in `proof`, not in the NARG string.
    assert!(narg.is_empty());
    assert_eq!(verify::<P>(&params, &proof, &narg).unwrap(), claim);
    assert_eq!(witness.evaluate(&claim.point), claim.value);

    // Changing one prover message makes verification fail.
    let mut bad = proof.clone();
    bad.attempt = 1;
    assert!(verify::<P>(&params, &bad, &narg).is_err());
    let mut bad = proof.clone();
    bad.attempt = fastbool::MAX_PROJECTION_ATTEMPTS;
    assert!(matches!(verify::<P>(&params, &bad, &narg), Err(Error::ProofShape(_))));
    let mut bad = proof.clone();
    bad.rounds[2][0] += P::E::ONE;
    assert!(verify::<P>(&params, &bad, &narg).is_err());
    let mut bad = proof.clone();
    bad.outputs[1] += 1;
    assert!(verify::<P>(&params, &bad, &narg).is_err());
    let mut bad = proof.clone();
    bad.terminal += P::E::ONE;
    assert!(verify::<P>(&params, &bad, &narg).is_err());
}

#[test]
fn fastbool_round_trips_through_spongefish() {
    for log_n in [10, 12] {
        round_trip::<P64>(log_n);
        round_trip::<P128>(log_n);
    }
}

/// The full protocol, commitment opening included, on the default
/// transcript and through the adapter: both verify, and the challenges
/// differ.
#[test]
fn full_proof_through_spongefish() {
    let params = Parameters::balanced(10).unwrap();
    let witness = Witness::Bits(random_bits(10, 9));
    let (id, instance) = session::<P64>(&params);
    let instance = LengthPrefixed(instance.as_slice());
    let mut state: ProverState = ProverState::new(&id, &instance);
    let proof = sumcheck::prove::<P64, _>(
        &params,
        &witness,
        &MockCommitment,
        &mut SpongefishTranscript::new(&mut state),
    )
    .unwrap();
    let narg = state.into_narg_string();
    let mut state: VerifierState = VerifierState::new(&id, &instance, &narg);
    sumcheck::verify::<P64, _>(
        &params,
        &proof,
        &MockCommitment,
        &mut SpongefishTranscript::new(&mut state),
    )
    .unwrap();
    state.check_eof().unwrap();

    let mut shake = fastbool::Shake256Transcript::new(b"fastbool-tests");
    let other = sumcheck::prove::<P64, _>(&params, &witness, &MockCommitment, &mut shake).unwrap();
    assert_ne!(proof.reduction, other.reduction);
}

/// A changed message changes every later challenge, on the prover side
/// and on the verifier side alike.
#[test]
fn challenges_depend_on_earlier_messages() {
    let id = Narg::derive_session_id(b"fastbool-tests/adapter");
    let instance = [1u8; 8];
    let draw = |message: &[u8]| {
        let mut prover: ProverState = ProverState::new(&id, &instance);
        let mut t = SpongefishTranscript::new(&mut prover);
        t.absorb(b"round", message);
        let mut bytes = [0u8; 45];
        t.challenge_bytes(b"round-challenge", &mut bytes);
        let field = t.challenge::<<P64 as Prime>::F, <P64 as Prime>::E>(b"round-challenge");

        let mut verifier: VerifierState = VerifierState::new(&id, &instance, &[]);
        let mut t = SpongefishTranscript::new(&mut verifier);
        t.absorb(b"round", message);
        let mut again = [0u8; 45];
        t.challenge_bytes(b"round-challenge", &mut again);
        assert_eq!(bytes, again);
        assert_eq!(
            field,
            t.challenge::<<P64 as Prime>::F, <P64 as Prime>::E>(b"round-challenge")
        );
        (bytes, field)
    };
    let (bytes, field) = draw(b"message");
    let (other_bytes, other_field) = draw(b"messagf");
    assert_ne!(bytes, other_bytes);
    assert_ne!(field, other_field);
}

#[test]
fn session_tags_bind_the_parameters() {
    let a = Parameters::balanced(10).unwrap();
    let b = Parameters::balanced(11).unwrap();
    let tag = |p: &Parameters| session_tag(b"app", &IoPattern::fastbool::<P64>(p, 32));
    assert_ne!(tag(&a), tag(&b));
    assert_ne!(
        session_tag(b"app", &IoPattern::fastbool::<P64>(&a, 32)),
        session_tag(b"app2", &IoPattern::fastbool::<P64>(&a, 32))
    );
}

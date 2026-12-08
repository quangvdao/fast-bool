//! The SHAKE256 transcript's outputs, pinned to the values of the
//! implementation before the transcript became a trait (the proof digests
//! were re-pinned when the parameter absorbs began binding the field and again
//! when the bounded projection retry counter was added), and the I/O
//! patterns checked against the calls the protocols make.
use fastbool::baseline;
use fastbool::field::{Ext2, ExtensionField, Field, Fp128, Fp64, Prime, PrimeField, P128, P64};
use fastbool::io_pattern::{IoPattern, Operation};
use fastbool::sumcheck;
use fastbool::{BitVec, Parameters, Shake256Transcript, Transcript, Witness};
use sha3::digest::{ExtendableOutput, Update, XofReader};
use sha3::Shake256;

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

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn encode<F: Field>(values: &[F]) -> Vec<u8> {
    let mut out = Vec::new();
    for &v in values {
        v.encode(&mut out);
    }
    out
}

/// A 16-byte SHAKE256 digest of field elements, in hex.
fn digest<F: Field>(values: &[F]) -> String {
    let mut hasher = Shake256::default();
    hasher.update(&encode(values));
    let mut out = [0u8; 16];
    hasher.finalize_xof().read(&mut out);
    hex(&out)
}

/// The digest of a FastBool proof at `2^12`: outputs, then rounds and
/// terminal.
fn fastbool_digest<P: Prime>() -> (String, String) {
    let params = Parameters::balanced(12).unwrap();
    let witness = Witness::Bits(random_bits(12, 5));
    let (proof, _) = sumcheck::prove_reduction::<P>(
        &params,
        &witness,
        b"c",
        params.default_startup(),
        &mut Shake256Transcript::new(b"fastbool-pin"),
    )
    .unwrap();
    let mut rest: Vec<P::E> = proof.rounds.iter().flatten().copied().collect();
    rest.push(proof.terminal);
    let outputs: Vec<P::F> = proof
        .outputs
        .iter()
        .map(|&y| P::F::from_i64(y.into()))
        .collect();
    (digest(&outputs), digest(&rest))
}

fn baseline_digest<P: Prime>() -> String {
    let witness = Witness::<P::F>::Bits(random_bits(12, 5));
    let (proof, _) = baseline::prove_reduction::<P>(
        &witness,
        b"c",
        &mut Shake256Transcript::new(b"fastbool-pin"),
    )
    .unwrap();
    let mut all: Vec<P::E> = proof.rounds.iter().flatten().copied().collect();
    all.push(proof.terminal);
    digest(&all)
}

#[test]
fn shake256_challenges_are_pinned() {
    let mut t = Shake256Transcript::new(b"fastbool-pin");
    t.absorb(b"message", b"hello");
    t.absorb_fields(b"fields", &[Fp64::from_u64(1), Fp64::from_u64(2)]);
    let mut seed = [0u8; 32];
    t.challenge_bytes(b"projection-seed", &mut seed);
    let ext: Ext2 = t.challenge::<Fp64, Ext2>(b"round-challenge");
    let vector = t.challenge_vector::<Fp128, Fp128>(b"output-weights", 3);
    assert_eq!(
        hex(&seed),
        "45adb8e24667c7b42717190b907a8407572949c857935de98e4f77536207a47a"
    );
    assert_eq!(hex(&encode(&[ext])), "18d849fe39278885767a78e77beaca06");
    assert_eq!(
        hex(&encode(&vector)),
        "2210cc442f87ca15f63853a68909363a036eb47fd10bc377\
         d37dd89df778c6fea772f53706981f5eb54b20eb458d681b"
    );
}

#[test]
fn shake256_proofs_are_pinned() {
    let pair = |a: &str, b: &str| (a.to_string(), b.to_string());
    assert_eq!(
        fastbool_digest::<P64>(),
        pair(
            "41dc9501cb5b31e1eb3a9499a739ff03",
            "9f05928ab2e79b8ea4bd1154514db3cd"
        )
    );
    assert_eq!(
        fastbool_digest::<P128>(),
        pair(
            "7716ccb4d9e77a53bf9ae8703e07fd7b",
            "64f61e3183fed301149531e0c7436f5f"
        )
    );
    assert_eq!(baseline_digest::<P64>(), "aacd3bcf4990b0a29ff6b9d8b4ea70d6");
    assert_eq!(
        baseline_digest::<P128>(),
        "26e2887ccdf0610899a1e18d262bb630"
    );
}

/// A transcript that records every call FastBool makes and delegates to
/// SHAKE256.
struct Recorder {
    inner: Shake256Transcript,
    log: Vec<Operation>,
}

impl Recorder {
    fn new() -> Self {
        Self {
            inner: Shake256Transcript::new(b"fastbool-pattern"),
            log: Vec::new(),
        }
    }
}

/// Labels in the operation log must be `'static`; FastBool's labels are
/// string literals, so leaking them in a test is harmless.
fn leak(label: &[u8]) -> &'static [u8] {
    Box::leak(label.to_vec().into_boxed_slice())
}

impl Transcript for Recorder {
    fn absorb(&mut self, label: &[u8], message: &[u8]) {
        let (label, bytes) = (leak(label), message.len());
        self.log.push(Operation::Absorb { label, bytes });
        self.inner.absorb(label, message);
    }

    fn challenge_bytes(&mut self, label: &[u8], out: &mut [u8]) {
        let (label, bytes) = (leak(label), out.len());
        self.log.push(Operation::ChallengeBytes { label, bytes });
        self.inner.challenge_bytes(label, out);
    }

    fn challenge_vector<F: PrimeField, E: ExtensionField<F>>(
        &mut self,
        label: &[u8],
        count: usize,
    ) -> Vec<E> {
        let label = leak(label);
        self.log.push(Operation::Challenges { label, count });
        self.inner.challenge_vector::<F, E>(label, count)
    }
}

fn fastbool_pattern<P: Prime>() {
    let params = Parameters::balanced(12).unwrap();
    let witness = Witness::Bits(random_bits(12, 5));
    let commitment = [3u8; 40];
    let mut prover = Recorder::new();
    let (proof, _) = sumcheck::prove_reduction::<P>(
        &params,
        &witness,
        &commitment,
        params.default_startup(),
        &mut prover,
    )
    .unwrap();
    let mut verifier = Recorder::new();
    sumcheck::verify_reduction::<P>(&params, &commitment, &proof, &mut verifier).unwrap();
    let pattern = IoPattern::fastbool::<P>(&params, commitment.len());
    assert_eq!(prover.log, pattern.operations);
    assert_eq!(verifier.log, pattern.operations);
}

fn baseline_pattern<P: Prime>() {
    let witness = Witness::<P::F>::Bits(random_bits(12, 5));
    let mut prover = Recorder::new();
    let (proof, _) = baseline::prove_reduction::<P>(&witness, b"c", &mut prover).unwrap();
    let mut verifier = Recorder::new();
    baseline::verify_reduction::<P>(12, b"c", &proof, &mut verifier).unwrap();
    let pattern = IoPattern::baseline::<P>(12, 1);
    assert_eq!(prover.log, pattern.operations);
    assert_eq!(verifier.log, pattern.operations);
}

#[test]
fn io_patterns_match_the_protocols() {
    fastbool_pattern::<P64>();
    fastbool_pattern::<P128>();
    baseline_pattern::<P64>();
    baseline_pattern::<P128>();
    let params = Parameters::balanced(12).unwrap();
    let encoded = IoPattern::fastbool::<P64>(&params, 32).encode();
    assert_ne!(encoded, IoPattern::fastbool::<P128>(&params, 32).encode());
    assert_ne!(encoded, IoPattern::fastbool::<P64>(&params, 33).encode());
    let other = Parameters::balanced(13).unwrap();
    assert_ne!(encoded, IoPattern::fastbool::<P64>(&other, 32).encode());
}

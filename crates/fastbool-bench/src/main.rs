//! Time the FastBool and baseline reductions for one prime and size, and
//! print one JSONL row per run.
//!
//! ```text
//! fastbool-bench --prime p64|p128 --log-n N [--params-dir params]
//!                [--variants fastbool,baseline,oracle] [--reps 5] [--seed S]
//!                [--commit HASH] [--machine NAME] [--memory 0|1]
//! ```
//!
//! With `--memory 1` the binary runs the single listed variant once, without
//! the oracle check, and prints one row with `peak_rss_bytes`, the process's
//! maximum resident set size from `getrusage`. In this mode the source is
//! generated directly as packed bits (`2^log_n / 8` bytes, the same bits as
//! the byte source), FastBool skips packing, the baseline gathers its
//! patterns from the packed words, and both provers keep the packed source
//! until they finish, as a prover keeps its committed vector. The peak is
//! therefore the packed source plus the prover's own memory. Run one process
//! per variant.
//!
//! Each variant runs once as a warmup and then `--reps` measured times.
//! Repetition `k` runs the variants in the listed order rotated by `k`, and
//! every variant in a repetition reads the source from the same seed. The
//! source is one byte per bit with density 1/2, regenerated from the seed
//! before each run (untimed) and freed right after packing or pattern
//! gathering (untimed), so the largest sizes fit in memory.
//!
//! - `fastbool` records `pack`, `sample`, `forward` and `sumcheck` for the
//!   prover, and `weight` (streaming matrix expansion and evaluation) and
//!   `rest` for the verifier.
//! - `baseline` (the published baseline: three pattern rounds with 8-bit
//!   patterns below `n = 2^23`, four with 16-bit patterns from there on)
//!   and `baseline3` (three rounds at every size) record
//!   `startup` (pattern gather, histogram, pattern rounds) and `dense`
//!   (every later round, the first one from pairs of patterns) for the
//!   prover, and the verifier total.
//! - `oracle` evaluates the source's multilinear extension at a point
//!   directly, in O(n): one fold from the bytes, then dense folds.
//!
//! The warmup checks every claim against the oracle when `n <= 2^28`.
//! Neither protocol includes a polynomial commitment: the transcript
//! absorbs a fixed 32-byte stand-in. The kernels run on one thread.
use fastbool::field::{Field, Prime, P128, P64};
use fastbool::kernels::{dispatch, field, par};
use fastbool::{
    baseline, sumcheck, BitVec, Parameters, Shake256Transcript, Timings, Transcript, Witness,
};
use std::process::{Command, ExitCode};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

struct Args {
    prime: String,
    log_n: usize,
    params_dir: String,
    variants: Vec<String>,
    reps: usize,
    seed: u64,
    commit: String,
    machine: String,
    memory: bool,
}

fn parse() -> Result<Args, String> {
    let mut args = Args {
        prime: "p64".into(),
        log_n: 20,
        params_dir: "params".into(),
        variants: vec!["fastbool".into(), "baseline".into()],
        reps: 5,
        seed: 1,
        commit: "unknown".into(),
        machine: machine(),
        memory: false,
    };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let value = it.next().ok_or(format!("{flag} needs a value"))?;
        match flag.as_str() {
            "--prime" => args.prime = value,
            "--log-n" => args.log_n = value.parse().map_err(|e| format!("--log-n: {e}"))?,
            "--params-dir" => args.params_dir = value,
            "--variants" => args.variants = value.split(',').map(str::to_string).collect(),
            "--reps" => args.reps = value.parse().map_err(|e| format!("--reps: {e}"))?,
            "--seed" => args.seed = value.parse().map_err(|e| format!("--seed: {e}"))?,
            "--commit" => args.commit = value,
            "--machine" => args.machine = value,
            "--memory" => args.memory = value == "1",
            _ => return Err(format!("unknown flag {flag}")),
        }
    }
    Ok(args)
}

/// Trimmed stdout of a command, or "unknown".
fn command(program: &str, args: &[&str]) -> String {
    Command::new(program)
        .args(args)
        .output()
        .ok()
        .and_then(|out| String::from_utf8(out.stdout).ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "unknown".into())
}

/// The CPU model: `sysctl machdep.cpu.brand_string` on macOS, the
/// `model name` line of `/proc/cpuinfo` on Linux.
fn machine() -> String {
    if cfg!(target_os = "macos") {
        return command("sysctl", &["-n", "machdep.cpu.brand_string"]);
    }
    std::fs::read_to_string("/proc/cpuinfo")
        .ok()
        .and_then(|info| {
            info.lines()
                .find(|l| l.starts_with("model name"))
                .and_then(|l| l.split_once(':'))
                .map(|(_, name)| name.trim().to_string())
        })
        .unwrap_or_else(|| "unknown".into())
}

/// The 1-, 5- and 15-minute load averages as a JSON array: from
/// `sysctl vm.loadavg` on macOS, `/proc/loadavg` on Linux, and `null` when
/// neither is readable.
fn load() -> String {
    let raw = if cfg!(target_os = "macos") {
        command("sysctl", &["-n", "vm.loadavg"])
    } else {
        std::fs::read_to_string("/proc/loadavg").unwrap_or_default()
    };
    let nums: Vec<&str> = raw
        .trim_matches(|c| c == '{' || c == '}' || c == ' ')
        .split_whitespace()
        .take(3)
        .filter(|x| x.parse::<f64>().is_ok())
        .collect();
    if nums.len() == 3 {
        format!("[{}]", nums.join(","))
    } else {
        "null".into()
    }
}

fn unix_time() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64())
}

/// Maximum resident set size of this process so far, in bytes.
#[allow(unsafe_code)]
fn peak_rss_bytes() -> u64 {
    // SAFETY: rusage is plain integers, so all-zero bytes are a valid value.
    let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
    // SAFETY: `usage` is a valid, writable rusage.
    let rc = unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut usage) };
    if rc != 0 {
        return 0;
    }
    // macOS reports bytes; Linux reports KiB.
    let raw = usage.ru_maxrss as u64;
    if cfg!(target_os = "macos") {
        raw
    } else {
        raw * 1024
    }
}

/// `2^log_n` pseudo-random bits, one per byte (splitmix64, density 1/2).
fn source_bytes(log_n: usize, seed: u64) -> Vec<u8> {
    let mut state = seed.wrapping_mul(0x2545_f491_4f6c_dd1d);
    let mut bytes = vec![0u8; 1 << log_n];
    for chunk in bytes.as_chunks_mut::<64>().0 {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        for (j, b) in chunk.iter_mut().enumerate() {
            *b = ((z >> j) & 1) as u8;
        }
    }
    bytes
}

/// The bits of [`source_bytes`], packed: word `i` holds bytes `64 i ..
/// 64 i + 64`, which are the bits of one splitmix64 output.
fn source_words(log_n: usize, seed: u64) -> Vec<u64> {
    let mut state = seed.wrapping_mul(0x2545_f491_4f6c_dd1d);
    let mut words = vec![0u64; (1 << log_n) / 64];
    for w in words.iter_mut() {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        *w = z ^ (z >> 31);
    }
    words
}

/// The source a run starts from: one byte per bit (timed runs) or packed
/// bits (`--memory 1`).
enum Source {
    Bytes(Vec<u8>),
    Packed(BitVec),
}

impl Source {
    /// Free a byte source and return a packed one, which the caller keeps
    /// until the prover finishes.
    fn release(self) -> Option<BitVec> {
        match self {
            Source::Bytes(_) => None,
            Source::Packed(bits) => Some(bits),
        }
    }
}

/// `s~(point)` for a byte-per-bit source, binding the top bit first.
fn oracle<P: Prime>(bytes: &[u8], point: &[P::E]) -> P::E {
    let half = bytes.len() / 2;
    let r = point[0];
    // (lo, hi) in {0,1}^2 folds to lo + r (hi - lo).
    let table = [P::E::ZERO, r, P::E::ONE - r, P::E::ONE];
    let mut xs: Vec<P::E> = bytes[..half]
        .iter()
        .zip(&bytes[half..])
        .map(|(&lo, &hi)| table[usize::from(2 * lo + hi)])
        .collect();
    for &r in &point[1..] {
        field::fold(&mut xs, r);
    }
    xs[0]
}

/// One timed run: prover and verifier phases in milliseconds, plus
/// variant-specific fields for the JSONL row.
struct Run {
    prover: Timings,
    verifier: Timings,
    extra: String,
}

const DOMAIN: &[u8] = b"fastbool-bench";
const COMMITMENT: [u8; 32] = [0; 32];

/// A hash of the final claim. The claim's point comes from the transcript,
/// so two runs with equal hashes sent the same proof.
fn claim_hash<E: std::fmt::Debug>(claim: &fastbool::OpeningClaim<E>) -> u64 {
    use std::hash::{DefaultHasher, Hasher};
    let mut h = DefaultHasher::new();
    h.write(format!("{:?}|{:?}", claim.point, claim.value).as_bytes());
    h.finish()
}

fn run<P: Prime>(
    variant: &str,
    params: &Parameters,
    seed: u64,
    check: bool,
    packed: bool,
) -> Result<Run, String> {
    let log_n = params.log_n();
    let source = if packed {
        Source::Packed(
            BitVec::from_words(source_words(log_n, seed), 1 << log_n)
                .map_err(|e| e.to_string())?,
        )
    } else {
        Source::Bytes(source_bytes(log_n, seed))
    };
    let mut prover = Timings::default();
    let mut verifier = Timings::default();
    let check_claim = |claim: &fastbool::OpeningClaim<P::E>| -> Result<(), String> {
        if check && oracle::<P>(&source_bytes(log_n, seed), &claim.point) != claim.value {
            return Err(format!("{variant}: the claim does not open to the source"));
        }
        Ok(())
    };
    let extra = match variant {
        "fastbool" => {
            let startup = params.default_startup();
            let bits = match source {
                Source::Packed(bits) => bits,
                Source::Bytes(bytes) => prover
                    .time("pack", || BitVec::from_bytes(&bytes))
                    .map_err(|e| e.to_string())?,
            };
            let witness = Witness::<P::F>::Bits(bits);
            let (proof, claim) = sumcheck::prove_reduction_timed::<P>(
                params,
                &witness,
                &COMMITMENT,
                startup,
                &mut Shake256Transcript::new(DOMAIN),
                &mut prover,
            )
            .map_err(|e| e.to_string())?;
            drop(witness);
            let checked = sumcheck::verify_reduction_timed::<P>(
                params,
                &COMMITMENT,
                &proof,
                &mut Shake256Transcript::new(DOMAIN),
                &mut verifier,
            )
            .map_err(|e| e.to_string())?;
            if claim != checked {
                return Err("fastbool: prover and verifier claims differ".into());
            }
            check_claim(&claim)?;
            format!(
                "\"startup_depth\":{startup},\"claim_hash\":\"{:016x}\"",
                claim_hash(&claim)
            )
        }
        "baseline" | "baseline3" => {
            let rounds = if variant == "baseline3" {
                3
            } else {
                baseline::pattern_rounds(log_n)
            };
            // A packed source stays alive until the prover finishes.
            let kept;
            let (proof, claim) = match rounds {
                3 => {
                    let patterns = prover
                        .time("startup", || match &source {
                            Source::Bytes(bytes) => baseline::patterns_from_bytes(bytes),
                            Source::Packed(bits) => baseline::patterns_from_bits(bits),
                        })
                        .map_err(|e| e.to_string())?;
                    kept = source.release();
                    baseline::prove_patterns_timed::<P, u8>(
                        patterns,
                        log_n,
                        &COMMITMENT,
                        &mut Shake256Transcript::new(DOMAIN),
                        &mut prover,
                    )
                }
                4 => {
                    let patterns = prover
                        .time("startup", || match &source {
                            Source::Bytes(bytes) => baseline::patterns16_from_bytes(bytes),
                            Source::Packed(bits) => baseline::patterns16_from_bits(bits),
                        })
                        .map_err(|e| e.to_string())?;
                    kept = source.release();
                    baseline::prove_patterns_timed::<P, u16>(
                        patterns,
                        log_n,
                        &COMMITMENT,
                        &mut Shake256Transcript::new(DOMAIN),
                        &mut prover,
                    )
                }
                r => return Err(format!("no pattern gather for {r} rounds")),
            }
            .map_err(|e| e.to_string())?;
            drop(kept);
            let checked = verifier
                .time("rest", || {
                    baseline::verify_reduction::<P>(
                        log_n,
                        &COMMITMENT,
                        &proof,
                        &mut Shake256Transcript::new(DOMAIN),
                    )
                })
                .map_err(|e| e.to_string())?;
            if claim != checked {
                return Err(format!("{variant}: prover and verifier claims differ"));
            }
            check_claim(&claim)?;
            format!(
                "\"pattern_rounds\":{rounds},\"claim_hash\":\"{:016x}\"",
                claim_hash(&claim)
            )
        }
        "oracle" => {
            let Source::Bytes(bytes) = source else {
                return Err("the oracle reads a byte source".into());
            };
            let point = Shake256Transcript::new(b"fastbool-bench-oracle")
                .challenge_vector::<P::F, P::E>(b"point", log_n);
            let start = Instant::now();
            let value = oracle::<P>(&bytes, &point);
            prover
                .phases
                .push(("evaluate", start.elapsed().as_secs_f64() * 1e3));
            std::hint::black_box(value);
            String::new()
        }
        other => return Err(format!("unknown variant {other}")),
    };
    Ok(Run {
        prover,
        verifier,
        extra,
    })
}

fn phases_json(t: &Timings) -> String {
    let mut names: Vec<&str> = Vec::new();
    for (p, _) in &t.phases {
        if !names.contains(p) {
            names.push(p);
        }
    }
    let fields: Vec<String> = names
        .iter()
        .map(|p| format!("\"{p}\":{:.4}", t.get(p)))
        .collect();
    format!("{{{}}}", fields.join(","))
}

fn bench<P: Prime>(args: &Args, rustc: &str) -> Result<(), String> {
    let path = format!("{}/{}/n{}.json", args.params_dir, args.prime, args.log_n);
    let json = std::fs::read(&path).map_err(|e| format!("{path}: {e}"))?;
    let params = Parameters::from_json::<P::F>(&json).map_err(|e| e.to_string())?;
    if params.log_n() != args.log_n {
        return Err(format!("{path} is for log_n = {}", params.log_n()));
    }
    let threads = par::threads();
    if args.memory {
        if args.variants.len() != 1 || args.variants[0] == "oracle" {
            return Err("--memory 1 takes exactly one prover variant".into());
        }
        let variant = &args.variants[0];
        let seed = args.seed.wrapping_mul(1_000_003);
        let started = unix_time();
        let out = run::<P>(variant, &params, seed, false, true)?;
        let extra = if out.extra.is_empty() {
            String::new()
        } else {
            format!(",{}", out.extra)
        };
        println!(
            "{{\"variant\":\"{variant}\",\"prime\":\"{}\",\"log_n\":{},\"memory\":true,\"seed\":{seed},\"peak_rss_bytes\":{},\"prover_ms\":{:.4}{extra},\"backend\":\"{}\",\"threads\":{threads},\"machine\":\"{}\",\"rustc\":\"{}\",\"commit\":\"{}\",\"started\":{started:.3},\"finished\":{:.3},\"load_after\":{}}}",
            args.prime,
            args.log_n,
            peak_rss_bytes(),
            out.prover.total(),
            dispatch::backend().name(),
            args.machine.replace('"', "'"),
            rustc.replace('"', "'"),
            args.commit,
            unix_time(),
            load(),
        );
        return Ok(());
    }
    let check = args.log_n <= 28;
    let variants = &args.variants;
    // Repetition 0 is the warmup; it runs each variant once.
    for rep in 0..=args.reps {
        let seed = args.seed.wrapping_mul(1_000_003).wrapping_add(rep as u64);
        for k in 0..variants.len() {
            let variant = &variants[(k + rep) % variants.len()];
            let load_before = load();
            let started = unix_time();
            let out = run::<P>(variant, &params, seed, check && rep == 0, false)?;
            let finished = unix_time();
            let extra = if out.extra.is_empty() {
                String::new()
            } else {
                format!(",{}", out.extra)
            };
            println!(
                "{{\"variant\":\"{variant}\",\"prime\":\"{}\",\"log_n\":{},\"rep\":{},\"warmup\":{},\"order\":{k},\"seed\":{seed},\"prover_ms\":{:.4},\"verifier_ms\":{:.4},\"prover_phases\":{},\"verifier_phases\":{}{extra},\"checked\":{},\"backend\":\"{}\",\"threads\":{threads},\"machine\":\"{}\",\"rustc\":\"{}\",\"commit\":\"{}\",\"started\":{started:.3},\"finished\":{finished:.3},\"load_before\":{load_before},\"load_after\":{}}}",
                args.prime,
                args.log_n,
                rep,
                rep == 0,
                out.prover.total(),
                out.verifier.total(),
                phases_json(&out.prover),
                phases_json(&out.verifier),
                check && rep == 0 && variant != "oracle",
                dispatch::backend().name(),
                args.machine.replace('"', "'"),
                rustc.replace('"', "'"),
                args.commit,
                load(),
            );
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    let args = match parse() {
        Ok(args) => args,
        Err(e) => {
            eprintln!("fastbool-bench: {e}");
            return ExitCode::FAILURE;
        }
    };
    let rustc = command("rustc", &["--version"]);
    let result = match args.prime.as_str() {
        "p64" => bench::<P64>(&args, &rustc),
        "p128" => bench::<P128>(&args, &rustc),
        other => Err(format!("unknown prime {other}")),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("fastbool-bench: {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_source_matches_byte_source() {
        for seed in [1, 7, 1_000_003] {
            let packed = BitVec::from_bytes(&source_bytes(12, seed)).unwrap();
            assert_eq!(packed.words(), source_words(12, seed));
        }
    }

    #[test]
    fn baseline_patterns_agree_on_both_sources() {
        let bits = BitVec::from_words(source_words(14, 3), 1 << 14).unwrap();
        let bytes = source_bytes(14, 3);
        assert_eq!(
            baseline::patterns16_from_bits(&bits).unwrap(),
            baseline::patterns16_from_bytes(&bytes).unwrap()
        );
        assert_eq!(
            baseline::patterns_from_bits(&bits).unwrap(),
            baseline::patterns_from_bytes(&bytes).unwrap()
        );
    }
}

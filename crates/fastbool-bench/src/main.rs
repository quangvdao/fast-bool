//! Time one FastBool (or baseline) reduction and print a JSONL row.
//!
//! ```text
//! fastbool-bench [--prime p64|p128] [--log-n N] [--mode fastbool|baseline]
//!                [--machine NAME] [--seed S]
//! ```
//!
//! The prover time covers sampling the projection, the forward pass and
//! the sumcheck; the verifier time covers the round checks and evaluating
//! the projection weight from the seed. Neither includes a polynomial
//! commitment: the transcript absorbs a fixed 32-byte stand-in.
//! The thread count follows `RAYON_NUM_THREADS` when built with the
//! `parallel` feature, and is 1 otherwise.
use fastbool::field::{Prime, P128, P64};
use fastbool::kernels::dispatch;
use fastbool::{baseline, sumcheck, BitVec, Parameters, Transcript, Witness};
use std::process::ExitCode;
use std::time::Instant;

struct Args {
    prime: String,
    log_n: usize,
    mode: String,
    machine: String,
    seed: u64,
}

fn parse() -> Result<Args, String> {
    let mut args = Args {
        prime: "p64".into(),
        log_n: 20,
        mode: "fastbool".into(),
        machine: default_machine(),
        seed: 1,
    };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let value = it.next().ok_or(format!("{flag} needs a value"))?;
        match flag.as_str() {
            "--prime" => args.prime = value,
            "--log-n" => args.log_n = value.parse().map_err(|e| format!("--log-n: {e}"))?,
            "--mode" => args.mode = value,
            "--machine" => args.machine = value,
            "--seed" => args.seed = value.parse().map_err(|e| format!("--seed: {e}"))?,
            _ => return Err(format!("unknown flag {flag}")),
        }
    }
    Ok(args)
}

/// The CPU name on macOS, else `FASTBOOL_MACHINE`, else "unknown".
fn default_machine() -> String {
    if let Ok(name) = std::env::var("FASTBOOL_MACHINE") {
        return name;
    }
    std::process::Command::new("sysctl")
        .args(["-n", "machdep.cpu.brand_string"])
        .output()
        .ok()
        .and_then(|out| String::from_utf8(out.stdout).ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "unknown".into())
}

/// Deterministic pseudo-random bits (splitmix64).
fn random_bits(log_n: usize, seed: u64) -> BitVec {
    let mut state = seed;
    let words = (0..(1usize << log_n).div_ceil(64))
        .map(|_| {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        })
        .collect();
    BitVec::from_words(words, 1 << log_n).expect("log_n >= 6")
}

fn milliseconds(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1e3
}

/// Run once and return `(prover_ms, verifier_ms)`.
fn run<P: Prime>(args: &Args) -> Result<(f64, f64), String> {
    let commitment = [0u8; 32];
    let witness = Witness::<P::F>::Bits(random_bits(args.log_n, args.seed));
    let domain = b"fastbool-bench";
    match args.mode.as_str() {
        "fastbool" => {
            let params = Parameters::balanced(args.log_n).map_err(|e| e.to_string())?;
            let startup = params.default_startup();
            let start = Instant::now();
            let (proof, claim) = sumcheck::prove_reduction::<P>(
                &params,
                &witness,
                &commitment,
                startup,
                &mut Transcript::new(domain),
            )
            .map_err(|e| e.to_string())?;
            let prover = milliseconds(start);
            let start = Instant::now();
            let checked = sumcheck::verify_reduction::<P>(
                &params,
                &commitment,
                &proof,
                &mut Transcript::new(domain),
            )
            .map_err(|e| e.to_string())?;
            let verifier = milliseconds(start);
            assert_eq!(claim, checked);
            Ok((prover, verifier))
        }
        "baseline" => {
            let start = Instant::now();
            let (proof, claim) =
                baseline::prove_reduction::<P>(&witness, &commitment, &mut Transcript::new(domain))
                    .map_err(|e| e.to_string())?;
            let prover = milliseconds(start);
            let start = Instant::now();
            let checked = baseline::verify_reduction::<P>(
                args.log_n,
                &commitment,
                &proof,
                &mut Transcript::new(domain),
            )
            .map_err(|e| e.to_string())?;
            let verifier = milliseconds(start);
            assert_eq!(claim, checked);
            Ok((prover, verifier))
        }
        other => Err(format!("unknown mode {other}")),
    }
}

fn main() -> ExitCode {
    let args = match parse() {
        Ok(args) => args,
        Err(e) => {
            eprintln!("fastbool-bench: {e}");
            return ExitCode::FAILURE;
        }
    };
    let result = match args.prime.as_str() {
        "p64" => run::<P64>(&args),
        "p128" => run::<P128>(&args),
        other => Err(format!("unknown prime {other}")),
    };
    match result {
        Ok((prover, verifier)) => {
            println!(
                "{{\"machine\":\"{}\",\"backend\":\"{}\",\"threads\":{},\"mode\":\"{}\",\"prime\":\"{}\",\"log_n\":{},\"prover_ms\":{:.3},\"verifier_ms\":{:.3},\"peak_rss_bytes\":null}}",
                args.machine.replace('"', "'"),
                dispatch::backend().name(),
                threads(),
                args.mode,
                args.prime,
                args.log_n,
                prover,
                verifier
            );
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("fastbool-bench: {e}");
            ExitCode::FAILURE
        }
    }
}

/// Worker threads the kernels may use.
fn threads() -> usize {
    if cfg!(feature = "parallel") {
        std::env::var("RAYON_NUM_THREADS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get()))
    } else {
        1
    }
}

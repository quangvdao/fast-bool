//! `fastbool-params`: certify, size, search and verify FastBool parameters.
//!
//! ```text
//! fastbool-params certify --groups 4 --widths 43,43,43,43,40 [--write]
//! fastbool-params size --groups 4 --widths 43,43,43,43,40 --prime p64 --log-n 27 [--no-overflow]
//! fastbool-params search [--log-n 20-34] [--no-lean] [--root .]
//! fastbool-params verify [--root .]
//! fastbool-params bench-certify --groups 4 --widths 43,43,43,43,40
//! ```
//!
//! `--prime` takes `p64`, `p128` or a decimal prime. `search` writes
//! `params/`, `certificates/` and `results/` under `--root`. Set `RAYON_NUM_THREADS`
//! to bound the threads. The commit recorded in provenance comes from `git`, or
//! from `FASTBOOL_PARAMS_COMMIT` when the tree is not a git checkout.
use fastbool_params::certify::Certifier;
use fastbool_params::model::{parse_prime, Scalar, Topology, SOUNDNESS_BITS};
use fastbool_params::search::{run, SearchOptions};
use fastbool_params::size::{size_with, SizeOptions};
use fastbool_params::{certify, Certificate, ParamsFile};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::time::Instant;

struct Args(Vec<String>);

impl Args {
    fn value(&self, name: &str) -> Option<String> {
        self.0.iter().position(|a| a == name).and_then(|i| self.0.get(i + 1).cloned())
    }
    fn flag(&self, name: &str) -> bool {
        self.0.iter().any(|a| a == name)
    }
    fn required(&self, name: &str) -> Result<String, String> {
        self.value(name).ok_or_else(|| format!("missing {name}"))
    }
    fn topology(&self) -> Result<Topology, String> {
        let g: u32 = self.required("--groups")?.parse().map_err(|e| format!("--groups: {e}"))?;
        let w: Vec<u32> = self
            .required("--widths")?
            .split(',')
            .map(|x| x.trim().parse::<u32>().map_err(|e| format!("--widths: {e}")))
            .collect::<Result<_, _>>()?;
        Ok(Topology::new(g, &w))
    }
    fn root(&self) -> PathBuf {
        self.value("--root").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("."))
    }
}

fn git(root: &Path, args: &[&str]) -> Option<String> {
    let out = Command::new("git").arg("-C").arg(root).args(args).output().ok()?;
    out.status.success().then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
}

fn provenance(root: &Path) -> Value {
    let mut p = json!({"tool": "fastbool-params", "version": env!("CARGO_PKG_VERSION")});
    match git(root, &["rev-parse", "HEAD"]) {
        Some(commit) => {
            let dirty = git(root, &["status", "--porcelain", "--", "crates/fastbool-params"]).map(|s| !s.is_empty());
            p["commit"] = json!(commit);
            p["crate_dirty"] = json!(dirty);
        }
        None => {
            p["commit"] = json!(std::env::var("FASTBOOL_PARAMS_COMMIT").ok());
            p["commit_source"] = json!("environment");
        }
    }
    p
}

fn parse_range(s: &str) -> Result<Vec<u32>, String> {
    let bad = |e: std::num::ParseIntError| format!("--log-n: {e}");
    match s.split_once('-') {
        Some((a, b)) => Ok((a.parse().map_err(bad)?..=b.parse().map_err(bad)?).collect()),
        None => s.split(',').map(|x| x.parse().map_err(bad)).collect(),
    }
}

fn pretty(v: &impl serde::Serialize) -> String {
    serde_json::to_string_pretty(v).unwrap()
}

fn cmd_certify(a: &Args) -> Result<(), String> {
    let top = a.topology()?;
    let t = Instant::now();
    let mut cert = certify(&top).map_err(|e| e.to_string())?;
    eprintln!("certified {} in {:.3}s", top.label(), t.elapsed().as_secs_f64());
    if a.flag("--write") {
        let root = a.root();
        cert.provenance = provenance(&root);
        let dir = root.join("certificates");
        std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        let path = dir.join(format!("{}.json", cert.hash));
        std::fs::write(&path, pretty(&cert) + "\n").map_err(|e| e.to_string())?;
        eprintln!("wrote {}", path.display());
    }
    println!("{}", pretty(&cert));
    Ok(())
}

fn cmd_size(a: &Args) -> Result<(), String> {
    let top = a.topology()?;
    let q = parse_prime(&a.required("--prime")?)?;
    let log_n: u32 = a.required("--log-n")?.parse().map_err(|e| format!("--log-n: {e}"))?;
    let cert = certify(&top).map_err(|e| e.to_string())?;
    let opts = SizeOptions { enforce_overflow: !a.flag("--no-overflow"), ..SizeOptions::default() };
    let t = Instant::now();
    let params = size_with(&q, log_n, &cert, &opts).map_err(|e| format!("infeasible: {} ({e:?})", e.name()))?;
    eprintln!("sized in {:.3} ms", t.elapsed().as_secs_f64() * 1e3);
    println!("{}", pretty(&params));
    Ok(())
}

fn cmd_search(a: &Args) -> Result<(), String> {
    let root = a.root();
    let opts = SearchOptions {
        log_ns: parse_range(&a.value("--log-n").unwrap_or_else(|| "20-34".into()))?,
        root: root.clone(),
        lean: !a.flag("--no-lean"),
        provenance: provenance(&root),
    };
    let log = |s: &str| eprintln!("{s}");
    let out = run(&opts, &log).map_err(|e| e.to_string())?;
    eprintln!(
        "done: {} certified, {} uncertified; timings {:?}",
        out.pool.len(),
        out.uncertified.len(),
        out.timings
    );
    Ok(())
}

fn cmd_verify(a: &Args) -> Result<(), String> {
    let root = a.root();
    let mut count = (0, 0);
    let certs = root.join("certificates");
    for entry in std::fs::read_dir(&certs).map_err(|e| format!("{}: {e}", certs.display()))? {
        let path = entry.map_err(|e| e.to_string())?.path();
        if path.extension().is_none_or(|x| x != "json") {
            continue;
        }
        let text = std::fs::read_to_string(&path).map_err(|e| e.to_string())?;
        let cert: Certificate = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        cert.check().map_err(|e| format!("{}: {e}", path.display()))?;
        if a.flag("--recompute") {
            cert.recompute_matches().map_err(|e| format!("{}: {e}", path.display()))?;
        }
        count.0 += 1;
    }
    let params = root.join("params");
    for prime in std::fs::read_dir(&params).map_err(|e| format!("{}: {e}", params.display()))? {
        for entry in std::fs::read_dir(prime.map_err(|e| e.to_string())?.path()).map_err(|e| e.to_string())? {
            let path = entry.map_err(|e| e.to_string())?.path();
            let bytes = std::fs::read(&path).map_err(|e| e.to_string())?;
            let (file, _): (ParamsFile, _) = ParamsFile::load(&bytes).map_err(|e| format!("{}: {e}", path.display()))?;
            file.check().map_err(|e| format!("{}: {e}", path.display()))?;
            count.1 += 1;
        }
    }
    println!("verified {} certificates and {} params files", count.0, count.1);
    Ok(())
}

fn cmd_bench(a: &Args) -> Result<(), String> {
    let top = a.topology()?;
    let t = Instant::now();
    let cold = Certifier::new(Scalar::PAPER);
    let c = cold.certify(&top, SOUNDNESS_BITS).map_err(|e| e.to_string())?;
    let first = t.elapsed().as_secs_f64();
    let t = Instant::now();
    cold.certify(&top, SOUNDNESS_BITS).map_err(|e| e.to_string())?;
    let warm = t.elapsed().as_secs_f64();
    println!("{}", json!({"topology": top.label(), "hash": c.hash, "cold_seconds": first, "warm_seconds": warm,
                         "threads": rayon::current_num_threads()}));
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(cmd) = args.first().cloned() else {
        eprintln!("usage: fastbool-params <certify|size|search|verify|bench-certify> ...");
        return ExitCode::from(2);
    };
    let a = Args(args[1..].to_vec());
    let result = match cmd.as_str() {
        "certify" => cmd_certify(&a),
        "size" => cmd_size(&a),
        "search" => cmd_search(&a),
        "verify" => cmd_verify(&a),
        "bench-certify" => cmd_bench(&a),
        other => Err(format!("unknown command {other}")),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

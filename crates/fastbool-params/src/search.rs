//! Stage 3: the search. Screen, certify the candidates near the frontier,
//! size them exactly for each `(q, n)`, and keep the Pareto sets.
//!
//! The axes are `R1 = g c_1`, `V`, `S` and `W`, all minimized
//! ([`crate::radix::Costs`]). Every frontier is computed twice: with the
//! no-overflow inequality enforced (`overflow`, the default for params files)
//! and without it (`free`).
use crate::certify::{Certificate, Certifier, CertifyError};
use crate::file::{FrontierRow, ParamsFile, Selected, PARAMS_SCHEMA};
use crate::fraction::{log2_approx, Fraction};
use crate::model::{primes, Topology, SOUNDNESS_BITS};
use crate::radix::{self, default_thetas, Costs};
use crate::screen::{self, float_cap_log2, FloatModel, Screened};
use crate::size::{size_all, size_with, Parameters, SizeOptions};
use num_bigint::BigUint;
use rayon::prelude::*;
use serde::Serialize;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::time::Instant;

/// The two frontier modes.
pub const MODES: [&str; 2] = ["free", "overflow"];

/// The engine's balanced family, the selected point of every params file.
pub fn selected_topology() -> Topology {
    Topology::new(4, &[43, 43, 43, 43, 40])
}

/// The four frontier axes of a cost record.
pub fn axes(c: &Costs) -> [u128; 4] {
    [u128::from(c.r1), c.v, c.s, c.w]
}

/// Exact Pareto set (minimization) of `items` under `key`, keeping the first
/// item of each distinct key in sorted order.
pub fn pareto<T: Clone>(items: &[T], key: impl Fn(&T) -> [u128; 4]) -> Vec<T> {
    let mut idx: Vec<usize> = (0..items.len()).collect();
    idx.sort_by_key(|&i| key(&items[i]));
    let mut out: Vec<T> = Vec::new();
    let mut keys: Vec<[u128; 4]> = Vec::new();
    for i in idx {
        let k = key(&items[i]);
        if keys.last() == Some(&k) {
            continue;
        }
        if keys.iter().any(|o| o.iter().zip(&k).all(|(a, b)| a <= b)) {
            continue;
        }
        keys.push(k);
        out.push(items[i].clone());
    }
    out
}

/// First and second Pareto layers.
pub fn two_layers<T: Clone>(items: &[T], key: impl Fn(&T) -> [u128; 4] + Copy) -> (Vec<T>, Vec<T>) {
    let first = pareto(items, key);
    let firsts: BTreeSet<[u128; 4]> = first.iter().map(key).collect();
    let rest: Vec<T> = items.iter().filter(|x| !firsts.contains(&key(x))).cloned().collect();
    let second = pareto(&rest, key);
    (first, second)
}

/// `min_y max_a y_a / x_a`: at most 1 when the frontier weakly dominates `x`.
pub fn gap(x: &[u128; 4], frontier: &[[u128; 4]]) -> f64 {
    frontier
        .iter()
        .map(|y| (0..4).map(|a| y[a] as f64 / x[a] as f64).fold(f64::NEG_INFINITY, f64::max))
        .fold(f64::INFINITY, f64::min)
}

// ---------------------------------------------------------------------------
// Float screen over the enumerated space.

/// One screened geometry.
#[derive(Clone, Debug, Serialize)]
pub struct FloatRow {
    /// Index into the screen's topology list.
    #[serde(skip)]
    pub top: usize,
    /// Groups.
    pub groups: u32,
    /// Widths.
    pub widths: Vec<u32>,
    /// Radix exponents.
    pub radix_exponents: Vec<u32>,
    /// Costs.
    pub costs: Costs,
    /// Float `log2 Q0`.
    #[serde(rename = "log2Q0")]
    pub log2_q0: f64,
}

/// A topology and `n` feasible under p128 but not p64 in the screen.
#[derive(Clone, Debug)]
pub struct OnlyRecord {
    /// Topology index.
    pub top: usize,
    /// `log2 n`.
    pub log_n: u32,
    /// Mode index into [`MODES`].
    pub mode: usize,
    /// The p64 checks that fail.
    pub p64_fails: Vec<&'static str>,
    /// The p128 geometries.
    pub rows: Vec<FloatRow>,
    /// The best multiplicative gap to the p64 frontier over `rows`.
    pub best_gap: f64,
    /// Whether some row is on the p128 frontier.
    pub on_p128_frontier: bool,
}

/// Key of a frontier: `(prime index, log_n, mode index)`.
pub type Key = (usize, u32, usize);

/// The screen's output for one route.
pub struct ScreenResult {
    /// `paper` or `lean`.
    pub route: String,
    /// Every kept topology.
    pub topologies: Vec<Screened>,
    /// First Pareto layer per key.
    pub frontiers: BTreeMap<Key, Vec<FloatRow>>,
    /// Second Pareto layer per key.
    pub second: BTreeMap<Key, Vec<FloatRow>>,
    /// p128-only records.
    pub only: Vec<OnlyRecord>,
    /// Seconds spent.
    pub seconds: f64,
}

/// The q-dependent checks in floats (screen only).
fn float_checks(paper: bool, q: &BigUint, log_n: u32, widths: &[u32], log_cap: f64, log_rho: f64, b_upper: f64) -> Vec<&'static str> {
    let lq = log2_approx(q);
    let lq0 = log_cap - log_rho;
    let eps = 1e-9;
    let mut failed = Vec::new();
    if log_cap + 9f64.log2() >= 2.0 * lq - eps {
        failed.push("terminal_cap_below_comparison_ceiling");
    }
    if lq0 >= lq - eps {
        failed.push("source_threshold_below_modulus");
    } else {
        let qf = lq.exp2();
        if f64::from(log_n) + lq0 >= 2.0 * (qf - lq0.exp2()).log2() - eps {
            failed.push("canonical_defect_no_wrap");
        }
    }
    if paper {
        let (mut peak, mut prefix) = (0.0f64, 0.0f64);
        for &c in widths {
            prefix += (b_upper * f64::from(c)).log2();
            peak = peak.max(prefix);
        }
        if 9f64.log2() + lq0 + peak > 2.0 * lq - eps {
            failed.push("comparison_chain_never_clips");
        }
    }
    failed
}

/// `BigUint` from `2^x` truncated, plus one (the screen's cap).
fn cap_from_log2(x: f64) -> BigUint {
    let int = x.floor();
    let frac = x - int;
    let mantissa = (frac.exp2() * (1u64 << 52) as f64) as u64;
    let v = BigUint::from(mantissa);
    let shift = int as i64 - 52;
    let v = if shift >= 0 { v << shift as u64 } else { v >> (-shift) as u64 };
    v + 1u32
}

struct Chunk {
    rows: HashMap<Key, Vec<FloatRow>>,
    only: Vec<OnlyRecord>,
}

fn evaluate_chunk(model: &FloatModel, tops: &[(usize, &Screened)], log_ns: &[u32], thetas: &[Fraction], qs: &[BigUint]) -> Chunk {
    let paper = model.scalar.name == "paper";
    let b_upper = model.scalar.b_upper.0 as f64 / model.scalar.b_upper.1 as f64;
    let mut rows: HashMap<Key, Vec<FloatRow>> = HashMap::new();
    let mut only = Vec::new();
    for &(ti, (g, widths, e)) in tops {
        let depth = widths.len();
        let log_rho = model.log2_rho(depth, *e);
        for &log_n in log_ns {
            if (log_n as usize) < depth {
                continue;
            }
            let (log_cap, _) = float_cap_log2(log_n, widths, *g);
            let cap = cap_from_log2(log_cap);
            let mut free: Vec<(Vec<u32>, Vec<Fraction>)> = Vec::new();
            for theta in thetas {
                let (_, _, exps) = radix::optimize(log_n, *g, widths, theta, None).expect("log_n >= depth");
                match free.iter_mut().find(|(x, _)| *x == exps) {
                    Some((_, ts)) => ts.push(theta.clone()),
                    None => free.push((exps, vec![theta.clone()])),
                }
            }
            let mut status: Vec<[(Vec<&'static str>, Vec<FloatRow>); 2]> = Vec::new();
            for (pi, q) in qs.iter().enumerate() {
                let failed = float_checks(paper, q, log_n, widths, log_cap, log_rho, b_upper);
                let bounds = radix::overflow_exponent_bounds(q, &cap, widths);
                let mut per_mode: [(Vec<&'static str>, Vec<FloatRow>); 2] = Default::default();
                for (mi, slot) in per_mode.iter_mut().enumerate() {
                    let mut why = failed.clone();
                    if mi == 1 && bounds.is_none() {
                        why.push("no_overflow");
                    }
                    if !why.is_empty() {
                        *slot = (why, Vec::new());
                        continue;
                    }
                    let mut geoms: BTreeSet<Vec<u32>> = BTreeSet::new();
                    for (exps, ts) in &free {
                        match (&bounds, mi) {
                            (Some(b), 1) if exps.iter().zip(b).any(|(x, y)| x > y) => {
                                for t in ts {
                                    if let Some((_, _, x)) = radix::optimize(log_n, *g, widths, t, Some(b)) {
                                        geoms.insert(x);
                                    }
                                }
                            }
                            _ => {
                                geoms.insert(exps.clone());
                            }
                        }
                    }
                    let out: Vec<FloatRow> = geoms
                        .into_iter()
                        .map(|exps| FloatRow {
                            top: ti,
                            groups: *g,
                            widths: widths.clone(),
                            costs: radix::costs(*g, widths, &exps),
                            radix_exponents: exps,
                            log2_q0: log_cap - log_rho,
                        })
                        .collect();
                    rows.entry((pi, log_n, mi)).or_default().extend(out.iter().cloned());
                    *slot = (Vec::new(), out);
                }
                status.push(per_mode);
            }
            if qs.len() == 2 {
                for mi in 0..2 {
                    let (why64, _) = &status[0][mi];
                    let (why128, rows128) = &status[1][mi];
                    if !why64.is_empty() && why128.is_empty() {
                        only.push(OnlyRecord {
                            top: ti,
                            log_n,
                            mode: mi,
                            p64_fails: why64.clone(),
                            rows: rows128.clone(),
                            best_gap: 0.0,
                            on_p128_frontier: false,
                        });
                    }
                }
            }
        }
    }
    let key = |r: &FloatRow| axes(&r.costs);
    let rows = rows
        .into_iter()
        .map(|(k, v)| {
            let (mut a, b) = two_layers(&v, key);
            a.extend(b);
            (k, a)
        })
        .collect();
    Chunk { rows, only }
}

/// Run the float screen for a route.
pub fn run_screen(route: &str, log_ns: &[u32], log: &dyn Fn(&str)) -> ScreenResult {
    let t0 = Instant::now();
    let model = FloatModel::route(route).expect("route");
    let topologies = screen::enumerate(&model);
    log(&format!("[{route}] {} topologies kept by the soundness screen ({:.1}s)", topologies.len(), t0.elapsed().as_secs_f64()));
    let thetas = default_thetas();
    let qs: Vec<BigUint> = primes().iter().map(|(_, q)| q.clone()).collect();
    let indexed: Vec<(usize, &Screened)> = topologies.iter().enumerate().collect();
    let chunks: Vec<Chunk> = indexed
        .par_chunks(32)
        .map(|c| evaluate_chunk(&model, c, log_ns, &thetas, &qs))
        .collect();
    let mut merged: HashMap<Key, Vec<FloatRow>> = HashMap::new();
    let mut only = Vec::new();
    for c in chunks {
        for (k, v) in c.rows {
            merged.entry(k).or_default().extend(v);
        }
        only.extend(c.only);
    }
    let key = |r: &FloatRow| axes(&r.costs);
    let mut frontiers = BTreeMap::new();
    let mut second = BTreeMap::new();
    for (k, v) in merged {
        let (a, b) = two_layers(&v, key);
        frontiers.insert(k, a);
        second.insert(k, b);
    }
    for rec in &mut only {
        let f64_keys: Vec<[u128; 4]> = frontiers.get(&(0, rec.log_n, rec.mode)).map(|f| f.iter().map(key).collect()).unwrap_or_default();
        let f128: BTreeSet<(usize, Vec<u32>)> = frontiers
            .get(&(1, rec.log_n, rec.mode))
            .map(|f| f.iter().map(|r| (r.top, r.radix_exponents.clone())).collect())
            .unwrap_or_default();
        rec.best_gap = rec.rows.iter().map(|r| gap(&key(r), &f64_keys)).fold(f64::NEG_INFINITY, f64::max);
        rec.on_p128_frontier = rec.rows.iter().any(|r| f128.contains(&(r.top, r.radix_exponents.clone())));
    }
    let seconds = t0.elapsed().as_secs_f64();
    log(&format!("[{route}] screened {} (topology, n) pairs in {seconds:.1}s", topologies.len() * log_ns.len()));
    ScreenResult { route: route.to_string(), topologies, frontiers, second, only, seconds }
}

// ---------------------------------------------------------------------------
// Exact stage.

/// The 179 topologies of `dense160_search.topology_list`.
pub fn curated_topologies() -> Vec<Topology> {
    let k = 681.0f64 / 1250.0;
    let mut cases: BTreeSet<(usize, u32, Vec<u32>)> = BTreeSet::new();
    for g in [1u32, 2, 4, 5, 8, 10, 16, 20, 32, 40, 80, 160] {
        let terminal = 160 / g;
        for depth in 2..7usize {
            let barrier = |h: u32| {
                let mut z = 1.0 - (1.0 - k.powf(f64::from(h))).powf((depth - 1) as f64) * (1.0 - k.powf(f64::from(terminal)));
                if z == 0.0 {
                    z = (depth - 1) as f64 * k.powf(f64::from(h)) + k.powf(f64::from(terminal));
                }
                -f64::from(g) * z.log2()
            };
            let h = (1..205).find(|&c| barrier(c) >= 137.25).expect("barrier");
            for prior in [h, h + 4, terminal] {
                if barrier(prior) > 136.05 {
                    let mut w = vec![prior; depth - 1];
                    w.push(terminal);
                    cases.insert((w.len(), g, w));
                }
            }
        }
    }
    let mut add = |g: u32, w: Vec<u32>| {
        cases.insert((w.len(), g, w));
    };
    for (g, h, t) in [(1, 160, 160), (5, 40, 32), (10, 24, 16), (10, 32, 16), (16, 20, 10)] {
        for depth in [3usize, 4, 5, 6, 8, 9, 10] {
            let mut w = vec![h; depth - 1];
            w.push(t);
            add(g, w);
        }
    }
    for (g, h, t) in [(10, 24, 16), (16, 20, 10)] {
        for depth in 11..17usize {
            let mut w = vec![h; depth - 1];
            w.push(t);
            add(g, w);
        }
    }
    for depth in [3usize, 4, 5, 6] {
        for (g, first, middle, last) in [(5, 36, 40, 32), (5, 32, 40, 32), (10, 20, 24, 16), (16, 16, 20, 10)] {
            let mut w = vec![first];
            w.extend(vec![middle; depth - 2]);
            w.push(last);
            add(g, w);
        }
    }
    cases.into_iter().map(|(_, g, w)| Topology::new(g, &w)).collect()
}

/// Topologies to certify: the paper screen's two Pareto layers (and the
/// neighbor with a first width one larger), the p128-only shapes on the p128
/// frontier, the curated list and the engine family.
pub fn candidates(screen: &ScreenResult) -> Vec<Topology> {
    let mut set: BTreeSet<Topology> = BTreeSet::new();
    for layer in [&screen.frontiers, &screen.second] {
        for rows in layer.values() {
            for r in rows {
                set.insert(Topology::new(r.groups, &r.widths));
                let mut w = r.widths.clone();
                w[0] += 1;
                set.insert(Topology::new(r.groups, &w));
            }
        }
    }
    for rec in &screen.only {
        if rec.on_p128_frontier {
            let (g, w, _) = &screen.topologies[rec.top];
            set.insert(Topology::new(*g, w));
        }
    }
    set.extend(curated_topologies());
    set.insert(selected_topology());
    set.into_iter().collect()
}

/// Certify every topology, reading and writing the cache directory.
pub fn certify_all(tops: &[Topology], cache: &Path, provenance: &Value) -> (Vec<Certificate>, Vec<(Topology, String)>) {
    std::fs::create_dir_all(cache).expect("cache dir");
    let results: Vec<Result<Certificate, (Topology, String)>> = tops
        .par_iter()
        .map(|top| {
            let path = cache.join(format!("{}.json", crate::certificate_hash(top)));
            if let Ok(text) = std::fs::read_to_string(&path) {
                if let Ok(c) = serde_json::from_str::<Certificate>(&text) {
                    if c.topology == *top && c.check().is_ok() {
                        return Ok(c);
                    }
                }
            }
            match Certifier::paper().certify(top, SOUNDNESS_BITS) {
                Ok(mut c) => {
                    c.provenance = provenance.clone();
                    let text = serde_json::to_string_pretty(&c).expect("json") + "\n";
                    std::fs::write(&path, text).expect("write certificate");
                    Ok(c)
                }
                Err(CertifyError::NotCertified) => Err((top.clone(), "not certified".into())),
                Err(e) => Err((top.clone(), e.to_string())),
            }
        })
        .collect();
    let mut ok = Vec::new();
    let mut failed = Vec::new();
    for r in results {
        match r {
            Ok(c) => ok.push(c),
            Err(e) => failed.push(e),
        }
    }
    (ok, failed)
}

/// One exact frontier row with its certificate index.
#[derive(Clone, Debug)]
pub struct ExactRow {
    /// Index into the certified pool.
    pub cert: usize,
    /// The row as it appears in files.
    pub row: FrontierRow,
}

/// Exact results for one `(prime, n)`.
pub struct ExactKey {
    /// Prime name.
    pub prime: &'static str,
    /// `log2 n`.
    pub log_n: u32,
    /// Exact frontiers, per mode.
    pub frontier: [Vec<ExactRow>; 2],
    /// Feasibility of every certified topology, per mode.
    pub feasible: [Vec<bool>; 2],
    /// Failed checks of the infeasible ones (overflow mode).
    pub failed: Vec<Vec<&'static str>>,
}

fn size_pool(pool: &[Certificate], q: &BigUint, prime: &'static str, log_n: u32) -> ExactKey {
    let thetas = default_thetas();
    let sized: Vec<[Option<crate::size::Sizing>; 2]> = pool
        .par_iter()
        .map(|c| [size_all(q, log_n, c, &thetas, false).ok(), size_all(q, log_n, c, &thetas, true).ok()])
        .collect();
    let mut frontier: [Vec<ExactRow>; 2] = Default::default();
    let mut feasible: [Vec<bool>; 2] = Default::default();
    let mut failed = Vec::new();
    for mi in 0..2 {
        let mut rows = Vec::new();
        for (ci, s) in sized.iter().enumerate() {
            let ok = s[mi].as_ref().is_some_and(|s| s.feasible);
            feasible[mi].push(ok);
            if !ok {
                continue;
            }
            let s = s[mi].as_ref().unwrap();
            let c = &pool[ci];
            for g in &s.geometries {
                rows.push(ExactRow {
                    cert: ci,
                    row: FrontierRow {
                        label: c.topology.label(),
                        topology: c.topology.clone(),
                        certificate_hash: c.hash.clone(),
                        rho_expression: c.rho_expression.clone(),
                        radix_exponents: g.radix_exponents.clone(),
                        thetas: g.thetas.clone(),
                        costs: g.costs,
                        cap_per_group: s.checks.cap.cap.clone(),
                        source_threshold_log2_approx: s.checks.source_threshold.log2_approx(),
                        overflow_margin_bits: g.overflow_margin_bits,
                    },
                });
            }
        }
        frontier[mi] = pareto(&rows, |r| axes(&r.row.costs));
    }
    for s in &sized {
        let mut f: Vec<&'static str> = match &s[1] {
            Some(x) => x.checks.failed.iter().map(|f| f.name()).collect(),
            None => vec!["certificate"],
        };
        if let Some(x) = &s[1] {
            if x.geometries.is_empty() {
                f.push("no_overflow");
            }
        }
        failed.push(f);
    }
    ExactKey { prime, log_n, frontier, feasible, failed }
}

/// Everything the search produces.
pub struct SearchOutput {
    /// Float screens, paper first.
    pub screens: Vec<ScreenResult>,
    /// The certified pool.
    pub pool: Vec<Certificate>,
    /// Candidates that did not certify.
    pub uncertified: Vec<(Topology, String)>,
    /// Exact results per `(prime, n)`.
    pub exact: Vec<ExactKey>,
    /// Selected parameter sets per `(prime, n)`.
    pub selected: Vec<(&'static str, u32, Parameters)>,
    /// Stage timings in seconds.
    pub timings: BTreeMap<String, f64>,
}

/// Options of [`run`].
pub struct SearchOptions {
    /// `log2 n` values.
    pub log_ns: Vec<u32>,
    /// Repository root: writes `certificates/`, `params/`, `results/`.
    pub root: PathBuf,
    /// Also screen the Lean constants (float only).
    pub lean: bool,
    /// Provenance block for every written file.
    pub provenance: Value,
}

/// Run the whole search and write every output file.
pub fn run(opts: &SearchOptions, log: &dyn Fn(&str)) -> std::io::Result<SearchOutput> {
    let mut timings = BTreeMap::new();
    let results = opts.root.join("results");
    std::fs::create_dir_all(&results)?;
    let mut screens = vec![run_screen("paper", &opts.log_ns, log)];
    timings.insert("screen_paper".into(), screens[0].seconds);
    if opts.lean {
        screens.push(run_screen("lean", &opts.log_ns, log));
        timings.insert("screen_lean".into(), screens[1].seconds);
    }
    for s in &screens {
        write_json(&results.join(format!("screen-{}.json", s.route)), &screen_json(s, &opts.log_ns))?;
    }

    let t = Instant::now();
    let cands = candidates(&screens[0]);
    log(&format!("{} candidate topologies", cands.len()));
    let cache = results.join("cache/certificates");
    let (mut pool, uncertified) = certify_all(&cands, &cache, &opts.provenance);
    pool.sort_by(|a, b| a.topology.cmp(&b.topology));
    timings.insert("certify".into(), t.elapsed().as_secs_f64());
    log(&format!("certified {} of {} candidates ({:.1}s)", pool.len(), cands.len(), t.elapsed().as_secs_f64()));

    let t = Instant::now();
    let mut exact = Vec::new();
    for (prime, q) in primes() {
        for &log_n in &opts.log_ns {
            exact.push(size_pool(&pool, &q, prime, log_n));
        }
    }
    timings.insert("exact_sizing".into(), t.elapsed().as_secs_f64());
    log(&format!("sized the pool exactly ({:.1}s)", t.elapsed().as_secs_f64()));

    // Selected points and params files.
    let sel_top = selected_topology();
    let sel_cert = pool.iter().find(|c| c.topology == sel_top).expect("engine family certified").clone();
    let mut selected = Vec::new();
    let mut referenced: BTreeSet<usize> = BTreeSet::new();
    for key in &exact {
        let q = primes().into_iter().find(|(n, _)| *n == key.prime).unwrap().1;
        let params = size_with(&q, key.log_n, &sel_cert, &SizeOptions::default()).expect("engine family feasible");
        let file = ParamsFile {
            schema: PARAMS_SCHEMA.into(),
            prime: key.prime.into(),
            q: q.clone(),
            log_n: key.log_n,
            selected: Selected {
                why: "engine balanced family 4x(43^4,40); radices minimize V+S under the no-overflow bound and e_1 <= 15".into(),
                parameters: params.clone(),
                certificate: sel_cert.clone(),
            },
            frontier_axes: vec!["R1".into(), "V".into(), "S".into(), "W".into()],
            frontier: key.frontier[1].iter().map(|r| r.row.clone()).collect(),
            pool: json!({
                "certified_topologies": pool.len(),
                "feasible_topologies": key.feasible[1].iter().filter(|x| **x).count(),
                "feasible_topologies_without_overflow_check": key.feasible[0].iter().filter(|x| **x).count(),
                "thetas": default_thetas(),
            }),
            provenance: opts.provenance.clone(),
        };
        file.check().map_err(std::io::Error::other)?;
        let dir = opts.root.join("params").join(key.prime);
        std::fs::create_dir_all(&dir)?;
        write_json(&dir.join(format!("n{}.json", key.log_n)), &serde_json::to_value(&file).unwrap())?;
        for mi in 0..2 {
            referenced.extend(key.frontier[mi].iter().map(|r| r.cert));
        }
        selected.push((key.prime, key.log_n, params));
    }
    let certs_dir = opts.root.join("certificates");
    std::fs::create_dir_all(&certs_dir)?;
    referenced.insert(pool.iter().position(|c| c.topology == sel_top).unwrap());
    for i in referenced {
        let c = &pool[i];
        std::fs::write(certs_dir.join(format!("{}.json", c.hash)), serde_json::to_string_pretty(c).unwrap() + "\n")?;
    }
    let out = SearchOutput { screens, pool, uncertified, exact, selected, timings };
    write_json(&results.join("exact-frontiers.json"), &exact_json(&out))?;
    std::fs::write(results.join("frontier-tables.md"), crate::report::render(&out) + "\n")?;
    Ok(out)
}

fn write_json(path: &Path, v: &Value) -> std::io::Result<()> {
    std::fs::write(path, serde_json::to_string(v).unwrap() + "\n")
}

fn key_name(route: &str, k: &Key) -> String {
    format!("{route}|{}|{}|{}", ["p64", "p128"][k.0], k.1, MODES[k.2])
}

/// Group p128-only records by topology.
pub fn only_by_topology(s: &ScreenResult) -> Vec<Value> {
    let mut by: BTreeMap<usize, Vec<&OnlyRecord>> = BTreeMap::new();
    for r in &s.only {
        by.entry(r.top).or_default().push(r);
    }
    by.into_iter()
        .map(|(ti, recs)| {
            let (g, w, _) = &s.topologies[ti];
            let top = Topology::new(*g, w);
            let mut fails: BTreeSet<&str> = BTreeSet::new();
            let mut ns: [Vec<u32>; 2] = Default::default();
            let mut on: Vec<Value> = Vec::new();
            let mut best = f64::NEG_INFINITY;
            for r in recs {
                fails.extend(r.p64_fails.iter().copied());
                ns[r.mode].push(r.log_n);
                best = best.max(r.best_gap);
                if r.on_p128_frontier {
                    on.push(json!({"log_n": r.log_n, "mode": MODES[r.mode]}));
                }
            }
            json!({"topology": top.label(), "groups": g, "widths": w,
                   "p128_only_log_n": {"free": ns[0], "overflow": ns[1]},
                   "p64_fails": fails, "max_gap_vs_p64_frontier": best,
                   "on_p128_frontier_at": on})
        })
        .collect()
}

fn screen_json(s: &ScreenResult, log_ns: &[u32]) -> Value {
    let layer = |m: &BTreeMap<Key, Vec<FloatRow>>| -> Value {
        m.iter().map(|(k, v)| (key_name(&s.route, k), serde_json::to_value(v).unwrap())).collect::<serde_json::Map<_, _>>().into()
    };
    json!({
        "route": s.route,
        "log_ns": log_ns,
        "topologies_screened": s.topologies.len(),
        "seconds": s.seconds,
        "frontiers": layer(&s.frontiers),
        "second_layer": layer(&s.second),
        "p128_only_records": s.only.len(),
        "p128_only": only_by_topology(s),
    })
}

/// `[label, certificate hash, radix exponents, R1, V, S, W, log2 Q0]`.
fn compact_row(r: &ExactRow) -> Value {
    let c = &r.row.costs;
    json!([r.row.label, r.row.certificate_hash, r.row.radix_exponents, c.r1, c.v, c.s, c.w,
           (r.row.source_threshold_log2_approx * 1e4).round() / 1e4])
}

fn exact_json(out: &SearchOutput) -> Value {
    let keys: Vec<Value> = out
        .exact
        .iter()
        .map(|k| {
            let mut reasons: BTreeMap<String, usize> = BTreeMap::new();
            for (i, f) in k.failed.iter().enumerate() {
                if !k.feasible[1][i] {
                    *reasons.entry(f.join("+")).or_default() += 1;
                }
            }
            json!({
                "prime": k.prime, "log_n": k.log_n,
                "frontier": k.frontier[1].iter().map(compact_row).collect::<Vec<_>>(),
                "frontier_without_overflow_check": k.frontier[0].iter().map(compact_row).collect::<Vec<_>>(),
                "feasible": k.feasible[1].iter().filter(|x| **x).count(),
                "feasible_without_overflow_check": k.feasible[0].iter().filter(|x| **x).count(),
                "infeasible_by_reason": reasons,
            })
        })
        .collect();
    json!({
        "row_fields": ["topology", "certificate_hash", "radix_exponents", "R1", "V", "S", "W", "log2_Q0"],
        "certified_pool": out.pool.len(),
        "uncertified_candidates": out.uncertified.iter().map(|(t, why)| json!({"topology": t.label(), "why": why})).collect::<Vec<_>>(),
        "keys": keys,
        "p128_only_exact": exact_only(out),
        "timings_seconds": out.timings,
    })
}

/// Certified topologies feasible under p128 but not p64, per `(n, mode)`.
pub fn exact_only(out: &SearchOutput) -> Vec<Value> {
    let mut rows = Vec::new();
    let by: HashMap<(&str, u32), &ExactKey> = out.exact.iter().map(|k| ((k.prime, k.log_n), k)).collect();
    let mut log_ns: Vec<u32> = out.exact.iter().map(|k| k.log_n).collect();
    log_ns.sort_unstable();
    log_ns.dedup();
    for n in log_ns {
        let (Some(k64), Some(k128)) = (by.get(&("p64", n)), by.get(&("p128", n))) else { continue };
        for mi in 0..2 {
            let f64_keys: Vec<[u128; 4]> = k64.frontier[mi].iter().map(|r| axes(&r.row.costs)).collect();
            for ci in 0..out.pool.len() {
                if k64.feasible[mi][ci] || !k128.feasible[mi][ci] {
                    continue;
                }
                let on: Vec<&ExactRow> = k128.frontier[mi].iter().filter(|r| r.cert == ci).collect();
                let best = on.iter().map(|r| gap(&axes(&r.row.costs), &f64_keys)).fold(f64::NEG_INFINITY, f64::max);
                rows.push(json!({
                    "log_n": n, "mode": MODES[mi], "topology": out.pool[ci].topology.label(),
                    "certificate_hash": out.pool[ci].hash, "p64_failed": k64.failed[ci],
                    "on_p128_frontier": !on.is_empty(),
                    "best_gap_vs_p64_frontier": if on.is_empty() { Value::Null } else { json!(best) },
                }));
            }
        }
    }
    rows
}

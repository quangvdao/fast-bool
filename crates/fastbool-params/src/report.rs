//! The investigation report `results/frontier-tables.md`.
//!
//! Every table marked "exact" comes from certified topologies and exact
//! checks. Every table marked "float" is a screening estimate.
use crate::fraction::log2_approx;
use crate::model::{primes, Topology};
use crate::radix::Costs;
use crate::search::{axes, gap, ExactKey, OnlyRecord, SearchOutput, MODES};
use num_bigint::BigUint;
use std::collections::BTreeMap;
use std::fmt::Write;

/// `n` values shown in the detailed tables.
pub const SHOW_N: [u32; 3] = [20, 27, 34];

/// A table row.
#[derive(Clone)]
pub struct Row {
    /// Topology label.
    pub label: String,
    /// Topology.
    pub topology: Topology,
    /// Radix exponents.
    pub exps: Vec<u32>,
    /// Costs.
    pub costs: Costs,
    /// `log2 Q0`.
    pub log2_q0: f64,
    /// Per-group cap, exact rows only.
    pub cap: Option<BigUint>,
}

impl Row {
    fn key(&self) -> [u128; 4] {
        axes(&self.costs)
    }
    fn id(&self) -> (String, Vec<u32>) {
        (self.label.clone(), self.exps.clone())
    }
}

fn fmt(x: u128) -> String {
    let s = x.to_string();
    let mut out = String::new();
    for (i, ch) in s.chars().enumerate() {
        if i > 0 && (s.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

fn join(e: &[u32]) -> String {
    e.iter().map(u32::to_string).collect::<Vec<_>>().join(",")
}

fn exact_rows(k: &ExactKey, mode: usize) -> Vec<Row> {
    k.frontier[mode]
        .iter()
        .map(|r| Row {
            label: r.row.label.clone(),
            topology: r.row.topology.clone(),
            exps: r.row.radix_exponents.clone(),
            costs: r.row.costs,
            log2_q0: r.row.source_threshold_log2_approx,
            cap: Some(r.row.cap_per_group.clone()),
        })
        .collect()
}

fn float_rows(rows: &[crate::search::FloatRow]) -> Vec<Row> {
    rows.iter()
        .map(|r| {
            let topology = Topology::new(r.groups, &r.widths);
            Row { label: topology.label(), topology, exps: r.radix_exponents.clone(), costs: r.costs, log2_q0: r.log2_q0, cap: None }
        })
        .collect()
}

fn keys(rows: &[Row]) -> Vec<[u128; 4]> {
    rows.iter().map(Row::key).collect()
}

fn frontier_table(out: &mut Vec<String>, rows: &[Row], mark: Option<&dyn Fn(&Row) -> String>) {
    let note = mark.is_some();
    out.push(format!("| topology | radix exponents | R1 | V | S | W | log2 Q0 |{}", if note { " note |" } else { "" }));
    out.push(format!("|---|---|--:|--:|--:|--:|--:|{}", if note { "---|" } else { "" }));
    let mut rows = rows.to_vec();
    rows.sort_by_key(|r| (r.costs.r1, r.costs.v, r.costs.s));
    for r in &rows {
        let c = &r.costs;
        let mut line = format!("| {} | {} | {} | {} | {} | {} | {:.2} |", r.label, join(&r.exps), c.r1, fmt(c.v), fmt(c.s), fmt(c.w), r.log2_q0);
        if let Some(m) = mark {
            let _ = write!(line, " {} |", m(r));
        }
        out.push(line);
    }
}

/// `(n, mode, new p128 rows, p64 frontier keys)`.
type NewPoints = (u32, usize, Vec<Row>, Vec<[u128; 4]>);

type Objective = (&'static str, fn(&Row) -> (u128, u128), Option<u64>);

const OBJECTIVES: [Objective; 7] = [
    ("min R1", |r| (u128::from(r.costs.r1), r.costs.v + r.costs.s), None),
    ("min V", |r| (r.costs.v, r.costs.s), None),
    ("min S", |r| (r.costs.s, r.costs.v), None),
    ("min V+S", |r| (r.costs.v + r.costs.s, 0), None),
    ("min V+S, R1<=172", |r| (r.costs.v + r.costs.s, 0), Some(172)),
    ("min V+S, R1<=160", |r| (r.costs.v + r.costs.s, 0), Some(160)),
    ("min V+4S", |r| (r.costs.v + 4 * r.costs.s, 0), None),
];

fn summary_table(out: &mut Vec<String>, fronts: &[(&str, Vec<Row>)]) {
    out.push(format!("| objective | {} |", fronts.iter().map(|f| f.0).collect::<Vec<_>>().join(" | ")));
    out.push(format!("|---|{}", "---|".repeat(fronts.len())));
    for (name, f, cap) in OBJECTIVES {
        let cells: Vec<String> = fronts
            .iter()
            .map(|(_, rows)| {
                let best = rows.iter().filter(|r| cap.is_none_or(|c| r.costs.r1 <= c)).min_by_key(|r| f(r));
                match best {
                    None => "none".into(),
                    Some(r) => format!("{} [{}] R1={} V={} S={}", r.label, join(&r.exps), r.costs.r1, fmt(r.costs.v), fmt(r.costs.s)),
                }
            })
            .collect();
        out.push(format!("| {name} | {} |", cells.join(" | ")));
    }
}

/// Float lower bound on `min V + theta S` over real radices `d_i = 2^e_i >= 2`
/// with `prod d_i = n`, on an exponent grid of `1/grid`. With `q` and `cap`
/// given, each exponent also respects the real-valued no-overflow bound. Any
/// padded integer radices cost at least this much (up to the grid).
pub fn relaxed_min(log_n: u32, groups: u32, widths: &[u32], theta: f64, bound: Option<(&BigUint, &BigUint)>, grid: usize) -> f64 {
    let l = widths.len();
    let m = log_n as usize * grid;
    let mut upper = vec![m; l];
    if let Some((q, cap)) = bound {
        let half = (q - 1u32) >> 1u32;
        let root = cap.sqrt();
        for (i, u) in upper.iter_mut().enumerate() {
            let prev = if i > 0 { widths[i - 1] } else { 1 };
            let unit = BigUint::from(prev) * ((BigUint::from(1u32) << (l - i)) * (2u32 * &root + 1u32) - 1u32);
            let bits = log2_approx(&half) - log2_approx(&unit);
            *u = (bits * grid as f64 + 1e-9).floor().max(0.0) as usize;
        }
    }
    let g = f64::from(groups);
    let mut best = vec![f64::INFINITY; m + 1];
    best[0] = 0.0;
    for i in 0..l {
        let prev = f64::from(if i > 0 { widths[i - 1] } else { 1 });
        let mut next = vec![f64::INFINITY; m + 1];
        for u in 0..=m {
            if best[u].is_infinite() {
                continue;
            }
            for e in grid..=upper[i].min(m - u) {
                let v = u + e;
                if i == l - 1 && v != m {
                    continue;
                }
                let mut cost = g * prev * f64::from(widths[i]) * (e as f64 / grid as f64).exp2();
                if i + 1 < l {
                    cost += theta * g * f64::from(widths[i]) * ((m - v) as f64 / grid as f64).exp2();
                }
                next[v] = next[v].min(best[u] + cost);
            }
        }
        best = next;
    }
    best[m]
}

fn best_row<'a>(rec: &'a OnlyRecord, f64_keys: &[[u128; 4]]) -> Option<&'a crate::search::FloatRow> {
    rec.rows.iter().max_by(|a, b| gap(&axes(&a.costs), f64_keys).total_cmp(&gap(&axes(&b.costs), f64_keys)))
}

/// Render the report.
pub fn render(out: &SearchOutput) -> String {
    let exact: BTreeMap<(&str, u32), &ExactKey> = out.exact.iter().map(|k| ((k.prime, k.log_n), k)).collect();
    let all_n: Vec<u32> = {
        let mut v: Vec<u32> = out.exact.iter().map(|k| k.log_n).collect();
        v.sort_unstable();
        v.dedup();
        v
    };
    let show: Vec<u32> = SHOW_N.iter().copied().filter(|n| all_n.contains(n)).collect();
    let mut l: Vec<String> = vec![
        "# FastBool parameter frontiers".into(),
        String::new(),
        "Generated by `fastbool-params search`. Axes: R1 = first-layer rows g*c_1, V = matrix entries, \
         S = retained nonterminal prefix entries, W = forward work after the first layer (all minimized). \
         Every table row is a Pareto point over (R1, V, S, W)."
            .into(),
        String::new(),
    ];

    // 1. Exact frontiers.
    l.push("## 1. Exact frontiers (certified pool, no-overflow enforced)".into());
    l.push(String::new());
    for &n in &show {
        let f64r = exact_rows(exact[&("p64", n)], 1);
        let f128r = exact_rows(exact[&("p128", n)], 1);
        let k64 = keys(&f64r);
        let ids64: Vec<_> = f64r.iter().map(Row::id).collect();
        l.push(format!("### n = 2^{n}, p64 ({} points)", f64r.len()));
        l.push(String::new());
        frontier_table(&mut l, &f64r, None);
        l.push(String::new());
        l.push(format!("### n = 2^{n}, p128 ({} points)", f128r.len()));
        l.push(String::new());
        let mark = |r: &Row| {
            if gap(&r.key(), &k64) > 1.0 {
                "p128 only".to_string()
            } else if ids64.contains(&r.id()) {
                String::new()
            } else {
                "matched by a p64 point".to_string()
            }
        };
        frontier_table(&mut l, &f128r, Some(&mark));
        l.push(String::new());
    }

    // 2. Movement.
    l.extend([
        "## 2. Movement of the exact frontier under p128".to_string(),
        String::new(),
        "A p128 frontier point counts as new when no p64 frontier point is at most as large on all four axes \
         (multiplicative gap > 1)."
            .into(),
        String::new(),
        "| n | mode | p64 points | p128 points | new under p128 | largest gap |".into(),
        "|--:|---|--:|--:|--:|--:|".into(),
    ]);
    let mut new_points: Vec<NewPoints> = Vec::new();
    for &n in &all_n {
        for mi in [1, 0] {
            let f64r = exact_rows(exact[&("p64", n)], mi);
            let f128r = exact_rows(exact[&("p128", n)], mi);
            let k64 = keys(&f64r);
            let new: Vec<Row> = f128r.iter().filter(|r| gap(&r.key(), &k64) > 1.0).cloned().collect();
            let g = new.iter().map(|r| gap(&r.key(), &k64)).fold(1.0, f64::max);
            l.push(format!("| {n} | {} | {} | {} | {} | {g:.4} |", MODES[mi], f64r.len(), f128r.len(), new.len()));
            if show.contains(&n) && !new.is_empty() {
                new_points.push((n, mi, new, k64));
            }
        }
    }
    l.push(String::new());
    for (n, mi, new, k64) in &new_points {
        l.push(format!("New p128 points at n = 2^{n} ({}):", MODES[*mi]));
        l.push(String::new());
        let mark = |r: &Row| format!("gap {:.4}", gap(&r.key(), k64));
        frontier_table(&mut l, new, Some(&mark));
        l.push(String::new());
    }

    // 3. Scalar summaries.
    l.push("## 3. Best scalarized points (exact, no-overflow enforced)".into());
    l.push(String::new());
    for &n in &show {
        l.push(format!("### n = 2^{n}", ));
        l.push(String::new());
        summary_table(&mut l, &[("p64", exact_rows(exact[&("p64", n)], 1)), ("p128", exact_rows(exact[&("p128", n)], 1))]);
        l.push(String::new());
    }

    // 4. p128-only shapes in the float screen.
    if let Some(sp) = out.screens.iter().find(|s| s.route == "paper") {
        l.extend([
            "## 4. Shapes feasible under p128 but not p64 (float screen, paper route)".to_string(),
            String::new(),
            format!(
                "The screen kept {} topologies. The table counts (topology, n) pairs that pass every check under p128 \
                 and fail under p64. `on p128 frontier` counts pairs with a geometry on the screened p128 frontier; \
                 `escapes p64 frontier` counts pairs whose best geometry is not weakly dominated by the screened p64 frontier.",
                sp.topologies.len()
            ),
            String::new(),
            "| n | mode | p128-only shapes | failing p64 checks | on p128 frontier | escapes p64 frontier | max gap |".into(),
            "|--:|---|--:|---|--:|--:|--:|".into(),
        ]);
        let mut by: BTreeMap<(u32, usize), Vec<&OnlyRecord>> = BTreeMap::new();
        for r in &sp.only {
            by.entry((r.log_n, r.mode)).or_default().push(r);
        }
        for ((n, mi), recs) in &by {
            let mut why: BTreeMap<&str, usize> = BTreeMap::new();
            for r in recs {
                for w in &r.p64_fails {
                    *why.entry(w).or_default() += 1;
                }
            }
            let mut why: Vec<(&str, usize)> = why.into_iter().collect();
            why.sort_by_key(|(k, v)| (std::cmp::Reverse(*v), *k));
            let on = recs.iter().filter(|r| r.on_p128_frontier).count();
            let esc = recs.iter().filter(|r| r.best_gap > 1.0).count();
            let mg = recs.iter().map(|r| r.best_gap).fold(0.0, f64::max);
            l.push(format!(
                "| {n} | {} | {} | {} | {on} | {esc} | {mg:.4} |",
                MODES[*mi],
                recs.len(),
                why.iter().map(|(k, v)| format!("{k} {v}")).collect::<Vec<_>>().join(", ")
            ));
        }
        l.push(String::new());
        l.extend([
            "The 15 p128-only shapes per (n, mode) that sit farthest outside the p64 frontier (float). \
             results/screen-paper.json lists every p128-only topology."
                .to_string(),
            String::new(),
            "| n | mode | topology | best geometry | R1 | V | S | W | gap | p64 fails |".into(),
            "|--:|---|---|---|--:|--:|--:|--:|--:|---|".into(),
        ]);
        for ((n, mi), recs) in &by {
            if !show.contains(n) {
                continue;
            }
            let k64: Vec<[u128; 4]> = sp.frontiers.get(&(0, *n, *mi)).map(|f| f.iter().map(|r| axes(&r.costs)).collect()).unwrap_or_default();
            let mut esc: Vec<&&OnlyRecord> = recs.iter().filter(|r| r.best_gap > 1.0).collect();
            esc.sort_by(|a, b| b.best_gap.total_cmp(&a.best_gap));
            for r in esc.into_iter().take(15) {
                let (g, w, _) = &sp.topologies[r.top];
                let Some(b) = best_row(r, &k64) else { continue };
                l.push(format!(
                    "| {n} | {} | {} | {} | {} | {} | {} | {} | {:.4} | {} |",
                    MODES[*mi],
                    Topology::new(*g, w).label(),
                    join(&b.radix_exponents),
                    b.costs.r1,
                    fmt(b.costs.v),
                    fmt(b.costs.s),
                    fmt(b.costs.w),
                    r.best_gap,
                    r.p64_fails.join(", ")
                ));
            }
        }
        l.push(String::new());
    }

    // 5. Lean constants.
    let paper = out.screens.iter().find(|s| s.route == "paper");
    let lean = out.screens.iter().find(|s| s.route == "lean");
    if let (Some(sp), Some(sl)) = (paper, lean) {
        l.extend([
            "## 5. Uncertified float estimate: K = 21/40, t = 3 instead of K = 681/1250, t = 2.5123".to_string(),
            String::new(),
            "Both columns are float screens over the same family. The Lean-K column adds the collapse term 2^-c_i \
             per stage and drops the clipping check (that route works over the integers once no stage overflows). \
             Neither column is certified."
                .into(),
            String::new(),
        ]);
        for &n in &show {
            for (pi, prime) in ["p64", "p128"].iter().enumerate() {
                let fp = sp.frontiers.get(&(pi, n, 1)).map(|f| float_rows(f)).unwrap_or_default();
                let fl = sl.frontiers.get(&(pi, n, 1)).map(|f| float_rows(f)).unwrap_or_default();
                l.push(format!("### n = 2^{n}, {prime}"));
                l.push(String::new());
                summary_table(&mut l, &[("paper K (float)", fp), ("Lean K (float)", fl)]);
                l.push(String::new());
            }
        }
    }

    // 6. Exact p128-only.
    let only = crate::search::exact_only(out);
    l.extend([
        "## 6. Certified topologies feasible under p128 but not p64 (exact)".to_string(),
        String::new(),
        "Counts per n and mode, then every such topology with a geometry on the exact p128 frontier at the n values \
         shown above (no-overflow enforced). results/exact-frontiers.json lists all of them."
            .into(),
        String::new(),
        "| n | mode | p128-only certified topologies | on p128 frontier | escape p64 frontier | max gap |".into(),
        "|--:|---|--:|--:|--:|--:|".into(),
    ]);
    for &n in &all_n {
        for mode in ["overflow", "free"] {
            let rows: Vec<&serde_json::Value> = only.iter().filter(|v| v["log_n"] == n && v["mode"] == mode).collect();
            let on = rows.iter().filter(|v| v["on_p128_frontier"] == true).count();
            let gaps: Vec<f64> = rows.iter().filter_map(|v| v["best_gap_vs_p64_frontier"].as_f64()).collect();
            let esc = gaps.iter().filter(|g| **g > 1.0).count();
            let mg = gaps.iter().copied().fold(1.0, f64::max);
            l.push(format!("| {n} | {mode} | {} | {on} | {esc} | {mg:.4} |", rows.len()));
        }
    }
    l.push(String::new());
    l.push("| n | topology | p64 failures | best gap vs p64 frontier |".into());
    l.push("|--:|---|---|--:|".into());
    for v in &only {
        if v["mode"] != "overflow" || v["on_p128_frontier"] != true || !show.iter().any(|&n| v["log_n"] == n) {
            continue;
        }
        let fails: Vec<&str> = v["p64_failed"].as_array().unwrap().iter().map(|x| x.as_str().unwrap()).collect();
        let g = v["best_gap_vs_p64_frontier"].as_f64().unwrap_or(f64::NAN);
        l.push(format!("| {} | {} | {} | {g:.4} |", v["log_n"], v["topology"].as_str().unwrap(), fails.join(", ")));
    }
    l.push(String::new());

    // 7. Real-radix relaxation.
    l.extend([
        "## 7. Real-radix relaxation (float estimate)".to_string(),
        String::new(),
        "Because n = 2^k and prod d_i = n, every radix is a power of two. A non-power-of-two radix needs padding \
         to prod d_i >= n. The bound below lets every d_i be any real number >= 2 with prod d_i = n, which no padded \
         choice can beat, and keeps the no-overflow bound."
            .into(),
        String::new(),
        "| n | prime | objective | topology | integer radices | integer cost | real-radix lower bound | max saving |".into(),
        "|--:|---|---|---|---|--:|--:|--:|".into(),
    ]);
    for &n in &show {
        for (prime, q) in primes() {
            let front = exact_rows(exact[&(prime, n)], 1);
            for (name, theta) in [("V+S", 1u128), ("V+4S", 4)] {
                let Some(r) = front.iter().min_by_key(|r| r.costs.v + theta * r.costs.s) else { continue };
                let integer = r.costs.v + theta * r.costs.s;
                let cap = r.cap.clone().unwrap();
                let lb = relaxed_min(n, r.topology.groups, &r.topology.widths, theta as f64, Some((&q, &cap)), 16);
                l.push(format!(
                    "| {n} | {prime} | {name} | {} | {} | {} | {} | {:.1}% |",
                    r.label,
                    join(&r.exps),
                    fmt(integer),
                    fmt(lb.round() as u128),
                    100.0 * (1.0 - lb / integer as f64)
                ));
            }
        }
    }
    l.push(String::new());

    // 8. Timing.
    l.push("## 8. Search timing (seconds)".into());
    l.push(String::new());
    l.push("| stage | seconds |".into());
    l.push("|---|--:|".into());
    for (k, v) in &out.timings {
        l.push(format!("| {k} | {v:.1} |"));
    }
    l.push(String::new());
    l.join("\n")
}

//! Stage 2: size a certified topology for a prime `q` and `n = 2^log_n`.
//!
//! Every check is an exact integer inequality. With `C` the honest cap,
//! `rho` the certificate's grid point and `Q0 = (C + 1)/rho`:
//!
//! | check | inequality |
//! |---|---|
//! | [`Infeasible::HonestAbortMomentBound`] | `g 2^40 n^p prod_i (c_i/2)_p <= C^p` |
//! | [`Infeasible::TerminalCapBelowComparisonCeiling`] | `9 C < q^2` |
//! | [`Infeasible::ComparisonChainNeverClips`] | `9 Q0 max_k prod_{i<=k} b c_i <= q^2`, `b = 121/500` |
//! | [`Infeasible::SourceThresholdBelowModulus`] | `Q0 < q` |
//! | [`Infeasible::CanonicalDefectNoWrap`] | `n Q0 < (q - Q0)^2` |
//! | [`Infeasible::NoOverflow`] | `c_{i-1} d_i (tau_i - 1) <= (q-1)/2` at every stage |
//!
//! The first five checks come from the earlier clipped-energy certificate
//! (`Scalar::PAPER`) used to size the shipped `params/` files. The last is the
//! hypothesis of the Lean development's no-overflow lemma (and the paper's
//! Section 3), with `tau_i = 2^(L-i) (2 isqrt(C) + 1)`; the clipped-energy
//! proof does not need it, so [`SizeOptions::enforce_overflow`] can turn it
//! off. It is the only check that depends on the radices, so the radix search
//! takes it as a per-stage upper bound on `e_i`.
use crate::cap::{honest_bound_holds, joint_energy_cap, Cap};
use crate::certify::Certificate;
use crate::fraction::{decimal, Fraction};
use crate::model::{Scalar, Topology, HONEST_BITS};
use crate::radix::{self, Costs};
use num_bigint::BigUint;
use num_traits::One;
use serde::{Deserialize, Serialize};
use std::fmt;

/// The inequality that rules out a parameter set.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Infeasible {
    /// The certificate is for another scalar, malformed, or inconsistent.
    Certificate(String),
    /// `log_n` is smaller than the depth (every radix needs one bit).
    LogNTooSmall,
    /// `g 2^40 n^p prod (c_i/2)_p <= C^p` fails.
    HonestAbortMomentBound,
    /// `9 C < q^2` fails.
    TerminalCapBelowComparisonCeiling,
    /// `9 Q0 peak <= q^2` fails.
    ComparisonChainNeverClips,
    /// `Q0 < q` fails.
    SourceThresholdBelowModulus,
    /// `n Q0 < (q - Q0)^2` fails.
    CanonicalDefectNoWrap,
    /// The no-overflow inequality fails at this stage (0-based), even at
    /// radix 2 when the search chose the radices.
    NoOverflow {
        /// The failing stage.
        stage: usize,
    },
    /// The radices do not multiply to `n` or a radix exponent is 0.
    Radices,
    /// The recorded costs, cap or threshold do not match the recomputed ones.
    Mismatch(&'static str),
}

impl Infeasible {
    /// The check's name in the params files and in the Python oracle.
    pub fn name(&self) -> &'static str {
        match self {
            Self::Certificate(_) => "certificate",
            Self::LogNTooSmall => "log_n_at_least_depth",
            Self::HonestAbortMomentBound => "honest_abort_moment_bound",
            Self::TerminalCapBelowComparisonCeiling => "terminal_cap_below_comparison_ceiling",
            Self::ComparisonChainNeverClips => "comparison_chain_never_clips",
            Self::SourceThresholdBelowModulus => "source_threshold_below_modulus",
            Self::CanonicalDefectNoWrap => "canonical_defect_no_wrap",
            Self::NoOverflow { .. } => "no_overflow",
            Self::Radices => "radices_multiply_to_n",
            Self::Mismatch(_) => "recorded_values_match",
        }
    }
}

impl fmt::Display for Infeasible {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Certificate(m) => write!(f, "certificate: {m}"),
            Self::NoOverflow { stage } => write!(f, "no_overflow fails at stage {stage}"),
            Self::Mismatch(what) => write!(f, "recorded {what} does not match"),
            other => write!(f, "{} fails", other.name()),
        }
    }
}

impl std::error::Error for Infeasible {}

/// Default upper bound on the first-stage radix exponent `e_1`: keeps the
/// first-layer public matrix size `V_1 = g c_1 2^e_1` bounded (for sub-millisecond
/// verification) and keeps layer-1 intermediate values strictly inside `i16`.
pub const DEFAULT_MAX_FIRST_EXP: u32 = 15;

/// Options of [`size_with`].
#[derive(Clone, Debug)]
pub struct SizeOptions {
    /// The radix search minimizes `V + theta S`.
    pub theta: Fraction,
    /// Enforce the per-stage no-overflow inequality (default `true`).
    pub enforce_overflow: bool,
    /// Optional upper bound on the first-stage radix exponent `e_1` (default
    /// `Some(DEFAULT_MAX_FIRST_EXP)`).
    pub max_first_exp: Option<u32>,
}

impl Default for SizeOptions {
    fn default() -> Self {
        Self {
            theta: radix::theta_one(),
            enforce_overflow: true,
            max_first_exp: Some(DEFAULT_MAX_FIRST_EXP),
        }
    }
}

/// A sized, checked parameter set for one prime and one `n`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Parameters {
    /// The modulus.
    #[serde(with = "decimal")]
    pub q: BigUint,
    /// `n = 2^log_n`.
    pub log_n: u32,
    /// The topology.
    pub topology: Topology,
    /// Hash of the topology's certificate.
    pub certificate_hash: String,
    /// The certificate's soundness bits (136).
    pub projection_bits: u32,
    /// The honest prover aborts with probability at most `2^-honest_abort_bits`.
    pub honest_abort_bits: u32,
    /// `e` in `rho = (1/1024)^L (33/32)^e`.
    pub rho_grid_exponent: u32,
    /// `rho`.
    pub rho: Fraction,
    /// Per-group cap `C` on the centered squared norm.
    #[serde(with = "decimal")]
    pub cap: BigUint,
    /// Moment order `p` of the honest-abort bound.
    pub honest_moment_order: u32,
    /// `Q0 = (C + 1)/rho`.
    pub source_threshold: Fraction,
    /// Radix exponents `e_i`, `d_i = 2^e_i`, first core first.
    pub radix_exponents: Vec<u32>,
    /// The weight the radix search used.
    pub theta: Fraction,
    /// Whether the no-overflow inequality was enforced.
    pub overflow_enforced: bool,
    /// Costs of the geometry.
    pub costs: Costs,
    /// Smallest no-overflow margin in bits, for display.
    pub overflow_margin_bits: f64,
    /// `log2 Q0`, for display.
    pub source_threshold_log2_approx: f64,
}

/// The `q`- and `n`-dependent checks of a topology, before choosing radices.
#[derive(Clone, Debug)]
pub struct TopologyChecks {
    /// The honest cap.
    pub cap: Cap,
    /// `Q0`.
    pub source_threshold: Fraction,
    /// `max_k prod_{i<=k} b c_i` (at least 1).
    pub comparison_prefix_max: Fraction,
    /// Failed checks, in the order of the module table.
    pub failed: Vec<Infeasible>,
    /// Per-stage radix exponent bounds from the no-overflow inequality, or
    /// `None` when a stage fails at radix 2.
    pub overflow_bounds: Option<Vec<u32>>,
}

/// `max_k prod_{i<=k} b c_i`, starting from 1.
pub fn comparison_prefix_max(widths: &[u32], b: &Fraction) -> Fraction {
    let mut prefix = Fraction::small(1, 1);
    let mut peak = prefix.clone();
    for &c in widths {
        prefix = prefix.mul(&b.mul(&Fraction::small(u64::from(c), 1)));
        if prefix > peak {
            peak = prefix.clone();
        }
    }
    peak
}

fn modulus_checks(q: &BigUint, n: &BigUint, cap: &BigUint, q0: &Fraction, peak: &Fraction) -> Vec<Infeasible> {
    let mut failed = Vec::new();
    let q2 = q * q;
    if cap * 9u32 >= q2 {
        failed.push(Infeasible::TerminalCapBelowComparisonCeiling);
    }
    // 9 (Qn/Qd)(Pn/Pd) <= q^2.
    if q0.numer() * peak.numer() * 9u32 > &q2 * q0.denom() * peak.denom() {
        failed.push(Infeasible::ComparisonChainNeverClips);
    }
    let q_scaled = q * q0.denom();
    if q0.numer() >= &q_scaled {
        failed.push(Infeasible::SourceThresholdBelowModulus);
        failed.push(Infeasible::CanonicalDefectNoWrap);
    } else {
        // n Qn/Qd < (q - Qn/Qd)^2  <=>  n Qn Qd < (q Qd - Qn)^2.
        let gap = &q_scaled - q0.numer();
        if n * q0.numer() * q0.denom() >= &gap * &gap {
            failed.push(Infeasible::CanonicalDefectNoWrap);
        }
    }
    failed
}

fn paper_scalar(cert: &Certificate) -> Result<Scalar, Infeasible> {
    match cert.scalar() {
        Some(s) if s == Scalar::PAPER => Ok(s),
        _ => Err(Infeasible::Certificate("not the paper scalar".into())),
    }
}

/// Every topology-level check for `(q, log_n)`.
pub fn topology_checks(q: &BigUint, log_n: u32, cert: &Certificate) -> Result<TopologyChecks, Infeasible> {
    let s = paper_scalar(cert)?;
    let top = &cert.topology;
    let cap = joint_energy_cap(log_n, &top.widths, top.groups, HONEST_BITS, 256);
    let mut failed = Vec::new();
    if !honest_bound_holds(log_n, &top.widths, top.groups, HONEST_BITS, cap.order, &cap.cap) {
        failed.push(Infeasible::HonestAbortMomentBound);
    }
    let q0 = Fraction::integer(&cap.cap + 1u32).div(&cert.rho);
    let peak = comparison_prefix_max(&top.widths, &s.b_upper_frac());
    let n = BigUint::one() << log_n;
    failed.extend(modulus_checks(q, &n, &cap.cap, &q0, &peak));
    let overflow_bounds = radix::overflow_exponent_bounds(q, &cap.cap, &top.widths);
    Ok(TopologyChecks { cap, source_threshold: q0, comparison_prefix_max: peak, failed, overflow_bounds })
}

/// Size a certified topology with the defaults: `theta = 1` and the
/// no-overflow inequality enforced.
///
/// ```
/// use fastbool_params::{certify, size, model::{p64, Topology}};
/// let cert = certify(&Topology::new(4, &[43, 43, 43, 43, 40])).unwrap();
/// let p = size(&p64(), 27, &cert).unwrap();
/// assert_eq!(p.radix_exponents, vec![14, 4, 3, 3, 3]);
/// assert_eq!(p.cap, 14_309_027_038_767_932u64.into());
/// ```
pub fn size(q: &BigUint, log_n: u32, cert: &Certificate) -> Result<Parameters, Infeasible> {
    size_with(q, log_n, cert, &SizeOptions::default())
}

/// Size a certified topology: cap, `Q0`, every modulus check and the radix
/// search. Returns the first failed check, in the order of the module table.
pub fn size_with(q: &BigUint, log_n: u32, cert: &Certificate, opts: &SizeOptions) -> Result<Parameters, Infeasible> {
    let top = &cert.topology;
    if (log_n as usize) < top.widths.len() {
        return Err(Infeasible::LogNTooSmall);
    }
    let t = topology_checks(q, log_n, cert)?;
    if let Some(first) = t.failed.first() {
        return Err(first.clone());
    }
    let mut bounds_vec = if opts.enforce_overflow {
        match &t.overflow_bounds {
            Some(b) => b.clone(),
            None => {
                let stage = first_overflow_stage(q, &t.cap.cap, &top.widths);
                return Err(Infeasible::NoOverflow { stage });
            }
        }
    } else {
        vec![log_n; top.widths.len()]
    };
    if let Some(cap0) = opts.max_first_exp {
        bounds_vec[0] = bounds_vec[0].min(cap0);
    }
    let Some((_, _, exps)) = radix::optimize(log_n, top.groups, &top.widths, &opts.theta, Some(&bounds_vec)) else {
        // Bounds that cannot reach log_n: the first stage's bound is the
        // tightest place to report.
        return Err(Infeasible::NoOverflow { stage: 0 });
    };
    Ok(parameters(q, log_n, cert, &t, exps, opts.theta.clone(), opts.enforce_overflow))
}

fn first_overflow_stage(q: &BigUint, cap: &BigUint, widths: &[u32]) -> usize {
    let ones = vec![1u32; widths.len()];
    radix::no_overflow(q, cap, widths, &ones).err().unwrap_or(0)
}

fn parameters(
    q: &BigUint,
    log_n: u32,
    cert: &Certificate,
    t: &TopologyChecks,
    exps: Vec<u32>,
    theta: Fraction,
    enforce: bool,
) -> Parameters {
    let top = &cert.topology;
    Parameters {
        q: q.clone(),
        log_n,
        topology: top.clone(),
        certificate_hash: cert.hash.clone(),
        projection_bits: cert.projection_bits,
        honest_abort_bits: HONEST_BITS,
        rho_grid_exponent: cert.rho_grid_exponent,
        rho: cert.rho.clone(),
        cap: t.cap.cap.clone(),
        honest_moment_order: t.cap.order,
        source_threshold: t.source_threshold.clone(),
        costs: radix::costs(top.groups, &top.widths, &exps),
        overflow_margin_bits: radix::overflow_margin_bits(q, &t.cap.cap, &top.widths, &exps),
        source_threshold_log2_approx: t.source_threshold.log2_approx(),
        radix_exponents: exps,
        theta,
        overflow_enforced: enforce,
    }
}

/// One geometry of a [`Sizing`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Geometry {
    /// Radix exponents.
    pub radix_exponents: Vec<u32>,
    /// The weights whose optimum this is.
    pub thetas: Vec<Fraction>,
    /// Costs.
    pub costs: Costs,
    /// Smallest no-overflow margin in bits (negative when it fails).
    pub overflow_margin_bits: f64,
}

/// All radix optima of a topology for one `(q, log_n)`, used by the search.
#[derive(Clone, Debug)]
pub struct Sizing {
    /// Topology-level checks.
    pub checks: TopologyChecks,
    /// One geometry per distinct optimum over the weights.
    pub geometries: Vec<Geometry>,
    /// Feasible: every topology check passes and some geometry exists.
    pub feasible: bool,
}

/// Size a certified topology for every weight in `thetas`.
pub fn size_all(q: &BigUint, log_n: u32, cert: &Certificate, thetas: &[Fraction], enforce_overflow: bool) -> Result<Sizing, Infeasible> {
    let top = &cert.topology;
    let checks = topology_checks(q, log_n, cert)?;
    let mut geometries: Vec<Geometry> = Vec::new();
    let bounds = if enforce_overflow { checks.overflow_bounds.clone() } else { None };
    if (log_n as usize) >= top.widths.len() && !(enforce_overflow && checks.overflow_bounds.is_none()) {
        for theta in thetas {
            let Some((_, _, exps)) = radix::optimize(log_n, top.groups, &top.widths, theta, bounds.as_deref()) else {
                continue;
            };
            if let Some(g) = geometries.iter_mut().find(|g| g.radix_exponents == exps) {
                g.thetas.push(theta.clone());
                continue;
            }
            geometries.push(Geometry {
                costs: radix::costs(top.groups, &top.widths, &exps),
                overflow_margin_bits: radix::overflow_margin_bits(q, &checks.cap.cap, &top.widths, &exps),
                radix_exponents: exps,
                thetas: vec![theta.clone()],
            });
        }
    }
    let feasible = checks.failed.is_empty() && !geometries.is_empty();
    Ok(Sizing { checks, geometries, feasible })
}

impl Parameters {
    /// Recheck every inequality from the recorded numbers with exact
    /// integers: `rho`, the honest bound at the recorded order and cap, the
    /// four modulus checks, `Q0 = (C + 1)/rho`, the radices, the no-overflow
    /// inequality when enforced, and the recorded costs.
    pub fn check(&self) -> Result<(), Infeasible> {
        let s = Scalar::PAPER;
        let top = &self.topology;
        let depth = top.widths.len();
        if top.groups == 0 || depth == 0 || top.widths.contains(&0) {
            return Err(Infeasible::Certificate("empty topology".into()));
        }
        if self.projection_bits < crate::model::SOUNDNESS_BITS {
            return Err(Infeasible::Certificate("projection_bits below SOUNDNESS_BITS".into()));
        }
        if self.honest_abort_bits < HONEST_BITS {
            return Err(Infeasible::HonestAbortMomentBound);
        }
        if self.rho != s.rho(depth, self.rho_grid_exponent) {
            return Err(Infeasible::Mismatch("rho"));
        }
        if self.radix_exponents.len() != depth
            || self.radix_exponents.contains(&0)
            || self.radix_exponents.iter().sum::<u32>() != self.log_n
        {
            return Err(Infeasible::Radices);
        }
        if !honest_bound_holds(self.log_n, &top.widths, top.groups, self.honest_abort_bits, self.honest_moment_order, &self.cap) {
            return Err(Infeasible::HonestAbortMomentBound);
        }
        let q0 = Fraction::integer(&self.cap + 1u32).div(&self.rho);
        if q0 != self.source_threshold {
            return Err(Infeasible::Mismatch("source threshold"));
        }
        let peak = comparison_prefix_max(&top.widths, &s.b_upper_frac());
        let n = BigUint::one() << self.log_n;
        if let Some(first) = modulus_checks(&self.q, &n, &self.cap, &q0, &peak).into_iter().next() {
            return Err(first);
        }
        if self.overflow_enforced {
            radix::no_overflow(&self.q, &self.cap, &top.widths, &self.radix_exponents)
                .map_err(|stage| Infeasible::NoOverflow { stage })?;
        }
        if self.costs != radix::costs(top.groups, &top.widths, &self.radix_exponents) {
            return Err(Infeasible::Mismatch("costs"));
        }
        Ok(())
    }

    /// The radices `d_i = 2^e_i`.
    pub fn radices(&self) -> Vec<u64> {
        self.radix_exponents.iter().map(|&e| 1u64 << e).collect()
    }
}

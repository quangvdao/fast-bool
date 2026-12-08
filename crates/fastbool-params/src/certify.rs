//! Stage 1: the exact lower-tail certificate of a topology.
//!
//! A certificate states: for every fixed source whose centered energy is at
//! least `Q0 = (C + 1) / rho`, all `g` groups pass their integer cap `C` with
//! probability at most `2^-136`, where `rho = a^L r^e` is the grid point it
//! records. It depends on neither the prime nor `n`, and it is conditional on
//! the supplied scalar estimate (paper Section 3) and on the support condition
//! that [`crate::size`] checks for each prime.
//!
//! The arithmetic follows `fast-bool-paper/experiments/optimizer/
//! dense160_search.py` (commit 048db09) exactly, with the same upward
//! rounding, so the results agree with the Python oracle in `tools/params`
//! bit for bit:
//!
//! * `exp(t a r^j)` is bounded above at 160 fractional bits by a degree-128
//!   Taylor sum whose terms are rounded up, plus a geometric tail bound;
//! * the grid CDF of each comparison variable `Z_c` has 192-bit masses
//!   rounded up;
//! * the law of `prod_i Z_{c_i}` is the exact product of those polynomials.
//!
//! Python computes the whole product with one packed big-integer
//! multiplication. This crate multiplies two halves with fixed-width limb
//! convolutions and binary-searches the exponent through prefix sums, which
//! yields the same integers.
use crate::fraction::{decimal, log2_approx, Fraction};
use crate::limbs::{convolve, prefix_of_product, LimbPoly};
use crate::model::{short_hash, Scalar, Topology, SOUNDNESS_BITS, TERMINAL_RULE};
use num_bigint::BigUint;
use num_integer::Integer;
use num_traits::One;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::sync::{Arc, Mutex, OnceLock};

#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// Schema tag of a certificate.
pub const CERTIFICATE_SCHEMA: &str = "fastbool-topology-certificate/1";

/// An exact lower-tail certificate. Serializes to the same JSON as the Python
/// tool (`certificates/<hash>.json`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Certificate {
    /// [`CERTIFICATE_SCHEMA`].
    pub schema: String,
    /// The certified topology.
    pub topology: Topology,
    /// The scalar constants and grid ([`Scalar::record`]).
    pub scalar: Value,
    /// The projection fails with probability at most `2^-projection_bits`.
    pub projection_bits: u32,
    /// [`certificate_hash`] of the inputs.
    pub hash: String,
    /// Always `true` for a [`Certificate`].
    pub certified: bool,
    /// `e` in `rho = a^L r^e`.
    pub rho_grid_exponent: u32,
    /// `rho`, reduced.
    pub rho: Fraction,
    /// `rho` as `(a)^L*(r)^e`.
    pub rho_expression: String,
    /// Numerator of the upward-rounded failure probability at `rho`.
    #[serde(with = "decimal")]
    pub failure_numerator: BigUint,
    /// Its denominator, `2^(mass_bits L)`.
    #[serde(with = "decimal")]
    pub failure_denominator: BigUint,
    /// The failure numerator at the next grid point, which exceeds the budget.
    #[serde(with = "decimal")]
    pub next_failure_numerator: BigUint,
    /// The integer inequalities the certificate checked.
    pub exact_checks: BTreeMap<String, bool>,
    /// `g (log2 den - log2 num)`, for display.
    pub projection_bits_approx: f64,
    /// Bits from the zero atoms alone, for display.
    pub atom_barrier_bits_approx: f64,
    /// Grid bins of each comparison variable, widths sorted ascending.
    pub distribution_bins: Vec<usize>,
    /// Where and how the certificate was made (set by the binary).
    #[serde(default, skip_serializing_if = "Value::is_null")]
    pub provenance: Value,
}

/// Why a topology has no certificate.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CertifyError {
    /// The zero atoms alone exceed the `2^-bits` budget.
    NotCertified,
    /// The topology is empty or has a zero width or zero groups.
    Shape(String),
    /// A width is so large that the degree-128 exp bound does not cover its
    /// grid (the Python oracle asserts the same).
    WidthTooLarge(u32),
    /// The scalar is not the paper's certified scalar.
    UncertifiedScalar,
    /// A stored certificate's numbers do not satisfy its inequalities.
    Invalid(String),
}

impl fmt::Display for CertifyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotCertified => write!(f, "zero-atom mass alone exceeds the 2^-bits budget"),
            Self::Shape(m) => write!(f, "bad topology: {m}"),
            Self::WidthTooLarge(c) => write!(f, "width {c} exceeds the exp table's range"),
            Self::UncertifiedScalar => write!(f, "only the paper scalar is certified"),
            Self::Invalid(m) => write!(f, "invalid certificate: {m}"),
        }
    }
}

impl std::error::Error for CertifyError {}

/// The JSON object the certificate hash covers.
pub fn certificate_inputs(top: &Topology, s: &Scalar, bits: u32) -> Value {
    serde_json::json!({
        "schema": CERTIFICATE_SCHEMA,
        "topology": {"groups": top.groups, "widths": top.widths, "terminal_rule": top.terminal_rule},
        "scalar": s.record(),
        "projection_bits": bits,
    })
}

/// The certificate hash of a topology: the first 20 hex digits of the sha256
/// of the canonical JSON of [`certificate_inputs`]. Python computes the same.
pub fn certificate_hash(top: &Topology) -> String {
    short_hash(&certificate_inputs(top, &Scalar::PAPER, SOUNDNESS_BITS))
}

/// Certify a topology with the paper scalar at `2^-136`, using the shared
/// process-wide caches.
pub fn certify(top: &Topology) -> Result<Certificate, CertifyError> {
    Certifier::paper().certify(top, SOUNDNESS_BITS)
}

/// Exact certification with caches for the exp table and the per-width grid
/// laws. One instance serves any number of threads.
pub struct Certifier {
    scalar: Scalar,
    exp: Mutex<Vec<Arc<BigUint>>>,
    laws: Mutex<HashMap<u32, Arc<Law>>>,
    self_check: OnceLock<Result<(), CertifyError>>,
    covered: OnceLock<usize>,
}

/// The upward-rounded grid law of `Z_c`.
struct Law {
    masses: Vec<BigUint>,
    total: BigUint,
    poly: LimbPoly,
}

static PAPER: OnceLock<Certifier> = OnceLock::new();

fn ceil_div(a: &BigUint, b: &BigUint) -> BigUint {
    a.div_ceil(b)
}

impl Certifier {
    /// A certifier for `scalar` with empty caches.
    pub fn new(scalar: Scalar) -> Self {
        Self {
            scalar,
            exp: Mutex::new(Vec::new()),
            laws: Mutex::new(HashMap::new()),
            self_check: OnceLock::new(),
            covered: OnceLock::new(),
        }
    }

    /// The process-wide certifier for [`Scalar::PAPER`].
    pub fn paper() -> &'static Certifier {
        PAPER.get_or_init(|| Certifier::new(Scalar::PAPER))
    }

    /// `x_j = t a r^j` as an unreduced fraction.
    fn grid_x(&self, j: usize) -> (BigUint, BigUint) {
        let s = &self.scalar;
        let rn = BigUint::from(s.r.0).pow(j as u32);
        let rd = BigUint::from(s.r.1).pow(j as u32);
        (BigUint::from(s.t.0 * s.a.0) * rn, BigUint::from(s.t.1 * s.a.1) * rd)
    }

    /// Whether the exp bound covers grid point `j` (`x_j < degree + 2`).
    fn exp_covers(&self, j: usize) -> bool {
        j < *self.covered.get_or_init(|| {
            let s = &self.scalar;
            let (mut a, mut b) = self.grid_x(0);
            let limit = BigUint::from(s.degree + 2);
            let mut j = 0;
            while a < &b * &limit {
                a *= s.r.0;
                b *= s.r.1;
                j += 1;
            }
            j
        })
    }

    /// `2^work_bits exp(t a r^j)`, rounded upward with an exact Taylor tail.
    fn exp_grid_upper_uncached(&self, j: usize) -> BigUint {
        let s = &self.scalar;
        let (a, b) = self.grid_x(j);
        let fp = BigUint::one() << s.work_bits;
        let mut term = fp.clone();
        let mut total = fp;
        for k in 1..=s.degree {
            term = ceil_div(&(&term * &a), &(&b * BigUint::from(k)));
            total += &term;
        }
        let d1 = BigUint::from(s.degree + 1);
        let d2 = BigUint::from(s.degree + 2);
        let omitted = ceil_div(&(&term * &a), &(&b * d1));
        let remainder = ceil_div(&(&omitted * &b * &d2), &(&b * &d2 - &a));
        total + remainder
    }

    fn exp_grid_upper(&self, j: usize) -> Arc<BigUint> {
        let start = {
            let table = self.exp.lock().unwrap();
            if j < table.len() {
                return table[j].clone();
            }
            table.len()
        };
        assert!(self.exp_covers(j), "grid point outside the exp bound");
        let end = (j + 1).max(start + 64).min(*self.covered.get().expect("set by exp_covers"));
        #[cfg(feature = "parallel")]
        let fresh: Vec<Arc<BigUint>> = (start..end)
            .into_par_iter()
            .map(|i| Arc::new(self.exp_grid_upper_uncached(i)))
            .collect();
        #[cfg(not(feature = "parallel"))]
        let fresh: Vec<Arc<BigUint>> =
            (start..end).map(|i| Arc::new(self.exp_grid_upper_uncached(i))).collect();
        let mut table = self.exp.lock().unwrap();
        if table.len() == start {
            table.extend(fresh);
        }
        table[j].clone()
    }

    /// The upward-rounded grid CDF of `Z_c` as integer masses.
    fn law(&self, width: u32) -> Result<Arc<Law>, CertifyError> {
        if let Some(l) = self.laws.lock().unwrap().get(&width) {
            return Ok(l.clone());
        }
        let s = &self.scalar;
        let d = BigUint::one() << s.mass_bits;
        let pn = BigUint::from(s.k.0).pow(width);
        let pd = BigUint::from(s.k.1).pow(width) << s.work_bits;
        let cdf = |j: usize| -> Result<BigUint, CertifyError> {
            if !self.exp_covers(j) {
                return Err(CertifyError::WidthTooLarge(width));
            }
            let v = ceil_div(&((&pn * &*self.exp_grid_upper(j)) << s.mass_bits), &pd);
            Ok(v.min(d.clone()))
        };
        let zero = cdf(0)?;
        let mut previous = zero.clone();
        let mut masses = Vec::new();
        for j in 0..4000 {
            let current = cdf(j + 1)?;
            assert!(current >= previous);
            masses.push(&current - &previous);
            if current == d {
                let total: BigUint = masses.iter().sum();
                assert_eq!(&zero + &total, d);
                let limbs = s.mass_bits as usize / 64 + 1;
                let poly = LimbPoly::from_biguints(&masses, limbs);
                let law = Arc::new(Law { masses, total, poly });
                self.laws.lock().unwrap().insert(width, law.clone());
                return Ok(law);
            }
            previous = current;
        }
        panic!("grid unexpectedly large");
    }

    /// The exact product of the grid laws of `widths`, and the number of
    /// layers it covers.
    fn product(&self, laws: &[Arc<Law>]) -> LimbPoly {
        let bits = self.scalar.mass_bits as usize;
        let mut acc = LimbPoly::one();
        for (k, law) in laws.iter().enumerate() {
            acc = convolve(&acc, &law.poly, bits * (k + 1) / 64 + 1);
        }
        acc
    }

    /// Certify `top` at `2^-bits`.
    pub fn certify(&self, top: &Topology, bits: u32) -> Result<Certificate, CertifyError> {
        if top.groups == 0 || top.widths.is_empty() || top.widths.contains(&0) {
            return Err(CertifyError::Shape(format!("{top:?}")));
        }
        if top.terminal_rule != TERMINAL_RULE {
            return Err(CertifyError::Shape(format!("unknown terminal rule {}", top.terminal_rule)));
        }
        if self.scalar != Scalar::PAPER {
            return Err(CertifyError::UncertifiedScalar);
        }
        self.self_check.get_or_init(|| scalar_self_check(self)).clone()?;
        let s = &self.scalar;
        let g = top.groups;
        let depth = top.widths.len();
        let mut widths = top.widths.clone();
        widths.sort_unstable();
        let laws = widths.iter().map(|&c| self.law(c)).collect::<Result<Vec<_>, _>>()?;

        let d = BigUint::one() << s.mass_bits;
        let denominator = d.pow(depth as u32);
        let positive: BigUint = laws.iter().fold(BigUint::one(), |acc, l| acc * &l.total);
        let base = &denominator - &positive;
        let budget_bits = u64::from(s.mass_bits) * depth as u64 * u64::from(g) - u64::from(bits);
        let target = (BigUint::one() << budget_bits).nth_root(g);
        if base > target {
            return Err(CertifyError::NotCertified);
        }

        // Split the layers into two halves; numerator(e) = base +
        // sum_{t < e} (A * B)[t] = base + sum_i A[i] cumB[e - 1 - i].
        let half = depth.div_ceil(2);
        let (left, right) = laws.split_at(half);
        #[cfg(feature = "parallel")]
        let (a, b) = rayon::join(|| self.product(left), || self.product(right));
        #[cfg(not(feature = "parallel"))]
        let (a, b) = (self.product(left), self.product(right));
        let cum_b = b.prefix_sums();
        let length = a.len() + b.len() - 1;
        let acc_width = s.mass_bits as usize * depth / 64 + 2;
        let numerator = |e: usize| &base + prefix_of_product(&a, &cum_b, e, acc_width);

        // Largest e with numerator(e) <= target; numerator(length) = den > target.
        let (mut lo, mut hi) = (0usize, length);
        while hi - lo > 1 {
            let mid = (lo + hi) / 2;
            if numerator(mid) <= target {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let exponent = lo;
        let failure = numerator(exponent);
        let next = numerator(exponent + 1);
        let lhs = |x: &BigUint| x.pow(g) << bits;
        let den_g = denominator.pow(g);
        assert!(lhs(&failure) <= den_g, "failure bound");
        assert!(lhs(&next) > den_g, "next grid point");

        let rho = s.rho(depth, exponent as u32);
        let f = |x: (u64, u64)| Fraction::small(x.0, x.1).to_string();
        let inputs = certificate_inputs(top, s, bits);
        let atom = {
            let k = s.k.0 as f64 / s.k.1 as f64;
            let log_survive: f64 = widths.iter().map(|&c| (-k.powi(c as i32)).ln_1p()).sum();
            -(-log_survive.exp_m1()).log2() * f64::from(g)
        };
        let mut checks = BTreeMap::new();
        checks.insert("failure^g * 2^bits <= denominator^g".to_string(), true);
        checks.insert("next grid point fails".to_string(), true);
        Ok(Certificate {
            schema: CERTIFICATE_SCHEMA.to_string(),
            topology: top.clone(),
            scalar: s.record(),
            projection_bits: bits,
            hash: short_hash(&inputs),
            certified: true,
            rho_grid_exponent: exponent as u32,
            rho,
            rho_expression: format!("({})^{}*({})^{}", f(s.a), depth, f(s.r), exponent),
            projection_bits_approx: f64::from(g)
                * (f64::from(s.mass_bits) * depth as f64 - log2_approx(&failure)),
            failure_numerator: failure,
            failure_denominator: denominator,
            next_failure_numerator: next,
            exact_checks: checks,
            atom_barrier_bits_approx: atom,
            distribution_bins: laws.iter().map(|l| l.masses.len()).collect(),
            provenance: Value::Null,
        })
    }
}

impl Certificate {
    /// The topology's scalar, if it is one this crate knows.
    pub fn scalar(&self) -> Option<Scalar> {
        Scalar::from_record(&self.scalar)
    }

    /// Recheck the stored inequalities without recomputing the CDF: the scalar
    /// is [`Scalar::PAPER`], `projection_bits >= SOUNDNESS_BITS`, the hash
    /// matches the inputs, `rho = a^L r^e`, the denominator is
    /// `2^(mass_bits L)`, `failure^g 2^bits <= den^g` and
    /// `next^g 2^bits > den^g`.
    ///
    /// Callers accepting untrusted certificates must call
    /// [`Certificate::recompute_matches`] to verify that `failure_numerator`
    /// actually equals the lower-tail CDF at `rho_grid_exponent`.
    pub fn check(&self) -> Result<(), CertifyError> {
        let bad = |m: &str| Err(CertifyError::Invalid(m.to_string()));
        let Some(s) = self.scalar() else { return bad("unknown scalar") };
        if s != Scalar::PAPER {
            return Err(CertifyError::UncertifiedScalar);
        }
        if !self.certified || self.schema != CERTIFICATE_SCHEMA {
            return bad("schema");
        }
        if self.projection_bits < SOUNDNESS_BITS {
            return bad("projection_bits below SOUNDNESS_BITS");
        }
        if self.hash != short_hash(&certificate_inputs(&self.topology, &s, self.projection_bits)) {
            return bad("hash does not match the inputs");
        }
        let depth = self.topology.widths.len();
        if self.rho != s.rho(depth, self.rho_grid_exponent) {
            return bad("rho");
        }
        if self.failure_denominator != BigUint::one() << (s.mass_bits as usize * depth) {
            return bad("denominator");
        }
        let g = self.topology.groups;
        let den_g = self.failure_denominator.pow(g);
        if self.failure_numerator.pow(g) << self.projection_bits > den_g {
            return bad("failure bound");
        }
        if self.next_failure_numerator.pow(g) << self.projection_bits <= den_g {
            return bad("next grid point");
        }
        Ok(())
    }

    /// Check the certificate metadata and inequalities, then recompute the
    /// exact lower-tail CDF and compare every exact field.
    pub fn recompute_matches(&self) -> Result<(), CertifyError> {
        self.check()?;
        let fresh = Certifier::paper().certify(&self.topology, self.projection_bits)?;
        let same = fresh.rho_grid_exponent == self.rho_grid_exponent
            && fresh.rho == self.rho
            && fresh.failure_numerator == self.failure_numerator
            && fresh.failure_denominator == self.failure_denominator
            && fresh.next_failure_numerator == self.next_failure_numerator
            && fresh.hash == self.hash;
        if same {
            Ok(())
        } else {
            Err(CertifyError::Invalid("recomputed certificate differs".into()))
        }
    }
}

// ---------------------------------------------------------------------------
// Scalar self-checks (ported from tail_bounds.py and dense160_search.py).

/// An unreduced nonnegative fraction `(numerator, denominator)`. The self
/// check works with these and compares by cross-multiplication, because
/// reducing Taylor sums with `gcd` at every step is slow.
type Ratio = (BigUint, BigUint);

fn ratio(n: u64, d: u64) -> Ratio {
    (BigUint::from(n), BigUint::from(d))
}

fn r_add(x: &Ratio, y: &Ratio) -> Ratio {
    (&x.0 * &y.1 + &y.0 * &x.1, &x.1 * &y.1)
}

/// `x - y`; requires `x >= y`.
fn r_sub(x: &Ratio, y: &Ratio) -> Ratio {
    (&x.0 * &y.1 - &y.0 * &x.1, &x.1 * &y.1)
}

fn r_mul(x: &Ratio, y: &Ratio) -> Ratio {
    (&x.0 * &y.0, &x.1 * &y.1)
}

fn r_div(x: &Ratio, y: &Ratio) -> Ratio {
    (&x.0 * &y.1, &x.1 * &y.0)
}

fn r_lt(x: &Ratio, y: &Ratio) -> bool {
    &x.0 * &y.1 < &y.0 * &x.1
}

/// `sum_{k <= terms} x^k / k!` by Horner's rule.
fn taylor(x: &Ratio, terms: u32) -> Ratio {
    let mut acc = ratio(1, 1);
    for k in (1..=terms).rev() {
        // acc <- 1 + x acc / k
        let step = r_mul(x, &acc);
        acc = (&step.1 * k + &step.0, step.1 * k);
    }
    acc
}

/// Upper bound on `exp(-x)`: `1 / sum_{k <= terms} x^k/k!`.
fn exp_neg_upper(x: &Ratio, terms: u32) -> Ratio {
    let t = taylor(x, terms);
    (t.1, t.0)
}

/// Upper bound on `exp(x)` for `0 <= x < terms + 2`: the Taylor sum plus
/// `x^(terms+1)/(terms+1)! / (1 - x/(terms+2))`.
fn exp_upper(x: &Ratio, terms: u32) -> Ratio {
    let total = taylor(x, terms);
    let mut omitted = ratio(1, 1);
    for k in 1..=terms + 1 {
        omitted = (&omitted.0 * &x.0, &omitted.1 * &x.1 * k);
    }
    let m2 = terms + 2;
    let shrink = (&x.1 * m2 - &x.0, &x.1 * m2);
    r_add(&total, &r_div(&omitted, &shrink))
}

/// Exact checks on the scalar constants: the singleton envelope is below `K`,
/// `t >= 1250/2401`, `K exp(t b_upper) > 1`, and the exp table dominates the
/// exact Taylor bound at three grid points.
fn scalar_self_check(c: &Certifier) -> Result<(), CertifyError> {
    let s = &c.scalar;
    let t = ratio(s.t.0, s.t.1);
    let k = ratio(s.k.0, s.k.1);
    let one = ratio(1, 1);
    let e0 = exp_neg_upper(&r_mul(&t, &ratio(9, 1)), 128);
    let e1 = exp_neg_upper(&r_mul(&ratio(49 * 49, 50 * 50), &t), 128);
    let e2 = exp_neg_upper(&r_mul(&ratio(101 * 101, 50 * 50), &t), 128);
    let upper = r_div(
        &r_add(&r_add(&r_add(&one, &e0), &e1), &e2),
        &r_mul(&ratio(2, 1), &r_sub(&one, &e0)),
    );
    let lower = taylor(&r_mul(&t, &ratio(s.b_upper.0, s.b_upper.1)), 19);
    let ok = !r_lt(&t, &ratio(1250, 2401))
        && r_lt(&upper, &k)
        && r_lt(&one, &r_mul(&k, &lower))
        && [0usize, 100, 250].iter().all(|&j| {
            let table = ((*c.exp_grid_upper(j)).clone(), BigUint::one() << s.work_bits);
            !r_lt(&table, &exp_upper(&c.grid_x(j), 128))
        });
    if ok {
        Ok(())
    } else {
        Err(CertifyError::Invalid("scalar self-check failed".into()))
    }
}

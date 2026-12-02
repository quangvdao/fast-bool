//! Float screen of the topology space. Nothing here accepts a parameter set.
//!
//! The model mirrors [`crate::certify`]: the same grid and comparison
//! variables, with `f64` masses. The search uses it to enumerate topologies
//! and to pick the candidates it then certifies exactly. For the Lean
//! constants (`K = 21/40`, `t = 3`) the model also adds the per-stage collapse
//! probability `2^-c_i` of `stage_collapse_le` to each group's failure; that
//! estimate is not certified anywhere.
//!
//! Search space (as in the Python screen): `g` in [`GROUPS`], terminal width
//! `z = ceil(160/g)`, depth `L` in `2..=16`, widths `(a, b, ..., b, z)`. The
//! lower-tail law is symmetric in the layer order and monotone in every
//! width, so for each `(g, L, b)` a binary search finds the narrowest feasible
//! first width `a_min`; the screen keeps `a` in `{a_min, a_min+1, a_min+2}`
//! and the uniform `a = b`, for `b` in `[floor(140/g), ceil(320/g)]` (for
//! `g >= 32` up to `8z`).
use crate::model::{Scalar, HONEST_BITS, SOUNDNESS_BITS};
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// Group counts searched.
pub const GROUPS: [u32; 16] = [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 20, 32, 40, 80, 160];
/// Largest depth searched.
pub const MAX_DEPTH: usize = 16;

/// The `f64` grid law of `Z_c`: the zero atom and the bin masses.
pub struct FloatLaw {
    /// Mass below the smallest grid point.
    pub zero: f64,
    /// Bin masses.
    pub masses: Vec<f64>,
}

/// The convolution of several laws, with its prefix sums.
#[derive(Clone)]
pub struct Partial {
    poly: Vec<f64>,
    cum: Vec<f64>,
}

impl Partial {
    fn new(poly: Vec<f64>) -> Self {
        let mut total = 0.0;
        let cum = poly
            .iter()
            .map(|m| {
                total += m;
                total
            })
            .collect();
        Self { poly, cum }
    }
}

/// The float model for one scalar.
pub struct FloatModel {
    /// The scalar constants.
    pub scalar: Scalar,
    /// Add the Lean collapse term `2^-c_i`.
    pub collapse: bool,
    laws: Mutex<HashMap<u32, Arc<FloatLaw>>>,
}

fn convolve(x: &[f64], y: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; x.len() + y.len() - 1];
    for (i, &a) in x.iter().enumerate() {
        if a == 0.0 {
            continue;
        }
        for (j, &b) in y.iter().enumerate() {
            out[i + j] += a * b;
        }
    }
    out
}

impl FloatModel {
    /// The model for a route: `paper` or `lean`.
    pub fn route(name: &str) -> Option<Self> {
        let (scalar, collapse) = match name {
            "paper" => (Scalar::PAPER, false),
            "lean" => (Scalar::LEAN, true),
            _ => return None,
        };
        Some(Self { scalar, collapse, laws: Mutex::new(HashMap::new()) })
    }

    fn f(x: (u64, u64)) -> f64 {
        x.0 as f64 / x.1 as f64
    }

    /// The grid law of `Z_c`.
    pub fn law(&self, width: u32) -> Arc<FloatLaw> {
        if let Some(l) = self.laws.lock().unwrap().get(&width) {
            return l.clone();
        }
        let s = &self.scalar;
        let (k, t, a, r) = (Self::f(s.k), Self::f(s.t), Self::f(s.a), Self::f(s.r));
        let logp = f64::from(width) * k.ln();
        let x = |j: i32| t * a * r.powi(j);
        let zero = (logp + x(0)).exp().min(1.0);
        let mut masses = Vec::new();
        let mut previous = zero;
        let mut j = 0;
        while previous < 1.0 {
            let current = (logp + x(j + 1)).exp();
            if current >= 1.0 {
                masses.push(1.0 - previous);
                break;
            }
            // exp(logp + x_j) expm1(x_{j+1} - x_j), without cancellation.
            masses.push((logp + x(j)).exp() * (x(j + 1) - x(j)).exp_m1());
            previous = current;
            j += 1;
            assert!(j < 4000);
        }
        let law = Arc::new(FloatLaw { zero, masses });
        self.laws.lock().unwrap().insert(width, law.clone());
        law
    }

    /// The convolution of the laws of `widths`.
    pub fn partial(&self, widths: &[u32]) -> Partial {
        let mut poly = vec![1.0];
        for &c in widths {
            poly = convolve(&poly, &self.law(c).masses);
        }
        Partial::new(poly)
    }

    /// `partial` with one more width.
    pub fn extend(&self, partial: &Partial, width: u32) -> Partial {
        Partial::new(convolve(&self.law(width).masses, &partial.poly))
    }

    /// Float estimate of the certificate's grid exponent, or `None` when even
    /// `rho -> 0` fails. `partial` must be the convolution of `widths[1..]`.
    pub fn grid_exponent(&self, widths: &[u32], groups: u32, partial: &Partial) -> Option<u32> {
        let log_survive: f64 = widths.iter().map(|&c| (-self.law(c).zero).ln_1p()).sum();
        let extra: f64 = if self.collapse { widths.iter().map(|&c| (-f64::from(c)).exp2()).sum() } else { 0.0 };
        let base = -log_survive.exp_m1() + extra;
        let target = (-f64::from(SOUNDNESS_BITS) / f64::from(groups)).exp2();
        if base > target {
            return None;
        }
        let budget = target - base;
        let first = self.law(widths[0]);
        let x = &first.masses;
        let cum = &partial.cum;
        let last = cum.len() - 1;
        let top = cum[last];
        let f = |t: usize| -> f64 {
            let mut acc = 0.0;
            for (i, &xi) in x.iter().enumerate().take(t + 1) {
                let j = t - i;
                acc += xi * if j <= last { cum[j] } else { top };
            }
            acc
        };
        let (mut lo, mut hi) = (0usize, x.len() + last);
        while lo < hi {
            let mid = (lo + hi) / 2;
            if f(mid) > budget {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        Some(lo as u32)
    }

    /// `log2 rho` for a depth and grid exponent.
    pub fn log2_rho(&self, depth: usize, exponent: u32) -> f64 {
        let s = &self.scalar;
        depth as f64 * Self::f(s.a).log2() + f64::from(exponent) * Self::f(s.r).log2()
    }
}

/// `log2` of the honest cap at the best moment order, and that order.
pub fn float_cap_log2(log_n: u32, widths: &[u32], groups: u32) -> (f64, u32) {
    let mut log_product = 0.0;
    let mut best = (f64::INFINITY, 0);
    for order in 1..=256u32 {
        let k = f64::from(order - 1);
        let mut step = 0.0;
        for &c in widths {
            step += (f64::from(c) + 2.0 * k).log2() - 1.0;
        }
        log_product += step;
        let v = f64::from(log_n) + (f64::from(groups).log2() + f64::from(HONEST_BITS) + log_product) / f64::from(order);
        if v < best.0 {
            best = (v, order);
        }
    }
    best
}

/// `[lo, hi]` of the middle widths searched for `g` groups.
pub fn width_range(g: u32) -> (u32, u32) {
    let z = 160u32.div_ceil(g);
    let hi = if g <= 20 { 320u32.div_ceil(g) } else { 320u32.div_ceil(g).max(8 * z) };
    ((140 / g).max(1), hi)
}

/// A screened topology: groups, widths, float grid exponent.
pub type Screened = (u32, Vec<u32>, u32);

/// Every topology the soundness screen keeps, in a deterministic order.
pub fn enumerate(model: &FloatModel) -> Vec<Screened> {
    let mut jobs: Vec<(u32, Option<u32>)> = Vec::new();
    for g in GROUPS {
        let (lo, hi) = width_range(g);
        jobs.push((g, None));
        for b in lo..=hi.max(160u32.div_ceil(g)) {
            jobs.push((g, Some(b)));
        }
    }
    let mut out: Vec<Screened> = jobs
        .par_iter()
        .flat_map_iter(|&(g, b)| enumerate_job(model, g, b))
        .collect();
    out.sort();
    out.dedup();
    out
}

fn enumerate_job(model: &FloatModel, g: u32, b: Option<u32>) -> Vec<Screened> {
    let z = 160u32.div_ceil(g);
    let (lo, hi) = width_range(g);
    let hi = hi.max(z);
    let mut out = Vec::new();
    let exponent = |a: u32, rest: &[u32], partial: &Partial| {
        let mut w = vec![a];
        w.extend_from_slice(rest);
        model.grid_exponent(&w, g, partial)
    };
    let search = |rest: &[u32], partial: &Partial| -> Option<u32> {
        exponent(hi, rest, partial)?;
        let (mut left, mut right) = (lo, hi);
        while left < right {
            let mid = (left + right) / 2;
            if exponent(mid, rest, partial).is_none() {
                left = mid + 1;
            } else {
                right = mid;
            }
        }
        Some(left)
    };
    let emit = |a: u32, rest: &[u32], partial: &Partial, out: &mut Vec<Screened>| {
        if let Some(e) = exponent(a, rest, partial) {
            let mut w = vec![a];
            w.extend_from_slice(rest);
            out.push((g, w, e));
        }
    };
    let zpart = model.partial(&[z]);
    match b {
        None => {
            if let Some(a_min) = search(&[z], &zpart) {
                for a in a_min..=hi.min(a_min + 2) {
                    emit(a, &[z], &zpart, &mut out);
                }
            }
        }
        Some(b) => {
            let mut partial = zpart;
            for depth in 3..=MAX_DEPTH {
                partial = model.extend(&partial, b);
                let mut rest = vec![b; depth - 2];
                rest.push(z);
                let Some(a_min) = search(&rest, &partial) else { continue };
                let mut keep: Vec<u32> = (a_min..=hi.min(a_min + 2)).collect();
                if b >= a_min && !keep.contains(&b) {
                    keep.push(b);
                }
                keep.sort_unstable();
                for a in keep {
                    emit(a, &rest, &partial, &mut out);
                }
            }
        }
    }
    out
}

/// The float exponent of an arbitrary topology.
pub fn exponent_of(model: &FloatModel, groups: u32, widths: &[u32]) -> Option<u32> {
    let partial = model.partial(&widths[1..]);
    model.grid_exponent(widths, groups, &partial)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn float_exponents_match_exact_reference_points() {
        let m = FloatModel::route("paper").unwrap();
        for (g, w, e) in [(4, vec![43, 43, 43, 43, 40], 1344), (1, vec![157, 160], 536), (2, vec![80, 80, 80], 802), (5, vec![35, 35, 32], 740)] {
            assert_eq!(exponent_of(&m, g, &w), Some(e), "{g} {w:?}");
        }
    }
}

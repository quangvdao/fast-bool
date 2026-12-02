//! Geometry costs, the per-stage no-overflow bound and the exact radix search.
//!
//! The source length is `n = 2^k` and the radices of a chain multiply to `n`,
//! so by unique factorization every radix is a power of two; this module works
//! with the exponents `e_i`, `d_i = 2^e_i`. The dynamic program follows
//! `fast-bool-paper/evidence/check_radix_optimization.py` (`dp_optimum`),
//! with the same tie-breaking (objective, then `S`, then the exponent vector
//! in lexicographic order), plus an upper bound on each exponent.
use crate::fraction::Fraction;
use num_bigint::BigUint;
use num_traits::{One, ToPrimitive};
use serde::{Deserialize, Serialize};

/// Costs of one geometry. All are minimized.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Costs {
    /// First-layer rows `g c_1`.
    #[serde(rename = "R1")]
    pub r1: u64,
    /// Public matrix entries `sum_i g c_{i-1} c_i d_i` (`c_0 = 1`).
    #[serde(rename = "V")]
    pub v: u128,
    /// Retained nonterminal prefix entries `sum_{i<L} g c_i n / D_i`.
    #[serde(rename = "S")]
    pub s: u128,
    /// Forward work after the first layer `sum_{i>=2} g c_{i-1} c_i n / D_{i-1}`.
    #[serde(rename = "W")]
    pub w: u128,
    /// Verifier extension-field products of the cheaper reverse contraction.
    #[serde(rename = "P")]
    pub p: u128,
}

/// The costs of radix exponents `exps` (summing to `log2 n`).
pub fn costs(groups: u32, widths: &[u32], exps: &[u32]) -> Costs {
    let g = u128::from(groups);
    let log_n: u32 = exps.iter().sum();
    let n = 1u128 << log_n;
    let (mut previous, mut consumed) = (1u128, 0u32);
    let (mut v, mut s, mut w) = (0u128, 0u128, 0u128);
    for (i, (&e, &c)) in exps.iter().zip(widths).enumerate() {
        let c = u128::from(c);
        if i > 0 {
            w += g * previous * c * (n >> consumed);
        }
        v += g * previous * c * (1u128 << e);
        consumed += e;
        if i + 1 < widths.len() {
            s += g * c * (n >> consumed);
        }
        previous = c;
    }
    Costs {
        r1: u64::from(groups) * u64::from(widths[0]),
        v,
        s,
        w,
        p: verifier_products(groups, widths, exps),
    }
}

/// Extension-field products of the cheaper reverse contraction per core.
pub fn verifier_products(groups: u32, widths: &[u32], exps: &[u32]) -> u128 {
    let g = u128::from(groups);
    let mut result = (1u128 << exps[0]) - 1;
    for i in 1..widths.len() {
        let d = 1u128 << exps[i];
        let prev = u128::from(widths[i - 1]);
        result += (g * prev * (d - 1)).min((d - 1) + g * prev * u128::from(widths[i]));
    }
    result
}

/// Thresholds `tau_0..tau_L` for the no-overflow check:
/// `tau_i = 2^(L-i) (2 isqrt(cap) + 1)`.
///
/// Each is at least the collapse threshold `2^(L-i) isqrt(cap) + 1` of the
/// Lean proof (`tau` in `ProjectionCertificates/FastBool/Params.lean` of
/// <https://github.com/quangvdao/projection-certificates>), so a schedule
/// that passes this check also meets the proof's fan-in condition.
pub fn lean_thresholds(cap: &BigUint, depth: usize) -> Vec<BigUint> {
    let m = cap.sqrt();
    let base = (m << 1u32) + 1u32;
    (0..=depth).map(|i| &base << (depth - i)).collect()
}

/// The largest exponent `e_i` at each stage with `c_{i-1} 2^e_i (tau_i - 1) <=
/// (q - 1)/2` (`c_0 = 1`, entries of absolute value at most 1), or `None`
/// when some stage fails even at radix 2. This is the hypothesis `hfan` of
/// `ctr_mul_eq_mul_ctr` in `MultiStage/Lemmas/NoOverflow.lean`.
pub fn overflow_exponent_bounds(q: &BigUint, cap: &BigUint, widths: &[u32]) -> Option<Vec<u32>> {
    let half: BigUint = (q - 1u32) >> 1u32;
    let tau = lean_thresholds(cap, widths.len());
    let mut bounds = Vec::with_capacity(widths.len());
    for i in 0..widths.len() {
        let previous = if i > 0 { widths[i - 1] } else { 1 };
        let unit = BigUint::from(previous) * (&tau[i] - 1u32);
        if (&unit << 1u32) > half {
            return None;
        }
        let e = (&half / &unit).bits() - 1;
        bounds.push(e as u32);
    }
    Some(bounds)
}

/// The smallest margin, in bits, of the no-overflow inequality over the
/// stages of a geometry (negative when it fails).
pub fn overflow_margin_bits(q: &BigUint, cap: &BigUint, widths: &[u32], exps: &[u32]) -> f64 {
    let half: BigUint = (q - 1u32) >> 1u32;
    let tau = lean_thresholds(cap, widths.len());
    let mut margin = f64::INFINITY;
    for (i, &e) in exps.iter().enumerate() {
        let previous = if i > 0 { widths[i - 1] } else { 1 };
        let lhs = (BigUint::from(previous) << e) * (&tau[i] - 1u32);
        let m = crate::fraction::log2_approx(&half) - crate::fraction::log2_approx(&lhs);
        margin = margin.min(m);
    }
    margin
}

/// Whether every stage of a geometry satisfies the no-overflow inequality.
pub fn no_overflow(q: &BigUint, cap: &BigUint, widths: &[u32], exps: &[u32]) -> Result<(), usize> {
    let half: BigUint = (q - 1u32) >> 1u32;
    let tau = lean_thresholds(cap, widths.len());
    for (i, &e) in exps.iter().enumerate() {
        let previous = if i > 0 { widths[i - 1] } else { 1 };
        if (BigUint::from(previous) << e) * (&tau[i] - 1u32) > half {
            return Err(i);
        }
    }
    Ok(())
}

/// Result of [`optimize`]: the objective `den V + num S` for `theta = num/den`,
/// `S`, and the exponents.
pub type Optimum = (u128, u128, Vec<u32>);

/// Minimize `V + theta S` over exponent vectors with `e_i >= 1`,
/// `sum e_i = log_n` and `e_i <= max_exponents[i]`.
///
/// Returns `None` when no vector satisfies the bounds.
pub fn optimize(
    log_n: u32,
    groups: u32,
    widths: &[u32],
    theta: &Fraction,
    max_exponents: Option<&[u32]>,
) -> Option<Optimum> {
    let num = theta.numer().to_u128().expect("theta numerator");
    let den = theta.denom().to_u128().expect("theta denominator");
    let depth = widths.len();
    let k = log_n as usize;
    if depth == 0 || depth > k {
        return None;
    }
    let caps: Vec<usize> = match max_exponents {
        Some(b) => b.iter().map(|&x| x as usize).collect(),
        None => vec![k; depth],
    };
    let n = 1u128 << log_n;
    let g = u128::from(groups);
    // best[u] = optimum for layers i.. given u bits consumed.
    let mut best: Vec<Option<Optimum>> = vec![None; k + 1];
    best[k] = Some((0, 0, Vec::new()));
    for i in (0..depth).rev() {
        let previous = if i > 0 { u128::from(widths[i - 1]) } else { 1 };
        let public_unit = den * g * previous * u128::from(widths[i]);
        let retained_unit = if i + 1 < depth { g * u128::from(widths[i]) } else { 0 };
        let after = depth - i - 1;
        let mut new: Vec<Option<Optimum>> = vec![None; k + 1];
        for used in i..(k - after) {
            let top = caps[i].min(k - used - after);
            let mut choice: Option<Optimum> = None;
            for e in 1..=top {
                let Some(rest) = &best[used + e] else { continue };
                let s = retained_unit * (n >> (used + e));
                let objective = public_unit * (1u128 << e) + num * s + rest.0;
                let total_s = s + rest.1;
                let better = match &choice {
                    None => true,
                    Some(c) => (objective, total_s)
                        .cmp(&(c.0, c.1))
                        .then_with(|| {
                            std::iter::once(e as u32)
                                .chain(rest.2.iter().copied())
                                .cmp(c.2.iter().copied())
                        })
                        .is_lt(),
                };
                if better {
                    let mut exps = Vec::with_capacity(rest.2.len() + 1);
                    exps.push(e as u32);
                    exps.extend_from_slice(&rest.2);
                    choice = Some((objective, total_s, exps));
                }
            }
            new[used] = choice;
        }
        best = new;
    }
    best[0].take()
}

/// The weights `theta` the search uses: `0, 1/16, 1/4, 1, 4, 16, 1024`.
pub fn default_thetas() -> Vec<Fraction> {
    [(0, 1), (1, 16), (1, 4), (1, 1), (4, 1), (16, 1), (1024, 1)]
        .iter()
        .map(|&(a, b)| Fraction::small(a, b))
        .collect()
}

/// `1`.
pub fn theta_one() -> Fraction {
    Fraction::integer(BigUint::one())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn brute(m: u32, groups: u32, widths: &[u32], theta: &Fraction, bounds: Option<&[u32]>) -> Option<Optimum> {
        let num = theta.numer().to_u128().unwrap();
        let den = theta.denom().to_u128().unwrap();
        let mut best: Option<Optimum> = None;
        let l = widths.len();
        let mut stack = vec![(Vec::<u32>::new(), 0u32)];
        while let Some((prefix, used)) = stack.pop() {
            if prefix.len() == l {
                if used != m {
                    continue;
                }
                let c = costs(groups, widths, &prefix);
                let key = (den * c.v + num * c.s, c.s, prefix.clone());
                if best.as_ref().is_none_or(|b| key < *b) {
                    best = Some(key);
                }
                continue;
            }
            for e in 1..=m.saturating_sub(used) {
                if bounds.is_some_and(|b| e > b[prefix.len()]) {
                    continue;
                }
                let mut p = prefix.clone();
                p.push(e);
                stack.push((p, used + e));
            }
        }
        best
    }

    #[test]
    fn dp_matches_original_examples() {
        let o = |t: u64| optimize(27, 5, &[40, 40, 32], &Fraction::small(t, 1), None).unwrap().2;
        assert_eq!(o(0), vec![13, 7, 7]);
        assert_eq!(o(1), vec![14, 6, 7]);
        assert_eq!(o(4), vec![15, 6, 6]);
        assert_eq!(verifier_products(5, &[35, 35, 32], &[13, 7, 7]), 20170);
    }

    #[test]
    fn dp_matches_enumeration_with_bounds() {
        for m in 4..=10u32 {
            for widths in [&[2u32, 3][..], &[4, 2, 3], &[1, 3, 2, 4]] {
                for theta in [Fraction::small(0, 1), Fraction::small(1, 4), Fraction::small(1, 1), Fraction::small(11, 1)] {
                    let l = widths.len();
                    let mut b2 = vec![m; l];
                    b2[0] = 2;
                    let mut b3 = vec![m; l];
                    b3[0] = m - 1;
                    b3[1] = 1;
                    for bounds in [None, Some(vec![m; l]), Some(b2.clone()), Some(b3.clone())] {
                        let got = optimize(m, 3, widths, &theta, bounds.as_deref());
                        let want = brute(m, 3, widths, &theta, bounds.as_deref());
                        assert_eq!(got, want, "m={m} widths={widths:?} theta={theta} bounds={bounds:?}");
                    }
                }
            }
        }
    }
}

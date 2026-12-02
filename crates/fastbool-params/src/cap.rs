//! The honest-abort cap.
//!
//! An honest prover's group energy exceeds `C` with probability at most
//! `2^-40` when `g 2^40 n^p prod_i (c_i/2)_p <= C^p` for some moment order
//! `p` (rising factorial `(x)_p = x (x+1) ... (x+p-1)`). This follows
//! `joint_energy_cap` in `fast-bool-paper/experiments/optimizer/parameters.py`:
//! doubles rank the orders `1..=256`, the three best are evaluated exactly,
//! and the smallest integer cap wins. A ranking mistake could only lose
//! optimality, never soundness, and the ranking uses the same libm `log2` and
//! summation order as Python, so both pick the same order.
use num_bigint::BigUint;
use num_traits::One;

/// An exact honest-abort cap.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Cap {
    /// The smallest integer cap at the chosen order.
    pub cap: BigUint,
    /// The moment order `p`.
    pub order: u32,
    /// `prod_i prod_{k<p} (c_i + 2k)`.
    pub moment_numerator: BigUint,
    /// `2^(L p)`, so that `prod_i (c_i/2)_p = numerator / denominator`.
    pub moment_denominator: BigUint,
}

/// `prod_i prod_{k<order} (c_i + 2k)`.
pub fn moment_numerator(widths: &[u32], order: u32) -> BigUint {
    let mut product = BigUint::one();
    for &c in widths {
        for k in 0..order {
            product *= u64::from(c) + 2 * u64::from(k);
        }
    }
    product
}

/// Whether `g 2^honest_bits n^p prod (c_i/2)_p <= cap^p` holds exactly.
pub fn honest_bound_holds(log_n: u32, widths: &[u32], groups: u32, honest_bits: u32, order: u32, cap: &BigUint) -> bool {
    let lhs = (BigUint::from(groups) * moment_numerator(widths, order))
        << (u64::from(honest_bits) + u64::from(log_n) * u64::from(order));
    let rhs = cap.pow(order) << (widths.len() as u64 * u64::from(order));
    lhs <= rhs
}

/// Smallest integer `x` with `denominator x^order >= numerator`.
fn ceil_rational_root(numerator: &BigUint, denominator: &BigUint, order: u32) -> BigUint {
    let v = (numerator + denominator - 1u32) / denominator;
    let r = v.nth_root(order);
    if r.pow(order) < v {
        r + 1u32
    } else {
        r
    }
}

/// The honest cap for `n = 2^log_n`.
pub fn joint_energy_cap(log_n: u32, widths: &[u32], groups: u32, honest_bits: u32, max_order: u32) -> Cap {
    let mut log_product = 0.0f64;
    let mut approximate = Vec::with_capacity(max_order as usize);
    for order in 1..=max_order {
        let k = f64::from(order - 1);
        let mut step = 0.0f64;
        for &c in widths {
            step += (f64::from(c) + 2.0 * k).log2() - 1.0;
        }
        log_product += step;
        let log_cap =
            f64::from(log_n) + ((f64::from(groups)).log2() + f64::from(honest_bits) + log_product) / f64::from(order);
        approximate.push((log_cap, order));
    }
    approximate.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap().then(a.1.cmp(&b.1)));
    let mut best: Option<Cap> = None;
    for &(_, order) in approximate.iter().take(3) {
        let product = moment_numerator(widths, order);
        let numerator = (BigUint::from(groups) * &product)
            << (u64::from(honest_bits) + u64::from(log_n) * u64::from(order));
        let denominator = BigUint::one() << (widths.len() as u64 * u64::from(order));
        let cap = ceil_rational_root(&numerator, &denominator, order);
        debug_assert!(&denominator * cap.pow(order) >= numerator);
        if best.as_ref().is_none_or(|b| cap < b.cap) {
            best = Some(Cap { cap, order, moment_numerator: product, moment_denominator: denominator });
        }
    }
    best.expect("max_order >= 1")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paper_cap() {
        let c = joint_energy_cap(27, &[43, 43, 43, 43, 40], 4, 40, 256);
        assert_eq!(c.cap, BigUint::from(14_309_027_038_767_932u64));
        assert_eq!(c.order, 20);
        assert!(honest_bound_holds(27, &[43, 43, 43, 43, 40], 4, 40, 20, &c.cap));
        assert!(!honest_bound_holds(27, &[43, 43, 43, 43, 40], 4, 40, 20, &(&c.cap - 1u32)));
    }
}

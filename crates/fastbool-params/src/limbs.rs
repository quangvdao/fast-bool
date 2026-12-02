//! Fixed-width little-endian `u64` limb vectors for the certificate's exact
//! convolutions.
//!
//! Every coefficient of a [`LimbPoly`] occupies `width` limbs. The caller picks
//! `width` from an a-priori bound on every coefficient and every partial sum
//! (all values are nonnegative masses whose total is known), so no operation
//! here can overflow; debug builds assert it.
use num_bigint::BigUint;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// A polynomial with nonnegative multi-limb coefficients.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct LimbPoly {
    pub width: usize,
    pub data: Vec<u64>,
}

impl LimbPoly {
    pub fn len(&self) -> usize {
        self.data.len() / self.width
    }

    pub fn coeff(&self, i: usize) -> &[u64] {
        &self.data[i * self.width..(i + 1) * self.width]
    }

    /// Pack big integers, each of which must fit in `width` limbs.
    pub fn from_biguints(values: &[BigUint], width: usize) -> Self {
        let mut data = vec![0u64; values.len() * width];
        for (chunk, v) in data.chunks_mut(width).zip(values) {
            let digits: Vec<u64> = v.iter_u64_digits().collect();
            assert!(digits.len() <= width, "value does not fit the limb width");
            chunk[..digits.len()].copy_from_slice(&digits);
        }
        Self { width, data }
    }

    /// The polynomial `1`.
    pub fn one() -> Self {
        Self { width: 1, data: vec![1] }
    }

    /// Prefix sums `cum[i] = sum_{j <= i} self[j]`. The caller guarantees the
    /// total fits in `width` limbs.
    pub fn prefix_sums(&self) -> Self {
        let mut data = self.data.clone();
        let w = self.width;
        for i in 1..self.len() {
            let (done, rest) = data.split_at_mut(i * w);
            add_into(&mut rest[..w], &done[(i - 1) * w..]);
        }
        Self { width: w, data }
    }
}

/// Drop high zero limbs.
pub(crate) fn significant(x: &[u64]) -> &[u64] {
    let mut n = x.len();
    while n > 0 && x[n - 1] == 0 {
        n -= 1;
    }
    &x[..n]
}

/// `out += a`.
pub(crate) fn add_into(out: &mut [u64], a: &[u64]) {
    let a = significant(a);
    let mut carry = 0u128;
    for (k, o) in out.iter_mut().enumerate() {
        if k >= a.len() && carry == 0 {
            break;
        }
        let t = *o as u128 + if k < a.len() { a[k] as u128 } else { 0 } + carry;
        *o = t as u64;
        carry = t >> 64;
    }
    debug_assert_eq!(carry, 0, "limb overflow in add");
}

/// `out += a * b` (schoolbook).
pub(crate) fn mac(out: &mut [u64], a: &[u64], b: &[u64]) {
    let a = significant(a);
    let b = significant(b);
    for (i, &ai) in a.iter().enumerate() {
        if ai == 0 {
            continue;
        }
        let mut carry = 0u128;
        let mut k = i;
        for &bj in b {
            debug_assert!(k < out.len() || (ai as u128) * (bj as u128) + carry == 0);
            if k >= out.len() {
                break;
            }
            let t = out[k] as u128 + (ai as u128) * (bj as u128) + carry;
            out[k] = t as u64;
            carry = t >> 64;
            k += 1;
        }
        while carry != 0 {
            debug_assert!(k < out.len(), "limb overflow in mac");
            let t = out[k] as u128 + carry;
            out[k] = t as u64;
            carry = t >> 64;
            k += 1;
        }
    }
}

pub(crate) fn to_biguint(x: &[u64]) -> BigUint {
    let mut bytes = Vec::with_capacity(8 * x.len());
    for limb in x {
        bytes.extend_from_slice(&limb.to_le_bytes());
    }
    BigUint::from_bytes_le(&bytes)
}

/// Exact product of two polynomials. `width` must bound every output
/// coefficient.
pub(crate) fn convolve(a: &LimbPoly, b: &LimbPoly, width: usize) -> LimbPoly {
    let la = a.len();
    let lb = b.len();
    let length = la + lb - 1;
    let mut data = vec![0u64; length * width];
    let fill = |(t, out): (usize, &mut [u64])| {
        let lo = t.saturating_sub(lb - 1);
        let hi = t.min(la - 1);
        for i in lo..=hi {
            mac(out, a.coeff(i), b.coeff(t - i));
        }
    };
    #[cfg(feature = "parallel")]
    data.par_chunks_mut(width).enumerate().for_each(fill);
    #[cfg(not(feature = "parallel"))]
    data.chunks_mut(width).enumerate().for_each(fill);
    LimbPoly { width, data }
}

/// `sum_{i < e} (a * b)[i]` from `a` and the prefix sums `cum_b` of `b`:
/// `sum_{i <= e-1} a[i] * cum_b[min(e-1-i, len_b-1)]`.
pub(crate) fn prefix_of_product(a: &LimbPoly, cum_b: &LimbPoly, e: usize, width: usize) -> BigUint {
    if e == 0 {
        return BigUint::default();
    }
    let lb = cum_b.len();
    let top = (e - 1).min(a.len() - 1);
    let term = |i: usize| cum_b.coeff((e - 1 - i).min(lb - 1));
    #[cfg(feature = "parallel")]
    let acc = (0..=top)
        .into_par_iter()
        .fold(
            || vec![0u64; width],
            |mut acc, i| {
                mac(&mut acc, a.coeff(i), term(i));
                acc
            },
        )
        .reduce(
            || vec![0u64; width],
            |mut x, y| {
                add_into(&mut x, &y);
                x
            },
        );
    #[cfg(not(feature = "parallel"))]
    let acc = {
        let mut acc = vec![0u64; width];
        for i in 0..=top {
            mac(&mut acc, a.coeff(i), term(i));
        }
        acc
    };
    to_biguint(&acc)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn poly(values: &[u128], width: usize) -> LimbPoly {
        let v: Vec<BigUint> = values.iter().map(|&x| BigUint::from(x)).collect();
        LimbPoly::from_biguints(&v, width)
    }

    #[test]
    fn convolution_and_prefixes_match_bigint() {
        let big = u64::MAX as u128;
        let a = poly(&[big, 3, big * 7, 0, 5], 3);
        let b = poly(&[big, big, 2], 3);
        let c = convolve(&a, &b, 5);
        let av = [big, 3, big * 7, 0, 5];
        let bv = [big, big, 2];
        for t in 0..c.len() {
            let mut want = BigUint::default();
            for i in 0..av.len() {
                if t >= i && t - i < bv.len() {
                    want += BigUint::from(av[i]) * BigUint::from(bv[t - i]);
                }
            }
            assert_eq!(to_biguint(c.coeff(t)), want);
        }
        let cum = b.prefix_sums();
        for e in 0..=c.len() {
            let want: BigUint = (0..e.min(c.len())).map(|t| to_biguint(c.coeff(t))).sum();
            assert_eq!(prefix_of_product(&a, &cum, e, 6), want, "e = {e}");
        }
    }
}

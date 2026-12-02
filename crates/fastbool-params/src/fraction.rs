//! Nonnegative exact rationals over [`BigUint`], serialized as `"num/den"`.
//!
//! The string form matches Python's `fractions.Fraction`: always reduced,
//! and a plain integer when the denominator is 1.
use num_bigint::BigUint;
use num_integer::Integer;
use num_traits::{One, Zero};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::cmp::Ordering;
use std::fmt;
use std::str::FromStr;

/// A reduced nonnegative fraction `num / den` with `den > 0`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Fraction {
    num: BigUint,
    den: BigUint,
}

impl Fraction {
    /// `num / den`, reduced. Panics if `den` is zero.
    pub fn new(num: BigUint, den: BigUint) -> Self {
        assert!(!den.is_zero(), "zero denominator");
        let g = num.gcd(&den);
        if g.is_one() || g.is_zero() {
            Self { num, den }
        } else {
            Self { num: num / &g, den: den / g }
        }
    }

    /// `num / den` for small integers.
    pub fn small(num: u64, den: u64) -> Self {
        Self::new(BigUint::from(num), BigUint::from(den))
    }

    /// The integer `n`.
    pub fn integer(n: BigUint) -> Self {
        Self { num: n, den: BigUint::one() }
    }

    /// Reduced numerator.
    pub fn numer(&self) -> &BigUint {
        &self.num
    }

    /// Reduced denominator.
    pub fn denom(&self) -> &BigUint {
        &self.den
    }

    /// `self^e`.
    pub fn pow(&self, e: u32) -> Self {
        Self { num: self.num.pow(e), den: self.den.pow(e) }
    }

    /// `self * other`.
    pub fn mul(&self, other: &Self) -> Self {
        Self::new(&self.num * &other.num, &self.den * &other.den)
    }

    /// `self / other`. Panics if `other` is zero.
    pub fn div(&self, other: &Self) -> Self {
        Self::new(&self.num * &other.den, &self.den * &other.num)
    }

    /// An `f64` approximation of `log2(self)`, for display only.
    pub fn log2_approx(&self) -> f64 {
        log2_approx(&self.num) - log2_approx(&self.den)
    }
}

/// An `f64` approximation of `log2(x)` for `x > 0`, for display only.
pub fn log2_approx(x: &BigUint) -> f64 {
    let bits = x.bits();
    if bits <= 64 {
        return (x.iter_u64_digits().next().unwrap_or(0) as f64).log2();
    }
    let shift = bits - 64;
    let top = (x >> shift).iter_u64_digits().next().unwrap_or(0) as f64;
    top.log2() + shift as f64
}

impl PartialOrd for Fraction {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Fraction {
    fn cmp(&self, other: &Self) -> Ordering {
        (&self.num * &other.den).cmp(&(&other.num * &self.den))
    }
}

impl fmt::Display for Fraction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.den.is_one() {
            write!(f, "{}", self.num)
        } else {
            write!(f, "{}/{}", self.num, self.den)
        }
    }
}

impl FromStr for Fraction {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let parse = |t: &str| BigUint::from_str(t.trim()).map_err(|e| format!("{t}: {e}"));
        match s.split_once('/') {
            Some((n, d)) => {
                let d = parse(d)?;
                if d.is_zero() {
                    return Err("zero denominator".into());
                }
                Ok(Self::new(parse(n)?, d))
            }
            None => Ok(Self::integer(parse(s)?)),
        }
    }
}

impl Serialize for Fraction {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(&self.to_string())
    }
}

impl<'de> Deserialize<'de> for Fraction {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let s = String::deserialize(d)?;
        s.parse().map_err(serde::de::Error::custom)
    }
}

/// Serde helpers that write a [`BigUint`] as a decimal string.
pub mod decimal {
    use num_bigint::BigUint;
    use serde::{Deserialize, Deserializer, Serializer};
    use std::str::FromStr;

    /// Serialize as a decimal string.
    pub fn serialize<S: Serializer>(x: &BigUint, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(&x.to_string())
    }

    /// Deserialize from a decimal string.
    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<BigUint, D::Error> {
        let s = String::deserialize(d)?;
        BigUint::from_str(&s).map_err(serde::de::Error::custom)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn display_matches_python() {
        assert_eq!(Fraction::small(681, 1250).to_string(), "681/1250");
        assert_eq!(Fraction::small(10, 4).to_string(), "5/2");
        assert_eq!(Fraction::small(8, 4).to_string(), "2");
        assert_eq!("6/4".parse::<Fraction>().unwrap(), Fraction::small(3, 2));
        assert!(Fraction::small(1, 3) < Fraction::small(1, 2));
    }

    #[test]
    fn log2() {
        let x = BigUint::from(1u32) << 200u32;
        assert!((log2_approx(&x) - 200.0).abs() < 1e-12);
        assert!((Fraction::small(1, 8).log2_approx() + 3.0).abs() < 1e-12);
    }
}

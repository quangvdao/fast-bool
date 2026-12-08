//! Topologies, scalar constants, primes and the canonical JSON hash.
use crate::fraction::Fraction;
use num_bigint::BigUint;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::fmt::Write as _;

/// The only terminal rule: reveal every final coordinate and accept each group
/// whose centered integer squared norm is at most the cap.
pub const TERMINAL_RULE: &str = "per-group-integer-cap";

/// Soundness target of the projection: failure probability at most `2^-136`.
pub const SOUNDNESS_BITS: u32 = 136;

/// An honest prover aborts with probability at most `2^-40`.
pub const HONEST_BITS: u32 = 40;

/// `2^64 - 59`.
pub fn p64() -> BigUint {
    (BigUint::from(1u32) << 64u32) - 59u32
}

/// `2^128 - 1780711455`.
pub fn p128() -> BigUint {
    (BigUint::from(1u32) << 128u32) - 1_780_711_455u64
}

/// The named primes as `(name, q)`.
pub fn primes() -> [(&'static str, BigUint); 2] {
    [("p64", p64()), ("p128", p128())]
}

/// Parse `p64`, `p128` or a decimal modulus.
pub fn parse_prime(s: &str) -> Result<BigUint, String> {
    match s {
        "p64" => Ok(p64()),
        "p128" => Ok(p128()),
        _ => s.parse().map_err(|e| format!("bad prime {s}: {e}")),
    }
}

/// A projection topology: `groups` independent chains of cores with the
/// given output widths, first core first.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Topology {
    /// Independent groups `g`.
    pub groups: u32,
    /// Output width `c_i` of each core.
    pub widths: Vec<u32>,
    /// Always [`TERMINAL_RULE`].
    #[serde(default = "default_rule")]
    pub terminal_rule: String,
}

fn default_rule() -> String {
    TERMINAL_RULE.to_string()
}

impl Topology {
    /// A topology with the standard terminal rule.
    pub fn new(groups: u32, widths: &[u32]) -> Self {
        Self { groups, widths: widths.to_vec(), terminal_rule: default_rule() }
    }

    /// Number of cores `L`.
    pub fn depth(&self) -> usize {
        self.widths.len()
    }

    /// First-layer rows `R1 = g c_1`.
    pub fn first_layer_rows(&self) -> u64 {
        u64::from(self.groups) * u64::from(self.widths[0])
    }

    /// Short label such as `4x(43^4,40)`.
    pub fn label(&self) -> String {
        let mut parts = Vec::new();
        let mut i = 0;
        while i < self.widths.len() {
            let mut j = i;
            while j < self.widths.len() && self.widths[j] == self.widths[i] {
                j += 1;
            }
            parts.push(if j - i > 1 {
                format!("{}^{}", self.widths[i], j - i)
            } else {
                self.widths[i].to_string()
            });
            i = j;
        }
        format!("{}x({})", self.groups, parts.join(","))
    }
}

/// The scalar estimate `Pr[E' <= z Q] <= K^c exp(t z)` and the certificate grid.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Scalar {
    /// `paper` or `lean`.
    pub name: &'static str,
    /// `K`.
    pub k: (u64, u64),
    /// `t`.
    pub t: (u64, u64),
    /// Smallest grid point `a`.
    pub a: (u64, u64),
    /// Grid ratio `r`.
    pub r: (u64, u64),
    /// Fractional bits of the certificate masses.
    pub mass_bits: u32,
    /// Fractional bits of the exp table.
    pub work_bits: u32,
    /// Taylor degree of the exp upper bounds.
    pub degree: u32,
    /// Upper bound on `-log(K)/t`.
    pub b_upper: (u64, u64),
}

impl Scalar {
    /// The clipped-energy scalar constants (`K = 681/1250`, `t = 25123/10000`)
    /// from the earlier certificate used to generate the shipped `params/` files.
    /// The published paper (Section 3) and Lean development certify the same
    /// schedules and caps using [`Scalar::LEAN`] (`K = 21/40`, `t = 3`) with a
    /// collapse term and the per-stage no-overflow bound.
    pub const PAPER: Scalar = Scalar {
        name: "paper",
        k: (681, 1250),
        t: (25123, 10000),
        a: (1, 1024),
        r: (33, 32),
        mass_bits: 192,
        work_bits: 160,
        degree: 128,
        b_upper: (121, 500),
    };

    /// The Lean development's constants `K = 21/40`, `t = 3`. Used only by
    /// the float screen; nothing certifies them here.
    pub const LEAN: Scalar = Scalar {
        name: "lean",
        k: (21, 40),
        t: (3, 1),
        a: (1, 1024),
        r: (33, 32),
        mass_bits: 192,
        work_bits: 160,
        degree: 128,
        b_upper: (43, 200),
    };

    /// `K` as a fraction.
    pub fn k_frac(&self) -> Fraction {
        Fraction::small(self.k.0, self.k.1)
    }

    /// `b_upper` as a fraction.
    pub fn b_upper_frac(&self) -> Fraction {
        Fraction::small(self.b_upper.0, self.b_upper.1)
    }

    /// The grid point `rho = a^depth r^exponent`.
    pub fn rho(&self, depth: usize, exponent: u32) -> Fraction {
        Fraction::small(self.a.0, self.a.1)
            .pow(depth as u32)
            .mul(&Fraction::small(self.r.0, self.r.1).pow(exponent))
    }

    /// The JSON record, identical to the Python tool's `Scalar.as_json`.
    pub fn record(&self) -> Value {
        let f = |x: (u64, u64)| Fraction::small(x.0, x.1).to_string();
        serde_json::json!({
            "name": self.name,
            "K": f(self.k),
            "t": f(self.t),
            "grid_min": f(self.a),
            "grid_ratio": f(self.r),
            "mass_bits": self.mass_bits,
            "exp_work_bits": self.work_bits,
            "exp_taylor_degree": self.degree,
            "comparison_support_factor_upper": f(self.b_upper),
        })
    }

    /// Recognize a stored record.
    pub fn from_record(v: &Value) -> Option<Scalar> {
        [Scalar::PAPER, Scalar::LEAN].into_iter().find(|s| &s.record() == v)
    }
}

/// Python's `json.dumps(obj, sort_keys=True, separators=(",", ":"))` for the
/// JSON this crate hashes (ASCII strings, integers, booleans, arrays, objects).
pub fn canonical_json(v: &Value) -> String {
    let mut out = String::new();
    write_canonical(v, &mut out);
    out
}

fn write_canonical(v: &Value, out: &mut String) {
    match v {
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            out.push('{');
            for (i, k) in keys.into_iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_canonical(&Value::String(k.clone()), out);
                out.push(':');
                write_canonical(&map[k], out);
            }
            out.push('}');
        }
        Value::Array(items) => {
            out.push('[');
            for (i, x) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_canonical(x, out);
            }
            out.push(']');
        }
        Value::String(s) => {
            out.push('"');
            for ch in s.chars() {
                match ch {
                    '"' => out.push_str("\\\""),
                    '\\' => out.push_str("\\\\"),
                    '\n' => out.push_str("\\n"),
                    '\r' => out.push_str("\\r"),
                    '\t' => out.push_str("\\t"),
                    c if (c as u32) < 0x20 || (c as u32) > 0x7e => {
                        let mut buf = [0u16; 2];
                        for unit in c.encode_utf16(&mut buf) {
                            let _ = write!(out, "\\u{:04x}", unit);
                        }
                    }
                    c => out.push(c),
                }
            }
            out.push('"');
        }
        other => out.push_str(&other.to_string()),
    }
}

/// The first 20 hex digits of the sha256 of the canonical JSON.
pub fn short_hash(v: &Value) -> String {
    let digest = Sha256::digest(canonical_json(v).as_bytes());
    hex(&digest)[..20].to_string()
}

/// Lowercase hex.
pub fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn labels_and_primes() {
        assert_eq!(Topology::new(4, &[43, 43, 43, 43, 40]).label(), "4x(43^4,40)");
        assert_eq!(p64().to_string(), "18446744073709551557");
        assert_eq!(p128().bits(), 128);
    }

    #[test]
    fn canonical_json_sorts_keys() {
        let v = serde_json::json!({"b": [1, "x"], "a": {"d": true, "c": "1/2"}});
        assert_eq!(canonical_json(&v), r#"{"a":{"c":"1/2","d":true},"b":[1,"x"]}"#);
    }
}

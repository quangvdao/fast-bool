//! The `params/<prime>/n<k>.json` files.
//!
//! A file holds one selected parameter set for one `(q, n)` with its full
//! certificate, the exact Pareto frontier of the certified pool, and a
//! provenance block. [`ParamsFile::load`] parses a file, rechecks every
//! inequality of the selected set with exact integers, and returns the
//! sha256 of the file's bytes for transcript binding.
use crate::certify::Certificate;
use crate::fraction::{decimal, Fraction};
use crate::model::Topology;
use crate::radix::Costs;
use crate::size::Parameters;
use num_bigint::BigUint;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

/// Schema tag of a params file.
pub const PARAMS_SCHEMA: &str = "fastbool-params/2";

/// The selected parameter set and its certificate.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Selected {
    /// Why this point was selected.
    pub why: String,
    /// The sized parameters.
    pub parameters: Parameters,
    /// The topology's certificate.
    pub certificate: Certificate,
}

/// One point of an exact frontier.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FrontierRow {
    /// Short topology label.
    pub label: String,
    /// The topology.
    pub topology: Topology,
    /// Its certificate hash.
    pub certificate_hash: String,
    /// `rho` as `(a)^L*(r)^e`.
    pub rho_expression: String,
    /// Radix exponents.
    pub radix_exponents: Vec<u32>,
    /// Weights `theta` whose optimum this geometry is.
    pub thetas: Vec<Fraction>,
    /// Costs.
    pub costs: Costs,
    /// Per-group cap.
    #[serde(with = "decimal")]
    pub cap_per_group: BigUint,
    /// `Q0`.
    pub source_threshold: Fraction,
    /// `log2 Q0`, for display.
    pub source_threshold_log2_approx: f64,
    /// Smallest no-overflow margin in bits, for display.
    pub overflow_margin_bits: f64,
}

/// A params file.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ParamsFile {
    /// [`PARAMS_SCHEMA`].
    pub schema: String,
    /// `p64`, `p128` or `custom`.
    pub prime: String,
    /// The modulus.
    #[serde(with = "decimal")]
    pub q: BigUint,
    /// `n = 2^log_n`.
    pub log_n: u32,
    /// The selected set.
    pub selected: Selected,
    /// The axes of the frontier.
    pub frontier_axes: Vec<String>,
    /// The exact Pareto frontier of the certified pool (no-overflow enforced).
    pub frontier: Vec<FrontierRow>,
    /// Pool statistics.
    #[serde(default)]
    pub pool: Value,
    /// Tool, commit, inputs.
    #[serde(default)]
    pub provenance: Value,
}

impl ParamsFile {
    /// Parse, recheck and hash a params file.
    pub fn load(bytes: &[u8]) -> Result<(ParamsFile, [u8; 32]), String> {
        let file: ParamsFile = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
        file.check()?;
        Ok((file, Sha256::digest(bytes).into()))
    }

    /// Recheck the selected set (every sizing inequality with exact integers),
    /// its certificate's stored inequalities, and that they belong together.
    pub fn check(&self) -> Result<(), String> {
        if self.schema != PARAMS_SCHEMA {
            return Err(format!("unknown schema {}", self.schema));
        }
        let p = &self.selected.parameters;
        let c = &self.selected.certificate;
        if p.q != self.q || p.log_n != self.log_n {
            return Err("selected parameters are for another (q, n)".into());
        }
        c.check().map_err(|e| e.to_string())?;
        if p.certificate_hash != c.hash
            || p.topology != c.topology
            || p.rho != c.rho
            || p.rho_grid_exponent != c.rho_grid_exponent
            || p.projection_bits != c.projection_bits
        {
            return Err("selected parameters do not match the certificate".into());
        }
        p.check().map_err(|e| e.to_string())
    }
}

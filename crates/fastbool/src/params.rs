//! Public parameters: projection geometry, norm cap and the constants of the
//! soundness certificate.
//!
//! Parameters come from the `fastbool-params` crate in one of three ways:
//!
//! - [`Parameters::from_json`] loads a `params/<prime>/n<k>.json` file, rechecks
//!   its certificate and every sizing inequality exactly, and keeps the file's
//!   SHA-256 for the transcript ([`Parameters::file_hash`]);
//! - [`Parameters::sized`] sizes a certificate for `F` and `n` at runtime;
//! - [`Parameters::balanced`] builds the balanced 160-output family from a
//!   precomputed table, which `fastbool-params` reproduces exactly for
//!   `log_n` in `20..=34`.
//!
//! [`Parameters::validate`] rechecks, with exact integers, every inequality
//! that involves `n`, the cap or the modulus, including the per-stage
//! no-overflow bound. The certificate's lower-tail bound is recomputed and
//! verified where the certificate is loaded
//! (`fastbool_params::Certificate::recompute_matches`), so the fields are
//! private: every `Parameters` comes from one of the three constructors
//! above, and a host cannot pair a certified topology with an uncertified
//! `rho_grid_exponent`:
//!
//! ```compile_fail
//! let mut p = fastbool::Parameters::balanced(20).unwrap();
//! p.certificate.rho_grid_exponent = 10_000;
//! ```
use crate::Error;
use fastbool_field::PrimeField;
use num_bigint::BigUint;

/// The AES sampler version, bound into every core's domain.
pub const SAMPLER_VERSION: &str = "packed-ternary4-aes128ctr-v1";

/// Groups of the balanced family.
pub const BALANCED_GROUPS: usize = 4;
/// Core output widths of the balanced family.
pub const BALANCED_WIDTHS: [usize; 5] = [43, 43, 43, 43, 40];
/// Smallest and largest `log_n` with a balanced row.
pub const BALANCED_LOG_N: std::ops::RangeInclusive<usize> = 8..=34;

/// `(log_n, cap per group, radix exponents)` for `log_n` in `20..=34`.
/// `fastbool-params` regenerates this table exactly, and a test checks that.
/// Smaller inputs reuse the `2^20` cap.
const BALANCED: [(usize, u128, [usize; 5]); 15] = [
    (20, 111_789_273_740_375, [10, 3, 3, 2, 2]),
    (21, 223_578_547_480_749, [11, 3, 3, 2, 2]),
    (22, 447_157_094_961_498, [11, 3, 3, 2, 3]),
    (23, 894_314_189_922_996, [12, 3, 3, 2, 3]),
    (24, 1_788_628_379_845_992, [12, 4, 3, 2, 3]),
    (25, 3_577_256_759_691_983, [13, 4, 3, 2, 3]),
    (26, 7_154_513_519_383_966, [13, 4, 3, 3, 3]),
    (27, 14_309_027_038_767_932, [14, 4, 3, 3, 3]),
    (28, 28_618_054_077_535_863, [14, 5, 3, 3, 3]),
    (29, 57_236_108_155_071_725, [15, 5, 3, 3, 3]),
    (30, 114_472_216_310_143_449, [15, 5, 4, 3, 3]),
    (31, 228_944_432_620_286_897, [16, 5, 4, 3, 3]),
    (32, 457_888_865_240_573_794, [16, 6, 4, 3, 3]),
    (33, 915_777_730_481_147_587, [17, 6, 4, 3, 3]),
    (34, 1_831_555_460_962_295_174, [17, 6, 4, 3, 4]),
];

/// Constants of the soundness certificate that the inequalities use.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Certificate {
    /// Moment order `m` of the honest-abort bound.
    pub moment_order: u32,
    /// The honest prover aborts with probability at most `2^-honest_abort_bits`.
    pub honest_abort_bits: u32,
    /// `rho = 1024^-L * (33/32)^rho_grid_exponent` is the lower-tail grid
    /// point below which a non-Boolean source is caught.
    pub rho_grid_exponent: u32,
}

/// The certificate constants of the balanced family.
pub const BALANCED_CERTIFICATE: Certificate = Certificate {
    moment_order: 20,
    honest_abort_bits: 40,
    rho_grid_exponent: 1344,
};

/// Public parameters for one source dimension.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Parameters {
    /// `n = 2^log_n`.
    pub(crate) log_n: usize,
    /// Independent projection groups `g`.
    pub(crate) groups: usize,
    /// Output width of each core, first core first.
    pub(crate) widths: Vec<usize>,
    /// Address radix of each core, a power of two; the product is `n`.
    pub(crate) radices: Vec<usize>,
    /// Exact bound on each group's centered squared output norm.
    pub(crate) cap: u128,
    /// Certificate constants for [`Parameters::validate`].
    pub(crate) certificate: Certificate,
    /// SHA-256 of the params file these parameters came from, if any.
    pub(crate) source: Option<[u8; 32]>,
}

fn param_error(e: impl std::fmt::Display) -> Error {
    Error::Parameters(e.to_string())
}

fn to_u32(x: usize) -> Result<u32, Error> {
    u32::try_from(x).map_err(param_error)
}

impl Parameters {
    /// The balanced family at `n = 2^log_n` for `log_n` in `8..=34`.
    ///
    /// Below `2^20` the cap of `2^20` is reused: the failure bound does not
    /// depend on `n` and the other inequalities only get easier. The radices
    /// follow the engine: `[log_n - 8, 2, 2, 2, 2]` exponents from `2^12`
    /// and `[log_n - 4, 1, 1, 1, 1]` below.
    pub fn balanced(log_n: usize) -> Result<Self, Error> {
        if !BALANCED_LOG_N.contains(&log_n) {
            return Err(Error::Parameters(format!(
                "no balanced parameters for log_n = {log_n}"
            )));
        }
        let row = BALANCED[log_n.max(20) - 20];
        let exponents: [usize; 5] = if log_n >= 20 {
            row.2
        } else if log_n >= 12 {
            [log_n - 8, 2, 2, 2, 2]
        } else {
            [log_n - 4, 1, 1, 1, 1]
        };
        let parameters = Self {
            log_n,
            groups: BALANCED_GROUPS,
            widths: BALANCED_WIDTHS.to_vec(),
            radices: exponents.iter().map(|&e| 1usize << e).collect(),
            cap: row.1,
            certificate: BALANCED_CERTIFICATE,
            source: None,
        };
        parameters.check_shape()?;
        Ok(parameters)
    }

    /// Convert parameters sized by `fastbool-params`.
    fn from_sized(p: &fastbool_params::Parameters) -> Result<Self, Error> {
        let cap = u128::try_from(&p.cap).map_err(|_| param_error("cap exceeds 128 bits"))?;
        let parameters = Self {
            log_n: p.log_n as usize,
            groups: p.topology.groups as usize,
            widths: p.topology.widths.iter().map(|&c| c as usize).collect(),
            radices: p.radix_exponents.iter().map(|&e| 1usize << e).collect(),
            cap,
            certificate: Certificate {
                moment_order: p.honest_moment_order,
                honest_abort_bits: p.honest_abort_bits,
                rho_grid_exponent: p.rho_grid_exponent,
            },
            source: None,
        };
        parameters.check_shape()?;
        Ok(parameters)
    }

    /// Size a certificate for the field `F` and `n = 2^log_n` at runtime
    /// (radices minimize `V + S` under the no-overflow bound). Recomputes and
    /// verifies the certificate's lower-tail CDF.
    pub fn sized<F: PrimeField>(log_n: usize, cert: &fastbool_params::Certificate) -> Result<Self, Error> {
        cert.recompute_matches().map_err(param_error)?;
        let q = BigUint::from(F::MODULUS);
        let p = fastbool_params::size(&q, to_u32(log_n)?, cert).map_err(|e| param_error(format!("infeasible: {}", e.name())))?;
        let parameters = Self::from_sized(&p)?;
        parameters.validate::<F>()?;
        Ok(parameters)
    }

    /// Load the selected parameters of a `fastbool-params` JSON file for the
    /// field `F`. The file's prime must be `F`'s modulus; its certificate's
    /// lower-tail CDF is recomputed and every sizing inequality is rechecked
    /// exactly.
    pub fn from_json<F: PrimeField>(bytes: &[u8]) -> Result<Self, Error> {
        let (file, hash) = fastbool_params::ParamsFile::load(bytes).map_err(param_error)?;
        if file.q != BigUint::from(F::MODULUS) {
            return Err(param_error(format!("params file is for {}, not this field", file.prime)));
        }
        file.check().map_err(param_error)?;
        file.selected
            .certificate
            .recompute_matches()
            .map_err(param_error)?;
        let mut parameters = Self::from_sized(&file.selected.parameters)?;
        parameters.validate::<F>()?;
        parameters.source = Some(hash);
        Ok(parameters)
    }

    /// `log_n`, where `n = 2^log_n`.
    pub fn log_n(&self) -> usize {
        self.log_n
    }

    /// Independent projection groups `g`.
    pub fn groups(&self) -> usize {
        self.groups
    }

    /// Output width of each core, first core first.
    pub fn widths(&self) -> &[usize] {
        &self.widths
    }

    /// Address radix of each core, a power of two; the product is `n`.
    pub fn radices(&self) -> &[usize] {
        &self.radices
    }

    /// Exact bound on each group's centered squared output norm.
    pub fn cap(&self) -> u128 {
        self.cap
    }

    /// Certificate constants for [`Parameters::validate`].
    pub fn certificate(&self) -> &Certificate {
        &self.certificate
    }

    /// SHA-256 of the source params file, bound into [`Parameters::encode`].
    pub fn file_hash(&self) -> Option<[u8; 32]> {
        self.source
    }

    /// `n`.
    pub fn n(&self) -> usize {
        1 << self.log_n
    }

    /// Number of revealed outputs, `groups * widths.last()`.
    pub fn outputs(&self) -> usize {
        self.groups * self.widths.last().copied().unwrap_or(0)
    }

    /// Address bits above the first core.
    pub fn above_first_core(&self) -> usize {
        self.log_n - self.radices[0].trailing_zeros() as usize
    }

    /// The default Hamming startup depth: 7 rounds (up to 9 on SME2 for large
    /// witnesses where the BMOPA Gram matrix is cheaper than dense folding),
    /// never past the first core and never with blocks shorter than one 64-bit
    /// word.
    pub fn default_startup(&self) -> usize {
        let target = if fastbool_kernels::backend() == fastbool_kernels::Backend::Sme2 {
            if self.log_n >= 26 {
                9
            } else if self.log_n >= 24 {
                8
            } else {
                7
            }
        } else {
            7
        };
        target
            .min(self.above_first_core())
            .min(self.log_n.saturating_sub(6))
    }

    /// Check the geometry: positive sizes, power-of-two radices whose
    /// product is `n`, and integer prefixes that fit in `i64`.
    pub fn check_shape(&self) -> Result<(), Error> {
        let fail = |m: &str| Err(Error::Parameters(m.into()));
        if self.log_n > 40 || self.log_n < 6 {
            return fail("log_n must be in 6..=40");
        }
        if self.groups == 0 || self.widths.is_empty() || self.widths.len() != self.radices.len() {
            return fail("need positive groups and one radix per width");
        }
        if self.widths.contains(&0) || self.radices.iter().any(|d| !d.is_power_of_two()) {
            return fail("widths must be positive and radices powers of two");
        }
        let bits: u32 = self.radices.iter().map(|d| d.trailing_zeros()).sum();
        if bits as usize != self.log_n {
            return fail("the radices must multiply to n");
        }
        if self.radices[0] < 2 {
            return fail("the first core needs at least one address bit");
        }
        // |prefix| <= radix_0 * prod_{l >= 1} (width_{l-1} * radix_l)
        //           = n * prod_{l < L} width_l.
        let bound = self.widths[..self.widths.len() - 1]
            .iter()
            .try_fold(1u128 << self.log_n, |acc, &c| acc.checked_mul(c as u128));
        if bound.is_none_or(|b| b > i64::MAX as u128) {
            return fail("integer prefixes could overflow i64");
        }
        Ok(())
    }

    /// Recheck the certificate's inequalities for the prime field `F`.
    ///
    /// With `q` the modulus, `L` the number of cores, `m` the moment order
    /// and `rho = 33^e / (1024^L 32^e)`:
    ///
    /// 1. honest abort: `g 2^bits n^m prod_c prod_{j < m} (c/2 + j) <= cap^m`;
    /// 2. terminal cap below the comparison ceiling: `9 cap < q^2`;
    /// 3. the threshold `Q = (cap + 1) / rho` never clips through the chain:
    ///    `9 Q peak <= q^2`, where `peak` is the largest prefix product of
    ///    `121 c / 500` (and at least 1);
    /// 4. `Q < q`;
    /// 5. the canonical defect cannot wrap: `n Q < (q - Q)^2`;
    /// 6. no stage overflows: `c_{i-1} d_i (tau_i - 1) <= (q - 1)/2` with
    ///    `tau_i = 2^(L-i) (2 isqrt(cap) + 1)` (`fastbool_params::radix::no_overflow`);
    /// 7. outputs travel as `i32`: `cap < 2^62`, so every output that passes
    ///    the norm check has `|y| < 2^31`, and `q > 2^32`, so distinct `i32`
    ///    values are distinct field elements.
    pub fn validate<F: PrimeField>(&self) -> Result<(), Error> {
        self.check_shape()?;
        let big = |x: u128| BigUint::from(x);
        let pow = |x: u128, e: u32| BigUint::from(x).pow(e);
        let q = big(F::MODULUS);
        let q2 = &q * &q;
        let n = big(1u128 << self.log_n);
        let levels = self.widths.len() as u32;
        let m = self.certificate.moment_order;
        let e = self.certificate.rho_grid_exponent;
        let cap = big(self.cap);
        let fail = |what: &str| {
            Err(Error::Parameters(format!(
                "{what} fails for {}-bit q",
                128 - F::MODULUS.leading_zeros()
            )))
        };

        // 1. Clear the denominator 2^(m L) of the moment.
        if self.certificate.honest_abort_bits < fastbool_params::model::HONEST_BITS {
            return fail("honest abort bits below minimum");
        }
        let mut moment_numerator = BigUint::from(1u32);
        for &c in &self.widths {
            for j in 0..m {
                moment_numerator *= big(c as u128 + 2 * j as u128);
            }
        }
        let lhs = big(self.groups as u128)
            * pow(2, self.certificate.honest_abort_bits)
            * n.pow(m)
            * moment_numerator;
        let rhs = cap.pow(m) * pow(2, m * levels);
        if lhs > rhs {
            return fail("honest abort bound");
        }

        // 2.
        if big(9) * &cap >= q2 {
            return fail("terminal cap bound");
        }

        // Q = q_num / q_den with q_num = (cap + 1) 1024^L 32^e, q_den = 33^e.
        let q_num = (&cap + 1u32) * pow(1024, levels) * pow(32, e);
        let q_den = pow(33, e);

        // 3. peak = peak_num / peak_den, the largest prefix product.
        let (mut peak_num, mut peak_den) = (BigUint::from(1u32), BigUint::from(1u32));
        let (mut num, mut den) = (BigUint::from(1u32), BigUint::from(1u32));
        for &c in &self.widths {
            num *= big(121 * c as u128);
            den *= big(500);
            if &num * &peak_den > &peak_num * &den {
                peak_num = num.clone();
                peak_den = den.clone();
            }
        }
        if big(9) * &q_num * &peak_num > &q2 * &q_den * &peak_den {
            return fail("comparison chain bound");
        }

        // 4.
        let q_scaled = &q * &q_den;
        if q_num >= q_scaled {
            return fail("threshold below modulus");
        }

        // 5. n Q < (q - Q)^2  <=>  n q_num q_den < (q q_den - q_num)^2.
        let gap = &q_scaled - &q_num;
        if &n * &q_num * &q_den >= &gap * &gap {
            return fail("canonical defect no-wrap bound");
        }

        // 6.
        let widths: Vec<u32> = self.widths.iter().map(|&c| to_u32(c)).collect::<Result<_, _>>()?;
        let exps: Vec<u32> = self.radices.iter().map(|d| d.trailing_zeros()).collect();
        if let Err(stage) = fastbool_params::radix::no_overflow(&q, &cap, &widths, &exps) {
            return fail(&format!("no-overflow bound at stage {}", stage + 1));
        }

        // 7.
        if self.cap >= 1 << 62 || F::MODULUS <= 1 << 32 {
            return fail("i32 output encoding");
        }
        Ok(())
    }

    /// Bytes that bind the parameters into a transcript.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        let mut push = |x: u64| out.extend_from_slice(&x.to_le_bytes());
        push(self.log_n as u64);
        push(self.groups as u64);
        push(self.widths.len() as u64);
        for (&c, &d) in self.widths.iter().zip(&self.radices) {
            push(c as u64);
            push(d as u64);
        }
        push(u64::from(self.certificate.moment_order));
        push(u64::from(self.certificate.honest_abort_bits));
        push(u64::from(self.certificate.rho_grid_exponent));
        out.extend_from_slice(&self.cap.to_le_bytes());
        out.extend_from_slice(SAMPLER_VERSION.as_bytes());
        if let Some(hash) = &self.source {
            out.extend_from_slice(b"params-file-sha256");
            out.extend_from_slice(hash);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fastbool_field::{Fp128, Fp64};

    #[test]
    fn every_balanced_row_validates_for_both_primes() {
        for log_n in BALANCED_LOG_N {
            let p = Parameters::balanced(log_n).unwrap();
            assert_eq!(p.outputs(), 160);
            p.validate::<Fp64>().unwrap();
            p.validate::<Fp128>().unwrap();
        }
    }

    #[test]
    fn validation_rejects_a_cap_that_is_too_small_or_too_large() {
        let mut p = Parameters::balanced(24).unwrap();
        p.cap /= 2;
        assert!(p.validate::<Fp64>().is_err());
        let mut p = Parameters::balanced(24).unwrap();
        p.cap = 1u128 << 100;
        assert!(p.validate::<Fp64>().is_err());
        // The 128-bit prime's other bounds allow this cap, but outputs up to
        // 2^50 do not fit the i32 encoding.
        let Err(Error::Parameters(message)) = p.validate::<Fp128>() else {
            panic!("a cap of 2^100 must fail validation");
        };
        assert!(message.starts_with("i32 output encoding"), "{message}");
    }

    const P64_N27: &[u8] = include_bytes!("../../../params/p64/n27.json");
    const P128_N34: &[u8] = include_bytes!("../../../params/p128/n34.json");

    #[test]
    fn params_files_load_and_match_the_balanced_table() {
        let p = Parameters::from_json::<Fp64>(P64_N27).unwrap();
        let hash = p.file_hash().unwrap();
        assert_eq!(Parameters { source: None, ..p.clone() }, Parameters::balanced(27).unwrap());
        assert!(p.encode().ends_with(&hash));
        // The prime must match the field.
        assert!(Parameters::from_json::<Fp128>(P64_N27).is_err());
        let p = Parameters::from_json::<Fp128>(P128_N34).unwrap();
        assert_eq!((p.log_n, p.outputs()), (34, 160));
        // A tampered cap fails the exact recheck.
        let mut v: serde_json::Value = serde_json::from_slice(P64_N27).unwrap();
        let cap: u128 = v["selected"]["parameters"]["cap"].as_str().unwrap().parse().unwrap();
        v["selected"]["parameters"]["cap"] = (cap - 1).to_string().into();
        assert!(Parameters::from_json::<Fp64>(&serde_json::to_vec(&v).unwrap()).is_err());
    }

    #[test]
    fn runtime_sizing_reproduces_the_balanced_table() {
        let file = fastbool_params::ParamsFile::load(P64_N27).unwrap().0;
        let cert = &file.selected.certificate;
        for log_n in 20..=34 {
            assert_eq!(Parameters::sized::<Fp64>(log_n, cert).unwrap(), Parameters::balanced(log_n).unwrap());
        }
        assert!(Parameters::sized::<Fp128>(34, cert).is_ok());
    }

    #[test]
    fn forged_certificate_is_rejected_by_from_json_and_sized() {
        // Forge a certificate with an inflated rho_grid_exponent and zero
        // claimed failure mass, which passes algebraic check() but not recompute_matches().
        let mut file = fastbool_params::ParamsFile::load(P64_N27).unwrap().0;
        let bogus_exp = 10_000u32;
        let bogus_rho = fastbool_params::model::Scalar::PAPER.rho(5, bogus_exp);
        let mut forged_cert = file.selected.certificate.clone();
        forged_cert.rho_grid_exponent = bogus_exp;
        forged_cert.rho = bogus_rho.clone();
        forged_cert.failure_numerator = BigUint::from(0u32);
        forged_cert.next_failure_numerator = forged_cert.failure_denominator.clone();
        assert!(Parameters::sized::<Fp64>(27, &forged_cert).is_err());

        file.selected.certificate = forged_cert;
        file.selected.parameters.rho_grid_exponent = bogus_exp;
        file.selected.parameters.rho = bogus_rho.clone();
        file.selected.parameters.source_threshold =
            fastbool_params::fraction::Fraction::integer(&file.selected.parameters.cap + 1u32)
                .div(&bogus_rho);
        let bytes = serde_json::to_vec(&file).unwrap();
        assert!(Parameters::from_json::<Fp64>(&bytes).is_err());

        // Lowering projection_bits below 136 (even with matching hash) must fail.
        let mut low_bits = fastbool_params::ParamsFile::load(P64_N27).unwrap().0;
        low_bits.selected.certificate.projection_bits = 0;
        let inputs = fastbool_params::certify::certificate_inputs(
            &low_bits.selected.certificate.topology,
            &fastbool_params::model::Scalar::PAPER,
            0,
        );
        let hash = fastbool_params::model::short_hash(&inputs);
        low_bits.selected.certificate.hash = hash.clone();
        low_bits.selected.parameters.projection_bits = 0;
        low_bits.selected.parameters.certificate_hash = hash;
        assert!(Parameters::from_json::<Fp64>(&serde_json::to_vec(&low_bits).unwrap()).is_err());
    }

    #[test]
    fn shape_errors() {
        let mut p = Parameters::balanced(20).unwrap();
        p.radices[1] = 3;
        assert!(p.check_shape().is_err());
        let mut p = Parameters::balanced(20).unwrap();
        p.radices[1] = 16;
        assert!(p.check_shape().is_err());
        assert!(Parameters::balanced(35).is_err());
    }
}

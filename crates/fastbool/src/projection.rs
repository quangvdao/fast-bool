//! The structured ternary projection `Pi`, sampled from a seed.
//!
//! `Pi` is a sum over `g` independent groups of chains of cores. Core `l`
//! maps `c_{l-1}` input channels (1 for the first core) to `c_l` output
//! channels and consumes `log d_l` address bits. Its entry `(g, o, i, a)` is
//! a coefficient in `{-1, 0, 1}`. The source index splits as
//! `a_0 + d_0 (a_1 + d_1 (...))`, so the first core reads the fastest digits.
//!
//! # Sampling
//!
//! Core `l` has the domain
//!
//! ```text
//! "fastbool.projection.core.v1" || seed (32 bytes)
//!   || u64le(l) || u64le(g) || u64le(c_l) || u64le(c_in) || u64le(d_l)
//!   || "packed-ternary4-aes128ctr-v1"
//! ```
//!
//! and `key || iv` is the first 32 bytes of SHAKE256 over
//! `"fastbool.projection.aes128ctr.v1" || u64le(len(domain)) || domain`.
//! The core's bytes are the AES-128-CTR keystream (64-bit little-endian
//! counter) laid out `[group][output block][input][address]`, one byte per
//! four outputs. For output `o = 4 * block + j`, the coefficient is
//! `bit(2j) - bit(2j + 1)` of the byte, so each is `+1` and `-1` with
//! probability 1/4 and `0` with probability 1/2. A partial last block
//! ignores its unused digits.
use crate::params::{Parameters, SAMPLER_VERSION};
use crate::sumcheck::eq_table;
use crate::Error;
use aes::cipher::{KeyIvInit, StreamCipher, StreamCipherSeek};
use fastbool_field::{ExtensionField, Field, PrimeField};
use fastbool_kernels::field;
use fastbool_kernels::planes::{selector_coefficient, selectors_to_coeffs};
use sha3::digest::{ExtendableOutput, Update, XofReader};

type Aes128Ctr = ctr::Ctr64LE<aes::Aes128>;

/// One ternary core, kept as its selector bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Core {
    /// Independent groups `g`.
    pub groups: usize,
    /// Output channels per group.
    pub c_out: usize,
    /// Input channels per group (1 for the first core).
    pub c_in: usize,
    /// Address radix `d`.
    pub radix: usize,
    /// Selector bytes laid out `[group][output block][input][address]`,
    /// one byte per four outputs (see the module documentation).
    pub bytes: Vec<u8>,
}

impl Core {
    /// Coefficient `(g, o, i, a)`.
    pub fn at(&self, g: usize, o: usize, i: usize, a: usize) -> i8 {
        let blocks = self.c_out.div_ceil(4);
        let byte = self.bytes[((g * blocks + o / 4) * self.c_in + i) * self.radix + a];
        selector_coefficient(byte, o % 4)
    }

    /// Every coefficient, laid out `[group][output][input][address]`.
    pub fn coeffs(&self) -> Vec<i8> {
        selectors_to_coeffs(&self.bytes, self.groups, self.c_out, self.c_in, self.radix)
    }

    /// Contract `boundary`, laid out `[group][output]`, through this core:
    /// returns `v[(g * c_in + i) * radix + a] = sum_o boundary[g][o] *
    /// coeff(g, o, i, a)`. With `sum_groups`, returns `v[i * radix + a]`
    /// summed over the groups.
    pub fn contract<E: Field>(&self, boundary: &[E], sum_groups: bool) -> Vec<E> {
        field::contract_selectors(
            &self.bytes,
            self.groups,
            self.c_out,
            self.c_in,
            self.radix,
            boundary,
            sum_groups,
        )
    }
}

/// A sampled projection.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Projection {
    /// The cores, first (fastest address digits) first.
    pub cores: Vec<Core>,
}

/// SHAKE256-derived AES key and IV for one domain.
fn key_iv(domain: &[u8]) -> ([u8; 16], [u8; 16]) {
    let mut h = sha3::Shake256::default();
    h.update(b"fastbool.projection.aes128ctr.v1");
    h.update(&(domain.len() as u64).to_le_bytes());
    h.update(domain);
    let mut material = [0u8; 32];
    h.finalize_xof().read(&mut material);
    let mut key = [0u8; 16];
    let mut iv = [0u8; 16];
    key.copy_from_slice(&material[..16]);
    iv.copy_from_slice(&material[16..]);
    (key, iv)
}

/// `len` bytes of AES-128-CTR keystream for a domain.
pub fn expand(domain: &[u8], len: usize) -> Vec<u8> {
    let (key, iv) = key_iv(domain);
    let mut bytes = vec![0u8; len];
    Aes128Ctr::new(&key.into(), &iv.into()).apply_keystream(&mut bytes);
    bytes
}

/// The domain of core `level`.
fn core_domain(
    seed: &[u8; 32],
    level: usize,
    groups: usize,
    c_out: usize,
    c_in: usize,
    radix: usize,
) -> Vec<u8> {
    let mut domain = b"fastbool.projection.core.v1".to_vec();
    domain.extend_from_slice(seed);
    for x in [level, groups, c_out, c_in, radix] {
        domain.extend_from_slice(&(x as u64).to_le_bytes());
    }
    domain.extend_from_slice(SAMPLER_VERSION.as_bytes());
    domain
}

/// Sample one core from its keystream.
fn sample_core(
    seed: &[u8; 32],
    level: usize,
    groups: usize,
    c_out: usize,
    c_in: usize,
    radix: usize,
) -> Core {
    let blocks = c_out.div_ceil(4);
    let bytes = expand(
        &core_domain(seed, level, groups, c_out, c_in, radix),
        groups * blocks * c_in * radix,
    );
    Core {
        groups,
        c_out,
        c_in,
        radix,
        bytes,
    }
}

impl Projection {
    /// Expand `seed` into the projection for `parameters`.
    pub fn sample(parameters: &Parameters, seed: [u8; 32]) -> Result<Self, Error> {
        parameters.check_shape()?;
        let mut c_in = 1;
        let cores = parameters
            .widths
            .iter()
            .zip(&parameters.radices)
            .enumerate()
            .map(|(level, (&c_out, &radix))| {
                let core = sample_core(&seed, level, parameters.groups, c_out, c_in, radix);
                c_in = c_out;
                core
            })
            .collect();
        Ok(Self { cores })
    }

    /// `n`, the product of the radices.
    pub fn n(&self) -> usize {
        self.cores.iter().map(|c| c.radix).product()
    }

    /// `w~(point)`, the multilinear extension of `w = Pi^T lambda` at a point
    /// in binding order (most significant address bit first).
    ///
    /// Contract `lambda` down the chain. At core `l` the boundary (one value
    /// per group and channel) is contracted through the core and each
    /// channel's `d_l` values are folded with that core's slice of the
    /// point. The top core owns the first coordinates. The first core's
    /// result is summed over groups before its fold.
    pub fn weight_eval<F: PrimeField, E: ExtensionField<F>>(
        &self,
        point: &[E],
        lambda: &[E],
    ) -> Result<E, Error> {
        if crate::pow2(point.len()) != Some(self.n()) {
            return Err(Error::Input("point length does not match n".into()));
        }
        let top = self.cores.last().expect("at least one core");
        if lambda.len() != top.groups * top.c_out {
            return Err(Error::Input("wrong number of output weights".into()));
        }
        let mut boundary = lambda.to_vec();
        let mut offset = 0;
        for (level, core) in self.cores.iter().enumerate().rev() {
            let bits = core.radix.trailing_zeros() as usize;
            let block = &point[offset..offset + bits];
            offset += bits;
            if level == 0 {
                // Split `eq(block)` into `eq_hi * eq_lo` (<= 256 low entries) and
                // contract + dot tile by tile without allocating the `radix`-length vector
                // or running `radix - 1` sequential `fold_pair` reductions.
                let low_bits = bits.min(8);
                let eq_hi = eq_table(&block[..bits - low_bits]);
                let eq_lo = eq_table(&block[bits - low_bits..]);
                return Ok(field::contract_selectors_dot(
                    &core.bytes,
                    core.groups,
                    core.c_out,
                    core.radix,
                    &boundary,
                    &eq_hi,
                    &eq_lo,
                ));
            }
            let eq = eq_table(block);
            boundary = field::contract_selectors_dot_groups(
                &core.bytes,
                core.groups,
                core.c_out,
                core.c_in,
                core.radix,
                &boundary,
                &eq,
            );
        }
        unreachable!("the loop returns at the first core")
    }

    /// `w~(point)` straight from the seed, streaming each core's AES-128-CTR
    /// keystream into small L1/L2-resident buffers without materializing the
    /// full projection matrix.
    pub fn weight_from_seed<F: PrimeField, E: ExtensionField<F>>(
        parameters: &Parameters,
        seed: [u8; 32],
        point: &[E],
        lambda: &[E],
    ) -> Result<E, Error> {
        parameters.check_shape()?;
        if crate::pow2(point.len()) != Some(parameters.n()) {
            return Err(Error::Input("point length does not match n".into()));
        }
        if lambda.len() != parameters.outputs() {
            return Err(Error::Input("wrong number of output weights".into()));
        }
        let widths = parameters.widths();
        let radices = parameters.radices();
        let groups = parameters.groups();
        let mut boundary = lambda.to_vec();
        let mut offset = 0usize;
        for level in (0..widths.len()).rev() {
            let c_out = widths[level];
            let c_in = if level == 0 { 1 } else { widths[level - 1] };
            let radix = radices[level];
            let bits = radix.trailing_zeros() as usize;
            let block = &point[offset..offset + bits];
            offset += bits;
            let (key, iv) = key_iv(&core_domain(&seed, level, groups, c_out, c_in, radix));
            if level == 0 {
                let low_bits = bits.min(8);
                let eq_hi = eq_table(&block[..bits - low_bits]);
                let eq_lo = eq_table(&block[bits - low_bits..]);
                return Ok(field::contract_selectors_dot_streaming(
                    groups,
                    c_out,
                    radix,
                    &boundary,
                    &eq_hi,
                    &eq_lo,
                    || Aes128Ctr::new(&key.into(), &iv.into()),
                    |cipher, gb_len, start, len, dst| {
                        dst.fill(0);
                        for gb in 0..gb_len {
                            cipher.seek(gb * radix + start);
                            cipher.apply_keystream(&mut dst[gb * len..(gb + 1) * len]);
                        }
                    },
                ));
            }
            let eq = eq_table(block);
            let group_bytes = c_out.div_ceil(4) * c_in * radix;
            boundary = field::contract_selectors_dot_groups_streaming(
                groups,
                c_out,
                c_in,
                radix,
                &boundary,
                &eq,
                || Aes128Ctr::new(&key.into(), &iv.into()),
                |cipher, g, dst| {
                    cipher.seek(g * group_bytes);
                    dst.fill(0);
                    cipher.apply_keystream(dst);
                },
            );
        }
        unreachable!("check_shape guarantees at least one core")
    }

    /// The dense column `Pi e_index`, for tests: entry `(g, o)` of the
    /// output for the unit source at `index`.
    pub fn column(&self, index: usize) -> Vec<i64> {
        // The unit source feeds channel 0 of every group of the first core.
        let mut values: Vec<i64> = vec![1; self.cores[0].groups];
        let mut remaining = index;
        for core in &self.cores {
            let a = remaining % core.radix;
            remaining /= core.radix;
            let mut next = vec![0i64; core.groups * core.c_out];
            for g in 0..core.groups {
                for o in 0..core.c_out {
                    next[g * core.c_out + o] = (0..core.c_in)
                        .map(|i| i64::from(core.at(g, o, i, a)) * values[g * core.c_in + i])
                        .sum();
                }
            }
            values = next;
        }
        values
    }
}

/// `sum_i weights[i] * table[i]` for the equality weights of `point`. A
/// slower route to `fold_all`, used by tests.
#[cfg(test)]
fn eq_dot<E: Field>(table: &[E], point: &[E]) -> E {
    eq_table(point)
        .iter()
        .zip(table)
        .fold(E::ZERO, |acc, (&w, &x)| acc + w * x)
}

#[cfg(test)]
mod tests {
    use super::*;
    use fastbool_field::{Ext2, Fp64};

    fn ext(i: u64) -> Ext2 {
        Ext2::new(Fp64::from_u64(3 + 7 * i), Fp64::from_u64(11 + i))
    }

    #[test]
    fn weight_eval_rejects_a_point_too_long_for_usize() {
        let p = Parameters::balanced(8).unwrap();
        let pi = Projection::sample(&p, [1; 32]).unwrap();
        let lambda = vec![Ext2::ZERO; p.outputs()];
        for len in [64, 65] {
            let point = vec![Ext2::ZERO; len];
            assert!(matches!(
                pi.weight_eval::<Fp64, Ext2>(&point, &lambda),
                Err(Error::Input(_))
            ));
        }
    }

    #[test]
    fn coefficients_are_balanced_ternary() {
        let p = Parameters::balanced(14).unwrap();
        let pi = Projection::sample(&p, [7; 32]).unwrap();
        let first = &pi.cores[0].coeffs();
        let count = |v: i8| first.iter().filter(|&&c| c == v).count() as f64 / first.len() as f64;
        assert!((count(0) - 0.5).abs() < 0.02);
        assert!((count(1) - 0.25).abs() < 0.02);
        assert!((count(-1) - 0.25).abs() < 0.02);
        assert_ne!(pi, Projection::sample(&p, [8; 32]).unwrap());
    }

    #[test]
    fn weight_eval_matches_dense_columns() {
        // A small chain with a radix-1 core and a partial output block.
        let p = Parameters {
            log_n: 6,
            groups: 2,
            widths: vec![3, 5, 2],
            radices: vec![8, 1, 8],
            cap: 1 << 40,
            certificate: crate::params::BALANCED_CERTIFICATE,
            source: None,
        };
        let pi = Projection::sample(&p, [1; 32]).unwrap();
        let n = pi.n();
        let point: Vec<Ext2> = (0..6).map(ext).collect();
        let lambda: Vec<Ext2> = (0..4).map(|i| ext(100 + i)).collect();
        let w: Vec<Ext2> = (0..n)
            .map(|a| {
                pi.column(a)
                    .iter()
                    .zip(&lambda)
                    .fold(Ext2::ZERO, |acc, (&c, &l)| acc + l * Ext2::from_i64(c))
            })
            .collect();
        assert_eq!(
            pi.weight_eval::<Fp64, Ext2>(&point, &lambda).unwrap(),
            eq_dot(&w, &point)
        );
        assert_eq!(
            Projection::weight_from_seed::<Fp64, Ext2>(&p, [1; 32], &point, &lambda).unwrap(),
            eq_dot(&w, &point)
        );
    }

    #[test]
    fn weight_from_seed_matches_weight_eval_p64_and_p128() {
        use fastbool_field::Fp128;
        let p = Parameters::balanced(14).unwrap();
        let pi = Projection::sample(&p, [42; 32]).unwrap();
        let pt64: Vec<Ext2> = (0..14).map(ext).collect();
        let lam64: Vec<Ext2> = (0..p.outputs() as u64).map(|i| ext(100 + i)).collect();
        assert_eq!(
            Projection::weight_from_seed::<Fp64, Ext2>(&p, [42; 32], &pt64, &lam64).unwrap(),
            pi.weight_eval::<Fp64, Ext2>(&pt64, &lam64).unwrap()
        );
        let pt128: Vec<Fp128> = (0..14)
            .map(|i| Fp128::from_u64(7 + 19 * i) * Fp128::from_u64(101 + i))
            .collect();
        let lam128: Vec<Fp128> = (0..p.outputs() as u64)
            .map(|i| Fp128::from_u64(31 + 11 * i) * Fp128::from_u64(17 + i))
            .collect();
        assert_eq!(
            Projection::weight_from_seed::<Fp128, Fp128>(&p, [42; 32], &pt128, &lam128).unwrap(),
            pi.weight_eval::<Fp128, Fp128>(&pt128, &lam128).unwrap()
        );
    }
}

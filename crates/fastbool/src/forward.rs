//! The forward projection `y = Pi s` and the checks on `y`.
//!
//! The forward pass keeps every intermediate layer ("prefix"), since the
//! fused sumcheck reads them. Prefix `l` is laid out `[group][channel][rem]`
//! with `rem` the address digits above core `l`; the last prefix is `y`.
use crate::params::Parameters;
use crate::projection::Projection;
use crate::witness::Witness;
use crate::Error;
use fastbool_field::{ExtensionField, PrimeField};
use fastbool_kernels::dispatch;

/// Every layer of `Pi s`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Forward<F> {
    /// `prefixes[l]` holds `g * c_l * (n / (d_0 ... d_l))` values.
    pub prefixes: Vec<Vec<F>>,
}

impl<F: PrimeField> Forward<F> {
    /// The revealed outputs `y`, laid out `[group][output]`.
    pub fn outputs(&self) -> &[F] {
        self.prefixes.last().expect("at least one layer")
    }
}

/// Compute every layer of `Pi s`.
///
/// For a Boolean witness the layers are exact integers: the first layer is
/// a binary times ternary product and the others are dense `i64` layers.
/// For a field witness every layer is computed in `F`.
pub fn forward<F: PrimeField>(
    projection: &Projection,
    witness: &Witness<F>,
) -> Result<Forward<F>, Error> {
    let n = projection.n();
    if witness.len() != n {
        return Err(Error::Input(format!(
            "witness has length {}, expected {n}",
            witness.len()
        )));
    }
    let mut prefixes = Vec::with_capacity(projection.cores.len());
    match witness {
        Witness::Bits(bits) => {
            let first = &projection.cores[0];
            let mut layer = vec![0i64; first.groups * first.c_out * (n / first.radix)];
            dispatch::first_layer(bits.words(), n, first.radix, &first.coeffs, &mut layer);
            prefixes.push(layer.iter().map(|&x| F::from_i64(x)).collect());
            for core in &projection.cores[1..] {
                let mut next = vec![0i64; layer.len() / core.c_in * core.c_out / core.radix];
                dispatch::dense_layer(
                    core.groups,
                    core.c_in,
                    core.c_out,
                    core.radix,
                    &core.coeffs,
                    &layer,
                    &mut next,
                );
                prefixes.push(next.iter().map(|&x| F::from_i64(x)).collect());
                layer = next;
            }
        }
        Witness::Values(values) => {
            // The first core reads the same source in every group.
            let groups = projection.cores[0].groups;
            let mut layer: Vec<F> = (0..groups).flat_map(|_| values.iter().copied()).collect();
            for core in &projection.cores {
                let mut next = vec![F::ZERO; layer.len() / core.c_in * core.c_out / core.radix];
                dispatch::dense_layer(
                    core.groups,
                    core.c_in,
                    core.c_out,
                    core.radix,
                    &core.coeffs,
                    &layer,
                    &mut next,
                );
                prefixes.push(next.clone());
                layer = next;
            }
        }
    }
    Ok(Forward { prefixes })
}

/// Check that each group's centered squared norm `sum_o y_{g,o}^2`, with
/// `y` lifted to `(-q/2, q/2]`, is at most the cap.
pub fn check_norms<F: PrimeField>(parameters: &Parameters, outputs: &[F]) -> Result<(), Error> {
    let width = *parameters.widths.last().expect("at least one core");
    if outputs.len() != parameters.groups * width {
        return Err(Error::ProofShape(format!(
            "{} outputs, expected {}",
            outputs.len(),
            parameters.groups * width
        )));
    }
    for (group, ys) in outputs.chunks(width).enumerate() {
        let mut energy = 0u128;
        for &y in ys {
            let z = y.centered().unsigned_abs();
            let within = z
                .checked_mul(z)
                .and_then(|square| energy.checked_add(square))
                .filter(|&e| e <= parameters.cap);
            match within {
                Some(e) => energy = e,
                None => return Err(Error::NormTooLarge { group }),
            }
        }
    }
    Ok(())
}

/// `<lambda, y>`.
pub fn output_claim<F: PrimeField, E: ExtensionField<F>>(outputs: &[F], lambda: &[E]) -> E {
    assert_eq!(outputs.len(), lambda.len());
    outputs
        .iter()
        .zip(lambda)
        .fold(E::ZERO, |acc, (&y, &l)| acc + l.mul_base(y))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::witness::BitVec;
    use fastbool_field::{Field, Fp64};

    #[test]
    fn bits_and_values_paths_agree_with_dense_columns() {
        let p = Parameters::balanced(12).unwrap();
        let pi = Projection::sample(&p, [3; 32]).unwrap();
        let n = p.n();
        let bits: Vec<u8> = (0..n).map(|i| ((i * 7 + i / 5) % 3 == 0) as u8).collect();
        let packed = BitVec::from_bits(&bits).unwrap();
        let from_bits = forward::<Fp64>(&pi, &Witness::Bits(packed)).unwrap();
        let values: Vec<Fp64> = bits.iter().map(|&b| Fp64::from_u64(b.into())).collect();
        let from_values = forward(&pi, &Witness::Values(values)).unwrap();
        assert_eq!(from_bits, from_values);
        let mut expected = vec![0i64; p.outputs()];
        for (i, &b) in bits.iter().enumerate() {
            if b == 1 {
                for (e, c) in expected.iter_mut().zip(pi.column(i)) {
                    *e += c;
                }
            }
        }
        let expected: Vec<Fp64> = expected.into_iter().map(Fp64::from_i64).collect();
        assert_eq!(from_bits.outputs(), expected.as_slice());
        check_norms(&p, from_bits.outputs()).unwrap();
    }

    #[test]
    fn norm_check_rejects_large_outputs() {
        let p = Parameters::balanced(20).unwrap();
        let mut ys = vec![Fp64::ZERO; p.outputs()];
        check_norms(&p, &ys).unwrap();
        ys[45] = Fp64::from_i64(-(1 << 30));
        assert_eq!(check_norms(&p, &ys), Err(Error::NormTooLarge { group: 1 }));
        ys[45] = Fp64::from_i64(-(1 << 20));
        check_norms(&p, &ys).unwrap();
    }
}

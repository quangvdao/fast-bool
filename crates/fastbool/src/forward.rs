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
use fastbool_kernels::planes::TernaryPlanes;

/// One exact integer prefix layer.
///
/// The first layer stores `i16` whenever the core's row-sum bound guarantees
/// every entry lies in `[-i16::MAX, i16::MAX]` regardless of the Boolean
/// witness; otherwise (and for deeper layers) it stores `i64`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum IntLayer {
    /// Narrow exact integers (half-word storage for bounded first layers).
    I16(Vec<i16>),
    /// Full-width exact integers.
    I64(Vec<i64>),
}

/// The layers of `Pi s` before the outputs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Prefixes<F> {
    /// Exact integer layers, for a Boolean witness.
    Ints(Vec<IntLayer>),
    /// Field layers, for an arbitrary witness.
    Field(Vec<Vec<F>>),
}

/// Every layer of `Pi s`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Forward<F> {
    /// `prefixes[l]` holds `g * c_l * (n / (d_0 ... d_l))` values; the last
    /// layer is `y`.
    pub prefixes: Prefixes<F>,
    outputs: Vec<F>,
}

impl<F: PrimeField> Forward<F> {
    /// The revealed outputs `y`, laid out `[group][output]`.
    pub fn outputs(&self) -> &[F] {
        &self.outputs
    }

    /// The number of layers.
    pub fn len(&self) -> usize {
        match &self.prefixes {
            Prefixes::Ints(v) => v.len(),
            Prefixes::Field(v) => v.len(),
        }
    }

    /// Whether there are no layers.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Layer `l` as field elements, for tests.
    pub fn layer(&self, l: usize) -> Vec<F> {
        match &self.prefixes {
            Prefixes::Ints(v) => match &v[l] {
                IntLayer::I16(xs) => xs.iter().map(|&x| F::from_i64(i64::from(x))).collect(),
                IntLayer::I64(xs) => xs.iter().map(|&x| F::from_i64(x)).collect(),
            },
            Prefixes::Field(v) => v[l].clone(),
        }
    }
}

/// Compute every layer of `Pi s`.
///
/// For a Boolean witness the layers are exact integers: the first layer is
/// a binary times ternary product computed from bit planes of the first
/// core (stored in `i16` when the core's row-sum bound fits in `i16`, and in
/// `i64` otherwise), and the others are dense integer layers. For a field
/// witness every layer is computed in `F`.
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
    match witness {
        Witness::Bits(bits) => {
            let first = &projection.cores[0];
            let first_len = first.groups * first.c_out * (n / first.radix);
            let first_layer = if first.radix.is_multiple_of(64) {
                let planes = TernaryPlanes::from_selectors(
                    &first.bytes,
                    first.groups,
                    first.c_out,
                    first.radix,
                );
                if planes.max_abs_bound() <= i16::MAX as u64 {
                    let mut layer = vec![0i16; first_len];
                    dispatch::first_layer_planes_i16(&planes, bits.words(), &mut layer);
                    IntLayer::I16(layer)
                } else {
                    let mut layer = vec![0i64; first_len];
                    dispatch::first_layer_planes(&planes, bits.words(), &mut layer);
                    IntLayer::I64(layer)
                }
            } else {
                let mut layer = vec![0i64; first_len];
                dispatch::first_layer(bits.words(), n, first.radix, &first.coeffs(), &mut layer);
                IntLayer::I64(layer)
            };
            let mut prefixes = Vec::with_capacity(projection.cores.len());
            prefixes.push(first_layer);
            for core in &projection.cores[1..] {
                let next = match prefixes.last().expect("first layer") {
                    IntLayer::I16(input) => {
                        let mut next = vec![0i64; input.len() / core.c_in * core.c_out / core.radix];
                        dispatch::dense_layer_i16_to_i64(
                            core.groups,
                            core.c_in,
                            core.c_out,
                            core.radix,
                            &core.coeffs(),
                            input,
                            &mut next,
                        );
                        next
                    }
                    IntLayer::I64(input) => {
                        let mut next = vec![0i64; input.len() / core.c_in * core.c_out / core.radix];
                        dispatch::dense_layer_i64(
                            core.groups,
                            core.c_in,
                            core.c_out,
                            core.radix,
                            &core.coeffs(),
                            input,
                            &mut next,
                        );
                        next
                    }
                };
                prefixes.push(IntLayer::I64(next));
            }
            let outputs = match prefixes.last().expect("at least one layer") {
                IntLayer::I16(xs) => xs.iter().map(|&x| F::from_i64(i64::from(x))).collect(),
                IntLayer::I64(xs) => xs.iter().map(|&x| F::from_i64(x)).collect(),
            };
            Ok(Forward {
                prefixes: Prefixes::Ints(prefixes),
                outputs,
            })
        }
        Witness::Values(values) => {
            // The first core reads the same source in every group.
            let groups = projection.cores[0].groups;
            let mut layer: Vec<F> = (0..groups).flat_map(|_| values.iter().copied()).collect();
            let mut prefixes = Vec::with_capacity(projection.cores.len());
            for core in &projection.cores {
                let mut next = vec![F::ZERO; layer.len() / core.c_in * core.c_out / core.radix];
                dispatch::dense_layer(
                    core.groups,
                    core.c_in,
                    core.c_out,
                    core.radix,
                    &core.coeffs(),
                    &layer,
                    &mut next,
                );
                prefixes.push(next.clone());
                layer = next;
            }
            Ok(Forward {
                prefixes: Prefixes::Field(prefixes),
                outputs: layer,
            })
        }
    }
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

/// The outputs as sent in a proof: each centered value as an `i32`.
///
/// [`Parameters::validate`] requires `cap < 2^62` and `q > 2^32`, so every
/// output that passes [`check_norms`] fits, and each `i32` names one field
/// element.
pub fn encode_outputs<F: PrimeField>(outputs: &[F]) -> Result<Vec<i32>, Error> {
    outputs
        .iter()
        .enumerate()
        .map(|(i, y)| {
            i32::try_from(y.centered())
                .map_err(|_| Error::ProofShape(format!("output {i} does not fit in an i32")))
        })
        .collect()
}

/// The field elements that sent outputs stand for.
pub fn decode_outputs<F: PrimeField>(outputs: &[i32]) -> Vec<F> {
    outputs.iter().map(|&y| F::from_i64(y.into())).collect()
}

/// The transcript message for the sent outputs: each as 4 little-endian
/// bytes.
pub fn output_bytes(outputs: &[i32]) -> Vec<u8> {
    outputs.iter().flat_map(|y| y.to_le_bytes()).collect()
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
        assert_eq!(from_bits.len(), from_values.len());
        for l in 0..from_bits.len() {
            assert_eq!(from_bits.layer(l), from_values.layer(l));
        }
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
        // When d_0 is a multiple of 64 and bounded by i16::MAX, layer 0 uses i16.
        let p20 = Parameters::balanced(20).unwrap();
        let pi20 = Projection::sample(&p20, [7; 32]).unwrap();
        let words20 = vec![0x5555_aaaa_3333_ccccu64; p20.n() / 64];
        let fwd20 = forward::<Fp64>(&pi20, &Witness::Bits(BitVec::from_words(words20, p20.n()).unwrap())).unwrap();
        match &fwd20.prefixes {
            Prefixes::Ints(layers) => {
                assert!(matches!(layers[0], IntLayer::I16(_)));
                assert!(layers[1..].iter().all(|l| matches!(l, IntLayer::I64(_))));
            }
            Prefixes::Field(_) => panic!("expected exact integer prefixes"),
        }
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

    #[test]
    fn outputs_round_trip_through_i32() {
        let ys: Vec<Fp64> = [0, 1, -1, i32::MAX as i64, i32::MIN as i64]
            .into_iter()
            .map(Fp64::from_i64)
            .collect();
        let sent = encode_outputs(&ys).unwrap();
        assert_eq!(sent, [0, 1, -1, i32::MAX, i32::MIN]);
        assert_eq!(decode_outputs::<Fp64>(&sent), ys);
        let bytes = [0, 0, 0, 0, 1, 0, 0, 0, 255, 255, 255, 255];
        assert_eq!(output_bytes(&sent[..3]), bytes);
        assert!(matches!(
            encode_outputs(&[Fp64::from_i64(1 << 31)]),
            Err(Error::ProofShape(_))
        ));
    }
}

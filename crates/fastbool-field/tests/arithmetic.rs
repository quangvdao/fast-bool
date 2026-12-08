//! Field arithmetic against big-integer reference values and jolt-field.
use fastbool_field::{Ext2, ExtensionField, Field, Fp128, Fp64, PrimeField};
use jolt_field::Field as _;
use jolt_field::Ring as _;
use num_bigint::BigUint;

const P64: u64 = 0u64.wrapping_sub(59);
const P128: u128 = 0u128.wrapping_sub(1_780_711_455);

type JoltFp64 = jolt_field::Prime64Offset59;
type JoltExt2 = jolt_field::Ext2<JoltFp64>;
type JoltFp128 = jolt_field::Fp128<P128>;

/// SplitMix64, enough for test inputs.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn next_u128(&mut self) -> u128 {
        u128::from(self.next()) << 64 | u128::from(self.next())
    }
}

/// Random values with the edges of the range mixed in.
fn samples64(rng: &mut Rng, count: usize) -> Vec<u64> {
    let mut v = vec![0, 1, 2, 58, 59, P64 - 2, P64 - 1, 1 << 63, (1 << 32) + 7];
    v.extend((0..count).map(|_| rng.next() % P64));
    v
}

fn samples128(rng: &mut Rng, count: usize) -> Vec<u128> {
    let mut v = vec![
        0,
        1,
        2,
        P128 - 2,
        P128 - 1,
        1 << 127,
        u128::from(u64::MAX),
        1 << 64,
    ];
    v.extend((0..count).map(|_| rng.next_u128() % P128));
    v
}

fn big(x: u128) -> BigUint {
    BigUint::from(x)
}

fn to_u128(x: &BigUint) -> u128 {
    x.iter_u64_digits()
        .enumerate()
        .fold(0u128, |acc, (i, d)| acc | u128::from(d) << (64 * i))
}

#[test]
fn fp64_matches_bigint() {
    let mut rng = Rng(1);
    let p = big(u128::from(P64));
    let xs = samples64(&mut rng, 300);
    for &a in &xs {
        for &b in xs.iter().step_by(7) {
            let (fa, fb) = (Fp64::new(a).unwrap(), Fp64::new(b).unwrap());
            let (ba, bb) = (big(a.into()), big(b.into()));
            assert_eq!(big((fa + fb).to_canonical_u128()), (&ba + &bb) % &p);
            assert_eq!(big((fa - fb).to_canonical_u128()), (&ba + &p - &bb) % &p);
            assert_eq!(big((fa * fb).to_canonical_u128()), (&ba * &bb) % &p);
        }
        let fa = Fp64::new(a).unwrap();
        assert_eq!((-fa + fa), Fp64::ZERO);
        if a != 0 {
            assert_eq!(fa * fa.inverse().unwrap(), Fp64::ONE);
        }
    }
    for _ in 0..1000 {
        let x = rng.next_u128();
        assert_eq!(
            Fp64::from_u128(x).to_canonical_u128(),
            to_u128(&(big(x) % &p))
        );
    }
    assert_eq!(Fp64::from_i64(-1).to_canonical_u128(), u128::from(P64 - 1));
    assert_eq!(Fp64::from_u64(u64::MAX).to_canonical_u128(), 58);
    assert!(Fp64::ZERO.inverse().is_none());
}

#[test]
fn ext2_matches_bigint() {
    let mut rng = Rng(2);
    let p = big(u128::from(P64));
    let xs = samples64(&mut rng, 200);
    for w in xs.as_chunks::<4>().0 {
        let a = Ext2::new(Fp64::new(w[0]).unwrap(), Fp64::new(w[1]).unwrap());
        let b = Ext2::new(Fp64::new(w[2]).unwrap(), Fp64::new(w[3]).unwrap());
        let (a0, a1, b0, b1) = (
            big(w[0].into()),
            big(w[1].into()),
            big(w[2].into()),
            big(w[3].into()),
        );
        let c = a * b;
        let two = BigUint::from(2u32);
        assert_eq!(
            big(c.c0.to_canonical_u128()),
            (&a0 * &b0 + two * &a1 * &b1) % &p
        );
        assert_eq!(big(c.c1.to_canonical_u128()), (&a0 * &b1 + &a1 * &b0) % &p);
        if a != Ext2::ZERO {
            assert_eq!(a * a.inverse().unwrap(), Ext2::ONE);
        }
        let s = Fp64::new(w[0]).unwrap();
        assert_eq!(b.mul_base(s), b * Ext2::from(s));
    }
}

#[test]
fn fp128_matches_bigint() {
    let mut rng = Rng(3);
    let p = big(P128);
    let xs = samples128(&mut rng, 300);
    for &a in &xs {
        for &b in xs.iter().step_by(7) {
            let (fa, fb) = (Fp128::new(a).unwrap(), Fp128::new(b).unwrap());
            let (ba, bb) = (big(a), big(b));
            assert_eq!(big((fa + fb).value()), (&ba + &bb) % &p);
            assert_eq!(big((fa - fb).value()), (&ba + &p - &bb) % &p);
            assert_eq!(big((fa * fb).value()), (&ba * &bb) % &p);
        }
        let fa = Fp128::new(a).unwrap();
        assert_eq!(-fa + fa, Fp128::ZERO);
        if a != 0 {
            assert_eq!(fa * fa.inverse().unwrap(), Fp128::ONE);
        }
    }
    for _ in 0..1000 {
        let x = rng.next_u128();
        assert_eq!(Fp128::from_u128(x).value(), to_u128(&(big(x) % &p)));
    }
    assert_eq!(Fp128::from_i64(-1).value(), P128 - 1);
    assert_eq!(Fp128::from_u128(u128::MAX).value(), 1_780_711_454);
    assert_eq!(Fp128::new(P128), None);
}

#[test]
fn centered_lift() {
    assert_eq!(Fp64::from_i64(-5).centered(), -5);
    assert_eq!(Fp64::from_i64(7).centered(), 7);
    assert_eq!(Fp128::from_i64(-5).centered(), -5);
    assert_eq!(Fp128::from_u128(P128 / 2).centered(), (P128 / 2) as i128);
    assert_eq!(
        Fp128::from_u128(P128 / 2 + 1).centered(),
        -((P128 / 2) as i128)
    );
}

#[test]
fn fp64_and_ext2_match_jolt_field() {
    let mut rng = Rng(4);
    let xs = samples64(&mut rng, 200);
    let j = |x: Fp64| JoltFp64::from_u64(x.to_canonical_u128() as u64);
    let back = |x: JoltFp64| x.to_canonical_u64();
    for w in xs.as_chunks::<4>().0 {
        let f: Vec<Fp64> = w.iter().map(|&x| Fp64::new(x).unwrap()).collect();
        assert_eq!(back(j(f[0]) * j(f[1])), (f[0] * f[1]).value());
        assert_eq!(back(j(f[0]) + j(f[1])), (f[0] + f[1]).value());
        assert_eq!(back(j(f[0]) - j(f[1])), (f[0] - f[1]).value());
        let a = Ext2::new(f[0], f[1]);
        let b = Ext2::new(f[2], f[3]);
        let ja = JoltExt2::new(j(f[0]), j(f[1]));
        let jb = JoltExt2::new(j(f[2]), j(f[3]));
        let jc = ja * jb;
        let c = a * b;
        assert_eq!((back(jc.c0()), back(jc.c1())), (c.c0.value(), c.c1.value()));
    }
}

#[test]
fn fp128_matches_jolt_field() {
    let mut rng = Rng(5);
    let xs = samples128(&mut rng, 300);
    let j = |x: Fp128| JoltFp128::from_u128(x.value());
    for w in xs.windows(2) {
        let (a, b) = (Fp128::new(w[0]).unwrap(), Fp128::new(w[1]).unwrap());
        assert_eq!((j(a) * j(b)).to_canonical_u128(), (a * b).value());
        assert_eq!((j(a) + j(b)).to_canonical_u128(), (a + b).value());
        assert_eq!((j(a) - j(b)).to_canonical_u128(), (a - b).value());
        if !a.is_zero() {
            assert_eq!(
                j(a).inverse().unwrap().to_canonical_u128(),
                a.inverse().unwrap().value()
            );
        }
    }
}

#[test]
fn encodings_and_sampling_bytes() {
    let mut out = Vec::new();
    Ext2::new(Fp64::from_u64(1), Fp64::from_u64(2)).encode(&mut out);
    assert_eq!(out.len(), Ext2::ENCODED_BYTES);
    assert_eq!(&out[..8], &1u64.to_le_bytes());
    assert_eq!(&out[8..], &2u64.to_le_bytes());
    assert!(Fp64::from_canonical_le_bytes(&P64.to_le_bytes()).is_none());
    assert!(Fp128::from_canonical_le_bytes(&P128.to_le_bytes()).is_none());
    assert_eq!(
        Fp128::from_canonical_le_bytes(&(P128 - 1).to_le_bytes()),
        Fp128::new(P128 - 1)
    );
    assert_eq!(<Ext2 as ExtensionField<Fp64>>::DEGREE, 2);
}

/// Unreduced sums and products agree with reduced arithmetic, including at
/// the largest residues.
fn lazy_matches_reduced<E: Field>(values: &[E]) {
    // Limb sums: lane-wise sums of to_limbs map back to the field sum.
    let mut sums = [0u64; 4];
    let mut total = E::ZERO;
    for &x in values {
        for (s, l) in sums.iter_mut().zip(x.to_limbs()) {
            *s += u64::from(l);
        }
        total += x;
    }
    assert_eq!(E::from_limb_sums(sums), total);
    // The fold of a pair matches the plain formula.
    for w in values.windows(3) {
        assert_eq!(E::fold_pair(w[0], w[1], w[2]), w[0] + w[2] * (w[1] - w[0]));
    }
    // 4-term sums and paired differences match plain ops.
    for w in values.windows(4) {
        assert_eq!(E::sum4(w[0], w[1], w[2], w[3]), (w[0] + w[1]) + (w[2] + w[3]));
        assert_eq!(
            E::sum2_sub2(w[0], w[1], w[2], w[3]),
            (w[0] + w[1]) - (w[2] + w[3])
        );
    }
    // The largest sums allowed must not overflow.
    let _ = E::from_limb_sums([u64::MAX; 4]);

    let mut wide = E::Wide::default();
    let mut acc = E::Acc::default();
    let mut squares = E::Acc::default();
    let mut expected_sum = E::ZERO;
    let mut expected_acc = E::ZERO;
    let mut expected_squares = E::ZERO;
    for (i, &x) in values.iter().enumerate() {
        let y = values[(i * 7 + 3) % values.len()];
        let k = [0i64, 1, -1, 7, -300, (1 << 31) - 1, -(1 << 31) + 1][i % 7];
        E::wide_add(&mut wide, x);
        E::acc_product(&mut acc, x, y);
        E::acc_scaled(&mut acc, y, k);
        E::acc_square(&mut squares, x);
        expected_sum += x;
        expected_acc += x * y + y * E::from_i64(k);
        expected_squares += x.square();
    }
    assert_eq!(E::wide_value(wide), expected_sum);
    assert_eq!(E::acc_value(acc), expected_acc);
    let mut merged = acc;
    E::acc_merge(&mut merged, squares);
    assert_eq!(E::acc_value(squares), expected_squares);
    assert_eq!(E::acc_value(merged), expected_acc + expected_squares);
}

#[test]
fn lazy_accumulators_match_reduced_arithmetic() {
    let mut rng = Rng(17);
    let max64 = Fp64::new(P64 - 1).unwrap();
    let mut xs: Vec<Fp64> = samples64(&mut rng, 2000)
        .into_iter()
        .map(Fp64::from_u64)
        .collect();
    xs.extend(std::iter::repeat_n(max64, 500));
    lazy_matches_reduced(&xs);
    let exts: Vec<Ext2> = xs
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| Ext2::new(c[0], c[1]))
        .collect();
    lazy_matches_reduced(&exts);
    let mut ys: Vec<Fp128> = samples128(&mut rng, 2000)
        .into_iter()
        .map(Fp128::from_u128)
        .collect();
    ys.extend(std::iter::repeat_n(-Fp128::ONE, 500));
    lazy_matches_reduced(&ys);
    for x in exts.iter().take(100) {
        assert_eq!(x.square(), *x * *x);
    }
}

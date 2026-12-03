//! FastBool hot loops.
//!
//! [`reference`] defines each kernel in plain portable Rust. [`dispatch`]
//! picks a backend at run time; protocol code calls the `dispatch`
//! functions and the generic field kernels in [`field`].
#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
pub(crate) mod avx512;
pub mod bits;
pub mod dispatch;
pub mod field;
#[cfg(target_arch = "aarch64")]
#[allow(unsafe_code)]
pub mod neon;
#[allow(unsafe_code)]
pub mod par;
pub mod planes;
pub mod reference;
#[allow(unsafe_code)]
pub mod sme;

pub use dispatch::{backend, force_backend, Backend};

#[cfg(test)]
mod tests {
    use super::reference::*;
    use fastbool_field::{Ext2, Field, Fp128, Fp64};

    fn words(n: usize, seed: u64) -> Vec<u64> {
        let mut s = seed;
        (0..n.div_ceil(64))
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                s
            })
            .collect()
    }

    fn ternary(len: usize, seed: u64) -> Vec<i8> {
        words(len * 2, seed)
            .iter()
            .flat_map(|w| (0..32).map(move |j| ((w >> (2 * j)) & 3) as i8))
            .take(len)
            .map(|x| [0, 1, -1, 0][x as usize])
            .collect()
    }

    #[test]
    fn first_layer_word_and_bit_paths_agree_with_dense_layer() {
        let n = 1 << 12;
        let w = words(n, 9);
        let bits: Vec<i64> = (0..n).map(|i| i64::from(bit(&w, i))).collect();
        for radix in [8, 64, 256] {
            let rows = 5;
            let coeffs = ternary(rows * radix, radix as u64);
            let mut fast = vec![0; rows * n / radix];
            first_layer(&w, n, radix, &coeffs, &mut fast);
            let mut slow = vec![0; rows * n / radix];
            dense_layer(1, 1, rows, radix, &coeffs, &bits, &mut slow);
            assert_eq!(fast, slow, "radix {radix}");
        }
    }

    #[test]
    fn hamming_tables_match_direct_distances() {
        let n = 1 << 12;
        let w = words(n, 3);
        let tables = hamming_tables(&w, n, 4);
        assert_eq!(tables.len(), 4);
        for (j, table) in tables.iter().enumerate() {
            let slices = 2usize << j;
            let len = n / slices;
            for u in 0..slices {
                for v in 0..slices {
                    let d = (0..len)
                        .filter(|&t| bit(&w, u * len + t) != bit(&w, v * len + t))
                        .count() as u64;
                    assert_eq!(table[u * slices + v], d);
                }
            }
        }
    }

    #[test]
    fn hamming_round_matches_dense_sum() {
        let n = 1 << 10;
        let w = words(n, 5);
        let tables = hamming_tables(&w, n, 3);
        let point = [
            Ext2::new(Fp64::from_u64(3), Fp64::from_u64(5)),
            Ext2::new(Fp64::from_u64(7), Fp64::from_u64(2)),
        ];
        for j in 0..3 {
            let mut weights = vec![Ext2::ONE];
            for &r in &point[..j] {
                weights = weights.iter().flat_map(|&x| [x - x * r, x * r]).collect();
            }
            let folded = materialize(&w, n, &weights);
            let half = folded.len() / 2;
            let (mut c0, mut c2) = (Ext2::ZERO, Ext2::ZERO);
            for t in 0..half {
                let (x0, x1) = (folded[t], folded[t + half]);
                c0 += x0 * (x0 - Ext2::ONE);
                c2 += (x1 - x0).square();
            }
            assert_eq!(hamming_round::<Fp64, Ext2>(&tables[j], &weights), (c0, c2));
        }
    }

    /// Run `f` once per available backend, restoring the default after.
    /// The override is process-wide, so a lock keeps tests that run in
    /// parallel from switching each other's backend.
    fn each_backend(mut f: impl FnMut(crate::Backend)) {
        static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        for b in crate::Backend::ALL {
            if b.available() {
                crate::force_backend(Some(b));
                f(b);
            }
        }
        crate::force_backend(None);
    }

    fn selector_bytes(len: usize, seed: u64) -> Vec<u8> {
        words(64 * (len.div_ceil(8) + 1), seed)
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .take(len)
            .collect()
    }

    fn ext(i: u64) -> Ext2 {
        Ext2::new(
            Fp64::from_u64(i.wrapping_mul(0x9e37_79b9_7f4a_7c15)),
            Fp64::from_u64(i.wrapping_mul(0xd134_2543_de82_ef95) | 1),
        )
    }

    #[test]
    fn every_backend_matches_the_reference() {
        use crate::dispatch;
        use crate::planes::{selectors_to_coeffs, TernaryPlanes};
        // Packing.
        let bytes: Vec<u8> = selector_bytes(5000, 1).iter().map(|b| b & 1).collect();
        let packed = pack_bytes(&bytes).unwrap();
        // First layer through planes, with odd row and block counts and
        // radices on both sides of the SME threshold.
        for (log_n, radix, groups, c_out) in [(12, 64usize, 2usize, 3usize), (14, 512, 3, 7), (16, 1024, 4, 43)] {
            let n = 1usize << log_n;
            let w = words(n, log_n as u64);
            let blocks = c_out.div_ceil(4);
            let sel = selector_bytes(groups * blocks * radix, radix as u64);
            let coeffs = selectors_to_coeffs(&sel, groups, c_out, 1, radix);
            let mut expected = vec![0; groups * c_out * n / radix];
            first_layer(&w, n, radix, &coeffs, &mut expected);
            let planes = TernaryPlanes::from_selectors(&sel, groups, c_out, radix);
            each_backend(|b| {
                let mut out = vec![7; expected.len()];
                dispatch::first_layer_planes(&planes, &w, &mut out);
                assert_eq!(out, expected, "{} radix {radix}", b.name());
                // An all-zero source gives zero rows.
                let zeros = vec![0u64; w.len()];
                dispatch::first_layer_planes(&planes, &zeros, &mut out);
                assert!(out.iter().all(|&x| x == 0), "{}", b.name());
            });
        }
        // Hamming tables at SME-eligible and ineligible block sizes.
        for (log_n, startup) in [(12, 3), (20, 7), (21, 5)] {
            let n = 1usize << log_n;
            let w = words(n, 11 + log_n as u64);
            let expected = hamming_tables(&w, n, startup);
            each_backend(|b| {
                assert_eq!(dispatch::hamming_tables(&w, n, startup), expected, "{}", b.name());
            });
        }
        // Materialize, including fewer than eight weights.
        for (log_n, count) in [(10, 2), (12, 8), (13, 4), (14, 128), (15, 32), (17, 256)] {
            let n = 1usize << log_n;
            for sparse in [false, true] {
                let mut w = words(n, 5);
                if sparse {
                    // Zero whole blocks so some groups of rows are all zero.
                    let tail_words = n / count / 64;
                    for (i, x) in w.iter_mut().enumerate() {
                        if (i / tail_words) % 3 != 0 || i % 5 == 0 {
                            *x = 0;
                        }
                    }
                }
                // Weights near the modulus stress the limb sums.
                let weights: Vec<Ext2> = (0..count as u64).map(|i| -ext(i + 1)).collect();
                let expected = materialize(&w, n, &weights);
                each_backend(|b| {
                    assert_eq!(dispatch::materialize(&w, n, &weights), expected, "{}", b.name());
                });
                let weights: Vec<Fp128> = (0..count as u64)
                    .map(|i| -Fp128::from_u64(i * 0x1234_5678_9abc + 1))
                    .collect();
                let expected = materialize(&w, n, &weights);
                each_backend(|b| {
                    assert_eq!(dispatch::materialize(&w, n, &weights), expected, "{}", b.name());
                });
            }
        }
        #[cfg(target_arch = "x86_64")]
        if crate::avx512::available() {
            for seed in 0..50u64 {
                let rows: [u64; 8] = std::array::from_fn(|i| words(64 * 8, seed)[i]);
                assert_eq!(crate::avx512::byte_columns(&rows), crate::bits::byte_columns(&rows));
            }
        }
        #[cfg(target_arch = "aarch64")]
        for seed in 0..50u64 {
            let rows: [u64; 8] = std::array::from_fn(|i| words(64 * 8, seed)[i]);
            assert_eq!(crate::neon::byte_columns(&rows), crate::bits::byte_columns(&rows));
        }
        // Dense integer layers, in the i32 range and beyond it.
        for scale in [1i64, 1 << 40] {
            let (groups, c_in, c_out, radix, next) = (2, 5, 3, 8, 6);
            let input: Vec<i64> = words(groups * c_in * radix * next * 64, 3)
                .iter()
                .take(groups * c_in * radix * next)
                .map(|&x| (x % 2001) as i64 - 1000)
                .map(|x| x * scale)
                .collect();
            let coeffs = ternary(groups * c_out * c_in * radix, 4);
            let mut expected = vec![0; groups * c_out * next];
            dense_layer(groups, c_in, c_out, radix, &coeffs, &input, &mut expected);
            each_backend(|b| {
                let mut out = vec![0; expected.len()];
                dispatch::dense_layer_i64(groups, c_in, c_out, radix, &coeffs, &input, &mut out);
                assert_eq!(out, expected, "{}", b.name());
                assert_eq!(dispatch::pack_bytes(&bytes).unwrap(), packed);
            });
        }
    }

    #[test]
    fn pattern_gather_matches_on_every_backend() {
        use crate::dispatch;
        // 16 slices of 8 bytes (the scalar fallback) and of 64 bytes.
        for n in [128usize, 1024] {
            let bytes: Vec<u8> = words(n, 21)
                .iter()
                .flat_map(|&w| (0..64).map(move |i| (w >> i & 1) as u8))
                .take(n)
                .collect();
            let expected = crate::bits::gather_patterns16(&bytes).unwrap();
            for (t, &p) in expected.iter().enumerate() {
                for u in 0..16 {
                    assert_eq!(u16::from(bytes[u * n / 16 + t]), p >> u & 1);
                }
            }
            let mut bad = bytes.clone();
            bad[n - 1] = 2;
            each_backend(|b| {
                assert_eq!(dispatch::gather_patterns16(&bytes).unwrap(), expected, "{}", b.name());
                assert!(dispatch::gather_patterns16(&bad).is_none(), "{}", b.name());
            });
        }
    }

    #[test]
    fn field_kernels_match_plain_arithmetic() {
        use crate::field::*;
        use crate::planes::selectors_to_coeffs;
        let xs: Vec<Ext2> = (0..64).map(ext).collect();
        let half = 32;
        let (mut c0, mut c2) = (Ext2::ZERO, Ext2::ZERO);
        for i in 0..half {
            c0 += xs[i] * (xs[i] - Ext2::ONE);
            c2 += (xs[i + half] - xs[i]) * (xs[i + half] - xs[i]);
        }
        assert_eq!(defect_coefficients(&xs), (c0, c2));
        let r = ext(999);
        let mut folded = xs.clone();
        let mut fused = xs.clone();
        fold(&mut folded, r);
        let next = fused_check(&mut fused, r);
        assert_eq!(folded, fused);
        assert_eq!(next, defect_coefficients(&folded));
        let c: Vec<Ext2> = (100..164).map(ext).collect();
        let (mut w0, mut w2) = (Ext2::ZERO, Ext2::ZERO);
        for a in 0..half {
            let (x, dx, dc) = (xs[a], xs[a + half] - xs[a], c[a + half] - c[a]);
            w0 += x * (x - Ext2::ONE + c[a]);
            w2 += dx * (dx + dc);
        }
        assert_eq!(weighted_defect_coefficients(&xs, &c), (w0, w2));
        // Eq-weighted defect over a split weight table.
        let high: Vec<Ext2> = (200..204).map(ext).collect();
        let low: Vec<Ext2> = (300..308).map(ext).collect();
        let mut q = [Ext2::ZERO; 3];
        for i in 0..half {
            let w = high[i / 8] * low[i % 8];
            let (x, d) = (xs[i], xs[i + half] - xs[i]);
            q[0] += w * x * (x - Ext2::ONE);
            q[1] += w * d * (x + x - Ext2::ONE);
            q[2] += w * d * d;
        }
        assert_eq!(eq_weighted_defect(&xs, &high, &low, true), q);
        assert_eq!(eq_weighted_defect(&xs, &high, &low, false), [q[0], Ext2::ZERO, q[2]]);
        let sub_high = &high[..2];
        let blocks = eq_weighted_q2_blocks(&xs, sub_high, &low, 2);
        assert_eq!(blocks.len(), 2);
        for (b, &got) in blocks.iter().enumerate() {
            let mut want = Ext2::ZERO;
            for i in 0..16 {
                let w = sub_high[i / 8] * low[i % 8];
                let d = xs[half + b * 16 + i] - xs[b * 16 + i];
                want += w * d * d;
            }
            assert_eq!(got, want);
        }
        // Contraction through selector bytes against i8 coefficients.
        let (groups, c_out, c_in, radix) = (3usize, 7usize, 2usize, 600usize);
        let sel = selector_bytes(groups * c_out.div_ceil(4) * c_in * radix, 8);
        let coeffs = selectors_to_coeffs(&sel, groups, c_out, c_in, radix);
        let boundary: Vec<Ext2> = (0..(groups * c_out) as u64).map(ext).collect();
        let mut expected = vec![Ext2::ZERO; groups * c_in * radix];
        for g in 0..groups {
            for o in 0..c_out {
                for i in 0..c_in {
                    for a in 0..radix {
                        let c = coeffs[((g * c_out + o) * c_in + i) * radix + a];
                        expected[(g * c_in + i) * radix + a] +=
                            boundary[g * c_out + o] * Ext2::from_i64(c.into());
                    }
                }
            }
        }
        let got = contract_selectors(&sel, groups, c_out, c_in, radix, &boundary, false);
        assert_eq!(got, expected);
        let summed = contract_selectors(&sel, groups, c_out, c_in, radix, &boundary, true);
        for (k, &v) in summed.iter().enumerate() {
            let total = (0..groups).fold(Ext2::ZERO, |acc, g| acc + expected[g * c_in * radix + k]);
            assert_eq!(v, total);
        }
        // Prefix contraction with large signed integers.
        let (channels, tail, radix) = (3, 16, 4);
        let prefix: Vec<i64> = words(channels * tail * radix * 64, 2)
            .iter()
            .take(channels * tail * radix)
            .map(|&x| x as i64 >> 2)
            .collect();
        let weights: Vec<Ext2> = (0..tail as u64).map(ext).collect();
        let h = prefix_contract::<Fp64, Ext2>(&prefix, channels, radix, &weights);
        for ch in 0..channels {
            for a in 0..radix {
                let mut v = Ext2::ZERO;
                for t in 0..tail {
                    v += weights[t] * Ext2::from_i64(prefix[(ch * tail + t) * radix + a]);
                }
                assert_eq!(h[ch * radix + a], v);
            }
        }
        assert_eq!(dot(&xs, &c), xs.iter().zip(&c).fold(Ext2::ZERO, |s, (&a, &b)| s + a * b));
    }

    fn fused_check(xs: &mut Vec<Ext2>, r: Ext2) -> (Ext2, Ext2) {
        crate::field::fold_defect(xs, r)
    }

    // Lengths that 4 does not divide take the unfused path; the fused one
    // would pair the wrong halves.
    #[test]
    fn fused_fold_matches_fold_then_defect_at_every_even_length() {
        for len in (2..=34).step_by(2) {
            let xs: Vec<Ext2> = (0..len as u64).map(ext).collect();
            let r = ext(7);
            let mut folded = xs.clone();
            crate::field::fold(&mut folded, r);
            let expected = crate::field::defect_coefficients(&folded);
            let mut fused = xs;
            assert_eq!(fused_check(&mut fused, r), expected, "length {len}");
            assert_eq!(fused, folded, "length {len}");
        }
    }

    #[test]
    #[should_panic(expected = "inconsistent ternary planes")]
    fn first_layer_rejects_a_truncated_plane() {
        let coeffs = vec![1i8; 2 * 512];
        let mut planes = crate::planes::TernaryPlanes::from_coeffs(&coeffs, 512);
        planes.negative.truncate(planes.words);
        let source = vec![!0u64; 8 * planes.words];
        let mut out = vec![0i64; 2 * 8];
        crate::dispatch::first_layer_planes(&planes, &source, &mut out);
    }

    #[test]
    #[should_panic(expected = "partial input block")]
    fn dense_layer_rejects_a_partial_block() {
        // One group, one channel in and out, radix 2, three inputs.
        let mut out = vec![0i64; 1];
        crate::field::dense_layer_i64(1, 1, 1, 2, &[1, 1], &[1, 2, 3], &mut out);
    }

    // A first layer whose length is not a whole number of blocks goes to
    // the reference, which rejects it, instead of dropping the tail.
    #[test]
    #[should_panic]
    fn first_layer_rejects_a_partial_block() {
        let words = vec![0u64, 1];
        let mut out = vec![0i64; 1];
        crate::dispatch::first_layer(&words, 65, 64, &[1i8; 64], &mut out);
    }
}

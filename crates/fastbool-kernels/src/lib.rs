//! FastBool hot loops.
//!
//! [`reference`] defines each kernel in plain portable Rust. [`dispatch`]
//! picks a backend at run time; protocol code calls the `dispatch`
//! functions and the generic field kernels in [`field`].
#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
pub(crate) mod avx2;
#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
pub(crate) mod avx512;
#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
pub(crate) mod avx512_ifma;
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
#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
mod x86;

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
                        if !(i / tail_words).is_multiple_of(3) || i % 5 == 0 {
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
    fn projections_handle_word_and_source_block_tails() {
        use crate::{dispatch, planes::TernaryPlanes, reference};
        // Exercise all four carry planes, the tail after a 512-word slice,
        // and the last source block after a full tile of eight.
        let radix = 513 * 64;
        let n = 9 * radix;
        let mut coeffs = vec![1; radix];
        coeffs.extend(ternary(radix, 37));
        let planes = TernaryPlanes::from_coeffs(&coeffs, radix);
        let mut source = words(n, 19);
        source[..513].fill(u64::MAX);
        let mut expected = vec![0; 18];
        reference::first_layer(&source, n, radix, &coeffs, &mut expected);
        each_backend(|backend| {
            let mut actual = vec![0; expected.len()];
            dispatch::first_layer_planes(&planes, &source, &mut actual);
            assert_eq!(actual, expected, "{}", backend.name());
        });
    }

    #[test]
    fn pattern_gather_matches_on_every_backend() {
        use crate::dispatch;
        // Include a half cache line, one full line and a final half line.
        for n in [128usize, 512, 1024, 1536] {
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
        // Fused fold + eq_weighted_q2_blocks and fold + eq_weighted_defect.
        let mut f_xs = xs.clone();
        fold(&mut f_xs, r);
        let sub_h2 = &high[..2];
        let low2 = &low[..4];
        let mut f_fused = xs.clone();
        let got_q2 = fold_eq_weighted_q2_blocks(&mut f_fused, r, sub_h2, low2, 2);
        assert_eq!(f_fused, f_xs);
        assert_eq!(got_q2, eq_weighted_q2_blocks(&f_xs, sub_h2, low2, 2));
        for lin in [false, true] {
            let mut f_def = xs.clone();
            let got_q = fold_eq_weighted_defect(&mut f_def, r, &high, low2, lin);
            assert_eq!(f_def, f_xs);
            assert_eq!(got_q, eq_weighted_defect(&f_xs, &high, low2, lin));
        }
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

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx512_ifma_matches_portable_on_ext2_and_fp128() {
        if !crate::avx512_ifma::available() {
            return;
        }
        fn check_field<E: Field>() {
            let edge = [E::ZERO, E::ONE, -E::ONE, -(E::ONE + E::ONE)];
            let make = |n: usize, seed: u64| -> Vec<E> {
                let mut state = seed;
                (0..n)
                    .map(|i| {
                        if i < edge.len() {
                            edge[i]
                        } else {
                            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                            let a = state;
                            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                            let b = state;
                            E::from_limb_sums([a & 0xFFFF_FFFF, a >> 32, b & 0xFFFF_FFFF, b >> 32])
                        }
                    })
                    .collect()
            };
            let r = make(5, 99)[4];
            for n in [4usize, 8, 12, 16, 20, 32, 136, 264] {
                let xs0 = make(n, 10 + n as u64);
                let cs0 = make(n, 100 + n as u64);
                let half = n / 2;
                let (lo, hi) = xs0.split_at(half);
                let mut a = xs0.clone();
                let mut b = xs0.clone();
                let (a_lo, a_hi) = a.split_at_mut(half);
                crate::avx512_ifma::fold_slice(a_lo, a_hi, r);
                a.truncate(half);
                for i in 0..half {
                    b[i] = E::fold_pair(b[i], b[i + half], r);
                }
                b.truncate(half);
                assert_eq!(a, b, "fold n={n}");

                let got_d = crate::avx512_ifma::defect_chunk(lo, hi);
                let mut sq = E::Acc::default();
                let mut lin = E::Wide::default();
                let mut dl = E::Acc::default();
                for (&x, &y) in lo.iter().zip(hi) {
                    E::acc_square(&mut sq, x);
                    E::wide_add(&mut lin, x);
                    E::acc_square(&mut dl, y - x);
                }
                assert_eq!(got_d, (E::acc_value(sq) - E::wide_value(lin), E::acc_value(dl)), "defect n={n}");

                let (clo, chi) = cs0.split_at(half);
                let got_wd = crate::avx512_ifma::weighted_defect_chunk(lo, hi, clo, chi);
                let mut c0 = E::Acc::default();
                let mut wl = E::Wide::default();
                let mut c2 = E::Acc::default();
                for i in 0..half {
                    let x = lo[i];
                    let dx = hi[i] - x;
                    let dc = chi[i] - clo[i];
                    E::acc_square(&mut c0, x);
                    E::acc_product(&mut c0, x, clo[i]);
                    E::wide_add(&mut wl, x);
                    E::acc_square(&mut c2, dx);
                    E::acc_product(&mut c2, dx, dc);
                }
                assert_eq!(got_wd, (E::acc_value(c0) - E::wide_value(wl), E::acc_value(c2)), "wdefect n={n}");

                if n % 4 == 0 {
                    let q = n / 4;
                    let mut x1 = xs0.clone();
                    let (lh, hh) = x1.split_at_mut(2 * q);
                    let (aa, bb) = lh.split_at_mut(q);
                    let (cc, dd) = hh.split_at(q);
                    let got_fd = crate::avx512_ifma::fold_defect_chunk(aa, bb, cc, dd, r);
                    x1.truncate(2 * q);
                    let mut x2 = xs0.clone();
                    for i in 0..2 * q {
                        x2[i] = E::fold_pair(x2[i], x2[i + 2 * q], r);
                    }
                    x2.truncate(2 * q);
                    assert_eq!(x1, x2, "fold_defect xs n={n}");
                    let (l2, h2) = x2.split_at(q);
                    assert_eq!(got_fd, crate::avx512_ifma::defect_chunk(l2, h2), "fold_defect coeff n={n}");

                    let low = make(q, 200 + n as u64);
                    let mut x3 = xs0.clone();
                    let (lh, hh) = x3.split_at_mut(2 * q);
                    let (aa, bb) = lh.split_at_mut(q);
                    let (cc, dd) = hh.split_at(q);
                    let got_fq2 = crate::avx512_ifma::fold_eq_q2_block(aa, bb, cc, dd, &low, r);
                    let got_eq2 = crate::avx512_ifma::eq_q2_block(l2, h2, &low);
                    let mut ref_a2 = E::Acc::default();
                    let mut ref_a0 = E::Acc::default();
                    for i in 0..q {
                        let d = h2[i] - l2[i];
                        E::acc_product(&mut ref_a0, low[i], l2[i].square() - l2[i]);
                        E::acc_product(&mut ref_a2, low[i], d.square());
                    }
                    assert_eq!(got_eq2, E::acc_value(ref_a2), "eq_q2 n={n}");
                    assert_eq!(got_fq2, E::acc_value(ref_a2), "fold_eq_q2 n={n}");

                    let got_ed = crate::avx512_ifma::eq_defect_block(l2, h2, &low);
                    assert_eq!(got_ed, (E::acc_value(ref_a0), E::acc_value(ref_a2)), "eq_defect n={n}");

                    let mut x4 = xs0.clone();
                    let (lh, hh) = x4.split_at_mut(2 * q);
                    let (aa, bb) = lh.split_at_mut(q);
                    let (cc, dd) = hh.split_at(q);
                    let got_fed = crate::avx512_ifma::fold_eq_defect_block(aa, bb, cc, dd, &low, r);
                    x4.truncate(2 * q);
                    assert_eq!(x4, x2, "fold_eq_defect xs n={n}");
                    assert_eq!(got_fed, got_ed, "fold_eq_defect coeff n={n}");

                    let t_lo_v = make(256, 300);
                    let t_hi_v = make(256, 400);
                    let t_lo: [E; 256] = t_lo_v.try_into().unwrap();
                    let t_hi: [E; 256] = t_hi_v.try_into().unwrap();
                    let one_minus_r = E::ONE - r;
                    let l_lo = t_lo.map(|x| one_minus_r * x);
                    let l_hi = t_hi.map(|x| one_minus_r * x);
                    let r_lo = t_lo.map(|x| r * x);
                    let r_hi = t_hi.map(|x| r * x);
                    let pat = |seed: u64| -> Vec<u16> {
                        let mut st = seed;
                        (0..q)
                            .map(|_| {
                                st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
                                (st >> 48) as u16
                            })
                            .collect()
                    };
                    let l0s = pat(501);
                    let h0s = pat(502);
                    let l1s = pat(503);
                    let h1s = pat(504);

                    let got_pq2 = crate::avx512_ifma::pair_q2_split16_block(&l0s, &h0s, &low, &t_lo, &t_hi);
                    let mut ref_pq2 = E::Acc::default();
                    for i in 0..q {
                        let (lu, hu) = (usize::from(l0s[i]), usize::from(h0s[i]));
                        let d = (t_lo[hu & 0xFF] - t_lo[lu & 0xFF]) + (t_hi[hu >> 8] - t_hi[lu >> 8]);
                        E::acc_product(&mut ref_pq2, low[i], d.square());
                    }
                    assert_eq!(got_pq2, E::acc_value(ref_pq2), "pair_q2_split16 n={n}");

                    let (got_xs, got_pfq2) = crate::par::collect_halves(
                        q,
                        q,
                        || E::ZERO,
                        |_, xlo, xhi| {
                            crate::avx512_ifma::pair_fold_q2_split16_block(
                                &l0s, &h0s, &l1s, &h1s, &low, &l_lo, &l_hi, &r_lo, &r_hi, xlo, xhi,
                            )
                        },
                        |a, b| a + b,
                    );
                    let mut ref_xs = vec![E::ZERO; 2 * q];
                    let mut ref_pf = E::Acc::default();
                    for i in 0..q {
                        let (l0, h0) = (usize::from(l0s[i]), usize::from(h0s[i]));
                        let (l1, h1) = (usize::from(l1s[i]), usize::from(h1s[i]));
                        let v0 = (l_lo[l0 & 0xFF] + l_hi[l0 >> 8]) + (r_lo[h0 & 0xFF] + r_hi[h0 >> 8]);
                        let v1 = (l_lo[l1 & 0xFF] + l_hi[l1 >> 8]) + (r_lo[h1 & 0xFF] + r_hi[h1 >> 8]);
                        ref_xs[i] = v0;
                        ref_xs[q + i] = v1;
                        E::acc_product(&mut ref_pf, low[i], (v1 - v0).square());
                    }
                    assert_eq!(got_xs, ref_xs, "pair_fold_q2 xs n={n}");
                    assert_eq!(got_pfq2, E::acc_value(ref_pf), "pair_fold_q2 sum n={n}");
                }
            }
        }
        check_field::<Ext2>();
        check_field::<Fp128>();
    }

    #[test]
    fn sme_dense_layer_handles_zero_groups() {
        assert!(!crate::sme::dense_layer_i64(0, 1, 1, 1, &[], &[], &mut []));
    }

    #[test]
    fn dot_and_dot_rows_match_scalar_across_backends() {
        fn check<E: Field>(mk: fn(u64) -> E) {
            for len in [0usize, 1, 7, 8, 9, 16, 31, 32, 300] {
                let a: Vec<E> = (0..len as u64).map(|i| mk(10 + i)).collect();
                let b: Vec<E> = (0..len as u64).map(|i| mk(500 + 3 * i)).collect();
                let expected = a.iter().zip(&b).fold(E::ZERO, |s, (&x, &y)| s + x * y);
                each_backend(|bk| {
                    assert_eq!(crate::field::dot(&a, &b), expected, "dot len={len} {bk:?}");
                });
            }
            for (n_rows, radix) in [(1, 8), (7, 16), (8, 8), (17, 32), (9, 140)] {
                let rows: Vec<E> = (0..(n_rows * radix) as u64).map(|i| mk(7 + i)).collect();
                let eq: Vec<E> = (0..radix as u64).map(|i| mk(900 + i)).collect();
                let expected: Vec<E> = rows
                    .chunks_exact(radix)
                    .map(|r| r.iter().zip(&eq).fold(E::ZERO, |s, (&x, &y)| s + x * y))
                    .collect();
                each_backend(|bk| {
                    let mut got = Vec::new();
                    crate::field::dot_rows(&rows, &eq, &mut got);
                    assert_eq!(got, expected, "dot_rows ({n_rows},{radix}) {bk:?}");
                });
            }
        }
        check::<Ext2>(ext);
        check::<Fp128>(|i| Fp128::from_u64(i.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x1234_5678) * Fp128::from_u64(i + 7));
    }

    #[test]
    fn selector_contraction_variants_match_across_backends() {
        fn check<E: Field>(mk: fn(u64) -> E) {
            // Cover narrow/non-multiple-of-32 widths, wide widths, partial output blocks,
            // and > 128 total blocks (testing u16 byte-limb batch flushing).
            let shapes = [
                (2usize, 3usize, 5usize, 8usize),   // partial block, width=40
                (3, 5, 7, 16),                      // width=112
                (4, 43, 43, 8),                     // upper-core shape, width=344
                (4, 17, 1, 2048),                   // wide core-0 shape
                (3, 180, 1, 64),                    // 3 * 45 = 135 > 128 blocks!
            ];
            for (groups, c_out, c_in, radix) in shapes {
                let blocks = c_out.div_ceil(4);
                let width = c_in * radix;
                let sel = selector_bytes(groups * blocks * width, 77 + groups as u64 + c_out as u64);
                let boundary: Vec<E> = (0..(groups * c_out) as u64).map(|i| mk(100 + i)).collect();
                let eq: Vec<E> = (0..radix as u64).map(|i| mk(700 + i)).collect();

                let mut ref_full: Option<Vec<E>> = None;
                let mut ref_sum: Option<Vec<E>> = None;
                let mut ref_groups_dot: Option<Vec<E>> = None;
                let mut ref_c0_dot: Option<E> = None;

                each_backend(|bk| {
                    let full = crate::field::contract_selectors(
                        &sel, groups, c_out, c_in, radix, &boundary, false,
                    );
                    let sum = crate::field::contract_selectors(
                        &sel, groups, c_out, c_in, radix, &boundary, true,
                    );
                    let groups_dot = crate::field::contract_selectors_dot_groups(
                        &sel, groups, c_out, c_in, radix, &boundary, &eq,
                    );
                    let expected_gd: Vec<E> = full
                        .chunks_exact(radix)
                        .map(|ch| ch.iter().zip(&eq).fold(E::ZERO, |s, (&a, &b)| s + a * b))
                        .collect();
                    assert_eq!(groups_dot, expected_gd, "dot_groups vs full {bk:?}");
                    if let Some(rf) = &ref_full {
                        assert_eq!(
                            &full, rf,
                            "contract(false) ({groups},{c_out},{c_in},{radix}) {bk:?}"
                        );
                    } else {
                        ref_full = Some(full);
                    }
                    if let Some(rs) = &ref_sum {
                        assert_eq!(
                            &sum, rs,
                            "contract(true) ({groups},{c_out},{c_in},{radix}) {bk:?}"
                        );
                    } else {
                        ref_sum = Some(sum);
                    }
                    if let Some(rgd) = &ref_groups_dot {
                        assert_eq!(
                            &groups_dot, rgd,
                            "dot_groups ({groups},{c_out},{c_in},{radix}) {bk:?}"
                        );
                    } else {
                        ref_groups_dot = Some(groups_dot);
                    }
                    if c_in == 1 {
                        let lo_len = radix.min(16);
                        let hi_len = radix / lo_len;
                        let eq_hi: Vec<E> = (0..hi_len as u64).map(|i| mk(300 + i)).collect();
                        let eq_lo: Vec<E> = (0..lo_len as u64).map(|i| mk(400 + i)).collect();
                        let rs = ref_sum.as_ref().unwrap();
                        let mut expected = E::ZERO;
                        for (h, &wh) in eq_hi.iter().enumerate() {
                            let mut sub = E::ZERO;
                            for (l, &wl) in eq_lo.iter().enumerate() {
                                sub += wl * rs[h * lo_len + l];
                            }
                            expected += wh * sub;
                        }
                        if let Some(rc) = ref_c0_dot {
                            assert_eq!(expected, rc);
                        } else {
                            ref_c0_dot = Some(expected);
                        }
                        let got = crate::field::contract_selectors_dot(
                            &sel, groups, c_out, radix, &boundary, &eq_hi, &eq_lo,
                        );
                        assert_eq!(got, expected, "dot_c0 ({groups},{c_out},{radix}) {bk:?}");
                        let got_s = crate::field::contract_selectors_dot_streaming(
                            groups,
                            c_out,
                            radix,
                            &boundary,
                            &eq_hi,
                            &eq_lo,
                            || (),
                            |_, gb_len, start, len, dst| {
                                for gb in 0..gb_len {
                                    dst[gb * len..(gb + 1) * len]
                                        .copy_from_slice(&sel[gb * radix + start..][..len]);
                                }
                            },
                        );
                        assert_eq!(
                            got_s, expected,
                            "dot_c0_stream ({groups},{c_out},{radix}) {bk:?}"
                        );
                    }
                });
            }
        }
        check::<Ext2>(ext);
        check::<Fp128>(|i| Fp128::from_u64(i.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0xabcdef01) * Fp128::from_u64(i + 13));
    }

    #[test]
    fn i16_first_layer_dense_and_prefix_match_i64_across_backends() {
        use crate::dispatch;
        use crate::field::{prefix_contract, prefix_contract_i16};
        use crate::planes::{selectors_to_coeffs, TernaryPlanes};

        // 1. first_layer_planes_i16: radices on both sides of SME threshold, odd rows,
        // non-multiple-of-32 block counts, all-zero blocks, and hybrid-sized blocks.
        for (blocks, radix, groups, c_out) in [
            (9usize, 64usize, 2usize, 3usize),
            (35, 512, 3, 7),
            (65, 1024, 4, 17),
            (544, 512, 2, 19),
        ] {
            let n = blocks * radix;
            let mut w = words(n, (blocks + radix) as u64);
            // Zero a full 32-block span when present to exercise the SME2 zero-skip path.
            if blocks >= 64 {
                let row_words = radix / 64;
                w[32 * row_words..64 * row_words].fill(0);
            }
            let sel = selector_bytes(groups * c_out.div_ceil(4) * radix, radix as u64 + 3);
            let coeffs = selectors_to_coeffs(&sel, groups, c_out, 1, radix);
            let mut expected = vec![0i64; groups * c_out * blocks];
            first_layer(&w, n, radix, &coeffs, &mut expected);
            let planes = TernaryPlanes::from_selectors(&sel, groups, c_out, radix);
            assert!(planes.max_abs_bound() <= i16::MAX as u64);
            each_backend(|b| {
                let mut out = vec![123i16; expected.len()];
                dispatch::first_layer_planes_i16(&planes, &w, &mut out);
                let widened: Vec<i64> = out.iter().map(|&x| i64::from(x)).collect();
                assert_eq!(widened, expected, "first_layer_i16 {} ({blocks},{radix})", b.name());
                let zeros = vec![0u64; w.len()];
                dispatch::first_layer_planes_i16(&planes, &zeros, &mut out);
                assert!(out.iter().all(|&x| x == 0), "zeros {}", b.name());
            });
        }

        // Extreme i16 boundary: pos_count = 32767, neg_count = 32767 (total chunk count = 65534 > i16::MAX).
        {
            let radix = 65536usize;
            let words_per_row = radix / 64;
            let mut coeffs = vec![0i8; radix];
            coeffs[..32767].fill(1);
            coeffs[32767..65534].fill(-1);
            let planes = TernaryPlanes::from_coeffs(&coeffs, radix);
            assert_eq!(planes.max_abs_bound(), 32767);
            // Block 0: all 1s on +1 positions -> +32767; Block 1: all 1s on -1 positions -> -32767;
            // Block 2: all 1s -> 0; Block 3: all 0s -> 0.
            let mut src = vec![0u64; 4 * words_per_row];
            for i in 0..32767 {
                src[i / 64] |= 1u64 << (i % 64);
            }
            for i in 32767..65534 {
                src[words_per_row + i / 64] |= 1u64 << (i % 64);
            }
            src[2 * words_per_row..3 * words_per_row].fill(u64::MAX);
            each_backend(|b| {
                let mut out = vec![0i16; 4];
                dispatch::first_layer_planes_i16(&planes, &src, &mut out);
                assert_eq!(out, [32767, -32767, 0, 0], "extreme i16 {}", b.name());
            });
        }

        // 2. dense_layer_i16_to_i64: fast path (including i16::MIN/MAX) and i32-overflow fallback.
        for (groups, c_in, c_out, radix, next) in [
            (2usize, 5usize, 7usize, 8usize, 6usize),
            (4, 17, 19, 16, 35),
            (2, 43, 43, 64, 33),
            (1, 3, 2, 7, 5),
        ] {
            let input: Vec<i16> = words(groups * c_in * radix * next * 64, (c_in + radix) as u64)
                .iter()
                .take(groups * c_in * radix * next)
                .enumerate()
                .map(|(i, &x)| match i % 17 {
                    0 => i16::MIN,
                    1 => i16::MAX,
                    _ => x as i16,
                })
                .collect();
            let coeffs = ternary(groups * c_out * c_in * radix, 13 + radix as u64);
            let mut expected = vec![0i64; groups * c_out * next];
            dense_layer_i16_to_i64(groups, c_in, c_out, radix, &coeffs, &input, &mut expected);
            each_backend(|b| {
                let mut out = vec![0i64; expected.len()];
                dispatch::dense_layer_i16_to_i64(groups, c_in, c_out, radix, &coeffs, &input, &mut out);
                assert_eq!(out, expected, "dense_i16 {} ({groups},{c_in},{c_out},{radix},{next})", b.name());
            });
        }
        // Overflow fallback: 32768 * k >= 2^31.
        {
            let radix = 70_000usize;
            let input = vec![i16::MAX; radix];
            let coeffs = vec![1i8; radix];
            let expected = vec![i64::from(i16::MAX) * radix as i64];
            each_backend(|b| {
                let mut out = vec![0i64; 1];
                dispatch::dense_layer_i16_to_i64(1, 1, 1, radix, &coeffs, &input, &mut out);
                assert_eq!(out, expected, "dense_i16 overflow fallback {}", b.name());
            });
        }

        // 3. prefix_contract_i16 across radices, tails, extreme values, Ext2 & Fp128.
        for (channels, tail, radix) in [
            (3usize, 1usize, 8usize),
            (4, 17, 16),
            (3, 35, 64),
            (2, 130, 128),
            (3, 19, 13),
            (2, 9, 3),
        ] {
            let prefix_i16: Vec<i16> = words(channels * tail * radix * 64, (tail + radix) as u64)
                .iter()
                .take(channels * tail * radix)
                .enumerate()
                .map(|(i, &x)| match i % 13 {
                    0 => i16::MIN,
                    1 => i16::MAX,
                    _ => x as i16,
                })
                .collect();
            let prefix_i64: Vec<i64> = prefix_i16.iter().map(|&x| i64::from(x)).collect();
            let w_ext2: Vec<Ext2> = (0..tail as u64).map(|i| ext(50 + i)).collect();
            let w_fp128: Vec<Fp128> = (0..tail as u64)
                .map(|i| -Fp128::from_u64(i.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x55aa_1234))
                .collect();
            let exp_ext2 = prefix_contract::<Fp64, Ext2>(&prefix_i64, channels, radix, &w_ext2);
            let exp_fp128 = prefix_contract::<Fp128, Fp128>(&prefix_i64, channels, radix, &w_fp128);
            each_backend(|b| {
                let got_ext2 =
                    prefix_contract_i16::<Fp64, Ext2>(&prefix_i16, channels, radix, &w_ext2);
                assert_eq!(got_ext2, exp_ext2, "prefix_i16 Ext2 {} ({channels},{tail},{radix})", b.name());
                let got_fp128 =
                    prefix_contract_i16::<Fp128, Fp128>(&prefix_i16, channels, radix, &w_fp128);
                assert_eq!(got_fp128, exp_fp128, "prefix_i16 Fp128 {} ({channels},{tail},{radix})", b.name());
            });
        }
    }

    #[test]
    #[should_panic(expected = "max_abs_bound")]
    fn first_layer_i16_rejects_unbounded_plane() {
        let radix = 32768usize;
        let coeffs = vec![1i8; radix];
        let planes = crate::planes::TernaryPlanes::from_coeffs(&coeffs, radix);
        assert_eq!(planes.max_abs_bound(), 32768);
        let source = vec![u64::MAX; radix / 64];
        let mut out = vec![0i16; 1];
        crate::dispatch::first_layer_planes_i16(&planes, &source, &mut out);
    }
}

//! FastBool hot loops.
//!
//! [`reference`] defines each kernel in portable Rust. [`dispatch`] picks a
//! backend at run time; protocol code calls the `dispatch` functions.
pub mod dispatch;
pub mod reference;

pub use dispatch::{backend, force_backend, Backend};

#[cfg(test)]
mod tests {
    use super::reference::*;
    use fastbool_field::{Ext2, Field, Fp64};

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
}

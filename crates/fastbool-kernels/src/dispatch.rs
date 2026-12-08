//! Backend selection for the hot loops.
//!
//! - [`Backend::Reference`]: the plain definitions in [`crate::reference`].
//! - [`Backend::Portable`]: optimized portable Rust (bit planes, subset
//!   tables, unreduced field sums).
//! - [`Backend::Neon`]: `Portable` with AArch64 NEON popcount kernels for
//!   the first layer and the XOR Gram.
//! - [`Backend::Sme2`]: `Neon` with SME2 outer-product kernels for the
//!   first layer and the XOR Gram, where the shapes allow.
//!
//! Selection order: a backend forced with [`force_backend`], then the
//! `FASTBOOL_BACKEND` environment variable, then the best available one.
//!
//! # Threads
//!
//! The first layer and the XOR Gram split their work into chunks with
//! [`crate::par`]. Under [`Backend::Sme2`], the XOR Gram runs every chunk on
//! SME2, while the first layer runs on SME2 up to five threads and switches to
//! dynamic SME2 + NEON work-stealing at `threads >= 6` (with at least 512
//! source blocks) so idle performance cores assist while the SME2 units stay
//! saturated. Under both [`Backend::Sme2`] and [`Backend::Avx512`], parallel
//! first-layer chunks write directly into `out` at row stride without a local
//! copy buffer.
use crate::planes::TernaryPlanes;
use crate::{bits, field, par, reference};
use fastbool_field::{ExtensionField, Field, PrimeField};
use std::ops::{AddAssign, SubAssign};
use std::sync::atomic::{AtomicU8, Ordering};

/// A kernel implementation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Backend {
    /// Portable Rust from [`crate::reference`].
    Reference,
    /// Optimized portable Rust.
    Portable,
    /// AArch64 NEON.
    Neon,
    /// AArch64 SME2 with a 512-bit streaming vector length.
    Sme2,
    /// x86-64 AVX-512 (F/BW/DQ/VL, VPOPCNTDQ, VNNI, BITALG, VBMI).
    Avx512,
    /// x86-64 AVX2 with POPCNT and BMI2.
    Avx2,
}

impl Backend {
    /// Every backend, most preferred first.
    pub const ALL: [Backend; 6] = [
        Backend::Sme2,
        Backend::Neon,
        Backend::Avx512,
        Backend::Avx2,
        Backend::Portable,
        Backend::Reference,
    ];

    /// The name used in reports and in `FASTBOOL_BACKEND`.
    pub fn name(self) -> &'static str {
        match self {
            Backend::Reference => "reference",
            Backend::Portable => "portable",
            Backend::Neon => "neon",
            Backend::Sme2 => "sme2",
            Backend::Avx512 => "avx512",
            Backend::Avx2 => "avx2",
        }
    }

    /// The backend with this name.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|b| b.name() == name)
    }

    /// Whether this machine can run the backend.
    pub fn available(self) -> bool {
        match self {
            Backend::Reference | Backend::Portable => true,
            Backend::Neon => cfg!(target_arch = "aarch64"),
            Backend::Sme2 => cfg!(target_arch = "aarch64") && crate::sme::available(),
            #[cfg(target_arch = "x86_64")]
            Backend::Avx2 => crate::avx2::available(),
            #[cfg(not(target_arch = "x86_64"))]
            Backend::Avx2 => false,
            Backend::Avx512 => {
                #[cfg(target_arch = "x86_64")]
                {
                    crate::avx512::available()
                }
                #[cfg(not(target_arch = "x86_64"))]
                {
                    false
                }
            }
        }
    }

    fn code(self) -> u8 {
        match self {
            Backend::Reference => 1,
            Backend::Portable => 2,
            Backend::Neon => 3,
            Backend::Sme2 => 4,
            Backend::Avx512 => 5,
            Backend::Avx2 => 6,
        }
    }

    fn from_code(code: u8) -> Option<Self> {
        Self::ALL.into_iter().find(|b| b.code() == code)
    }
}

/// 0 means no override.
static FORCED: AtomicU8 = AtomicU8::new(0);

/// Force every kernel call onto `backend`, or clear the override with
/// `None`. This is a process-wide setting for tests and benchmarks.
///
/// # Panics
///
/// Panics if the backend is not available on this machine.
pub fn force_backend(backend: Option<Backend>) {
    if let Some(b) = backend {
        assert!(b.available(), "backend {} is not available", b.name());
    }
    FORCED.store(backend.map_or(0, Backend::code), Ordering::SeqCst);
}

/// The backend kernel calls use now.
///
/// # Panics
///
/// Panics if `FASTBOOL_BACKEND` names an unknown or unavailable backend: a
/// benchmark that silently ran a different backend would mislead.
pub fn backend() -> Backend {
    if let Some(b) = Backend::from_code(FORCED.load(Ordering::SeqCst)) {
        return b;
    }
    if let Ok(name) = std::env::var("FASTBOOL_BACKEND") {
        let b = Backend::from_name(&name)
            .unwrap_or_else(|| panic!("FASTBOOL_BACKEND={name} is not a known backend"));
        assert!(b.available(), "FASTBOOL_BACKEND={name} is not available");
        return b;
    }
    Backend::ALL
        .into_iter()
        .find(|b| b.available())
        .expect("the reference backend is always available")
}

/// Pack a byte-per-bit source; `None` if a byte is not 0 or 1.
pub fn pack_bytes(bytes: &[u8]) -> Option<Vec<u64>> {
    match backend() {
        Backend::Reference => reference::pack_bytes(bytes),
        #[cfg(target_arch = "aarch64")]
        Backend::Neon | Backend::Sme2 => crate::neon::pack_bytes(bytes),
        #[cfg(target_arch = "x86_64")]
        Backend::Avx512 => crate::avx512::pack_bytes(bytes),
        #[cfg(target_arch = "x86_64")]
        Backend::Avx2 => crate::avx2::pack_bytes(bytes),
        _ => bits::pack_bytes(bytes),
    }
}

/// See [`bits::gather_patterns`].
pub fn gather_patterns(bytes: &[u8]) -> Option<Vec<u8>> {
    match backend() {
        #[cfg(target_arch = "aarch64")]
        Backend::Neon | Backend::Sme2 => crate::neon::gather_patterns(bytes),
        #[cfg(target_arch = "x86_64")]
        Backend::Avx512 => crate::avx512::gather_patterns(bytes),
        #[cfg(target_arch = "x86_64")]
        Backend::Avx2 => crate::avx2::gather_patterns(bytes),
        _ => bits::gather_patterns(bytes),
    }
}

/// See [`bits::gather_patterns16`].
pub fn gather_patterns16(bytes: &[u8]) -> Option<Vec<u16>> {
    match backend() {
        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
        Backend::Sme2 => crate::sme::gather_patterns16(bytes),
        #[cfg(all(target_arch = "aarch64", not(target_os = "macos")))]
        Backend::Sme2 => crate::neon::gather_patterns16(bytes),
        #[cfg(target_arch = "aarch64")]
        Backend::Neon => crate::neon::gather_patterns16(bytes),
        #[cfg(target_arch = "x86_64")]
        Backend::Avx512 => crate::avx512::gather_patterns16(bytes),
        #[cfg(target_arch = "x86_64")]
        Backend::Avx2 => crate::avx2::gather_patterns16(bytes),
        _ => bits::gather_patterns16(bytes),
    }
}

/// See [`reference::first_layer`]; the caller supplies the rows as planes.
///
/// With several threads, [`Backend::Sme2`] and [`Backend::Avx512`] write
/// strided directly into `out`; the other backends write each chunk to a local
/// buffer and copy it into its columns of `out`.
pub fn first_layer_planes(planes: &TernaryPlanes, source: &[u64], out: &mut [i64]) {
    match backend() {
        Backend::Reference | Backend::Portable => {
            first_layer_chunks(planes, source, out, &|s, o| {
                crate::planes::first_layer_planes(planes, s, o)
            })
        }
        #[cfg(target_arch = "aarch64")]
        Backend::Sme2 if crate::sme::supports_first_layer(planes.words * 64) => {
            let sme = crate::sme::FirstLayer::new(planes);
            let words = planes.words;
            assert!(words > 0 && source.len().is_multiple_of(words));
            let blocks = source.len() / words;
            #[cfg(all(target_os = "macos", feature = "parallel"))]
            if par::threads() >= 6 && blocks >= 512 {
                sme.run_hybrid(planes, source, out);
                return;
            }
            let chunk = par::chunk_len(blocks, 32, 32);
            if chunk >= blocks {
                sme.run(source, out);
            } else {
                par::column_chunks(out, planes.rows, blocks, chunk, |range, columns| {
                    sme.run_columns(
                        planes,
                        &source[range.start * words..range.end * words],
                        columns,
                    );
                });
            }
        }
        #[cfg(target_arch = "aarch64")]
        Backend::Neon | Backend::Sme2 => first_layer_chunks(planes, source, out, &|s, o| {
            crate::neon::first_layer_planes(planes, s, o)
        }),
        #[cfg(target_arch = "x86_64")]
        Backend::Avx512 => {
            let words = planes.words;
            assert!(words > 0 && source.len().is_multiple_of(words));
            let blocks = source.len() / words;
            let chunk = par::chunk_len(blocks, 32, 32);
            if chunk >= blocks {
                crate::avx512::first_layer_planes(planes, source, out);
            } else {
                par::column_chunks(out, planes.rows, blocks, chunk, |range, columns| {
                    crate::avx512::first_layer_planes_columns(
                        planes,
                        &source[range.start * words..range.end * words],
                        columns,
                    );
                });
            }
        }
        #[cfg(target_arch = "x86_64")]
        Backend::Avx2 => first_layer_chunks(planes, source, out, &|s, o| {
            crate::avx2::first_layer_planes(planes, s, o)
        }),
        // Backends this target does not build.
        _ => first_layer_chunks(planes, source, out, &|s, o| {
            crate::planes::first_layer_planes(planes, s, o)
        }),
    }
}

/// [`first_layer_planes`] writing exact `i16` outputs.
///
/// # Panics
///
/// Panics if `planes.max_abs_bound() > i16::MAX as u64`.
pub fn first_layer_planes_i16(planes: &TernaryPlanes, source: &[u64], out: &mut [i16]) {
    assert!(
        planes.max_abs_bound() <= i16::MAX as u64,
        "first_layer_planes_i16 requires max_abs_bound <= i16::MAX"
    );
    match backend() {
        Backend::Reference | Backend::Portable => {
            first_layer_chunks_i16(planes, source, out, &|s, o| {
                crate::planes::first_layer_planes_i16_checked(planes, s, o)
            })
        }
        #[cfg(target_arch = "aarch64")]
        Backend::Sme2 if crate::sme::supports_first_layer(planes.words * 64) => {
            let sme = crate::sme::FirstLayer::new(planes);
            let words = planes.words;
            assert!(words > 0 && source.len().is_multiple_of(words));
            let blocks = source.len() / words;
            #[cfg(all(target_os = "macos", feature = "parallel"))]
            if par::threads() >= 6 && blocks >= 512 {
                sme.run_hybrid_i16(planes, source, out);
                return;
            }
            let chunk = par::chunk_len(blocks, 32, 32);
            if chunk >= blocks {
                sme.run_i16(source, out);
            } else {
                par::column_chunks(out, planes.rows, blocks, chunk, |range, columns| {
                    sme.run_columns_i16(
                        planes,
                        &source[range.start * words..range.end * words],
                        columns,
                    );
                });
            }
        }
        #[cfg(target_arch = "aarch64")]
        Backend::Neon | Backend::Sme2 => {
            let words = planes.words;
            assert!(words > 0 && source.len().is_multiple_of(words));
            let blocks = source.len() / words;
            let chunk = par::chunk_len(blocks, 32, 32);
            if chunk >= blocks {
                crate::neon::first_layer_planes_i16(planes, source, out);
            } else {
                par::column_chunks(out, planes.rows, blocks, chunk, |range, columns| {
                    crate::neon::first_layer_planes_columns_i16(
                        planes,
                        &source[range.start * words..range.end * words],
                        columns,
                    );
                });
            }
        }
        #[cfg(target_arch = "x86_64")]
        Backend::Avx512 => {
            let words = planes.words;
            assert!(words > 0 && source.len().is_multiple_of(words));
            let blocks = source.len() / words;
            let chunk = par::chunk_len(blocks, 32, 32);
            if chunk >= blocks {
                crate::avx512::first_layer_planes_i16(planes, source, out);
            } else {
                par::column_chunks(out, planes.rows, blocks, chunk, |range, columns| {
                    crate::avx512::first_layer_planes_columns_i16(
                        planes,
                        &source[range.start * words..range.end * words],
                        columns,
                    );
                });
            }
        }
        #[cfg(target_arch = "x86_64")]
        Backend::Avx2 => first_layer_chunks_i16(planes, source, out, &|s, o| {
            crate::avx2::first_layer_planes_i16(planes, s, o)
        }),
        // Backends this target does not build.
        _ => first_layer_chunks_i16(planes, source, out, &|s, o| {
            crate::planes::first_layer_planes_i16_checked(planes, s, o)
        }),
    }
}

fn first_layer_chunks_i16(
    planes: &TernaryPlanes,
    source: &[u64],
    out: &mut [i16],
    kernel: &(dyn Fn(&[u64], &mut [i16]) + Sync),
) {
    let words = planes.words;
    assert!(words > 0 && source.len().is_multiple_of(words));
    let blocks = source.len() / words;
    let chunk = par::chunk_len(blocks, 32, 32);
    if chunk >= blocks {
        return kernel(source, out);
    }
    par::column_chunks(out, planes.rows, blocks, chunk, |range, columns| {
        let len = range.len();
        let mut local = vec![0i16; planes.rows * len];
        kernel(&source[range.start * words..range.end * words], &mut local);
        for (row, values) in local.chunks_exact(len).enumerate() {
            columns.row(row).copy_from_slice(values);
        }
    });
}

/// Run `kernel` on chunks of source blocks. With several threads, each
/// chunk writes its outputs to a local buffer and then copies them into its
/// columns of `out`.
fn first_layer_chunks(
    planes: &TernaryPlanes,
    source: &[u64],
    out: &mut [i64],
    kernel: &(dyn Fn(&[u64], &mut [i64]) + Sync),
) {
    let words = planes.words;
    assert!(words > 0 && source.len().is_multiple_of(words));
    let blocks = source.len() / words;
    let chunk = par::chunk_len(blocks, 32, 32);
    if chunk >= blocks {
        return kernel(source, out);
    }
    par::column_chunks(out, planes.rows, blocks, chunk, |range, columns| {
        let len = range.len();
        let mut local = vec![0i64; planes.rows * len];
        kernel(&source[range.start * words..range.end * words], &mut local);
        for (row, values) in local.chunks_exact(len).enumerate() {
            columns.row(row).copy_from_slice(values);
        }
    });
}

/// See [`reference::first_layer`].
pub fn first_layer(words: &[u64], n: usize, radix: usize, coeffs: &[i8], out: &mut [i64]) {
    match backend() {
        Backend::Reference => reference::first_layer(words, n, radix, coeffs, out),
        _ if radix.is_multiple_of(64) && n.is_multiple_of(radix) => {
            let planes = TernaryPlanes::from_coeffs(coeffs, radix);
            first_layer_planes(&planes, &words[..n / 64], out)
        }
        _ => reference::first_layer(words, n, radix, coeffs, out),
    }
}

/// See [`reference::dense_layer`].
pub fn dense_layer<T>(
    groups: usize,
    c_in: usize,
    c_out: usize,
    radix: usize,
    coeffs: &[i8],
    input: &[T],
    out: &mut [T],
) where
    T: Copy + Default + AddAssign + SubAssign + Send + Sync,
{
    reference::dense_layer(groups, c_in, c_out, radix, coeffs, input, out)
}

/// See [`reference::dense_layer`] on exact integers.
pub fn dense_layer_i64(
    groups: usize,
    c_in: usize,
    c_out: usize,
    radix: usize,
    coeffs: &[i8],
    input: &[i64],
    out: &mut [i64],
) {
    match backend() {
        Backend::Reference => {
            reference::dense_layer(groups, c_in, c_out, radix, coeffs, input, out)
        }
        #[cfg(target_arch = "aarch64")]
        Backend::Sme2 => {
            if !crate::sme::dense_layer_i64(groups, c_in, c_out, radix, coeffs, input, out) {
                crate::neon::dense_layer_i64(groups, c_in, c_out, radix, coeffs, input, out);
            }
        }
        #[cfg(target_arch = "aarch64")]
        Backend::Neon => {
            crate::neon::dense_layer_i64(groups, c_in, c_out, radix, coeffs, input, out)
        }
        #[cfg(target_arch = "x86_64")]
        Backend::Avx512 => {
            crate::avx512::dense_layer_i64(groups, c_in, c_out, radix, coeffs, input, out)
        }
        #[cfg(target_arch = "x86_64")]
        Backend::Avx2 => crate::avx2::dense_layer_i64(groups, c_in, c_out, radix, coeffs, input, out),
        _ => field::dense_layer_i64(groups, c_in, c_out, radix, coeffs, input, out),
    }
}

/// See [`reference::dense_layer_i16_to_i64`] on narrow `i16` inputs.
pub fn dense_layer_i16_to_i64(
    groups: usize,
    c_in: usize,
    c_out: usize,
    radix: usize,
    coeffs: &[i8],
    input: &[i16],
    out: &mut [i64],
) {
    match backend() {
        Backend::Reference => {
            reference::dense_layer_i16_to_i64(groups, c_in, c_out, radix, coeffs, input, out)
        }
        #[cfg(target_arch = "aarch64")]
        Backend::Sme2 => {
            if !crate::sme::dense_layer_i16_to_i64(groups, c_in, c_out, radix, coeffs, input, out) {
                crate::neon::dense_layer_i16_to_i64(groups, c_in, c_out, radix, coeffs, input, out);
            }
        }
        #[cfg(target_arch = "aarch64")]
        Backend::Neon => {
            crate::neon::dense_layer_i16_to_i64(groups, c_in, c_out, radix, coeffs, input, out)
        }
        #[cfg(target_arch = "x86_64")]
        Backend::Avx512 => {
            crate::avx512::dense_layer_i16_to_i64(groups, c_in, c_out, radix, coeffs, input, out)
        }
        #[cfg(target_arch = "x86_64")]
        Backend::Avx2 => {
            crate::avx2::dense_layer_i16_to_i64(groups, c_in, c_out, radix, coeffs, input, out)
        }
        _ => field::dense_layer_i16_to_i64(groups, c_in, c_out, radix, coeffs, input, out),
    }
}

/// See [`reference::xor_gram`].
///
/// With several threads, each chunk of words computes the distances
/// between the rows restricted to those words, and the chunks' tables add
/// up to the result.
pub fn xor_gram(blocks: &[&[u64]]) -> Vec<u64> {
    let gram: &(dyn Fn(&[&[u64]]) -> Vec<u64> + Sync) = match backend() {
        Backend::Reference => return reference::xor_gram(blocks),
        Backend::Portable => &bits::xor_gram,
        #[cfg(target_arch = "aarch64")]
        Backend::Sme2 => {
            &|rows| crate::sme::xor_gram(rows).unwrap_or_else(|| crate::neon::xor_gram(rows))
        }
        #[cfg(target_arch = "aarch64")]
        Backend::Neon => &crate::neon::xor_gram,
        #[cfg(target_arch = "x86_64")]
        Backend::Avx512 => &crate::avx512::xor_gram,
        #[cfg(target_arch = "x86_64")]
        Backend::Avx2 => &crate::avx2::xor_gram,
        // Backends this target does not build.
        _ => &bits::xor_gram,
    };
    let (count, words) = (blocks.len(), blocks.first().map_or(0, |b| b.len()));
    // The SME2 kernel takes whole strips of 128 words and rows of at most
    // `XOR_GRAM_MAX_WORDS`; longer rows are split even on one thread.
    let min_words = if backend() == Backend::Sme2 && count >= 128 {
        words.div_ceil(par::threads().min(8))
    } else {
        128
    };
    let chunk = par::chunk_len(words, min_words.max(128), 128).min(1 << 25);
    if chunk >= words {
        return gram(blocks);
    }
    par::map_reduce(
        words,
        chunk,
        || vec![0u64; count * count],
        |range| {
            let rows: Vec<&[u64]> = blocks.iter().map(|b| &b[range.clone()]).collect();
            gram(&rows)
        },
        |mut a, b| {
            for (x, y) in a.iter_mut().zip(b) {
                *x += y;
            }
            a
        },
    )
}

/// See [`reference::hamming_tables`]; the deepest table comes from
/// [`xor_gram`].
pub fn hamming_tables(words: &[u64], n: usize, startup: usize) -> Vec<Vec<u64>> {
    reference::hamming_tables_with(words, n, startup, xor_gram)
}

/// See [`reference::hamming_round`].
pub fn hamming_round<F: PrimeField, E: ExtensionField<F>>(table: &[u64], weights: &[E]) -> (E, E) {
    reference::hamming_round::<F, E>(table, weights)
}

/// See [`reference::materialize`].
pub fn materialize<E: Field>(words: &[u64], n: usize, weights: &[E]) -> Vec<E> {
    match backend() {
        Backend::Reference => reference::materialize(words, n, weights),
        #[cfg(target_arch = "aarch64")]
        Backend::Sme2
            if (n / weights.len()).is_multiple_of(64)
                && crate::sme::supports_materialize::<E>(weights.len()) =>
        {
            crate::sme::materialize(words, n, weights)
        }
        #[cfg(target_arch = "aarch64")]
        Backend::Neon | Backend::Sme2 if (n / weights.len()).is_multiple_of(64) => {
            crate::neon::materialize(words, n, weights)
        }
        #[cfg(target_arch = "x86_64")]
        Backend::Avx512 if (n / weights.len()).is_multiple_of(64) => {
            crate::avx512::materialize(words, n, weights)
        }
        #[cfg(target_arch = "x86_64")]
        Backend::Avx2 if (n / weights.len()).is_multiple_of(64) => {
            crate::avx2::materialize(words, n, weights)
        }
        _ if (n / weights.len()).is_multiple_of(64) => field::materialize(words, n, weights),
        _ => reference::materialize(words, n, weights),
    }
}

/// Accumulate `weights[i]` into `bins[min(p, !p)]` for 16-bit baseline patterns.
pub fn histogram_add_u16<E: Field>(patterns: &[u16], weights: &[E], bins: &mut [E::Wide]) {
    #[cfg(target_arch = "x86_64")]
    if matches!(backend(), Backend::Avx2 | Backend::Avx512) {
        return crate::x86::histogram_add_u16(patterns, weights, bins);
    }
    #[cfg(target_arch = "aarch64")]
    if matches!(backend(), Backend::Neon | Backend::Sme2) {
        return crate::neon::histogram_add_u16(patterns, weights, bins);
    }
    assert_eq!(patterns.len(), weights.len());
    assert!(bins.len() >= 32768);
    for (&p, &w) in patterns.iter().zip(weights) {
        E::wide_add(&mut bins[usize::from(p.min(!p))], w);
    }
}

/// Accumulate `weights[i]` directly into canonical `bins[min(p, !p)]` for
/// 16-bit baseline patterns (`512 KiB` working set instead of `1 MiB`).
pub fn histogram_add_u16_direct<E: Field>(patterns: &[u16], weights: &[E], bins: &mut [E]) {
    #[cfg(target_arch = "x86_64")]
    if matches!(backend(), Backend::Avx2 | Backend::Avx512) {
        return crate::x86::histogram_add_u16_direct(patterns, weights, bins);
    }
    #[cfg(target_arch = "aarch64")]
    if matches!(backend(), Backend::Neon | Backend::Sme2) {
        return crate::neon::histogram_add_u16_direct(patterns, weights, bins);
    }
    assert_eq!(patterns.len(), weights.len());
    assert!(bins.len() >= 32768);
    for (&p, &w) in patterns.iter().zip(weights) {
        bins[usize::from(p.min(!p))] += w;
    }
}

/// Whether `pair_fold_q2_u8_block` has a vectorized SIMD implementation for `E`.
pub fn has_pair_u8_simd<E: Field>() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        crate::avx512_ifma::enabled_for::<E>()
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Baseline Round 3 `s_blocks` inner block using the 256-entry L1D-resident
/// table for 8-bit patterns.
pub fn pair_q2_u8_block<E: Field>(ls: &[u8], hs: &[u8], low: &[E], table: &[E; 256]) -> E {
    #[cfg(target_arch = "x86_64")]
    if crate::avx512_ifma::enabled_for::<E>() {
        return crate::avx512_ifma::pair_q2_u8_block(ls, hs, low, table);
    }
    let mut a2 = E::Acc::default();
    for ((&l, &h), &w) in ls.iter().zip(hs).zip(low) {
        let d = table[usize::from(h)] - table[usize::from(l)];
        E::acc_product(&mut a2, w, d.square());
    }
    E::acc_value(a2)
}

/// Fused Baseline Round 3->4 `xs` materialization + Round 4 `eq_q2` inner
/// block using 256-entry tables for 8-bit patterns.
#[allow(clippy::too_many_arguments)]
pub fn pair_fold_q2_u8_block<E: Field>(
    l0s: &[u8],
    h0s: &[u8],
    l1s: &[u8],
    h1s: &[u8],
    low: &[E],
    left: &[E; 256],
    right: &[E; 256],
    xlo: &mut crate::par::Sink<'_, E>,
    xhi: &mut crate::par::Sink<'_, E>,
) -> E {
    #[cfg(target_arch = "x86_64")]
    if crate::avx512_ifma::enabled_for::<E>() {
        return crate::avx512_ifma::pair_fold_q2_u8_block(
            l0s, h0s, l1s, h1s, low, left, right, xlo, xhi,
        );
    }
    let mut a0 = E::Acc::default();
    let mut a1 = E::Acc::default();
    let n = low.len();
    let mut i = 0;
    while i + 2 <= n {
        let v0a = left[usize::from(l0s[i])] + right[usize::from(h0s[i])];
        let v1a = left[usize::from(l1s[i])] + right[usize::from(h1s[i])];
        let v0b = left[usize::from(l0s[i + 1])] + right[usize::from(h0s[i + 1])];
        let v1b = left[usize::from(l1s[i + 1])] + right[usize::from(h1s[i + 1])];
        xlo.push(v0a);
        xlo.push(v0b);
        xhi.push(v1a);
        xhi.push(v1b);
        let da = v1a - v0a;
        let db = v1b - v0b;
        E::acc_product(&mut a0, low[i], da.square());
        E::acc_product(&mut a1, low[i + 1], db.square());
        i += 2;
    }
    if i < n {
        let v0 = left[usize::from(l0s[i])] + right[usize::from(h0s[i])];
        let v1 = left[usize::from(l1s[i])] + right[usize::from(h1s[i])];
        xlo.push(v0);
        xhi.push(v1);
        let diff = v1 - v0;
        E::acc_product(&mut a0, low[i], diff.square());
    }
    E::acc_merge(&mut a0, a1);
    E::acc_value(a0)
}

/// Baseline Round 4 `s_blocks` inner block using L1D-resident 8+8 split tables
/// `t_lo[256]`, `t_hi[256]` for 16-bit patterns.
pub fn pair_q2_split16_block<E: Field>(
    ls: &[u16],
    hs: &[u16],
    low: &[E],
    t_lo: &[E; 256],
    t_hi: &[E; 256],
) -> E {
    #[cfg(target_arch = "x86_64")]
    if crate::avx512_ifma::enabled_for::<E>() {
        return crate::avx512_ifma::pair_q2_split16_block(ls, hs, low, t_lo, t_hi);
    }
    let mut a0 = E::Acc::default();
    let mut a1 = E::Acc::default();
    let n = low.len();
    let mut i = 0;
    while i + 2 <= n {
        let (lu0, hu0) = (usize::from(ls[i]), usize::from(hs[i]));
        let (lu1, hu1) = (usize::from(ls[i + 1]), usize::from(hs[i + 1]));
        let d0 = E::sum2_sub2(
            t_lo[hu0 & 0xFF],
            t_hi[hu0 >> 8],
            t_lo[lu0 & 0xFF],
            t_hi[lu0 >> 8],
        );
        let d1 = E::sum2_sub2(
            t_lo[hu1 & 0xFF],
            t_hi[hu1 >> 8],
            t_lo[lu1 & 0xFF],
            t_hi[lu1 >> 8],
        );
        E::acc_product(&mut a0, low[i], d0.square());
        E::acc_product(&mut a1, low[i + 1], d1.square());
        i += 2;
    }
    if i < n {
        let (lu, hu) = (usize::from(ls[i]), usize::from(hs[i]));
        let d = E::sum2_sub2(
            t_lo[hu & 0xFF],
            t_hi[hu >> 8],
            t_lo[lu & 0xFF],
            t_hi[lu >> 8],
        );
        E::acc_product(&mut a0, low[i], d.square());
    }
    E::acc_merge(&mut a0, a1);
    E::acc_value(a0)
}

/// Baseline Round 5 `s_blocks` inner block computed directly from four 16-bit
/// pattern slices `(l0, h0, l1, h1)` using 8+8 split tables `(l_lo, l_hi, r_lo, r_hi)`
/// without materializing the Round-4 dense table.
#[allow(clippy::too_many_arguments)]
pub fn pair2_q2_split16_block<E: Field>(
    l0s: &[u16],
    h0s: &[u16],
    l1s: &[u16],
    h1s: &[u16],
    low: &[E],
    l_lo: &[E; 256],
    l_hi: &[E; 256],
    r_lo: &[E; 256],
    r_hi: &[E; 256],
) -> E {
    let mut a0 = E::Acc::default();
    let mut a1 = E::Acc::default();
    let n = low.len();
    let mut i = 0;
    while i + 2 <= n {
        let (l0a, h0a, l1a, h1a) = (
            usize::from(l0s[i]),
            usize::from(h0s[i]),
            usize::from(l1s[i]),
            usize::from(h1s[i]),
        );
        let (l0b, h0b, l1b, h1b) = (
            usize::from(l0s[i + 1]),
            usize::from(h0s[i + 1]),
            usize::from(l1s[i + 1]),
            usize::from(h1s[i + 1]),
        );
        let da = E::sum2_sub2(
            l_lo[l1a & 0xFF],
            l_hi[l1a >> 8],
            l_lo[l0a & 0xFF],
            l_hi[l0a >> 8],
        ) + E::sum2_sub2(
            r_lo[h1a & 0xFF],
            r_hi[h1a >> 8],
            r_lo[h0a & 0xFF],
            r_hi[h0a >> 8],
        );
        let db = E::sum2_sub2(
            l_lo[l1b & 0xFF],
            l_hi[l1b >> 8],
            l_lo[l0b & 0xFF],
            l_hi[l0b >> 8],
        ) + E::sum2_sub2(
            r_lo[h1b & 0xFF],
            r_hi[h1b >> 8],
            r_lo[h0b & 0xFF],
            r_hi[h0b >> 8],
        );
        E::acc_product(&mut a0, low[i], da.square());
        E::acc_product(&mut a1, low[i + 1], db.square());
        i += 2;
    }
    if i < n {
        let (l0, h0, l1, h1) = (
            usize::from(l0s[i]),
            usize::from(h0s[i]),
            usize::from(l1s[i]),
            usize::from(h1s[i]),
        );
        let d = E::sum2_sub2(
            l_lo[l1 & 0xFF],
            l_hi[l1 >> 8],
            l_lo[l0 & 0xFF],
            l_hi[l0 >> 8],
        ) + E::sum2_sub2(
            r_lo[h1 & 0xFF],
            r_hi[h1 >> 8],
            r_lo[h0 & 0xFF],
            r_hi[h0 >> 8],
        );
        E::acc_product(&mut a0, low[i], d.square());
    }
    E::acc_merge(&mut a0, a1);
    E::acc_value(a0)
}

/// Fused Baseline Round 4->5 `xs` materialization + Round 5 `eq_q2` inner
/// block using L1D-resident 8+8 split tables for 16-bit patterns.
#[allow(clippy::too_many_arguments)]
pub fn pair_fold_q2_split16_block<E: Field>(
    l0s: &[u16],
    h0s: &[u16],
    l1s: &[u16],
    h1s: &[u16],
    low: &[E],
    l_lo: &[E; 256],
    l_hi: &[E; 256],
    r_lo: &[E; 256],
    r_hi: &[E; 256],
    xlo: &mut crate::par::Sink<'_, E>,
    xhi: &mut crate::par::Sink<'_, E>,
) -> E {
    #[cfg(target_arch = "x86_64")]
    if crate::avx512_ifma::enabled_for::<E>() {
        return crate::avx512_ifma::pair_fold_q2_split16_block(
            l0s, h0s, l1s, h1s, low, l_lo, l_hi, r_lo, r_hi, xlo, xhi,
        );
    }
    let mut a0 = E::Acc::default();
    let mut a1 = E::Acc::default();
    let n = low.len();
    let mut i = 0;
    while i + 2 <= n {
        let (l0a, h0a) = (usize::from(l0s[i]), usize::from(h0s[i]));
        let (l1a, h1a) = (usize::from(l1s[i]), usize::from(h1s[i]));
        let (l0b, h0b) = (usize::from(l0s[i + 1]), usize::from(h0s[i + 1]));
        let (l1b, h1b) = (usize::from(l1s[i + 1]), usize::from(h1s[i + 1]));
        let v0a = E::sum4(
            l_lo[l0a & 0xFF],
            l_hi[l0a >> 8],
            r_lo[h0a & 0xFF],
            r_hi[h0a >> 8],
        );
        let v1a = E::sum4(
            l_lo[l1a & 0xFF],
            l_hi[l1a >> 8],
            r_lo[h1a & 0xFF],
            r_hi[h1a >> 8],
        );
        let v0b = E::sum4(
            l_lo[l0b & 0xFF],
            l_hi[l0b >> 8],
            r_lo[h0b & 0xFF],
            r_hi[h0b >> 8],
        );
        let v1b = E::sum4(
            l_lo[l1b & 0xFF],
            l_hi[l1b >> 8],
            r_lo[h1b & 0xFF],
            r_hi[h1b >> 8],
        );
        xlo.push(v0a);
        xlo.push(v0b);
        xhi.push(v1a);
        xhi.push(v1b);
        let da = v1a - v0a;
        let db = v1b - v0b;
        E::acc_product(&mut a0, low[i], da.square());
        E::acc_product(&mut a1, low[i + 1], db.square());
        i += 2;
    }
    if i < n {
        let (l0, h0) = (usize::from(l0s[i]), usize::from(h0s[i]));
        let (l1, h1) = (usize::from(l1s[i]), usize::from(h1s[i]));
        let v0 = E::sum4(l_lo[l0 & 0xFF], l_hi[l0 >> 8], r_lo[h0 & 0xFF], r_hi[h0 >> 8]);
        let v1 = E::sum4(l_lo[l1 & 0xFF], l_hi[l1 >> 8], r_lo[h1 & 0xFF], r_hi[h1 >> 8]);
        xlo.push(v0);
        xhi.push(v1);
        let diff = v1 - v0;
        E::acc_product(&mut a0, low[i], diff.square());
    }
    E::acc_merge(&mut a0, a1);
    E::acc_value(a0)
}

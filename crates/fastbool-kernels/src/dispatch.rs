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
use crate::planes::TernaryPlanes;
use crate::{bits, field, reference};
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
}

impl Backend {
    /// Every backend, most preferred first.
    pub const ALL: [Backend; 4] = [
        Backend::Sme2,
        Backend::Neon,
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
        }
    }

    fn code(self) -> u8 {
        match self {
            Backend::Reference => 1,
            Backend::Portable => 2,
            Backend::Neon => 3,
            Backend::Sme2 => 4,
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
        _ => bits::pack_bytes(bytes),
    }
}

/// See [`bits::gather_patterns16`].
pub fn gather_patterns16(bytes: &[u8]) -> Option<Vec<u16>> {
    match backend() {
        #[cfg(target_arch = "aarch64")]
        Backend::Neon | Backend::Sme2 => crate::neon::gather_patterns16(bytes),
        _ => bits::gather_patterns16(bytes),
    }
}

/// See [`reference::first_layer`]; the caller supplies the rows as planes.
pub fn first_layer_planes(planes: &TernaryPlanes, source: &[u64], out: &mut [i64]) {
    match backend() {
        Backend::Reference | Backend::Portable => {
            crate::planes::first_layer_planes(planes, source, out)
        }
        #[cfg(target_arch = "aarch64")]
        Backend::Sme2 if crate::sme::supports_first_layer(planes.words * 64) => {
            crate::sme::first_layer_planes(planes, source, out)
        }
        #[cfg(target_arch = "aarch64")]
        Backend::Neon | Backend::Sme2 => crate::neon::first_layer_planes(planes, source, out),
        #[cfg(not(target_arch = "aarch64"))]
        _ => crate::planes::first_layer_planes(planes, source, out),
    }
}

/// See [`reference::first_layer`].
pub fn first_layer(words: &[u64], n: usize, radix: usize, coeffs: &[i8], out: &mut [i64]) {
    match backend() {
        Backend::Reference => reference::first_layer(words, n, radix, coeffs, out),
        _ if radix % 64 == 0 => {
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
        _ => field::dense_layer_i64(groups, c_in, c_out, radix, coeffs, input, out),
    }
}

/// See [`reference::xor_gram`].
pub fn xor_gram(blocks: &[&[u64]]) -> Vec<u64> {
    match backend() {
        Backend::Reference => reference::xor_gram(blocks),
        Backend::Portable => bits::xor_gram(blocks),
        #[cfg(target_arch = "aarch64")]
        Backend::Sme2 => {
            crate::sme::xor_gram(blocks).unwrap_or_else(|| crate::neon::xor_gram(blocks))
        }
        #[cfg(target_arch = "aarch64")]
        Backend::Neon => crate::neon::xor_gram(blocks),
        #[cfg(not(target_arch = "aarch64"))]
        _ => bits::xor_gram(blocks),
    }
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
        Backend::Neon | Backend::Sme2 if (n / weights.len()) % 64 == 0 => {
            crate::neon::materialize(words, n, weights)
        }
        _ if (n / weights.len()) % 64 == 0 => field::materialize(words, n, weights),
        _ => reference::materialize(words, n, weights),
    }
}

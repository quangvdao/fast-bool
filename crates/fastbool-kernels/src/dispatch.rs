//! Backend selection for the hot loops.
//!
//! Only the portable [`Backend::Reference`] exists today. SIMD backends will
//! add variants here, and tests will compare each one against the reference.
//!
//! Selection order: a backend forced with [`force_backend`], then the
//! `FASTBOOL_BACKEND` environment variable, then the best available backend.
use crate::reference;
use fastbool_field::{ExtensionField, Field, PrimeField};
use std::ops::{AddAssign, SubAssign};
use std::sync::atomic::{AtomicU8, Ordering};

/// A kernel implementation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Backend {
    /// Portable Rust from [`crate::reference`].
    Reference,
}

impl Backend {
    /// Every backend, in order of preference when available.
    pub const ALL: [Backend; 1] = [Backend::Reference];

    /// The name used in reports and in `FASTBOOL_BACKEND`.
    pub fn name(self) -> &'static str {
        match self {
            Backend::Reference => "reference",
        }
    }

    /// The backend with this name.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|b| b.name() == name)
    }

    /// Whether this machine can run the backend.
    pub fn available(self) -> bool {
        match self {
            Backend::Reference => true,
        }
    }

    fn code(self) -> u8 {
        match self {
            Backend::Reference => 1,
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

/// See [`reference::first_layer`].
pub fn first_layer(words: &[u64], n: usize, radix: usize, coeffs: &[i8], out: &mut [i64]) {
    match backend() {
        Backend::Reference => reference::first_layer(words, n, radix, coeffs, out),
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
    match backend() {
        Backend::Reference => {
            reference::dense_layer(groups, c_in, c_out, radix, coeffs, input, out)
        }
    }
}

/// See [`reference::xor_gram`].
pub fn xor_gram(blocks: &[&[u64]]) -> Vec<u64> {
    match backend() {
        Backend::Reference => reference::xor_gram(blocks),
    }
}

/// See [`reference::hamming_tables`].
pub fn hamming_tables(words: &[u64], n: usize, startup: usize) -> Vec<Vec<u64>> {
    match backend() {
        Backend::Reference => reference::hamming_tables(words, n, startup),
    }
}

/// See [`reference::hamming_round`].
pub fn hamming_round<F: PrimeField, E: ExtensionField<F>>(table: &[u64], weights: &[E]) -> (E, E) {
    match backend() {
        Backend::Reference => reference::hamming_round::<F, E>(table, weights),
    }
}

/// See [`reference::materialize`].
pub fn materialize<E: Field>(words: &[u64], n: usize, weights: &[E]) -> Vec<E> {
    match backend() {
        Backend::Reference => reference::materialize(words, n, weights),
    }
}

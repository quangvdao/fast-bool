//! SME2 kernels for the first projection layer (Apple M4 class, 512-bit
//! streaming vectors).
//!
//! First layer: for a row with disjoint planes P (+1) and Q (-1) and a
//! source word x, xnorpop(x, P) - xnorpop(x, Q) = 2(|x & P| - |x & Q|) +
//! |Q| - |P|, so the ternary dot product is (acc + |P| - |Q|) / 2 where acc
//! accumulates BMOPA over P and BMOPS over Q. ZA holds four 16x16 i32
//! tiles. The XOR Gram uses BMOPA (XNOR popcount) outer products.
//!
//! The kernels enter and leave streaming mode inside each asm block.
//! Entering streaming mode zeroes every Z (hence V) register, so each block
//! declares all of v0-v31 clobbered, including the callee-saved v8-v15.
//!
//! The kernels also use ZA as private-ZA functions in the sense of the
//! AAPCS64 SME rules. When an SME-aware caller has set up a lazy save of
//! its ZA contents (`TPIDR2_EL0` nonzero), the kernels decline and the
//! callers fall back to NEON, so the caller's ZA contents are never lost.
use crate::planes::TernaryPlanes;
use fastbool_field::{Ext2, Field, Fp128};

/// Whether this machine runs SME2 with a 512-bit streaming vector length.
/// `FASTBOOL_NO_SME` turns it off.
pub fn available() -> bool {
    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    {
        use std::sync::OnceLock;
        static AVAILABLE: OnceLock<bool> = OnceLock::new();
        *AVAILABLE.get_or_init(|| {
            if std::env::var_os("FASTBOOL_NO_SME").is_some() {
                return false;
            }
            // SAFETY: sysctlbyname reads a named integer into a local buffer
            // of the stated size; the name is a NUL-terminated literal.
            let sme2 = unsafe { sysctl_flag(c"hw.optional.arm.FEAT_SME2") };
            // SAFETY: RDSVL only reads the streaming vector length; it is
            // valid whenever SME is implemented, which the flag established.
            sme2 && unsafe { arm::streaming_vector_bytes() } == 64
        })
    }
    #[cfg(not(all(target_arch = "aarch64", target_os = "macos")))]
    {
        false
    }
}

#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
unsafe fn sysctl_flag(name: &std::ffi::CStr) -> bool {
    unsafe extern "C" {
        fn sysctlbyname(
            name: *const std::ffi::c_char,
            oldp: *mut std::ffi::c_void,
            oldlenp: *mut usize,
            newp: *mut std::ffi::c_void,
            newlen: usize,
        ) -> std::ffi::c_int;
    }
    let mut value: u32 = 0;
    let mut len = std::mem::size_of::<u32>();
    // SAFETY: see caller.
    let status = unsafe {
        sysctlbyname(
            name.as_ptr(),
            (&raw mut value).cast(),
            &raw mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    status == 0 && value != 0
}

/// Whether SME2 is available and this thread's ZA holds no caller state
/// awaiting a lazy save, so a kernel may enter streaming mode with ZA now.
fn usable() -> bool {
    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    {
        // SAFETY: TPIDR2_EL0 is readable whenever SME is implemented, which
        // `available` established first.
        available() && unsafe { arm::lazy_save_pending() } == 0
    }
    #[cfg(not(all(target_arch = "aarch64", target_os = "macos")))]
    {
        false
    }
}

/// Whether the SME first layer handles rows of `radix` addresses. Each dot
/// product is at most `radix` in magnitude and the kernel widens it from a
/// signed 32-bit cell, so `radix` stays below `2^31`.
pub fn supports_first_layer(radix: usize) -> bool {
    radix >= 512 && radix.is_multiple_of(512) && radix <= 1 << 30 && usable()
}

/// The first layer's planes, prepared once for the SME2 kernel.
pub struct FirstLayer {
    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    inner: arm::FirstLayer,
}

impl FirstLayer {
    /// Prepare `planes`. Needs [`supports_first_layer`].
    pub fn new(planes: &TernaryPlanes) -> Self {
        planes.check();
        assert!(supports_first_layer(planes.words * 64));
        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
        {
            Self {
                inner: arm::FirstLayer::new(planes),
            }
        }
        #[cfg(not(all(target_arch = "aarch64", target_os = "macos")))]
        unreachable!("SME first layer selected without SME2")
    }

    /// See [`crate::planes::first_layer_planes`], for the prepared planes.
    pub fn run(&self, source: &[u64], out: &mut [i64]) {
        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
        self.inner.run(source, out);
        #[cfg(not(all(target_arch = "aarch64", target_os = "macos")))]
        {
            let _ = (source, out);
            unreachable!("SME first layer selected without SME2");
        }
    }

    /// See [`crate::planes::first_layer_planes_i16`], for the prepared planes.
    pub fn run_i16(&self, source: &[u64], out: &mut [i16]) {
        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
        self.inner.run_i16(source, out);
        #[cfg(not(all(target_arch = "aarch64", target_os = "macos")))]
        {
            let _ = (source, out);
            unreachable!("SME first layer selected without SME2");
        }
    }

    /// Write a column chunk of the first layer directly into `columns` without
    /// a temporary buffer or copy. Falls back to NEON if the running thread
    /// holds caller ZA state awaiting a lazy save.
    #[cfg(target_arch = "aarch64")]
    pub(crate) fn run_columns(
        &self,
        planes: &TernaryPlanes,
        source: &[u64],
        columns: &mut crate::par::Columns<'_, i64>,
    ) {
        #[cfg(target_os = "macos")]
        if usable() {
            self.inner.run_columns(source, columns);
        } else {
            let next = source.len() / planes.words;
            assert_eq!(source.len(), next * planes.words);
            assert_eq!(columns.rows(), planes.rows);
            assert_eq!(columns.len(), next);
            if planes.rows == 0 || next == 0 {
                return;
            }
            let stride = columns.row_stride();
            let base = columns.row_ptr_mut(0);
            // SAFETY: `columns` exclusively owns `next` columns per row at stride `stride`.
            unsafe { crate::neon::first_layer_planes_strided(planes, source, base, next, stride) };
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (planes, source, columns);
            unreachable!("SME first layer selected without SME2");
        }
    }

    /// Write a column chunk of the first layer directly into `i16` `columns`.
    #[cfg(target_arch = "aarch64")]
    pub(crate) fn run_columns_i16(
        &self,
        planes: &TernaryPlanes,
        source: &[u64],
        columns: &mut crate::par::Columns<'_, i16>,
    ) {
        #[cfg(target_os = "macos")]
        if usable() {
            self.inner.run_columns_i16(source, columns);
        } else {
            let next = source.len() / planes.words;
            assert_eq!(source.len(), next * planes.words);
            assert_eq!(columns.rows(), planes.rows);
            assert_eq!(columns.len(), next);
            if planes.rows == 0 || next == 0 {
                return;
            }
            let stride = columns.row_stride();
            let base = columns.row_ptr_mut(0);
            // SAFETY: `columns` exclusively owns `next` columns per row at stride `stride`.
            unsafe {
                crate::neon::first_layer_planes_strided_i16(planes, source, base, next, stride)
            };
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (planes, source, columns);
            unreachable!("SME first layer selected without SME2");
        }
    }

    /// Run the first layer with dynamic SME2 + NEON work-stealing across high
    /// thread counts (`threads >= 6`), keeping both SME2 units saturated while
    /// idle P-cores contribute NEON chunks with matched wall-clock duration.
    #[cfg(all(target_arch = "aarch64", target_os = "macos", feature = "parallel"))]
    pub(crate) fn run_hybrid(&self, planes: &TernaryPlanes, source: &[u64], out: &mut [i64]) {
        use rayon::prelude::*;
        use std::sync::atomic::{AtomicUsize, Ordering};
        struct OutPtr(*mut i64);
        // SAFETY: dynamic `fetch_add` assigns strictly disjoint column ranges.
        unsafe impl Sync for OutPtr {}
        let words = planes.words;
        assert!(words > 0 && source.len().is_multiple_of(words));
        let blocks = source.len() / words;
        assert_eq!(out.len(), planes.rows * blocks);
        let out_ptr = OutPtr(out.as_mut_ptr());
        let out_ref = &out_ptr;
        let total_g32 = blocks / 32;
        let cursor = AtomicUsize::new(0);
        let threads = crate::par::threads();
        let sme_workers = 4usize.min(threads);
        let inner = &self.inner;
        (0..threads).into_par_iter().for_each(|tid| {
            if tid < sme_workers && usable() {
                loop {
                    let g0 = cursor.fetch_add(8, Ordering::Relaxed);
                    if g0 >= total_g32 {
                        break;
                    }
                    let cnt = (total_g32 - g0).min(8);
                    let col0 = g0 * 32;
                    let ncols = cnt * 32;
                    // SAFETY: columns `col0..col0+ncols` of all rows are exclusively owned.
                    unsafe {
                        inner.run_strided(
                            &source[col0 * words..(col0 + ncols) * words],
                            out_ref.0.add(col0),
                            ncols,
                            blocks,
                        );
                    }
                }
            } else {
                loop {
                    let g0 = cursor.fetch_add(1, Ordering::Relaxed);
                    if g0 >= total_g32 {
                        break;
                    }
                    let col0 = g0 * 32;
                    // SAFETY: columns `col0..col0+32` of all rows are exclusively owned.
                    unsafe {
                        crate::neon::first_layer_planes_strided(
                            planes,
                            &source[col0 * words..(col0 + 32) * words],
                            out_ref.0.add(col0),
                            32,
                            blocks,
                        );
                    }
                }
            }
        });
        let done = total_g32 * 32;
        if done < blocks {
            // SAFETY: tail columns `done..blocks` are exclusively owned after parallel join.
            unsafe {
                self.inner.run_strided(
                    &source[done * words..],
                    out.as_mut_ptr().add(done),
                    blocks - done,
                    blocks,
                );
            }
        }
    }

    /// [`Self::run_hybrid`] writing exact `i16` outputs.
    #[cfg(all(target_arch = "aarch64", target_os = "macos", feature = "parallel"))]
    pub(crate) fn run_hybrid_i16(&self, planes: &TernaryPlanes, source: &[u64], out: &mut [i16]) {
        use rayon::prelude::*;
        use std::sync::atomic::{AtomicUsize, Ordering};
        struct OutPtr(*mut i16);
        // SAFETY: dynamic `fetch_add` assigns strictly disjoint column ranges.
        unsafe impl Sync for OutPtr {}
        let words = planes.words;
        assert!(words > 0 && source.len().is_multiple_of(words));
        let blocks = source.len() / words;
        assert_eq!(out.len(), planes.rows * blocks);
        let out_ptr = OutPtr(out.as_mut_ptr());
        let out_ref = &out_ptr;
        let total_g32 = blocks / 32;
        let cursor = AtomicUsize::new(0);
        let threads = crate::par::threads();
        let sme_workers = 4usize.min(threads);
        let inner = &self.inner;
        (0..threads).into_par_iter().for_each(|tid| {
            if tid < sme_workers && usable() {
                loop {
                    let g0 = cursor.fetch_add(8, Ordering::Relaxed);
                    if g0 >= total_g32 {
                        break;
                    }
                    let cnt = (total_g32 - g0).min(8);
                    let col0 = g0 * 32;
                    let ncols = cnt * 32;
                    // SAFETY: columns `col0..col0+ncols` of all rows are exclusively owned.
                    unsafe {
                        inner.run_strided_i16(
                            &source[col0 * words..(col0 + ncols) * words],
                            out_ref.0.add(col0),
                            ncols,
                            blocks,
                        );
                    }
                }
            } else {
                loop {
                    let g0 = cursor.fetch_add(1, Ordering::Relaxed);
                    if g0 >= total_g32 {
                        break;
                    }
                    let col0 = g0 * 32;
                    // SAFETY: columns `col0..col0+32` of all rows are exclusively owned.
                    unsafe {
                        crate::neon::first_layer_planes_strided_i16(
                            planes,
                            &source[col0 * words..(col0 + 32) * words],
                            out_ref.0.add(col0),
                            32,
                            blocks,
                        );
                    }
                }
            }
        });
        let done = total_g32 * 32;
        if done < blocks {
            // SAFETY: tail columns `done..blocks` are exclusively owned after parallel join.
            unsafe {
                self.inner.run_strided_i16(
                    &source[done * words..],
                    out.as_mut_ptr().add(done),
                    blocks - done,
                    blocks,
                );
            }
        }
    }
}

/// See [`crate::planes::first_layer_planes`]. Needs
/// [`supports_first_layer`].
pub fn first_layer_planes(planes: &TernaryPlanes, source: &[u64], out: &mut [i64]) {
    FirstLayer::new(planes).run(source, out);
}

/// See [`crate::planes::first_layer_planes_i16`]. Needs
/// [`supports_first_layer`].
pub fn first_layer_planes_i16(planes: &TernaryPlanes, source: &[u64], out: &mut [i16]) {
    FirstLayer::new(planes).run_i16(source, out);
}

/// Rows of at most this many words, `2^32 - 64` bits, keep every XNOR count
/// below `2^32`, the range of the kernel's 32-bit ZA cells.
pub const XOR_GRAM_MAX_WORDS: usize = (1 << 26) - 1;

/// Pairwise Hamming distances, or `None` when SME2 is not usable, the rows
/// are not a multiple of 512 bits, or they exceed [`XOR_GRAM_MAX_WORDS`].
pub fn xor_gram(rows: &[&[u64]]) -> Option<Vec<u64>> {
    let words64 = rows.first()?.len();
    if words64 == 0
        || words64 % 8 != 0
        || words64 > XOR_GRAM_MAX_WORDS
        || rows.iter().any(|r| r.len() != words64)
        || !usable()
    {
        return None;
    }
    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    {
        Some(arm::xor_gram(rows, words64))
    }
    #[cfg(not(all(target_arch = "aarch64", target_os = "macos")))]
    {
        None
    }
}

/// Gather sixteen byte slices into little-endian patterns in streaming SVE.
#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
pub(crate) fn gather_patterns16(bytes: &[u8]) -> Option<Vec<u16>> {
    assert!(bytes.len().is_multiple_of(16), "input length must be a multiple of 16");
    let tail = bytes.len() / 16;
    if !tail.is_multiple_of(64) || !available() {
        return crate::neon::gather_patterns16(bytes);
    }
    let mut out = Vec::<u16>::with_capacity(tail);
    let invalid = crate::par::chunks_mut(
        &mut out.spare_capacity_mut()[..tail],
        crate::par::chunk_len(tail, 1 << 14, 64),
        || false,
        |start, slots| {
            // SAFETY: Each of the sixteen slices contains start + slots.len()
            // bytes. The chunk holds a multiple of 64 writable u16 values.
            // This kernel uses 64-byte streaming vectors without enabling ZA.
            unsafe {
                arm::gather16(
                    bytes[start..].as_ptr(),
                    tail,
                    slots.as_mut_ptr().cast(),
                    slots.len(),
                )
            }
        },
        |a, b| a || b,
    );
    // SAFETY: The kernel initialized all 64 patterns per iteration in each chunk.
    unsafe { out.set_len(tail) };
    (!invalid).then_some(out)
}

/// Whether the SME2 UMOPA materialize kernel handles this field and weight count.
pub fn supports_materialize<E: Field>(count: usize) -> bool {
    let ty = std::any::TypeId::of::<E>();
    let known = ty == std::any::TypeId::of::<Ext2>() || ty == std::any::TypeId::of::<Fp128>();
    known && count > 0 && count <= 16384 && usable()
}

/// See [`crate::reference::materialize`]; uses SME2 8-bit UMOPA outer products
/// over the 16 byte limbs of each weight, then reduces in streaming SVE without
/// predicate dependencies.
pub fn materialize<E: Field>(words: &[u64], n: usize, weights: &[E]) -> Vec<E> {
    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    {
        assert!(supports_materialize::<E>(weights.len()));
        arm::materialize(words, n, weights)
    }
    #[cfg(not(all(target_arch = "aarch64", target_os = "macos")))]
    {
        let _ = (words, n, weights);
        unreachable!("SME materialize selected without SME2");
    }
}

/// Whether this machine supports SME2 `i16 -> i32` `SMOPA` (`FEAT_SME_I16I32`).
fn supports_i16i32() -> bool {
    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    {
        use std::sync::OnceLock;
        static SUPPORTS: OnceLock<bool> = OnceLock::new();
        *SUPPORTS.get_or_init(|| {
            // SAFETY: sysctlbyname reads a named integer into a local buffer.
            available() && unsafe { sysctl_flag(c"hw.optional.arm.SME_I16I32") }
        })
    }
    #[cfg(not(all(target_arch = "aarch64", target_os = "macos")))]
    {
        false
    }
}

/// Dense ternary layer on `i64` accelerated with SME2 `i16 -> i32` `SMOPA`
/// outer products. Returns `false` when SME2 `i16 -> i32` is unavailable or
/// inputs exceed the `i16 -> i32` range.
pub fn dense_layer_i64(
    groups: usize,
    c_in: usize,
    c_out: usize,
    radix: usize,
    coeffs: &[i8],
    input: &[i64],
    out: &mut [i64],
) -> bool {
    let k = c_in * radix;
    if !supports_i16i32() || groups == 0 || k == 0 || c_out == 0 || !usable() {
        return false;
    }
    let bound = crate::par::map_reduce(
        input.len(),
        crate::par::chunk_len(input.len(), 1 << 14, 1),
        || 0,
        |range| {
            input[range]
                .iter()
                .map(|x| x.unsigned_abs())
                .max()
                .unwrap_or(0)
        },
        u64::max,
    );
    if bound > i16::MAX as u64 || (bound as u128) * (k as u128) >= 1 << 31 {
        return false;
    }
    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    {
        arm::dense_layer_i16(groups, c_in, c_out, radix, coeffs, input, out);
        true
    }
    #[cfg(not(all(target_arch = "aarch64", target_os = "macos")))]
    {
        let _ = (groups, c_in, c_out, radix, coeffs, input, out);
        false
    }
}

/// [`dense_layer_i64`] reading `i16` inputs directly. Skips the input range
/// scan whenever `32_768 * c_in * radix < 2^31`.
pub fn dense_layer_i16_to_i64(
    groups: usize,
    c_in: usize,
    c_out: usize,
    radix: usize,
    coeffs: &[i8],
    input: &[i16],
    out: &mut [i64],
) -> bool {
    let k = c_in * radix;
    if !supports_i16i32() || groups == 0 || k == 0 || c_out == 0 || !usable() {
        return false;
    }
    if 32_768u128 * (k as u128) >= (1u128 << 31) {
        let bound = crate::par::map_reduce(
            input.len(),
            crate::par::chunk_len(input.len(), 1 << 14, 1),
            || 0,
            |range| {
                input[range]
                    .iter()
                    .map(|x| u64::from(x.unsigned_abs()))
                    .max()
                    .unwrap_or(0)
            },
            u64::max,
        );
        if (bound as u128) * (k as u128) >= (1u128 << 31) {
            return false;
        }
    }
    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    {
        arm::dense_layer_i16(groups, c_in, c_out, radix, coeffs, input, out);
        true
    }
    #[cfg(not(all(target_arch = "aarch64", target_os = "macos")))]
    {
        let _ = (groups, c_in, c_out, radix, coeffs, input, out);
        false
    }
}

#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
mod arm {
    use super::*;
    use std::arch::asm;

    /// Rows per ZA tile and sources per ZA tile (512-bit vectors of u32).
    const LANES: usize = 16;

    pub(super) unsafe fn streaming_vector_bytes() -> u64 {
        let bytes: u64;
        // SAFETY: RDSVL is an SME instruction usable outside streaming mode.
        unsafe {
            asm!(
                ".arch_extension sme",
                "rdsvl {0}, #1",
                out(reg) bytes,
                options(nomem, nostack, pure)
            );
        }
        bytes
    }

    /// `TPIDR2_EL0`: nonzero while a caller's ZA contents await a lazy save.
    pub(super) unsafe fn lazy_save_pending() -> u64 {
        let block: u64;
        // SAFETY: reading TPIDR2_EL0 is valid whenever SME is implemented.
        // `pure` is not claimed, since callers may change the register.
        unsafe {
            asm!(
                ".arch_extension sme",
                "mrs {0}, TPIDR2_EL0",
                out(reg) block,
                options(nomem, nostack, preserves_flags)
            );
        }
        block
    }

    #[repr(C)]
    struct BlockSpec {
        src: *const u32, // +0: 32 * k u32s
        dst: *mut u8,    // +8: dst + col (row 0 pointer; i64 or i16)
    }

    #[repr(C)]
    struct FirstLayerBlocksArgs {
        specs: *const BlockSpec, // +0
        n_specs: usize,          // +8
        xs: *mut u32,            // +16: scratch 32 * k u32s
        pq: *const u32,          // +24: FirstLayer::pq
        bias: *const i64,        // +32: FirstLayer::bias
        k: usize,                // +40: 2 * words64 (multiple of 16)
        rows: usize,             // +48: planes.rows
        dst_stride: usize,       // +56: row stride in bytes (next * 8 or next * 2)
        dst_is_i16: usize,       // +64: 0 => i64 output, nonzero => i16 output
    }

    /// Run all non-zero 32-source blocks inside a single `smstart`..`smstop`:
    /// lockstep 2-tile transpose (`za0h` + `za1h` -> full 128 B cache-line writes),
    /// interleaved single-vector loads with `BMOPA`/`BMOPS` (two-tile and odd
    /// one-tile groups), and direct streaming-mode `st1d` (256 B, `i64`) or
    /// `uzp1` + `st1h` (64 B, `i16`) writes.
    #[inline(never)]
    unsafe fn first_layer_blocks(args: &FirstLayerBlocksArgs) {
        if args.n_specs == 0 {
            return;
        }
        // SAFETY: caller ensures every `specs[i].src` holds `32 * k` u32s,
        // `specs[i].dst` has `rows` rows of 32 writable elements at `dst_stride`,
        // `xs` holds `32 * k` u32s, `pq` matches `FirstLayer::new`, `bias` has
        // `rows` i64s, and `k` is a positive multiple of 16.
        unsafe {
            asm!(
                ".arch_extension sme2",
                "smstart",
                "ptrue p0.s",
                "ptrue p1.d",
                "ptrue p2.h",

                "ldr x16, [{args}, #0]",       // spec_ptr
                "ldr x17, [{args}, #8]",       // spec_rem
                "ldr x14, [{args}, #40]",      // k
                "ldr x15, [{args}, #48]",      // total rows

                "10:",
                "ldr x0, [x16, #0]",           // src_b
                "ldr x1, [x16, #8]",           // dst_b
                "add x16, x16, #16",

                // Phase 1: lockstep 2-tile transpose into xs[w][2][16]
                "mov x3, x0",                  // src_chunk
                "ldr x4, [{args}, #16]",       // xp = xs
                "lsr x6, x14, #4",             // chunks = k / 16
                "lsl x5, x14, #2",             // src_row_stride = k * 4
                "11:",
                "mov w12, #0",
                "mov x7, x3",
                "add x9, x3, x5, lsl #4",      // second 16 rows
                "12:",
                "ld1w {{za0h.s[w12, 0]}}, p0/z, [x7]",
                "ld1w {{za1h.s[w12, 0]}}, p0/z, [x9]",
                "add x7, x7, x5",
                "add x9, x9, x5",
                "add w12, w12, #1",
                "cmp w12, #16",
                "b.lt 12b",
                "mov w12, #0",
                "add x10, x4, #64",
                "13:",
                "st1w {{za0v.s[w12, 0]}}, p0, [x4]",
                "st1w {{za1v.s[w12, 0]}}, p0, [x10]",
                "add x4, x4, #128",
                "add x10, x10, #128",
                "add w12, w12, #1",
                "cmp w12, #16",
                "b.lt 13b",
                "add x3, x3, #64",
                "subs x6, x6, #1",
                "b.ne 11b",

                // Phase 2: row-group loop (32 rows per group, optional odd <=16)
                "ldr x3, [{args}, #24]",       // pq_ptr
                "ldr x11, [{args}, #32]",      // bias_ptr
                "mov x10, x1",                 // row_dst = dst_b
                "mov x9, x15",                 // rem_rows = total rows
                "ldr x13, [{args}, #56]",      // dst_stride

                "20:",
                "cbz x9, 90f",
                "cmp x9, #32",
                "mov x8, #32",
                "csel x8, x9, x8, lo",         // group_rows = min(rem_rows, 32)
                "zero {{za}}",
                "ldr x7, [{args}, #16]",       // xp = xs
                "lsr x6, x14, #1",             // k / 2
                "cmp x8, #16",
                "b.ls 30f",

                // Two row tiles, register-banked loads (`z0..z5` / `z6..z11`) overlapped with BMOPA/BMOPS
                "21:",
                "ld1w {{z0.s}}, p0/z, [x7]",
                "ld1w {{z1.s}}, p0/z, [x7, #1, mul vl]",
                "ld1w {{z2.s}}, p0/z, [x3]",
                "ld1w {{z3.s}}, p0/z, [x3, #1, mul vl]",
                "ld1w {{z4.s}}, p0/z, [x3, #2, mul vl]",
                "ld1w {{z5.s}}, p0/z, [x3, #3, mul vl]",
                "bmopa za0.s, p0/m, p0/m, z2.s, z0.s",
                "bmopa za1.s, p0/m, p0/m, z2.s, z1.s",
                "ld1w {{z6.s}}, p0/z, [x7, #2, mul vl]",
                "ld1w {{z7.s}}, p0/z, [x7, #3, mul vl]",
                "bmopa za2.s, p0/m, p0/m, z3.s, z0.s",
                "bmopa za3.s, p0/m, p0/m, z3.s, z1.s",
                "ld1w {{z8.s}}, p0/z, [x3, #4, mul vl]",
                "ld1w {{z9.s}}, p0/z, [x3, #5, mul vl]",
                "bmops za0.s, p0/m, p0/m, z4.s, z0.s",
                "bmops za1.s, p0/m, p0/m, z4.s, z1.s",
                "ld1w {{z10.s}}, p0/z, [x3, #6, mul vl]",
                "ld1w {{z11.s}}, p0/z, [x3, #7, mul vl]",
                "bmops za2.s, p0/m, p0/m, z5.s, z0.s",
                "bmops za3.s, p0/m, p0/m, z5.s, z1.s",
                "bmopa za0.s, p0/m, p0/m, z8.s, z6.s",
                "bmopa za1.s, p0/m, p0/m, z8.s, z7.s",
                "bmopa za2.s, p0/m, p0/m, z9.s, z6.s",
                "bmopa za3.s, p0/m, p0/m, z9.s, z7.s",
                "bmops za0.s, p0/m, p0/m, z10.s, z6.s",
                "bmops za1.s, p0/m, p0/m, z10.s, z7.s",
                "bmops za2.s, p0/m, p0/m, z11.s, z6.s",
                "bmops za3.s, p0/m, p0/m, z11.s, z7.s",
                "add x7, x7, #256",
                "add x3, x3, #512",
                "subs x6, x6, #1",
                "b.ne 21b",
                "b 50f",

                // Odd last <=16 row tile (two words / iter into za0..za3)
                "30:",
                "ld1w {{z0.s}}, p0/z, [x7]",
                "ld1w {{z1.s}}, p0/z, [x7, #1, mul vl]",
                "ld1w {{z2.s}}, p0/z, [x3]",
                "ld1w {{z3.s}}, p0/z, [x3, #1, mul vl]",
                "bmopa za0.s, p0/m, p0/m, z2.s, z0.s",
                "bmopa za1.s, p0/m, p0/m, z2.s, z1.s",
                "bmops za0.s, p0/m, p0/m, z3.s, z0.s",
                "bmops za1.s, p0/m, p0/m, z3.s, z1.s",
                "ld1w {{z0.s}}, p0/z, [x7, #2, mul vl]",
                "ld1w {{z1.s}}, p0/z, [x7, #3, mul vl]",
                "ld1w {{z2.s}}, p0/z, [x3, #2, mul vl]",
                "ld1w {{z3.s}}, p0/z, [x3, #3, mul vl]",
                "bmopa za2.s, p0/m, p0/m, z2.s, z0.s",
                "bmopa za3.s, p0/m, p0/m, z2.s, z1.s",
                "bmops za2.s, p0/m, p0/m, z3.s, z0.s",
                "bmops za3.s, p0/m, p0/m, z3.s, z1.s",
                "add x7, x7, #256",
                "add x3, x3, #256",
                "subs x6, x6, #1",
                "b.ne 30b",
                "mov w12, #0",
                "31:",
                "mova z0.s, p0/m, za0h.s[w12, 0]",
                "mova z1.s, p0/m, za2h.s[w12, 0]",
                "add z0.s, z0.s, z1.s",
                "mova za0h.s[w12, 0], p0/m, z0.s",
                "mova z0.s, p0/m, za1h.s[w12, 0]",
                "mova z1.s, p0/m, za3h.s[w12, 0]",
                "add z0.s, z0.s, z1.s",
                "mova za1h.s[w12, 0], p0/m, z0.s",
                "add w12, w12, #1",
                "cmp w12, #16",
                "b.lt 31b",

                // Epilogue: unpack first <=16 rows (za0, za1) and next <=16 (za2, za3)
                "50:",
                "ldr x4, [{args}, #64]",
                "cbnz x4, 60f",
                "mov w12, #0",
                "51:",
                "cmp w12, w8",
                "b.hs 55f",
                "ld1rd {{z6.d}}, p1/z, [x11]",
                "add x11, x11, #8",
                "mova z0.s, p0/m, za0h.s[w12, 0]",
                "mova z1.s, p0/m, za1h.s[w12, 0]",
                "sunpklo z2.d, z0.s",
                "sunpkhi z3.d, z0.s",
                "sunpklo z4.d, z1.s",
                "sunpkhi z5.d, z1.s",
                "add z2.d, z2.d, z6.d",
                "add z3.d, z3.d, z6.d",
                "add z4.d, z4.d, z6.d",
                "add z5.d, z5.d, z6.d",
                "asr z2.d, p1/m, z2.d, #1",
                "asr z3.d, p1/m, z3.d, #1",
                "asr z4.d, p1/m, z4.d, #1",
                "asr z5.d, p1/m, z5.d, #1",
                "st1d {{z2.d}}, p1, [x10]",
                "st1d {{z3.d}}, p1, [x10, #1, mul vl]",
                "st1d {{z4.d}}, p1, [x10, #2, mul vl]",
                "st1d {{z5.d}}, p1, [x10, #3, mul vl]",
                "add x10, x10, x13",
                "add w12, w12, #1",
                "cmp w12, #16",
                "b.lt 51b",

                "cmp w8, #16",
                "b.ls 55f",
                "sub w5, w8, #16",
                "mov w12, #0",
                "52:",
                "cmp w12, w5",
                "b.hs 55f",
                "ld1rd {{z6.d}}, p1/z, [x11]",
                "add x11, x11, #8",
                "mova z0.s, p0/m, za2h.s[w12, 0]",
                "mova z1.s, p0/m, za3h.s[w12, 0]",
                "sunpklo z2.d, z0.s",
                "sunpkhi z3.d, z0.s",
                "sunpklo z4.d, z1.s",
                "sunpkhi z5.d, z1.s",
                "add z2.d, z2.d, z6.d",
                "add z3.d, z3.d, z6.d",
                "add z4.d, z4.d, z6.d",
                "add z5.d, z5.d, z6.d",
                "asr z2.d, p1/m, z2.d, #1",
                "asr z3.d, p1/m, z3.d, #1",
                "asr z4.d, p1/m, z4.d, #1",
                "asr z5.d, p1/m, z5.d, #1",
                "st1d {{z2.d}}, p1, [x10]",
                "st1d {{z3.d}}, p1, [x10, #1, mul vl]",
                "st1d {{z4.d}}, p1, [x10, #2, mul vl]",
                "st1d {{z5.d}}, p1, [x10, #3, mul vl]",
                "add x10, x10, x13",
                "add w12, w12, #1",
                "b 52b",

                // Narrow i16 epilogue: 32-bit add + asr #1 + uzp1.h -> single 64 B st1h
                "60:",
                "mov w12, #0",
                "61:",
                "cmp w12, w8",
                "b.hs 55f",
                "ld1rw {{z6.s}}, p0/z, [x11]",
                "add x11, x11, #8",
                "mova z0.s, p0/m, za0h.s[w12, 0]",
                "mova z1.s, p0/m, za1h.s[w12, 0]",
                "add z0.s, z0.s, z6.s",
                "add z1.s, z1.s, z6.s",
                "asr z0.s, p0/m, z0.s, #1",
                "asr z1.s, p0/m, z1.s, #1",
                "uzp1 z0.h, z0.h, z1.h",
                "st1h {{z0.h}}, p2, [x10]",
                "add x10, x10, x13",
                "add w12, w12, #1",
                "cmp w12, #16",
                "b.lt 61b",

                "cmp w8, #16",
                "b.ls 55f",
                "sub w5, w8, #16",
                "mov w12, #0",
                "62:",
                "cmp w12, w5",
                "b.hs 55f",
                "ld1rw {{z6.s}}, p0/z, [x11]",
                "add x11, x11, #8",
                "mova z0.s, p0/m, za2h.s[w12, 0]",
                "mova z1.s, p0/m, za3h.s[w12, 0]",
                "add z0.s, z0.s, z6.s",
                "add z1.s, z1.s, z6.s",
                "asr z0.s, p0/m, z0.s, #1",
                "asr z1.s, p0/m, z1.s, #1",
                "uzp1 z0.h, z0.h, z1.h",
                "st1h {{z0.h}}, p2, [x10]",
                "add x10, x10, x13",
                "add w12, w12, #1",
                "b 62b",

                "55:",
                "sub x9, x9, x8",
                "b 20b",

                "90:",
                "subs x17, x17, #1",
                "b.ne 10b",

                "smstop",
                args = in(reg) args as *const FirstLayerBlocksArgs,
                out("x0") _, out("x1") _, out("x3") _, out("x4") _,
                out("x5") _, out("x6") _, out("x7") _, out("x8") _,
                out("x9") _, out("x10") _, out("x11") _, out("x12") _,
                out("x13") _, out("x14") _, out("x15") _, out("x16") _, out("x17") _,
                out("p0") _, out("p1") _, out("p2") _,
                out("v0") _, out("v1") _, out("v2") _, out("v3") _,
                out("v4") _, out("v5") _, out("v6") _, out("v7") _,
                out("v8") _, out("v9") _, out("v10") _, out("v11") _,
                out("v12") _, out("v13") _, out("v14") _, out("v15") _,
                out("v16") _, out("v17") _, out("v18") _, out("v19") _,
                out("v20") _, out("v21") _, out("v22") _, out("v23") _,
                out("v24") _, out("v25") _, out("v26") _, out("v27") _,
                out("v28") _, out("v29") _, out("v30") _, out("v31") _,
                options(nostack)
            );
        }
    }

    pub(super) unsafe fn gather16(
        src: *const u8,
        stride: usize,
        dst: *mut u16,
        count: usize,
    ) -> bool {
        debug_assert!(count > 0 && count.is_multiple_of(64));
        let invalid: u32;
        // SAFETY: The caller checked the streaming vector length. No ZA state
        // is accessed. Each iteration reads 64 bytes at each row pointer and
        // writes 64 interleaved u16s. All vector registers are clobbered by SMSTART.
        unsafe {
            asm!(
                ".arch_extension sme2",
                "smstart sm",
                "ptrue p0.b",
                "dup z3.b, #0",
                "20:",
                "mov x9, {src}",
                ".irp acc, z0, z1",
                "ld1b {{z2.b}}, p0/z, [x9]",
                "orr z3.d, z3.d, z2.d",
                r"mov \acc\().d, z2.d",
                ".irp bit, 1, 2, 3, 4, 5, 6, 7",
                "add x9, x9, {stride}",
                "ld1b {{z2.b}}, p0/z, [x9]",
                "orr z3.d, z3.d, z2.d",
                r"lsl z2.b, z2.b, #\bit",
                r"orr \acc\().d, \acc\().d, z2.d",
                ".endr",
                "add x9, x9, {stride}",
                ".endr",
                "st2b {{z0.b, z1.b}}, p0, [{dst}]",
                "add {src}, {src}, #64",
                "add {dst}, {dst}, #128",
                "subs {count}, {count}, #64",
                "b.ne 20b",
                "cmphi p1.b, p0/z, z3.b, #1",
                "ptest p0, p1.b",
                "cset {invalid:w}, ne",
                "smstop sm",
                src = inout(reg) src => _, dst = inout(reg) dst => _,
                count = inout(reg) count => _, stride = in(reg) stride,
                invalid = lateout(reg) invalid, out("x9") _, out("p0") _, out("p1") _,
                out("v0") _, out("v1") _, out("v2") _, out("v3") _,
                out("v4") _, out("v5") _, out("v6") _, out("v7") _,
                out("v8") _, out("v9") _, out("v10") _, out("v11") _,
                out("v12") _, out("v13") _, out("v14") _, out("v15") _,
                out("v16") _, out("v17") _, out("v18") _, out("v19") _,
                out("v20") _, out("v21") _, out("v22") _, out("v23") _,
                out("v24") _, out("v25") _, out("v26") _, out("v27") _,
                out("v28") _, out("v29") _, out("v30") _, out("v31") _,
                options(nostack),
            );
        }
        invalid != 0
    }

    #[repr(C)]
    struct GramPair2x2 {
        a0_off: usize, // byte offset into buffer
        a1_off: usize,
        b0_off: usize,
        b1_off: usize,
        c00: *mut i32,
        c01: *mut i32,
        c10: *mut i32,
        c11: *mut i32,
    }

    #[repr(C)]
    struct XorGramArgs {
        ptrs: *const *const u32,   // +0: tiles * 16 row pointers
        buffer: *mut u32,          // +8: tiles * strip * 16 u32s
        pairs: *const GramPair2x2, // +16
        tiles: usize,              // +24
        num_pairs: usize,          // +32
        strip: usize,              // +40 (multiple of 16)
        strips: usize,             // +48
    }

    /// Run all strips of `xor_gram` in a single `smstart`..`smstop`, with 2x2 ZA
    /// tile outer products and 2x unrolled inner BMOPA loop.
    #[inline(never)]
    unsafe fn xor_gram_all_strips(args: &XorGramArgs) {
        if args.strips == 0 || args.num_pairs == 0 {
            return;
        }
        // SAFETY: caller ensures `ptrs` holds `tiles * 16` valid pointers with
        // `strips * strip` readable u32s, `buffer` holds `tiles * strip * 16`
        // u32s, and every `GramPair2x2` points inside `buffer` and `acc`.
        unsafe {
            asm!(
                ".arch_extension sme2",
                "smstart",
                "ptrue p0.s",
                "mov x0, #0",             // strip_idx
                "mov x1, #0",             // word_off = strip_idx * strip
                "ldr x2, [{args}, #48]",  // strips
                "10:",
                // Phase 1: transpose `tiles` groups of 16 rows at `word_off`
                "ldr x3, [{args}, #0]",   // ptrs_t
                "ldr x4, [{args}, #8]",   // dst = buffer
                "ldr x5, [{args}, #24]",  // t_rem = tiles
                "11:",
                "mov x6, x1",             // off = word_off
                "ldr x7, [{args}, #40]",  // strip
                "lsr x7, x7, #4",         // chunks = strip / 16
                "12:",
                "mov w12, #0",
                "13:",
                "ldr x9, [x3, x12, lsl #3]",
                "ld1w {{za0h.s[w12, 0]}}, p0/z, [x9, x6, lsl #2]",
                "add w12, w12, #1",
                "cmp w12, #16",
                "b.lt 13b",
                "mov w12, #0",
                "14:",
                "st1w {{za0v.s[w12, 0]}}, p0, [x4]",
                "add x4, x4, #64",
                "add w12, w12, #1",
                "cmp w12, #16",
                "b.lt 14b",
                "add x6, x6, #16",
                "subs x7, x7, #1",
                "b.ne 12b",
                "add x3, x3, #128",       // 16 * 8 bytes
                "subs x5, x5, #1",
                "b.ne 11b",

                // Phase 2: 2x2 ZA tile pairs
                "ldr x3, [{args}, #16]",  // pair_ptr
                "ldr x4, [{args}, #32]",  // p_rem = num_pairs
                "ldr x15, [{args}, #8]",  // buf_base
                "20:",
                "ldr x5, [x3, #32]",      // c00
                "ldr x6, [x3, #40]",      // c01
                "ldr x7, [x3, #48]",      // c10
                "ldr x9, [x3, #56]",      // c11
                "cbnz x0, 21f",
                "zero {{za}}",
                "b 22f",
                "21:",
                "mov w12, #0",
                "mov x10, x5", "mov x11, x6", "mov x13, x7", "mov x14, x9",
                "210:",
                "ld1w {{za0h.s[w12, 0]}}, p0/z, [x10]",
                "ld1w {{za1h.s[w12, 0]}}, p0/z, [x11]",
                "ld1w {{za2h.s[w12, 0]}}, p0/z, [x13]",
                "ld1w {{za3h.s[w12, 0]}}, p0/z, [x14]",
                "add x10, x10, #64", "add x11, x11, #64", "add x13, x13, #64", "add x14, x14, #64",
                "add w12, w12, #1",
                "cmp w12, #16",
                "b.lt 210b",
                "22:",
                "ldr x10, [x3, #0]",      // a0_off
                "ldr x11, [x3, #8]",      // a1_off
                "ldr x13, [x3, #16]",     // b0_off
                "ldr x14, [x3, #24]",     // b1_off
                "add x10, x15, x10",
                "add x11, x15, x11",
                "add x13, x15, x13",
                "add x14, x15, x14",
                "ldr x12, [{args}, #40]", // strip
                "lsr x12, x12, #1",       // strip / 2 (strip is multiple of 16)
                "23:",
                "ld1w {{z0.s}}, p0/z, [x10]",
                "ld1w {{z1.s}}, p0/z, [x11]",
                "ld1w {{z2.s}}, p0/z, [x13]",
                "ld1w {{z3.s}}, p0/z, [x14]",
                "bmopa za0.s, p0/m, p0/m, z0.s, z2.s",
                "bmopa za1.s, p0/m, p0/m, z0.s, z3.s",
                "bmopa za2.s, p0/m, p0/m, z1.s, z2.s",
                "bmopa za3.s, p0/m, p0/m, z1.s, z3.s",
                "ld1w {{z0.s}}, p0/z, [x10, #1, mul vl]",
                "ld1w {{z1.s}}, p0/z, [x11, #1, mul vl]",
                "ld1w {{z2.s}}, p0/z, [x13, #1, mul vl]",
                "ld1w {{z3.s}}, p0/z, [x14, #1, mul vl]",
                "bmopa za0.s, p0/m, p0/m, z0.s, z2.s",
                "bmopa za1.s, p0/m, p0/m, z0.s, z3.s",
                "bmopa za2.s, p0/m, p0/m, z1.s, z2.s",
                "bmopa za3.s, p0/m, p0/m, z1.s, z3.s",
                "add x10, x10, #128",
                "add x11, x11, #128",
                "add x13, x13, #128",
                "add x14, x14, #128",
                "subs x12, x12, #1",
                "b.ne 23b",

                "mov w12, #0",
                "24:",
                "st1w {{za0h.s[w12, 0]}}, p0, [x5]",
                "st1w {{za1h.s[w12, 0]}}, p0, [x6]",
                "st1w {{za2h.s[w12, 0]}}, p0, [x7]",
                "st1w {{za3h.s[w12, 0]}}, p0, [x9]",
                "add x5, x5, #64", "add x6, x6, #64", "add x7, x7, #64", "add x9, x9, #64",
                "add w12, w12, #1",
                "cmp w12, #16",
                "b.lt 24b",

                "add x3, x3, #64",        // sizeof(GramPair2x2)
                "subs x4, x4, #1",
                "b.ne 20b",

                "ldr x5, [{args}, #40]",  // strip
                "add x1, x1, x5",         // word_off += strip
                "add x0, x0, #1",         // strip_idx += 1
                "cmp x0, x2",
                "b.lt 10b",

                "smstop",
                args = in(reg) args as *const XorGramArgs,
                out("x0") _, out("x1") _, out("x2") _, out("x3") _,
                out("x4") _, out("x5") _, out("x6") _, out("x7") _,
                out("x9") _, out("x10") _, out("x11") _, out("x12") _,
                out("x13") _, out("x14") _, out("x15") _, out("p0") _,
                out("v0") _, out("v1") _, out("v2") _, out("v3") _,
                out("v4") _, out("v5") _, out("v6") _, out("v7") _,
                out("v8") _, out("v9") _, out("v10") _, out("v11") _,
                out("v12") _, out("v13") _, out("v14") _, out("v15") _,
                out("v16") _, out("v17") _, out("v18") _, out("v19") _,
                out("v20") _, out("v21") _, out("v22") _, out("v23") _,
                out("v24") _, out("v25") _, out("v26") _, out("v27") _,
                out("v28") _, out("v29") _, out("v30") _, out("v31") _,
                options(nostack)
            );
        }
    }

    pub(super) fn xor_gram(rows: &[&[u64]], words64: usize) -> Vec<u64> {
        let count = rows.len();
        let tiles = count.div_ceil(LANES);
        let k32 = 2 * words64;
        // Pick the largest power-of-two strip (multiple of 16) dividing k32
        // whose transposed buffer fits comfortably in L2 (~1 MiB).
        let target = (16_384 / tiles.max(1)).clamp(16, 2048);
        let mut strip = 16usize;
        while strip * 2 <= target && k32.is_multiple_of(strip * 2) {
            strip *= 2;
        }
        let strips = k32 / strip;
        let pointers: Vec<*const u32> = (0..tiles * LANES)
            .map(|r| rows[r.min(count - 1)].as_ptr().cast::<u32>())
            .collect();
        let mut acc = vec![0i32; (tiles * tiles + 1) * LANES * LANES];
        let mut buffer = vec![0u32; tiles * strip * LANES];
        let acc_base = acc.as_mut_ptr();
        let scratch = acc_base.wrapping_add(tiles * tiles * LANES * LANES);
        let tile_off = |t: usize| t.min(tiles - 1) * strip * LANES * 4;
        let cell_ptr = |a: usize, b: usize| {
            if a < tiles && b < tiles && a <= b {
                acc_base.wrapping_add((a * tiles + b) * LANES * LANES)
            } else {
                scratch
            }
        };
        let mut pairs = Vec::new();
        for a in (0..tiles).step_by(2) {
            for b in (a..tiles).step_by(2) {
                pairs.push(GramPair2x2 {
                    a0_off: tile_off(a),
                    a1_off: tile_off(a + 1),
                    b0_off: tile_off(b),
                    b1_off: tile_off(b + 1),
                    c00: cell_ptr(a, b),
                    c01: cell_ptr(a, b + 1),
                    c10: cell_ptr(a + 1, b),
                    c11: cell_ptr(a + 1, b + 1),
                });
            }
        }
        let args = XorGramArgs {
            ptrs: pointers.as_ptr(),
            buffer: buffer.as_mut_ptr(),
            pairs: pairs.as_ptr(),
            tiles,
            num_pairs: pairs.len(),
            strip,
            strips,
        };
        // SAFETY: all pointers in `args` stay live and valid for this call.
        unsafe { xor_gram_all_strips(&args) };

        let bits = 32 * k32 as u64;
        let mut out = vec![0u64; count * count];
        for a in 0..tiles {
            for b in a..tiles {
                for i in 0..LANES {
                    for l in 0..LANES {
                        let (u, v) = (a * LANES + i, b * LANES + l);
                        if u >= count || v >= count {
                            continue;
                        }
                        let cell = (a * tiles + b) * LANES * LANES + i * LANES + l;
                        let xnor = u64::from(acc[cell] as u32);
                        let distance = bits - xnor;
                        out[u * count + v] = distance;
                        out[v * count + u] = distance;
                    }
                }
            }
        }
        out
    }

    /// The planes of a first layer in the layout of [`first_layer_blocks`], with
    /// each row's bias.
    pub(super) struct FirstLayer {
        rows: usize,
        words64: usize,
        max_abs_bound: u64,
        /// Per pair of row tiles and word: P0, P1, Q0, Q1; then, when the
        /// number of row tiles is odd, per word: P, Q of the last tile.
        pq: Vec<u32>,
        bias: Vec<i64>,
    }

    impl FirstLayer {
        pub(super) fn new(planes: &TernaryPlanes) -> Self {
            let rows = planes.rows;
            let words64 = planes.words;
            let k = 2 * words64;
            let tiles = rows.div_ceil(LANES);
            let pair_tiles = (tiles / 2) * 2;
            let mut pq = vec![0u32; 2 * tiles * k * LANES];
            let mut bias = vec![0i64; rows];
            let mut max_abs_bound = 0u64;
            for r in 0..rows {
                let t = r / LANES;
                let lane = r % LANES;
                let inac_row = &planes.inactive[r * words64..(r + 1) * words64];
                let neg_row = &planes.negative[r * words64..(r + 1) * words64];
                let mut pos_count = 0i64;
                if t < pair_tiles {
                    let rp = t / 2;
                    let half = t % 2;
                    let group_base = rp * k * 4 * LANES;
                    for w64 in 0..words64 {
                        let neg = neg_row[w64];
                        let pos = !inac_row[w64] & !neg;
                        pos_count += i64::from(pos.count_ones());
                        let b_lo = group_base + (2 * w64) * 4 * LANES;
                        pq[b_lo + half * LANES + lane] = pos as u32;
                        pq[b_lo + (2 + half) * LANES + lane] = neg as u32;
                        let b_hi = b_lo + 4 * LANES;
                        pq[b_hi + half * LANES + lane] = (pos >> 32) as u32;
                        pq[b_hi + (2 + half) * LANES + lane] = (neg >> 32) as u32;
                    }
                } else {
                    let group_base = (tiles / 2) * k * 4 * LANES;
                    for w64 in 0..words64 {
                        let neg = neg_row[w64];
                        let pos = !inac_row[w64] & !neg;
                        pos_count += i64::from(pos.count_ones());
                        let b_lo = group_base + (2 * w64) * 2 * LANES;
                        pq[b_lo + lane] = pos as u32;
                        pq[b_lo + LANES + lane] = neg as u32;
                        let b_hi = b_lo + 2 * LANES;
                        pq[b_hi + lane] = (pos >> 32) as u32;
                        pq[b_hi + LANES + lane] = (neg >> 32) as u32;
                    }
                }
                let neg_count = planes.negative_counts[r];
                max_abs_bound = max_abs_bound.max(pos_count as u64).max(neg_count);
                bias[r] = pos_count - neg_count as i64;
            }
            Self {
                rows,
                words64,
                max_abs_bound,
                pq,
                bias,
            }
        }

        pub(super) fn run(&self, source: &[u64], dst: &mut [i64]) {
            let next = source.len() / self.words64;
            assert_eq!(source.len(), next * self.words64);
            assert_eq!(dst.len(), self.rows * next);
            // SAFETY: `dst` owns `self.rows * next` contiguous `i64`s with row stride `next`.
            unsafe { self.run_strided(source, dst.as_mut_ptr(), next, next) };
        }

        pub(super) fn run_i16(&self, source: &[u64], dst: &mut [i16]) {
            let next = source.len() / self.words64;
            assert_eq!(source.len(), next * self.words64);
            assert_eq!(dst.len(), self.rows * next);
            // SAFETY: `dst` owns `self.rows * next` contiguous `i16`s with row stride `next`.
            unsafe { self.run_strided_i16(source, dst.as_mut_ptr(), next, next) };
        }

        pub(super) fn run_columns(
            &self,
            source: &[u64],
            columns: &mut crate::par::Columns<'_, i64>,
        ) {
            let next = source.len() / self.words64;
            assert_eq!(source.len(), next * self.words64);
            assert_eq!(columns.rows(), self.rows);
            assert_eq!(columns.len(), next);
            if self.rows == 0 || next == 0 {
                return;
            }
            let dst_stride = columns.row_stride();
            let dst_base = columns.row_ptr_mut(0);
            // SAFETY: `columns` exclusively owns `next` columns per row across all `self.rows`
            // rows with stride `dst_stride`.
            unsafe { self.run_strided(source, dst_base, next, dst_stride) };
        }

        pub(super) fn run_columns_i16(
            &self,
            source: &[u64],
            columns: &mut crate::par::Columns<'_, i16>,
        ) {
            let next = source.len() / self.words64;
            assert_eq!(source.len(), next * self.words64);
            assert_eq!(columns.rows(), self.rows);
            assert_eq!(columns.len(), next);
            if self.rows == 0 || next == 0 {
                return;
            }
            let dst_stride = columns.row_stride();
            let dst_base = columns.row_ptr_mut(0);
            // SAFETY: `columns` exclusively owns `next` columns per row across all `self.rows`
            // rows with stride `dst_stride`.
            unsafe { self.run_strided_i16(source, dst_base, next, dst_stride) };
        }

        /// Compute `next` columns of the first layer, writing directly into
        /// `dst_base[row * dst_stride_elems + col]` (`row < self.rows`, `col < next`).
        pub(super) unsafe fn run_strided(
            &self,
            source: &[u64],
            dst_base: *mut i64,
            next: usize,
            dst_stride_elems: usize,
        ) {
            // SAFETY: caller upholds `dst_base` access contract; `dst_is_i16 = false` matches `i64`.
            unsafe { self.run_strided_typed(source, dst_base, next, dst_stride_elems, false) };
        }

        /// [`Self::run_strided`] writing exact `i16` outputs.
        pub(super) unsafe fn run_strided_i16(
            &self,
            source: &[u64],
            dst_base: *mut i16,
            next: usize,
            dst_stride_elems: usize,
        ) {
            assert!(
                self.max_abs_bound <= i16::MAX as u64,
                "SME2 i16 first layer requires max_abs_bound <= i16::MAX"
            );
            // SAFETY: caller upholds `dst_base` access contract; `dst_is_i16 = true` matches `i16`.
            unsafe { self.run_strided_typed(source, dst_base, next, dst_stride_elems, true) };
        }

        unsafe fn run_strided_typed<T: Copy + Default>(
            &self,
            source: &[u64],
            dst_base: *mut T,
            next: usize,
            dst_stride_elems: usize,
            dst_is_i16: bool,
        ) {
            let (rows, words64) = (self.rows, self.words64);
            let k = 2 * words64;
            if rows == 0 || next == 0 {
                return;
            }
            assert!(usable(), "SME2 first layer entered with pending ZA lazy save");
            let elem_bytes = std::mem::size_of::<T>();
            debug_assert_eq!(elem_bytes, if dst_is_i16 { 2 } else { 8 });
            // SAFETY: a u64 slice reinterpreted as twice as many u32 words in
            // little-endian order, matching `new`.
            let src32: &[u32] = unsafe {
                std::slice::from_raw_parts(source.as_ptr().cast::<u32>(), source.len() * 2)
            };
            let full_blocks = next / (2 * LANES);
            let mut specs = Vec::with_capacity(full_blocks);
            for b in 0..full_blocks {
                let first = b * 2 * LANES;
                let span = &source[first * words64..(first + 2 * LANES) * words64];
                if span.iter().all(|&w| w == 0) {
                    for row in 0..rows {
                        // SAFETY: caller grants exclusive access to `[row * dst_stride_elems + first .. + 32]`.
                        unsafe {
                            std::slice::from_raw_parts_mut(
                                dst_base.add(row * dst_stride_elems + first),
                                2 * LANES,
                            )
                            .fill(T::default());
                        }
                    }
                } else {
                    specs.push(BlockSpec {
                        src: src32[first * k..].as_ptr(),
                        // SAFETY: `first < next <= dst_stride_elems`.
                        dst: unsafe { dst_base.add(first).cast::<u8>() },
                    });
                }
            }
            let mut xs = vec![0u32; 2 * LANES * k];
            if !specs.is_empty() {
                let args = FirstLayerBlocksArgs {
                    specs: specs.as_ptr(),
                    n_specs: specs.len(),
                    xs: xs.as_mut_ptr(),
                    pq: self.pq.as_ptr(),
                    bias: self.bias.as_ptr(),
                    k,
                    rows,
                    dst_stride: dst_stride_elems * elem_bytes,
                    dst_is_i16: usize::from(dst_is_i16),
                };
                // SAFETY: all specs point to full 32-source blocks inside `src32`
                // and disjoint 32-column slices of `dst_base`.
                unsafe { first_layer_blocks(&args) };
            }
            let done = full_blocks * 2 * LANES;
            if done < next {
                let count = next - done;
                let span = &source[done * words64..];
                if span.iter().all(|&w| w == 0) {
                    for row in 0..rows {
                        // SAFETY: caller grants exclusive access to `[row * dst_stride_elems + done .. + count]`.
                        unsafe {
                            std::slice::from_raw_parts_mut(
                                dst_base.add(row * dst_stride_elems + done),
                                count,
                            )
                            .fill(T::default());
                        }
                    }
                } else {
                    let mut padded = vec![0u32; 2 * LANES * k];
                    padded[..count * k].copy_from_slice(&src32[done * k..]);
                    let mut tail_dst = vec![T::default(); rows * 2 * LANES];
                    let spec = BlockSpec {
                        src: padded.as_ptr(),
                        dst: tail_dst.as_mut_ptr().cast::<u8>(),
                    };
                    let args = FirstLayerBlocksArgs {
                        specs: &spec,
                        n_specs: 1,
                        xs: xs.as_mut_ptr(),
                        pq: self.pq.as_ptr(),
                        bias: self.bias.as_ptr(),
                        k,
                        rows,
                        dst_stride: 2 * LANES * elem_bytes,
                        dst_is_i16: usize::from(dst_is_i16),
                    };
                    // SAFETY: `padded` holds 32*k u32s and `tail_dst` holds rows*32 elements.
                    unsafe { first_layer_blocks(&args) };
                    for row in 0..rows {
                        // SAFETY: caller grants exclusive access to `[row * dst_stride_elems + done .. + count]`.
                        unsafe {
                            std::slice::from_raw_parts_mut(
                                dst_base.add(row * dst_stride_elems + done),
                                count,
                            )
                            .copy_from_slice(&tail_dst[row * 2 * LANES..][..count]);
                        }
                    }
                }
            }
        }
    }

    #[repr(align(64))]
    struct Align64<T>(T);

    const BIT_MASK: Align64<[u8; 64]> = {
        let mut m = [0u8; 64];
        let mut i = 0usize;
        while i < 16 {
            let bit = 1u8 << (i / 2);
            m[4 * i] = bit;
            m[4 * i + 1] = bit;
            m[4 * i + 2] = bit;
            m[4 * i + 3] = bit;
            i += 1;
        }
        Align64(m)
    };

    fn pack_weights_umopa<E: Field>(weights: &[E]) -> Vec<u8> {
        let groups8 = weights.len().div_ceil(64) * 8;
        let mut out = vec![0u8; groups8 * 128];
        for s in 0..groups8 * 2 {
            let mut wb = [[0u8; 16]; 4];
            for r in 0..4 {
                let idx = 4 * s + r;
                if idx < weights.len() {
                    let limbs = weights[idx].to_limbs();
                    for l in 0..4 {
                        let b = limbs[l].to_le_bytes();
                        wb[r][4 * l..4 * l + 4].copy_from_slice(&b);
                    }
                }
            }
            let dst = &mut out[s * 64..(s + 1) * 64];
            for j in 0..16 {
                for r in 0..4 {
                    dst[4 * j + r] = wb[r][j];
                }
            }
        }
        out
    }

    macro_rules! ext2_tile_reduce {
        ($base:literal, $o0:literal, $o1:literal) => {
            concat!(
                "uzp {{z8.s, z9.s}}, z0.s, z2.s\n",
                "uzp {{z10.s, z11.s}}, z4.s, z6.s\n",
                "uzp {{z12.s, z13.s}}, z1.s, z3.s\n",
                "uzp {{z14.s, z15.s}}, z5.s, z7.s\n",
                "lsl z9.s, z9.s, #8\n",
                "lsl z11.s, z11.s, #8\n",
                "lsl z13.s, z13.s, #8\n",
                "lsl z15.s, z15.s, #8\n",
                "add z8.s, z8.s, z9.s\n",
                "add z10.s, z10.s, z11.s\n",
                "add z12.s, z12.s, z13.s\n",
                "add z14.s, z14.s, z15.s\n",
                "uzp {{z0.s, z1.s}}, z8.s, z10.s\n",
                "uzp {{z2.s, z3.s}}, z12.s, z14.s\n",
                "lsl z4.d, z1.d, #16\n",
                "lsr z5.d, z1.d, #48\n",
                "lsl z6.d, z3.d, #16\n",
                "lsr z7.d, z3.d, #48\n",
                "add z0.d, z0.d, z4.d\n",
                "add z2.d, z2.d, z6.d\n",
                "bic z4.d, z4.d, z0.d\n",
                "bic z6.d, z6.d, z2.d\n",
                "lsr z4.d, z4.d, #63\n",
                "lsr z6.d, z6.d, #63\n",
                "add z5.d, z5.d, z4.d\n",
                "add z7.d, z7.d, z6.d\n",
                "mul z5.d, z5.d, #59\n",
                "mul z7.d, z7.d, #59\n",
                "add z8.d, z0.d, z5.d\n",
                "add z10.d, z2.d, z7.d\n",
                "bic z0.d, z0.d, z8.d\n",
                "bic z2.d, z2.d, z10.d\n",
                "add z9.d, z8.d, z26.d\n",
                "add z11.d, z10.d, z26.d\n",
                "bic z12.d, z8.d, z9.d\n",
                "bic z13.d, z10.d, z11.d\n",
                "orr z0.d, z0.d, z12.d\n",
                "orr z2.d, z2.d, z13.d\n",
                "asr z0.d, z0.d, #63\n",
                "asr z2.d, z2.d, #63\n",
                "bsl z9.d, z9.d, z8.d, z0.d\n",
                "bsl z11.d, z11.d, z10.d, z2.d\n",
                "st1d {{z9.d}}, p4, [", $base, ", ", $o0, ", mul vl]\n",
                "st1d {{z11.d}}, p4, [", $base, ", ", $o1, ", mul vl]\n",
            )
        };
    }

    macro_rules! ext2_tile_lo {
        ($za:literal, $base:literal, $o0:literal, $o1:literal) => {
            concat!(
                "mova {{z0.s-z3.s}}, ", $za, ".s[w13, 0:3]\n",
                "mova {{z4.s-z7.s}}, ", $za, ".s[w14, 0:3]\n",
                "lsr z2.s, z2.s, #1\n",
                "lsr z3.s, z3.s, #1\n",
                "lsr z4.s, z4.s, #2\n",
                "lsr z5.s, z5.s, #2\n",
                "lsr z6.s, z6.s, #3\n",
                "lsr z7.s, z7.s, #3\n",
                ext2_tile_reduce!($base, $o0, $o1),
            )
        };
    }

    macro_rules! ext2_tile_hi {
        ($za:literal, $base:literal, $o0:literal, $o1:literal) => {
            concat!(
                "mova {{z0.s-z3.s}}, ", $za, ".s[w13, 0:3]\n",
                "mova {{z4.s-z7.s}}, ", $za, ".s[w14, 0:3]\n",
                "lsr z0.s, z0.s, #4\n",
                "lsr z1.s, z1.s, #4\n",
                "lsr z2.s, z2.s, #5\n",
                "lsr z3.s, z3.s, #5\n",
                "lsr z4.s, z4.s, #6\n",
                "lsr z5.s, z5.s, #6\n",
                "lsr z6.s, z6.s, #7\n",
                "lsr z7.s, z7.s, #7\n",
                ext2_tile_reduce!($base, $o0, $o1),
            )
        };
    }

    macro_rules! fp128_tile_reduce {
        ($base:literal, $o0:literal, $o1:literal) => {
            concat!(
                "uzp {{z8.s, z9.s}}, z0.s, z2.s\n",
                "uzp {{z10.s, z11.s}}, z4.s, z6.s\n",
                "uzp {{z12.s, z13.s}}, z1.s, z3.s\n",
                "uzp {{z14.s, z15.s}}, z5.s, z7.s\n",
                "lsl z9.s, z9.s, #8\n",
                "lsl z11.s, z11.s, #8\n",
                "lsl z13.s, z13.s, #8\n",
                "lsl z15.s, z15.s, #8\n",
                "add z8.s, z8.s, z9.s\n",
                "add z10.s, z10.s, z11.s\n",
                "add z12.s, z12.s, z13.s\n",
                "add z14.s, z14.s, z15.s\n",
                "uzp {{z0.s, z1.s}}, z8.s, z10.s\n",
                "uzp {{z2.s, z3.s}}, z12.s, z14.s\n",
                "uzp {{z4.d, z5.d}}, z0.d, z2.d\n",
                "uzp {{z6.d, z7.d}}, z1.d, z3.d\n",
                "lsl z8.d, z6.d, #16\n",
                "lsr z9.d, z6.d, #48\n",
                "add z0.d, z4.d, z8.d\n",
                "bic z8.d, z8.d, z0.d\n",
                "lsr z8.d, z8.d, #63\n",
                "add z9.d, z9.d, z8.d\n",
                "lsl z10.d, z7.d, #16\n",
                "lsr z11.d, z7.d, #48\n",
                "add z1.d, z5.d, z10.d\n",
                "bic z10.d, z10.d, z1.d\n",
                "lsr z10.d, z10.d, #63\n",
                "add z11.d, z11.d, z10.d\n",
                "add z2.d, z1.d, z9.d\n",
                "bic z1.d, z1.d, z2.d\n",
                "lsr z1.d, z1.d, #63\n",
                "add z11.d, z11.d, z1.d\n",
                "mul z11.d, p4/m, z11.d, z26.d\n",
                "add z3.d, z0.d, z11.d\n",
                "bic z0.d, z0.d, z3.d\n",
                "lsr z0.d, z0.d, #63\n",
                "add z4.d, z2.d, z0.d\n",
                "bic z2.d, z2.d, z4.d\n",
                "add z5.d, z3.d, z26.d\n",
                "bic z6.d, z3.d, z5.d\n",
                "lsr z6.d, z6.d, #63\n",
                "add z7.d, z4.d, z6.d\n",
                "bic z6.d, z4.d, z7.d\n",
                "orr z2.d, z2.d, z6.d\n",
                "asr z2.d, z2.d, #63\n",
                "bsl z5.d, z5.d, z3.d, z2.d\n",
                "bsl z7.d, z7.d, z4.d, z2.d\n",
                "zip1 z6.d, z5.d, z7.d\n",
                "zip2 z7.d, z5.d, z7.d\n",
                "st1d {{z6.d}}, p4, [", $base, ", ", $o0, ", mul vl]\n",
                "st1d {{z7.d}}, p4, [", $base, ", ", $o1, ", mul vl]\n",
            )
        };
    }

    macro_rules! fp128_tile_lo {
        ($za:literal, $base:literal, $o0:literal, $o1:literal) => {
            concat!(
                "mova {{z0.s-z3.s}}, ", $za, ".s[w13, 0:3]\n",
                "mova {{z4.s-z7.s}}, ", $za, ".s[w14, 0:3]\n",
                "lsr z2.s, z2.s, #1\n",
                "lsr z3.s, z3.s, #1\n",
                "lsr z4.s, z4.s, #2\n",
                "lsr z5.s, z5.s, #2\n",
                "lsr z6.s, z6.s, #3\n",
                "lsr z7.s, z7.s, #3\n",
                fp128_tile_reduce!($base, $o0, $o1),
            )
        };
    }

    macro_rules! fp128_tile_hi {
        ($za:literal, $base:literal, $o0:literal, $o1:literal) => {
            concat!(
                "mova {{z0.s-z3.s}}, ", $za, ".s[w13, 0:3]\n",
                "mova {{z4.s-z7.s}}, ", $za, ".s[w14, 0:3]\n",
                "lsr z0.s, z0.s, #4\n",
                "lsr z1.s, z1.s, #4\n",
                "lsr z2.s, z2.s, #5\n",
                "lsr z3.s, z3.s, #5\n",
                "lsr z4.s, z4.s, #6\n",
                "lsr z5.s, z5.s, #6\n",
                "lsr z6.s, z6.s, #7\n",
                "lsr z7.s, z7.s, #7\n",
                fp128_tile_reduce!($base, $o0, $o1),
            )
        };
    }

    #[inline(never)]
    unsafe fn umopa_materialize_ext2_blocks8(
        row_ptrs: *const *const u64,
        first_word: usize,
        buf: *mut u64,
        w_pack: *const u8,
        out: *mut u64,
        groups8: usize,
        n_blocks8: usize,
    ) {
        let mask_ptr = BIT_MASK.0.as_ptr();
        let row_stride_bytes = groups8 * 8;
        // SAFETY: materialize_range supplies groups8 * 8 padded row pointers,
        // groups8 * 128 weight bytes, and scratch for eight words per row.
        // Each block reads eight words per row and writes 512 field elements.
        unsafe {
            asm!(
                ".arch_extension sme2",
                "smstart",
                "ptrue p0.b",
                "ptrue p4.d",
                "ld1b {{z24.b}}, p0/z, [{mask}]",
                "dup z26.d, #59",

                "1:",
                "mov x9, {row_ptrs}",
                "mov x14, {buf}",
                "lsr x10, {groups8}, #3",
                "20:",
                "mov w12, #0",
                "21:",
                "ldr x11, [x9], #8",
                "add x11, x11, {first_bytes}",
                "ld1b {{za0h.b[w12, 0]}}, p0/z, [x11]",
                "add w12, w12, #1",
                "cmp w12, #64",
                "b.lt 21b",
                "mov x11, x14",
                "mov w12, #0",
                "22:",
                "mova z0.b, p0/m, za0v.b[w12, 0]",
                "add w12, w12, #1",
                "mova z1.b, p0/m, za0v.b[w12, 0]",
                "st2w {{z0.s, z1.s}}, p0, [x11]",
                "add x11, x11, {row_stride}, lsl #1",
                "add w12, w12, #1",
                "cmp w12, #64",
                "b.lt 22b",
                "add x14, x14, #128",
                "subs x10, x10, #1",
                "b.ne 20b",
                "add {first_bytes}, {first_bytes}, #64",
                "mov x9, {buf}",
                "mov x15, #8",
                "10:",
                "zero {{za}}",
                "mov x10, {w_pack}",
                "mov x11, {groups8}",
                "add x12, x9, {row_stride}, lsl #1",
                "add x13, x12, {row_stride}, lsl #1",
                "add x14, x13, {row_stride}, lsl #1",
                "11:",
                "ld1b {{z4.b}}, p0/z, [x10]",
                "ld1b {{z5.b}}, p0/z, [x10, #1, mul vl]",
                "add x10, x10, #128",
                "ld1rd {{z0.d}}, p0/z, [x9]",
                "ld1rd {{z1.d}}, p0/z, [x12]",
                "ld1rd {{z2.d}}, p0/z, [x13]",
                "ld1rd {{z3.d}}, p0/z, [x14]",
                "and z0.d, z0.d, z24.d",
                "and z1.d, z1.d, z24.d",
                "and z2.d, z2.d, z24.d",
                "and z3.d, z3.d, z24.d",
                "umopa za0.s, p0/m, p0/m, z0.b, z4.b",
                "umopa za1.s, p0/m, p0/m, z1.b, z4.b",
                "umopa za2.s, p0/m, p0/m, z2.b, z4.b",
                "umopa za3.s, p0/m, p0/m, z3.b, z4.b",
                "ld1rd {{z0.d}}, p0/z, [x9, #8]",
                "ld1rd {{z1.d}}, p0/z, [x12, #8]",
                "ld1rd {{z2.d}}, p0/z, [x13, #8]",
                "ld1rd {{z3.d}}, p0/z, [x14, #8]",
                "add x9, x9, #16",
                "add x12, x12, #16",
                "add x13, x13, #16",
                "add x14, x14, #16",
                "and z0.d, z0.d, z24.d",
                "and z1.d, z1.d, z24.d",
                "and z2.d, z2.d, z24.d",
                "and z3.d, z3.d, z24.d",
                "umopa za0.s, p0/m, p0/m, z0.b, z5.b",
                "umopa za1.s, p0/m, p0/m, z1.b, z5.b",
                "umopa za2.s, p0/m, p0/m, z2.b, z5.b",
                "umopa za3.s, p0/m, p0/m, z3.b, z5.b",
                "subs x11, x11, #1",
                "b.ne 11b",
                "mov x9, x14",

                "add x12, {out}, #512",
                "mov w13, #0",
                "mov w14, #4",
                ext2_tile_lo!("za0h", "{out}", "#0", "#2"),
                ext2_tile_lo!("za1h", "{out}", "#4", "#6"),
                ext2_tile_lo!("za2h", "x12", "#0", "#2"),
                ext2_tile_lo!("za3h", "x12", "#4", "#6"),

                "mov w13, #8",
                "mov w14, #12",
                ext2_tile_hi!("za0h", "{out}", "#1", "#3"),
                ext2_tile_hi!("za1h", "{out}", "#5", "#7"),
                ext2_tile_hi!("za2h", "x12", "#1", "#3"),
                ext2_tile_hi!("za3h", "x12", "#5", "#7"),

                "add {out}, {out}, #1024",
                "subs x15, x15, #1",
                "b.ne 10b",

                "subs {n_blocks8}, {n_blocks8}, #1",
                "b.ne 1b",
                "smstop",
                row_ptrs = in(reg) row_ptrs,
                first_bytes = inout(reg) first_word * 8 => _,
                buf = in(reg) buf,
                w_pack = in(reg) w_pack,
                out = inout(reg) out => _,
                groups8 = in(reg) groups8,
                n_blocks8 = inout(reg) n_blocks8 => _,
                row_stride = in(reg) row_stride_bytes,
                mask = in(reg) mask_ptr,
                out("x9") _, out("x10") _, out("x11") _, out("x12") _, out("x13") _, out("x14") _, out("x15") _,
                out("p0") _, out("p4") _,
                out("v0") _, out("v1") _, out("v2") _, out("v3") _,
                out("v4") _, out("v5") _, out("v6") _, out("v7") _,
                out("v8") _, out("v9") _, out("v10") _, out("v11") _,
                out("v12") _, out("v13") _, out("v14") _, out("v15") _,
                out("v16") _, out("v17") _, out("v18") _, out("v19") _,
                out("v20") _, out("v21") _, out("v22") _, out("v23") _,
                out("v24") _, out("v25") _, out("v26") _, out("v27") _,
                out("v28") _, out("v29") _, out("v30") _, out("v31") _,
                options(nostack)
            );
        }
    }

    #[inline(never)]
    unsafe fn umopa_materialize_fp128_blocks8(
        row_ptrs: *const *const u64,
        first_word: usize,
        buf: *mut u64,
        w_pack: *const u8,
        out: *mut u64,
        groups8: usize,
        n_blocks8: usize,
    ) {
        let mask_ptr = BIT_MASK.0.as_ptr();
        let row_stride_bytes = groups8 * 8;
        let c_val: u64 = 0x6A23_801F;
        // SAFETY: materialize_range supplies groups8 * 8 padded row pointers,
        // groups8 * 128 weight bytes, and scratch for eight words per row.
        // Each block reads eight words per row and writes 512 field elements.
        unsafe {
            asm!(
                ".arch_extension sme2",
                "smstart",
                "ptrue p0.b",
                "ptrue p4.d",
                "ld1b {{z24.b}}, p0/z, [{mask}]",
                "dup z26.d, {c_val}",

                "1:",
                "mov x9, {row_ptrs}",
                "mov x14, {buf}",
                "lsr x10, {groups8}, #3",
                "20:",
                "mov w12, #0",
                "21:",
                "ldr x11, [x9], #8",
                "add x11, x11, {first_bytes}",
                "ld1b {{za0h.b[w12, 0]}}, p0/z, [x11]",
                "add w12, w12, #1",
                "cmp w12, #64",
                "b.lt 21b",
                "mov x11, x14",
                "mov w12, #0",
                "22:",
                "mova z0.b, p0/m, za0v.b[w12, 0]",
                "add w12, w12, #1",
                "mova z1.b, p0/m, za0v.b[w12, 0]",
                "st2w {{z0.s, z1.s}}, p0, [x11]",
                "add x11, x11, {row_stride}, lsl #1",
                "add w12, w12, #1",
                "cmp w12, #64",
                "b.lt 22b",
                "add x14, x14, #128",
                "subs x10, x10, #1",
                "b.ne 20b",
                "add {first_bytes}, {first_bytes}, #64",
                "mov x9, {buf}",
                "mov x15, #8",
                "10:",
                "zero {{za}}",
                "mov x10, {w_pack}",
                "mov x11, {groups8}",
                "add x12, x9, {row_stride}, lsl #1",
                "add x13, x12, {row_stride}, lsl #1",
                "add x14, x13, {row_stride}, lsl #1",
                "11:",
                "ld1b {{z4.b}}, p0/z, [x10]",
                "ld1b {{z5.b}}, p0/z, [x10, #1, mul vl]",
                "add x10, x10, #128",
                "ld1rd {{z0.d}}, p0/z, [x9]",
                "ld1rd {{z1.d}}, p0/z, [x12]",
                "ld1rd {{z2.d}}, p0/z, [x13]",
                "ld1rd {{z3.d}}, p0/z, [x14]",
                "and z0.d, z0.d, z24.d",
                "and z1.d, z1.d, z24.d",
                "and z2.d, z2.d, z24.d",
                "and z3.d, z3.d, z24.d",
                "umopa za0.s, p0/m, p0/m, z0.b, z4.b",
                "umopa za1.s, p0/m, p0/m, z1.b, z4.b",
                "umopa za2.s, p0/m, p0/m, z2.b, z4.b",
                "umopa za3.s, p0/m, p0/m, z3.b, z4.b",
                "ld1rd {{z0.d}}, p0/z, [x9, #8]",
                "ld1rd {{z1.d}}, p0/z, [x12, #8]",
                "ld1rd {{z2.d}}, p0/z, [x13, #8]",
                "ld1rd {{z3.d}}, p0/z, [x14, #8]",
                "add x9, x9, #16",
                "add x12, x12, #16",
                "add x13, x13, #16",
                "add x14, x14, #16",
                "and z0.d, z0.d, z24.d",
                "and z1.d, z1.d, z24.d",
                "and z2.d, z2.d, z24.d",
                "and z3.d, z3.d, z24.d",
                "umopa za0.s, p0/m, p0/m, z0.b, z5.b",
                "umopa za1.s, p0/m, p0/m, z1.b, z5.b",
                "umopa za2.s, p0/m, p0/m, z2.b, z5.b",
                "umopa za3.s, p0/m, p0/m, z3.b, z5.b",
                "subs x11, x11, #1",
                "b.ne 11b",
                "mov x9, x14",

                "add x12, {out}, #512",
                "mov w13, #0",
                "mov w14, #4",
                fp128_tile_lo!("za0h", "{out}", "#0", "#2"),
                fp128_tile_lo!("za1h", "{out}", "#4", "#6"),
                fp128_tile_lo!("za2h", "x12", "#0", "#2"),
                fp128_tile_lo!("za3h", "x12", "#4", "#6"),

                "mov w13, #8",
                "mov w14, #12",
                fp128_tile_hi!("za0h", "{out}", "#1", "#3"),
                fp128_tile_hi!("za1h", "{out}", "#5", "#7"),
                fp128_tile_hi!("za2h", "x12", "#1", "#3"),
                fp128_tile_hi!("za3h", "x12", "#5", "#7"),

                "add {out}, {out}, #1024",
                "subs x15, x15, #1",
                "b.ne 10b",

                "subs {n_blocks8}, {n_blocks8}, #1",
                "b.ne 1b",
                "smstop",
                row_ptrs = in(reg) row_ptrs,
                first_bytes = inout(reg) first_word * 8 => _,
                buf = in(reg) buf,
                w_pack = in(reg) w_pack,
                out = inout(reg) out => _,
                groups8 = in(reg) groups8,
                n_blocks8 = inout(reg) n_blocks8 => _,
                row_stride = in(reg) row_stride_bytes,
                mask = in(reg) mask_ptr,
                c_val = in(reg) c_val,
                out("x9") _, out("x10") _, out("x11") _, out("x12") _, out("x13") _, out("x14") _, out("x15") _,
                out("p0") _, out("p4") _,
                out("v0") _, out("v1") _, out("v2") _, out("v3") _,
                out("v4") _, out("v5") _, out("v6") _, out("v7") _,
                out("v8") _, out("v9") _, out("v10") _, out("v11") _,
                out("v12") _, out("v13") _, out("v14") _, out("v15") _,
                out("v16") _, out("v17") _, out("v18") _, out("v19") _,
                out("v20") _, out("v21") _, out("v22") _, out("v23") _,
                out("v24") _, out("v25") _, out("v26") _, out("v27") _,
                out("v28") _, out("v29") _, out("v30") _, out("v31") _,
                options(nostack)
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn materialize_range<E: Field>(
        words: &[u64],
        tail_words: usize,
        weights: &[E],
        w_pack: &[u8],
        row_ptrs: &[*const u64],
        buf: &mut [u64],
        start_word: usize,
        n_words: usize,
        dst: &mut [std::mem::MaybeUninit<E>],
    ) {
        let count = weights.len();
        let groups8 = count.div_ceil(64) * 8;
        let is_ext2 = std::any::TypeId::of::<E>() == std::any::TypeId::of::<Ext2>();
        let blocks8 = if usable() { n_words / 8 } else { 0 };
        if blocks8 > 0 {
            let out_ptr = dst.as_mut_ptr().cast::<u64>();
            // SAFETY: supports_materialize checked the field type and streaming vector length.
            // Each group of eight input words initializes 512 contiguous outputs.
            // The padded row pointers, weights, and scratch cover all groups.
            unsafe {
                if is_ext2 {
                    umopa_materialize_ext2_blocks8(
                        row_ptrs.as_ptr(),
                        start_word,
                        buf.as_mut_ptr(),
                        w_pack.as_ptr(),
                        out_ptr,
                        groups8,
                        blocks8,
                    );
                } else {
                    umopa_materialize_fp128_blocks8(
                        row_ptrs.as_ptr(),
                        start_word,
                        buf.as_mut_ptr(),
                        w_pack.as_ptr(),
                        out_ptr,
                        groups8,
                        blocks8,
                    );
                }
            }
        }
        let done_words = blocks8 * 8;
        if done_words < n_words {
            for lw in done_words..n_words {
                let w_idx = start_word + lw;
                let mut acc = [E::ZERO; 64];
                for (u, &wt) in weights.iter().enumerate() {
                    let mut bits = words[u * tail_words + w_idx];
                    while bits != 0 {
                        let bit = bits.trailing_zeros() as usize;
                        acc[bit] += wt;
                        bits &= bits - 1;
                    }
                }
                for (slot, value) in dst[lw * 64..][..64].iter_mut().zip(acc) {
                    slot.write(value);
                }
            }
        }
    }

    pub(super) fn materialize<E: Field>(words: &[u64], n: usize, weights: &[E]) -> Vec<E> {
        let count = weights.len();
        assert!(count > 0 && n.is_multiple_of(count));
        let tail = n / count;
        assert!(tail.is_multiple_of(64), "materialize needs whole-word blocks");
        assert!(words.len() * 64 >= n);
        assert_eq!(std::mem::size_of::<E>(), 16);
        let tail_words = tail / 64;
        let groups8 = count.div_ceil(64) * 8;
        let k_pad = groups8 * 8;
        let w_pack = pack_weights_umopa(weights);
        let zero_row = if count < k_pad {
            vec![0u64; tail_words]
        } else {
            Vec::new()
        };
        let mut xs = Vec::<E>::with_capacity(tail);
        let chunk_elems = crate::par::chunk_len(tail, 64 * 16, 64 * 16);
        crate::par::chunks_mut(
            &mut xs.spare_capacity_mut()[..tail],
            chunk_elems,
            || (),
            |start_elem, dst| {
                let row_ptrs: Vec<*const u64> = (0..k_pad)
                    .map(|u| {
                        if u < count {
                            words[u * tail_words..].as_ptr()
                        } else {
                            zero_row.as_ptr()
                        }
                    })
                    .collect();
                let mut buf = vec![0u64; 8 * k_pad];
                materialize_range(
                    words,
                    tail_words,
                    weights,
                    &w_pack,
                    &row_ptrs,
                    &mut buf,
                    start_elem / 64,
                    dst.len() / 64,
                    dst,
                );
            },
            |(), ()| (),
        );
        // SAFETY: Every chunk covers whole words. The vector and scalar loops
        // in materialize_range initialized all 64 outputs of every word.
        unsafe { xs.set_len(tail) };
        xs
    }

    #[repr(C)]
    struct DenseArgs {
        a_tiles: *const i16, // +0: [m_pairs][k_pairs][2][32] i16 (128 B per k_pair)
        b_tiles: *const i16, // +8: [n_pairs][k_pairs][2][32] i16 (128 B per k_pair)
        dst: *mut i64,       // +16: [c_out][next] i64
        k_pairs: usize,      // +24: k.div_ceil(2)
        m_pairs: usize,      // +32: c_out.div_ceil(32)
        n_pairs: usize,      // +40: full 32-col blocks = next / 32
        rows: usize,         // +48: c_out
        dst_stride: usize,   // +56: next * 8 (bytes)
    }

    /// Compute `dst = A * B^T` for `n_pairs` 32-column strips in one `smstart`..`smstop`,
    /// using 2-way `i16 -> i32` `SMOPA` into four 16x16 `i32` ZA tiles.
    #[inline(never)]
    unsafe fn dense_smopa_all(args: &DenseArgs) {
        if args.n_pairs == 0 || args.m_pairs == 0 {
            return;
        }
        // SAFETY: caller ensures `a_tiles` holds `m_pairs * k_pairs * 64` i16s,
        // `b_tiles` holds `n_pairs * k_pairs * 64` i16s, and `dst` holds
        // `rows * (dst_stride / 8)` i64s with `n_pairs * 32 <= dst_stride / 8`.
        unsafe {
            asm!(
                ".arch_extension sme2",
                "smstart",
                "ptrue p0.h",
                "ptrue p1.s",
                "ptrue p4.d",
                "ldr x0, [{args}, #8]",   // b_strip
                "ldr x1, [{args}, #16]",  // dst_col
                "ldr x2, [{args}, #40]",  // n_rem = n_pairs
                "ldr x14, [{args}, #48]", // rows
                "ldr x15, [{args}, #56]", // dst_stride
                "10:",
                "ldr x3, [{args}, #0]",   // a_ptr
                "ldr x4, [{args}, #32]",  // m_rem = m_pairs
                "mov x5, #0",             // row_idx = 0
                "mov x10, x1",            // row_dst = dst_col
                "20:",
                "zero {{za}}",
                "mov x7, x0",             // b_ptr = b_strip
                "ldr x6, [{args}, #24]",  // k_rem = k_pairs
                "21:",
                "ld1h {{z0.h}}, p0/z, [x7]",
                "ld1h {{z1.h}}, p0/z, [x7, #1, mul vl]",
                "ld1h {{z2.h}}, p0/z, [x3]",
                "ld1h {{z3.h}}, p0/z, [x3, #1, mul vl]",
                "smopa za0.s, p0/m, p0/m, z2.h, z0.h",
                "smopa za1.s, p0/m, p0/m, z2.h, z1.h",
                "smopa za2.s, p0/m, p0/m, z3.h, z0.h",
                "smopa za3.s, p0/m, p0/m, z3.h, z1.h",
                "add x7, x7, #128",
                "add x3, x3, #128",
                "subs x6, x6, #1",
                "b.ne 21b",

                // Unpack za0/za1 (first 16 rows) and za2/za3 (next 16 rows) to i64
                "mov w12, #0",
                "22:",
                "cmp x5, x14",
                "b.hs 24f",
                "mova z0.s, p1/m, za0h.s[w12, 0]",
                "mova z1.s, p1/m, za1h.s[w12, 0]",
                "sunpklo z2.d, z0.s",
                "sunpkhi z3.d, z0.s",
                "sunpklo z4.d, z1.s",
                "sunpkhi z5.d, z1.s",
                "st1d {{z2.d}}, p4, [x10]",
                "st1d {{z3.d}}, p4, [x10, #1, mul vl]",
                "st1d {{z4.d}}, p4, [x10, #2, mul vl]",
                "st1d {{z5.d}}, p4, [x10, #3, mul vl]",
                "add x10, x10, x15",
                "add x5, x5, #1",
                "add w12, w12, #1",
                "cmp w12, #16",
                "b.lt 22b",

                "mov w12, #0",
                "23:",
                "cmp x5, x14",
                "b.hs 24f",
                "mova z0.s, p1/m, za2h.s[w12, 0]",
                "mova z1.s, p1/m, za3h.s[w12, 0]",
                "sunpklo z2.d, z0.s",
                "sunpkhi z3.d, z0.s",
                "sunpklo z4.d, z1.s",
                "sunpkhi z5.d, z1.s",
                "st1d {{z2.d}}, p4, [x10]",
                "st1d {{z3.d}}, p4, [x10, #1, mul vl]",
                "st1d {{z4.d}}, p4, [x10, #2, mul vl]",
                "st1d {{z5.d}}, p4, [x10, #3, mul vl]",
                "add x10, x10, x15",
                "add x5, x5, #1",
                "add w12, w12, #1",
                "cmp w12, #16",
                "b.lt 23b",

                "24:",
                "subs x4, x4, #1",
                "b.ne 20b",

                // Advance b_strip by k_pairs * 128, dst_col by 32 * 8 = 256
                "ldr x6, [{args}, #24]",
                "add x0, x0, x6, lsl #7",
                "add x1, x1, #256",
                "subs x2, x2, #1",
                "b.ne 10b",

                "smstop",
                args = in(reg) args as *const DenseArgs,
                out("x0") _, out("x1") _, out("x2") _, out("x3") _,
                out("x4") _, out("x5") _, out("x6") _, out("x7") _,
                out("x10") _, out("x12") _, out("x14") _, out("x15") _,
                out("p0") _, out("p1") _, out("p4") _,
                out("v0") _, out("v1") _, out("v2") _, out("v3") _,
                out("v4") _, out("v5") _, out("v6") _, out("v7") _,
                out("v8") _, out("v9") _, out("v10") _, out("v11") _,
                out("v12") _, out("v13") _, out("v14") _, out("v15") _,
                out("v16") _, out("v17") _, out("v18") _, out("v19") _,
                out("v20") _, out("v21") _, out("v22") _, out("v23") _,
                out("v24") _, out("v25") _, out("v26") _, out("v27") _,
                out("v28") _, out("v29") _, out("v30") _, out("v31") _,
                options(nostack)
            );
        }
    }

    pub(super) trait IntSample: Copy + Sync {
        fn to_i16(self) -> i16;
        fn to_i64(self) -> i64;
    }

    impl IntSample for i64 {
        #[inline(always)]
        fn to_i16(self) -> i16 {
            self as i16
        }

        #[inline(always)]
        fn to_i64(self) -> i64 {
            self
        }
    }

    impl IntSample for i16 {
        #[inline(always)]
        fn to_i16(self) -> i16 {
            self
        }

        #[inline(always)]
        fn to_i64(self) -> i64 {
            i64::from(self)
        }
    }

    pub(super) fn dense_layer_i16<T: IntSample>(
        groups: usize,
        c_in: usize,
        c_out: usize,
        radix: usize,
        coeffs: &[i8],
        input: &[T],
        out: &mut [i64],
    ) {
        let k = c_in * radix;
        assert_eq!(coeffs.len(), groups * c_out * k);
        let remaining = input.len() / (groups * c_in);
        assert_eq!(input.len(), groups * c_in * remaining);
        assert!(remaining.is_multiple_of(radix), "partial input block");
        let next = remaining / radix;
        assert_eq!(out.len(), groups * c_out * next);
        let k_pairs = k.div_ceil(2);
        let m_pairs = c_out.div_ceil(2 * LANES);
        let a_group_len = m_pairs * k_pairs * 4 * LANES;
        let mut a_all = vec![0i16; groups * a_group_len];
        for g in 0..groups {
            let a_tiles = &mut a_all[g * a_group_len..(g + 1) * a_group_len];
            for o in 0..c_out {
                let mp = o / (2 * LANES);
                let half = (o / LANES) % 2;
                let lane = o % LANES;
                let src = &coeffs[(g * c_out + o) * k..][..k];
                let mut kp = 0;
                while 2 * kp + 1 < k {
                    let base = (mp * k_pairs + kp) * 4 * LANES + half * 2 * LANES + 2 * lane;
                    a_tiles[base] = i16::from(src[2 * kp]);
                    a_tiles[base + 1] = i16::from(src[2 * kp + 1]);
                    kp += 1;
                }
                if k % 2 == 1 {
                    let base = (mp * k_pairs + kp) * 4 * LANES + half * 2 * LANES + 2 * lane;
                    a_tiles[base] = i16::from(src[2 * kp]);
                }
            }
        }
        let threads = crate::par::threads();
        let chunk = if threads <= 1 {
            next.max(1)
        } else {
            next.div_ceil(threads).next_multiple_of(32).max(32)
        };
        crate::par::column_chunks(out, groups * c_out, next, chunk, |range, columns| {
            if !usable() {
                for g in 0..groups {
                    for o in 0..c_out {
                        let c = &coeffs[(g * c_out + o) * k..][..k];
                        let row = columns.row(g * c_out + o);
                        for (off, dst) in row.iter_mut().enumerate() {
                            let rem = range.start + off;
                            let mut sum = 0i64;
                            for i in 0..c_in {
                                let src = &input[(g * c_in + i) * remaining + rem * radix..][..radix];
                                let cw = &c[i * radix..][..radix];
                                for (&coeff, &x) in cw.iter().zip(src) {
                                    sum += i64::from(coeff) * x.to_i64();
                                }
                            }
                            *dst = sum;
                        }
                    }
                }
                return;
            }
            let len = range.len();
            let n_pairs = len / (2 * LANES);
            let mut b_tiles = vec![0i16; n_pairs.max(1) * k_pairs * 4 * LANES];
            let dst_stride_bytes = columns.row_stride() * 8;
            for g in 0..groups {
                let a_tiles = &a_all[g * a_group_len..(g + 1) * a_group_len];
                if n_pairs > 0 {
                    if k % 2 == 1 {
                        b_tiles.fill(0);
                    }
                    let strip_len = k_pairs * 4 * LANES;
                    for np in 0..n_pairs {
                        let b_np = &mut b_tiles[np * strip_len..][..strip_len];
                        let rem0 = range.start + np * 2 * LANES;
                        for i in 0..c_in {
                            let i_base = (g * c_in + i) * remaining + rem0 * radix;
                            let k_start = i * radix;
                            if radix.is_multiple_of(2) {
                                let kp0 = k_start / 2;
                                for s in 0..2 * LANES {
                                    let half = s / LANES;
                                    let lane = s % LANES;
                                    let dst_lane = half * 2 * LANES + 2 * lane;
                                    let src = &input[i_base + s * radix..][..radix];
                                    let mut r = 0;
                                    while r < radix {
                                        let base = (kp0 + r / 2) * 4 * LANES + dst_lane;
                                        b_np[base] = src[r].to_i16();
                                        b_np[base + 1] = src[r + 1].to_i16();
                                        r += 2;
                                    }
                                }
                            } else {
                                for s in 0..2 * LANES {
                                    let half = s / LANES;
                                    let lane = s % LANES;
                                    let dst_lane = half * 2 * LANES + 2 * lane;
                                    let src = &input[i_base + s * radix..][..radix];
                                    for (r, &v) in src.iter().enumerate() {
                                        let k_idx = k_start + r;
                                        let kp = k_idx / 2;
                                        let sub = k_idx % 2;
                                        b_np[kp * 4 * LANES + dst_lane + sub] = v.to_i16();
                                    }
                                }
                            }
                        }
                    }
                    let args = DenseArgs {
                        a_tiles: a_tiles.as_ptr(),
                        b_tiles: b_tiles.as_ptr(),
                        dst: columns.row_ptr_mut(g * c_out),
                        k_pairs,
                        m_pairs,
                        n_pairs,
                        rows: c_out,
                        dst_stride: dst_stride_bytes,
                    };
                    // SAFETY: `columns` exclusively owns `len >= n_pairs * 32` columns
                    // for rows `g * c_out .. (g + 1) * c_out` at stride `dst_stride_bytes`.
                    unsafe { dense_smopa_all(&args) };
                }
                let done = n_pairs * 2 * LANES;
                if done < len {
                    let tail_n = len - done;
                    let tail_b = &mut b_tiles[..k_pairs * 4 * LANES];
                    tail_b.fill(0);
                    let rem0 = range.start + done;
                    for i in 0..c_in {
                        let i_base = (g * c_in + i) * remaining + rem0 * radix;
                        let k_start = i * radix;
                        for s in 0..tail_n {
                            let half = s / LANES;
                            let lane = s % LANES;
                            let dst_lane = half * 2 * LANES + 2 * lane;
                            let src = &input[i_base + s * radix..][..radix];
                            for (r, &v) in src.iter().enumerate() {
                                let k_idx = k_start + r;
                                let kp = k_idx / 2;
                                let sub = k_idx % 2;
                                tail_b[kp * 4 * LANES + dst_lane + sub] = v.to_i16();
                            }
                        }
                    }
                    let mut tail_dst = vec![0i64; c_out * 2 * LANES];
                    let args = DenseArgs {
                        a_tiles: a_tiles.as_ptr(),
                        b_tiles: tail_b.as_ptr(),
                        dst: tail_dst.as_mut_ptr(),
                        k_pairs,
                        m_pairs,
                        n_pairs: 1,
                        rows: c_out,
                        dst_stride: 2 * LANES * 8,
                    };
                    // SAFETY: `tail_b` holds one 32-col strip and `tail_dst` holds `c_out * 32` i64s.
                    unsafe { dense_smopa_all(&args) };
                    for o in 0..c_out {
                        columns.row(g * c_out + o)[done..][..tail_n]
                            .copy_from_slice(&tail_dst[o * 2 * LANES..][..tail_n]);
                    }
                }
            }
        });
    }
}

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
}

/// See [`crate::planes::first_layer_planes`]. Needs
/// [`supports_first_layer`].
pub fn first_layer_planes(planes: &TernaryPlanes, source: &[u64], out: &mut [i64]) {
    FirstLayer::new(planes).run(source, out);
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
    if !supports_i16i32() || k == 0 || c_out == 0 || !usable() {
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
        dst: *mut i64,   // +8: dst + col (row 0 pointer)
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
        dst_stride: usize,       // +56: next * 8 bytes
    }

    /// Run all non-zero 32-source blocks inside a single `smstart`..`smstop`:
    /// lockstep 2-tile transpose (`za0h` + `za1h` -> full 128 B cache-line writes),
    /// interleaved single-vector loads with `BMOPA`/`BMOPS` (two-tile and odd
    /// one-tile groups), and direct 256-byte streaming-mode `st1d` writes.
    #[inline(never)]
    unsafe fn first_layer_blocks(args: &FirstLayerBlocksArgs) {
        if args.n_specs == 0 {
            return;
        }
        // SAFETY: caller ensures every `specs[i].src` holds `32 * k` u32s,
        // `specs[i].dst` has `rows` rows of 32 writable i64s at `dst_stride`,
        // `xs` holds `32 * k` u32s, `pq` matches `FirstLayer::new`, `bias` has
        // `rows` i64s, and `k` is a positive multiple of 16.
        unsafe {
            asm!(
                ".arch_extension sme2",
                "smstart",
                "ptrue p0.s",
                "ptrue p1.d",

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

                // Two row tiles, interleaved single-vector loads (two words / iter)
                "21:",
                "ld1w {{z0.s}}, p0/z, [x7]",
                "ld1w {{z1.s}}, p0/z, [x7, #1, mul vl]",
                "ld1w {{z2.s}}, p0/z, [x3]",
                "ld1w {{z3.s}}, p0/z, [x3, #1, mul vl]",
                "ld1w {{z4.s}}, p0/z, [x3, #2, mul vl]",
                "ld1w {{z5.s}}, p0/z, [x3, #3, mul vl]",
                "bmopa za0.s, p0/m, p0/m, z2.s, z0.s",
                "bmopa za1.s, p0/m, p0/m, z2.s, z1.s",
                "bmopa za2.s, p0/m, p0/m, z3.s, z0.s",
                "bmopa za3.s, p0/m, p0/m, z3.s, z1.s",
                "bmops za0.s, p0/m, p0/m, z4.s, z0.s",
                "bmops za1.s, p0/m, p0/m, z4.s, z1.s",
                "bmops za2.s, p0/m, p0/m, z5.s, z0.s",
                "bmops za3.s, p0/m, p0/m, z5.s, z1.s",
                "ld1w {{z0.s}}, p0/z, [x7, #2, mul vl]",
                "ld1w {{z1.s}}, p0/z, [x7, #3, mul vl]",
                "ld1w {{z2.s}}, p0/z, [x3, #4, mul vl]",
                "ld1w {{z3.s}}, p0/z, [x3, #5, mul vl]",
                "ld1w {{z4.s}}, p0/z, [x3, #6, mul vl]",
                "ld1w {{z5.s}}, p0/z, [x3, #7, mul vl]",
                "bmopa za0.s, p0/m, p0/m, z2.s, z0.s",
                "bmopa za1.s, p0/m, p0/m, z2.s, z1.s",
                "bmopa za2.s, p0/m, p0/m, z3.s, z0.s",
                "bmopa za3.s, p0/m, p0/m, z3.s, z1.s",
                "bmops za0.s, p0/m, p0/m, z4.s, z0.s",
                "bmops za1.s, p0/m, p0/m, z4.s, z1.s",
                "bmops za2.s, p0/m, p0/m, z5.s, z0.s",
                "bmops za3.s, p0/m, p0/m, z5.s, z1.s",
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
                out("p0") _, out("p1") _,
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

    /// Interleave rows `[row][k]` into tiles `[tile][w][16]`, zero padded.
    fn interleave(rows: &[u32], count: usize, k: usize, tiles: usize) -> Vec<u32> {
        let mut out = vec![0u32; tiles * LANES * k];
        for row in 0..count {
            let (tile, lane) = (row / LANES, row % LANES);
            for w in 0..k {
                out[(tile * k + w) * LANES + lane] = rows[row * k + w];
            }
        }
        out
    }

    /// The planes of a first layer in the layout of [`block`], with each
    /// row's bias.
    pub(super) struct FirstLayer {
        rows: usize,
        words64: usize,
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
            let positive = planes.positive();
            let negative = &planes.negative;
            let to_u32 = |plane: &[u64]| -> Vec<u32> {
                plane
                    .iter()
                    .flat_map(|&w| [w as u32, (w >> 32) as u32])
                    .collect()
            };
            let bias = (0..rows)
                .map(|r| {
                    let count = |plane: &[u64]| -> i64 {
                        plane[r * words64..(r + 1) * words64]
                            .iter()
                            .map(|w| i64::from(w.count_ones()))
                            .sum()
                    };
                    count(&positive) - count(negative)
                })
                .collect();
            let ps = interleave(&to_u32(&positive), rows, k, tiles);
            let qs = interleave(&to_u32(negative), rows, k, tiles);
            let mut pq = Vec::with_capacity(2 * tiles * k * LANES);
            for rp in 0..tiles / 2 {
                for w in 0..k {
                    for (plane, t) in [
                        (&ps, 2 * rp),
                        (&ps, 2 * rp + 1),
                        (&qs, 2 * rp),
                        (&qs, 2 * rp + 1),
                    ] {
                        pq.extend_from_slice(&plane[(t * k + w) * LANES..][..LANES]);
                    }
                }
            }
            if tiles % 2 == 1 {
                let t = tiles - 1;
                for w in 0..k {
                    for plane in [&ps, &qs] {
                        pq.extend_from_slice(&plane[(t * k + w) * LANES..][..LANES]);
                    }
                }
            }
            Self {
                rows,
                words64,
                pq,
                bias,
            }
        }

        pub(super) fn run(&self, source: &[u64], dst: &mut [i64]) {
            let (rows, words64) = (self.rows, self.words64);
            let k = 2 * words64;
            let next = source.len() / words64;
            assert_eq!(source.len(), next * words64);
            assert_eq!(dst.len(), rows * next);
            if rows == 0 {
                return;
            }
            // SAFETY: a u64 slice reinterpreted as twice as many u32 words in
            // little-endian order, matching `to_u32` in `new`.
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
                        dst[row * next + first..][..2 * LANES].fill(0);
                    }
                } else {
                    specs.push(BlockSpec {
                        src: src32[first * k..].as_ptr(),
                        dst: dst[first..].as_mut_ptr(),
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
                    dst_stride: next * 8,
                };
                // SAFETY: all specs point to full 32-source blocks inside `src32`
                // and disjoint 32-column slices of `dst`.
                unsafe { first_layer_blocks(&args) };
            }
            let done = full_blocks * 2 * LANES;
            if done < next {
                let count = next - done;
                let span = &source[done * words64..];
                if span.iter().all(|&w| w == 0) {
                    for row in 0..rows {
                        dst[row * next + done..][..count].fill(0);
                    }
                } else {
                    let mut padded = vec![0u32; 2 * LANES * k];
                    padded[..count * k].copy_from_slice(&src32[done * k..]);
                    let mut tail_dst = vec![0i64; rows * 2 * LANES];
                    let spec = BlockSpec {
                        src: padded.as_ptr(),
                        dst: tail_dst.as_mut_ptr(),
                    };
                    let args = FirstLayerBlocksArgs {
                        specs: &spec,
                        n_specs: 1,
                        xs: xs.as_mut_ptr(),
                        pq: self.pq.as_ptr(),
                        bias: self.bias.as_ptr(),
                        k,
                        rows,
                        dst_stride: 2 * LANES * 8,
                    };
                    // SAFETY: `padded` holds 32*k u32s and `tail_dst` holds rows*32 i64s.
                    unsafe { first_layer_blocks(&args) };
                    for row in 0..rows {
                        dst[row * next + done..][..count]
                            .copy_from_slice(&tail_dst[row * 2 * LANES..][..count]);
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
                "lsl x11, {groups8}, #1",
                "add x12, x9, {row_stride}, lsl #1",
                "add x13, x12, {row_stride}, lsl #1",
                "add x14, x13, {row_stride}, lsl #1",
                "11:",
                "ld1b {{z4.b}}, p0/z, [x10]",
                "add x10, x10, #64",
                "ld1rd {{z0.d}}, p0/z, [x9]",
                "add x9, x9, #8",
                "and z0.d, z0.d, z24.d",
                "umopa za0.s, p0/m, p0/m, z0.b, z4.b",
                "ld1rd {{z1.d}}, p0/z, [x12]",
                "add x12, x12, #8",
                "and z1.d, z1.d, z24.d",
                "umopa za1.s, p0/m, p0/m, z1.b, z4.b",
                "ld1rd {{z2.d}}, p0/z, [x13]",
                "add x13, x13, #8",
                "and z2.d, z2.d, z24.d",
                "umopa za2.s, p0/m, p0/m, z2.b, z4.b",
                "ld1rd {{z3.d}}, p0/z, [x14]",
                "add x14, x14, #8",
                "and z3.d, z3.d, z24.d",
                "umopa za3.s, p0/m, p0/m, z3.b, z4.b",
                "subs x11, x11, #1",
                "b.ne 11b",
                "mov x9, x14",

                "mov w13, #0",
                "add x12, {out}, #512",
                "12:",
                "add w14, w13, #4",
                "mova {{z0.s-z3.s}}, za0h.s[w13, 0:3]",
                "mova {{z4.s-z7.s}}, za0h.s[w14, 0:3]",
                "lsr z2.s, z2.s, #1",
                "lsr z3.s, z3.s, #1",
                "lsr z4.s, z4.s, #2",
                "lsr z5.s, z5.s, #2",
                "lsr z6.s, z6.s, #3",
                "lsr z7.s, z7.s, #3",
                "tbz w13, #3, 31f",
                "lsr z0.s, z0.s, #4",
                "lsr z1.s, z1.s, #4",
                "lsr z2.s, z2.s, #4",
                "lsr z3.s, z3.s, #4",
                "lsr z4.s, z4.s, #4",
                "lsr z5.s, z5.s, #4",
                "lsr z6.s, z6.s, #4",
                "lsr z7.s, z7.s, #4",
                "31:",
                "uzp {{z8.s, z9.s}}, z0.s, z2.s",
                "uzp {{z10.s, z11.s}}, z4.s, z6.s",
                "uzp {{z12.s, z13.s}}, z1.s, z3.s",
                "uzp {{z14.s, z15.s}}, z5.s, z7.s",
                "lsl z9.s, z9.s, #8",
                "lsl z11.s, z11.s, #8",
                "lsl z13.s, z13.s, #8",
                "lsl z15.s, z15.s, #8",
                "add z8.s, z8.s, z9.s",
                "add z10.s, z10.s, z11.s",
                "add z12.s, z12.s, z13.s",
                "add z14.s, z14.s, z15.s",
                "uzp {{z0.s, z1.s}}, z8.s, z10.s",
                "uzp {{z2.s, z3.s}}, z12.s, z14.s",

                "lsl z4.d, z1.d, #16",
                "lsr z5.d, z1.d, #48",
                "lsl z6.d, z3.d, #16",
                "lsr z7.d, z3.d, #48",
                "add z0.d, z0.d, z4.d",
                "add z2.d, z2.d, z6.d",
                "bic z4.d, z4.d, z0.d",
                "bic z6.d, z6.d, z2.d",
                "lsr z4.d, z4.d, #63",
                "lsr z6.d, z6.d, #63",
                "add z5.d, z5.d, z4.d",
                "add z7.d, z7.d, z6.d",
                "lsl z8.d, z5.d, #6",
                "lsl z9.d, z5.d, #2",
                "lsl z10.d, z7.d, #6",
                "lsl z11.d, z7.d, #2",
                "sub z8.d, z8.d, z9.d",
                "sub z10.d, z10.d, z11.d",
                "sub z5.d, z8.d, z5.d",
                "sub z7.d, z10.d, z7.d",
                "add z8.d, z0.d, z5.d",
                "add z10.d, z2.d, z7.d",
                "bic z0.d, z0.d, z8.d",
                "bic z2.d, z2.d, z10.d",
                "add z9.d, z8.d, z26.d",
                "add z11.d, z10.d, z26.d",
                "bic z12.d, z8.d, z9.d",
                "bic z13.d, z10.d, z11.d",
                "orr z0.d, z0.d, z12.d",
                "orr z2.d, z2.d, z13.d",
                "asr z0.d, z0.d, #63",
                "asr z2.d, z2.d, #63",
                "bsl z9.d, z9.d, z8.d, z0.d",
                "bsl z11.d, z11.d, z10.d, z2.d",
                "st1d {{z9.d}}, p4, [{out}, #0, mul vl]",
                "st1d {{z11.d}}, p4, [{out}, #2, mul vl]",
                "mova {{z0.s-z3.s}}, za1h.s[w13, 0:3]",
                "mova {{z4.s-z7.s}}, za1h.s[w14, 0:3]",
                "lsr z2.s, z2.s, #1",
                "lsr z3.s, z3.s, #1",
                "lsr z4.s, z4.s, #2",
                "lsr z5.s, z5.s, #2",
                "lsr z6.s, z6.s, #3",
                "lsr z7.s, z7.s, #3",
                "tbz w13, #3, 31f",
                "lsr z0.s, z0.s, #4",
                "lsr z1.s, z1.s, #4",
                "lsr z2.s, z2.s, #4",
                "lsr z3.s, z3.s, #4",
                "lsr z4.s, z4.s, #4",
                "lsr z5.s, z5.s, #4",
                "lsr z6.s, z6.s, #4",
                "lsr z7.s, z7.s, #4",
                "31:",
                "uzp {{z8.s, z9.s}}, z0.s, z2.s",
                "uzp {{z10.s, z11.s}}, z4.s, z6.s",
                "uzp {{z12.s, z13.s}}, z1.s, z3.s",
                "uzp {{z14.s, z15.s}}, z5.s, z7.s",
                "lsl z9.s, z9.s, #8",
                "lsl z11.s, z11.s, #8",
                "lsl z13.s, z13.s, #8",
                "lsl z15.s, z15.s, #8",
                "add z8.s, z8.s, z9.s",
                "add z10.s, z10.s, z11.s",
                "add z12.s, z12.s, z13.s",
                "add z14.s, z14.s, z15.s",
                "uzp {{z0.s, z1.s}}, z8.s, z10.s",
                "uzp {{z2.s, z3.s}}, z12.s, z14.s",

                "lsl z4.d, z1.d, #16",
                "lsr z5.d, z1.d, #48",
                "lsl z6.d, z3.d, #16",
                "lsr z7.d, z3.d, #48",
                "add z0.d, z0.d, z4.d",
                "add z2.d, z2.d, z6.d",
                "bic z4.d, z4.d, z0.d",
                "bic z6.d, z6.d, z2.d",
                "lsr z4.d, z4.d, #63",
                "lsr z6.d, z6.d, #63",
                "add z5.d, z5.d, z4.d",
                "add z7.d, z7.d, z6.d",
                "lsl z8.d, z5.d, #6",
                "lsl z9.d, z5.d, #2",
                "lsl z10.d, z7.d, #6",
                "lsl z11.d, z7.d, #2",
                "sub z8.d, z8.d, z9.d",
                "sub z10.d, z10.d, z11.d",
                "sub z5.d, z8.d, z5.d",
                "sub z7.d, z10.d, z7.d",
                "add z8.d, z0.d, z5.d",
                "add z10.d, z2.d, z7.d",
                "bic z0.d, z0.d, z8.d",
                "bic z2.d, z2.d, z10.d",
                "add z9.d, z8.d, z26.d",
                "add z11.d, z10.d, z26.d",
                "bic z12.d, z8.d, z9.d",
                "bic z13.d, z10.d, z11.d",
                "orr z0.d, z0.d, z12.d",
                "orr z2.d, z2.d, z13.d",
                "asr z0.d, z0.d, #63",
                "asr z2.d, z2.d, #63",
                "bsl z9.d, z9.d, z8.d, z0.d",
                "bsl z11.d, z11.d, z10.d, z2.d",
                "st1d {{z9.d}}, p4, [{out}, #4, mul vl]",
                "st1d {{z11.d}}, p4, [{out}, #6, mul vl]",
                "mova {{z0.s-z3.s}}, za2h.s[w13, 0:3]",
                "mova {{z4.s-z7.s}}, za2h.s[w14, 0:3]",
                "lsr z2.s, z2.s, #1",
                "lsr z3.s, z3.s, #1",
                "lsr z4.s, z4.s, #2",
                "lsr z5.s, z5.s, #2",
                "lsr z6.s, z6.s, #3",
                "lsr z7.s, z7.s, #3",
                "tbz w13, #3, 31f",
                "lsr z0.s, z0.s, #4",
                "lsr z1.s, z1.s, #4",
                "lsr z2.s, z2.s, #4",
                "lsr z3.s, z3.s, #4",
                "lsr z4.s, z4.s, #4",
                "lsr z5.s, z5.s, #4",
                "lsr z6.s, z6.s, #4",
                "lsr z7.s, z7.s, #4",
                "31:",
                "uzp {{z8.s, z9.s}}, z0.s, z2.s",
                "uzp {{z10.s, z11.s}}, z4.s, z6.s",
                "uzp {{z12.s, z13.s}}, z1.s, z3.s",
                "uzp {{z14.s, z15.s}}, z5.s, z7.s",
                "lsl z9.s, z9.s, #8",
                "lsl z11.s, z11.s, #8",
                "lsl z13.s, z13.s, #8",
                "lsl z15.s, z15.s, #8",
                "add z8.s, z8.s, z9.s",
                "add z10.s, z10.s, z11.s",
                "add z12.s, z12.s, z13.s",
                "add z14.s, z14.s, z15.s",
                "uzp {{z0.s, z1.s}}, z8.s, z10.s",
                "uzp {{z2.s, z3.s}}, z12.s, z14.s",

                "lsl z4.d, z1.d, #16",
                "lsr z5.d, z1.d, #48",
                "lsl z6.d, z3.d, #16",
                "lsr z7.d, z3.d, #48",
                "add z0.d, z0.d, z4.d",
                "add z2.d, z2.d, z6.d",
                "bic z4.d, z4.d, z0.d",
                "bic z6.d, z6.d, z2.d",
                "lsr z4.d, z4.d, #63",
                "lsr z6.d, z6.d, #63",
                "add z5.d, z5.d, z4.d",
                "add z7.d, z7.d, z6.d",
                "lsl z8.d, z5.d, #6",
                "lsl z9.d, z5.d, #2",
                "lsl z10.d, z7.d, #6",
                "lsl z11.d, z7.d, #2",
                "sub z8.d, z8.d, z9.d",
                "sub z10.d, z10.d, z11.d",
                "sub z5.d, z8.d, z5.d",
                "sub z7.d, z10.d, z7.d",
                "add z8.d, z0.d, z5.d",
                "add z10.d, z2.d, z7.d",
                "bic z0.d, z0.d, z8.d",
                "bic z2.d, z2.d, z10.d",
                "add z9.d, z8.d, z26.d",
                "add z11.d, z10.d, z26.d",
                "bic z12.d, z8.d, z9.d",
                "bic z13.d, z10.d, z11.d",
                "orr z0.d, z0.d, z12.d",
                "orr z2.d, z2.d, z13.d",
                "asr z0.d, z0.d, #63",
                "asr z2.d, z2.d, #63",
                "bsl z9.d, z9.d, z8.d, z0.d",
                "bsl z11.d, z11.d, z10.d, z2.d",
                "st1d {{z9.d}}, p4, [x12, #0, mul vl]",
                "st1d {{z11.d}}, p4, [x12, #2, mul vl]",
                "mova {{z0.s-z3.s}}, za3h.s[w13, 0:3]",
                "mova {{z4.s-z7.s}}, za3h.s[w14, 0:3]",
                "lsr z2.s, z2.s, #1",
                "lsr z3.s, z3.s, #1",
                "lsr z4.s, z4.s, #2",
                "lsr z5.s, z5.s, #2",
                "lsr z6.s, z6.s, #3",
                "lsr z7.s, z7.s, #3",
                "tbz w13, #3, 31f",
                "lsr z0.s, z0.s, #4",
                "lsr z1.s, z1.s, #4",
                "lsr z2.s, z2.s, #4",
                "lsr z3.s, z3.s, #4",
                "lsr z4.s, z4.s, #4",
                "lsr z5.s, z5.s, #4",
                "lsr z6.s, z6.s, #4",
                "lsr z7.s, z7.s, #4",
                "31:",
                "uzp {{z8.s, z9.s}}, z0.s, z2.s",
                "uzp {{z10.s, z11.s}}, z4.s, z6.s",
                "uzp {{z12.s, z13.s}}, z1.s, z3.s",
                "uzp {{z14.s, z15.s}}, z5.s, z7.s",
                "lsl z9.s, z9.s, #8",
                "lsl z11.s, z11.s, #8",
                "lsl z13.s, z13.s, #8",
                "lsl z15.s, z15.s, #8",
                "add z8.s, z8.s, z9.s",
                "add z10.s, z10.s, z11.s",
                "add z12.s, z12.s, z13.s",
                "add z14.s, z14.s, z15.s",
                "uzp {{z0.s, z1.s}}, z8.s, z10.s",
                "uzp {{z2.s, z3.s}}, z12.s, z14.s",

                "lsl z4.d, z1.d, #16",
                "lsr z5.d, z1.d, #48",
                "lsl z6.d, z3.d, #16",
                "lsr z7.d, z3.d, #48",
                "add z0.d, z0.d, z4.d",
                "add z2.d, z2.d, z6.d",
                "bic z4.d, z4.d, z0.d",
                "bic z6.d, z6.d, z2.d",
                "lsr z4.d, z4.d, #63",
                "lsr z6.d, z6.d, #63",
                "add z5.d, z5.d, z4.d",
                "add z7.d, z7.d, z6.d",
                "lsl z8.d, z5.d, #6",
                "lsl z9.d, z5.d, #2",
                "lsl z10.d, z7.d, #6",
                "lsl z11.d, z7.d, #2",
                "sub z8.d, z8.d, z9.d",
                "sub z10.d, z10.d, z11.d",
                "sub z5.d, z8.d, z5.d",
                "sub z7.d, z10.d, z7.d",
                "add z8.d, z0.d, z5.d",
                "add z10.d, z2.d, z7.d",
                "bic z0.d, z0.d, z8.d",
                "bic z2.d, z2.d, z10.d",
                "add z9.d, z8.d, z26.d",
                "add z11.d, z10.d, z26.d",
                "bic z12.d, z8.d, z9.d",
                "bic z13.d, z10.d, z11.d",
                "orr z0.d, z0.d, z12.d",
                "orr z2.d, z2.d, z13.d",
                "asr z0.d, z0.d, #63",
                "asr z2.d, z2.d, #63",
                "bsl z9.d, z9.d, z8.d, z0.d",
                "bsl z11.d, z11.d, z10.d, z2.d",
                "st1d {{z9.d}}, p4, [x12, #4, mul vl]",
                "st1d {{z11.d}}, p4, [x12, #6, mul vl]",
                "add {out}, {out}, #64",
                "add x12, x12, #64",
                "add w13, w13, #8",
                "cmp w13, #16",
                "b.lt 12b",

                "add {out}, {out}, #896",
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
                "lsl x11, {groups8}, #1",
                "add x12, x9, {row_stride}, lsl #1",
                "add x13, x12, {row_stride}, lsl #1",
                "add x14, x13, {row_stride}, lsl #1",
                "11:",
                "ld1b {{z4.b}}, p0/z, [x10]",
                "add x10, x10, #64",
                "ld1rd {{z0.d}}, p0/z, [x9]",
                "add x9, x9, #8",
                "and z0.d, z0.d, z24.d",
                "umopa za0.s, p0/m, p0/m, z0.b, z4.b",
                "ld1rd {{z1.d}}, p0/z, [x12]",
                "add x12, x12, #8",
                "and z1.d, z1.d, z24.d",
                "umopa za1.s, p0/m, p0/m, z1.b, z4.b",
                "ld1rd {{z2.d}}, p0/z, [x13]",
                "add x13, x13, #8",
                "and z2.d, z2.d, z24.d",
                "umopa za2.s, p0/m, p0/m, z2.b, z4.b",
                "ld1rd {{z3.d}}, p0/z, [x14]",
                "add x14, x14, #8",
                "and z3.d, z3.d, z24.d",
                "umopa za3.s, p0/m, p0/m, z3.b, z4.b",
                "subs x11, x11, #1",
                "b.ne 11b",
                "mov x9, x14",

                "mov w13, #0",
                "add x12, {out}, #512",
                "12:",
                "add w14, w13, #4",

                // za0
                "mova {{z0.s-z3.s}}, za0h.s[w13, 0:3]",
                "mova {{z4.s-z7.s}}, za0h.s[w14, 0:3]",
                "lsr z2.s, z2.s, #1",
                "lsr z3.s, z3.s, #1",
                "lsr z4.s, z4.s, #2",
                "lsr z5.s, z5.s, #2",
                "lsr z6.s, z6.s, #3",
                "lsr z7.s, z7.s, #3",
                "tbz w13, #3, 31f",
                "lsr z0.s, z0.s, #4",
                "lsr z1.s, z1.s, #4",
                "lsr z2.s, z2.s, #4",
                "lsr z3.s, z3.s, #4",
                "lsr z4.s, z4.s, #4",
                "lsr z5.s, z5.s, #4",
                "lsr z6.s, z6.s, #4",
                "lsr z7.s, z7.s, #4",
                "31:",
                "uzp {{z8.s, z9.s}}, z0.s, z2.s", "uzp {{z10.s, z11.s}}, z4.s, z6.s",
                "uzp {{z12.s, z13.s}}, z1.s, z3.s", "uzp {{z14.s, z15.s}}, z5.s, z7.s",
                "lsl z9.s, z9.s, #8", "lsl z11.s, z11.s, #8",
                "lsl z13.s, z13.s, #8", "lsl z15.s, z15.s, #8",
                "add z8.s, z8.s, z9.s", "add z10.s, z10.s, z11.s",
                "add z12.s, z12.s, z13.s", "add z14.s, z14.s, z15.s",
                "uzp {{z0.s, z1.s}}, z8.s, z10.s", "uzp {{z2.s, z3.s}}, z12.s, z14.s",
                "uzp {{z4.d, z5.d}}, z0.d, z2.d",
                "uzp {{z6.d, z7.d}}, z1.d, z3.d",
                "lsl z8.d, z6.d, #16", "lsr z9.d, z6.d, #48",
                "add z0.d, z4.d, z8.d", "bic z8.d, z8.d, z0.d",
                "lsr z8.d, z8.d, #63", "add z9.d, z9.d, z8.d",
                "lsl z10.d, z7.d, #16", "lsr z11.d, z7.d, #48",
                "add z1.d, z5.d, z10.d", "bic z10.d, z10.d, z1.d",
                "lsr z10.d, z10.d, #63", "add z11.d, z11.d, z10.d",
                "add z2.d, z1.d, z9.d", "bic z1.d, z1.d, z2.d",
                "lsr z1.d, z1.d, #63", "add z11.d, z11.d, z1.d",
                "mul z11.d, p4/m, z11.d, z26.d",
                "add z3.d, z0.d, z11.d", "bic z0.d, z0.d, z3.d",
                "lsr z0.d, z0.d, #63",
                "add z4.d, z2.d, z0.d", "bic z2.d, z2.d, z4.d",
                "add z5.d, z3.d, z26.d", "bic z6.d, z3.d, z5.d",
                "lsr z6.d, z6.d, #63",
                "add z7.d, z4.d, z6.d", "bic z6.d, z4.d, z7.d",
                "orr z2.d, z2.d, z6.d", "asr z2.d, z2.d, #63",
                "bsl z5.d, z5.d, z3.d, z2.d",
                "bsl z7.d, z7.d, z4.d, z2.d",
                "zip1 z6.d, z5.d, z7.d", "zip2 z7.d, z5.d, z7.d",
                "st1d {{z6.d}}, p4, [{out}, #0, mul vl]",
                "st1d {{z7.d}}, p4, [{out}, #2, mul vl]",

                // za1
                "mova {{z0.s-z3.s}}, za1h.s[w13, 0:3]",
                "mova {{z4.s-z7.s}}, za1h.s[w14, 0:3]",
                "lsr z2.s, z2.s, #1",
                "lsr z3.s, z3.s, #1",
                "lsr z4.s, z4.s, #2",
                "lsr z5.s, z5.s, #2",
                "lsr z6.s, z6.s, #3",
                "lsr z7.s, z7.s, #3",
                "tbz w13, #3, 31f",
                "lsr z0.s, z0.s, #4",
                "lsr z1.s, z1.s, #4",
                "lsr z2.s, z2.s, #4",
                "lsr z3.s, z3.s, #4",
                "lsr z4.s, z4.s, #4",
                "lsr z5.s, z5.s, #4",
                "lsr z6.s, z6.s, #4",
                "lsr z7.s, z7.s, #4",
                "31:",
                "uzp {{z8.s, z9.s}}, z0.s, z2.s", "uzp {{z10.s, z11.s}}, z4.s, z6.s",
                "uzp {{z12.s, z13.s}}, z1.s, z3.s", "uzp {{z14.s, z15.s}}, z5.s, z7.s",
                "lsl z9.s, z9.s, #8", "lsl z11.s, z11.s, #8",
                "lsl z13.s, z13.s, #8", "lsl z15.s, z15.s, #8",
                "add z8.s, z8.s, z9.s", "add z10.s, z10.s, z11.s",
                "add z12.s, z12.s, z13.s", "add z14.s, z14.s, z15.s",
                "uzp {{z0.s, z1.s}}, z8.s, z10.s", "uzp {{z2.s, z3.s}}, z12.s, z14.s",
                "uzp {{z4.d, z5.d}}, z0.d, z2.d",
                "uzp {{z6.d, z7.d}}, z1.d, z3.d",
                "lsl z8.d, z6.d, #16", "lsr z9.d, z6.d, #48",
                "add z0.d, z4.d, z8.d", "bic z8.d, z8.d, z0.d",
                "lsr z8.d, z8.d, #63", "add z9.d, z9.d, z8.d",
                "lsl z10.d, z7.d, #16", "lsr z11.d, z7.d, #48",
                "add z1.d, z5.d, z10.d", "bic z10.d, z10.d, z1.d",
                "lsr z10.d, z10.d, #63", "add z11.d, z11.d, z10.d",
                "add z2.d, z1.d, z9.d", "bic z1.d, z1.d, z2.d",
                "lsr z1.d, z1.d, #63", "add z11.d, z11.d, z1.d",
                "mul z11.d, p4/m, z11.d, z26.d",
                "add z3.d, z0.d, z11.d", "bic z0.d, z0.d, z3.d",
                "lsr z0.d, z0.d, #63",
                "add z4.d, z2.d, z0.d", "bic z2.d, z2.d, z4.d",
                "add z5.d, z3.d, z26.d", "bic z6.d, z3.d, z5.d",
                "lsr z6.d, z6.d, #63",
                "add z7.d, z4.d, z6.d", "bic z6.d, z4.d, z7.d",
                "orr z2.d, z2.d, z6.d", "asr z2.d, z2.d, #63",
                "bsl z5.d, z5.d, z3.d, z2.d",
                "bsl z7.d, z7.d, z4.d, z2.d",
                "zip1 z6.d, z5.d, z7.d", "zip2 z7.d, z5.d, z7.d",
                "st1d {{z6.d}}, p4, [{out}, #4, mul vl]",
                "st1d {{z7.d}}, p4, [{out}, #6, mul vl]",

                // za2
                "mova {{z0.s-z3.s}}, za2h.s[w13, 0:3]",
                "mova {{z4.s-z7.s}}, za2h.s[w14, 0:3]",
                "lsr z2.s, z2.s, #1",
                "lsr z3.s, z3.s, #1",
                "lsr z4.s, z4.s, #2",
                "lsr z5.s, z5.s, #2",
                "lsr z6.s, z6.s, #3",
                "lsr z7.s, z7.s, #3",
                "tbz w13, #3, 31f",
                "lsr z0.s, z0.s, #4",
                "lsr z1.s, z1.s, #4",
                "lsr z2.s, z2.s, #4",
                "lsr z3.s, z3.s, #4",
                "lsr z4.s, z4.s, #4",
                "lsr z5.s, z5.s, #4",
                "lsr z6.s, z6.s, #4",
                "lsr z7.s, z7.s, #4",
                "31:",
                "uzp {{z8.s, z9.s}}, z0.s, z2.s", "uzp {{z10.s, z11.s}}, z4.s, z6.s",
                "uzp {{z12.s, z13.s}}, z1.s, z3.s", "uzp {{z14.s, z15.s}}, z5.s, z7.s",
                "lsl z9.s, z9.s, #8", "lsl z11.s, z11.s, #8",
                "lsl z13.s, z13.s, #8", "lsl z15.s, z15.s, #8",
                "add z8.s, z8.s, z9.s", "add z10.s, z10.s, z11.s",
                "add z12.s, z12.s, z13.s", "add z14.s, z14.s, z15.s",
                "uzp {{z0.s, z1.s}}, z8.s, z10.s", "uzp {{z2.s, z3.s}}, z12.s, z14.s",
                "uzp {{z4.d, z5.d}}, z0.d, z2.d",
                "uzp {{z6.d, z7.d}}, z1.d, z3.d",
                "lsl z8.d, z6.d, #16", "lsr z9.d, z6.d, #48",
                "add z0.d, z4.d, z8.d", "bic z8.d, z8.d, z0.d",
                "lsr z8.d, z8.d, #63", "add z9.d, z9.d, z8.d",
                "lsl z10.d, z7.d, #16", "lsr z11.d, z7.d, #48",
                "add z1.d, z5.d, z10.d", "bic z10.d, z10.d, z1.d",
                "lsr z10.d, z10.d, #63", "add z11.d, z11.d, z10.d",
                "add z2.d, z1.d, z9.d", "bic z1.d, z1.d, z2.d",
                "lsr z1.d, z1.d, #63", "add z11.d, z11.d, z1.d",
                "mul z11.d, p4/m, z11.d, z26.d",
                "add z3.d, z0.d, z11.d", "bic z0.d, z0.d, z3.d",
                "lsr z0.d, z0.d, #63",
                "add z4.d, z2.d, z0.d", "bic z2.d, z2.d, z4.d",
                "add z5.d, z3.d, z26.d", "bic z6.d, z3.d, z5.d",
                "lsr z6.d, z6.d, #63",
                "add z7.d, z4.d, z6.d", "bic z6.d, z4.d, z7.d",
                "orr z2.d, z2.d, z6.d", "asr z2.d, z2.d, #63",
                "bsl z5.d, z5.d, z3.d, z2.d",
                "bsl z7.d, z7.d, z4.d, z2.d",
                "zip1 z6.d, z5.d, z7.d", "zip2 z7.d, z5.d, z7.d",
                "st1d {{z6.d}}, p4, [x12, #0, mul vl]",
                "st1d {{z7.d}}, p4, [x12, #2, mul vl]",

                // za3
                "mova {{z0.s-z3.s}}, za3h.s[w13, 0:3]",
                "mova {{z4.s-z7.s}}, za3h.s[w14, 0:3]",
                "lsr z2.s, z2.s, #1",
                "lsr z3.s, z3.s, #1",
                "lsr z4.s, z4.s, #2",
                "lsr z5.s, z5.s, #2",
                "lsr z6.s, z6.s, #3",
                "lsr z7.s, z7.s, #3",
                "tbz w13, #3, 31f",
                "lsr z0.s, z0.s, #4",
                "lsr z1.s, z1.s, #4",
                "lsr z2.s, z2.s, #4",
                "lsr z3.s, z3.s, #4",
                "lsr z4.s, z4.s, #4",
                "lsr z5.s, z5.s, #4",
                "lsr z6.s, z6.s, #4",
                "lsr z7.s, z7.s, #4",
                "31:",
                "uzp {{z8.s, z9.s}}, z0.s, z2.s", "uzp {{z10.s, z11.s}}, z4.s, z6.s",
                "uzp {{z12.s, z13.s}}, z1.s, z3.s", "uzp {{z14.s, z15.s}}, z5.s, z7.s",
                "lsl z9.s, z9.s, #8", "lsl z11.s, z11.s, #8",
                "lsl z13.s, z13.s, #8", "lsl z15.s, z15.s, #8",
                "add z8.s, z8.s, z9.s", "add z10.s, z10.s, z11.s",
                "add z12.s, z12.s, z13.s", "add z14.s, z14.s, z15.s",
                "uzp {{z0.s, z1.s}}, z8.s, z10.s", "uzp {{z2.s, z3.s}}, z12.s, z14.s",
                "uzp {{z4.d, z5.d}}, z0.d, z2.d",
                "uzp {{z6.d, z7.d}}, z1.d, z3.d",
                "lsl z8.d, z6.d, #16", "lsr z9.d, z6.d, #48",
                "add z0.d, z4.d, z8.d", "bic z8.d, z8.d, z0.d",
                "lsr z8.d, z8.d, #63", "add z9.d, z9.d, z8.d",
                "lsl z10.d, z7.d, #16", "lsr z11.d, z7.d, #48",
                "add z1.d, z5.d, z10.d", "bic z10.d, z10.d, z1.d",
                "lsr z10.d, z10.d, #63", "add z11.d, z11.d, z10.d",
                "add z2.d, z1.d, z9.d", "bic z1.d, z1.d, z2.d",
                "lsr z1.d, z1.d, #63", "add z11.d, z11.d, z1.d",
                "mul z11.d, p4/m, z11.d, z26.d",
                "add z3.d, z0.d, z11.d", "bic z0.d, z0.d, z3.d",
                "lsr z0.d, z0.d, #63",
                "add z4.d, z2.d, z0.d", "bic z2.d, z2.d, z4.d",
                "add z5.d, z3.d, z26.d", "bic z6.d, z3.d, z5.d",
                "lsr z6.d, z6.d, #63",
                "add z7.d, z4.d, z6.d", "bic z6.d, z4.d, z7.d",
                "orr z2.d, z2.d, z6.d", "asr z2.d, z2.d, #63",
                "bsl z5.d, z5.d, z3.d, z2.d",
                "bsl z7.d, z7.d, z4.d, z2.d",
                "zip1 z6.d, z5.d, z7.d", "zip2 z7.d, z5.d, z7.d",
                "st1d {{z6.d}}, p4, [x12, #4, mul vl]",
                "st1d {{z7.d}}, p4, [x12, #6, mul vl]",

                "add {out}, {out}, #64",
                "add x12, x12, #64",
                "add w13, w13, #8",
                "cmp w13, #16",
                "b.lt 12b",

                "add {out}, {out}, #896",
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
        let blocks8 = n_words / 8;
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

    pub(super) fn dense_layer_i16(
        groups: usize,
        c_in: usize,
        c_out: usize,
        radix: usize,
        coeffs: &[i8],
        input: &[i64],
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
        let chunk = crate::par::chunk_len(next, 32, 32);
        crate::par::column_chunks(out, groups * c_out, next, chunk, |range, columns| {
            let len = range.len();
            let n_pairs = len / (2 * LANES);
            let mut b_tiles = vec![0i16; n_pairs.max(1) * k_pairs * 4 * LANES];
            let mut local = vec![0i64; c_out * len];
            for g in 0..groups {
                let a_tiles = &a_all[g * a_group_len..(g + 1) * a_group_len];
                if n_pairs > 0 {
                    b_tiles.fill(0);
                    for np in 0..n_pairs {
                        for s in 0..2 * LANES {
                            let rem = range.start + np * 2 * LANES + s;
                            let half = s / LANES;
                            let lane = s % LANES;
                            let mut k_idx = 0;
                            for i in 0..c_in {
                                let src =
                                    &input[(g * c_in + i) * remaining + rem * radix..][..radix];
                                for &v in src {
                                    let kp = k_idx / 2;
                                    let sub = k_idx % 2;
                                    let base = (np * k_pairs + kp) * 4 * LANES
                                        + half * 2 * LANES
                                        + 2 * lane
                                        + sub;
                                    b_tiles[base] = v as i16;
                                    k_idx += 1;
                                }
                            }
                        }
                    }
                    let args = DenseArgs {
                        a_tiles: a_tiles.as_ptr(),
                        b_tiles: b_tiles.as_ptr(),
                        dst: local.as_mut_ptr(),
                        k_pairs,
                        m_pairs,
                        n_pairs,
                        rows: c_out,
                        dst_stride: len * 8,
                    };
                    // SAFETY: all buffers match `args` dimensions.
                    unsafe { dense_smopa_all(&args) };
                }
                let done = n_pairs * 2 * LANES;
                if done < len {
                    let tail_n = len - done;
                    let tail_b = &mut b_tiles[..k_pairs * 4 * LANES];
                    tail_b.fill(0);
                    for s in 0..tail_n {
                        let rem = range.start + done + s;
                        let half = s / LANES;
                        let lane = s % LANES;
                        let mut k_idx = 0;
                        for i in 0..c_in {
                            let src = &input[(g * c_in + i) * remaining + rem * radix..][..radix];
                            for &v in src {
                                let kp = k_idx / 2;
                                let sub = k_idx % 2;
                                let base = kp * 4 * LANES + half * 2 * LANES + 2 * lane + sub;
                                tail_b[base] = v as i16;
                                k_idx += 1;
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
                        local[o * len + done..][..tail_n]
                            .copy_from_slice(&tail_dst[o * 2 * LANES..][..tail_n]);
                    }
                }
                for o in 0..c_out {
                    columns
                        .row(g * c_out + o)
                        .copy_from_slice(&local[o * len..][..len]);
                }
            }
        });
    }
}

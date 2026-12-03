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

/// Whether the SME first layer handles rows of `radix` addresses.
pub fn supports_first_layer(radix: usize) -> bool {
    available() && radix >= 512 && radix % 512 == 0
}

/// The first layer's planes, prepared once for the SME2 kernel.
pub struct FirstLayer {
    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    inner: arm::FirstLayer,
}

impl FirstLayer {
    /// Prepare `planes`. Needs [`supports_first_layer`].
    pub fn new(planes: &TernaryPlanes) -> Self {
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

/// Pairwise Hamming distances, or `None` when SME2 is missing or the rows
/// are not a multiple of 8192 bits.
pub fn xor_gram(rows: &[&[u64]]) -> Option<Vec<u64>> {
    let words64 = rows.first()?.len();
    if !available() || words64 == 0 || words64 % 128 != 0 || rows.iter().any(|r| r.len() != words64)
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

/// Whether the SME2 UMOPA materialize kernel handles this field and weight count.
pub fn supports_materialize<E: Field>(count: usize) -> bool {
    let ty = std::any::TypeId::of::<E>();
    let known = ty == std::any::TypeId::of::<Ext2>() || ty == std::any::TypeId::of::<Fp128>();
    available() && known && count > 0 && count <= 16384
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
    if !supports_i16i32() || k == 0 || c_out == 0 {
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

    /// Sources per row that the first layer collects before writing them
    /// out; a multiple of `2 * LANES`.
    const SPAN: usize = 128;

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

    /// Transpose 16 rows of `k` u32 words (row stride `k`) at `src` into
    /// 16-word vectors, the vector of word `w` at `dst + w * dst_stride`
    /// bytes.
    #[inline(never)]
    unsafe fn transpose_tile(src: *const u32, dst: *mut u32, k: usize, dst_stride: usize) {
        // SAFETY: caller provides 16 readable rows of k words and k writable
        // vectors at the stride; k is a positive multiple of 16.
        unsafe {
            asm!(
                ".arch_extension sme2",
                "smstart",
                "ptrue p0.s",
                "2:",
                "mov w12, #0",
                "mov x10, {src}",
                "3:",
                "ld1w {{za0h.s[w12, 0]}}, p0/z, [x10]",
                "add x10, x10, {stride}",
                "add w12, w12, #1",
                "cmp w12, #16",
                "b.lt 3b",
                "mov w12, #0",
                "4:",
                "st1w {{za0v.s[w12, 0]}}, p0, [{dst}]",
                "add {dst}, {dst}, {dst_stride}",
                "add w12, w12, #1",
                "cmp w12, #16",
                "b.lt 4b",
                "add {src}, {src}, #64",
                "subs {chunks}, {chunks}, #1",
                "b.ne 2b",
                "smstop",
                src = inout(reg) src => _,
                dst = inout(reg) dst => _,
                chunks = inout(reg) k / 16 => _,
                stride = in(reg) k * 4,
                dst_stride = in(reg) dst_stride,
                out("x10") _, out("x12") _, out("p0") _,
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

    /// The first-layer outputs of up to two row tiles (`rows` rows, at most
    /// 32) and two source tiles over `k` words (k even). With more than 16
    /// rows, `pq` holds, per word, the vectors P0, P1, Q0, Q1 of two row
    /// tiles; otherwise it holds P, Q of one. `x` holds, per word, the
    /// vectors X0, X1 of the two source tiles, so each word's operands load
    /// with one multi-vector load each. Row `r`'s 32 outputs
    /// (acc + bias[r]) / 2 go to `out + r * out_stride` bytes as i64; the
    /// kernel computes them in streaming mode, since reading tiles that SME
    /// stored from the core is slow.
    #[inline(never)]
    unsafe fn block(
        pq: *const u32,
        x: *const u32,
        k: usize,
        bias: *const i64,
        rows: usize,
        out: *mut i64,
        out_stride: usize,
    ) {
        // SAFETY: caller provides 64k (rows > 16) or 32k readable words
        // behind `pq`, 32k behind `x`, `rows` biases, and `rows` writable
        // runs of 32 i64 at the stride; k is positive and even and
        // 0 < rows <= 32.
        unsafe {
            asm!(
                ".arch_extension sme2",
                "smstart",
                "zero {{za}}",
                "ptrue p0.s",
                "ptrue p1.d",
                "ptrue pn8.s",
                "cmp {rows}, #16",
                "b.ls 3f",
                // Two row tiles, two words per iteration: za0, za1 hold
                // rows 0-15 and za2, za3 rows 16-31.
                "2:",
                "ld1w {{z0.s-z3.s}}, pn8/z, [{pq}]",
                "ld1w {{z4.s-z7.s}}, pn8/z, [{x}]",
                "ld1w {{z8.s-z11.s}}, pn8/z, [{pq}, #4, mul vl]",
                "bmopa za0.s, p0/m, p0/m, z0.s, z4.s",
                "bmopa za1.s, p0/m, p0/m, z0.s, z5.s",
                "bmopa za2.s, p0/m, p0/m, z1.s, z4.s",
                "bmopa za3.s, p0/m, p0/m, z1.s, z5.s",
                "bmops za0.s, p0/m, p0/m, z2.s, z4.s",
                "bmops za1.s, p0/m, p0/m, z2.s, z5.s",
                "bmops za2.s, p0/m, p0/m, z3.s, z4.s",
                "bmops za3.s, p0/m, p0/m, z3.s, z5.s",
                "bmopa za0.s, p0/m, p0/m, z8.s, z6.s",
                "bmopa za1.s, p0/m, p0/m, z8.s, z7.s",
                "bmopa za2.s, p0/m, p0/m, z9.s, z6.s",
                "bmopa za3.s, p0/m, p0/m, z9.s, z7.s",
                "bmops za0.s, p0/m, p0/m, z10.s, z6.s",
                "bmops za1.s, p0/m, p0/m, z10.s, z7.s",
                "bmops za2.s, p0/m, p0/m, z11.s, z6.s",
                "bmops za3.s, p0/m, p0/m, z11.s, z7.s",
                "add {pq}, {pq}, #512",
                "add {x}, {x}, #256",
                "subs {k}, {k}, #1",
                "b.ne 2b",
                "b 5f",
                // One row tile, two words per iteration: even words go to
                // za0, za1 and odd words to za2, za3, which are then added
                // into za0, za1.
                "3:",
                "ld1w {{z0.s-z3.s}}, pn8/z, [{pq}]",
                "ld1w {{z4.s-z7.s}}, pn8/z, [{x}]",
                "bmopa za0.s, p0/m, p0/m, z0.s, z4.s",
                "bmopa za1.s, p0/m, p0/m, z0.s, z5.s",
                "bmopa za2.s, p0/m, p0/m, z2.s, z6.s",
                "bmopa za3.s, p0/m, p0/m, z2.s, z7.s",
                "bmops za0.s, p0/m, p0/m, z1.s, z4.s",
                "bmops za1.s, p0/m, p0/m, z1.s, z5.s",
                "bmops za2.s, p0/m, p0/m, z3.s, z6.s",
                "bmops za3.s, p0/m, p0/m, z3.s, z7.s",
                "add {pq}, {pq}, #256",
                "add {x}, {x}, #256",
                "subs {k}, {k}, #1",
                "b.ne 3b",
                "mov w12, #0",
                "4:",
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
                "b.lt 4b",
                // Row r: widen its two 16-source slices to i64, add the
                // bias, halve (the sum is even: see the module
                // documentation) and store.
                "5:",
                "mov w12, #0",
                "6:",
                "cmp w12, #16",
                "b.hs 7f",
                "mova z0.s, p0/m, za0h.s[w12, 0]",
                "mova z1.s, p0/m, za1h.s[w12, 0]",
                "b 8f",
                "7:",
                "sub w13, w12, #16",
                "mova z0.s, p0/m, za2h.s[w13, 0]",
                "mova z1.s, p0/m, za3h.s[w13, 0]",
                "8:",
                "ld1rd {{z6.d}}, p1/z, [{bias}]",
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
                "st1d {{z2.d}}, p1, [{out}]",
                "st1d {{z3.d}}, p1, [{out}, #1, mul vl]",
                "st1d {{z4.d}}, p1, [{out}, #2, mul vl]",
                "st1d {{z5.d}}, p1, [{out}, #3, mul vl]",
                "add {bias}, {bias}, #8",
                "add {out}, {out}, {out_stride}",
                "add w12, w12, #1",
                "cmp w12, {rows:w}",
                "b.lo 6b",
                "smstop",
                pq = inout(reg) pq => _,
                x = inout(reg) x => _,
                k = inout(reg) k / 2 => _,
                bias = inout(reg) bias => _,
                rows = in(reg) rows,
                out = inout(reg) out => _,
                out_stride = in(reg) out_stride,
                out("x12") _, out("x13") _,
                out("p0") _, out("p1") _, out("p8") _,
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

    /// Transpose `strip` words starting at element offset `offset` of each of
    /// the 16 rows `ptrs` into 16-word vectors, the vector of word `w` at
    /// `dst + w * dst_stride` bytes.
    #[inline(never)]
    unsafe fn transpose_rows(
        ptrs: &[*const u32; 16],
        offset: usize,
        dst: *mut u32,
        strip: usize,
        dst_stride: usize,
    ) {
        // SAFETY: each pointer has `offset + strip` readable words and `dst`
        // has `strip` writable vectors at the stride; strip is a positive
        // multiple of 16.
        unsafe {
            asm!(
                ".arch_extension sme2",
                "smstart",
                "ptrue p0.s",
                "2:",
                "mov w12, #0",
                "3:",
                "ldr x10, [{ptrs}, x12, lsl #3]",
                "ld1w {{za0h.s[w12, 0]}}, p0/z, [x10, {off}, lsl #2]",
                "add w12, w12, #1",
                "cmp w12, #16",
                "b.lt 3b",
                "mov w12, #0",
                "4:",
                "st1w {{za0v.s[w12, 0]}}, p0, [{dst}]",
                "add {dst}, {dst}, {dst_stride}",
                "add w12, w12, #1",
                "cmp w12, #16",
                "b.lt 4b",
                "add {off}, {off}, #16",
                "subs {chunks}, {chunks}, #1",
                "b.ne 2b",
                "smstop",
                ptrs = in(reg) ptrs.as_ptr(),
                off = inout(reg) offset => _,
                dst = inout(reg) dst => _,
                chunks = inout(reg) strip / 16 => _,
                dst_stride = in(reg) dst_stride,
                out("x10") _, out("x12") _, out("p0") _,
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

    /// For a pair of row tiles (a0, a1) at `a` and a pair (b0, b1) at `b`,
    /// each word's two vectors adjacent and the words `stride` bytes apart:
    /// acc[2i + j][r][c] += sum_w xnorpop(a_i[w][r], b_j[w][c]), with the four
    /// 16x16 i32 accumulators loaded into and stored back from ZA.
    #[inline(never)]
    unsafe fn gram22(
        a: *const u32,
        b: *const u32,
        stride: usize,
        acc: [*mut i32; 4],
        strip: usize,
    ) {
        // SAFETY: a and b have `strip` pairs of vectors at the stride; acc_j
        // has 256 writable i32; strip > 0.
        unsafe {
            asm!(
                ".arch_extension sme2",
                "smstart",
                "ptrue p0.s",
                "ptrue pn8.s",
                "mov w12, #0",
                "mov x10, {c0}", "mov x11, {c1}", "mov x13, {c2}", "mov x14, {c3}",
                "1:",
                "ld1w {{za0h.s[w12, 0]}}, p0/z, [x10]",
                "ld1w {{za1h.s[w12, 0]}}, p0/z, [x11]",
                "ld1w {{za2h.s[w12, 0]}}, p0/z, [x13]",
                "ld1w {{za3h.s[w12, 0]}}, p0/z, [x14]",
                "add x10, x10, #64", "add x11, x11, #64", "add x13, x13, #64", "add x14, x14, #64",
                "add w12, w12, #1",
                "cmp w12, #16",
                "b.lt 1b",
                "2:",
                "ld1w {{z0.s-z1.s}}, pn8/z, [{a}]",
                "ld1w {{z2.s-z3.s}}, pn8/z, [{b}]",
                "bmopa za0.s, p0/m, p0/m, z0.s, z2.s",
                "bmopa za1.s, p0/m, p0/m, z0.s, z3.s",
                "bmopa za2.s, p0/m, p0/m, z1.s, z2.s",
                "bmopa za3.s, p0/m, p0/m, z1.s, z3.s",
                "add {a}, {a}, {stride}",
                "add {b}, {b}, {stride}",
                "subs {k}, {k}, #1",
                "b.ne 2b",
                "mov w12, #0",
                "3:",
                "st1w {{za0h.s[w12, 0]}}, p0, [{c0}]",
                "st1w {{za1h.s[w12, 0]}}, p0, [{c1}]",
                "st1w {{za2h.s[w12, 0]}}, p0, [{c2}]",
                "st1w {{za3h.s[w12, 0]}}, p0, [{c3}]",
                "add {c0}, {c0}, #64", "add {c1}, {c1}, #64", "add {c2}, {c2}, #64", "add {c3}, {c3}, #64",
                "add w12, w12, #1",
                "cmp w12, #16",
                "b.lt 3b",
                "smstop",
                a = inout(reg) a => _,
                b = inout(reg) b => _,
                stride = in(reg) stride,
                c0 = inout(reg) acc[0] => _, c1 = inout(reg) acc[1] => _,
                c2 = inout(reg) acc[2] => _, c3 = inout(reg) acc[3] => _,
                k = inout(reg) strip => _,
                out("x10") _, out("x11") _, out("x12") _, out("x13") _, out("x14") _,
                out("p0") _, out("p8") _,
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
        // Words per strip: each SME call enters and leaves streaming mode,
        // so longer strips make fewer calls. Strips are multiples of 256.
        const STRIP: usize = 1024;
        let count = rows.len();
        // Row tiles, padded to pairs; padding rows repeat the last row.
        let tiles = 2 * count.div_ceil(2 * LANES);
        let k32 = 2 * words64;
        let pointers: Vec<*const u32> = (0..tiles * LANES)
            .map(|r| rows[r.min(count - 1)].as_ptr().cast::<u32>())
            .collect();
        // The strip in `buffer` holds, per word, one vector per tile.
        let stride = tiles * LANES * 4;
        let cell = |a: usize, b: usize| (a * tiles + b) * LANES * LANES;
        let acc = {
            let mut acc = vec![0i32; tiles * tiles * LANES * LANES];
            let mut buffer = vec![0u32; STRIP * tiles * LANES];
            for start in (0..k32).step_by(STRIP) {
                let strip = STRIP.min(k32 - start);
                for t in 0..tiles {
                    let ptrs: [*const u32; 16] = std::array::from_fn(|i| pointers[t * LANES + i]);
                    // SAFETY: every row has k32 words, and `strip` is a
                    // positive multiple of 256.
                    unsafe {
                        transpose_rows(
                            &ptrs,
                            start,
                            buffer.as_mut_ptr().add(t * LANES),
                            strip,
                            stride,
                        );
                    }
                }
                // Pairs of tiles (2a, 2a + 1) against (2b, 2b + 1) for a <= b.
                for a in (0..tiles).step_by(2) {
                    for b in (a..tiles).step_by(2) {
                        let base = acc.as_mut_ptr();
                        let c = [
                            cell(a, b),
                            cell(a, b + 1),
                            cell(a + 1, b),
                            cell(a + 1, b + 1),
                        ];
                        let tile = |t: usize| buffer.as_ptr().wrapping_add(t * LANES);
                        // SAFETY: the vectors lie inside `buffer`, the
                        // accumulators inside `acc`.
                        unsafe {
                            gram22(
                                tile(a),
                                tile(b),
                                stride,
                                c.map(|c| base.wrapping_add(c)),
                                strip,
                            )
                        };
                    }
                }
            }
            acc
        };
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
                        let xnor = u64::from(acc[cell(a, b) + i * LANES + l] as u32);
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
            let (pq, bias) = (&self.pq, &self.bias);
            // SAFETY: a u64 slice reinterpreted as twice as many u32 words in
            // little-endian order, matching `to_u32` in `new`.
            let src32: &[u32] = unsafe {
                std::slice::from_raw_parts(source.as_ptr().cast::<u32>(), source.len() * 2)
            };
            let mut xs = vec![0u32; 2 * LANES * k];
            let mut padded = vec![0u32; 2 * LANES * k];
            // The rows of `dst` lie `next` items apart. Writing 16 items to
            // each row per block missed the TLB on most stores, so the
            // blocks of SPAN sources go to `stage` first, and each row's run
            // is then copied at once.
            let mut stage = vec![0i64; rows * SPAN];
            for start in (0..next).step_by(SPAN) {
                let len = (next - start).min(SPAN);
                for first in (start..start + len).step_by(2 * LANES) {
                    let count = (start + len - first).min(2 * LANES);
                    let col = first - start;
                    let span = &source[first * words64..(first + count) * words64];
                    if span.iter().all(|&w| w == 0) {
                        // Every row dotted with an all-zero block is zero.
                        for row in 0..rows {
                            stage[row * SPAN + col..][..count].fill(0);
                        }
                        continue;
                    }
                    let base: &[u32] = if count == 2 * LANES {
                        &src32[first * k..(first + count) * k]
                    } else {
                        padded.fill(0);
                        padded[..count * k].copy_from_slice(&src32[first * k..(first + count) * k]);
                        &padded
                    };
                    // SAFETY: `base` holds 32 rows of k words; `xs` holds 32*k
                    // words, two vectors per word.
                    unsafe {
                        transpose_tile(base.as_ptr(), xs.as_mut_ptr(), k, 128);
                        transpose_tile(
                            base.as_ptr().add(LANES * k),
                            xs.as_mut_ptr().add(LANES),
                            k,
                            128,
                        );
                    }
                    // Groups of 32 rows; the last group has at most 16 rows
                    // when the number of row tiles is odd, and `pq` then
                    // holds one tile for it (see `new`).
                    for first_row in (0..rows).step_by(2 * LANES) {
                        let group = (rows - first_row).min(2 * LANES);
                        // SAFETY: the group's planes start 2k vectors per
                        // row tile in, `xs` has 2k vectors, `bias` has the
                        // group's rows, and `stage` has 32 items from `col`
                        // in each of them (SPAN and `col` are multiples of
                        // 32).
                        unsafe {
                            block(
                                pq.as_ptr().add(2 * (first_row / LANES) * k * LANES),
                                xs.as_ptr(),
                                k,
                                bias.as_ptr().add(first_row),
                                group,
                                stage.as_mut_ptr().add(first_row * SPAN + col),
                                SPAN * 8,
                            )
                        };
                    }
                }
                for (row, run) in stage.chunks_exact(SPAN).enumerate() {
                    dst[row * next + start..][..len].copy_from_slice(&run[..len]);
                }
            }
        }
    }

    #[repr(align(64))]
    struct Align64<T>(T);

    const TBL_IDX: Align64<[[u8; 64]; 8]> = {
        let mut t = [[0u8; 64]; 8];
        let mut q = 0usize;
        while q < 8 {
            let half_off = (q / 4) * 32;
            let byte_base = (q % 4) * 2;
            let mut i = 0usize;
            while i < 16 {
                let b = byte_base + (i / 8);
                t[q][4 * i] = (half_off + b) as u8;
                t[q][4 * i + 1] = (half_off + 8 + b) as u8;
                t[q][4 * i + 2] = (half_off + 16 + b) as u8;
                t[q][4 * i + 3] = (half_off + 24 + b) as u8;
                i += 1;
            }
            q += 1;
        }
        Align64(t)
    };

    const BIT_MASK: Align64<[u8; 64]> = {
        let mut m = [0u8; 64];
        let mut i = 0usize;
        while i < 16 {
            let bit = 1u8 << (i % 8);
            m[4 * i] = bit;
            m[4 * i + 1] = bit;
            m[4 * i + 2] = bit;
            m[4 * i + 3] = bit;
            i += 1;
        }
        Align64(m)
    };

    fn pack_weights_umopa<E: Field>(weights: &[E]) -> Vec<u8> {
        let groups8 = weights.len().div_ceil(8);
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
    unsafe fn umopa_materialize_ext2_blocks16(
        row_ptrs: *const *const u64,
        first_word: usize,
        buf: *mut u64,
        w_pack: *const u8,
        out: *mut u64,
        groups8: usize,
        n_blocks16: usize,
    ) {
        let tbl_ptr = TBL_IDX.0.as_ptr();
        let mask_ptr = BIT_MASK.0.as_ptr();
        let row_stride_bytes = groups8 * 64;
        unsafe {
            asm!(
                ".arch_extension sme2",
                "smstart",
                "ptrue p0.b",
                "ptrue p4.d",
                "ld1b {{z16.b}}, p0/z, [{tbl}]",
                "ld1b {{z17.b}}, p0/z, [{tbl}, #1, mul vl]",
                "ld1b {{z18.b}}, p0/z, [{tbl}, #2, mul vl]",
                "ld1b {{z19.b}}, p0/z, [{tbl}, #3, mul vl]",
                "ld1b {{z20.b}}, p0/z, [{tbl}, #4, mul vl]",
                "ld1b {{z21.b}}, p0/z, [{tbl}, #5, mul vl]",
                "ld1b {{z22.b}}, p0/z, [{tbl}, #6, mul vl]",
                "ld1b {{z23.b}}, p0/z, [{tbl}, #7, mul vl]",
                "ld1b {{z24.b}}, p0/z, [{mask}]",
                "dup z26.d, #59",

                "1:",
                "mov x9, {row_ptrs}",
                "mov x14, {buf}",
                "mov x10, {groups8}",
                "20:",
                "mov w12, #0",
                "21:",
                "ldr x11, [x9], #8",
                "add x11, x11, {first_bytes}",
                "ld1d {{za0h.d[w12, 0]}}, p4/z, [x11]",
                "add x11, x11, #64",
                "ld1d {{za1h.d[w12, 0]}}, p4/z, [x11]",
                "add w12, w12, #1",
                "cmp w12, #8",
                "b.lt 21b",
                "mov x11, x14",
                "add x15, x14, {half_buf}",
                "mov w12, #0",
                "22:",
                "st1d {{za0v.d[w12, 0]}}, p4, [x11]",
                "st1d {{za1v.d[w12, 0]}}, p4, [x15]",
                "add x11, x11, {row_stride}",
                "add x15, x15, {row_stride}",
                "add w12, w12, #1",
                "cmp w12, #8",
                "b.lt 22b",
                "add x14, x14, #64",
                "subs x10, x10, #1",
                "b.ne 20b",

                "add {first_bytes}, {first_bytes}, #128",

                "mov x9, {buf}",
                "mov x15, #16",
                "10:",
                "zero {{za}}",
                "mov x10, {w_pack}",
                "mov x11, {groups8}",

                "11:",
                "ld1b {{z10.b}}, p0/z, [x9]",
                "ld1b {{z4.b}}, p0/z, [x10]",
                "ld1b {{z5.b}}, p0/z, [x10, #1, mul vl]",
                "add x9, x9, #64",
                "add x10, x10, #128",

                "tbl z0.b, {{z10.b}}, z16.b",
                "tbl z1.b, {{z10.b}}, z17.b",
                "tbl z2.b, {{z10.b}}, z18.b",
                "tbl z3.b, {{z10.b}}, z19.b",
                "and z0.d, z0.d, z24.d",
                "and z1.d, z1.d, z24.d",
                "and z2.d, z2.d, z24.d",
                "and z3.d, z3.d, z24.d",
                "umin z0.b, z0.b, #1",
                "umin z1.b, z1.b, #1",
                "umin z2.b, z2.b, #1",
                "umin z3.b, z3.b, #1",
                "umopa za0.s, p0/m, p0/m, z0.b, z4.b",
                "umopa za1.s, p0/m, p0/m, z1.b, z4.b",
                "umopa za2.s, p0/m, p0/m, z2.b, z4.b",
                "umopa za3.s, p0/m, p0/m, z3.b, z4.b",

                "tbl z0.b, {{z10.b}}, z20.b",
                "tbl z1.b, {{z10.b}}, z21.b",
                "tbl z2.b, {{z10.b}}, z22.b",
                "tbl z3.b, {{z10.b}}, z23.b",
                "and z0.d, z0.d, z24.d",
                "and z1.d, z1.d, z24.d",
                "and z2.d, z2.d, z24.d",
                "and z3.d, z3.d, z24.d",
                "umin z0.b, z0.b, #1",
                "umin z1.b, z1.b, #1",
                "umin z2.b, z2.b, #1",
                "umin z3.b, z3.b, #1",
                "umopa za0.s, p0/m, p0/m, z0.b, z5.b",
                "umopa za1.s, p0/m, p0/m, z1.b, z5.b",
                "umopa za2.s, p0/m, p0/m, z2.b, z5.b",
                "umopa za3.s, p0/m, p0/m, z3.b, z5.b",

                "subs x11, x11, #1",
                "b.ne 11b",

                "mov w13, #0",
                "add x12, {out}, #512",
                "12:",
                "mova {{z0.s-z3.s}}, za0h.s[w13, 0:3]",
                "mova {{z4.s-z7.s}}, za1h.s[w13, 0:3]",

                "uzp {{z8.s, z9.s}}, z0.s, z1.s",
                "uzp {{z10.s, z11.s}}, z2.s, z3.s",
                "uzp {{z12.s, z13.s}}, z4.s, z5.s",
                "uzp {{z14.s, z15.s}}, z6.s, z7.s",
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
                "st1d {{z9.d}}, p4, [{out}]",
                "st1d {{z11.d}}, p4, [{out}, #4, mul vl]",

                "mova {{z0.s-z3.s}}, za2h.s[w13, 0:3]",
                "mova {{z4.s-z7.s}}, za3h.s[w13, 0:3]",

                "uzp {{z8.s, z9.s}}, z0.s, z1.s",
                "uzp {{z10.s, z11.s}}, z2.s, z3.s",
                "uzp {{z12.s, z13.s}}, z4.s, z5.s",
                "uzp {{z14.s, z15.s}}, z6.s, z7.s",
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
                "st1d {{z9.d}}, p4, [x12]",
                "st1d {{z11.d}}, p4, [x12, #4, mul vl]",

                "add {out}, {out}, #64",
                "add x12, x12, #64",
                "add w13, w13, #4",
                "cmp w13, #16",
                "b.lt 12b",

                "add {out}, {out}, #768",
                "subs x15, x15, #1",
                "b.ne 10b",

                "subs {n_blocks16}, {n_blocks16}, #1",
                "b.ne 1b",
                "smstop",
                row_ptrs = in(reg) row_ptrs,
                first_bytes = inout(reg) first_word * 8 => _,
                buf = in(reg) buf,
                w_pack = in(reg) w_pack,
                out = inout(reg) out => _,
                groups8 = in(reg) groups8,
                n_blocks16 = inout(reg) n_blocks16 => _,
                row_stride = in(reg) row_stride_bytes,
                half_buf = in(reg) 8 * row_stride_bytes,
                tbl = in(reg) tbl_ptr,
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
    unsafe fn umopa_materialize_fp128_blocks16(
        row_ptrs: *const *const u64,
        first_word: usize,
        buf: *mut u64,
        w_pack: *const u8,
        out: *mut u64,
        groups8: usize,
        n_blocks16: usize,
    ) {
        let tbl_ptr = TBL_IDX.0.as_ptr();
        let mask_ptr = BIT_MASK.0.as_ptr();
        let row_stride_bytes = groups8 * 64;
        let c_val: u64 = 0x6A23_801F;
        unsafe {
            asm!(
                ".arch_extension sme2",
                "smstart",
                "ptrue p0.b",
                "ptrue p4.d",
                "ld1b {{z16.b}}, p0/z, [{tbl}]",
                "ld1b {{z17.b}}, p0/z, [{tbl}, #1, mul vl]",
                "ld1b {{z18.b}}, p0/z, [{tbl}, #2, mul vl]",
                "ld1b {{z19.b}}, p0/z, [{tbl}, #3, mul vl]",
                "ld1b {{z20.b}}, p0/z, [{tbl}, #4, mul vl]",
                "ld1b {{z21.b}}, p0/z, [{tbl}, #5, mul vl]",
                "ld1b {{z22.b}}, p0/z, [{tbl}, #6, mul vl]",
                "ld1b {{z23.b}}, p0/z, [{tbl}, #7, mul vl]",
                "ld1b {{z24.b}}, p0/z, [{mask}]",
                "dup z26.d, {c_val}",

                "1:",
                "mov x9, {row_ptrs}",
                "mov x14, {buf}",
                "mov x10, {groups8}",
                "20:",
                "mov w12, #0",
                "21:",
                "ldr x11, [x9], #8",
                "add x11, x11, {first_bytes}",
                "ld1d {{za0h.d[w12, 0]}}, p4/z, [x11]",
                "add x11, x11, #64",
                "ld1d {{za1h.d[w12, 0]}}, p4/z, [x11]",
                "add w12, w12, #1",
                "cmp w12, #8",
                "b.lt 21b",
                "mov x11, x14",
                "add x15, x14, {half_buf}",
                "mov w12, #0",
                "22:",
                "st1d {{za0v.d[w12, 0]}}, p4, [x11]",
                "st1d {{za1v.d[w12, 0]}}, p4, [x15]",
                "add x11, x11, {row_stride}",
                "add x15, x15, {row_stride}",
                "add w12, w12, #1",
                "cmp w12, #8",
                "b.lt 22b",
                "add x14, x14, #64",
                "subs x10, x10, #1",
                "b.ne 20b",

                "add {first_bytes}, {first_bytes}, #128",

                "mov x9, {buf}",
                "mov x15, #16",
                "10:",
                "zero {{za}}",
                "mov x10, {w_pack}",
                "mov x11, {groups8}",

                "11:",
                "ld1b {{z10.b}}, p0/z, [x9]",
                "ld1b {{z4.b}}, p0/z, [x10]",
                "ld1b {{z5.b}}, p0/z, [x10, #1, mul vl]",
                "add x9, x9, #64",
                "add x10, x10, #128",

                "tbl z0.b, {{z10.b}}, z16.b",
                "tbl z1.b, {{z10.b}}, z17.b",
                "tbl z2.b, {{z10.b}}, z18.b",
                "tbl z3.b, {{z10.b}}, z19.b",
                "and z0.d, z0.d, z24.d",
                "and z1.d, z1.d, z24.d",
                "and z2.d, z2.d, z24.d",
                "and z3.d, z3.d, z24.d",
                "umin z0.b, z0.b, #1",
                "umin z1.b, z1.b, #1",
                "umin z2.b, z2.b, #1",
                "umin z3.b, z3.b, #1",
                "umopa za0.s, p0/m, p0/m, z0.b, z4.b",
                "umopa za1.s, p0/m, p0/m, z1.b, z4.b",
                "umopa za2.s, p0/m, p0/m, z2.b, z4.b",
                "umopa za3.s, p0/m, p0/m, z3.b, z4.b",

                "tbl z0.b, {{z10.b}}, z20.b",
                "tbl z1.b, {{z10.b}}, z21.b",
                "tbl z2.b, {{z10.b}}, z22.b",
                "tbl z3.b, {{z10.b}}, z23.b",
                "and z0.d, z0.d, z24.d",
                "and z1.d, z1.d, z24.d",
                "and z2.d, z2.d, z24.d",
                "and z3.d, z3.d, z24.d",
                "umin z0.b, z0.b, #1",
                "umin z1.b, z1.b, #1",
                "umin z2.b, z2.b, #1",
                "umin z3.b, z3.b, #1",
                "umopa za0.s, p0/m, p0/m, z0.b, z5.b",
                "umopa za1.s, p0/m, p0/m, z1.b, z5.b",
                "umopa za2.s, p0/m, p0/m, z2.b, z5.b",
                "umopa za3.s, p0/m, p0/m, z3.b, z5.b",

                "subs x11, x11, #1",
                "b.ne 11b",

                "mov w13, #0",
                "add x12, {out}, #512",
                "12:",
                "add w14, w13, #4",

                // za0
                "mova {{z0.s-z3.s}}, za0h.s[w13, 0:3]",
                "mova {{z4.s-z7.s}}, za0h.s[w14, 0:3]",
                "uzp {{z8.s, z9.s}}, z0.s, z1.s", "uzp {{z10.s, z11.s}}, z2.s, z3.s",
                "uzp {{z12.s, z13.s}}, z4.s, z5.s", "uzp {{z14.s, z15.s}}, z6.s, z7.s",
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
                "st1d {{z6.d}}, p4, [{out}]",
                "st1d {{z7.d}}, p4, [{out}, #1, mul vl]",

                // za1
                "mova {{z0.s-z3.s}}, za1h.s[w13, 0:3]",
                "mova {{z4.s-z7.s}}, za1h.s[w14, 0:3]",
                "uzp {{z8.s, z9.s}}, z0.s, z1.s", "uzp {{z10.s, z11.s}}, z2.s, z3.s",
                "uzp {{z12.s, z13.s}}, z4.s, z5.s", "uzp {{z14.s, z15.s}}, z6.s, z7.s",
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
                "st1d {{z7.d}}, p4, [{out}, #5, mul vl]",

                // za2
                "mova {{z0.s-z3.s}}, za2h.s[w13, 0:3]",
                "mova {{z4.s-z7.s}}, za2h.s[w14, 0:3]",
                "uzp {{z8.s, z9.s}}, z0.s, z1.s", "uzp {{z10.s, z11.s}}, z2.s, z3.s",
                "uzp {{z12.s, z13.s}}, z4.s, z5.s", "uzp {{z14.s, z15.s}}, z6.s, z7.s",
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
                "st1d {{z6.d}}, p4, [x12]",
                "st1d {{z7.d}}, p4, [x12, #1, mul vl]",

                // za3
                "mova {{z0.s-z3.s}}, za3h.s[w13, 0:3]",
                "mova {{z4.s-z7.s}}, za3h.s[w14, 0:3]",
                "uzp {{z8.s, z9.s}}, z0.s, z1.s", "uzp {{z10.s, z11.s}}, z2.s, z3.s",
                "uzp {{z12.s, z13.s}}, z4.s, z5.s", "uzp {{z14.s, z15.s}}, z6.s, z7.s",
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
                "st1d {{z7.d}}, p4, [x12, #5, mul vl]",

                "add {out}, {out}, #128",
                "add x12, x12, #128",
                "add w13, w13, #8",
                "cmp w13, #16",
                "b.lt 12b",

                "add {out}, {out}, #768",
                "subs x15, x15, #1",
                "b.ne 10b",

                "subs {n_blocks16}, {n_blocks16}, #1",
                "b.ne 1b",
                "smstop",
                row_ptrs = in(reg) row_ptrs,
                first_bytes = inout(reg) first_word * 8 => _,
                buf = in(reg) buf,
                w_pack = in(reg) w_pack,
                out = inout(reg) out => _,
                groups8 = in(reg) groups8,
                n_blocks16 = inout(reg) n_blocks16 => _,
                row_stride = in(reg) row_stride_bytes,
                half_buf = in(reg) 8 * row_stride_bytes,
                tbl = in(reg) tbl_ptr,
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
    pub(super) fn materialize_range<E: Field>(
        words: &[u64],
        tail_words: usize,
        weights: &[E],
        w_pack: &[u8],
        row_ptrs: &[*const u64],
        buf: &mut [u64],
        start_word: usize,
        n_words: usize,
        dst: &mut [E],
    ) {
        let count = weights.len();
        let groups8 = count.div_ceil(8);
        let is_ext2 = std::any::TypeId::of::<E>() == std::any::TypeId::of::<Ext2>();
        let blocks16 = n_words / 16;
        if blocks16 > 0 {
            let out_ptr = dst.as_mut_ptr().cast::<u64>();
            unsafe {
                if is_ext2 {
                    umopa_materialize_ext2_blocks16(
                        row_ptrs.as_ptr(),
                        start_word,
                        buf.as_mut_ptr(),
                        w_pack.as_ptr(),
                        out_ptr,
                        groups8,
                        blocks16,
                    );
                } else {
                    umopa_materialize_fp128_blocks16(
                        row_ptrs.as_ptr(),
                        start_word,
                        buf.as_mut_ptr(),
                        w_pack.as_ptr(),
                        out_ptr,
                        groups8,
                        blocks16,
                    );
                }
            }
        }
        let done_words = blocks16 * 16;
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
                dst[lw * 64..(lw + 1) * 64].copy_from_slice(&acc);
            }
        }
    }

    pub(super) fn materialize<E: Field>(words: &[u64], n: usize, weights: &[E]) -> Vec<E> {
        let count = weights.len();
        assert!(count > 0 && n % count == 0);
        let tail = n / count;
        assert!(tail % 64 == 0, "materialize needs whole-word blocks");
        assert!(words.len() * 64 >= n);
        assert_eq!(std::mem::size_of::<E>(), 16);
        let tail_words = tail / 64;
        let groups8 = count.div_ceil(8);
        let k_pad = groups8 * 8;
        let w_pack = pack_weights_umopa(weights);
        let zero_row = if count < k_pad {
            vec![0u64; tail_words]
        } else {
            Vec::new()
        };
        let mut xs = vec![E::ZERO; tail];
        let chunk_elems = crate::par::chunk_len(tail, 64 * 16, 64 * 16);
        crate::par::chunks_mut(
            &mut xs,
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
                let mut buf = vec![0u64; 16 * k_pad];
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

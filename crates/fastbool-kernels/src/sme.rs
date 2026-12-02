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
}

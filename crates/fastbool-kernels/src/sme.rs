//! SME2 kernels (Apple M4 class, 512-bit streaming vectors), ported from
//! the Aerie FastBool engine (`sme_first_layer.rs`).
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

/// See [`crate::planes::first_layer_planes`]. Needs
/// [`supports_first_layer`].
pub fn first_layer_planes(planes: &TernaryPlanes, source: &[u64], out: &mut [i64]) {
    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    {
        assert!(supports_first_layer(planes.words * 64));
        arm::first_layer(planes, source, out);
    }
    #[cfg(not(all(target_arch = "aarch64", target_os = "macos")))]
    {
        let _ = (planes, source, out);
        unreachable!("SME first layer selected without SME2");
    }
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
    /// `dst[w][16]`.
    #[inline(never)]
    unsafe fn transpose_tile(src: *const u32, dst: *mut u32, k: usize) {
        // SAFETY: caller provides 16 readable rows of k words and k*16
        // writable words; k is a positive multiple of 16.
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
                "add {dst}, {dst}, #64",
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

    /// One 32x32 block: rows from P/Q tiles (p0,q0) and (p1,q1), sources from
    /// tiles x0 and x1, all in [w][16] layout with `k` words. Writes four
    /// 16x16 i32 tiles to `out` as [tile][row][source], tile order
    /// (row0,src0), (row0,src1), (row1,src0), (row1,src1).
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn block(
        p0: *const u32,
        p1: *const u32,
        q0: *const u32,
        q1: *const u32,
        x0: *const u32,
        x1: *const u32,
        out: *mut i32,
        k: usize,
    ) {
        // SAFETY: caller provides k*16 readable words behind each input and
        // 1024 writable i32 behind `out`; k > 0.
        unsafe {
            asm!(
                ".arch_extension sme2",
                "smstart",
                "zero {{za}}",
                "ptrue p0.s",
                "2:",
                "ld1w {{z0.s}}, p0/z, [{x0}]",
                "ld1w {{z1.s}}, p0/z, [{x1}]",
                "ld1w {{z2.s}}, p0/z, [{p0}]",
                "ld1w {{z3.s}}, p0/z, [{p1}]",
                "ld1w {{z4.s}}, p0/z, [{q0}]",
                "ld1w {{z5.s}}, p0/z, [{q1}]",
                "bmopa za0.s, p0/m, p0/m, z2.s, z0.s",
                "bmopa za1.s, p0/m, p0/m, z2.s, z1.s",
                "bmopa za2.s, p0/m, p0/m, z3.s, z0.s",
                "bmopa za3.s, p0/m, p0/m, z3.s, z1.s",
                "bmops za0.s, p0/m, p0/m, z4.s, z0.s",
                "bmops za1.s, p0/m, p0/m, z4.s, z1.s",
                "bmops za2.s, p0/m, p0/m, z5.s, z0.s",
                "bmops za3.s, p0/m, p0/m, z5.s, z1.s",
                "add {x0}, {x0}, #64",
                "add {x1}, {x1}, #64",
                "add {p0}, {p0}, #64",
                "add {p1}, {p1}, #64",
                "add {q0}, {q0}, #64",
                "add {q1}, {q1}, #64",
                "subs {k}, {k}, #1",
                "b.ne 2b",
                "mov w12, #0",
                "add x10, {out}, #1024",
                "add x11, {out}, #2048",
                "add x13, {out}, #3072",
                "3:",
                "mova z6.s, p0/m, za0h.s[w12, 0]",
                "st1w {{z6.s}}, p0, [{out}]",
                "mova z6.s, p0/m, za1h.s[w12, 0]",
                "st1w {{z6.s}}, p0, [x10]",
                "mova z6.s, p0/m, za2h.s[w12, 0]",
                "st1w {{z6.s}}, p0, [x11]",
                "mova z6.s, p0/m, za3h.s[w12, 0]",
                "st1w {{z6.s}}, p0, [x13]",
                "add {out}, {out}, #64",
                "add x10, x10, #64",
                "add x11, x11, #64",
                "add x13, x13, #64",
                "add w12, w12, #1",
                "cmp w12, #16",
                "b.lt 3b",
                "smstop",
                p0 = inout(reg) p0 => _,
                p1 = inout(reg) p1 => _,
                q0 = inout(reg) q0 => _,
                q1 = inout(reg) q1 => _,
                x0 = inout(reg) x0 => _,
                x1 = inout(reg) x1 => _,
                out = inout(reg) out => _,
                k = inout(reg) k => _,
                out("x10") _, out("x11") _, out("x12") _, out("x13") _, out("p0") _,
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
    /// the 16 rows `ptrs` into `dst[w][16]`.
    #[inline(never)]
    unsafe fn transpose_rows(ptrs: &[*const u32; 16], offset: usize, dst: *mut u32, strip: usize) {
        // SAFETY: each pointer has `offset + strip` readable words and `dst`
        // has 16 * strip writable words; strip is a positive multiple of 16.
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
                "add {dst}, {dst}, #64",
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

    /// acc_j[i][l] += sum_w xnorpop(a[w][i], b_j[w][l]) for j < 4, with each
    /// accumulator a 16x16 i32 tile loaded into and stored back from ZA.
    #[inline(never)]
    unsafe fn gram4(a: *const u32, b: [*const u32; 4], acc: [*mut i32; 4], strip: usize) {
        // SAFETY: a and b_j have 16 * strip readable words; acc_j has 256
        // writable i32; strip > 0.
        unsafe {
            asm!(
                ".arch_extension sme2",
                "smstart",
                "ptrue p0.s",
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
                "ld1w {{z0.s}}, p0/z, [{a}]",
                "ld1w {{z1.s}}, p0/z, [{b0}]",
                "ld1w {{z2.s}}, p0/z, [{b1}]",
                "ld1w {{z3.s}}, p0/z, [{b2}]",
                "ld1w {{z4.s}}, p0/z, [{b3}]",
                "bmopa za0.s, p0/m, p0/m, z0.s, z1.s",
                "bmopa za1.s, p0/m, p0/m, z0.s, z2.s",
                "bmopa za2.s, p0/m, p0/m, z0.s, z3.s",
                "bmopa za3.s, p0/m, p0/m, z0.s, z4.s",
                "add {a}, {a}, #64",
                "add {b0}, {b0}, #64", "add {b1}, {b1}, #64", "add {b2}, {b2}, #64", "add {b3}, {b3}, #64",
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
                b0 = inout(reg) b[0] => _, b1 = inout(reg) b[1] => _,
                b2 = inout(reg) b[2] => _, b3 = inout(reg) b[3] => _,
                c0 = inout(reg) acc[0] => _, c1 = inout(reg) acc[1] => _,
                c2 = inout(reg) acc[2] => _, c3 = inout(reg) acc[3] => _,
                k = inout(reg) strip => _,
                out("x10") _, out("x11") _, out("x12") _, out("x13") _, out("x14") _, out("p0") _,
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

    #[derive(Clone, Copy)]
    struct Rows(*const u32);
    // SAFETY: rows are only read.
    unsafe impl Send for Rows {}
    unsafe impl Sync for Rows {}

    pub(super) fn xor_gram(rows: &[&[u64]], words64: usize) -> Vec<u64> {
        const STRIP: usize = 256;
        let count = rows.len();
        let tiles = count.div_ceil(LANES);
        let k32 = 2 * words64;
        let strips = k32 / STRIP;
        #[cfg(feature = "parallel")]
        let parts = (2 * rayon::current_num_threads()).clamp(1, strips);
        #[cfg(not(feature = "parallel"))]
        let parts = 1usize;
        let per = strips.div_ceil(parts);
        let pointers: Vec<Rows> = (0..tiles * LANES)
            .map(|r| Rows(rows[r.min(count - 1)].as_ptr().cast::<u32>()))
            .collect();
        let mut pairs = Vec::new();
        for a in 0..tiles {
            for b0 in (a..tiles).step_by(4) {
                pairs.push((a, b0));
            }
        }
        let part = |p: usize| -> Vec<i32> {
            let mut acc = vec![0i32; (tiles * tiles + 1) * LANES * LANES];
            let mut buffer = vec![0u32; tiles * STRIP * LANES];
            let scratch = tiles * tiles * LANES * LANES;
            for strip in p * per..((p + 1) * per).min(strips) {
                for t in 0..tiles {
                    let ptrs: [*const u32; 16] = std::array::from_fn(|i| pointers[t * LANES + i].0);
                    // SAFETY: every row has k32 words and strip*STRIP+STRIP <= k32.
                    unsafe {
                        transpose_rows(
                            &ptrs,
                            strip * STRIP,
                            buffer.as_mut_ptr().add(t * STRIP * LANES),
                            STRIP,
                        );
                    }
                }
                for &(a, b0) in &pairs {
                    let tile = |t: usize| buffer.as_ptr().wrapping_add(t * STRIP * LANES);
                    let base = acc.as_mut_ptr();
                    let b: [*const u32; 4] = std::array::from_fn(|j| tile((b0 + j).min(tiles - 1)));
                    let c: [*mut i32; 4] = std::array::from_fn(|j| {
                        let offset = if b0 + j < tiles {
                            (a * tiles + b0 + j) * LANES * LANES
                        } else {
                            scratch
                        };
                        base.wrapping_add(offset)
                    });
                    // SAFETY: tiles lie inside `buffer`, accumulators inside `acc`.
                    unsafe { gram4(tile(a), b, c, STRIP) };
                }
            }
            acc
        };
        #[cfg(feature = "parallel")]
        let partials: Vec<Vec<i32>> = {
            use rayon::prelude::*;
            (0..parts).into_par_iter().map(part).collect()
        };
        #[cfg(not(feature = "parallel"))]
        let partials: Vec<Vec<i32>> = (0..parts).map(part).collect();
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
                        let xnor: u64 = partials.iter().map(|p| p[cell] as u32 as u64).sum();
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

    #[derive(Clone, Copy)]
    struct Shared(*mut i64);
    // SAFETY: tasks write disjoint (row, source) cells of the output.
    unsafe impl Send for Shared {}
    unsafe impl Sync for Shared {}
    impl Shared {
        // A method call captures the whole wrapper (Send + Sync), not the raw field.
        fn ptr(&self) -> *mut i64 {
            self.0
        }
    }

    pub(super) fn first_layer(planes: &TernaryPlanes, source: &[u64], dst: &mut [i64]) {
        let rows = planes.rows;
        let words64 = planes.words;
        let k = 2 * words64;
        let next = source.len() / words64;
        let row_pairs = rows.div_ceil(2 * LANES);
        let tiles = 2 * row_pairs;
        assert_eq!(source.len(), next * words64);
        assert_eq!(dst.len(), rows * next);
        let positive = planes.positive();
        let negative = &planes.negative;
        let to_u32 = |plane: &[u64]| -> Vec<u32> {
            plane
                .iter()
                .flat_map(|&w| [w as u32, (w >> 32) as u32])
                .collect()
        };
        let bias: Vec<i64> = (0..rows)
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
        // SAFETY: a u64 slice reinterpreted as twice as many u32 words in
        // little-endian order, matching `to_u32` above.
        let src32: &[u32] =
            unsafe { std::slice::from_raw_parts(source.as_ptr().cast::<u32>(), source.len() * 2) };
        let blocks = next.div_ceil(2 * LANES);
        let shared = Shared(dst.as_mut_ptr());
        let task = |b: usize| {
            let first = b * 2 * LANES;
            let count = (next - first).min(2 * LANES);
            let span = &source[first * words64..(first + count) * words64];
            if span.iter().all(|&w| w == 0) {
                // Every row dotted with an all-zero block is zero.
                for row in 0..rows {
                    for s in 0..count {
                        let value = 0;
                        // SAFETY: row < rows and first + s < next; blocks
                        // own disjoint source columns.
                        unsafe { *shared.ptr().add(row * next + first + s) = value };
                    }
                }
                return;
            }
            let mut xs = vec![0u32; 2 * LANES * k];
            let mut padded;
            let base: &[u32] = if count == 2 * LANES {
                &src32[first * k..(first + count) * k]
            } else {
                padded = vec![0u32; 2 * LANES * k];
                padded[..count * k].copy_from_slice(&src32[first * k..(first + count) * k]);
                &padded
            };
            // SAFETY: `base` holds 32 rows of k words; `xs` holds 32*k words.
            unsafe {
                transpose_tile(base.as_ptr(), xs.as_mut_ptr(), k);
                transpose_tile(
                    base.as_ptr().add(LANES * k),
                    xs.as_mut_ptr().add(LANES * k),
                    k,
                );
            }
            let mut tile = [0i32; 4 * LANES * LANES];
            for rp in 0..row_pairs {
                // SAFETY: every pointer addresses a full [k][16] tile.
                unsafe {
                    block(
                        ps.as_ptr().add(2 * rp * k * LANES),
                        ps.as_ptr().add((2 * rp + 1) * k * LANES),
                        qs.as_ptr().add(2 * rp * k * LANES),
                        qs.as_ptr().add((2 * rp + 1) * k * LANES),
                        xs.as_ptr(),
                        xs.as_ptr().add(k * LANES),
                        tile.as_mut_ptr(),
                        k,
                    );
                }
                for (t, cells) in tile.chunks_exact(LANES * LANES).enumerate() {
                    let row_base = (2 * rp + t / 2) * LANES;
                    let src_base = (t % 2) * LANES;
                    for lane in 0..LANES {
                        let row = row_base + lane;
                        if row >= rows {
                            break;
                        }
                        let n = count.saturating_sub(src_base).min(LANES);
                        for s in 0..n {
                            let value = (i64::from(cells[lane * LANES + s]) + bias[row]) / 2;
                            // SAFETY: row < rows and first+src_base+s < next;
                            // blocks own disjoint source columns.
                            unsafe {
                                *shared.ptr().add(row * next + first + src_base + s) = value;
                            }
                        }
                    }
                }
            }
        };
        #[cfg(feature = "parallel")]
        {
            use rayon::prelude::*;
            (0..blocks).into_par_iter().for_each(task);
        }
        #[cfg(not(feature = "parallel"))]
        (0..blocks).for_each(task);
    }
}

//! Chunked parallel loops.
//!
//! With the `parallel` feature and more than one rayon thread, these
//! helpers run the chunks of a loop on rayon's thread pool; otherwise they
//! run the chunks in order on the calling thread. The result is the same
//! either way: the reductions combine exact integers or field elements,
//! whose sum does not depend on the order, so a proof does not depend on
//! the thread count.
//!
//! [`chunk_len`] picks one chunk per call on one thread, so a
//! single-threaded prover runs each kernel once over its whole input.
use std::mem::MaybeUninit;
use std::ops::Range;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// Chunks per thread, so that threads that finish early can take more.
const CHUNKS_PER_THREAD: usize = 4;

/// The number of threads the helpers use.
pub fn threads() -> usize {
    #[cfg(feature = "parallel")]
    {
        rayon::current_num_threads()
    }
    #[cfg(not(feature = "parallel"))]
    {
        1
    }
}

/// A chunk length for `len` items: `len` on one thread, otherwise about
/// [`CHUNKS_PER_THREAD`] chunks per thread of at least `min` items, rounded
/// up to a multiple of `align`.
pub fn chunk_len(len: usize, min: usize, align: usize) -> usize {
    let threads = threads();
    if threads == 1 {
        return len.max(1);
    }
    let even = len.div_ceil(threads * CHUNKS_PER_THREAD);
    even.max(min).next_multiple_of(align.max(1)).max(1)
}

fn ranges(len: usize, chunk: usize) -> impl Iterator<Item = Range<usize>> + Clone {
    (0..len.div_ceil(chunk)).map(move |i| i * chunk..len.min((i + 1) * chunk))
}

/// `map` each chunk of `0..len` and combine the results with `reduce`;
/// `identity()` for an empty range.
pub fn map_reduce<R: Send>(
    len: usize,
    chunk: usize,
    identity: impl Fn() -> R + Sync + Send,
    map: impl Fn(Range<usize>) -> R + Sync + Send,
    reduce: impl Fn(R, R) -> R + Sync + Send,
) -> R {
    let chunk = chunk.max(1);
    #[cfg(feature = "parallel")]
    if len > chunk {
        return (0..len.div_ceil(chunk))
            .into_par_iter()
            .map(|i| map(i * chunk..len.min((i + 1) * chunk)))
            .reduce(identity, reduce);
    }
    ranges(len, chunk).map(map).fold(identity(), reduce)
}

/// Call `f(start, piece)` on each `chunk`-sized piece of `out`, where
/// `start` is the piece's offset, and combine the results with `reduce`.
pub fn chunks_mut<T: Send, R: Send>(
    out: &mut [T],
    chunk: usize,
    identity: impl Fn() -> R + Sync + Send,
    f: impl Fn(usize, &mut [T]) -> R + Sync + Send,
    reduce: impl Fn(R, R) -> R + Sync + Send,
) -> R {
    let chunk = chunk.max(1);
    #[cfg(feature = "parallel")]
    if out.len() > chunk {
        return out
            .par_chunks_mut(chunk)
            .enumerate()
            .map(|(i, piece)| f(i * chunk, piece))
            .reduce(identity, reduce);
    }
    out.chunks_mut(chunk)
        .enumerate()
        .map(|(i, piece)| f(i * chunk, piece))
        .fold(identity(), reduce)
}

/// [`chunks_mut`] over two slices of equal length in step.
pub fn zip_chunks_mut<T: Send, R: Send>(
    a: &mut [T],
    b: &mut [T],
    chunk: usize,
    identity: impl Fn() -> R + Sync + Send,
    f: impl Fn(usize, &mut [T], &mut [T]) -> R + Sync + Send,
    reduce: impl Fn(R, R) -> R + Sync + Send,
) -> R {
    assert_eq!(a.len(), b.len());
    let chunk = chunk.max(1);
    #[cfg(feature = "parallel")]
    if a.len() > chunk {
        return a
            .par_chunks_mut(chunk)
            .zip(b.par_chunks_mut(chunk))
            .enumerate()
            .map(|(i, (x, y))| f(i * chunk, x, y))
            .reduce(identity, reduce);
    }
    a.chunks_mut(chunk)
        .zip(b.chunks_mut(chunk))
        .enumerate()
        .map(|(i, (x, y))| f(i * chunk, x, y))
        .fold(identity(), reduce)
}

/// [`chunks_mut`] over four slices of equal length in step.
#[allow(clippy::too_many_arguments)]
pub fn zip4_chunks_mut<T: Send, R: Send>(
    a: &mut [T],
    b: &mut [T],
    c: &mut [T],
    d: &mut [T],
    chunk: usize,
    identity: impl Fn() -> R + Sync + Send,
    f: impl Fn(usize, &mut [T], &mut [T], &mut [T], &mut [T]) -> R + Sync + Send,
    reduce: impl Fn(R, R) -> R + Sync + Send,
) -> R {
    assert_eq!(a.len(), b.len());
    assert_eq!(a.len(), c.len());
    assert_eq!(a.len(), d.len());
    let chunk = chunk.max(1);
    #[cfg(feature = "parallel")]
    if a.len() > chunk {
        return a
            .par_chunks_mut(chunk)
            .zip(b.par_chunks_mut(chunk))
            .zip(c.par_chunks_mut(chunk))
            .zip(d.par_chunks_mut(chunk))
            .enumerate()
            .map(|(i, (((x, y), z), w))| f(i * chunk, x, y, z, w))
            .reduce(identity, reduce);
    }
    a.chunks_mut(chunk)
        .zip(b.chunks_mut(chunk))
        .zip(c.chunks_mut(chunk))
        .zip(d.chunks_mut(chunk))
        .enumerate()
        .map(|(i, (((x, y), z), w))| f(i * chunk, x, y, z, w))
        .fold(identity(), reduce)
}

/// The output of one chunk of [`collect`]: room for exactly the chunk's
/// items, filled in order with [`Sink::push`].
pub struct Sink<'a, T> {
    slots: &'a mut [MaybeUninit<T>],
    len: usize,
}

impl<T> Sink<'_, T> {
    /// Append `x`.
    ///
    /// # Panics
    ///
    /// Panics if the chunk is full.
    #[inline(always)]
    pub fn push(&mut self, x: T) {
        self.slots[self.len].write(x);
        self.len += 1;
    }

    /// Append every item of `items`.
    ///
    /// # Panics
    ///
    /// Panics if the chunk is full.
    #[inline(always)]
    pub fn extend(&mut self, items: impl IntoIterator<Item = T>) {
        for x in items {
            self.push(x);
        }
    }

    /// Pointer to the next `n` uninitialized slots in this chunk.
    ///
    /// # Panics
    ///
    /// Panics if fewer than `n` slots remain.
    #[inline(always)]
    pub(crate) fn spare_ptr_mut(&mut self, n: usize) -> *mut T {
        assert!(n <= self.slots.len() - self.len, "a chunk overflowed its sink");
        // SAFETY: `self.len <= self.slots.len()` and `MaybeUninit<T>` has the
        // same layout as `T`.
        unsafe { self.slots.as_mut_ptr().add(self.len).cast::<T>() }
    }

    /// Mark the next `n` slots as initialized.
    ///
    /// # Safety
    ///
    /// The caller must have initialized all `n` slots starting at
    /// `spare_ptr_mut(n)`.
    #[inline(always)]
    pub(crate) unsafe fn advance(&mut self, n: usize) {
        debug_assert!(n <= self.slots.len() - self.len);
        self.len += n;
    }
}

/// A vector of `len` items built chunk by chunk: `fill(range, sink)` must
/// push exactly `range.len()` items, the items at `range`.
///
/// `T: Copy` means no item needs dropping, so a panicking chunk leaks
/// nothing when the partly written vector is discarded.
///
/// # Panics
///
/// Panics if a chunk pushes too few or too many items.
pub fn collect<T: Copy + Send>(
    len: usize,
    chunk: usize,
    fill: impl Fn(Range<usize>, &mut Sink<'_, T>) + Sync + Send,
) -> Vec<T> {
    let mut out = Vec::with_capacity(len);
    chunks_mut(
        &mut out.spare_capacity_mut()[..len],
        chunk,
        || (),
        |start, slots| {
            let range = start..start + slots.len();
            let mut sink = Sink { slots, len: 0 };
            fill(range, &mut sink);
            assert_eq!(sink.len, sink.slots.len(), "a chunk left items unset");
        },
        |(), ()| (),
    );
    // SAFETY: every chunk wrote all of its slots (checked above), and the
    // chunks cover `0..len`; a panic in a chunk propagates before this line
    // and leaves `out` empty.
    unsafe { out.set_len(len) };
    out
}

/// Build a vector of `2 * half` items by filling its low and high halves in
/// lockstep while reducing a per-chunk value.
///
/// Each chunk receives `range` inside `0..half` plus sinks for `range` in the
/// low half and `half + range` in the high half, avoiding zero-initialization
/// of the output buffer.
///
/// # Panics
///
/// Panics if a chunk pushes too few or too many items to either half.
pub fn collect_halves<T: Copy + Send, R: Send>(
    half: usize,
    chunk: usize,
    identity: impl Fn() -> R + Sync + Send,
    fill: impl Fn(Range<usize>, &mut Sink<'_, T>, &mut Sink<'_, T>) -> R + Sync + Send,
    reduce: impl Fn(R, R) -> R + Sync + Send,
) -> (Vec<T>, R) {
    let len = half.checked_mul(2).expect("output length overflow");
    let mut out = Vec::with_capacity(len);
    let (lo, hi) = out.spare_capacity_mut()[..len].split_at_mut(half);
    let acc = zip_chunks_mut(
        lo,
        hi,
        chunk,
        identity,
        |start, lo_slots, hi_slots| {
            let range = start..start + lo_slots.len();
            let mut lo_sink = Sink {
                slots: lo_slots,
                len: 0,
            };
            let mut hi_sink = Sink {
                slots: hi_slots,
                len: 0,
            };
            let res = fill(range, &mut lo_sink, &mut hi_sink);
            assert_eq!(
                lo_sink.len,
                lo_sink.slots.len(),
                "a low chunk left items unset"
            );
            assert_eq!(
                hi_sink.len,
                hi_sink.slots.len(),
                "a high chunk left items unset"
            );
            res
        },
        reduce,
    );
    // SAFETY: every chunk wrote all of its slots in both halves (checked
    // above); a panic propagates before this line and leaves `out` empty.
    unsafe { out.set_len(len) };
    (out, acc)
}

/// Disjoint column ranges of a row-major matrix, one per chunk of
/// [`column_chunks`].
pub struct Columns<'a, T> {
    base: *mut T,
    cols: usize,
    range: Range<usize>,
    rows: usize,
    _matrix: std::marker::PhantomData<&'a mut [T]>,
}

impl<T> Columns<'_, T> {
    /// Columns `range` of row `row`.
    pub fn row(&mut self, row: usize) -> &mut [T] {
        assert!(row < self.rows);
        // SAFETY: the row lies inside the matrix, and only this `Columns`
        // reaches these columns while the call runs.
        unsafe {
            std::slice::from_raw_parts_mut(
                self.base.add(row * self.cols + self.range.start),
                self.range.len(),
            )
        }
    }

    /// Pointer to column `range.start` of row `row`.
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    pub(crate) fn row_ptr_mut(&mut self, row: usize) -> *mut T {
        assert!(row < self.rows);
        // SAFETY: `row < self.rows` and `self.range.start <= self.cols`.
        unsafe { self.base.add(row * self.cols + self.range.start) }
    }

    /// Full row stride in elements (`cols`).
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    pub(crate) fn row_stride(&self) -> usize {
        self.cols
    }

    /// Number of columns owned by this chunk.
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    pub(crate) fn len(&self) -> usize {
        self.range.len()
    }

    /// Number of rows in the matrix.
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    pub(crate) fn rows(&self) -> usize {
        self.rows
    }
}

/// Split the columns of the `rows x cols` row-major matrix `out` into
/// chunks of `chunk` columns and call `f(range, columns)` on each, where
/// `columns.row(r)` is row `r` restricted to `range`.
pub fn column_chunks<T: Send>(
    out: &mut [T],
    rows: usize,
    cols: usize,
    chunk: usize,
    f: impl Fn(Range<usize>, &mut Columns<'_, T>) + Sync + Send,
) {
    assert_eq!(Some(out.len()), rows.checked_mul(cols));
    struct Base<T>(*mut T);
    // SAFETY: the pointer is only used to build `Columns` over disjoint
    // column ranges.
    unsafe impl<T: Send> Sync for Base<T> {}
    impl<T> Base<T> {
        fn get(&self) -> *mut T {
            self.0
        }
    }
    let base = Base(out.as_mut_ptr());
    let base = &base;
    let run = |range: Range<usize>| {
        let mut columns = Columns {
            base: base.get(),
            cols,
            range: range.clone(),
            rows,
            _matrix: std::marker::PhantomData,
        };
        f(range, &mut columns);
    };
    map_reduce(cols, chunk, || (), run, |(), ()| ());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn helpers_cover_every_item_once() {
        for chunk in [1, 3, 7, 64, 1000] {
            let sum = map_reduce(100, chunk, || 0, |r| r.sum::<usize>(), |a, b| a + b);
            assert_eq!(sum, 4950);
            let v = collect(100, chunk, |r, sink| sink.extend(r.map(|i| i * 2)));
            assert_eq!(v, (0..100).map(|i| i * 2).collect::<Vec<_>>());
            let (halves, total) = collect_halves(
                50,
                chunk,
                || 0usize,
                |r, lo, hi| {
                    lo.extend(r.clone());
                    hi.extend(r.clone().map(|i| 50 + i));
                    r.sum::<usize>()
                },
                |a, b| a + b,
            );
            assert_eq!(halves, (0..100).collect::<Vec<_>>());
            assert_eq!(total, (0..50).sum::<usize>());
            let mut m = vec![0usize; 5 * 31];
            column_chunks(&mut m, 5, 31, chunk, |range, cols| {
                for row in 0..5 {
                    for (j, x) in cols.row(row).iter_mut().enumerate() {
                        *x = row * 31 + range.start + j;
                    }
                }
            });
            assert_eq!(m, (0..5 * 31).collect::<Vec<_>>());
        }
    }

    #[test]
    #[should_panic]
    fn column_chunks_rejects_an_overflowing_shape() {
        // 2^63 * 2 wraps to 0 and would match an empty slice.
        column_chunks(&mut [0u8; 0], 1 << 63, 2, 1, |_, _| {});
    }
}

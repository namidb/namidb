//! 3.8: live heap bytes, counted by a wrapper around the global
//! allocator.
//!
//! The memory guard used to compare the process's resident set with the
//! ceiling. The resident set also holds memory the allocator keeps after it
//! was freed (mimalloc keeps freed pages committed for its purge delay, and
//! a thread's free pages stay in that thread's heap until it runs again), so
//! a small engine refused or stopped statements for memory nobody was using.
//! [`CountingAlloc`] counts the bytes handed out and not yet returned, which
//! is what [`crate::memory`] now guards (`NAMIDB_MEMORY_GUARD_BASIS`).
//!
//! Cost on the hot path: one thread-local add, one compare and one store per
//! allocation and per free, inlined at the call site (no call of its own),
//! counted before the call for blocks up to [`PRECOUNT_MAX_BYTES`] so that
//! the wrapper ends in a tail call and keeps no frame;
//! everything else (a thread's first count, a flush) is out of line. A
//! thread's running delta goes to one of [`SHARDS`] cache-line padded
//! process counters only when it passes [`FLUSH_BYTES`] either way, so
//! threads almost never touch a shared line. [`live_heap_bytes`] sums the
//! shards.
//!
//! What a thread has not flushed yet (less than [`FLUSH_BYTES`] per thread)
//! is missing from the sum while the thread runs. Every thread flushes when
//! it exits, wherever it was started (threads outside the
//! runtime, such as a parallel `search.hybrid` leg or a maintenance job,
//! used to exit with their delta, and the sum drifted without bound, a few
//! KiB per thread): on its first counted allocation a thread sets a POSIX
//! thread-specific value whose destructor flushes it. Those destructors run
//! after the thread's Rust thread-local destructors, so the frees those do
//! are counted too, and the destructor re-arms itself for the next rounds
//! in case another one frees after it. Rust thread-local destructors are
//! deliberately not used: the first access would register one from inside
//! the allocator, and that registration allocates through this allocator.
//! `pthread_key_create` and `pthread_setspecific` never call it (at most
//! the C library's own `malloc`). The runtime's threads also flush in
//! `on_thread_stop` (`main.rs`, see [`flush_thread`]).

use std::alloc::{GlobalAlloc, Layout};
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicIsize, AtomicUsize, Ordering};

/// Process counters the per-thread deltas are flushed into.
pub const SHARDS: usize = 64;
/// A thread flushes its delta once it reaches this many bytes either way.
pub const FLUSH_BYTES: isize = 16 * 1024;

/// An allocation (or a reallocation between sizes) of at most this many
/// bytes is counted before the inner allocator is called, so the wrapper
/// ends in a tail call and needs no stack frame of its own; a larger one is
/// counted after, and only when it succeeded (out of line). The price: a
/// small allocation the inner allocator refuses (the process is out of
/// memory) stays counted, at most this many bytes per refusal; with the
/// default ceilings a refused small allocation aborts the process anyway.
/// Counting every allocation after the call kept a frame (save, restore and
/// the size kept across the call) on every allocation, about 4 % of the
/// instructions of a bulk CREATE, which made it measurably slower than
/// 3.7.0.
pub const PRECOUNT_MAX_BYTES: usize = 64 * 1024;

/// One process counter on its own cache line (128 bytes covers the
/// adjacent-line prefetch of current x86 and arm64 cores).
#[repr(align(128))]
struct Shard(AtomicIsize);

static COUNTERS: [Shard; SHARDS] = [const { Shard(AtomicIsize::new(0)) }; SHARDS];
/// Hands each thread its shard, round robin.
static NEXT_SHARD: AtomicUsize = AtomicUsize::new(0);
/// Set by the binary that installs [`CountingAlloc`] as its global
/// allocator ([`mark_installed`]); until then [`live_heap_bytes`] is `None`.
static INSTALLED: AtomicBool = AtomicBool::new(false);
/// Cleared by [`disable`]: [`live_heap_bytes`] then answers `None`.
static ENABLED: AtomicBool = AtomicBool::new(true);

/// Shard index meaning "not assigned yet".
const UNASSIGNED: usize = usize::MAX;

/// A thread's pending delta before its first count: far outside
/// `±FLUSH_BYTES` whatever is added to it, so the first count of every
/// thread takes the out-of-line path, which assigns the shard and arms the
/// exit flush. The inline path then never looks at the shard.
const UNARMED: isize = isize::MIN / 2;

thread_local! {
    /// This thread's unflushed delta ([`UNARMED`] until its first count).
    /// `const` and without a destructor: plain thread-local storage, valid
    /// for the whole thread.
    static PENDING: Cell<isize> = const { Cell::new(UNARMED) };
    /// This thread's shard ([`UNASSIGNED`] until its first count).
    static SHARD: Cell<usize> = const { Cell::new(UNASSIGNED) };
    /// What this thread has flushed into the process counters so far, in
    /// all (see [`thread_counted_bytes`]). Only the out-of-line paths touch
    /// it: the inlined count is unchanged.
    static FLUSHED: Cell<isize> = const { Cell::new(0) };
}

/// Add `delta` bytes to this thread's running count. Inlined into every
/// allocation and free: one thread-local add, a compare and a store; a
/// count that reaches [`FLUSH_BYTES`] either way, and a thread's first
/// count, go to [`note_slow`].
#[inline(always)]
fn note(delta: isize) {
    let counted = PENDING.try_with(|pending| {
        let next = pending.get().wrapping_add(delta);
        // `-FLUSH_BYTES <= next < FLUSH_BYTES`, as one unsigned compare.
        if (next.wrapping_add(FLUSH_BYTES) as usize) < (2 * FLUSH_BYTES) as usize {
            pending.set(next);
        } else {
            note_slow(next);
        }
    });
    if counted.is_err() {
        note_direct(delta);
    }
}

/// The out-of-line part of [`note`]: `next` (the pending delta plus the
/// new one) left `±FLUSH_BYTES`. On a thread's first count `next` still
/// carries [`UNARMED`]: take it off, assign the shard and arm the exit
/// flush. Then flush `next` into the shard when it is still out of range.
#[cold]
#[inline(never)]
fn note_slow(mut next: isize) {
    let shard = SHARD.try_with(|cell| {
        let mut shard = cell.get();
        if shard == UNASSIGNED {
            next = next.wrapping_sub(UNARMED);
            shard = NEXT_SHARD.fetch_add(1, Ordering::Relaxed) % SHARDS;
            cell.set(shard);
            exit_flush::arm();
        }
        shard
    });
    let Ok(shard) = shard else {
        // Not expected (see `note_direct`): count the delta directly.
        note_direct(next.wrapping_sub(PENDING.try_with(Cell::get).unwrap_or(0)));
        return;
    };
    if !(-FLUSH_BYTES..FLUSH_BYTES).contains(&next) {
        COUNTERS[shard].0.fetch_add(next, Ordering::Relaxed);
        let _ = FLUSHED.try_with(|flushed| flushed.set(flushed.get().wrapping_add(next)));
        next = 0;
    }
    let _ = PENDING.try_with(|pending| pending.set(next));
}

/// Thread-local storage unavailable (never expected for destructor-less
/// `const` locals): count `delta` directly.
#[cold]
#[inline(never)]
fn note_direct(delta: isize) {
    COUNTERS[0].0.fetch_add(delta, Ordering::Relaxed);
}

/// Every thread flushes its delta when it exits (see the module docs).
#[cfg(unix)]
mod exit_flush {
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// The key's state: not created yet, being created, creation failed,
    /// or `KEY_BASE + key`.
    static KEY: AtomicUsize = AtomicUsize::new(UNINIT);
    const UNINIT: usize = 0;
    const BUSY: usize = 1;
    const FAILED: usize = 2;
    const KEY_BASE: usize = 3;
    /// Destructor rounds that flush (POSIX runs at least four while a value
    /// is set again).
    const ROUNDS: usize = 4;

    extern "C" fn at_exit(value: *mut libc::c_void) {
        super::flush_thread();
        let round = value as usize;
        if round < ROUNDS {
            if let Some(key) = key() {
                // SAFETY: `key` came from pthread_key_create; the value is
                // a round number, never dereferenced.
                unsafe {
                    libc::pthread_setspecific(key, std::ptr::without_provenance(round + 1));
                }
            }
        }
    }

    fn key() -> Option<libc::pthread_key_t> {
        let state = KEY.load(Ordering::Acquire);
        (state >= KEY_BASE).then(|| (state - KEY_BASE) as libc::pthread_key_t)
    }

    /// Arrange this thread's flush at exit (called once per thread, from
    /// its first counted allocation).
    pub(super) fn arm() {
        let key = loop {
            match KEY.load(Ordering::Acquire) {
                UNINIT => {
                    if KEY
                        .compare_exchange(UNINIT, BUSY, Ordering::AcqRel, Ordering::Acquire)
                        .is_err()
                    {
                        continue;
                    }
                    let mut key: libc::pthread_key_t = 0;
                    // SAFETY: a valid out pointer and a destructor of the
                    // signature POSIX expects.
                    let rc = unsafe { libc::pthread_key_create(&mut key, Some(at_exit)) };
                    if rc != 0 {
                        KEY.store(FAILED, Ordering::Release);
                        return;
                    }
                    KEY.store(KEY_BASE + key as usize, Ordering::Release);
                    break key;
                }
                // Another thread is creating the key (once per process).
                BUSY => std::hint::spin_loop(),
                FAILED => return,
                state => break (state - KEY_BASE) as libc::pthread_key_t,
            }
        };
        // SAFETY: `key` came from pthread_key_create; the value is the
        // first round number, never dereferenced.
        unsafe {
            libc::pthread_setspecific(key, std::ptr::without_provenance(1));
        }
    }
}

#[cfg(not(unix))]
mod exit_flush {
    /// No portable thread-exit hook: a thread that exits leaves at most
    /// [`super::FLUSH_BYTES`] uncounted.
    pub(super) fn arm() {}
}

/// Flush this thread's unflushed delta into the process counters. Every
/// thread does so when it exits, and the runtime as each of its threads
/// stops; anyone may call it.
pub fn flush_thread() {
    let Ok(shard) = SHARD.try_with(Cell::get) else {
        return;
    };
    if shard == UNASSIGNED {
        // Nothing counted on this thread yet: its pending delta is still
        // the `UNARMED` marker, which stays so the first count arms it.
        return;
    }
    let _ = PENDING.try_with(|pending| {
        let delta = pending.replace(0);
        if delta != 0 {
            COUNTERS[shard].0.fetch_add(delta, Ordering::Relaxed);
            let _ = FLUSHED.try_with(|flushed| flushed.set(flushed.get().wrapping_add(delta)));
        }
    });
}

/// Bytes this thread allocated and has not freed itself, since it started:
/// what it flushed plus what it holds unflushed. The difference of two
/// readings on one thread is what the work between them kept (memory it
/// allocated and freed in between cancels out; memory it hands to another
/// thread that frees it there still counts here). Zero before the thread's
/// first count, and always zero when no [`CountingAlloc`] is the global
/// allocator.
pub fn thread_counted_bytes() -> isize {
    let Ok(shard) = SHARD.try_with(Cell::get) else {
        return 0;
    };
    if shard == UNASSIGNED {
        return 0;
    }
    let flushed = FLUSHED.try_with(Cell::get).unwrap_or(0);
    let pending = PENDING.try_with(Cell::get).unwrap_or(0);
    flushed.wrapping_add(pending)
}

/// Whether [`thread_counted_bytes`] measures anything: a [`CountingAlloc`]
/// is the global allocator and counting is on.
pub fn thread_counting() -> bool {
    INSTALLED.load(Ordering::Acquire) && ENABLED.load(Ordering::Relaxed)
}

/// The sum of the process counters: bytes allocated and not freed, minus
/// what threads have not flushed yet. Can be negative only through that
/// unflushed part.
pub fn counted_bytes() -> isize {
    COUNTERS.iter().fold(0isize, |sum, shard| {
        sum.wrapping_add(shard.0.load(Ordering::Relaxed))
    })
}

/// Live heap bytes of the process, or `None` when the global allocator is
/// not a [`CountingAlloc`] (library users, tests) or counting was turned
/// off ([`disable`]).
pub fn live_heap_bytes() -> Option<usize> {
    if !INSTALLED.load(Ordering::Acquire) || !ENABLED.load(Ordering::Relaxed) {
        return None;
    }
    Some(counted_bytes().max(0) as usize)
}

/// Called once by the binary whose `#[global_allocator]` is a
/// [`CountingAlloc`], before anything reads [`live_heap_bytes`].
pub fn mark_installed() {
    INSTALLED.store(true, Ordering::Release);
}

/// Stop answering for good (`NAMIDB_MEMORY_GUARD_BASIS=rss`):
/// [`live_heap_bytes`] then answers `None`. The wrapper keeps counting (an
/// inlined add, cheaper than a check of this switch at every allocation),
/// but nothing reads the count; it cannot be turned back on.
pub fn disable() {
    ENABLED.store(false, Ordering::Relaxed);
}

/// Whether the count is in use (not [`disable`]d).
pub fn enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

/// A global allocator that forwards to `A` and counts live bytes (see the
/// module docs). Use as
/// `#[global_allocator] static A: CountingAlloc<MiMalloc> = CountingAlloc::new(MiMalloc);`
/// and call [`mark_installed`] at startup.
pub struct CountingAlloc<A> {
    inner: A,
}

impl<A> CountingAlloc<A> {
    pub const fn new(inner: A) -> Self {
        Self { inner }
    }
}

// Inlined: with LTO the allocator shim is inlined into every allocation
// site, and so is the count's fast path (a thread-local add, a compare and
// a store; about 8 instructions). Everything else is out of line
// ([`note_slow`]): an earlier version inlined all of it (shard assignment,
// exit-flush arming, the flush) and grew the server's `.text` from 45.8 to
// 62.6 MiB. The version after that kept the whole wrapper out of line,
// which cost a call, a stack frame and a switch check per allocation and
// per free: CPU-bound statements that allocate per row ran 7-15% slower
// than 3.7.0.
//
// SAFETY: every method forwards to `A` with the caller's arguments
// unchanged and returns `A`'s answer unchanged; the counting touches only
// thread-local and atomic state and never allocates.
unsafe impl<A: GlobalAlloc> GlobalAlloc for CountingAlloc<A> {
    #[inline]
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if layout.size() > PRECOUNT_MAX_BYTES {
            // SAFETY: forwarded as received.
            return unsafe { alloc_large(&self.inner, layout, false) };
        }
        // Counted first, so the allocation is the last call (see
        // [`PRECOUNT_MAX_BYTES`]).
        note(layout.size() as isize);
        // SAFETY: forwarded as received (see the impl comment).
        unsafe { self.inner.alloc(layout) }
    }

    #[inline]
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if layout.size() > PRECOUNT_MAX_BYTES {
            // SAFETY: forwarded as received.
            return unsafe { alloc_large(&self.inner, layout, true) };
        }
        note(layout.size() as isize);
        // SAFETY: forwarded as received.
        unsafe { self.inner.alloc_zeroed(layout) }
    }

    #[inline]
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // Counted first, so the free itself stays the last call (a tail
        // call where the caller allows one).
        note(-(layout.size() as isize));
        // SAFETY: forwarded as received.
        unsafe { self.inner.dealloc(ptr, layout) };
    }

    #[inline]
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if layout.size() > PRECOUNT_MAX_BYTES || new_size > PRECOUNT_MAX_BYTES {
            // SAFETY: forwarded as received.
            return unsafe { realloc_large(&self.inner, ptr, layout, new_size) };
        }
        // Both sizes are small: counted first (a refused reallocation keeps
        // the block at its old size and leaves the difference counted).
        note((new_size as isize).wrapping_sub(layout.size() as isize));
        // SAFETY: forwarded as received.
        unsafe { self.inner.realloc(ptr, layout, new_size) }
    }
}

/// [`CountingAlloc::alloc`] (or `alloc_zeroed`) of more than
/// [`PRECOUNT_MAX_BYTES`]: counted after the call, when it succeeded.
///
/// # Safety
/// As [`GlobalAlloc::alloc`].
#[inline(never)]
unsafe fn alloc_large<A: GlobalAlloc>(inner: &A, layout: Layout, zeroed: bool) -> *mut u8 {
    // SAFETY: forwarded as received.
    let ptr = unsafe {
        if zeroed {
            inner.alloc_zeroed(layout)
        } else {
            inner.alloc(layout)
        }
    };
    if !ptr.is_null() {
        note(layout.size() as isize);
    }
    ptr
}

/// [`CountingAlloc::realloc`] from or to more than [`PRECOUNT_MAX_BYTES`]:
/// counted after the call, when it succeeded.
///
/// # Safety
/// As [`GlobalAlloc::realloc`].
#[inline(never)]
unsafe fn realloc_large<A: GlobalAlloc>(
    inner: &A,
    ptr: *mut u8,
    layout: Layout,
    new_size: usize,
) -> *mut u8 {
    // SAFETY: forwarded as received.
    let new = unsafe { inner.realloc(ptr, layout, new_size) };
    if !new.is_null() {
        note((new_size as isize).wrapping_sub(layout.size() as isize));
    }
    new
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::alloc::System;

    /// The counters are process-wide: tests that move them run one at a
    /// time (no global allocator of the test binary counts into them).
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    static COUNTING: CountingAlloc<System> = CountingAlloc::new(System);

    fn churn(chunks: usize, chunk: usize, flush: bool) {
        let layout = Layout::from_size_align(chunk, 16).unwrap();
        let mut held = Vec::with_capacity(chunks);
        for i in 0..chunks {
            // SAFETY: a non-zero layout; every pointer is freed below
            // with the layout it was allocated with.
            let p = unsafe {
                if i % 3 == 0 {
                    COUNTING.alloc_zeroed(layout)
                } else {
                    COUNTING.alloc(layout)
                }
            };
            assert!(!p.is_null());
            held.push(p);
        }
        for (i, p) in held.into_iter().enumerate() {
            // SAFETY: as above; realloc keeps the block valid for dealloc
            // with the new size.
            unsafe {
                if i % 5 == 0 {
                    let bigger = COUNTING.realloc(p, layout, chunk * 2);
                    assert!(!bigger.is_null());
                    COUNTING.dealloc(bigger, Layout::from_size_align(chunk * 2, 16).unwrap());
                } else {
                    COUNTING.dealloc(p, layout);
                }
            }
        }
        if flush {
            flush_thread();
        }
    }

    /// The design's test: allocating and freeing 1 GiB across 64 threads
    /// returns the count to where it started, exactly, whether the threads
    /// flush themselves or leave it to their exit (before, within
    /// one flush threshold per exited thread).
    #[test]
    fn a_gibibyte_across_64_threads_comes_back_to_the_start() {
        let _lock = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        for flush in [true, false] {
            let before = counted_bytes();
            let threads: Vec<_> = (0..64)
                // 64 threads x 256 chunks x 64 KiB = 1 GiB in all.
                .map(|_| std::thread::spawn(move || churn(256, 64 * 1024, flush)))
                .collect();
            for t in threads {
                t.join().unwrap();
            }
            let drift = counted_bytes() - before;
            if flush || cfg!(unix) {
                assert_eq!(drift, 0, "exited threads leave nothing behind");
            } else {
                assert!(
                    drift.abs() <= 64 * FLUSH_BYTES,
                    "at most one flush threshold per exited thread: {drift}"
                );
            }
        }
    }

    /// A thread's own count rises by what it keeps and is unchanged by what
    /// it allocates and frees again, whatever the flush threshold did in
    /// between; other threads' allocations do not move it.
    #[test]
    fn a_threads_own_count_measures_what_it_kept() {
        let _lock = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        std::thread::spawn(|| {
            // Arm this thread's count first (its first count takes the
            // out-of-line path).
            churn(1, 64, true);
            let before = thread_counted_bytes();
            let kept = Layout::from_size_align(3 << 20, 16).unwrap();
            // SAFETY: non-zero layout, freed below.
            let p = unsafe { COUNTING.alloc(kept) };
            assert!(!p.is_null());
            churn(512, 4096, false);
            let small = Layout::from_size_align(100, 8).unwrap();
            // SAFETY: non-zero layout, freed below.
            let q = unsafe { COUNTING.alloc(small) };
            std::thread::spawn(|| churn(64, 1 << 16, false))
                .join()
                .unwrap();
            assert_eq!(thread_counted_bytes() - before, (3 << 20) + 100);
            // SAFETY: allocated above with these layouts.
            unsafe {
                COUNTING.dealloc(q, small);
                COUNTING.dealloc(p, kept);
            }
            assert_eq!(thread_counted_bytes(), before);
        })
        .join()
        .unwrap();
    }

    /// An allocator that refuses everything.
    struct Refusing;
    // SAFETY: never hands out memory; `dealloc` is never reached.
    unsafe impl GlobalAlloc for Refusing {
        unsafe fn alloc(&self, _layout: Layout) -> *mut u8 {
            std::ptr::null_mut()
        }
        unsafe fn dealloc(&self, _ptr: *mut u8, _layout: Layout) {
            unreachable!("nothing was allocated")
        }
    }

    /// A refused allocation above [`PRECOUNT_MAX_BYTES`] is not counted; a
    /// refused small one stays counted (it was counted before the call),
    /// at most [`PRECOUNT_MAX_BYTES`] per refusal.
    #[test]
    fn a_refused_allocation_counts_at_most_the_precount_bound() {
        let _lock = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        static REFUSING: CountingAlloc<Refusing> = CountingAlloc::new(Refusing);
        std::thread::spawn(|| {
            churn(1, 64, true);
            let before = thread_counted_bytes();
            let large = Layout::from_size_align(PRECOUNT_MAX_BYTES + 1, 8).unwrap();
            // SAFETY: a non-zero layout; the allocator refuses it.
            unsafe {
                assert!(REFUSING.alloc(large).is_null());
                assert!(REFUSING.alloc_zeroed(large).is_null());
            }
            assert_eq!(thread_counted_bytes(), before, "large refusals: nothing");
            let small = Layout::from_size_align(PRECOUNT_MAX_BYTES, 8).unwrap();
            // SAFETY: as above.
            unsafe {
                assert!(REFUSING.alloc(small).is_null());
            }
            assert_eq!(
                thread_counted_bytes() - before,
                PRECOUNT_MAX_BYTES as isize,
                "a small refusal stays counted, within the bound"
            );
            // Put the thread's count back for the other tests.
            note(-(PRECOUNT_MAX_BYTES as isize));
            flush_thread();
        })
        .join()
        .unwrap();
    }

    /// Small and large blocks, and reallocations across the
    /// [`PRECOUNT_MAX_BYTES`] boundary, count exactly what they hold.
    #[test]
    fn precounted_and_postcounted_sizes_count_alike() {
        let _lock = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        std::thread::spawn(|| {
            churn(1, 64, true);
            let before = thread_counted_bytes();
            for (from, to) in [
                (100, 200),
                (PRECOUNT_MAX_BYTES, PRECOUNT_MAX_BYTES + 1),
                (PRECOUNT_MAX_BYTES + 1, 16),
                (4 << 20, 8 << 20),
            ] {
                let layout = Layout::from_size_align(from, 16).unwrap();
                // SAFETY: non-zero layouts; every block is freed with the
                // size it holds.
                unsafe {
                    let p = COUNTING.alloc(layout);
                    assert!(!p.is_null());
                    assert_eq!(thread_counted_bytes() - before, from as isize);
                    let q = COUNTING.realloc(p, layout, to);
                    assert!(!q.is_null());
                    assert_eq!(thread_counted_bytes() - before, to as isize);
                    COUNTING.dealloc(q, Layout::from_size_align(to, 16).unwrap());
                }
                assert_eq!(thread_counted_bytes(), before);
            }
        })
        .join()
        .unwrap();
    }

    /// Live bytes rise by what is held and fall back when it is freed;
    /// small allocations stay thread-local until the threshold.
    #[test]
    fn held_memory_is_counted_once_flushed() {
        let _lock = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        flush_thread();
        let before = counted_bytes();
        let layout = Layout::from_size_align(1 << 20, 64).unwrap();
        // SAFETY: non-zero layout, freed below.
        let p = unsafe { COUNTING.alloc(layout) };
        assert!(!p.is_null());
        assert_eq!(
            counted_bytes() - before,
            1 << 20,
            "a large block flushes at once"
        );
        let small = Layout::from_size_align(64, 8).unwrap();
        // SAFETY: non-zero layout, freed below.
        let q = unsafe { COUNTING.alloc(small) };
        assert_eq!(counted_bytes() - before, 1 << 20, "a small one waits");
        flush_thread();
        assert_eq!(counted_bytes() - before, (1 << 20) + 64);
        // SAFETY: allocated above with these layouts.
        unsafe {
            COUNTING.dealloc(q, small);
            COUNTING.dealloc(p, layout);
        }
        flush_thread();
        assert_eq!(counted_bytes(), before);
        assert!(
            live_heap_bytes().is_none() || INSTALLED.load(Ordering::Relaxed),
            "None until a binary installs the allocator"
        );
    }
}

//! With `NAMIDB_MEMORY_GUARD_BASIS=rss` the binary turns the live-heap count
//! off ([`disable`]): nothing reads it any more ([`live_heap_bytes`] answers
//! `None`), but the allocator wrapper keeps counting, since checking the
//! switch at every allocation would cost more than the count. The docs say
//! so; this pins it (its own test binary: the state is process-wide).

use std::alloc::{GlobalAlloc, Layout};

use namidb_server::alloc_count::{
    counted_bytes, disable, enabled, flush_thread, live_heap_bytes, mark_installed, CountingAlloc,
};

#[global_allocator]
static COUNTING: CountingAlloc<std::alloc::System> = CountingAlloc::new(std::alloc::System);

#[test]
fn the_rss_basis_stops_reading_the_count_but_not_counting() {
    mark_installed();
    assert!(enabled());
    assert!(live_heap_bytes().is_some(), "installed and on");

    disable();
    assert!(!enabled());
    assert_eq!(live_heap_bytes(), None, "nothing reads the count");

    flush_thread();
    let before = counted_bytes();
    let layout = Layout::from_size_align(4 << 20, 64).unwrap();
    // SAFETY: a non-zero layout; freed below with the same layout.
    let block = unsafe { COUNTING.alloc(layout) };
    assert!(!block.is_null());
    flush_thread();
    assert_eq!(
        counted_bytes() - before,
        4 << 20,
        "the wrapper still counts after disable()"
    );
    // SAFETY: allocated above with this layout.
    unsafe { COUNTING.dealloc(block, layout) };
    flush_thread();
    assert_eq!(counted_bytes(), before);
    assert_eq!(live_heap_bytes(), None, "and it cannot be turned back on");
}

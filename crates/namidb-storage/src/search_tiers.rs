//! Switches and counters of three 3.6 search-tier paths (group c-v2):
//!
//! - **Member-scan code priming**: a member-restricted vector search (the
//!   member scan, or a member probe widened over many pages) about to read
//!   the RaBitQ code and id blocks of many pages first primes them into the
//!   range cache with a few large span reads, instead of one request per
//!   block. Only within the cache's existing budget (half its RAM share, as
//!   the open-time code warm-up uses) and only when the source caches
//!   (`NAMIDB_VECTOR_MEMBER_PRIME=0` restores one request per block).
//! - **Re-rank read coalescing**: the exact re-rank of a vector search
//!   reads its candidate rows in one wave when they fit the planned
//!   allowance, and does not split off a second wave that would save less
//!   than one wave step (`NAMIDB_VECTOR_RERANK_COALESCE=0` restores the
//!   3.6.0-rc1 waves). Both remove dependent store round trips from small
//!   and mid-`k` searches; neither changes which rows are re-ranked beyond
//!   the order of the waves, and every wave is exact. 3.6 c-int2: the
//!   second half (the unsplit first pool) is off by default
//!   (`NAMIDB_VECTOR_RERANK_UNSPLIT=1` turns it on): counted on the c-v2
//!   fixture it never saved a read round and once re-ranked more rows.
//! - **Full-text member mask**: a filtered full-text ranking whose filter
//!   has a known member set restricts the FT4 postings to those members (a
//!   per-segment ordinal mask built from the version table), so the scorer
//!   returns the exact filtered top-k in one pass, with no widening rounds
//!   and no hydration. Off by default since 3.6 gatefix2
//!   (`NAMIDB_TEXT_FILTER_MEMBER_MASK=1` turns it on).
//!
//! Every counter is one relaxed atomic add on a path that already does I/O.

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

fn env_off(name: &str) -> bool {
    std::env::var(name)
        .map(|raw| matches!(raw.trim(), "0" | "false" | "off" | "no"))
        .unwrap_or(false)
}

thread_local! {
    static PRIME_OVERRIDE: Cell<Option<bool>> = const { Cell::new(None) };
    static COALESCE_OVERRIDE: Cell<Option<bool>> = const { Cell::new(None) };
    static MASK_OVERRIDE: Cell<Option<bool>> = const { Cell::new(None) };
    static UNSPLIT_OVERRIDE: Cell<Option<bool>> = const { Cell::new(None) };
}

fn env_on(name: &str) -> bool {
    std::env::var(name)
        .map(|raw| matches!(raw.trim(), "1" | "true" | "on" | "yes"))
        .unwrap_or(false)
}

/// Whether a member-restricted vector search primes the code tier it is
/// about to read (`NAMIDB_VECTOR_MEMBER_PRIME=1`). 3.6 gatefix2 (ab2-01,
/// ab2-09): off by default. On the image gate a cold filtered search primed
/// 49-59 MB of code blocks for a few hundred kept rows (1.1 s -> 6.5 s,
/// 11 -> 64 MB of egress) and the primed spans crowded warm entries out of
/// the range cache, so warm repeats re-fetched.
pub fn member_prime_enabled() -> bool {
    if let Some(on) = PRIME_OVERRIDE.with(Cell::get) {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_on("NAMIDB_VECTOR_MEMBER_PRIME"))
}

/// Whether the exact re-rank coalesces its read waves
/// (`NAMIDB_VECTOR_RERANK_COALESCE`, default on).
pub fn rerank_coalesce_enabled() -> bool {
    if let Some(on) = COALESCE_OVERRIDE.with(Cell::get) {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !env_off("NAMIDB_VECTOR_RERANK_COALESCE"))
}

/// Whether the exact re-rank takes its whole first pool when a split would
/// leave less than one wave step (`NAMIDB_VECTOR_RERANK_UNSPLIT=1`; default
/// off since 3.6 c-int2, and never with [`rerank_coalesce_enabled`] off).
pub fn rerank_unsplit_enabled() -> bool {
    if !rerank_coalesce_enabled() {
        return false;
    }
    if let Some(on) = UNSPLIT_OVERRIDE.with(Cell::get) {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("NAMIDB_VECTOR_RERANK_UNSPLIT")
            .is_ok_and(|raw| matches!(raw.trim(), "1" | "true" | "on" | "yes"))
    })
}

/// Test hook: force [`rerank_unsplit_enabled`] on the current thread
/// (still off while [`rerank_coalesce_enabled`] is off).
#[doc(hidden)]
pub fn set_rerank_unsplit_for_tests(on: Option<bool>) {
    UNSPLIT_OVERRIDE.with(|cell| cell.set(on));
}

/// Whether a filtered full-text ranking may restrict the postings to the
/// filter's members (`NAMIDB_TEXT_FILTER_MEMBER_MASK=1`). 3.6 gatefix2
/// (ab2-01, ab2-04): off by default. Mapping the members through every
/// segment's version table cost more than the widening rounds it replaces
/// on filtered bm25 shapes of a large test store (warm 3-5x slower, a cold one 0.3 ->
/// 2.4 s with 2,400 extra fetches), with identical rows either way.
pub fn text_member_mask_enabled() -> bool {
    if let Some(on) = MASK_OVERRIDE.with(Cell::get) {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_on("NAMIDB_TEXT_FILTER_MEMBER_MASK"))
}

// 3.6 c-v2 (PCSB-6)
thread_local! {
    static MASK_PROBES_OVERRIDE: Cell<Option<usize>> = const { Cell::new(None) };
}

/// Largest product of members and non-empty FT4 segments a full-text member
/// search maps (`NAMIDB_TEXT_FILTER_MEMBER_MASK_MAX_PROBES`, default
/// 4,194,304: the largest member set over 16 segments). Every segment
/// probes its version table for every member and keeps a mask for the whole
/// search, so a generation with many delta segments declines the route and
/// the caller keeps its widening route. `0` maps any product (3.6 rc).
pub fn text_member_mask_max_probes() -> usize {
    if let Some(max) = MASK_PROBES_OVERRIDE.with(Cell::get) {
        return max;
    }
    static MAX: OnceLock<usize> = OnceLock::new();
    *MAX.get_or_init(|| {
        std::env::var("NAMIDB_TEXT_FILTER_MEMBER_MASK_MAX_PROBES")
            .ok()
            .and_then(|raw| raw.trim().parse().ok())
            .unwrap_or(1 << 22)
    })
}

/// Test hook: force [`text_member_mask_max_probes`] on the current thread
/// (`None` restores the environment).
#[doc(hidden)]
pub fn set_text_member_mask_max_probes_for_tests(max: Option<usize>) {
    MASK_PROBES_OVERRIDE.with(|cell| cell.set(max));
}

/// Test hook: force [`member_prime_enabled`] on the current thread (`None`
/// restores the environment).
#[doc(hidden)]
pub fn set_member_prime_for_tests(on: Option<bool>) {
    PRIME_OVERRIDE.with(|cell| cell.set(on));
}

/// Test hook: force [`rerank_coalesce_enabled`] on the current thread.
#[doc(hidden)]
pub fn set_rerank_coalesce_for_tests(on: Option<bool>) {
    COALESCE_OVERRIDE.with(|cell| cell.set(on));
}

/// Test hook: force [`text_member_mask_enabled`] on the current thread.
#[doc(hidden)]
pub fn set_text_member_mask_for_tests(on: Option<bool>) {
    MASK_OVERRIDE.with(|cell| cell.set(on));
}

/// Fewest pages a member-search round must read before it is primed: a
/// short round is a few block reads anyway.
pub(crate) const MEMBER_PRIME_MIN_PAGES: usize = 32;
/// Bytes one priming call reads (and holds) at most: four warm-up spans,
/// read in parallel.
pub(crate) const MEMBER_PRIME_CALL_BYTES: u64 = 32 * 1024 * 1024;

static PRIME_ROUNDS: AtomicU64 = AtomicU64::new(0);
static PRIME_BYTES: AtomicU64 = AtomicU64::new(0);
static PRIME_OVER_BUDGET: AtomicU64 = AtomicU64::new(0);
static RERANK_SINGLE_WAVE: AtomicU64 = AtomicU64::new(0);
static RERANK_UNSPLIT: AtomicU64 = AtomicU64::new(0);
static MASK_SERVED: AtomicU64 = AtomicU64::new(0);
static MASK_DECLINED: AtomicU64 = AtomicU64::new(0);
static MASK_MEMBERS: AtomicU64 = AtomicU64::new(0);

thread_local! {
    static THREAD_PRIME_ROUNDS: Cell<u64> = const { Cell::new(0) };
    static THREAD_MASK_SERVED: Cell<u64> = const { Cell::new(0) };
}

/// A member search primed `bytes` of code-tier blocks for one round.
pub(crate) fn record_member_prime(bytes: u64) {
    PRIME_ROUNDS.fetch_add(1, Ordering::Relaxed);
    PRIME_BYTES.fetch_add(bytes, Ordering::Relaxed);
    THREAD_PRIME_ROUNDS.with(|cell| cell.set(cell.get().saturating_add(1)));
}

/// A member search round did not prime: its blocks exceed the cache budget.
pub(crate) fn record_member_prime_over_budget() {
    PRIME_OVER_BUDGET.fetch_add(1, Ordering::Relaxed);
}

/// A re-rank read every candidate in one wave instead of two or more.
pub(crate) fn record_rerank_single_wave() {
    RERANK_SINGLE_WAVE.fetch_add(1, Ordering::Relaxed);
}

/// A re-rank took its whole first pool at once instead of splitting off a
/// wave smaller than one step.
pub(crate) fn record_rerank_unsplit() {
    RERANK_UNSPLIT.fetch_add(1, Ordering::Relaxed);
}

/// A full-text search restricted to `members` members answered (`served`)
/// or was declined (an FT3 segment, an unbounded search, an index that
/// cannot serve the query).
pub fn record_text_member_mask(served: bool, members: usize) {
    if served {
        MASK_SERVED.fetch_add(1, Ordering::Relaxed);
        MASK_MEMBERS.fetch_add(members as u64, Ordering::Relaxed);
        THREAD_MASK_SERVED.with(|cell| cell.set(cell.get().saturating_add(1)));
    } else {
        MASK_DECLINED.fetch_add(1, Ordering::Relaxed);
    }
}

/// Process-wide values of the counters above.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SearchTierCounters {
    /// Member-search rounds that primed their code-tier blocks.
    pub member_prime_rounds: u64,
    /// Bytes those rounds primed (cache hits included).
    pub member_prime_bytes: u64,
    /// Rounds that did not prime because the blocks exceed the budget.
    pub member_prime_over_budget: u64,
    /// Re-ranks read in one wave because every candidate fit.
    pub rerank_single_wave: u64,
    /// Re-ranks whose first pool was not split.
    pub rerank_unsplit: u64,
    /// Full-text searches answered with a member mask.
    pub text_member_mask_served: u64,
    /// Full-text member-mask searches declined.
    pub text_member_mask_declined: u64,
    /// Members those served searches were restricted to.
    pub text_member_mask_members: u64,
}

pub fn counters() -> SearchTierCounters {
    SearchTierCounters {
        member_prime_rounds: PRIME_ROUNDS.load(Ordering::Relaxed),
        member_prime_bytes: PRIME_BYTES.load(Ordering::Relaxed),
        member_prime_over_budget: PRIME_OVER_BUDGET.load(Ordering::Relaxed),
        rerank_single_wave: RERANK_SINGLE_WAVE.load(Ordering::Relaxed),
        rerank_unsplit: RERANK_UNSPLIT.load(Ordering::Relaxed),
        text_member_mask_served: MASK_SERVED.load(Ordering::Relaxed),
        text_member_mask_declined: MASK_DECLINED.load(Ordering::Relaxed),
        text_member_mask_members: MASK_MEMBERS.load(Ordering::Relaxed),
    }
}

/// Per-thread counts (a current-thread test runtime runs a whole search on
/// the test thread): primed member rounds and served member-mask searches.
pub fn thread_counts() -> (u64, u64) {
    (
        THREAD_PRIME_ROUNDS.with(Cell::get),
        THREAD_MASK_SERVED.with(Cell::get),
    )
}

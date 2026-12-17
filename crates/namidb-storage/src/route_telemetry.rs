//! Process-wide counters for the search serving route.
//!
//! The reachability trap, systemically: every result-parity test — and every
//! production deployment — looks identical whether queries serve from the
//! native index route or silently fall back to the O(corpus) flat scan.
//! These counters make the route observable: the storage layer records each
//! index-search outcome (served natively vs declined toward the fallback),
//! and the server exports them through `/metrics`, so a deployment where
//! native serving silently died shows a flatlined native counter next to a
//! climbing fallback counter.
//!
//! The counters are process-wide and monotonic; consumers compare deltas.

use std::sync::atomic::{AtomicU64, Ordering};

static TEXT_NATIVE: AtomicU64 = AtomicU64::new(0);
static TEXT_FALLBACK: AtomicU64 = AtomicU64::new(0);
static VECTOR_NATIVE: AtomicU64 = AtomicU64::new(0);
static VECTOR_FALLBACK: AtomicU64 = AtomicU64::new(0);
static PROPERTY_NATIVE: AtomicU64 = AtomicU64::new(0);
static PROPERTY_FALLBACK: AtomicU64 = AtomicU64::new(0);
static TUPLE_NATIVE: AtomicU64 = AtomicU64::new(0);
static TUPLE_FALLBACK: AtomicU64 = AtomicU64::new(0);
static SHORTEST_BIDIRECTIONAL: AtomicU64 = AtomicU64::new(0);
static TEXT_FRESH_MERGED: AtomicU64 = AtomicU64::new(0);
static TEXT_FRESH_OVERFLOW: AtomicU64 = AtomicU64::new(0);
static TEXT_FRESH_ANALYSIS_FULL: AtomicU64 = AtomicU64::new(0);
static TEXT_FRESH_ANALYSIS_CARRIED: AtomicU64 = AtomicU64::new(0);
static TEXT_FRESH_CARRIED_ROWS: AtomicU64 = AtomicU64::new(0);

/// Record one text index search outcome: `native = true` when the index
/// served the answer, `false` when it declined (freshness gate, missing or
/// unreadable generation) and the caller will flat-scan.
pub fn record_text(native: bool) {
    if native {
        TEXT_NATIVE.fetch_add(1, Ordering::Relaxed);
    } else {
        TEXT_FALLBACK.fetch_add(1, Ordering::Relaxed);
    }
}

/// Record one full-text read the index served with unflushed documents of
/// its label merged in (scored from their memtable values).
pub fn record_text_fresh_merged() {
    TEXT_FRESH_MERGED.fetch_add(1, Ordering::Relaxed);
}

/// Record one full-text read that found more unflushed documents than it
/// merges ([`crate::search_freshness::fresh_text_max_docs`]) and took the
/// exact flat scan.
pub fn record_text_fresh_overflow() {
    TEXT_FRESH_OVERFLOW.fetch_add(1, Ordering::Relaxed);
}

/// Record one shared analysis of a committed memtable's unflushed full-text
/// documents (3.8): built from the whole memtable (`carried = false`), or
/// carried from the previous memtable's over the ids its commits changed.
pub fn record_text_fresh_analysis(carried: bool) {
    if carried {
        TEXT_FRESH_ANALYSIS_CARRIED.fetch_add(1, Ordering::Relaxed);
    } else {
        TEXT_FRESH_ANALYSIS_FULL.fetch_add(1, Ordering::Relaxed);
    }
}

/// Record the unflushed rows one carried analysis was carried over: the rows
/// its commits changed (analysed) plus the rows a flush released since its
/// base (forgotten). A carry from the right base costs about the rows the
/// commits in between wrote; one from a far base, about a whole memtable.
pub fn record_text_fresh_carried_rows(rows: usize) {
    TEXT_FRESH_CARRIED_ROWS.fetch_add(u64::try_from(rows).unwrap_or(u64::MAX), Ordering::Relaxed);
}

/// Record one vector index search outcome; same contract as [`record_text`].
pub fn record_vector(native: bool) {
    if native {
        VECTOR_NATIVE.fetch_add(1, Ordering::Relaxed);
    } else {
        VECTOR_FALLBACK.fetch_add(1, Ordering::Relaxed);
    }
}

/// Record one graph property-lookup outcome: `native = true` when the
/// posting-sidecar/warm-index route served (or the store is memtable-only,
/// where a scan is the correct route and no index could exist), `false`
/// when SSTs exist but the lookup fell back to an O(label) scan — a
/// pre-sidecar SST in scope, an unreadable sidecar, or an oversized
/// posting. A climbing fallback counter beside a flat native one is the
/// item-39 signature: the "index" is silently paying scan prices.
pub fn record_property(native: bool) {
    if native {
        PROPERTY_NATIVE.fetch_add(1, Ordering::Relaxed);
    } else {
        PROPERTY_FALLBACK.fetch_add(1, Ordering::Relaxed);
    }
}

/// Record one composite tuple-lookup outcome; same contract as
/// [`record_property`], for `WHERE a = ... AND b = ...` conjuncts served
/// through a declared composite index's tuple posting sidecars.
pub fn record_tuple(native: bool) {
    if native {
        TUPLE_NATIVE.fetch_add(1, Ordering::Relaxed);
    } else {
        TUPLE_FALLBACK.fetch_add(1, Ordering::Relaxed);
    }
}

/// Record one bidirectional (meet-in-the-middle) shortestPath execution.
/// Same reachability rationale: a single-pair `shortestPath` silently taking
/// the unidirectional route instead would be invisible to result-parity
/// tests, so the executor stamps the route it actually took.
pub fn record_shortest_bidirectional() {
    SHORTEST_BIDIRECTIONAL.fetch_add(1, Ordering::Relaxed);
}

/// A monotonic snapshot of every route counter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RouteTelemetrySnapshot {
    pub text_native: u64,
    pub text_fallback: u64,
    pub vector_native: u64,
    pub vector_fallback: u64,
    pub property_native: u64,
    pub property_fallback: u64,
    pub tuple_native: u64,
    pub tuple_fallback: u64,
    pub shortest_bidirectional: u64,
    pub text_fresh_merged: u64,
    pub text_fresh_overflow: u64,
    pub text_fresh_analysis_full: u64,
    pub text_fresh_analysis_carried: u64,
    pub text_fresh_carried_rows: u64,
}

pub fn snapshot() -> RouteTelemetrySnapshot {
    RouteTelemetrySnapshot {
        text_native: TEXT_NATIVE.load(Ordering::Relaxed),
        text_fallback: TEXT_FALLBACK.load(Ordering::Relaxed),
        vector_native: VECTOR_NATIVE.load(Ordering::Relaxed),
        vector_fallback: VECTOR_FALLBACK.load(Ordering::Relaxed),
        property_native: PROPERTY_NATIVE.load(Ordering::Relaxed),
        property_fallback: PROPERTY_FALLBACK.load(Ordering::Relaxed),
        tuple_native: TUPLE_NATIVE.load(Ordering::Relaxed),
        tuple_fallback: TUPLE_FALLBACK.load(Ordering::Relaxed),
        shortest_bidirectional: SHORTEST_BIDIRECTIONAL.load(Ordering::Relaxed),
        text_fresh_merged: TEXT_FRESH_MERGED.load(Ordering::Relaxed),
        text_fresh_overflow: TEXT_FRESH_OVERFLOW.load(Ordering::Relaxed),
        text_fresh_analysis_full: TEXT_FRESH_ANALYSIS_FULL.load(Ordering::Relaxed),
        text_fresh_analysis_carried: TEXT_FRESH_ANALYSIS_CARRIED.load(Ordering::Relaxed),
        text_fresh_carried_rows: TEXT_FRESH_CARRIED_ROWS.load(Ordering::Relaxed),
    }
}

#[cfg(test)]
mod tests {
    /// Deltas, not absolutes: the counters are process-wide and other tests
    /// in the same process legitimately move them.
    #[test]
    fn counters_move_monotonically_by_kind_and_route() {
        let before = super::snapshot();
        super::record_text(true);
        super::record_text(false);
        super::record_vector(true);
        super::record_vector(false);
        super::record_property(true);
        super::record_property(false);
        super::record_tuple(true);
        super::record_tuple(false);
        let after = super::snapshot();
        assert!(after.text_native > before.text_native);
        assert!(after.text_fallback > before.text_fallback);
        assert!(after.vector_native > before.vector_native);
        assert!(after.vector_fallback > before.vector_fallback);
        assert!(after.property_native > before.property_native);
        assert!(after.property_fallback > before.property_fallback);
        assert!(after.tuple_native > before.tuple_native);
        assert!(after.tuple_fallback > before.tuple_fallback);
    }
}

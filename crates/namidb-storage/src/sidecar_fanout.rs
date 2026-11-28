//! Concurrent per-SST property-sidecar probes (3.6 fw1).
//!
//! A point lookup by a property value (`MATCH`/`MERGE` on a unique key, the
//! batched seeds a write takes before it stages rows) probes the value
//! sidecar of every node SST that can hold the label. Each probe walks a
//! small B+tree one level per object-store round trip. Those probes used to
//! run one SST after the other, so a small write on a remote store paid
//! `SST count x tree depth` sequential round trips, and the cost of every
//! key grew with the number of SSTs the graph had accumulated.
//!
//! [`ordered`] runs up to [`fan_out`] probes at once and yields their results
//! in the original SST order, so every caller folds them exactly as the
//! serial loop did (including its early exit on an unavailable accelerator).
//! `NAMIDB_SIDECAR_PROBE_FANOUT=1` restores the serial 3.5.5 behaviour.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

use futures::stream::{self, Stream, StreamExt};

/// Default number of SST sidecar probes in flight per lookup. Matches the
/// fan-out of the exact-record probes of `Snapshot::batch_lookup_nodes`.
pub const DEFAULT_SIDECAR_PROBE_FANOUT: usize = 8;

/// Probes issued through [`ordered`] (one per SST sidecar), for metrics.
static PROBES: AtomicU64 = AtomicU64::new(0);
/// Lookups that probed more than one SST sidecar concurrently.
static CONCURRENT_LOOKUPS: AtomicU64 = AtomicU64::new(0);

/// `NAMIDB_SIDECAR_PROBE_FANOUT`: how many SST sidecars one property lookup
/// probes at once. `1` probes them one after the other (3.5.5).
pub fn fan_out() -> usize {
    static FAN_OUT: OnceLock<usize> = OnceLock::new();
    *FAN_OUT.get_or_init(|| {
        std::env::var("NAMIDB_SIDECAR_PROBE_FANOUT")
            .ok()
            .and_then(|raw| raw.trim().parse::<usize>().ok())
            .map(|n| n.clamp(1, 64))
            .unwrap_or(DEFAULT_SIDECAR_PROBE_FANOUT)
    })
}

/// Total SST sidecar probes issued by property lookups.
pub fn probes() -> u64 {
    PROBES.load(Ordering::Relaxed)
}

/// Property lookups that probed several SST sidecars concurrently.
pub fn concurrent_lookups() -> u64 {
    CONCURRENT_LOOKUPS.load(Ordering::Relaxed)
}

/// Run `probes` (one per SST sidecar, in SST order) with at most
/// [`fan_out`] in flight, yielding the outputs in the same order. Dropping
/// the stream cancels the probes still running (they are reads), which keeps
/// a caller's early exit cheap. The probes are boxed: a concrete future type
/// keeps the callers' `Send` futures provable (a stream of closures over
/// borrowed sidecars trips the higher-ranked `Send` check of boxed callers).
pub(crate) fn ordered<'a, T>(
    probes: Vec<futures::future::BoxFuture<'a, T>>,
) -> impl Stream<Item = T> + Send + 'a
where
    T: Send + 'a,
{
    let width = fan_out();
    PROBES.fetch_add(probes.len() as u64, Ordering::Relaxed);
    if width > 1 && probes.len() > 1 {
        CONCURRENT_LOOKUPS.fetch_add(1, Ordering::Relaxed);
    }
    stream::iter(probes).buffered(width)
}

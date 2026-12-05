//! Reading the object store's clock before anything is deleted.
//!
//! Every deletion rule of the orphan sweep and of the restore point window
//! compares a time computed by this process with times the object store
//! assigned:
//!
//! - the window floor is the newest version committed at or before
//!   `now - retention` ([`crate::restore_point`]), and the floor never moves
//!   back;
//! - a retention pin lease is void once `expires_at < now`, and the sweep
//!   deletes void leases at the start of the pass;
//! - an unreferenced object is reclaimable once `now - last_modified`
//!   reaches `min_age`.
//!
//! With the host clock two days fast, the first rule permanently drops the
//! oldest two days of the promised window, the second voids a running
//! backup's lease, and the third shortens every age guard by two days. So
//! the writer reads the store's clock once at the start of each maintenance
//! cycle ([`probe_store_clock`]): it overwrites a tiny object under `gc/`
//! and HEADs it back; the `Last-Modified` the store stamped is the store's
//! time. When the probe fails, or the two clocks differ by more than the
//! allowed skew, the cycle refreshes no window and deletes nothing (the
//! caller's decision); otherwise the cycle computes every cutoff from the
//! store's time.
//!
//! `gc/` is outside every prefix a sweep lists (`manifest/pins/`,
//! `manifest/`, `sst/`, `wal/`, `build/`) in this release and the ones
//! before it, and a backup copies a manifest closure only, so the probe is
//! invisible to older engines and to backups.

use chrono::{DateTime, Utc};
use object_store::{ObjectStoreExt, PutMode, PutOptions, PutPayload};

use crate::error::{Error, Result};
use crate::paths::NamespacePaths;

/// Default largest difference between this process's clock and the object
/// store's clock at which a maintenance cycle still refreshes the restore
/// point window and sweeps (5 minutes).
pub const DEFAULT_MAX_CLOCK_SKEW: std::time::Duration = std::time::Duration::from_secs(300);

/// What one probe measured.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClockProbe {
    /// The store's `Last-Modified` for the probe object just written.
    pub store_time: DateTime<Utc>,
    /// This process's clock just before the PUT.
    pub local_before: DateTime<Utc>,
    /// This process's clock just after the HEAD.
    pub local_after: DateTime<Utc>,
    /// Signed store-minus-local difference, in milliseconds: zero when the
    /// store's stamp falls inside `[local_before - 1 s, local_after]` (stores
    /// stamp whole seconds), otherwise the distance to the nearer end. A
    /// positive value means the store is ahead (the local clock is slow).
    pub skew_ms: i64,
}

impl ClockProbe {
    /// Measure the skew from the three instants (see [`Self::skew_ms`]).
    pub fn from_instants(
        store_time: DateTime<Utc>,
        local_before: DateTime<Utc>,
        local_after: DateTime<Utc>,
    ) -> Self {
        // S3, R2 and GCS report Last-Modified in whole seconds (truncated),
        // so a stamp up to one second before the PUT started is in sync.
        let earliest = local_before - chrono::Duration::seconds(1);
        let skew_ms = if store_time < earliest {
            (store_time - earliest).num_milliseconds()
        } else if store_time > local_after {
            (store_time - local_after).num_milliseconds()
        } else {
            0
        };
        Self {
            store_time,
            local_before,
            local_after,
            skew_ms,
        }
    }

    /// The skew in whole seconds, rounded away from zero.
    pub fn skew_secs(&self) -> i64 {
        let secs = self.skew_ms.unsigned_abs().div_ceil(1000) as i64;
        if self.skew_ms < 0 {
            -secs
        } else {
            secs
        }
    }

    /// `true` when the two clocks differ by at most `max_skew`.
    pub fn within(&self, max_skew: std::time::Duration) -> bool {
        u128::from(self.skew_ms.unsigned_abs()) <= max_skew.as_millis()
    }

    /// The store's time at local instant `local_now`: `local_now` corrected
    /// by the measured skew.
    pub fn store_now_at(&self, local_now: DateTime<Utc>) -> DateTime<Utc> {
        local_now + chrono::Duration::milliseconds(self.skew_ms)
    }
}

/// Overwrite `<ns>/gc/clock-probe` and HEAD it back, measuring the object
/// store's clock against `local_now` (this process's clock; a parameter so
/// tests can run it fast or slow). An error from either request is returned
/// as is: the caller treats a failed probe like an excessive skew.
pub async fn probe_store_clock(
    store: &dyn object_store::ObjectStore,
    paths: &NamespacePaths,
    local_now: impl Fn() -> DateTime<Utc>,
) -> Result<ClockProbe> {
    let path = paths.clock_probe();
    let local_before = local_now();
    let body = serde_json::to_vec(&serde_json::json!({
        "local_unix_ms": local_before.timestamp_millis(),
    }))?;
    store
        .put_opts(
            &path,
            PutPayload::from(body),
            PutOptions::from(PutMode::Overwrite),
        )
        .await
        .map_err(Error::ObjectStore)?;
    let meta = store.head(&path).await.map_err(Error::ObjectStore)?;
    let local_after = local_now();
    Ok(ClockProbe::from_instants(
        meta.last_modified,
        local_before,
        local_after,
    ))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use namidb_core::NamespaceId;
    use object_store::memory::InMemory;
    use object_store::ObjectStore;

    use super::*;

    fn at(secs: i64) -> DateTime<Utc> {
        DateTime::from_timestamp(1_800_000_000 + secs, 0).unwrap()
    }

    #[test]
    fn a_stamp_inside_the_request_interval_is_in_sync() {
        let probe = ClockProbe::from_instants(at(10), at(10), at(11));
        assert_eq!(probe.skew_ms, 0);
        // Whole-second truncation: a stamp one second before the PUT.
        let probe = ClockProbe::from_instants(at(9), at(10), at(11));
        assert_eq!(probe.skew_ms, 0);
        assert!(probe.within(std::time::Duration::ZERO));
    }

    #[test]
    fn a_fast_local_clock_is_a_negative_skew() {
        // The host is two days ahead: the store stamps two days earlier.
        let probe = ClockProbe::from_instants(at(0), at(2 * 86_400), at(2 * 86_400 + 1));
        assert_eq!(probe.skew_secs(), -(2 * 86_400 - 1));
        assert!(!probe.within(DEFAULT_MAX_CLOCK_SKEW));
        assert_eq!(probe.store_now_at(at(2 * 86_400 + 1)), at(2));
    }

    #[test]
    fn a_slow_local_clock_is_a_positive_skew() {
        let probe = ClockProbe::from_instants(at(611), at(0), at(1));
        assert_eq!(probe.skew_secs(), 610);
        assert!(!probe.within(DEFAULT_MAX_CLOCK_SKEW));
        assert!(probe.within(std::time::Duration::from_secs(610)));
    }

    #[tokio::test]
    async fn the_probe_reads_the_store_stamp_and_overwrites_one_object() {
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let paths = NamespacePaths::new("root", NamespaceId::new("probe").unwrap());
        let synced = probe_store_clock(store.as_ref(), &paths, Utc::now)
            .await
            .unwrap();
        assert_eq!(synced.skew_ms, 0, "{synced:?}");
        let fast = probe_store_clock(store.as_ref(), &paths, || {
            Utc::now() + chrono::Duration::days(2)
        })
        .await
        .unwrap();
        assert!(fast.skew_secs() <= -(2 * 86_400 - 2), "{fast:?}");
        use futures::TryStreamExt;
        let listed: Vec<_> = store
            .list(Some(&paths.gc_dir()))
            .try_collect()
            .await
            .unwrap();
        assert_eq!(listed.len(), 1, "one probe object, overwritten");
        assert_eq!(listed[0].location, paths.clock_probe());
    }

    /// Failure injection: a probe whose PUT fails, or whose HEAD fails after
    /// the PUT landed (an unknown outcome to the caller), is an error, never
    /// a measurement: the caller then refreshes nothing and deletes nothing.
    #[tokio::test]
    async fn a_failed_put_or_head_is_an_error_not_a_measurement() {
        let inner: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let paths = NamespacePaths::new("root", NamespaceId::new("probe-fails").unwrap());
        let faulty = crate::test_support::FaultStore::new(inner.clone());
        faulty.fail_next_put_containing("gc/clock-probe");
        assert!(probe_store_clock(&faulty, &paths, Utc::now).await.is_err());
        assert!(inner.head(&paths.clock_probe()).await.is_err());
        faulty.fail_heads();
        assert!(probe_store_clock(&faulty, &paths, Utc::now).await.is_err());
        assert!(
            inner.head(&paths.clock_probe()).await.is_ok(),
            "the PUT landed; only its read-back failed"
        );
    }
}

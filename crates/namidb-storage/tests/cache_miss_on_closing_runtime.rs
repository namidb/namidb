//! A cache miss whose fetch is spawned on a runtime that is shutting down.
//!
//! The in-memory cache under the range cache dedupes concurrent misses: the
//! first caller of a key spawns the fetch on the current runtime. When that
//! runtime is shutting down, the spawn drops the fetch at once, and the
//! fetch's drop takes the cache's inflight lock. Up to foyer-memory 0.22.6
//! the caller still held that lock (and the shard lock) across the spawn, so
//! the thread deadlocked on itself and every later user of the shard blocked
//! behind it; a process shutting down with reads in flight could hang. The
//! vendored copy under `crates/vendor/foyer-memory` releases the lock first:
//! the miss now ends with a "fetch task cancelled" error, and the key can be
//! fetched again on a live runtime.

use std::sync::mpsc;
use std::time::Duration;

use bytes::Bytes;
use foyer::{Cache, CacheBuilder, EvictionConfig, LruConfig, S3FifoConfig};

/// How long one miss may take before the test calls it a deadlock. The miss
/// itself does no I/O: it either returns at once or never.
const DEADLOCK_AFTER: Duration = Duration::from_secs(30);

fn cache(eviction: EvictionConfig) -> Cache<String, Bytes> {
    CacheBuilder::new(1 << 20)
        .with_shards(1)
        .with_eviction_config(eviction)
        .build()
}

/// Run one miss of `key` with `handle` as the current runtime, on its own
/// thread, polled by a plain executor (the runtime cannot poll anything any
/// more). Returns whether the miss ended in an error, or `None` when it did
/// not end within [`DEADLOCK_AFTER`].
fn miss_through(
    cache: &Cache<String, Bytes>,
    handle: tokio::runtime::Handle,
    key: &str,
) -> Option<bool> {
    let cache = cache.clone();
    let key = key.to_owned();
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let _entered = handle.enter();
        let miss = cache.get_or_fetch(key.as_str(), || async {
            Ok::<_, anyhow::Error>(Bytes::from_static(b"value"))
        });
        let failed = futures::executor::block_on(miss).is_err();
        let _ = tx.send(failed);
    });
    rx.recv_timeout(DEADLOCK_AFTER).ok()
}

fn a_miss_on_a_closed_runtime_ends_and_leaves_no_inflight(eviction: EvictionConfig) {
    let cache = cache(eviction);
    let closing = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .enable_all()
        .build()
        .unwrap();
    let handle = closing.handle().clone();
    // Shut down: from here a spawn through `handle` drops the task at once,
    // as during a process shutdown.
    closing.shutdown_timeout(Duration::from_secs(5));

    let failed = miss_through(&cache, handle.clone(), "k")
        .expect("a miss on a closed runtime deadlocked (the inflight lock held across the spawn)");
    assert!(failed, "the dropped fetch reports a cancelled fetch");
    // The shard is free: a second miss on the same shard ends too.
    assert!(
        miss_through(&cache, handle, "k2").is_some(),
        "the shard stayed locked after the first miss"
    );

    // The cancelled fetch left no inflight entry: on a live runtime the
    // same key is fetched and served.
    let live = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let entry = live
        .block_on(async {
            cache
                .get_or_fetch("k", || async {
                    Ok::<_, anyhow::Error>(Bytes::from_static(b"value"))
                })
                .await
        })
        .expect("the key is fetched on a live runtime");
    assert_eq!(entry.value().as_ref(), b"value");
}

#[test]
fn a_lru_miss_on_a_closed_runtime_does_not_deadlock() {
    a_miss_on_a_closed_runtime_ends_and_leaves_no_inflight(EvictionConfig::Lru(
        LruConfig::default(),
    ));
}

#[test]
fn an_s3fifo_miss_on_a_closed_runtime_does_not_deadlock() {
    a_miss_on_a_closed_runtime_ends_and_leaves_no_inflight(EvictionConfig::S3Fifo(
        S3FifoConfig::default(),
    ));
}

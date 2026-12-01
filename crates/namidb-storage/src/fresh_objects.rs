//! 3.6 r4-uniq: the bodies of the immutable objects this process has just
//! written, served to its own readers instead of a GET.
//!
//! A flush or a compaction PUTs new SST sidecars (equality and label
//! indexes, node locators, property pages) and, for a single-PUT spooled
//! object, already holds the whole body in memory and has verified it with
//! a HEAD. Before this module the very next statement on the writer (a batch
//! of unique `CREATE`s probing the new equality sidecar, a `MERGE` reading
//! the new node locator) then paid a HEAD and a chain of dependent ranged
//! GETs to read back bytes the process had in hand a moment earlier.
//!
//! Here the uploader remembers the verified metadata (in the create-only
//! HEAD cache) and the body, and the pinned range source serves a cache miss
//! from that body when the path, store instance, size and generation all
//! match what was uploaded. The paths are create-only (fresh UUID names,
//! `PutMode::Create`), so the bytes are exactly the object's bytes for as
//! long as it exists. Served ranges are copied out, never sliced, so a page
//! admitted to the range cache does not pin the whole body.
//!
//! Bounded: `NAMIDB_FRESH_OBJECT_CACHE_BYTES` (default 64 MiB in total, `0`
//! turns the whole mechanism off and restores rc4 behaviour), at most a
//! quarter of it (and 16 MiB) per object, oldest first out, and cleared with
//! the shared caches under memory pressure.

use std::collections::{HashMap, VecDeque};
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use bytes::Bytes;
use object_store::path::Path as ObjectPath;
use object_store::{ObjectMeta, ObjectStore};

use crate::range_cache::PinnedObjectGeneration;

const DEFAULT_BUDGET_BYTES: usize = 64 * 1024 * 1024;
const MAX_OBJECT_BYTES: usize = 16 * 1024 * 1024;
const BUDGET_ENV: &str = "NAMIDB_FRESH_OBJECT_CACHE_BYTES";

type Key = (u64, String);

struct Entry {
    meta: ObjectMeta,
    body: Bytes,
}

#[derive(Default)]
struct Fresh {
    entries: HashMap<Key, Entry>,
    order: VecDeque<Key>,
    bytes: usize,
}

static FRESH: OnceLock<Mutex<Fresh>> = OnceLock::new();
static SERVED_READS: AtomicU64 = AtomicU64::new(0);
static SERVED_BYTES: AtomicU64 = AtomicU64::new(0);
static REMEMBERED: AtomicU64 = AtomicU64::new(0);

fn fresh() -> std::sync::MutexGuard<'static, Fresh> {
    FRESH
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// `NAMIDB_FRESH_OBJECT_CACHE_BYTES`; `0` disables the mechanism.
pub(crate) fn budget_bytes() -> usize {
    let forced = BUDGET_OVERRIDE.load(Ordering::Relaxed);
    if forced != usize::MAX {
        return forced;
    }
    static BUDGET: OnceLock<usize> = OnceLock::new();
    *BUDGET.get_or_init(|| {
        std::env::var(BUDGET_ENV)
            .ok()
            .and_then(|raw| raw.trim().parse::<usize>().ok())
            .unwrap_or(DEFAULT_BUDGET_BYTES)
    })
}

static BUDGET_OVERRIDE: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(usize::MAX);

/// Test hook: override the budget for this process (`None` restores the
/// environment's value) and drop every remembered body.
#[doc(hidden)]
pub fn set_budget_for_tests(budget: Option<usize>) {
    BUDGET_OVERRIDE.store(budget.unwrap_or(usize::MAX), Ordering::Relaxed);
    clear();
}

/// Whether the mechanism is on at all.
pub(crate) fn enabled() -> bool {
    budget_bytes() > 0
}

/// Whether an uploader should keep a body of `len` bytes for
/// [`remember`].
pub(crate) fn wants(len: u64) -> bool {
    let budget = budget_bytes();
    budget > 0 && len > 0 && len <= (budget / 4).min(MAX_OBJECT_BYTES) as u64
}

/// Remember the body of an object this process has just created and
/// verified with a HEAD (`meta`). Ignored when the body does not match the
/// verified size or is outside [`wants`].
pub(crate) fn remember(store: &Arc<dyn ObjectStore>, meta: &ObjectMeta, body: Bytes) {
    if !wants(body.len() as u64) || meta.size != body.len() as u64 {
        return;
    }
    let budget = budget_bytes();
    let key: Key = (
        crate::range_cache::store_instance_token(store),
        meta.location.as_ref().to_string(),
    );
    let mut fresh = fresh();
    if let Some(old) = fresh.entries.remove(&key) {
        fresh.bytes = fresh.bytes.saturating_sub(old.body.len());
    }
    fresh.bytes = fresh.bytes.saturating_add(body.len());
    fresh.entries.insert(
        key.clone(),
        Entry {
            meta: meta.clone(),
            body,
        },
    );
    fresh.order.push_back(key);
    while fresh.bytes > budget {
        let Some(oldest) = fresh.order.pop_front() else {
            break;
        };
        if let Some(old) = fresh.entries.remove(&oldest) {
            fresh.bytes = fresh.bytes.saturating_sub(old.body.len());
        }
    }
    if fresh.order.len() > fresh.entries.len().saturating_mul(2).max(64) {
        let Fresh { entries, order, .. } = &mut *fresh;
        order.retain(|key| entries.contains_key(key));
    }
    REMEMBERED.fetch_add(1, Ordering::Relaxed);
}

/// `range` of `location` from a remembered body, copied out, when the
/// reader's pinned size and generation are the uploaded ones. `None` sends
/// the read to the object store as before.
pub(crate) fn read(
    store: &Arc<dyn ObjectStore>,
    location: &ObjectPath,
    generation: &PinnedObjectGeneration,
    object_size: u64,
    range: &Range<u64>,
) -> Option<Bytes> {
    let state = FRESH.get()?;
    if range.start > range.end || range.end > object_size {
        return None;
    }
    let key: Key = (
        crate::range_cache::store_instance_token(store),
        location.as_ref().to_string(),
    );
    let state = state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let entry = state.entries.get(&key)?;
    if entry.meta.size != object_size || entry.body.len() as u64 != object_size {
        return None;
    }
    match generation {
        PinnedObjectGeneration::ImmutablePath => {}
        pinned => {
            if PinnedObjectGeneration::from_meta(&entry.meta).ok().as_ref() != Some(pinned) {
                return None;
            }
        }
    }
    let start = usize::try_from(range.start).ok()?;
    let end = usize::try_from(range.end).ok()?;
    let bytes = Bytes::copy_from_slice(&entry.body[start..end]);
    drop(state);
    SERVED_READS.fetch_add(1, Ordering::Relaxed);
    SERVED_BYTES.fetch_add(bytes.len() as u64, Ordering::Relaxed);
    Some(bytes)
}

/// Drop the remembered body of one object: it was deleted, or a read of it
/// failed (called with the HEAD cache's own invalidation).
pub(crate) fn forget(store: &Arc<dyn ObjectStore>, location: &ObjectPath) {
    let Some(state) = FRESH.get() else {
        return;
    };
    let key: Key = (
        crate::range_cache::store_instance_token(store),
        location.as_ref().to_string(),
    );
    let mut fresh = state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(old) = fresh.entries.remove(&key) {
        fresh.bytes = fresh.bytes.saturating_sub(old.body.len());
        let Fresh { entries, order, .. } = &mut *fresh;
        order.retain(|key| entries.contains_key(key));
    }
}

/// Drop every remembered body whose path starts with `prefix` (a namespace
/// prefix), in every store instance.
pub(crate) fn forget_prefix(prefix: &str) {
    let Some(state) = FRESH.get() else {
        return;
    };
    let mut fresh = state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Fresh {
        entries,
        order,
        bytes,
    } = &mut *fresh;
    entries.retain(|(_, path), entry| {
        let keep = !path.starts_with(prefix);
        if !keep {
            *bytes = bytes.saturating_sub(entry.body.len());
        }
        keep
    });
    order.retain(|key| entries.contains_key(key));
}

/// Drop every remembered body (memory pressure, tests).
pub fn clear() {
    if let Some(state) = FRESH.get() {
        *state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Fresh::default();
    }
}

/// Reads served from remembered bodies since the process started.
pub fn served_reads() -> u64 {
    SERVED_READS.load(Ordering::Relaxed)
}

/// Bytes served from remembered bodies since the process started.
pub fn served_bytes() -> u64 {
    SERVED_BYTES.load(Ordering::Relaxed)
}

/// Bodies remembered since the process started.
pub fn remembered() -> u64 {
    REMEMBERED.load(Ordering::Relaxed)
}

/// Bytes currently held.
pub fn held_bytes() -> usize {
    FRESH.get().map_or(0, |state| {
        state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .bytes
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use object_store::memory::InMemory;

    fn meta(location: &str, size: usize) -> ObjectMeta {
        ObjectMeta {
            location: ObjectPath::from(location),
            last_modified: chrono::Utc::now(),
            size: size as u64,
            e_tag: None,
            version: None,
        }
    }

    fn served(store: &Arc<dyn ObjectStore>, location: &str, size: usize) -> Option<Bytes> {
        read(
            store,
            &ObjectPath::from(location),
            &PinnedObjectGeneration::ImmutablePath,
            size as u64,
            &(0..size as u64),
        )
    }

    /// A deleted object, or a namespace whose caches were pruned, is no
    /// longer answered from the body this process uploaded.
    #[test]
    fn forget_and_forget_prefix_drop_remembered_bodies() {
        if !enabled() {
            return;
        }
        // A store instance of its own keeps other tests' entries apart.
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let body = Bytes::from_static(b"fresh sidecar body");
        let len = body.len();
        for path in ["ns-forget/a.sst", "ns-forget/b.sst", "ns-keep/c.sst"] {
            remember(&store, &meta(path, len), body.clone());
        }
        assert_eq!(served(&store, "ns-forget/a.sst", len), Some(body.clone()));

        forget(&store, &ObjectPath::from("ns-forget/a.sst"));
        assert_eq!(served(&store, "ns-forget/a.sst", len), None);
        assert_eq!(served(&store, "ns-forget/b.sst", len), Some(body.clone()));

        forget_prefix("ns-forget/");
        assert_eq!(served(&store, "ns-forget/b.sst", len), None);
        assert_eq!(served(&store, "ns-keep/c.sst", len), Some(body));
    }
}

//! One node-scanned search base per pass when the corpus is large (3.6
//! gate 3, C2).
//!
//! A durable build checkpoint ([`crate::search_build`]) describes the state
//! of exactly one builder. When several base builds were pending at once
//! (`CREATE VECTOR INDEX` and `CREATE FULLTEXT INDEX` sent back to back),
//! they used to share one corpus scan, and such a pass wrote no checkpoint
//! at all: a stop during it restarted every one of those builds from
//! scratch. Above [`SPLIT_MIN_ROWS_ENV`] Nodes rows a pass now scans for one
//! base that checkpoints and leaves the others planned: the maintenance
//! loop builds them in the next passes (each scan is then a durable,
//! resumable job), at the price of one more corpus scan per extra index.
//! Small corpora keep the shared scan: their builds take seconds and never
//! reach a checkpoint anyway.
//!
//! `NAMIDB_SEARCH_BUILD_ONE_BASE_PER_PASS=0` restores the shared scan.

use std::collections::HashMap;
use std::sync::{LazyLock, Mutex};

use crate::paths::NamespacePaths;

/// `0`, `false`, `off` or `no`: every pending base shares one scan again.
pub const ONE_BASE_PER_PASS_ENV: &str = "NAMIDB_SEARCH_BUILD_ONE_BASE_PER_PASS";
/// Nodes rows from which a pass scans for one base only.
pub const SPLIT_MIN_ROWS_ENV: &str = "NAMIDB_SEARCH_BUILD_SPLIT_MIN_ROWS";
const DEFAULT_SPLIT_MIN_ROWS: u64 = 10_000;

static OVERRIDES: LazyLock<Mutex<HashMap<String, u64>>> = LazyLock::new(Default::default);

/// Test hook: split from `min_rows` Nodes rows for `namespace` (`u64::MAX`
/// never splits), or back to the environment with `None`.
#[doc(hidden)]
pub fn set_min_rows_override(namespace: &str, min_rows: Option<u64>) {
    let mut overrides = OVERRIDES
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    match min_rows {
        Some(rows) => {
            overrides.insert(namespace.to_owned(), rows);
        }
        None => {
            overrides.remove(namespace);
        }
    }
}

/// The Nodes row count from which a pass over `paths` builds one scanned
/// base only, or `None` when every pending base shares the scan.
pub(crate) fn split_min_rows(paths: &NamespacePaths) -> Option<u64> {
    if let Some(rows) = OVERRIDES
        .lock()
        .unwrap_or_else(|poison| poison.into_inner())
        .get(paths.namespace().as_str())
    {
        return Some(*rows);
    }
    if !crate::search_build::flag_enabled(|name| std::env::var(name), ONE_BASE_PER_PASS_ENV) {
        return None;
    }
    Some(
        std::env::var(SPLIT_MIN_ROWS_ENV)
            .ok()
            .and_then(|value| value.trim().parse::<u64>().ok())
            .unwrap_or(DEFAULT_SPLIT_MIN_ROWS),
    )
}

/// The base each namespace's last split pass kept, so the next split pass
/// over the same pending set takes the one after it: a base that keeps
/// ending without output (a vector index with a single live point, say)
/// never holds back the others.
static LAST_KEPT: LazyLock<Mutex<HashMap<String, String>>> = LazyLock::new(Default::default);

/// Which of `candidates` (keys of the pending bases that would checkpoint,
/// in planning order, at least one) the pass over `paths` builds: the first
/// one after the base the previous split pass kept, cyclically.
pub(crate) fn pick(paths: &NamespacePaths, candidates: &[String]) -> usize {
    let mut last = LAST_KEPT
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    let namespace = paths.namespace().as_str().to_owned();
    let chosen = last
        .get(&namespace)
        .and_then(|kept| candidates.iter().position(|key| key == kept))
        .map_or(0, |previous| (previous + 1) % candidates.len().max(1));
    if let Some(key) = candidates.get(chosen) {
        last.insert(namespace, key.clone());
    }
    chosen
}

//! Process-wide state of search index generations, for `SHOW INDEXES` and
//! `/metrics`.
//!
//! Two things are tracked:
//!
//! - **Base builds in flight**, keyed by the Search-LSM generation they
//!   build. A build registers itself with the indexes it builds and the
//!   number of Nodes rows it will scan, and advances as it scans them; the
//!   registration ends when the build's output is installed, or when the
//!   build fails or its output is discarded, not when the build itself
//!   finishes: uploading and installing a large base takes seconds more,
//!   and an idle stop in that window would throw the upload away. A Building
//!   generation's progress, and a legacy base migration's, is read from here,
//!   and the server lists the builds in flight in its health report so an
//!   idle stop can wait for them. Each build logs its start, every tenth of
//!   its scan and its end at INFO.
//! - **Generation states per published snapshot cell**: how many vector and
//!   full-text indexes each open namespace serves natively (online) and how
//!   many still fall back to a scan (building). The server's snapshot cell
//!   records it on every publish and removes it when the cell drops.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use uuid::Uuid;

use crate::manifest::Manifest;
use crate::search_lsm::{SearchLsmKind, SearchLsmStatus};

/// Share of `populationPercent` the corpus scan accounts for; the rest is
/// the graph or postings build and the install that follow it.
const SCAN_SHARE: f64 = 0.9;

#[derive(Debug)]
struct BuildProgress {
    scanned: AtomicU64,
    total: u64,
    scan_done: AtomicBool,
    /// Index names this build serves, sorted, for logs and the health report.
    indexes: Vec<String>,
    /// Highest tenth of the scan already logged.
    logged_tenths: AtomicU64,
    started: Instant,
}

impl BuildProgress {
    fn percent(&self) -> f64 {
        if self.scan_done.load(Ordering::Relaxed) {
            return SCAN_SHARE * 100.0;
        }
        let scanned = self.scanned.load(Ordering::Relaxed) as f64;
        let total = self.total.max(1) as f64;
        (scanned / total).min(1.0) * SCAN_SHARE * 100.0
    }
}

fn builds() -> &'static Mutex<HashMap<Uuid, Arc<BuildProgress>>> {
    static BUILDS: OnceLock<Mutex<HashMap<Uuid, Arc<BuildProgress>>>> = OnceLock::new();
    BUILDS.get_or_init(Default::default)
}

/// One registered base build. Dropping it ends the registration; the
/// compaction that built it holds it until its install.
#[derive(Debug)]
pub struct BuildGuard {
    generations: Vec<Uuid>,
    progress: Arc<BuildProgress>,
    finished: AtomicBool,
    /// Durable checkpoint jobs of this build ([`crate::search_build`]):
    /// deleted once its output is installed.
    durable_jobs: Mutex<Vec<crate::search_build::DurableJob>>,
    /// The build continued a job an earlier process checkpointed.
    resumed: AtomicBool,
}

impl BuildGuard {
    /// Count `rows` more scanned Nodes rows.
    pub fn scanned(&self, rows: u64) {
        let scanned = self
            .progress
            .scanned
            .fetch_add(rows, Ordering::Relaxed)
            .saturating_add(rows);
        let total = self.progress.total.max(1);
        let tenths = (u128::from(scanned.min(total)) * 10 / u128::from(total)) as u64;
        let logged = self.progress.logged_tenths.load(Ordering::Relaxed);
        if tenths > logged
            && self
                .progress
                .logged_tenths
                .compare_exchange(logged, tenths, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
        {
            tracing::info!(
                indexes = %self.progress.indexes.join(","),
                scanned_rows = scanned,
                total_rows = self.progress.total,
                percent = format_args!("{:.1}", self.progress.percent()),
                elapsed_ms = elapsed_ms(self.progress.started),
                "search index base build progress"
            );
        }
    }

    /// A resumed build starts its progress at the rows its checkpoint had
    /// already scanned, so `SHOW INDEXES` continues instead of resetting.
    pub fn resumed_at(&self, rows: u64) {
        self.progress.scanned.fetch_max(rows, Ordering::Relaxed);
        self.resumed.store(true, Ordering::Relaxed);
    }

    /// Whether the build continued a checkpointed job.
    pub fn resumed(&self) -> bool {
        self.resumed.load(Ordering::Relaxed)
    }

    /// The durable jobs attached so far.
    pub fn durable_jobs(&self) -> Vec<crate::search_build::DurableJob> {
        self.durable_jobs
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .clone()
    }

    /// Record a durable checkpoint job of this build (idempotent per job).
    #[cfg_attr(
        not(any(feature = "vector-index", feature = "text-index")),
        allow(dead_code)
    )]
    pub(crate) fn attach_durable_job(&self, job: crate::search_build::DurableJob) {
        let mut jobs = self
            .durable_jobs
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        if !jobs.iter().any(|known| known.job_id() == job.job_id()) {
            jobs.push(job);
        }
    }

    /// The durable jobs of this build, removed from the registration (the
    /// caller installed the output and deletes them).
    pub(crate) fn take_durable_jobs(&self) -> Vec<crate::search_build::DurableJob> {
        std::mem::take(
            &mut *self
                .durable_jobs
                .lock()
                .unwrap_or_else(|poison| poison.into_inner()),
        )
    }

    /// The corpus scan is over; the build's finishing phase runs next.
    pub fn scan_finished(&self) {
        self.progress.scan_done.store(true, Ordering::Relaxed);
    }

    /// The build produced its output (uploading and installing it are the
    /// caller's next steps, and the build stays in flight through them).
    /// Without this, dropping the guard logs an abandoned build.
    pub fn finished(&self) {
        if !self.finished.swap(true, Ordering::Relaxed) {
            tracing::info!(
                indexes = %self.progress.indexes.join(","),
                scanned_rows = self.progress.scanned.load(Ordering::Relaxed),
                elapsed_ms = elapsed_ms(self.progress.started),
                "search index base build done"
            );
        }
    }
}

fn elapsed_ms(started: Instant) -> u64 {
    u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX)
}

impl Drop for BuildGuard {
    fn drop(&mut self) {
        if !self.finished.load(Ordering::Relaxed) {
            tracing::info!(
                indexes = %self.progress.indexes.join(","),
                scanned_rows = self.progress.scanned.load(Ordering::Relaxed),
                elapsed_ms = elapsed_ms(self.progress.started),
                "search index base build ended without output; it is planned again"
            );
        } else {
            tracing::info!(
                indexes = %self.progress.indexes.join(","),
                elapsed_ms = elapsed_ms(self.progress.started),
                "search index base build no longer in flight (installed or discarded)"
            );
        }
        let mut map = builds().lock().unwrap_or_else(|poison| poison.into_inner());
        for generation in &self.generations {
            if map
                .get(generation)
                .is_some_and(|progress| Arc::ptr_eq(progress, &self.progress))
            {
                map.remove(generation);
            }
        }
    }
}

/// Register a base build of `generations` (each with its index name) that
/// will scan `total_rows` Nodes rows, and log its start.
pub fn begin_build(
    generations: impl IntoIterator<Item = (Uuid, String)>,
    total_rows: u64,
) -> BuildGuard {
    let (generations, mut indexes): (Vec<Uuid>, Vec<String>) = generations.into_iter().unzip();
    indexes.sort();
    indexes.dedup();
    tracing::info!(
        indexes = %indexes.join(","),
        total_rows,
        "search index base build started"
    );
    let progress = Arc::new(BuildProgress {
        scanned: AtomicU64::new(0),
        total: total_rows,
        scan_done: AtomicBool::new(false),
        indexes,
        logged_tenths: AtomicU64::new(0),
        started: Instant::now(),
    });
    let mut map = builds().lock().unwrap_or_else(|poison| poison.into_inner());
    for generation in &generations {
        map.insert(*generation, Arc::clone(&progress));
    }
    BuildGuard {
        generations,
        progress,
        finished: AtomicBool::new(false),
        durable_jobs: Mutex::new(Vec::new()),
        resumed: AtomicBool::new(false),
    }
}

/// Percent complete (0..100) of the base build running for `generation`, or
/// `None` when no build of it is in flight in this process.
pub fn build_percent(generation: Uuid) -> Option<f64> {
    let map = builds().lock().unwrap_or_else(|poison| poison.into_inner());
    map.get(&generation).map(|progress| progress.percent())
}

/// One search index base build running in this process.
#[derive(Clone, Debug, PartialEq)]
pub struct BuildInFlight {
    /// Names of the vector and full-text indexes the build serves, sorted.
    pub indexes: Vec<String>,
    /// Percent complete, 0..100.
    pub percent: f64,
    pub elapsed_ms: u64,
}

/// Every search index base build running in this process (activations of
/// Building indexes, legacy base migrations and other base rebuilds), oldest
/// first.
pub fn builds_in_flight_detail() -> Vec<BuildInFlight> {
    let map = builds().lock().unwrap_or_else(|poison| poison.into_inner());
    let mut distinct = map.values().cloned().collect::<Vec<_>>();
    distinct.sort_by_key(|progress| Arc::as_ptr(progress) as usize);
    distinct.dedup_by(|left, right| Arc::ptr_eq(left, right));
    distinct.sort_by_key(|progress| progress.started);
    distinct
        .into_iter()
        .map(|progress| BuildInFlight {
            indexes: progress.indexes.clone(),
            percent: (progress.percent() * 10.0).round() / 10.0,
            elapsed_ms: elapsed_ms(progress.started),
        })
        .collect()
}

/// Number of base builds in flight in this process.
pub fn builds_in_flight() -> usize {
    let map = builds().lock().unwrap_or_else(|poison| poison.into_inner());
    let mut distinct = map.values().map(Arc::as_ptr).collect::<Vec<_>>();
    distinct.sort_unstable();
    distinct.dedup();
    distinct.len()
}

/// Serving state of one vector or full-text index.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IndexState {
    /// The index answers searches natively.
    Online,
    /// The index is created but a search falls back to a scan until its
    /// generation activates.
    Building,
}

impl IndexState {
    pub fn as_str(self) -> &'static str {
        match self {
            IndexState::Online => "ONLINE",
            IndexState::Building => "BUILDING",
        }
    }
}

/// The serving state of index `name` of `kind` in `manifest`, from the same
/// read plan the search route uses, and its percent complete: 100 when
/// online, otherwise the in-flight build's progress (0 when none runs yet).
pub fn index_state(manifest: &Manifest, kind: SearchLsmKind, name: &str) -> (IndexState, f64) {
    let status = index_status(manifest, kind, name);
    (status.state, status.percent)
}

/// What `SHOW INDEXES` reports for one vector or full-text index.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IndexStatus {
    pub state: IndexState,
    /// `populationPercent`: 100 when online, otherwise the in-flight
    /// activation's progress (0 until it starts).
    pub percent: f64,
    /// `migrationPercent`: `Some` while an online index has a background base
    /// rebuild pending — a base in a legacy format to replace (a full-text
    /// base built before FT4), or a native filter to add after a property
    /// index or constraint DDL on its label: the rebuild's progress, 0 until
    /// it starts. The index serves natively meanwhile. `None` when no
    /// rebuild is due.
    pub migration_percent: Option<f64>,
}

/// [`index_state`] plus the pending base rebuild indicator.
pub fn index_status(manifest: &Manifest, kind: SearchLsmKind, name: &str) -> IndexStatus {
    use crate::search_lsm::{base_rebuild_pending, select_search_read_plan, SearchReadPlan};
    let state = manifest
        .search_lsm
        .iter()
        .find(|state| state.kind == kind && state.index_name == name);
    let progress = state.and_then(|state| build_percent(state.generation_id));
    match select_search_read_plan(manifest, kind, name) {
        SearchReadPlan::FlatFallback(_) => IndexStatus {
            state: IndexState::Building,
            percent: progress.unwrap_or(0.0),
            migration_percent: None,
        },
        _ => IndexStatus {
            state: IndexState::Online,
            percent: 100.0,
            migration_percent: state
                .filter(|state| base_rebuild_pending(manifest, state))
                .map(|_| progress.unwrap_or(0.0)),
        },
    }
}

/// Counts of indexes by kind and state in one namespace.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IndexStateCounts {
    pub vector_online: u64,
    pub vector_building: u64,
    pub text_online: u64,
    pub text_building: u64,
}

impl IndexStateCounts {
    /// Cheap per-publish classification: a generation that is Active serves
    /// natively; one that is Building, or an index without a generation, does
    /// not. (`SHOW INDEXES` applies the full read plan.)
    pub fn of(manifest: &Manifest) -> Self {
        let active = |kind: SearchLsmKind, name: &str| {
            manifest.search_lsm.iter().any(|state| {
                state.kind == kind
                    && state.index_name == name
                    && state.status == SearchLsmStatus::Active
            })
        };
        let mut counts = Self::default();
        for descriptor in &manifest.vector_indexes {
            if active(SearchLsmKind::Vector, &descriptor.name) {
                counts.vector_online += 1;
            } else {
                counts.vector_building += 1;
            }
        }
        for descriptor in &manifest.text_indexes {
            if active(SearchLsmKind::Text, &descriptor.name) {
                counts.text_online += 1;
            } else {
                counts.text_building += 1;
            }
        }
        counts
    }

    fn add(&mut self, other: &Self) {
        self.vector_online += other.vector_online;
        self.vector_building += other.vector_building;
        self.text_online += other.text_online;
        self.text_building += other.text_building;
    }
}

fn cells() -> &'static Mutex<HashMap<u64, IndexStateCounts>> {
    static CELLS: OnceLock<Mutex<HashMap<u64, IndexStateCounts>>> = OnceLock::new();
    CELLS.get_or_init(Default::default)
}

/// A process-unique id for a snapshot cell.
pub(crate) fn next_cell_id() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

pub(crate) fn record_cell(cell: u64, manifest: &Manifest) {
    let counts = IndexStateCounts::of(manifest);
    let mut map = cells().lock().unwrap_or_else(|poison| poison.into_inner());
    if counts == IndexStateCounts::default() {
        map.remove(&cell);
    } else {
        map.insert(cell, counts);
    }
}

pub(crate) fn forget_cell(cell: u64) {
    cells()
        .lock()
        .unwrap_or_else(|poison| poison.into_inner())
        .remove(&cell);
}

/// Index state counts summed over every open namespace in this process.
pub fn index_state_counts() -> IndexStateCounts {
    let map = cells().lock().unwrap_or_else(|poison| poison.into_inner());
    let mut total = IndexStateCounts::default();
    for counts in map.values() {
        total.add(counts);
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_build_reports_progress_until_it_drops() {
        let generation = Uuid::now_v7();
        assert_eq!(build_percent(generation), None);
        let guard = begin_build([(generation, "doc_ft".to_string())], 200);
        assert_eq!(build_percent(generation), Some(0.0));
        assert!(builds_in_flight_detail()
            .iter()
            .any(|build| build.indexes == ["doc_ft"] && build.percent == 0.0));
        guard.scanned(100);
        let half = build_percent(generation).unwrap();
        assert!((half - 45.0).abs() < 1e-9, "{half}");
        guard.scanned(1_000);
        assert_eq!(build_percent(generation), Some(90.0));
        guard.scan_finished();
        assert_eq!(build_percent(generation), Some(90.0));
        assert!(builds_in_flight() >= 1);
        guard.finished();
        drop(guard);
        assert_eq!(build_percent(generation), None);
        assert!(!builds_in_flight_detail()
            .iter()
            .any(|build| build.indexes == ["doc_ft"]));
    }
}

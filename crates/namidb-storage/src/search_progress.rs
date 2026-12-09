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
use std::time::{Duration, Instant};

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
    /// 3.8 W1: the phase running now and when it started, and the time of
    /// every ended phase and accumulated part (fetch, checkpoint), in order.
    phase: Mutex<(&'static str, Instant)>,
    timings: Mutex<Vec<(&'static str, Duration)>>,
}

impl BuildProgress {
    fn add_timing(&self, part: &'static str, elapsed: Duration) {
        let mut timings = self
            .timings
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        match timings.iter_mut().find(|(name, _)| *name == part) {
            Some((_, total)) => *total += elapsed,
            None => timings.push((part, elapsed)),
        }
    }

    /// End the running phase (logged at INFO) and start `next`.
    fn mark_phase(&self, next: &'static str) {
        let (ended, since) = {
            let mut phase = self
                .phase
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            std::mem::replace(&mut *phase, (next, Instant::now()))
        };
        let elapsed = since.elapsed();
        self.add_timing(ended, elapsed);
        tracing::info!(
            indexes = %self.indexes.join(","),
            phase = ended,
            phase_ms = u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX),
            next,
            "search index base build phase"
        );
    }

    fn timing_summary(&self) -> String {
        use std::fmt::Write as _;
        let timings = self
            .timings
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let mut out = String::new();
        for (name, elapsed) in timings.iter() {
            if !out.is_empty() {
                out.push(' ');
            }
            let _ = write!(out, "{name}={}ms", elapsed.as_millis());
        }
        out
    }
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
        if !self.progress.scan_done.swap(true, Ordering::Relaxed) {
            self.progress.mark_phase("finish");
        }
    }

    /// 3.8 W1: the base gate (one base build per process) was passed: the
    /// scan (or segment merge) starts.
    pub fn gate_passed(&self) {
        self.progress.mark_phase("scan");
    }

    /// 3.8 W1: add `elapsed` to an accumulated part of the build (`fetch`:
    /// input GETs, overlapped with the scan; `checkpoint`: durable
    /// checkpoints, inside the scan), logged with the build's summary.
    pub fn add_time(&self, part: &'static str, elapsed: Duration) {
        self.progress.add_timing(part, elapsed);
    }

    /// The build produced its output (uploading and installing it are the
    /// caller's next steps, and the build stays in flight through them).
    /// Without this, dropping the guard logs an abandoned build.
    pub fn finished(&self) {
        if !self.finished.swap(true, Ordering::Relaxed) {
            self.progress.mark_phase("upload_install");
            tracing::info!(
                indexes = %self.progress.indexes.join(","),
                scanned_rows = self.progress.scanned.load(Ordering::Relaxed),
                elapsed_ms = elapsed_ms(self.progress.started),
                phases = %self.progress.timing_summary(),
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
            let upload_install_ms = self
                .progress
                .phase
                .lock()
                .map_or(0, |phase| elapsed_ms(phase.1));
            tracing::info!(
                indexes = %self.progress.indexes.join(","),
                elapsed_ms = elapsed_ms(self.progress.started),
                upload_install_ms,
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
    // 3.8 W1: the wait from the index's DDL to its first base build.
    let ddl_delay = indexes
        .iter()
        .filter_map(|name| take_index_created(name))
        .max();
    if let Some(delay) = ddl_delay {
        crate::op_timing::search_build_start_delay().observe(delay);
    }
    tracing::info!(
        indexes = %indexes.join(","),
        total_rows,
        ddl_to_start_ms = ddl_delay.map(|delay| u64::try_from(delay.as_millis()).unwrap_or(u64::MAX)),
        "search index base build started"
    );
    let progress = Arc::new(BuildProgress {
        scanned: AtomicU64::new(0),
        total: total_rows,
        scan_done: AtomicBool::new(false),
        indexes,
        logged_tenths: AtomicU64::new(0),
        started: Instant::now(),
        phase: Mutex::new(("gate_wait", Instant::now())),
        timings: Mutex::new(Vec::new()),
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

/// Index DDLs whose first base build has not started yet in this process:
/// index name to the DDL instants (oldest first). Index names are unique per
/// namespace, not per process, so with several namespaces the oldest DDL of
/// that name is matched: a diagnostic, not an exact attribution.
fn created_indexes() -> &'static Mutex<HashMap<String, Vec<Instant>>> {
    static CREATED: OnceLock<Mutex<HashMap<String, Vec<Instant>>>> = OnceLock::new();
    CREATED.get_or_init(Default::default)
}

/// Entries kept at most (a namespace dropped before its first build leaves
/// its DDL behind; the oldest go first).
const MAX_CREATED_INDEXES: usize = 1024;

/// 3.8 W1: a `CREATE FULLTEXT INDEX` / `CREATE VECTOR INDEX` named `name`
/// committed now; its first base build reports the wait
/// (`namidb_search_build_start_delay_seconds`).
pub fn note_index_created(name: &str) {
    let mut map = created_indexes()
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    if map.values().map(Vec::len).sum::<usize>() >= MAX_CREATED_INDEXES {
        if let Some(oldest) = map
            .iter()
            .filter_map(|(name, at)| at.first().map(|first| (name.clone(), *first)))
            .min_by_key(|(_, first)| *first)
            .map(|(name, _)| name)
        {
            if let Some(at) = map.get_mut(&oldest) {
                at.remove(0);
                if at.is_empty() {
                    map.remove(&oldest);
                }
            }
        }
    }
    map.entry(name.to_string())
        .or_default()
        .push(Instant::now());
}

/// The time since the oldest unmatched DDL of `name`, consuming it.
fn take_index_created(name: &str) -> Option<Duration> {
    let mut map = created_indexes()
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    let at = map.get_mut(name)?;
    let first = at.remove(0);
    if at.is_empty() {
        map.remove(name);
    }
    Some(first.elapsed())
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

    #[test]
    fn a_build_times_its_phases_and_its_wait_since_the_ddl() {
        let name = format!("w1_phases_{}", Uuid::now_v7().simple());
        let delays = crate::op_timing::search_build_start_delay().count();
        note_index_created(&name);
        std::thread::sleep(Duration::from_millis(5));
        let guard = begin_build([(Uuid::now_v7(), name.clone())], 10);
        // The DDL was matched once and is gone.
        assert!(crate::op_timing::search_build_start_delay().count() > delays);
        assert!(take_index_created(&name).is_none());
        guard.gate_passed();
        guard.add_time("fetch", Duration::from_millis(3));
        guard.add_time("fetch", Duration::from_millis(4));
        guard.scan_finished();
        guard.scan_finished(); // idempotent: one `finish` phase
        guard.finished();
        let summary = guard.progress.timing_summary();
        let names: Vec<&str> = summary
            .split(' ')
            .map(|part| part.split('=').next().unwrap())
            .collect();
        // In the order they were recorded: `fetch` is a part of the scan,
        // summed while it runs, and the scan phase ends after it.
        assert_eq!(names, ["gate_wait", "fetch", "scan", "finish"], "{summary}");
        assert!(summary.contains("fetch=7ms"), "{summary}");
    }

    #[test]
    fn created_index_memory_is_bounded() {
        for i in 0..(MAX_CREATED_INDEXES + 10) {
            note_index_created(&format!("w1_bound_{i}"));
        }
        let total: usize = created_indexes()
            .lock()
            .unwrap()
            .values()
            .map(Vec::len)
            .sum();
        assert!(total <= MAX_CREATED_INDEXES);
    }
}

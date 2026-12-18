//! Multi-tenant namespace registry.
//!
//! The storage layer already supports multiple namespaces over a single
//! `Arc<dyn ObjectStore>`. This registry extends that support to the HTTP
//! server, allowing a single process to serve N namespaces with in-process
//! routing instead of requiring N OS processes.
//!
//! Each namespace has its own `WriterSession` (single-writer-per-namespace
//! is preserved) and its own maintenance tasks (flush, compaction, orphan
//! sweep). The registry lazily creates sessions on first access and evicts
//! idle namespaces under a cap.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::http::StatusCode;
use axum::response::Response;
use axum::{response::IntoResponse, Json};
use namidb_core::NamespaceId;
use namidb_query::StatsCatalog;
use namidb_storage::ingest::OpenBootstrap;
use namidb_storage::{Manifest, ManifestStore, NamespacePaths, SnapshotCell, WriterSession};
use object_store::ObjectStore;
use tokio::sync::{watch, Mutex, OnceCell, RwLock};
use tokio::task::JoinHandle;
use tracing::{error, info, warn};

use crate::maintenance::{request_compaction, CompactionScheduler};
use crate::metrics::{CompactionTrigger, Metrics, WriterLockKind};
use crate::recovery::{self, WriterHealth};

/// `(manifest_version, catalog)` memoised behind a mutex and shared across
/// cloned [`NamespaceState`]s. `None` until the first read query builds it.
type CatalogCache = Arc<std::sync::Mutex<Option<(u64, Arc<StatsCatalog>)>>>;

/// One namespace's place in the registry. The first request for the
/// namespace initializes it; concurrent requests for the same namespace wait
/// on the cell instead of on the registry map.
type Slot = Arc<OnceCell<Arc<NamespaceState>>>;

/// Per-namespace background-maintenance configuration. Mirrors the
/// single-tenant `Config` fields that drive flush/compaction/orphan-sweep,
/// so a multi-tenant namespace gets the same durability guarantees as a
/// single-tenant process. Zero intervals disable the corresponding task.
#[derive(Clone, Copy)]
pub struct MaintenanceConfig {
    pub flush_interval: Duration,
    pub compaction_interval: Duration,
    pub sweep_min_age: Duration,
    /// See `Config::sweep_superseded_min_age`.
    pub sweep_superseded_min_age: Duration,
    pub sweep_delete: bool,
    /// Restore point window kept by each open namespace's maintenance loop
    /// (see `Config::restore_point_retention`). Zero turns it off.
    pub restore_point_retention: Duration,
    /// L0-count high-water mark per bucket that triggers a reactive
    /// compaction on flush. `0` disables it.
    pub compaction_l0_trigger: usize,
    /// RFC-034 group-commit coalescing window per namespace. Zero (the
    /// default) keeps inline per-request commits.
    pub group_commit_window: Duration,
    /// What a fenced namespace writer does. See [`recovery::FencePolicy`].
    pub fence_policy: recovery::FencePolicy,
    /// Concurrent reads one namespace may run, inside the process-wide
    /// read gate. `0` (the default) means no per-namespace cap.
    pub max_concurrent_queries_per_namespace: usize,
}

impl Default for MaintenanceConfig {
    fn default() -> Self {
        Self {
            flush_interval: Duration::ZERO,
            compaction_interval: Duration::ZERO,
            sweep_min_age: Duration::ZERO,
            sweep_superseded_min_age: Duration::ZERO,
            sweep_delete: false,
            restore_point_retention: Duration::ZERO,
            compaction_l0_trigger: 0,
            group_commit_window: Duration::ZERO,
            fence_policy: recovery::FencePolicy::Steal,
            max_concurrent_queries_per_namespace: 0,
        }
    }
}

/// In-process registry of namespace sessions.
///
/// One instance lives at server top-level; all handlers reach it via
/// `State<NamespaceRegistry>`. A `get_or_open` call lazily creates a
/// `NamespaceState` with its own `WriterSession` (storage already supports
/// N over one store), returning a handle that keeps the session alive.
pub struct NamespaceRegistry {
    /// Shared object store (all namespaces multiplex this one store).
    store: Arc<dyn ObjectStore>,
    /// Root prefix for all namespaces (e.g. "tenants" or "" for flat layout).
    root: String,
    /// Active namespace sessions, keyed by namespace string. A slot that is
    /// not initialized yet is an open in progress (or one whose opener was
    /// cancelled); it counts against the cap.
    sessions: RwLock<HashMap<String, Slot>>,
    /// Evicted incarnations that are not quiesced yet. A reopen of the same
    /// namespace drains its previous incarnation before claiming the epoch.
    draining: std::sync::Mutex<HashMap<String, Arc<NamespaceState>>>,
    /// Namespaces an admin restore is copying into. While a name is here no
    /// slot can be inserted for it, so nothing opens (and bootstraps) the
    /// namespace under the copy. Entries are owned by [`RestoreGuard`]s;
    /// checked and inserted under the `sessions` write lock.
    restoring: Arc<std::sync::Mutex<HashSet<String>>>,
    /// Maximum number of concurrent namespaces. `0` means unlimited (no cap,
    /// no eviction). Otherwise, when the cap is reached, idle sessions are
    /// evicted oldest-first.
    max_namespaces: usize,
    /// Idle eviction timeout: a namespace unused for this long is evicted
    /// (subject to the cap; eviction only happens when at capacity).
    idle_timeout: Duration,
    /// Monotonic anchor (registry construction). `last_access` stores
    /// `anchor.elapsed().as_secs()` so idle duration is
    /// `now_secs - last_secs` — a plain arithmetic diff, not the
    /// `Instant::now().elapsed()` near-zero value that previously broke
    /// eviction entirely.
    anchor: Instant,
    /// Process-wide metrics (flush, compaction, orphan-sweep increments).
    /// Held for the per-namespace maintenance tasks to increment; retained on
    /// the struct even when a build configuration doesn't read it directly.
    #[allow(dead_code)]
    metrics: Arc<Metrics>,
    /// Per-namespace background-maintenance schedule (flush/compaction/sweep).
    /// Without this, a multi-tenant namespace never flushed or compacted — a
    /// durability and read-amplification gap vs the single-tenant path.
    maintenance: MaintenanceConfig,
    /// The memtable size past which foreground writes wait for a flush
    /// (`crate::memtable_hard_bytes`; `0` = no bound), set by the shared
    /// state that serves this registry. The flush loop flushes under the
    /// writer lock after repeated superseded attempts only once writes are
    /// held back anyway (`crate::flush_under_lock`).
    memtable_hard_bytes: std::sync::atomic::AtomicUsize,
    /// 3.6 c-replica: `Some` on a read replica (`--role replica`): every
    /// namespace opens as a follower, never claimed and never created.
    replica: Option<Arc<crate::replica::ReplicaSettings>>,
    /// Deletion guards and clock for this registry's sweeps when a test sets
    /// them ([`Self::with_sweep_guards`]); `None` uses the process's.
    sweep_override: Option<(
        crate::maintenance::SweepGuards,
        crate::maintenance::LocalClock,
    )>,
}

impl NamespaceRegistry {
    /// Run this registry's sweeps with `guards` and the host clock `clock`
    /// instead of the process's (builder style, tests).
    #[cfg(test)]
    pub(crate) fn with_sweep_guards(
        mut self,
        guards: crate::maintenance::SweepGuards,
        clock: crate::maintenance::LocalClock,
    ) -> Self {
        self.sweep_override = Some((guards, clock));
        self
    }

    /// 3.6 c-replica: serve every namespace as a read replica (builder
    /// style). The registry's store should be the replica's read-only store
    /// (see [`namidb_storage::replica_store`]).
    pub fn with_replica(mut self, settings: Arc<crate::replica::ReplicaSettings>) -> Self {
        self.replica = Some(settings);
        self
    }

    /// The replica settings on a read replica; `None` on a primary.
    pub(crate) fn replica_settings(&self) -> Option<&Arc<crate::replica::ReplicaSettings>> {
        self.replica.as_ref()
    }

    /// Create a new registry with the given store, root prefix, limits, and
    /// per-namespace maintenance schedule.
    pub fn new(
        store: Arc<dyn ObjectStore>,
        root: String,
        max_namespaces: usize,
        idle_timeout: Duration,
        metrics: Arc<Metrics>,
        maintenance: MaintenanceConfig,
    ) -> Self {
        Self {
            store,
            root,
            sessions: RwLock::new(HashMap::new()),
            draining: std::sync::Mutex::new(HashMap::new()),
            restoring: Arc::new(std::sync::Mutex::new(HashSet::new())),
            max_namespaces,
            idle_timeout,
            anchor: Instant::now(),
            metrics,
            maintenance,
            memtable_hard_bytes: std::sync::atomic::AtomicUsize::new(0),
            replica: None,
            sweep_override: None,
        }
    }

    /// Seconds elapsed since the registry's anchor — the clock `last_access`
    /// is measured in. Cheap, monotonic, and yields a correct idle diff.
    fn now_secs(&self) -> u64 {
        self.anchor.elapsed().as_secs()
    }

    /// `true` if the cap is configured and reached.
    fn at_capacity(&self, len: usize) -> bool {
        self.max_namespaces != 0 && len >= self.max_namespaces
    }

    /// The sweep settings every namespace's maintenance loop (and the admin
    /// sweep) runs with.
    /// Record the memtable hard bound the shared state enforces on writes.
    pub(crate) fn set_memtable_hard_bytes(&self, bytes: usize) {
        self.memtable_hard_bytes
            .store(bytes, std::sync::atomic::Ordering::Relaxed);
    }

    /// The background-maintenance settings every namespace opens with.
    pub(crate) fn maintenance(&self) -> MaintenanceConfig {
        self.maintenance
    }

    pub(crate) fn sweep_settings(&self) -> crate::maintenance::SweepSettings {
        let (guards, clock) = self
            .sweep_override
            .unwrap_or_else(|| (crate::maintenance::sweep_guards(), Default::default()));
        crate::maintenance::SweepSettings {
            min_age: self.maintenance.sweep_min_age,
            superseded_min_age: self.maintenance.sweep_superseded_min_age,
            delete: self.maintenance.sweep_delete,
            restore_point_retention: self.maintenance.restore_point_retention,
            interval: self.maintenance.compaction_interval,
            guards,
            clock,
        }
    }

    /// The shared store handle plus this namespace's paths, for a
    /// point-in-time backup of COMMITTED state. Deliberately does NOT open
    /// the namespace: the copy reads the durable manifest closure directly,
    /// so a cold namespace stays cold.
    pub(crate) fn backup_source(
        &self,
        namespace: &str,
    ) -> Result<(Arc<dyn ObjectStore>, NamespacePaths), RegistryError> {
        let ns_id = NamespaceId::new(namespace)
            .map_err(|e| RegistryError::InvalidNamespace(e.to_string()))?;
        Ok((
            self.store.clone(),
            NamespacePaths::new(self.root.clone(), ns_id),
        ))
    }

    /// Reserve `namespace` as the target of an admin restore. Refuses while
    /// the namespace is open, being opened, draining a previous incarnation,
    /// or already being restored: there is no fencing against a live writer,
    /// so a restore only ever copies into a namespace nothing holds. The
    /// returned guard keeps every open of the namespace failing with
    /// [`RegistryError::Unavailable`] until it is dropped.
    ///
    /// The destination's durable state is not checked here: the copy itself
    /// refuses a destination that already has a manifest pointer.
    pub(crate) async fn begin_restore(
        &self,
        namespace: &str,
    ) -> Result<RestoreGuard, RestoreRefusal> {
        let ns_id = NamespaceId::new(namespace)
            .map_err(|e| RestoreRefusal::InvalidNamespace(e.to_string()))?;
        // The write lock orders this against `insert_slot`, which checks
        // `restoring` under the same lock.
        let mut sessions = self.sessions.write().await;
        // A slot whose opener was cancelled holds no state and nobody waits
        // on it (the map has the only reference); it must not block a restore
        // forever when the registry has no cap to evict it.
        if sessions
            .get(namespace)
            .is_some_and(|slot| !slot.initialized() && Arc::strong_count(slot) == 1)
        {
            sessions.remove(namespace);
        }
        let draining = self
            .draining
            .lock()
            .expect("draining map poisoned")
            .contains_key(namespace);
        if sessions.contains_key(namespace) || draining {
            return Err(RestoreRefusal::InUse(format!(
                "namespace `{namespace}` is open on this server; restore only targets a \
                 namespace that does not exist yet"
            )));
        }
        let mut restoring = self.restoring.lock().expect("restoring set poisoned");
        if !restoring.insert(namespace.to_string()) {
            return Err(RestoreRefusal::InUse(format!(
                "namespace `{namespace}` is already being restored"
            )));
        }
        drop(restoring);
        drop(sessions);
        Ok(RestoreGuard {
            restoring: Arc::clone(&self.restoring),
            namespace: namespace.to_string(),
            store: self.store.clone(),
            paths: NamespacePaths::new(self.root.clone(), ns_id),
        })
    }

    /// Return an already-open namespace without recovering or allocating a
    /// new writer. Used by pressure-relief operations at the hard RSS limit:
    /// flushing a live memtable can free memory, while opening a cold
    /// namespace cannot and may make the pressure episode worse.
    pub async fn get_if_open(&self, namespace: &str) -> Option<Arc<NamespaceState>> {
        let state = self
            .sessions
            .read()
            .await
            .get(namespace)
            .and_then(|slot| slot.get().cloned())
            .filter(|state| !state.is_retired());
        if let Some(state) = &state {
            state
                .last_access
                .store(self.now_secs(), std::sync::atomic::Ordering::Relaxed);
        }
        state
    }

    /// The registry's namespace limit (0 = unlimited).
    pub fn max_namespaces(&self) -> usize {
        self.max_namespaces
    }

    /// Open `namespace` only when it already holds a manifest: unlike
    /// [`Self::get_or_open`], an unknown name is never bootstrapped.
    /// `Ok(None)` when there is nothing to open, in which case nothing was
    /// written and no slot is left behind. The open's own first read is the
    /// existence check (3.5 listed the whole manifest directory first).
    pub async fn open_existing(
        &self,
        namespace: &str,
    ) -> Result<Option<Arc<NamespaceState>>, RegistryError> {
        NamespaceId::new(namespace).map_err(|e| RegistryError::InvalidNamespace(e.to_string()))?;
        match self.get_or_open_with(namespace, OpenBootstrap::Never).await {
            Ok(state) => Ok(Some(state)),
            Err(OpenFailure::Absent) => Ok(None),
            Err(OpenFailure::Registry(error)) => Err(error),
        }
    }

    /// Get or create a `NamespaceState` for `namespace`. Returns an error
    /// if the namespace ID is invalid.
    ///
    /// The map lock is only held to find or insert the namespace's slot.
    /// The open itself (pointer resolve, segment listing, WAL replay) runs
    /// on the slot, so a slow cold open only makes requests for that same
    /// namespace wait, never the other tenants.
    pub async fn get_or_open(&self, namespace: &str) -> Result<Arc<NamespaceState>, RegistryError> {
        self.get_or_open_with(namespace, OpenBootstrap::Create)
            .await
            .map_err(|failure| match failure {
                OpenFailure::Registry(error) => error,
                OpenFailure::Absent => {
                    RegistryError::OpenFailed("a bootstrapping open found no namespace".into())
                }
            })
    }

    async fn get_or_open_with(
        &self,
        namespace: &str,
        bootstrap: OpenBootstrap,
    ) -> Result<Arc<NamespaceState>, OpenFailure> {
        let now = self.now_secs();
        let existing = self.sessions.read().await.get(namespace).cloned();
        let slot = match existing {
            // A state that is retired while still in the map gave up its
            // deferred writer claim (eviction removes its victims first):
            // replace it with a fresh open.
            Some(slot) if slot.get().is_some_and(|state| state.is_retired()) => {
                self.forget_retired_slot(namespace, &slot).await;
                drop(slot);
                self.insert_slot(namespace).await?
            }
            Some(slot) => slot,
            None => self.insert_slot(namespace).await?,
        };
        let state = match slot
            .get_or_try_init(|| self.open_namespace(namespace, now, bootstrap))
            .await
        {
            Ok(state) => Arc::clone(state),
            Err(OpenFailure::Absent) => {
                drop(slot);
                self.forget_unopened_slot(namespace).await;
                return Err(OpenFailure::Absent);
            }
            Err(other) => return Err(other),
        };
        state
            .last_access
            .store(now, std::sync::atomic::Ordering::Relaxed);
        Ok(state)
    }

    /// Remove `slot` from the map if it is still `namespace`'s slot.
    async fn forget_retired_slot(&self, namespace: &str, slot: &Slot) {
        let mut sessions = self.sessions.write().await;
        if sessions
            .get(namespace)
            .is_some_and(|current| Arc::ptr_eq(current, slot))
        {
            sessions.remove(namespace);
        }
    }

    /// Remove `namespace`'s slot when it holds no state and nobody else holds
    /// it (an open that found nothing). A slot another caller is still
    /// opening stays.
    async fn forget_unopened_slot(&self, namespace: &str) {
        let mut sessions = self.sessions.write().await;
        if sessions
            .get(namespace)
            .is_some_and(|slot| !slot.initialized() && Arc::strong_count(slot) == 1)
        {
            sessions.remove(namespace);
        }
    }

    /// Insert an empty slot for `namespace`, evicting idle namespaces first
    /// when the registry is at capacity. Victims leave the map before the
    /// new slot goes in, and are quiesced after the map lock is released.
    async fn insert_slot(&self, namespace: &str) -> Result<Slot, RegistryError> {
        NamespaceId::new(namespace).map_err(|e| RegistryError::InvalidNamespace(e.to_string()))?;
        let mut victims = Vec::new();
        let inserted = {
            let mut sessions = self.sessions.write().await;
            match sessions.get(namespace) {
                Some(slot) => Ok(Arc::clone(slot)),
                // An admin restore is copying into this namespace; opening it
                // now would bootstrap an empty manifest under the copy.
                None if self
                    .restoring
                    .lock()
                    .expect("restoring set poisoned")
                    .contains(namespace) =>
                {
                    Err(RegistryError::Unavailable(format!(
                        "namespace `{namespace}` is being restored; retry when the restore \
                         finishes"
                    )))
                }
                None => {
                    let mut inserted = Ok(());
                    // Evict if at capacity (0 = unlimited, never evicts).
                    while self.at_capacity(sessions.len()) {
                        let Some(to_evict) = self.find_idle_oldest(&sessions) else {
                            inserted = Err(RegistryError::AtCapacity);
                            break;
                        };
                        let slot = sessions.remove(&to_evict).expect("victim is in the map");
                        // A slot whose opener was cancelled holds no state.
                        let Some(evicted) = slot.get() else {
                            continue;
                        };
                        tracing::info!("evicting idle namespace: {}", to_evict);
                        // Close this incarnation to new foreground writes
                        // BEFORE it leaves the map. Requests that already
                        // cloned the Arc may still be queued on `writer`;
                        // every multi-tenant write path re-validates this
                        // flag after it acquires that mutex.
                        evicted.mark_retired();
                        // Until it is quiesced, a reopen of the same
                        // namespace must wait for it (see `open_namespace`).
                        self.draining
                            .lock()
                            .expect("draining map poisoned")
                            .insert(to_evict, Arc::clone(evicted));
                        victims.push(Arc::clone(evicted));
                    }
                    inserted.map(|()| {
                        let slot = Slot::default();
                        sessions.insert(namespace.to_string(), Arc::clone(&slot));
                        slot
                    })
                }
            }
        };
        for evicted in victims {
            self.drain(&evicted).await;
        }
        inserted
    }

    /// Quiesce an evicted incarnation and forget it. Run by the evictor and
    /// by a replacement opener of the same namespace, whichever comes first;
    /// the other waits for it.
    async fn drain(&self, evicted: &Arc<NamespaceState>) {
        evicted.quiesce(&self.root).await;
        let mut draining = self.draining.lock().expect("draining map poisoned");
        if draining
            .get(&evicted.namespace)
            .is_some_and(|d| Arc::ptr_eq(d, evicted))
        {
            draining.remove(&evicted.namespace);
        }
    }

    /// Open the writer for `namespace` and start its maintenance. Runs once
    /// per slot, outside the map lock.
    async fn open_namespace(
        &self,
        namespace: &str,
        now: u64,
        bootstrap: OpenBootstrap,
    ) -> Result<Arc<NamespaceState>, OpenFailure> {
        // A previous incarnation evicted moments ago may still be draining.
        // Its stale tasks must never recover after the new writer opens:
        // doing so would bump the epoch again and fence the replacement.
        let previous = self
            .draining
            .lock()
            .expect("draining map poisoned")
            .get(namespace)
            .cloned();
        if let Some(previous) = previous {
            self.drain(&previous).await;
        }

        let ns_id = NamespaceId::new(namespace)
            .map_err(|e| RegistryError::InvalidNamespace(e.to_string()))?;
        let paths = NamespacePaths::new(&self.root, ns_id);

        // 3.6 c-replica: a replica follows the namespace instead.
        if let Some(settings) = &self.replica {
            return self
                .open_replica_namespace(namespace, now, bootstrap, paths, Arc::clone(settings))
                .await;
        }

        let opened = if deferred_claim_enabled() {
            // Serve reads from the loaded manifest at once; the writer claim
            // runs in the background below, ahead of every write.
            WriterSession::open_prepared(
                self.store.clone(),
                paths.clone(),
                namidb_storage::SessionCaches::shared(),
                namidb_storage::format::FormatUpgrade::Allow,
                bootstrap,
            )
            .await
        } else {
            match bootstrap {
                OpenBootstrap::Create => WriterSession::open(self.store.clone(), paths.clone())
                    .await
                    .map(Some),
                OpenBootstrap::Never => {
                    WriterSession::open_if_exists(
                        self.store.clone(),
                        paths.clone(),
                        namidb_storage::SessionCaches::shared(),
                    )
                    .await
                }
            }
        };
        let writer = opened
            .map_err(|e| match e {
                // A momentarily-stale pointer resolution is retryable (503),
                // not a server bug (500). Classify it before flattening the
                // rest of the typed storage errors into OpenFailed.
                namidb_storage::Error::PointerResolveStale => {
                    RegistryError::Unavailable(e.to_string())
                }
                // Data from a newer release: nothing is wrong with this
                // server, it is too old for the namespace (409).
                namidb_storage::Error::NewerStorageFormat { .. }
                | namidb_storage::Error::StorageFormatUpgradeRequired { .. } => {
                    RegistryError::UnsupportedFormat(e.to_string())
                }
                other => RegistryError::OpenFailed(other.to_string()),
            })?
            .ok_or(OpenFailure::Absent)?;
        let report = *writer.open_report();
        crate::metrics::observe_open_report(&report);
        crate::metrics::observe_namespace_open(
            crate::metrics::NamespaceOpenPhase::Ready,
            report.ready,
        );
        let claim_pending = !writer.is_claimed();
        if !claim_pending {
            crate::metrics::observe_namespace_open(
                crate::metrics::NamespaceOpenPhase::Total,
                report.total,
            );
            if !report.bootstrapped {
                crate::metrics::count_namespace_claim(
                    crate::metrics::NamespaceClaimOutcome::Inline,
                );
            }
        }

        // Create the snapshot from the writer's owned snapshot (required by
        // SnapshotCell::new).
        let snapshot = Arc::new(SnapshotCell::new(writer.owned_snapshot()));
        // 3.8: what the open found among the replayed rows, for `/v0/health`.
        let writer_health = WriterHealth::with_fence_policy(self.maintenance.fence_policy);
        writer_health.set_stored_values(writer.stored_value_report().map(|r| r.to_string()));

        let state = Arc::new(NamespaceState {
            namespace: namespace.to_string(),
            history: ManifestStore::new(self.store.clone(), paths.clone()),
            writer: Arc::new(tokio::sync::Mutex::new(writer)),
            snapshot,
            compaction_scheduler: Arc::new(CompactionScheduler::new()),
            last_access: std::sync::atomic::AtomicU64::new(now),
            catalog_cache: Arc::new(std::sync::Mutex::new(None)),
            statement_cache: Arc::default(),
            cancel_tx: watch::channel(false).0,
            maintenance_tasks: std::sync::Mutex::new(Vec::new()),
            retired: std::sync::atomic::AtomicBool::new(false),
            quiesced: tokio::sync::OnceCell::new(),
            writer_health,
            flush_notify: Arc::new(tokio::sync::Notify::new()),
            query_gate: (self.maintenance.max_concurrent_queries_per_namespace > 0).then(|| {
                Arc::new(tokio::sync::Semaphore::new(
                    self.maintenance.max_concurrent_queries_per_namespace,
                ))
            }),
            group_commit: (!self.maintenance.group_commit_window.is_zero()).then(|| {
                Arc::new(crate::GroupCommit::new(
                    self.maintenance.group_commit_window,
                ))
            }),
            replica: None,
            warm: namidb_storage::warm_status::WarmStatus::for_open(metadata_prefetch_enabled()),
        });

        if claim_pending {
            // Take the writer before anyone else can: every write, flush,
            // compaction and group commit queues behind the claim on this
            // FIFO mutex, while reads go through `snapshot` and never wait.
            let guard = Arc::clone(&state.writer)
                .try_lock_owned()
                .expect("a new namespace's writer mutex is free");
            // 3.6: reads asking for a newer version wait for
            // the claim; the marker is released when the claim task ends.
            let pending = crate::claim_wait::register(&state.snapshot);
            let claim_state = Arc::clone(&state);
            tokio::spawn(async move {
                let _pending = pending;
                complete_deferred_claim(claim_state, guard).await;
            });
        }
        // 3.8: `/v0/health` reports the stored values the open's walk over
        // the replayed rows finds once it ends (after the claim above, which
        // holds the writer first).
        crate::spawn_replay_scan_report(
            Arc::downgrade(&state.writer),
            Arc::clone(&state.writer_health),
        );

        // Spawn per-namespace background maintenance (flush / compaction /
        // orphan sweep) so a multi-tenant namespace is as durable and
        // read-amplification-bounded as a single-tenant process. The tasks
        // hold their own Arc clones and run until eviction cancels them.
        // 3.6 c-t2b: dead resumable-build jobs, in the background.
        crate::build_sweep::spawn_open_sweep(
            ManifestStore::new(self.store.clone(), paths.clone()),
            state.namespace.clone(),
            Some(state.cancel_tx.subscribe()),
            crate::build_sweep::OpenSweepGate {
                writer: Arc::downgrade(&state.writer),
                settings: self.sweep_settings(),
                metrics: Arc::clone(&self.metrics),
            },
        );
        self.spawn_maintenance(Arc::clone(&state), paths);
        spawn_metadata_prefetch(&state);

        tracing::info!("opened namespace: {}", namespace);
        Ok(state)
    }

    // 3.6 c-replica
    /// [`Self::open_namespace`] on a read replica: a follower (a missing
    /// namespace is never created: 404, or `Absent` for
    /// [`OpenBootstrap::Never`]), a detached writer handle that refuses every
    /// mutation, no maintenance, and the follow loop as the namespace's one
    /// background task (stopped by eviction like maintenance).
    async fn open_replica_namespace(
        &self,
        namespace: &str,
        now: u64,
        bootstrap: OpenBootstrap,
        paths: NamespacePaths,
        settings: Arc<crate::replica::ReplicaSettings>,
    ) -> Result<Arc<NamespaceState>, OpenFailure> {
        let link = match crate::replica::open_link(self.store.clone(), paths.clone(), settings)
            .await
        {
            Ok(link) => link,
            Err(namidb_storage::Error::ObjectStore(object_store::Error::NotFound { .. })) => {
                return Err(match bootstrap {
                    OpenBootstrap::Never => OpenFailure::Absent,
                    OpenBootstrap::Create => RegistryError::NotFound(format!(
                        "namespace `{namespace}` does not exist (a read replica never creates one)"
                    ))
                    .into(),
                });
            }
            Err(e @ namidb_storage::Error::PointerResolveStale) => {
                return Err(RegistryError::Unavailable(e.to_string()).into())
            }
            Err(
                e @ (namidb_storage::Error::NewerStorageFormat { .. }
                | namidb_storage::Error::StorageFormatUpgradeRequired { .. }),
            ) => return Err(RegistryError::UnsupportedFormat(e.to_string()).into()),
            Err(other) => return Err(RegistryError::OpenFailed(other.to_string()).into()),
        };
        let writer = crate::replica::detached_writer(self.store.clone(), paths.clone(), &link)
            .map_err(|e| RegistryError::OpenFailed(e.to_string()))?;
        let writer_health = WriterHealth::with_fence_policy(self.maintenance.fence_policy);
        writer_health.mark_read_replica();
        let state = Arc::new(NamespaceState {
            namespace: namespace.to_string(),
            history: ManifestStore::new(self.store.clone(), paths),
            writer: Arc::new(tokio::sync::Mutex::new(writer)),
            snapshot: link.follower.snapshot_cell(),
            compaction_scheduler: Arc::new(CompactionScheduler::new()),
            last_access: std::sync::atomic::AtomicU64::new(now),
            catalog_cache: Arc::new(std::sync::Mutex::new(None)),
            statement_cache: Arc::default(),
            cancel_tx: watch::channel(false).0,
            maintenance_tasks: std::sync::Mutex::new(Vec::new()),
            retired: std::sync::atomic::AtomicBool::new(false),
            quiesced: tokio::sync::OnceCell::new(),
            writer_health,
            flush_notify: Arc::new(tokio::sync::Notify::new()),
            query_gate: (self.maintenance.max_concurrent_queries_per_namespace > 0).then(|| {
                Arc::new(tokio::sync::Semaphore::new(
                    self.maintenance.max_concurrent_queries_per_namespace,
                ))
            }),
            group_commit: None,
            replica: Some(Arc::clone(&link)),
            warm: namidb_storage::warm_status::WarmStatus::for_open(metadata_prefetch_enabled()),
        });
        let follow = crate::replica::spawn_follow_loop(link, state.cancel_tx.subscribe());
        if let Some(late) = state.track_maintenance_task(follow) {
            late.abort();
        }
        spawn_metadata_prefetch(&state);
        tracing::info!("opened namespace as a read replica: {}", namespace);
        Ok(state)
    }

    /// Spawn the periodic flush and compaction+sweep tasks for one namespace,
    /// mirroring the single-tenant `run()` maintenance. Each task takes its
    /// own `Arc<NamespaceState>` clone and a per-namespace `ManifestStore`
    /// (for the lock-free orphan sweep). A zero interval disables that task.
    ///
    /// Both loops `select!` the state's cancellation signal against the tick,
    /// so eviction stops them promptly — even mid-sleep — while an operation
    /// already in flight always runs to completion (the signal is only
    /// observed between operations).
    fn spawn_maintenance(&self, state: Arc<NamespaceState>, paths: NamespacePaths) {
        let maint = self.maintenance;
        let maint_store = Arc::new(ManifestStore::new(self.store.clone(), paths));

        // RFC-034 group committer: one per namespace, cancelled on eviction
        // like the other maintenance loops (an in-flight commit finishes
        // first; stragglers are failed, not hung).
        if let Some(group) = state.group_commit.clone() {
            let handles = crate::CommitterHandles {
                writer: state.writer.clone(),
                snapshot: state.snapshot.clone(),
                writer_health: state.writer_health.clone(),
                namespace: state.namespace.clone(),
                group,
                memtable_bytes_gauge: None,
            };
            let cancel = state.cancel_tx.subscribe();
            let handle = tokio::spawn(crate::group_committer_loop(handles, cancel));
            state
                .maintenance_tasks
                .lock()
                .expect("maintenance tasks lock poisoned")
                .push(handle);
        }

        // Periodic flush (+ reactive compaction on L0 high-water).
        if maint.flush_interval > Duration::ZERO {
            let s = Arc::clone(&state);
            let metrics = Arc::clone(&self.metrics);
            let mut cancel = state.cancel_tx.subscribe();
            let interval = maint.flush_interval;
            let l0_trigger = maint.compaction_l0_trigger;
            let ns = state.namespace.clone();
            let memtable_hard_bytes = self
                .memtable_hard_bytes
                .load(std::sync::atomic::Ordering::Relaxed);
            let handle = tokio::spawn(async move {
                let mut tick = tokio::time::interval(interval);
                tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
                tick.tick().await; // first tick fires immediately; skip
                                   // Back off after a local-persistence flush failure — see the
                                   // single-tenant loop and `FLUSH_FAILURE_RETRY_BACKOFF`.
                let mut retry_after: Option<Instant> = None;
                let mut flush_superseded = 0u32;
                'tick: loop {
                    tokio::select! {
                        biased;
                        _ = cancel.wait_for(|evicted| *evicted) => break,
                        _ = tick.tick() => {}
                        _ = s.flush_notify.notified() => {}
                        // This namespace's own long merge holds its relief
                        // flush back; other namespaces still flush.
                        _ = crate::memory::pressure_flush_requested() => {
                            if !crate::memory::relief_flush_allowed_for(&s.compaction_scheduler) {
                                continue;
                            }
                        }
                        // A full-text read found more unflushed documents
                        // than it merges; only this namespace's request flushes.
                        _ = namidb_storage::search_freshness::flush_requested() => {
                            if !namidb_storage::search_freshness::take_flush_request(&ns) {
                                continue;
                            }
                        }
                    }
                    // Any flush satisfies a pending early-flush request.
                    namidb_storage::search_freshness::take_flush_request(&ns);
                    if retry_after.is_some_and(|at| Instant::now() < at) {
                        continue;
                    }
                    // Flush under the writer lock, then only enqueue a
                    // trigger when the L0 high-water mark trips. The
                    // scheduler captures a fresh basis inside its sole
                    // worker, including for its one pending follow-up.
                    let mut segment_cap = false;
                    let should_compact = 'flush: {
                        // One off-lock flush build at a time (a search index
                        // DDL's flush waits for this one).
                        let _flush_slot = s.compaction_scheduler.flush_build_slot().await;
                        let lock_started = Instant::now();
                        let mut w = s.writer.lock().await;
                        metrics.observe_writer_lock(
                            WriterLockKind::Flush,
                            lock_started.elapsed(),
                            true,
                        );
                        // 3.8: each locked section of the flush.
                        let mut hold = Some(metrics.writer_hold(WriterLockKind::Flush));
                        // Eviction marks retirement before it cancels this
                        // task. If the flush worker was already queued on the
                        // writer, abort without touching the old incarnation
                        // once the mutex becomes available.
                        if s.is_retired() {
                            drop(w);
                            return;
                        }
                        // `flush` commits a staged group batch first; settle
                        // it through the group so its waiters are ACKed now
                        // instead of at the write deadline. On a failed group
                        // commit every waiter has its error and the session
                        // has recovered; flush on the next tick.
                        if let Some(group) = &s.group_commit {
                            if crate::commit_group_locked(
                                group,
                                &mut w,
                                &s.snapshot,
                                &s.writer_health,
                                &ns,
                            )
                            .await
                            .is_err()
                            {
                                continue 'tick;
                            }
                        }
                        // SST build and upload with the writer lock released;
                        // see the single-tenant loop.
                        let flushed = if crate::flush_under_lock(
                            flush_superseded,
                            w.memtable_bytes(),
                            memtable_hard_bytes,
                        ) {
                            flush_superseded = 0;
                            let schema = w.snapshot().manifest().manifest.schema.clone();
                            w.try_flush(schema).await.map(|_| None)
                        } else {
                            match w.begin_background_flush().await {
                                Ok(None) => Ok(None),
                                Ok(Some(ticket)) => {
                                    drop(hold.take());
                                    drop(w);
                                    match ticket.build().await {
                                        Ok(built) => {
                                            let lock_started = Instant::now();
                                            w = s.writer.lock().await;
                                            metrics.observe_writer_lock(
                                                WriterLockKind::Flush,
                                                lock_started.elapsed(),
                                                true,
                                            );
                                            let _ = hold
                                                .insert(metrics.writer_hold(WriterLockKind::Flush));
                                            if s.is_retired() {
                                                drop(w);
                                                return;
                                            }
                                            if let Some(group) = &s.group_commit {
                                                if crate::commit_group_locked(
                                                    group,
                                                    &mut w,
                                                    &s.snapshot,
                                                    &s.writer_health,
                                                    &ns,
                                                )
                                                .await
                                                .is_err()
                                                {
                                                    continue 'tick;
                                                }
                                            }
                                            w.install_background_flush(built).await.map(Some)
                                        }
                                        Err(e) => {
                                            if e.is_search_segment_cap() {
                                                // Expected under sustained writes: retried shortly, once a
                                                // delta consolidation frees a slot.
                                                warn!(namespace = %ns, error = %e, "flush waits for a search segment compaction");
                                            } else {
                                                error!(namespace = %ns, error = %e, "periodic flush build failed");
                                                s.writer_health.note_flush_failed(&e);
                                            }
                                            if e.is_local_persistence() {
                                                s.writer_health.mark_persistence_degraded(
                                                    crate::persistence_degraded_reason(&e),
                                                );
                                                retry_after = Some(
                                                    Instant::now()
                                                        + crate::FLUSH_FAILURE_RETRY_BACKOFF,
                                                );
                                            }
                                            // See the single-tenant loop.
                                            segment_cap |= e.is_search_segment_cap();
                                            break 'flush !s.is_retired();
                                        }
                                    }
                                }
                                Err(e) => Err(e),
                            }
                        };
                        match flushed {
                            Ok(installed) => {
                                if matches!(
                                    installed,
                                    Some(namidb_storage::BackgroundFlushInstall::Superseded)
                                ) {
                                    flush_superseded += 1;
                                    tracing::info!(
                                        namespace = %ns,
                                        consecutive = flush_superseded,
                                        "periodic flush superseded; retrying"
                                    );
                                    s.flush_notify.notify_one();
                                } else {
                                    flush_superseded = 0;
                                }
                                retry_after = None;
                                s.writer_health.clear_persistence_degraded();
                                if !matches!(
                                    installed,
                                    Some(namidb_storage::BackgroundFlushInstall::Superseded)
                                ) {
                                    s.writer_health.note_flush_succeeded();
                                }
                                s.snapshot.store(w.owned_snapshot());
                                (l0_trigger > 0 && w.max_l0_bucket_len() >= l0_trigger)
                                    || w.search_compaction_due()
                            }
                            Err(e) => {
                                if e.is_search_segment_cap() {
                                    // Expected under sustained writes: retried shortly, once a
                                    // delta consolidation frees a slot.
                                    warn!(namespace = %ns, error = %e, "flush waits for a search segment compaction");
                                } else {
                                    error!(namespace = %ns, error = %e, "periodic flush failed");
                                    s.writer_health.note_flush_failed(&e);
                                }
                                if e.is_local_persistence() {
                                    s.writer_health.mark_persistence_degraded(
                                        crate::persistence_degraded_reason(&e),
                                    );
                                    retry_after =
                                        Some(Instant::now() + crate::FLUSH_FAILURE_RETRY_BACKOFF);
                                }
                                // A fenced/poisoned writer would fail every later
                                // flush AND every write on this namespace; reopen
                                // it under the lock we already hold.
                                if !s.is_retired() {
                                    recovery::recover_writer_if_needed(
                                        &mut w,
                                        &s.snapshot,
                                        &s.writer_health,
                                        &ns,
                                        &e,
                                    )
                                    .await;
                                }
                                // A search index at its segment cap refuses
                                // every flush until a compaction merges its
                                // deltas: request it now, not at the next
                                // periodic tick.
                                segment_cap |= e.is_search_segment_cap();
                                !s.is_retired() && (w.search_compaction_due() || segment_cap)
                            }
                        }
                    };
                    if !should_compact {
                        continue;
                    }
                    // Only the trigger that starts the namespace's sole
                    // worker returns a handle. Track precisely that handle so
                    // eviction can abort+join it; queued/coalesced triggers
                    // allocate no task.
                    if let Some(handle) = request_compaction(
                        &s.compaction_scheduler,
                        CompactionTrigger::Reactive,
                        &s.writer,
                        &s.snapshot,
                        &s.writer_health,
                        &ns,
                        &metrics,
                        Some(s.cancel_tx.subscribe()),
                    ) {
                        if let Some(handle) = s.track_maintenance_task(handle) {
                            handle.abort();
                            let _ = handle.await;
                        }
                    }
                    if segment_cap && !s.is_retired() {
                        // See the single-tenant loop.
                        let _ = tokio::time::timeout(
                            crate::SEGMENT_CAP_RETRY_WAIT,
                            s.compaction_scheduler.wait_idle(),
                        )
                        .await;
                        s.flush_notify.notify_one();
                    }
                }
            });
            state
                .maintenance_tasks
                .lock()
                .expect("maintenance handles poisoned")
                .push(handle);
        }

        // Periodic compaction (L0->L1) + orphan sweep.
        if maint.compaction_interval > Duration::ZERO {
            let s = Arc::clone(&state);
            let metrics = Arc::clone(&self.metrics);
            let mut cancel = state.cancel_tx.subscribe();
            let ms = Arc::clone(&maint_store);
            let interval = maint.compaction_interval;
            let sweep = self.sweep_settings();
            let ns = state.namespace.clone();
            let handle = tokio::spawn(async move {
                // Nothing in this loop runs before the writer claim: its sweep
                // and restore point lease are lock-free writes that belong to
                // the namespace's writer, and a previous writer this process
                // has not fenced yet may still be committing.
                tokio::select! {
                    biased;
                    _ = cancel.wait_for(|evicted| *evicted) => return,
                    _ = s.wait_for_writer_claim() => {}
                }
                // Open (or release) the restore point window on open. A
                // namespace evicted for longer than the window comes back
                // with a lapsed lease and starts a fresh window: nothing was
                // written while it was closed, so no point was lost. Every
                // window refresh holds the sweep guard, so it never races an
                // admin sweep's refresh (two refreshes reading the same held
                // lease could otherwise write a floor back below the one a
                // running sweep already reclaimed under).
                {
                    let _sweep_guard = s.compaction_scheduler.sweep_guard().await;
                    crate::maintenance::open_restore_point_window(&ms, &sweep, &ns, &metrics).await;
                }
                let mut tick = tokio::time::interval(interval);
                tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
                tick.tick().await; // first tick fires immediately; skip
                                   // Work already due at open (a base rebuild a restart
                                   // interrupted, a re-analysis) resumes now, not one interval
                                   // from now.
                if interval > crate::maintenance::RESUME_PASS_DELAY {
                    tokio::select! {
                        biased;
                        _ = cancel.wait_for(|evicted| *evicted) => return,
                        _ = tokio::time::sleep(crate::maintenance::RESUME_PASS_DELAY) => {}
                    }
                    if crate::maintenance::resume_pass_due(&s.snapshot) {
                        info!(
                            namespace = %ns,
                            "maintenance work is due at open; running the first pass now"
                        );
                        if let Some(handle) = request_compaction(
                            &s.compaction_scheduler,
                            CompactionTrigger::Periodic,
                            &s.writer,
                            &s.snapshot,
                            &s.writer_health,
                            &ns,
                            &metrics,
                            Some(s.cancel_tx.subscribe()),
                        ) {
                            if let Some(handle) = s.track_maintenance_task(handle) {
                                handle.abort();
                                let _ = handle.await;
                            }
                        }
                        #[cfg(feature = "text-index")]
                        if let Some(handle) = crate::maintenance::maybe_start_text_reanalysis(
                            &s.compaction_scheduler,
                            &s.writer,
                            &s.snapshot,
                            &s.writer_health,
                            &ns,
                            Some(s.cancel_tx.subscribe()),
                        ) {
                            if let Some(handle) = s.track_maintenance_task(handle) {
                                handle.abort();
                                let _ = handle.await;
                            }
                        }
                    }
                }
                // G6: ticks counted from open; the sweep runs on the first
                // and then every `--sweep-every-ticks`.
                let mut tick_index: u64 = 0;
                // A sweep between passes that stopped at its budget resumes
                // on the next tick.
                let mut resume_sweep = false;
                loop {
                    tokio::select! {
                        biased;
                        _ = cancel.wait_for(|evicted| *evicted) => break,
                        _ = tick.tick() => {}
                    }
                    tick_index += 1;
                    // Enqueue into the same single-flight scheduler as
                    // reactive flush triggers. A periodic request while a
                    // worker runs reserves at most one fresh follow-up.
                    if let Some(handle) = request_compaction(
                        &s.compaction_scheduler,
                        CompactionTrigger::Periodic,
                        &s.writer,
                        &s.snapshot,
                        &s.writer_health,
                        &ns,
                        &metrics,
                        Some(s.cancel_tx.subscribe()),
                    ) {
                        if let Some(handle) = s.track_maintenance_task(handle) {
                            handle.abort();
                            let _ = handle.await;
                        }
                    }
                    // A pre-folding full-text index is rebuilt in a task of
                    // its own, beside the compaction worker.
                    #[cfg(feature = "text-index")]
                    if let Some(handle) = crate::maintenance::maybe_start_text_reanalysis(
                        &s.compaction_scheduler,
                        &s.writer,
                        &s.snapshot,
                        &s.writer_health,
                        &ns,
                        Some(s.cancel_tx.subscribe()),
                    ) {
                        if let Some(handle) = s.track_maintenance_task(handle) {
                            handle.abort();
                            let _ = handle.await;
                        }
                    }
                    if sweep.sweep_due(tick_index) || std::mem::take(&mut resume_sweep) {
                        // The fair write guard keeps every compaction pass
                        // out while the sweep deletes: a pass holds the read
                        // side across prepare+install, so no unreferenced
                        // output can be uploaded meanwhile. The sweep waits
                        // a bounded time for the burst to drain and then
                        // runs between two passes (3.8: an unbounded
                        // wait for idle never ended under sustained ingest).
                        let entry = s
                            .compaction_scheduler
                            .periodic_sweep_guard(crate::maintenance::sweep_idle_wait())
                            .await;
                        entry.observe(&ns, &metrics);
                        let between_passes = entry.between_passes;
                        let sweep_guard = entry.guard;
                        // Orphan sweep — no writer lock; the retention horizon
                        // (RFC-027) keeps it from deleting a body a live
                        // reader still references. The clock probe, then the
                        // window refresh, run first (G2).
                        let horizon = s.snapshot.retention_horizon();
                        let options = crate::maintenance::busy_sweep_options(
                            s.compaction_scheduler.sweep_options(sweep.options(horizon)),
                            between_passes,
                            crate::maintenance::sweep_busy_budget(),
                        );
                        let cycle = crate::maintenance::guarded_cycle(
                            &ms,
                            &sweep,
                            Some(options),
                            sweep_guard.beside_steps(),
                            &ns,
                            &metrics,
                        )
                        .await;
                        drop(sweep_guard);
                        resume_sweep = crate::maintenance::sweep_stopped_by_budget(&cycle);
                        if let crate::maintenance::GuardedCycle::Swept(Err(e)) = cycle {
                            error!(namespace = %ns, error = %e, "orphan sweep failed");
                        }
                    } else {
                        // Between sweeps the window lease is still refreshed
                        // every tick, under the sweep slot like every refresh
                        // (it deletes nothing, so compaction steps go on).
                        let _sweep_guard = s.compaction_scheduler.window_refresh_guard().await;
                        let _ = crate::maintenance::guarded_cycle(
                            &ms, &sweep, None, None, &ns, &metrics,
                        )
                        .await;
                    }
                    // Read-side fence probe (RFC-027): drop readiness if a
                    // peer writer's epoch has fenced this namespace, so a
                    // zombie replica stops serving stale reads silently.
                    recovery::probe_read_fence(&ms, &s.snapshot, &s.writer_health, &ns).await;
                }
            });
            state
                .maintenance_tasks
                .lock()
                .expect("maintenance handles poisoned")
                .push(handle);
        }
    }

    /// Find the oldest idle namespace (unused for > idle_timeout). Returns
    /// `None` if no namespace is idle. Idle duration is the plain arithmetic
    /// diff `now_secs - last_access_secs` (both measured from the same anchor).
    /// A slot nobody is opening any more (its opener was cancelled, so the
    /// map holds the only reference) is picked first.
    ///
    /// A namespace with a live pinned reader is never idle. A Bolt read
    /// transaction holds its snapshot across statements without touching
    /// `last_access` or the writer, so `quiesce` would not wait for it, and
    /// the replacement incarnation's sweep (whose horizon only sees its own
    /// cell) could delete files that snapshot still reads.
    fn find_idle_oldest(&self, sessions: &HashMap<String, Slot>) -> Option<String> {
        let now_secs = self.now_secs();
        let idle_timeout_secs = self.idle_timeout.as_secs();
        let mut oldest: Option<(&str, u64)> = None;

        for (ns, slot) in sessions.iter() {
            let Some(state) = slot.get() else {
                if Arc::strong_count(slot) == 1 {
                    return Some(ns.clone());
                }
                continue;
            };
            if state.snapshot.has_live_readers() {
                continue;
            }
            let last_secs = state.last_access.load(std::sync::atomic::Ordering::Relaxed);
            let idle_secs = now_secs.saturating_sub(last_secs);
            if idle_secs > idle_timeout_secs && oldest.is_none_or(|(_, t)| idle_secs > t) {
                oldest = Some((ns.as_str(), idle_secs));
            }
        }
        oldest.map(|(ns, _)| ns.to_string())
    }

    /// Total number of open namespaces.
    pub async fn len(&self) -> usize {
        self.sessions
            .read()
            .await
            .values()
            .filter(|slot| slot.initialized())
            .count()
    }

    /// The warm-up state of every open namespace (3.8: the
    /// `namidb_warm_*` metrics).
    pub(crate) async fn warm_reports(&self) -> Vec<namidb_storage::warm_status::WarmReport> {
        let states: Vec<Arc<NamespaceState>> = self
            .sessions
            .read()
            .await
            .values()
            .filter_map(|slot| slot.get().cloned())
            .collect();
        states.iter().map(|state| state.warm.report()).collect()
    }

    /// `true` when no namespaces are open.
    pub async fn is_empty(&self) -> bool {
        self.len().await == 0
    }
}

/// Per-namespace state: one `WriterSession` (single-writer-per-namespace)
/// and the read-side cache (`SnapshotCell`).
pub struct NamespaceState {
    /// Namespace identifier (human-readable, e.g. "acme").
    pub namespace: String,
    /// The namespace's committed manifest history, read without the writer
    /// lock (see `AppState::history`).
    pub(crate) history: ManifestStore,
    /// Single writer for this namespace (epoch-fenced, CAS-protected).
    pub writer: Arc<Mutex<WriterSession>>,
    /// Snapshot cache for read queries.
    pub snapshot: Arc<SnapshotCell>,
    /// Single-flight background compaction scheduler. It admits at most one
    /// worker plus one basis-fresh follow-up without creating a FIFO task per
    /// flush trigger.
    pub(crate) compaction_scheduler: Arc<CompactionScheduler>,
    /// Last access time (seconds since Unix epoch). Updated on every
    /// `get_or_open` hit by the registry.
    pub last_access: std::sync::atomic::AtomicU64,
    /// Memoised optimizer stats, keyed by manifest version. Building the
    /// catalog is `O(ssts)`; without this every multi-tenant read query
    /// rebuilt it from scratch.
    pub catalog_cache: CatalogCache,
    /// Parsed statements and their plans (3.7), shared by HTTP and Bolt.
    pub statement_cache: Arc<crate::statement_cache::StatementCache>,
    /// Flipped to `true` when the registry evicts this namespace. The
    /// maintenance loops `select!` over it so they exit promptly (even
    /// mid-sleep) and drop their `Arc<Self>` clones — without it an evicted
    /// state lived on as a zombie second writer with its memtable and caches.
    cancel_tx: watch::Sender<bool>,
    /// Handles of the spawned maintenance tasks, populated by
    /// `spawn_maintenance`, so an eviction observer can await task exit
    /// (each task finishes any in-flight flush/compaction first).
    maintenance_tasks: std::sync::Mutex<Vec<JoinHandle<()>>>,
    /// Permanently closes this in-memory incarnation to new writes. Eviction
    /// sets it before removing the state from the registry and then waits for
    /// the writer mutex, so a stale `Arc<NamespaceState>` cannot recover the
    /// old WriterSession after a replacement has claimed the namespace epoch.
    retired: std::sync::atomic::AtomicBool,
    /// Set once eviction has stopped the maintenance tasks and drained the
    /// writer mutex. See [`Self::quiesce`].
    quiesced: OnceCell<()>,
    /// Writer status for this namespace's readiness probe: degraded from a
    /// terminal commit/flush failure until the automatic reopen succeeds.
    pub writer_health: Arc<WriterHealth>,
    /// Wakes this namespace's flush task early when a committed write
    /// crosses the memtable byte threshold (see `SharedAppState`).
    pub flush_notify: Arc<tokio::sync::Notify>,
    /// RFC-034 group commit coordinator for this namespace. `None` =
    /// inline commits; `Some` pairs with a committer task spawned by
    /// `spawn_maintenance` and cancelled on eviction.
    pub(crate) group_commit: Option<Arc<crate::GroupCommit>>,
    /// Per-namespace read concurrency cap. `None` = off, the default.
    pub(crate) query_gate: Option<Arc<tokio::sync::Semaphore>>,
    /// 3.6 c-replica: the follower this namespace is served from on a read
    /// replica; `None` on a primary.
    pub(crate) replica: Option<Arc<crate::replica::ReplicaLink>>,
    /// 3.8: the open-time warm-up, reported by this namespace's
    /// `/v0/health` and awaited by `?ready=warm`.
    pub(crate) warm: Arc<namidb_storage::warm_status::WarmStatus>,
}

impl NamespaceState {
    /// Permanently retire this namespace incarnation.
    ///
    /// Release/Acquire pairs with [`Self::is_retired`], which foreground
    /// write paths call only after acquiring `writer`. That post-lock check
    /// closes the check-then-wait race for stale Arc clones.
    pub(crate) fn mark_retired(&self) {
        self.retired
            .store(true, std::sync::atomic::Ordering::Release);
        // No task of this incarnation may reopen its writer from now on.
        self.writer_health.mark_retired();
        self.cancel_maintenance();
    }

    /// A receiver of this incarnation's maintenance cancellation, for a task
    /// started on its behalf outside the maintenance loops (3.8's search
    /// index base build).
    pub(crate) fn maintenance_cancel(&self) -> watch::Receiver<bool> {
        self.cancel_tx.subscribe()
    }

    /// Track a task started on behalf of this incarnation, so eviction
    /// cancels and joins it; aborted at once when eviction already fired.
    pub(crate) fn adopt_maintenance_task(&self, handle: JoinHandle<()>) {
        if let Some(late) = self.track_maintenance_task(handle) {
            late.abort();
        }
    }

    /// Wait until no one holds the writer mutex that was holding it when
    /// this was called, in particular until a deferred writer claim (which
    /// takes the mutex before the state is published) has finished.
    pub(crate) async fn wait_for_writer_claim(&self) {
        drop(self.writer.lock().await);
    }

    /// Whether this in-memory namespace incarnation has been evicted.
    pub(crate) fn is_retired(&self) -> bool {
        self.retired.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Signal the maintenance tasks to stop. An in-flight flush or
    /// compaction runs to completion; the loops observe the signal between
    /// operations (and while sleeping) and then exit, releasing their
    /// references to this state.
    fn cancel_maintenance(&self) {
        let _ = self.cancel_tx.send_replace(true);
    }

    /// Cancel and join every maintenance task owned by this state.
    ///
    /// Eviction calls this before opening a replacement writer for the same
    /// namespace. `abort` is intentional: compaction outputs are immutable
    /// and remain invisible until manifest install, while a flush's WAL stays
    /// authoritative if its future is dropped before CAS.
    pub async fn cancel_and_abort_maintenance(&self) {
        self.cancel_maintenance();
        let handles = self.take_maintenance_handles();
        for handle in &handles {
            handle.abort();
        }
        for handle in handles {
            let _ = handle.await;
        }
    }

    /// Stop and join every maintenance task, then wait out any write that
    /// already holds the writer mutex, so nothing through this incarnation
    /// can recover/reopen and fence the next one. Queued stale requests
    /// observe `retired` after acquiring the mutex and leave without
    /// touching storage. Idempotent: later callers wait for the first.
    async fn quiesce(&self, root: &str) {
        self.quiesced
            .get_or_init(|| async {
                self.cancel_and_abort_maintenance().await;
                // 3.6 c-replica: drop the follower's lease so the primary's
                // sweep is not held back until it expires.
                if let Some(link) = &self.replica {
                    link.release().await;
                }
                {
                    let mut writer = self.writer.lock().await;
                    // Waiters already durable are answered first, whether
                    // or not a batch is still in flight: a DDL, a flush or a
                    // maintenance install may have installed the batch the
                    // aborted committer sealed without acknowledging it
                    //.
                    if let Some(group) = &self.group_commit {
                        if self.snapshot.manifest_version() != writer.manifest_version() {
                            self.snapshot.store(writer.owned_snapshot());
                        }
                        group.settle(&writer);
                    }
                    // 3.6 fw1: an aborted committer may have left a sealed
                    // batch in flight. Let it reach its definite outcome
                    // and answer its waiters before the next incarnation
                    // claims the namespace.
                    if writer.in_flight_last_lsn().is_some() {
                        let installed = writer.settle_in_flight().await;
                        if let Some(group) = &self.group_commit {
                            match installed {
                                Ok(_) => {
                                    self.snapshot.store(writer.owned_snapshot());
                                    group.settle(&writer);
                                }
                                Err(e) => group.wake_all_err(crate::SharedCommitError(Arc::new(
                                    namidb_query::exec::ExecError::Storage(e),
                                ))),
                            }
                        }
                    }
                    // 3.8: with `NAMIDB_COMMIT_ACK=body` the last
                    // commit's pointer may still be owed: let it land, so
                    // the next incarnation's claim does not wait for its
                    // stall repair (nothing is lost either way).
                    if writer.manifest_store().has_owed_pointer() {
                        if let Err(error) = writer.settle_owed_pointer().await {
                            warn!(
                                namespace = %self.namespace,
                                %error,
                                "owed manifest pointer at eviction did not land; the next claim \
                                 publishes it"
                            );
                        }
                    }
                    // 3.7: the claim and the last commit or flush leave their
                    // advisory `current.json` PUT to the next flush tick.
                    // Settle it now, so the next open of this namespace
                    // resolves its pointer from the advisory in two round
                    // trips instead of walking forward from a stale one. It
                    // is sent only while no newer pointer exists.
                    if writer.is_claimed() && writer.manifest_store().has_pending_advisory() {
                        if let Err(error) = writer.manifest_store().publish_pending_advisory().await
                        {
                            warn!(
                                namespace = %self.namespace,
                                %error,
                                "advisory current.json PUT at eviction failed"
                            );
                        }
                    }
                }
                // The read caches are process-wide and shared across
                // namespaces (their budgets are global); dropping the state
                // does not release this namespace's entries, so reclaim
                // them eagerly.
                if let Ok(ns_id) = NamespaceId::new(&self.namespace) {
                    let paths = NamespacePaths::new(root, ns_id);
                    namidb_storage::prune_shared_caches(&paths);
                    // Background filter-membership carries of this namespace
                    // stop with it.
                    namidb_query::cancel_filter_membership_carries(
                        paths.namespace_prefix().as_ref(),
                    );
                }
            })
            .await;
    }

    /// Register a dynamically spawned reactive-compaction task. Completed
    /// handles are discarded opportunistically; if eviction already fired,
    /// abort the new task instead of letting it outlive the namespace.
    fn track_maintenance_task(&self, handle: JoinHandle<()>) -> Option<JoinHandle<()>> {
        let mut handle = Some(handle);
        {
            let mut handles = self
                .maintenance_tasks
                .lock()
                .expect("maintenance handles poisoned");
            if !*self.cancel_tx.borrow() {
                handles.retain(|existing| !existing.is_finished());
                handles.push(handle.take().expect("handle is present"));
            }
        }
        handle
    }

    /// Take the maintenance task handles (empty after the first call).
    /// They complete shortly after [`Self::cancel_maintenance`].
    fn take_maintenance_handles(&self) -> Vec<JoinHandle<()>> {
        std::mem::take(
            &mut self
                .maintenance_tasks
                .lock()
                .expect("maintenance handles poisoned"),
        )
    }

    /// Optimizer [`StatsCatalog`] for `manifest`, built once per manifest
    /// version and reused across queries until the next write bumps the
    /// version. Mirrors the single-tenant `AppState::catalog_for`.
    pub fn catalog_for(&self, manifest: &Manifest) -> Arc<StatsCatalog> {
        let version = manifest.version;
        let mut slot = self.catalog_cache.lock().expect("catalog cache poisoned");
        if let Some((cached_version, catalog)) = slot.as_ref() {
            if *cached_version == version {
                return Arc::clone(catalog);
            }
        }
        let catalog = Arc::new(StatsCatalog::from_manifest(manifest));
        *slot = Some((version, Arc::clone(&catalog)));
        catalog
    }
}

/// Reservation of a namespace as an admin restore target, from
/// [`NamespaceRegistry::begin_restore`]. Carries the registry's store and the
/// namespace's paths (the copy destination); dropping it lets the namespace
/// open again.
pub(crate) struct RestoreGuard {
    restoring: Arc<std::sync::Mutex<HashSet<String>>>,
    namespace: String,
    pub(crate) store: Arc<dyn ObjectStore>,
    pub(crate) paths: NamespacePaths,
}

impl Drop for RestoreGuard {
    fn drop(&mut self) {
        // Never panic in drop: a poisoned set still holds valid data.
        let mut restoring = self
            .restoring
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        restoring.remove(&self.namespace);
    }
}

/// Why [`NamespaceRegistry::begin_restore`] refused a target.
#[derive(Debug)]
pub(crate) enum RestoreRefusal {
    /// The namespace name is invalid (400).
    InvalidNamespace(String),
    /// The namespace is open, opening, draining or already being restored
    /// (409).
    InUse(String),
}

/// Errors from namespace registry operations.
#[derive(Debug, Clone)]
pub enum RegistryError {
    /// Namespace ID is invalid (e.g. contains a slash).
    InvalidNamespace(String),
    /// Failed to open a `WriterSession` for the namespace.
    OpenFailed(String),
    /// Registry is at capacity and no idle namespace to evict.
    AtCapacity,
    /// A transient condition (e.g. the pointer family is momentarily stale);
    /// the client should retry. Mapped to 503, distinct from `OpenFailed`'s
    /// 500 so a retryable race is not reported as a server bug.
    Unavailable(String),
    /// The namespace's storage format does not allow this build to open it
    /// (see `namidb_storage::format`). Mapped to 409 with
    /// `code: "unsupported_storage_format"`: retrying will not help, and it
    /// is not a server fault.
    UnsupportedFormat(String),
    /// 3.6 c-replica: the namespace does not exist and this server never
    /// creates one (a read replica). Mapped to 404 with
    /// `code: "namespace_not_found"`.
    NotFound(String),
}

/// Why [`NamespaceRegistry::open_namespace`] produced no state.
enum OpenFailure {
    /// An [`OpenBootstrap::Never`] open found no manifest.
    Absent,
    Registry(RegistryError),
}

impl From<RegistryError> for OpenFailure {
    fn from(error: RegistryError) -> Self {
        OpenFailure::Registry(error)
    }
}

impl std::fmt::Display for RegistryError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidNamespace(msg) => write!(f, "invalid namespace: {}", msg),
            Self::OpenFailed(msg) => write!(f, "failed to open namespace: {}", msg),
            Self::AtCapacity => write!(f, "namespace registry at capacity"),
            Self::Unavailable(msg) => write!(f, "namespace temporarily unavailable: {}", msg),
            Self::UnsupportedFormat(msg) => write!(f, "cannot open namespace: {}", msg),
            Self::NotFound(msg) => write!(f, "{}", msg),
        }
    }
}

impl std::error::Error for RegistryError {}

impl IntoResponse for RegistryError {
    fn into_response(self) -> Response {
        let (status, message) = match self {
            Self::InvalidNamespace(msg) => (StatusCode::BAD_REQUEST, msg),
            Self::OpenFailed(msg) => (StatusCode::INTERNAL_SERVER_ERROR, msg),
            Self::AtCapacity => (
                StatusCode::SERVICE_UNAVAILABLE,
                "namespace registry at capacity".to_string(),
            ),
            Self::Unavailable(msg) => (StatusCode::SERVICE_UNAVAILABLE, msg),
            Self::NotFound(msg) => {
                return (
                    StatusCode::NOT_FOUND,
                    Json(serde_json::json!({
                        "error": msg,
                        "code": "namespace_not_found",
                    })),
                )
                    .into_response();
            }
            Self::UnsupportedFormat(msg) => {
                return (
                    StatusCode::CONFLICT,
                    Json(serde_json::json!({
                        "error": msg,
                        "code": "unsupported_storage_format",
                    })),
                )
                    .into_response();
            }
        };
        (status, Json(serde_json::json!({ "error": message }))).into_response()
    }
}

/// `NAMIDB_PREFETCH=0|false|off` disables the metadata prefetch a namespace
/// runs when it opens.
fn metadata_prefetch_enabled() -> bool {
    !matches!(
        std::env::var("NAMIDB_PREFETCH")
            .map(|value| value.trim().to_ascii_lowercase())
            .as_deref(),
        Ok("0" | "false" | "off" | "no")
    )
}

/// `NAMIDB_DEFERRED_CLAIM=0` (or `off`/`false`) claims a namespace's writer
/// inside its open, before it serves anything (3.5 behaviour). By default the
/// open serves reads as soon as the manifest is loaded and its WAL tail
/// recovered, and the claim runs right after in the background.
fn deferred_claim_enabled() -> bool {
    !std::env::var("NAMIDB_DEFERRED_CLAIM").is_ok_and(|value| {
        matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "0" | "off" | "false" | "no"
        )
    })
}

/// Claim attempts of a deferred claim before the incarnation is retired.
const DEFERRED_CLAIM_ATTEMPTS: u32 = 3;
/// Base backoff between deferred claim attempts, scaled per attempt.
const DEFERRED_CLAIM_BACKOFF: Duration = Duration::from_millis(100);

/// The background half of a deferred-claim open: claim the writer while
/// holding the writer mutex taken at open, then publish the claimed
/// snapshot. A transient failure is retried; when the claim still fails (or
/// is fenced: a peer holds a newer epoch than this open saw), the session
/// abandons its claim and the incarnation is retired, so queued writes fail
/// with a retryable error and the next request opens the namespace afresh.
/// Reads served meanwhile were a committed version and stay valid.
async fn complete_deferred_claim(
    state: Arc<NamespaceState>,
    mut writer: tokio::sync::OwnedMutexGuard<WriterSession>,
) {
    use crate::metrics::{count_namespace_claim, observe_namespace_open};
    use crate::metrics::{NamespaceClaimOutcome, NamespaceOpenPhase};
    let mut last_error = None;
    for attempt in 0..DEFERRED_CLAIM_ATTEMPTS {
        if state.is_retired() {
            // Evicted before the claim: nothing to claim for.
            writer.abandon_claim();
            count_namespace_claim(NamespaceClaimOutcome::Skipped);
            return;
        }
        if attempt > 0 {
            tokio::time::sleep(DEFERRED_CLAIM_BACKOFF * attempt).await;
        }
        match writer.complete_claim().await {
            Ok(()) => {
                state.snapshot.store(writer.owned_snapshot());
                // The claim counted the flushed property names too.
                state
                    .writer_health
                    .set_stored_values(writer.stored_value_report().map(|r| r.to_string()));
                let report = *writer.open_report();
                observe_namespace_open(NamespaceOpenPhase::Claim, report.claim);
                observe_namespace_open(NamespaceOpenPhase::WalList, report.wal_list);
                observe_namespace_open(NamespaceOpenPhase::Total, report.total);
                count_namespace_claim(NamespaceClaimOutcome::Deferred);
                return;
            }
            Err(error) => {
                let fatal = matches!(
                    error,
                    namidb_storage::Error::Fenced { .. }
                        | namidb_storage::Error::NewerStorageFormat { .. }
                        | namidb_storage::Error::StorageFormatUpgradeRequired { .. }
                );
                warn!(
                    namespace = %state.namespace,
                    attempt = attempt + 1,
                    %error,
                    "deferred writer claim failed"
                );
                last_error = Some(error);
                if fatal {
                    break;
                }
            }
        }
    }
    error!(
        namespace = %state.namespace,
        error = %last_error.map(|e| e.to_string()).unwrap_or_default(),
        "deferred writer claim gave up; retiring the namespace incarnation"
    );
    writer.abandon_claim();
    state.mark_retired();
    count_namespace_claim(NamespaceClaimOutcome::Failed);
}

/// Warm a freshly opened namespace in the background: node SST footers and
/// every search index's segment metadata (vector centroid/routing levels,
/// text dictionaries, object stats), so the first queries after an engine
/// start or wake do not pay those round trips one at a time. Reads metadata
/// only and stops on eviction.
fn spawn_metadata_prefetch(state: &Arc<NamespaceState>) {
    if !metadata_prefetch_enabled() || !state.warm.is_on() {
        return;
    }
    let snapshot = state.snapshot.load();
    let namespace = state.namespace.clone();
    let mut cancel = state.cancel_tx.subscribe();
    let status = Arc::clone(&state.warm);
    // 3.8: label count seeds, from the namespace's current snapshot.
    // Held weakly, like the follow loop.
    let seed_state = Arc::downgrade(state);
    let mut partitions_cancel = state.cancel_tx.subscribe();
    // 3.6 fcold: after the open-time warm-up, keep warming what each flush
    // or compaction publishes (`NAMIDB_WARM_PUBLISHED`). Held weakly: the
    // loop never keeps an evicted namespace alive.
    let follow_state =
        namidb_storage::cold_path::warm_published_enabled().then(|| Arc::downgrade(state));
    // Not a maintenance task: it holds no namespace state, only a pinned
    // snapshot, and it ends on its own or as soon as eviction cancels it.
    tokio::spawn(async move {
        let owned = snapshot.arc();
        let work = async {
            let snapshot = owned.borrow();
            let (prefetched, ()) = tokio::join!(
                snapshot.prefetch_read_metadata_with(Some(&status)),
                namidb_storage::warm_status::warm_count_seeds(
                    move || seed_state.upgrade().map(|state| state.snapshot.load()),
                    &status,
                    namidb_storage::warm_status::CountSeedBudget::from_env(),
                )
            );
            prefetched
        };
        tokio::select! {
            biased;
            _ = cancel.changed() => {}
            result = work => match result {
                Ok(summary) => tracing::info!(
                    namespace = %namespace,
                    node_ssts = summary.node_ssts,
                    edge_ssts = summary.edge_ssts,
                    node_record_pages = summary.node_record_pages,
                    vector_indexes = summary.vector_indexes,
                    text_indexes = summary.text_indexes,
                    vector_code_bytes = summary.vector_code_bytes,
                    text_meta_bytes = summary.text_meta_bytes,
                    text_head_bytes = summary.text_head_bytes,
                    elapsed_ms = summary.elapsed.as_millis() as u64,
                    total_elapsed_ms = summary.total_elapsed.as_millis() as u64,
                    deferred_spans = summary.deferred_spans,
                    deferred_ms = summary.deferred.as_millis() as u64,
                    "prefetched namespace read metadata"
                ),
                Err(error) => {
                    status.fail_unfinished(
                        namidb_storage::warm_status::PREFETCH_PHASES,
                        &error.to_string(),
                    );
                    tracing::warn!(
                        namespace = %namespace,
                        error = %error,
                        "namespace metadata prefetch stopped"
                    );
                }
            },
        }
        // 3.8: then the partitions of every vector-index filter
        // property (`NAMIDB_WARM_FILTER_SETS`), on a task of their own that
        // eviction stops (its builds are cancelled with the namespace too).
        // Over the flushed corpus only: it pins no memtable.
        // 3.8: it is the warm-up's `filter_sets` phase, which
        // holds readiness (bounded); never left pending.
        if *cancel.borrow() {
            status.skip(
                namidb_storage::warm_status::PHASE_FILTER_SETS,
                "namespace closed",
            );
        } else {
            let partitions = namidb_query::filter_partition_warm(&owned.borrow());
            let status = Arc::clone(&status);
            tokio::spawn(async move {
                tokio::select! {
                    biased;
                    _ = partitions_cancel.changed() => status.skip(
                        namidb_storage::warm_status::PHASE_FILTER_SETS,
                        "namespace closed",
                    ),
                    () = crate::single_tenant_warm::warm_filter_sets(partitions, &status) => {}
                }
            });
        }
        // The follow loop below must not keep this snapshot (its memtable)
        // alive: it loads the current one on every poll.
        drop(owned);
        // What the open-time warm-up read is warm; follow from there.
        let follow = follow_state.map(|weak| {
            namidb_storage::read::warm_published::follow_published(
                move || weak.upgrade().map(|state| state.snapshot.load()),
                namidb_storage::read::warm_published::manifest_sst_ids(
                    &snapshot.manifest().manifest,
                ),
                snapshot.manifest_version(),
            )
        });
        drop(snapshot);
        if let Some(follow) = follow {
            if *cancel.borrow() {
                return;
            }
            tokio::select! {
                biased;
                _ = cancel.changed() => {}
                () = follow => {}
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use namidb_query::{
        execute, execute_write, parse as cypher_parse, plan as build_plan, Params, RuntimeValue,
        StatsCatalog,
    };

    /// Registry over a fresh in-memory store with `max_namespaces = 1` and
    /// `idle_timeout = 0`: opening a second namespace evicts the first as
    /// soon as it is at least one second idle (the idle clock has 1s
    /// granularity).
    fn evicting_registry(uri_ns: &str, maint: MaintenanceConfig) -> NamespaceRegistry {
        let (store, _) = namidb_storage::parse_uri(&format!("memory://{uri_ns}")).unwrap();
        let metrics = Metrics::new(env!("CARGO_PKG_VERSION"), Duration::ZERO);
        NamespaceRegistry::new(store, String::new(), 1, Duration::ZERO, metrics, maint)
    }

    /// A namespace a newer release wrote is refused with 409 and a stable
    /// code, and left exactly as it was: the registry claims nothing.
    #[tokio::test]
    async fn a_namespace_in_a_newer_storage_format_is_refused_with_409() {
        use namidb_storage::{ManifestStore, StorageFormat, WriterFence};
        use object_store::ObjectStoreExt;
        let (store, _) = namidb_storage::parse_uri("memory://registry-newer-format").unwrap();
        let paths = NamespacePaths::new("", NamespaceId::new("future").unwrap());
        drop(
            WriterSession::open(store.clone(), paths.clone())
                .await
                .unwrap(),
        );
        let manifests = ManifestStore::new(store.clone(), paths.clone());
        let base = manifests.load_current().await.unwrap();
        let mut next = base.manifest.next_version(uuid::Uuid::now_v7());
        next.storage_format = Some(StorageFormat {
            version: 9,
            min_reader_version: 9,
            min_writer_version: 9,
            written_by: "namidb 9.0.0".into(),
        });
        let stamped = manifests
            .commit(&WriterFence::new(base.manifest.epoch), &base, next)
            .await
            .unwrap();

        let metrics = Metrics::new(env!("CARGO_PKG_VERSION"), Duration::ZERO);
        let reg = NamespaceRegistry::new(
            store.clone(),
            String::new(),
            4,
            Duration::from_secs(60),
            metrics,
            MaintenanceConfig::default(),
        );
        let Err(err) = reg.get_or_open("future").await else {
            panic!("a namespace in a newer format must be refused");
        };
        assert!(matches!(err, RegistryError::UnsupportedFormat(_)), "{err}");
        assert!(err.to_string().contains("namidb 9.0.0"), "{err}");
        let response = err.into_response();
        assert_eq!(response.status(), StatusCode::CONFLICT);
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let body: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(body["code"], "unsupported_storage_format");

        // Untouched: the pointer still names the stamped version.
        let pointer_after = store
            .head(&paths.pointer_version(stamped.manifest.version + 1))
            .await;
        assert!(pointer_after.is_err(), "the registry must not claim it");
    }

    /// Open `ns`, retrying while the current occupant ages past the idle
    /// threshold (whole-second granularity means the first tries can hit
    /// `AtCapacity`).
    async fn open_evicting(reg: &NamespaceRegistry, ns: &str) -> Arc<NamespaceState> {
        let deadline = Instant::now() + Duration::from_secs(15);
        loop {
            match reg.get_or_open(ns).await {
                Ok(state) => return state,
                Err(RegistryError::AtCapacity) => {
                    assert!(
                        Instant::now() < deadline,
                        "the idle namespace was never evicted to make room for {ns}"
                    );
                    tokio::time::sleep(Duration::from_millis(100)).await;
                }
                Err(e) => panic!("open {ns}: {e}"),
            }
        }
    }

    async fn create_person(state: &NamespaceState, name: &str) {
        let q = format!("CREATE (:Person {{name: '{name}'}})");
        let parsed = cypher_parse(&q).expect("parse");
        let mut w = state.writer.lock().await;
        let catalog = StatsCatalog::from_manifest(&w.snapshot().manifest().manifest);
        let plan = build_plan(&parsed, &catalog).expect("plan");
        execute_write(&plan, &mut w, &Params::new())
            .await
            .expect("write");
        state.snapshot.store(w.owned_snapshot());
    }

    async fn count_persons(state: &NamespaceState) -> i64 {
        let parsed = cypher_parse("MATCH (p:Person) RETURN count(p) AS c").expect("parse");
        let snap = state.snapshot.load();
        let catalog = StatsCatalog::from_manifest(&snap.manifest().manifest);
        let plan = build_plan(&parsed, &catalog).expect("plan");
        let borrowed = snap.borrow();
        let rows = execute(&plan, &borrowed, &Params::new())
            .await
            .expect("read");
        match rows.first().and_then(|r| r.get("c")) {
            Some(RuntimeValue::Integer(n)) => *n,
            other => panic!("unexpected count row: {other:?}"),
        }
    }

    async fn join_with_timeout(handles: Vec<tokio::task::JoinHandle<()>>) {
        for h in handles {
            tokio::time::timeout(Duration::from_secs(5), h)
                .await
                .expect("maintenance task did not exit after eviction")
                .expect("maintenance task panicked");
        }
    }

    /// A relief flush asked for under memory pressure runs in every
    /// namespace but one whose own node/edge merge is preparing: one tenant's
    /// long merge no longer keeps every other tenant's memtable in memory.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_long_merge_holds_back_only_its_own_namespace_relief_flush() {
        let maint = MaintenanceConfig {
            flush_interval: Duration::from_secs(3600),
            ..MaintenanceConfig::default()
        };
        let (store, _) = namidb_storage::parse_uri("memory://registry-relief-per-ns").unwrap();
        let metrics = Metrics::new(env!("CARGO_PKG_VERSION"), Duration::ZERO);
        let reg = NamespaceRegistry::new(store, String::new(), 8, Duration::ZERO, metrics, maint);
        let merging = reg.get_or_open("merging").await.expect("open merging");
        let idle = reg.get_or_open("idle").await.expect("open idle");
        create_person(&merging, "ada").await;
        create_person(&idle, "grace").await;
        let _prepare = merging.compaction_scheduler.enter_long_prepare();
        let skipped_before = crate::memory::relief_flushes_skipped();
        let deadline = Instant::now() + Duration::from_secs(10);
        while idle.writer.lock().await.memtable_bytes() > 0 {
            assert!(
                Instant::now() < deadline,
                "the other namespace never answered the relief flush"
            );
            crate::memory::request_pressure_flush();
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        // Keep asking for a while: the merging namespace's loop has had
        // every chance to answer.
        for _ in 0..15 {
            crate::memory::request_pressure_flush();
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert!(
            merging.writer.lock().await.memtable_bytes() > 0,
            "the merging namespace keeps its memtable while its merge prepares"
        );
        assert!(crate::memory::relief_flushes_skipped() > skipped_before);
    }

    /// Eviction must stop BOTH maintenance loops (they used to run forever,
    /// pinning the state) and release every long-lived reference to the
    /// evicted `NamespaceState`.
    #[tokio::test]
    async fn eviction_stops_maintenance_and_releases_the_state() {
        let maint = MaintenanceConfig {
            flush_interval: Duration::from_millis(20),
            compaction_interval: Duration::from_millis(20),
            ..MaintenanceConfig::default()
        };
        let reg = evicting_registry("registry-evict-cancel", maint);
        let acme = reg.get_or_open("acme").await.expect("open acme");
        let handles = acme.take_maintenance_handles();
        assert_eq!(handles.len(), 2, "flush + compaction tasks spawn");

        let _beta = open_evicting(&reg, "beta").await;
        assert_eq!(reg.len().await, 1, "acme was evicted");

        // Without the cancel signal both loops spin forever and this joins
        // time out.
        join_with_timeout(handles).await;

        // With the tasks gone and the registry entry removed, the test's
        // clone is the only remaining reference: the writer, memtable, and
        // caches of the evicted state are released, not leaked.
        assert_eq!(
            Arc::strong_count(&acme),
            1,
            "evicted NamespaceState is still referenced somewhere"
        );
    }

    /// A pinned snapshot (a Bolt read transaction) keeps its namespace from
    /// being evicted and reopened under it; once it drops, eviction resumes.
    #[tokio::test]
    async fn pinned_reader_keeps_its_namespace_from_eviction() {
        let reg = evicting_registry("registry-evict-pinned", MaintenanceConfig::default());
        let acme = reg.get_or_open("acme").await.expect("open acme");
        let pinned = acme.snapshot.load();

        tokio::time::sleep(Duration::from_millis(1100)).await;
        assert!(
            matches!(
                reg.get_or_open("beta").await,
                Err(RegistryError::AtCapacity)
            ),
            "a namespace with a live reader must not be evicted"
        );

        drop(pinned);
        let _beta = open_evicting(&reg, "beta").await;
        assert!(acme.is_retired(), "acme is evicted once nobody reads it");
    }

    /// Acked writes survive evict + reopen. They are WAL-committed before
    /// the ack, so dropping the memtable on evict loses nothing: the long
    /// maintenance intervals here guarantee nothing was flushed to SSTs,
    /// and reopen recovers the writes purely from WAL replay.
    #[tokio::test]
    async fn evicted_namespace_retains_acked_writes_on_reopen() {
        let maint = MaintenanceConfig {
            flush_interval: Duration::from_secs(3600),
            compaction_interval: Duration::from_secs(3600),
            ..MaintenanceConfig::default()
        };
        let reg = evicting_registry("registry-evict-durability", maint);
        let acme = reg.get_or_open("acme").await.expect("open acme");
        for name in ["ada", "grace", "edsger"] {
            create_person(&acme, name).await;
        }
        let handles = acme.take_maintenance_handles();
        drop(acme);

        let _beta = open_evicting(&reg, "beta").await;
        join_with_timeout(handles).await;

        let reopened = open_evicting(&reg, "acme").await;
        assert_eq!(
            count_persons(&reopened).await,
            3,
            "acked writes were lost across evict/reopen"
        );
    }

    /// 3.7: an evicted namespace sends the advisory `current.json` PUT its
    /// last commit still owed, so the next open of the namespace resolves
    /// its pointer from the advisory instead of walking forward.
    #[tokio::test]
    async fn eviction_settles_the_owed_advisory() {
        use object_store::ObjectStoreExt;
        let maint = MaintenanceConfig {
            flush_interval: Duration::from_secs(3600),
            compaction_interval: Duration::from_secs(3600),
            ..MaintenanceConfig::default()
        };
        let reg = evicting_registry("registry-evict-advisory", maint);
        let acme = reg.get_or_open("acme").await.expect("open acme");
        for name in ["ada", "grace"] {
            create_person(&acme, name).await;
        }
        assert!(acme
            .writer
            .lock()
            .await
            .manifest_store()
            .has_pending_advisory());
        let handles = acme.take_maintenance_handles();
        drop(acme);

        let _beta = open_evicting(&reg, "beta").await;
        join_with_timeout(handles).await;

        let paths = NamespacePaths::new("", NamespaceId::new("acme").unwrap());
        let current = ManifestStore::new(reg.store.clone(), paths.clone())
            .load_current()
            .await
            .unwrap();
        let advisory = reg
            .store
            .get(&paths.current_pointer())
            .await
            .unwrap()
            .bytes()
            .await
            .unwrap();
        let advisory: namidb_storage::manifest::ManifestPointer =
            serde_json::from_slice(&advisory).unwrap();
        assert_eq!(advisory.version, current.pointer.version);
    }

    /// After evict + reopen the new incarnation is the only writer — the
    /// old maintenance tasks are gone, so its writes succeed with no
    /// fencing churn from a zombie sibling.
    #[tokio::test]
    async fn reopened_namespace_accepts_writes_after_evict() {
        let maint = MaintenanceConfig {
            flush_interval: Duration::from_millis(20),
            compaction_interval: Duration::from_millis(20),
            ..MaintenanceConfig::default()
        };
        let reg = evicting_registry("registry-evict-reopen", maint);
        let acme = reg.get_or_open("acme").await.expect("open acme");
        create_person(&acme, "before-evict").await;
        let handles = acme.take_maintenance_handles();
        drop(acme);

        let _beta = open_evicting(&reg, "beta").await;
        join_with_timeout(handles).await;

        let reopened = open_evicting(&reg, "acme").await;
        create_person(&reopened, "after-evict").await;
        assert_eq!(
            count_persons(&reopened).await,
            2,
            "the reopened namespace must see the pre-evict write and accept new ones"
        );
    }

    /// Eviction publishes retirement before waiting for the old writer and
    /// cannot open the replacement until every already-active write has left
    /// that mutex. This ordering makes post-lock retirement validation
    /// sufficient for stale Arc clones.
    #[tokio::test]
    async fn eviction_retires_and_quiesces_writer_before_replacement() {
        let reg = Arc::new(evicting_registry(
            "registry-evict-quiesce",
            MaintenanceConfig::default(),
        ));
        let acme = reg.get_or_open("acme").await.expect("open acme");

        // `idle_timeout=0` still requires a positive whole-second idle age.
        tokio::time::sleep(Duration::from_millis(1_100)).await;

        // Model a foreground write that acquired the old incarnation before
        // eviction. The replacement opener must stop after setting retired
        // and wait for this guard.
        let active_write = acme.writer.lock().await;
        let opener_registry = Arc::clone(&reg);
        let opener = tokio::spawn(async move { opener_registry.get_or_open("beta").await });

        tokio::time::timeout(Duration::from_secs(5), async {
            while !acme.is_retired() {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("eviction never retired the old incarnation");
        assert!(
            !opener.is_finished(),
            "replacement opened before the old writer was quiescent"
        );

        drop(active_write);
        let beta = tokio::time::timeout(Duration::from_secs(5), opener)
            .await
            .expect("replacement opener stayed blocked")
            .expect("replacement opener task panicked")
            .expect("open beta");
        assert_eq!(beta.namespace, "beta");
        assert!(acme.is_retired());
    }

    /// Evicting a namespace must eagerly reclaim its entries from the
    /// process-wide shared caches: their budgets are global, so a dropped
    /// tenant's CSRs / NodeViews / decoded SST side-state would otherwise
    /// squat inside the shared budgets until eviction pressure. Sibling
    /// namespaces' entries must survive untouched.
    #[tokio::test]
    async fn eviction_prunes_shared_caches() {
        // Asserts exact values of process-global state that other tests of this
        // binary change: runs alone in a process of its own.
        if !crate::test_process::run_in_own_process(module_path!(), "eviction_prunes_shared_caches")
        {
            return;
        }
        use namidb_core::NodeId;
        use namidb_storage::{
            shared_adjacency_cache, shared_node_cache, shared_sst_cache, AdjacencyKey,
            EdgeAdjacency, EdgeDirection, EdgeStreamBundle, NodeCacheKey,
        };

        // Namespace names unique to this test — the caches are shared with
        // every other test in this binary.
        let evicted_ns = "cache-prune-acme";
        let kept_ns = "cache-prune-keep";

        let reg = evicting_registry("registry-evict-prune", MaintenanceConfig::default());
        let acme = reg.get_or_open(evicted_ns).await.expect("open acme");
        let handles = acme.take_maintenance_handles();
        drop(acme);

        // Tag entries for the soon-to-be-evicted namespace and a sibling.
        // The registry root is "" here, so the prefix is the bare name.
        let node_cache = shared_node_cache().expect("node cache on by default");
        // Whole-CSR adjacency retention is an explicit opt-in
        // (`NAMIDB_ADJACENCY`); its per-namespace pruning has direct unit
        // coverage in `adjacency::prune_namespace_removes_only_that_namespace`.
        // When a host opts in, this test also proves the registry wiring.
        let adj_cache = shared_adjacency_cache();
        let sst_cache = shared_sst_cache().expect("sst cache on by default");
        for ns in [evicted_ns, kept_ns] {
            node_cache.insert(NodeCacheKey::new(ns, 1, "Person", NodeId::new()), None);
            if let Some(adj_cache) = adj_cache.as_ref() {
                adj_cache
                    .get_or_build(
                        AdjacencyKey::new(ns, 1, "KNOWS", EdgeDirection::Forward),
                        || async {
                            Ok(EdgeAdjacency::empty(
                                "KNOWS".to_string(),
                                EdgeDirection::Forward,
                                1,
                            ))
                        },
                    )
                    .await
                    .expect("seed adjacency entry");
            }
            let sst_path = format!("{ns}/sst/level0/seed.csr");
            // Model the real commit order: the manifest publishes its exact
            // live paths before a subsequent read can populate decoded
            // side-state. An empty manifest is intentionally deny-all.
            sst_cache.retain_paths(ns, &std::collections::HashSet::from([sst_path.clone()]));
            sst_cache.insert_edge_streams(
                sst_path,
                std::sync::Arc::new(EdgeStreamBundle {
                    overflow: None,
                    declared: Vec::new(),
                }),
            );
        }
        assert_eq!(node_cache.namespace_entries(evicted_ns), 1);
        if let Some(adj_cache) = adj_cache.as_ref() {
            assert_eq!(adj_cache.namespace_entries(evicted_ns), 1);
        }
        assert_eq!(sst_cache.namespace_side_entries(evicted_ns), 1);

        // Force the eviction (max_namespaces = 1).
        let _beta = open_evicting(&reg, "cache-prune-beta").await;
        join_with_timeout(handles).await;

        let mut evicted = vec![
            ("node", node_cache.namespace_entries(evicted_ns)),
            ("sst side-map", sst_cache.namespace_side_entries(evicted_ns)),
        ];
        let mut kept = vec![
            ("node", node_cache.namespace_entries(kept_ns)),
            ("sst side-map", sst_cache.namespace_side_entries(kept_ns)),
        ];
        if let Some(adj_cache) = adj_cache.as_ref() {
            evicted.push(("adjacency", adj_cache.namespace_entries(evicted_ns)));
            kept.push(("adjacency", adj_cache.namespace_entries(kept_ns)));
        }
        for (what, count) in evicted {
            assert_eq!(count, 0, "{what} entries of the evicted namespace linger");
        }
        for (what, count) in kept {
            assert_eq!(
                count, 1,
                "{what} entries of a sibling namespace were evicted"
            );
        }
    }

    /// Holds every PUT under `prefix` until released, so a cold open of that
    /// namespace (its epoch claim writes a manifest) hangs mid-open.
    #[derive(Debug)]
    struct HoldPutsUnder {
        inner: Arc<dyn ObjectStore>,
        prefix: String,
        held: tokio::sync::Notify,
        release: tokio::sync::Semaphore,
    }

    impl std::fmt::Display for HoldPutsUnder {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "HoldPutsUnder({})", self.inner)
        }
    }

    #[async_trait::async_trait]
    impl ObjectStore for HoldPutsUnder {
        async fn put_opts(
            &self,
            location: &object_store::path::Path,
            payload: object_store::PutPayload,
            opts: object_store::PutOptions,
        ) -> object_store::Result<object_store::PutResult> {
            if location.as_ref().starts_with(&self.prefix) {
                self.held.notify_one();
                let _permit = self.release.acquire().await.expect("semaphore closed");
            }
            self.inner.put_opts(location, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &object_store::path::Path,
            opts: object_store::PutMultipartOptions,
        ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }

        async fn get_opts(
            &self,
            location: &object_store::path::Path,
            options: object_store::GetOptions,
        ) -> object_store::Result<object_store::GetResult> {
            self.inner.get_opts(location, options).await
        }

        fn list(
            &self,
            prefix: Option<&object_store::path::Path>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>>
        {
            self.inner.list(prefix)
        }

        async fn list_with_delimiter(
            &self,
            prefix: Option<&object_store::path::Path>,
        ) -> object_store::Result<object_store::ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }

        async fn copy_opts(
            &self,
            from: &object_store::path::Path,
            to: &object_store::path::Path,
            options: object_store::CopyOptions,
        ) -> object_store::Result<()> {
            self.inner.copy_opts(from, to, options).await
        }

        fn delete_stream(
            &self,
            locations: futures::stream::BoxStream<
                'static,
                object_store::Result<object_store::path::Path>,
            >,
        ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::path::Path>>
        {
            self.inner.delete_stream(locations)
        }
    }

    /// A cold open stuck on the object store must not block other tenants:
    /// open namespaces keep resolving and other cold namespaces still open.
    /// Concurrent requests for the stuck namespace share its one open.
    #[tokio::test]
    async fn slow_open_does_not_block_other_namespaces() {
        let store = Arc::new(HoldPutsUnder {
            inner: Arc::new(object_store::memory::InMemory::new()),
            prefix: "slow/".to_string(),
            held: tokio::sync::Notify::new(),
            release: tokio::sync::Semaphore::new(0),
        });
        let metrics = Metrics::new(env!("CARGO_PKG_VERSION"), Duration::ZERO);
        let reg = Arc::new(NamespaceRegistry::new(
            store.clone(),
            String::new(),
            0,
            Duration::from_secs(3600),
            metrics,
            MaintenanceConfig::default(),
        ));
        let warm = reg.get_or_open("warm").await.expect("open warm");

        let first = tokio::spawn({
            let reg = Arc::clone(&reg);
            async move { reg.get_or_open("slow").await }
        });
        store.held.notified().await;
        let second = tokio::spawn({
            let reg = Arc::clone(&reg);
            async move { reg.get_or_open("slow").await }
        });

        let again = tokio::time::timeout(Duration::from_secs(2), reg.get_or_open("warm"))
            .await
            .expect("an open namespace waited on another namespace's cold open")
            .expect("warm");
        assert!(Arc::ptr_eq(&warm, &again));
        tokio::time::timeout(Duration::from_secs(5), reg.get_or_open("other"))
            .await
            .expect("a cold open waited on another namespace's cold open")
            .expect("other");
        assert!(!first.is_finished() && !second.is_finished());

        store.release.add_permits(1_000);
        let first = first.await.unwrap().expect("slow");
        let second = second.await.unwrap().expect("slow");
        assert!(
            Arc::ptr_eq(&first, &second),
            "one namespace must get exactly one writer"
        );
        assert_eq!(reg.len().await, 3);
    }

    /// An admin restore reserves its target: nothing opens the namespace
    /// while the guard lives, the reservation is exclusive, an open (or
    /// opening) namespace cannot be reserved, and dropping the guard lets the
    /// namespace open normally.
    #[tokio::test]
    async fn restore_guard_blocks_opens_until_dropped() {
        let (store, _) = namidb_storage::parse_uri("memory://restore-guard").unwrap();
        let metrics = Metrics::new(env!("CARGO_PKG_VERSION"), Duration::ZERO);
        let reg = NamespaceRegistry::new(
            store,
            String::new(),
            0,
            Duration::from_secs(3600),
            metrics,
            MaintenanceConfig::default(),
        );

        let guard = reg.begin_restore("fresh").await.expect("fresh target");
        assert_eq!(guard.paths.namespace().as_str(), "fresh");
        assert!(matches!(
            reg.get_or_open("fresh").await,
            Err(RegistryError::Unavailable(_))
        ));
        assert!(matches!(
            reg.begin_restore("fresh").await,
            Err(RestoreRefusal::InUse(_))
        ));
        // Other namespaces are unaffected.
        reg.get_or_open("other").await.expect("other");
        drop(guard);
        reg.get_or_open("fresh").await.expect("open after restore");

        assert!(matches!(
            reg.begin_restore("fresh").await,
            Err(RestoreRefusal::InUse(_))
        ));
        assert!(matches!(
            reg.begin_restore("bad/name").await,
            Err(RestoreRefusal::InvalidNamespace(_))
        ));
        assert_eq!(reg.len().await, 2);
    }

    /// A slot left by a cancelled opener holds no state; it must not block a
    /// restore (an uncapped registry never evicts it).
    #[tokio::test]
    async fn restore_reclaims_a_cancelled_open_slot() {
        let (store, _) = namidb_storage::parse_uri("memory://restore-cancelled").unwrap();
        let metrics = Metrics::new(env!("CARGO_PKG_VERSION"), Duration::ZERO);
        let reg = NamespaceRegistry::new(
            store,
            String::new(),
            0,
            Duration::from_secs(3600),
            metrics,
            MaintenanceConfig::default(),
        );
        drop(reg.insert_slot("abandoned").await.expect("slot"));
        assert!(reg.sessions.read().await.contains_key("abandoned"));
        let guard = reg
            .begin_restore("abandoned")
            .await
            .expect("an abandoned slot is not an open namespace");
        assert!(!reg.sessions.read().await.contains_key("abandoned"));
        drop(guard);
    }

    // 3.6 o: deferred writer claim and the pre-open without a LIST.

    /// Gates a namespace's pointer creates (holds or fails them) and counts
    /// LISTs, for the deferred-claim tests.
    #[derive(Debug)]
    struct ClaimGate {
        inner: Arc<dyn ObjectStore>,
        /// Pointer creates under this prefix are gated.
        pointer_prefix: String,
        hold: std::sync::atomic::AtomicBool,
        released: tokio::sync::Notify,
        fail_remaining: std::sync::atomic::AtomicUsize,
        lists: std::sync::Mutex<Vec<String>>,
    }

    impl ClaimGate {
        fn new(namespace: &str) -> Arc<Self> {
            Arc::new(Self {
                inner: Arc::new(object_store::memory::InMemory::new()),
                pointer_prefix: format!("{namespace}/manifest/pointer/"),
                hold: std::sync::atomic::AtomicBool::new(false),
                released: tokio::sync::Notify::new(),
                fail_remaining: std::sync::atomic::AtomicUsize::new(0),
                lists: std::sync::Mutex::new(Vec::new()),
            })
        }

        fn release(&self) {
            self.hold.store(false, std::sync::atomic::Ordering::SeqCst);
            self.released.notify_waiters();
        }
    }

    impl std::fmt::Display for ClaimGate {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "ClaimGate({})", self.inner)
        }
    }

    #[async_trait::async_trait]
    impl ObjectStore for ClaimGate {
        async fn put_opts(
            &self,
            location: &object_store::path::Path,
            payload: object_store::PutPayload,
            opts: object_store::PutOptions,
        ) -> object_store::Result<object_store::PutResult> {
            use std::sync::atomic::Ordering;
            if location.as_ref().starts_with(&self.pointer_prefix) {
                while self.hold.load(Ordering::SeqCst) {
                    let released = self.released.notified();
                    if !self.hold.load(Ordering::SeqCst) {
                        break;
                    }
                    released.await;
                }
                let mut remaining = self.fail_remaining.load(Ordering::SeqCst);
                let mut fail = false;
                while remaining > 0 {
                    match self.fail_remaining.compare_exchange(
                        remaining,
                        remaining - 1,
                        Ordering::SeqCst,
                        Ordering::SeqCst,
                    ) {
                        Ok(_) => {
                            fail = true;
                            break;
                        }
                        Err(now) => remaining = now,
                    }
                }
                if fail {
                    return Err(object_store::Error::Generic {
                        store: "ClaimGate",
                        source: "injected pointer create failure".into(),
                    });
                }
            }
            self.inner.put_opts(location, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &object_store::path::Path,
            opts: object_store::PutMultipartOptions,
        ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }

        async fn get_opts(
            &self,
            location: &object_store::path::Path,
            options: object_store::GetOptions,
        ) -> object_store::Result<object_store::GetResult> {
            self.inner.get_opts(location, options).await
        }

        fn list(
            &self,
            prefix: Option<&object_store::path::Path>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>>
        {
            self.lists
                .lock()
                .unwrap()
                .push(prefix.map(|p| p.as_ref().to_string()).unwrap_or_default());
            self.inner.list(prefix)
        }

        async fn list_with_delimiter(
            &self,
            prefix: Option<&object_store::path::Path>,
        ) -> object_store::Result<object_store::ListResult> {
            self.lists
                .lock()
                .unwrap()
                .push(prefix.map(|p| p.as_ref().to_string()).unwrap_or_default());
            self.inner.list_with_delimiter(prefix).await
        }

        async fn copy_opts(
            &self,
            from: &object_store::path::Path,
            to: &object_store::path::Path,
            options: object_store::CopyOptions,
        ) -> object_store::Result<()> {
            self.inner.copy_opts(from, to, options).await
        }

        fn delete_stream(
            &self,
            locations: futures::stream::BoxStream<
                'static,
                object_store::Result<object_store::path::Path>,
            >,
        ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::path::Path>>
        {
            self.inner.delete_stream(locations)
        }
    }

    fn gate_registry(store: Arc<ClaimGate>) -> NamespaceRegistry {
        let metrics = Metrics::new(env!("CARGO_PKG_VERSION"), Duration::ZERO);
        NamespaceRegistry::new(
            store,
            String::new(),
            0,
            Duration::from_secs(3600),
            metrics,
            MaintenanceConfig::default(),
        )
    }

    /// Seed `namespace` with `persons` committed (unflushed: WAL tail only)
    /// rows, through a writer that is gone again.
    async fn seed_persons(store: &Arc<ClaimGate>, namespace: &str, persons: usize) {
        let inner: Arc<dyn ObjectStore> = store.clone();
        let reg = gate_registry(Arc::clone(store));
        let state = reg.get_or_open(namespace).await.expect("seed open");
        for i in 0..persons {
            create_person(&state, &format!("p{i}")).await;
        }
        drop(state);
        drop(reg);
        let _ = inner;
    }

    #[tokio::test]
    async fn reads_are_served_while_the_deferred_claim_is_pending() {
        let gate = ClaimGate::new("acme");
        seed_persons(&gate, "acme", 2).await;
        let deferred_before =
            crate::metrics::namespace_claims(crate::metrics::NamespaceClaimOutcome::Deferred);
        gate.hold.store(true, std::sync::atomic::Ordering::SeqCst);
        let reg = gate_registry(Arc::clone(&gate));
        let state = tokio::time::timeout(Duration::from_secs(5), reg.get_or_open("acme"))
            .await
            .expect("the open must not wait for the writer claim")
            .expect("open");
        // The WAL tail is visible before the claim.
        assert_eq!(count_persons(&state).await, 2);
        // A write queues behind the claim.
        let writer = tokio::spawn({
            let state = Arc::clone(&state);
            async move { create_person(&state, "late").await }
        });
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert!(!writer.is_finished(), "a write must wait for the claim");
        // Reads keep being served meanwhile.
        assert_eq!(count_persons(&state).await, 2);
        gate.release();
        tokio::time::timeout(Duration::from_secs(5), writer)
            .await
            .expect("the write proceeds once the claim lands")
            .expect("write");
        assert_eq!(count_persons(&state).await, 3);
        assert!(state.writer.lock().await.is_claimed());
        assert!(
            crate::metrics::namespace_claims(crate::metrics::NamespaceClaimOutcome::Deferred)
                > deferred_before
        );
    }

    #[tokio::test]
    async fn a_failing_deferred_claim_retires_the_incarnation_and_reopens() {
        let gate = ClaimGate::new("acme");
        seed_persons(&gate, "acme", 1).await;
        gate.fail_remaining.store(
            DEFERRED_CLAIM_ATTEMPTS as usize,
            std::sync::atomic::Ordering::SeqCst,
        );
        let reg = gate_registry(Arc::clone(&gate));
        let first = reg.get_or_open("acme").await.expect("open");
        assert_eq!(count_persons(&first).await, 1);
        let deadline = Instant::now() + Duration::from_secs(10);
        while !first.is_retired() {
            assert!(
                Instant::now() < deadline,
                "the failed claim never retired the state"
            );
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert!(!first.writer.lock().await.is_claimed());
        assert!(reg.get_if_open("acme").await.is_none());
        // The next request opens afresh and claims.
        let second = reg.get_or_open("acme").await.expect("reopen");
        assert!(!Arc::ptr_eq(&first, &second));
        create_person(&second, "after").await;
        assert!(second.writer.lock().await.is_claimed());
        assert_eq!(count_persons(&second).await, 2);
        assert_eq!(reg.len().await, 1);
    }

    #[tokio::test]
    async fn pre_open_of_a_missing_namespace_creates_nothing_and_leaves_no_slot() {
        let gate = ClaimGate::new("ghost");
        let reg = gate_registry(Arc::clone(&gate));
        assert!(reg.open_existing("ghost").await.expect("probe").is_none());
        assert_eq!(reg.len().await, 0);
        let mut objects = gate.inner.list(None);
        use futures::StreamExt;
        assert!(objects.next().await.is_none(), "nothing may be written");
    }

    #[tokio::test]
    async fn pre_open_does_not_list_the_manifest_directory() {
        let gate = ClaimGate::new("acme");
        seed_persons(&gate, "acme", 1).await;
        gate.lists.lock().unwrap().clear();
        let reg = gate_registry(Arc::clone(&gate));
        let state = reg
            .open_existing("acme")
            .await
            .expect("pre-open")
            .expect("exists");
        // Wait for the background claim.
        assert!(state.writer.lock().await.is_claimed());
        let lists = gate.lists.lock().unwrap().clone();
        assert!(
            !lists.iter().any(|prefix| prefix.contains("manifest")),
            "the open path must not LIST manifest objects: {lists:?}"
        );
        assert_eq!(count_persons(&state).await, 1);
    }

    #[tokio::test]
    async fn pre_open_refuses_a_namespace_being_restored() {
        let gate = ClaimGate::new("fresh");
        let reg = gate_registry(Arc::clone(&gate));
        let guard = reg.begin_restore("fresh").await.expect("reserve");
        assert!(matches!(
            reg.open_existing("fresh").await,
            Err(RegistryError::Unavailable(_))
        ));
        drop(guard);
        assert!(reg.open_existing("fresh").await.expect("probe").is_none());
    }

    // ---- engine deletion guards (G1, G2, G6) ----

    /// Delegating store that counts requests by kind (LIST, PUT, GET/HEAD,
    /// DELETE) and can fail the clock probe's PUT.
    #[derive(Debug, Default)]
    struct GuardStore {
        inner: Option<Arc<dyn ObjectStore>>,
        fail_probe: std::sync::atomic::AtomicBool,
        lists: std::sync::Mutex<Vec<String>>,
        puts: std::sync::atomic::AtomicUsize,
        gets: std::sync::atomic::AtomicUsize,
        deletes: Arc<std::sync::atomic::AtomicUsize>,
    }

    impl GuardStore {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                inner: Some(Arc::new(object_store::memory::InMemory::new())),
                ..Default::default()
            })
        }

        fn inner(&self) -> &Arc<dyn ObjectStore> {
            self.inner.as_ref().expect("inner store")
        }

        fn reset(&self) {
            use std::sync::atomic::Ordering;
            self.lists.lock().unwrap().clear();
            self.puts.store(0, Ordering::SeqCst);
            self.gets.store(0, Ordering::SeqCst);
            self.deletes.store(0, Ordering::SeqCst);
        }

        fn lists_under(&self, needle: &str) -> usize {
            self.lists
                .lock()
                .unwrap()
                .iter()
                .filter(|prefix| prefix.contains(needle))
                .count()
        }
    }

    impl std::fmt::Display for GuardStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "GuardStore")
        }
    }

    #[async_trait::async_trait]
    impl ObjectStore for GuardStore {
        async fn put_opts(
            &self,
            location: &object_store::path::Path,
            payload: object_store::PutPayload,
            opts: object_store::PutOptions,
        ) -> object_store::Result<object_store::PutResult> {
            use std::sync::atomic::Ordering;
            self.puts.fetch_add(1, Ordering::SeqCst);
            if self.fail_probe.load(Ordering::SeqCst)
                && location.as_ref().ends_with("/gc/clock-probe")
            {
                return Err(object_store::Error::Generic {
                    store: "GuardStore",
                    source: "injected clock probe failure".into(),
                });
            }
            self.inner().put_opts(location, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &object_store::path::Path,
            opts: object_store::PutMultipartOptions,
        ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
            self.puts.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            self.inner().put_multipart_opts(location, opts).await
        }

        async fn get_opts(
            &self,
            location: &object_store::path::Path,
            options: object_store::GetOptions,
        ) -> object_store::Result<object_store::GetResult> {
            self.gets.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            self.inner().get_opts(location, options).await
        }

        fn list(
            &self,
            prefix: Option<&object_store::path::Path>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>>
        {
            self.lists
                .lock()
                .unwrap()
                .push(prefix.map(|p| p.as_ref().to_string()).unwrap_or_default());
            self.inner().list(prefix)
        }

        async fn list_with_delimiter(
            &self,
            prefix: Option<&object_store::path::Path>,
        ) -> object_store::Result<object_store::ListResult> {
            self.lists
                .lock()
                .unwrap()
                .push(prefix.map(|p| p.as_ref().to_string()).unwrap_or_default());
            self.inner().list_with_delimiter(prefix).await
        }

        async fn copy_opts(
            &self,
            from: &object_store::path::Path,
            to: &object_store::path::Path,
            options: object_store::CopyOptions,
        ) -> object_store::Result<()> {
            self.puts.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            self.inner().copy_opts(from, to, options).await
        }

        fn delete_stream(
            &self,
            locations: futures::stream::BoxStream<
                'static,
                object_store::Result<object_store::path::Path>,
            >,
        ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::path::Path>>
        {
            use futures::StreamExt;
            let deletes = Arc::clone(&self.deletes);
            self.inner()
                .delete_stream(locations)
                .inspect(move |_| {
                    deletes.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                })
                .boxed()
        }
    }

    fn guard_registry(
        store: Arc<GuardStore>,
        maintenance: MaintenanceConfig,
        guards: crate::maintenance::SweepGuards,
        clock: crate::maintenance::LocalClock,
    ) -> NamespaceRegistry {
        let metrics = Metrics::new(env!("CARGO_PKG_VERSION"), Duration::ZERO);
        NamespaceRegistry::new(
            store,
            String::new(),
            0,
            Duration::from_secs(3600),
            metrics,
            maintenance,
        )
        .with_sweep_guards(guards, clock)
    }

    fn guard_maintenance(retention: Duration, min_age: Duration) -> MaintenanceConfig {
        MaintenanceConfig {
            compaction_interval: Duration::from_secs(300),
            sweep_min_age: min_age,
            sweep_superseded_min_age: min_age,
            sweep_delete: true,
            restore_point_retention: retention,
            ..MaintenanceConfig::default()
        }
    }

    /// G1 over the multi-tenant route: an admin sweep sent while the
    /// namespace's deferred writer claim is still pending waits for it (here
    /// the claim's pointer create is held), answers 503 `writer_not_claimed`
    /// after the bound, deletes nothing and writes no probe; once the claim
    /// lands the same request runs and reports.
    #[tokio::test(start_paused = true)]
    async fn multi_tenant_admin_sweep_waits_for_the_deferred_claim() {
        use object_store::ObjectStoreExt;
        use tower::ServiceExt;
        let gate = ClaimGate::new("acme");
        seed_persons(&gate, "acme", 2).await;
        let inner: Arc<dyn ObjectStore> = gate.inner.clone();
        let orphan = object_store::path::Path::from("acme/sst/level0/planted-orphan.parquet");
        inner
            .put(&orphan, object_store::PutPayload::from_static(b"orphan"))
            .await
            .unwrap();
        gate.hold.store(true, std::sync::atomic::Ordering::SeqCst);
        let metrics = Metrics::new(env!("CARGO_PKG_VERSION"), Duration::ZERO);
        let registry = Arc::new(NamespaceRegistry::new(
            gate.clone(),
            String::new(),
            0,
            Duration::from_secs(3600),
            metrics.clone(),
            MaintenanceConfig::default(),
        ));
        let shared = crate::shared::SharedAppState::new_with_memory(
            registry,
            Arc::new(crate::auth::AuthConfig::open()),
            metrics.clone(),
            Duration::ZERO,
            Duration::ZERO,
            0,
            0,
            Duration::ZERO,
            0,
            0,
            Arc::new(crate::memory::MemoryGovernor::new(0)),
            Duration::ZERO,
            "acme".into(),
        );
        let app = crate::build_multi_tenant_router(shared);
        let sweep = || {
            let app = app.clone();
            async move {
                app.oneshot(
                    axum::http::Request::builder()
                        .method("POST")
                        .uri("/acme/v0/admin/sweep")
                        .body(axum::body::Body::from("{\"min_age_secs\": 0}"))
                        .unwrap(),
                )
                .await
                .unwrap()
            }
        };
        let refused = sweep().await;
        assert_eq!(
            refused.status(),
            axum::http::StatusCode::SERVICE_UNAVAILABLE
        );
        let body = axum::body::to_bytes(refused.into_body(), usize::MAX)
            .await
            .unwrap();
        let body: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(body["error"], "writer_not_claimed");
        assert!(inner.head(&orphan).await.is_ok());
        assert!(inner
            .head(&object_store::path::Path::from("acme/gc/clock-probe"))
            .await
            .is_err());

        let waiting = tokio::spawn(sweep());
        tokio::time::sleep(Duration::from_secs(10)).await;
        assert!(!waiting.is_finished(), "the sweep waits for the claim");
        gate.release();
        let ran = waiting.await.unwrap();
        assert_eq!(ran.status(), axum::http::StatusCode::OK);
        assert!(inner
            .head(&object_store::path::Path::from("acme/gc/clock-probe"))
            .await
            .is_ok());
        assert!(metrics
            .render()
            .contains("namidb_admin_sweep_writer_not_claimed_total 1"));
    }

    /// Seed `namespace` on `store` with three commits, a restore point
    /// window lease opened at the first, a running backup's 15-minute Point
    /// lease and an orphan upload. Returns the window floor version.
    async fn seed_guarded_namespace(store: &Arc<GuardStore>, namespace: &str) -> u64 {
        use object_store::ObjectStoreExt;
        let reg = guard_registry(
            Arc::clone(store),
            MaintenanceConfig::default(),
            crate::maintenance::SweepGuards::default(),
            Default::default(),
        );
        let state = reg.get_or_open(namespace).await.expect("seed open");
        create_person(&state, "p0").await;
        let ms = state.history.clone();
        let lease = namidb_storage::refresh_restore_point_lease_at(
            &ms,
            Duration::from_secs(86_400),
            Duration::from_secs(600),
            chrono::Utc::now(),
        )
        .await
        .unwrap()
        .unwrap();
        create_person(&state, "p1").await;
        create_person(&state, "p2").await;
        let point = namidb_storage::PinLease {
            version: lease.floor.version,
            expires_at_unix: chrono::Utc::now().timestamp() + 900,
            scope: namidb_storage::PinScope::Point,
        };
        ms.store()
            .put(
                &ms.paths().pin_object("backup-running"),
                object_store::PutPayload::from(serde_json::to_vec(&point).unwrap()),
            )
            .await
            .unwrap();
        ms.store()
            .put(
                &ms.paths().sst_object(0, "planted-orphan.parquet"),
                object_store::PutPayload::from_static(b"orphan"),
            )
            .await
            .unwrap();
        drop(state);
        drop(reg);
        lease.floor.version
    }

    /// G2 in the maintenance loop, with the window and a running backup's
    /// lease in place. A host clock 2 days fast or 10 minutes slow, or a
    /// failing probe: no window refresh (the floor and its expiry do not
    /// move), no expired-lease deletion, no sweep, for several ticks. The
    /// same loop with the probe off (`max_clock_skew` 0, the 3.6.0 rule)
    /// and the fast clock advances the floor to current, voids the backup's
    /// lease and deletes the orphan; with the clocks in step it refreshes
    /// the window and sweeps on every tick, keeping the floor and the
    /// lease.
    #[tokio::test(start_paused = true)]
    async fn maintenance_refreshes_and_deletes_nothing_beyond_the_allowed_skew() {
        use futures::StreamExt;
        use object_store::ObjectStoreExt;
        fn fast() -> chrono::DateTime<chrono::Utc> {
            chrono::Utc::now() + chrono::Duration::days(2)
        }
        fn slow() -> chrono::DateTime<chrono::Utc> {
            chrono::Utc::now() - chrono::Duration::minutes(10)
        }
        #[derive(Debug, Clone, Copy, PartialEq)]
        enum Expect {
            Guarded,
            Hazard,
            Swept,
        }
        let on = crate::maintenance::SweepGuards::default();
        let off = crate::maintenance::SweepGuards {
            max_clock_skew: Duration::ZERO,
            ..on
        };
        type Clock = fn() -> chrono::DateTime<chrono::Utc>;
        type Case = (
            &'static str,
            crate::maintenance::SweepGuards,
            Option<Clock>,
            bool,
            Expect,
        );
        // Thin restore points on (zero grace, so a pass that ran could
        // delete at once): the clock guard still refreshes nothing, marks
        // nothing and deletes nothing.
        let thin = crate::maintenance::SweepGuards {
            thin: Some(namidb_storage::ThinOptions {
                grace: Duration::ZERO,
                max_deletes: 50_000,
            }),
            ..on
        };
        let cases: [Case; 8] = [
            ("fast", on, Some(fast), false, Expect::Guarded),
            ("slow", on, Some(slow), false, Expect::Guarded),
            ("probe-fails", on, None, true, Expect::Guarded),
            ("unguarded-fast", off, Some(fast), false, Expect::Hazard),
            ("synced", on, None, false, Expect::Swept),
            ("thin-fast", thin, Some(fast), false, Expect::Guarded),
            ("thin-slow", thin, Some(slow), false, Expect::Guarded),
            ("thin-probe-fails", thin, None, true, Expect::Guarded),
        ];
        for (name, guards, clock, fail_probe, expect) in cases {
            let store = GuardStore::new();
            let floor = seed_guarded_namespace(&store, "acme").await;
            let lease_path =
                object_store::path::Path::from("acme/manifest/pins/restore-points.json");
            let backup_path =
                object_store::path::Path::from("acme/manifest/pins/backup-running.json");
            let orphan = object_store::path::Path::from("acme/sst/level0/planted-orphan.parquet");
            let lease_before = store
                .inner()
                .get(&lease_path)
                .await
                .unwrap()
                .bytes()
                .await
                .unwrap();
            store
                .fail_probe
                .store(fail_probe, std::sync::atomic::Ordering::SeqCst);
            let clock = clock.map_or_else(Default::default, crate::maintenance::LocalClock);
            let reg = guard_registry(
                Arc::clone(&store),
                guard_maintenance(Duration::from_secs(86_400), Duration::ZERO),
                guards,
                clock,
            );
            let state = reg.get_or_open("acme").await.expect("open");
            assert!(state.writer.lock().await.is_claimed());
            store.reset();
            // Open-time refresh plus three ticks.
            tokio::time::sleep(Duration::from_secs(3 * 300 + 30)).await;
            let swept = store.lists_under("acme/sst");
            let lease_after = store
                .inner()
                .get(&lease_path)
                .await
                .unwrap()
                .bytes()
                .await
                .unwrap();
            let held: namidb_storage::PinLease = serde_json::from_slice(&lease_after).unwrap();
            let backup_kept = store.inner().head(&backup_path).await.is_ok();
            let orphan_kept = store.inner().head(&orphan).await.is_ok();
            match expect {
                Expect::Guarded => {
                    assert_eq!(lease_after, lease_before, "{name}: the window moved");
                    assert!(backup_kept, "{name}: the backup's lease was voided");
                    assert!(orphan_kept, "{name}: the sweep deleted");
                    assert_eq!(swept, 0, "{name}: a sweep ran");
                    assert_eq!(
                        store.deletes.load(std::sync::atomic::Ordering::SeqCst),
                        0,
                        "{name}"
                    );
                    let skips = reg
                        .metrics
                        .sweep_skips(crate::metrics::SweepSkip::ClockSkew)
                        + reg
                            .metrics
                            .sweep_skips(crate::metrics::SweepSkip::ProbeFailed);
                    assert!(skips >= 4, "{name}: {skips} skipped cycles");
                    let marks = store
                        .inner()
                        .list(Some(&object_store::path::Path::from("acme/gc/marks")))
                        .count()
                        .await;
                    assert_eq!(marks, 0, "{name}: a thinning mark was written");
                }
                Expect::Hazard => {
                    assert!(held.version > floor, "{name}: the floor stayed at {floor}");
                    assert!(!backup_kept, "{name}: the lease survived");
                    assert!(!orphan_kept, "{name}");
                }
                Expect::Swept => {
                    // The window was refreshed (a new expiry) without moving
                    // its floor, the sweep ran on every tick, and it kept the
                    // backup's lease and the orphan (written inside the
                    // window, so kept by write time).
                    assert_ne!(lease_after, lease_before, "{name}: not refreshed");
                    assert_eq!(held.version, floor, "{name}: the floor moved");
                    assert!(backup_kept, "{name}: the backup's lease was voided");
                    assert!(orphan_kept, "{name}: the orphan inside the window");
                    assert_eq!(swept, 3, "{name}: one sweep per tick");
                }
            }
            state.cancel_and_abort_maintenance().await;
        }
    }

    /// G6 request counting: an idle open namespace, 24 maintenance ticks.
    /// With `every_ticks` 12 the sweep's LISTs (`sst/`, `wal/`, `manifest/`,
    /// `build/`, `manifest/pins/`) fall 8x against `every_ticks` 1 (sweeps on
    /// ticks 1, 12 and 24 instead of all 24), while the window lease is still
    /// refreshed on every tick.
    #[tokio::test(start_paused = true)]
    async fn sweeping_every_twelfth_tick_cuts_the_sweep_lists() {
        use std::sync::atomic::Ordering;
        let mut measured = Vec::new();
        for retention in [Duration::ZERO, Duration::from_secs(7 * 86_400)] {
            for every in [1u32, 12] {
                let store = GuardStore::new();
                seed_guarded_namespace(&store, "idle").await;
                let reg = guard_registry(
                    Arc::clone(&store),
                    guard_maintenance(retention, Duration::from_secs(86_400)),
                    crate::maintenance::SweepGuards {
                        every_ticks: every,
                        ..Default::default()
                    },
                    Default::default(),
                );
                let state = reg.get_or_open("idle").await.expect("open");
                assert!(state.writer.lock().await.is_claimed());
                tokio::time::sleep(Duration::from_secs(25)).await;
                store.reset();
                tokio::time::sleep(Duration::from_secs(24 * 300)).await;
                let sst_lists = store.lists_under("idle/sst");
                let all_lists = store.lists.lock().unwrap().len();
                let puts = store.puts.load(Ordering::SeqCst);
                let gets = store.gets.load(Ordering::SeqCst);
                measured.push((retention.as_secs(), every, sst_lists, all_lists, puts, gets));
                state.cancel_and_abort_maintenance().await;
            }
        }
        eprintln!("retention_secs every sst_lists lists puts gets: {measured:?}");
        for pair in measured.chunks(2) {
            let (_, _, sst_every, lists_every, puts_every, _) = pair[0];
            let (retention, _, sst_twelfth, lists_twelfth, puts_twelfth, _) = pair[1];
            assert_eq!(sst_every, 24, "{measured:?}");
            assert_eq!(sst_twelfth, 3, "{measured:?}");
            assert!(lists_twelfth * 4 <= lists_every, "{measured:?}");
            if retention > 0 {
                // The window lease (and its clock probe) are still written
                // every tick.
                assert!(puts_twelfth >= 2 * 24, "{measured:?}");
            } else {
                assert!(puts_twelfth < puts_every, "{measured:?}");
            }
        }
    }

    /// A compaction a DDL requests on behalf of an evicted
    /// incarnation (the property-index DDL, the search index DDL) starts no
    /// worker, so nothing of the old incarnation runs against its writer.
    #[tokio::test]
    async fn an_owned_compaction_request_starts_nothing_for_a_retired_incarnation() {
        let reg = evicting_registry("owned-compaction-retired", MaintenanceConfig::default());
        let acme = reg.get_or_open("acme").await.expect("open acme");
        acme.mark_retired();
        let started = crate::maintenance::request_owned_compaction(
            &acme.compaction_scheduler,
            crate::metrics::CompactionTrigger::Ddl,
            &acme.writer,
            &acme.snapshot,
            &acme.writer_health,
            &acme.namespace,
            &reg.metrics,
            Some(&acme),
        );
        assert!(!started, "a worker started for a retired incarnation");
        assert!(
            tokio::time::timeout(
                Duration::from_secs(5),
                acme.compaction_scheduler.wait_idle()
            )
            .await
            .is_ok(),
            "the retired incarnation's scheduler has a worker"
        );
    }

    /// The compaction worker a FULLTEXT/VECTOR DDL starts
    /// for the new index's base (3.8) belongs to the incarnation the DDL
    /// ran on. Eviction cancels and joins it like every maintenance task, so
    /// it neither outlives the incarnation nor reopens the retired writer
    /// and fences the replacement.
    #[cfg(feature = "text-index")]
    mod ddl_build_ownership {
        use std::collections::BTreeMap;
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::Arc;
        use std::time::Duration;

        use async_trait::async_trait;
        use namidb_core::{NodeId, Schema, Value};
        use namidb_storage::manifest::TextIndexDescriptor;
        use namidb_storage::NodeWriteRecord;
        use object_store::ObjectStore;
        use tokio::sync::Notify;

        use super::super::*;

        /// Holds the first SST GET after `armed` is set, until `released`.
        #[derive(Debug)]
        struct GateSstGet {
            inner: Arc<dyn ObjectStore>,
            armed: AtomicBool,
            started: Notify,
            release: Notify,
            released: AtomicBool,
        }

        impl std::fmt::Display for GateSstGet {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(f, "GateSstGet({})", self.inner)
            }
        }

        #[async_trait]
        impl ObjectStore for GateSstGet {
            async fn put_opts(
                &self,
                location: &object_store::path::Path,
                payload: object_store::PutPayload,
                opts: object_store::PutOptions,
            ) -> object_store::Result<object_store::PutResult> {
                self.inner.put_opts(location, payload, opts).await
            }
            async fn put_multipart_opts(
                &self,
                location: &object_store::path::Path,
                opts: object_store::PutMultipartOptions,
            ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
                self.inner.put_multipart_opts(location, opts).await
            }
            async fn get_opts(
                &self,
                location: &object_store::path::Path,
                options: object_store::GetOptions,
            ) -> object_store::Result<object_store::GetResult> {
                if location.as_ref().contains("/sst/") && self.armed.swap(false, Ordering::SeqCst) {
                    self.started.notify_one();
                    while !self.released.load(Ordering::SeqCst) {
                        let _ = tokio::time::timeout(
                            Duration::from_millis(50),
                            self.release.notified(),
                        )
                        .await;
                    }
                }
                self.inner.get_opts(location, options).await
            }
            fn list(
                &self,
                prefix: Option<&object_store::path::Path>,
            ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>>
            {
                self.inner.list(prefix)
            }
            async fn list_with_delimiter(
                &self,
                prefix: Option<&object_store::path::Path>,
            ) -> object_store::Result<object_store::ListResult> {
                self.inner.list_with_delimiter(prefix).await
            }
            async fn copy_opts(
                &self,
                from: &object_store::path::Path,
                to: &object_store::path::Path,
                options: object_store::CopyOptions,
            ) -> object_store::Result<()> {
                self.inner.copy_opts(from, to, options).await
            }
            fn delete_stream(
                &self,
                locations: futures::stream::BoxStream<
                    'static,
                    object_store::Result<object_store::path::Path>,
                >,
            ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::path::Path>>
            {
                self.inner.delete_stream(locations)
            }
        }

        async fn load_docs(state: &NamespaceState) {
            for flush in 0..2 {
                let mut writer = state.writer.lock().await;
                for n in 0..50 {
                    writer
                        .upsert_node(
                            "Doc",
                            NodeId::new(),
                            &NodeWriteRecord {
                                properties: BTreeMap::from([(
                                    "body".into(),
                                    Value::Str(format!("pension {flush} {n}")),
                                )]),
                                schema_version: 0,
                                labels: vec![],
                            },
                        )
                        .unwrap();
                }
                writer.commit_batch().await.unwrap();
                writer.flush(Schema::empty()).await.unwrap();
                state.snapshot.store(writer.owned_snapshot());
            }
        }

        /// Only a namespace without live readers is evictable. A
        /// maintenance read of `state` may still be running when the test
        /// evicts it: in a test process shared with other tests, the
        /// process-wide build slots and foreground duty cycle slow such reads
        /// down. Wait for them to end instead of racing them.
        async fn wait_for_no_live_readers(state: &NamespaceState) {
            let quiet_by = tokio::time::Instant::now() + Duration::from_secs(30);
            while state.snapshot.has_live_readers() {
                assert!(
                    tokio::time::Instant::now() < quiet_by,
                    "{:?} still has live readers after 30 s",
                    state.namespace
                );
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        }

        #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
        async fn a_ddl_started_base_build_does_not_outlive_eviction() {
            let (inner, _) = namidb_storage::parse_uri("memory://xconc-evict").unwrap();
            let gate = Arc::new(GateSstGet {
                inner,
                armed: AtomicBool::new(false),
                started: Notify::new(),
                release: Notify::new(),
                released: AtomicBool::new(false),
            });
            let store: Arc<dyn ObjectStore> = gate.clone();
            let metrics = Metrics::new(env!("CARGO_PKG_VERSION"), Duration::ZERO);
            let reg = Arc::new(NamespaceRegistry::new(
                store,
                String::new(),
                1,
                Duration::ZERO,
                metrics,
                MaintenanceConfig::default(),
            ));
            let acme = reg.get_or_open("acme").await.expect("open acme");
            load_docs(&acme).await;
            tokio::time::sleep(Duration::from_millis(300)).await;

            // The DDL, as `apply_create_fulltext_index` runs it, then its
            // base build, owned by this incarnation (as the DDL handlers pass).
            {
                let mut writer = acme.writer.lock().await;
                writer
                    .register_text_index(
                        TextIndexDescriptor::new(
                            "doc_ft".into(),
                            "Doc".into(),
                            vec!["body".into()],
                        ),
                        false,
                    )
                    .await
                    .unwrap();
                writer.start_idle_search_generations().await.unwrap();
                acme.snapshot.store(writer.owned_snapshot());
            }
            gate.armed.store(true, Ordering::SeqCst);
            crate::maintenance::schedule_new_search_index_build(
                &acme.compaction_scheduler,
                &acme.writer,
                &acme.snapshot,
                &acme.writer_health,
                &acme.namespace,
                &reg.metrics,
                Some(&acme),
            );
            tokio::time::timeout(Duration::from_secs(10), gate.started.notified())
                .await
                .expect("the DDL-started pass reaches its first SST GET");
            let old_scheduler = Arc::clone(&acme.compaction_scheduler);

            // Evict acme (cap 1): open beta. Eviction quiesces acme.
            tokio::time::sleep(Duration::from_millis(1_100)).await;
            // The blocked GET holds no reader of acme.
            wait_for_no_live_readers(&acme).await;
            let beta = tokio::time::timeout(Duration::from_secs(10), reg.get_or_open("beta"))
                .await
                .expect("eviction finished while the DDL build is blocked")
                .expect("open beta");
            assert!(acme.is_retired(), "acme was evicted");
            let still_active =
                tokio::time::timeout(Duration::from_millis(500), old_scheduler.wait_idle())
                    .await
                    .is_err();
            assert!(
                !still_active,
                "the DDL-started worker of the retired incarnation outlived eviction"
            );

            // Reopen acme: the replacement incarnation claims the namespace.
            tokio::time::sleep(Duration::from_millis(1_100)).await;
            wait_for_no_live_readers(&beta).await;
            drop(beta);
            let acme2 = tokio::time::timeout(Duration::from_secs(10), reg.get_or_open("acme"))
                .await
                .expect("reopen")
                .expect("reopen acme");
            let old_epoch = acme.writer.lock().await.current_manifest().epoch.as_u64();

            // Release the held GET: the retired incarnation must neither
            // install nor reopen its writer (which would fence the live
            // one). The live incarnation's own maintenance may commit.
            gate.released.store(true, Ordering::SeqCst);
            gate.release.notify_waiters();
            tokio::time::sleep(Duration::from_millis(1_500)).await;
            assert_eq!(
                acme.writer.lock().await.current_manifest().epoch.as_u64(),
                old_epoch,
                "the retired incarnation reopened its writer after its replacement opened"
            );

            // The live incarnation writes, and all 100 documents are there.
            let write = {
                let mut writer = acme2.writer.lock().await;
                writer
                    .upsert_node(
                        "Doc",
                        NodeId::new(),
                        &NodeWriteRecord {
                            properties: BTreeMap::from([(
                                "body".into(),
                                Value::Str("after".into()),
                            )]),
                            schema_version: 0,
                            labels: vec![],
                        },
                    )
                    .unwrap();
                writer.commit_batch().await
            };
            assert!(write.is_ok(), "the live incarnation was fenced: {write:?}");
            let docs = {
                let writer = acme2.writer.lock().await;
                writer.snapshot().scan_label("Doc").await.unwrap().len()
            };
            assert_eq!(docs, 101, "every document survives");
        }
    }
}

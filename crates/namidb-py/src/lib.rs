//! Python bindings for the NamiDB storage engine.
//!
//! See `pyproject.toml` for the maturin build configuration. The
//! published wheel exposes a single top-level module `namidb` whose
//! main entry points are [`Client`] (open/insert/lookup + Cypher) and
//! [`QueryResult`] (cursor over a Cypher result set).

// pyo3 0.22 generates a lot of `Py<T>::into(Py<T>)` shapes inside the
// `#[pymethods]` macro that clippy 1.93 flags as `useless_conversion`.
// Suppress at the module level rather than littering every method.
#![allow(clippy::useless_conversion)]

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};

use chrono::{DateTime, NaiveDate, TimeZone, Utc};
use object_store::ObjectStore;
use pyo3::exceptions::{PyPermissionError, PyRuntimeError, PyRuntimeWarning, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use tokio::runtime::Runtime;
use tokio::sync::Mutex;
use uuid::Uuid;

use namidb_core::{NodeId, Value};
use namidb_query::exec::{NodeValue, RelValue};
use namidb_query::{
    execute_with_limits, execute_write_with_deadline, parse as cypher_parse, plan as build_plan,
    show_constraints_rows, show_indexes_columns, show_indexes_rows, show_schema_columns,
    with_query_memory, ExecError, LowerError, Params, ParseError, Query, QueryMemoryBudget,
    QueryMemoryExceeded, QueryMemoryPool, QueryMemoryScope, Row, RuntimeValue, StatsCatalog,
};
mod format;

use namidb_storage::{
    sweep_orphans, CommitOutcome, EdgeListView, EdgeScanCursor, EdgeView, EdgeWriteRecord,
    Follower, FollowerOptions, JanitorReport, ManifestStore, NodeScanCursor, NodeView,
    NodeWriteRecord, OwnedSnapshot, PinnedSnapshot, SnapshotCell, SstCache, WriterSession,
};

// pyo3 0.22's macro expands a `gil-refs` feature check this crate does not
// declare.
#[allow(unexpected_cfgs)]
mod query_errors {
    use pyo3::exceptions::{PyRuntimeError, PyTimeoutError};

    pyo3::create_exception!(
        namidb,
        QueryTimeoutError,
        PyTimeoutError,
        "A Cypher query ran past its `timeout_ms`."
    );
    pyo3::create_exception!(
        namidb,
        QueryRowCapError,
        PyRuntimeError,
        "A Cypher read produced more rows than its `max_rows`."
    );
    pyo3::create_exception!(
        namidb,
        QueryCancelledError,
        PyRuntimeError,
        "A Cypher query was cancelled through its `CancelToken`."
    );
    pyo3::create_exception!(
        namidb,
        QueryMemoryError,
        pyo3::exceptions::PyMemoryError,
        "A Cypher query needed more memory than its limit allows."
    );
}
use query_errors::{QueryCancelledError, QueryMemoryError, QueryRowCapError, QueryTimeoutError};

// ── Query resource limits ─────────────────────────────────────────────

/// Share of the memory available to the process (the smaller of physical
/// memory and a container limit) one query may use when
/// `query_memory_max_bytes` is left at its default.
const AUTO_QUERY_MEMORY_PERCENT: usize = 25;
/// Share of the available memory at which a running query is stopped
/// because the whole process reached it (`memory_max_bytes` default).
const AUTO_PROCESS_MEMORY_PERCENT: usize = 80;
/// Share of the process ceiling that all concurrent queries of one client
/// may hold together.
const QUERY_POOL_PERCENT: usize = 75;
/// Stack size of the runtime threads Cypher statements run on: the server's
/// (a statement may build a plan up to the parser's depth limit, and every
/// pass over it recurses once per level).
const QUERY_THREAD_STACK_BYTES: usize = namidb_query::STATEMENT_THREAD_STACK_BYTES;
/// How often a thread waiting for a query checks for Ctrl-C.
const SIGNAL_POLL: Duration = Duration::from_millis(50);

/// Resolve a byte limit from an explicit argument, then the environment
/// variable `env`, then `auto` (`percent` of the available memory). `0`
/// disables the limit.
fn resolve_memory_limit(explicit: Option<usize>, env: &str, percent: usize) -> PyResult<usize> {
    if let Some(bytes) = explicit {
        return Ok(bytes);
    }
    let raw = match std::env::var(env) {
        Ok(raw) => raw,
        Err(std::env::VarError::NotPresent) => "auto".into(),
        Err(error) => return Err(PyValueError::new_err(format!("{env}: {error}"))),
    };
    let raw = raw.trim();
    if raw.is_empty() || raw.eq_ignore_ascii_case("auto") {
        return Ok(namidb_query::system_memory_bytes()
            .map(|total| total / 100 * percent)
            .unwrap_or(0));
    }
    raw.parse::<usize>().map_err(|error| {
        PyValueError::new_err(format!(
            "{env} must be a byte count, 0 (no limit) or auto: {error}"
        ))
    })
}

/// The per-client memory limits every Cypher statement runs under.
struct QueryLimits {
    /// Default per-query budget in bytes (`0` = none).
    query_bytes: usize,
    /// Process resident-memory ceiling in bytes (`0` = none).
    process_bytes: usize,
    /// Pool shared by this client's concurrent queries, when a process
    /// ceiling is set.
    pool: Option<Arc<QueryMemoryPool>>,
}

impl QueryLimits {
    fn new(query_bytes: usize, process_bytes: usize) -> Self {
        let pool = (process_bytes > 0).then(|| {
            Arc::new(QueryMemoryPool::new(
                process_bytes / 100 * QUERY_POOL_PERCENT,
            ))
        });
        Self {
            query_bytes,
            process_bytes,
            pool,
        }
    }

    /// The budget for one statement. `override_bytes` replaces the client
    /// default for this call (`0` = no per-query budget).
    fn budget(&self, override_bytes: Option<usize>) -> Option<Arc<QueryMemoryBudget>> {
        let query_bytes = override_bytes.unwrap_or(self.query_bytes);
        if query_bytes == 0 && self.process_bytes == 0 {
            return None;
        }
        let limit = if query_bytes == 0 {
            usize::MAX
        } else {
            query_bytes
        };
        let mut budget = QueryMemoryBudget::new(limit);
        if let Some(pool) = &self.pool {
            budget = budget.with_pool(pool.clone());
        }
        if let Some(probe) = namidb_query::resident_memory_probe(self.process_bytes) {
            budget = budget.with_probe(probe);
        }
        Some(Arc::new(budget))
    }
}

/// A cancellation handle for Cypher queries. Pass it as
/// `client.cypher(..., cancel=token)` (or `acypher`) and call
/// [`CancelToken::cancel`] from any thread: every query running with it
/// stops at its next cooperative check (within milliseconds) and raises
/// `QueryCancelledError`. A token stays cancelled; use a new one per
/// query you may want to stop on its own.
#[pyclass(module = "namidb")]
#[derive(Clone, Default)]
pub struct CancelToken {
    flag: Arc<AtomicBool>,
}

#[pymethods]
impl CancelToken {
    #[new]
    fn py_new() -> Self {
        Self::default()
    }

    /// Ask every query running with this token to stop. Thread-safe and
    /// idempotent; never blocks.
    fn cancel(&self) {
        self.flag.store(true, Ordering::Relaxed);
    }

    /// Whether [`CancelToken::cancel`] was called.
    #[getter]
    fn cancelled(&self) -> bool {
        self.flag.load(Ordering::Relaxed)
    }

    fn __repr__(&self) -> String {
        format!("CancelToken(cancelled={})", self.cancelled())
    }
}

/// Sets the query's cancel flag when dropped while armed: an `acypher`
/// coroutine cancelled by asyncio drops its future, and the query running
/// on its worker thread must stop too.
struct CancelOnDrop(Option<Arc<AtomicBool>>);

impl CancelOnDrop {
    fn disarm(&mut self) {
        self.0 = None;
    }
}

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        if let Some(flag) = &self.0 {
            flag.store(true, Ordering::Relaxed);
        }
    }
}

/// Wait until `flag` is set. Polls: the flag is a plain atomic so a
/// cancel from Python never needs the runtime.
async fn cancelled(flag: &AtomicBool) {
    while !flag.load(Ordering::Relaxed) {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

/// What a [`Client`] holds: the namespace's writer, or a follower that
/// never claims the writer epoch (`read_only=True`).
#[derive(Clone)]
enum Session {
    Writer(Arc<Writer>),
    Reader(Arc<Follower>),
}

/// The snapshot one read runs on, registered with the retention horizon
/// (the writer's sweep, or the follower's standing lease) until it drops.
enum ReadSnapshot {
    Pinned(PinnedSnapshot),
}

impl std::ops::Deref for ReadSnapshot {
    type Target = OwnedSnapshot;
    fn deref(&self) -> &OwnedSnapshot {
        match self {
            ReadSnapshot::Pinned(p) => p,
        }
    }
}

impl Session {
    /// The committed snapshot reads run on. A writer's is taken without its
    /// lock, so reads never wait for a write. A follower's is published
    /// lock-free, so reads never wait for a refresh either; only a follower
    /// that must refresh before serving (released, its lease may have
    /// lapsed, or its version is an hour old) refreshes first, giving up at
    /// `deadline` and serving what it has.
    async fn snapshot(&self, deadline: Option<Instant>) -> PyResult<ReadSnapshot> {
        Ok(match self {
            Session::Writer(w) => ReadSnapshot::Pinned(w.reads.load()),
            Session::Reader(r) => {
                if r.needs_refresh() {
                    match deadline {
                        // maintain is cancel-safe: a refresh cut short leaves
                        // the published version in place, and a later read
                        // or the renewal timer finishes it.
                        Some(d) => {
                            let _ = tokio::time::timeout_at(d.into(), r.maintain()).await;
                        }
                        None => r.maintain().await,
                    }
                }
                ReadSnapshot::Pinned(r.snapshot())
            }
        })
    }

    async fn close(&self) -> PyResult<()> {
        match self {
            // The last commit's advisory `current.json` may still be owed:
            // settle it so the next process starts from an exact lower bound.
            // Best effort and never blocking on a running write: the commit
            // it describes is already durable and found by the forward probe.
            Session::Writer(w) => {
                if let Ok(session) = w.session.try_lock() {
                    let _ = session.manifest_store().publish_pending_advisory().await;
                }
                Ok(())
            }
            Session::Reader(r) => r.release().await.map_err(map_storage_err),
        }
    }

    fn writer(&self) -> PyResult<&Arc<Writer>> {
        match self {
            Session::Writer(w) => Ok(w),
            Session::Reader(_) => Err(PyPermissionError::new_err(
                "this Client was opened with read_only=True",
            )),
        }
    }
}

/// The namespace's writer and the snapshot of its last commit. Every lock
/// guard publishes the writer's snapshot when it drops, if the call moved
/// the manifest, so reads pick up a commit as soon as the call returns
/// without waiting for whatever write holds the lock next.
///
/// `reads` is also the sweep's view of in-process reads: `load()` picks the
/// published snapshot and registers its version in one step under the
/// cell's own mutex, and the published version only changes under the
/// writer lock, which a sweep holds while it computes its horizon.
struct Writer {
    session: Mutex<WriterSession>,
    reads: SnapshotCell,
}

impl Writer {
    fn new(session: WriterSession) -> Self {
        Self {
            reads: SnapshotCell::new(session.owned_snapshot()),
            session: Mutex::new(session),
        }
    }

    async fn lock(&self) -> WriterGuard<'_> {
        WriterGuard {
            guard: self.session.lock().await,
            reads: &self.reads,
        }
    }

    async fn lock_until(&self, deadline: Option<Instant>) -> PyResult<WriterGuard<'_>> {
        Ok(WriterGuard {
            guard: lock_until(&self.session, deadline).await?,
            reads: &self.reads,
        })
    }
}

struct WriterGuard<'a> {
    guard: tokio::sync::MutexGuard<'a, WriterSession>,
    reads: &'a SnapshotCell,
}

impl WriterGuard<'_> {
    /// Make the writer's current version the one reads pick up.
    fn publish(&self) {
        if self.reads.manifest_version() != self.guard.manifest_version() {
            self.reads.store(self.guard.owned_snapshot());
        }
    }
}

impl std::ops::Deref for WriterGuard<'_> {
    type Target = WriterSession;
    fn deref(&self) -> &WriterSession {
        &self.guard
    }
}

impl std::ops::DerefMut for WriterGuard<'_> {
    fn deref_mut(&mut self) -> &mut WriterSession {
        &mut self.guard
    }
}

impl Drop for WriterGuard<'_> {
    fn drop(&mut self) {
        // Staging alone does not move the manifest, so per-row upserts skip
        // the snapshot rebuild.
        self.publish();
    }
}

/// Renew a `read_only` client's lease between reads (moving its floor up to
/// the oldest version a read still uses), so a read that outlasts the lease
/// TTL keeps its files. Ends once the client is gone.
async fn renew_reader_pins(reader: Weak<Follower>) {
    let mut tick = tokio::time::interval(Duration::from_secs(60));
    loop {
        tick.tick().await;
        let Some(reader) = reader.upgrade() else {
            return;
        };
        reader.maintain().await;
    }
}

/// Lock `mutex`, giving up with `QueryTimeoutError` once `deadline` passes.
async fn lock_until<T>(
    mutex: &Mutex<T>,
    deadline: Option<Instant>,
) -> PyResult<tokio::sync::MutexGuard<'_, T>> {
    match deadline {
        None => Ok(mutex.lock().await),
        Some(deadline) => tokio::time::timeout_at(deadline.into(), mutex.lock())
            .await
            .map_err(|_| QueryTimeoutError::new_err("query timed out waiting for the client lock")),
    }
}

/// A namespace handle: object store + writer (or reader) session + a tokio
/// runtime that drives every async storage call from synchronous Python.
/// Every blocking call releases the GIL while it waits.
#[pyclass(module = "namidb")]
pub struct Client {
    runtime: Runtime,
    session: Session,
    /// Serialises compaction passes without sharing the writer mutex. Two
    /// concurrent `acompact()` calls must not prepare from the same basis and
    /// race to remove the same immutable inputs.
    compaction_lock: Arc<Mutex<()>>,
    store: Arc<dyn ObjectStore>,
    paths: namidb_storage::NamespacePaths,
    cache: SstCache,
    /// Orphan age for the sweep that follows an applied compaction; `None`
    /// leaves reclaiming to explicit `sweep()` calls.
    auto_sweep_min_age: Option<Duration>,
    /// `flush()` compacts inline once a bucket holds this many L0 SSTs
    /// (`0` disables).
    compaction_l0_trigger: usize,
    /// Memory limits every Cypher statement runs under.
    limits: Arc<QueryLimits>,
}

#[pymethods]
impl Client {
    /// Open (or bootstrap) a namespace.
    ///
    /// `uri` accepts:
    /// - `memory://<namespace>` — in-process store (testing).
    /// - `file:///abs/dir?ns=<ns>` or `file://./rel?ns=<ns>` — local
    /// filesystem with full manifest CAS (via flock + atomic rename).
    /// - `s3://<bucket>[/<prefix>]?ns=<ns>[&region=...][&endpoint=...][&allow_http=true|false]`
    /// — any S3-compatible service (AWS S3, Cloudflare R2, MinIO,
    /// Tigris, LocalStack, …). Credentials come from the standard
    /// AWS env vars (`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`,
    /// optional `AWS_SESSION_TOKEN`).
    /// - `gs://<bucket>[/<prefix>]?ns=<ns>[&service_account=/path/key.json]`
    /// — Google Cloud Storage. Auth from `GOOGLE_APPLICATION_CREDENTIALS`
    /// or `?service_account=`.
    /// - `az://<account>/<container>[/<prefix>]?ns=<ns>[&endpoint=...][&allow_http=true][&use_emulator=true]`
    /// — Azure Blob Storage. Auth from `AZURE_STORAGE_ACCOUNT_NAME`
    /// + `AZURE_STORAGE_ACCESS_KEY` (or SAS token via env).
    ///
    /// With `read_only=True` the client never claims the namespace, so a
    /// writer in another process keeps running. It serves the newest commit
    /// as of open (or the last [`Client::refresh`], at most an hour back)
    /// and every mutator raises `PermissionError`. The namespace must
    /// already exist. [`Client::close`] drops its retention lease.
    ///
    /// `spool_dir` is where compaction writes its scratch files. It defaults
    /// to `NAMIDB_SPOOL_DIR`, then to `<root>/.namidb-spool` for `file://`
    /// URIs. `auto_sweep_min_age_secs` reclaims objects an applied compaction
    /// retired once they were written that long ago (`None` disables; it is
    /// no grace period for a reader in another process), and `flush()`
    /// compacts once a bucket reaches `compaction_l0_trigger` L0 SSTs (`0`
    /// disables). A `read_only` client never compacts or sweeps, so these
    /// options do nothing there and no spool dir is created.
    ///
    /// Every Cypher statement runs under two memory limits.
    /// `query_memory_max_bytes` bounds one statement's working memory (the
    /// rows its steps hold, sort / grouping / `collect()` / DISTINCT state,
    /// the rows a scan decodes); a statement that needs more raises
    /// `QueryMemoryError` instead of growing. `memory_max_bytes` stops a
    /// running statement once the whole process's resident memory reaches
    /// it, and all concurrent statements of this client share 75% of it.
    /// Each defaults to its environment variable
    /// (`NAMIDB_QUERY_MEMORY_MAX_BYTES`, `NAMIDB_MEMORY_MAX_BYTES`), then to
    /// `auto`: 25% and 80% of the memory available to the process (the
    /// smaller of physical memory and a container limit). `0` disables a
    /// limit.
    ///
    /// Opening never rewrites existing data. A namespace written by NamiDB
    /// 2.x, which that release can still read, raises `StorageFormatError`
    /// unless `upgrade=True`: anything this client writes uses the current
    /// storage format, which 2.x cannot read. `migrate()` rewrites the old
    /// SSTs. A namespace written by a newer NamiDB than this one raises
    /// `StorageFormatError` whatever the flags.
    #[new]
    #[pyo3(signature = (uri, cache_bytes=None, *, read_only=false, spool_dir=None, auto_sweep_min_age_secs=Some(60), compaction_l0_trigger=8, query_memory_max_bytes=None, memory_max_bytes=None, upgrade=false))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        uri: &str,
        cache_bytes: Option<usize>,
        read_only: bool,
        spool_dir: Option<String>,
        auto_sweep_min_age_secs: Option<u64>,
        compaction_l0_trigger: usize,
        query_memory_max_bytes: Option<usize>,
        memory_max_bytes: Option<usize>,
        upgrade: bool,
    ) -> PyResult<Self> {
        let limits = Arc::new(QueryLimits::new(
            resolve_memory_limit(
                query_memory_max_bytes,
                "NAMIDB_QUERY_MEMORY_MAX_BYTES",
                AUTO_QUERY_MEMORY_PERCENT,
            )?,
            resolve_memory_limit(
                memory_max_bytes,
                "NAMIDB_MEMORY_MAX_BYTES",
                AUTO_PROCESS_MEMORY_PERCENT,
            )?,
        ));
        let (store, paths) = parse_uri(uri)?;
        // 3.8.0: the shared range cache's default eviction follows the kind
        // of store the process opened first.
        namidb_storage::range_cache::note_primary_store_uri(uri);
        if !read_only {
            configure_spool_dir(uri, spool_dir)?;
        }
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            // Cypher statements run on this runtime's blocking threads (so a
            // long query never holds the caller's thread). Parsing, planning,
            // evaluating and dropping a long left-deep expression (`a OR b OR
            // ...`, `1 + 1 + ...`) recurses once per operand; tokio's 2 MiB
            // default overflowed — and aborted the whole Python process —
            // on statements the caller's own 8 MiB thread used to run.
            .thread_stack_size(QUERY_THREAD_STACK_BYTES)
            .build()
            .map_err(|e| PyRuntimeError::new_err(format!("tokio runtime: {e}")))?;
        let cache = SstCache::new(cache_bytes.unwrap_or(64 * 1024 * 1024));
        let session = py
            .allow_threads(|| {
                runtime.block_on(async {
                    Ok::<_, namidb_storage::Error>(if read_only {
                        let reader = Follower::open(
                            store.clone(),
                            paths.clone(),
                            FollowerOptions {
                                cache: Some(cache.clone()),
                                ..FollowerOptions::default()
                            },
                        )
                        .await?;
                        let reader = Arc::new(reader);
                        tokio::spawn(renew_reader_pins(Arc::downgrade(&reader)));
                        Session::Reader(reader)
                    } else {
                        let writer = WriterSession::open_with_options(
                            store.clone(),
                            paths.clone(),
                            namidb_storage::SessionCaches::shared(),
                            if upgrade {
                                namidb_storage::FormatUpgrade::Allow
                            } else {
                                namidb_storage::FormatUpgrade::Refuse
                            },
                        )
                        .await?;
                        Session::Writer(Arc::new(Writer::new(writer)))
                    })
                })
            })
            .map_err(map_storage_err)?;
        Ok(Self {
            runtime,
            session,
            compaction_lock: Arc::new(Mutex::new(())),
            store,
            paths,
            cache,
            auto_sweep_min_age: auto_sweep_min_age_secs
                .filter(|_| !read_only)
                .map(Duration::from_secs),
            compaction_l0_trigger: if read_only { 0 } else { compaction_l0_trigger },
            limits,
        })
    }

    /// Stage a node upsert into the current batch.
    fn upsert_node(
        &self,
        py: Python<'_>,
        label: &str,
        id: &str,
        properties: &Bound<'_, PyDict>,
    ) -> PyResult<()> {
        let id = parse_node_id(id)?;
        let props = py_dict_to_value_map(properties)?;
        let record = NodeWriteRecord {
            properties: props,
            schema_version: 0,
            ..Default::default()
        };
        let session = self.session.writer()?;
        py.allow_threads(|| {
            self.runtime.block_on(async {
                let mut session = session.lock().await;
                let labels = [label.to_string()];
                namidb_query::enforce_node_unique_constraints(
                    &session,
                    &labels,
                    &record.properties,
                    Some(id),
                )
                .await
                .map_err(PyValueError::new_err)?;
                session
                    .upsert_node(label, id, &record)
                    .map_err(map_storage_err)
            })
        })?;
        Ok(())
    }

    /// Stage a multi-label node upsert into the current batch. `labels` is the
    /// full label set the node carries; the node is keyed by `id` alone, so a
    /// later upsert with a different set replaces it (last-write-wins).
    fn upsert_node_with_labels(
        &self,
        py: Python<'_>,
        labels: Vec<String>,
        id: &str,
        properties: &Bound<'_, PyDict>,
    ) -> PyResult<()> {
        let id = parse_node_id(id)?;
        let props = py_dict_to_value_map(properties)?;
        let record = NodeWriteRecord {
            properties: props,
            schema_version: 0,
            ..Default::default()
        };
        let session = self.session.writer()?;
        py.allow_threads(|| {
            self.runtime.block_on(async {
                let mut session = session.lock().await;
                namidb_query::enforce_node_unique_constraints(
                    &session,
                    &labels,
                    &record.properties,
                    Some(id),
                )
                .await
                .map_err(PyValueError::new_err)?;
                session
                    .upsert_node_with_labels(labels, id, &record)
                    .map_err(map_storage_err)
            })
        })?;
        Ok(())
    }

    /// Stage a node tombstone into the current batch.
    fn tombstone_node(&self, py: Python<'_>, label: &str, id: &str) -> PyResult<()> {
        let id = parse_node_id(id)?;
        let session = self.session.writer()?;
        py.allow_threads(|| {
            self.runtime.block_on(async {
                let mut session = session.lock().await;
                session.tombstone_node(label, id).map_err(map_storage_err)
            })
        })?;
        Ok(())
    }

    /// Stage an edge upsert into the current batch.
    fn upsert_edge(
        &self,
        py: Python<'_>,
        edge_type: &str,
        src: &str,
        dst: &str,
        properties: &Bound<'_, PyDict>,
    ) -> PyResult<()> {
        let src = parse_node_id(src)?;
        let dst = parse_node_id(dst)?;
        let props = py_dict_to_value_map(properties)?;
        let record = EdgeWriteRecord {
            properties: props,
            schema_version: 0,
        };
        let session = self.session.writer()?;
        py.allow_threads(|| {
            self.runtime.block_on(async {
                let mut session = session.lock().await;
                session
                    .upsert_edge_checked(edge_type, src, dst, &record)
                    .await
                    .map_err(map_storage_err)
            })
        })?;
        Ok(())
    }

    /// Bulk-load nodes from a Parquet file. Required column `node_id`
    /// (`FixedSizeBinary(16)` raw UUID); every other column becomes a
    /// property. `commit_every` rows per durability boundary (`0` leaves
    /// everything pending for a final `commit()` / `flush()`). Returns the
    /// number of rows loaded. This is the file-to-graph fast path, no
    /// per-row dict construction.
    #[pyo3(signature = (label, path, commit_every=0))]
    fn load_parquet_nodes(
        &self,
        py: Python<'_>,
        label: &str,
        path: &str,
        commit_every: usize,
    ) -> PyResult<usize> {
        let path = std::path::PathBuf::from(path);
        let session = self.session.writer()?;
        let outcome = py.allow_threads(|| {
            self.runtime.block_on(async {
                let mut session = session.lock().await;
                namidb_storage::load_nodes_from_parquet(&path, &mut session, label, commit_every)
                    .await
                    .map_err(map_storage_err)
            })
        })?;
        Ok(outcome.rows_loaded)
    }

    /// Bulk-load edges from a Parquet file. Required columns `src` / `dst`
    /// (`FixedSizeBinary(16)` endpoint UUIDs); every other column becomes a
    /// property. Endpoint nodes must already exist, so load the node files
    /// first. Returns the number of edges loaded.
    #[pyo3(signature = (edge_type, path, commit_every=0))]
    fn load_parquet_edges(
        &self,
        py: Python<'_>,
        edge_type: &str,
        path: &str,
        commit_every: usize,
    ) -> PyResult<usize> {
        let path = std::path::PathBuf::from(path);
        let session = self.session.writer()?;
        let outcome = py.allow_threads(|| {
            self.runtime.block_on(async {
                let mut session = session.lock().await;
                namidb_storage::load_edges_from_parquet(
                    &path,
                    &mut session,
                    edge_type,
                    commit_every,
                )
                .await
                .map_err(map_storage_err)
            })
        })?;
        Ok(outcome.rows_loaded)
    }

    /// Stage an edge tombstone into the current batch.
    fn tombstone_edge(
        &self,
        py: Python<'_>,
        edge_type: &str,
        src: &str,
        dst: &str,
    ) -> PyResult<()> {
        let src = parse_node_id(src)?;
        let dst = parse_node_id(dst)?;
        let session = self.session.writer()?;
        py.allow_threads(|| {
            self.runtime.block_on(async {
                let mut session = session.lock().await;
                session
                    .tombstone_edge(edge_type, src, dst)
                    .map_err(map_storage_err)
            })
        })?;
        Ok(())
    }

    /// Durably commit the current batch (WAL append + manifest CAS).
    /// Returns the last LSN persisted, or `None` when the batch was empty.
    fn commit(&self, py: Python<'_>) -> PyResult<Option<u64>> {
        let session = self.session.writer()?;
        let last_lsn = py.allow_threads(|| {
            self.runtime.block_on(async {
                let mut session = session.lock().await;
                let outcome = session.commit_batch().await.map_err(map_storage_err)?;
                Ok::<Option<u64>, PyErr>(match outcome {
                    CommitOutcome::Empty => None,
                    CommitOutcome::Committed { last_lsn, .. } => Some(last_lsn),
                })
            })
        })?;
        Ok(last_lsn)
    }

    /// Flush the memtable into L0 SSTs, then run a compaction pass when a
    /// bucket has reached `compaction_l0_trigger` L0 SSTs or a search index
    /// has as many delta segments as a pass consolidates.
    fn flush(&self, py: Python<'_>) -> PyResult<()> {
        let session = self.session.writer()?;
        let (l0, search_due) = py.allow_threads(|| {
            self.runtime.block_on(async {
                let mut session = session.lock().await;
                let schema = session.snapshot().manifest().manifest.schema.clone();
                session.flush(schema).await.map_err(map_storage_err)?;
                Ok::<_, PyErr>((session.max_l0_bucket_len(), session.search_compaction_due()))
            })
        })?;
        // Embedded mode has no maintenance loop, so without this L0 grows
        // until someone calls compact() and every read fans out across it.
        // The flush is already durable, so a failed pass is only a warning:
        // raising would read as "data not persisted" to a retrying caller.
        // A search index's delta segments are consolidated before they reach
        // the cap at which every later flush would fail.
        if self.compaction_l0_trigger > 0 && (l0 >= self.compaction_l0_trigger || search_due) {
            let session = session.clone();
            let compaction_lock = self.compaction_lock.clone();
            let auto_sweep = self.auto_sweep();
            let compacted = py.allow_threads(|| {
                self.runtime
                    .block_on(run_compaction_inner(session, compaction_lock, auto_sweep))
            });
            if let Err(e) = compacted {
                PyErr::warn_bound(
                    py,
                    &py.get_type_bound::<PyRuntimeWarning>(),
                    &format!("flush succeeded, but the compaction it triggered failed: {e}"),
                    1,
                )?;
            }
        }
        Ok(())
    }

    /// Run one leveled compaction pass.
    ///
    /// The expensive prepare phase (object reads, row merging, vector/full-text
    /// index builds, and object writes) runs without the writer mutex. The
    /// mutex is held only while capturing a basis and while installing the
    /// prepared manifest update. Returns a dict describing the pass.
    fn compact(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let session = self.session.writer()?.clone();
        let compaction_lock = self.compaction_lock.clone();
        let auto_sweep = self.auto_sweep();
        let report = py.allow_threads(|| {
            self.runtime
                .block_on(run_compaction_inner(session, compaction_lock, auto_sweep))
        })?;
        compaction_report_to_py(py, &report)
    }

    /// Async sibling of [`Client::compact`]. Returns the same report dict.
    fn acompact<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let session = self.session.writer()?.clone();
        let compaction_lock = self.compaction_lock.clone();
        let auto_sweep = self.auto_sweep();
        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            let report = run_compaction_inner(session, compaction_lock, auto_sweep).await?;
            Python::with_gil(|py| compaction_report_to_py(py, &report))
        })
    }

    /// Delete objects no manifest version references any more and that are
    /// at least `min_age_secs` old: SSTs a compaction merged away, WAL
    /// segments a flush retired, superseded manifests. With `dry_run=True`
    /// nothing is deleted and the dict reports what would be.
    #[pyo3(signature = (min_age_secs=60, dry_run=false))]
    fn sweep(&self, py: Python<'_>, min_age_secs: u64, dry_run: bool) -> PyResult<Py<PyDict>> {
        let session = self.session.writer()?;
        let manifest_store = ManifestStore::new(self.store.clone(), self.paths.clone());
        let report = py.allow_threads(|| {
            self.runtime.block_on(async {
                let _compaction_guard = self.compaction_lock.lock().await;
                let guard = session.lock().await;
                sweep_locked(
                    &guard,
                    &manifest_store,
                    Duration::from_secs(min_age_secs),
                    !dry_run,
                )
                .await
            })
        })?;
        let d = PyDict::new_bound(py);
        d.set_item("orphans_found", report.orphans_found)?;
        d.set_item("orphans_deleted", report.orphans_deleted)?;
        d.set_item("bytes_freed", report.bytes_freed)?;
        d.set_item("skipped_too_young", report.skipped_too_young)?;
        d.set_item("wal_segments_reclaimed", report.wal_segments_reclaimed)?;
        d.set_item("wal_bytes_freed", report.wal_bytes_freed)?;
        d.set_item(
            "manifest_snapshots_reclaimed",
            report.manifest_snapshots_reclaimed,
        )?;
        d.set_item("manifest_bytes_freed", report.manifest_bytes_freed)?;
        d.set_item("pointer_files_reclaimed", report.pointer_files_reclaimed)?;
        d.set_item("pointer_bytes_freed", report.pointer_bytes_freed)?;
        d.set_item(
            "memtable_snapshots_reclaimed",
            report.memtable_snapshots_reclaimed,
        )?;
        d.set_item(
            "memtable_snapshot_bytes_freed",
            report.memtable_snapshot_bytes_freed,
        )?;
        d.set_item("expired_pins_reclaimed", report.expired_pins_reclaimed)?;
        d.set_item("pins_honoured", report.pins_honoured)?;
        // A pin lease that landed mid-sweep deletes nothing; run it again.
        d.set_item("aborted_by_pin", report.aborted_by_pin)?;
        Ok(d.into())
    }

    /// The namespace's storage format: the stamp of the current manifest
    /// (`None` when NamiDB 3.3.1 or older committed it), the format the data
    /// needs (`effective_version`), and how many node SSTs are still in the
    /// NamiDB 2.x layout. Reads each node SST's footer.
    fn storage_format(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let inspection = py.allow_threads(|| {
            self.runtime.block_on(async {
                let snapshot = self.session.snapshot(None).await?;
                format::inspect(
                    self.store.clone(),
                    self.paths.clone(),
                    (*snapshot.manifest().manifest).clone(),
                )
                .await
                .map_err(map_storage_err)
            })
        })?;
        format::inspection_to_py(py, &inspection)
    }

    /// Rewrite every node SST still in the NamiDB 2.x layout (embeddings
    /// inside the overflow JSON) into the current layout. Each SST is
    /// rewritten with exactly the same rows, read back and compared row by
    /// row, then swapped in by its own manifest commit, so an interrupted
    /// run (an exception, Ctrl-C, a crash) keeps what it finished and the
    /// next call resumes with what is left. Reads, writes and compactions
    /// keep running meanwhile; a compaction waits for at most the one SST
    /// being rewritten. `progress` is called with a dict after each SST. With
    /// `dry_run=True` it only reports what it would rewrite. The replaced
    /// SSTs are left for the sweep (the automatic one when
    /// `auto_sweep_min_age_secs` is set, else `sweep()`).
    #[pyo3(signature = (*, progress=None, dry_run=false))]
    fn migrate(
        &self,
        py: Python<'_>,
        progress: Option<Bound<'_, PyAny>>,
        dry_run: bool,
    ) -> PyResult<Py<PyDict>> {
        let writer = self.session.writer()?;
        let report = format::migrate(
            py,
            &self.runtime,
            writer,
            &self.compaction_lock,
            progress.as_ref(),
            dry_run,
        )?;
        if let Some((manifest_store, min_age)) = self.auto_sweep() {
            let migrated: usize = report
                .bind(py)
                .get_item("migrated")?
                .map_or(Ok(0), |v| v.extract())?;
            if migrated > 0 {
                let _compaction_guard =
                    py.allow_threads(|| self.runtime.block_on(self.compaction_lock.lock()));
                py.allow_threads(|| {
                    self.runtime.block_on(async {
                        let guard = writer.lock().await;
                        // The migration is installed; a failed sweep only
                        // leaves the old SSTs for the next one.
                        let _ = sweep_locked(&guard, &manifest_store, min_age, true).await;
                    })
                });
            }
        }
        Ok(report)
    }

    /// Look up a single node by `(label, id)`.
    fn lookup_node<'py>(
        &self,
        py: Python<'py>,
        label: &str,
        id: &str,
    ) -> PyResult<Option<Py<PyDict>>> {
        let id = parse_node_id(id)?;
        let view: Option<NodeView> = py.allow_threads(|| {
            self.runtime.block_on(async {
                let owned = self.session.snapshot(None).await?;
                let snap = owned.borrow().with_cache(self.cache.clone());
                snap.lookup_node(label, id).await.map_err(map_storage_err)
            })
        })?;
        match view {
            Some(v) => Ok(Some(node_view_to_py(py, &v)?.into())),
            None => Ok(None),
        }
    }

    /// All outgoing edges of `(edge_type, src)`.
    fn out_edges<'py>(&self, py: Python<'py>, edge_type: &str, src: &str) -> PyResult<Py<PyList>> {
        let src = parse_node_id(src)?;
        let list: EdgeListView = py.allow_threads(|| {
            self.runtime.block_on(async {
                let owned = self.session.snapshot(None).await?;
                let snap = owned.borrow().with_cache(self.cache.clone());
                snap.out_edges(edge_type, src)
                    .await
                    .map_err(map_storage_err)
            })
        })?;
        edge_list_to_py(py, &list)
    }

    /// All incoming edges of `(edge_type, dst)`.
    fn in_edges<'py>(&self, py: Python<'py>, edge_type: &str, dst: &str) -> PyResult<Py<PyList>> {
        let dst = parse_node_id(dst)?;
        let list: EdgeListView = py.allow_threads(|| {
            self.runtime.block_on(async {
                let owned = self.session.snapshot(None).await?;
                let snap = owned.borrow().with_cache(self.cache.clone());
                snap.in_edges(edge_type, dst).await.map_err(map_storage_err)
            })
        })?;
        edge_list_to_py(py, &list)
    }

    /// All nodes under `label` (memtable + SSTs, last-write-wins). `limit`
    /// stops after that many nodes.
    #[pyo3(signature = (label, limit=None))]
    fn scan_label<'py>(
        &self,
        py: Python<'py>,
        label: &str,
        limit: Option<usize>,
    ) -> PyResult<Py<PyList>> {
        let views = self.scan_nodes(py, label, limit)?;
        let list = PyList::empty_bound(py);
        for v in &views {
            list.append(node_view_to_py(py, v)?)?;
        }
        Ok(list.into())
    }

    /// All edges of `edge_type` (memtable + SSTs, last-write-wins). `limit`
    /// stops after that many edges.
    #[pyo3(signature = (edge_type, limit=None))]
    fn scan_edge_type<'py>(
        &self,
        py: Python<'py>,
        edge_type: &str,
        limit: Option<usize>,
    ) -> PyResult<Py<PyList>> {
        let views = self.scan_edges(py, edge_type, limit)?;
        let list = PyList::empty_bound(py);
        for v in &views {
            list.append(edge_view_to_py(py, v)?)?;
        }
        Ok(list.into())
    }

    /// Like [`Client::scan_label`], but lazy: the iterator reads the label
    /// [`ITER_BATCH`] nodes at a time as it is consumed, all from the
    /// snapshot current when it was created.
    #[pyo3(signature = (label, limit=None))]
    fn iter_label(
        slf: PyRef<'_, Self>,
        py: Python<'_>,
        label: &str,
        limit: Option<usize>,
    ) -> PyResult<NodeIter> {
        let this: &Client = &slf;
        let (snapshot, cursor) = py.allow_threads(|| {
            this.runtime.block_on(async {
                let owned = this.session.snapshot(None).await?;
                let cursor = owned
                    .borrow()
                    .with_cache(this.cache.clone())
                    .label_scan_cursor(label)
                    .await
                    .map_err(map_storage_err)?;
                Ok::<_, PyErr>((owned, cursor))
            })
        })?;
        Ok(NodeIter {
            client: slf.into(),
            snapshot,
            cursor,
            batch: Vec::new().into_iter(),
            remaining: limit,
        })
    }

    /// Like [`Client::scan_edge_type`], but lazy: the iterator reads the
    /// type [`ITER_BATCH`] edges at a time as it is consumed, all from the
    /// snapshot current when it was created.
    #[pyo3(signature = (edge_type, limit=None))]
    fn iter_edge_type(
        slf: PyRef<'_, Self>,
        py: Python<'_>,
        edge_type: &str,
        limit: Option<usize>,
    ) -> PyResult<EdgeIter> {
        let this: &Client = &slf;
        let (snapshot, cursor) = py.allow_threads(|| {
            this.runtime.block_on(async {
                let owned = this.session.snapshot(None).await?;
                let cursor = owned
                    .borrow()
                    .with_cache(this.cache.clone())
                    .edge_scan_cursor(edge_type)
                    .await
                    .map_err(map_storage_err)?;
                Ok::<_, PyErr>((owned, cursor))
            })
        })?;
        Ok(EdgeIter {
            client: slf.into(),
            _snapshot: snapshot,
            cursor,
            batch: Vec::new().into_iter(),
            remaining: limit,
        })
    }

    /// Move a `read_only` client to the newest committed version. Returns
    /// `True` when it advanced. A writer client always reads its own latest
    /// commit, so this is a no-op returning `False` there.
    fn refresh(&self, py: Python<'_>) -> PyResult<bool> {
        let Session::Reader(reader) = &self.session else {
            return Ok(false);
        };
        py.allow_threads(|| {
            self.runtime.block_on(async {
                // Reads keep the published snapshot while this replays the
                // WAL difference; the new version is published in one step.
                reader
                    .refresh()
                    .await
                    .map(|outcome| outcome.version != outcome.from_version)
                    .map_err(map_storage_err)
            })
        })
    }

    /// Release the retention lease a `read_only` client holds on the
    /// version it serves, so the writer's cleanup can reclaim it right away
    /// instead of when the lease expires. The client keeps working: its next
    /// read or `refresh()` reloads the newest version under a new lease. A
    /// no-op on a writer.
    /// `with Client(...) as c:` calls this on exit.
    fn close(&self, py: Python<'_>) -> PyResult<()> {
        py.allow_threads(|| self.runtime.block_on(self.session.close()))
    }

    fn __enter__(slf: Py<Self>) -> Py<Self> {
        slf
    }

    #[pyo3(signature = (*_args))]
    fn __exit__(&self, py: Python<'_>, _args: &Bound<'_, pyo3::types::PyTuple>) -> PyResult<bool> {
        self.close(py)?;
        Ok(false)
    }

    /// Stage a batch of node upserts that merge into the stored nodes. Each
    /// `row` is a `dict[str, Any]` keyed by `"_id"` (UUID string), or by the
    /// legacy `"id"`, which is then also kept as an `id` property. Every other
    /// key is merged into the node's current properties: unmentioned keys are
    /// kept, a `None` value removes the key, and `label` is added to the
    /// node's labels. Rows repeating an id in one batch merge in order.
    ///
    /// This reads each node before writing it; use [`Client::put_nodes`] for
    /// first loads. Returns the count of staged rows. Like
    /// [`Client::upsert_node`], the mutations are durable only after a
    /// subsequent [`Client::commit`].
    fn merge_nodes(
        &self,
        py: Python<'_>,
        label: &str,
        rows: &Bound<'_, PyList>,
    ) -> PyResult<usize> {
        self.stage_nodes(py, label, rows, true)
    }

    /// Stage a batch of node upserts that replace the stored nodes (no read).
    /// Rows take the same shape as [`Client::merge_nodes`], but each row is
    /// the node's full property set and `label` its only label.
    fn put_nodes(&self, py: Python<'_>, label: &str, rows: &Bound<'_, PyList>) -> PyResult<usize> {
        self.stage_nodes(py, label, rows, false)
    }

    /// Stage a batch of edge upserts. Each row needs `"src"` and `"dst"`
    /// UUID strings; remaining keys become edge properties. Like
    /// [`Client::upsert_edge`], the mutations are durable only after a
    /// subsequent [`Client::commit`].
    fn merge_edges(
        &self,
        py: Python<'_>,
        edge_type: &str,
        rows: &Bound<'_, PyList>,
    ) -> PyResult<usize> {
        let mut parsed: Vec<(NodeId, NodeId, BTreeMap<String, Value>)> =
            Vec::with_capacity(rows.len());
        for (idx, row_obj) in rows.iter().enumerate() {
            let row = row_obj
                .downcast::<PyDict>()
                .map_err(|_| PyValueError::new_err(format!("row #{idx} is not a dict")))?;
            let src_obj = row
                .get_item("src")?
                .ok_or_else(|| PyValueError::new_err(format!("row #{idx} is missing 'src'")))?;
            let dst_obj = row
                .get_item("dst")?
                .ok_or_else(|| PyValueError::new_err(format!("row #{idx} is missing 'dst'")))?;
            let src_str: String = src_obj.extract()?;
            let dst_str: String = dst_obj.extract()?;
            let src = parse_node_id(&src_str)?;
            let dst = parse_node_id(&dst_str)?;
            let mut props = BTreeMap::new();
            for (k, v) in row.iter() {
                let key: String = k.extract()?;
                if key == "src" || key == "dst" {
                    continue;
                }
                props.insert(key, py_any_to_value(&v)?);
            }
            parsed.push((src, dst, props));
        }
        let edge_type = edge_type.to_string();
        let session = self.session.writer()?.clone();
        let count = py.allow_threads(|| {
            self.runtime.block_on(async move {
                let mut guard = session.lock().await;
                for (src, dst, props) in &parsed {
                    let record = EdgeWriteRecord {
                        properties: props.clone(),
                        schema_version: 0,
                    };
                    guard
                        .upsert_edge_checked(&edge_type, *src, *dst, &record)
                        .await
                        .map_err(map_storage_err)?;
                }
                Ok::<_, PyErr>(parsed.len())
            })
        })?;
        Ok(count)
    }

    /// Scan every node under `label` and return the result as a
    /// `pyarrow.Table`. Columns: `id`, `label`, `lsn`,
    /// `schema_version`, then the union of property keys across the
    /// scanned views (missing keys are filled with `None`). `limit` stops
    /// after that many nodes.
    #[pyo3(signature = (label, limit=None))]
    fn scan_label_arrow<'py>(
        &self,
        py: Python<'py>,
        label: &str,
        limit: Option<usize>,
    ) -> PyResult<Py<PyAny>> {
        let views = self.scan_nodes(py, label, limit)?;
        let mut prop_keys: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
        for v in &views {
            for k in v.properties.keys() {
                prop_keys.insert(k.to_string());
            }
        }
        let prop_keys: Vec<String> = prop_keys.into_iter().collect();
        build_node_views_table(py, &views, &prop_keys)
    }

    /// Load an Obsidian-style markdown vault into this namespace as a graph.
    ///
    /// Each `.md` note under `path` becomes a node (default label `Note`),
    /// each `[[wikilink]]` an edge (default type `LINKS_TO`), and YAML
    /// frontmatter becomes node properties; the raw note body is kept as a
    /// `body` property. Unlike `upsert_node` / `upsert_edge`, this commits
    /// the load before returning, so the graph is durable on exit.
    ///
    /// With `prune=True` the load mirrors the vault: notes and links removed
    /// from `path` since a previous load are tombstoned, so the graph stays a
    /// faithful index. The default (`prune=False`) is additive.
    ///
    /// Each note's string tags also become shared `:Tag` nodes linked by
    /// `:TAGGED` edges, so tag traversals run on the graph. With
    /// `placeholders=True`, links/embeds whose target has no real note get a
    /// stub `:Note` (`placeholder: true`) so unresolved references show up.
    ///
    /// Returns a dict with `notes_loaded`, `links_resolved`, `links_dangling`,
    /// `embeds_resolved`, `embeds_dangling`, `name_collisions`,
    /// `aliases_registered`, `notes_pruned`, `links_pruned`, `embeds_pruned`,
    /// `tags_loaded`, `tag_links`, `tags_pruned`, `tag_links_pruned`,
    /// `subtag_edges`, `subtag_edges_pruned`, `placeholders_created` and
    /// `commit_batches`.
    // Wide arity is inherent to the Python keyword-argument surface; the
    // `#[pyo3(signature = ...)]` above gives every extra parameter a default.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (path, label="Note", edge_type="LINKS_TO", commit_every=1000, prune=false, placeholders=false))]
    fn load_vault(
        &self,
        py: Python<'_>,
        path: &str,
        label: &str,
        edge_type: &str,
        commit_every: usize,
        prune: bool,
        placeholders: bool,
    ) -> PyResult<Py<PyDict>> {
        let opts = namidb_markdown::LoadOptions {
            label: label.to_string(),
            edge_type: edge_type.to_string(),
            commit_every,
            prune,
            placeholders,
            ..Default::default()
        };
        let dir = std::path::PathBuf::from(path);
        let session = self.session.writer()?.clone();
        let outcome = py.allow_threads(|| {
            self.runtime.block_on(async move {
                let mut guard = session.lock().await;
                let outcome = namidb_markdown::load_vault(&dir, &mut guard, &opts)
                    .await
                    .map_err(|e| PyRuntimeError::new_err(format!("vault load failed: {e}")))?;
                guard.commit_batch().await.map_err(map_storage_err)?;
                Ok::<_, PyErr>(outcome)
            })
        })?;

        let d = PyDict::new_bound(py);
        d.set_item("notes_loaded", outcome.notes_loaded)?;
        d.set_item("links_resolved", outcome.links_resolved)?;
        d.set_item("links_dangling", outcome.links_dangling)?;
        d.set_item("embeds_resolved", outcome.embeds_resolved)?;
        d.set_item("embeds_dangling", outcome.embeds_dangling)?;
        d.set_item("name_collisions", outcome.name_collisions)?;
        d.set_item("aliases_registered", outcome.aliases_registered)?;
        d.set_item("notes_pruned", outcome.notes_pruned)?;
        d.set_item("links_pruned", outcome.links_pruned)?;
        d.set_item("embeds_pruned", outcome.embeds_pruned)?;
        d.set_item("placeholders_created", outcome.placeholders_created)?;
        d.set_item("tags_loaded", outcome.tags_loaded)?;
        d.set_item("tag_links", outcome.tag_links)?;
        d.set_item("tags_pruned", outcome.tags_pruned)?;
        d.set_item("tag_links_pruned", outcome.tag_links_pruned)?;
        d.set_item("subtag_edges", outcome.subtag_edges)?;
        d.set_item("subtag_edges_pruned", outcome.subtag_edges_pruned)?;
        d.set_item("commit_batches", outcome.commit_batches)?;
        Ok(d.into())
    }

    /// Run a Cypher query synchronously and return a [`QueryResult`].
    ///
    /// `params` is an optional `dict[str, Any]` whose values are
    /// converted to [`namidb_query::RuntimeValue`] (`None`, `bool`,
    /// `int`, `float`, `str`, `bytes`, `list`, `dict`,
    /// `datetime.date`, `datetime.datetime` are all accepted; pass
    /// `list[float]` for vector parameters).
    ///
    /// Writes (CREATE / SET / DELETE / MERGE / REMOVE) are durably
    /// committed (WAL append + manifest CAS) **before this method
    /// returns** — the executor calls `commit_batch()` internally at
    /// the end of every write plan. Call `client.flush()` to push the
    /// memtable into L0 SSTs once enough writes have accumulated.
    ///
    /// Reads run on the latest committed snapshot without waiting for the
    /// writer lock, so several threads can query one client at once and a
    /// long write does not hold them up.
    ///
    /// `timeout_ms` aborts the query with `QueryTimeoutError` once that much
    /// wall time has passed since the call, waiting for the client's lock
    /// included. A write that times out is discarded, not committed.
    /// `max_rows` aborts a read with `QueryRowCapError` as soon as any step
    /// produces more rows than that; writes ignore it.
    ///
    /// `max_memory_bytes` replaces the client's `query_memory_max_bytes`
    /// for this call (`0` = no per-query budget); a query that needs more
    /// raises `QueryMemoryError`. `cancel` takes a [`CancelToken`]: calling
    /// its `cancel()` from another thread stops the query with
    /// `QueryCancelledError`. Ctrl-C (`KeyboardInterrupt`) while this call
    /// waits stops the query too, then raises as usual.
    ///
    /// The query runs on a worker thread of its own, so a long query never
    /// holds up other queries, the client's background work, or the
    /// calling thread's signal handling.
    #[pyo3(signature = (query, params=None, *, timeout_ms=None, max_rows=None, max_memory_bytes=None, cancel=None))]
    #[allow(clippy::too_many_arguments)]
    fn cypher(
        &self,
        py: Python<'_>,
        query: &str,
        params: Option<&Bound<'_, PyDict>>,
        timeout_ms: Option<u64>,
        max_rows: Option<usize>,
        max_memory_bytes: Option<usize>,
        cancel: Option<CancelToken>,
    ) -> PyResult<Py<QueryResult>> {
        let job = self.query_job(py, query, params, timeout_ms, max_rows, max_memory_bytes)?;
        let flag = cancel.map(|token| token.flag).unwrap_or_default();
        let (tx, rx) = std::sync::mpsc::channel();
        let handle = self.runtime.handle().clone();
        let worker_flag = flag.clone();
        self.runtime.spawn_blocking(move || {
            let _ = tx.send(handle.block_on(job.run(worker_flag)));
        });
        // `Receiver` is `Send` but not `Sync`: move it into each wait and
        // back out, so the GIL is released while waiting.
        let wait = |py: Python<'_>, rx: std::sync::mpsc::Receiver<PyResult<QueryResult>>| {
            py.allow_threads(move || {
                let got = rx.recv_timeout(SIGNAL_POLL);
                (got, rx)
            })
        };
        let mut rx = rx;
        loop {
            let (got, back) = wait(py, rx);
            rx = back;
            match got {
                Ok(result) => return Py::new(py, result?),
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                    if let Err(interrupt) = py.check_signals() {
                        // Ctrl-C (or any signal handler that raised): stop
                        // the query, wait for it to let go, then raise. A
                        // second interrupt stops waiting.
                        flag.store(true, Ordering::Relaxed);
                        loop {
                            let (got, back) = wait(py, rx);
                            rx = back;
                            match got {
                                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                                    if py.check_signals().is_err() {
                                        break;
                                    }
                                }
                                _ => break,
                            }
                        }
                        return Err(interrupt);
                    }
                }
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                    return Err(PyRuntimeError::new_err("the query worker thread panicked"));
                }
            }
        }
    }

    /// Async sibling of [`Client::cypher`]. Returns a Python coroutine
    /// that resolves to a [`QueryResult`]. Cancelling the awaiting task
    /// (`task.cancel()`, `asyncio.wait_for` timing out, Ctrl-C under
    /// `asyncio.run`) stops the query; `cancel` works as in `cypher`.
    #[pyo3(signature = (query, params=None, *, timeout_ms=None, max_rows=None, max_memory_bytes=None, cancel=None))]
    #[allow(clippy::too_many_arguments)]
    fn acypher<'py>(
        &self,
        py: Python<'py>,
        query: &str,
        params: Option<&Bound<'_, PyDict>>,
        timeout_ms: Option<u64>,
        max_rows: Option<usize>,
        max_memory_bytes: Option<usize>,
        cancel: Option<CancelToken>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let job = self.query_job(py, query, params, timeout_ms, max_rows, max_memory_bytes)?;
        let flag = cancel.map(|token| token.flag).unwrap_or_default();
        let handle = self.runtime.handle().clone();
        let worker_flag = flag.clone();
        let worker = self
            .runtime
            .spawn_blocking(move || handle.block_on(job.run(worker_flag)));
        // Dropped un-disarmed when asyncio cancels the coroutine, even
        // before its future is first polled.
        let mut guard = CancelOnDrop(Some(flag));
        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            let result = worker.await;
            guard.disarm();
            let result = result
                .map_err(|e| PyRuntimeError::new_err(format!("query worker failed: {e}")))??;
            Python::with_gil(|py| Py::new(py, result))
        })
    }

    /// The default per-query memory budget in bytes (`0` = none).
    #[getter]
    fn query_memory_max_bytes(&self) -> usize {
        self.limits.query_bytes
    }

    /// The process resident-memory ceiling in bytes (`0` = none).
    #[getter]
    fn memory_max_bytes(&self) -> usize {
        self.limits.process_bytes
    }

    /// Return `(hits, misses, inserts, usage_bytes)` for the cache.
    fn cache_stats(&self) -> (u64, u64, u64, usize) {
        (
            self.cache.hits(),
            self.cache.misses(),
            self.cache.inserts(),
            self.cache.usage(),
        )
    }

    fn namespace_prefix(&self) -> String {
        self.paths.namespace_prefix().as_ref().to_string()
    }

    /// Inspect the absolute URI form of the underlying store, for
    /// debugging.
    fn store_repr(&self) -> String {
        format!("{:?}", self.store)
    }
}

impl Client {
    /// What an applied compaction should sweep afterwards, if anything.
    fn auto_sweep(&self) -> Option<(ManifestStore, Duration)> {
        self.auto_sweep_min_age.map(|age| {
            (
                ManifestStore::new(self.store.clone(), self.paths.clone()),
                age,
            )
        })
    }

    /// Shared body of [`Client::merge_nodes`] (`merge = true`) and
    /// [`Client::put_nodes`].
    fn stage_nodes(
        &self,
        py: Python<'_>,
        label: &str,
        rows: &Bound<'_, PyList>,
        merge: bool,
    ) -> PyResult<usize> {
        let mut parsed: Vec<(NodeId, BTreeMap<String, Value>)> = Vec::with_capacity(rows.len());
        for (idx, row_obj) in rows.iter().enumerate() {
            let row = row_obj
                .downcast::<PyDict>()
                .map_err(|_| PyValueError::new_err(format!("row #{idx} is not a dict")))?;
            // `_id` is the internal node id, as in Cypher. A legacy row keyed by
            // `id` still works, and its `id` stays a property so `n.id` reads it.
            let (id_key, id_obj) = match row.get_item("_id")? {
                Some(v) => ("_id", v),
                None => (
                    "id",
                    row.get_item("id")?.ok_or_else(|| {
                        PyValueError::new_err(format!(
                            "row #{idx} is missing the required '_id' key (UUID string)"
                        ))
                    })?,
                ),
            };
            let id_str: String = id_obj.extract().map_err(|_| {
                PyValueError::new_err(format!("row #{idx} '{id_key}' is not a string"))
            })?;
            let id = parse_node_id(&id_str)?;
            let mut props = BTreeMap::new();
            for (k, v) in row.iter() {
                let key: String = k.extract()?;
                if key == "_id" {
                    continue;
                }
                props.insert(key, py_any_to_value(&v)?);
            }
            parsed.push((id, props));
        }
        let count = parsed.len();
        let label = label.to_string();
        let session = self.session.writer()?;
        let cache = self.cache.clone();
        py.allow_threads(|| {
            self.runtime.block_on(async move {
                let mut guard = session.lock().await;
                // Unique property names declared for this label (empty if none).
                let unique_props: Vec<String> = guard
                    .schema()
                    .label(&label)
                    .map(|d| {
                        d.properties
                            .iter()
                            .filter(|p| p.unique)
                            .map(|p| p.name.clone())
                            .collect()
                    })
                    .unwrap_or_default();
                let mut nodes: Vec<(NodeId, Vec<String>, BTreeMap<String, Value>)> =
                    Vec::with_capacity(count);
                // Rows repeating an id fold into one node, so the unique checks
                // below see only each id's final value.
                let mut slot: std::collections::HashMap<NodeId, usize> =
                    std::collections::HashMap::new();
                if merge {
                    // Read-modify-write against the RYOW overlay, so nodes staged
                    // by earlier calls count too.
                    let snap = guard.overlay_snapshot().with_cache(cache);
                    // One batched read for every id. The empty label asks for
                    // each node under whatever labels it has, so they can be
                    // unioned; a per-id point read would decode a whole row
                    // group of a compacted SST for every row.
                    let mut distinct: Vec<NodeId> = parsed.iter().map(|(id, _)| *id).collect();
                    distinct.sort_unstable();
                    distinct.dedup();
                    let found = snap
                        .batch_lookup_nodes("", &distinct)
                        .await
                        .map_err(map_storage_err)?;
                    let mut stored: std::collections::HashMap<NodeId, NodeView> = distinct
                        .into_iter()
                        .zip(found)
                        .filter_map(|(id, view)| view.map(|view| (id, view)))
                        .collect();
                    for (id, props) in parsed {
                        let i = match slot.get(&id) {
                            Some(&i) => i,
                            None => {
                                let (labels, base) = match stored.remove(&id) {
                                    Some(n) => (
                                        n.labels.iter().cloned().collect(),
                                        BTreeMap::from(n.properties),
                                    ),
                                    None => (Vec::new(), BTreeMap::new()),
                                };
                                slot.insert(id, nodes.len());
                                nodes.push((id, labels, base));
                                nodes.len() - 1
                            }
                        };
                        let (_, labels, current) = &mut nodes[i];
                        if !labels.contains(&label) {
                            labels.push(label.clone());
                        }
                        for (k, v) in props {
                            if matches!(v, Value::Null) {
                                current.remove(&k);
                            } else {
                                current.insert(k, v);
                            }
                        }
                    }
                } else {
                    // Replace semantics: the last row for an id wins.
                    for (id, props) in parsed {
                        match slot.get(&id) {
                            Some(&i) => nodes[i].2 = props,
                            None => {
                                slot.insert(id, nodes.len());
                                nodes.push((id, vec![label.clone()], props));
                            }
                        }
                    }
                }
                let mut seen: std::collections::HashMap<(String, String), NodeId> =
                    std::collections::HashMap::new();
                for (id, labels, props) in nodes {
                    // Committed + already-staged duplicates, via the RYOW overlay.
                    // The node's own row is excluded: this write replaces it.
                    namidb_query::enforce_node_unique_constraints(
                        &guard,
                        &labels,
                        &props,
                        Some(id),
                    )
                    .await
                    .map_err(PyValueError::new_err)?;
                    // Two rows in THIS batch carrying the same unique value.
                    for uprop in &unique_props {
                        if let Some(v) = props.get(uprop) {
                            let key = (uprop.clone(), format!("{v:?}"));
                            if let Some(prev) = seen.insert(key, id) {
                                if prev != id {
                                    return Err(PyValueError::new_err(format!(
                                        "{label}.{uprop} = {v:?} appears on two ids in the same \
                                     batch (unique constraint)"
                                    )));
                                }
                            }
                        }
                    }
                    let record = NodeWriteRecord {
                        properties: props,
                        schema_version: 0,
                        ..Default::default()
                    };
                    guard
                        .upsert_node_with_labels(labels, id, &record)
                        .map_err(map_storage_err)?;
                }
                Ok::<_, PyErr>(())
            })
        })?;
        Ok(count)
    }

    fn scan_nodes(
        &self,
        py: Python<'_>,
        label: &str,
        limit: Option<usize>,
    ) -> PyResult<Vec<NodeView>> {
        py.allow_threads(|| {
            self.runtime.block_on(async {
                let owned = self.session.snapshot(None).await?;
                let snap = owned.borrow().with_cache(self.cache.clone());
                match limit {
                    Some(limit) => {
                        snap.scan_label_with_predicates_and_projection_limited(
                            label,
                            &[],
                            None,
                            limit,
                        )
                        .await
                    }
                    None => snap.scan_label(label).await,
                }
                .map_err(map_storage_err)
            })
        })
    }

    fn scan_edges(
        &self,
        py: Python<'_>,
        edge_type: &str,
        limit: Option<usize>,
    ) -> PyResult<Vec<EdgeView>> {
        py.allow_threads(|| {
            self.runtime.block_on(async {
                let owned = self.session.snapshot(None).await?;
                let snap = owned.borrow().with_cache(self.cache.clone());
                match limit {
                    // The cursor reads about `limit` edges per SST.
                    Some(limit) => match snap.edge_scan_cursor(edge_type).await {
                        Ok(mut cursor) => cursor.next_batch(limit).await,
                        Err(error) => Err(error),
                    },
                    None => snap.scan_edge_type(edge_type).await,
                }
                .map_err(map_storage_err)
            })
        })
    }
}

/// How many rows `iter_label` / `iter_edge_type` read per storage call.
const ITER_BATCH: usize = 1024;

/// Iterator returned by [`Client::iter_label`]. It reads the label one
/// batch at a time with the GIL released, from the snapshot it was
/// created on, which it keeps alive (and its files with it) until it is
/// dropped.
#[pyclass(module = "namidb")]
pub struct NodeIter {
    client: Py<Client>,
    snapshot: ReadSnapshot,
    cursor: NodeScanCursor,
    batch: std::vec::IntoIter<NodeView>,
    remaining: Option<usize>,
}

#[pymethods]
impl NodeIter {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__<'py>(&mut self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        if self.remaining == Some(0) {
            return Ok(None);
        }
        if self.batch.len() == 0 {
            let want = self.remaining.map_or(ITER_BATCH, |r| r.min(ITER_BATCH));
            let client = self.client.borrow(py);
            let client: &Client = &client;
            let (snapshot, cursor) = (&self.snapshot, &mut self.cursor);
            let rows = py.allow_threads(|| {
                client.runtime.block_on(async {
                    let snap = snapshot.borrow().with_cache(client.cache.clone());
                    cursor
                        .next_batch(&snap, want)
                        .await
                        .map_err(map_storage_err)
                })
            })?;
            self.batch = rows.into_iter();
        }
        let Some(view) = self.batch.next() else {
            self.remaining = Some(0);
            return Ok(None);
        };
        if let Some(remaining) = &mut self.remaining {
            *remaining -= 1;
        }
        node_view_to_py(py, &view).map(Some)
    }
}

/// Iterator returned by [`Client::iter_edge_type`]. It reads the type one
/// batch at a time with the GIL released, from the snapshot it was created
/// on, which it keeps alive (and its files with it) until it is dropped.
#[pyclass(module = "namidb")]
pub struct EdgeIter {
    client: Py<Client>,
    _snapshot: ReadSnapshot,
    cursor: EdgeScanCursor,
    batch: std::vec::IntoIter<EdgeView>,
    remaining: Option<usize>,
}

#[pymethods]
impl EdgeIter {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__<'py>(&mut self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        if self.remaining == Some(0) {
            return Ok(None);
        }
        if self.batch.len() == 0 {
            let want = self.remaining.map_or(ITER_BATCH, |r| r.min(ITER_BATCH));
            let client = self.client.borrow(py);
            let runtime = &client.runtime;
            let cursor = &mut self.cursor;
            let rows = py.allow_threads(|| {
                runtime.block_on(async { cursor.next_batch(want).await.map_err(map_storage_err) })
            })?;
            self.batch = rows.into_iter();
        }
        let Some(view) = self.batch.next() else {
            self.remaining = Some(0);
            return Ok(None);
        };
        if let Some(remaining) = &mut self.remaining {
            *remaining -= 1;
        }
        edge_view_to_py(py, &view).map(Some)
    }
}

// ── Embedded maintenance ──────────────────────────────────────────────

#[derive(Debug)]
struct CompactionReport {
    applied: bool,
    manifest_version_before: u64,
    manifest_version_after: u64,
    l0_before: usize,
    l0_after: usize,
    source_ssts_removed: usize,
    new_ssts_written: usize,
    bloom_sidecars_written: usize,
}

/// Compact one immutable basis without retaining the foreground writer lock.
///
/// A separate mutex serialises compaction passes, while ordinary writes remain
/// free to acquire `session` throughout the expensive prepare phase. Storage's
/// install step folds those newer writes/flushes into the current manifest.
async fn run_compaction_inner(
    session: Arc<Writer>,
    compaction_lock: Arc<Mutex<()>>,
    auto_sweep: Option<(ManifestStore, Duration)>,
) -> PyResult<CompactionReport> {
    let _compaction_guard = compaction_lock.lock().await;
    let basis = {
        let guard = session.lock().await;
        guard.compaction_basis()
    };
    let manifest_version_before = basis.manifest_version();
    let l0_before = basis.max_l0_bucket_len();

    if !basis.needs_compaction() {
        // Re-sample after re-acquiring the writer: a concurrent foreground
        // flush may have advanced the manifest while this no-op pass ran.
        let guard = session.lock().await;
        return Ok(CompactionReport {
            applied: false,
            manifest_version_before,
            manifest_version_after: guard.snapshot().manifest().manifest.version,
            l0_before,
            l0_after: guard.max_l0_bucket_len(),
            source_ssts_removed: 0,
            new_ssts_written: 0,
            bloom_sidecars_written: 0,
        });
    }

    let schema = basis.schema().clone();
    // No WriterSession guard is alive across this await: all expensive object
    // I/O, CPU merging, and vector/text index construction happen off-lock.
    let prepared = basis.prepare(&schema).await.map_err(map_storage_err)?;

    // Let already-ready foreground work join the FIFO writer queue before the
    // brief install section, mirroring the server maintenance loop.
    tokio::task::yield_now().await;
    let mut guard = session.lock().await;
    let outcome = guard
        .install_prepared_compaction(prepared)
        .await
        .map_err(map_storage_err)?;
    let l0_after = guard.max_l0_bucket_len();
    let applied = outcome.source_ssts_removed > 0;
    if let Some((manifest_store, min_age)) = auto_sweep.filter(|_| applied) {
        // The merged-away inputs and the WAL earlier flushes retired stay on
        // disk until a sweep. The pass is already installed, so a failed sweep
        // only leaves them for the next one.
        let _ = sweep_locked(&guard, &manifest_store, min_age, true).await;
    }

    Ok(CompactionReport {
        applied,
        manifest_version_before,
        manifest_version_after: outcome.committed.manifest.version,
        l0_before,
        l0_after,
        source_ssts_removed: outcome.source_ssts_removed,
        new_ssts_written: outcome.new_ssts_written,
        bloom_sidecars_written: outcome.bloom_sidecars_written,
    })
}

/// Sweep orphaned objects. The caller holds both the compaction lock and the
/// writer guard, so no prepared compaction output is waiting to be installed
/// and no flush or commit sits between its object PUT and the manifest CAS.
/// Reads run on snapshots taken without the writer lock, so the horizon is
/// the oldest version a read in this process still holds, or the current
/// version when none is running. It is safe without that lock: publishing
/// here first means a read that has not registered yet will load the current
/// version, and a read that loaded an older one registered it in the same
/// step (see [`Writer`]). The published version cannot move again until the
/// guard drops.
/// Readers in other processes are covered only by pin leases: `min_age`
/// counts from an object's write, not from when it stopped being referenced.
async fn sweep_locked(
    guard: &WriterGuard<'_>,
    manifest_store: &ManifestStore,
    min_age: Duration,
    delete: bool,
) -> PyResult<JanitorReport> {
    guard.publish();
    let horizon = guard.reads.retention_horizon();
    sweep_orphans(manifest_store, horizon, min_age, 1, delete)
        .await
        .map_err(map_storage_err)
}

/// Point compaction scratch at `spool_dir`, else `NAMIDB_SPOOL_DIR`, else
/// `<root>/.namidb-spool` for a `file://` URI, so a big compaction fills the
/// graph volume instead of `/var/tmp`. The leading dot keeps it from ever
/// parsing as a namespace. A default that cannot be created (a read-only
/// root) keeps the platform fallback; an explicit `spool_dir` must work.
/// The setting is process-wide and every client resets it, so a later
/// `memory://` or `s3://` client does not inherit a `file://` graph's dir.
fn configure_spool_dir(uri: &str, spool_dir: Option<String>) -> PyResult<()> {
    let explicit = spool_dir.is_some();
    let dir = spool_dir
        .map(std::path::PathBuf::from)
        .or_else(|| {
            std::env::var_os("NAMIDB_SPOOL_DIR")
                .filter(|v| !v.is_empty())
                .map(std::path::PathBuf::from)
        })
        .or_else(|| {
            let rest = uri.strip_prefix("file://")?;
            let root = rest.split_once('?').map_or(rest, |(path, _)| path);
            Some(std::path::Path::new(root).join(".namidb-spool"))
        });
    let dir = match dir {
        Some(dir) => match std::fs::create_dir_all(&dir) {
            Ok(()) => Some(dir),
            Err(e) if explicit => {
                return Err(PyValueError::new_err(format!(
                    "spool_dir {}: {e}",
                    dir.display()
                )))
            }
            Err(_) => None,
        },
        None => None,
    };
    namidb_storage::set_default_spool_dir(dir);
    Ok(())
}

fn compaction_report_to_py(py: Python<'_>, report: &CompactionReport) -> PyResult<Py<PyDict>> {
    let d = PyDict::new_bound(py);
    d.set_item("applied", report.applied)?;
    d.set_item("manifest_version_before", report.manifest_version_before)?;
    d.set_item("manifest_version_after", report.manifest_version_after)?;
    d.set_item("l0_before", report.l0_before)?;
    d.set_item("l0_after", report.l0_after)?;
    d.set_item("source_ssts_removed", report.source_ssts_removed)?;
    d.set_item("new_ssts_written", report.new_ssts_written)?;
    d.set_item("bloom_sidecars_written", report.bloom_sidecars_written)?;
    Ok(d.into())
}

// ── Cypher execution path (shared between sync + async) ───────────────

#[cfg(feature = "vector-index")]
fn vector_index_descriptor_from(
    cvi: &namidb_query::parser::ast::CreateVectorIndexClause,
) -> namidb_storage::manifest::VectorIndexDescriptor {
    use namidb_query::parser::ast::{VectorMetric as M, VectorQuantization as Q};

    let metric = match cvi.metric {
        M::Cosine => namidb_storage::manifest::VectorMetric::Cosine,
        M::Dot => namidb_storage::manifest::VectorMetric::Dot,
        M::Euclidean => namidb_storage::manifest::VectorMetric::Euclidean,
    };
    let quantization = match cvi.quantization {
        Q::None => namidb_storage::manifest::VectorQuantization::None,
        Q::Int8 => namidb_storage::manifest::VectorQuantization::Int8,
    };
    // Keep these defaults byte-for-byte aligned with the server and
    // `namidb_ann::BuildParams::default()`.
    namidb_storage::manifest::VectorIndexDescriptor {
        name: cvi.name.name.clone(),
        label: cvi.label.name.clone(),
        property: cvi.property.name.clone(),
        dim: cvi.dim,
        metric,
        r: cvi.r.unwrap_or(64),
        l_build: cvi.l_build.unwrap_or(128),
        alpha: cvi.alpha.unwrap_or(1.2),
        quantization,
    }
}

fn empty_query_result() -> QueryResult {
    QueryResult {
        columns: vec![],
        rows: vec![],
    }
}

/// Parse, plan and run one Cypher statement. Reads run on a committed
/// snapshot without the writer lock; schema DDL and write plans take the
/// lock and are planned again under it, because a plan built from the
/// lock-free snapshot can be stale by the time the lock is held.
async fn run_cypher(
    session: &Session,
    query: &str,
    params: &Params,
    cache: SstCache,
    deadline: Option<Instant>,
    row_cap: Option<usize>,
    cancel: &AtomicBool,
) -> PyResult<QueryResult> {
    let parsed = cypher_parse(query).map_err(parse_errs_to_pyerr)?;
    if !is_schema_ddl(&parsed) {
        let owned = tokio::select! {
            owned = session.snapshot(deadline) => owned?,
            _ = cancelled(cancel) => return Err(exec_err_to_pyerr(ExecError::Cancelled)),
        };
        let snap = owned.borrow().with_cache(cache);
        if let Some(result) = run_read(&parsed, &snap, params, deadline, row_cap).await? {
            return Ok(result);
        }
    }
    let writer = session.writer()?;
    let mut guard = tokio::select! {
        guard = writer.lock_until(deadline) => guard?,
        _ = cancelled(cancel) => return Err(exec_err_to_pyerr(ExecError::Cancelled)),
    };
    run_write(&mut guard, &parsed, params, deadline).await
}

fn is_schema_ddl(parsed: &Query) -> bool {
    parsed.as_create_vector_index().is_some()
        || parsed.as_create_fulltext_index().is_some()
        || parsed.as_drop_vector_index().is_some()
        || parsed.as_drop_fulltext_index().is_some()
        || parsed.as_alter_fulltext_index().is_some()
        || parsed.as_create_constraint().is_some()
        || parsed.as_drop_constraint().is_some()
        || parsed.as_create_index().is_some()
}

/// The read side of [`run_cypher`]: SHOW, EXPLAIN and read plans. Returns
/// `None` when the statement writes.
async fn run_read(
    parsed: &Query,
    snap: &namidb_storage::Snapshot<'_>,
    params: &Params,
    deadline: Option<Instant>,
    row_cap: Option<usize>,
) -> PyResult<Option<QueryResult>> {
    let manifest = &snap.manifest().manifest;
    if let Some(c) = parsed.as_show_schema() {
        use namidb_query::parser::ast::ShowKind;
        let rows = match c.kind {
            ShowKind::Constraints => show_constraints_rows(&manifest.schema),
            ShowKind::Indexes => show_indexes_rows(manifest),
        };
        return Ok(Some(QueryResult {
            columns: match c.kind {
                ShowKind::Constraints => show_schema_columns(),
                ShowKind::Indexes => show_indexes_columns(),
            },
            rows,
        }));
    }

    let catalog = StatsCatalog::from_manifest(manifest);
    let plan = build_plan(parsed, &catalog).map_err(lower_err_to_pyerr)?;

    // `EXPLAIN [RAW] [VERBOSE] <query>`: render the plan instead of
    // executing — the same rendering (tree + `# route:` footer) the server
    // serves. Without this check the embedded client silently EXECUTED the
    // query, so an `EXPLAIN CREATE ...` wrote data.
    if parsed.explain {
        let rows = namidb_query::explain_plan_lines(parsed, &plan, snap, &catalog)
            .into_iter()
            .map(|line| {
                let mut row = Row::new();
                row.set("plan", RuntimeValue::String(line));
                row
            })
            .collect();
        return Ok(Some(QueryResult {
            columns: vec!["plan".into()],
            rows,
        }));
    }
    if plan.contains_write() {
        return Ok(None);
    }

    let rows = execute_with_limits(&plan, snap, params, deadline, row_cap)
        .await
        .map_err(exec_err_to_pyerr)?;
    // One shared implementation across the embedded client, HTTP and Bolt:
    // three surfaces disagreeing about column order is its own bug.
    let columns = namidb_query::result_columns(&plan, &rows);
    Ok(Some(QueryResult { columns, rows }))
}

/// The write side of [`run_cypher`], run under the held writer guard.
async fn run_write(
    guard: &mut WriterSession,
    parsed: &Query,
    params: &Params,
    deadline: Option<Instant>,
) -> PyResult<QueryResult> {
    // Schema DDL / introspection is intercepted before planning — these clauses
    // never lower to a `LogicalPlan`. Running them as the sole statement here
    // lets the embedded client issue them directly (no Bolt/HTTP round-trip).
    #[cfg(feature = "vector-index")]
    if let Some(cvi) = parsed.as_create_vector_index() {
        let desc = vector_index_descriptor_from(cvi);
        guard
            .register_vector_index(desc, cvi.if_not_exists)
            .await
            .map_err(map_storage_err)?;
        return Ok(empty_query_result());
    }
    #[cfg(feature = "text-index")]
    if let Some(cfi) = parsed.as_create_fulltext_index() {
        let desc = namidb_storage::manifest::TextIndexDescriptor::with_analyzer(
            cfi.name.name.clone(),
            cfi.label.name.clone(),
            cfi.properties.iter().map(|p| p.name.clone()).collect(),
            cfi.analyzer.unwrap_or_default(),
        );
        guard
            .register_text_index(desc, cfi.if_not_exists)
            .await
            .map_err(map_storage_err)?;
        return Ok(empty_query_result());
    }
    #[cfg(feature = "vector-index")]
    if let Some(dvi) = parsed.as_drop_vector_index() {
        guard
            .drop_vector_index(&dvi.name.name, dvi.if_exists)
            .await
            .map_err(map_storage_err)?;
        return Ok(empty_query_result());
    }
    #[cfg(feature = "text-index")]
    if let Some(dfi) = parsed.as_drop_fulltext_index() {
        guard
            .drop_text_index(&dfi.name.name, dfi.if_exists)
            .await
            .map_err(map_storage_err)?;
        return Ok(empty_query_result());
    }
    // 3.8: `ALTER FULLTEXT INDEX … SET OPTIONS {analyzer: …}`. The embedded
    // session runs no background maintenance, so a rebuild the ALTER asks
    // for runs here, before the call returns.
    #[cfg(feature = "text-index")]
    if let Some(afi) = parsed.as_alter_fulltext_index() {
        let name = afi.name.name.as_str();
        let current = guard
            .current_manifest()
            .text_indexes
            .iter()
            .find(|descriptor| descriptor.name == name)
            .map(|descriptor| descriptor.effective_analyzer())
            .ok_or_else(|| {
                map_storage_err(namidb_storage::Error::precondition(format!(
                    "no text index named `{name}` exists"
                )))
            })?;
        let target = afi
            .resolve(current)
            .map_err(|message| map_storage_err(namidb_storage::Error::precondition(message)))?;
        let (_, change) = guard
            .alter_text_index_analyzer(name, target)
            .await
            .map_err(map_storage_err)?;
        if change == namidb_storage::TextAnalyzerChange::Pending {
            guard
                .reanalyze_text_index_now(name)
                .await
                .map_err(map_storage_err)?;
        }
        return Ok(empty_query_result());
    }
    if let Some(c) = parsed.as_create_constraint() {
        let properties: Vec<String> = c.properties.iter().map(|p| p.name.clone()).collect();
        guard
            .create_unique_constraint_named(
                c.name.as_ref().map(|n| n.name.as_str()),
                &c.label.name,
                &properties,
                c.if_not_exists,
            )
            .await
            .map_err(map_storage_err)?;
        return Ok(empty_query_result());
    }
    if let Some(c) = parsed.as_drop_constraint() {
        let properties: Vec<String> = c.properties.iter().map(|p| p.name.clone()).collect();
        guard
            .drop_unique_constraint(
                namidb_storage::DropConstraintTarget {
                    name: c.name.as_ref().map(|n| n.name.as_str()),
                    label: c.label.as_ref().map(|l| l.name.as_str()),
                    properties: &properties,
                },
                c.if_exists,
            )
            .await
            .map_err(map_storage_err)?;
        return Ok(empty_query_result());
    }
    if let Some(c) = parsed.as_create_index() {
        let properties: Vec<String> = c.properties.iter().map(|p| p.name.clone()).collect();
        let name = c.name.as_ref().map(|n| n.name.as_str());
        if properties.len() > 1 {
            guard
                .create_composite_index_named(name, &c.label.name, &properties, c.if_not_exists)
                .await
                .map_err(map_storage_err)?;
        } else {
            guard
                .create_property_index_named(name, &c.label.name, &properties[0], c.if_not_exists)
                .await
                .map_err(map_storage_err)?;
        }
        return Ok(empty_query_result());
    }
    let catalog = StatsCatalog::from_manifest(&guard.snapshot().manifest().manifest);
    let plan = build_plan(parsed, &catalog).map_err(lower_err_to_pyerr)?;
    let rows = execute_write_with_deadline(&plan, guard, params, deadline)
        .await
        .map_err(exec_err_to_pyerr)?
        .rows;
    let columns = namidb_query::result_columns(&plan, &rows);
    Ok(QueryResult { columns, rows })
}

/// One Cypher statement with everything it needs, owned, so it can run on a
/// worker thread.
struct QueryJob {
    session: Session,
    query: String,
    params: Params,
    cache: SstCache,
    deadline: Option<Instant>,
    row_cap: Option<usize>,
    budget: Option<Arc<QueryMemoryBudget>>,
}

impl QueryJob {
    /// Run under the cancel flag and the memory budget, mapping a memory
    /// stop to `QueryMemoryError` with this client's knobs.
    async fn run(self, flag: Arc<AtomicBool>) -> PyResult<QueryResult> {
        let QueryJob {
            session,
            query,
            params,
            cache,
            deadline,
            row_cap,
            budget,
        } = self;
        namidb_storage::cancel::with_cancel_flag(
            flag.clone(),
            with_query_memory(
                budget,
                run_cypher(&session, &query, &params, cache, deadline, row_cap, &flag),
            ),
        )
        .await
    }
}

impl Client {
    /// Validate a statement's arguments and package it as a [`QueryJob`].
    fn query_job(
        &self,
        _py: Python<'_>,
        query: &str,
        params: Option<&Bound<'_, PyDict>>,
        timeout_ms: Option<u64>,
        max_rows: Option<usize>,
        max_memory_bytes: Option<usize>,
    ) -> PyResult<QueryJob> {
        let params = match params {
            Some(d) => py_dict_to_params(d)?,
            None => Params::new(),
        };
        Ok(QueryJob {
            session: self.session.clone(),
            query: query.to_string(),
            params,
            cache: self.cache.clone(),
            deadline: timeout_ms.map(|ms| Instant::now() + Duration::from_millis(ms)),
            row_cap: max_rows,
            budget: self.limits.budget(max_memory_bytes),
        })
    }
}

// ── QueryResult ───────────────────────────────────────────────────────

/// Result of a Cypher query. Wraps `Vec<namidb_query::Row>` and exposes
/// it to Python as a list-of-dicts and as Arrow / pandas /
/// polars.
#[pyclass(module = "namidb")]
pub struct QueryResult {
    columns: Vec<String>,
    rows: Vec<Row>,
}

#[pymethods]
impl QueryResult {
    /// Column names in the projection order of the first row. Empty
    /// when the query returned zero rows (Cypher does not surface a
    /// schema independently of the row-set in v0).
    #[getter]
    fn columns(&self) -> Vec<String> {
        self.columns.clone()
    }

    /// Number of rows in the result.
    fn __len__(&self) -> usize {
        self.rows.len()
    }

    fn __repr__(&self) -> String {
        format!(
            "QueryResult(rows={}, columns={:?})",
            self.rows.len(),
            self.columns
        )
    }

    /// Materialise the result as a `list[dict[str, Any]]`. Each row is
    /// a dict keyed by binding name; values are converted from
    /// [`RuntimeValue`] following the Cypher-to-Python mapping in the
    /// crate-level docstring.
    fn rows<'py>(&self, py: Python<'py>) -> PyResult<Py<PyList>> {
        let list = PyList::empty_bound(py);
        for row in &self.rows {
            list.append(row_to_py_dict(py, row, Some(&self.columns))?)?;
        }
        Ok(list.into())
    }

    /// First row as `dict[str, Any]` or `None` if the result is empty.
    fn first<'py>(&self, py: Python<'py>) -> PyResult<Option<Py<PyDict>>> {
        match self.rows.first() {
            Some(r) => Ok(Some(row_to_py_dict(py, r, Some(&self.columns))?.into())),
            None => Ok(None),
        }
    }

    /// Materialise the result as a `pyarrow.Table`. Column types are
    /// inferred by `pyarrow.array` from the Python-side row values
    /// (`int → int64`, `float → float64`, `bool → bool_`, `str →
    /// string`, `bytes → binary`, `datetime.date → date32`,
    /// `datetime.datetime` UTC `→ timestamp[us, UTC]`, etc.). Columns
    /// holding `Node` / `Rel` / `Map` / `Path` values land as
    /// pyarrow `struct` / `list` types. Mixed-type columns may fail
    /// at inference time and propagate the pyarrow error as
    /// `RuntimeError`.
    fn to_arrow(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let pyarrow = import_pyarrow(py)?;
        let arrays = PyList::empty_bound(py);
        for col in &self.columns {
            let pylist = PyList::empty_bound(py);
            for row in &self.rows {
                let py_val = match row.bindings.get(col) {
                    Some(v) => runtime_value_to_py(py, v)?,
                    None => py.None(),
                };
                pylist.append(py_val)?;
            }
            let arr = pyarrow.call_method1("array", (pylist,))?;
            arrays.append(arr)?;
        }
        let table_cls = pyarrow.getattr("Table")?;
        let names = self.columns.clone();
        let table = table_cls.call_method1("from_arrays", (arrays, names))?;
        Ok(table.into())
    }

    /// `pandas.DataFrame` view of the result. Delegates to
    /// [`Self::to_arrow`] + `pyarrow.Table.to_pandas()`.
    fn to_pandas(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let table = self.to_arrow(py)?;
        let df = table.bind(py).call_method0("to_pandas")?;
        Ok(df.into())
    }

    /// `polars.DataFrame` view of the result. Delegates to
    /// [`Self::to_arrow`] + `polars.from_arrow(...)`. Requires the
    /// optional `polars` extra (`pip install 'namidb[polars]'`).
    fn to_polars(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let polars = py.import_bound("polars").map_err(|e| {
            pyo3::exceptions::PyImportError::new_err(format!(
                "polars is required for QueryResult.to_polars(). \
 Install it with `pip install 'namidb[polars]'`. \
 Original error: {e}"
            ))
        })?;
        let table = self.to_arrow(py)?;
        let df = polars.call_method1("from_arrow", (table,))?;
        Ok(df.into())
    }
}

// ── URI parsing ───────────────────────────────────────────────────────

/// Thin wrapper over [`namidb_storage::parse_uri`] that maps
/// [`UriError`] variants onto pyo3 exceptions. See the storage crate
/// for the canonical scheme reference.
fn parse_uri(uri: &str) -> PyResult<(Arc<dyn ObjectStore>, namidb_storage::NamespacePaths)> {
    namidb_storage::parse_uri(uri).map_err(|e| match e {
        namidb_storage::UriError::BackendInit { .. } => PyRuntimeError::new_err(e.to_string()),
        _ => PyValueError::new_err(e.to_string()),
    })
}

fn parse_node_id(id: &str) -> PyResult<NodeId> {
    let uuid = Uuid::parse_str(id)
        .map_err(|e| PyValueError::new_err(format!("invalid UUID '{id}': {e}")))?;
    Ok(NodeId::from_uuid(uuid))
}

// ── Value <-> Python conversions (storage-side Value) ─────────────────

fn py_dict_to_value_map(d: &Bound<'_, PyDict>) -> PyResult<BTreeMap<String, Value>> {
    let mut out = BTreeMap::new();
    for (k, v) in d.iter() {
        let key: String = k.extract()?;
        let value = py_any_to_value(&v)?;
        out.insert(key, value);
    }
    Ok(out)
}

fn py_any_to_value(v: &Bound<'_, PyAny>) -> PyResult<Value> {
    use pyo3::types::PyBytes;
    if v.is_none() {
        return Ok(Value::Null);
    }
    if let Ok(b) = v.extract::<bool>() {
        return Ok(Value::Bool(b));
    }
    if let Ok(i) = v.extract::<i64>() {
        return Ok(Value::I64(i));
    }
    if let Ok(f) = v.extract::<f64>() {
        return Ok(Value::F64(f));
    }
    if let Ok(s) = v.extract::<String>() {
        return Ok(Value::Str(s));
    }
    // Check actual Python `bytes` type rather than relying on `Vec<u8>`
    // extraction — a Python list-of-small-ints like `[1, 2, 3]` will
    // also extract as `Vec<u8>` and silently turn into Bytes.
    if v.is_instance_of::<PyBytes>() {
        return Ok(Value::Bytes(v.extract::<Vec<u8>>()?));
    }
    if let Ok(vec) = v.extract::<Vec<f32>>() {
        return Ok(Value::Vec(vec));
    }
    Err(PyValueError::new_err(format!(
        "unsupported Python value: {}",
        v.get_type().name()?
    )))
}

fn value_to_py(py: Python<'_>, v: &Value) -> PyResult<Py<PyAny>> {
    let _level = PyNestingLevel::enter()?;
    use pyo3::types::{PyBytes, PyFloat, PyString};
    use pyo3::IntoPy;
    Ok(match v {
        Value::Null => py.None(),
        Value::Bool(b) => b.into_py(py),
        Value::I64(i) => i.into_py(py),
        Value::F64(f) => PyFloat::new_bound(py, *f).into_any().unbind(),
        Value::Str(s) => PyString::new_bound(py, s).into_any().unbind(),
        Value::Bytes(b) => PyBytes::new_bound(py, b).into_any().unbind(),
        Value::Vec(v) => {
            let list = PyList::empty_bound(py);
            for x in v {
                list.append(*x)?;
            }
            list.into_any().unbind()
        }
        // A value a release before 3.8 stored nested past the storage decode
        // cut: read back as the tree it was written as.
        Value::Stored(stored) => {
            let value = stored
                .expand()
                .map_err(pyo3::exceptions::PyValueError::new_err)?;
            return value_to_py(py, &value);
        }
        Value::VecI8 { codes, scale } => {
            // Dequantize int8 to floats so Python sees a float vector.
            let list = PyList::empty_bound(py);
            for &c in codes {
                list.append(c as f32 * *scale)?;
            }
            list.into_any().unbind()
        }
        Value::Date(days) => {
            let epoch = NaiveDate::from_ymd_opt(1970, 1, 1).expect("static epoch");
            let d = epoch + chrono::Duration::days(*days as i64);
            d.into_py(py)
        }
        Value::DateTime(micros) => {
            let secs = micros.div_euclid(1_000_000);
            let extra_nanos = (micros.rem_euclid(1_000_000) as u32) * 1000;
            let dt = Utc
                .timestamp_opt(secs, extra_nanos)
                .single()
                .unwrap_or_else(|| Utc.timestamp_opt(0, 0).unwrap());
            dt.into_py(py)
        }
        Value::List(items) => {
            let list = PyList::empty_bound(py);
            for item in items {
                list.append(value_to_py(py, item)?)?;
            }
            list.into_any().unbind()
        }
        Value::Map(entries) => {
            let dict = PyDict::new_bound(py);
            for (k, val) in entries {
                dict.set_item(k, value_to_py(py, val)?)?;
            }
            dict.into_any().unbind()
        }
    })
}

fn node_view_to_py<'py>(py: Python<'py>, v: &NodeView) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new_bound(py);
    d.set_item("id", v.id.to_string())?;
    // `labels` is the full set; `label` stays as the representative (first)
    // label for backward compatibility with single-label consumers.
    d.set_item(
        "label",
        v.labels.iter().next().map(String::as_str).unwrap_or(""),
    )?;
    d.set_item("labels", v.labels.iter().cloned().collect::<Vec<String>>())?;
    d.set_item("lsn", v.lsn)?;
    d.set_item("schema_version", v.schema_version)?;
    let props = PyDict::new_bound(py);
    for (k, val) in v.properties.iter() {
        props.set_item(k, value_to_py(py, val)?)?;
    }
    d.set_item("properties", props)?;
    Ok(d)
}

fn edge_view_to_py<'py>(py: Python<'py>, v: &EdgeView) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new_bound(py);
    d.set_item("edge_type", &v.edge_type)?;
    d.set_item("src", v.src.to_string())?;
    d.set_item("dst", v.dst.to_string())?;
    d.set_item("lsn", v.lsn)?;
    let props = PyDict::new_bound(py);
    for (k, val) in &v.properties {
        props.set_item(k, value_to_py(py, val)?)?;
    }
    d.set_item("properties", props)?;
    Ok(d)
}

fn edge_list_to_py<'py>(py: Python<'py>, list: &EdgeListView) -> PyResult<Py<PyList>> {
    let out = PyList::empty_bound(py);
    for e in &list.edges {
        out.append(edge_view_to_py(py, e)?)?;
    }
    Ok(out.into())
}

// ── RuntimeValue <-> Python conversions (query-side, richer set) ──────

fn py_dict_to_params(d: &Bound<'_, PyDict>) -> PyResult<Params> {
    let mut out = Params::new();
    for (k, v) in d.iter() {
        let key: String = k.extract()?;
        out.insert(key, py_any_to_runtime_value(&v)?);
    }
    Ok(out)
}

fn py_any_to_runtime_value(v: &Bound<'_, PyAny>) -> PyResult<RuntimeValue> {
    use pyo3::types::PyBytes;
    if v.is_none() {
        return Ok(RuntimeValue::Null);
    }
    // bool MUST be checked before i64 — Python `True`/`False` extract
    // successfully as `i64` (1 / 0).
    if let Ok(b) = v.extract::<bool>() {
        return Ok(RuntimeValue::Bool(b));
    }
    if let Ok(i) = v.extract::<i64>() {
        return Ok(RuntimeValue::Integer(i));
    }
    if let Ok(f) = v.extract::<f64>() {
        return Ok(RuntimeValue::Float(f));
    }
    if let Ok(s) = v.extract::<String>() {
        return Ok(RuntimeValue::String(s));
    }
    // Check actual Python `bytes` type — a Python list-of-small-ints
    // like `[1, 2, 3]` would otherwise extract as `Vec<u8>` and turn
    // into Bytes instead of List.
    if v.is_instance_of::<PyBytes>() {
        return Ok(RuntimeValue::Bytes(v.extract::<Vec<u8>>()?));
    }
    // datetime/date before list/dict because they are *also* iterable.
    if let Ok(dt) = v.extract::<DateTime<Utc>>() {
        return Ok(RuntimeValue::DateTime(dt.timestamp_micros()));
    }
    if let Ok(d) = v.extract::<NaiveDate>() {
        let epoch = NaiveDate::from_ymd_opt(1970, 1, 1).expect("static epoch");
        let days = d.signed_duration_since(epoch).num_days() as i32;
        return Ok(RuntimeValue::Date(days));
    }
    if let Ok(list) = v.downcast::<PyList>() {
        let mut out = Vec::with_capacity(list.len());
        for item in list.iter() {
            out.push(py_any_to_runtime_value(&item)?);
        }
        return Ok(RuntimeValue::List(out));
    }
    if let Ok(dict) = v.downcast::<PyDict>() {
        let mut out = BTreeMap::new();
        for (k, v) in dict.iter() {
            let key: String = k.extract()?;
            out.insert(key, py_any_to_runtime_value(&v)?);
        }
        return Ok(RuntimeValue::Map(out));
    }
    Err(PyValueError::new_err(format!(
        "unsupported Python value for Cypher parameter: {}",
        v.get_type().name()?
    )))
}

/// Deepest list/map nesting converted to Python objects. The conversion
/// recurses once per level on the caller's (Python) thread, whose stack is
/// not ours to size; a value nested deeper (only a release before 3.8 could
/// store one, and its own reads refused it past about 62 levels) is an
/// error, never a stack overflow. The server reads such values back.
const PY_VALUE_MAX_NESTING: usize = 2_000;

std::thread_local! {
    static PY_VALUE_NESTING: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// One level of [`PY_VALUE_MAX_NESTING`], released when dropped.
struct PyNestingLevel;

impl PyNestingLevel {
    fn enter() -> PyResult<Self> {
        let depth = PY_VALUE_NESTING.with(|depth| {
            depth.set(depth.get() + 1);
            depth.get()
        });
        let level = PyNestingLevel;
        if depth > PY_VALUE_MAX_NESTING {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "a value nested more than {PY_VALUE_MAX_NESTING} levels deep cannot be \
                 converted to Python objects; read it through the server"
            )));
        }
        Ok(level)
    }
}

impl Drop for PyNestingLevel {
    fn drop(&mut self) {
        PY_VALUE_NESTING.with(|depth| depth.set(depth.get().saturating_sub(1)));
    }
}

fn runtime_value_to_py(py: Python<'_>, v: &RuntimeValue) -> PyResult<Py<PyAny>> {
    let _level = PyNestingLevel::enter()?;
    use pyo3::types::{PyBytes, PyFloat, PyString};
    use pyo3::IntoPy;
    Ok(match v {
        RuntimeValue::Null => py.None(),
        RuntimeValue::Bool(b) => b.into_py(py),
        RuntimeValue::Integer(i) => i.into_py(py),
        RuntimeValue::Float(f) => PyFloat::new_bound(py, *f).into_any().unbind(),
        RuntimeValue::String(s) => PyString::new_bound(py, s).into_any().unbind(),
        RuntimeValue::Bytes(b) => PyBytes::new_bound(py, b).into_any().unbind(),
        RuntimeValue::Vector(v) => {
            let list = PyList::empty_bound(py);
            for x in v {
                list.append(*x)?;
            }
            list.into_any().unbind()
        }
        RuntimeValue::Vector8 { codes, scale } => {
            // Dequantize int8 to floats so Python sees a float vector.
            let list = PyList::empty_bound(py);
            for &c in codes {
                list.append(c as f32 * *scale)?;
            }
            list.into_any().unbind()
        }
        RuntimeValue::List(items) => {
            let list = PyList::empty_bound(py);
            for item in items {
                list.append(runtime_value_to_py(py, item)?)?;
            }
            list.into_any().unbind()
        }
        RuntimeValue::Map(m) => {
            let d = PyDict::new_bound(py);
            for (k, val) in m {
                d.set_item(k, runtime_value_to_py(py, val)?)?;
            }
            d.into_any().unbind()
        }
        RuntimeValue::Node(n) => node_value_to_py(py, n)?.into_any().unbind(),
        RuntimeValue::Rel(r) => rel_value_to_py(py, r)?.into_any().unbind(),
        RuntimeValue::Date(days) => {
            let epoch = NaiveDate::from_ymd_opt(1970, 1, 1).expect("static epoch");
            let d = epoch + chrono::Duration::days(*days as i64);
            d.into_py(py)
        }
        RuntimeValue::DateTime(micros) => {
            let secs = micros.div_euclid(1_000_000);
            let extra_nanos = (micros.rem_euclid(1_000_000) as u32) * 1000;
            let dt = Utc
                .timestamp_opt(secs, extra_nanos)
                .single()
                .unwrap_or_else(|| Utc.timestamp_opt(0, 0).unwrap());
            dt.into_py(py)
        }
        // 3.6: DURATION / TIME as their ISO-8601 string, POINT as its
        // `{crs, srid, x, y[, z]}` dict (the same forms they are stored in).
        RuntimeValue::Duration(_) | RuntimeValue::Time { .. } => {
            namidb_query::exec::temporal::render_iso(v)
                .unwrap_or_default()
                .into_py(py)
        }
        RuntimeValue::Point(p) => runtime_value_to_py(py, &RuntimeValue::Map(p.to_map()))?,
        RuntimeValue::Path(items) => {
            let list = PyList::empty_bound(py);
            for item in items {
                list.append(runtime_value_to_py(py, item)?)?;
            }
            list.into_any().unbind()
        }
    })
}

fn node_value_to_py<'py>(py: Python<'py>, n: &NodeValue) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new_bound(py);
    d.set_item("_kind", "node")?;
    d.set_item("id", n.id.to_string())?;
    // `label` = representative (first) for back-compat; `labels` = full set.
    d.set_item(
        "label",
        n.labels.iter().next().map(String::as_str).unwrap_or(""),
    )?;
    d.set_item("labels", n.labels.iter().cloned().collect::<Vec<String>>())?;
    let props = PyDict::new_bound(py);
    for (k, val) in &n.properties {
        props.set_item(k, runtime_value_to_py(py, val)?)?;
    }
    d.set_item("properties", props)?;
    Ok(d)
}

fn rel_value_to_py<'py>(py: Python<'py>, r: &RelValue) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new_bound(py);
    d.set_item("_kind", "rel")?;
    d.set_item("edge_type", &r.edge_type)?;
    d.set_item("src", r.src.to_string())?;
    d.set_item("dst", r.dst.to_string())?;
    let props = PyDict::new_bound(py);
    for (k, val) in &r.properties {
        props.set_item(k, runtime_value_to_py(py, val)?)?;
    }
    d.set_item("properties", props)?;
    Ok(d)
}

fn row_to_py_dict<'py>(
    py: Python<'py>,
    row: &Row,
    columns: Option<&[String]>,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new_bound(py);
    if let Some(cols) = columns {
        for col in cols {
            let py_val = match row.bindings.get(col) {
                Some(v) => runtime_value_to_py(py, v)?,
                None => py.None(),
            };
            d.set_item(col, py_val)?;
        }
    } else {
        for (k, v) in &row.bindings {
            d.set_item(k.as_str(), runtime_value_to_py(py, v)?)?;
        }
    }
    Ok(d)
}

// ── Error mapping ─────────────────────────────────────────────────────

fn map_storage_err(e: namidb_storage::Error) -> PyErr {
    if let Some(err) = format::map_format_err(&e) {
        return err;
    }
    PyRuntimeError::new_err(format!("namidb storage error: {e}"))
}

fn parse_errs_to_pyerr(errs: Vec<ParseError>) -> PyErr {
    match errs.first() {
        Some(first) => PyValueError::new_err(format!(
            "Cypher parse error [{:?}]: {} at {}",
            first.code, first.message, first.span
        )),
        None => PyValueError::new_err("Cypher parse error (empty diagnostic list)"),
    }
}

fn lower_err_to_pyerr(e: LowerError) -> PyErr {
    PyValueError::new_err(format!("Cypher lower error: {e}"))
}

fn exec_err_to_pyerr(e: ExecError) -> PyErr {
    match e {
        _ if is_deadline(&e) => QueryTimeoutError::new_err(e.to_string()),
        _ if is_cancel(&e) => QueryCancelledError::new_err("query cancelled"),
        ExecError::RowCap(_) => QueryRowCapError::new_err(e.to_string()),
        ExecError::MemoryLimit(exceeded) => memory_err_to_pyerr(exceeded),
        _ => PyRuntimeError::new_err(format!("Cypher execution error: {e}")),
    }
}

/// `QueryMemoryError` naming the embedded client's own knobs, with the
/// figures as attributes (`scope`, `required_bytes`, `limit_bytes`).
fn memory_err_to_pyerr(exceeded: QueryMemoryExceeded) -> PyErr {
    let (scope, message) = match exceeded.scope {
        QueryMemoryScope::Query => (
            "query",
            format!(
                "query exceeded its memory limit: it needs at least {} bytes, the per-query \
                 limit is {} bytes (Client(query_memory_max_bytes=...), \
                 cypher(max_memory_bytes=...) or NAMIDB_QUERY_MEMORY_MAX_BYTES); return fewer \
                 or narrower rows (LIMIT, aggregation, projecting properties instead of whole \
                 nodes)",
                exceeded.required_bytes, exceeded.limit_bytes
            ),
        ),
        QueryMemoryScope::Shared => (
            "shared",
            format!(
                "query stopped: it needs {} bytes but this client's concurrent queries hold \
                 the shared pool of {} bytes (75% of memory_max_bytes); retry after they finish",
                exceeded.required_bytes, exceeded.limit_bytes
            ),
        ),
        QueryMemoryScope::Process => (
            "process",
            format!(
                "query stopped: the process's resident memory ({} bytes) reached its ceiling \
                 of {} bytes (Client(memory_max_bytes=...) or NAMIDB_MEMORY_MAX_BYTES)",
                exceeded.required_bytes, exceeded.limit_bytes
            ),
        ),
    };
    Python::with_gil(|py| {
        let err = QueryMemoryError::new_err(message);
        let value = err.value_bound(py);
        let _ = value.setattr("scope", scope);
        let _ = value.setattr("required_bytes", exceeded.required_bytes);
        let _ = value.setattr("limit_bytes", exceeded.limit_bytes);
        err
    })
}

/// Whether `e` is the query's own `timeout_ms` firing. A deadline that
/// fires in a write's commit tail arrives as a storage error.
fn is_deadline(e: &ExecError) -> bool {
    matches!(
        e,
        ExecError::Timeout | ExecError::Storage(namidb_storage::Error::Timeout)
    )
}

/// Whether `e` is a [`CancelToken`] (or Ctrl-C, or asyncio) cancel.
fn is_cancel(e: &ExecError) -> bool {
    matches!(
        e,
        ExecError::Cancelled | ExecError::Storage(namidb_storage::Error::Cancelled)
    )
}

// ── pyarrow helpers ───────────────────────────────────────────────────

fn import_pyarrow(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    py.import_bound("pyarrow").map_err(|e| {
        pyo3::exceptions::PyImportError::new_err(format!(
            "pyarrow is required for Arrow / pandas / polars output. \
 It is a hard dependency of `namidb` — if you are seeing this, \
 your environment is broken. Original error: {e}"
        ))
    })
}

/// Shared table-builder used by [`Client::scan_label_arrow`]. Caller
/// passes the pre-computed union of property keys across `views`;
/// missing keys are filled with `None`. Metadata columns (`id`,
/// `label`, `lsn`, `schema_version`) come first, then property
/// columns in `prop_keys` order.
fn build_node_views_table(
    py: Python<'_>,
    views: &[NodeView],
    prop_keys: &[String],
) -> PyResult<Py<PyAny>> {
    let pyarrow = import_pyarrow(py)?;
    let arrays = PyList::empty_bound(py);
    let mut all_names: Vec<String> = vec![
        "id".to_string(),
        "label".to_string(),
        "labels".to_string(),
        "lsn".to_string(),
        "schema_version".to_string(),
    ];
    // A property named like a metadata column (`id` kept from a legacy row
    // keyed by `id`, or a business key) would make the schema ambiguous.
    // Drop it when it only echoes the node id, else rename it `property.<key>`.
    let prop_columns: Vec<(String, &String)> = prop_keys
        .iter()
        .filter_map(|key| {
            if !all_names.contains(key) {
                return Some((key.clone(), key));
            }
            // Compared as parsed ids: a legacy row may spell its UUID in
            // upper case, braced or without hyphens.
            let echoes_id = key == "id"
                && views.iter().all(|v| match v.properties.get(key) {
                    None => true,
                    Some(Value::Str(s)) => s.parse::<NodeId>().is_ok_and(|id| id == v.id),
                    Some(_) => false,
                });
            (!echoes_id).then(|| (format!("property.{key}"), key))
        })
        .collect();
    all_names.extend(prop_columns.iter().map(|(name, _)| name.clone()));

    let ids = PyList::empty_bound(py);
    for v in views {
        ids.append(v.id.to_string())?;
    }
    arrays.append(pyarrow.call_method1("array", (ids,))?)?;

    // `label` (representative, back-compat) and `labels` (full set as a
    // list<string> column) sit side by side.
    let labels = PyList::empty_bound(py);
    for v in views {
        labels.append(v.labels.iter().next().map(String::as_str).unwrap_or(""))?;
    }
    arrays.append(pyarrow.call_method1("array", (labels,))?)?;

    let label_lists = PyList::empty_bound(py);
    for v in views {
        let inner = PyList::empty_bound(py);
        for l in v.labels.iter() {
            inner.append(l.as_str())?;
        }
        label_lists.append(inner)?;
    }
    arrays.append(pyarrow.call_method1("array", (label_lists,))?)?;

    let lsns = PyList::empty_bound(py);
    for v in views {
        lsns.append(v.lsn)?;
    }
    arrays.append(pyarrow.call_method1("array", (lsns,))?)?;

    let svs = PyList::empty_bound(py);
    for v in views {
        svs.append(v.schema_version)?;
    }
    arrays.append(pyarrow.call_method1("array", (svs,))?)?;

    for (_, key) in &prop_columns {
        let pylist = PyList::empty_bound(py);
        for v in views {
            let pyval = match v.properties.get(key) {
                Some(val) => value_to_py(py, val)?,
                None => py.None(),
            };
            pylist.append(pyval)?;
        }
        arrays.append(pyarrow.call_method1("array", (pylist,))?)?;
    }

    let table_cls = pyarrow.getattr("Table")?;
    let table = table_cls.call_method1("from_arrays", (arrays, all_names))?;
    Ok(table.into())
}

/// Surface every public name on the Rust extension; the wrapper at
/// `python/namidb/__init__.py` re-exports them as `namidb.<name>`.
#[pymodule]
fn _lib(py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Client>()?;
    m.add_class::<QueryResult>()?;
    m.add_class::<NodeIter>()?;
    m.add_class::<EdgeIter>()?;
    m.add(
        "QueryTimeoutError",
        py.get_type_bound::<QueryTimeoutError>(),
    )?;
    m.add("QueryRowCapError", py.get_type_bound::<QueryRowCapError>())?;
    m.add(
        "QueryCancelledError",
        py.get_type_bound::<QueryCancelledError>(),
    )?;
    m.add("QueryMemoryError", py.get_type_bound::<QueryMemoryError>())?;
    m.add_class::<CancelToken>()?;
    m.add(
        "StorageFormatError",
        py.get_type_bound::<format::StorageFormatError>(),
    )?;
    m.add(
        "STORAGE_FORMAT_VERSION",
        namidb_storage::STORAGE_FORMAT_VERSION,
    )?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    // The commit tail cannot be hit on purpose from Python: a deadline that
    // short fires while staging.
    #[test]
    fn a_deadline_in_the_commit_is_a_timeout() {
        assert!(is_deadline(&ExecError::Timeout));
        assert!(is_deadline(&ExecError::Storage(
            namidb_storage::Error::Timeout
        )));
        assert!(!is_deadline(&ExecError::RowCap(1)));
    }

    // A cancel in the commit tail is a cancel, not a timeout.
    #[test]
    fn a_cancel_in_the_commit_is_a_cancel() {
        assert!(is_cancel(&ExecError::Cancelled));
        assert!(is_cancel(&ExecError::Storage(
            namidb_storage::Error::Cancelled
        )));
        assert!(!is_deadline(&ExecError::Storage(
            namidb_storage::Error::Cancelled
        )));
    }

    #[test]
    fn explicit_memory_limits_win_over_the_environment() {
        assert_eq!(
            resolve_memory_limit(Some(123), "NAMIDB_TEST_UNSET_MEMORY_KNOB", 25).unwrap(),
            123
        );
        assert_eq!(
            resolve_memory_limit(Some(0), "NAMIDB_TEST_UNSET_MEMORY_KNOB", 25).unwrap(),
            0
        );
    }

    #[test]
    fn a_client_without_limits_runs_unbudgeted() {
        assert!(QueryLimits::new(0, 0).budget(None).is_none());
        let limits = QueryLimits::new(1 << 20, 0);
        assert_eq!(limits.budget(None).unwrap().limit_bytes(), 1 << 20);
        assert!(limits.budget(Some(0)).is_none());
        assert_eq!(limits.budget(Some(7)).unwrap().limit_bytes(), 7);
    }
}

//! Process-wide caps on concurrent object-store requests.
//!
//! The object-store clients speak HTTP/1.1, one connection per request in
//! flight, and nothing above them bounded the requests of the whole process:
//! the caps in the read path are per pinned object (16 ranged and 128 small
//! reads each) or per call, so many concurrent statements on a few CPUs could
//! open thousands of sockets at once, with a TLS handshake each time a burst
//! outgrew the idle pool, and invite provider throttling and retry storms.
//!
//! [`LimitedStore`] wraps a remote store (S3, GCS, Azure; never the memory
//! or local file stores) with two independent classes of permits, so ingest
//! never waits behind a read burst and reads never wait behind a flush or a
//! compaction upload:
//!
//! * reads: `get_opts` (ranged and whole GETs, HEADs) and `get_ranges`;
//!   `NAMIDB_STORE_MAX_INFLIGHT_READS`, default `clamp(32 * cpus, 64, 1024)`;
//! * writes: puts, multipart parts, copies, renames and deletes;
//!   `NAMIDB_STORE_MAX_INFLIGHT_WRITES`, default 64.
//!
//! A single-shot put of at most `NAMIDB_STORE_SMALL_PUT_BYPASS_BYTES`
//! (default 1 MiB; `0`: none) skips the write slots: those are commits (WAL
//! segments), manifests and leases, already serialized per namespace, and a
//! commit must not queue behind the multipart parts of a flush or a
//! compaction. Their number is bounded by the namespaces committing at once.
//!
//! `0` turns a class off (unbounded, as in 3.5.4). LISTs are not limited:
//! they are rare, and a listing consumed lazily while its items are read
//! must not hold a read permit.
//!
//! A GET's permit lives until its body is read or dropped (it travels inside
//! the returned stream), because that is how long its connection is busy.
//! Rule for callers: never hold an unconsumed GET stream while awaiting
//! another GET; every caller in this crate reads the body at once.
//!
//! Waiting for a permit honours the statement in scope: it stops at the
//! deadline and on an operator cancel (see [`crate::cancel`]), returning an
//! error, and a dropped future gives its place back. The range cache's
//! single-flight sits above the limiter, so only real remote calls take
//! permits.

use std::fmt;
use std::ops::Range;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::task::{Context, Poll};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use bytes::Bytes;
use futures::stream::BoxStream;
use futures::{FutureExt, Stream, StreamExt};
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetResult, GetResultPayload, ListResult, MultipartUpload, ObjectMeta,
    ObjectStore, PutMultipartOptions, PutOptions, PutPayload, PutResult, RenameOptions, UploadPart,
};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

use crate::cancel::{self, Interrupt};

/// Environment variable capping concurrent object-store reads.
pub const STORE_MAX_INFLIGHT_READS_ENV: &str = "NAMIDB_STORE_MAX_INFLIGHT_READS";
/// Environment variable capping concurrent object-store writes.
pub const STORE_MAX_INFLIGHT_WRITES_ENV: &str = "NAMIDB_STORE_MAX_INFLIGHT_WRITES";
/// Default write cap.
pub const DEFAULT_STORE_MAX_INFLIGHT_WRITES: usize = 64;
/// Environment variable: single-shot puts up to this many bytes skip the
/// write slots.
pub const STORE_SMALL_PUT_BYPASS_ENV: &str = "NAMIDB_STORE_SMALL_PUT_BYPASS_BYTES";
/// Default of [`STORE_SMALL_PUT_BYPASS_ENV`].
pub const DEFAULT_STORE_SMALL_PUT_BYPASS_BYTES: usize = 1024 * 1024;
/// How often a waiting request re-checks the statement's interrupt.
const INTERRUPT_POLL: Duration = Duration::from_millis(50);

/// A request class with its own permits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StoreClass {
    Read,
    Write,
}

impl StoreClass {
    pub const ALL: [StoreClass; 2] = [StoreClass::Read, StoreClass::Write];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Read => "read",
            Self::Write => "write",
        }
    }

    fn index(self) -> usize {
        self as usize
    }
}

/// Default read cap for `cpus` CPUs: 32 per CPU, at least 64, at most 1024.
///
/// 3.8 W1 measured whether this floor (64 on 2 CPUs) slows cold full-text
/// queries on a store with 30 ms of latency: one query never waited for a
/// permit, sixteen at once waited little, and a higher floor did not change
/// their latency beyond run-to-run noise. The serial posting rounds were the
/// cost. `namidb_store_waits_total{class="read"}` shows when it binds.
pub fn default_max_inflight_reads(cpus: usize) -> usize {
    cpus.saturating_mul(32).clamp(64, 1024)
}

/// 3.6 c-cold: environment variable sizing the statement-only read lane
/// ([`StoreLimits::with_foreground_reads`]); `0` restores one shared lane.
pub const STORE_FOREGROUND_READS_ENV: &str = "NAMIDB_STORE_FOREGROUND_READS";

/// Default statement-only read permits: a quarter of the shared read cap,
/// at least 16, at most 256.
pub fn default_foreground_reads(reads: usize) -> usize {
    if reads == 0 {
        return 0;
    }
    (reads / 4).clamp(16, 256)
}

/// Statement reads served by the statement-only lane because every shared
/// read permit was held.
static FOREGROUND_LANE_READS: AtomicU64 = AtomicU64::new(0);

/// How many statement reads took a statement-only permit (3.6 c-cold).
pub fn foreground_lane_reads() -> u64 {
    FOREGROUND_LANE_READS.load(Ordering::Relaxed)
}

/// 3.7 o-replica: environment variable sizing the follower-only read lane
/// ([`StoreLimits::with_follower_reads`]); `0`: a follower's reads wait for
/// the shared read permits like any other request.
pub const STORE_FOLLOWER_READS_ENV: &str = "NAMIDB_STORE_FOLLOWER_READS";

/// Default follower-only read permits.
pub const DEFAULT_STORE_FOLLOWER_READS: usize = 4;

/// Follower reads served by the follower-only lane because every shared
/// read permit was held.
static FOLLOWER_LANE_READS: AtomicU64 = AtomicU64::new(0);

/// How many follower reads took a follower-only permit (3.7 o-replica).
pub fn follower_lane_reads() -> u64 {
    FOLLOWER_LANE_READS.load(Ordering::Relaxed)
}

/// Permits of both classes; `None` is unbounded.
#[derive(Clone, Default)]
pub struct StoreLimits {
    reads: Option<Arc<Semaphore>>,
    writes: Option<Arc<Semaphore>>,
    read_limit: usize,
    write_limit: usize,
    /// Single-shot puts up to this size take no write slot (`0`: none).
    small_put_bypass_bytes: usize,
    /// 3.6 c-cold: read permits only a statement may take, once `reads` is
    /// exhausted (see [`STORE_FOREGROUND_READS_ENV`]).
    foreground_reads: Option<Arc<Semaphore>>,
    foreground_read_limit: usize,
    /// 3.7 o-replica: read permits only a read replica's follower (head
    /// checks, applies, leases: [`crate::replica_liveness::as_probe`])
    /// takes, once `reads` is exhausted.
    follower_reads: Option<Arc<Semaphore>>,
    follower_read_limit: usize,
}

impl fmt::Debug for StoreLimits {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StoreLimits")
            .field("reads", &self.read_limit)
            .field("writes", &self.write_limit)
            .field("small_put_bypass_bytes", &self.small_put_bypass_bytes)
            .field("foreground_reads", &self.foreground_read_limit)
            .field("follower_reads", &self.follower_read_limit)
            .finish()
    }
}

impl StoreLimits {
    /// Limits of `reads` and `writes` concurrent requests (`0`: unbounded).
    /// Every put takes a write slot; see [`Self::with_small_put_bypass`].
    pub fn new(reads: usize, writes: usize) -> Self {
        Self {
            reads: (reads > 0).then(|| Arc::new(Semaphore::new(reads))),
            writes: (writes > 0).then(|| Arc::new(Semaphore::new(writes))),
            read_limit: reads,
            write_limit: writes,
            small_put_bypass_bytes: 0,
            foreground_reads: None,
            foreground_read_limit: 0,
            follower_reads: None,
            follower_read_limit: 0,
        }
    }

    /// 3.6 c-cold: `permits` more read permits that only a statement (a
    /// task with a deadline, cancel flag or memory budget in scope) takes,
    /// and only once the shared read permits are all held. Background work
    /// (compaction inputs, warm-ups, seeds) can then hold every shared
    /// permit without a point read queueing behind it. `0`: none. No effect
    /// when reads are unbounded.
    pub fn with_foreground_reads(mut self, permits: usize) -> Self {
        if self.reads.is_some() && permits > 0 {
            self.foreground_reads = Some(Arc::new(Semaphore::new(permits)));
            self.foreground_read_limit = permits;
        }
        self
    }

    /// 3.7 o-replica: `permits` more read permits that only a read replica's
    /// follower takes, and only once the shared read permits are all held.
    /// Under a read flood the statements' reads hold every shared permit
    /// and queue for more; the follower's head check and the reads that
    /// apply a new version then wait behind them, and the head goes
    /// unconfirmed for as long as the queue is. `0`: none. No effect when
    /// reads are unbounded. A primary never takes them (it runs no
    /// follower).
    pub fn with_follower_reads(mut self, permits: usize) -> Self {
        if self.reads.is_some() && permits > 0 {
            self.follower_reads = Some(Arc::new(Semaphore::new(permits)));
            self.follower_read_limit = permits;
        }
        self
    }

    /// Let single-shot puts of at most `bytes` skip the write slots.
    pub fn with_small_put_bypass(mut self, bytes: usize) -> Self {
        self.small_put_bypass_bytes = bytes;
        self
    }

    /// Whether a single-shot put of `len` bytes skips the write slots.
    fn bypasses_put(&self, len: usize) -> bool {
        self.writes.is_some()
            && self.small_put_bypass_bytes > 0
            && len <= self.small_put_bypass_bytes
    }

    /// The process-wide limits, from the environment, sampled once. Every
    /// remote store of the process shares them.
    pub fn process() -> &'static StoreLimits {
        static LIMITS: OnceLock<StoreLimits> = OnceLock::new();
        LIMITS.get_or_init(|| {
            let cpus = std::thread::available_parallelism().map_or(1, |n| n.get());
            let reads = env_limit(STORE_MAX_INFLIGHT_READS_ENV)
                .unwrap_or_else(|| default_max_inflight_reads(cpus));
            let writes = env_limit(STORE_MAX_INFLIGHT_WRITES_ENV)
                .unwrap_or(DEFAULT_STORE_MAX_INFLIGHT_WRITES);
            let small_puts = env_limit(STORE_SMALL_PUT_BYPASS_ENV)
                .unwrap_or(DEFAULT_STORE_SMALL_PUT_BYPASS_BYTES);
            let foreground = env_limit(STORE_FOREGROUND_READS_ENV)
                .unwrap_or_else(|| default_foreground_reads(reads));
            let follower =
                env_limit(STORE_FOLLOWER_READS_ENV).unwrap_or(DEFAULT_STORE_FOLLOWER_READS);
            tracing::info!(
                store_max_inflight_reads = reads,
                store_max_inflight_writes = writes,
                store_small_put_bypass_bytes = small_puts,
                store_foreground_reads = foreground,
                store_follower_reads = follower,
                "object-store request limits"
            );
            StoreLimits::new(reads, writes)
                .with_small_put_bypass(small_puts)
                .with_foreground_reads(foreground)
                .with_follower_reads(follower)
        })
    }

    /// The cap of `class` (`0`: unbounded).
    pub fn limit(&self, class: StoreClass) -> usize {
        match class {
            StoreClass::Read => self.read_limit,
            StoreClass::Write => self.write_limit,
        }
    }

    /// Whether any class is bounded.
    pub fn is_bounded(&self) -> bool {
        self.reads.is_some() || self.writes.is_some()
    }

    fn semaphore(&self, class: StoreClass) -> Option<&Arc<Semaphore>> {
        match class {
            StoreClass::Read => self.reads.as_ref(),
            StoreClass::Write => self.writes.as_ref(),
        }
    }

    /// Take one permit of `class`, waiting as long as the statement in scope
    /// allows. `Ok(None)` when the class is unbounded.
    async fn acquire(&self, class: StoreClass) -> object_store::Result<Option<ClassPermit>> {
        let Some(semaphore) = self.semaphore(class) else {
            STATS.requests[class.index()].fetch_add(1, Ordering::Relaxed);
            return Ok(None);
        };
        if in_commit_zone() {
            // rv-commit CP-4: the WAL-PUT-to-pointer-CAS zone of a commit
            // takes no permit, so it neither queues behind flush and
            // compaction uploads nor stops part way at a statement's
            // deadline, cancel or memory limit.
            STATS.requests[class.index()].fetch_add(1, Ordering::Relaxed);
            return Ok(None);
        }
        STATS.requests[class.index()].fetch_add(1, Ordering::Relaxed);
        if let Ok(permit) = semaphore.clone().try_acquire_owned() {
            return Ok(Some(ClassPermit::new(class, permit)));
        }
        // 3.6 c-cold: a statement whose shared permits are all held (by a
        // compaction's inputs, a warm-up, other statements) takes one of
        // the statement-only permits instead of queueing behind them.
        let foreground = match (class, &self.foreground_reads) {
            (StoreClass::Read, Some(lane)) if cancel::guarded() => Some(lane),
            _ => None,
        };
        if let Some(lane) = foreground {
            if let Ok(permit) = lane.clone().try_acquire_owned() {
                FOREGROUND_LANE_READS.fetch_add(1, Ordering::Relaxed);
                return Ok(Some(ClassPermit::new(class, permit)));
            }
        }
        // 3.7 o-replica: a read replica's follower whose shared permits are
        // all held takes one of its own instead of queueing behind the
        // statements (it holds at most a few at once: one refresh per
        // namespace at a time).
        let follower = match (class, &self.follower_reads) {
            (StoreClass::Read, Some(lane)) if crate::replica_liveness::is_probe() => Some(lane),
            _ => None,
        };
        if let Some(lane) = follower {
            if let Ok(permit) = lane.clone().try_acquire_owned() {
                FOLLOWER_LANE_READS.fetch_add(1, Ordering::Relaxed);
                return Ok(Some(ClassPermit::new(class, permit)));
            }
        }
        let started = Instant::now();
        STATS.waits[class.index()].fetch_add(1, Ordering::Relaxed);
        let record_wait = || {
            let waited = started.elapsed();
            STATS.wait_nanos[class.index()].fetch_add(
                u64::try_from(waited.as_nanos()).unwrap_or(u64::MAX),
                Ordering::Relaxed,
            );
            if class == StoreClass::Read {
                crate::statement_waits::record(
                    crate::statement_waits::WaitKind::StorePermit,
                    waited,
                );
            }
        };
        let acquire = semaphore.clone().acquire_owned();
        tokio::pin!(acquire);
        if let Some(lane) = follower {
            // Whichever frees a permit first: a shared one or the lane's.
            tokio::select! {
                biased;
                permit = &mut acquire => {
                    record_wait();
                    let permit = permit.expect("store limit semaphore is never closed");
                    return Ok(Some(ClassPermit::new(class, permit)));
                }
                permit = lane.clone().acquire_owned() => {
                    record_wait();
                    FOLLOWER_LANE_READS.fetch_add(1, Ordering::Relaxed);
                    let permit = permit.expect("store limit semaphore is never closed");
                    return Ok(Some(ClassPermit::new(class, permit)));
                }
            }
        }
        if !cancel::guarded() {
            let permit = acquire
                .await
                .expect("store limit semaphore is never closed");
            record_wait();
            return Ok(Some(ClassPermit::new(class, permit)));
        }
        // Whichever lane frees a permit first (the statement-only lane
        // never resolves when there is none).
        let lane_acquire = async {
            match foreground {
                Some(lane) => lane.clone().acquire_owned().await,
                None => std::future::pending().await,
            }
        };
        tokio::pin!(lane_acquire);
        loop {
            if let Some(interrupt) = cancel::interrupted() {
                record_wait();
                STATS.interrupted[class.index()].fetch_add(1, Ordering::Relaxed);
                return Err(object_store::Error::Generic {
                    store: "namidb-store-limit",
                    source: Box::new(LimitWaitInterrupted { class, interrupt }),
                });
            }
            let tick = match cancel::current_deadline() {
                Some(at) => INTERRUPT_POLL.min(at.saturating_duration_since(Instant::now())),
                None => INTERRUPT_POLL,
            };
            tokio::select! {
                biased;
                permit = &mut acquire => {
                    record_wait();
                    let permit = permit.expect("store limit semaphore is never closed");
                    return Ok(Some(ClassPermit::new(class, permit)));
                }
                permit = &mut lane_acquire => {
                    record_wait();
                    FOREGROUND_LANE_READS.fetch_add(1, Ordering::Relaxed);
                    let permit = permit.expect("store limit semaphore is never closed");
                    return Ok(Some(ClassPermit::new(class, permit)));
                }
                () = tokio::time::sleep(tick) => {}
            }
        }
    }
}

tokio::task_local! {
    static COMMIT_ZONE: ();
}

/// Environment variable: `0` makes the requests of a commit's durable zone
/// take permits like any other request (3.6 before rv-commit CP-4).
pub const STORE_COMMIT_BYPASS_ENV: &str = "NAMIDB_STORE_COMMIT_BYPASS";

fn commit_bypass_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !crate::background::env_flag_off(STORE_COMMIT_BYPASS_ENV))
}

fn in_commit_zone() -> bool {
    COMMIT_ZONE.try_with(|_| ()).is_ok()
}

/// Run a commit's durable zone (WAL PUT, manifest body PUT, pointer CAS and
/// the CAS-failure resolution) without the limiter: none of its requests
/// waits for a permit, so a statement's deadline, cancel or memory limit
/// can never stop it between the WAL PUT and the pointer CAS (the zone must
/// reach a definite outcome). Its requests are bounded by the namespaces
/// committing at once, as small puts already were.
pub async fn commit_zone<F: std::future::Future>(fut: F) -> F::Output {
    if commit_bypass_enabled() {
        COMMIT_ZONE.scope((), fut).await
    } else {
        fut.await
    }
}

fn env_limit(name: &str) -> Option<usize> {
    let raw = std::env::var(name).ok()?;
    let raw = raw.trim();
    if raw.is_empty() {
        return None;
    }
    match raw.parse::<usize>() {
        Ok(value) => Some(value),
        Err(_) => {
            tracing::warn!(env = name, value = raw, "unparseable store limit ignored");
            None
        }
    }
}

/// A request stopped waiting for a permit because its statement was
/// interrupted (deadline, operator cancel or memory limit).
#[derive(Debug)]
pub struct LimitWaitInterrupted {
    pub class: StoreClass,
    pub interrupt: Interrupt,
}

impl fmt::Display for LimitWaitInterrupted {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "statement interrupted ({:?}) while waiting for an object-store {}",
            self.interrupt,
            self.class.as_str()
        )
    }
}

impl std::error::Error for LimitWaitInterrupted {}

/// The interrupt behind an object-store error raised while waiting for a
/// permit, if it is one.
pub fn wait_interrupt(error: &object_store::Error) -> Option<Interrupt> {
    match error {
        object_store::Error::Generic { source, .. } => source
            .downcast_ref::<LimitWaitInterrupted>()
            .map(|interrupted| interrupted.interrupt),
        _ => None,
    }
}

/// The interrupt anywhere in `error`'s source chain that ended a wait for
/// a permit, or a storage interrupt (timeout, cancel, memory limit) raised
/// below a shared fetch, however many layers (range cache, shared `Arc`
/// errors, storage error) wrap it.
pub fn interrupt_in_chain(error: &(dyn std::error::Error + 'static)) -> Option<Interrupt> {
    fn storage_interrupt(error: &crate::error::Error) -> Option<Interrupt> {
        match error {
            crate::error::Error::Timeout => Some(Interrupt::Timeout),
            crate::error::Error::Cancelled => Some(Interrupt::Cancelled),
            crate::error::Error::MemoryLimit => Some(Interrupt::MemoryLimit),
            _ => None,
        }
    }
    let mut current: Option<&(dyn std::error::Error + 'static)> = Some(error);
    while let Some(error) = current {
        if let Some(interrupted) = error.downcast_ref::<LimitWaitInterrupted>() {
            return Some(interrupted.interrupt);
        }
        if let Some(interrupt) = error
            .downcast_ref::<crate::error::Error>()
            .and_then(storage_interrupt)
        {
            return Some(interrupt);
        }
        // `Arc<E>`'s `source` skips `E` itself.
        if let Some(shared) = error.downcast_ref::<Arc<crate::error::Error>>() {
            if let Some(interrupt) = storage_interrupt(shared) {
                return Some(interrupt);
            }
        }
        current = error.source();
    }
    None
}

#[derive(Default)]
struct LimitStats {
    requests: [AtomicU64; 2],
    bypassed: [AtomicU64; 2],
    waits: [AtomicU64; 2],
    wait_nanos: [AtomicU64; 2],
    interrupted: [AtomicU64; 2],
    inflight: [AtomicU64; 2],
}

static STATS: LimitStats = LimitStats {
    requests: [AtomicU64::new(0), AtomicU64::new(0)],
    bypassed: [AtomicU64::new(0), AtomicU64::new(0)],
    waits: [AtomicU64::new(0), AtomicU64::new(0)],
    wait_nanos: [AtomicU64::new(0), AtomicU64::new(0)],
    interrupted: [AtomicU64::new(0), AtomicU64::new(0)],
    inflight: [AtomicU64::new(0), AtomicU64::new(0)],
};

/// Process-wide counters of one class, across every limited store.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StoreClassStats {
    /// The cap in force (`0`: unbounded or no limited store yet).
    pub limit: usize,
    /// Requests holding a permit now.
    pub inflight: u64,
    /// Requests that went through a limited store.
    pub requests: u64,
    /// Requests that skipped the slots (small single-shot puts).
    pub bypassed: u64,
    /// Requests that had to wait for a permit.
    pub waits: u64,
    /// Total time spent waiting, in nanoseconds.
    pub wait_nanos: u64,
    /// Waits ended by the statement's interrupt.
    pub interrupted: u64,
}

/// Counters of `class` (see [`StoreClassStats`]). Never initializes the
/// process limits.
pub fn store_class_stats(class: StoreClass) -> StoreClassStats {
    let i = class.index();
    StoreClassStats {
        limit: PROCESS_LIMITS_USED
            .get()
            .map_or(0, |limits| limits.limit(class)),
        inflight: STATS.inflight[i].load(Ordering::Relaxed),
        requests: STATS.requests[i].load(Ordering::Relaxed),
        bypassed: STATS.bypassed[i].load(Ordering::Relaxed),
        waits: STATS.waits[i].load(Ordering::Relaxed),
        wait_nanos: STATS.wait_nanos[i].load(Ordering::Relaxed),
        interrupted: STATS.interrupted[i].load(Ordering::Relaxed),
    }
}

/// Set once a store was wrapped with the process limits.
static PROCESS_LIMITS_USED: OnceLock<&'static StoreLimits> = OnceLock::new();

/// A permit plus the in-flight gauge it holds up.
struct ClassPermit {
    class: StoreClass,
    _permit: OwnedSemaphorePermit,
}

impl ClassPermit {
    fn new(class: StoreClass, permit: OwnedSemaphorePermit) -> Self {
        STATS.inflight[class.index()].fetch_add(1, Ordering::Relaxed);
        Self {
            class,
            _permit: permit,
        }
    }
}

impl Drop for ClassPermit {
    fn drop(&mut self) {
        STATS.inflight[self.class.index()].fetch_sub(1, Ordering::Relaxed);
    }
}

/// Wrap a remote store with the process-wide limits (and the request
/// timing of [`crate::op_timing::store_request`]).
pub fn limit_remote_store(store: Arc<dyn ObjectStore>) -> Arc<dyn ObjectStore> {
    // 3.6 fcold: keep the client's pooled connections warm while in use.
    crate::store_keepalive::spawn_for(&store);
    let limits = StoreLimits::process();
    // 3.8 W1: wrapped even when both classes are unbounded, so every remote
    // request is timed (`namidb_store_request_seconds`); an unbounded class
    // takes no permit.
    let _ = PROCESS_LIMITS_USED.set(limits);
    Arc::new(LimitedStore::new(store, limits.clone()))
}

/// An [`ObjectStore`] whose requests take class permits (see the module
/// docs). Its `Display` is the inner store's, so range-cache keys, which
/// are scoped by a durable store's identity, are the same with or without
/// the limiter.
pub struct LimitedStore {
    inner: Arc<dyn ObjectStore>,
    limits: StoreLimits,
}

impl LimitedStore {
    pub fn new(inner: Arc<dyn ObjectStore>, limits: StoreLimits) -> Self {
        Self { inner, limits }
    }

    pub fn limits(&self) -> &StoreLimits {
        &self.limits
    }
}

impl fmt::Display for LimitedStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.inner, f)
    }
}

impl fmt::Debug for LimitedStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LimitedStore")
            .field("inner", &self.inner)
            .field("limits", &self.limits)
            .finish()
    }
}

#[async_trait]
#[deny(clippy::missing_trait_methods)]
impl ObjectStore for LimitedStore {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> object_store::Result<PutResult> {
        let size = crate::op_timing::RequestSize::of(payload.content_length() as u64);
        let _permit = if self.limits.bypasses_put(payload.content_length()) {
            let i = StoreClass::Write.index();
            STATS.requests[i].fetch_add(1, Ordering::Relaxed);
            STATS.bypassed[i].fetch_add(1, Ordering::Relaxed);
            None
        } else {
            self.limits.acquire(StoreClass::Write).await?
        };
        // `namidb_store_request_seconds` runs from the permit, as for every
        // other request: the limiter wait is counted in the class stats
        // (`wait_nanos`), not as store latency.
        let _timer = crate::op_timing::RequestTimer::start(false, size);
        self.inner.put_opts(location, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &Path,
        opts: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        let upload = {
            let _permit = self.limits.acquire(StoreClass::Write).await?;
            let _timer = crate::op_timing::RequestTimer::start(
                false,
                crate::op_timing::RequestSize::Unsized,
            );
            self.inner.put_multipart_opts(location, opts).await?
        };
        Ok(Box::new(LimitedUpload {
            upload,
            limits: self.limits.clone(),
        }))
    }

    async fn get_opts(
        &self,
        location: &Path,
        options: GetOptions,
    ) -> object_store::Result<GetResult> {
        let permit = self.limits.acquire(StoreClass::Read).await?;
        // 3.8 W1: `namidb_store_request_seconds`, from the permit to the
        // end of the body (how long the request held its connection).
        let size = get_request_size(&options);
        // 3.8 W2: `RUST_LOG=namidb::store_get=trace` lists every GET (the
        // dependent reads of one statement show as their timestamps).
        tracing::trace!(
            target: "namidb::store_get",
            path = %location,
            range = ?options.range,
            "store get"
        );
        crate::op_timing::note_store_read(match size {
            (_, Some(bytes)) => bytes,
            _ => 0,
        });
        let timer = crate::op_timing::RequestTimer::start(true, size.0);
        let result = self.inner.get_opts(location, options).await?;
        Ok(hold_until_read(result, permit, timer))
    }

    async fn get_ranges(
        &self,
        location: &Path,
        ranges: &[Range<u64>],
    ) -> object_store::Result<Vec<Bytes>> {
        let _permit = self.limits.acquire(StoreClass::Read).await?;
        let bytes: u64 = ranges.iter().map(|range| range.end - range.start).sum();
        crate::op_timing::note_store_read(bytes);
        let _timer =
            crate::op_timing::RequestTimer::start(true, crate::op_timing::RequestSize::of(bytes));
        self.inner.get_ranges(location, ranges).await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        let inner = Arc::clone(&self.inner);
        let limits = self.limits.clone();
        async move {
            match limits.acquire(StoreClass::Write).await {
                Ok(permit) => PermitStream {
                    inner: inner.delete_stream(locations),
                    permit,
                    timer: Some(crate::op_timing::RequestTimer::start(
                        false,
                        crate::op_timing::RequestSize::Unsized,
                    )),
                }
                .boxed(),
                Err(error) => futures::stream::once(async move { Err(error) }).boxed(),
            }
        }
        .into_stream()
        .flatten()
        .boxed()
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.inner.list(prefix)
    }

    fn list_with_offset(
        &self,
        prefix: Option<&Path>,
        offset: &Path,
    ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.inner.list_with_offset(prefix, offset)
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> object_store::Result<ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(
        &self,
        from: &Path,
        to: &Path,
        options: CopyOptions,
    ) -> object_store::Result<()> {
        let _permit = self.limits.acquire(StoreClass::Write).await?;
        let _timer =
            crate::op_timing::RequestTimer::start(false, crate::op_timing::RequestSize::Unsized);
        self.inner.copy_opts(from, to, options).await
    }

    async fn rename_opts(
        &self,
        from: &Path,
        to: &Path,
        options: RenameOptions,
    ) -> object_store::Result<()> {
        let _permit = self.limits.acquire(StoreClass::Write).await?;
        let _timer =
            crate::op_timing::RequestTimer::start(false, crate::op_timing::RequestSize::Unsized);
        self.inner.rename_opts(from, to, options).await
    }
}

/// The size class of a GET (and its bytes when the range is bounded).
fn get_request_size(options: &GetOptions) -> (crate::op_timing::RequestSize, Option<u64>) {
    match &options.range {
        Some(object_store::GetRange::Bounded(range)) if !options.head => {
            let bytes = range.end.saturating_sub(range.start);
            (crate::op_timing::RequestSize::of(bytes), Some(bytes))
        }
        _ => (crate::op_timing::RequestSize::Unsized, None),
    }
}

/// Keep `permit` (and the request's timer) until the GET's body stream is
/// consumed or dropped.
fn hold_until_read(
    result: GetResult,
    permit: Option<ClassPermit>,
    timer: crate::op_timing::RequestTimer,
) -> GetResult {
    let payload = match result.payload {
        GetResultPayload::Stream(stream) => GetResultPayload::Stream(
            PermitStream {
                inner: stream,
                permit,
                timer: Some(timer),
            }
            .boxed(),
        ),
        // A local file: no connection to hold.
        file @ GetResultPayload::File(..) => file,
    };
    GetResult { payload, ..result }
}

struct PermitStream<S> {
    inner: S,
    permit: Option<ClassPermit>,
    /// 3.8 W1: records the request when the body is complete or dropped.
    timer: Option<crate::op_timing::RequestTimer>,
}

impl<S: Stream + Unpin> Stream for PermitStream<S> {
    type Item = S::Item;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let polled = Pin::new(&mut self.inner).poll_next(cx);
        if let Poll::Ready(None) = polled {
            // The body is complete: free the slot before the stream is dropped.
            self.permit = None;
            self.timer = None;
        }
        polled
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.inner.size_hint()
    }
}

/// Multipart parts and completion take write permits one request at a time.
#[derive(Debug)]
struct LimitedUpload {
    upload: Box<dyn MultipartUpload>,
    limits: StoreLimits,
}

#[async_trait]
impl MultipartUpload for LimitedUpload {
    fn put_part(&mut self, data: PutPayload) -> UploadPart {
        let size = crate::op_timing::RequestSize::of(data.content_length() as u64);
        let part = self.upload.put_part(data);
        let limits = self.limits.clone();
        Box::pin(async move {
            let _permit = limits.acquire(StoreClass::Write).await?;
            let _timer = crate::op_timing::RequestTimer::start(false, size);
            part.await
        })
    }

    async fn complete(&mut self) -> object_store::Result<PutResult> {
        let _permit = self.limits.acquire(StoreClass::Write).await?;
        let _timer =
            crate::op_timing::RequestTimer::start(false, crate::op_timing::RequestSize::Unsized);
        self.upload.complete().await
    }

    async fn abort(&mut self) -> object_store::Result<()> {
        let _permit = self.limits.acquire(StoreClass::Write).await?;
        self.upload.abort().await
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, AtomicUsize};

    use object_store::memory::InMemory;
    use object_store::ObjectStoreExt;

    use super::*;

    /// Holds every data GET and PUT for `delay` and records the peak number
    /// in flight at once.
    #[derive(Debug)]
    struct SlowPeakStore {
        inner: InMemory,
        delay: Duration,
        read_delay: Duration,
        inflight: AtomicUsize,
        peak: AtomicUsize,
    }

    impl SlowPeakStore {
        fn new(delay: Duration, read_delay: Duration) -> Arc<Self> {
            Arc::new(Self {
                inner: InMemory::new(),
                delay,
                read_delay,
                inflight: AtomicUsize::new(0),
                peak: AtomicUsize::new(0),
            })
        }

        async fn hold(&self, delay: Duration) {
            let now = self.inflight.fetch_add(1, Ordering::SeqCst) + 1;
            self.peak.fetch_max(now, Ordering::SeqCst);
            tokio::time::sleep(delay).await;
            self.inflight.fetch_sub(1, Ordering::SeqCst);
        }
    }

    impl fmt::Display for SlowPeakStore {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(f, "SlowPeakStore")
        }
    }

    #[async_trait]
    impl ObjectStore for SlowPeakStore {
        async fn put_opts(
            &self,
            location: &Path,
            payload: PutPayload,
            opts: PutOptions,
        ) -> object_store::Result<PutResult> {
            self.hold(self.delay).await;
            self.inner.put_opts(location, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &Path,
            opts: PutMultipartOptions,
        ) -> object_store::Result<Box<dyn MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }

        async fn get_opts(
            &self,
            location: &Path,
            options: GetOptions,
        ) -> object_store::Result<GetResult> {
            self.hold(self.read_delay).await;
            self.inner.get_opts(location, options).await
        }

        fn delete_stream(
            &self,
            locations: BoxStream<'static, object_store::Result<Path>>,
        ) -> BoxStream<'static, object_store::Result<Path>> {
            self.inner.delete_stream(locations)
        }

        fn list(
            &self,
            prefix: Option<&Path>,
        ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
            self.inner.list(prefix)
        }

        async fn list_with_delimiter(
            &self,
            prefix: Option<&Path>,
        ) -> object_store::Result<ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }

        async fn copy_opts(
            &self,
            from: &Path,
            to: &Path,
            options: CopyOptions,
        ) -> object_store::Result<()> {
            self.inner.copy_opts(from, to, options).await
        }
    }

    async fn seeded(store: &Arc<SlowPeakStore>) -> Path {
        let location = Path::from("objects/limited");
        store
            .inner
            .put(&location, PutPayload::from(vec![5u8; 64 * 1024]))
            .await
            .unwrap();
        location
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn concurrent_reads_never_exceed_the_limit() {
        const LIMIT: usize = 24;
        let slow = SlowPeakStore::new(Duration::ZERO, Duration::from_millis(2));
        let location = seeded(&slow).await;
        let store: Arc<dyn ObjectStore> =
            Arc::new(LimitedStore::new(slow.clone(), StoreLimits::new(LIMIT, 4)));
        let reads: Vec<_> = (0..1000u64)
            .map(|i| {
                let store = store.clone();
                let location = location.clone();
                tokio::spawn(async move {
                    let start = i % 1000 * 32;
                    store
                        .get_range(&location, start..start + 1024)
                        .await
                        .unwrap()
                })
            })
            .collect();
        for read in reads {
            assert_eq!(read.await.unwrap().len(), 1024);
        }
        let peak = slow.peak.load(Ordering::SeqCst);
        assert!(peak <= LIMIT, "peak {peak} over {LIMIT}");
        assert!(peak > 1, "reads still run concurrently");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn writes_progress_while_reads_are_saturated() {
        let slow = SlowPeakStore::new(Duration::ZERO, Duration::from_millis(800));
        let location = seeded(&slow).await;
        let store: Arc<dyn ObjectStore> =
            Arc::new(LimitedStore::new(slow.clone(), StoreLimits::new(2, 2)));
        let blocked: Vec<_> = (0..6)
            .map(|_| {
                let store = store.clone();
                let location = location.clone();
                tokio::spawn(async move { store.get(&location).await.unwrap().bytes().await })
            })
            .collect();
        tokio::time::sleep(Duration::from_millis(50)).await;
        let started = Instant::now();
        store
            .put(
                &Path::from("objects/written"),
                PutPayload::from(vec![1u8; 10]),
            )
            .await
            .unwrap();
        assert!(
            started.elapsed() < Duration::from_millis(400),
            "a write waited behind reads: {:?}",
            started.elapsed()
        );
        for read in blocked {
            read.await.unwrap().unwrap();
        }
    }

    /// A small single-shot put (a commit) skips write slots held by large
    /// transfers; a large put and the no-bypass setting still wait.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn small_puts_skip_write_slots_held_by_large_transfers() {
        let slow = SlowPeakStore::new(Duration::from_millis(800), Duration::ZERO);
        for (bypass, small_waits) in [(1024, false), (0, true)] {
            let limits = StoreLimits::new(4, 1).with_small_put_bypass(bypass);
            let store: Arc<dyn ObjectStore> = Arc::new(LimitedStore::new(slow.clone(), limits));
            let large = {
                let store = store.clone();
                tokio::spawn(async move {
                    store
                        .put(
                            &Path::from("objects/large"),
                            PutPayload::from(vec![1u8; 4096]),
                        )
                        .await
                })
            };
            while slow.inflight.load(Ordering::SeqCst) == 0 {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
            let before = store_class_stats(StoreClass::Write).bypassed;
            let started = Instant::now();
            store
                .put(
                    &Path::from("objects/commit"),
                    PutPayload::from(vec![2u8; 100]),
                )
                .await
                .unwrap();
            let waited = started.elapsed() >= Duration::from_millis(1500);
            assert_eq!(
                waited,
                small_waits,
                "bypass {bypass}: {:?}",
                started.elapsed()
            );
            if !small_waits {
                assert!(store_class_stats(StoreClass::Write).bypassed > before);
            }
            large.await.unwrap().unwrap();
        }
        // Past the threshold a put takes a slot.
        assert!(StoreLimits::new(1, 1)
            .with_small_put_bypass(1024)
            .bypasses_put(1024));
        assert!(!StoreLimits::new(1, 1)
            .with_small_put_bypass(1024)
            .bypasses_put(1025));
        assert!(!StoreLimits::new(1, 0)
            .with_small_put_bypass(1024)
            .bypasses_put(1));
    }

    /// 3.6 c-cold: background reads holding every shared read permit do not
    /// hold up a statement's read, which takes a statement-only permit; a
    /// background read still waits, and without the lane so does the
    /// statement.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn statement_reads_skip_shared_permits_held_by_background_reads() {
        let slow = SlowPeakStore::new(Duration::ZERO, Duration::from_millis(900));
        let location = seeded(&slow).await;
        for (lane, statement_waits) in [(1, false), (0, true)] {
            let limits = StoreLimits::new(2, 1).with_foreground_reads(lane);
            let store: Arc<dyn ObjectStore> = Arc::new(LimitedStore::new(slow.clone(), limits));
            let background: Vec<_> = (0..2)
                .map(|_| {
                    let store = store.clone();
                    let location = location.clone();
                    tokio::spawn(async move { store.get(&location).await.unwrap().bytes().await })
                })
                .collect();
            while slow.inflight.load(Ordering::SeqCst) < 2 {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
            // A third background read queues for a shared permit; it never
            // takes the statement lane.
            let queued = {
                let store = store.clone();
                let location = location.clone();
                tokio::spawn(async move { store.get_range(&location, 0..16).await })
            };
            tokio::time::sleep(Duration::from_millis(20)).await;
            let lane_before = foreground_lane_reads();
            let started = Instant::now();
            let deadline = Instant::now() + Duration::from_secs(30);
            let read = cancel::with_deadline(Some(deadline), async {
                store.get_range(&location, 0..16).await
            })
            .await
            .unwrap();
            assert_eq!(read.len(), 16);
            let waited = started.elapsed() >= Duration::from_millis(1500);
            assert_eq!(
                waited,
                statement_waits,
                "lane {lane}: {:?}",
                started.elapsed()
            );
            assert_eq!(foreground_lane_reads() > lane_before, !statement_waits);
            for read in background {
                read.await.unwrap().unwrap();
            }
            queued.await.unwrap().unwrap();
        }
        let peak = slow.peak.load(Ordering::SeqCst);
        assert!(
            peak <= 3,
            "two shared permits and one statement permit: peak {peak}"
        );
        assert_eq!(default_foreground_reads(64), 16);
        assert_eq!(default_foreground_reads(1024), 256);
        assert_eq!(default_foreground_reads(0), 0);
        assert!(StoreLimits::new(0, 1)
            .with_foreground_reads(8)
            .foreground_reads
            .is_none());
    }

    /// 3.7 o-replica: statement reads holding every shared read permit (and
    /// queueing for more) do not hold up a read replica's follower, which
    /// takes a follower-only permit; a statement never takes it, and
    /// without the lane the follower waits behind them.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn follower_reads_skip_shared_permits_held_by_statement_reads() {
        let slow = SlowPeakStore::new(Duration::ZERO, Duration::from_millis(900));
        let location = seeded(&slow).await;
        for (lane, follower_waits) in [(1, false), (0, true)] {
            let limits = StoreLimits::new(2, 1).with_follower_reads(lane);
            let store: Arc<dyn ObjectStore> = Arc::new(LimitedStore::new(slow.clone(), limits));
            let statement = |store: Arc<dyn ObjectStore>, location: Path| {
                tokio::spawn(async move {
                    let deadline = Instant::now() + Duration::from_secs(30);
                    cancel::with_deadline(Some(deadline), async {
                        store.get(&location).await.unwrap().bytes().await
                    })
                    .await
                })
            };
            let running: Vec<_> = (0..2)
                .map(|_| statement(store.clone(), location.clone()))
                .collect();
            while slow.inflight.load(Ordering::SeqCst) < 2 {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
            // A third statement read queues for a shared permit; it never
            // takes the follower lane.
            let queued = statement(store.clone(), location.clone());
            tokio::time::sleep(Duration::from_millis(20)).await;
            let lane_before = follower_lane_reads();
            let started = Instant::now();
            let read = crate::replica_liveness::as_probe(async {
                store.get_range(&location, 0..16).await
            })
            .await
            .unwrap();
            assert_eq!(read.len(), 16);
            // The read itself takes 900 ms; a wait for a shared permit as
            // long again.
            let waited = started.elapsed() >= Duration::from_millis(1500);
            assert_eq!(
                waited,
                follower_waits,
                "lane {lane}: {:?}",
                started.elapsed()
            );
            assert_eq!(follower_lane_reads() > lane_before, !follower_waits);
            for read in running {
                read.await.unwrap().unwrap();
            }
            queued.await.unwrap().unwrap();
        }
        let peak = slow.peak.load(Ordering::SeqCst);
        assert!(
            peak <= 3,
            "two shared permits and one follower permit: peak {peak}"
        );
        assert!(StoreLimits::new(0, 1)
            .with_follower_reads(4)
            .follower_reads
            .is_none());
    }

    #[tokio::test]
    async fn a_waiting_read_stops_at_the_deadline_and_on_cancel() {
        let slow = SlowPeakStore::new(Duration::ZERO, Duration::from_secs(3));
        let location = seeded(&slow).await;
        let store: Arc<dyn ObjectStore> =
            Arc::new(LimitedStore::new(slow.clone(), StoreLimits::new(1, 1)));
        let holder = {
            let store = store.clone();
            let location = location.clone();
            tokio::spawn(async move { store.get(&location).await.map(|_| ()) })
        };
        while slow.inflight.load(Ordering::SeqCst) == 0 {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }

        let started = Instant::now();
        let deadline = Instant::now() + Duration::from_millis(150);
        let error = cancel::with_deadline(Some(deadline), store.head(&location))
            .await
            .unwrap_err();
        assert_eq!(wait_interrupt(&error), Some(Interrupt::Timeout), "{error}");
        let waited = started.elapsed();
        assert!(
            waited >= Duration::from_millis(140) && waited < Duration::from_millis(1000),
            "{waited:?}"
        );

        let flag = Arc::new(AtomicBool::new(false));
        let cancelled = {
            let store = store.clone();
            let location = location.clone();
            let flag = flag.clone();
            tokio::spawn(cancel::with_cancel_flag(flag, async move {
                store.head(&location).await
            }))
        };
        tokio::time::sleep(Duration::from_millis(30)).await;
        flag.store(true, Ordering::Relaxed);
        let error = cancelled.await.unwrap().unwrap_err();
        assert_eq!(
            wait_interrupt(&error),
            Some(Interrupt::Cancelled),
            "{error}"
        );
        holder.abort();
    }

    /// Through a pinned range source (with and without the range cache) a
    /// read that times out waiting for a slot is a storage timeout.
    #[tokio::test]
    async fn a_pinned_read_waiting_past_its_deadline_is_a_timeout() {
        let slow = SlowPeakStore::new(Duration::ZERO, Duration::from_secs(3));
        let location = seeded(&slow).await;
        let meta = slow.inner.head(&location).await.unwrap();
        let store: Arc<dyn ObjectStore> =
            Arc::new(LimitedStore::new(slow.clone(), StoreLimits::new(1, 1)));
        let holder = {
            let store = store.clone();
            let location = location.clone();
            tokio::spawn(async move { store.get(&location).await.map(|_| ()) })
        };
        while slow.inflight.load(Ordering::SeqCst) == 0 {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
        let mut config = crate::range_cache::RangeCacheConfig::memory_only(1024 * 1024);
        config.key_namespace = "limit-test".into();
        let cache = crate::range_cache::ImmutableRangeCache::open(config)
            .await
            .unwrap();
        for cache in [None, Some(cache)] {
            let source = crate::range_cache::PinnedObjectRangeSource::from_meta_with_cache(
                store.clone(),
                meta.clone(),
                cache,
            )
            .unwrap();
            let deadline = Instant::now() + Duration::from_millis(100);
            let error = cancel::with_deadline(Some(deadline), source.read_range(0..100))
                .await
                .unwrap_err();
            assert!(matches!(error, crate::error::Error::Timeout), "{error:?}");
            // Batched ranges and warm-up spans take the same slots.
            let deadline = Instant::now() + Duration::from_millis(100);
            let error =
                cancel::with_deadline(Some(deadline), source.read_ranges(&[0..100, 200..300]))
                    .await
                    .unwrap_err();
            assert!(matches!(error, crate::error::Error::Timeout), "{error:?}");
            let deadline = Instant::now() + Duration::from_millis(100);
            let error = cancel::with_deadline(
                Some(deadline),
                source.prime_blocks(&[0..100, 100..200], 4096, 2),
            )
            .await
            .unwrap_err();
            assert!(matches!(error, crate::error::Error::Timeout), "{error:?}");
        }
        holder.abort();
    }

    #[tokio::test]
    async fn a_get_holds_its_permit_until_the_body_is_read_or_dropped() {
        let slow = SlowPeakStore::new(Duration::ZERO, Duration::ZERO);
        let location = seeded(&slow).await;
        let limits = StoreLimits::new(2, 1);
        let store = LimitedStore::new(slow.clone(), limits.clone());
        let available = || limits.reads.as_ref().unwrap().available_permits();

        let unread = store.get(&location).await.unwrap();
        assert_eq!(available(), 1, "the body is not read yet");
        drop(unread);
        assert_eq!(available(), 2, "dropping the stream frees the slot");

        let read = store.get(&location).await.unwrap();
        assert_eq!(available(), 1);
        assert_eq!(read.bytes().await.unwrap().len(), 64 * 1024);
        assert_eq!(available(), 2, "reading the body frees the slot");

        // HEAD, a ranged GET and get_ranges give the slot back at once.
        store.head(&location).await.unwrap();
        store.get_range(&location, 0..10).await.unwrap();
        store.get_ranges(&location, &[0..10, 20..30]).await.unwrap();
        assert_eq!(available(), 2);
    }

    /// An interrupt is found under shared (`Arc`) and boxed storage errors,
    /// as a span read shared by several blocks reports it.
    #[test]
    fn interrupts_are_found_under_shared_and_boxed_errors() {
        let shared = Arc::new(crate::error::Error::Timeout);
        let wrapped = crate::error::Error::ObjectStore(object_store::Error::Generic {
            store: "test",
            source: Box::new(shared),
        });
        assert_eq!(interrupt_in_chain(&wrapped), Some(Interrupt::Timeout));
        let cancelled = crate::error::Error::ObjectStore(object_store::Error::Generic {
            store: "test",
            source: Box::new(Arc::new(crate::error::Error::Cancelled)),
        });
        assert_eq!(interrupt_in_chain(&cancelled), Some(Interrupt::Cancelled));
        let other = crate::error::Error::ObjectStore(object_store::Error::Generic {
            store: "test",
            source: Box::new(std::io::Error::other("boom")),
        });
        assert_eq!(interrupt_in_chain(&other), None);
    }

    /// 3.8 W1: every request through the wrapper is timed by class and
    /// size, bounded or not, a GET once its body was read.
    #[tokio::test]
    async fn requests_are_timed_by_class_and_size() {
        use crate::op_timing::{store_request, RequestSize};
        let inner: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        for limits in [StoreLimits::new(0, 0), StoreLimits::new(4, 4)] {
            let store = LimitedStore::new(inner.clone(), limits);
            let path = Path::from("w1/timed");
            let puts = store_request(false, RequestSize::Small).count();
            store
                .put(&path, PutPayload::from(vec![7u8; 1000]))
                .await
                .unwrap();
            assert!(store_request(false, RequestSize::Small).count() > puts);

            let ranged = store_request(true, RequestSize::Small).count();
            let (reads, _) = crate::op_timing::store_reads();
            let result = store
                .get_opts(
                    &path,
                    GetOptions {
                        range: Some((0..100).into()),
                        ..Default::default()
                    },
                )
                .await
                .unwrap();
            // Recorded when the body is read, not when the headers arrive.
            assert_eq!(result.bytes().await.unwrap().len(), 100);
            assert!(store_request(true, RequestSize::Small).count() > ranged);
            assert!(crate::op_timing::store_reads().0 > reads);

            let whole = store_request(true, RequestSize::Unsized).count();
            store.get(&path).await.unwrap().bytes().await.unwrap();
            assert!(store_request(true, RequestSize::Unsized).count() > whole);

            let small = store_request(true, RequestSize::Small).count();
            store.get_ranges(&path, &[0..10, 10..20]).await.unwrap();
            assert!(store_request(true, RequestSize::Small).count() > small);
        }
    }

    /// rW12-5: a PUT that waits for a write slot is timed from the slot,
    /// as a GET is: the limiter wait is not reported as store latency.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_put_is_timed_after_its_write_slot() {
        use crate::op_timing::{store_request, RequestSize};
        let delay = Duration::from_millis(400);
        let slow = SlowPeakStore::new(delay, Duration::ZERO);
        // One write slot, no small-put bypass: the second PUT waits for the
        // first one's slot for about `delay`, then takes `delay` itself.
        let store: Arc<dyn ObjectStore> =
            Arc::new(LimitedStore::new(slow.clone(), StoreLimits::new(4, 1)));
        let first = {
            let store = store.clone();
            tokio::spawn(async move {
                store
                    .put(
                        &Path::from("rw12-5/first"),
                        PutPayload::from(vec![1u8; 4096]),
                    )
                    .await
            })
        };
        while slow.inflight.load(Ordering::SeqCst) == 0 {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
        // A size class no other request of this test uses (> 1 MiB).
        let histogram = store_request(false, RequestSize::Large);
        let (count, sum) = (histogram.count(), histogram.sum());
        let waits = store_class_stats(StoreClass::Write).waits;
        let started = Instant::now();
        store
            .put(
                &Path::from("rw12-5/second"),
                PutPayload::from(vec![2u8; 1536 * 1024]),
            )
            .await
            .unwrap();
        let total = started.elapsed();
        first.await.unwrap().unwrap();
        assert!(total >= delay * 2 - Duration::from_millis(50), "{total:?}");
        assert!(store_class_stats(StoreClass::Write).waits > waits);
        assert!(histogram.count() > count);
        let timed = histogram.sum() - sum;
        // Its own `delay`, not `delay` of waiting plus `delay`.
        assert!(
            timed < delay + delay * 3 / 4,
            "the PUT histogram counted the limiter wait: {timed:?} of {total:?}"
        );
    }

    #[test]
    fn the_wrapper_keeps_the_inner_identity_and_limits_default_by_cpu() {
        let inner: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let limited = LimitedStore::new(inner.clone(), StoreLimits::new(1, 1));
        assert_eq!(limited.to_string(), inner.to_string());
        assert_eq!(default_max_inflight_reads(1), 64);
        assert_eq!(default_max_inflight_reads(2), 64);
        assert_eq!(default_max_inflight_reads(16), 512);
        assert_eq!(default_max_inflight_reads(64), 1024);
        assert!(!StoreLimits::new(0, 0).is_bounded());
        assert_eq!(StoreLimits::new(0, 5).limit(StoreClass::Write), 5);
    }
}

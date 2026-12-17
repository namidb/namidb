//! Per-query working-memory budget (issue #203).
//!
//! The executor is eager: every operator hands its parent a complete
//! `Vec<Row>`, so a query's resident working set is the rows its operators
//! have materialised and not yet dropped, plus operator state (sort keys,
//! grouping state, `collect()` lists, DISTINCT fingerprints). The server's
//! process governor (`NAMIDB_MEMORY_MAX_BYTES`) only samples RSS when a query
//! is admitted, so before this module one admitted query could grow until
//! the kernel OOM-killed the process.
//!
//! A [`QueryMemoryBudget`] is scoped on the query's task with
//! [`with_query_memory`]. The executor charges it in two ways:
//!
//! - **Operator boundaries.** `execute_inner_with_routing` records the
//!   charged total when an operator starts. When the operator returns, its
//!   output is estimated and the peak (inputs still charged plus the new
//!   output) is checked against the budget; the operator's inputs are then
//!   released and only its output stays charged until the parent finishes.
//!   This mirrors the eager executor's real lifetimes: a child's rows live
//!   until the parent has consumed them. The factorised executor
//!   (`NAMIDB_FACTORIZE=1`) settles the same way in
//!   `execute_factor_inner_with_routing`, charging each operator's whole
//!   arena, and charges the rows it materialises from a set in place of
//!   the set.
//! - **Growth meters.** The producers that can grow far beyond their input
//!   in a single call (`UNWIND`, `Expand`, projections, joins, cross
//!   products, aggregation and `collect()`, DISTINCT, sorting, `range()`)
//!   estimate rows as they push them and check the budget every
//!   [`METER_FLUSH_BYTES`], so an oversized operator fails mid-flight
//!   instead of after it has allocated everything.
//!
//! Estimates are approximate but deliberately conservative: they count the
//! heap blocks the Rust collections actually allocate (B-tree nodes at
//! minimum fill, string and vector capacities, allocator headers), not the
//! logical payload. Measured against glibc on the repro shape from #203
//! (`UNWIND range(1, n) AS i RETURN i, toString(i) AS s`), the estimate is
//! within a few percent of the observed ~650 bytes per row and never below
//! it.
//!
//! Three limits can stop a query, distinguished by [`QueryMemoryScope`]:
//!
//! - [`QueryMemoryScope::Query`]: the query alone needs more than its own
//!   budget. Deterministic: the same statement fails the same way again.
//! - [`QueryMemoryScope::Shared`]: the process-wide pool that every
//!   concurrent query reserves from ([`QueryMemoryPool`]) is exhausted by
//!   other in-flight queries. Transient.
//! - [`QueryMemoryScope::Process`]: the optional resident-memory probe saw
//!   the process at its configured ceiling while this query was growing.
//!   Transient.
//!
//! Nothing here runs unless a budget is scoped: tests, embedded callers and
//! the CLI keep their existing cost.

use std::collections::HashMap;
use std::fmt;
use std::future::Future;
use std::hash::BuildHasherDefault;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use super::factor::{FactorArena, FactorIdx, FactorNode, FactorRowSet, Slot};
use super::row::Row;
use super::value::{NodeValue, RelValue, RuntimeValue};
use super::walker::ExecError;

/// How often (in estimated bytes) a growth meter re-checks the budget. Small
/// enough that an operator overshoots its budget by at most this much,
/// large enough that the check costs nothing next to building the rows.
pub const METER_FLUSH_BYTES: usize = 256 * 1024;

/// Pool reservations are made in whole chunks so concurrent queries do not
/// contend on the shared counter for every row.
const POOL_CHUNK_BYTES: usize = 1024 * 1024;

/// How much a query's charged total must grow between two resident-memory
/// probes. A probe reads procfs, which is cheap but not free.
const PROBE_INTERVAL_BYTES: usize = 16 * 1024 * 1024;

/// Minimum time between two resident-memory probes taken from the
/// cooperative cancellation checks (see [`QueryMemoryBudget::with_probe`]).
/// Those checks run every few thousand rows whatever the query charges, so
/// they also catch growth the estimates do not see.
const PROBE_INTERVAL_NANOS: u64 = 10_000_000;

/// 3.8: the checks run once per row or edge in the hot loops (LDBC
/// ic11 made about 10,000 of them per statement), and a read of the precise
/// clock each time was 3% of the statement. [`QueryMemoryBudget::probe_now`]
/// therefore reads the coarse monotonic clock (one kernel tick of
/// resolution, about a quarter of the precise read's cost) on every check,
/// so a due probe still runs at the first check after the interval whatever
/// the number of checks (counting checks instead left a statement
/// with fewer than 65 checks never probed), and the precise clock on every
/// `PROBE_CLOCK_EVERY`th check, so a coarse clock that stopped ticking cannot
/// keep the probe from ever running.
const PROBE_CLOCK_EVERY: u32 = 64;

/// The clocks of [`QueryMemoryBudget::probe_now`]: nanoseconds of
/// `CLOCK_MONOTONIC` (the clock `Instant` reads on Linux), precise or from
/// `CLOCK_MONOTONIC_COARSE`, which is the same timeline, never ahead of it
/// and at most one tick behind. `None` where unavailable (then the budget
/// reads `Instant`, as before).
mod probe_clock {
    #[cfg(target_os = "linux")]
    fn read(clock: libc::clockid_t) -> Option<u64> {
        let mut ts = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        // SAFETY: `ts` is a valid, writable timespec.
        if unsafe { libc::clock_gettime(clock, &mut ts) } != 0 {
            return None;
        }
        let sec = u64::try_from(ts.tv_sec).ok()?;
        let nsec = u64::try_from(ts.tv_nsec).ok()?;
        sec.checked_mul(1_000_000_000)?.checked_add(nsec)
    }

    /// Whether the coarse clock ticks at least every 5 ms (a slower tick
    /// would delay a due probe by more than half its interval).
    #[cfg(target_os = "linux")]
    fn coarse_usable() -> bool {
        static USABLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *USABLE.get_or_init(|| {
            let mut ts = libc::timespec {
                tv_sec: 0,
                tv_nsec: 0,
            };
            // SAFETY: `ts` is a valid, writable timespec.
            let rc = unsafe { libc::clock_getres(libc::CLOCK_MONOTONIC_COARSE, &mut ts) };
            rc == 0 && ts.tv_sec == 0 && ts.tv_nsec > 0 && ts.tv_nsec <= 5_000_000
        })
    }

    #[cfg(target_os = "linux")]
    pub(super) fn now_ns(precise: bool) -> Option<u64> {
        if precise || !coarse_usable() {
            read(libc::CLOCK_MONOTONIC)
        } else {
            read(libc::CLOCK_MONOTONIC_COARSE)
        }
    }

    #[cfg(not(target_os = "linux"))]
    pub(super) fn now_ns(_precise: bool) -> Option<u64> {
        None
    }
}

/// Which limit a query ran into. See the module docs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QueryMemoryScope {
    /// The per-query budget (`NAMIDB_QUERY_MEMORY_MAX_BYTES`).
    Query,
    /// The process-wide pool shared by all in-flight queries.
    Shared,
    /// The process resident set reached the configured memory ceiling.
    Process,
}

/// A query stopped because it needed more working memory than a limit
/// allows. Carried by [`ExecError::MemoryLimit`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QueryMemoryExceeded {
    /// Which limit was hit.
    pub scope: QueryMemoryScope,
    /// For `Query` and `Shared`: the estimated working set the query needed
    /// at the moment it was stopped. For `Process`: the sampled resident
    /// bytes of the whole process.
    pub required_bytes: usize,
    /// The limit that was exceeded, in bytes.
    pub limit_bytes: usize,
    // 3.6 fpl: where the query stood when it was stopped, for an actionable
    // message. Filled in by the executor as the error leaves an operator.
    /// The operator that was running (EXPLAIN name), when known.
    pub operator: Option<&'static str>,
    /// Rows that operator had produced, when known.
    pub rows: Option<usize>,
}

impl QueryMemoryExceeded {
    /// The same refusal, attributed to `operator` (and its row count) unless
    /// an inner operator already claimed it (3.6 fpl).
    pub fn at_operator(mut self, operator: &'static str, rows: Option<usize>) -> Self {
        if self.operator.is_none() {
            self.operator = Some(operator);
            self.rows = rows;
        }
        self
    }

    /// `true` when a retry can succeed once other queries finish (`Shared`,
    /// `Process`); `false` for the deterministic per-query budget.
    pub fn is_transient(&self) -> bool {
        !matches!(self.scope, QueryMemoryScope::Query)
    }
}

impl fmt::Display for QueryMemoryExceeded {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.scope {
            QueryMemoryScope::Query => {
                write!(f, "query exceeded its working-memory budget")?;
                // 3.6 fpl: name the operator and its rows, so the statement
                // can be fixed where it grows.
                if let Some(operator) = self.operator {
                    write!(f, " in {operator}")?;
                    if let Some(rows) = self.rows {
                        // 3.6 c-plan: an aggregate reports the rows it read.
                        if operator == "Aggregate" {
                            write!(f, " (after reading {rows} input rows)")?;
                        } else {
                            write!(f, " (after producing {rows} rows)")?;
                        }
                    }
                }
                write!(
                    f,
                    ": it needs at least {} bytes ({}), the per-query limit \
                     (NAMIDB_QUERY_MEMORY_MAX_BYTES) is {} bytes ({}); ",
                    self.required_bytes,
                    human_bytes(self.required_bytes),
                    self.limit_bytes,
                    human_bytes(self.limit_bytes)
                )?;
                match self.operator {
                    Some("Aggregate") => write!(
                        f,
                        "collect() and DISTINCT aggregates keep every value they gather: \
                         aggregate with count() / count(DISTINCT ...), collect fewer or \
                         narrower values (a property instead of the whole node), page with \
                         SKIP/LIMIT before collecting, or raise NAMIDB_QUERY_MEMORY_MAX_BYTES"
                    ),
                    _ => write!(
                        f,
                        "return fewer or narrower rows (LIMIT, pagination, aggregation) \
                         or raise NAMIDB_QUERY_MEMORY_MAX_BYTES"
                    ),
                }
            }
            QueryMemoryScope::Shared => write!(
                f,
                "query working memory unavailable: it needs {} bytes but concurrent \
                 queries hold the shared query-memory pool of {} bytes; retry after \
                 other queries finish",
                self.required_bytes, self.limit_bytes
            ),
            QueryMemoryScope::Process => write!(
                f,
                "process memory pressure: resident {} bytes reached the configured \
                 maximum of {} bytes while the query was running; retry after memory falls",
                self.required_bytes, self.limit_bytes
            ),
        }
    }
}

/// Process-wide byte pool that every concurrent query's budget reserves
/// from, so many queries that each fit their own budget cannot add up past
/// the process ceiling together.
#[derive(Debug)]
pub struct QueryMemoryPool {
    capacity: usize,
    reserved: AtomicUsize,
    peak: AtomicUsize,
    rejections: AtomicU64,
}

impl QueryMemoryPool {
    /// A pool of `capacity_bytes`. Zero rejects every non-empty reservation.
    pub fn new(capacity_bytes: usize) -> Self {
        Self {
            capacity: capacity_bytes,
            reserved: AtomicUsize::new(0),
            peak: AtomicUsize::new(0),
            rejections: AtomicU64::new(0),
        }
    }

    /// Configured capacity in bytes.
    pub fn capacity_bytes(&self) -> usize {
        self.capacity
    }

    /// Bytes currently reserved by in-flight queries.
    pub fn reserved_bytes(&self) -> usize {
        self.reserved.load(Ordering::Acquire)
    }

    /// High-water mark of [`Self::reserved_bytes`] since start.
    pub fn peak_reserved_bytes(&self) -> usize {
        self.peak.load(Ordering::Acquire)
    }

    /// Reservations refused because the pool was full.
    pub fn rejections(&self) -> u64 {
        self.rejections.load(Ordering::Relaxed)
    }

    fn try_reserve(&self, bytes: usize) -> bool {
        let mut current = self.reserved.load(Ordering::Acquire);
        loop {
            let Some(next) = current.checked_add(bytes).filter(|n| *n <= self.capacity) else {
                self.rejections.fetch_add(1, Ordering::Relaxed);
                return false;
            };
            match self.reserved.compare_exchange_weak(
                current,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    self.peak.fetch_max(next, Ordering::AcqRel);
                    return true;
                }
                Err(observed) => current = observed,
            }
        }
    }

    fn release(&self, bytes: usize) {
        if bytes > 0 {
            let previous = self.reserved.fetch_sub(bytes, Ordering::AcqRel);
            debug_assert!(previous >= bytes);
        }
    }
}

/// Resident-memory probe: returns `Some((resident_bytes, max_bytes))` when
/// the process is at or above its ceiling, `None` otherwise.
pub type MemoryProbe = Arc<dyn Fn() -> Option<(usize, usize)> + Send + Sync>;

/// Whether the process has room to start a concurrent-write fork (see
/// [`QueryMemoryBudget::with_fork_room`]), given the bytes the forks in
/// flight and this one may still take beyond what resident memory shows.
pub type ForkRoom = Arc<dyn Fn(usize) -> bool + Send + Sync>;

/// One query's working-memory account. Create one per statement, scope it
/// with [`with_query_memory`], and keep the `Arc` to charge work done after
/// execution (for example, building a response body) with [`Self::charge`].
/// Dropping the last reference returns the query's pool reservation.
pub struct QueryMemoryBudget {
    limit: usize,
    used: AtomicUsize,
    peak: AtomicUsize,
    pool: Option<Arc<QueryMemoryPool>>,
    pool_held: AtomicUsize,
    probe: Option<MemoryProbe>,
    fork_room: Option<ForkRoom>,
    next_probe_at: AtomicUsize,
    /// Rows a storage read has kept for the operator that is running,
    /// reported through the storage [`namidb_storage::cancel::MemoryHook`].
    /// Transient like a growth meter: the operator boundary charges the
    /// finished output and clears it.
    storage_bytes: AtomicUsize,
    /// The limit a refusal ran into, for the error the query surfaces when
    /// the refusal came through storage or a cooperative probe.
    exceeded: Mutex<Option<QueryMemoryExceeded>>,
    /// Set once the budget has refused anything: every later probe stops the
    /// query.
    tripped: AtomicBool,
    created: Instant,
    /// `created` on [`probe_clock`]'s timeline; `0` when that clock is
    /// unavailable.
    created_ns: u64,
    /// Nanoseconds since `created` of the last time-based probe.
    last_timed_probe: AtomicU64,
    /// Cooperative checks so far; the precise clock is read on every
    /// [`PROBE_CLOCK_EVERY`]th one.
    probe_calls: AtomicU32,
    /// 3.8: the node values this statement built, each charged once
    /// and credited when it is dropped ([`NodeLedger`]). Counted on top of
    /// `used` by every check.
    nodes: NodeLedger,
}

impl fmt::Debug for QueryMemoryBudget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("QueryMemoryBudget")
            .field("limit", &self.limit)
            .field("used", &self.used_bytes())
            .field("peak", &self.peak_bytes())
            .field("nodes", &self.node_bytes())
            .field("pool", &self.pool.as_ref().map(|p| p.capacity_bytes()))
            .field("probe", &self.probe.is_some())
            .finish()
    }
}

impl QueryMemoryBudget {
    /// A budget of `limit_bytes` for one query. `usize::MAX` leaves only
    /// the shared pool and the probe (if attached) in force.
    pub fn new(limit_bytes: usize) -> Self {
        Self {
            limit: limit_bytes,
            used: AtomicUsize::new(0),
            peak: AtomicUsize::new(0),
            pool: None,
            pool_held: AtomicUsize::new(0),
            probe: None,
            fork_room: None,
            next_probe_at: AtomicUsize::new(PROBE_INTERVAL_BYTES),
            storage_bytes: AtomicUsize::new(0),
            exceeded: Mutex::new(None),
            tripped: AtomicBool::new(false),
            created: Instant::now(),
            created_ns: probe_clock::now_ns(true).unwrap_or(0),
            last_timed_probe: AtomicU64::new(0),
            probe_calls: AtomicU32::new(0),
            nodes: NodeLedger::default(),
        }
    }

    /// Reserve this query's working memory from a shared pool as it grows.
    pub fn with_pool(mut self, pool: Arc<QueryMemoryPool>) -> Self {
        self.pool = Some(pool);
        self
    }

    /// Probe process resident memory every 16 MiB of growth and stop the
    /// query when the probe reports the process at its ceiling.
    pub fn with_probe(mut self, probe: MemoryProbe) -> Self {
        self.probe = Some(probe);
        self
    }

    /// Ask `room` before a statement starts a concurrent-write fork: a fork
    /// charges its work as it goes, but admission must also leave room for
    /// what the forks already running will still take, so a process near
    /// its ceiling runs the statement on the writer instead.
    pub fn with_fork_room(mut self, room: ForkRoom) -> Self {
        self.fork_room = Some(room);
        self
    }

    /// Whether a concurrent-write fork can start now, with `uncharged_bytes`
    /// the forks in flight and this one may still take
    /// ([`Self::with_fork_room`]; `true` without a check).
    pub fn fork_has_room(&self, uncharged_bytes: usize) -> bool {
        self.fork_room
            .as_ref()
            .is_none_or(|room| room(uncharged_bytes))
    }

    /// The per-query limit in bytes.
    pub fn limit_bytes(&self) -> usize {
        self.limit
    }

    /// 3.6 c-write (SRV-6): whether the shared pool this budget draws from
    /// can take another statement: an eighth of this budget's limit (never
    /// more than an eighth of the pool) must be unreserved, the same rule
    /// the server's admission applies. `true` without a pool.
    pub fn pool_has_room(&self) -> bool {
        let Some(pool) = &self.pool else {
            return true;
        };
        let floor = (self.limit / 8).min(pool.capacity_bytes() / 8);
        pool.reserved_bytes().saturating_add(floor) <= pool.capacity_bytes()
    }

    /// Bytes currently charged for rows and operator state (the level an
    /// operator boundary sets and [`restore`] returns to). The node values
    /// the statement holds are charged on top: [`Self::node_bytes`].
    pub fn used_bytes(&self) -> usize {
        self.used.load(Ordering::Acquire)
    }

    /// 3.8: bytes of the node values this statement built and still
    /// holds, each charged once whatever number of rows hold it.
    pub fn node_bytes(&self) -> usize {
        self.nodes.bytes()
    }

    /// Everything charged now: [`Self::used_bytes`] plus
    /// [`Self::node_bytes`].
    pub fn charged_bytes(&self) -> usize {
        self.used_bytes().saturating_add(self.node_bytes())
    }

    /// The largest working set this query was charged for.
    pub fn peak_bytes(&self) -> usize {
        self.peak.load(Ordering::Acquire)
    }

    /// The limit this budget last refused, if it refused anything.
    pub fn exceeded(&self) -> Option<QueryMemoryExceeded> {
        *self.exceeded.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Remember a refusal so a probe or a storage error can report it.
    fn record(&self, exceeded: QueryMemoryExceeded) -> QueryMemoryExceeded {
        let mut slot = self.exceeded.lock().unwrap_or_else(|e| e.into_inner());
        slot.get_or_insert(exceeded);
        self.tripped.store(true, Ordering::Release);
        exceeded
    }

    /// Forget the refusal this budget recorded, so a route that
    /// stopped on it can hand the statement to a cheaper route: a refusal
    /// is sticky (every later probe stops the query), so without this the
    /// cheaper route stopped at its first probe. A process-pressure refusal
    /// is kept (`false`): the host is short of memory whatever route runs.
    /// A refusal the cheaper route meets itself still stops the query.
    pub(crate) fn forget_refusal(&self) -> bool {
        let mut slot = self.exceeded.lock().unwrap_or_else(|e| e.into_inner());
        if slot.is_some_and(|e| e.scope == QueryMemoryScope::Process) {
            return false;
        }
        *slot = None;
        self.tripped.store(false, Ordering::Release);
        true
    }

    /// The refusal to report for a stop that came through storage or a
    /// cooperative probe. Always `Some` after a refusal; the fallback only
    /// covers a hook that was dropped mid-query.
    pub(crate) fn exceeded_or_limit(&self) -> QueryMemoryExceeded {
        self.exceeded().unwrap_or(QueryMemoryExceeded {
            scope: QueryMemoryScope::Query,
            required_bytes: self.charged_bytes().saturating_add(1),
            limit_bytes: self.limit,
            operator: None,
            rows: None,
        })
    }

    /// Storage dropped `bytes` of transient rows it had reported (a
    /// visited SST's decoded rows, 3.6).
    fn release_storage(&self, bytes: usize) {
        let mut current = self.storage_bytes.load(Ordering::Acquire);
        loop {
            match self.storage_bytes.compare_exchange_weak(
                current,
                current.saturating_sub(bytes),
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(actual) => current = actual,
            }
        }
    }

    /// Storage kept `bytes` more rows for the running operator.
    fn retain_storage(&self, bytes: usize) -> bool {
        let storage = self
            .storage_bytes
            .fetch_add(bytes, Ordering::AcqRel)
            .saturating_add(bytes);
        self.ensure(self.used_bytes().saturating_add(storage))
            .is_ok()
    }

    /// Time-based process probe plus the sticky refusal, for the
    /// cooperative cancellation checks.
    fn probe_now(&self) -> bool {
        if self.tripped.load(Ordering::Acquire) {
            return false;
        }
        let Some(probe) = &self.probe else {
            return true;
        };
        let precise = self
            .probe_calls
            .fetch_add(1, Ordering::Relaxed)
            .is_multiple_of(PROBE_CLOCK_EVERY);
        let now = match probe_clock::now_ns(precise) {
            Some(ns) if self.created_ns != 0 => ns.saturating_sub(self.created_ns),
            _ => u64::try_from(self.created.elapsed().as_nanos()).unwrap_or(u64::MAX),
        };
        let last = self.last_timed_probe.load(Ordering::Acquire);
        if now.saturating_sub(last) < PROBE_INTERVAL_NANOS
            || self
                .last_timed_probe
                .compare_exchange(last, now, Ordering::AcqRel, Ordering::Acquire)
                .is_err()
        {
            return true;
        }
        match probe() {
            Some((resident, max)) => {
                self.record(QueryMemoryExceeded {
                    scope: QueryMemoryScope::Process,
                    required_bytes: resident,
                    limit_bytes: max,
                    operator: None,
                    rows: None,
                });
                false
            }
            None => true,
        }
    }

    /// Charge `bytes` more on top of what is already charged and keep it
    /// charged (until the budget is dropped).
    pub fn charge(&self, bytes: usize) -> Result<(), QueryMemoryExceeded> {
        let projected = self.used_bytes().saturating_add(bytes);
        self.ensure(projected)?;
        self.set_used(projected);
        Ok(())
    }

    /// Check that the query may hold `projected` bytes in total right now,
    /// growing its pool reservation to cover it. Does not change the charged
    /// total. `projected` is the rows' and state's part (a level of `used`):
    /// the node values the statement holds ([`Self::node_bytes`]) are added
    /// here.
    fn ensure(&self, projected: usize) -> Result<(), QueryMemoryExceeded> {
        self.ensure_inner(projected).map_err(|e| self.record(e))
    }

    fn ensure_inner(&self, projected: usize) -> Result<(), QueryMemoryExceeded> {
        let projected = projected.saturating_add(self.node_bytes());
        if projected > self.limit {
            return Err(QueryMemoryExceeded {
                scope: QueryMemoryScope::Query,
                required_bytes: projected,
                limit_bytes: self.limit,
                operator: None,
                rows: None,
            });
        }
        if let Some(pool) = &self.pool {
            let held = self.pool_held.load(Ordering::Acquire);
            if projected > held {
                // Round up to whole chunks, but never past what the pool
                // could ever give this query: a budget clamped to the pool's
                // (not chunk-aligned) capacity must still fit when it runs
                // alone, so `Shared` only means other queries hold the pool.
                let exact = projected - held;
                let need = round_up(exact, POOL_CHUNK_BYTES)
                    .min(pool.capacity_bytes().saturating_sub(held))
                    .max(exact);
                if !pool.try_reserve(need) {
                    return Err(QueryMemoryExceeded {
                        scope: QueryMemoryScope::Shared,
                        required_bytes: projected,
                        limit_bytes: pool.capacity_bytes(),
                        operator: None,
                        rows: None,
                    });
                }
                self.pool_held.fetch_add(need, Ordering::AcqRel);
            }
        }
        if let Some(probe) = &self.probe {
            let due = self.next_probe_at.load(Ordering::Acquire);
            if projected >= due {
                self.next_probe_at.store(
                    projected.saturating_add(PROBE_INTERVAL_BYTES),
                    Ordering::Release,
                );
                if let Some((resident, max)) = probe() {
                    return Err(QueryMemoryExceeded {
                        scope: QueryMemoryScope::Process,
                        required_bytes: resident,
                        limit_bytes: max,
                        operator: None,
                        rows: None,
                    });
                }
            }
        }
        self.peak.fetch_max(projected, Ordering::AcqRel);
        Ok(())
    }

    /// Set the charged total, returning pool chunks the query no longer
    /// needs. Keeps up to two spare chunks so a query hovering around a
    /// chunk boundary does not churn the shared counter.
    fn set_used(&self, value: usize) {
        self.used.store(value, Ordering::Release);
        if let Some(pool) = &self.pool {
            let keep = round_up(value.saturating_add(self.node_bytes()), POOL_CHUNK_BYTES);
            let held = self.pool_held.load(Ordering::Acquire);
            if held > keep.saturating_add(2 * POOL_CHUNK_BYTES) {
                let surplus = held - keep;
                self.pool_held.fetch_sub(surplus, Ordering::AcqRel);
                pool.release(surplus);
            }
        }
        // Re-arm the probe relative to the new level, so a query that
        // shrinks and grows again is still sampled every interval.
        let next = value
            .saturating_add(self.node_bytes())
            .saturating_add(PROBE_INTERVAL_BYTES);
        if next < self.next_probe_at.load(Ordering::Acquire) {
            self.next_probe_at.store(next, Ordering::Release);
        }
    }
}

impl QueryMemoryBudget {
    /// A fresh account for background work a statement starts (a filter
    /// membership carry), which outlives the statement: the same per-query
    /// limit, shared pool and process probe, but its own reservation and
    /// refusal state. Dropping it returns its pool reservation.
    pub(crate) fn background_account(&self) -> Arc<QueryMemoryBudget> {
        let mut account = QueryMemoryBudget::new(self.limit);
        account.pool = self.pool.clone();
        account.probe = self.probe.clone();
        Arc::new(account)
    }

    /// Whether the process probe reports the process at its ceiling now.
    pub(crate) fn at_process_ceiling(&self) -> bool {
        self.probe.as_ref().is_some_and(|probe| probe().is_some())
    }
}

impl Drop for QueryMemoryBudget {
    fn drop(&mut self) {
        if let Some(pool) = &self.pool {
            pool.release(*self.pool_held.get_mut());
        }
    }
}

tokio::task_local! {
    static BUDGET: Arc<QueryMemoryBudget>;
}

// 3.6 c-plan (PCSB-5)
tokio::task_local! {
    /// Set while a future runs beside sibling futures of the same statement
    /// in one task (the concurrent correlated-subquery window), which charge
    /// the same budget's storage counter between its awaits.
    static CONCURRENT_SIBLINGS: ();
}

/// Run `fut` marked as running beside sibling futures that share the
/// statement's budget ([`release_storage_since`] then keeps what storage
/// reported).
pub(crate) async fn with_concurrent_siblings<F: Future>(fut: F) -> F::Output {
    CONCURRENT_SIBLINGS.scope((), fut).await
}

fn concurrent_siblings() -> bool {
    CONCURRENT_SIBLINGS.try_with(|_| ()).is_ok()
}

/// The budget as storage sees it: rows a storage read keeps for the query
/// are charged as they are decoded, and every cooperative probe consults
/// the budget (sticky refusals, time-based process probe).
struct StorageHook(Arc<QueryMemoryBudget>);

impl namidb_storage::cancel::MemoryHook for StorageHook {
    fn retain(&self, bytes: usize) -> bool {
        self.0.retain_storage(bytes)
    }

    fn probe(&self) -> bool {
        self.0.probe_now()
    }

    fn release(&self, bytes: usize) {
        self.0.release_storage(bytes);
    }

    // 3.6 c-write: a concurrent-write fork's staged rows and read set stay
    // charged until the statement ends.
    fn hold(&self, bytes: usize) -> bool {
        self.0.charge(bytes).is_ok()
    }
}

/// Run `fut` with `budget` charged by the executor. `None` runs it
/// unbudgeted at no extra cost. The budget is also scoped as the storage
/// crate's memory hook, so storage reads charge the rows they materialise
/// for the query while they run.
pub async fn with_query_memory<F: Future>(
    budget: Option<Arc<QueryMemoryBudget>>,
    fut: F,
) -> F::Output {
    match budget {
        Some(budget) => {
            let hook: Arc<dyn namidb_storage::cancel::MemoryHook> =
                Arc::new(StorageHook(budget.clone()));
            let mirror = budget
                .nodes
                .ticket()
                .map_or(LEDGER_MIRROR_NO_TICKET, |ticket| ticket.0.get());
            BUDGET
                .scope(
                    budget,
                    LedgerMirror {
                        mirror,
                        inner: namidb_storage::cancel::with_memory_hook(Some(hook), fut),
                    },
                )
                .await
        }
        None => fut.await,
    }
}

thread_local! {
    /// The node ledger of the budget whose statement this thread is polling
    /// now (3.8): [`LEDGER_MIRROR_NONE`] outside every [`with_query_memory`]
    /// scope, [`LEDGER_MIRROR_NO_TICKET`] for a budget without a ledger
    /// slot, else the raw [`NodeLedgerTicket`]. It mirrors what
    /// `BUDGET.try_with(|budget| budget.nodes.ticket())` answers, set and
    /// restored around every poll of the scoped future exactly as the
    /// task-local itself is, but as one plain thread-local word: every node
    /// value built reads it ([`ambient_node_ledger`]), and the task-local's
    /// lookup (a lazily registered thread-local and a `RefCell` borrow) cost
    /// about 20 instructions per node on node-heavy reads.
    static LEDGER_MIRROR: std::cell::Cell<u64> = const { std::cell::Cell::new(LEDGER_MIRROR_NONE) };
}

/// [`LEDGER_MIRROR`] outside every budget scope.
const LEDGER_MIRROR_NONE: u64 = 0;
/// [`LEDGER_MIRROR`] inside the scope of a budget that has no ledger slot
/// (a raw ticket is never 1: its slot index is stored plus one in the high
/// half).
const LEDGER_MIRROR_NO_TICKET: u64 = 1;

/// The ledger a node value built on this thread now charges, as the budget
/// scope in force says: `Err(())` outside every scope, `Ok(None)` for a
/// budget without a ledger slot.
#[inline]
fn mirrored_ledger() -> Result<Option<NodeLedgerTicket>, ()> {
    match LEDGER_MIRROR.with(std::cell::Cell::get) {
        LEDGER_MIRROR_NONE => Err(()),
        raw => Ok(std::num::NonZeroU64::new(raw)
            .filter(|_| raw != LEDGER_MIRROR_NO_TICKET)
            .map(NodeLedgerTicket)),
    }
}

/// The future [`with_query_memory`] scopes: sets [`LEDGER_MIRROR`] for
/// the duration of each poll of `inner` and restores the previous value
/// after it (nested scopes, and a panic unwinding out of the poll, leave
/// the outer value in place). The inner future is dropped with the mirror
/// unset: a node value built while it drops carries no ledger and is
/// charged to every holder, the 3.7 rule.
struct LedgerMirror<F> {
    mirror: u64,
    inner: F,
}

impl<F: Future> Future for LedgerMirror<F> {
    type Output = F::Output;

    fn poll(
        self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<F::Output> {
        struct Restore(u64);
        impl Drop for Restore {
            fn drop(&mut self) {
                let _ = LEDGER_MIRROR.try_with(|cell| cell.set(self.0));
            }
        }
        // SAFETY: `inner` is structurally pinned: it is never moved out of
        // `self` nor handed out unpinned, and `LedgerMirror` has no `Drop`
        // impl of its own.
        let this = unsafe { self.get_unchecked_mut() };
        let _restore = Restore(LEDGER_MIRROR.with(|cell| cell.replace(this.mirror)));
        // SAFETY: see above; `this` came from a pinned reference.
        unsafe { std::pin::Pin::new_unchecked(&mut this.inner) }.poll(cx)
    }
}

/// The budget scoped on this task, if any — for re-scoping onto a spawned
/// task (task-locals do not cross `tokio::spawn`).
pub fn current_query_memory() -> Option<Arc<QueryMemoryBudget>> {
    BUDGET.try_with(Arc::clone).ok()
}

/// Before a route that failed with `err` hands the statement to a
/// cheaper route, return the charged total to `mark` (a [`frame_base`]
/// taken before the failed route ran) and, for a memory refusal, forget it
/// (see [`QueryMemoryBudget::forget_refusal`]). `false`: the error must
/// stand (a process-pressure refusal, or a timeout or cancellation).
pub(crate) fn recover_for_fallback(err: &ExecError, mark: Option<usize>) -> bool {
    match err {
        ExecError::Timeout | ExecError::Cancelled => return false,
        ExecError::MemoryLimit(exceeded) if exceeded.scope == QueryMemoryScope::Process => {
            return false;
        }
        _ => {}
    }
    restore(mark);
    match err {
        ExecError::MemoryLimit(_) => with_budget(QueryMemoryBudget::forget_refusal).unwrap_or(true),
        _ => true,
    }
}

/// The [`ExecError::MemoryLimit`] for a stop reported by storage or a
/// cooperative probe (which carry no figures of their own).
pub(crate) fn scoped_memory_error() -> ExecError {
    let exceeded =
        with_budget(QueryMemoryBudget::exceeded_or_limit).unwrap_or(QueryMemoryExceeded {
            scope: QueryMemoryScope::Process,
            required_bytes: 0,
            limit_bytes: 0,
            operator: None,
            rows: None,
        });
    ExecError::MemoryLimit(exceeded)
}

fn with_budget<R>(f: impl FnOnce(&QueryMemoryBudget) -> R) -> Option<R> {
    BUDGET.try_with(|budget| f(budget)).ok()
}

/// The storage rows reported so far were consumed and dropped by the running
/// operator (a streaming scan that keeps only a bounded summary of them), so
/// they stop counting against the query. Without this a long streaming scan
/// is charged for every row it ever read, as if it had kept them all.
pub(crate) fn release_storage_rows() {
    let _ = with_budget(|budget| budget.storage_bytes.store(0, Ordering::Release));
}

// 3.6 c-plan
/// Bytes storage reads have reported kept for the running operator since its
/// boundary (0 without a budget). A mark for [`release_storage_since`].
pub(crate) fn storage_retained_bytes() -> usize {
    with_budget(|budget| budget.storage_bytes.load(Ordering::Acquire)).unwrap_or(0)
}

/// Bytes the query may still be charged before its own budget refuses
/// (`None` without a budget). Other queries can still exhaust the shared
/// pool first.
pub(crate) fn budget_headroom() -> Option<usize> {
    with_budget(|budget| budget.limit.saturating_sub(budget.charged_bytes()))
}

/// The rows storage reported since `mark` ([`storage_retained_bytes`]) were
/// dropped by the running operator (a streamed wave's endpoint views), so
/// they stop counting against the query. What was reported before the mark
/// stays charged.
///
/// Under [`with_concurrent_siblings`] nothing is released: the shared
/// storage counter then also holds what sibling runs of the same statement
/// reported since the mark, for views they still hold, and releasing it
/// would under-count them (PCSB-5). The wave's views stay charged as on the
/// plain (unstreamed) path until the operator boundary settles them.
pub(crate) fn release_storage_since(mark: usize) {
    if concurrent_siblings() {
        return;
    }
    let _ = with_budget(|budget| {
        let now = budget.storage_bytes.load(Ordering::Acquire);
        if now > mark {
            budget.release_storage(now - mark);
        }
    });
}

/// Hold exactly `bytes` charged for background work with no operator
/// boundary (a filter membership carry): what it keeps between reads. The
/// rows storage reported since the last call are replaced by it.
pub(crate) fn hold_bytes(bytes: usize) -> Result<(), ExecError> {
    let outcome = with_budget(|budget| -> Result<(), QueryMemoryExceeded> {
        budget.storage_bytes.store(0, Ordering::Release);
        budget.ensure(bytes)?;
        budget.set_used(bytes);
        Ok(())
    });
    match outcome {
        Some(Err(exceeded)) => Err(ExecError::MemoryLimit(exceeded)),
        _ => Ok(()),
    }
}

/// Attribute a memory stop to the operator it left (3.6 fpl): the innermost
/// operator wins, other errors pass through unchanged.
pub(crate) fn attribute(err: ExecError, operator: &'static str, rows: Option<usize>) -> ExecError {
    match err {
        ExecError::MemoryLimit(exceeded) => {
            ExecError::MemoryLimit(exceeded.at_operator(operator, rows))
        }
        other => other,
    }
}

/// Whether a budget is scoped on this task.
#[inline]
pub(crate) fn memory_scoped() -> bool {
    with_budget(|_| ()).is_some()
}

/// The charged total when an operator starts, or `None` without a budget.
#[inline]
pub(crate) fn frame_base() -> Option<usize> {
    with_budget(QueryMemoryBudget::used_bytes)
}

/// Check that `extra` bytes of transient state fit on top of what is
/// charged, without keeping them charged.
#[inline]
pub(crate) fn check_transient(extra: usize) -> Result<(), ExecError> {
    match with_budget(|budget| budget.ensure(budget.used_bytes().saturating_add(extra))) {
        Some(Err(exceeded)) => Err(ExecError::MemoryLimit(exceeded)),
        _ => Ok(()),
    }
}

// 3.6 c-plan (PCSB-3)
/// Whether `extra` transient bytes on top of what the query holds fit its
/// budget and the shared pool (reserving pool chunks as [`check_transient`]
/// does). Unlike [`check_transient`] a refusal is not recorded: the caller
/// drops optional state and goes on, so the query must not stop later at a
/// sticky refusal it never reported. `true` without a budget.
pub(crate) fn transient_fits(extra: usize) -> bool {
    with_budget(|budget| {
        budget
            .ensure_inner(budget.used_bytes().saturating_add(extra))
            .is_ok()
    })
    .unwrap_or(true)
}

/// [`check_transient`] for an operator whose working state sits beside rows
/// a storage read kept for it (an edge list it folds, say): the check counts
/// those storage bytes too, so neither tally can hide the other.
pub(crate) fn check_transient_over_storage(extra: usize) -> Result<(), ExecError> {
    match with_budget(|budget| {
        let storage = budget.storage_bytes.load(Ordering::Acquire);
        budget.ensure(
            budget
                .used_bytes()
                .saturating_add(storage)
                .saturating_add(extra),
        )
    }) {
        Some(Err(exceeded)) => Err(ExecError::MemoryLimit(exceeded)),
        _ => Ok(()),
    }
}

/// How an operator's output relates to its inputs, for [`settle`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum OutputKind {
    /// New allocations built while the inputs were still alive (Project,
    /// Expand, joins, aggregation, scans): peak = inputs + output.
    Additive,
    /// The output rows were moved out of the inputs (Filter, SemiApply,
    /// Union ALL): nothing new was allocated, so the inputs' charge carries
    /// over unchanged and no estimate is needed.
    Moved,
    /// Rows moved out of the input and possibly truncated (TopN, DISTINCT):
    /// peak = max(inputs, output); the dropped remainder is released.
    Replaced,
}

/// Account an operator's finished output. `base` is [`frame_base`] at the
/// operator's start. The inputs charged since `base` are released and the
/// output stays charged until the parent settles.
pub(crate) fn settle(base: usize, rows: &Vec<Row>, kind: OutputKind) -> Result<(), ExecError> {
    settle_with(base, kind, || estimate_row_vec_bytes(rows))
}

/// [`settle`] at an operator boundary: when the operator `plan` handed its
/// growth meter's tally of exactly these rows over ([`hand_off`]), that
/// tally is the estimate instead of a second walk over every row (3.7).
/// Whatever was handed over is consumed here, used or not.
pub(crate) fn settle_operator(
    base: usize,
    rows: &Vec<Row>,
    kind: OutputKind,
    plan: *const (),
) -> Result<(), ExecError> {
    let handed = take_handed();
    settle_with(base, kind, || {
        match handed.filter(|(owner, tally)| *owner == plan as usize && tally.describes(rows)) {
            Some((_, tally)) => {
                let bytes = tally.vec_bytes();
                debug_assert_eq!(
                    bytes,
                    estimate_row_vec_bytes(rows),
                    "a handed-over meter tally must equal the rows' estimate"
                );
                record_tally_used();
                bytes
            }
            None => estimate_row_vec_bytes(rows),
        }
    })
}

// ─────────────────────── meter tallies (3.7) ────────────────────────

/// The heap of a finished row vector as the [`GrowthMeter`] that built it
/// counted it, row by row as the rows were pushed. Only a meter makes one
/// ([`GrowthMeter::tally`]), and only for the vector it observed; the
/// operator that returns that vector hands it to its boundary
/// ([`hand_off`]), which then charges the tally instead of estimating every
/// row again. The vector's address, length and capacity are recorded, so a
/// tally never describes another vector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RowsTally {
    ptr: usize,
    len: usize,
    cap: usize,
    heap: usize,
}

impl RowsTally {
    fn describes(&self, rows: &Vec<Row>) -> bool {
        self.ptr == rows.as_ptr() as usize && self.len == rows.len() && self.cap == rows.capacity()
    }

    /// [`estimate_row_vec_bytes`] of the rows it describes.
    fn vec_bytes(&self) -> usize {
        alloc(self.cap.saturating_mul(std::mem::size_of::<Row>())).saturating_add(self.heap)
    }
}

thread_local! {
    /// The tally an operator handed to its boundary: the operator's plan
    /// node (by address) and the tally. Set as the operator returns and
    /// taken by the boundary in the same poll, with no await in between;
    /// cleared at every operator start, so nothing older is ever read.
    static HANDED: std::cell::Cell<Option<(usize, RowsTally)>> =
        const { std::cell::Cell::new(None) };
    static CARRY_FORCED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `NAMIDB_METER_CARRY=0` estimates every operator's output again at its
/// boundary and every expansion window's rows again when they are kept, as
/// before 3.7 (same numbers, slower).
pub(crate) fn meter_carry_enabled() -> bool {
    if let Some(forced) = CARRY_FORCED.with(std::cell::Cell::get) {
        return forced;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !namidb_storage::background::env_flag_off("NAMIDB_METER_CARRY"))
}

/// Force [`meter_carry_enabled`] for the calling thread (`None` restores the
/// process setting); differential tests.
#[doc(hidden)]
pub fn set_meter_carry_for_tests(on: Option<bool>) {
    CARRY_FORCED.with(|cell| cell.set(on));
}

static TALLIES_USED: AtomicU64 = AtomicU64::new(0);

fn record_tally_used() {
    TALLIES_USED.fetch_add(1, Ordering::Relaxed);
}

/// Operator boundaries that charged their meter's tally instead of
/// estimating their rows again, since start (metrics and tests).
pub fn meter_tallies_used() -> u64 {
    TALLIES_USED.load(Ordering::Relaxed)
}

/// Hand `tally` (the meter's count of `rows`) to the boundary of the
/// operator `plan`, which is about to return `rows` unchanged. Call it last,
/// right before the operator returns.
pub(crate) fn hand_off(plan: *const (), rows: &Vec<Row>, tally: Option<RowsTally>) {
    let handed = tally
        .filter(|tally| tally.describes(rows) && meter_carry_enabled())
        .map(|tally| (plan as usize, tally));
    HANDED.with(|cell| cell.set(handed));
}

/// Drop whatever was handed over and not consumed (an operator starting, or
/// one that failed).
#[inline]
pub(crate) fn clear_handed() {
    HANDED.with(|cell| cell.set(None));
}

fn take_handed() -> Option<(usize, RowsTally)> {
    HANDED.with(std::cell::Cell::take)
}

/// [`settle`] for a factorised operator's output: the whole arena it owns
/// (inherited input nodes included) plus its leaf list.
pub(crate) fn settle_factor(
    base: usize,
    set: &FactorRowSet,
    kind: OutputKind,
) -> Result<(), ExecError> {
    settle_with(base, kind, || estimate_factor_set_bytes(set))
}

fn settle_with(
    base: usize,
    kind: OutputKind,
    estimate: impl FnOnce() -> usize,
) -> Result<(), ExecError> {
    let outcome = with_budget(|budget| -> Result<(), QueryMemoryExceeded> {
        let current = budget.used_bytes();
        let (peak, keep) = match kind {
            OutputKind::Moved => (current, current),
            OutputKind::Additive => {
                let out = estimate();
                (current.saturating_add(out), base.saturating_add(out))
            }
            OutputKind::Replaced => {
                let out = estimate();
                let keep = base.saturating_add(out);
                (current.max(keep), keep)
            }
        };
        // Storage rows the operator kept are now part of its output (or
        // were dropped with its inputs): the estimate above replaces them.
        budget.storage_bytes.store(0, Ordering::Release);
        budget.ensure(peak)?;
        budget.set_used(keep);
        Ok(())
    });
    match outcome {
        Some(Err(exceeded)) => Err(ExecError::MemoryLimit(exceeded)),
        _ => Ok(()),
    }
}

/// Swap `release` charged bytes for `charge` new ones: an input the
/// operator has just dropped for the copy it made of it (the factorised
/// path materialising a set into rows). The copy stays charged until the
/// operator settles.
pub(crate) fn exchange(release: usize, charge: usize) -> Result<(), ExecError> {
    let outcome = with_budget(|budget| -> Result<(), QueryMemoryExceeded> {
        let next = budget
            .used_bytes()
            .saturating_sub(release)
            .saturating_add(charge);
        budget.ensure(next)?;
        budget.set_used(next);
        Ok(())
    });
    match outcome {
        Some(Err(exceeded)) => Err(ExecError::MemoryLimit(exceeded)),
        _ => Ok(()),
    }
}

/// Return the charged total to `mark` (a [`frame_base`] taken earlier).
/// Used after a correlated subquery's per-row output has been consumed, so
/// a subquery evaluated once per outer row does not accumulate every
/// evaluation's output.
#[inline]
pub(crate) fn restore(mark: Option<usize>) {
    if let Some(mark) = mark {
        let _ = with_budget(|budget| budget.set_used(mark));
    }
}

/// Incremental accounting for a producer loop. Call [`Self::observe`] with
/// the output vector (rows pushed since the last call are estimated once)
/// or [`Self::add`] for other state; the budget is checked every
/// [`METER_FLUSH_BYTES`]. The bytes are transient: the operator boundary
/// recomputes and charges the finished output.
#[derive(Debug)]
pub(crate) struct GrowthMeter {
    active: bool,
    upto: usize,
    /// Bytes of the observed vector's buffer, by capacity, included in
    /// `bytes`.
    buffer: usize,
    bytes: usize,
    checked: usize,
    /// 3.7: heap of the observed rows `[..upto]` alone (no buffer, no other
    /// state): what [`Self::tally`] hands to the operator boundary.
    rows_heap: usize,
}

thread_local! {
    static PROJECT_CREDIT_LEGACY: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

/// Whether a consuming projection credits its dropped input rows only after
/// each check, as 3.6 rc3 did (`NAMIDB_PROJECT_CREDIT=legacy`; FIELD2-6).
pub(crate) fn project_credit_legacy() -> bool {
    if let Some(forced) = PROJECT_CREDIT_LEGACY.with(std::cell::Cell::get) {
        return forced;
    }
    static LEGACY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *LEGACY.get_or_init(|| {
        std::env::var("NAMIDB_PROJECT_CREDIT")
            .is_ok_and(|value| value.trim().eq_ignore_ascii_case("legacy"))
    })
}

/// Force [`project_credit_legacy`] for the calling thread (`None` restores
/// the process setting); differential tests.
#[doc(hidden)]
pub fn set_project_credit_legacy_for_tests(legacy: Option<bool>) {
    PROJECT_CREDIT_LEGACY.with(|cell| cell.set(legacy));
}

/// Whether a write statement's node lookups count the nodes they add to its
/// rows against the statement's working-memory budget
/// (`NAMIDB_WRITE_LOOKUP_METER`, default on; `0`, `false`, `off` or `no`
/// leave them uncounted, as in 3.5.4).
pub(crate) fn write_lookup_meter_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !namidb_storage::background::env_flag_off("NAMIDB_WRITE_LOOKUP_METER"))
}

/// Write statements stopped by their node lookups' meter.
static WRITE_LOOKUP_METER_STOPS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Write statements whose node lookups' rows exceeded the statement's
/// working-memory budget, since start (metrics).
pub fn write_lookup_meter_stops() -> u64 {
    WRITE_LOOKUP_METER_STOPS.load(Ordering::Relaxed)
}

/// Every [`CHECK_STRIDE`](namidb_storage::cancel::CHECK_STRIDE) rows of a
/// write lookup's output: account the rows added since the last call.
#[inline]
pub(crate) fn observe_write_lookup(
    meter: &mut GrowthMeter,
    rows: &Vec<Row>,
) -> Result<(), ExecError> {
    if !rows
        .len()
        .is_multiple_of(namidb_storage::cancel::CHECK_STRIDE)
    {
        return Ok(());
    }
    meter.observe(rows).inspect_err(|_| {
        WRITE_LOOKUP_METER_STOPS.fetch_add(1, Ordering::Relaxed);
    })
}

/// At the end of a write lookup: account the rows after the last stride
/// too, and check the total.
pub(crate) fn finish_write_lookup(
    meter: &mut GrowthMeter,
    rows: &Vec<Row>,
) -> Result<(), ExecError> {
    meter.finish(rows).inspect_err(|_| {
        WRITE_LOOKUP_METER_STOPS.fetch_add(1, Ordering::Relaxed);
    })
}

impl GrowthMeter {
    /// A meter for the rows a write statement's node lookup produces; off
    /// with `NAMIDB_WRITE_LOOKUP_METER=0`.
    pub(crate) fn for_write_lookup() -> Self {
        let mut meter = Self::new();
        meter.active &= write_lookup_meter_enabled();
        meter
    }

    /// Account the rows of `rows` not observed yet and check everything
    /// accounted that was not checked: the last observation of a producer
    /// whose rows stop short of the next check.
    pub(crate) fn finish(&mut self, rows: &Vec<Row>) -> Result<(), ExecError> {
        if !self.active {
            return Ok(());
        }
        self.observe(rows)?;
        if self.bytes > self.checked {
            self.checked = self.bytes;
            check_transient(self.bytes)?;
        }
        Ok(())
    }

    pub(crate) fn new() -> Self {
        Self {
            active: memory_scoped(),
            upto: 0,
            buffer: 0,
            bytes: 0,
            checked: 0,
            rows_heap: 0,
        }
    }

    /// Account rows appended to `rows` since the last call.
    #[inline]
    pub(crate) fn observe(&mut self, rows: &Vec<Row>) -> Result<(), ExecError> {
        if !self.active {
            return Ok(());
        }
        if rows.len() < self.upto {
            // The caller drained or replaced the vector; start over.
            self.upto = 0;
            self.rows_heap = 0;
        }
        let fresh = estimate_rows_heap(&rows[self.upto..]);
        self.upto = rows.len();
        self.rows_heap = self.rows_heap.saturating_add(fresh);
        // A doubling `Vec` holds up to twice its length in slots.
        let buffer = alloc(rows.capacity().saturating_mul(std::mem::size_of::<Row>()));
        self.bytes = self.bytes.saturating_sub(self.buffer);
        self.checked = self.checked.min(self.bytes);
        self.buffer = buffer;
        self.add(fresh.saturating_add(buffer))
    }

    /// [`Self::observe_credited`], or with `NAMIDB_PROJECT_CREDIT=legacy`
    /// the 3.6 rc3 order: observe, then release the credit, so the check
    /// still counts the dropped input rows.
    pub(crate) fn observe_crediting(
        &mut self,
        rows: &Vec<Row>,
        credit: &mut usize,
    ) -> Result<(), ExecError> {
        if project_credit_legacy() {
            self.observe(rows)?;
            self.release(std::mem::take(credit));
            return Ok(());
        }
        self.observe_credited(rows, credit)
    }

    /// [`Self::observe`] for a producer that consumes its input as it goes
    /// (3.6 gate 3, FIELD2-6): `credit` holds the bytes of input rows it has
    /// already dropped, which are still charged on the budget. They offset
    /// the new rows before the check, so a row moved from the input to the
    /// output (a `collect()` list carried by `WITH`) is not counted twice;
    /// what offsets them is taken from `credit`, the rest stays for later
    /// rows. Only row bytes are credited, never the output buffer.
    pub(crate) fn observe_credited(
        &mut self,
        rows: &Vec<Row>,
        credit: &mut usize,
    ) -> Result<(), ExecError> {
        if !self.active {
            return Ok(());
        }
        if rows.len() < self.upto {
            self.upto = 0;
            self.rows_heap = 0;
        }
        let fresh = estimate_rows_heap(&rows[self.upto..]);
        self.upto = rows.len();
        self.rows_heap = self.rows_heap.saturating_add(fresh);
        let buffer = alloc(rows.capacity().saturating_mul(std::mem::size_of::<Row>()));
        self.bytes = self.bytes.saturating_sub(self.buffer);
        self.checked = self.checked.min(self.bytes);
        self.buffer = buffer;
        let offset = fresh.min(*credit);
        *credit -= offset;
        self.add((fresh - offset).saturating_add(buffer))
    }

    /// Account rows appended to `rows` since the last observation whose
    /// heap the producer already estimated (`heap`, exactly
    /// [`estimate_row_bytes`] summed over them) as it built them, so they
    /// are not walked again (3.7). Nothing is checked here: the producer's
    /// next [`Self::observe`] checks them, at the point where it would have
    /// estimated them. Without a budget, or with `NAMIDB_METER_CARRY=0`,
    /// this does nothing and that observation estimates them as before.
    pub(crate) fn adopt(&mut self, rows: &[Row], heap: usize) {
        if !self.active || rows.len() < self.upto || !meter_carry_enabled() {
            return;
        }
        debug_assert_eq!(
            heap,
            estimate_rows_heap(&rows[self.upto..]),
            "adopted rows must carry their exact estimate"
        );
        self.upto = rows.len();
        self.rows_heap = self.rows_heap.saturating_add(heap);
        self.bytes = self.bytes.saturating_add(heap);
    }

    /// The tally of `rows` (the vector this meter observed) for the
    /// operator boundary ([`hand_off`]): rows pushed after the last
    /// observation are estimated now, without a budget check, so the
    /// boundary checks exactly what it would have checked. `None` without a
    /// budget, or when the meter lost track of the vector. The caller
    /// returns `rows` unchanged.
    pub(crate) fn tally(&mut self, rows: &Vec<Row>) -> Option<RowsTally> {
        if !self.active || rows.len() < self.upto || !meter_carry_enabled() {
            return None;
        }
        let fresh = estimate_rows_heap(&rows[self.upto..]);
        self.upto = rows.len();
        self.rows_heap = self.rows_heap.saturating_add(fresh);
        Some(RowsTally {
            ptr: rows.as_ptr() as usize,
            len: rows.len(),
            cap: rows.capacity(),
            heap: self.rows_heap,
        })
    }

    /// Account `bytes` of operator state.
    #[inline]
    pub(crate) fn add(&mut self, bytes: usize) -> Result<(), ExecError> {
        if !self.active {
            return Ok(());
        }
        self.bytes = self.bytes.saturating_add(bytes);
        if self.bytes - self.checked >= METER_FLUSH_BYTES {
            self.checked = self.bytes;
            check_transient(self.bytes)?;
        }
        Ok(())
    }

    /// Stop accounting `bytes` added earlier (state the operator freed).
    #[inline]
    pub(crate) fn release(&mut self, bytes: usize) {
        self.bytes = self.bytes.saturating_sub(bytes);
        self.checked = self.checked.min(self.bytes);
    }

    /// Whether a budget is in scope (callers can skip building estimates).
    #[inline]
    pub(crate) fn active(&self) -> bool {
        self.active
    }

    /// Bytes accounted so far.
    #[inline]
    pub(crate) fn bytes(&self) -> usize {
        self.bytes
    }
}

// ─────────────────────────── host memory ────────────────────────────

/// Memory this process holds that the kernel cannot reclaim on its own, in
/// bytes: anonymous plus shared resident pages (Linux `RssAnon + RssShmem`).
/// `None` on other platforms.
///
/// Clean file-backed pages are left out. Compaction maps its spooled input
/// bodies, and the whole resident set (`statm`) counted every page of them
/// it touched: a large merge pushed the process "to its ceiling" and the
/// memory guard stopped running writes, although the kernel reclaims those
/// pages before it would ever OOM-kill the process.
pub fn process_resident_bytes() -> Option<usize> {
    #[cfg(target_os = "linux")]
    {
        let status = std::fs::read_to_string("/proc/self/status").ok()?;
        parse_unreclaimable_resident(&status).or_else(|| {
            // Kernels before 4.5 lack the split: fall back to the full RSS.
            let statm = std::fs::read_to_string("/proc/self/statm").ok()?;
            let resident_pages: usize = statm.split_whitespace().nth(1)?.parse().ok()?;
            Some(resident_pages.saturating_mul(page_size()))
        })
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// `RssAnon + RssShmem` of a `/proc/<pid>/status` body, in bytes.
pub fn parse_unreclaimable_resident(status: &str) -> Option<usize> {
    let field = |name: &str| -> Option<usize> {
        status.lines().find_map(|line| {
            let rest = line.strip_prefix(name)?.strip_prefix(':')?;
            let kib: usize = rest.trim().trim_end_matches("kB").trim().parse().ok()?;
            Some(kib.saturating_mul(1024))
        })
    };
    Some(field("RssAnon")?.saturating_add(field("RssShmem").unwrap_or(0)))
}

#[cfg(target_os = "linux")]
fn page_size() -> usize {
    // Most Linux kernels use 4 KiB pages, but some arm64 builds use 16 or
    // 64 KiB: read AT_PAGESZ from the auxiliary vector instead of assuming.
    static PAGE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *PAGE.get_or_init(|| {
        std::fs::read("/proc/self/auxv")
            .ok()
            .and_then(|auxv| {
                // AT_PAGESZ = 6; entries are (u64 key, u64 value) pairs.
                auxv.as_chunks::<16>().0.iter().find_map(|entry| {
                    let key = u64::from_ne_bytes(entry[..8].try_into().ok()?);
                    let value = u64::from_ne_bytes(entry[8..].try_into().ok()?);
                    (key == 6).then_some(value as usize)
                })
            })
            .filter(|size| size.is_power_of_two())
            .unwrap_or(4096)
    })
}

/// Memory this process may use in bytes: the smaller of physical memory
/// and a finite cgroup (container) limit. `None` when neither can be read
/// (non-Linux platforms).
pub fn system_memory_bytes() -> Option<usize> {
    #[cfg(target_os = "linux")]
    {
        let physical = std::fs::read_to_string("/proc/meminfo")
            .ok()
            .and_then(|info| {
                info.lines().find_map(|line| {
                    let rest = line.strip_prefix("MemTotal:")?;
                    let kib: usize = rest.trim().trim_end_matches("kB").trim().parse().ok()?;
                    Some(kib.saturating_mul(1024))
                })
            });
        match (physical, cgroup_memory_limit_bytes()) {
            (Some(physical), Some(cgroup)) => Some(physical.min(cgroup)),
            (physical, cgroup) => physical.or(cgroup),
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// The finite memory limit of this process's cgroup (v2, then v1).
#[cfg(target_os = "linux")]
fn cgroup_memory_limit_bytes() -> Option<usize> {
    let membership = std::fs::read_to_string("/proc/self/cgroup").ok()?;
    let mut candidates = Vec::new();
    for line in membership.lines() {
        let mut parts = line.splitn(3, ':');
        let (_, controllers, path) = (parts.next()?, parts.next()?, parts.next()?);
        let path = path.trim_start_matches('/');
        if controllers.is_empty() {
            candidates.push(format!("/sys/fs/cgroup/{path}/memory.max"));
        } else if controllers.split(',').any(|c| c == "memory") {
            candidates.push(format!(
                "/sys/fs/cgroup/memory/{path}/memory.limit_in_bytes"
            ));
        }
    }
    candidates.push("/sys/fs/cgroup/memory.max".into());
    candidates.push("/sys/fs/cgroup/memory/memory.limit_in_bytes".into());
    candidates.into_iter().find_map(|path| {
        let raw = std::fs::read_to_string(path).ok()?;
        let bytes: u128 = raw.trim().parse().ok()?;
        // cgroup v1 reports "unlimited" as a value near i64::MAX.
        (bytes > 0 && bytes < (1u128 << 60)).then(|| usize::try_from(bytes).ok())?
    })
}

/// A [`MemoryProbe`] that reports the process at its ceiling once its
/// resident set reaches `max_bytes`. `None` when the platform cannot read
/// the resident set or `max_bytes` is zero.
///
/// The allocator keeps memory a finished (or stopped) query freed, and it
/// still counts as resident: without giving it back, one query that reached
/// the ceiling left the process above it, and every later query stopped at
/// its first probe. So at the ceiling the probe first asks the allocator to
/// return its free pages (at most once per [`TRIM_INTERVAL_NANOS`] across
/// the process) and stops the query only if the process is still there.
pub fn resident_memory_probe(max_bytes: usize) -> Option<MemoryProbe> {
    if max_bytes == 0 || process_resident_bytes().is_none() {
        return None;
    }
    Some(Arc::new(move || {
        let resident = process_resident_bytes()?;
        if resident < max_bytes {
            return None;
        }
        if trim_allocator_rate_limited() {
            let resident = process_resident_bytes()?;
            return (resident >= max_bytes).then_some((resident, max_bytes));
        }
        Some((resident, max_bytes))
    }))
}

/// Minimum time between two allocator trims requested by
/// [`resident_memory_probe`]. A trim walks the allocator's free lists, so a
/// process that really is at its ceiling must not trim on every probe.
const TRIM_INTERVAL_NANOS: u64 = 1_000_000_000;

/// Return free allocator pages to the operating system unless another probe
/// did so less than [`TRIM_INTERVAL_NANOS`] ago. `true` when it trimmed.
fn trim_allocator_rate_limited() -> bool {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        static EPOCH: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
        // Nanoseconds since `EPOCH` of the last trim, plus one (0 = never).
        static LAST_TRIM: AtomicU64 = AtomicU64::new(0);
        let epoch = *EPOCH.get_or_init(Instant::now);
        let now = u64::try_from(epoch.elapsed().as_nanos())
            .unwrap_or(u64::MAX)
            .saturating_add(1);
        let last = LAST_TRIM.load(Ordering::Acquire);
        if last != 0 && now.saturating_sub(last) < TRIM_INTERVAL_NANOS {
            return false;
        }
        if LAST_TRIM
            .compare_exchange(last, now, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return false;
        }
        // SAFETY: `malloc_trim(0)` has no pointer preconditions; it only asks
        // the process-global glibc allocator to release wholly free pages.
        unsafe {
            libc::malloc_trim(0);
        }
        true
    }
    #[cfg(not(all(target_os = "linux", target_env = "gnu")))]
    {
        false
    }
}

// ─────────────────── node values charged once (3.8) ───────────────────

/// The node values one statement built, each charged once (3.8).
///
/// Before 3.8 a node value shared by many rows (an expansion's input node
/// is held by each of its output rows, a `collect()` list holds the same
/// node many times) was charged in full to every holder, so 10,000 rows
/// holding one node with a 1 MiB property were estimated at 10 GiB. Now a
/// node built while a budget is in scope carries the budget's ledger
/// ([`crate::exec::value::NodeHeapMemo`]): the first time the accounting
/// sizes the node it charges the node's heap to the ledger, and dropping
/// the node (its last reference) credits it. Every row, list and operator
/// state that holds the node counts only its reference. Charge and credit
/// are the same number by construction, wherever the node travels, so
/// operators that charge rows one at a time and credit them later stay
/// balanced.
///
/// The budget adds the ledger to every check ([`QueryMemoryBudget::
/// node_bytes`]). Node values outside any statement, and every node with
/// `NAMIDB_NODE_CHARGE=holder`, have no ledger and are charged to every
/// holder, as in 3.7. The HTTP response still charges every holder
/// ([`estimate_row_vec_bytes_per_holder`]): the JSON body copies the node
/// once per row.
///
/// # Cost per node
///
/// A node keeps an 8-byte [`NodeLedgerTicket`] (no reference count), and
/// its charge and its credit go to a delta kept by the calling thread for
/// the last ledger it touched. The thread adds that delta to the ledger's
/// shared counter only when it reaches [`NODE_LEDGER_FLUSH_BYTES`] either
/// way, when the thread moves on to another statement's ledger, and when
/// the thread exits. A node therefore costs a thread-local add for its
/// charge and one for its credit, and a plain load and store of its own
/// `charged` word the first time it is sized (no read-modify-write; see
/// [`charge_node`] for the one race that may charge a shared node twice).
/// The first 3.8 version kept an
/// `Arc` of the ledger in every node and added every charge and credit to
/// the shared counter: four atomic read-modify-writes on one shared cache
/// line per node, which kept node-heavy reads (LDBC SF1 IC12) about 2%
/// slower than 3.7.0.
///
/// # Accuracy
///
/// [`Self::bytes`] adds the calling thread's own unflushed delta, so it is
/// exact for everything that thread charged and credited. Every other
/// thread that charged or credited the ledger holds less than
/// [`NODE_LEDGER_FLUSH_BYTES`] unflushed, so the answer is within
/// `(threads - 1) x NODE_LEDGER_FLUSH_BYTES` of the true sum. One statement
/// runs on few threads (its task's worker, and the threads of its parallel
/// legs, which flush when they exit), and the growth meters already let an
/// operator overshoot by [`METER_FLUSH_BYTES`] before they check.
pub struct NodeLedger {
    /// `None` only when the process ran out of ledger slots (more than
    /// [`LEDGER_MAX_SLOTS`] statements at once): the statement's nodes are
    /// then charged to every holder, the 3.7 rule.
    ticket: Option<NodeLedgerTicket>,
}

/// A thread keeps up to this many bytes of node charges and credits (either
/// way, strictly less) before it adds them to the ledger's shared counter.
pub const NODE_LEDGER_FLUSH_BYTES: usize = 64 * 1024;

impl Default for NodeLedger {
    fn default() -> Self {
        NodeLedger {
            ticket: acquire_ledger_slot(),
        }
    }
}

impl fmt::Debug for NodeLedger {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NodeLedger")
            .field("bytes", &self.bytes())
            .finish()
    }
}

impl NodeLedger {
    /// Bytes charged and not yet credited: what reached the shared counter
    /// plus the calling thread's own unflushed delta (see the type's
    /// accuracy note). Read as at least zero.
    pub fn bytes(&self) -> usize {
        let Some(ticket) = self.ticket else {
            return 0;
        };
        let Some(slot) = ledger_slot(ticket.index()) else {
            return 0;
        };
        let word = slot.0.load(Ordering::Relaxed);
        if word_generation(word) != ticket.generation() {
            return 0;
        }
        let own = PENDING_NODE_CHARGE
            .try_with(|pending| match pending.0.get() {
                (held, delta) if held == ticket.0.get() => delta,
                _ => 0,
            })
            .unwrap_or(0);
        let total = word_bytes(word).saturating_add(own as i64);
        usize::try_from(total).unwrap_or(0)
    }

    /// The ticket node values built under this ledger carry.
    #[inline]
    pub(crate) fn ticket(&self) -> Option<NodeLedgerTicket> {
        self.ticket
    }
}

impl Drop for NodeLedger {
    fn drop(&mut self) {
        let Some(ticket) = self.ticket else {
            return;
        };
        // This thread's delta for the ledger is moot now.
        let _ = PENDING_NODE_CHARGE.try_with(|pending| {
            if pending.0.get().0 == ticket.0.get() {
                pending.0.set((0, 0));
            }
        });
        release_ledger_slot(ticket);
    }
}

/// Which ledger a node value charges: a slot of the process-wide ledger
/// table and the generation of the statement that held the slot when the
/// node was built. A charge or credit for a statement that has ended is
/// dropped (the slot's generation moved on), never added to the slot's
/// next statement.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct NodeLedgerTicket(std::num::NonZeroU64);

impl NodeLedgerTicket {
    fn new(index: u32, generation: u32) -> Self {
        let raw = ((u64::from(index) + 1) << 32) | u64::from(generation & LEDGER_GENERATION_MASK);
        NodeLedgerTicket(std::num::NonZeroU64::new(raw).expect("index + 1 is never 0"))
    }

    fn index(self) -> u32 {
        ((self.0.get() >> 32) - 1) as u32
    }

    fn generation(self) -> u32 {
        self.0.get() as u32
    }
}

impl fmt::Debug for NodeLedgerTicket {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "NodeLedgerTicket({}#{})",
            self.index(),
            self.generation()
        )
    }
}

/// One ledger's shared counter: the slot's generation in the high
/// [`LEDGER_GENERATION_BITS`] and the bytes, offset by
/// [`LEDGER_BYTES_BIAS`], in the low [`LEDGER_BYTES_BITS`], in one word, so
/// a flush checks the generation and adds its delta in one
/// compare-and-swap. On its own cache line: two statements' ledgers never
/// share one.
#[repr(align(128))]
struct LedgerSlot(AtomicU64);

/// Bytes field: +-512 GiB, far above any per-statement budget.
const LEDGER_BYTES_BITS: u32 = 40;
const LEDGER_GENERATION_BITS: u32 = 64 - LEDGER_BYTES_BITS;
const LEDGER_BYTES_MASK: u64 = (1 << LEDGER_BYTES_BITS) - 1;
const LEDGER_BYTES_BIAS: i64 = 1 << (LEDGER_BYTES_BITS - 1);
const LEDGER_GENERATION_MASK: u32 = (1 << LEDGER_GENERATION_BITS) - 1;
/// Slots per lazily allocated chunk of the table (32 KiB each).
const LEDGER_CHUNK_SLOTS: usize = 256;
const LEDGER_MAX_CHUNKS: usize = 4096;
/// Statements that can hold a ledger at once (about a million).
const LEDGER_MAX_SLOTS: usize = LEDGER_CHUNK_SLOTS * LEDGER_MAX_CHUNKS;

fn ledger_word(generation: u32, bytes: i64) -> u64 {
    let biased = bytes.clamp(-LEDGER_BYTES_BIAS, LEDGER_BYTES_BIAS - 1) + LEDGER_BYTES_BIAS;
    (u64::from(generation & LEDGER_GENERATION_MASK) << LEDGER_BYTES_BITS) | biased as u64
}

fn word_generation(word: u64) -> u32 {
    (word >> LEDGER_BYTES_BITS) as u32
}

fn word_bytes(word: u64) -> i64 {
    (word & LEDGER_BYTES_MASK) as i64 - LEDGER_BYTES_BIAS
}

/// The table's chunks, allocated on first use and never freed, so a ticket
/// can always reach its slot without holding a reference to it.
static LEDGER_CHUNKS: [std::sync::atomic::AtomicPtr<LedgerSlot>; LEDGER_MAX_CHUNKS] =
    [const { std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }; LEDGER_MAX_CHUNKS];
/// Slots handed out so far (the next fresh slot).
static LEDGER_NEXT_SLOT: AtomicUsize = AtomicUsize::new(0);
/// Slots released by ended statements, oldest first: a slot is reused only
/// after every other free slot, which spreads the generations.
static LEDGER_FREE: Mutex<std::collections::VecDeque<u32>> =
    Mutex::new(std::collections::VecDeque::new());

fn ledger_slot(index: u32) -> Option<&'static LedgerSlot> {
    let index = index as usize;
    let chunk = LEDGER_CHUNKS
        .get(index / LEDGER_CHUNK_SLOTS)?
        .load(Ordering::Acquire);
    if chunk.is_null() {
        return None;
    }
    // SAFETY: a published chunk is a leaked allocation of
    // `LEDGER_CHUNK_SLOTS` initialised slots that is never freed, and the
    // offset is below that count.
    Some(unsafe { &*chunk.add(index % LEDGER_CHUNK_SLOTS) })
}

/// A free slot of the ledger table and its current generation, or `None`
/// when [`LEDGER_MAX_SLOTS`] statements hold one.
fn acquire_ledger_slot() -> Option<NodeLedgerTicket> {
    let reused = LEDGER_FREE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .pop_front();
    let index = match reused {
        Some(index) => index,
        None => {
            // Past the table's end the counter only keeps growing (a
            // usize does not wrap at a million statements at once).
            let index = LEDGER_NEXT_SLOT.fetch_add(1, Ordering::Relaxed);
            if index >= LEDGER_MAX_SLOTS {
                return None;
            }
            let chunk = &LEDGER_CHUNKS[index / LEDGER_CHUNK_SLOTS];
            if chunk.load(Ordering::Acquire).is_null() {
                let fresh: Box<[LedgerSlot]> = (0..LEDGER_CHUNK_SLOTS)
                    .map(|_| LedgerSlot(AtomicU64::new(ledger_word(0, 0))))
                    .collect();
                let fresh = Box::into_raw(fresh).cast::<LedgerSlot>();
                if chunk
                    .compare_exchange(
                        std::ptr::null_mut(),
                        fresh,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    )
                    .is_err()
                {
                    // Another thread published this chunk first.
                    // SAFETY: `fresh` came from `Box::into_raw` of a boxed
                    // slice of this length and was never published.
                    drop(unsafe {
                        Box::from_raw(std::ptr::slice_from_raw_parts_mut(
                            fresh,
                            LEDGER_CHUNK_SLOTS,
                        ))
                    });
                }
            }
            u32::try_from(index).ok()?
        }
    };
    let slot = ledger_slot(index)?;
    let generation = word_generation(slot.0.load(Ordering::Acquire));
    Some(NodeLedgerTicket::new(index, generation))
}

/// End the ledger of `ticket`: move its slot to the next generation (so
/// late charges and credits for it are dropped) at zero bytes, and free it,
/// unless that generation wraps to 0: the slot is then retired for good.
fn release_ledger_slot(ticket: NodeLedgerTicket) {
    let Some(slot) = ledger_slot(ticket.index()) else {
        return;
    };
    let next = ticket.generation().wrapping_add(1) & LEDGER_GENERATION_MASK;
    slot.0.store(ledger_word(next, 0), Ordering::Release);
    if next == 0 {
        // The generation would wrap: a ticket of an ended statement could
        // then be the ticket of the slot's next one, and its late charges
        // and credits would land there. Retire the slot (one in 2^24
        // releases; the table holds about a million).
        return;
    }
    LEDGER_FREE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .push_back(ticket.index());
}

/// Add `delta` to the shared counter of `ticket`'s ledger unless that
/// statement has ended. `true` when a charge took the ledger past a
/// multiple of [`METER_FLUSH_BYTES`] (the caller then checks the budget, as
/// a growth meter would: once per [`METER_FLUSH_BYTES`] of growth, however
/// the charges are split).
#[inline(never)]
fn flush_node_ledger(ticket: NodeLedgerTicket, delta: isize) -> bool {
    #[cfg(test)]
    let _ = tests::NODE_LEDGER_FLUSHES.try_with(|count| count.set(count.get() + 1));
    let Some(slot) = ledger_slot(ticket.index()) else {
        return false;
    };
    let delta = delta as i64;
    let mut word = slot.0.load(Ordering::Relaxed);
    loop {
        if word_generation(word) != ticket.generation() {
            return false;
        }
        let before = word_bytes(word);
        let after = before.saturating_add(delta);
        match slot.0.compare_exchange_weak(
            word,
            ledger_word(ticket.generation(), after),
            Ordering::Relaxed,
            Ordering::Relaxed,
        ) {
            Ok(_) => {
                let step = METER_FLUSH_BYTES as i64;
                return delta > 0 && before.div_euclid(step) != after.div_euclid(step);
            }
            Err(actual) => word = actual,
        }
    }
}

/// The calling thread's unflushed node charges: `(ticket, delta)` of the
/// last ledger it touched (`0` for none). Flushed when the thread exits.
struct PendingNodeCharge(std::cell::Cell<(u64, isize)>);

impl Drop for PendingNodeCharge {
    fn drop(&mut self) {
        let (held, delta) = self.0.replace((0, 0));
        if let Some(held) = std::num::NonZeroU64::new(held) {
            if delta != 0 {
                flush_node_ledger(NodeLedgerTicket(held), delta);
            }
        }
    }
}

thread_local! {
    static PENDING_NODE_CHARGE: PendingNodeCharge =
        const { PendingNodeCharge(std::cell::Cell::new((0, 0))) };
}

/// Charge (`delta > 0`) or credit `ticket`'s ledger through the calling
/// thread's delta. `true` when the caller must check the budget (see
/// [`flush_node_ledger`]).
#[inline]
fn adjust_node_ledger(ticket: NodeLedgerTicket, delta: isize) -> bool {
    if delta == 0 {
        return false;
    }
    let key = ticket.0.get();
    let flush = PENDING_NODE_CHARGE.try_with(|pending| {
        let (held, sum) = pending.0.get();
        if held == key {
            let next = sum.saturating_add(delta);
            if next.unsigned_abs() < NODE_LEDGER_FLUSH_BYTES {
                pending.0.set((key, next));
                return None;
            }
            pending.0.set((key, 0));
            return Some(next);
        }
        // Another statement's ledger: hand its delta over and start this
        // one's.
        pending.0.set((key, 0));
        if let Some(held) = std::num::NonZeroU64::new(held) {
            if sum != 0 {
                flush_node_ledger(NodeLedgerTicket(held), sum);
            }
        }
        if delta.unsigned_abs() < NODE_LEDGER_FLUSH_BYTES {
            pending.0.set((key, delta));
            None
        } else {
            Some(delta)
        }
    });
    match flush {
        Ok(None) => false,
        Ok(Some(delta)) => flush_node_ledger(ticket, delta),
        // The thread is exiting and its delta is gone: count directly.
        Err(_) => flush_node_ledger(ticket, delta),
    }
}

/// Add the calling thread's unflushed node charges to their ledger now.
/// Threads do so on their own when they exit or move to another ledger;
/// tests that compare a ledger read on one thread with work done on
/// another call this on the working thread first.
#[doc(hidden)]
pub fn flush_thread_node_charges() {
    let pending = PENDING_NODE_CHARGE
        .try_with(|pending| pending.0.replace((0, 0)))
        .unwrap_or((0, 0));
    if let (Some(held), delta) = (std::num::NonZeroU64::new(pending.0), pending.1) {
        if delta != 0 {
            flush_node_ledger(NodeLedgerTicket(held), delta);
        }
    }
}

thread_local! {
    static NODE_CHARGE_FORCED: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

/// Whether node values are charged once to their statement's ledger
/// ([`NodeLedger`], the default) or in full to every holder
/// (`NAMIDB_NODE_CHARGE=holder`, the 3.7 rule).
pub fn node_charge_once() -> bool {
    if let Some(forced) = NODE_CHARGE_FORCED.with(std::cell::Cell::get) {
        return forced;
    }
    static ONCE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ONCE.get_or_init(|| {
        !std::env::var("NAMIDB_NODE_CHARGE")
            .is_ok_and(|value| value.trim().eq_ignore_ascii_case("holder"))
    })
}

/// Force [`node_charge_once`] for node values built on the calling thread
/// (`None` restores the process setting); differential tests.
#[doc(hidden)]
pub fn set_node_charge_once_for_tests(once: Option<bool>) {
    NODE_CHARGE_FORCED.with(|cell| cell.set(once));
}

/// The ledger a node value built now charges: the budget in scope's, or
/// none (outside a statement, or with `NAMIDB_NODE_CHARGE=holder`).
#[inline]
pub(crate) fn ambient_node_ledger() -> Option<NodeLedgerTicket> {
    if !node_charge_once() {
        return None;
    }
    mirrored_ledger().ok().flatten()
}

/// The ledger of a copy of a node that charges `original`: the budget in
/// scope's, else the original's (a copy made where no budget is scoped,
/// for the same statement).
#[inline]
pub(crate) fn copy_node_ledger(original: Option<NodeLedgerTicket>) -> Option<NodeLedgerTicket> {
    if !node_charge_once() {
        return None;
    }
    match mirrored_ledger() {
        Ok(scoped) => scoped,
        Err(()) => original,
    }
}

/// Bring a node's charge (`charged`, kept in the node) on `ticket`'s ledger
/// to `bytes`. Past every [`METER_FLUSH_BYTES`] of growth the budget in
/// scope is checked; a refusal is recorded there, and the statement stops
/// at its next check or cooperative probe, as for rows storage reports.
#[inline]
pub(crate) fn charge_node(ticket: NodeLedgerTicket, charged: &AtomicUsize, bytes: usize) {
    // A node sized again unchanged costs this load only. The first sizing
    // (every node built) is a plain load and store, not a read-modify-write:
    // a compare-and-swap there cost about 5 ns per node (1% of a node-heavy
    // read), which kept the default rule slower than
    // `NAMIDB_NODE_CHARGE=holder`. Its only loss: two threads sizing the
    // same new shared node at the same moment may both charge it. That
    // over-counts the statement's ledger by the node's bytes until the
    // statement ends (the node credits its charge once when it drops), and
    // stays below the per-holder rule, which charges every holder the whole
    // node. A node sized again after an in-place change (rare) takes the
    // compare-and-swap below, so a shrink is credited once, not once per
    // racing thread.
    let old = charged.load(Ordering::Relaxed);
    if old == bytes {
        return;
    }
    let old = if old == 0 {
        // The first sizing (every node built, the hot path): a plain store.
        charged.store(bytes, Ordering::Relaxed);
        0
    } else {
        // A node sized again after an in-place change (rare): racing callers
        // read the same old charge, and a plain store would let each of them
        // credit a shrink, under-counting the ledger. The exchange hands
        // the change to one caller.
        let mut old = old;
        loop {
            match charged.compare_exchange_weak(old, bytes, Ordering::Relaxed, Ordering::Relaxed) {
                Ok(_) => break old,
                Err(actual) if actual == bytes => return,
                Err(actual) => old = actual,
            }
        }
    };
    let delta = isize::try_from(bytes)
        .unwrap_or(isize::MAX)
        .saturating_sub(isize::try_from(old).unwrap_or(isize::MAX));
    if adjust_node_ledger(ticket, delta) {
        let _ = with_budget(|budget| budget.ensure(budget.used_bytes()));
    }
}

/// A node that charged `charged` bytes to `ticket`'s ledger was dropped.
#[inline]
pub(crate) fn credit_node(ticket: NodeLedgerTicket, charged: usize) {
    if charged > 0 {
        adjust_node_ledger(ticket, -isize::try_from(charged).unwrap_or(isize::MAX));
    }
}

// ───────────────────────────── estimators ─────────────────────────────
//
// The numbers model a 64-bit target with glibc malloc: every heap block
// carries an 8-byte header, is rounded up to 16 bytes, and is at least 32
// bytes. B-tree maps allocate fixed-size nodes of 11 slots whatever their
// fill; non-root nodes hold at least 5 entries, which is what we assume.

const BTREE_CAPACITY: usize = 11;
const BTREE_MIN_LEN: usize = 5;
/// Parent pointer, parent index and length of a B-tree leaf node.
const BTREE_LEAF_HEADER: usize = 16;
/// Child pointers an internal node adds on top of a leaf's layout.
const BTREE_EDGES: usize = (BTREE_CAPACITY + 1) * std::mem::size_of::<usize>();
const VALUE_SIZE: usize = std::mem::size_of::<RuntimeValue>();
const STRING_SIZE: usize = std::mem::size_of::<String>();
const SLOT_SIZE: usize = std::mem::size_of::<Slot>();

#[inline]
/// `1.5 GiB`-style rendering for error messages (3.6 fpl).
fn human_bytes(bytes: usize) -> String {
    const UNITS: [&str; 5] = ["B", "KiB", "MiB", "GiB", "TiB"];
    let mut value = bytes as f64;
    let mut unit = 0;
    while value >= 1024.0 && unit + 1 < UNITS.len() {
        value /= 1024.0;
        unit += 1;
    }
    if unit == 0 {
        format!("{bytes} B")
    } else {
        format!("{value:.1} {}", UNITS[unit])
    }
}

fn round_up(value: usize, multiple: usize) -> usize {
    value.div_ceil(multiple).saturating_mul(multiple)
}

/// [`alloc`] for callers outside this module (3.7).
#[inline]
pub(crate) fn alloc_bytes(size: usize) -> usize {
    alloc(size)
}

/// Bytes malloc hands out for a request of `size` bytes.
#[inline]
fn alloc(size: usize) -> usize {
    if size == 0 {
        0
    } else {
        round_up(size.saturating_add(8), 16).max(32)
    }
}

/// Heap bytes of the nodes of a B-tree map with `len` entries.
fn btree_nodes(len: usize, entry_size: usize) -> usize {
    if len == 0 {
        return 0;
    }
    let leaf = BTREE_LEAF_HEADER + BTREE_CAPACITY * entry_size;
    if len <= BTREE_CAPACITY {
        return alloc(leaf);
    }
    let leaves = len.div_ceil(BTREE_MIN_LEN);
    let internals = leaves.div_ceil(BTREE_MIN_LEN + 1);
    leaves
        .saturating_mul(alloc(leaf))
        .saturating_add(internals.saturating_mul(alloc(leaf + BTREE_EDGES)))
}

#[inline]
fn string_heap(s: &str, capacity: usize) -> usize {
    alloc(capacity.max(s.len()))
}

fn map_heap(map: &std::collections::BTreeMap<String, RuntimeValue>) -> usize {
    map_heap_in(map, &mut SharedNodeHeaps::default())
}

fn map_heap_in(
    map: &std::collections::BTreeMap<String, RuntimeValue>,
    memo: &mut SharedNodeHeaps,
) -> usize {
    map.iter()
        .map(|(k, v)| string_heap(k, k.capacity()).saturating_add(value_heap_in(v, memo)))
        .fold(
            btree_nodes(map.len(), STRING_SIZE + VALUE_SIZE),
            usize::saturating_add,
        )
}

/// How one estimate counts the node values it meets.
///
/// 3.8: a node that charges its statement's ledger ([`NodeLedger`])
/// counts 0 in the rows and values that hold it; sizing it charges the
/// ledger the first time. A node without a ledger is counted in full for
/// every holder, as in 3.7. `per_holder` counts every node in full whatever
/// it charges (the HTTP response's copies, the statement memo's admission).
///
/// 3.7: with the row memo off, the size of a node met again in one
/// estimate (same allocation) is the size computed the first time. Lives
/// for one estimate call only, so an address can never be reused under it.
#[derive(Default)]
struct SharedNodeHeaps {
    seen: HashMap<usize, usize, BuildHasherDefault<AddressHasher>>,
    per_holder: bool,
}

impl SharedNodeHeaps {
    fn per_holder() -> Self {
        SharedNodeHeaps {
            per_holder: true,
            ..SharedNodeHeaps::default()
        }
    }

    /// What `node` counts in the value that holds it.
    fn node(&mut self, node: &Arc<NodeValue>) -> usize {
        let bytes = self.node_size(node);
        if self.per_holder || !node.heap.charged_once() {
            bytes
        } else {
            0
        }
    }

    /// The node's [`node_heap`], its ledger charge brought up to date.
    fn node_size(&mut self, node: &Arc<NodeValue>) -> usize {
        if row_heap_memo_enabled() {
            return node_heap_remembered(node);
        }
        if Arc::strong_count(node) == 1 || !shared_heap_memo_enabled() {
            return node_heap_charged(node);
        }
        *self
            .seen
            .entry(Arc::as_ptr(node) as usize)
            .or_insert_with(|| node_heap_charged(node))
    }
}

/// [`node_heap`], with the node's ledger charge brought up to it.
fn node_heap_charged(node: &NodeValue) -> usize {
    let bytes = node_heap(node);
    node.heap.charge(bytes);
    bytes
}

/// Multiplicative hash of an allocation address (the low bits are
/// alignment, so they are shifted out first).
#[derive(Default)]
struct AddressHasher(u64);

impl std::hash::Hasher for AddressHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for byte in bytes {
            self.0 = (self.0 ^ u64::from(*byte)).wrapping_mul(0x100_0000_01b3);
        }
    }
    fn write_usize(&mut self, address: usize) {
        self.0 = ((address as u64) >> 4).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
}

/// `NAMIDB_SHARED_HEAP_MEMO=0` sizes every holder of a shared node from
/// scratch, as before 3.7 (same numbers, slower).
fn shared_heap_memo_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !namidb_storage::background::env_flag_off("NAMIDB_SHARED_HEAP_MEMO"))
}

thread_local! {
    static ROW_HEAP_MEMO_FORCED: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

/// 3.7: whether node values and rows remember their heap estimate
/// (`NodeValue::heap`, `Bindings::cached_heap`) so the accounting sizes each
/// once instead of walking every row and node property at every operator
/// boundary. `NAMIDB_ROW_HEAP_MEMO=0` walks them every time, as before (the
/// same numbers, slower).
pub(crate) fn row_heap_memo_enabled() -> bool {
    if let Some(forced) = ROW_HEAP_MEMO_FORCED.with(std::cell::Cell::get) {
        return forced;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !namidb_storage::background::env_flag_off("NAMIDB_ROW_HEAP_MEMO"))
}

/// Force [`row_heap_memo_enabled`] for the calling thread (`None` restores
/// the process setting); differential tests.
#[doc(hidden)]
pub fn set_row_heap_memo_for_tests(on: Option<bool>) {
    ROW_HEAP_MEMO_FORCED.with(|cell| cell.set(on));
}

/// [`node_heap`], remembered in the node (3.7). A node is changed in place
/// only through code that forgets the memo (`NodeValue::properties_mut`,
/// `NodeHeapMemo::forget`), and a copy starts without one; debug builds
/// check every remembered size against a fresh walk.
///
/// 3.8: computing it charges the node's ledger (see [`NodeLedger`]); a
/// remembered size was charged when it was computed.
pub(crate) fn node_heap_remembered(node: &NodeValue) -> usize {
    if let Some(bytes) = node.heap.get() {
        debug_assert_eq!(bytes, node_heap(node), "a node's remembered heap is stale");
        return bytes;
    }
    let bytes = node_heap(node);
    node.heap.set(bytes);
    node.heap.charge(bytes);
    bytes
}

/// Heap estimate of one binding's value, as a row's estimate counts it, and
/// of a copy of it (`exec::row::Bindings` keeps its totals current with
/// them).
pub(crate) fn binding_value_heap(value: &RuntimeValue) -> (usize, usize) {
    let mut memo = SharedNodeHeaps::default();
    (
        value_heap_in(value, &mut memo),
        value_copy_heap_in(value, &mut memo),
    )
}

/// [`binding_value_heap`] plus the name, counted as the `String` key a row
/// used to own.
pub(crate) fn binding_entry_heap(name: &str, value: &RuntimeValue) -> (usize, usize) {
    let key = string_heap(name, name.len());
    let (own, copy) = binding_value_heap(value);
    (key.saturating_add(own), key.saturating_add(copy))
}

/// [`value_heap_in`] of a copy of `value` (`Clone`): a copied string,
/// list, byte or vector buffer holds exactly its length; node values are
/// shared, not copied.
fn value_copy_heap_in(value: &RuntimeValue, memo: &mut SharedNodeHeaps) -> usize {
    match value {
        RuntimeValue::String(s) => string_heap(s, s.len()),
        RuntimeValue::Bytes(b) => alloc(b.len()),
        RuntimeValue::Vector(v) => alloc(v.len().saturating_mul(4)),
        RuntimeValue::Vector8 { codes, .. } => alloc(codes.len()),
        RuntimeValue::List(items) | RuntimeValue::Path(items) => items
            .iter()
            .map(|item| value_copy_heap_in(item, memo))
            .fold(
                alloc(items.len().saturating_mul(VALUE_SIZE)),
                usize::saturating_add,
            ),
        RuntimeValue::Map(map) => map_copy_heap_in(map, memo),
        RuntimeValue::Rel(rel) => alloc(std::mem::size_of::<RelValue>())
            .saturating_add(string_heap(&rel.edge_type, rel.edge_type.len()))
            .saturating_add(map_copy_heap_in(&rel.properties, memo)),
        RuntimeValue::Node(_)
        | RuntimeValue::Null
        | RuntimeValue::Bool(_)
        | RuntimeValue::Integer(_)
        | RuntimeValue::Float(_)
        | RuntimeValue::Date(_)
        | RuntimeValue::DateTime(_)
        | RuntimeValue::Time { .. }
        | RuntimeValue::Duration(_)
        | RuntimeValue::Point(_) => value_heap_in(value, memo),
    }
}

fn map_copy_heap_in(
    map: &std::collections::BTreeMap<String, RuntimeValue>,
    memo: &mut SharedNodeHeaps,
) -> usize {
    map.iter()
        .map(|(k, v)| string_heap(k, k.len()).saturating_add(value_copy_heap_in(v, memo)))
        .fold(
            btree_nodes(map.len(), STRING_SIZE + VALUE_SIZE),
            usize::saturating_add,
        )
}

/// Heap estimate of a row's bindings: modelled as the
/// `BTreeMap<String, RuntimeValue>` rows were before 3.7 (its tree nodes,
/// each key and each value), so every budget sees the same numbers. The
/// entries' part is remembered in the row once computed.
fn bindings_heap_in(bindings: &super::row::Bindings, memo: &mut SharedNodeHeaps) -> usize {
    let tree = btree_nodes(bindings.len(), STRING_SIZE + VALUE_SIZE);
    let walk = |memo: &mut SharedNodeHeaps| {
        bindings
            .iter()
            .map(|(k, v)| string_heap(k, k.len()).saturating_add(value_heap_in(v, memo)))
            .fold(0usize, usize::saturating_add)
    };
    // The remembered sizes count charged-once nodes as references, so an
    // estimate per holder walks the row.
    if memo.per_holder || !row_heap_memo_enabled() {
        return tree.saturating_add(walk(memo));
    }
    let entries = match bindings.cached_heap() {
        Some((own, copy)) => {
            debug_assert_eq!(own, walk(memo), "a row's remembered heap is stale");
            debug_assert_eq!(
                copy,
                bindings
                    .iter()
                    .map(|(k, v)| string_heap(k, k.len())
                        .saturating_add(value_copy_heap_in(v, memo)))
                    .fold(0usize, usize::saturating_add),
                "a row's remembered copy heap is stale"
            );
            own
        }
        None => {
            let (own, copy) = bindings
                .iter()
                .map(|(k, v)| {
                    let key = string_heap(k, k.len());
                    (
                        key.saturating_add(value_heap_in(v, memo)),
                        key.saturating_add(value_copy_heap_in(v, memo)),
                    )
                })
                .fold((0usize, 0usize), |(a, b), (x, y)| {
                    (a.saturating_add(x), b.saturating_add(y))
                });
            bindings.remember_heap((own, copy));
            own
        }
    };
    tree.saturating_add(entries)
}

pub(crate) fn node_heap(node: &NodeValue) -> usize {
    let labels = node
        .labels
        .iter()
        .map(|l| string_heap(l, l.capacity()))
        .fold(
            btree_nodes(node.labels.len(), STRING_SIZE),
            usize::saturating_add,
        );
    alloc(std::mem::size_of::<NodeValue>())
        .saturating_add(labels)
        .saturating_add(node_props_heap(&node.properties))
}

/// Heap bytes of a node's property map (3.7): its one entry vector (by
/// capacity), each key that owns its string (an interned key owns none: the
/// process-wide interner is bounded and shared), and every value's heap.
fn node_props_heap(props: &super::value::NodeProps) -> usize {
    let mut memo = SharedNodeHeaps::default();
    props
        .entries()
        .iter()
        .map(|(k, v)| alloc(k.owned_len()).saturating_add(value_heap_in(v, &mut memo)))
        .fold(
            alloc(
                props
                    .capacity()
                    .saturating_mul(std::mem::size_of::<(super::value::PropKey, RuntimeValue)>()),
            ),
            usize::saturating_add,
        )
}

fn rel_heap(rel: &RelValue) -> usize {
    alloc(std::mem::size_of::<RelValue>())
        .saturating_add(string_heap(&rel.edge_type, rel.edge_type.capacity()))
        .saturating_add(map_heap(&rel.properties))
}

fn list_heap_in(items: &Vec<RuntimeValue>, memo: &mut SharedNodeHeaps) -> usize {
    items.iter().map(|item| value_heap_in(item, memo)).fold(
        alloc(items.capacity().saturating_mul(VALUE_SIZE)),
        usize::saturating_add,
    )
}

/// Heap bytes owned by one value, not counting the value's own inline slot.
pub fn estimate_value_bytes(value: &RuntimeValue) -> usize {
    value_heap_in(value, &mut SharedNodeHeaps::default())
}

fn value_heap_in(value: &RuntimeValue, memo: &mut SharedNodeHeaps) -> usize {
    match value {
        RuntimeValue::Null
        | RuntimeValue::Bool(_)
        | RuntimeValue::Integer(_)
        | RuntimeValue::Float(_)
        | RuntimeValue::Date(_)
        | RuntimeValue::DateTime(_)
        | RuntimeValue::Time { .. } => 0,
        RuntimeValue::Duration(_) => alloc(std::mem::size_of::<crate::exec::CypherDuration>()),
        RuntimeValue::Point(_) => alloc(std::mem::size_of::<crate::exec::CypherPoint>()),
        RuntimeValue::String(s) => string_heap(s, s.capacity()),
        RuntimeValue::Bytes(b) => alloc(b.capacity()),
        RuntimeValue::Vector(v) => alloc(v.capacity().saturating_mul(4)),
        RuntimeValue::Vector8 { codes, .. } => alloc(codes.capacity()),
        RuntimeValue::List(items) | RuntimeValue::Path(items) => list_heap_in(items, memo),
        RuntimeValue::Map(map) => map_heap_in(map, memo),
        RuntimeValue::Node(node) => memo.node(node),
        RuntimeValue::Rel(rel) => rel_heap(rel),
    }
}

/// Heap bytes of a value vector: its buffer (by capacity) plus every
/// value's heap.
pub fn estimate_values_bytes(values: &Vec<RuntimeValue>) -> usize {
    list_heap_in(values, &mut SharedNodeHeaps::default())
}

/// Heap bytes owned by one row, not counting the row's own inline slot.
pub fn estimate_row_bytes(row: &Row) -> usize {
    bindings_heap_in(&row.bindings, &mut SharedNodeHeaps::default())
}

/// [`estimate_row_bytes`] summed over `rows`, sizing each shared node once.
pub(crate) fn estimate_rows_heap(rows: &[Row]) -> usize {
    let mut memo = SharedNodeHeaps::default();
    rows.iter()
        .map(|row| bindings_heap_in(&row.bindings, &mut memo))
        .fold(0usize, usize::saturating_add)
}

/// Heap bytes of a whole row vector: its buffer (by capacity) plus every
/// row's heap.
pub fn estimate_row_vec_bytes(rows: &Vec<Row>) -> usize {
    alloc(rows.capacity().saturating_mul(std::mem::size_of::<Row>()))
        .saturating_add(estimate_rows_heap(rows))
}

/// The estimate of the rows a cross product of `left` and `right` builds,
/// before it builds them (3.8): every output row is a copy of one left
/// row merged with copies of one right row's entries, so it holds one binding map as
/// wide as both sides, each left row's entries `|right|` times and each
/// right row's entries `|left|` times, in a buffer of `|left| x |right|`
/// rows. Before 3.8 the check counted a whole left row (map included) plus
/// a whole right row per output row: two maps where the row holds one,
/// about twice the rows' own estimate for narrow rows.
pub(crate) fn estimate_cross_product_bytes(left: &[Row], right: &[Row]) -> usize {
    let side = |rows: &[Row]| {
        let mut memo = SharedNodeHeaps::default();
        rows.iter().fold((0usize, 0usize), |(entries, width), row| {
            // What a copy of the row's entries holds (`Clone`: exact sizes).
            let copy = row
                .bindings
                .iter()
                .map(|(k, v)| {
                    string_heap(k, k.len()).saturating_add(value_copy_heap_in(v, &mut memo))
                })
                .fold(0usize, usize::saturating_add);
            (entries.saturating_add(copy), width.max(row.bindings.len()))
        })
    };
    let (left_entries, left_width) = side(left);
    let (right_entries, right_width) = side(right);
    let rows = left.len().saturating_mul(right.len());
    let tree = btree_nodes(
        left_width.saturating_add(right_width),
        STRING_SIZE + VALUE_SIZE,
    );
    left_entries
        .saturating_mul(right.len())
        .saturating_add(right_entries.saturating_mul(left.len()))
        .saturating_add(rows.saturating_mul(tree))
        .saturating_add(alloc(rows.saturating_mul(std::mem::size_of::<Row>())))
}

/// [`estimate_row_vec_bytes`] with every node value counted in full for
/// every row that holds it, whatever it charged once (3.8): the size of
/// a copy that duplicates each holder's node, such as the HTTP response's
/// JSON tree. The 3.7 estimate of the rows.
pub fn estimate_row_vec_bytes_per_holder(rows: &Vec<Row>) -> usize {
    let mut memo = SharedNodeHeaps::per_holder();
    rows.iter()
        .map(|row| bindings_heap_in(&row.bindings, &mut memo))
        .fold(
            alloc(rows.capacity().saturating_mul(std::mem::size_of::<Row>())),
            usize::saturating_add,
        )
}

/// [`estimate_value_bytes`] with every node value counted in full (3.8).
pub fn estimate_value_bytes_per_holder(value: &RuntimeValue) -> usize {
    value_heap_in(value, &mut SharedNodeHeaps::per_holder())
}

/// [`estimate_values_bytes`] with every node value counted in full (3.8).
pub fn estimate_values_bytes_per_holder(values: &Vec<RuntimeValue>) -> usize {
    list_heap_in(values, &mut SharedNodeHeaps::per_holder())
}

/// Heap bytes of a shared binding name. Factor nodes usually share one
/// `Arc<str>` per binding; each holder is charged its share of the block so
/// a set's total counts the block once.
fn arc_name_heap(name: &Arc<str>) -> usize {
    alloc(16 + name.len()) / Arc::strong_count(name).max(1)
}

/// Heap bytes one factor node adds to an arena: its slot in the arena's
/// node vector (twice, for the doubling buffer), its slot buffer, and each
/// slot's value and name.
pub(crate) fn estimate_factor_slots_bytes(slots: &Vec<Slot>) -> usize {
    slots
        .iter()
        .map(|slot| estimate_value_bytes(&slot.value).saturating_add(arc_name_heap(&slot.name)))
        .fold(
            alloc(slots.capacity().saturating_mul(SLOT_SIZE))
                .saturating_add(2 * std::mem::size_of::<FactorNode>()),
            usize::saturating_add,
        )
}

/// Heap bytes of the slots on a leaf's whole chain, root-ward: what one copy
/// of that leaf's bindings costs as factor slots.
pub(crate) fn estimate_factor_chain_bytes(arena: &FactorArena, leaf: FactorIdx) -> usize {
    let mut bytes = 0usize;
    let mut cur = Some(leaf);
    while let Some(idx) = cur {
        let node = arena.node(idx);
        bytes = bytes.saturating_add(estimate_factor_slots_bytes(&node.slots));
        cur = node.parent;
    }
    bytes
}

/// Heap bytes of a factorised result: the arena's node vector (by
/// capacity), every node's slots, and the leaf list.
pub fn estimate_factor_set_bytes(set: &FactorRowSet) -> usize {
    let nodes = set.arena.nodes();
    nodes
        .iter()
        .map(|node| {
            node.slots
                .iter()
                .map(|slot| {
                    estimate_value_bytes(&slot.value).saturating_add(arc_name_heap(&slot.name))
                })
                .fold(
                    alloc(node.slots.capacity().saturating_mul(SLOT_SIZE)),
                    usize::saturating_add,
                )
        })
        .fold(
            alloc(
                nodes
                    .capacity()
                    .saturating_mul(std::mem::size_of::<FactorNode>()),
            )
            .saturating_add(alloc(
                set.leaves
                    .capacity()
                    .saturating_mul(std::mem::size_of::<FactorIdx>()),
            )),
            usize::saturating_add,
        )
}

/// Upper estimate of the JSON text a value serialises to: strings are
/// counted at twice their length to cover escaping, numbers at their
/// longest form.
pub fn estimate_value_text_bytes(value: &RuntimeValue) -> usize {
    fn entries_text<'a>(entries: impl Iterator<Item = (&'a str, &'a RuntimeValue)>) -> usize {
        entries
            .map(|(k, v)| (2 * k.len() + 4).saturating_add(estimate_value_text_bytes(v)))
            .fold(2usize, usize::saturating_add)
    }
    let props = |map: &std::collections::BTreeMap<String, RuntimeValue>| {
        entries_text(map.iter().map(|(k, v)| (k.as_str(), v)))
    };
    match value {
        RuntimeValue::Null => 4,
        RuntimeValue::Bool(_) => 5,
        RuntimeValue::Integer(_) => 20,
        RuntimeValue::Float(_) => 24,
        RuntimeValue::Date(_) => 12,
        RuntimeValue::DateTime(_) => 36,
        RuntimeValue::Time { .. } => 24,
        RuntimeValue::Duration(_) => 48,
        RuntimeValue::Point(_) => 96,
        RuntimeValue::String(s) => 2 * s.len() + 2,
        RuntimeValue::Bytes(b) => b.len().div_ceil(3) * 4 + 2,
        RuntimeValue::Vector(v) => v.len().saturating_mul(25) + 2,
        RuntimeValue::Vector8 { codes, .. } => codes.len().saturating_mul(25) + 2,
        RuntimeValue::List(items) | RuntimeValue::Path(items) => items
            .iter()
            .map(|v| estimate_value_text_bytes(v).saturating_add(1))
            .fold(2usize, usize::saturating_add),
        RuntimeValue::Map(map) => props(map),
        RuntimeValue::Node(node) => node
            .labels
            .iter()
            .map(|l| 2 * l.len() + 3)
            .fold(96usize, usize::saturating_add)
            .saturating_add(entries_text(node.properties.iter())),
        RuntimeValue::Rel(rel) => {
            (128 + 2 * rel.edge_type.len()).saturating_add(props(&rel.properties))
        }
    }
}

/// Upper estimate of the JSON text a result serialises to.
pub fn estimate_rows_text_bytes(rows: &[Row]) -> usize {
    rows.iter()
        .map(|row| {
            row.bindings
                .iter()
                .map(|(k, v)| (2 * k.len() + 4).saturating_add(estimate_value_text_bytes(v)))
                .fold(3usize, usize::saturating_add)
        })
        .fold(2usize, usize::saturating_add)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// PCSB-5: a streamed wave under the concurrent apply window must not
    /// release what sibling runs reported to the shared storage counter.
    #[tokio::test]
    async fn a_wave_beside_siblings_keeps_their_storage_charges() {
        let budget = Arc::new(QueryMemoryBudget::new(1 << 30));
        with_query_memory(Some(Arc::clone(&budget)), async {
            let mark = storage_retained_bytes();
            assert!(budget.retain_storage(1000), "a sibling's views");
            with_concurrent_siblings(async { release_storage_since(mark) }).await;
            assert_eq!(storage_retained_bytes(), mark + 1000);
            release_storage_since(mark);
            assert_eq!(storage_retained_bytes(), mark);
        })
        .await;
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn resident_probe_reports_only_a_process_still_at_its_ceiling() {
        // A ceiling far above this process: never reported.
        let roomy = resident_memory_probe(usize::MAX).expect("Linux reads its resident set");
        assert_eq!(roomy(), None);
        // A ceiling below anything the process can trim down to: reported
        // with the figures, trim or no trim, on every probe.
        let tight = resident_memory_probe(1).expect("Linux reads its resident set");
        for _ in 0..3 {
            let (resident, max) = tight().expect("a process is always above one byte");
            assert!(resident >= 1);
            assert_eq!(max, 1);
        }
    }

    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    #[test]
    fn allocator_trims_are_rate_limited_across_the_process() {
        // Whatever earlier probes did, two trims in a row never both run.
        let first = trim_allocator_rate_limited();
        let second = trim_allocator_rate_limited();
        assert!(
            !(first && second),
            "two trims within {TRIM_INTERVAL_NANOS} ns"
        );
    }

    fn int_row(i: i64) -> Row {
        Row::new()
            .with("i", RuntimeValue::Integer(i))
            .with("s", RuntimeValue::String(i.to_string()))
    }

    /// 3.7: rows that share node values are sized exactly as if each held
    /// its own copy, with the memo on or off and whatever the nesting.
    #[test]
    fn shared_nodes_are_charged_to_every_holder() {
        let node = |name: &str| {
            Arc::new(NodeValue {
                heap: Default::default(),
                id: namidb_core::id::NodeId::new(),
                labels: ["Person".to_string()]
                    .into_iter()
                    .collect::<std::collections::BTreeSet<_>>()
                    .into(),
                properties: [
                    ("name".to_string(), RuntimeValue::String(name.repeat(40))),
                    ("n".to_string(), RuntimeValue::Integer(1)),
                ]
                .into_iter()
                .collect(),
            })
        };
        let (a, b) = (node("a"), node("b"));
        let shared: Vec<Row> = (0..50)
            .map(|i| {
                Row::new()
                    .with("a", RuntimeValue::Node(a.clone()))
                    .with(
                        "xs",
                        RuntimeValue::List(vec![
                            RuntimeValue::Node(a.clone()),
                            RuntimeValue::Node(b.clone()),
                        ]),
                    )
                    .with("i", RuntimeValue::Integer(i))
            })
            .collect();
        // The same rows with every node a private copy.
        let copied: Vec<Row> = shared
            .iter()
            .map(|row| {
                let mut out = Row::new();
                for (k, v) in &row.bindings {
                    let deep = match v {
                        RuntimeValue::Node(n) => RuntimeValue::Node(Arc::new((**n).clone())),
                        RuntimeValue::List(items) => RuntimeValue::List(
                            items
                                .iter()
                                .map(|item| match item {
                                    RuntimeValue::Node(n) => {
                                        RuntimeValue::Node(Arc::new((**n).clone()))
                                    }
                                    other => other.clone(),
                                })
                                .collect(),
                        ),
                        other => other.clone(),
                    };
                    out.set(k.clone(), deep);
                }
                out
            })
            .collect();
        let expected = estimate_row_vec_bytes(&copied);
        assert_eq!(estimate_row_vec_bytes(&shared), expected);
        let per_row: usize = shared.iter().map(estimate_row_bytes).sum();
        assert_eq!(
            alloc(shared.capacity() * std::mem::size_of::<Row>()) + per_row,
            expected
        );
        let mut meter = GrowthMeter::new();
        meter.active = true;
        meter.observe(&shared).unwrap();
        let mut copied_meter = GrowthMeter::new();
        copied_meter.active = true;
        copied_meter.observe(&copied).unwrap();
        assert_eq!(meter.bytes, copied_meter.bytes);
    }

    /// 3.7: a node's remembered size equals a fresh walk, also after the
    /// node is changed in place or copied, with the memo on or off.
    #[test]
    fn remembered_node_sizes_equal_a_fresh_walk() {
        for memo in [true, false] {
            set_row_heap_memo_for_tests(Some(memo));
            let mut node = Arc::new(NodeValue::new(
                namidb_core::id::NodeId::new(),
                ["Person".to_string()]
                    .into_iter()
                    .collect::<std::collections::BTreeSet<_>>()
                    .into(),
                [("name".to_string(), RuntimeValue::String("a".repeat(50)))]
                    .into_iter()
                    .collect(),
            ));
            let value = RuntimeValue::Node(node.clone());
            assert_eq!(estimate_value_bytes(&value), node_heap(&node));
            assert_eq!(estimate_value_bytes(&value), node_heap(&node));
            drop(value);
            Arc::make_mut(&mut node)
                .properties_mut()
                .insert("bio".into(), RuntimeValue::String("b".repeat(300)));
            let value = RuntimeValue::Node(node.clone());
            assert_eq!(estimate_value_bytes(&value), node_heap(&node));
            let copy = RuntimeValue::Node(Arc::new((*node).clone()));
            assert_eq!(estimate_value_bytes(&copy), estimate_value_bytes(&value));
        }
        set_row_heap_memo_for_tests(None);
    }

    /// The pre-3.7 estimate of one row: its bindings as the
    /// `BTreeMap<String, RuntimeValue>` they were, every node walked.
    fn map_model_bytes(row: &Row) -> usize {
        let forced = ROW_HEAP_MEMO_FORCED.with(std::cell::Cell::get);
        set_row_heap_memo_for_tests(Some(false));
        let mut memo = SharedNodeHeaps::default();
        let bytes = row
            .bindings
            .iter()
            .map(|(k, v)| alloc(k.len()) + value_heap_in(v, &mut memo))
            .sum::<usize>()
            + btree_nodes(row.bindings.len(), STRING_SIZE + VALUE_SIZE);
        set_row_heap_memo_for_tests(forced);
        bytes
    }

    fn sample_rows() -> Vec<Row> {
        let node = |name: &str, n: i64| {
            Arc::new(NodeValue::new(
                namidb_core::id::NodeId::new(),
                ["Person".to_string(), "Post".to_string()]
                    .into_iter()
                    .collect::<std::collections::BTreeSet<_>>()
                    .into(),
                [
                    ("name".to_string(), RuntimeValue::String(name.repeat(30))),
                    ("n".to_string(), RuntimeValue::Integer(n)),
                    (
                        "tags".to_string(),
                        RuntimeValue::List(vec![RuntimeValue::String("t".into()); 5]),
                    ),
                ]
                .into_iter()
                .collect(),
            ))
        };
        let shared = node("shared", 0);
        (0..40)
            .map(|i| {
                let rel = RelValue {
                    edge_type: "KNOWS".into(),
                    src: namidb_core::id::NodeId::new(),
                    dst: namidb_core::id::NodeId::new(),
                    properties: [("since".to_string(), RuntimeValue::Integer(i))]
                        .into_iter()
                        .collect(),
                    ordinal: 0,
                };
                Row::new()
                    .with("a", RuntimeValue::Node(shared.clone()))
                    .with("b", RuntimeValue::Node(node("b", i)))
                    .with("r", RuntimeValue::Rel(Box::new(rel)))
                    .with("s", RuntimeValue::String("x".repeat(i as usize)))
                    .with(
                        "m",
                        RuntimeValue::Map(
                            [("k".to_string(), RuntimeValue::Float(1.5))]
                                .into_iter()
                                .collect(),
                        ),
                    )
                    .with("i", RuntimeValue::Integer(i))
                    .with("slack", {
                        // Spare capacity, which a copy of the row does not have.
                        let mut items = Vec::with_capacity(64);
                        items.push(RuntimeValue::String(String::with_capacity(200)));
                        items.push(RuntimeValue::Integer(i));
                        RuntimeValue::List(items)
                    })
            })
            .collect()
    }

    /// 3.7 (cheap rows): a row's estimate is never below the estimate of
    /// the map it replaced, with the remembered sizes on or off, and the
    /// sizes a row and its nodes remember stay equal to a fresh walk through
    /// inserts, overwrites, removals, in-place changes and copies.
    #[test]
    fn remembered_row_and_node_sizes_equal_the_map_model() {
        for memo in [true, false] {
            set_row_heap_memo_for_tests(Some(memo));
            let mut rows = sample_rows();
            for row in &rows {
                assert!(estimate_row_bytes(row) >= map_model_bytes(row));
                assert_eq!(estimate_row_bytes(row), map_model_bytes(row));
            }
            let before: usize = rows.iter().map(map_model_bytes).sum();
            assert_eq!(estimate_rows_heap(&rows), before);
            // Copies of estimated rows are charged what they own.
            let copies = rows.clone();
            for (copy, row) in copies.iter().zip(&rows) {
                assert_eq!(estimate_row_bytes(copy), map_model_bytes(copy));
                assert!(estimate_row_bytes(copy) < estimate_row_bytes(row));
                let again = copy.clone().with("j", RuntimeValue::Integer(1));
                assert_eq!(estimate_row_bytes(&again), map_model_bytes(&again));
            }
            // Change rows whose sizes are now remembered.
            for (i, row) in rows.iter_mut().enumerate() {
                match i % 5 {
                    0 => {
                        row.set("s", RuntimeValue::String("y".repeat(100)));
                    }
                    1 => {
                        row.bindings.remove("b");
                    }
                    2 => {
                        if let Some(RuntimeValue::Node(n)) = row.bindings.get_mut("b") {
                            Arc::make_mut(n)
                                .properties_mut()
                                .insert("extra".into(), RuntimeValue::String("z".repeat(70)));
                        }
                    }
                    3 => {
                        row.set("new", RuntimeValue::List(vec![RuntimeValue::Integer(1); 9]));
                    }
                    _ => {
                        let copy = row.clone();
                        *row = copy.with("i", RuntimeValue::String("w".repeat(40)));
                    }
                }
                assert_eq!(estimate_row_bytes(row), map_model_bytes(row), "row {i}");
            }
            let after: usize = rows.iter().map(map_model_bytes).sum();
            assert_eq!(estimate_rows_heap(&rows), after);
            // A node changed in place after its size was remembered.
            if let Some(RuntimeValue::Node(n)) = rows[3].bindings.get_mut("a") {
                let n = Arc::make_mut(n);
                n.properties_mut()
                    .insert("big".into(), RuntimeValue::String("q".repeat(500)));
            }
            assert_eq!(estimate_row_bytes(&rows[3]), map_model_bytes(&rows[3]));
        }
        set_row_heap_memo_for_tests(None);
    }

    #[test]
    fn row_estimate_covers_the_measured_cost_of_a_narrow_row() {
        // #203 measured ~650 bytes per materialised two-column row. The
        // estimate must not be below that, or a budget would let the very
        // query from the issue through.
        let rows: Vec<Row> = (0..1000).map(int_row).collect();
        let per_row = estimate_row_vec_bytes(&rows) / rows.len();
        assert!(per_row >= 650, "estimated {per_row} bytes per row");
        assert!(
            per_row <= 1300,
            "estimate {per_row} is not conservative but absurd"
        );
    }

    #[test]
    fn estimates_grow_with_payload() {
        let small = RuntimeValue::String("x".into());
        let big = RuntimeValue::String("x".repeat(10_000));
        assert!(estimate_value_bytes(&big) >= 10_000);
        assert!(estimate_value_bytes(&small) >= 32);
        let list = RuntimeValue::List((0..1000).map(RuntimeValue::Integer).collect());
        assert!(estimate_value_bytes(&list) >= 1000 * VALUE_SIZE);
        let map: std::collections::BTreeMap<String, RuntimeValue> = (0..100)
            .map(|i| (format!("k{i}"), RuntimeValue::Integer(i)))
            .collect();
        // 100 entries need at least ten 11-slot nodes.
        assert!(
            estimate_value_bytes(&RuntimeValue::Map(map))
                >= 10 * (BTREE_CAPACITY * (STRING_SIZE + VALUE_SIZE))
        );
        assert!(estimate_value_text_bytes(&big) >= 10_000);
    }

    #[test]
    fn budget_charges_and_reports_the_query_scope() {
        let budget = QueryMemoryBudget::new(1000);
        budget.charge(600).unwrap();
        assert_eq!(budget.used_bytes(), 600);
        let err = budget.charge(600).unwrap_err();
        assert_eq!(err.scope, QueryMemoryScope::Query);
        assert_eq!(err.required_bytes, 1200);
        assert_eq!(err.limit_bytes, 1000);
        assert!(!err.is_transient());
        assert_eq!(budget.used_bytes(), 600, "a refused charge is not kept");
        assert!(err.to_string().contains("NAMIDB_QUERY_MEMORY_MAX_BYTES"));
    }

    #[test]
    fn pool_is_shared_and_released_on_drop() {
        let pool = Arc::new(QueryMemoryPool::new(4 * POOL_CHUNK_BYTES));
        let a = QueryMemoryBudget::new(usize::MAX).with_pool(Arc::clone(&pool));
        let b = QueryMemoryBudget::new(usize::MAX).with_pool(Arc::clone(&pool));
        a.charge(3 * POOL_CHUNK_BYTES).unwrap();
        let err = b.charge(2 * POOL_CHUNK_BYTES).unwrap_err();
        assert_eq!(err.scope, QueryMemoryScope::Shared);
        assert!(err.is_transient());
        assert_eq!(pool.rejections(), 1);
        drop(a);
        assert_eq!(pool.reserved_bytes(), 0);
        b.charge(2 * POOL_CHUNK_BYTES).unwrap();
        assert_eq!(pool.reserved_bytes(), 2 * POOL_CHUNK_BYTES);
        drop(b);
        assert_eq!(pool.reserved_bytes(), 0);
        assert_eq!(pool.peak_reserved_bytes(), 3 * POOL_CHUNK_BYTES);
    }

    #[test]
    fn lone_query_at_an_unaligned_pool_capacity_is_not_refused_as_shared() {
        // The server clamps the per-query budget to the pool's capacity,
        // which is a percentage of the ceiling and not chunk-aligned. A
        // query alone on the server that stays within its budget must
        // always reserve, however close to the limit it gets.
        let capacity = 3 * POOL_CHUNK_BYTES + 12_345;
        let pool = Arc::new(QueryMemoryPool::new(capacity));
        let budget = QueryMemoryBudget::new(capacity).with_pool(Arc::clone(&pool));
        budget.charge(3 * POOL_CHUNK_BYTES + 1).unwrap();
        budget.charge(12_000).unwrap();
        budget.charge(capacity - budget.used_bytes()).unwrap();
        assert_eq!(budget.used_bytes(), capacity);
        assert_eq!(pool.reserved_bytes(), capacity);
        assert_eq!(pool.rejections(), 0);
        // One byte more is the query's own limit, not the shared pool.
        let err = budget.charge(1).unwrap_err();
        assert_eq!(err.scope, QueryMemoryScope::Query);
        drop(budget);
        assert_eq!(pool.reserved_bytes(), 0);

        // With another query holding part of the pool, the same need is
        // transient.
        let other = QueryMemoryBudget::new(capacity).with_pool(Arc::clone(&pool));
        other.charge(POOL_CHUNK_BYTES).unwrap();
        let budget = QueryMemoryBudget::new(capacity).with_pool(Arc::clone(&pool));
        let err = budget.charge(3 * POOL_CHUNK_BYTES).unwrap_err();
        assert_eq!(err.scope, QueryMemoryScope::Shared);
    }

    #[test]
    fn shrinking_returns_pool_chunks() {
        let pool = Arc::new(QueryMemoryPool::new(64 * POOL_CHUNK_BYTES));
        let budget = QueryMemoryBudget::new(usize::MAX).with_pool(Arc::clone(&pool));
        budget.charge(32 * POOL_CHUNK_BYTES).unwrap();
        budget.set_used(POOL_CHUNK_BYTES);
        assert!(pool.reserved_bytes() <= 3 * POOL_CHUNK_BYTES);
    }

    #[test]
    fn probe_stops_a_growing_query() {
        let budget = QueryMemoryBudget::new(usize::MAX).with_probe(Arc::new(|| Some((900, 800))));
        // Below the first probe interval the probe is not consulted.
        budget.charge(1024).unwrap();
        let err = budget.charge(PROBE_INTERVAL_BYTES).unwrap_err();
        assert_eq!(err.scope, QueryMemoryScope::Process);
        assert_eq!((err.required_bytes, err.limit_bytes), (900, 800));
        assert!(err.to_string().starts_with("process memory pressure"));
    }

    #[test]
    fn cooperative_probe_reads_the_clock_every_few_checks() {
        // A probe that is due trips at the next check (before, it
        // could wait up to PROBE_CLOCK_EVERY checks).
        let calls = Arc::new(AtomicUsize::new(0));
        let seen = Arc::clone(&calls);
        let budget = QueryMemoryBudget::new(usize::MAX).with_probe(Arc::new(move || {
            seen.fetch_add(1, Ordering::Relaxed);
            Some((900, 800))
        }));
        // Inside the first interval nothing is probed.
        for _ in 0..PROBE_CLOCK_EVERY * 4 {
            assert!(budget.probe_now());
        }
        assert_eq!(calls.load(Ordering::Relaxed), 0);
        std::thread::sleep(std::time::Duration::from_nanos(2 * PROBE_INTERVAL_NANOS));
        let mut checks = 0;
        while budget.probe_now() {
            checks += 1;
            assert!(
                checks < PROBE_CLOCK_EVERY,
                "a due probe waited {checks} checks"
            );
        }
        assert_eq!(checks, 0, "a due probe trips at the next check");
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        // The refusal is sticky.
        assert!(!budget.probe_now());
        assert_eq!(calls.load(Ordering::Relaxed), 1);
    }

    // One early check, then
    // checks 50 ms apart; the first check after the interval must probe.
    #[test]
    fn due_process_probe_trips_on_the_next_check_after_the_interval() {
        let calls = Arc::new(AtomicUsize::new(0));
        let seen = Arc::clone(&calls);
        // The process is over its ceiling for the whole statement.
        let budget = QueryMemoryBudget::new(usize::MAX).with_probe(Arc::new(move || {
            seen.fetch_add(1, Ordering::Relaxed);
            Some((900, 800))
        }));
        // The statement's first cooperative check, right after it starts.
        assert!(budget.probe_now());
        // 50 ms of work (5 probe intervals) between checks, 40 checks: like a
        // scan that checks every 4096 rows and allocates in between.
        let mut stopped_at = None;
        for check in 1..=40 {
            std::thread::sleep(std::time::Duration::from_millis(50));
            if !budget.probe_now() {
                stopped_at = Some(check);
                break;
            }
        }
        assert_eq!(
            stopped_at,
            Some(1),
            "a due process probe must stop the statement at the first check after the interval \
             (probe calls: {}); it ran {} checks / ~2 s past the ceiling",
            calls.load(Ordering::Relaxed),
            40
        );
    }

    // A statement with very few checks in all (fewer than
    // PROBE_CLOCK_EVERY) is still probed once the interval has passed, and
    // a probe that is not yet due is not run.
    #[test]
    fn a_statement_with_few_checks_is_still_probed() {
        let calls = Arc::new(AtomicUsize::new(0));
        let seen = Arc::clone(&calls);
        let budget = QueryMemoryBudget::new(usize::MAX).with_probe(Arc::new(move || {
            seen.fetch_add(1, Ordering::Relaxed);
            None
        }));
        for _ in 0..3 {
            assert!(budget.probe_now());
        }
        assert_eq!(calls.load(Ordering::Relaxed), 0, "not due yet");
        for round in 1..=5usize {
            std::thread::sleep(std::time::Duration::from_nanos(2 * PROBE_INTERVAL_NANOS));
            assert!(budget.probe_now());
            assert_eq!(
                calls.load(Ordering::Relaxed),
                round,
                "one probe per interval"
            );
            // Within the same interval: no second probe.
            assert!(budget.probe_now());
            assert_eq!(calls.load(Ordering::Relaxed), round);
        }
    }

    // Parallel workers checking together probe once per interval.
    #[test]
    fn concurrent_checks_probe_once_per_interval() {
        let calls = Arc::new(AtomicUsize::new(0));
        let seen = Arc::clone(&calls);
        let budget = Arc::new(
            QueryMemoryBudget::new(usize::MAX).with_probe(Arc::new(move || {
                seen.fetch_add(1, Ordering::Relaxed);
                None
            })),
        );
        std::thread::sleep(std::time::Duration::from_nanos(2 * PROBE_INTERVAL_NANOS));
        let barrier = Arc::new(std::sync::Barrier::new(8));
        let started = std::time::Instant::now();
        let handles: Vec<_> = (0..8)
            .map(|_| {
                let budget = Arc::clone(&budget);
                let barrier = Arc::clone(&barrier);
                std::thread::spawn(move || {
                    barrier.wait();
                    for _ in 0..100 {
                        assert!(budget.probe_now());
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
        let took = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        // At most one probe per interval among all the threads: the 800
        // checks usually take far less than one interval (one probe; allow a
        // second for a boundary and a coarse clock). On a loaded machine the
        // threads can be descheduled for several intervals; each interval
        // they span may then probe once, but never once per thread or check
        // (8 or 800 without the shared timestamp).
        let n = calls.load(Ordering::Relaxed);
        let allowed = took / PROBE_INTERVAL_NANOS + 2;
        assert!(
            n >= 1 && n as u64 <= allowed,
            "{n} probes in {took} ns (at most {allowed})"
        );
    }

    #[tokio::test]
    async fn settle_keeps_only_the_output_charged() {
        let budget = Arc::new(QueryMemoryBudget::new(usize::MAX));
        with_query_memory(Some(Arc::clone(&budget)), async {
            let base = frame_base().unwrap();
            assert_eq!(base, 0);
            // A child leaves 1000 rows charged.
            let child: Vec<Row> = (0..1000).map(int_row).collect();
            settle(base, &child, OutputKind::Additive).unwrap();
            let child_bytes = frame_base().unwrap();
            assert_eq!(child_bytes, estimate_row_vec_bytes(&child));
            // A parent that keeps 10 rows: peak includes the child, the
            // child is released afterwards.
            let out: Vec<Row> = (0..10).map(int_row).collect();
            settle(base, &out, OutputKind::Replaced).unwrap();
            assert_eq!(frame_base().unwrap(), estimate_row_vec_bytes(&out));
            assert!(budget.peak_bytes() >= child_bytes);
            // A per-outer-row subquery's output is released by `restore`.
            let mark = frame_base();
            settle(mark.unwrap(), &child, OutputKind::Additive).unwrap();
            assert!(frame_base().unwrap() > mark.unwrap());
            restore(mark);
            assert_eq!(frame_base(), mark);
            // Moved output carries the inputs' charge over unchanged.
            let before = frame_base().unwrap();
            settle(0, &child, OutputKind::Moved).unwrap();
            assert_eq!(frame_base().unwrap(), before);
        })
        .await;
    }

    #[tokio::test]
    async fn meter_fails_mid_growth() {
        let budget = Arc::new(QueryMemoryBudget::new(2 * METER_FLUSH_BYTES));
        let err = with_query_memory(Some(budget), async {
            let mut meter = GrowthMeter::new();
            let mut out = Vec::new();
            for i in 0..1_000_000 {
                out.push(int_row(i));
                if out.len() % 64 == 0 {
                    meter.observe(&out)?;
                }
            }
            Ok::<_, ExecError>(out.len())
        })
        .await
        .unwrap_err();
        match err {
            ExecError::MemoryLimit(e) => assert_eq!(e.scope, QueryMemoryScope::Query),
            other => panic!("unexpected {other:?}"),
        }
    }

    // ─── 3.8: node values charged once ───

    fn big_node(text_len: usize) -> Arc<NodeValue> {
        Arc::new(NodeValue::new(
            namidb_core::id::NodeId::new(),
            ["Doc".to_string()]
                .into_iter()
                .collect::<std::collections::BTreeSet<_>>()
                .into(),
            [
                (
                    "text".to_string(),
                    RuntimeValue::String("x".repeat(text_len)),
                ),
                ("n".to_string(), RuntimeValue::Integer(1)),
            ]
            .into_iter()
            .collect(),
        ))
    }

    fn holder_rows(node: &Arc<NodeValue>, n: i64) -> Vec<Row> {
        (0..n)
            .map(|i| {
                Row::new()
                    .with("h", RuntimeValue::Node(Arc::clone(node)))
                    .with("i", RuntimeValue::Integer(i))
            })
            .collect()
    }

    /// (a) n rows sharing one node are charged the node once plus each
    /// row's own bytes; the per-holder estimate (the HTTP body's) still
    /// counts the node for every row.
    #[tokio::test]
    async fn rows_sharing_a_node_charge_it_once() {
        let budget = Arc::new(QueryMemoryBudget::new(usize::MAX));
        with_query_memory(Some(Arc::clone(&budget)), async {
            let node = big_node(1 << 20);
            assert!(node.heap.charged_once());
            let rows = holder_rows(&node, 10_000);
            let per_row = {
                // The same rows with an integer in place of the node.
                let plain: Vec<Row> = (0..10_000)
                    .map(|i| {
                        Row::new()
                            .with("h", RuntimeValue::Integer(0))
                            .with("i", RuntimeValue::Integer(i))
                    })
                    .collect();
                estimate_row_vec_bytes(&plain)
            };
            let rows_bytes = estimate_row_vec_bytes(&rows);
            assert_eq!(rows_bytes, per_row, "a charged node counts as a reference");
            let node_bytes = node_heap(&node);
            assert!(node_bytes > 1 << 20);
            assert_eq!(budget.node_bytes(), node_bytes, "charged once");
            let total = rows_bytes + budget.node_bytes();
            let expected = node_bytes + per_row;
            assert!(
                total.abs_diff(expected) * 20 <= expected,
                "{total} vs {expected}"
            );
            assert!(
                total < 20 << 20,
                "10,000 holders of a 1 MiB node: {total} B"
            );
            // The HTTP body copies the node for every row.
            let json = estimate_row_vec_bytes_per_holder(&rows);
            assert!(json >= 10_000 * node_bytes, "{json}");
            assert_eq!(
                budget.node_bytes(),
                node_bytes,
                "sizing again charges nothing"
            );
            // Dropping the last holder credits the node.
            drop(rows);
            assert_eq!(budget.node_bytes(), node_bytes, "`node` still holds it");
            drop(node);
            assert_eq!(budget.node_bytes(), 0);
        })
        .await;
    }

    /// (b) rows of distinct nodes are charged what 3.7 charged them: the
    /// rows' part plus the ledger equals the per-holder estimate, and equals
    /// the estimate with `NAMIDB_NODE_CHARGE=holder`.
    #[tokio::test]
    async fn distinct_nodes_cost_what_they_cost_per_holder() {
        let once = Arc::new(QueryMemoryBudget::new(usize::MAX));
        let (charged, per_holder) = with_query_memory(Some(Arc::clone(&once)), async {
            let rows = sample_rows();
            let bytes = estimate_row_vec_bytes(&rows);
            (bytes, estimate_row_vec_bytes_per_holder(&rows))
        })
        .await;
        set_node_charge_once_for_tests(Some(false));
        let holder = Arc::new(QueryMemoryBudget::new(usize::MAX));
        let legacy = with_query_memory(Some(Arc::clone(&holder)), async {
            let rows = sample_rows();
            assert!(rows
                .iter()
                .all(|row| row.bindings.iter().all(|(_, v)| match v {
                    RuntimeValue::Node(n) => !n.heap.charged_once(),
                    _ => true,
                })));
            let bytes = estimate_row_vec_bytes(&rows);
            assert_eq!(holder.node_bytes(), 0);
            assert_eq!(bytes, estimate_row_vec_bytes_per_holder(&rows));
            bytes
        })
        .await;
        set_node_charge_once_for_tests(None);
        assert_eq!(legacy, per_holder, "the per-holder estimate is the 3.7 one");
        // sample_rows shares one node across its 40 rows: the once rule
        // charges it once, the 39 other holders count a reference.
        assert!(charged < per_holder);
        assert_eq!(once.node_bytes(), 0, "the rows were dropped");
    }

    /// (c) a growth meter observing in strides charges a shared node once,
    /// and its tally equals the boundary's estimate of the same rows.
    #[tokio::test]
    async fn meter_strides_charge_a_shared_node_once() {
        let budget = Arc::new(QueryMemoryBudget::new(usize::MAX));
        with_query_memory(Some(Arc::clone(&budget)), async {
            let node = big_node(4096);
            let mut rows = Vec::new();
            let mut meter = GrowthMeter::new();
            for i in 0..1000 {
                rows.push(
                    Row::new()
                        .with("h", RuntimeValue::Node(Arc::clone(&node)))
                        .with("i", RuntimeValue::Integer(i)),
                );
                if rows.len() % 64 == 0 {
                    meter.observe(&rows).unwrap();
                }
            }
            meter.finish(&rows).unwrap();
            assert_eq!(budget.node_bytes(), node_heap(&node));
            let tally = meter.tally(&rows).unwrap();
            assert_eq!(tally.vec_bytes(), estimate_row_vec_bytes(&rows));
            assert!(meter.bytes() < 1000 * node_heap(&node));
        })
        .await;
    }

    /// Copies are new allocations: a copy is charged again, an in-place
    /// change is charged or credited by the difference, and every drop
    /// credits what the node charged, so the ledger returns to zero.
    #[tokio::test]
    async fn copies_and_changes_keep_the_ledger_balanced() {
        let budget = Arc::new(QueryMemoryBudget::new(usize::MAX));
        with_query_memory(Some(Arc::clone(&budget)), async {
            let node = big_node(1000);
            let value = RuntimeValue::Node(Arc::clone(&node));
            assert_eq!(estimate_value_bytes(&value), 0);
            let one = budget.node_bytes();
            assert_eq!(one, node_heap(&node));
            // A deep copy (`Arc::new((**n).clone())`).
            let copy = RuntimeValue::Node(Arc::new((*node).clone()));
            assert_eq!(estimate_value_bytes(&copy), 0);
            assert_eq!(budget.node_bytes(), 2 * one);
            // Copy on write of a shared node, then a change in place.
            let mut shared = Arc::clone(&node);
            Arc::make_mut(&mut shared)
                .properties_mut()
                .insert("bio".into(), RuntimeValue::String("b".repeat(5000)));
            let grown = RuntimeValue::Node(Arc::clone(&shared));
            assert_eq!(estimate_value_bytes(&grown), 0);
            assert_eq!(budget.node_bytes(), 2 * one + node_heap(&shared));
            let mut changed = shared;
            drop(grown);
            Arc::get_mut(&mut changed)
                .expect("sole holder")
                .properties_mut()
                .insert("more".into(), RuntimeValue::String("m".repeat(3000)));
            let after_change = node_heap(&changed);
            let _ = estimate_value_bytes(&RuntimeValue::Node(Arc::clone(&changed)));
            assert_eq!(
                budget.node_bytes(),
                2 * one + after_change,
                "an in-place change charges the difference"
            );
            drop((value, copy, node, changed));
            assert_eq!(budget.node_bytes(), 0);
        })
        .await;
    }

    /// Threads sizing one shared node at the same moment never under-count
    /// it: the ledger holds at least the node's bytes while it lives, at
    /// most one charge per thread (the race of the plain load and store in
    /// `charge_node`), and never goes negative after the node drops.
    #[test]
    fn a_shared_node_sized_by_threads_at_once_is_never_under_counted() {
        const THREADS: usize = 8;
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let budget = Arc::new(QueryMemoryBudget::new(usize::MAX));
        let node = runtime.block_on(with_query_memory(Some(Arc::clone(&budget)), async {
            big_node(2_000)
        }));
        let bytes = node_heap(&node);
        let barrier = Arc::new(std::sync::Barrier::new(THREADS));
        let workers: Vec<_> = (0..THREADS)
            .map(|_| {
                let (node, barrier) = (Arc::clone(&node), Arc::clone(&barrier));
                std::thread::spawn(move || {
                    barrier.wait();
                    let _ = estimate_value_bytes(&RuntimeValue::Node(node));
                    // The thread's delta reaches the ledger when it exits.
                })
            })
            .collect();
        for worker in workers {
            worker.join().unwrap();
        }
        let held = budget.node_bytes();
        assert!(held >= bytes, "under-counted: {held} < {bytes}");
        assert!(
            held <= THREADS * bytes,
            "more than one charge per thread: {held}"
        );
        assert_eq!(node.heap.charged_bytes(), bytes);
        drop(node);
        let left = budget.node_bytes();
        assert_eq!(left, held - bytes, "the node credits its one charge");
    }

    /// A node changed in place to a smaller value and then sized by threads
    /// at once is never under-counted either: once the threads are done the
    /// ledger holds at least the node's new size (each racing thread that
    /// read the old charge would otherwise credit the shrink again).
    #[test]
    fn a_shrunk_shared_node_sized_by_threads_at_once_is_never_under_counted() {
        const THREADS: usize = 8;
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let mut under = Vec::new();
        for round in 0..300 {
            let budget = Arc::new(QueryMemoryBudget::new(usize::MAX));
            let mut node = runtime.block_on(with_query_memory(Some(Arc::clone(&budget)), async {
                big_node(200_000)
            }));
            let _ = estimate_value_bytes(&RuntimeValue::Node(Arc::clone(&node)));
            flush_thread_node_charges();
            // Changed in place through its only reference, to a small value.
            *Arc::get_mut(&mut node)
                .expect("the only reference")
                .properties_mut()
                .get_mut("text")
                .expect("a text property") = RuntimeValue::String("x".to_string());
            let bytes = node_heap(&node);
            let barrier = Arc::new(std::sync::Barrier::new(THREADS));
            let workers: Vec<_> = (0..THREADS)
                .map(|_| {
                    let (node, barrier) = (Arc::clone(&node), Arc::clone(&barrier));
                    std::thread::spawn(move || {
                        barrier.wait();
                        let _ = estimate_value_bytes(&RuntimeValue::Node(node));
                    })
                })
                .collect();
            for worker in workers {
                worker.join().unwrap();
            }
            let held = budget.node_bytes();
            if held < bytes {
                under.push((round, held, bytes));
            }
            drop(node);
        }
        assert!(
            under.is_empty(),
            "under-counted (round, ledger, node bytes): {under:?}"
        );
    }

    /// The ledger counts on every check: a statement's node values alone can
    /// exceed its budget, and a node built outside any statement is charged
    /// to every holder (no ledger).
    #[tokio::test]
    async fn the_ledger_counts_against_the_budget() {
        let budget = Arc::new(QueryMemoryBudget::new(4 << 20));
        let err = with_query_memory(Some(Arc::clone(&budget)), async {
            let nodes: Vec<_> = (0..8).map(|_| big_node(1 << 20)).collect();
            let rows: Vec<Row> = nodes.iter().flat_map(|n| holder_rows(n, 2)).collect();
            let mut meter = GrowthMeter::new();
            let result = meter.finish(&rows);
            assert!(budget.node_bytes() > 4 << 20);
            result
        })
        .await
        .unwrap_err();
        match err {
            ExecError::MemoryLimit(e) => {
                assert_eq!(e.scope, QueryMemoryScope::Query);
                assert!(e.required_bytes > 4 << 20);
            }
            other => panic!("unexpected {other:?}"),
        }
        assert_eq!(budget.node_bytes(), 0);
        assert!(budget.exceeded().is_some(), "the refusal is recorded");
        let outside = big_node(100);
        assert!(!outside.heap.charged_once());
        let rows = holder_rows(&outside, 3);
        assert_eq!(
            estimate_row_vec_bytes(&rows),
            estimate_row_vec_bytes_per_holder(&rows)
        );
    }

    thread_local! {
        /// Shared-counter updates of node ledgers made by this thread
        /// ([`flush_node_ledger`] calls).
        pub(super) static NODE_LEDGER_FLUSHES: std::cell::Cell<u64> =
            const { std::cell::Cell::new(0) };
    }

    fn node_ledger_flushes() -> u64 {
        NODE_LEDGER_FLUSHES.with(std::cell::Cell::get)
    }

    /// A small node, like an LDBC person: a label and a few short
    /// properties.
    fn small_node(i: i64) -> Arc<NodeValue> {
        Arc::new(NodeValue::new(
            namidb_core::id::NodeId::new(),
            ["Person".to_string()]
                .into_iter()
                .collect::<std::collections::BTreeSet<_>>()
                .into(),
            [
                ("firstName".to_string(), RuntimeValue::String("Jan".into())),
                (
                    "lastName".to_string(),
                    RuntimeValue::String("Zakrzewski".into()),
                ),
                ("id".to_string(), RuntimeValue::Integer(i)),
            ]
            .into_iter()
            .collect(),
        ))
    }

    /// The cost per node of the charge-once rule is gone: building, sizing
    /// and dropping 100,000 nodes under a budget touches the ledger's
    /// shared counter about once per `NODE_LEDGER_FLUSH_BYTES` of charges
    /// and of credits, not twice per node (the first 3.8 ledger made
    /// 200,000 shared adds here, plus 200,000 reference-count updates of
    /// the ledger's `Arc`, which a node no longer holds). The read on the
    /// working thread stays exact.
    #[tokio::test(flavor = "current_thread")]
    async fn node_charges_reach_the_shared_counter_once_per_threshold() {
        // A ticket in place of an `Arc`: a node is no bigger than before.
        assert_eq!(
            std::mem::size_of::<Option<NodeLedgerTicket>>(),
            std::mem::size_of::<u64>()
        );
        let budget = Arc::new(QueryMemoryBudget::new(usize::MAX));
        let (flushes, charged) = with_query_memory(Some(Arc::clone(&budget)), async {
            let before = node_ledger_flushes();
            let mut charged = 0usize;
            let mut nodes = Vec::with_capacity(100_000);
            for i in 0..100_000 {
                let node = small_node(i);
                assert!(node.heap.charged_once());
                // Sizing it charges it once (a reference in the row).
                let value = RuntimeValue::Node(Arc::clone(&node));
                let _ = estimate_value_bytes(&value);
                charged += node_heap(&node);
                nodes.push(node);
            }
            assert_eq!(budget.node_bytes(), charged, "exact on this thread");
            drop(nodes);
            assert_eq!(budget.node_bytes(), 0, "every credit landed");
            (node_ledger_flushes() - before, charged)
        })
        .await;
        let threshold = NODE_LEDGER_FLUSH_BYTES as u64;
        let bound = 2 * (charged as u64 / threshold + 2);
        assert!(
            flushes <= bound,
            "{flushes} shared updates for 100,000 nodes ({charged} B): at most {bound}"
        );
        assert!(
            charged > 100_000 * 100,
            "the nodes are not empty: {charged}"
        );
    }

    /// The accuracy bound: a ledger read on one thread misses at most
    /// `NODE_LEDGER_FLUSH_BYTES` (strictly less) per other thread that
    /// charged it, whatever the charges' sizes; once the threads flush (as
    /// every thread does when it exits) the read is exact again, and when
    /// they credit everything it is zero.
    #[test]
    fn a_ledger_read_misses_less_than_one_threshold_per_other_thread() {
        const THREADS: usize = 8;
        let ledger = Arc::new(NodeLedger::default());
        let ticket = ledger.ticket().expect("a slot");
        let charged = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let charged_barrier = Arc::new(std::sync::Barrier::new(THREADS + 1));
        let read_barrier = Arc::new(std::sync::Barrier::new(THREADS + 1));
        let workers: Vec<_> = (0..THREADS)
            .map(|t| {
                let (charged, charged_barrier, read_barrier) = (
                    Arc::clone(&charged),
                    Arc::clone(&charged_barrier),
                    Arc::clone(&read_barrier),
                );
                std::thread::spawn(move || {
                    // Sizes from 1 B to 70 KiB (some above the threshold).
                    let sizes: Vec<isize> = (0..5_000)
                        .map(|i| ((i * 7_919 + t * 104_729) % 71_680 + 1) as isize)
                        .collect();
                    for &size in &sizes {
                        adjust_node_ledger(ticket, size);
                    }
                    charged.fetch_add(
                        sizes.iter().map(|s| *s as usize).sum::<usize>(),
                        Ordering::SeqCst,
                    );
                    charged_barrier.wait();
                    read_barrier.wait();
                    for &size in &sizes {
                        adjust_node_ledger(ticket, -size);
                    }
                    if t % 2 == 0 {
                        flush_thread_node_charges();
                    }
                    // Odd threads leave it to their exit.
                })
            })
            .collect();
        charged_barrier.wait();
        let truth = charged.load(Ordering::SeqCst);
        let read = ledger.bytes();
        assert!(read <= truth, "unflushed charges are missing, never extra");
        assert!(
            truth - read < THREADS * NODE_LEDGER_FLUSH_BYTES,
            "read {read} of {truth}: off by {} with {THREADS} threads",
            truth - read
        );
        read_barrier.wait();
        for worker in workers {
            worker.join().unwrap();
        }
        assert_eq!(ledger.bytes(), 0, "every thread flushed its credits");
    }

    /// A charge or credit that arrives after its statement ended (a node
    /// that outlived its budget) is dropped: it never reaches the next
    /// statement that holds the same slot.
    #[test]
    fn a_late_credit_never_reaches_the_slots_next_statement() {
        let ledger = NodeLedger::default();
        let ticket = ledger.ticket().expect("a slot");
        assert!(!adjust_node_ledger(ticket, 5_000));
        assert_eq!(ledger.bytes(), 5_000);
        drop(ledger);
        // The slot's next statement (free slots are reused oldest first;
        // other tests may hold it for a while).
        let mut others = Vec::new();
        let next = loop {
            let candidate = NodeLedger::default();
            match candidate.ticket() {
                Some(t) if t.index() == ticket.index() => break candidate,
                _ => others.push(candidate),
            }
            assert!(others.len() < 100_000, "the slot came back");
        };
        drop(others);
        let next_ticket = next.ticket().expect("a slot");
        assert_ne!(next_ticket.generation(), ticket.generation());
        assert_eq!(next.bytes(), 0, "a reused slot starts at zero");
        // Late credits and charges for the ended statement, through this
        // thread's delta and directly.
        adjust_node_ledger(ticket, -5_000);
        adjust_node_ledger(ticket, 1 << 20);
        flush_thread_node_charges();
        assert!(!flush_node_ledger(ticket, -(1 << 20)));
        assert!(!flush_node_ledger(ticket, 1 << 20));
        assert_eq!(next.bytes(), 0, "nothing of the ended statement arrived");
        adjust_node_ledger(next_ticket, 300);
        assert_eq!(next.bytes(), 300);
        adjust_node_ledger(next_ticket, 1 << 20);
        assert_eq!(next.bytes(), (1 << 20) + 300);
    }

    /// Small nodes still trip the budget: 4,000 nodes of about 4 KiB under
    /// a 4 MiB budget are refused once their charges pass the limit, within
    /// one flush threshold.
    #[tokio::test(flavor = "current_thread")]
    async fn small_node_charges_still_trip_the_budget() {
        const LIMIT: usize = 4 << 20;
        let budget = Arc::new(QueryMemoryBudget::new(LIMIT));
        with_query_memory(Some(Arc::clone(&budget)), async {
            let mut nodes = Vec::new();
            for _ in 0..4_000 {
                let node = big_node(4_000);
                let _ = estimate_value_bytes(&RuntimeValue::Node(Arc::clone(&node)));
                nodes.push(node);
                if budget.exceeded().is_some() {
                    break;
                }
            }
            let exceeded = budget.exceeded().expect("refused");
            assert_eq!(exceeded.scope, QueryMemoryScope::Query);
            let held: usize = nodes.iter().map(|n| node_heap(n)).sum();
            assert!(held > LIMIT, "refused only past the limit: {held}");
            assert!(
                held <= LIMIT + METER_FLUSH_BYTES + NODE_LEDGER_FLUSH_BYTES,
                "refused within one check step past the limit: {held}"
            );
        })
        .await;
        assert_eq!(budget.node_bytes(), 0);
    }

    /// Not a speed claim: the time per node of building, sizing and dropping
    /// a node under a budget, charged once and per holder, printed for a
    /// quiet machine (`cargo test -p namidb-query --lib --release
    /// node_ledger_cost_per_node -- --ignored --nocapture`).
    #[test]
    #[ignore = "timing report for a quiet machine"]
    fn node_ledger_cost_per_node() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        for once in [true, false, true, false] {
            set_node_charge_once_for_tests(Some(once));
            let budget = Arc::new(QueryMemoryBudget::new(usize::MAX));
            let started = Instant::now();
            runtime.block_on(with_query_memory(Some(Arc::clone(&budget)), async {
                for round in 0..20 {
                    let nodes: Vec<_> = (0..50_000).map(|i| small_node(i + round)).collect();
                    for node in &nodes {
                        let _ = estimate_value_bytes(&RuntimeValue::Node(Arc::clone(node)));
                    }
                }
            }));
            let per_node = started.elapsed().as_nanos() as f64 / 1_000_000.0;
            println!(
                "node charge {}: {per_node:.1} ns per node (build, size, drop)",
                if once { "once" } else { "holder" }
            );
        }
        set_node_charge_once_for_tests(None);
    }

    /// The cross product's up-front check is the estimate of the rows it
    /// builds (one map per output row), not twice that.
    #[test]
    fn the_cross_product_check_matches_the_rows_it_builds() {
        let left = sample_rows();
        let right: Vec<Row> = (0..30).map(int_row).collect();
        let checked = estimate_cross_product_bytes(&left, &right);
        let out = crate::exec::walker::cross_product(left.clone(), right.clone()).unwrap();
        let built =
            estimate_rows_heap(&out).saturating_add(alloc(out.len() * std::mem::size_of::<Row>()));
        assert!(
            checked >= built,
            "checked {checked} below the rows' {built}"
        );
        assert!(
            checked <= built + built / 10,
            "checked {checked} far above the rows' {built}"
        );
        let old = estimate_row_vec_bytes(&left) * right.len()
            + estimate_row_vec_bytes(&right) * left.len();
        assert!(checked < old);
    }

    #[test]
    fn without_a_budget_everything_is_free() {
        assert!(!memory_scoped());
        assert!(frame_base().is_none());
        check_transient(usize::MAX).unwrap();
        let mut meter = GrowthMeter::new();
        meter.add(usize::MAX).unwrap();
        settle(0, &vec![int_row(1)], OutputKind::Additive).unwrap();
        restore(Some(0));
    }

    // ─── node ledger under threads, cancellation and panics ───

    type LedgerStatement = std::pin::Pin<Box<dyn Future<Output = ()> + Send>>;

    /// Returns `Pending` once (and asks to be polled again), so the
    /// statement's next step runs on whichever thread picks it up next.
    struct YieldOnce(bool);

    impl Future for YieldOnce {
        type Output = ();
        fn poll(
            mut self: std::pin::Pin<&mut Self>,
            cx: &mut std::task::Context<'_>,
        ) -> std::task::Poll<()> {
            if self.0 {
                std::task::Poll::Ready(())
            } else {
                self.0 = true;
                cx.waker().wake_by_ref();
                std::task::Poll::Pending
            }
        }
    }

    /// What happens to a statement on the small executor below.
    #[derive(Clone, Copy)]
    enum Ending {
        /// Runs to its end.
        Completes,
        /// Dropped half-way, between two polls (a cancelled request, a
        /// stream its client stopped pulling).
        DroppedAfter(usize),
        /// Panics in a poll; the executor catches it and drops the
        /// statement.
        Panics,
    }

    /// A tiny work-stealing executor: `threads` OS threads take statements
    /// from one queue and poll each once before putting it back, so every
    /// statement moves between threads at every step (as a tokio task can
    /// at every await). `between` runs on a worker between two polls,
    /// outside any statement. Returns when every statement ended and every
    /// worker thread has exited (their thread-local deltas flushed).
    fn run_ledger_statements(
        threads: usize,
        statements: Vec<(Ending, LedgerStatement)>,
        between: Arc<dyn Fn(usize) + Send + Sync>,
        ended: Arc<AtomicUsize>,
    ) -> (usize, usize, usize) {
        let total = statements.len();
        let queue = Arc::new(Mutex::new(
            statements
                .into_iter()
                .map(|(ending, statement)| (ending, 0usize, statement))
                .collect::<std::collections::VecDeque<_>>(),
        ));
        let tally = Arc::new(Mutex::new((0usize, 0usize, 0usize)));
        let workers: Vec<_> = (0..threads)
            .map(|t| {
                let (queue, tally, between, ended) = (
                    Arc::clone(&queue),
                    Arc::clone(&tally),
                    Arc::clone(&between),
                    Arc::clone(&ended),
                );
                std::thread::spawn(move || {
                    let mut turn = 0usize;
                    loop {
                        let next = queue.lock().unwrap().pop_front();
                        let Some((ending, polls, mut statement)) = next else {
                            if ended.load(Ordering::SeqCst) >= total {
                                break;
                            }
                            // Another thread is polling the last ones.
                            std::thread::yield_now();
                            continue;
                        };
                        turn += 1;
                        between(t * 1_000_003 + turn);
                        if let Ending::DroppedAfter(n) = ending {
                            if polls >= n {
                                drop(statement);
                                tally.lock().unwrap().1 += 1;
                                ended.fetch_add(1, Ordering::SeqCst);
                                continue;
                            }
                        }
                        let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
                        let polled = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            statement.as_mut().poll(&mut cx)
                        }));
                        match polled {
                            Ok(std::task::Poll::Ready(())) => {
                                drop(statement);
                                tally.lock().unwrap().0 += 1;
                                ended.fetch_add(1, Ordering::SeqCst);
                            }
                            Ok(std::task::Poll::Pending) => {
                                queue
                                    .lock()
                                    .unwrap()
                                    .push_back((ending, polls + 1, statement))
                            }
                            Err(_) => {
                                drop(statement);
                                tally.lock().unwrap().2 += 1;
                                ended.fetch_add(1, Ordering::SeqCst);
                            }
                        }
                    }
                })
            })
            .collect();
        for worker in workers {
            worker.join().unwrap();
        }
        let tally = *tally.lock().unwrap();
        tally
    }

    /// A node of `i`'s size class: mostly small, every 97th above the
    /// flush threshold (it reaches the shared counter on its own).
    fn ledger_test_node(i: usize) -> Arc<NodeValue> {
        if i.is_multiple_of(97) {
            big_node(NODE_LEDGER_FLUSH_BYTES + 6_000)
        } else if i.is_multiple_of(7) {
            big_node(3_000 + i % 1_000)
        } else {
            small_node(i as i64)
        }
    }

    /// The ledger of a statement that runs beside thousands of others stays
    /// exact: 2,400 statements move between 8 threads at every step, a
    /// third complete, a third are dropped half-way, a third panic, their
    /// slots are reused, and nodes of theirs outlive them (dropped later,
    /// from other threads, some after being copied outside any statement).
    /// Four long statements keep their ledgers through all of it: once the
    /// threads have exited, each reads exactly what its live nodes charged,
    /// and zero once those are dropped; the shared pool is whole again.
    #[test]
    fn long_statements_keep_exact_ledgers_beside_cancelled_and_panicking_ones() {
        const THREADS: usize = 8;
        const OTHERS: usize = 2_400;
        let pool = Arc::new(QueryMemoryPool::new(64 << 30));
        let graveyard: Arc<Mutex<Vec<Arc<NodeValue>>>> = Arc::new(Mutex::new(Vec::new()));
        let ended = Arc::new(AtomicUsize::new(0));
        let mut statements: Vec<(Ending, LedgerStatement)> = Vec::new();
        let mut long = Vec::new();
        for l in 0..4usize {
            let budget = Arc::new(QueryMemoryBudget::new(usize::MAX).with_pool(Arc::clone(&pool)));
            let held: Arc<Mutex<Vec<Arc<NodeValue>>>> = Arc::new(Mutex::new(Vec::new()));
            long.push((Arc::clone(&budget), Arc::clone(&held)));
            let (graveyard, ended) = (Arc::clone(&graveyard), Arc::clone(&ended));
            statements.push((
                Ending::Completes,
                Box::pin(with_query_memory(Some(budget), async move {
                    let mut step = l;
                    while ended.load(Ordering::SeqCst) < OTHERS {
                        step += 1;
                        let node = ledger_test_node(step);
                        let _ = estimate_value_bytes(&RuntimeValue::Node(Arc::clone(&node)));
                        if step.is_multiple_of(5) {
                            graveyard.lock().unwrap().push(Arc::clone(&node));
                        }
                        if step.is_multiple_of(11) {
                            // A copy made in the statement charges it too.
                            let copy = Arc::new((*node).clone());
                            let _ = estimate_value_bytes(&RuntimeValue::Node(Arc::clone(&copy)));
                            held.lock().unwrap().push(copy);
                        }
                        let gone = {
                            let mut held = held.lock().unwrap();
                            held.push(node);
                            step.is_multiple_of(3).then(|| {
                                let at = step % held.len();
                                held.swap_remove(at)
                            })
                        };
                        drop(gone);
                        YieldOnce(false).await;
                    }
                })),
            ));
        }
        for s in 0..OTHERS {
            let ending = match s % 3 {
                0 => Ending::Completes,
                1 => Ending::DroppedAfter(5 + s % 23),
                _ => Ending::Panics,
            };
            let budget = Arc::new(QueryMemoryBudget::new(usize::MAX).with_pool(Arc::clone(&pool)));
            let graveyard = Arc::clone(&graveyard);
            statements.push((
                ending,
                Box::pin(with_query_memory(Some(budget), async move {
                    let mut held = Vec::new();
                    for step in 0..(10 + s % 31) {
                        let node = ledger_test_node(s * 131 + step);
                        let _ = estimate_value_bytes(&RuntimeValue::Node(Arc::clone(&node)));
                        if step.is_multiple_of(4) {
                            graveyard.lock().unwrap().push(Arc::clone(&node));
                        }
                        held.push(node);
                        if step.is_multiple_of(3) {
                            held.swap_remove(0);
                        }
                        if matches!(ending, Ending::Panics) && step == 3 + s % 7 {
                            panic!("planned panic in statement {s}");
                        }
                        YieldOnce(false).await;
                    }
                })),
            ));
        }
        // Interleave the long statements with the others.
        statements.swap(1, 40);
        statements.swap(2, 80);
        statements.swap(3, 120);
        let between: Arc<dyn Fn(usize) + Send + Sync> = {
            let graveyard = Arc::clone(&graveyard);
            Arc::new(move |turn: usize| {
                if !turn.is_multiple_of(13) {
                    return;
                }
                let dead: Vec<_> = std::mem::take(&mut *graveyard.lock().unwrap());
                for (i, node) in dead.into_iter().enumerate() {
                    if i.is_multiple_of(9) {
                        // A copy made outside any statement charges the
                        // original's ledger, and dropping it credits it.
                        let copy = Arc::new((*node).clone());
                        let _ = estimate_value_bytes(&RuntimeValue::Node(Arc::clone(&copy)));
                    }
                }
            })
        };
        let previous_hook = std::panic::take_hook();
        std::panic::set_hook(Box::new(|_| {}));
        let (completed, dropped, panicked) = run_ledger_statements(
            THREADS,
            statements,
            Arc::clone(&between),
            Arc::clone(&ended),
        );
        std::panic::set_hook(previous_hook);
        assert_eq!(panicked, OTHERS / 3);
        assert!(dropped > OTHERS / 6, "{dropped} dropped half-way");
        assert_eq!(completed + dropped, 4 + 2 * OTHERS / 3);
        // What is left in the graveyard goes now, on this thread.
        graveyard.lock().unwrap().clear();
        flush_thread_node_charges();
        let mut reserved_by_long = 0;
        for (budget, held) in &long {
            let held = held.lock().unwrap();
            let truth: usize = held.iter().map(|node| node.heap.charged_bytes()).sum();
            let recomputed: usize = held.iter().map(|node| node_heap(node)).sum();
            assert_eq!(truth, recomputed, "every live node charged its size");
            assert!(truth > 0);
            assert_eq!(
                budget.node_bytes(),
                truth,
                "a long statement's ledger is what its live nodes charged"
            );
            reserved_by_long += budget.pool_held.load(Ordering::SeqCst);
        }
        assert_eq!(
            pool.reserved_bytes(),
            reserved_by_long,
            "every ended statement returned its reservation"
        );
        for (budget, held) in &long {
            held.lock().unwrap().clear();
            flush_thread_node_charges();
            assert_eq!(budget.node_bytes(), 0, "every credit landed once");
        }
        drop(long);
        assert_eq!(pool.reserved_bytes(), 0);
    }

    /// The budget still stops a statement whose small nodes are charged on
    /// many threads: what the other threads have not flushed yet is bounded
    /// by one flush threshold each.
    #[test]
    fn node_charges_spread_over_threads_still_trip_the_budget() {
        const THREADS: usize = 8;
        const LIMIT: usize = 4 << 20;
        let budget = Arc::new(QueryMemoryBudget::new(LIMIT));
        let held: Arc<Mutex<Vec<Arc<NodeValue>>>> = Arc::new(Mutex::new(Vec::new()));
        let statement: LedgerStatement = {
            let (budget, held) = (Arc::clone(&budget), Arc::clone(&held));
            Box::pin(with_query_memory(Some(Arc::clone(&budget)), async move {
                for _ in 0..20_000 {
                    let node = big_node(4_000);
                    let _ = estimate_value_bytes(&RuntimeValue::Node(Arc::clone(&node)));
                    held.lock().unwrap().push(node);
                    if budget.exceeded().is_some() {
                        return;
                    }
                    YieldOnce(false).await;
                }
            }))
        };
        // The one statement visits the threads in turn: a single-entry
        // queue keeps it moving from thread to thread.
        let (completed, _, _) = run_ledger_statements(
            THREADS,
            vec![(Ending::Completes, statement)],
            Arc::new(|_| std::thread::yield_now()),
            Arc::new(AtomicUsize::new(0)),
        );
        assert_eq!(completed, 1);
        let exceeded = budget.exceeded().expect("refused");
        assert_eq!(exceeded.scope, QueryMemoryScope::Query);
        let held_bytes: usize = held.lock().unwrap().iter().map(|n| node_heap(n)).sum();
        assert!(
            held_bytes > LIMIT,
            "refused only past the limit: {held_bytes}"
        );
        assert!(
            held_bytes <= LIMIT + METER_FLUSH_BYTES + THREADS * NODE_LEDGER_FLUSH_BYTES,
            "refused within one check step and one threshold per thread: {held_bytes}"
        );
        held.lock().unwrap().clear();
        flush_thread_node_charges();
        assert_eq!(budget.node_bytes(), 0);
    }

    /// The 24-bit generation of a ledger slot would wrap after 2^24
    /// statements on one slot (with one statement at a time, 2^24
    /// statements): a ticket of the first one would then be the ticket of
    /// the live one again, and a credit of a node that outlived its
    /// statement (or an idle thread's old delta) would land on an unrelated
    /// statement. A slot is retired instead when its generation would wrap,
    /// so no live statement ever holds an older statement's ticket.
    #[test]
    fn a_credit_older_than_the_generation_space_is_still_dropped() {
        let ledger = NodeLedger::default();
        let stale = ledger.ticket().expect("a slot");
        drop(ledger);
        // One statement at a time, a full generation space and then some.
        let total = (1u64 << LEDGER_GENERATION_BITS) + 2;
        let mut moved_on = false;
        for uses in 1..=total {
            let candidate = NodeLedger::default();
            let ticket = candidate.ticket().expect("a slot");
            assert!(
                ticket != stale,
                "slot {} back at generation {} after {uses} statements",
                stale.index(),
                stale.generation()
            );
            moved_on |= ticket.index() != stale.index();
        }
        assert!(moved_on, "the slot was never retired");
        // A late credit of the first statement lands on no live ledger.
        let live = NodeLedger::default();
        let live_ticket = live.ticket().expect("a slot");
        flush_node_ledger(live_ticket, 1 << 20);
        // (flush_node_ledger reports only positive steps, so the check is
        // the live ledger's bytes.)
        flush_node_ledger(stale, -(1 << 20));
        assert_eq!(live.bytes(), 1 << 20);
    }

    /// The same limit without the 2^24 statements: a slot one release away
    /// from wrapping is retired (kept off the free list), never handed to a
    /// later statement at the generation an ended statement of it held. The
    /// slot stays this test's own from acquire to release, so tests running
    /// beside it in one process (plain `cargo test`) can neither take it nor
    /// move its generation.
    #[test]
    fn a_slot_at_the_last_generation_is_retired() {
        let index = acquire_ledger_slot().expect("a slot").index();
        let slot = ledger_slot(index).expect("a published slot");
        // The slot as 2^24 - 1 releases leave it, held by a statement.
        slot.0
            .store(ledger_word(LEDGER_GENERATION_MASK, 0), Ordering::Release);
        let last = NodeLedgerTicket::new(index, LEDGER_GENERATION_MASK);
        flush_node_ledger(last, 4_096);
        assert_eq!(word_bytes(slot.0.load(Ordering::Acquire)), 4_096);
        release_ledger_slot(last);
        assert!(
            !LEDGER_FREE
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .contains(&index),
            "a slot whose generation wrapped went back on the free list"
        );
        let word = slot.0.load(Ordering::Acquire);
        assert_eq!((word_generation(word), word_bytes(word)), (0, 0));
        // A late charge of the ended statement is dropped.
        flush_node_ledger(last, 1 << 20);
        assert_eq!(word_bytes(slot.0.load(Ordering::Acquire)), 0);
    }

    /// The thread-local mirror node values read answers what the budget
    /// task-local answers: the innermost scope's ledger while its future is
    /// polled (across yields, and restored after a nested scope ends), no
    /// ledger outside every scope and on a task spawned without one, and
    /// the original's ledger for a copy made outside every scope.
    #[test]
    fn the_ledger_mirror_follows_the_budget_scope() {
        let task_local = || {
            BUDGET
                .try_with(|budget| budget.nodes.ticket())
                .ok()
                .flatten()
        };
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        runtime.block_on(async {
            assert_eq!(ambient_node_ledger(), None, "outside every scope");
            let outer = Arc::new(QueryMemoryBudget::new(usize::MAX));
            let inner = Arc::new(QueryMemoryBudget::new(usize::MAX));
            let (outer_ticket, inner_ticket) = (outer.nodes.ticket(), inner.nodes.ticket());
            assert!(outer_ticket.is_some() && inner_ticket.is_some());
            assert_ne!(outer_ticket, inner_ticket);
            with_query_memory(Some(Arc::clone(&outer)), async {
                assert_eq!(ambient_node_ledger(), outer_ticket);
                assert_eq!(ambient_node_ledger(), task_local());
                tokio::task::yield_now().await;
                assert_eq!(ambient_node_ledger(), outer_ticket, "after a yield");
                with_query_memory(Some(Arc::clone(&inner)), async {
                    assert_eq!(ambient_node_ledger(), inner_ticket);
                    tokio::task::yield_now().await;
                    assert_eq!(ambient_node_ledger(), inner_ticket);
                    assert_eq!(ambient_node_ledger(), task_local());
                    // A copy made inside a scope charges that scope.
                    assert_eq!(copy_node_ledger(outer_ticket), inner_ticket);
                })
                .await;
                assert_eq!(ambient_node_ledger(), outer_ticket, "restored");
                // A task spawned without a scope of its own has none.
                let spawned =
                    tokio::spawn(async { (ambient_node_ledger(), copy_node_ledger(None)) })
                        .await
                        .unwrap();
                assert_eq!(spawned, (None, None));
            })
            .await;
            assert_eq!(ambient_node_ledger(), None, "after the scope");
            // A copy made outside every scope keeps the original's ledger.
            assert_eq!(copy_node_ledger(outer_ticket), outer_ticket);
            // A node built in the scope carries the ledger: it charges it.
            let node =
                with_query_memory(Some(Arc::clone(&outer)), async { big_node(10_000) }).await;
            assert!(node.heap.charged_once());
            let _ = estimate_value_bytes(&RuntimeValue::Node(Arc::clone(&node)));
            assert!(outer.node_bytes() >= 10_000);
            drop(node);
            assert_eq!(outer.node_bytes(), 0);
        });
    }

    /// A poll that panics leaves the mirror as it found it: a statement
    /// that panicked does not leave its ledger for the next node values
    /// built on the thread.
    #[test]
    fn a_panicking_poll_restores_the_ledger_mirror() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let budget = Arc::new(QueryMemoryBudget::new(usize::MAX));
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            runtime.block_on(with_query_memory(Some(budget), async {
                assert!(ambient_node_ledger().is_some());
                panic!("statement panicked");
            }))
        }));
        assert!(caught.is_err());
        assert_eq!(ambient_node_ledger(), None);
        assert_eq!(LEDGER_MIRROR.with(std::cell::Cell::get), LEDGER_MIRROR_NONE);
    }
}

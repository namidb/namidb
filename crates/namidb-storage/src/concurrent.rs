//! 3.6 fmw: concurrent (optimistic) write statements.
//!
//! One engine process still owns a namespace and one [`WriterSession`]
//! still makes every byte durable. What changes is that an auto-commit
//! write statement no longer has to hold that session for its whole
//! execution:
//!
//! 1. Under the writer lock, briefly, [`WriterSession::fork_for_concurrent_write`]
//!    takes a *fork*: a private session over the same committed + staged
//!    state (persistent maps, cloned in O(1)) that can stage but never
//!    commit. The fork registers a [`ForkTicket`] in the namespace's
//!    [`ConcurrentLog`].
//! 2. Without the lock, the statement runs against the fork. The query
//!    layer records what its result depends on (point reads by id, by
//!    `(label, property, value)`, the adjacency of a node, an edge) through
//!    the `note_concurrent_*` methods; anything it cannot describe marks the
//!    fork *unsupported* and the statement is re-run the pessimistic way.
//! 3. [`WriterSession::into_concurrent_write_set`] turns the fork into a
//!    [`ConcurrentWriteSet`]: the staged operations plus the read set, to
//!    which every written key is added (a full-record upsert depends on the
//!    version it replaces; a deleted node on its adjacency; a created
//!    unique value on the value's absence).
//! 4. Under the writer lock again, [`WriterSession::apply_concurrent_write_set`]
//!    validates the read set against the footprint of every write staged
//!    since the fork and, when nothing it read changed, stages the
//!    operations through the ordinary chokepoints. The caller then commits
//!    as it always did (group commit or inline).
//!
//! While at least one ticket is live, every staging chokepoint of the real
//! session adds the written keys to the log, in chunks. A fork validates
//! against the chunks that started at or after its own start; chunks no
//! live ticket can need are dropped, the log is capped, and a ticket whose
//! start was evicted conflicts. Events that change logical state outside the
//! chokepoints (a dropped staged batch, a reopen, schema DDL, attached SSTs)
//! bump an epoch that conflicts every ticket taken before them.
//!
//! Keys are 64-bit hashes; a collision can only add a conflict, never hide
//! one. Value canonicalisation is coarser than value equality for the same
//! reason: two values that compare equal always hash equal.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use namidb_core::id::NodeId;
use namidb_core::Value;
use xxhash_rust::xxh3::Xxh3;

use crate::flush::{EdgeWriteRecord, NodeWriteRecord};

/// Hashes are already uniformly distributed: hash them as themselves.
#[derive(Debug, Default, Clone, Copy)]
pub struct IdentityHasher(u64);

impl Hasher for IdentityHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for byte in bytes {
            self.0 = self.0.rotate_left(8) ^ u64::from(*byte);
        }
    }
    fn write_u64(&mut self, value: u64) {
        self.0 = value;
    }
}

/// A set of footprint keys.
pub type KeySet = HashSet<u64, BuildHasherDefault<IdentityHasher>>;

const TAG_NODE: u8 = 1;
const TAG_ADJACENCY: u8 = 2;
const TAG_KEY: u8 = 3;
const TAG_ANY_LABEL_KEY: u8 = 4;
const TAG_EDGE: u8 = 5;
// 3.6 c-call: scan footprints (a procedure reads a whole label or graph).
const TAG_LABEL_SCAN: u8 = 6;
const TAG_NODE_SCAN_ANY: u8 = 7;
const TAG_NODE_REMOVAL_ANY: u8 = 8;
const TAG_EDGE_TYPE_SCAN: u8 = 9;
const TAG_EDGE_SCAN_ANY: u8 = 10;

const VALUE_STRING: u8 = 1;
const VALUE_NUMBER: u8 = 2;
const VALUE_BOOL: u8 = 3;
/// Every other value kind: one shared class, so equal values always meet.
const VALUE_OTHER: u8 = 4;

fn write_str(h: &mut Xxh3, s: &str) {
    h.update(&(s.len() as u64).to_le_bytes());
    h.update(s.as_bytes());
}

fn write_id(h: &mut Xxh3, id: NodeId) {
    h.update(id.0.as_bytes());
}

/// Canonical value class. Equal values (Cypher equality, which also holds
/// across `I64`/`F64`) always produce the same bytes. `None` for NULL, which
/// never equals anything.
fn write_value(h: &mut Xxh3, value: &Value) -> bool {
    match value {
        Value::Null => return false,
        Value::Str(s) => {
            h.update(&[VALUE_STRING]);
            write_str(h, s);
        }
        Value::I64(n) => {
            h.update(&[VALUE_NUMBER]);
            h.update(&((*n as f64).to_bits()).to_le_bytes());
        }
        Value::F64(f) if !f.is_nan() => {
            let f = if *f == 0.0 { 0.0 } else { *f };
            h.update(&[VALUE_NUMBER]);
            h.update(&f.to_bits().to_le_bytes());
        }
        Value::Bool(b) => {
            h.update(&[VALUE_BOOL, u8::from(*b)]);
        }
        _ => {
            h.update(&[VALUE_OTHER]);
        }
    }
    true
}

/// Key of node `id` itself (its labels and properties).
pub fn node_key(id: NodeId) -> u64 {
    let mut h = Xxh3::new();
    h.update(&[TAG_NODE]);
    write_id(&mut h, id);
    h.digest()
}

/// Key of the set of relationships incident to node `id` (any type, any
/// direction).
pub fn adjacency_key(id: NodeId) -> u64 {
    let mut h = Xxh3::new();
    h.update(&[TAG_ADJACENCY]);
    write_id(&mut h, id);
    h.digest()
}

/// Key of the predicate "nodes labelled `label` whose `property` equals
/// `value`". An empty `label` is the any-label predicate. `None` for NULL.
pub fn property_key(label: &str, property: &str, value: &Value) -> Option<u64> {
    let mut h = Xxh3::new();
    if label.is_empty() {
        h.update(&[TAG_ANY_LABEL_KEY]);
    } else {
        h.update(&[TAG_KEY]);
        write_str(&mut h, label);
    }
    write_str(&mut h, property);
    write_value(&mut h, value).then(|| h.digest())
}

/// Key of one relationship `(type, src, dst)`.
pub fn edge_key(edge_type: &str, src: NodeId, dst: NodeId) -> u64 {
    let mut h = Xxh3::new();
    h.update(&[TAG_EDGE]);
    write_str(&mut h, edge_type);
    write_id(&mut h, src);
    write_id(&mut h, dst);
    h.digest()
}

/// 3.6 c-call: key of "the nodes labelled `label`" (a label scan). Every
/// node upsert logs it for each label of the node's new state, and a
/// `REMOVE n:L` logs it for the labels it removes
/// ([`crate::WriterSession::note_concurrent_label_removal`]); a delete is
/// covered by [`node_removal_any_key`], which every label-scan read notes
/// too.
pub fn label_scan_key(label: &str) -> u64 {
    let mut h = Xxh3::new();
    h.update(&[TAG_LABEL_SCAN]);
    write_str(&mut h, label);
    h.digest()
}

/// 3.6 c-call: key of "every node" (a scan of all nodes, any label). Logged
/// by every node upsert and delete.
pub fn node_scan_any_key() -> u64 {
    let mut h = Xxh3::new();
    h.update(&[TAG_NODE_SCAN_ANY]);
    h.digest()
}

/// 3.6 c-call: key of "some node was deleted" (its labels are not known
/// where the delete is staged). Logged by every node delete; a label-scan
/// read notes it next to its [`label_scan_key`].
pub fn node_removal_any_key() -> u64 {
    let mut h = Xxh3::new();
    h.update(&[TAG_NODE_REMOVAL_ANY]);
    h.digest()
}

/// 3.6 c-call: key of "the relationships of type `edge_type`". Logged by
/// every relationship write of that type.
pub fn edge_type_scan_key(edge_type: &str) -> u64 {
    let mut h = Xxh3::new();
    h.update(&[TAG_EDGE_TYPE_SCAN]);
    write_str(&mut h, edge_type);
    h.digest()
}

/// 3.6 c-call: key of "every relationship". Logged by every relationship
/// write.
pub fn edge_scan_any_key() -> u64 {
    let mut h = Xxh3::new();
    h.update(&[TAG_EDGE_SCAN_ANY]);
    h.digest()
}

/// Footprint of a full-record node upsert: the node, and every
/// `(label, property, value)` (and any-label `(property, value)`) of its new
/// state. The old state needs no key: whoever read it by a key also read
/// the node itself.
pub(crate) fn node_upsert_footprint(
    out: &mut Vec<u64>,
    id: NodeId,
    labels: &[&str],
    properties: &BTreeMap<String, Value>,
) {
    out.push(node_key(id));
    // 3.6 c-call: the label scans and the all-node scan this write changes.
    out.push(node_scan_any_key());
    for label in labels {
        out.push(label_scan_key(label));
    }
    for (property, value) in properties {
        if let Some(key) = property_key("", property, value) {
            out.push(key);
        }
        for label in labels {
            if let Some(key) = property_key(label, property, value) {
                out.push(key);
            }
        }
    }
}

pub(crate) fn node_tombstone_footprint(out: &mut Vec<u64>, id: NodeId) {
    out.push(node_key(id));
    out.push(adjacency_key(id));
    // 3.6 c-call: a delete changes every scan the node was in.
    out.push(node_scan_any_key());
    out.push(node_removal_any_key());
}

pub(crate) fn edge_footprint(out: &mut Vec<u64>, edge_type: &str, src: NodeId, dst: NodeId) {
    out.push(edge_key(edge_type, src, dst));
    out.push(adjacency_key(src));
    out.push(adjacency_key(dst));
    // 3.6 c-call: the relationship scans this write changes.
    out.push(edge_type_scan_key(edge_type));
    out.push(edge_scan_any_key());
}

// ─── Knobs and counters ──────────────────────────────────────────────────

/// Default cap on the keys the log retains (about 10 MiB).
const DEFAULT_LOG_KEYS: usize = 1_000_000;
const LOG_KEYS_ENV: &str = "NAMIDB_CONCURRENT_WRITES_LOG_KEYS";
/// Default cap on one statement's read set; past it the statement is re-run
/// the pessimistic way.
const DEFAULT_READ_KEYS: usize = 1_000_000;
const READ_KEYS_ENV: &str = "NAMIDB_CONCURRENT_WRITES_READ_KEYS";

// 3.6 c-write (FMW-4 / SRV-6): process-wide bounds and memory accounting.
//
// The per-namespace caps above bound one log and one fork; with many active
// namespaces their sum was unbounded and invisible to the memory budgets.
/// Default cap on the keys every footprint log of the process retains
/// together (about 64 MiB); past it a log evicts its oldest chunks (their
/// forks conflict and re-run). `0` = no process-wide cap (3.6.0-rc1).
const DEFAULT_LOG_KEYS_TOTAL: usize = 4_000_000;
const LOG_KEYS_TOTAL_ENV: &str = "NAMIDB_CONCURRENT_WRITES_LOG_KEYS_TOTAL";
/// Default cap on the keys every live fork's read set holds together; past
/// it a fork is re-run the pessimistic way. `0` = no process-wide cap.
const DEFAULT_READ_KEYS_TOTAL: usize = 4_000_000;
const READ_KEYS_TOTAL_ENV: &str = "NAMIDB_CONCURRENT_WRITES_READ_KEYS_TOTAL";
/// `NAMIDB_CONCURRENT_WRITES_FORK_MEMORY` (default on): a fork charges its
/// staged rows and its read set to the statement's memory budget (and so to
/// the shared query pool) as they grow, and stops early when they do not
/// fit. `0` charges the write set once, after the fork (3.6.0-rc1).
const FORK_MEMORY_ENV: &str = "NAMIDB_CONCURRENT_WRITES_FORK_MEMORY";
/// `NAMIDB_CONCURRENT_WRITES_SCAN_MEMO_SKIPS` (default 64): how many
/// statements over a label the population-scan memo sends to the writer
/// before one is tried on a fork again. `0` keeps the memo until the next
/// epoch bump (3.6.0-rc1).
const SCAN_MEMO_SKIPS_ENV: &str = "NAMIDB_CONCURRENT_WRITES_SCAN_MEMO_SKIPS";
const DEFAULT_SCAN_MEMO_SKIPS: usize = 64;
/// `NAMIDB_CONCURRENT_WRITES_SCAN_PROBE_MS` (default 1000): when a
/// population-scan memo entry expires, ONE statement over the label tries a
/// fork (the probe) and the others keep going to the writer until the probe
/// either runs (the label leaves the memo), needs the scan again (the count
/// restarts) or this long passes without an answer (another probe may go).
/// `0` lets every statement that arrives after the expiry fork at once, as
/// 3.6 did: with many writers queued on the label, that herd of forks did
/// its lookup work over the buffered rows at the same moment, and the
/// process ran out of memory.
const SCAN_PROBE_MS_ENV: &str = "NAMIDB_CONCURRENT_WRITES_SCAN_PROBE_MS";
const DEFAULT_SCAN_PROBE_MS: usize = 1000;
/// Bytes one read-set key costs (hash-set slot plus overhead).
pub(crate) const READ_KEY_BYTES: usize = 16;
/// Granularity of the fork's budget charges.
const STAGED_HOLD_CHUNK: usize = 64 * 1024;
const READ_HOLD_KEYS: usize = 1024;

/// `name` as a count where `0` is a meaningful value (off / unbounded).
fn env_usize_or(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|raw| raw.trim().parse::<usize>().ok())
        .unwrap_or(default)
}

fn log_keys_total_cap() -> usize {
    static CAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| env_usize_or(LOG_KEYS_TOTAL_ENV, DEFAULT_LOG_KEYS_TOTAL))
}

fn read_keys_total_cap() -> usize {
    static CAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| env_usize_or(READ_KEYS_TOTAL_ENV, DEFAULT_READ_KEYS_TOTAL))
}

/// Whether forks charge their memory to the statement budget as it grows.
pub fn fork_memory_accounting() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !crate::background::env_flag_off(FORK_MEMORY_ENV))
}

fn scan_probe_window() -> std::time::Duration {
    static WINDOW: std::sync::OnceLock<std::time::Duration> = std::sync::OnceLock::new();
    *WINDOW.get_or_init(|| {
        std::time::Duration::from_millis(
            u64::try_from(env_usize_or(SCAN_PROBE_MS_ENV, DEFAULT_SCAN_PROBE_MS))
                .unwrap_or(u64::MAX),
        )
    })
}

/// One label of the population-scan memo.
#[derive(Debug, Clone, Copy)]
struct ScanMemo {
    /// Statements the entry still sends to the writer (`u32::MAX`: sticky).
    left: u32,
    /// When the probe fork of an expired entry was let through.
    probe: Option<std::time::Instant>,
}

fn scan_memo_skips() -> u32 {
    static SKIPS: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *SKIPS.get_or_init(
        || match env_usize_or(SCAN_MEMO_SKIPS_ENV, DEFAULT_SCAN_MEMO_SKIPS) {
            0 => u32::MAX,
            n => u32::try_from(n).unwrap_or(u32::MAX),
        },
    )
}

/// Keys retained by every footprint log of the process.
static LOG_KEYS_TOTAL: AtomicUsize = AtomicUsize::new(0);
/// Keys held by every live fork read set (and unapplied write set).
static READ_KEYS_TOTAL: AtomicUsize = AtomicUsize::new(0);
static SCAN_MEMO_NOTES: AtomicU64 = AtomicU64::new(0);
static SCAN_MEMO_EXPIRIES: AtomicU64 = AtomicU64::new(0);
static SCAN_MEMO_PROBES: AtomicU64 = AtomicU64::new(0);
static BUDGET_STOPS: AtomicU64 = AtomicU64::new(0);

/// 3.6 c-write: process-wide memory and memo gauges of the concurrent
/// write path.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ConcurrentMemoryStats {
    /// Keys every footprint log retains (`x 16` bytes, about).
    pub log_keys: usize,
    /// Keys every live fork read set holds.
    pub read_keys: usize,
    /// Labels noted by the population-scan memo, and memo entries expired.
    pub scan_memo_notes: u64,
    pub scan_memo_expiries: u64,
    /// Probe forks let through by an expired memo entry (one at a time per
    /// label, see `NAMIDB_CONCURRENT_WRITES_SCAN_PROBE_MS`).
    pub scan_memo_probes: u64,
    /// Forks stopped because their staged rows or read set did not fit the
    /// statement's memory budget or the process read-set cap.
    pub budget_stops: u64,
}

pub fn memory_stats() -> ConcurrentMemoryStats {
    ConcurrentMemoryStats {
        log_keys: LOG_KEYS_TOTAL.load(Ordering::Relaxed),
        read_keys: READ_KEYS_TOTAL.load(Ordering::Relaxed),
        scan_memo_notes: SCAN_MEMO_NOTES.load(Ordering::Relaxed),
        scan_memo_expiries: SCAN_MEMO_EXPIRIES.load(Ordering::Relaxed),
        scan_memo_probes: SCAN_MEMO_PROBES.load(Ordering::Relaxed),
        budget_stops: BUDGET_STOPS.load(Ordering::Relaxed),
    }
}

/// A share of [`READ_KEYS_TOTAL`]: what one read set holds. Moves with the
/// read set (fork, then write set) and returns its share when dropped.
#[derive(Debug, Default)]
pub(crate) struct KeyCharge(AtomicUsize);

impl KeyCharge {
    /// Account `keys` more; returns the process-wide total after it.
    fn add(&self, keys: usize) -> usize {
        self.0.fetch_add(keys, Ordering::Relaxed);
        READ_KEYS_TOTAL
            .fetch_add(keys, Ordering::Relaxed)
            .saturating_add(keys)
    }

    /// Account exactly `keys`.
    pub(crate) fn set(&self, keys: usize) {
        let old = self.0.swap(keys, Ordering::Relaxed);
        if keys >= old {
            READ_KEYS_TOTAL.fetch_add(keys - old, Ordering::Relaxed);
        } else {
            READ_KEYS_TOTAL.fetch_sub(old - keys, Ordering::Relaxed);
        }
    }
}

impl Drop for KeyCharge {
    fn drop(&mut self) {
        READ_KEYS_TOTAL.fetch_sub(*self.0.get_mut(), Ordering::Relaxed);
    }
}

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|raw| raw.trim().parse::<usize>().ok())
        .filter(|value| *value > 0)
        .unwrap_or(default)
}

static FORKS: AtomicU64 = AtomicU64::new(0);
static CONFLICT_KEY: AtomicU64 = AtomicU64::new(0);
static CONFLICT_EPOCH: AtomicU64 = AtomicU64::new(0);
static CONFLICT_LOG: AtomicU64 = AtomicU64::new(0);
static LOG_EVICTIONS: AtomicU64 = AtomicU64::new(0);
static APPLIED_SETS: AtomicU64 = AtomicU64::new(0);
static APPLIED_OPS: AtomicU64 = AtomicU64::new(0);

/// Process-wide counters of the concurrent write path (rendered by the
/// server's `/v0/metrics`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ConcurrentStats {
    pub forks: u64,
    pub conflicts_key: u64,
    pub conflicts_epoch: u64,
    pub conflicts_log: u64,
    pub log_evictions: u64,
    pub applied_sets: u64,
    pub applied_ops: u64,
}

pub fn stats() -> ConcurrentStats {
    ConcurrentStats {
        forks: FORKS.load(Ordering::Relaxed),
        conflicts_key: CONFLICT_KEY.load(Ordering::Relaxed),
        conflicts_epoch: CONFLICT_EPOCH.load(Ordering::Relaxed),
        conflicts_log: CONFLICT_LOG.load(Ordering::Relaxed),
        log_evictions: LOG_EVICTIONS.load(Ordering::Relaxed),
        applied_sets: APPLIED_SETS.load(Ordering::Relaxed),
        applied_ops: APPLIED_OPS.load(Ordering::Relaxed),
    }
}

/// Why a concurrent write set could not be applied.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConcurrentConflict {
    /// A write staged after the fork touched something the statement read.
    Key,
    /// Logical state changed outside the staging chokepoints (dropped
    /// staged rows, reopen, DDL, attached data) after the fork.
    Epoch,
    /// The log no longer holds every write since the fork (its cap).
    LogOverflow,
}

impl ConcurrentConflict {
    pub fn as_str(self) -> &'static str {
        match self {
            ConcurrentConflict::Key => "key",
            ConcurrentConflict::Epoch => "epoch",
            ConcurrentConflict::LogOverflow => "log_overflow",
        }
    }
}

// ─── The log ─────────────────────────────────────────────────────────────

#[derive(Debug)]
struct LogInner {
    epoch: u64,
    open_id: u64,
    open: KeySet,
    sealed: VecDeque<(u64, KeySet)>,
    keys: usize,
    /// Tickets that started before this chunk id must conflict: some of the
    /// writes they would need to see were evicted.
    floor: u64,
    /// `start chunk -> live tickets`.
    starts: BTreeMap<u64, usize>,
    cap: usize,
    /// 3.6 c-write: this log's share of [`LOG_KEYS_TOTAL`].
    accounted: usize,
}

/// 3.6 cf-writes: footprint logs holding at least one key (the fair share
/// of [`log_keys_total_cap`] divides by it).
static LOGS_HOLDING_KEYS: AtomicUsize = AtomicUsize::new(0);

/// 3.6 cf-writes (WP-5): `NAMIDB_CONCURRENT_WRITES_LOG_FAIR_SHARE` (default
/// on): over the process-wide cap, a log evicts only while it holds more
/// than its share (the cap divided by the logs holding keys), so a small
/// namespace no longer evicts its own few keys, and conflicts all of its
/// forks, for the other namespaces' volume. `0` evicts from whichever log
/// records next (3.6 pre-fix).
fn log_fair_share() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !crate::background::env_flag_off("NAMIDB_CONCURRENT_WRITES_LOG_FAIR_SHARE"))
}

/// The share of `cap` a log may keep while the process total is over it.
fn log_share(cap: usize, holding: usize) -> usize {
    cap / holding.max(1)
}

impl LogInner {
    /// Bring this log's share of the process-wide key count up to date.
    fn sync_total(&mut self) {
        match (self.accounted == 0, self.keys == 0) {
            (true, false) => {
                LOGS_HOLDING_KEYS.fetch_add(1, Ordering::Relaxed);
            }
            (false, true) => {
                LOGS_HOLDING_KEYS.fetch_sub(1, Ordering::Relaxed);
            }
            _ => {}
        }
        if self.keys >= self.accounted {
            LOG_KEYS_TOTAL.fetch_add(self.keys - self.accounted, Ordering::Relaxed);
        } else {
            LOG_KEYS_TOTAL.fetch_sub(self.accounted - self.keys, Ordering::Relaxed);
        }
        self.accounted = self.keys;
    }

    fn trim(&mut self) {
        match self.starts.keys().next().copied() {
            None => {
                self.sealed.clear();
                self.open.clear();
                self.keys = 0;
            }
            Some(min_start) => {
                while let Some((id, _)) = self.sealed.front() {
                    if *id >= min_start {
                        break;
                    }
                    let (_, set) = self.sealed.pop_front().expect("front checked");
                    self.keys = self.keys.saturating_sub(set.len());
                }
            }
        }
        self.sync_total();
    }

    fn enforce_cap(&mut self) {
        self.sync_total();
        self.enforce_total_cap();
        if self.keys <= self.cap {
            return;
        }
        while self.keys > self.cap {
            let Some((id, set)) = self.sealed.pop_front() else {
                break;
            };
            self.keys = self.keys.saturating_sub(set.len());
            self.floor = self.floor.max(id + 1);
            LOG_EVICTIONS.fetch_add(1, Ordering::Relaxed);
        }
        if self.keys > self.cap {
            // The open chunk alone is over the cap: drop it too. Every live
            // ticket started at or before it, so all of them conflict.
            self.keys = 0;
            self.open.clear();
            self.open_id += 1;
            self.floor = self.open_id;
            LOG_EVICTIONS.fetch_add(1, Ordering::Relaxed);
        }
        self.sync_total();
    }

    /// 3.6 c-write: while every log of the process together retains more
    /// than [`log_keys_total_cap`], evict this log's oldest chunks (their
    /// tickets conflict, exactly as at the per-log cap).
    fn enforce_total_cap(&mut self) {
        self.enforce_total_cap_with(log_keys_total_cap());
    }

    fn enforce_total_cap_with(&mut self, cap: usize) {
        if cap == 0 || LOG_KEYS_TOTAL.load(Ordering::Relaxed) <= cap {
            return;
        }
        // 3.6 cf-writes (WP-5): only a log over its share gives keys back.
        let over_share = |inner: &LogInner| {
            !log_fair_share()
                || inner.keys > log_share(cap, LOGS_HOLDING_KEYS.load(Ordering::Relaxed))
        };
        while LOG_KEYS_TOTAL.load(Ordering::Relaxed) > cap && over_share(self) {
            let Some((id, set)) = self.sealed.pop_front() else {
                break;
            };
            self.keys = self.keys.saturating_sub(set.len());
            self.floor = self.floor.max(id + 1);
            LOG_EVICTIONS.fetch_add(1, Ordering::Relaxed);
            self.sync_total();
        }
        if LOG_KEYS_TOTAL.load(Ordering::Relaxed) > cap && !self.open.is_empty() && over_share(self)
        {
            self.keys = 0;
            self.open.clear();
            self.open_id += 1;
            self.floor = self.open_id;
            LOG_EVICTIONS.fetch_add(1, Ordering::Relaxed);
            self.sync_total();
        }
    }
}

/// The per-namespace footprint log of concurrent write statements. Shared
/// by a [`WriterSession`], its forks and their tickets; carried across a
/// reopen.
#[derive(Debug)]
pub struct ConcurrentLog {
    inner: Mutex<LogInner>,
    live: AtomicUsize,
    /// Labels whose unique/equality index a fork would have had to populate
    /// with a label scan: statements over them run the pessimistic way,
    /// where the writer's warm index answers them. 3.6 c-write: each entry
    /// counts down the statements it still sends to the writer
    /// ([`scan_memo_skips`]); at zero one probe fork is tried again
    /// ([`scan_probe_window`]).
    scan_labels: Mutex<HashMap<String, ScanMemo>>,
}

impl Default for ConcurrentLog {
    fn default() -> Self {
        Self {
            inner: Mutex::new(LogInner {
                epoch: 0,
                open_id: 0,
                open: KeySet::default(),
                sealed: VecDeque::new(),
                keys: 0,
                floor: 0,
                starts: BTreeMap::new(),
                cap: env_usize(LOG_KEYS_ENV, DEFAULT_LOG_KEYS),
                accounted: 0,
            }),
            live: AtomicUsize::new(0),
            scan_labels: Mutex::new(HashMap::new()),
        }
    }
}

impl Drop for ConcurrentLog {
    fn drop(&mut self) {
        let inner = self
            .inner
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        LOG_KEYS_TOTAL.fetch_sub(inner.accounted, Ordering::Relaxed);
        if inner.accounted > 0 {
            LOGS_HOLDING_KEYS.fetch_sub(1, Ordering::Relaxed);
        }
        inner.accounted = 0;
    }
}

impl ConcurrentLog {
    pub(crate) fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, LogInner> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Whether writes must be logged (some fork is live).
    pub(crate) fn logging(&self) -> bool {
        self.live.load(Ordering::Acquire) > 0
    }

    /// Add one write's footprint.
    pub(crate) fn record(&self, keys: &[u64]) {
        if keys.is_empty() || !self.logging() {
            return;
        }
        let mut inner = self.lock();
        if inner.starts.is_empty() {
            return;
        }
        for key in keys {
            if inner.open.insert(*key) {
                inner.keys += 1;
            }
        }
        inner.enforce_cap();
    }

    /// Logical state changed outside the chokepoints: every live ticket
    /// conflicts.
    pub(crate) fn bump_epoch(&self) {
        let mut inner = self.lock();
        inner.epoch = inner.epoch.wrapping_add(1);
        drop(inner);
        // The writer's index state may have changed too (DDL, reopen).
        self.clear_scan_labels();
    }

    pub(crate) fn begin(self: &Arc<Self>) -> ForkTicket {
        let mut inner = self.lock();
        if !inner.open.is_empty() {
            let id = inner.open_id;
            let open = std::mem::take(&mut inner.open);
            inner.sealed.push_back((id, open));
            inner.open_id += 1;
        }
        let start = inner.open_id;
        *inner.starts.entry(start).or_insert(0) += 1;
        self.live.fetch_add(1, Ordering::AcqRel);
        FORKS.fetch_add(1, Ordering::Relaxed);
        ForkTicket {
            log: Arc::clone(self),
            start,
            epoch: inner.epoch,
            released: false,
        }
    }

    fn end(&self, start: u64) {
        let mut inner = self.lock();
        if let Some(count) = inner.starts.get_mut(&start) {
            *count -= 1;
            if *count == 0 {
                inner.starts.remove(&start);
            }
        }
        self.live.fetch_sub(1, Ordering::AcqRel);
        inner.trim();
    }

    fn validate(&self, ticket: &ForkTicket, reads: &KeySet) -> Result<(), ConcurrentConflict> {
        let inner = self.lock();
        if inner.epoch != ticket.epoch {
            CONFLICT_EPOCH.fetch_add(1, Ordering::Relaxed);
            return Err(ConcurrentConflict::Epoch);
        }
        if ticket.start < inner.floor {
            CONFLICT_LOG.fetch_add(1, Ordering::Relaxed);
            return Err(ConcurrentConflict::LogOverflow);
        }
        let intersects = |set: &KeySet| {
            let (small, large) = if set.len() < reads.len() {
                (set, reads)
            } else {
                (reads, set)
            };
            small.iter().any(|key| large.contains(key))
        };
        let mut hit = intersects(&inner.open);
        if !hit {
            for (id, set) in inner.sealed.iter().rev() {
                if *id < ticket.start {
                    break;
                }
                if intersects(set) {
                    hit = true;
                    break;
                }
            }
        }
        if hit {
            CONFLICT_KEY.fetch_add(1, Ordering::Relaxed);
            return Err(ConcurrentConflict::Key);
        }
        Ok(())
    }

    /// Remember that a fork needed a population scan over `label`.
    pub(crate) fn note_scan_label(&self, label: &str) {
        SCAN_MEMO_NOTES.fetch_add(1, Ordering::Relaxed);
        self.scan_labels
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(
                label.to_string(),
                ScanMemo {
                    left: scan_memo_skips(),
                    probe: None,
                },
            );
    }

    /// A fork over `labels` ran without needing a population scan: a probe
    /// that an expired memo entry let through answered, so the label leaves
    /// the memo and statements over it fork again.
    pub fn note_fork_ran(&self, labels: &[&str]) {
        let mut map = self
            .scan_labels
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for label in labels {
            if map.get(*label).is_some_and(|memo| memo.probe.is_some()) {
                map.remove(*label);
            }
        }
    }

    /// Whether any of `labels` needed a population scan in a fork. Each
    /// call counts one statement against the labels' memo entries; an entry
    /// that has sent its share of statements to the writer expires, so the
    /// next statement over the label tries a fork again (a point seed may
    /// answer it now, 3.6 c-write). That statement is the probe: until it
    /// answers ([`Self::note_fork_ran`] or [`Self::note_scan_label`]) or the
    /// probe window passes, every other statement over the label still goes
    /// to the writer.
    pub fn needs_scan(&self, labels: &[&str]) -> bool {
        self.needs_scan_within(labels, scan_probe_window())
    }

    fn needs_scan_within(&self, labels: &[&str], window: std::time::Duration) -> bool {
        let mut map = self
            .scan_labels
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if map.is_empty() {
            return false;
        }
        let mut needed = false;
        let mut probes: Vec<&str> = Vec::new();
        for label in labels {
            let Some(memo) = map.get_mut(*label) else {
                continue;
            };
            if memo.left == u32::MAX {
                needed = true;
                continue;
            }
            if let Some(since) = memo.probe {
                if since.elapsed() < window {
                    // A probe fork over this label is out.
                    needed = true;
                } else {
                    probes.push(label);
                }
                continue;
            }
            if memo.left > 0 {
                memo.left -= 1;
                if memo.left == 0 {
                    SCAN_MEMO_EXPIRIES.fetch_add(1, Ordering::Relaxed);
                }
            }
            if memo.left == 0 {
                probes.push(label);
            } else {
                needed = true;
            }
        }
        if window.is_zero() {
            // 3.6: an expired entry is gone; every statement forks again.
            for label in probes {
                map.remove(label);
            }
            return needed;
        }
        if !needed {
            // This statement forks: it is the probe of every expired label.
            let now = std::time::Instant::now();
            for label in probes {
                if let Some(memo) = map.get_mut(label) {
                    memo.probe = Some(now);
                    SCAN_MEMO_PROBES.fetch_add(1, Ordering::Relaxed);
                }
            }
        }
        needed
    }

    /// Labels the population-scan memo currently holds.
    pub fn scan_memo_len(&self) -> usize {
        self.scan_labels
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// Forget the population-scan labels (they describe one writer's
    /// warm-index state; a reopen starts cold).
    pub(crate) fn clear_scan_labels(&self) {
        self.scan_labels
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
    }

    /// Live tickets (forks not yet applied or dropped).
    pub fn live_forks(&self) -> usize {
        self.live.load(Ordering::Acquire)
    }

    /// Keys currently retained.
    pub fn retained_keys(&self) -> usize {
        self.lock().keys
    }
}

/// A fork's registration in the log: the chunk it starts validating at and
/// the epoch it saw. Dropping it releases the log's retention.
#[derive(Debug)]
pub struct ForkTicket {
    log: Arc<ConcurrentLog>,
    start: u64,
    epoch: u64,
    released: bool,
}

impl ForkTicket {
    pub(crate) fn log(&self) -> &Arc<ConcurrentLog> {
        &self.log
    }

    pub(crate) fn validate(&self, reads: &KeySet) -> Result<(), ConcurrentConflict> {
        self.log.validate(self, reads)
    }

    fn release(&mut self) {
        if !self.released {
            self.released = true;
            self.log.end(self.start);
        }
    }
}

impl Drop for ForkTicket {
    fn drop(&mut self) {
        self.release();
    }
}

// ─── Fork state ──────────────────────────────────────────────────────────

/// Flags shared by a fork and its private unique index.
#[derive(Debug, Default)]
pub(crate) struct ForkFlags {
    unsupported: AtomicBool,
    reason: Mutex<Option<String>>,
}

impl ForkFlags {
    pub(crate) fn mark_unsupported(&self, reason: impl Into<String>) {
        if !self.unsupported.swap(true, Ordering::AcqRel) {
            *self
                .reason
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(reason.into());
        }
    }

    pub(crate) fn unsupported(&self) -> Option<String> {
        self.unsupported.load(Ordering::Acquire).then(|| {
            self.reason
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone()
                .unwrap_or_else(|| "unsupported".into())
        })
    }
}

/// What a fork carries besides an ordinary session's state.
pub(crate) struct ForkState {
    pub(crate) ticket: ForkTicket,
    pub(crate) flags: Arc<ForkFlags>,
    pub(crate) reads: Mutex<KeySet>,
    pub(crate) read_cap: usize,
    /// 3.6 c-call: footprint keys the fork's writes add beyond what their
    /// staged rows show (the labels a `REMOVE n:L` took away). The apply
    /// logs them for the forks still in flight.
    pub(crate) extra_footprint: Mutex<KeySet>,
    /// 3.6 c-write: the read set's share of the process-wide key count.
    pub(crate) read_charge: KeyCharge,
    /// 3.6 c-write: what the fork charged to the statement's budget.
    pub(crate) memory: ForkMemory,
    /// Property-index generation and cells captured at the fork: every
    /// snapshot the fork emits is pinned to them, exactly like an
    /// `OwnedSnapshot`, so no shared cache entry is keyed by a generation
    /// whose data the fork does not hold.
    pub(crate) generation: u64,
    pub(crate) counts: Arc<crate::property_index::ExactNodeCountCell>,
    pub(crate) claimants: Arc<crate::property_index::MemtableClaimantCell>,
}

impl std::fmt::Debug for ForkState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ForkState")
            .field("ticket", &self.ticket)
            .field("generation", &self.generation)
            .finish()
    }
}

impl ForkState {
    pub(crate) fn new(
        ticket: ForkTicket,
        generation: u64,
        counts: Arc<crate::property_index::ExactNodeCountCell>,
        claimants: Arc<crate::property_index::MemtableClaimantCell>,
    ) -> Self {
        Self {
            ticket,
            flags: Arc::new(ForkFlags::default()),
            reads: Mutex::new(KeySet::default()),
            read_cap: env_usize(READ_KEYS_ENV, DEFAULT_READ_KEYS),
            extra_footprint: Mutex::new(KeySet::default()),
            read_charge: KeyCharge::default(),
            memory: ForkMemory::default(),
            generation,
            counts,
            claimants,
        }
    }

    pub(crate) fn note(&self, key: u64) {
        // 3.6 c-write: a fork already bound for the pessimistic path keeps
        // nothing more (its read set cannot be used).
        if self.flags.unsupported.load(Ordering::Acquire) {
            return;
        }
        let mut reads = self
            .reads
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if reads.len() >= self.read_cap {
            drop(reads);
            self.flags.mark_unsupported("read set over its cap");
            return;
        }
        if !reads.insert(key) {
            return;
        }
        let len = reads.len();
        drop(reads);
        // 3.6 c-write (FMW-4): the read set is the statement's memory too,
        // and counts toward the process-wide bound; both are charged every
        // READ_HOLD_KEYS new keys (no shared atomic per key).
        if !len.is_multiple_of(READ_HOLD_KEYS) {
            return;
        }
        let total = self.read_charge.add(READ_HOLD_KEYS);
        let cap = read_keys_total_cap();
        if cap > 0 && total > cap {
            BUDGET_STOPS.fetch_add(1, Ordering::Relaxed);
            self.flags
                .mark_unsupported("budget: concurrent-write read sets over their process cap");
            return;
        }
        if !self.memory.hold_reads(READ_HOLD_KEYS * READ_KEY_BYTES) {
            BUDGET_STOPS.fetch_add(1, Ordering::Relaxed);
            self.flags
                .mark_unsupported("budget: read set over the statement's memory budget");
        }
    }

    /// 3.6 c-write (SRV-6): the fork staged `bytes` more. Charged to the
    /// statement's budget in chunks as they accumulate, so an oversized
    /// fork stops early instead of after building its whole write set.
    pub(crate) fn hold_staged(&self, bytes: usize) -> crate::error::Result<()> {
        if self.memory.hold_staged(bytes) {
            return Ok(());
        }
        BUDGET_STOPS.fetch_add(1, Ordering::Relaxed);
        self.flags
            .mark_unsupported("budget: write set over the statement's memory budget");
        Err(crate::error::Error::Precondition(
            "concurrent write: the write set does not fit the statement's memory budget".into(),
        ))
    }
}

/// 3.6 c-write: what a fork charged through the memory hook in scope (the
/// statement's budget). Charges are kept until the budget is dropped,
/// exactly like the write-set charge the caller made after the fork before.
#[derive(Debug, Default)]
pub(crate) struct ForkMemory {
    staged_pending: AtomicUsize,
    staged_held: AtomicUsize,
}

impl ForkMemory {
    fn hold(bytes: usize) -> bool {
        match crate::cancel::current_memory_hook() {
            Some(hook) => hook.hold(bytes),
            None => true,
        }
    }

    fn hold_staged(&self, bytes: usize) -> bool {
        if !fork_memory_accounting() {
            return true;
        }
        let pending = self
            .staged_pending
            .fetch_add(bytes, Ordering::Relaxed)
            .saturating_add(bytes);
        if pending < STAGED_HOLD_CHUNK {
            return true;
        }
        self.staged_pending.fetch_sub(pending, Ordering::Relaxed);
        if Self::hold(pending) {
            self.staged_held.fetch_add(pending, Ordering::Relaxed);
            true
        } else {
            false
        }
    }

    fn hold_reads(&self, bytes: usize) -> bool {
        !fork_memory_accounting() || Self::hold(bytes)
    }

    /// Staged bytes already charged to the budget.
    pub(crate) fn staged_held(&self) -> usize {
        self.staged_held.load(Ordering::Relaxed)
    }
}

/// One operation of a statement's write set, by label NAME (a fork's label
/// ids are private to it).
#[derive(Debug, Clone)]
pub(crate) enum StagedOp {
    Node {
        id: NodeId,
        labels: Vec<String>,
        record: NodeWriteRecord,
    },
    NodeTombstone {
        id: NodeId,
    },
    Edge {
        edge_type: String,
        src: NodeId,
        dst: NodeId,
        record: EdgeWriteRecord,
    },
    EdgeTombstone {
        edge_type: String,
        src: NodeId,
        dst: NodeId,
    },
}

/// A finished fork: what it staged and what that depends on.
#[derive(Debug)]
pub struct ConcurrentWriteSet {
    pub(crate) ticket: ForkTicket,
    pub(crate) reads: KeySet,
    pub(crate) ops: Vec<StagedOp>,
    pub(crate) bytes: usize,
    /// 3.6 fedge: edge types the fork wrote parallel relationship rows for;
    /// the apply flags them on the writer so the commit marks them.
    pub(crate) parallel_types: Vec<String>,
    /// 3.6 c-call: footprint keys to log on apply besides the staged rows'
    /// own (see `ForkState::extra_footprint`).
    pub(crate) extra_footprint: Vec<u64>,
    /// 3.6 c-write: the read set's share of the process-wide key count,
    /// held for its `Drop`.
    #[allow(dead_code)]
    pub(crate) read_charge: KeyCharge,
    /// 3.6 c-write: staged bytes the fork already charged to the
    /// statement's budget.
    pub(crate) held_bytes: usize,
    /// 3.6 c-write (FMW-7): the attempt's buffered route counters,
    /// published when the writer applies the set.
    pub(crate) counters: Option<Arc<crate::deferred_counters::Deferred>>,
}

impl ConcurrentWriteSet {
    /// Staged operations.
    pub fn len(&self) -> usize {
        self.ops.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ops.is_empty()
    }

    /// Encoded bytes of the staged operations (the statement's write set).
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// Keys in the read set.
    pub fn read_keys(&self) -> usize {
        self.reads.len()
    }

    /// 3.6 c-write: staged bytes the fork already charged to the
    /// statement's memory budget while it ran; the caller charges only the
    /// rest of [`Self::bytes`].
    pub fn held_bytes(&self) -> usize {
        self.held_bytes.min(self.bytes)
    }
}

/// Count one applied write set.
pub(crate) fn note_applied(ops: usize) {
    APPLIED_SETS.fetch_add(1, Ordering::Relaxed);
    APPLIED_OPS.fetch_add(ops as u64, Ordering::Relaxed);
}

#[cfg(test)]
mod tests {
    /// 3.6 c-write (FMW-6): the population-scan memo sends a bounded number
    /// of statements to the writer, then lets a fork try the label again.
    #[test]
    fn the_scan_memo_expires_after_its_share_of_statements() {
        let log = super::ConcurrentLog::default();
        assert!(!log.needs_scan(&["A"]));
        log.note_scan_label("A");
        let skips = super::scan_memo_skips();
        if skips == u32::MAX {
            // `NAMIDB_CONCURRENT_WRITES_SCAN_MEMO_SKIPS=0`: sticky.
            assert!(log.needs_scan(&["A"]));
            return;
        }
        for _ in 1..skips {
            assert!(log.needs_scan(&["A", "B"]));
        }
        assert!(!log.needs_scan(&["A"]), "the last skip expires the entry");
        if super::scan_probe_window().is_zero() {
            // `NAMIDB_CONCURRENT_WRITES_SCAN_PROBE_MS=0`: the entry is gone.
            assert_eq!(log.scan_memo_len(), 0);
        } else {
            // The probe ran without a scan: the label leaves the memo.
            log.note_fork_ran(&["A"]);
            assert_eq!(log.scan_memo_len(), 0);
        }
        assert!(!log.needs_scan(&["A"]));
        // A new note restarts the count; an epoch bump clears it.
        log.note_scan_label("A");
        assert!(log.needs_scan(&["A"]));
        log.bump_epoch();
        assert!(!log.needs_scan(&["A"]));
    }

    /// An expired memo entry lets ONE probe fork through: while it is out,
    /// the other statements over the label keep going to the writer instead
    /// of all forking at once; its answer settles the label.
    #[test]
    fn an_expired_scan_memo_lets_one_probe_fork_through_at_a_time() {
        let window = std::time::Duration::from_secs(3600);
        let log = super::ConcurrentLog::default();
        let expire = |log: &super::ConcurrentLog| {
            log.note_scan_label("A");
            let skips = super::scan_memo_skips();
            assert_ne!(skips, u32::MAX);
            for _ in 1..skips {
                assert!(log.needs_scan_within(&["A"], window));
            }
        };
        expire(&log);
        assert!(!log.needs_scan_within(&["A"], window), "the probe forks");
        for _ in 0..64 {
            assert!(
                log.needs_scan_within(&["A"], window),
                "a second fork waits for the probe's answer"
            );
        }
        log.note_fork_ran(&["A"]);
        assert_eq!(log.scan_memo_len(), 0, "the probe ran: :A left the memo");
        assert!(!log.needs_scan_within(&["A"], window));

        // The probe needed the scan again: the count restarts.
        let log = super::ConcurrentLog::default();
        expire(&log);
        assert!(!log.needs_scan_within(&["A"], window));
        log.note_scan_label("A");
        assert!(log.needs_scan_within(&["A"], window));

        // A probe that never answers: after the window, one more goes.
        let log = super::ConcurrentLog::default();
        expire(&log);
        assert!(!log.needs_scan_within(&["A"], window));
        std::thread::sleep(std::time::Duration::from_millis(5));
        let short = std::time::Duration::from_millis(1);
        assert!(!log.needs_scan_within(&["A"], short), "a new probe goes");
        assert!(log.needs_scan_within(&["A"], window), "one at a time again");

        // An expired label held back by a counting one is not probed.
        let log = super::ConcurrentLog::default();
        expire(&log);
        log.note_scan_label("B");
        assert!(log.needs_scan_within(&["A", "B"], window));
        assert!(
            !log.needs_scan_within(&["A"], window),
            "A's probe is still free"
        );

        // A zero window (`NAMIDB_CONCURRENT_WRITES_SCAN_PROBE_MS=0`) is 3.6:
        // every statement after the expiry forks at once.
        let log = super::ConcurrentLog::default();
        expire(&log);
        let zero = std::time::Duration::ZERO;
        for _ in 0..64 {
            assert!(!log.needs_scan_within(&["A"], zero));
        }
    }

    use super::*;

    fn nid(n: u8) -> NodeId {
        NodeId::from_uuid(uuid::Uuid::from_bytes([n; 16]))
    }

    #[test]
    fn equal_values_share_a_key() {
        let a = property_key("A", "k", &Value::I64(1)).unwrap();
        let b = property_key("A", "k", &Value::F64(1.0)).unwrap();
        assert_eq!(a, b);
        assert_eq!(
            property_key("A", "k", &Value::F64(0.0)),
            property_key("A", "k", &Value::F64(-0.0))
        );
        assert_ne!(
            property_key("A", "k", &Value::Str("1".into())),
            property_key("A", "k", &Value::I64(1))
        );
        assert_ne!(
            property_key("A", "k", &Value::I64(1)),
            property_key("B", "k", &Value::I64(1))
        );
        assert_ne!(
            property_key("", "k", &Value::I64(1)),
            property_key("A", "k", &Value::I64(1))
        );
        assert!(property_key("A", "k", &Value::Null).is_none());
    }

    #[test]
    fn validation_sees_only_writes_after_the_fork() {
        let log = ConcurrentLog::new();
        let early = log.begin();
        log.record(&[node_key(nid(1))]);
        let late = log.begin();
        log.record(&[node_key(nid(2))]);
        let mut reads = KeySet::default();
        reads.insert(node_key(nid(1)));
        assert_eq!(early.validate(&reads), Err(ConcurrentConflict::Key));
        assert_eq!(late.validate(&reads), Ok(()));
        reads.insert(node_key(nid(2)));
        assert_eq!(late.validate(&reads), Err(ConcurrentConflict::Key));
        log.bump_epoch();
        let mut other = KeySet::default();
        other.insert(node_key(nid(9)));
        assert_eq!(late.validate(&other), Err(ConcurrentConflict::Epoch));
        drop(early);
        drop(late);
        assert_eq!(log.live_forks(), 0);
        assert_eq!(log.retained_keys(), 0);
    }

    /// 3.6 cf-writes (WP-5): over the process-wide cap, the log over its
    /// share evicts; a small log keeps its keys and its forks validate.
    #[test]
    fn the_process_cap_evicts_from_the_log_over_its_share() {
        let big = ConcurrentLog::new();
        let small = ConcurrentLog::new();
        let big_early = big.begin();
        big.record(&(0..1000u64).collect::<Vec<_>>());
        let big_late = big.begin();
        big.record(&(1000..2000u64).collect::<Vec<_>>());
        let small_ticket = small.begin();
        small.record(&[7, 8, 9]);
        let cap = 1000;
        assert!(LOG_KEYS_TOTAL.load(Ordering::Relaxed) > cap);
        // The small log records next: under the old rule it evicted its own
        // three keys (and conflicted its fork); it is under its share now.
        small.lock().enforce_total_cap_with(cap);
        assert_eq!(small.retained_keys(), 3);
        let mut reads = KeySet::default();
        reads.insert(42);
        assert_eq!(small_ticket.validate(&reads), Ok(()));
        // The big log is over its share: it gives keys back.
        big.lock().enforce_total_cap_with(cap);
        assert!(big.retained_keys() < 2000, "{}", big.retained_keys());
        assert_eq!(
            big_early.validate(&reads),
            Err(ConcurrentConflict::LogOverflow)
        );
        drop((big_early, big_late, small_ticket));
        assert_eq!(small.retained_keys(), 0);
    }

    #[test]
    fn a_full_log_conflicts_the_tickets_it_cannot_serve() {
        let log = Arc::new(ConcurrentLog::default());
        log.lock().cap = 4;
        let ticket = log.begin();
        log.record(&[1, 2, 3]);
        let _second = log.begin();
        log.record(&[4, 5, 6]);
        let reads = KeySet::default();
        assert_eq!(
            ticket.validate(&reads),
            Err(ConcurrentConflict::LogOverflow)
        );
    }
}

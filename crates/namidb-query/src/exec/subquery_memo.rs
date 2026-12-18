//! Statement-scoped memo of correlated subqueries and of bound-end edge
//! probes (3.7).
//!
//! Two read-only reuse paths, both scoped to one read statement
//! ([`scope`], entered by [`super::walker::execute`]) and to the one
//! snapshot it runs on. A write statement never enters the scope, so
//! nothing here can see a snapshot change mid-statement.
//!
//! * **Correlated subqueries.** A `SemiApply` (`[NOT] EXISTS`, pattern
//!   predicates), a `PatternList` (pattern comprehension) and a correlated
//!   `Apply` run their subplan once per input row. The subplan reads its
//!   row only through its `Argument` leaves, so two rows whose imported
//!   bindings are equal (full value equality) get the same answer: the
//!   memo keeps the first run's answer per distinct imported values and
//!   reuses it. A subplan that calls a procedure, writes, or calls a
//!   function whose value can change between calls (`rand()`, the clock)
//!   is never memoised.
//! * **Bound-end edge probes (Expand-Into).** A single-hop Expand whose two
//!   endpoints are bound asks storage, per row, whether an edge joins the
//!   pair. When many rows probe against the SAME endpoint (the bound
//!   person of a pattern predicate checked per post), that endpoint's
//!   partners are read once into a set and every later probe that misses
//!   the set is answered without a storage read. A probe whose partner IS
//!   in the set still takes the exact pair read, so the edges a hit returns
//!   (parallel relationships, properties, order) are exactly the pair
//!   read's.
//!
//! The memo holds at most [`memo_byte_cap`] bytes (and never more than a
//! quarter of the query budget's remaining headroom); past that it stops
//! admitting entries and the per-row path runs as before.
//!
//! The walker also runs a correlated `[NOT] EXISTS` over an Expand-Into
//! chain for a window of outer rows at once (`semi_apply_batched`).
//!
//! `NAMIDB_SUBQUERY_MEMO=0` turns off the subquery memo,
//! `NAMIDB_EXPAND_INTO_SET=0` the bound-end sets and
//! `NAMIDB_SEMI_APPLY_BATCH=0` the batched `[NOT] EXISTS`.

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use namidb_core::id::NodeId;
use namidb_storage::Snapshot;

use super::row::Row;
use super::value::RuntimeValue;
use crate::plan::logical::LogicalPlan;

/// Probes against one endpoint before its partner set is read.
const BOUND_END_THRESHOLD: u32 = 32;
/// Partner sets larger than this are dropped (the pair reads continue).
const BOUND_END_MAX_PARTNERS: usize = 1 << 18;

/// What a memoised subplan run produced.
#[derive(Clone)]
pub(crate) enum Memoised {
    /// `SemiApply`: whether the subplan yields at least one row.
    Exists(bool),
    /// `Apply`: the subplan's rows.
    Rows(Arc<Vec<Row>>),
    /// `PatternList`: the projected list.
    List(Arc<Vec<RuntimeValue>>),
}

/// Which operator memoises a subplan (part of the memo key).
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum MemoKind {
    Exists = 0,
    Rows = 1,
    List = 2,
}

/// The imported binding values of one row (absent bindings as `None`).
pub(crate) struct MemoKey {
    plan: usize,
    kind: MemoKind,
    hash: u64,
    values: Vec<Option<RuntimeValue>>,
}

impl MemoKey {
    /// The key's hash (equal keys share it; confirm with [`Self::same`]).
    pub(crate) fn hash(&self) -> u64 {
        self.hash
    }

    /// Whether two keys name the same subplan and equal imported values,
    /// by the equality the memo itself uses.
    pub(crate) fn same(&self, other: &MemoKey) -> bool {
        self.plan == other.plan
            && self.kind == other.kind
            && self.hash == other.hash
            && self.values == other.values
    }
}

enum BoundEnd {
    Counting(u32),
    Loading,
    Ready(Arc<HashSet<NodeId>>),
    TooLarge,
}

type EndKey = (String, u8, NodeId);

/// Rows asked about one subplan before the memo checks its hit rate.
const MEMO_PROBATION: u32 = 512;

struct PlanMemo {
    /// The bindings its runs import, or `None` when it may not be memoised.
    names: Option<Arc<[String]>>,
    /// Rows keyed and rows answered from the memo: a subplan whose rows
    /// hardly ever repeat stops being memoised (its keys and answers would
    /// only cost copies and memory).
    keyed: u32,
    hits: u32,
}

pub(crate) struct StatementMemo {
    snapshot: usize,
    /// Per subplan address: what the memo knows about it.
    plans: Mutex<HashMap<usize, PlanMemo>>,
    #[allow(clippy::type_complexity)]
    entries: Mutex<HashMap<(usize, MemoKind, u64), Vec<(Vec<Option<RuntimeValue>>, Memoised)>>>,
    bytes: AtomicUsize,
    ends: Mutex<HashMap<EndKey, BoundEnd>>,
    /// 3.7 (`exec::id_chain`): per chain signature, each start node's walk.
    chains: Mutex<Interned<Arc<super::id_chain::Walked>>>,
    /// 3.7 (`exec::id_chain`): what the statement proved about single
    /// nodes, per question: label membership, and endpoint bindings for a
    /// projection (`None`: the node does not qualify).
    members: Mutex<Interned<bool>>,
    values: Mutex<Interned<Option<RuntimeValue>>>,
}

/// Per-node answers keyed by an interned question (a chain signature, a
/// label set, an endpoint projection): a statement asks only a few.
struct Interned<V> {
    questions: Vec<Arc<str>>,
    answers: Vec<super::id_hash::IdMap<V>>,
}

impl<V> Default for Interned<V> {
    fn default() -> Self {
        Self {
            questions: Vec::new(),
            answers: Vec::new(),
        }
    }
}

impl<V> Interned<V> {
    fn of(&mut self, question: &str) -> &mut super::id_hash::IdMap<V> {
        let at = match self.questions.iter().position(|q| &**q == question) {
            Some(at) => at,
            None => {
                self.questions.push(question.into());
                self.answers.push(super::id_hash::id_map(0));
                self.questions.len() - 1
            }
        };
        &mut self.answers[at]
    }
}

tokio::task_local! {
    static MEMO: Arc<StatementMemo>;
}

static MEMO_HITS: AtomicU64 = AtomicU64::new(0);
static MEMO_STORES: AtomicU64 = AtomicU64::new(0);
static END_SETS: AtomicU64 = AtomicU64::new(0);
static END_SKIPS: AtomicU64 = AtomicU64::new(0);
static BATCHED_ROWS: AtomicU64 = AtomicU64::new(0);

/// `(subquery answers reused, subquery answers stored, bound-end sets read,
/// pair probes answered from a set, outer rows answered by a batched
/// [NOT] EXISTS run)` since the process started.
pub fn counters() -> (u64, u64, u64, u64, u64) {
    (
        MEMO_HITS.load(Ordering::Relaxed),
        MEMO_STORES.load(Ordering::Relaxed),
        END_SETS.load(Ordering::Relaxed),
        END_SKIPS.load(Ordering::Relaxed),
        BATCHED_ROWS.load(Ordering::Relaxed),
    )
}

/// Correlated `Apply` subplan runs (3.8), by path and outcome:
/// `[concurrent run, concurrent reused, serial run, serial reused]`. A
/// reused row took the answer of an earlier row with equal imported values
/// (the statement memo, or a run already in flight).
static APPLY_RUNS: [AtomicU64; 4] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];

/// Which per-row loop of a correlated `Apply` answered a row (3.8).
#[derive(Clone, Copy)]
pub(crate) enum ApplyPath {
    Concurrent = 0,
    Serial = 2,
}

/// Count one row of a correlated `Apply`: `reused` when it took an earlier
/// row's answer instead of a run of its own.
pub(crate) fn record_apply_row(path: ApplyPath, reused: bool) {
    APPLY_RUNS[path as usize + usize::from(reused)].fetch_add(1, Ordering::Relaxed);
}

/// `[concurrent runs, concurrent rows reused, serial runs, serial rows
/// reused]` of correlated `Apply` subplans since the process started (3.8).
pub fn apply_run_counters() -> [u64; 4] {
    [
        APPLY_RUNS[0].load(Ordering::Relaxed),
        APPLY_RUNS[1].load(Ordering::Relaxed),
        APPLY_RUNS[2].load(Ordering::Relaxed),
        APPLY_RUNS[3].load(Ordering::Relaxed),
    ]
}

/// Count `rows` outer rows answered by one batched `[NOT] EXISTS` run.
pub(crate) fn record_batched(rows: usize) {
    BATCHED_ROWS.fetch_add(rows as u64, Ordering::Relaxed);
}

fn env_on(name: &str) -> bool {
    std::env::var(name)
        .map(|raw| !matches!(raw.trim(), "0" | "false" | "off" | "no"))
        .unwrap_or(true)
}

thread_local! {
    static TEST_SWITCHES: Cell<Option<(bool, bool, bool)>> = const { Cell::new(None) };
}

/// Override `(subquery memo, bound-end sets, batched SemiApply)` on the
/// CURRENT thread (`None` restores the process setting). For differential
/// tests.
pub fn set_switches_for_tests(switches: Option<(bool, bool, bool)>) {
    TEST_SWITCHES.with(|cell| cell.set(switches));
}

fn switches() -> (bool, bool, bool) {
    static PROCESS: OnceLock<(bool, bool, bool)> = OnceLock::new();
    TEST_SWITCHES.with(Cell::get).unwrap_or_else(|| {
        *PROCESS.get_or_init(|| {
            (
                env_on("NAMIDB_SUBQUERY_MEMO"),
                env_on("NAMIDB_EXPAND_INTO_SET"),
                env_on("NAMIDB_SEMI_APPLY_BATCH"),
            )
        })
    })
}

/// Whether a correlated `[NOT] EXISTS` over an Expand-Into chain may run
/// for a window of outer rows at once (`NAMIDB_SEMI_APPLY_BATCH`).
pub(crate) fn batch_enabled() -> bool {
    switches().2
}

/// Bytes the memo may hold per statement (`NAMIDB_SUBQUERY_MEMO_BYTES`,
/// default 64 MiB).
fn memo_byte_cap() -> usize {
    static VALUE: OnceLock<usize> = OnceLock::new();
    *VALUE.get_or_init(|| {
        std::env::var("NAMIDB_SUBQUERY_MEMO_BYTES")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(64 << 20)
    })
}

/// Run `fut` (one read-only statement over `snapshot`) with a fresh memo.
pub(crate) async fn scope<F: std::future::Future>(snapshot: &Snapshot<'_>, fut: F) -> F::Output {
    let (memo_on, sets_on, _) = switches();
    if !memo_on && !sets_on {
        return fut.await;
    }
    let memo = Arc::new(StatementMemo {
        snapshot: snapshot_addr(snapshot),
        plans: Mutex::new(HashMap::new()),
        entries: Mutex::new(HashMap::new()),
        bytes: AtomicUsize::new(0),
        ends: Mutex::new(HashMap::new()),
        chains: Mutex::new(Interned::default()),
        members: Mutex::new(Interned::default()),
        values: Mutex::new(Interned::default()),
    });
    MEMO.scope(memo, fut).await
}

fn snapshot_addr(snapshot: &Snapshot<'_>) -> usize {
    snapshot as *const Snapshot<'_> as *const u8 as usize
}

/// The statement's memo, when one is in scope for this snapshot.
fn current(snapshot: &Snapshot<'_>) -> Option<Arc<StatementMemo>> {
    let memo = MEMO.try_with(Arc::clone).ok()?;
    (memo.snapshot == snapshot_addr(snapshot)).then_some(memo)
}

impl StatementMemo {
    /// Admit `bytes` more, or refuse when the memo is full.
    fn admit(&self, bytes: usize) -> bool {
        let mut cap = memo_byte_cap();
        if let Some(headroom) = super::memory::budget_headroom() {
            cap = cap.min(headroom / 4);
        }
        let now = self.bytes.load(Ordering::Relaxed);
        if now.saturating_add(bytes) > cap {
            return false;
        }
        self.bytes.fetch_add(bytes, Ordering::Relaxed);
        true
    }
}

// ─── correlated subqueries ─────────────────────────────────────────────

/// The memo key of running `subplan` (memoised by `kind`) for `row`, or
/// `None` when this subplan cannot be memoised here. `extra` lists other
/// plan parts evaluated on the subplan's rows (a pattern comprehension's
/// projection) that must be free of volatile calls too.
pub(crate) fn key_for(
    snapshot: &Snapshot<'_>,
    subplan: &LogicalPlan,
    kind: MemoKind,
    row: &Row,
    extra: Option<&crate::parser::Expression>,
) -> Option<MemoKey> {
    if !switches().0 {
        return None;
    }
    let memo = current(snapshot)?;
    let addr = subplan as *const LogicalPlan as usize;
    let names = {
        let mut plans = memo.plans.lock().ok()?;
        let plan = plans.entry(addr).or_insert_with(|| PlanMemo {
            names: analyse(subplan, extra),
            keyed: 0,
            hits: 0,
        });
        if plan.keyed >= MEMO_PROBATION && plan.hits.saturating_mul(16) < plan.keyed {
            return None;
        }
        plan.keyed = plan.keyed.saturating_add(1);
        plan.names.clone()?
    };
    let values: Vec<Option<RuntimeValue>> =
        names.iter().map(|name| row.get(name).cloned()).collect();
    Some(MemoKey {
        plan: addr,
        kind,
        hash: values_hash(&values),
        values,
    })
}

/// Hash of imported binding values that equal values share (callers
/// confirm a match with `==`).
pub(crate) fn values_hash(values: &[Option<RuntimeValue>]) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    for value in values {
        match value {
            None => 0u8.hash(&mut hasher),
            Some(v) => {
                1u8.hash(&mut hasher);
                fingerprint(v, &mut hasher);
            }
        }
    }
    hasher.finish()
}

/// The memoised answer for `key`, if any.
pub(crate) fn lookup(snapshot: &Snapshot<'_>, key: &MemoKey) -> Option<Memoised> {
    let memo = current(snapshot)?;
    let entries = memo.entries.lock().ok()?;
    let bucket = entries.get(&(key.plan, key.kind, key.hash))?;
    let found = bucket
        .iter()
        .find(|(values, _)| *values == key.values)
        .map(|(_, answer)| answer.clone());
    drop(entries);
    if found.is_some() {
        MEMO_HITS.fetch_add(1, Ordering::Relaxed);
        if let Some(plan) = memo
            .plans
            .lock()
            .ok()
            .as_mut()
            .and_then(|p| p.get_mut(&key.plan))
        {
            plan.hits = plan.hits.saturating_add(1);
        }
    }
    found
}

/// Count a row that took the answer of a run already in flight for an
/// equal key (3.8): a hit for the hit-rate probation, like a memo hit.
pub(crate) fn record_shared(snapshot: &Snapshot<'_>, key: &MemoKey) {
    let Some(memo) = current(snapshot) else {
        return;
    };
    MEMO_HITS.fetch_add(1, Ordering::Relaxed);
    let plans = memo.plans.lock();
    if let Ok(mut plans) = plans {
        if let Some(plan) = plans.get_mut(&key.plan) {
            plan.hits = plan.hits.saturating_add(1);
        }
    }
}

/// Keep `answer` for `key` while the memo has room.
pub(crate) fn store(snapshot: &Snapshot<'_>, key: MemoKey, answer: Memoised) {
    let Some(memo) = current(snapshot) else {
        return;
    };
    // 3.8: the memo's room is counted as in 3.7, every node value in
    // full for each holder, so what the memo admits does not change with
    // the node ledger.
    let answer_bytes = match &answer {
        Memoised::Exists(_) => 0,
        Memoised::Rows(rows) => super::memory::estimate_row_vec_bytes_per_holder(rows),
        Memoised::List(list) => super::memory::estimate_values_bytes_per_holder(list),
    };
    let key_bytes = key
        .values
        .iter()
        .flatten()
        .map(super::memory::estimate_value_bytes_per_holder)
        .sum::<usize>();
    if !memo.admit(answer_bytes + key_bytes + 64) {
        return;
    }
    let Ok(mut entries) = memo.entries.lock() else {
        return;
    };
    let bucket = entries.entry((key.plan, key.kind, key.hash)).or_default();
    if bucket.iter().any(|(values, _)| *values == key.values) {
        return;
    }
    bucket.push((key.values, answer));
    MEMO_STORES.fetch_add(1, Ordering::Relaxed);
}

/// Identity-level hash of a value; equal values hash equally (the memo
/// confirms a hit with full equality).
fn fingerprint<H: Hasher>(value: &RuntimeValue, h: &mut H) {
    std::mem::discriminant(value).hash(h);
    match value {
        RuntimeValue::Null => {}
        RuntimeValue::Bool(b) => b.hash(h),
        RuntimeValue::Integer(i) => i.hash(h),
        RuntimeValue::Float(f) => f.to_bits().hash(h),
        RuntimeValue::String(s) => s.hash(h),
        RuntimeValue::List(items) => {
            items.len().hash(h);
            for item in items {
                fingerprint(item, h);
            }
        }
        RuntimeValue::Map(map) => {
            map.len().hash(h);
            for (k, v) in map {
                k.hash(h);
                fingerprint(v, h);
            }
        }
        RuntimeValue::Node(node) => node.id.hash(h),
        RuntimeValue::Rel(rel) => {
            rel.edge_type.hash(h);
            rel.src.hash(h);
            rel.dst.hash(h);
            rel.ordinal.hash(h);
        }
        RuntimeValue::Date(d) => d.hash(h),
        RuntimeValue::DateTime(t) => t.hash(h),
        _ => {}
    }
}

/// The bindings a run of `subplan` imports from its row, or `None` when the
/// subplan must run for every row: it imports nothing, calls a procedure,
/// writes, or may call a function whose value changes between calls.
fn analyse(
    subplan: &LogicalPlan,
    extra: Option<&crate::parser::Expression>,
) -> Option<Arc<[String]>> {
    let mut names = Vec::new();
    if !outer_bindings(subplan, true, &mut names) {
        return None;
    }
    names.sort();
    names.dedup();
    if names.is_empty() {
        return None;
    }
    let volatile = match extra {
        Some(extra) => debug_mentions_volatile(&[subplan, extra]),
        None => debug_mentions_volatile(&[subplan]),
    };
    if volatile {
        return None;
    }
    Some(names.into())
}

/// The bindings a correlated subplan reads from the row it runs for, or
/// `None` when it may read the row some other way (a procedure call).
pub(crate) fn imported_bindings(subplan: &LogicalPlan) -> Option<Vec<String>> {
    let mut names = Vec::new();
    outer_bindings(subplan, true, &mut names).then_some(names)
}

/// Collect the `Argument` bindings of `plan` that read the row it runs for
/// (`reads` = this subtree sees that row; a nested apply's subplan gets its
/// own). `false` when the plan holds an operator that rules a memo out.
fn outer_bindings(plan: &LogicalPlan, reads: bool, names: &mut Vec<String>) -> bool {
    match plan {
        LogicalPlan::Argument { bindings } => {
            if reads {
                names.extend(bindings.iter().cloned());
            }
            true
        }
        LogicalPlan::CallProcedure { .. }
        | LogicalPlan::Create { .. }
        | LogicalPlan::Merge { .. }
        | LogicalPlan::Set { .. }
        | LogicalPlan::Remove { .. }
        | LogicalPlan::Delete { .. }
        | LogicalPlan::Foreach { .. } => false,
        LogicalPlan::SemiApply { input, subplan, .. }
        | LogicalPlan::Apply { input, subplan, .. }
        | LogicalPlan::PatternList { input, subplan, .. } => {
            outer_bindings(input, reads, names) && outer_bindings(subplan, false, names)
        }
        other => other
            .children()
            .into_iter()
            .all(|child| outer_bindings(child, reads, names)),
    }
}

/// Whether a plan's debug text names a function whose value may differ
/// between two calls in one statement. Conservative: a variable or label of
/// one of these names only turns the memo off.
fn mentions_volatile(text: &str) -> bool {
    let mut scan = VolatileScan::default();
    let _ = fmt::Write::write_str(&mut scan, text);
    scan.found
}

/// [`mentions_volatile`] of the `Debug` texts of `parts` one after the
/// other (as of their concatenation), without building the text: the
/// formatter writes into [`VolatileScan`], which stops it at the first
/// match. Statements that stream a chain ask this for every expression of
/// the stages above it each time they run (once per outer row in a nested
/// read), where building, lowercasing and searching the text cost about 2 %
/// of the statement.
fn debug_mentions_volatile(parts: &[&dyn fmt::Debug]) -> bool {
    let mut scan = VolatileScan::default();
    for part in parts {
        if fmt::write(&mut scan, format_args!("{part:?}")).is_err() {
            break;
        }
    }
    scan.found
}

/// Names that [`mentions_volatile`] looks for between two double quotes
/// (lowercase ASCII, so the text is compared case-blind).
const VOLATILE_QUOTED: [&[u8]; 8] = [
    b"rand",
    b"randomuuid",
    b"timestamp",
    b"date",
    b"datetime",
    b"localdatetime",
    b"time",
    b"localtime",
];
/// Looked for anywhere ([`mentions_volatile`]).
const VOLATILE_ANYWHERE: &[u8] = b"realtime";

/// A `fmt::Write` sink that answers [`mentions_volatile`] for the text
/// written into it, byte by byte: the text contains `"name"` for one of
/// [`VOLATILE_QUOTED`] exactly when the bytes between two consecutive
/// double quotes are that name (the names hold no quote), and contains
/// [`VOLATILE_ANYWHERE`] when its matcher reaches the end (the word has no
/// prefix that is also its suffix, so a mismatch restarts at an `r` or at
/// nothing). ASCII letters are lowered as `to_ascii_lowercase` does; other
/// bytes, UTF-8 ones among them, never match. Answers `Err` once it found
/// a match, which stops the formatter.
#[derive(Default)]
struct VolatileScan {
    /// Lowered bytes since the last double quote (the longest name fits).
    segment: [u8; 16],
    len: usize,
    /// A double quote was seen (`segment` follows one).
    open: bool,
    /// The segment outgrew `segment`: it is no name.
    long: bool,
    /// Bytes of [`VOLATILE_ANYWHERE`] matched so far.
    anywhere: usize,
    found: bool,
}

impl fmt::Write for VolatileScan {
    fn write_str(&mut self, text: &str) -> fmt::Result {
        if self.found {
            return Err(fmt::Error);
        }
        for byte in text.bytes() {
            let byte = byte.to_ascii_lowercase();
            self.anywhere = if byte == VOLATILE_ANYWHERE[self.anywhere] {
                self.anywhere + 1
            } else if byte == VOLATILE_ANYWHERE[0] {
                1
            } else {
                0
            };
            if self.anywhere == VOLATILE_ANYWHERE.len() {
                self.found = true;
                return Err(fmt::Error);
            }
            if byte == b'"' {
                if self.open && !self.long && VOLATILE_QUOTED.contains(&&self.segment[..self.len]) {
                    self.found = true;
                    return Err(fmt::Error);
                }
                self.open = true;
                self.len = 0;
                self.long = false;
            } else if self.open && !self.long {
                if self.len < self.segment.len() {
                    self.segment[self.len] = byte;
                    self.len += 1;
                } else {
                    self.long = true;
                }
            }
        }
        Ok(())
    }
}

/// Whether `expr` may call a function whose value changes between calls
/// (see [`mentions_volatile`]).
pub(crate) fn volatile_expression(expr: &crate::parser::Expression) -> bool {
    debug_mentions_volatile(&[expr])
}

// ─── id-only chain walks (3.7, `exec::id_chain`) ────────────────────────

/// The statement's walk of the chain `signature` from `start`, if kept.
pub(crate) fn chain_lookup(
    snapshot: &Snapshot<'_>,
    signature: &str,
    start: NodeId,
) -> Option<Arc<super::id_chain::Walked>> {
    if !switches().0 {
        return None;
    }
    let memo = current(snapshot)?;
    let mut chains = memo.chains.lock().ok()?;
    chains.of(signature).get(&start).cloned()
}

/// Keep the walk of the chain `signature` from `start` while the memo has
/// room.
pub(crate) fn chain_store(
    snapshot: &Snapshot<'_>,
    signature: &str,
    start: NodeId,
    walked: Arc<super::id_chain::Walked>,
) {
    if !switches().0 {
        return;
    }
    let Some(memo) = current(snapshot) else {
        return;
    };
    if !memo.admit(walked.bytes().saturating_add(32)) {
        return;
    }
    if let Ok(mut chains) = memo.chains.lock() {
        chains.of(signature).entry(start).or_insert(walked);
    };
}

/// The statement's earlier answers to `question` (label membership) for
/// `ids`, `None` per id it has none for; `None` without a memo.
pub(crate) fn members_lookup(
    snapshot: &Snapshot<'_>,
    question: &str,
    ids: &[NodeId],
) -> Option<Vec<Option<bool>>> {
    if !switches().0 {
        return None;
    }
    let memo = current(snapshot)?;
    let mut members = memo.members.lock().ok()?;
    let known = members.of(question);
    Some(ids.iter().map(|id| known.get(id).copied()).collect())
}

/// Keep label-membership answers to `question` while the memo has room.
pub(crate) fn members_store(snapshot: &Snapshot<'_>, question: &str, answers: &[(NodeId, bool)]) {
    if !switches().0 || answers.is_empty() {
        return;
    }
    let Some(memo) = current(snapshot) else {
        return;
    };
    if !memo.admit(answers.len().saturating_mul(32)) {
        return;
    }
    if let Ok(mut members) = memo.members.lock() {
        members.of(question).extend(answers.iter().copied());
    };
}

/// The statement's earlier endpoint bindings for `question` (labels and
/// projection) of `ids`: per id `None` when unknown, `Some(None)` when the
/// node does not qualify. `None` without a memo.
pub(crate) fn values_lookup(
    snapshot: &Snapshot<'_>,
    question: &str,
    ids: &[NodeId],
) -> Option<Vec<Option<Option<RuntimeValue>>>> {
    if !switches().0 {
        return None;
    }
    let memo = current(snapshot)?;
    let mut values = memo.values.lock().ok()?;
    let known = values.of(question);
    Some(ids.iter().map(|id| known.get(id).cloned()).collect())
}

/// Keep endpoint bindings for `question` while the memo has room.
pub(crate) fn values_store(
    snapshot: &Snapshot<'_>,
    question: &str,
    values: Vec<(NodeId, Option<RuntimeValue>)>,
) {
    if !switches().0 || values.is_empty() {
        return;
    }
    let Some(memo) = current(snapshot) else {
        return;
    };
    let bytes: usize = values
        .iter()
        .map(|(_, v)| {
            48 + v
                .as_ref()
                .map_or(0, super::memory::estimate_value_bytes_per_holder)
        })
        .sum();
    if !memo.admit(bytes) {
        return;
    }
    if let Ok(mut kept) = memo.values.lock() {
        kept.of(question).extend(values);
    };
}

// ─── bound-end edge probes ─────────────────────────────────────────────

/// How the walker reads one endpoint's partners for a bound-end set.
pub(crate) type PartnerRead<'a> =
    futures::future::BoxFuture<'a, Result<Vec<namidb_storage::EdgeView>, super::walker::ExecError>>;

/// Whether the bound-end set of `end` (over `edge_type`, relationships seen
/// from `end` in direction `dir`) proves that no such relationship joins
/// `end` and `partner`. Counts the probe; once [`BOUND_END_THRESHOLD`]
/// probes have asked about the same endpoint, reads its partners once with
/// `read` (direction-coded `dir`, see the caller).
pub(crate) async fn proves_no_edge<'a>(
    snapshot: &Snapshot<'_>,
    edge_type: &str,
    dir: u8,
    end: NodeId,
    partner: NodeId,
    read: impl FnOnce() -> PartnerRead<'a>,
) -> Result<bool, super::walker::ExecError> {
    if !switches().1 {
        return Ok(false);
    }
    let Some(memo) = current(snapshot) else {
        return Ok(false);
    };
    let key: EndKey = (edge_type.to_string(), dir, end);
    {
        let Ok(mut ends) = memo.ends.lock() else {
            return Ok(false);
        };
        let state = ends.entry(key.clone()).or_insert(BoundEnd::Counting(0));
        match state {
            BoundEnd::Ready(set) => {
                let skip = !set.contains(&partner);
                if skip {
                    END_SKIPS.fetch_add(1, Ordering::Relaxed);
                }
                return Ok(skip);
            }
            BoundEnd::Loading | BoundEnd::TooLarge => return Ok(false),
            BoundEnd::Counting(n) => {
                *n += 1;
                if *n < BOUND_END_THRESHOLD {
                    return Ok(false);
                }
                *state = BoundEnd::Loading;
            }
        }
    }
    let loaded = read().await;
    let edges = match loaded {
        Ok(edges) => edges,
        Err(err) => {
            if let Ok(mut ends) = memo.ends.lock() {
                ends.insert(key, BoundEnd::TooLarge);
            }
            return Err(err);
        }
    };
    let next = if edges.len() > BOUND_END_MAX_PARTNERS
        || !memo.admit(edges.len().saturating_mul(24).saturating_add(64))
    {
        BoundEnd::TooLarge
    } else {
        let set: HashSet<NodeId> = edges
            .iter()
            .map(|e| if e.src == end { e.dst } else { e.src })
            .collect();
        END_SETS.fetch_add(1, Ordering::Relaxed);
        BoundEnd::Ready(Arc::new(set))
    };
    let skip = matches!(&next, BoundEnd::Ready(set) if !set.contains(&partner));
    if skip {
        END_SKIPS.fetch_add(1, Ordering::Relaxed);
    }
    if let Ok(mut ends) = memo.ends.lock() {
        ends.insert(key, next);
    }
    Ok(skip)
}

#[cfg(test)]
mod volatile_scan_tests {
    use super::*;

    /// What [`mentions_volatile`] answered before it streamed: lowercase
    /// the whole text, then search it.
    fn reference(text: &str) -> bool {
        let lower = text.to_ascii_lowercase();
        [
            "\"rand\"",
            "\"randomuuid\"",
            "\"timestamp\"",
            "\"date\"",
            "\"datetime\"",
            "\"localdatetime\"",
            "\"time\"",
            "\"localtime\"",
            "realtime",
        ]
        .iter()
        .any(|needle| lower.contains(needle))
    }

    /// Feed `text` in pieces cut at `cuts` (byte offsets on char
    /// boundaries), as a formatter does.
    fn streamed(text: &str, cuts: &[usize]) -> bool {
        let mut scan = VolatileScan::default();
        let mut at = 0;
        for &cut in cuts.iter().chain(std::iter::once(&text.len())) {
            let cut = cut.clamp(at, text.len());
            if !text.is_char_boundary(cut) {
                continue;
            }
            if fmt::Write::write_str(&mut scan, &text[at..cut]).is_err() {
                break;
            }
            at = cut;
        }
        scan.found
    }

    #[test]
    fn the_streamed_scan_answers_as_the_text_search() {
        let mut texts: Vec<String> = [
            "",
            "rand",
            "\"rand\"",
            "\"RAND\"",
            "\"Rand\"\"",
            "x\"rand\"y",
            "\"rand",
            "rand\"",
            "\"\"rand\"\"",
            "\"randomuuid\"",
            "\"random\"",
            "\"date\"time\"",
            "\"datetime.realtime\"",
            "\"datetime.transaction\"",
            "\"datetime.statement\"",
            "rrealtime",
            "reaLTIme",
            "realtim",
            "realrealtime",
            "\"localdatetime\"",
            "\"localdatetimex\"",
            "\"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\"date\"",
            "\"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\"",
            "\"d\u{e9}te\"",
            "\"time\u{2019}\"",
            "\\\"rand\\\"",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        // Debug texts of parsed statements, as the executor formats them.
        for src in [
            "MATCH (n) WHERE n.x = rand() RETURN n",
            "MATCH (n) RETURN datetime() AS d, n.date AS e",
            "MATCH (n:Date {time: 1}) RETURN n.timestamp",
            "MATCH (a)-[:KNOWS]->(b) WHERE b.name = 'rand' RETURN b",
            "MATCH (a)-[:KNOWS]->(b) WHERE b.name = 'x\"rand\"y' RETURN b",
            "MATCH (a)-[:KNOWS*1..3]->(b) RETURN count(b), localtime.realtime()",
            "MATCH (p:Person {id: $id})-[:KNOWS]-(f) RETURN f.firstName, f.lastName",
        ] {
            let query = crate::parser::parse(src).expect("parses");
            texts.push(format!("{query:?}"));
        }
        // Pseudo-random texts over the bytes that matter.
        let alphabet: Vec<char> = "\"\\randomuidtesplcRANDOMTIMEx \u{e9}".chars().collect();
        let mut state: u64 = 0x2545_f491_4f6c_dd1d;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for _ in 0..20_000 {
            let len = (next() % 40) as usize;
            texts.push(
                (0..len)
                    .map(|_| alphabet[(next() as usize) % alphabet.len()])
                    .collect(),
            );
        }
        for text in &texts {
            let want = reference(text);
            assert_eq!(mentions_volatile(text), want, "whole: {text:?}");
            let cuts: Vec<usize> = (0..4)
                .map(|_| (next() as usize) % (text.len() + 1))
                .collect();
            let mut cuts = cuts;
            cuts.sort_unstable();
            assert_eq!(streamed(text, &cuts), want, "cut at {cuts:?}: {text:?}");
            let every: Vec<usize> = (0..=text.len()).collect();
            assert_eq!(streamed(text, &every), want, "byte by byte: {text:?}");
        }
    }

    #[test]
    fn debug_parts_answer_as_their_concatenated_text() {
        let query = crate::parser::parse("MATCH (n) WHERE n.v = rand() RETURN n").expect("parses");
        let quiet = crate::parser::parse("MATCH (n) RETURN n.v").expect("parses");
        for (parts, text) in [
            (vec![&query as &dyn fmt::Debug], format!("{query:?}")),
            (vec![&quiet as &dyn fmt::Debug], format!("{quiet:?}")),
            (
                vec![&quiet as &dyn fmt::Debug, &query],
                format!("{quiet:?}{query:?}"),
            ),
            (
                vec![&"\"da" as &dyn fmt::Debug, &"te\""],
                format!("{:?}{:?}", "\"da", "te\""),
            ),
            (
                vec![&"real" as &dyn fmt::Debug, &"time"],
                format!("{:?}{:?}", "real", "time"),
            ),
        ] {
            assert_eq!(debug_mentions_volatile(&parts), reference(&text), "{text}");
        }
        assert!(debug_mentions_volatile(&[&query]));
        assert!(!debug_mentions_volatile(&[&quiet]));
    }
}

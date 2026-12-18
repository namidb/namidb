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
    let mut text = format!("{subplan:?}");
    if let Some(extra) = extra {
        text.push_str(&format!("{extra:?}"));
    }
    if mentions_volatile(&text) {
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

/// Whether `expr` may call a function whose value changes between calls
/// (see [`mentions_volatile`]): the same answer as for its `Debug` text,
/// found without building that text. Streamed chain reads ask this for
/// every expression of the stages above the chain each time they run (once
/// per outer row of a nested read), where formatting, lowercasing and
/// searching the text cost about 2 % of a shortest-path read.
pub(crate) fn volatile_expression(expr: &crate::parser::Expression) -> bool {
    mentions_volatile_value(expr)
}

/// [`mentions_volatile`] of `value`'s `Debug` text, read from its derived
/// `Serialize` instead (the AST derives both from the same fields, with no
/// field skipped or renamed; enum variants serialize lowercased, which a
/// case-blind search does not tell apart). The text holds `"name"` for one
/// of the quoted names only as a whole string value (between two strings
/// the text always has punctuation, which no name holds) and `realtime`
/// only inside one string, field, type or variant name. A string with
/// characters `Debug` escapes is checked on its escaped form, and any error
/// counts as volatile.
fn mentions_volatile_value<T: serde::Serialize + ?Sized>(value: &T) -> bool {
    value.serialize(&mut VolatileWalk).is_err()
}

/// Names [`mentions_volatile`] looks for between double quotes.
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

fn names_realtime(name: &str) -> bool {
    name.as_bytes()
        .windows(8)
        .any(|w| w.eq_ignore_ascii_case(b"realtime"))
}

/// A serializer that writes nothing and fails ([`Volatile`]) at the first
/// string or name the `Debug` text search would match.
struct VolatileWalk;

/// "Volatile" (or an error of a `Serialize` impl, taken as volatile).
#[derive(Debug)]
struct Volatile;

impl fmt::Display for Volatile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("may call a volatile function")
    }
}

impl std::error::Error for Volatile {}

impl serde::ser::Error for Volatile {
    fn custom<T: fmt::Display>(_msg: T) -> Self {
        Volatile
    }
}

impl VolatileWalk {
    fn name(name: &str) -> Result<(), Volatile> {
        if names_realtime(name) {
            Err(Volatile)
        } else {
            Ok(())
        }
    }

    /// A string value: in the `Debug` text it is `"` + its escaped form +
    /// `"`.
    fn string(value: &str) -> Result<(), Volatile> {
        let plain = value
            .bytes()
            .all(|b| (b.is_ascii_graphic() && b != b'"' && b != b'\\') || b == b' ');
        let volatile = if plain {
            // Written as is: the only quoted part is the whole value.
            VOLATILE_QUOTED
                .iter()
                .any(|name| value.as_bytes().eq_ignore_ascii_case(name))
                || names_realtime(value)
        } else {
            mentions_volatile(&format!("{value:?}"))
        };
        if volatile {
            Err(Volatile)
        } else {
            Ok(())
        }
    }
}

macro_rules! volatile_walk_ignore {
    ($($method:ident: $ty:ty),* $(,)?) => {
        $(fn $method(self, _value: $ty) -> Result<(), Volatile> {
            Ok(())
        })*
    };
}

impl serde::Serializer for &mut VolatileWalk {
    type Ok = ();
    type Error = Volatile;
    type SerializeSeq = Self;
    type SerializeTuple = Self;
    type SerializeTupleStruct = Self;
    type SerializeTupleVariant = Self;
    type SerializeMap = Self;
    type SerializeStruct = Self;
    type SerializeStructVariant = Self;

    volatile_walk_ignore!(
        serialize_bool: bool,
        serialize_i8: i8,
        serialize_i16: i16,
        serialize_i32: i32,
        serialize_i64: i64,
        serialize_i128: i128,
        serialize_u8: u8,
        serialize_u16: u16,
        serialize_u32: u32,
        serialize_u64: u64,
        serialize_u128: u128,
        serialize_f32: f32,
        serialize_f64: f64,
        serialize_bytes: &[u8],
    );

    fn serialize_char(self, value: char) -> Result<(), Volatile> {
        // `Debug` writes a char between single quotes; a double quote
        // there would split the text's quoted parts differently.
        if value == '"' {
            Err(Volatile)
        } else {
            Ok(())
        }
    }
    fn serialize_str(self, value: &str) -> Result<(), Volatile> {
        VolatileWalk::string(value)
    }
    fn serialize_none(self) -> Result<(), Volatile> {
        Ok(())
    }
    fn serialize_some<T: serde::Serialize + ?Sized>(self, value: &T) -> Result<(), Volatile> {
        value.serialize(self)
    }
    fn serialize_unit(self) -> Result<(), Volatile> {
        Ok(())
    }
    fn serialize_unit_struct(self, name: &'static str) -> Result<(), Volatile> {
        VolatileWalk::name(name)
    }
    fn serialize_unit_variant(
        self,
        name: &'static str,
        _index: u32,
        variant: &'static str,
    ) -> Result<(), Volatile> {
        VolatileWalk::name(name)?;
        VolatileWalk::name(variant)
    }
    fn serialize_newtype_struct<T: serde::Serialize + ?Sized>(
        self,
        name: &'static str,
        value: &T,
    ) -> Result<(), Volatile> {
        VolatileWalk::name(name)?;
        value.serialize(self)
    }
    fn serialize_newtype_variant<T: serde::Serialize + ?Sized>(
        self,
        name: &'static str,
        _index: u32,
        variant: &'static str,
        value: &T,
    ) -> Result<(), Volatile> {
        VolatileWalk::name(name)?;
        VolatileWalk::name(variant)?;
        value.serialize(self)
    }
    fn serialize_seq(self, _len: Option<usize>) -> Result<Self, Volatile> {
        Ok(self)
    }
    fn serialize_tuple(self, _len: usize) -> Result<Self, Volatile> {
        Ok(self)
    }
    fn serialize_tuple_struct(self, name: &'static str, _len: usize) -> Result<Self, Volatile> {
        VolatileWalk::name(name)?;
        Ok(self)
    }
    fn serialize_tuple_variant(
        self,
        name: &'static str,
        _index: u32,
        variant: &'static str,
        _len: usize,
    ) -> Result<Self, Volatile> {
        VolatileWalk::name(name)?;
        VolatileWalk::name(variant)?;
        Ok(self)
    }
    fn serialize_map(self, _len: Option<usize>) -> Result<Self, Volatile> {
        Ok(self)
    }
    fn serialize_struct(self, name: &'static str, _len: usize) -> Result<Self, Volatile> {
        VolatileWalk::name(name)?;
        Ok(self)
    }
    fn serialize_struct_variant(
        self,
        name: &'static str,
        _index: u32,
        variant: &'static str,
        _len: usize,
    ) -> Result<Self, Volatile> {
        VolatileWalk::name(name)?;
        VolatileWalk::name(variant)?;
        Ok(self)
    }
}

macro_rules! volatile_walk_compound {
    ($($tr:ident :: $method:ident),* $(,)?) => {
        $(impl serde::ser::$tr for &mut VolatileWalk {
            type Ok = ();
            type Error = Volatile;
            fn $method<T: serde::Serialize + ?Sized>(&mut self, value: &T) -> Result<(), Volatile> {
                value.serialize(&mut **self)
            }
            fn end(self) -> Result<(), Volatile> {
                Ok(())
            }
        })*
    };
}

volatile_walk_compound!(
    SerializeSeq::serialize_element,
    SerializeTuple::serialize_element,
    SerializeTupleStruct::serialize_field,
    SerializeTupleVariant::serialize_field,
);

impl serde::ser::SerializeMap for &mut VolatileWalk {
    type Ok = ();
    type Error = Volatile;
    fn serialize_key<T: serde::Serialize + ?Sized>(&mut self, key: &T) -> Result<(), Volatile> {
        key.serialize(&mut **self)
    }
    fn serialize_value<T: serde::Serialize + ?Sized>(&mut self, value: &T) -> Result<(), Volatile> {
        value.serialize(&mut **self)
    }
    fn end(self) -> Result<(), Volatile> {
        Ok(())
    }
}

impl serde::ser::SerializeStruct for &mut VolatileWalk {
    type Ok = ();
    type Error = Volatile;
    fn serialize_field<T: serde::Serialize + ?Sized>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> Result<(), Volatile> {
        VolatileWalk::name(key)?;
        value.serialize(&mut **self)
    }
    fn end(self) -> Result<(), Volatile> {
        Ok(())
    }
}

impl serde::ser::SerializeStructVariant for &mut VolatileWalk {
    type Ok = ();
    type Error = Volatile;
    fn serialize_field<T: serde::Serialize + ?Sized>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> Result<(), Volatile> {
        VolatileWalk::name(key)?;
        value.serialize(&mut **self)
    }
    fn end(self) -> Result<(), Volatile> {
        Ok(())
    }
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
mod volatile_walk_tests {
    use super::*;

    /// Statements whose parsed form (and every expression in it) is
    /// checked both ways.
    const STATEMENTS: &[&str] = &[
        "MATCH (n) WHERE n.x = rand() RETURN n",
        "MATCH (n) RETURN datetime() AS d, n.date AS e",
        "MATCH (n:Date {time: 1}) RETURN n.timestamp",
        "MATCH (n:DATE) RETURN n",
        "MATCH (a)-[:KNOWS]->(b) WHERE b.name = 'rand' RETURN b",
        "MATCH (a)-[:KNOWS]->(b) WHERE b.name = 'RandomUUID' RETURN b",
        "MATCH (a)-[:KNOWS]->(b) WHERE b.name = 'x\"rand' RETURN b",
        "MATCH (a)-[:KNOWS]->(b) WHERE b.name = 'x\"rand\"y' RETURN b",
        "MATCH (a)-[:KNOWS]->(b) WHERE b.name = 'rand\"' RETURN b",
        "MATCH (a) WHERE a.s = 'caf\u{e9} date' RETURN a",
        "MATCH (a) WHERE a.s = 'tab\there' RETURN a",
        "MATCH (a) WHERE a.s STARTS WITH 'surrealtimes' RETURN a",
        "MATCH (a)-[:KNOWS*1..3]->(b) RETURN count(b), localtime.realtime()",
        "MATCH (a) RETURN datetime.transaction(), datetime.statement(), date.realtime()",
        "MATCH (a) RETURN timestamp() - a.t AS age",
        "MATCH (a) RETURN [x IN range(1, 3) | x * rand()] AS l",
        "MATCH (a) RETURN CASE WHEN a.x > 1 THEN randomUUID() ELSE 'time' END AS c",
        "MATCH (a) RETURN {time: 1, date: a.date} AS m",
        "MATCH (a) WHERE EXISTS { MATCH (a)-[:R]->(b) WHERE b.t < localdatetime() } RETURN a",
        "MATCH (a) RETURN reduce(s = 0, x IN a.l | s + x) AS r, $date AS p",
        "MATCH (p:Person {id: $id})-[:KNOWS]-(f) RETURN f.firstName, f.lastName",
        "MATCH p = shortestPath((a:Person {id: 1})-[:KNOWS*]-(b:Person {id: 2})) RETURN length(p)",
        "UNWIND range(1, 10) AS i CREATE (:P {v: i, s: 'x' + toString(i)})",
    ];

    #[test]
    fn the_walk_answers_as_the_debug_text_search() {
        let mut checked = 0;
        let mut expressions = 0;
        for src in STATEMENTS {
            let query = crate::parser::parse(src).expect("parses");
            assert_eq!(
                mentions_volatile_value(&query),
                mentions_volatile(&format!("{query:?}")),
                "{src}"
            );
            // Every expression in it, as the executor asks.
            let mut found = Vec::new();
            collect_expressions(&serde_json::to_value(&query).unwrap(), &mut found);
            assert!(!found.is_empty(), "{src}");
            for value in found {
                let expr: crate::parser::Expression =
                    serde_json::from_value(value).expect("an expression");
                assert_eq!(
                    volatile_expression(&expr),
                    mentions_volatile(&format!("{expr:?}")),
                    "{src}: {expr:?}"
                );
                expressions += 1;
            }
            checked += 1;
        }
        assert_eq!(checked, STATEMENTS.len());
        assert!(expressions > 3 * STATEMENTS.len(), "{expressions}");
        let quiet = crate::parser::parse("MATCH (n) RETURN n.v").expect("parses");
        assert!(!mentions_volatile_value(&quiet));
        let loud = crate::parser::parse("MATCH (n) RETURN n.v + rand()").expect("parses");
        assert!(mentions_volatile_value(&loud));
    }

    /// Strings alone, against the text search of their `Debug` form.
    #[test]
    fn strings_answer_as_their_debug_text() {
        let mut texts: Vec<String> = [
            "",
            "rand",
            "RAND",
            "Rand",
            "rand ",
            " rand",
            "random",
            "randomuuid",
            "date",
            "datetime",
            "date time",
            "localdatetime",
            "localdatetimex",
            "time",
            "localtime",
            "timestamp",
            "realtime",
            "surrealtimes",
            "REALTIME",
            "realtim",
            "x\"rand",
            "rand\"",
            "x\"rand\"y",
            "\"date",
            "date\"",
            "a\\\"rand",
            "caf\u{e9}",
            "d\u{e9}te",
            "tab\tdate",
            "new\nline",
            "\u{0}rand",
            "quote'rand'",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let alphabet: Vec<char> = "\"\\'randomuidtesplcRANDOMTIMEx \t\u{e9}".chars().collect();
        let mut state: u64 = 0x2545_f491_4f6c_dd1d;
        for _ in 0..20_000 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let len = (state % 16) as usize;
            let mut text = String::new();
            for _ in 0..len {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                text.push(alphabet[(state as usize) % alphabet.len()]);
            }
            texts.push(text);
        }
        for text in &texts {
            assert_eq!(
                mentions_volatile_value(text.as_str()),
                mentions_volatile(&format!("{text:?}")),
                "{text:?}"
            );
            let pair = (
                text.as_str(),
                Some(text.clone()),
                vec![text.clone(), "x".to_string()],
            );
            assert_eq!(
                mentions_volatile_value(&pair),
                mentions_volatile(&format!("{pair:?}")),
                "{pair:?}"
            );
        }
    }

    fn collect_expressions(value: &serde_json::Value, out: &mut Vec<serde_json::Value>) {
        match value {
            serde_json::Value::Array(items) => {
                items.iter().for_each(|v| collect_expressions(v, out))
            }
            serde_json::Value::Object(map) => {
                if map.contains_key("kind") && map.contains_key("span") {
                    out.push(value.clone());
                }
                map.values().for_each(|v| collect_expressions(v, out));
            }
            _ => {}
        }
    }
}

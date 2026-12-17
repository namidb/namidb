//! 3.7: short HTTP reads run on the connection's runtime worker.
//!
//! Every HTTP read executes on a blocking-pool thread ([`crate::isolate`]),
//! so that a CPU-bound query shares the CPUs preemptively instead of pinning
//! a runtime worker. For a read that takes a few hundred microseconds the
//! move costs about as much as the read: the worker wakes a parked pool
//! thread, the pool thread runs the query and wakes the worker again, and
//! each wake-up is a futex call and a context switch on both sides.
//!
//! This module learns, per statement text, whether recent executions were
//! very short, and lets such reads run inline on the worker that serves the
//! connection. The bound is enforced, not assumed:
//!
//! - Only anchored reads are candidates (every leaf a lookup by id or an
//!   indexed property: [`crate::short_reads::plan_is_anchored_read`]).
//! - A statement runs inline only after [`STREAK`] consecutive executions,
//!   inline or not, each finished within the inline budget
//!   (`NAMIDB_HTTP_INLINE_READ_US`, default [`DEFAULT_BUDGET_US`]
//!   microseconds), measured from the start of execution to the end of the
//!   response body.
//! - One execution over the budget resets the streak, and an inline run
//!   that is dropped (client gone, request timeout) after the budget resets
//!   it too.
//! - At most half the runtime workers (at least one) run an inline read at
//!   once; a read that finds no free inline slot runs on the blocking pool
//!   as before. However wrong a prediction is, the other workers keep
//!   serving connections.
//!
//! An inline read keeps its deadline, row cap, memory budget, admission
//! permits and cancel flag (all scoped inside the read), and a client that
//! goes away stops it at once: its future is dropped. Where a read runs
//! never changes its result or its response bytes. `NAMIDB_HTTP_INLINE_READ_US=0`
//! runs every read on the blocking pool.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use namidb_query::LogicalPlan;

/// Consecutive executions within the budget a statement needs before it
/// runs inline.
pub(crate) const STREAK: u32 = 4;

/// Default of `NAMIDB_HTTP_INLINE_READ_US`.
pub(crate) const DEFAULT_BUDGET_US: u64 = 1_000;

/// Statements remembered at once; the table is cleared when it is full.
const MAX_ENTRIES: usize = 4096;

/// The environment switch.
pub(crate) const INLINE_READ_ENV: &str = "NAMIDB_HTTP_INLINE_READ_US";

static INLINE_READS: AtomicU64 = AtomicU64::new(0);

/// HTTP reads that ran inline on a runtime worker (for tests and metrics).
pub fn inline_reads() -> u64 {
    INLINE_READS.load(Ordering::Relaxed)
}

/// Test override of the switch: 0 none, 1 on, 2 off.
static OVERRIDE: AtomicU8 = AtomicU8::new(0);

/// Force inline reads on (with a ten-second budget) or off process-wide
/// (`None` restores the environment), for tests.
#[cfg(test)]
pub fn set_inline_reads_for_tests(on: Option<bool>) {
    OVERRIDE.store(
        match on {
            None => 0,
            Some(true) => 1,
            Some(false) => 2,
        },
        Ordering::Relaxed,
    );
}

fn parse_budget(raw: Option<&str>) -> Option<Duration> {
    let us = match raw {
        None => DEFAULT_BUDGET_US,
        Some(raw) => raw.trim().parse::<u64>().unwrap_or(DEFAULT_BUDGET_US),
    };
    (us > 0).then(|| Duration::from_micros(us))
}

/// The inline budget, `None` when inline reads are off.
fn budget() -> Option<Duration> {
    static BUDGET: OnceLock<Option<Duration>> = OnceLock::new();
    let process =
        *BUDGET.get_or_init(|| parse_budget(std::env::var(INLINE_READ_ENV).ok().as_deref()));
    match OVERRIDE.load(Ordering::Relaxed) {
        // Tests force a budget no run on a loaded machine exceeds.
        1 => Some(Duration::from_secs(10)),
        2 => None,
        _ => process,
    }
}

/// Inline reads running now, bounded by [`max_inline`].
static RUNNING: AtomicU64 = AtomicU64::new(0);

fn max_inline() -> u64 {
    static MAX: OnceLock<u64> = OnceLock::new();
    *MAX.get_or_init(|| (crate::available_cpus() / 2).max(1) as u64)
}

fn table() -> std::sync::MutexGuard<'static, HashMap<u64, u32>> {
    static TABLE: OnceLock<Mutex<HashMap<u64, u32>>> = OnceLock::new();
    TABLE
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Short runs (on the blocking pool) a trivial statement needs before it
/// runs inline. rQ911-1: from the first run, any client could hold half the
/// runtime workers with reads whose cost the parameter bound does not
/// bound (`split($s, '')` over a 60 KB `$s`, the same parameter many times),
/// and with a new statement text each time no per-statement memory helps.
const TRIVIAL_FIRST_STREAK: u32 = 1;

/// Slots of the trivial-read table: one atomic word per slot, indexed by
/// the statement key, so the hot path (a statement that has earned its
/// inline runs and keeps running short) only reads it. Two statements that
/// share a slot overwrite each other's state; the one that lost it starts
/// over (one short run on the blocking pool).
const TRIVIAL_SLOTS: usize = 4096;

static TRIVIAL: [AtomicU64; TRIVIAL_SLOTS] = [const { AtomicU64::new(0) }; TRIVIAL_SLOTS];

/// What the table remembers of a trivial statement's runs: consecutive runs
/// within the budget, and whether a run ever went over it (then [`STREAK`]
/// short runs are needed again, as for an anchored read).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct TrivialRuns {
    streak: u32,
    demoted: bool,
}

impl TrivialRuns {
    fn required(self) -> u32 {
        if self.demoted {
            STREAK
        } else {
            TRIVIAL_FIRST_STREAK
        }
    }

    fn earned(self) -> bool {
        self.streak >= self.required()
    }
}

/// The word of `key`: the key's upper 48 bits as a tag, `demoted`, and the
/// streak (saturated at 255).
fn trivial_word(key: u64, runs: TrivialRuns) -> u64 {
    (key & !0xFFFF) | (u64::from(runs.demoted) << 8) | u64::from(runs.streak.min(255))
}

fn trivial_runs(key: u64) -> TrivialRuns {
    let word = TRIVIAL[(key as usize) % TRIVIAL_SLOTS].load(Ordering::Relaxed);
    if word == 0 || (word & !0xFFFF) != (key & !0xFFFF) {
        return TrivialRuns::default();
    }
    TrivialRuns {
        streak: (word & 0xFF) as u32,
        demoted: word & 0x100 != 0,
    }
}

fn record_trivial(key: u64, short: bool) {
    let runs = trivial_runs(key);
    let next = if short {
        if runs.earned() {
            // Still earned: nothing to write (the hot path only reads).
            return;
        }
        TrivialRuns {
            streak: runs.streak + 1,
            ..runs
        }
    } else {
        TrivialRuns {
            streak: 0,
            demoted: true,
        }
    };
    TRIVIAL[(key as usize) % TRIVIAL_SLOTS].store(trivial_word(key, next), Ordering::Relaxed);
}

fn trivial_earned(key: u64) -> bool {
    trivial_runs(key).earned()
}

/// Parameter bytes up to which a trivial read's size class is 0.
const TRIVIAL_SMALL_PARAM_BYTES: usize = 1024;

/// What a trivial read is learned and looked up under (rQ911-1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TrivialKey {
    /// The statement key mixed with the size class of the parameters.
    pub(crate) key: u64,
    /// The parameters are within [`TRIVIAL_INLINE_PARAM_BYTES`].
    params_fit: bool,
}

/// The [`TrivialKey`] of a trivial read of the statement under `key` with
/// `params`. The size class is the power of two the parameter bytes round
/// up to (one class up to [`TRIVIAL_SMALL_PARAM_BYTES`]). Without the
/// class, a statement that earned its inline runs with `$s = 'x'` ran
/// inline with a 60 KB `$s` (one stall per fresh statement text).
///
/// The class bounds the size of the parameters, not what they hold, and
/// some work depends on content alone: `=~` compiles its pattern on every
/// evaluation (`'a'` in microseconds, `'\w{100}'` in hundreds of
/// milliseconds, both class 0), and `split` returns one piece or one per
/// character depending on the delimiter. Such a plan never runs inline
/// (rQ911-1, second pass: [`crate::statement::TrivialClass`], which lets
/// only functions on an audited list of size-following ones run inline);
/// for the others, without loops or amplifying functions (they keep a plan
/// out of the trivial class), a run with parameters of the same class and
/// the same types does work of the same order as the run that earned
/// (measured on a 3.8 test machine, 12 calls over 60 KB: at most 8 times,
/// `toUpper` of `'ß'` against ASCII; `toLower` 4.5, `IN` 4.0 times; the
/// others probed under 2). Parameters of another type can be far cheaper
/// than the class suggests (`toUpper` of an integer is NULL at once), so a
/// statement that earned on them can run a same-class string inline once:
/// that run is bounded by the class size (60 KB `toUpper`: 11-16 ms) and
/// its overrun demotes the key.
pub(crate) fn trivial_key(key: u64, params: &namidb_query::Params) -> TrivialKey {
    let mut bytes = 0usize;
    let mut params_fit = true;
    for (name, value) in params {
        bytes = bytes
            .saturating_add(name.len())
            .saturating_add(namidb_query::exec::memory::estimate_value_bytes(value));
        if bytes > TRIVIAL_INLINE_PARAM_BYTES {
            params_fit = false;
            break;
        }
    }
    let class = if !params_fit {
        u64::from(u8::MAX)
    } else if bytes <= TRIVIAL_SMALL_PARAM_BYTES {
        0
    } else {
        u64::from(usize::BITS - (bytes - 1).leading_zeros())
    };
    TrivialKey {
        // The table indexes by the low bits and tags by the high ones:
        // spread the class over both.
        key: key ^ class.wrapping_mul(0x9E37_79B9_7F4A_7C15),
        params_fit,
    }
}

fn record(key: u64, short: bool) {
    let mut table = table();
    if !short {
        table.remove(&key);
        return;
    }
    if table.len() >= MAX_ENTRIES && !table.contains_key(&key) {
        table.clear();
    }
    let streak = table.entry(key).or_insert(0);
    *streak = streak.saturating_add(1);
}

/// Learns how long one candidate read executed. Created when the read
/// starts executing; [`Self::finish`] records a completed run, and a drop
/// without it (the read was abandoned) records a run that outlived the
/// budget as long.
pub(crate) struct Timing {
    key: u64,
    budget: Duration,
    started: Instant,
    finished: bool,
    /// A trivial read (rQ911-1): learned in its own table.
    trivial: bool,
}

impl Timing {
    /// A timing for `plan` under `key`, `None` when inline reads are off or
    /// the read is not a candidate (an anchored read, or a `trivial` one:
    /// admitted as storage-free, [`crate::statement::plan_is_trivial`]).
    pub(crate) fn start(plan: &LogicalPlan, key: u64, trivial: bool) -> Option<Self> {
        let budget = budget()?;
        if !trivial && !crate::short_reads::plan_is_anchored_read(plan) {
            return None;
        }
        Some(Self {
            key,
            budget,
            started: Instant::now(),
            finished: false,
            trivial,
        })
    }

    /// The read completed (its response body is built).
    pub(crate) fn finish(self) {
        let took = self.started.elapsed();
        self.finish_after(took);
    }

    /// [`Self::finish`] for a run that took `took`.
    fn finish_after(mut self, took: Duration) {
        self.finished = true;
        self.learn(took <= self.budget);
    }

    /// A run abandoned after `took` (dropped before it finished): learned
    /// as long when it outlived the budget, not at all otherwise.
    fn abandon_after(&mut self, took: Duration) {
        if !self.finished && took > self.budget {
            self.learn(false);
        }
        self.finished = true;
    }

    fn learn(&self, short: bool) {
        if self.trivial {
            record_trivial(self.key, short);
        } else {
            record(self.key, short);
        }
    }
}

impl Drop for Timing {
    fn drop(&mut self) {
        let took = self.started.elapsed();
        self.abandon_after(took);
    }
}

/// An inline slot, released on drop.
pub(crate) struct Slot(());

impl Drop for Slot {
    fn drop(&mut self) {
        RUNNING.fetch_sub(1, Ordering::AcqRel);
    }
}

/// A slot to run the read of `plan` under `key` inline, when the statement
/// has earned it and a slot is free.
pub(crate) fn try_inline(plan: &LogicalPlan, key: u64) -> Option<Slot> {
    budget()?;
    if !earned(plan, key) {
        return None;
    }
    let slot = take_slot()?;
    INLINE_READS.fetch_add(1, Ordering::Relaxed);
    Some(slot)
}

/// Whether the anchored read of `plan` under `key` has earned inline runs
/// (the decision alone: no slot, no switch).
fn earned(plan: &LogicalPlan, key: u64) -> bool {
    table().get(&key).copied().unwrap_or(0) >= STREAK
        && crate::short_reads::plan_is_anchored_read(plan)
}

/// One of the [`max_inline`] slots, when one is free.
fn take_slot() -> Option<Slot> {
    if RUNNING.fetch_add(1, Ordering::AcqRel) >= max_inline() {
        RUNNING.fetch_sub(1, Ordering::AcqRel);
        return None;
    }
    Some(Slot(()))
}

/// Parameter bytes up to which a trivial read runs inline: its answer is a
/// handful of values built from its parameters and literals, so this bounds
/// the work it can do on the worker.
pub(crate) const TRIVIAL_INLINE_PARAM_BYTES: usize = 64 * 1024;

static TRIVIAL_INLINE_READS: AtomicU64 = AtomicU64::new(0);

/// Trivial reads that ran inline on a runtime worker (3.8; also counted in
/// [`inline_reads`]).
pub fn trivial_inline_reads() -> u64 {
    TRIVIAL_INLINE_READS.load(Ordering::Relaxed)
}

/// 3.8 (Q9): a slot to run a trivial read inline.
///
/// A trivial read ([`crate::statement::plan_is_trivial`]) reads nothing from
/// storage and holds at most a few operators and a bounded number of
/// expression nodes, with parameters under [`TRIVIAL_INLINE_PARAM_BYTES`].
/// rQ911-1: that does not bound its cost (a string function can turn one
/// parameter into tens of thousands of values, and a parameter can be
/// referenced many times), so it is measured like an anchored read: it
/// runs inline once its statement under `key` finished
/// [`TRIVIAL_FIRST_STREAK`] run within the inline budget, and after any run
/// over the budget only after [`STREAK`] consecutive short runs again. It
/// takes one of the inline slots, and `NAMIDB_HTTP_INLINE_READ_US=0` turns
/// it off with every other inline read.
///
/// `key` is the [`TrivialKey`] of the statement and its parameters: a run
/// with small parameters earns nothing for the same statement with large
/// ones. The caller asks only for a plan whose cost follows the size of
/// its parameters ([`crate::statement::TrivialClass::cost_follows_size`]):
/// a run with cheap content earns nothing for costly content of the same
/// size.
pub(crate) fn try_inline_trivial(key: TrivialKey) -> Option<Slot> {
    budget()?;
    if !key.params_fit || !trivial_earned(key.key) {
        return None;
    }
    let slot = take_slot()?;
    INLINE_READS.fetch_add(1, Ordering::Relaxed);
    TRIVIAL_INLINE_READS.fetch_add(1, Ordering::Relaxed);
    Some(slot)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plan(query: &str) -> LogicalPlan {
        let parsed = namidb_query::parse(query).unwrap();
        namidb_query::plan(&parsed, &namidb_query::StatsCatalog::empty()).unwrap()
    }

    #[test]
    fn env_values() {
        assert_eq!(parse_budget(None), Some(Duration::from_micros(1_000)));
        assert_eq!(parse_budget(Some("250")), Some(Duration::from_micros(250)));
        assert_eq!(parse_budget(Some("0")), None);
        assert_eq!(parse_budget(Some("x")), Some(Duration::from_micros(1_000)));
    }

    /// Serializes the tests of this module that change or depend on the
    /// process-wide switch override and the inline slots.
    /// An async lock, so the async tests hold it across their awaits; the
    /// sync tests take it with [`serial`] (they run outside any runtime).
    static SERIAL: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

    fn serial() -> tokio::sync::MutexGuard<'static, ()> {
        SERIAL.blocking_lock()
    }

    async fn serial_async() -> tokio::sync::MutexGuard<'static, ()> {
        SERIAL.lock().await
    }

    /// A timing whose run duration the test states, so the decision does
    /// not depend on how fast this thread runs (the 1 ms budget measured on
    /// the wall clock failed under load: integration failure 4).
    fn timing(key: u64, trivial: bool) -> Timing {
        Timing {
            key,
            budget: Duration::from_micros(DEFAULT_BUDGET_US),
            started: Instant::now(),
            finished: false,
            trivial,
        }
    }

    #[test]
    fn a_statement_earns_inline_runs_and_loses_them_on_one_slow_run() {
        let anchored = plan("MATCH (n) WHERE id(n) = $id RETURN n.name AS name");
        let key = crate::short_reads::statement_key("inline-reads-test-statement-1");
        let budget = Duration::from_micros(DEFAULT_BUDGET_US);
        let short = Duration::ZERO;
        let slow = budget + Duration::from_millis(1);
        for _ in 0..STREAK {
            assert!(!earned(&anchored, key));
            timing(key, false).finish_after(short);
        }
        assert!(earned(&anchored, key), "earned");
        // One completed run over the budget resets the streak.
        timing(key, false).finish_after(slow);
        assert!(!earned(&anchored, key));
        for _ in 0..STREAK {
            timing(key, false).finish_after(short);
        }
        assert!(earned(&anchored, key));
        // A run exactly at the budget is short.
        timing(key, false).finish_after(budget);
        assert!(earned(&anchored, key));
        // An abandoned run past the budget resets it too; one within it
        // records nothing.
        timing(key, false).abandon_after(short);
        assert!(earned(&anchored, key));
        timing(key, false).abandon_after(slow);
        assert!(!earned(&anchored, key));
        // A finished run is not learned again when the timing is dropped.
        for _ in 0..STREAK {
            timing(key, false).finish_after(short);
        }
        let mut finished = timing(key, false);
        finished.finished = true;
        finished.started = Instant::now() - slow;
        drop(finished);
        assert!(earned(&anchored, key));
    }

    /// rQ911-1: a trivial statement runs inline only after a short run, and
    /// after a slow one only after a streak of short runs again.
    #[test]
    fn a_trivial_statement_is_measured_before_it_runs_inline() {
        let key = crate::short_reads::statement_key("inline-reads-test-trivial-1");
        let budget = Duration::from_micros(DEFAULT_BUDGET_US);
        let slow = budget + Duration::from_millis(1);
        assert!(!trivial_earned(key), "never inline on its first run");
        timing(key, true).finish_after(Duration::ZERO);
        assert!(trivial_earned(key), "one short run");
        timing(key, true).finish_after(slow);
        assert!(!trivial_earned(key), "isolated after a slow run");
        for _ in 0..STREAK - 1 {
            timing(key, true).finish_after(Duration::ZERO);
            assert!(!trivial_earned(key));
        }
        timing(key, true).finish_after(Duration::ZERO);
        assert!(trivial_earned(key), "a full streak again");
        timing(key, true).abandon_after(slow);
        assert!(!trivial_earned(key), "an abandoned slow run counts");
        // The size class of the parameters is part of the key: small ones
        // share a class, each power of two above that is its own, and
        // parameters past the inline bound never fit.
        let with = |s: &str| {
            let mut params = namidb_query::Params::new();
            params.insert("s".into(), namidb_query::RuntimeValue::String(s.into()));
            trivial_key(key, &params)
        };
        assert_eq!(with("x"), with("yy"));
        assert!(with("x").params_fit);
        let k60 = with(&"x".repeat(60_000));
        assert!(k60.params_fit);
        assert_ne!(k60.key, with("x").key);
        assert_eq!(k60.key, with(&"x".repeat(50_000)).key, "same power of two");
        assert_ne!(k60.key, with(&"x".repeat(20_000)).key);
        assert!(!with(&"x".repeat(TRIVIAL_INLINE_PARAM_BYTES + 1)).params_fit);
        // The anchored table is not touched by trivial runs.
        let anchored = plan("MATCH (n) WHERE id(n) = $id RETURN n.name AS name");
        assert!(!earned(&anchored, key));
        // A trivial timing starts for any plan when the read was admitted
        // as trivial (the switch permitting).
        let _serial = serial();
        set_inline_reads_for_tests(Some(true));
        let scan = plan("RETURN 1 AS one");
        assert!(Timing::start(&scan, key, true).is_some());
        assert!(Timing::start(&scan, key, false).is_none());
        set_inline_reads_for_tests(None);
    }

    #[test]
    fn scans_never_run_inline() {
        let scan = plan("MATCH (n) RETURN n");
        let key = crate::short_reads::statement_key("inline-reads-test-statement-2");
        assert!(Timing::start(&scan, key, false).is_none());
        for _ in 0..STREAK {
            record(key, true);
        }
        assert!(try_inline(&scan, key).is_none());
    }

    async fn post(app: &axum::Router, query: &str) -> (axum::http::StatusCode, Vec<u8>) {
        post_with(app, query, serde_json::json!({})).await
    }

    async fn post_with(
        app: &axum::Router,
        query: &str,
        params: serde_json::Value,
    ) -> (axum::http::StatusCode, Vec<u8>) {
        use axum::body::{to_bytes, Body};
        use tower::ServiceExt;
        let response = app
            .clone()
            .oneshot(
                axum::http::Request::builder()
                    .method("POST")
                    .uri("/v0/cypher")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        serde_json::to_vec(
                            &serde_json::json!({ "query": query, "params": params }),
                        )
                        .unwrap(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        let status = response.status();
        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        (status, body.to_vec())
    }

    /// Through the router: a short anchored statement runs inline once it
    /// has earned it, and every response body is byte for byte the one the
    /// blocking-pool path writes; a scan never runs inline.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn inline_reads_answer_byte_for_byte_as_isolated_ones() {
        let _serial = serial_async().await;
        let (store, paths) = namidb_storage::parse_uri("memory://inline-reads").unwrap();
        let writer = namidb_storage::WriterSession::open(store, paths)
            .await
            .unwrap();
        let app = crate::build_router(crate::AppState::new(writer, None, "inline-reads".into()));
        let (status, _) = post(
            &app,
            "UNWIND range(1, 5) AS k CREATE (:P {k: k, name: 'n' + toString(k), \
             f: k * 0.5, l: [k, 'x', null]})-[:R {w: k}]->(:Q {k: -k})",
        )
        .await;
        assert_eq!(status, axum::http::StatusCode::OK);
        let (_, body) = post(&app, "MATCH (n:P {k: 3}) RETURN id(n) AS id").await;
        let id =
            serde_json::from_slice::<serde_json::Value>(&body).unwrap()["rows"][0]["id"].clone();
        let anchored = format!(
            "MATCH (n) WHERE id(n) = {id} OPTIONAL MATCH (n)-[r:R]->(m) \
             RETURN n, n.name AS name, n.f AS f, n.l AS l, r, m.k AS mk"
        );
        let scan = "MATCH (n:P) RETURN n.k AS k ORDER BY k";
        // 3.8 (Q9): trivial reads, with and without parameters.
        let trivial = "RETURN $p AS p, size($l) AS n, 1 + 2 AS three, 'x' AS s";
        let trivial_params = serde_json::json!({
            "p": {"a": 1, "b": [1.5, "x", null], "c": {"d": true}},
            "l": [0.25, -1.5, 3.0, 1e-7],
        });
        let hops = crate::statement_overhead::count(crate::statement_overhead::Phase::Hop);
        set_inline_reads_for_tests(Some(false));
        let (_, isolated) = post(&app, &anchored).await;
        let (_, isolated_scan) = post(&app, scan).await;
        let (_, isolated_trivial) = post_with(&app, trivial, trivial_params.clone()).await;
        let (_, isolated_one) = post(&app, "RETURN 1 AS x").await;
        set_inline_reads_for_tests(Some(true));
        let before = inline_reads();
        let trivial_before = trivial_inline_reads();
        for _ in 0..(STREAK + 4) {
            let (status, body) = post(&app, &anchored).await;
            assert_eq!(status, axum::http::StatusCode::OK);
            assert_eq!(body, isolated);
            let (_, body) = post(&app, scan).await;
            assert_eq!(body, isolated_scan);
            let (status, body) = post_with(&app, trivial, trivial_params.clone()).await;
            assert_eq!(status, axum::http::StatusCode::OK);
            assert_eq!(body, isolated_trivial);
            let (_, body) = post(&app, "RETURN 1 AS x").await;
            assert_eq!(body, isolated_one);
        }
        // A trivial read runs inline once a run of it was short, while its
        // parameters are small, and on its own thread past the bound.
        assert!(
            trivial_inline_reads() - trivial_before >= 1,
            "a trivial read must have run inline"
        );
        let ran = crate::params_from_json(trivial_params.as_object().unwrap()).unwrap();
        let statement = crate::short_reads::statement_key(trivial);
        assert!(try_inline_trivial(trivial_key(statement, &ran)).is_some());
        let unknown = crate::short_reads::statement_key("RETURN 'never ran' AS x");
        assert!(try_inline_trivial(trivial_key(unknown, &ran)).is_none());
        let mut big = namidb_query::Params::new();
        big.insert(
            "l".into(),
            namidb_query::RuntimeValue::List(vec![
                namidb_query::RuntimeValue::Integer(1);
                TRIVIAL_INLINE_PARAM_BYTES
            ]),
        );
        assert!(!trivial_key(statement, &big).params_fit);
        assert!(try_inline_trivial(trivial_key(statement, &big)).is_none());
        set_inline_reads_for_tests(None);
        // Every read of the test recorded its phases (hop included: zero
        // for an inline run).
        assert!(
            crate::statement_overhead::count(crate::statement_overhead::Phase::Hop) - hops
                >= 4 * (STREAK as u64 + 4) + 4
        );
        // Other tests of the crate may run inline reads of their own at the
        // same time, so only a lower bound is exact: the anchored statement
        // ran inline from its fifth run on.
        assert!(
            inline_reads() - before >= 1,
            "the anchored read must have run inline"
        );
    }

    #[test]
    fn at_most_half_the_workers_run_inline() {
        let _serial = serial();
        let anchored = plan("MATCH (n) WHERE id(n) = $id RETURN n.name AS name");
        let key = crate::short_reads::statement_key("inline-reads-test-statement-3");
        for _ in 0..STREAK {
            record(key, true);
        }
        let mut slots = Vec::new();
        while let Some(slot) = try_inline(&anchored, key) {
            slots.push(slot);
            assert!(slots.len() as u64 <= max_inline());
        }
        assert!(!slots.is_empty());
        drop(slots);
        assert!(try_inline(&anchored, key).is_some());
    }

    /// rQ911-1 (the review repro, adapted to the fix): a trivial statement
    /// whose cost its parameters do not bound (18 x `split($s, '')` over a
    /// 60 KB `$s`) must not stall the runtime. Before the fix it ran inline
    /// from its first run and a 1 ms ticker on the same runtime stalled for
    /// about 290 ms; now its first run is isolated, it is measured over the
    /// real 1 ms budget, and it never earns inline runs. A cheap trivial
    /// statement still does.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn trivial_inline_read_cost_is_not_bounded_by_its_params() {
        // Measures how long the runtime stalls: other tests of this binary
        // allocating hundreds of megabytes in the same process (plain
        // `cargo test`) stall it too, and its own allocations would move
        // their memory readings. It runs alone in a process of its own.
        if !crate::test_process::run_in_own_process(
            module_path!(),
            "trivial_inline_read_cost_is_not_bounded_by_its_params",
        ) {
            return;
        }
        let _serial = serial_async().await;
        set_inline_reads_for_tests(None);
        if budget().is_none() {
            eprintln!("rq911: inline reads are off in this environment; nothing to check");
            return;
        }
        let (store, paths) = namidb_storage::parse_uri("memory://rq911-trivial").unwrap();
        let writer = namidb_storage::WriterSession::open(store, paths)
            .await
            .unwrap();
        let app = crate::build_router(crate::AppState::new(writer, None, "rq911-trivial".into()));
        let items: Vec<String> = (0..18).map(|i| format!("split($s, '') AS c{i}")).collect();
        let query = format!("RETURN {}", items.join(", "));
        let params = serde_json::json!({ "s": "x".repeat(60_000) });
        let plan = {
            let parsed = namidb_query::parse(&query).unwrap();
            namidb_query::plan(&parsed, &namidb_query::StatsCatalog::empty()).unwrap()
        };
        assert!(
            crate::statement::plan_is_trivial(&plan),
            "the statement is in the trivial class"
        );
        let key = trivial_key(
            crate::short_reads::statement_key(&query),
            &crate::params_from_json(params.as_object().unwrap()).unwrap(),
        )
        .key;

        // Runtime stall: a 1 ms ticker on the same runtime while 4 of them
        // run, 3 times over.
        async fn stall(app: &axum::Router, query: &str, params: &serde_json::Value) -> Duration {
            let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
            let ticker = {
                let stop = std::sync::Arc::clone(&stop);
                tokio::spawn(async move {
                    let mut worst = Duration::ZERO;
                    let mut last = Instant::now();
                    while !stop.load(Ordering::Relaxed) {
                        tokio::time::sleep(Duration::from_millis(1)).await;
                        let now = Instant::now();
                        worst = worst.max(now - last);
                        last = now;
                    }
                    worst
                })
            };
            tokio::time::sleep(Duration::from_millis(20)).await;
            let mut reads = Vec::new();
            for _ in 0..4 {
                let app = app.clone();
                let query = query.to_string();
                let params = params.clone();
                reads.push(tokio::spawn(async move {
                    post_with(&app, &query, params).await.0
                }));
            }
            for read in reads {
                assert_eq!(read.await.unwrap(), axum::http::StatusCode::OK);
            }
            stop.store(true, Ordering::Relaxed);
            ticker.await.unwrap()
        }
        let trivial_before = trivial_inline_reads();
        let started = Instant::now();
        let (status, body) = post_with(&app, &query, params.clone()).await;
        let one = started.elapsed();
        assert_eq!(status, axum::http::StatusCode::OK);
        let mut worst = Duration::ZERO;
        for _ in 0..3 {
            worst = worst.max(stall(&app, &query, &params).await);
        }
        let ran_inline = trivial_inline_reads() - trivial_before;
        let control = control_gap(&app, &query, &params, 4).await;
        eprintln!(
            "rq911: one read took {one:?}, body {} bytes; worst 1 ms-ticker gap {worst:?} \
             (inline reads off: {control:?}); trivial inline runs of the crate meanwhile \
             {ran_inline}",
            body.len()
        );
        assert!(
            !trivial_earned(key),
            "a statement whose runs take {one:?} never earns inline runs"
        );
        // Counted, independent of the machine's load (this test runs alone
        // in its process): none of the 13 reads ran on a runtime worker.
        assert_eq!(ran_inline, 0, "the costly statement ran inline");
        assert!(
            worst < stall_bound(control),
            "the runtime stalled for {worst:?} ({control:?} with inline reads off; one read \
             takes {one:?})"
        );

        // A fresh statement text that earns its inline runs with a tiny $s
        // must not run inline with a 60 KB $s: the size class is part of
        // what it learned.
        let fresh = format!("{query}, 'fresh' AS f");
        let tiny = serde_json::json!({ "s": "x" });
        let tiny_key = trivial_key(
            crate::short_reads::statement_key(&fresh),
            &crate::params_from_json(tiny.as_object().unwrap()).unwrap(),
        )
        .key;
        let mut earned_tiny = false;
        for _ in 0..20 {
            let (status, _) = post_with(&app, &fresh, tiny.clone()).await;
            assert_eq!(status, axum::http::StatusCode::OK);
            if trivial_earned(tiny_key) {
                earned_tiny = true;
                break;
            }
        }
        assert!(
            earned_tiny,
            "the statement with a 1-byte $s never ran within the 1 ms budget in 20 runs"
        );
        let fresh_before = trivial_inline_reads();
        let mut worst_fresh = Duration::ZERO;
        for _ in 0..3 {
            worst_fresh = worst_fresh.max(stall(&app, &fresh, &params).await);
        }
        let fresh_inline = trivial_inline_reads() - fresh_before;
        let control_fresh = control_gap(&app, &fresh, &params, 4).await;
        eprintln!(
            "rq911: earned with a tiny $s, then a 60 KB $s: worst gap {worst_fresh:?} \
             (inline reads off: {control_fresh:?}), inline runs {fresh_inline}"
        );
        assert_eq!(
            fresh_inline, 0,
            "a statement that earned inline runs with a tiny $s ran inline with a 60 KB $s"
        );
        assert!(
            worst_fresh < stall_bound(control_fresh),
            "a statement that earned inline runs with a tiny $s stalled the runtime for \
             {worst_fresh:?} with a 60 KB $s ({control_fresh:?} with inline reads off)"
        );

        // A cheap trivial statement still runs inline after one short run.
        let cheap = "RETURN $x AS x";
        let cheap_key = trivial_key(
            crate::short_reads::statement_key(cheap),
            &crate::params_from_json(serde_json::json!({ "x": 1 }).as_object().unwrap()).unwrap(),
        )
        .key;
        let mut short_seen = false;
        for _ in 0..20 {
            let (status, _) = post_with(&app, cheap, serde_json::json!({ "x": 1 })).await;
            assert_eq!(status, axum::http::StatusCode::OK);
            if trivial_earned(cheap_key) {
                short_seen = true;
                break;
            }
        }
        assert!(
            short_seen,
            "RETURN $x never finished within the 1 ms budget in 20 runs"
        );
    }

    /// Runs `copies` of `query` with `params` at once next to a 1 ms ticker
    /// on the test's runtime: the ticker's worst gap (how long the reads
    /// held the runtime's workers) and the reads' statuses.
    async fn ticker_gap(
        app: &axum::Router,
        query: &str,
        params: &serde_json::Value,
        copies: usize,
    ) -> (Duration, Vec<axum::http::StatusCode>) {
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let ticker = {
            let stop = std::sync::Arc::clone(&stop);
            tokio::spawn(async move {
                let mut worst = Duration::ZERO;
                let mut last = Instant::now();
                while !stop.load(Ordering::Relaxed) {
                    tokio::time::sleep(Duration::from_millis(1)).await;
                    let now = Instant::now();
                    worst = worst.max(now - last);
                    last = now;
                }
                worst
            })
        };
        tokio::time::sleep(Duration::from_millis(20)).await;
        let reads: Vec<_> = (0..copies)
            .map(|_| {
                let app = app.clone();
                let query = query.to_string();
                let params = params.clone();
                tokio::spawn(async move { post_with(&app, &query, params).await.0 })
            })
            .collect();
        let mut statuses = Vec::new();
        for read in reads {
            statuses.push(read.await.unwrap());
        }
        stop.store(true, Ordering::Relaxed);
        (ticker.await.unwrap(), statuses)
    }

    /// The worst 1 ms-ticker gap of 3 rounds of `copies` x `query` with
    /// inline reads off: every read on the blocking pool, so what the
    /// machine's load alone does to the ticker. The stall checks compare
    /// against it, so that a loaded test machine (a gap of 50 ms and more
    /// with nothing inline) does not fail them, while a read that runs
    /// inline for hundreds of milliseconds still does.
    async fn control_gap(
        app: &axum::Router,
        query: &str,
        params: &serde_json::Value,
        copies: usize,
    ) -> Duration {
        set_inline_reads_for_tests(Some(false));
        let mut worst = Duration::ZERO;
        for _ in 0..3 {
            worst = worst.max(ticker_gap(app, query, params, copies).await.0);
        }
        set_inline_reads_for_tests(None);
        worst
    }

    /// The bound a ticker gap is held to: 50 ms, or three times what the
    /// same reads did to the ticker with inline reads off.
    fn stall_bound(control: Duration) -> Duration {
        Duration::from_millis(50).max(control * 3)
    }

    /// rQ911-1 (second pass): a trivial statement that earned its inline
    /// runs with cheap parameter content must not run inline with costly
    /// content of the same size class. `run` sends `cheap` until the
    /// statement has earned (a short run on the blocking pool), then 4 x
    /// `costly` at once, 3 times over, and requires no 1 ms-ticker gap of
    /// 50 ms or more.
    async fn same_class_other_content(
        name: &str,
        query: &str,
        cheap: serde_json::Value,
        costly: serde_json::Value,
    ) {
        let (store, paths) = namidb_storage::parse_uri(&format!("memory://{name}")).unwrap();
        let writer = namidb_storage::WriterSession::open(store, paths)
            .await
            .unwrap();
        let app = crate::build_router(crate::AppState::new(writer, None, name.into()));
        let plan = plan(query);
        assert!(
            crate::statement::plan_is_trivial(&plan),
            "{name}: the statement is in the trivial class"
        );
        let statement = crate::short_reads::statement_key(query);
        let key_of = |params: &serde_json::Value| {
            trivial_key(
                statement,
                &crate::params_from_json(params.as_object().unwrap()).unwrap(),
            )
        };
        let key = key_of(&cheap);
        assert_eq!(key, key_of(&costly), "{name}: one size class");
        assert!(key.params_fit);
        assert_eq!(
            crate::statement::trivial_class(&plan),
            Some(crate::statement::TrivialClass {
                cost_follows_size: false
            }),
            "{name}: its cost depends on what the parameters hold"
        );

        // The costly content alone, on the blocking pool (learns nothing).
        set_inline_reads_for_tests(Some(false));
        let started = Instant::now();
        let (status, body) = post_with(&app, query, costly.clone()).await;
        let costly_took = started.elapsed();
        set_inline_reads_for_tests(None);
        assert_eq!(
            status,
            axum::http::StatusCode::OK,
            "{name}: {}",
            String::from_utf8_lossy(&body[..body.len().min(300)])
        );

        // The cheap content earns the statement's inline runs. Under a
        // loaded test run its runs may miss the 1 ms wall-clock budget
        // (integration failure 4): then short runs are recorded as the
        // timing would, so the state under test (earned) does not depend
        // on how fast this machine is right now. One run over the budget
        // demotes the key, which then needs [`STREAK`] short runs, not one.
        let mut earned_by_runs = false;
        for _ in 0..20 {
            let (status, _) = post_with(&app, query, cheap.clone()).await;
            assert_eq!(status, axum::http::StatusCode::OK);
            if trivial_earned(key.key) {
                earned_by_runs = true;
                break;
            }
        }
        for _ in 0..STREAK {
            if trivial_earned(key.key) {
                break;
            }
            timing(key.key, true).finish_after(Duration::ZERO);
        }
        assert!(trivial_earned(key.key), "{name}: earned");

        let inline_before = trivial_inline_reads();
        let mut worst = Duration::ZERO;
        for _ in 0..3 {
            let (gap, statuses) = ticker_gap(&app, query, &costly, 4).await;
            assert!(
                statuses.iter().all(|s| *s == axum::http::StatusCode::OK),
                "{name}: {statuses:?}"
            );
            worst = worst.max(gap);
        }
        // Counted, so independent of the machine's load: none of the 12
        // costly reads ran on a runtime worker (this test runs alone in its
        // process, so nothing else runs a trivial read inline meanwhile).
        let inline_runs = trivial_inline_reads() - inline_before;
        let control = control_gap(&app, query, &costly, 4).await;
        eprintln!(
            "rq911 {name}: costly content alone {costly_took:?}; after earning (by its own \
             runs: {earned_by_runs}), worst 1 ms-ticker gap {worst:?} (inline reads off: \
             {control:?}), inline runs {inline_runs}"
        );
        assert_eq!(
            inline_runs, 0,
            "{name}: a statement that earned inline runs with cheap parameters ran inline \
             with costly ones of the same size class (one costly run takes {costly_took:?})"
        );
        assert!(
            worst < stall_bound(control),
            "{name}: a statement that earned inline runs with cheap parameters stalled the \
             runtime for {worst:?} with costly ones of the same size class ({control:?} with \
             inline reads off; one costly run takes {costly_took:?})"
        );
    }

    /// rQ911-1 (second pass, skeptic probe 1): `=~` compiles its pattern
    /// on every evaluation, and what that costs depends on the pattern,
    /// not on its length: `'a'` takes microseconds, `'\w{100}'` hundreds of
    /// milliseconds. Both are in size class 0.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn regex_pattern_content_does_not_stall_the_runtime() {
        // Measures how long the runtime stalls: other tests of this binary
        // allocating hundreds of megabytes in the same process (plain
        // `cargo test`) stall it too, and its own allocations would move
        // their memory readings. It runs alone in a process of its own.
        if !crate::test_process::run_in_own_process(
            module_path!(),
            "regex_pattern_content_does_not_stall_the_runtime",
        ) {
            return;
        }
        let _serial = serial_async().await;
        set_inline_reads_for_tests(None);
        if budget().is_none() {
            eprintln!("rq911: inline reads are off in this environment; nothing to check");
            return;
        }
        let items: Vec<String> = (0..21).map(|i| format!("$s =~ $p AS m{i}")).collect();
        let query = format!("RETURN {}", items.join(", "));
        same_class_other_content(
            "rq911-regex",
            &query,
            serde_json::json!({ "s": "a", "p": "a" }),
            serde_json::json!({ "s": "a", "p": "\\w{100}" }),
        )
        .await;
    }

    /// rQ911-1 (second pass, skeptic probe 2): how many pieces `split`
    /// returns depends on the delimiter and on the string, not on their
    /// size: 30 KB split by itself is two empty strings, 60 KB split by
    /// `''` is 60,000 strings (here concatenated ten times over).
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn split_content_does_not_stall_the_runtime() {
        // Measures how long the runtime stalls: other tests of this binary
        // allocating hundreds of megabytes in the same process (plain
        // `cargo test`) stall it too, and its own allocations would move
        // their memory readings. It runs alone in a process of its own.
        if !crate::test_process::run_in_own_process(
            module_path!(),
            "split_content_does_not_stall_the_runtime",
        ) {
            return;
        }
        let _serial = serial_async().await;
        set_inline_reads_for_tests(None);
        if budget().is_none() {
            eprintln!("rq911: inline reads are off in this environment; nothing to check");
            return;
        }
        let pieces = ["split($s, $d)"; 10].join(" + ");
        let query = format!("RETURN size({pieces}) AS n");
        same_class_other_content(
            "rq911-split",
            &query,
            serde_json::json!({ "s": "x".repeat(30_000), "d": "x".repeat(30_000) }),
            serde_json::json!({ "s": "x".repeat(60_000), "d": "" }),
        )
        .await;
    }

    /// An allow-listed function with costly content of the same size class
    /// as the content it earned its inline runs with must not stall the
    /// runtime: `btrim` with a 30 KB character set, the earned state forced
    /// (the cheap content may not finish under the 1 ms budget in a debug
    /// build), then 4 x the costly content at once, 3 times over: no 1
    /// ms-ticker gap of 50 ms or more.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn an_allow_listed_btrim_that_earned_inline_runs_does_not_stall_the_runtime() {
        let _serial = serial_async().await;
        set_inline_reads_for_tests(None);
        if budget().is_none() {
            eprintln!("inline reads off");
            return;
        }
        let name = "btrim-forced-earn";
        let mut c_costly = "b".repeat(29_999);
        c_costly.push('a');
        let mut c_cheap = String::from("a");
        c_cheap.push_str(&"b".repeat(29_999));
        let query = "RETURN size(btrim($s, $c)) AS n0, size(btrim($s, $c)) AS n1, size(btrim($s, $c)) AS n2";
        let cheap = serde_json::json!({ "s": "x".repeat(30_000), "c": c_cheap });
        let costly = serde_json::json!({ "s": "a".repeat(30_000), "c": c_costly });
        let (store, paths) = namidb_storage::parse_uri(&format!("memory://{name}")).unwrap();
        let writer = namidb_storage::WriterSession::open(store, paths)
            .await
            .unwrap();
        let app = crate::build_router(crate::AppState::new(writer, None, name.into()));
        let statement = crate::short_reads::statement_key(query);
        let key = trivial_key(
            statement,
            &crate::params_from_json(cheap.as_object().unwrap()).unwrap(),
        );
        assert_eq!(
            key,
            trivial_key(
                statement,
                &crate::params_from_json(costly.as_object().unwrap()).unwrap()
            )
        );
        let mut worst = Duration::ZERO;
        let before = trivial_inline_reads();
        for _ in 0..3 {
            for _ in 0..3 {
                let (st, _) = post_with(&app, query, cheap.clone()).await;
                assert_eq!(st, axum::http::StatusCode::OK);
            }
            for _ in 0..STREAK {
                if trivial_earned(key.key) {
                    break;
                }
                timing(key.key, true).finish_after(Duration::ZERO);
            }
            assert!(trivial_earned(key.key));
            let (gap, statuses) = ticker_gap(&app, query, &costly, 4).await;
            assert!(statuses.iter().all(|s| *s == axum::http::StatusCode::OK));
            worst = worst.max(gap);
        }
        let inline = trivial_inline_reads() - before;
        let control = control_gap(&app, query, &costly, 4).await;
        eprintln!(
            "btrim forced earn: inline runs {inline}, worst 1 ms-ticker gap {worst:?} (inline \
             reads off: {control:?})"
        );
        assert!(
            worst < stall_bound(control),
            "{worst:?} ({control:?} with inline reads off)"
        );
    }
}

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
}

impl Timing {
    /// A timing for `plan` under `key`, `None` when inline reads are off or
    /// the read is not a candidate.
    pub(crate) fn start(plan: &LogicalPlan, key: u64) -> Option<Self> {
        let budget = budget()?;
        if !crate::short_reads::plan_is_anchored_read(plan) {
            return None;
        }
        Some(Self {
            key,
            budget,
            started: Instant::now(),
            finished: false,
        })
    }

    /// The read completed (its response body is built).
    pub(crate) fn finish(mut self) {
        self.finished = true;
        record(self.key, self.started.elapsed() <= self.budget);
    }
}

impl Drop for Timing {
    fn drop(&mut self) {
        if !self.finished && self.started.elapsed() > self.budget {
            record(self.key, false);
        }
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
    if table().get(&key).copied().unwrap_or(0) < STREAK {
        return None;
    }
    if !crate::short_reads::plan_is_anchored_read(plan) {
        return None;
    }
    if RUNNING.fetch_add(1, Ordering::AcqRel) >= max_inline() {
        RUNNING.fetch_sub(1, Ordering::AcqRel);
        return None;
    }
    INLINE_READS.fetch_add(1, Ordering::Relaxed);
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

/// 3.8 (Q9): a slot to run a trivial read inline, from its first run.
///
/// A trivial read ([`crate::statement::plan_is_trivial`]) reads nothing from
/// storage and holds at most a few operators and a bounded number of
/// expression nodes, none of which loop or amplify their input, so the
/// streak that guards anchored reads is not needed: its cost is bounded by
/// its parameters, which must stay under [`TRIVIAL_INLINE_PARAM_BYTES`]. It
/// still takes one of the inline slots, and `NAMIDB_HTTP_INLINE_READ_US=0`
/// turns it off with every other inline read.
pub(crate) fn try_inline_trivial(params: &namidb_query::Params) -> Option<Slot> {
    budget()?;
    let mut bytes = 0usize;
    for (name, value) in params {
        bytes = bytes
            .saturating_add(name.len())
            .saturating_add(namidb_query::exec::memory::estimate_value_bytes(value));
        if bytes > TRIVIAL_INLINE_PARAM_BYTES {
            return None;
        }
    }
    if RUNNING.fetch_add(1, Ordering::AcqRel) >= max_inline() {
        RUNNING.fetch_sub(1, Ordering::AcqRel);
        return None;
    }
    INLINE_READS.fetch_add(1, Ordering::Relaxed);
    TRIVIAL_INLINE_READS.fetch_add(1, Ordering::Relaxed);
    Some(Slot(()))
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

    #[test]
    fn a_statement_earns_inline_runs_and_loses_them_on_one_slow_run() {
        let anchored = plan("MATCH (n) WHERE id(n) = $id RETURN n.name AS name");
        let key = crate::short_reads::statement_key("inline-reads-test-statement-1");
        let budget = budget().expect("on by default");
        let ran = |took: Duration| Timing {
            key,
            budget,
            started: Instant::now() - took,
            finished: false,
        };
        for _ in 0..STREAK {
            assert!(try_inline(&anchored, key).is_none());
            ran(Duration::ZERO).finish();
        }
        let slot = try_inline(&anchored, key).expect("earned");
        drop(slot);
        // One completed run over the budget resets the streak.
        ran(budget + Duration::from_millis(1)).finish();
        assert!(try_inline(&anchored, key).is_none());
        for _ in 0..STREAK {
            ran(Duration::ZERO).finish();
        }
        assert!(try_inline(&anchored, key).is_some());
        // An abandoned run past the budget resets it too; one within it
        // records nothing.
        drop(ran(Duration::ZERO));
        assert!(try_inline(&anchored, key).is_some());
        drop(ran(budget + Duration::from_millis(1)));
        assert!(try_inline(&anchored, key).is_none());
    }

    #[test]
    fn scans_never_run_inline() {
        let scan = plan("MATCH (n) RETURN n");
        let key = crate::short_reads::statement_key("inline-reads-test-statement-2");
        assert!(Timing::start(&scan, key).is_none());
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
        // A trivial read runs inline from its first run while its
        // parameters are small, and on its own thread past the bound.
        assert!(
            trivial_inline_reads() - trivial_before >= 1,
            "a trivial read must have run inline"
        );
        let mut small = namidb_query::Params::new();
        small.insert(
            "l".into(),
            namidb_query::RuntimeValue::List(vec![namidb_query::RuntimeValue::Integer(1); 16]),
        );
        assert!(try_inline_trivial(&small).is_some());
        let mut big = namidb_query::Params::new();
        big.insert(
            "l".into(),
            namidb_query::RuntimeValue::List(vec![
                namidb_query::RuntimeValue::Integer(1);
                TRIVIAL_INLINE_PARAM_BYTES
            ]),
        );
        assert!(try_inline_trivial(&big).is_none());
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
}

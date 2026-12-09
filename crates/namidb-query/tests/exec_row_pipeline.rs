//! The 3.6 row pipeline (batch R) moves rows and values instead of copying
//! them: projections consume their input rows, UNWIND drops the bindings
//! nothing above it reads before copying its row onto each element, FOREACH
//! seeds its body with only the bindings the body names, list loops run over
//! the names their body reads, and `reduce(acc = ..., x IN xs | acc + ...)`
//! appends in place.
//!
//! Every case here runs twice, with the pipeline on and with the 3.5.4
//! copying paths (`NAMIDB_ROW_PIPELINE=legacy`, flipped per thread), and the
//! answers must be identical, including errors. The route counters are
//! process-wide, so the tests hold `SERIAL`.

// Tests serialise on a process-wide std mutex (they share env knobs and
// counters) and each runs on its own current-thread runtime, so holding
// the guard across awaits only orders whole tests.
#![allow(clippy::await_holding_lock)]

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use namidb_core::id::NamespaceId;
use namidb_query::exec::pipeline::set_row_pipeline_for_tests;
use namidb_query::{
    execute_factor_path, execute_with_limits, execute_write, lower, optimize, parse,
    result_columns, with_query_memory, Params, QueryMemoryBudget, Row, RuntimeValue, StatsCatalog,
};
use namidb_storage::row_route::{row, RowRoute};
use namidb_storage::{NamespacePaths, WriterSession};
use object_store::memory::InMemory;

const MIB: usize = 1024 * 1024;

static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> MutexGuard<'static, ()> {
    SERIAL
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Restores the process setting when a test ends, even on panic.
struct Pipeline;

impl Pipeline {
    fn set(on: bool) -> Self {
        set_row_pipeline_for_tests(Some(on));
        Pipeline
    }
}

impl Drop for Pipeline {
    fn drop(&mut self) {
        set_row_pipeline_for_tests(None);
    }
}

async fn writer(name: &str) -> WriterSession {
    WriterSession::open(
        Arc::new(InMemory::new()),
        NamespacePaths::new("tenants", NamespaceId::new(name).unwrap()),
    )
    .await
    .unwrap()
}

fn plan_of(query: &str) -> namidb_query::LogicalPlan {
    optimize(
        lower(&parse(query).unwrap_or_else(|e| panic!("{query}: {e:?}"))).unwrap(),
        &StatsCatalog::empty(),
    )
}

async fn write(w: &mut WriterSession, query: &str) -> Vec<Row> {
    execute_write(&plan_of(query), w, &Params::new())
        .await
        .unwrap_or_else(|e| panic!("{query}: {e:?}"))
        .rows
}

/// A graph with A nodes (some with `n`, some without), R edges between
/// them and a few B nodes.
async fn graph(name: &str) -> WriterSession {
    let mut w = writer(name).await;
    write(
        &mut w,
        "UNWIND range(1, 12) AS i \
         CREATE (:A {v: i, tag: CASE WHEN i % 3 = 0 THEN null ELSE 't' + toString(i % 3) END, \
                     xs: range(1, i % 4)})",
    )
    .await;
    write(
        &mut w,
        "MATCH (a:A), (b:A) WHERE b.v = a.v + 1 OR b.v = a.v * 2 CREATE (a)-[:R {w: a.v}]->(b)",
    )
    .await;
    write(&mut w, "UNWIND range(1, 3) AS i CREATE (:B {v: i})").await;
    w
}

/// The result as comparable text: the plan's columns, row by row, sorted
/// unless the statement orders its rows.
fn render(query: &str, plan: &namidb_query::LogicalPlan, rows: &[Row]) -> Vec<String> {
    let columns = result_columns(plan, rows);
    let mut out: Vec<String> = rows
        .iter()
        .map(|row| {
            columns
                .iter()
                .map(|c| format!("{c}={:?}", row.get(c)))
                .collect::<Vec<_>>()
                .join(", ")
        })
        .collect();
    if !query.contains("ORDER BY") {
        out.sort();
    }
    out
}

async fn read(
    w: &WriterSession,
    query: &str,
    factor: bool,
    budget: usize,
) -> Result<Vec<String>, String> {
    let plan = plan_of(query);
    let snap = w.snapshot();
    let params = Params::new();
    let budget = Arc::new(QueryMemoryBudget::new(budget));
    let result = if factor {
        with_query_memory(Some(budget), execute_factor_path(&plan, &snap, &params)).await
    } else {
        with_query_memory(
            Some(budget),
            execute_with_limits(
                &plan,
                &snap,
                &params,
                Some(Instant::now() + Duration::from_secs(60)),
                None,
            ),
        )
        .await
    };
    result
        .map(|rows| render(query, &plan, &rows))
        .map_err(|e| e.to_string())
}

/// Runs `query` with the pipeline off and on, flat and factorised, and
/// asserts all four agree (the factorised path where it supports the query).
async fn assert_same(w: &WriterSession, query: &str) {
    let legacy = {
        let _p = Pipeline::set(false);
        read(w, query, false, 256 * MIB).await
    };
    let piped = {
        let _p = Pipeline::set(true);
        read(w, query, false, 256 * MIB).await
    };
    assert_eq!(piped, legacy, "flat: {query}");
    let factor_legacy = {
        let _p = Pipeline::set(false);
        read(w, query, true, 256 * MIB).await
    };
    let factor_piped = {
        let _p = Pipeline::set(true);
        read(w, query, true, 256 * MIB).await
    };
    assert_eq!(factor_piped, factor_legacy, "factor: {query}");
    if let (Ok(flat), Ok(factor)) = (&piped, &factor_piped) {
        assert_eq!(flat, factor, "flat vs factor: {query}");
    }
}

const READS: &[&str] = &[
    // Plain UNWIND shapes.
    "UNWIND [1, 2, 3] AS x RETURN x",
    "WITH [1, 2, 3] AS xs, 'k' AS k UNWIND xs AS x RETURN k, x",
    "WITH [1, 2, 3] AS xs UNWIND xs AS x RETURN x, xs",
    "WITH [1, 2, 3] AS xs UNWIND xs AS x RETURN *",
    "WITH [1, 2, 3] AS xs UNWIND xs AS x WITH * RETURN x, xs",
    "WITH [[1, 2], [3]] AS xss UNWIND xss AS xs UNWIND xs AS x RETURN x, size(xs) AS n",
    "WITH [1, null, 3] AS xs UNWIND xs AS x RETURN x",
    "UNWIND null AS x RETURN x",
    "UNWIND [] AS x RETURN count(x) AS c",
    // Nodes carried across an UNWIND, read or not.
    "MATCH (a:A) UNWIND range(1, a.v % 4) AS i RETURN a.v AS v, i ORDER BY v, i",
    "MATCH (a:A) UNWIND [1, 2] AS i RETURN a, i",
    "MATCH (a:A) UNWIND [1, 2] AS i RETURN i",
    "MATCH (a:A) UNWIND a.xs AS x RETURN a.v AS v, x ORDER BY v DESC, x LIMIT 7",
    "MATCH (a:A) WITH a, [a.v, a.v * 2] AS xs UNWIND xs AS x WITH a, x WHERE x > 6 RETURN a.v AS v, x",
    "MATCH (a:A) WITH a, a.xs AS xs UNWIND xs AS x RETURN a.tag AS t, sum(x) AS s",
    // DISTINCT over the whole row, and projected DISTINCT.
    "MATCH (a:A) UNWIND [1, 2] AS i RETURN DISTINCT a.tag AS t",
    "MATCH (a:A) UNWIND [1, 2] AS i WITH DISTINCT a, i RETURN count(*) AS c",
    "MATCH (a:A) WITH a, a.v % 2 AS p UNWIND [p, p] AS q WITH DISTINCT a.tag AS t, q RETURN t, q",
    // Set operations.
    "MATCH (a:A) UNWIND [1, 2] AS i RETURN i UNION ALL MATCH (b:B) UNWIND [3] AS i RETURN i",
    "MATCH (a:A) UNWIND [1, 2] AS i RETURN i UNION MATCH (b:B) UNWIND [2, 3] AS i RETURN i",
    "UNWIND [1, 2] AS i RETURN i AS x UNION ALL UNWIND [[3, 4]] AS xs UNWIND xs AS j RETURN j AS x",
    // Subqueries, optional and mandatory expansion after an UNWIND.
    "MATCH (a:A) UNWIND [1, 2] AS i CALL { WITH a RETURN a.v AS w } RETURN i, w",
    "MATCH (a:A) UNWIND [1, 2] AS i CALL { WITH i RETURN i * 10 AS w } RETURN a.v AS v, w",
    "MATCH (a:A) UNWIND [1, 2] AS i OPTIONAL MATCH (a)-[:R]->(b) RETURN i, b.v AS bv",
    "MATCH (a:A) UNWIND [1, 2] AS i MATCH (a)-[r:R]->(b) RETURN i, r.w AS w, b.v AS bv",
    "MATCH (a:A) UNWIND [1, 2] AS i WITH a, i WHERE exists { (a)-[:R]->(:A) } RETURN a.v AS v, i",
    "MATCH (a:A) UNWIND [1, 2] AS i RETURN [(a)-[:R]->(b) | b.v] AS bs, i",
    "MATCH (a:A) UNWIND [1] AS i MATCH (b:B) WHERE b.v = i RETURN a.v AS av, b.v AS bv",
    // Aggregates over pruned rows.
    "MATCH (a:A) UNWIND range(1, 3) AS i \
     RETURN a.v % 2 AS g, sum(i) AS s, collect(i) AS c, count(DISTINCT i) AS d, \
            min(a.v) AS lo, max(a.v) AS hi, avg(i) AS m, stDev(i) AS sd, \
            percentileCont(a.v, 0.5) AS p, count(*) AS n",
    "MATCH (a:A) UNWIND a.xs AS x RETURN collect(DISTINCT a.tag) AS tags, count(x) AS n",
    "UNWIND range(1, 100) AS i WITH i, i % 3 AS g RETURN g, sum(i) AS s, collect(i)[0..3] AS c",
    // Owned projections: a name moved, read twice, renamed, shadowed.
    "MATCH (a:A) WITH a, a.v AS v RETURN a.v AS av, v",
    "MATCH (a:A) WITH a AS x, a AS y RETURN x.v AS xv, y.v AS yv",
    "MATCH (a:A) WITH a.xs AS xs, a.v AS v WITH xs, xs AS ys, v RETURN size(xs) + size(ys) AS n, v",
    "MATCH (a:A) WITH a.tag AS tag, a.tag AS tag2 RETURN tag, tag2",
    "MATCH (a:A) WITH a.v AS v WITH v + 1 AS v RETURN v",
    "MATCH (a:A) WITH a, a.v AS v WHERE v > 3 RETURN a.v AS av, v ORDER BY av",
    "MATCH (a:A) RETURN a.v AS v, a.missing AS m, a.xs[1] AS x1 ORDER BY v",
    "MATCH (a:A)-[r:R]->(b) WITH r, b RETURN r.w AS w, b.v AS v",
    // List loops: comprehension, quantifiers, reduce.
    "MATCH (a:A) RETURN [x IN a.xs WHERE x > 1 | x * a.v] AS ys, a.v AS v",
    "MATCH (a:A) WITH a, a.v AS k RETURN any(x IN a.xs WHERE x = k % 4) AS hit, k",
    "MATCH (a:A) WITH a.xs AS xs, a.v AS k \
     RETURN all(x IN xs WHERE x <= k) AS lo, none(x IN xs WHERE x > 3) AS hi, single(x IN xs WHERE x = 1) AS one",
    "MATCH (a:A) RETURN [x IN a.xs | [y IN a.xs WHERE y >= x | y * x]] AS pairs",
    "MATCH (a:A) RETURN reduce(acc = [], x IN a.xs | acc + x) AS l, a.v AS v",
    "MATCH (a:A) RETURN reduce(acc = [], x IN a.xs | acc + [x, a.v]) AS l, a.v AS v",
    "MATCH (a:A) RETURN reduce(acc = [], x IN a.xs | acc + [[x]]) AS l",
    "MATCH (a:A) RETURN reduce(s = '', x IN a.xs | s + toString(x)) AS s",
    "MATCH (a:A) RETURN reduce(s = a.tag, x IN a.xs | s + x) AS s",
    "MATCH (a:A) RETURN reduce(n = 0, x IN a.xs | n + x) AS n",
    "MATCH (a:A) RETURN reduce(n = 0.5, x IN a.xs | n + x) AS n",
    "MATCH (a:A) RETURN reduce(acc = null, x IN a.xs | acc + x) AS n",
    "MATCH (a:A) RETURN reduce(acc = [], x IN a.xs | acc + acc + [x]) AS l",
    "MATCH (a:A) RETURN reduce(acc = [], x IN a.xs | acc + null) AS l",
    "MATCH (a:A) RETURN reduce(acc = [0], x IN a.xs | acc + [acc[-1] + x]) AS l",
    "MATCH (a:A) RETURN reduce(m = {}, x IN a.xs | m) AS m",
    "WITH range(1, 30) AS xs RETURN reduce(acc = [], x IN xs | acc + x)[10..12] AS l",
    // Errors must be the same error.
    "MATCH (a:A) RETURN reduce(acc = 1, x IN a.xs | acc + 'x') AS e",
    "MATCH (a:A) RETURN reduce(acc = true, x IN [1] | acc + x) AS e",
    "WITH 1 AS x RETURN [y IN x | y] AS e",
    "MATCH (a:A) UNWIND [1] AS i RETURN i, a.v / 0 AS e",
];

#[tokio::test(flavor = "current_thread")]
async fn reads_match_the_copying_paths() {
    let _serial = serial();
    let w = graph("rp-reads").await;
    for query in READS {
        assert_same(&w, query).await;
    }
}

#[tokio::test(flavor = "current_thread")]
async fn pruning_routes_are_taken() {
    let _serial = serial();
    let w = graph("rp-routes").await;
    let _p = Pipeline::set(true);
    for (query, route) in [
        (
            "MATCH (a:A) UNWIND [1, 2] AS i RETURN i",
            RowRoute::UnwindPruned,
        ),
        (
            "MATCH (a:A) WITH a, a.v AS v RETURN v",
            RowRoute::OwnedProjection,
        ),
        (
            "WITH 1 AS unrelated, [1, 2] AS xs RETURN [x IN xs | x * 2] AS ys",
            RowRoute::LoopScopePruned,
        ),
        (
            "WITH range(1, 5) AS xs RETURN reduce(acc = [], x IN xs | acc + x) AS l",
            RowRoute::ReduceInPlace,
        ),
    ] {
        let before = row(route);
        read(&w, query, false, 256 * MIB).await.unwrap();
        assert!(row(route) > before, "{query}: {route:?} not taken");
    }
    // An UNWIND under a correlated subquery cannot prune without the 3.7
    // liveness through Apply (which keeps what the subquery imports), and
    // the 3.5.4 switch turns every route off.
    namidb_query::exec::apply_join::set_carry_for_tests(Some(false));
    let before = row(RowRoute::UnwindPruned);
    read(
        &w,
        "MATCH (a:A) UNWIND [1, 2] AS i CALL { WITH a RETURN a.v AS w } RETURN i, w",
        false,
        256 * MIB,
    )
    .await
    .unwrap();
    namidb_query::exec::apply_join::set_carry_for_tests(None);
    assert_eq!(
        row(RowRoute::UnwindPruned),
        before,
        "UNWIND under CALL pruned"
    );
    drop(_p);
    let _legacy = Pipeline::set(false);
    let counts: Vec<u64> = RowRoute::ALL.iter().map(|r| row(*r)).collect();
    for query in [
        "MATCH (a:A) UNWIND [1, 2] AS i RETURN i",
        "MATCH (a:A) WITH a, a.v AS v RETURN v",
        "WITH range(1, 5) AS xs RETURN reduce(acc = [], x IN xs | acc + x) AS l",
        "UNWIND range(1, 5) AS x RETURN count(x) AS c",
    ] {
        read(&w, query, false, 256 * MIB).await.unwrap();
    }
    let after: Vec<u64> = RowRoute::ALL.iter().map(|r| row(*r)).collect();
    assert_eq!(after, counts, "legacy mode took a 3.6 route");
}

/// A large bound value next to an UNWIND that does not read it is no longer
/// copied onto every output row: with the copying paths this needs 20,000
/// copies of a 20,000-item list.
#[tokio::test(flavor = "current_thread")]
async fn unread_bindings_are_not_copied_per_element() {
    let _serial = serial();
    let w = writer("rp-unread").await;
    let _p = Pipeline::set(true);
    for query in [
        "WITH range(1, 20000) AS xs, range(1, 20000) AS ys UNWIND xs AS x RETURN sum(x) AS s",
        "WITH range(1, 20000) AS xs, range(1, 20000) AS ys UNWIND ys AS y RETURN count(y) AS c, size(xs) AS s",
    ] {
        let started = Instant::now();
        let rows = read(&w, query, false, 64 * MIB)
            .await
            .unwrap_or_else(|e| panic!("{query}: {e}"));
        assert_eq!(rows.len(), 1, "{query}");
        assert!(started.elapsed() < Duration::from_secs(10), "{query}");
    }
    // The second shape still reads xs after the UNWIND (as a grouping key);
    // it fits because the UNWIND folds into the streamed aggregate. The
    // first query is one 3.5.4 refused.
    let _legacy = Pipeline::set(false);
    let err = read(
        &w,
        "WITH range(1, 20000) AS xs, range(1, 20000) AS ys UNWIND xs AS x RETURN sum(x) AS s",
        false,
        64 * MIB,
    )
    .await
    .expect_err("3.5.4 copies ys onto every element's row");
    assert!(err.contains("memory"), "{err}");
}

#[tokio::test(flavor = "current_thread")]
async fn writes_after_unwind_match_the_copying_paths() {
    let _serial = serial();
    for (n, statement) in [
        "MATCH (a:A) UNWIND [1, 2] AS i CREATE (:T {v: a.v, i: i})",
        "MATCH (a:A) WITH a, a.xs AS xs UNWIND xs AS x SET a.n = coalesce(a.n, 0) + x",
        "MATCH (a:A) UNWIND [1, 2] AS i MERGE (t:T {v: a.v % 3}) ON CREATE SET t.c = i ON MATCH SET t.c = t.c + i",
        "MATCH (a:A) WITH a, [a.v] AS vs UNWIND vs AS v MATCH (b:B) WHERE b.v = v % 3 CREATE (a)-[:S {v: v}]->(b)",
        "MATCH (a:A) UNWIND [1] AS i WITH a, i WHERE a.v > 6 DETACH DELETE a",
    ]
    .iter()
    .enumerate()
    {
        let mut states = Vec::new();
        for on in [false, true] {
            let mut w = graph(&format!("rp-w{n}-{on}")).await;
            let _p = Pipeline::set(on);
            write(&mut w, statement).await;
            let dump = read(
                &w,
                "MATCH (x) OPTIONAL MATCH (x)-[r]->(y) \
                 RETURN labels(x) AS l, properties(x) AS p, type(r) AS t, properties(r) AS rp, y.v AS yv",
                false,
                256 * MIB,
            )
            .await
            .unwrap();
            states.push(dump);
        }
        assert_eq!(states[0], states[1], "{statement}");
    }
}

#[tokio::test(flavor = "current_thread")]
async fn foreach_scopes_match_the_copying_paths() {
    let _serial = serial();
    for (n, statement) in [
        // Read-modify-write accumulates across iterations.
        "MATCH (a:A) FOREACH (i IN [1, 2, 3] | SET a.n = coalesce(a.n, 0) + i)",
        // A binding the body does not name, next to one it does.
        "MATCH (a:A) WITH a, a.xs AS xs, a.v AS v FOREACH (i IN xs | SET a.n = coalesce(a.n, v) + i)",
        // Nested FOREACH reading the outer loop variable and an outer node.
        "MATCH (a:A) WHERE a.v < 4 FOREACH (i IN [1, 2] | FOREACH (j IN [i, i * 10] | SET a.m = coalesce(a.m, 0) + j))",
        // CREATE and MERGE that read outer bindings.
        "MATCH (a:A), (b:B) WHERE b.v = a.v % 3 + 1 FOREACH (i IN [1, 2] | CREATE (a)-[:F {i: i}]->(b))",
        "MATCH (a:A) WITH a, a.tag AS tag FOREACH (i IN [1, 2] | MERGE (t:T {tag: coalesce(tag, 'none')}) ON MATCH SET t.n = coalesce(t.n, 0) + i)",
        // A second node the body sets, accumulating through the carried row.
        "MATCH (a:A)-[:R]->(b:A) FOREACH (i IN [1, 2] | SET b.n = coalesce(b.n, 0) + i, a.k = i)",
        // Labels and removals.
        "MATCH (a:A) FOREACH (i IN CASE WHEN a.v > 6 THEN [1] ELSE [] END | SET a:Big REMOVE a.tag)",
    ]
    .iter()
    .enumerate()
    {
        let mut states = Vec::new();
        for on in [false, true] {
            let mut w = graph(&format!("rp-f{n}-{on}")).await;
            let _p = Pipeline::set(on);
            write(&mut w, statement).await;
            let dump = read(
                &w,
                "MATCH (x) OPTIONAL MATCH (x)-[r]->(y) \
                 RETURN labels(x) AS l, properties(x) AS p, type(r) AS t, properties(r) AS rp, y.v AS yv",
                false,
                256 * MIB,
            )
            .await
            .unwrap();
            states.push(dump);
        }
        assert_eq!(states[0], states[1], "{statement}");
    }
}

#[tokio::test(flavor = "current_thread")]
async fn foreach_over_a_bound_list_is_linear() {
    let _serial = serial();
    let mut w = writer("rp-foreach-linear").await;
    let _p = Pipeline::set(true);
    let before = row(RowRoute::ForeachPruned);
    let started = Instant::now();
    // Each iteration used to copy the row, the 8,000-item list included.
    write(
        &mut w,
        "WITH range(1, 8000) AS xs, 'pad' AS pad FOREACH (x IN xs | CREATE (:Item {v: x}))",
    )
    .await;
    assert!(started.elapsed() < Duration::from_secs(30));
    assert!(row(RowRoute::ForeachPruned) > before);
    let n = read(
        &w,
        "MATCH (i:Item) RETURN count(i) AS n, sum(i.v) AS s",
        false,
        64 * MIB,
    )
    .await
    .unwrap();
    assert_eq!(
        n,
        vec!["n=Some(Integer(8000)), s=Some(Integer(32004000))".to_string()]
    );
}

/// `WITH d.text AS t RETURN sum(size(toUpper(t)))`: the projection frees
/// each node as it extracts the text, so the working set is the texts, not
/// the nodes plus the texts.
#[tokio::test(flavor = "current_thread")]
async fn projection_releases_its_input() {
    let _serial = serial();
    let mut w = writer("rp-project").await;
    let text: String = "abcdefgh".repeat(512);
    let mut params = BTreeMap::new();
    params.insert("t".to_string(), RuntimeValue::String(text.clone()));
    let plan =
        plan_of("UNWIND range(1, 3000) AS i CREATE (:Doc {id: i, text: $t, pad: $t + $t, k: i})");
    execute_write(&plan, &mut w, &params).await.unwrap();
    let query = "MATCH (d:Doc) WITH d.text AS t RETURN sum(size(toUpper(t))) AS n";
    let mut peaks = Vec::new();
    for on in [false, true] {
        let _p = Pipeline::set(on);
        let plan = plan_of(query);
        let snap = w.snapshot();
        let budget = Arc::new(QueryMemoryBudget::new(512 * MIB));
        let rows = with_query_memory(
            Some(Arc::clone(&budget)),
            execute_with_limits(&plan, &snap, &Params::new(), None, None),
        )
        .await
        .unwrap();
        assert_eq!(
            rows[0].get("n"),
            Some(&RuntimeValue::Integer(3000 * text.len() as i64))
        );
        peaks.push(budget.peak_bytes());
    }
    eprintln!(
        "W1 shape peak charge: legacy {} B, pipeline {} B",
        peaks[0], peaks[1]
    );
    assert!(
        peaks[1] <= peaks[0],
        "pipeline peak {} > legacy {}",
        peaks[1],
        peaks[0]
    );
}

#[tokio::test(flavor = "current_thread")]
async fn errors_stay_errors() {
    let _serial = serial();
    let w = writer("rp-errors").await;
    for query in [
        "UNWIND [1, 2] AS x RETURN x + true AS e",
        "WITH [1, 2] AS xs RETURN reduce(s = 0, x IN xs | s + true) AS e",
        "WITH [1, 2] AS xs, 3 AS k RETURN [x IN xs | x + k + true] AS e",
    ] {
        let off = {
            let _p = Pipeline::set(false);
            read(&w, query, false, 64 * MIB).await
        };
        let on = {
            let _p = Pipeline::set(true);
            read(&w, query, false, 64 * MIB).await
        };
        assert!(off.is_err(), "{query}: {off:?}");
        assert_eq!(on, off, "{query}");
    }
}

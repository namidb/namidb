//! 3.8 (Q3): `OPTIONAL CALL` (procedures and subqueries), the `CALL (*)`
//! scope, and pattern comprehensions / COUNT / COLLECT / EXISTS in the
//! remaining clause positions (procedure arguments, CREATE / MERGE property
//! maps and MERGE actions, inline MATCH property maps, FOREACH lists),
//! end to end against an in-memory namespace.
//!
//! Each new form is checked against an equivalent query written without it
//! (differential, on random graphs where it matters) or against
//! hand-computed results.

use std::sync::Arc;

use namidb_core::id::NamespaceId;
use namidb_query::exec::plan_routes;
use namidb_query::{
    execute, execute_write, lower, optimize, parse, Params, Row, RuntimeValue, StatsCatalog,
};
use namidb_storage::{NamespacePaths, WriterSession};
use object_store::memory::InMemory;

async fn writer(name: &str) -> WriterSession {
    WriterSession::open(
        Arc::new(InMemory::new()),
        NamespacePaths::new("tenants", NamespaceId::new(name).unwrap()),
    )
    .await
    .unwrap()
}

async fn write(w: &mut WriterSession, q: &str) -> namidb_query::WriteOutcome {
    let plan = lower(&parse(q).unwrap_or_else(|e| panic!("parse {q}: {e:?}")))
        .unwrap_or_else(|e| panic!("lower {q}: {e:?}"));
    execute_write(&plan, w, &Params::new())
        .await
        .unwrap_or_else(|e| panic!("write {q}: {e}"))
}

async fn try_read(w: &WriterSession, q: &str) -> Result<Vec<Row>, String> {
    let parsed = parse(q).map_err(|e| format!("parse: {e:?}"))?;
    let plan = lower(&parsed).map_err(|e| format!("lower: {}", e.message))?;
    let plan = optimize(plan, &StatsCatalog::empty());
    let snap = w.snapshot();
    execute(&plan, &snap, &Params::new())
        .await
        .map_err(|e| format!("execute: {e}"))
}

async fn read(w: &WriterSession, q: &str) -> Vec<Row> {
    try_read(w, q)
        .await
        .unwrap_or_else(|e| panic!("`{q}`: {e}"))
}

/// Rows as sorted `k=v|k=v` strings (row order is not part of the check).
fn render(rows: &[Row]) -> Vec<String> {
    let mut out: Vec<String> = rows
        .iter()
        .map(|row| {
            row.bindings
                .iter()
                .map(|(k, v)| format!("{k}={v:?}"))
                .collect::<Vec<_>>()
                .join("|")
        })
        .collect();
    out.sort();
    out
}

/// Rows in order (for statements with an ORDER BY).
fn ordered(rows: &[Row]) -> Vec<String> {
    rows.iter()
        .map(|row| {
            row.bindings
                .iter()
                .map(|(k, v)| format!("{k}={v:?}"))
                .collect::<Vec<_>>()
                .join("|")
        })
        .collect()
}

fn int(v: i64) -> RuntimeValue {
    RuntimeValue::Integer(v)
}

fn col(rows: &[Row], name: &str) -> Vec<RuntimeValue> {
    rows.iter()
        .map(|r| r.get(name).cloned().unwrap_or(RuntimeValue::Null))
        .collect()
}

/// Docs for search.bm25, and a small graph: L1 -T-> A(1), A(2), A(3);
/// L2 -T-> A(4); L3 alone; L1 -R-> X(n: 1..2).
async fn corpus(name: &str) -> WriterSession {
    let mut w = writer(name).await;
    write(
        &mut w,
        "CREATE (:Doc {title: 't1', body: 'alpha beta'}), \
                (:Doc {title: 't2', body: 'alpha alpha gamma'}), \
                (:Doc {title: 't3', body: 'beta delta'}), \
                (:Doc {title: 't4', body: 'gamma'})",
    )
    .await;
    write(
        &mut w,
        "CREATE (l1:L {name: 'L1'}), (l2:L {name: 'L2'}), (:L {name: 'L3'}), \
                (l1)-[:T]->(:A {num: 1}), (l1)-[:T]->(:A {num: 2}), (l1)-[:T]->(:A {num: 3}), \
                (l2)-[:T]->(:A {num: 4}), \
                (l1)-[:R]->(:X {n: 1}), (l1)-[:R]->(:X {n: 2})",
    )
    .await;
    w
}

struct Lcg(u64);
impl Lcg {
    fn below(&mut self, n: u64) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) % n
    }
}

/// A random graph of `P {id, w}` nodes (some without `w`) and `K`
/// relationships (parallel ones and self-loops included).
async fn random_graph(name: &str, seed: u64) -> WriterSession {
    let mut w = writer(name).await;
    let mut rng = Lcg(seed);
    let nodes = 12 + rng.below(8) as i64;
    let mut create = Vec::new();
    for id in 0..nodes {
        if rng.below(5) == 0 {
            create.push(format!("(:P {{id: {id}}})"));
        } else {
            create.push(format!("(:P {{id: {id}, w: {}}})", rng.below(4)));
        }
    }
    write(&mut w, &format!("CREATE {}", create.join(", "))).await;
    let edges = rng.below(30) + 5;
    for _ in 0..edges {
        let (a, b) = (rng.below(nodes as u64), rng.below(nodes as u64));
        write(
            &mut w,
            &format!("MATCH (a:P {{id: {a}}}), (b:P {{id: {b}}}) CREATE (a)-[:K]->(b)"),
        )
        .await;
    }
    w
}

// ───────────────────────── OPTIONAL CALL: procedures ─────────────────────────

const BM25: &str = "{label: 'Doc', text_property: 'body', query: q, k: 2}";

#[tokio::test]
async fn optional_call_procedure_keeps_rows_without_hits() {
    let w = corpus("q3-optcall-proc").await;
    let before = plan_routes::counters();
    let got = read(
        &w,
        &format!(
            "UNWIND ['alpha', 'zzz', 'alpha'] AS q \
             OPTIONAL CALL search.bm25({BM25}) YIELD node \
             RETURN q, node.title AS t"
        ),
    )
    .await;
    let after = plan_routes::counters();
    // The plain CALL drops the row without hits; OPTIONAL keeps it once.
    let plain = read(
        &w,
        &format!(
            "UNWIND ['alpha', 'zzz', 'alpha'] AS q \
             CALL search.bm25({BM25}) YIELD node RETURN q, node.title AS t"
        ),
    )
    .await;
    let mut want = render(&plain);
    want.push("q=String(\"zzz\")|t=Null".to_string());
    want.sort();
    assert_eq!(render(&got), want);
    assert_eq!(plain.len(), 4, "two hits per 'alpha' row");
    // Three rows, two distinct arguments: two invocations.
    assert!(after.procedure_apply_rows >= before.procedure_apply_rows + 3);
    assert!(after.procedure_apply_calls >= before.procedure_apply_calls + 2);
}

#[tokio::test]
async fn optional_call_yield_where_is_part_of_the_optional_call() {
    let w = corpus("q3-optcall-where").await;
    // The WHERE rejects every record of 'alpha': the row is kept with NULL,
    // like OPTIONAL MATCH ... WHERE.
    let got = read(
        &w,
        &format!(
            "UNWIND ['alpha', 'gamma'] AS q \
             OPTIONAL CALL search.bm25({BM25}) YIELD node WHERE node.title = 't4' \
             RETURN q, node.title AS t ORDER BY q"
        ),
    )
    .await;
    assert_eq!(
        ordered(&got),
        vec![
            "q=String(\"alpha\")|t=Null".to_string(),
            "q=String(\"gamma\")|t=String(\"t4\")".to_string(),
        ]
    );
    // The WHERE may read the input row.
    let got = read(
        &w,
        &format!(
            "UNWIND [['alpha', 't2'], ['beta', 'none']] AS pair WITH pair[0] AS q, pair[1] AS want \
             OPTIONAL CALL search.bm25({BM25}) YIELD node WHERE node.title = want \
             RETURN q, node.title AS t ORDER BY q"
        ),
    )
    .await;
    assert_eq!(
        ordered(&got),
        vec![
            "q=String(\"alpha\")|t=String(\"t2\")".to_string(),
            "q=String(\"beta\")|t=Null".to_string(),
        ]
    );
}

#[tokio::test]
async fn optional_call_with_constant_arguments_and_as_the_first_clause() {
    let w = corpus("q3-optcall-const").await;
    let got = read(
        &w,
        "MATCH (l:L) OPTIONAL CALL search.bm25({label: 'Doc', text_property: 'body', \
         query: 'zzz', k: 2}) YIELD node RETURN l.name AS l, node ORDER BY l",
    )
    .await;
    assert_eq!(col(&got, "node"), vec![RuntimeValue::Null; 3]);
    let got = read(
        &w,
        "MATCH (l:L) OPTIONAL CALL search.bm25({label: 'Doc', text_property: 'body', \
         query: 'gamma', k: 1}) YIELD node RETURN l.name AS l, node.title AS t ORDER BY l",
    )
    .await;
    assert_eq!(got.len(), 3);
    assert!(col(&got, "t").iter().all(|t| t != &RuntimeValue::Null));
    // First clause: one NULL row when the procedure finds nothing, its
    // records otherwise.
    let got = read(
        &w,
        "OPTIONAL CALL search.bm25({label: 'Doc', text_property: 'body', query: 'zzz'}) \
         YIELD node, score RETURN node, score",
    )
    .await;
    assert_eq!(render(&got), vec!["node=Null|score=Null".to_string()]);
    let got = read(
        &w,
        "OPTIONAL CALL search.bm25({label: 'Doc', text_property: 'body', query: 'delta'}) \
         YIELD node RETURN node.title AS t",
    )
    .await;
    assert_eq!(col(&got, "t"), vec![RuntimeValue::String("t3".into())]);
}

#[tokio::test]
async fn optional_call_needs_yield_and_refuses_subqueries_in_its_arguments() {
    let w = corpus("q3-optcall-refuse").await;
    let err = try_read(&w, "OPTIONAL CALL db.labels()").await.unwrap_err();
    assert!(err.contains("YIELD"), "{err}");
    let err = try_read(
        &w,
        "MATCH (l:L) OPTIONAL CALL search.bm25({label: 'Doc', text_property: 'body', \
         query: head([(l)-[:T]->(a) | 'alpha'])}) YIELD node RETURN node",
    )
    .await
    .unwrap_err();
    assert!(err.contains("OPTIONAL CALL cannot hold"), "{err}");
}

// ───────────────────────── OPTIONAL CALL: subqueries ─────────────────────────

#[tokio::test]
async fn optional_call_subquery_pads_rows_without_an_answer() {
    let w = corpus("q3-optcall-sub").await;
    let got = read(
        &w,
        "MATCH (l:L) OPTIONAL CALL (l) { MATCH (l)-[:T]->(a) WHERE a.num > 1 RETURN a.num AS n } \
         RETURN l.name AS l, n ORDER BY l, n",
    )
    .await;
    assert_eq!(
        ordered(&got),
        vec![
            "l=String(\"L1\")|n=Integer(2)",
            "l=String(\"L1\")|n=Integer(3)",
            "l=String(\"L2\")|n=Integer(4)",
            "l=String(\"L3\")|n=Null",
        ]
    );
    // The legacy importing-WITH form too.
    let legacy = read(
        &w,
        "MATCH (l:L) OPTIONAL CALL { WITH l MATCH (l)-[:T]->(a) WHERE a.num > 1 \
         RETURN a.num AS n } RETURN l.name AS l, n ORDER BY l, n",
    )
    .await;
    assert_eq!(ordered(&legacy), ordered(&got));
    // A plain CALL drops L3.
    let plain = read(
        &w,
        "MATCH (l:L) CALL (l) { MATCH (l)-[:T]->(a) WHERE a.num > 1 RETURN a.num AS n } \
         RETURN l.name AS l, n",
    )
    .await;
    assert_eq!(plain.len(), 3);
}

#[tokio::test]
async fn optional_call_with_an_aggregate_body_yields_zero_not_null() {
    let w = corpus("q3-optcall-agg").await;
    let got = read(
        &w,
        "MATCH (l:L) OPTIONAL CALL (l) { MATCH (l)-[:T]->(a) RETURN count(a) AS n } \
         RETURN l.name AS l, n ORDER BY l",
    )
    .await;
    assert_eq!(col(&got, "n"), vec![int(3), int(1), int(0)]);
}

#[tokio::test]
async fn optional_call_uncorrelated_runs_once_and_pads_when_empty() {
    let w = corpus("q3-optcall-uncorr").await;
    let got = read(
        &w,
        "MATCH (l:L) OPTIONAL CALL { MATCH (x:X) WHERE x.n > 5 RETURN x.n AS n } \
         RETURN l.name AS l, n ORDER BY l",
    )
    .await;
    assert_eq!(col(&got, "n"), vec![RuntimeValue::Null; 3]);
    let got = read(
        &w,
        "MATCH (l:L) OPTIONAL CALL () { MATCH (x:X) RETURN x.n AS n } \
         RETURN l.name AS l, n ORDER BY l, n",
    )
    .await;
    assert_eq!(got.len(), 6);
    // As the first clause.
    let got = read(
        &w,
        "OPTIONAL CALL { MATCH (x:X) WHERE x.n > 5 RETURN x.n AS n } RETURN n",
    )
    .await;
    assert_eq!(col(&got, "n"), vec![RuntimeValue::Null]);
}

#[tokio::test]
async fn optional_call_refuses_writes_and_in_transactions() {
    let w = corpus("q3-optcall-write").await;
    for q in [
        "MATCH (l:L) OPTIONAL CALL (l) { CREATE (l)-[:T]->(:A {num: 9}) RETURN 1 AS one } RETURN one",
        "MATCH (l:L) OPTIONAL CALL (l) { SET l.x = 1 } RETURN l",
    ] {
        let err = try_read(&w, q).await.unwrap_err();
        assert!(err.contains("cannot write"), "{q}: {err}");
    }
    let err = try_read(
        &w,
        "MATCH (l:L) OPTIONAL CALL (l) { MATCH (l)-->(a) RETURN a } IN TRANSACTIONS RETURN a",
    )
    .await
    .unwrap_err();
    assert!(err.contains("IN TRANSACTIONS"), "{err}");
}

#[tokio::test]
async fn optional_call_equals_optional_match_on_random_graphs() {
    for seed in 0..6u64 {
        let w = random_graph(&format!("q3-optcall-diff-{seed}"), seed * 7 + 1).await;
        for (call, matched) in [
            (
                "MATCH (a:P) OPTIONAL CALL (a) { MATCH (a)-[:K]->(b) WHERE b.w > 1 \
                 RETURN b.id AS y } RETURN a.id AS x, y",
                "MATCH (a:P) OPTIONAL MATCH (a)-[:K]->(b) WHERE b.w > 1 \
                 RETURN a.id AS x, b.id AS y",
            ),
            (
                "MATCH (a:P) WHERE a.id < 6 OPTIONAL CALL (a) { MATCH (a)-[:K]->(b)-[:K]->(c) \
                 RETURN c.id AS y } RETURN a.id AS x, y",
                "MATCH (a:P) WHERE a.id < 6 OPTIONAL MATCH (a)-[:K]->(b)-[:K]->(c) \
                 RETURN a.id AS x, c.id AS y",
            ),
            (
                "MATCH (a:P) OPTIONAL CALL (*) { MATCH (a)<-[:K]-(b) WHERE b.w = a.w \
                 RETURN b.id AS y } RETURN a.id AS x, y",
                "MATCH (a:P) OPTIONAL MATCH (a)<-[:K]-(b) WHERE b.w = a.w \
                 RETURN a.id AS x, b.id AS y",
            ),
        ] {
            let got = read(&w, call).await;
            let want = read(&w, matched).await;
            assert_eq!(render(&got), render(&want), "seed {seed}: {call}");
        }
    }
}

// ───────────────────────────────── CALL (*) ─────────────────────────────────

#[tokio::test]
async fn call_star_imports_the_outer_scope() {
    let w = corpus("q3-call-star").await;
    let star = read(
        &w,
        "UNWIND ['a', 'b'] AS q CALL (*) { RETURN q + '!' AS r } RETURN q, r",
    )
    .await;
    let listed = read(
        &w,
        "UNWIND ['a', 'b'] AS q CALL (q) { RETURN q + '!' AS r } RETURN q, r",
    )
    .await;
    assert_eq!(render(&star), render(&listed));
    assert_eq!(star.len(), 2);
    // After MATCH (a)-[r]->(b) the body sees a, r and b.
    let got = read(
        &w,
        "MATCH (l:L)-[t:T]->(a:A) CALL (*) { RETURN l.name + '-' + type(t) + '-' + \
         toString(a.num) AS s } RETURN s ORDER BY s",
    )
    .await;
    assert_eq!(
        col(&got, "s"),
        ["L1-T-1", "L1-T-2", "L1-T-3", "L2-T-4"]
            .iter()
            .map(|s| RuntimeValue::String(s.to_string()))
            .collect::<Vec<_>>()
    );
    // A body that names no outer variable is uncorrelated.
    let got = read(
        &w,
        "MATCH (l:L) CALL (*) { MATCH (x:X) RETURN count(x) AS c } RETURN l.name AS l, c",
    )
    .await;
    assert_eq!(col(&got, "c"), vec![int(2); 3]);
    // Aggregates per imported row, as CALL (l) does.
    let got = read(
        &w,
        "MATCH (l:L) CALL (*) { MATCH (l)-[:T]->(a) RETURN count(a) AS c } \
         RETURN l.name AS l, c ORDER BY l",
    )
    .await;
    assert_eq!(col(&got, "c"), vec![int(3), int(1), int(0)]);
}

#[tokio::test]
async fn call_star_cannot_return_an_outer_name() {
    let w = corpus("q3-call-star-shadow").await;
    let err = try_read(&w, "MATCH (l:L) CALL (*) { RETURN 1 AS l } RETURN l")
        .await
        .unwrap_err();
    assert!(err.contains("already declared"), "{err}");
    let err = try_read(&w, "MATCH (l:L) CALL (*) { WITH l RETURN l } RETURN l")
        .await
        .unwrap_err();
    assert!(err.contains("already declared"), "{err}");
}

#[tokio::test]
async fn call_star_imports_only_what_the_body_reads() {
    let w = corpus("q3-call-star-narrow").await;
    let q = "MATCH (l:L) WITH l, range(1, 1000) AS big \
             CALL (*) { MATCH (l)-[:T]->(a) RETURN count(a) AS c } RETURN l.name AS l, c";
    let plan = format!("{:?}", lower(&parse(q).unwrap()).unwrap());
    assert!(
        plan.contains("Argument { bindings: [\"l\"] }"),
        "the body reads only l: {plan}"
    );
    let got = read(&w, &format!("{q} ORDER BY l")).await;
    assert_eq!(col(&got, "c"), vec![int(3), int(1), int(0)]);
    // A `*` projection inside the body imports everything.
    let q = "MATCH (l:L) WITH l, 5 AS k CALL (*) { WITH * RETURN k + 1 AS k1 } RETURN k1";
    let plan = format!("{:?}", lower(&parse(q).unwrap()).unwrap());
    assert!(plan.contains("\"k\", \"l\""), "{plan}");
    assert_eq!(col(&read(&w, q).await, "k1"), vec![int(6); 3]);
}

#[tokio::test]
async fn call_star_never_imports_hidden_bindings() {
    let w = corpus("q3-call-star-hidden").await;
    // The hoisted COUNT { } column and the anonymous node are internal.
    let got = read(
        &w,
        "MATCH (l:L)-[:T]->() WHERE COUNT { (l)-[:R]->() } >= 0 \
         CALL (*) { WITH * RETURN count(*) AS c } RETURN l.name AS l, c ORDER BY l",
    )
    .await;
    assert_eq!(col(&got, "c"), vec![int(1); 4]);
    let got = read(
        &w,
        "MATCH (l:L) WITH l, COUNT { (l)-[:T]->() } AS n CALL (*) { WITH * RETURN n AS m } \
         WITH * RETURN l.name AS l, m ORDER BY l",
    )
    .await;
    assert_eq!(col(&got, "m"), vec![int(3), int(1), int(0)]);
}

// ───────────── pattern comprehensions and subqueries, new positions ─────────────

#[tokio::test]
async fn size_of_a_pattern_comprehension_equals_the_collect_on_random_graphs() {
    for seed in 0..5u64 {
        let w = random_graph(&format!("q3-pc-size-{seed}"), seed * 13 + 5).await;
        let a = read(
            &w,
            "MATCH (a:P) OPTIONAL MATCH (a)-[:K]->(m:P) WHERE m.id = 0 WITH a, m \
             RETURN a.id AS x, size([(m)-[:K]->(b) WHERE b.w > 0 | b.id]) AS n",
        )
        .await;
        let b = read(
            &w,
            "MATCH (a:P) OPTIONAL MATCH (a)-[:K]->(m:P) WHERE m.id = 0 WITH a, m \
             RETURN a.id AS x, size(COLLECT { MATCH (m)-[:K]->(b) WHERE b.w > 0 RETURN b.id }) AS n",
        )
        .await;
        let c = read(
            &w,
            "MATCH (a:P) OPTIONAL MATCH (a)-[:K]->(m:P) WHERE m.id = 0 WITH a, m \
             RETURN a.id AS x, size([y IN [(m)-[:K]->(b) WHERE b.w > 0 | b.id] | y]) AS n",
        )
        .await;
        assert_eq!(render(&a), render(&b), "seed {seed}");
        assert_eq!(render(&a), render(&c), "seed {seed}");
        let d = read(
            &w,
            "MATCH (a:P) RETURN a.id AS x, size([(a)-[:K]->(b) | b.w]) AS n",
        )
        .await;
        let e = read(
            &w,
            "MATCH (a:P) OPTIONAL MATCH (a)-[k:K]->() RETURN a.id AS x, count(k) AS n",
        )
        .await;
        assert_eq!(render(&d), render(&e), "seed {seed}");
    }
}

#[tokio::test]
async fn size_of_a_comprehension_keeps_the_projection_errors() {
    let w = corpus("q3-pc-size-err").await;
    let err = try_read(
        &w,
        "MATCH (l:L {name: 'L1'}) RETURN size([(l)-[:T]->(a) | a.num / 0]) AS n",
    )
    .await
    .unwrap_err();
    assert!(err.to_lowercase().contains("zero"), "{err}");
}

#[tokio::test]
async fn pattern_comprehensions_in_expression_positions() {
    let w = corpus("q3-pc-positions").await;
    let cases: [(&str, Vec<RuntimeValue>); 6] = [
        (
            "MATCH (l:L) WHERE size([(l)-[:T]->(a) | a]) > 1 RETURN l.name AS v",
            vec![RuntimeValue::String("L1".into())],
        ),
        (
            "MATCH (l:L) RETURN l.name AS v ORDER BY size([(l)-[:T]->(a) | a]) DESC, v",
            ["L1", "L2", "L3"]
                .iter()
                .map(|s| RuntimeValue::String(s.to_string()))
                .collect(),
        ),
        (
            "MATCH (l:L) RETURN CASE WHEN l.name = 'L3' THEN -1 \
             ELSE size([(l)-[:T]->(a) | a]) END AS v ORDER BY v",
            vec![int(-1), int(1), int(3)],
        ),
        (
            "MATCH (l:L) RETURN coalesce(head([(l)-[:T]->(a) WHERE a.num > 2 | a.num]), 0) AS v \
             ORDER BY v",
            vec![int(0), int(3), int(4)],
        ),
        (
            "MATCH (l:L {name: 'L1'}) RETURN [x IN [1, 2] | size([(l)-[:T]->(a) WHERE a.num > x \
             | a])] AS v",
            vec![RuntimeValue::List(vec![int(2), int(1)])],
        ),
        (
            "WITH 'L1' AS name RETURN EXISTS { MATCH (l:L {name: name})-[:R]->() } AS v",
            vec![RuntimeValue::Bool(true)],
        ),
    ];
    for (q, want) in cases {
        assert_eq!(col(&read(&w, q).await, "v"), want, "{q}");
    }
}

#[tokio::test]
async fn pattern_comprehension_in_an_inline_match_property_map() {
    let w = corpus("q3-pc-match-map").await;
    // The value reads an outer variable.
    let got = read(
        &w,
        "MATCH (l:L {name: 'L1'}) MATCH (a:A {num: size([(l)-[:R]->(x) | x])}) RETURN a.num AS v",
    )
    .await;
    assert_eq!(col(&got, "v"), vec![int(2)]);
    // The value reads a variable of the same pattern, and the node is
    // anonymous.
    let got = read(
        &w,
        "MATCH (l:L)-[:T]->(:A {num: size([(l)-[:R]->(x) | x]) + 1}) RETURN l.name AS v",
    )
    .await;
    assert_eq!(col(&got, "v"), vec![RuntimeValue::String("L1".into())]);
    let want = read(
        &w,
        "MATCH (l:L)-[:T]->(a:A) WHERE a.num = size([(l)-[:R]->(x) | x]) + 1 RETURN l.name AS v",
    )
    .await;
    assert_eq!(render(&got), render(&want));
    // OPTIONAL MATCH: the moved conjunct stays part of the optional pattern.
    let got = read(
        &w,
        "MATCH (l:L) OPTIONAL MATCH (l)-[:T]->(a:A {num: size([(l)-[:R]->(x) | x])}) \
         RETURN l.name AS l, a.num AS v ORDER BY l",
    )
    .await;
    assert_eq!(
        col(&got, "v"),
        vec![int(2), RuntimeValue::Null, RuntimeValue::Null]
    );
    // A plain key next to the moved one keeps working.
    let got = read(
        &w,
        "MATCH (l:L {name: 'L1', x: COUNT { (l)-[:R]->() } - 2}) RETURN l.name AS v",
    )
    .await;
    assert!(got.is_empty());
}

#[tokio::test]
async fn pattern_comprehension_in_procedure_arguments() {
    let w = corpus("q3-pc-call-args").await;
    let got = read(
        &w,
        "MATCH (l:L {name: 'L1'}) CALL search.bm25({label: 'Doc', text_property: 'body', \
         query: head([(l)-[:R]->(x) WHERE x.n = 1 | 'delta']), k: 2}) YIELD node \
         RETURN node.title AS v",
    )
    .await;
    assert_eq!(col(&got, "v"), vec![RuntimeValue::String("t3".into())]);
    // A leading CALL: an uncorrelated comprehension, and the hoisted column
    // does not show in the result.
    let got = read(
        &w,
        "CALL search.bm25({label: 'Doc', text_property: 'body', \
         query: head([(x:X)<-[:R]-(:L) WHERE x.n = 2 | 'gamma']), k: 5}) YIELD node",
    )
    .await;
    assert_eq!(got.len(), 2);
    assert!(got.iter().all(|r| r.bindings.len() == 1), "{got:?}");
}

#[tokio::test]
async fn pattern_comprehensions_in_create_merge_and_foreach() {
    let mut w = corpus("q3-pc-writes").await;
    write(
        &mut w,
        "MATCH (l:L) CREATE (:C {of: l.name, n: size([(l)-[:T]->(a) | a.num])})",
    )
    .await;
    let got = read(&w, "MATCH (c:C) RETURN c.of AS l, c.n AS n ORDER BY l").await;
    assert_eq!(col(&got, "n"), vec![int(3), int(1), int(0)]);
    // A relationship property.
    write(
        &mut w,
        "MATCH (l:L {name: 'L2'}), (x:X {n: 1}) \
         CREATE (l)-[:S {k: COUNT { (l)-[:T]->() }}]->(x)",
    )
    .await;
    let got = read(&w, "MATCH (:L)-[s:S]->() RETURN s.k AS v").await;
    assert_eq!(col(&got, "v"), vec![int(1)]);
    // MERGE pattern map and ON CREATE / ON MATCH SET.
    write(
        &mut w,
        "MATCH (l:L) MERGE (m:M {of: l.name, n: size([(l)-[:T]->(a) | a])}) \
         ON CREATE SET m.created = size([(l)-[:R]->(x) | x])",
    )
    .await;
    write(
        &mut w,
        "MATCH (l:L) MERGE (m:M {of: l.name, n: size([(l)-[:T]->(a) | a])}) \
         ON MATCH SET m.matched = COUNT { (l)-[:R]->() } + 10",
    )
    .await;
    let got = read(
        &w,
        "MATCH (m:M) RETURN m.of AS l, m.n AS n, m.created AS c, m.matched AS mm ORDER BY l",
    )
    .await;
    assert_eq!(col(&got, "n"), vec![int(3), int(1), int(0)]);
    assert_eq!(col(&got, "c"), vec![int(2), int(0), int(0)]);
    assert_eq!(col(&got, "mm"), vec![int(12), int(10), int(10)]);
    // FOREACH over a pattern comprehension.
    write(
        &mut w,
        "MATCH (l:L {name: 'L1'}) FOREACH (a IN [(l)-[:T]->(a) WHERE a.num >= 2 | a] | \
         SET a.big = true)",
    )
    .await;
    let got = read(&w, "MATCH (a:A) WHERE a.big RETURN a.num AS v ORDER BY v").await;
    assert_eq!(col(&got, "v"), vec![int(2), int(3)]);
}

#[tokio::test]
async fn a_merge_value_cannot_read_what_the_merge_binds() {
    let mut w = corpus("q3-pc-merge-own").await;
    let q = "MERGE (m:M {of: 'x'}) ON CREATE SET m.n = size([(m)-->() | 1])";
    let plan = lower(&parse(q).unwrap());
    let err = plan.unwrap_err();
    assert!(err.message.contains("introduces"), "{}", err.message);
    // Computing it after the MERGE works.
    write(
        &mut w,
        "MERGE (m:M {of: 'x'}) WITH m SET m.n = size([(m)-->() | 1])",
    )
    .await;
    let got = read(&w, "MATCH (m:M {of: 'x'}) RETURN m.n AS v").await;
    assert_eq!(col(&got, "v"), vec![int(0)]);
}

#[tokio::test]
async fn the_remaining_unsupported_position_names_itself() {
    let w = corpus("q3-pc-reduce").await;
    let err = try_read(
        &w,
        "MATCH (l:L {name: 'L1'}) RETURN reduce(acc = 0, x IN [l] | \
         acc + size([(x)-[:T]->(a) | a])) AS v",
    )
    .await
    .unwrap_err();
    assert!(err.contains("reduce() body"), "{err}");
}

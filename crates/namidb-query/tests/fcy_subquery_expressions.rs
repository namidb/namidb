//! 3.6 fcy: `COUNT { }` / `COLLECT { }` subquery expressions, map
//! projection, `CALL … YIELD … WHERE`, and the per-batch plan of
//! `CALL { } IN TRANSACTIONS`, end to end against an in-memory namespace.
//! Each new form is checked against an equivalent query that does not use
//! it (differential), or against hand-computed results.

use std::collections::BTreeMap;
use std::sync::Arc;

use namidb_core::id::{NamespaceId, NodeId};
use namidb_query::parser::ast::{Clause, ExpressionKind};
use namidb_query::plan::lower::{
    in_transactions_imports, lower_in_transactions_batch, InTransactionsImport,
    IN_TRANSACTIONS_ROWS_PARAM,
};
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

async fn read(w: &WriterSession, q: &str) -> Vec<Row> {
    let plan = lower(&parse(q).unwrap_or_else(|e| panic!("parse {q}: {e:?}")))
        .unwrap_or_else(|e| panic!("lower {q}: {e:?}"));
    let plan = optimize(plan, &StatsCatalog::empty());
    let snap = w.snapshot();
    execute(&plan, &snap, &Params::new())
        .await
        .unwrap_or_else(|e| panic!("execute {q}: {e}"))
}

fn int(v: i64) -> RuntimeValue {
    RuntimeValue::Integer(v)
}

fn col(rows: &[Row], name: &str) -> Vec<RuntimeValue> {
    rows.iter()
        .map(|r| r.get(name).cloned().unwrap_or(RuntimeValue::Null))
        .collect()
}

/// a1 -R-> b(v=1), a1 -R-> b(v=2); a2 (no edges); a3 -R-> b(no v).
async fn graph(name: &str) -> WriterSession {
    let mut w = writer(name).await;
    write(
        &mut w,
        "CREATE (a:A {k: 1}), (b1:B {v: 1}), (b2:B {v: 2}), (:A {k: 2}), \
         (a3:A {k: 3}), (b3:B), (a)-[:R]->(b1), (a)-[:R]->(b2), (a3)-[:R]->(b3)",
    )
    .await;
    w.commit_batch().await.unwrap();
    w
}

#[tokio::test]
async fn count_subquery_matches_optional_match_count() {
    let w = graph("fcy-count").await;
    let got = read(
        &w,
        "MATCH (a:A) RETURN a.k AS k, COUNT { (a)-[:R]->() } AS c ORDER BY k",
    )
    .await;
    let want = read(
        &w,
        "MATCH (a:A) OPTIONAL MATCH (a)-[:R]->(b) RETURN a.k AS k, count(b) AS c ORDER BY k",
    )
    .await;
    assert_eq!(col(&got, "c"), vec![int(2), int(0), int(1)]);
    assert_eq!(col(&got, "c"), col(&want, "c"));
    assert_eq!(col(&got, "k"), col(&want, "k"));

    // The MATCH form and a full body with RETURN DISTINCT.
    let full = read(
        &w,
        "MATCH (a:A) RETURN a.k AS k, COUNT { MATCH (a)-[:R]->(b) RETURN DISTINCT b.v } AS c \
         ORDER BY k",
    )
    .await;
    assert_eq!(col(&full, "c"), vec![int(2), int(0), int(1)]);

    // An un-aliased item keeps its source text as the column name.
    let unaliased = read(&w, "MATCH (a:A {k: 1}) RETURN COUNT { (a)-->() }").await;
    assert_eq!(unaliased.len(), 1);
    assert_eq!(
        unaliased[0].bindings.values().cloned().collect::<Vec<_>>(),
        vec![int(2)]
    );
}

#[tokio::test]
async fn count_subquery_in_where_and_order_by() {
    let w = graph("fcy-count-where").await;
    let got = read(
        &w,
        "MATCH (a:A) WHERE COUNT { (a)-[:R]->(b:B) WHERE b.v > 1 } >= 1 RETURN a.k AS k",
    )
    .await;
    assert_eq!(col(&got, "k"), vec![int(1)]);
    let want = read(
        &w,
        "MATCH (a:A) WHERE EXISTS { MATCH (a)-[:R]->(b:B) WHERE b.v > 1 } RETURN a.k AS k",
    )
    .await;
    assert_eq!(col(&got, "k"), col(&want, "k"));

    // WITH … WHERE sees the projected variable.
    let with_where = read(
        &w,
        "MATCH (a:A) WITH a WHERE COUNT { (a)-->() } = 0 RETURN a.k AS k",
    )
    .await;
    assert_eq!(col(&with_where, "k"), vec![int(2)]);

    let ordered = read(
        &w,
        "MATCH (a:A) RETURN a.k AS k ORDER BY COUNT { (a)-->() } DESC, k",
    )
    .await;
    assert_eq!(col(&ordered, "k"), vec![int(1), int(3), int(2)]);

    // A nested subquery inside the body.
    let nested = read(
        &w,
        "MATCH (a:A) RETURN a.k AS k, COUNT { MATCH (a)-->(b) WHERE COUNT { (b)<--() } = 1 } AS c \
         ORDER BY k",
    )
    .await;
    assert_eq!(col(&nested, "c"), vec![int(2), int(0), int(1)]);
}

#[tokio::test]
async fn collect_subquery_keeps_order_and_nulls() {
    let w = graph("fcy-collect").await;
    let got = read(
        &w,
        "MATCH (a:A) RETURN a.k AS k, COLLECT { MATCH (a)-[:R]->(b) RETURN b.v ORDER BY b.v DESC } \
         AS vs ORDER BY k",
    )
    .await;
    assert_eq!(
        col(&got, "vs"),
        vec![
            RuntimeValue::List(vec![int(2), int(1)]),
            RuntimeValue::List(vec![]),
            RuntimeValue::List(vec![RuntimeValue::Null]),
        ]
    );
    // Uncorrelated body: the same list on every row.
    let unc = read(
        &w,
        "MATCH (a:A {k: 2}) RETURN size(COLLECT { MATCH (b:B) RETURN b }) AS n",
    )
    .await;
    assert_eq!(col(&unc, "n"), vec![int(3)]);
}

#[tokio::test]
async fn subquery_expression_in_set_and_unwind() {
    let mut w = graph("fcy-set").await;
    write(&mut w, "MATCH (a:A) SET a.deg = COUNT { (a)-->() }").await;
    w.commit_batch().await.unwrap();
    let got = read(&w, "MATCH (a:A) RETURN a.k AS k, a.deg AS d ORDER BY k").await;
    assert_eq!(col(&got, "d"), vec![int(2), int(0), int(1)]);
    let unwound = read(
        &w,
        "MATCH (a:A {k: 1}) UNWIND COLLECT { MATCH (a)-->(b) RETURN b.v } AS v RETURN v ORDER BY v",
    )
    .await;
    assert_eq!(col(&unwound, "v"), vec![int(1), int(2)]);
}

#[tokio::test]
async fn subquery_expression_errors_are_clean() {
    for q in [
        "MATCH (a:A) RETURN COLLECT { MATCH (a)-->(b) } AS x",
        "MATCH (a:A) RETURN COLLECT { MATCH (a)-->(b) RETURN b, a } AS x",
        "MATCH (a:A) RETURN COUNT { MATCH (a)-->(b) CREATE (:C) } AS x",
    ] {
        let parsed = parse(q).unwrap();
        assert!(lower(&parsed).is_err(), "{q} must be rejected at planning");
    }
}

#[tokio::test]
async fn map_projection_forms() {
    let w = graph("fcy-map").await;
    let got = read(&w, "MATCH (a:A {k: 1}) RETURN a {.k, x: 10, .missing} AS m").await;
    let mut want = BTreeMap::new();
    want.insert("k".to_string(), int(1));
    want.insert("x".to_string(), int(10));
    want.insert("missing".to_string(), RuntimeValue::Null);
    assert_eq!(col(&got, "m"), vec![RuntimeValue::Map(want)]);

    let all = read(&w, "MATCH (b:B {v: 1}) RETURN b {.*, w: 2, v: 5} AS m").await;
    let mut want = BTreeMap::new();
    want.insert("v".to_string(), int(5));
    want.insert("w".to_string(), int(2));
    assert_eq!(col(&all, "m"), vec![RuntimeValue::Map(want)]);

    let var = read(&w, "WITH 7 AS x MATCH (a:A {k: 2}) RETURN a {.k, x} AS m").await;
    let mut want = BTreeMap::new();
    want.insert("k".to_string(), int(2));
    want.insert("x".to_string(), int(7));
    assert_eq!(col(&var, "m"), vec![RuntimeValue::Map(want)]);

    let on_map = read(&w, "WITH {a: 1, b: 2} AS m RETURN m {.a} AS p").await;
    let mut want = BTreeMap::new();
    want.insert("a".to_string(), int(1));
    assert_eq!(col(&on_map, "p"), vec![RuntimeValue::Map(want)]);

    let null = read(&w, "OPTIONAL MATCH (z:Zed) RETURN z {.a} AS m").await;
    assert_eq!(col(&null, "m"), vec![RuntimeValue::Null]);

    // `(n {k: v})` in a predicate is still the node pattern it always was.
    let q = parse("MATCH (n) WHERE (n {k: 1}) RETURN n").unwrap();
    let Clause::Match(m) = &q.head.clauses[0] else {
        panic!()
    };
    assert!(matches!(
        m.where_.as_ref().unwrap().kind,
        ExpressionKind::Exists(_)
    ));
}

#[tokio::test]
async fn yield_where_filters_procedure_rows() {
    let w = graph("fcy-yield").await;
    let count = |q: &'static str| {
        let w = &w;
        async move { col(&read(w, q).await, "c") }
    };
    assert_eq!(
        count("CALL algo.wcc() YIELD node_id, component RETURN count(*) AS c").await,
        vec![int(6)]
    );
    assert_eq!(
        count("CALL algo.wcc() YIELD node_id, component WHERE false RETURN count(*) AS c").await,
        vec![int(0)]
    );
    // Differential: YIELD … WHERE p is WITH * WHERE p right after the call.
    // Three components of sizes 3, 1, 2: keep the rows of one of them.
    let sizes = read(
        &w,
        "CALL algo.wcc() YIELD node_id, component \
         RETURN component, count(*) AS c ORDER BY c DESC",
    )
    .await;
    assert_eq!(col(&sizes, "c"), vec![int(3), int(2), int(1)]);
    let biggest = sizes[0].get("component").cloned().unwrap();
    let mut params = Params::new();
    params.insert("comp".into(), biggest);
    let run = |q: &str| {
        let plan = optimize(lower(&parse(q).unwrap()).unwrap(), &StatsCatalog::empty());
        let snap = w.snapshot();
        let params = params.clone();
        async move { execute(&plan, &snap, &params).await.unwrap() }
    };
    let got = run(
        "CALL algo.wcc() YIELD node_id, component WHERE component = $comp RETURN count(*) AS c",
    )
    .await;
    let want = run(
        "CALL algo.wcc() YIELD node_id, component WITH * WHERE component = $comp \
         RETURN count(*) AS c",
    )
    .await;
    assert_eq!(col(&got, "c"), vec![int(3)]);
    assert_eq!(col(&got, "c"), col(&want, "c"));
}

fn batch_params(rows: Vec<BTreeMap<String, RuntimeValue>>) -> Params {
    let mut p = Params::new();
    p.insert(
        IN_TRANSACTIONS_ROWS_PARAM.to_string(),
        RuntimeValue::List(rows.into_iter().map(RuntimeValue::Map).collect()),
    );
    p
}

#[tokio::test]
async fn in_transactions_batch_rereads_nodes_and_skips_deleted_ones() {
    let mut w = graph("fcy-itx").await;
    let q =
        parse("MATCH (a:A) CALL (a) { SET a.seen = a.k * 10 } IN TRANSACTIONS OF 2 ROWS").unwrap();
    let (prefix, call) = q.as_call_in_transactions().expect("IN TRANSACTIONS");
    assert_eq!(prefix.len(), 1);
    assert_eq!(in_transactions_imports(call), vec!["a".to_string()]);
    let imports = [InTransactionsImport {
        name: "a".into(),
        node: true,
        nullable: false,
    }];
    let plan = optimize(
        lower_in_transactions_batch(call, &imports).unwrap(),
        &StatsCatalog::empty(),
    );
    // The "outer" rows: two A ids, plus an id that no longer exists.
    let ids = read(&w, "MATCH (a:A) WHERE a.k <= 2 RETURN a ORDER BY a.k").await;
    // Changed after the driving read: the batch must see k = 100.
    write(&mut w, "MATCH (a:A {k: 2}) SET a.k = 100").await;
    w.commit_batch().await.unwrap();
    let mut rows: Vec<BTreeMap<String, RuntimeValue>> = ids
        .iter()
        .map(|r| {
            let Some(RuntimeValue::Node(n)) = r.get("a") else {
                panic!()
            };
            BTreeMap::from([("a".to_string(), RuntimeValue::String(n.id.to_string()))])
        })
        .collect();
    rows.push(BTreeMap::from([(
        "a".to_string(),
        RuntimeValue::String(NodeId::new().to_string()),
    )]));
    let outcome = execute_write(&plan, &mut w, &batch_params(rows))
        .await
        .unwrap();
    w.commit_batch().await.unwrap();
    assert_eq!(outcome.properties_set, 2, "the missing node is skipped");
    let got = read(&w, "MATCH (a:A) RETURN a.k AS k, a.seen AS s ORDER BY k").await;
    assert_eq!(col(&got, "k"), vec![int(1), int(3), int(100)]);
    assert_eq!(col(&got, "s"), vec![int(10), RuntimeValue::Null, int(1000)]);
}

#[tokio::test]
async fn in_transactions_batch_keeps_null_rows_and_scalars() {
    let mut w = graph("fcy-itx-null").await;
    let q = parse(
        "OPTIONAL MATCH (z:Zed) UNWIND [1, 2] AS i \
         CALL (z, i) { CREATE (:Log {i: i, had: z IS NOT NULL}) } IN TRANSACTIONS",
    )
    .unwrap();
    let (_, call) = q.as_call_in_transactions().unwrap();
    let imports = [
        InTransactionsImport {
            name: "z".into(),
            node: false,
            nullable: true,
        },
        InTransactionsImport {
            name: "i".into(),
            node: false,
            nullable: false,
        },
    ];
    let plan = lower_in_transactions_batch(call, &imports).unwrap();
    let rows = (1..=2)
        .map(|i| {
            BTreeMap::from([
                ("z".to_string(), RuntimeValue::Null),
                ("i".to_string(), int(i)),
            ])
        })
        .collect();
    let outcome = execute_write(&plan, &mut w, &batch_params(rows))
        .await
        .unwrap();
    w.commit_batch().await.unwrap();
    assert_eq!(outcome.nodes_created, 2);
    let got = read(&w, "MATCH (l:Log) RETURN l.i AS i, l.had AS h ORDER BY i").await;
    assert_eq!(col(&got, "i"), vec![int(1), int(2)]);
    assert_eq!(
        col(&got, "h"),
        vec![RuntimeValue::Bool(false), RuntimeValue::Bool(false)]
    );

    // A nullable node column: the null row runs, the node row re-reads.
    let a1 = read(&w, "MATCH (a:A {k: 1}) RETURN a").await;
    let Some(RuntimeValue::Node(n)) = a1[0].get("a") else {
        panic!()
    };
    let q = parse("MATCH (a:A) CALL (a) { CREATE (:Seen {k: a.k}) } IN TRANSACTIONS").unwrap();
    let (_, call) = q.as_call_in_transactions().unwrap();
    let imports = [InTransactionsImport {
        name: "a".into(),
        node: true,
        nullable: true,
    }];
    let plan = lower_in_transactions_batch(call, &imports).unwrap();
    let rows = vec![
        BTreeMap::from([("a".to_string(), RuntimeValue::String(n.id.to_string()))]),
        BTreeMap::from([("a".to_string(), RuntimeValue::Null)]),
    ];
    let outcome = execute_write(&plan, &mut w, &batch_params(rows))
        .await
        .unwrap();
    w.commit_batch().await.unwrap();
    assert_eq!(outcome.nodes_created, 2);
    let got = read(&w, "MATCH (s:Seen) RETURN s.k AS k ORDER BY k").await;
    assert_eq!(col(&got, "k"), vec![int(1), RuntimeValue::Null]);
}

#[test]
fn in_transactions_and_scope_syntax_round_trip() {
    for q in [
        "UNWIND $rows AS r CALL { WITH r CREATE (:A {k: r}) } IN TRANSACTIONS OF 500 ROWS",
        "UNWIND $rows AS r CALL (r) { CREATE (:A {k: r}) } IN TRANSACTIONS OF $n ROWS",
        "MATCH (n:A) CALL (n) { DETACH DELETE n } IN TRANSACTIONS",
        "CALL () { CREATE (:A) } IN TRANSACTIONS OF 1 ROW",
    ] {
        let parsed = parse(q).unwrap_or_else(|e| panic!("parse {q}: {e:?}"));
        assert!(parsed.as_call_in_transactions().is_some(), "{q}");
        let again = parse(&parsed.to_string()).unwrap();
        assert_eq!(
            again
                .as_call_in_transactions()
                .map(|(p, c)| (p.len(), c.in_transactions.is_some())),
            parsed
                .as_call_in_transactions()
                .map(|(p, c)| (p.len(), c.in_transactions.is_some())),
            "{q}"
        );
    }
    // Not the last clause: still parsed, but not the batched shape.
    let q =
        parse("UNWIND [1] AS r CALL (r) { CREATE (:A) } IN TRANSACTIONS RETURN 1 AS x").unwrap();
    assert!(q.as_call_in_transactions().is_none());
    assert!(q.has_call_in_transactions());
}

/// QR-4: a COUNT / COLLECT body in ORDER BY that names a column the
/// projection introduces (`… AS k`) would be resolved before the projection,
/// against the input's variables: refused with a clear error rather than
/// answered from a same-named input variable. Input variables passed
/// through keep working.
#[tokio::test]
async fn order_by_subquery_naming_a_projection_alias_is_refused() {
    for q in [
        "MATCH (n:A) WITH n, n.k AS v RETURN v AS n ORDER BY COUNT { (n)-->() }",
        "MATCH (a:A) RETURN a.k AS k ORDER BY COUNT { MATCH (b:B) WHERE b.v = k } DESC",
        "MATCH (a:A) WITH a.k AS k ORDER BY COLLECT { MATCH (b:B) WHERE b.v = k RETURN b.v } \
         RETURN k",
    ] {
        let err = lower(&parse(q).unwrap_or_else(|e| panic!("parse {q}: {e:?}")))
            .expect_err(q)
            .to_string();
        assert!(err.contains("projection"), "{q}: {err}");
    }
    let w = graph("fcy-order-alias").await;
    let passed = read(
        &w,
        "MATCH (a:A) RETURN a, a.k AS k ORDER BY COUNT { (a)-->() } DESC, k",
    )
    .await;
    assert_eq!(col(&passed, "k"), vec![int(1), int(3), int(2)]);
}

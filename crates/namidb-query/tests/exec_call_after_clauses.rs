//! 3.6: `CALL <procedure>(...)` after `MATCH` / `WITH` / `UNWIND`, with
//! arguments read from the bound row, and inside `CALL { }` subqueries.
//!
//! Every per-row result is checked against the same procedure called as
//! the first clause with the row's value as a parameter (the only form
//! 3.5.5 accepted), and rows with equal arguments share one invocation.

use std::collections::BTreeMap;
use std::sync::Arc;

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::value::Value as CoreValue;
use namidb_query::exec::plan_routes::{self, Route};
use namidb_query::{execute, lower, optimize, parse, Params, RuntimeValue, StatsCatalog};
use namidb_storage::{EdgeWriteRecord, NamespacePaths, NodeWriteRecord, WriterSession};
use object_store::memory::InMemory;

const BODIES: [(&str, &str); 5] = [
    ("t1", "alpha beta"),
    ("t2", "alpha alpha gamma"),
    ("t3", "beta delta"),
    ("t4", "gamma"),
    ("t5", "alpha delta delta"),
];

async fn corpus(name: &str) -> WriterSession {
    let paths = NamespacePaths::new("tenants", NamespaceId::new(name).unwrap());
    let mut writer = WriterSession::open(Arc::new(InMemory::new()), paths)
        .await
        .unwrap();
    let mut ids = Vec::new();
    for (title, body) in BODIES {
        let id = NodeId::new();
        ids.push(id);
        let props: BTreeMap<String, CoreValue> = BTreeMap::from([
            ("title".into(), CoreValue::Str(title.into())),
            ("body".into(), CoreValue::Str(body.into())),
        ]);
        writer
            .upsert_node(
                "Doc",
                id,
                &NodeWriteRecord {
                    properties: props,
                    schema_version: 1,
                    ..Default::default()
                },
            )
            .unwrap();
    }
    writer
        .upsert_edge(
            "LINK",
            ids[0],
            ids[1],
            &EdgeWriteRecord {
                properties: BTreeMap::new(),
                schema_version: 1,
            },
        )
        .unwrap();
    writer.commit_batch().await.unwrap();
    writer
}

async fn run(writer: &WriterSession, cypher: &str, params: &Params) -> Vec<String> {
    let snapshot = writer.snapshot();
    let query = parse(cypher).unwrap_or_else(|e| panic!("parse {cypher}: {e:?}"));
    let plan = lower(&query).unwrap_or_else(|e| panic!("lower {cypher}: {e:?}"));
    let plan = optimize(plan, &StatsCatalog::empty());
    let rows = execute(&plan, &snapshot, params)
        .await
        .unwrap_or_else(|e| panic!("execute {cypher}: {e}"));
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

/// The leading-CALL oracle for one argument value, with `extra` bindings
/// (the bound row's columns) prepended to every record.
async fn leading(writer: &WriterSession, query: &str, extra: &[(&str, &str)]) -> Vec<String> {
    let cypher = format!(
        "CALL search.bm25({{label: 'Doc', text_property: 'body', query: $q}}) YIELD node, score \
         RETURN {} node.title AS t, score",
        extra
            .iter()
            .map(|(k, v)| format!("'{v}' AS {k},"))
            .collect::<String>()
    );
    let params = Params::from([("q".to_string(), RuntimeValue::String(query.into()))]);
    run(writer, &cypher, &params).await
}

#[tokio::test]
async fn call_after_unwind_runs_per_row() {
    let writer = corpus("fpl-call-unwind").await;
    let before = plan_routes::counters();
    let got = run(
        &writer,
        "UNWIND ['alpha', 'delta', 'alpha'] AS q \
         CALL search.bm25({label: 'Doc', text_property: 'body', query: q}) YIELD node, score \
         RETURN q, node.title AS t, score",
        &Params::new(),
    )
    .await;
    let mut expected = Vec::new();
    for q in ["alpha", "delta", "alpha"] {
        expected.extend(leading(&writer, q, &[("q", q)]).await);
    }
    expected.sort();
    assert!(!got.is_empty());
    assert_eq!(got, expected);
    let after = plan_routes::counters();
    // Three rows, two distinct arguments.
    assert!(after.procedure_apply_rows >= before.procedure_apply_rows + 3);
    assert!(after.procedure_apply_calls >= before.procedure_apply_calls + 2);
}

#[tokio::test]
async fn call_after_match_reads_a_bound_property() {
    let writer = corpus("fpl-call-match").await;
    let got = run(
        &writer,
        "MATCH (d:Doc) WHERE d.title IN ['t3', 't4'] \
         CALL search.bm25({label: 'Doc', text_property: 'body', query: d.body}) YIELD node, score \
         RETURN d.title AS src, node.title AS t, score",
        &Params::new(),
    )
    .await;
    let mut expected = Vec::new();
    for (title, body) in BODIES.iter().filter(|(t, _)| ["t3", "t4"].contains(t)) {
        expected.extend(leading(&writer, body, &[("src", title)]).await);
    }
    expected.sort();
    assert!(!got.is_empty());
    assert_eq!(got, expected);
}

#[tokio::test]
async fn call_inside_a_correlated_subquery() {
    let writer = corpus("fpl-call-subquery").await;
    let got = run(
        &writer,
        "UNWIND ['gamma', 'beta'] AS q \
         CALL { WITH q \
                CALL search.bm25({label: 'Doc', text_property: 'body', query: q}) \
                YIELD node, score RETURN node.title AS t, score } \
         RETURN q, t, score",
        &Params::new(),
    )
    .await;
    let mut expected = Vec::new();
    for q in ["gamma", "beta"] {
        expected.extend(leading(&writer, q, &[("q", q)]).await);
    }
    expected.sort();
    assert!(!got.is_empty());
    assert_eq!(got, expected);
}

#[tokio::test]
async fn an_uncorrelated_call_after_match_is_a_product() {
    let writer = corpus("fpl-call-product").await;
    let components = run(
        &writer,
        "CALL algo.wcc() YIELD node_id, component RETURN node_id",
        &Params::new(),
    )
    .await;
    let got = run(
        &writer,
        "MATCH (d:Doc) WHERE d.title IN ['t1', 't2'] \
         CALL algo.wcc() YIELD node_id, component RETURN d.title AS src, node_id",
        &Params::new(),
    )
    .await;
    assert_eq!(got.len(), 2 * components.len());
}

#[test]
fn the_switch_restores_the_first_clause_rule() {
    let query = parse(
        "UNWIND ['alpha'] AS q \
         CALL search.bm25({label: 'Doc', text_property: 'body', query: q}) YIELD node RETURN node",
    )
    .unwrap();
    assert!(lower(&query).is_ok());
    plan_routes::set_for_tests(Some(&[Route::CallAfterClauses]));
    let err = lower(&query).unwrap_err();
    plan_routes::set_for_tests(None);
    assert!(err.to_string().contains("first clause"), "{err}");
    // An argument naming an unbound variable is a lowering error, not a
    // runtime one.
    let unbound = parse(
        "UNWIND ['alpha'] AS q \
         CALL search.bm25({label: 'Doc', text_property: 'body', query: nope}) YIELD node \
         RETURN node",
    )
    .unwrap();
    assert!(lower(&unbound).is_err());
}

/// QR-2: `YIELD … WHERE` of a later CALL may read the outer row, whether
/// or not the procedure's arguments do; it is the `WITH * WHERE` spelling.
#[tokio::test]
async fn a_later_yield_where_reads_the_outer_row() {
    let writer = corpus("fpl-call-yield-where").await;
    let pairs = [
        (
            "UNWIND ['alpha', 'beta'] AS q \
             CALL search.bm25({label: 'Doc', text_property: 'body', query: q}) YIELD node, score \
             WHERE node.title <> 't1' AND q <> 'zz' RETURN q, node.title AS t",
            "UNWIND ['alpha', 'beta'] AS q \
             CALL search.bm25({label: 'Doc', text_property: 'body', query: q}) YIELD node, score \
             WITH * WHERE node.title <> 't1' AND q <> 'zz' RETURN q, node.title AS t",
        ),
        (
            "MATCH (d:Doc) \
             CALL search.bm25({label: 'Doc', text_property: 'body', query: 'alpha'}) \
             YIELD node, score WHERE node.title <> d.title RETURN d.title AS d, node.title AS t",
            "MATCH (d:Doc) \
             CALL search.bm25({label: 'Doc', text_property: 'body', query: 'alpha'}) \
             YIELD node, score WITH * WHERE node.title <> d.title \
             RETURN d.title AS d, node.title AS t",
        ),
        // A filter on the yielded columns only.
        (
            "UNWIND ['alpha', 'delta'] AS q \
             CALL search.bm25({label: 'Doc', text_property: 'body', query: q}) YIELD node, score \
             WHERE node.title <> 't5' RETURN q, node.title AS t",
            "UNWIND ['alpha', 'delta'] AS q \
             CALL search.bm25({label: 'Doc', text_property: 'body', query: q}) YIELD node, score \
             WITH * WHERE node.title <> 't5' RETURN q, node.title AS t",
        ),
    ];
    for (yield_where, with_where) in pairs {
        let got = run(&writer, yield_where, &Params::new()).await;
        let expected = run(&writer, with_where, &Params::new()).await;
        assert!(!expected.is_empty(), "{with_where}");
        assert_eq!(got, expected, "{yield_where}");
    }
}

//! rQ13 review reproduction (Q3): an `OPTIONAL CALL (x) { … RETURN … }`
//! whose body RETURNs a column named like a variable bound before the call
//! (the imported variable itself, `RETURN *`, or an alias that reuses an
//! outer name) pads that OUTER variable with NULL on the rows the body
//! answers with no row. OPTIONAL semantics keep the input row unchanged:
//! either refuse the RETURN (Neo4j: "variable already declared") or leave
//! the outer value alone. Each case asserts that no outer variable turns
//! NULL.

use std::sync::Arc;

use namidb_core::id::NamespaceId;
use namidb_query::{execute, execute_write, lower, optimize, parse, Params, Row, StatsCatalog};
use namidb_storage::{NamespacePaths, WriterSession};
use object_store::memory::InMemory;

async fn graph() -> WriterSession {
    let mut w = WriterSession::open(
        Arc::new(InMemory::new()),
        NamespacePaths::new("tenants", NamespaceId::new("rq13pad").unwrap()),
    )
    .await
    .unwrap();
    let q = "CREATE (l1:L {name: 'L1'}), (l2:L {name: 'L2'}), (:L {name: 'L3'}), \
             (l1)-[:T]->(:A {num: 1}), (l1)-[:T]->(:A {num: 2}), (l2)-[:T]->(:A {num: 6})";
    let plan = lower(&parse(q).unwrap()).unwrap();
    execute_write(&plan, &mut w, &Params::new()).await.unwrap();
    w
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

/// Either a refusal, or every row keeps a non-NULL value in `column`.
async fn outer_never_nulled(w: &WriterSession, q: &str, column: &str, rows_expected: usize) {
    match try_read(w, q).await {
        Err(e) => eprintln!("refused (acceptable): {q}: {e}"),
        Ok(rows) => {
            let nulls: Vec<String> = rows
                .iter()
                .filter(|r| r.get(column).is_none_or(|v| v.is_null()))
                .map(|r| format!("{:?}", r.bindings))
                .collect();
            assert!(
                nulls.is_empty(),
                "`{q}`: the outer variable `{column}` was padded with NULL on {} of {} rows: {nulls:?}",
                nulls.len(),
                rows.len()
            );
            assert_eq!(rows.len(), rows_expected, "`{q}`");
        }
    }
}

#[tokio::test]
async fn optional_call_returning_the_imported_variable_keeps_it() {
    let w = graph().await;
    outer_never_nulled(
        &w,
        "MATCH (l:L) OPTIONAL CALL (l) { MATCH (l)-[:T]->(b) WHERE b.num = 1 RETURN l } \
         RETURN l.name AS name",
        "name",
        3,
    )
    .await;
}

#[tokio::test]
async fn optional_call_importing_with_returning_the_variable_keeps_it() {
    let w = graph().await;
    outer_never_nulled(
        &w,
        "MATCH (l:L) OPTIONAL CALL { WITH l MATCH (l)-[:T]->(b) WHERE b.num = 1 RETURN l } \
         RETURN l.name AS name",
        "name",
        3,
    )
    .await;
}

#[tokio::test]
async fn optional_call_return_star_keeps_the_imported_variable() {
    let w = graph().await;
    outer_never_nulled(
        &w,
        "MATCH (l:L) OPTIONAL CALL (l) { MATCH (l)-[:T]->(b) WHERE b.num = 1 RETURN * } \
         RETURN l.name AS name, b.num AS b",
        "name",
        3,
    )
    .await;
}

#[tokio::test]
async fn optional_call_alias_reusing_an_outer_name_keeps_the_outer_value() {
    let w = graph().await;
    outer_never_nulled(
        &w,
        "MATCH (l:L) WITH l, 1 AS x OPTIONAL CALL (l) { MATCH (l)-[:T]->(b) WHERE b.num = 1 \
         RETURN 2 AS x } RETURN l.name AS name, x",
        "x",
        3,
    )
    .await;
}

#[tokio::test]
async fn optional_call_count_of_the_outer_variable_counts_every_row() {
    let w = graph().await;
    match try_read(
        &w,
        "MATCH (l:L) OPTIONAL CALL (l) { MATCH (l)-[:T]->(b) WHERE b.num = 1 RETURN l } \
         RETURN count(l) AS c",
    )
    .await
    {
        Err(e) => eprintln!("refused (acceptable): {e}"),
        Ok(rows) => assert_eq!(
            rows[0].get("c"),
            Some(&namidb_query::RuntimeValue::Integer(3)),
            "three L nodes were matched before the OPTIONAL CALL"
        ),
    }
}

// ---- fix(rQ13-1): the exact answers the fix gives -----------------------

fn lower_refusal(q: &str) -> Option<String> {
    match lower(&parse(q).unwrap()) {
        Ok(_) => None,
        Err(e) => {
            assert_eq!(
                e.kind,
                namidb_query::LowerErrorKind::DoubleBinding,
                "`{q}`: {}",
                e.message
            );
            Some(e.message)
        }
    }
}

#[test]
fn every_call_form_refuses_a_return_column_named_like_an_outer_variable() {
    for q in [
        "MATCH (l:L) OPTIONAL CALL (l) { MATCH (l)-[:T]->(b) RETURN l } RETURN l",
        "MATCH (l:L) CALL (l) { MATCH (l)-[:T]->(b) RETURN l } RETURN l",
        "MATCH (l:L) CALL { WITH l MATCH (l)-[:T]->(b) RETURN l } RETURN l",
        "MATCH (l:L) OPTIONAL CALL { WITH l MATCH (l)-[:T]->(b) RETURN b AS l } RETURN l",
        "MATCH (l:L) WITH l, 1 AS x CALL (l) { MATCH (l)-[:T]->(b) RETURN 2 AS x } RETURN x",
        "MATCH (l:L) WITH l, 1 AS x OPTIONAL CALL (l) { MATCH (l)-[:T]->(b) RETURN 2 AS x } \
         RETURN x",
        // An uncorrelated body: Neo4j refuses the name as well.
        "MATCH (l:L) CALL { MATCH (l:A) RETURN l } RETURN l",
        "MATCH (l:L) CALL { MATCH (z:A) RETURN z AS l UNION MATCH (z:L) RETURN z AS l } RETURN l",
        // `RETURN *` of an uncorrelated body that binds an outer name.
        "MATCH (l:L) CALL { MATCH (l:A) RETURN * } RETURN l",
    ] {
        assert!(lower_refusal(q).is_some(), "`{q}` must be refused");
    }
    // CALL (*) keeps its own message.
    let m = lower_refusal("MATCH (l:L) CALL (*) { MATCH (l)-[:T]->(b) RETURN l } RETURN l")
        .expect("CALL (*) refusal");
    assert!(m.contains("CALL (*)"), "{m}");
}

#[test]
fn new_columns_and_inner_names_are_still_accepted() {
    for q in [
        "MATCH (l:L) OPTIONAL CALL (l) { MATCH (l)-[:T]->(b) RETURN b } RETURN l, b",
        "MATCH (l:L) CALL (l) { MATCH (l)-[:T]->(b) RETURN b.num AS x } RETURN l, x",
        "MATCH (l:L) CALL { MATCH (z:A) RETURN z } RETURN l, z",
        "MATCH (l:L) OPTIONAL CALL (l) { MATCH (l)-[:T]->(b) RETURN * } RETURN l, b",
    ] {
        assert!(lower_refusal(q).is_none(), "`{q}` must lower");
    }
}

#[tokio::test]
async fn optional_call_return_star_keeps_outer_rows_and_pads_only_new_columns() {
    let w = graph().await;
    let mut rows: Vec<(String, Option<i64>)> = try_read(
        &w,
        "MATCH (l:L) OPTIONAL CALL (l) { MATCH (l)-[:T]->(b) WHERE b.num = 1 RETURN * } \
         RETURN l.name AS name, b.num AS b",
    )
    .await
    .unwrap()
    .iter()
    .map(|r| {
        let name = match r.get("name") {
            Some(namidb_query::RuntimeValue::String(s)) => s.clone(),
            other => panic!("name: {other:?}"),
        };
        let b = match r.get("b") {
            Some(namidb_query::RuntimeValue::Integer(i)) => Some(*i),
            Some(v) if v.is_null() => None,
            other => panic!("b: {other:?}"),
        };
        (name, b)
    })
    .collect();
    rows.sort();
    assert_eq!(
        rows,
        vec![
            ("L1".to_string(), Some(1)),
            ("L2".to_string(), None),
            ("L3".to_string(), None)
        ]
    );
    let c = try_read(
        &w,
        "MATCH (l:L) OPTIONAL CALL (l) { MATCH (l)-[:T]->(b) WHERE b.num = 1 RETURN * } \
         RETURN count(l) AS c, count(b) AS cb",
    )
    .await
    .unwrap();
    assert_eq!(c[0].get("c"), Some(&namidb_query::RuntimeValue::Integer(3)));
    assert_eq!(
        c[0].get("cb"),
        Some(&namidb_query::RuntimeValue::Integer(1))
    );
}

//! Shared helpers for the `cypher_*` semantics suites: an empty store, a
//! small graph, and single-value query runners over the optimized plan.
#![allow(dead_code)]

pub use std::collections::BTreeMap;
use std::sync::Arc;

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::value::Value as CoreValue;
use namidb_storage::{EdgeWriteRecord, NamespacePaths, NodeWriteRecord, WriterSession};
use object_store::memory::InMemory;
use object_store::ObjectStore;

pub use namidb_query::RuntimeValue;
use namidb_query::{execute, lower, optimize, parse, Params, Row, StatsCatalog};

pub async fn empty(name: &str) -> WriterSession {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = NamespacePaths::new("tenants", NamespaceId::new(name).unwrap());
    WriterSession::open(store, paths).await.unwrap()
}

/// `T {id: 1..6}` with `R`: 1->2, 2->3, 3->4, 1->5, 5->3; 6 is isolated.
pub async fn graph(name: &str) -> WriterSession {
    let mut writer = empty(name).await;
    let ids: Vec<NodeId> = (0..6).map(|_| NodeId::new()).collect();
    for (i, id) in ids.iter().enumerate() {
        let mut props: BTreeMap<String, CoreValue> = BTreeMap::new();
        props.insert("id".into(), CoreValue::I64(i as i64 + 1));
        writer
            .upsert_node(
                "T",
                *id,
                &NodeWriteRecord {
                    properties: props,
                    schema_version: 1,
                    ..Default::default()
                },
            )
            .unwrap();
    }
    for (s, d) in [(1, 2), (2, 3), (3, 4), (1, 5), (5, 3)] {
        writer
            .upsert_edge(
                "R",
                ids[s - 1],
                ids[d - 1],
                &EdgeWriteRecord {
                    properties: BTreeMap::new(),
                    schema_version: 1,
                },
            )
            .unwrap();
    }
    writer.commit_batch().await.unwrap();
    writer
}

pub async fn try_rows(writer: &WriterSession, query: &str) -> Result<Vec<Row>, String> {
    let snapshot = writer.snapshot();
    let catalog = StatsCatalog::from_manifest(&snapshot.manifest().manifest);
    let parsed = parse(query).map_err(|e| format!("parse: {e:?}"))?;
    let plan = optimize(
        lower(&parsed).map_err(|e| format!("lower: {e:?}"))?,
        &catalog,
    );
    execute(&plan, &snapshot, &Params::new())
        .await
        .map_err(|e| format!("execute: {e:?}"))
}

pub async fn rows(writer: &WriterSession, query: &str) -> Vec<Row> {
    try_rows(writer, query)
        .await
        .unwrap_or_else(|e| panic!("`{query}`: {e}"))
}

/// The single column `v` of a single-row query.
pub async fn value(writer: &WriterSession, query: &str) -> RuntimeValue {
    let out = rows(writer, query).await;
    assert_eq!(out.len(), 1, "`{query}` returned {} rows", out.len());
    out[0]
        .bindings
        .get("v")
        .cloned()
        .unwrap_or_else(|| panic!("`{query}` has no column v: {:?}", out[0]))
}

pub fn b(x: bool) -> RuntimeValue {
    RuntimeValue::Bool(x)
}

pub fn i(x: i64) -> RuntimeValue {
    RuntimeValue::Integer(x)
}

pub fn f(x: f64) -> RuntimeValue {
    RuntimeValue::Float(x)
}

pub fn s(x: &str) -> RuntimeValue {
    RuntimeValue::String(x.to_string())
}

pub fn list(xs: Vec<RuntimeValue>) -> RuntimeValue {
    RuntimeValue::List(xs)
}

pub const NULL: RuntimeValue = RuntimeValue::Null;

pub async fn check_all(writer: &WriterSession, cases: &[(&str, RuntimeValue)]) {
    let mut wrong = Vec::new();
    for (expr, want) in cases {
        let got = value(writer, &format!("RETURN {expr} AS v")).await;
        if &got != want {
            wrong.push(format!("  {expr}: got {got:?}, want {want:?}"));
        }
    }
    assert!(wrong.is_empty(), "wrong answers:\n{}", wrong.join("\n"));
}

pub fn ids(v: &RuntimeValue) -> Vec<i64> {
    let RuntimeValue::List(items) = v else {
        panic!("not a list: {v:?}")
    };
    let mut out: Vec<i64> = items
        .iter()
        .map(|x| match x {
            RuntimeValue::Integer(n) => *n,
            other => panic!("not an integer: {other:?}"),
        })
        .collect();
    out.sort();
    out
}

pub fn plan_of(writer: &WriterSession, query: &str) -> String {
    let snapshot = writer.snapshot();
    let catalog = StatsCatalog::from_manifest(&snapshot.manifest().manifest);
    format!(
        "{:?}",
        optimize(lower(&parse(query).unwrap()).unwrap(), &catalog)
    )
}

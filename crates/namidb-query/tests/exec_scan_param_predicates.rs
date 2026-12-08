//! A filter over a label scan that compares a property with a parameter
//! (3.7): the scan takes the comparison and tests it before it builds a node,
//! the filter still runs above it, and the answer equals the one with
//! `NAMIDB_SCAN_PREDICATE_FIRST=0` (every node built, then filtered), for
//! every parameter type, a mixed-type corpus with nulls, NaN and absent
//! properties, and node SSTs written with and without key columns, with
//! unflushed updates and deletes on top.

use std::collections::BTreeMap;
use std::sync::Arc;

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::schema::{DataType, LabelDef, PropertyDef, Schema, SchemaBuilder};
use namidb_core::value::Value as CoreValue;
use namidb_query::{
    execute, lower, optimize, parse, LogicalPlan, Params, RuntimeValue, StatsCatalog,
};
use namidb_storage::read::set_scan_predicate_first_for_tests;
use namidb_storage::sst::nodes::property_pages::set_node_key_columns_for_tests;
use namidb_storage::{NamespacePaths, NodeWriteRecord, WriterSession};
use object_store::memory::InMemory;

fn schema() -> Schema {
    SchemaBuilder::new()
        .label(LabelDef {
            name: "P".into(),
            properties: vec![PropertyDef::new("id", DataType::Int64, false)
                .unwrap()
                .with_unique(true)],
        })
        .unwrap()
        .build()
}

fn props(k: usize, round: usize) -> BTreeMap<String, CoreValue> {
    let mut p = BTreeMap::new();
    p.insert("id".to_string(), CoreValue::I64(k as i64));
    let v = (k * 7 + round * 3) % 11;
    if v != 0 {
        p.insert("name".to_string(), CoreValue::Str(format!("n{}", v % 5)));
    } else if k.is_multiple_of(2) {
        p.insert("name".to_string(), CoreValue::Null);
    }
    let x = match (k + round) % 9 {
        0 => CoreValue::F64(f64::NAN),
        1 => CoreValue::Str("7".into()),
        2 => CoreValue::Null,
        3 | 4 => CoreValue::F64(k as f64 / 2.0),
        _ => CoreValue::I64((k % 13) as i64),
    };
    if (k + round) % 10 != 9 {
        p.insert("x".to_string(), x);
    }
    p.insert(
        "b".to_string(),
        CoreValue::Bool((k + round).is_multiple_of(3)),
    );
    p
}

async fn corpus(name: &str) -> WriterSession {
    let paths = NamespacePaths::new("tenants", NamespaceId::new(name).unwrap());
    let mut writer = WriterSession::open(Arc::new(InMemory::new()), paths)
        .await
        .unwrap();
    let ids: Vec<NodeId> = (0..120).map(|_| NodeId::new()).collect();
    for round in 0..3 {
        set_node_key_columns_for_tests(Some(round != 1));
        for (k, id) in ids.iter().enumerate() {
            if round > 0 && (k + round) % 4 != 0 {
                continue;
            }
            writer
                .upsert_node(
                    "P",
                    *id,
                    &NodeWriteRecord {
                        properties: props(k, round),
                        schema_version: 1,
                        ..Default::default()
                    },
                )
                .unwrap();
        }
        writer.commit_batch().await.unwrap();
        writer.flush(schema()).await.unwrap();
    }
    set_node_key_columns_for_tests(None);
    writer
}

async fn unflushed(writer: &mut WriterSession) {
    let snapshot = writer.snapshot();
    let nodes = snapshot.scan_label("P").await.unwrap();
    drop(snapshot);
    for (n, node) in nodes.iter().enumerate() {
        match n % 7 {
            0 => {
                writer.tombstone_node("P", node.id).unwrap();
            }
            1 | 2 => {
                writer
                    .upsert_node(
                        "P",
                        node.id,
                        &NodeWriteRecord {
                            properties: props(n + 5, 9),
                            schema_version: 1,
                            ..Default::default()
                        },
                    )
                    .unwrap();
            }
            _ => {}
        }
    }
    writer.commit_batch().await.unwrap();
}

fn filter_over_scan(plan: &LogicalPlan) -> bool {
    matches!(plan, LogicalPlan::Filter { input, .. } if matches!(input.as_ref(), LogicalPlan::NodeScan { .. }))
        || plan.children().into_iter().any(filter_over_scan)
}

async fn rows(writer: &WriterSession, query: &str, params: &Params, on: bool) -> Vec<String> {
    let snapshot = writer.snapshot();
    let catalog = StatsCatalog::from_manifest(&snapshot.manifest().manifest);
    let plan = optimize(lower(&parse(query).unwrap()).unwrap(), &catalog);
    assert!(filter_over_scan(&plan), "{query}: no filter over a scan");
    set_scan_predicate_first_for_tests(Some(on));
    let result = execute(&plan, &snapshot, params).await;
    set_scan_predicate_first_for_tests(None);
    let mut out: Vec<String> = result
        .unwrap_or_else(|e| panic!("{query}: {e}"))
        .iter()
        .map(|row| {
            row.bindings
                .iter()
                .map(|(column, value)| format!("{column}={value:?}"))
                .collect::<Vec<_>>()
                .join("|")
        })
        .collect();
    out.sort();
    out
}

fn values() -> Vec<RuntimeValue> {
    vec![
        RuntimeValue::String("n1".into()),
        RuntimeValue::String("7".into()),
        RuntimeValue::Integer(3),
        RuntimeValue::Integer(7),
        RuntimeValue::Float(3.0),
        RuntimeValue::Float(2.5),
        RuntimeValue::Float(f64::NAN),
        RuntimeValue::Bool(true),
        RuntimeValue::Null,
        RuntimeValue::Date(3),
        RuntimeValue::List(vec![RuntimeValue::Integer(3), RuntimeValue::Float(2.5)]),
        RuntimeValue::List(vec![
            RuntimeValue::String("n2".into()),
            RuntimeValue::Null,
            RuntimeValue::String("n4".into()),
        ]),
        RuntimeValue::List(vec![]),
    ]
}

const QUERIES: [&str; 12] = [
    "MATCH (p:P) WHERE p.name = $v RETURN p",
    "MATCH (p:P) WHERE $v = p.x RETURN p.id AS id",
    "MATCH (p:P) WHERE p.x > $v RETURN p.id AS id, p.x AS x",
    "MATCH (p:P) WHERE p.x <= $v RETURN p.id AS id",
    "MATCH (p:P) WHERE $v < p.x RETURN p.id AS id",
    "MATCH (p:P) WHERE p.x >= $v AND p.b = true RETURN p.id AS id",
    "MATCH (p:P) WHERE p.b = $v RETURN p.id AS id",
    "MATCH (p:P) WHERE p.x IN $v RETURN p.id AS id",
    "MATCH (p:P) WHERE p.name IN $v AND p.x IS NOT NULL RETURN p",
    "MATCH (p:P) WHERE p.name = $v AND NOT p.id = 3 RETURN p.id AS id",
    "MATCH (p:P) WHERE p.name IS NULL AND p.x < $v RETURN p.id AS id",
    "MATCH (p:P) WHERE p.name = $v OR p.x = $v RETURN p.id AS id",
];

async fn compare(writer: &WriterSession, tag: &str) {
    for query in QUERIES {
        for value in values() {
            let mut params = Params::new();
            params.insert("v".to_string(), value.clone());
            let whole = rows(writer, query, &params, false).await;
            let first = rows(writer, query, &params, true).await;
            assert_eq!(whole, first, "{tag}: {query} with $v = {value:?}");
        }
    }
}

#[tokio::test]
async fn parameter_comparisons_taken_by_the_scan_answer_like_the_filter() {
    let mut writer = corpus("scan-param-predicates").await;
    compare(&writer, "flushed").await;
    writer.compact_l0(&schema()).await.unwrap();
    compare(&writer, "compacted").await;
    unflushed(&mut writer).await;
    compare(&writer, "unflushed").await;
}

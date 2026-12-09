//! 3.7 S7 (b): the per-SST minimum and maximum of text properties keep a
//! 64-byte prefix. The planner never reads string bounds, so every plan,
//! every estimate and every answer must be identical with the cap on and
//! off, on statistics-sensitive shapes: anchor choice between a string and
//! a numeric filter, string equality / range / IN / prefix filters, joins
//! and expansions whose order depends on label and degree statistics.

use std::collections::BTreeMap;
use std::sync::Arc;

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::value::Value as CoreValue;
use namidb_core::{DataType, EdgeTypeDef, LabelDef, PropertyDef, Schema, SchemaBuilder};
use namidb_query::cost::StatsCatalog;
use namidb_query::{execute, explain_query_verbose, parse, plan as build_plan, Params};
use namidb_storage::manifest_slim::set_stat_string_cap_override;
use namidb_storage::sst::stats::StatScalar;
use namidb_storage::{EdgeWriteRecord, NamespacePaths, NodeWriteRecord, WriterSession};
use object_store::memory::InMemory;
use object_store::ObjectStore;

fn schema() -> Schema {
    SchemaBuilder::new()
        .label(LabelDef {
            name: "Person".into(),
            properties: vec![
                PropertyDef::new("name", DataType::Utf8, true).unwrap(),
                PropertyDef::new("bio", DataType::Utf8, true).unwrap(),
                PropertyDef::new("age", DataType::Int64, true).unwrap(),
            ],
        })
        .unwrap()
        .label(LabelDef {
            name: "Message".into(),
            properties: vec![
                PropertyDef::new("content", DataType::Utf8, true).unwrap(),
                PropertyDef::new("day", DataType::Int64, true).unwrap(),
            ],
        })
        .unwrap()
        .edge_type(EdgeTypeDef {
            name: "KNOWS".into(),
            src_label: "Person".into(),
            dst_label: "Person".into(),
            properties: vec![],
        })
        .unwrap()
        .edge_type(EdgeTypeDef {
            name: "WROTE".into(),
            src_label: "Person".into(),
            dst_label: "Message".into(),
            properties: vec![],
        })
        .unwrap()
        .build()
}

fn id(kind: u8, n: u64) -> NodeId {
    let mut bytes = [0u8; 16];
    bytes[0] = kind;
    bytes[8..].copy_from_slice(&n.to_be_bytes());
    NodeId::from_uuid(uuid::Uuid::from_bytes(bytes))
}

fn rec(props: Vec<(&str, CoreValue)>) -> NodeWriteRecord {
    NodeWriteRecord {
        properties: props
            .into_iter()
            .map(|(k, v)| (k.to_string(), v))
            .collect::<BTreeMap<_, _>>(),
        schema_version: 1,
        ..Default::default()
    }
}

/// Long, non-ASCII text whose 64-byte cut lands inside multi-byte
/// characters for some rows.
fn bio(n: u64) -> String {
    let pad = "ñ".repeat((n % 5) as usize);
    format!(
        "{pad}{} perfil número {n:04} — 😀 {}",
        "x".repeat(50 + (n % 9) as usize),
        "historia larga ".repeat(8)
    )
}

async fn load(store: Arc<dyn ObjectStore>, name: &str) -> WriterSession {
    let paths = NamespacePaths::new("tenants", NamespaceId::new(name).unwrap());
    let mut writer = WriterSession::open(store, paths).await.unwrap();
    let edge = EdgeWriteRecord {
        properties: BTreeMap::new(),
        schema_version: 1,
    };
    for chunk in 0..3u64 {
        for n in chunk * 60..(chunk + 1) * 60 {
            writer
                .upsert_node(
                    "Person",
                    id(1, n),
                    &rec(vec![
                        ("name", CoreValue::Str(format!("p{n:04}"))),
                        ("bio", CoreValue::Str(bio(n))),
                        ("age", CoreValue::I64(18 + (n % 60) as i64)),
                    ]),
                )
                .unwrap();
            if n > 0 {
                writer
                    .upsert_edge("KNOWS", id(1, n), id(1, (n * 7) % n.max(1)), &edge)
                    .unwrap();
            }
            for m in 0..(n % 4) {
                let mid = n * 10 + m;
                writer
                    .upsert_node(
                        "Message",
                        id(2, mid),
                        &rec(vec![
                            (
                                "content",
                                CoreValue::Str(format!("{}{mid}", "mensaje ".repeat(12))),
                            ),
                            ("day", CoreValue::I64((mid % 365) as i64)),
                        ]),
                    )
                    .unwrap();
                writer
                    .upsert_edge("WROTE", id(1, n), id(2, mid), &edge)
                    .unwrap();
            }
        }
        writer.flush(schema()).await.unwrap();
    }
    writer
}

const QUERIES: &[&str] = &[
    "MATCH (p:Person) WHERE p.bio = 'nadie' RETURN p.name AS n",
    "MATCH (p:Person) WHERE p.bio > 'x' AND p.age > 70 RETURN p.name AS n ORDER BY n",
    "MATCH (p:Person) WHERE p.bio < 'ñ' RETURN count(p) AS c",
    "MATCH (p:Person) WHERE p.bio >= 'xxxx' AND p.bio <= 'ñññ' RETURN count(p) AS c",
    "MATCH (p:Person) WHERE p.name IN ['p0001', 'p0100', 'p0179'] RETURN p.name AS n ORDER BY n",
    "MATCH (p:Person) WHERE p.bio STARTS WITH 'ñx' RETURN count(p) AS c",
    "MATCH (p:Person)-[:WROTE]->(m:Message) WHERE p.age = 30 AND m.content > 'mensaje' RETURN p.name AS n, count(m) AS c ORDER BY n",
    "MATCH (p:Person)-[:KNOWS]->(q:Person) WHERE q.bio CONTAINS 'número 0042' RETURN p.name AS a, q.name AS b ORDER BY a, b",
    "MATCH (m:Message)<-[:WROTE]-(p:Person)-[:KNOWS]->(q:Person) WHERE m.day < 30 AND q.age > 50 RETURN count(*) AS c",
    "MATCH (p:Person), (m:Message) WHERE p.name = 'p0007' AND m.content = 'x' RETURN count(*) AS c",
    "MATCH (p:Person) RETURN min(p.bio) AS lo, max(p.bio) AS hi, count(p) AS c",
    "MATCH (p:Person) WHERE p.age > 40 WITH p ORDER BY p.bio DESC LIMIT 3 RETURN p.name AS n",
];

async fn plans_and_answers(writer: &WriterSession) -> Vec<(String, String)> {
    let snapshot = writer.snapshot();
    let catalog = StatsCatalog::from_manifest(&snapshot.manifest().manifest);
    let mut out = Vec::new();
    for q in QUERIES {
        let parsed = parse(q).unwrap_or_else(|e| panic!("parse {q}: {e:?}"));
        let explain = explain_query_verbose(&parsed, &catalog).unwrap();
        let plan = build_plan(&parsed, &catalog).unwrap();
        let rows = execute(&plan, &snapshot, &Params::new()).await.unwrap();
        out.push((explain, format!("{rows:?}")));
    }
    out
}

fn longest_bound(writer: &WriterSession) -> usize {
    let manifest = writer.snapshot().manifest().manifest.clone();
    manifest
        .ssts
        .iter()
        .flat_map(|sst| sst.per_label_property_stats.iter())
        .flat_map(|stat| [stat.min.as_ref(), stat.max.as_ref()])
        .flatten()
        .map(|value| match value {
            StatScalar::Utf8(s) | StatScalar::LargeUtf8(s) => s.len(),
            _ => 0,
        })
        .max()
        .unwrap_or(0)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn capped_string_bounds_change_no_plan_estimate_or_answer() {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    set_stat_string_cap_override(Some(0));
    let mut whole = load(store.clone(), "s7-plans-whole").await;
    set_stat_string_cap_override(Some(64));
    let mut capped = load(store.clone(), "s7-plans-capped").await;
    assert!(longest_bound(&whole) > 100, "whole values are stored");
    assert!(longest_bound(&capped) <= 64, "bounds are cut");

    let reference = plans_and_answers(&whole).await;
    assert_eq!(plans_and_answers(&capped).await, reference);

    // After compaction (stats recomputed from merged rows) too.
    set_stat_string_cap_override(Some(0));
    whole.compact_l0(&schema()).await.unwrap();
    set_stat_string_cap_override(Some(64));
    capped.compact_l0(&schema()).await.unwrap();
    set_stat_string_cap_override(None);
    assert!(longest_bound(&capped) <= 64);
    let reference = plans_and_answers(&whole).await;
    let got = plans_and_answers(&capped).await;
    for (i, (a, b)) in reference.iter().zip(&got).enumerate() {
        assert_eq!(a.0, b.0, "plan of {}", QUERIES[i]);
        assert_eq!(a.1, b.1, "answer of {}", QUERIES[i]);
    }
}

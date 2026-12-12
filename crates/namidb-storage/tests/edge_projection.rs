//! Projected relationship reads (3.8, `EdgeProjection`): for every subset of
//! a relationship type's property keys, the projected single-key and batched
//! reads return exactly the views the whole read returns, in the same order,
//! with each view's properties restricted to the kept keys. Checked with
//! declared and schemaless properties, typed pages on and off, the decoded
//! page cache on and off, rows in the memtable, in one SST and superseded by
//! a newer SST, and tombstones.

use std::collections::BTreeMap;
use std::sync::Arc;

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::schema::{DataType, EdgeTypeDef, LabelDef, PropertyDef, Schema, SchemaBuilder};
use namidb_core::value::Value;
use namidb_storage::edge_property_pages::{
    set_edge_property_page_cache_for_tests, set_edge_property_typed_pages_for_tests,
};
use namidb_storage::{
    EdgeDirection, EdgeProjection, EdgeView, EdgeWriteRecord, NamespacePaths, NodeWriteRecord,
    WriterSession,
};
use object_store::memory::InMemory;
use object_store::ObjectStore;

const KEYS: [&str; 4] = ["d", "w", "s", "x"];

fn schema(declared: bool) -> Schema {
    let props = if declared {
        vec![
            PropertyDef::new("w", DataType::Int64, true).unwrap(),
            PropertyDef::new("x", DataType::Utf8, true).unwrap(),
        ]
    } else {
        Vec::new()
    };
    SchemaBuilder::new()
        .label(LabelDef {
            name: "N".into(),
            properties: vec![],
        })
        .unwrap()
        .edge_type(EdgeTypeDef {
            name: "R".into(),
            src_label: "N".into(),
            dst_label: "N".into(),
            properties: props,
        })
        .unwrap()
        .build()
}

fn edge(i: usize, round: usize) -> EdgeWriteRecord {
    let mut properties = BTreeMap::new();
    // `d`: mixed kinds, sometimes absent; `w` and `x`: one kind each (the
    // declared ones when the schema declares them); `s`: sometimes null.
    match (i + round) % 5 {
        0 => {}
        1 => {
            properties.insert("d".into(), Value::I64((i * 7 % 11) as i64));
        }
        2 => {
            properties.insert("d".into(), Value::F64(i as f64 / 3.0));
        }
        3 => {
            properties.insert("d".into(), Value::Str(format!("d{i}")));
        }
        _ => {
            properties.insert("d".into(), Value::Bool(i.is_multiple_of(2)));
        }
    }
    if !i.is_multiple_of(3) {
        properties.insert("w".into(), Value::I64((i * 13 + round) as i64));
    }
    if i % 4 == 1 {
        properties.insert("s".into(), Value::Null);
    }
    properties.insert("x".into(), Value::Str(format!("x{i}-{round}")));
    EdgeWriteRecord {
        properties,
        schema_version: 0,
    }
}

async fn graph(declared: bool) -> (WriterSession, Vec<NodeId>) {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = NamespacePaths::new(
        "tenants",
        NamespaceId::new(format!("edge-projection-{declared}")).unwrap(),
    );
    let mut w = WriterSession::open(store, paths).await.unwrap();
    let nodes: Vec<NodeId> = (0..12).map(|_| NodeId::new()).collect();
    for id in &nodes {
        w.upsert_node_with_labels(
            ["N".to_string()],
            *id,
            &NodeWriteRecord {
                properties: BTreeMap::new(),
                schema_version: 0,
                labels: vec![],
            },
        )
        .unwrap();
    }
    // Round 0: flushed into the first SST.
    let mut i = 0;
    for (a, src) in nodes.iter().enumerate() {
        for (b, dst) in nodes.iter().enumerate() {
            if (a * 5 + b) % 3 == 0 {
                w.upsert_edge("R", *src, *dst, &edge(i, 0)).unwrap();
                i += 1;
            }
        }
    }
    w.commit_batch().await.unwrap();
    w.flush(schema(declared)).await.unwrap();
    // Round 1: some rewritten into a second SST (newer versions win).
    let mut i = 0;
    for (a, src) in nodes.iter().enumerate() {
        for (b, dst) in nodes.iter().enumerate() {
            if (a * 5 + b) % 3 == 0 {
                if i % 4 == 2 {
                    w.upsert_edge("R", *src, *dst, &edge(i, 1)).unwrap();
                }
                i += 1;
            }
        }
    }
    w.commit_batch().await.unwrap();
    w.flush(schema(declared)).await.unwrap();
    // Round 2: memtable rewrites, new relationships and tombstones.
    let mut i = 0;
    for (a, src) in nodes.iter().enumerate() {
        for (b, dst) in nodes.iter().enumerate() {
            match (a * 5 + b) % 3 {
                0 if i % 5 == 3 => {
                    w.tombstone_edge("R", *src, *dst).unwrap();
                }
                0 if i % 7 == 1 => {
                    w.upsert_edge("R", *src, *dst, &edge(i, 2)).unwrap();
                }
                1 if (a + b) % 4 == 0 => {
                    w.upsert_edge("R", *src, *dst, &edge(i, 3)).unwrap();
                }
                _ => {}
            }
            if (a * 5 + b) % 3 == 0 {
                i += 1;
            }
        }
    }
    w.commit_batch().await.unwrap();
    (w, nodes)
}

fn projected(views: &[EdgeView], projection: &EdgeProjection) -> Vec<EdgeView> {
    views
        .iter()
        .cloned()
        .map(|mut view| {
            view.properties.retain(|key, _| projection.keeps(key));
            view
        })
        .collect()
}

fn subsets() -> Vec<Vec<&'static str>> {
    (0..1usize << KEYS.len())
        .map(|mask| {
            KEYS.iter()
                .enumerate()
                .filter(|(bit, _)| mask & (1 << bit) != 0)
                .map(|(_, key)| *key)
                .collect()
        })
        .collect()
}

async fn check(declared: bool) {
    let (w, nodes) = graph(declared).await;
    let snap = w.snapshot();
    for typed in [true, false] {
        for cache in [true, false] {
            set_edge_property_typed_pages_for_tests(Some(typed));
            set_edge_property_page_cache_for_tests(Some(cache));
            for direction in [EdgeDirection::Forward, EdgeDirection::Inverse] {
                let whole_batch = snap
                    .batch_edge_lookup_via_sst("R", &nodes, direction)
                    .await
                    .unwrap();
                assert!(whole_batch.iter().any(|list| !list.edges.is_empty()));
                for keys in subsets() {
                    let projection = EdgeProjection::new(keys.iter().copied());
                    let batch = snap
                        .batch_edge_lookup_via_sst_projected(
                            "R",
                            &nodes,
                            direction,
                            Some(&projection),
                        )
                        .await
                        .unwrap();
                    for (key_index, (got, whole)) in batch.iter().zip(&whole_batch).enumerate() {
                        assert_eq!(
                            got.edges,
                            projected(&whole.edges, &projection),
                            "batch declared={declared} typed={typed} cache={cache} \
                             {direction:?} keys={keys:?} node={key_index}"
                        );
                    }
                    for (key_index, node) in nodes.iter().enumerate() {
                        let (whole, single) = match direction {
                            EdgeDirection::Forward => (
                                snap.out_edges_via_sst("R", *node).await.unwrap(),
                                snap.out_edges_via_sst_projected("R", *node, Some(&projection))
                                    .await
                                    .unwrap(),
                            ),
                            EdgeDirection::Inverse => (
                                snap.in_edges_via_sst("R", *node).await.unwrap(),
                                snap.in_edges_via_sst_projected("R", *node, Some(&projection))
                                    .await
                                    .unwrap(),
                            ),
                        };
                        assert_eq!(whole.edges, whole_batch[key_index].edges);
                        assert_eq!(
                            single.edges,
                            projected(&whole.edges, &projection),
                            "single declared={declared} typed={typed} cache={cache} \
                             {direction:?} keys={keys:?} node={key_index}"
                        );
                    }
                }
                // No projection is the whole read.
                let none = snap
                    .batch_edge_lookup_via_sst_projected("R", &nodes, direction, None)
                    .await
                    .unwrap();
                assert_eq!(none, whole_batch);
            }
        }
    }
    set_edge_property_typed_pages_for_tests(None);
    set_edge_property_page_cache_for_tests(None);
}

#[tokio::test(flavor = "current_thread")]
async fn projected_reads_match_the_whole_read_with_schemaless_properties() {
    check(false).await;
}

#[tokio::test(flavor = "current_thread")]
async fn projected_reads_match_the_whole_read_with_declared_properties() {
    check(true).await;
}

#[test]
fn a_projection_keeps_exactly_its_keys() {
    let projection = EdgeProjection::new(["w", "d", "w"]);
    assert_eq!(projection.keys(), &["d".to_string(), "w".to_string()]);
    assert!(projection.keeps("d") && projection.keeps("w"));
    assert!(!projection.keeps("x"));
    assert!(!projection.keeps(namidb_storage::parallel_edges::PARALLEL_PROPERTY));
    let mut properties: BTreeMap<String, Value> = [
        ("d".to_string(), Value::I64(1)),
        ("x".to_string(), Value::I64(2)),
    ]
    .into_iter()
    .collect();
    projection.apply(&mut properties);
    assert_eq!(properties.len(), 1);
    assert_eq!(properties.get("d"), Some(&Value::I64(1)));
}

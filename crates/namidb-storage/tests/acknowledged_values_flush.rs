//! Node values a release before 3.8 acknowledged but the node property
//! pages cannot store (nested past 32 levels, a Map key past 1,024 bytes,
//! more than 1,000,000 elements, more than 64 MiB) no longer block every
//! flush of their namespace: the flush writes the node SST without property
//! pages (the SST body and the exact record keep every value) and marks it
//! in the manifest, the open reports the rows, and the values read back
//! identically after a flush, a reopen and a compaction. New writes of such
//! values are still refused at statement time.

use std::collections::BTreeMap;
use std::sync::Arc;

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::schema::Schema;
use namidb_core::value::Value;
use namidb_storage::ingest::OpenBootstrap;
use namidb_storage::manifest::SstKind;
use namidb_storage::{NamespacePaths, NodeWriteRecord, SessionCaches, WriterSession};
use object_store::memory::InMemory;
use object_store::ObjectStore;

fn paths(name: &str) -> NamespacePaths {
    NamespacePaths::new("tenants", NamespaceId::new(name).unwrap())
}

fn lists_around(levels: usize, leaf: Value) -> Value {
    let mut value = leaf;
    for _ in 0..levels {
        value = Value::List(vec![value]);
    }
    value
}

/// One value of each class the property pages refuse, plus a plain one.
fn classes() -> Vec<(&'static str, Value)> {
    let long_key = "k".repeat(1025);
    vec![
        ("depth 40", lists_around(40, Value::Str("x".into()))),
        // Past serde_json's default recursion limit once encoded as JSON.
        ("depth 100", lists_around(100, Value::I64(7))),
        (
            "Map key of 1,025 bytes",
            Value::Map(BTreeMap::from([(long_key, Value::I64(1))])),
        ),
        (
            "1,000,001 elements",
            Value::List((0..1_000_001).map(Value::I64).collect()),
        ),
        (
            "64 MiB and 16 bytes",
            Value::Str("v".repeat(64 * 1024 * 1024 + 16)),
        ),
        ("plain", Value::Str("plain".into())),
    ]
}

/// Whether a value read back is the value written: the same stored JSON
/// text (a value nested past the decode cut reads back as a shallow tree
/// holding the rest as its stored text, `Value::Stored`).
fn same(read: Option<&Value>, written: &Value) -> bool {
    read.is_some_and(|read| {
        serde_json::to_string(read).unwrap() == serde_json::to_string(written).unwrap()
    })
}

fn record(value: Value) -> NodeWriteRecord {
    NodeWriteRecord {
        properties: BTreeMap::from([("v".to_string(), value), ("k".into(), Value::I64(1))]),
        schema_version: 1,
        ..Default::default()
    }
}

async fn check_all(writer: &WriterSession, rows: &[(NodeId, &str, Value)], stage: &str) {
    let snapshot = writer.snapshot();
    for (id, class, value) in rows {
        let node = snapshot
            .lookup_node_by_id(*id)
            .await
            .unwrap_or_else(|e| panic!("{stage}: {class}: {e}"))
            .unwrap_or_else(|| panic!("{stage}: {class}: node missing"));
        assert!(
            same(node.properties.get("v"), value),
            "{stage}: {class}: value differs"
        );
    }
    let scanned = snapshot.scan_label("Old").await.unwrap();
    assert_eq!(scanned.len(), rows.len(), "{stage}: label scan");
    for (id, class, value) in rows {
        let node = scanned
            .iter()
            .find(|node| node.id == *id)
            .unwrap_or_else(|| panic!("{stage}: {class}: missing from the scan"));
        assert!(
            same(node.properties.get("v"), value),
            "{stage}: {class}: scanned value differs"
        );
    }
}

fn refused_node_ssts(writer: &WriterSession) -> (usize, usize) {
    let snapshot = writer.snapshot();
    let nodes: Vec<_> = snapshot
        .manifest()
        .manifest
        .ssts
        .iter()
        .filter(|sst| sst.kind == SstKind::Nodes)
        .cloned()
        .collect();
    let refused = nodes
        .iter()
        .filter(|sst| namidb_storage::manifest::node_property_pages_refused(sst).is_some())
        .count();
    (nodes.len(), refused)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn values_an_earlier_release_acknowledged_flush_and_read_back() {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let ns = paths("acknowledged-values");
    let mut writer = WriterSession::open(store.clone(), ns.clone())
        .await
        .unwrap();
    let mut rows = Vec::new();
    for (class, value) in classes() {
        let id = NodeId::new();
        // The checked path refuses each of them now (except the plain one).
        let refused = writer
            .upsert_node_with_labels(["Old".to_string()], id, &record(value.clone()))
            .is_err();
        assert_eq!(refused, class != "plain", "{class}");
        writer
            .upsert_node_unchecked_for_tests(["Old".to_string()], id, &record(value.clone()))
            .unwrap();
        rows.push((id, class, value));
    }
    writer.commit_batch().await.unwrap();
    check_all(&writer, &rows, "memtable").await;
    drop(writer);

    // An open that defers its writer claim (as a server's does) reports
    // them before the claim.
    let mut prepared = WriterSession::open_prepared(
        store.clone(),
        ns.clone(),
        SessionCaches::none(),
        Default::default(),
        OpenBootstrap::Never,
    )
    .await
    .unwrap()
    .expect("the namespace exists");
    assert!(!prepared.is_claimed());
    // The open walks the replayed rows on a thread of its own; the report
    // is known once that walk is merged.
    prepared.settle_replay_scan();
    assert_eq!(
        prepared.stored_value_report().map(|report| report.nodes),
        Some(5)
    );
    drop(prepared);

    // The open reports the replayed rows the pages cannot store.
    let mut writer = WriterSession::open(store.clone(), ns.clone())
        .await
        .unwrap();
    writer.settle_replay_scan();
    let report = writer
        .stored_value_report()
        .expect("the open reports the rows")
        .clone();
    assert_eq!(report.nodes, 5, "{report}");
    let text = report.to_string();
    for needle in ["depth", "Map key", "elements", "bytes"] {
        assert!(text.contains(needle), "{needle}: {text}");
    }
    check_all(&writer, &rows, "replayed").await;

    // The flush writes them (without property pages for that SST).
    writer.flush(Schema::empty()).await.unwrap();
    assert_eq!(writer.memtable_bytes(), 0);
    assert_eq!(refused_node_ssts(&writer), (1, 1));
    check_all(&writer, &rows, "flushed").await;
    // `namidb migrate` counts that SST as current (a rewrite would leave the
    // pages out again), so a migrate finishes instead of rewriting it on
    // every run.
    assert!(
        writer
            .compaction_basis()
            .rewrite_node_ssts()
            .await
            .unwrap()
            .is_empty(),
        "an SST without pages for an acknowledged value is not left to rewrite"
    );

    // A second SST with pages, then a compaction of both.
    let later = NodeId::new();
    writer
        .upsert_node_with_labels(["Old".to_string()], later, &record(Value::I64(5)))
        .unwrap();
    writer.commit_batch().await.unwrap();
    writer.flush(Schema::empty()).await.unwrap();
    assert_eq!(refused_node_ssts(&writer), (2, 1));
    rows.push((later, "later", Value::I64(5)));
    check_all(&writer, &rows, "two SSTs").await;
    writer.compact_l0(&Schema::empty()).await.unwrap();
    assert_eq!(refused_node_ssts(&writer), (1, 1));
    check_all(&writer, &rows, "compacted").await;
    drop(writer);

    let mut writer = WriterSession::open(store.clone(), ns.clone())
        .await
        .unwrap();
    writer.settle_replay_scan();
    assert!(writer.stored_value_report().is_none());
    check_all(&writer, &rows, "reopened").await;
    drop(writer);

    // Once the rows are rewritten to storable values, the next merge writes
    // the property pages again.
    let mut writer = WriterSession::open(store.clone(), ns).await.unwrap();
    for (id, class, _) in &rows[..5] {
        writer
            .upsert_node_with_labels(
                ["Old".to_string()],
                *id,
                &record(Value::Str((*class).into())),
            )
            .unwrap();
    }
    writer.commit_batch().await.unwrap();
    writer.flush(Schema::empty()).await.unwrap();
    writer.compact_l0(&Schema::empty()).await.unwrap();
    assert_eq!(refused_node_ssts(&writer), (1, 0));
}

/// The tagged JSON text of a value `levels` lists and maps deep, built
/// without recursion; the shape of each level comes from `seed`.
fn deep_text(levels: usize, mut seed: u64) -> String {
    let mut open = String::new();
    let mut close = Vec::new();
    for _ in 0..levels {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        match (seed >> 33) % 3 {
            0 => {
                open.push_str(r#"{"$list":["#);
                close.push("]}");
            }
            1 => {
                open.push_str(r#"{"$list":[7,"#);
                close.push("]}");
            }
            _ => {
                open.push_str(r#"{"$map":{"k":"#);
                close.push("}}");
            }
        }
    }
    open.push_str(r#""leaf""#);
    while let Some(part) = close.pop() {
        open.push_str(part);
    }
    open
}

async fn check_deep(
    writer: &WriterSession,
    levels: usize,
    stage: &str,
    (id, a): (NodeId, NodeId),
    value: &str,
) {
    let snapshot = writer.snapshot();
    let node = snapshot
        .lookup_node_by_id(id)
        .await
        .unwrap_or_else(|e| panic!("{levels} {stage}: node read: {e}"))
        .unwrap_or_else(|| panic!("{levels} {stage}: node missing"));
    assert!(
        stored_text(node.properties.get("v")) == value,
        "{levels} {stage}: node value differs"
    );
    let edges = snapshot
        .out_edges("R", a)
        .await
        .unwrap_or_else(|e| panic!("{levels} {stage}: edge read: {e}"));
    assert_eq!(edges.edges.len(), 1, "{levels} {stage}: edge missing");
    assert!(
        stored_text(edges.edges[0].properties.get("v")) == value,
        "{levels} {stage}: edge value differs"
    );
    let scanned = snapshot.scan_label("Old").await.unwrap();
    assert_eq!(scanned.len(), 1, "{levels} {stage}: scan");
    assert!(
        stored_text(scanned[0].properties.get("v")) == value,
        "{levels} {stage}: scanned value differs"
    );
}

fn stored_text(value: Option<&Value>) -> String {
    serde_json::to_string(value.expect("the property reads back")).unwrap()
}

/// The rule for values an earlier release acknowledged, at depths 3.7.0
/// wrote (it aborted on its own write past about 45,000 levels) and past
/// them to 100,000 levels, for a node and a relationship: the namespace
/// opens (WAL replay), every value reads back as the bytes written, the
/// flush and the compaction keep them, an update of the record's other
/// properties carries them, a restart reads them, and a delete removes
/// them. Everything runs on runtime workers with the default 2 MiB stack:
/// no stack size decides whether a stored row can be served.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn values_acknowledged_at_any_depth_open_read_flush_compact_update_and_delete() {
    for (levels, seed) in [(100usize, 1u64), (10_000, 2), (45_000, 3), (100_000, 4)] {
        let value = deep_text(levels, seed);
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let ns = paths(&format!("deep-matrix-{levels}"));
        let mut writer = WriterSession::open(store.clone(), ns.clone())
            .await
            .unwrap();
        let node_text = format!(r#"{{"properties":{{"k":1,"v":{value}}},"schema_version":1}}"#);
        let node_record = NodeWriteRecord::decode(node_text.as_bytes())
            .unwrap_or_else(|e| panic!("{levels}: node record decode: {e}"));
        let (id, a, b) = (NodeId::new(), NodeId::new(), NodeId::new());
        writer
            .upsert_node_unchecked_for_tests(["Old".to_string()], id, &node_record)
            .unwrap();
        for end in [a, b] {
            writer
                .upsert_node_with_labels(["End".to_string()], end, &record(Value::I64(0)))
                .unwrap();
        }
        let edge_text = format!(r#"{{"properties":{{"k":1,"v":{value}}},"schema_version":1}}"#);
        let edge_record = namidb_storage::EdgeWriteRecord::decode(edge_text.as_bytes())
            .unwrap_or_else(|e| panic!("{levels}: edge record decode: {e}"));
        writer.upsert_edge("R", a, b, &edge_record).unwrap();
        writer.commit_batch().await.unwrap();
        drop(writer);

        // Open: the WAL replay decodes both rows.
        let mut writer = WriterSession::open(store.clone(), ns.clone())
            .await
            .unwrap_or_else(|e| panic!("{levels}: open: {e}"));
        check_deep(&writer, levels, "replayed", (id, a), &value).await;
        writer
            .flush(Schema::empty())
            .await
            .unwrap_or_else(|e| panic!("{levels}: flush: {e}"));
        check_deep(&writer, levels, "flushed", (id, a), &value).await;

        // Update the other properties of both rows, as a statement does: the
        // acknowledged value rides along unchanged.
        let snapshot = writer.owned_snapshot();
        let node = snapshot
            .borrow()
            .lookup_node_by_id(id)
            .await
            .unwrap()
            .unwrap();
        let mut properties: BTreeMap<String, Value> = node.properties.into();
        properties.insert("g".into(), Value::I64(2));
        for (name, value) in properties.iter_mut() {
            if name != "g" {
                namidb_storage::flush::carry_acknowledged_value(name, value, false).unwrap();
            }
        }
        writer
            .upsert_node_with_labels(
                ["Old".to_string()],
                id,
                &NodeWriteRecord {
                    properties,
                    schema_version: 1,
                    ..Default::default()
                },
            )
            .unwrap_or_else(|e| panic!("{levels}: update of another node property: {e}"));
        let mut edge = snapshot
            .borrow()
            .out_edges("R", a)
            .await
            .unwrap()
            .edges
            .remove(0);
        edge.properties.insert("g".into(), Value::I64(2));
        for (name, value) in edge.properties.iter_mut() {
            if name != "g" {
                namidb_storage::flush::carry_acknowledged_value(name, value, true).unwrap();
            }
        }
        writer
            .upsert_edge(
                "R",
                a,
                b,
                &namidb_storage::EdgeWriteRecord {
                    properties: edge.properties,
                    schema_version: 1,
                },
            )
            .unwrap_or_else(|e| panic!("{levels}: update of another edge property: {e}"));
        drop(snapshot);
        writer.commit_batch().await.unwrap();
        check_deep(&writer, levels, "updated", (id, a), &value).await;
        writer.flush(Schema::empty()).await.unwrap();
        writer
            .compact_l0(&Schema::empty())
            .await
            .unwrap_or_else(|e| panic!("{levels}: compaction: {e}"));
        check_deep(&writer, levels, "compacted", (id, a), &value).await;
        let node = writer
            .snapshot()
            .lookup_node_by_id(id)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(node.properties.get("g"), Some(&Value::I64(2)));
        drop(writer);

        // Restart.
        let mut writer = WriterSession::open(store.clone(), ns.clone())
            .await
            .unwrap_or_else(|e| panic!("{levels}: reopen: {e}"));
        check_deep(&writer, levels, "reopened", (id, a), &value).await;

        // Delete both; the namespace keeps flushing and compacting.
        writer.tombstone_node("Old", id).unwrap();
        writer.tombstone_edge("R".to_string(), a, b).unwrap();
        writer.commit_batch().await.unwrap();
        writer.flush(Schema::empty()).await.unwrap();
        writer.compact_l0(&Schema::empty()).await.unwrap();
        let snapshot = writer.snapshot();
        assert!(snapshot.lookup_node_by_id(id).await.unwrap().is_none());
        assert!(snapshot.out_edges("R", a).await.unwrap().edges.is_empty());
    }
}

/// A node value nested far past what the property pages hold (20,000 levels
/// of lists; 3.7.0 acknowledged values up to 32,767 levels deep over HTTP and
/// then kept serving every other namespace) must not abort the process when
/// a reader decodes it on an ordinary runtime worker (2 MiB stack), as the
/// server's readers and its node-count seed runtime do. Whether the read
/// answers the value or an error, the process has to survive it, and the
/// namespace has to stay openable and flushable.
#[test]
fn a_very_deep_node_value_does_not_abort_its_readers() {
    // The test body itself builds and drops the deep value: a large stack.
    std::thread::Builder::new()
        .stack_size(1 << 30)
        .spawn(|| {
            let main = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            // Workers with the default stack, as a server's runtime has.
            let workers = tokio::runtime::Builder::new_multi_thread()
                .worker_threads(1)
                .enable_all()
                .build()
                .unwrap();
            main.block_on(async {
                let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
                let ns = paths("very-deep-node-value");
                let mut writer = WriterSession::open(store.clone(), ns.clone())
                    .await
                    .unwrap();
                let id = NodeId::new();
                writer
                    .upsert_node_unchecked_for_tests(
                        ["Old".to_string()],
                        id,
                        &record(lists_around(20_000, Value::I64(7))),
                    )
                    .unwrap();
                writer.commit_batch().await.unwrap();
                drop(writer);

                let writer = WriterSession::open(store.clone(), ns.clone())
                    .await
                    .unwrap();
                let snapshot = writer.owned_snapshot();
                let read = workers
                    .spawn(async move {
                        // Decoded and dropped on the worker.
                        snapshot
                            .borrow()
                            .lookup_node_by_id(id)
                            .await
                            .map(|node| node.is_some())
                            .map_err(|e| e.to_string())
                    })
                    .await
                    .expect("the reader task survived");
                eprintln!("read on a runtime worker: {read:?}");
                drop(writer);
                let mut writer = WriterSession::open(store, ns).await.unwrap();
                let flushed = writer.flush(Schema::empty()).await;
                eprintln!("flush: {:?}", flushed.as_ref().map(|_| ()));
            });
        })
        .unwrap()
        .join()
        .expect("the test thread survived");
}

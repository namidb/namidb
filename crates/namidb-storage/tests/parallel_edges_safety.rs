//! Release-safety pins for parallel relationships (3.6 review).
//!
//! One sequential test: it toggles `NAMIDB_PARALLEL_EDGES` and the staging
//! caps, which are process-wide, so no other test may live in this binary.
//!
//! - The feature is on by default (3.6 c-edges): a second `CREATE` of the
//!   same `(type, src, dst)` adds a relationship and raises the format to 3.
//!   `NAMIDB_PARALLEL_EDGES=0` replaces (3.5.5) and the store keeps format 2,
//!   so the 3.5.5 rollback image still opens it.
//! - Turning the knob off on a store that already holds parallel rows never
//!   collapses them: a `CREATE` replaces only the first relationship.
//! - A rolled-back request (group commit) or a discarded post-seal batch
//!   does not leave its parallel edge types behind for the next commit.
//! - Rewriting a pair's row inside one batch is bounded by a byte cap with a
//!   typed error instead of staging O(n^2) bytes.

use std::collections::BTreeMap;
use std::sync::Arc;

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::value::Value;
use namidb_storage::{EdgeWriteRecord, NamespacePaths, NodeWriteRecord, WriterSession};
use object_store::memory::InMemory;
use object_store::ObjectStore;

fn record(w: i64) -> EdgeWriteRecord {
    EdgeWriteRecord {
        properties: BTreeMap::from([("w".to_string(), Value::I64(w))]),
        schema_version: 1,
    }
}

async fn open(store: Arc<dyn ObjectStore>, name: &str) -> WriterSession {
    let paths = NamespacePaths::new("tenants", NamespaceId::new(name).unwrap());
    WriterSession::open(store, paths).await.unwrap()
}

async fn committed_pair(writer: &mut WriterSession) -> (NodeId, NodeId) {
    let (a, b) = (NodeId::new(), NodeId::new());
    for id in [a, b] {
        writer
            .upsert_node("A", id, &NodeWriteRecord::default())
            .unwrap();
    }
    writer
        .create_edge("R", a, b, &record(0), true)
        .await
        .unwrap();
    writer.commit_batch().await.unwrap();
    (a, b)
}

fn min_reader(writer: &WriterSession) -> u32 {
    writer
        .snapshot()
        .manifest()
        .manifest
        .storage_format
        .as_ref()
        .unwrap()
        .min_reader_version
}

fn flagged(writer: &WriterSession, edge_type: &str) -> bool {
    writer
        .snapshot()
        .manifest()
        .manifest
        .has_parallel_edges(edge_type)
}

async fn weights(writer: &WriterSession, a: NodeId, b: NodeId) -> Vec<i64> {
    let mut out: Vec<i64> = writer
        .snapshot()
        .lookup_edge_instances_via_sst("R", a, b)
        .await
        .unwrap()
        .into_iter()
        .map(|e| match e.properties.get("w") {
            Some(Value::I64(w)) => *w,
            other => panic!("unexpected w {other:?}"),
        })
        .collect();
    out.sort_unstable();
    out
}

macro_rules! check {
    ($fails:expr, $cond:expr, $($msg:tt)+) => {
        if !$cond {
            $fails.push(format!($($msg)+));
        }
    };
}

/// 1a. Default (3.6 c-edges): a parallel relationship, format 3.
async fn default_adds_a_relationship(store: Arc<dyn ObjectStore>, fails: &mut Vec<String>) {
    std::env::remove_var("NAMIDB_PARALLEL_EDGES");
    let mut w = open(store, "pe-safety-default-on").await;
    let (a, b) = committed_pair(&mut w).await;
    let (_, ordinal) = w.create_edge("R", a, b, &record(1), false).await.unwrap();
    check!(
        fails,
        ordinal == 1,
        "default CREATE on an existing pair got ordinal {ordinal}"
    );
    w.commit_batch().await.unwrap();
    check!(fails, flagged(&w, "R"), "default CREATE did not flag R");
    check!(
        fails,
        min_reader(&w) == 3,
        "default parallel CREATE: min_reader {}",
        min_reader(&w)
    );
    let got = weights(&w, a, b).await;
    check!(fails, got == vec![0, 1], "default weights {got:?}");
}

/// 1b. Knob off: 3.5.5 replace, format 2, nothing flagged (DMS-2).
async fn knob_off_is_the_3_5_5_replace(store: Arc<dyn ObjectStore>, fails: &mut Vec<String>) {
    std::env::set_var("NAMIDB_PARALLEL_EDGES", "0");
    let mut w = open(store, "pe-safety-default").await;
    let (a, b) = committed_pair(&mut w).await;
    let (_, ordinal) = w.create_edge("R", a, b, &record(1), false).await.unwrap();
    check!(
        fails,
        ordinal == 0,
        "DMS-2: default CREATE on an existing pair got ordinal {ordinal}"
    );
    w.commit_batch().await.unwrap();
    check!(fails, !flagged(&w, "R"), "DMS-2: default CREATE flagged R");
    check!(
        fails,
        min_reader(&w) == 2,
        "DMS-2: min_reader {} (3.5.5 refuses)",
        min_reader(&w)
    );
    let got = weights(&w, a, b).await;
    check!(fails, got == vec![1], "DMS-2: default weights {got:?}");
    std::env::remove_var("NAMIDB_PARALLEL_EDGES");
}

/// 2. Opt in, build three relationships, opt out again: a CREATE then
///    replaces only ordinal 0 and keeps the others (DMS-3).
async fn knob_off_never_collapses(store: Arc<dyn ObjectStore>, fails: &mut Vec<String>) {
    std::env::set_var("NAMIDB_PARALLEL_EDGES", "1");
    let mut w = open(store, "pe-safety-collapse").await;
    let (a, b) = committed_pair(&mut w).await;
    for weight in [1, 2] {
        w.create_edge("R", a, b, &record(weight), false)
            .await
            .unwrap();
        w.commit_batch().await.unwrap();
    }
    assert!(flagged(&w, "R"));
    assert_eq!(weights(&w, a, b).await, vec![0, 1, 2]);
    std::env::set_var("NAMIDB_PARALLEL_EDGES", "0");
    let (_, ordinal) = w.create_edge("R", a, b, &record(9), false).await.unwrap();
    check!(fails, ordinal == 0, "DMS-3: ordinal {ordinal}");
    w.commit_batch().await.unwrap();
    let got = weights(&w, a, b).await;
    check!(fails, got == vec![1, 2, 9], "DMS-3: knob off left {got:?}");
    let count = w.snapshot().count_edge_type("R").await.unwrap();
    check!(fails, count == 3, "DMS-3: count {count}");
    // Same within one batch through the staged row.
    w.create_edge("R", a, b, &record(10), false).await.unwrap();
    w.create_edge("R", a, b, &record(11), false).await.unwrap();
    w.commit_batch().await.unwrap();
    let got = weights(&w, a, b).await;
    check!(
        fails,
        got == vec![1, 2, 11],
        "DMS-3: staged replace left {got:?}"
    );
}

/// 3. A rolled-back request leaves no parallel type behind (DMS-6).
async fn rollback_drops_parallel_types(store: Arc<dyn ObjectStore>, fails: &mut Vec<String>) {
    std::env::set_var("NAMIDB_PARALLEL_EDGES", "1");
    let mut w = open(store, "pe-safety-rollback").await;
    let (a, b) = committed_pair(&mut w).await;
    let mark = w.begin_staged_request();
    let (_, ordinal) = w.create_edge("R", a, b, &record(1), false).await.unwrap();
    assert_eq!(ordinal, 1);
    w.rollback_staged_request(mark);
    w.upsert_node("Z", NodeId::new(), &NodeWriteRecord::default())
        .unwrap();
    w.commit_batch().await.unwrap();
    check!(
        fails,
        !flagged(&w, "R"),
        "DMS-6: rolled-back parallel row flagged R"
    );
    check!(
        fails,
        min_reader(&w) == 2,
        "DMS-6: rollback min_reader {}",
        min_reader(&w)
    );
    // A request that survives next to a rolled-back one keeps its flag.
    let _keep = w.begin_staged_request();
    w.create_edge("R", a, b, &record(2), false).await.unwrap();
    w.commit_staged_request();
    let drop = w.begin_staged_request();
    w.create_edge("S", a, b, &record(3), true).await.unwrap();
    w.create_edge("S", a, b, &record(4), true).await.unwrap();
    w.rollback_staged_request(drop);
    w.commit_batch().await.unwrap();
    check!(
        fails,
        flagged(&w, "R"),
        "DMS-6: surviving request lost its R flag"
    );
    check!(
        fails,
        !flagged(&w, "S"),
        "DMS-6: rolled-back request flagged S"
    );
    let got = weights(&w, a, b).await;
    check!(fails, got == vec![0, 2], "DMS-6: weights {got:?}");
}

/// 4. Discarding the rows staged after a seal leaves no type behind (DMS-6).
async fn discard_after_seal_drops_parallel_types(
    store: Arc<dyn ObjectStore>,
    fails: &mut Vec<String>,
) {
    std::env::set_var("NAMIDB_PARALLEL_EDGES", "1");
    let mut w = open(store, "pe-safety-seal").await;
    let (a, b) = committed_pair(&mut w).await;
    w.upsert_node("Z", NodeId::new(), &NodeWriteRecord::default())
        .unwrap();
    let wait = w.seal_commit().await.unwrap();
    assert!(wait.is_some());
    w.create_edge("R", a, b, &record(1), false).await.unwrap();
    w.discard_batch();
    w.settle_in_flight().await.unwrap();
    w.upsert_node("Z", NodeId::new(), &NodeWriteRecord::default())
        .unwrap();
    w.commit_batch().await.unwrap();
    check!(
        fails,
        !flagged(&w, "R"),
        "DMS-6: discarded post-seal parallel row flagged R"
    );
    check!(
        fails,
        min_reader(&w) == 2,
        "DMS-6: seal min_reader {}",
        min_reader(&w)
    );
}

/// 5./6. One batch rewriting one pair's row stops at the staged-bytes cap,
///    and one row at the row cap, with a typed error (DMS-1).
async fn rewrites_are_bounded(store: Arc<dyn ObjectStore>, fails: &mut Vec<String>) {
    std::env::set_var("NAMIDB_PARALLEL_EDGES", "1");
    std::env::set_var("NAMIDB_PARALLEL_EDGES_MAX_STAGED_BYTES", "1048576");
    let mut w = open(store, "pe-safety-quadratic").await;
    let (a, b) = committed_pair(&mut w).await;
    let pad = "x".repeat(1024);
    let mut refused = None;
    for i in 0..400 {
        let mut rec = record(i);
        rec.properties
            .insert("pad".to_string(), Value::Str(pad.clone()));
        if let Err(e) = w.create_edge("R", a, b, &rec, false).await {
            refused = Some((i, e));
            break;
        }
    }
    match refused {
        None => fails
            .push("DMS-1: 400 x 1 KiB rewrites of one row staged about 80 MiB, no refusal".into()),
        Some((at, err)) => {
            check!(
                fails,
                matches!(err, namidb_storage::Error::Precondition(_)),
                "DMS-1: untyped refusal {err:?}"
            );
            // sum_{k<=n} k KiB > 1 MiB once n is about 45.
            check!(fails, at < 60, "DMS-1: refused late at {at}");
        }
    }
    w.discard_batch();
    // The cap is per batch: a fresh batch can add again.
    w.create_edge("R", a, b, &record(1), false).await.unwrap();
    w.commit_batch().await.unwrap();
    let got = weights(&w, a, b).await;
    check!(fails, got == vec![0, 1], "DMS-1: after discard {got:?}");

    std::env::remove_var("NAMIDB_PARALLEL_EDGES_MAX_STAGED_BYTES");
    std::env::set_var("NAMIDB_PARALLEL_EDGES_MAX_ROW_BYTES", "8192");
    let mut big = record(5);
    big.properties
        .insert("pad".to_string(), Value::Str("y".repeat(16 * 1024)));
    match w.create_edge("R", a, b, &big, false).await {
        Err(namidb_storage::Error::Precondition(_)) => {}
        other => fails.push(format!("DMS-1: 16 KiB row over an 8 KiB cap: {other:?}")),
    }
    w.discard_batch();
    std::env::remove_var("NAMIDB_PARALLEL_EDGES_MAX_ROW_BYTES");
}

#[tokio::test]
async fn parallel_edges_are_default_on_bounded_and_never_collapsed() {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let mut fails = Vec::new();
    default_adds_a_relationship(store.clone(), &mut fails).await;
    knob_off_is_the_3_5_5_replace(store.clone(), &mut fails).await;
    knob_off_never_collapses(store.clone(), &mut fails).await;
    rollback_drops_parallel_types(store.clone(), &mut fails).await;
    discard_after_seal_drops_parallel_types(store.clone(), &mut fails).await;
    rewrites_are_bounded(store, &mut fails).await;
    std::env::remove_var("NAMIDB_PARALLEL_EDGES");
    assert!(fails.is_empty(), "{fails:#?}");
}

//! 3.6 gate fixes for the on-disk format area: relationship-index sidecars
//! that cannot be paged, the checked embedded edge upsert, ordinal reuse,
//! the relationship-index DDL refuse knob and in-place restore leftovers.
//!
//! Every test takes `ENV_LOCK`: some toggle process-wide knobs. Tests that
//! create parallel relationships opt in with `NAMIDB_PARALLEL_EDGES=1`.

#![allow(clippy::await_holding_lock)] // ENV_LOCK serialises the knob-toggling tests.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard};

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::value::Value;
use namidb_storage::{EdgeWriteRecord, NamespacePaths, NodeWriteRecord, WriterSession};
use object_store::memory::InMemory;
use object_store::path::Path;
use object_store::{ObjectStore, ObjectStoreExt, PutPayload};

static ENV_LOCK: Mutex<()> = Mutex::new(());

fn env_lock() -> MutexGuard<'static, ()> {
    ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn parallel_on() -> MutexGuard<'static, ()> {
    let guard = env_lock();
    std::env::set_var("NAMIDB_PARALLEL_EDGES", "1");
    guard
}

fn paths(name: &str) -> NamespacePaths {
    NamespacePaths::new("tenants", NamespaceId::new(name).unwrap())
}

fn record(props: &[(&str, Value)]) -> EdgeWriteRecord {
    EdgeWriteRecord {
        properties: props
            .iter()
            .map(|(k, v)| (k.to_string(), v.clone()))
            .collect::<BTreeMap<_, _>>(),
        schema_version: 1,
    }
}

async fn open(store: Arc<dyn ObjectStore>, name: &str) -> WriterSession {
    WriterSession::open(store, paths(name)).await.unwrap()
}

async fn pair(writer: &mut WriterSession) -> (NodeId, NodeId) {
    let (a, b) = (NodeId::new(), NodeId::new());
    for id in [a, b] {
        writer
            .upsert_node("A", id, &NodeWriteRecord::default())
            .unwrap();
    }
    (a, b)
}

fn stamp(w: &WriterSession) -> u32 {
    w.snapshot()
        .manifest()
        .manifest
        .storage_format
        .as_ref()
        .map_or(2, |f| f.min_reader_version)
}

async fn flush_and_compact(w: &mut WriterSession) {
    let schema = w.snapshot().manifest().manifest.schema.clone();
    w.flush(schema.clone()).await.unwrap();
    w.compact_l0(&schema).await.unwrap();
}

/// FMT-1: a relationship value too wide to page must not leave the forward
/// SST without a descriptor (compaction would rewrite the bucket forever),
/// and a value over the 64 KiB scratch-key limit must not fail the flush.
#[tokio::test]
async fn wide_relationship_index_values_neither_loop_nor_wedge_flush() {
    let _g = env_lock();
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let mut w = open(store.clone(), "rvfmt-rix-wide").await;
    w.create_relationship_index_named(None, "R", "note", false)
        .await
        .unwrap();
    let (a, b) = pair(&mut w).await;
    let (e, f) = pair(&mut w).await;
    w.create_edge(
        "R",
        a,
        b,
        &record(&[("note", Value::Str("x".repeat(5_000)))]),
        true,
    )
    .await
    .unwrap();
    w.create_edge(
        "R",
        e,
        f,
        &record(&[("note", Value::Str("short".into()))]),
        true,
    )
    .await
    .unwrap();
    w.commit_batch().await.unwrap();
    flush_and_compact(&mut w).await;
    let manifest = w.snapshot().manifest().manifest.clone();
    assert!(
        !namidb_storage::compaction_due(&manifest),
        "a declined sidecar must not keep compaction due"
    );
    assert_eq!(
        namidb_storage::rel_index::population(&manifest, "R", "note"),
        1.0
    );
    // The incomplete sidecar must not answer: the lookup declines to a scan
    // instead of missing the wide relationships.
    let wide = namidb_storage::rel_index::equality_range(&Value::Str("x".repeat(5_000))).unwrap();
    assert!(w
        .snapshot()
        .relationship_index_candidates("R", "note", &[wide])
        .await
        .unwrap()
        .is_none());
    // A further compaction pass has nothing to do.
    let schema = manifest.schema.clone();
    let before = w.snapshot().manifest().manifest.ssts.len();
    w.compact_l0(&schema).await.unwrap();
    assert_eq!(w.snapshot().manifest().manifest.ssts.len(), before);
    assert_eq!(w.snapshot().count_edge_type("R").await.unwrap(), 2);

    // A store whose values all fit still serves lookups from the sidecar.
    let mut w2 = open(store.clone(), "rvfmt-rix-narrow").await;
    w2.create_relationship_index_named(None, "R", "note", false)
        .await
        .unwrap();
    let (a, b) = pair(&mut w2).await;
    w2.create_edge(
        "R",
        a,
        b,
        &record(&[("note", Value::Str("short".into()))]),
        true,
    )
    .await
    .unwrap();
    w2.commit_batch().await.unwrap();
    flush_and_compact(&mut w2).await;
    let short = namidb_storage::rel_index::equality_range(&Value::Str("short".into())).unwrap();
    let hits = w2
        .snapshot()
        .relationship_index_candidates("R", "note", &[short])
        .await
        .unwrap()
        .expect("a complete sidecar answers");
    assert_eq!(hits, vec![(a, b)]);
}

/// FMT-1 variant: a value over the 64 KiB scratch-key limit used to fail
/// every flush of its memtable.
#[tokio::test]
async fn relationship_index_value_over_64k_does_not_fail_flush() {
    let _g = env_lock();
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let mut w = open(store.clone(), "rvfmt-rix-huge").await;
    w.create_relationship_index_named(None, "R", "note", false)
        .await
        .unwrap();
    let (a, b) = pair(&mut w).await;
    w.create_edge(
        "R",
        a,
        b,
        &record(&[("note", Value::Str("y".repeat(70_000)))]),
        true,
    )
    .await
    .unwrap();
    w.commit_batch().await.unwrap();
    flush_and_compact(&mut w).await;
    let manifest = w.snapshot().manifest().manifest.clone();
    assert!(!namidb_storage::compaction_due(&manifest));
    assert_eq!(w.snapshot().count_edge_type("R").await.unwrap(), 1);
}

/// FMT-4: the checked upsert (embedded Python) rejects the reserved name
/// and keeps the other relationships of a parallel pair.
#[tokio::test]
async fn checked_upsert_keeps_parallel_relationships() {
    let _g = parallel_on();
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let mut w = open(store.clone(), "rvfmt-checked-upsert").await;
    let (a, b) = pair(&mut w).await;
    for i in 1..4 {
        w.create_edge("R", a, b, &record(&[("w", Value::I64(i))]), false)
            .await
            .unwrap();
    }
    w.commit_batch().await.unwrap();
    // Checked upsert: reserved name refused, parallel row kept.
    let mut bad = record(&[("w", Value::I64(1))]);
    bad.properties
        .insert("__namidb_parallel".into(), Value::Map(BTreeMap::new()));
    assert!(w.upsert_edge_checked("T", a, b, &bad).await.is_err());
    w.upsert_edge_checked("R", a, b, &record(&[("w", Value::I64(100))]))
        .await
        .unwrap();
    w.commit_batch().await.unwrap();
    let mut weights: Vec<i64> = w
        .snapshot()
        .scan_edge_type("R")
        .await
        .unwrap()
        .into_iter()
        .map(|e| match e.properties["w"] {
            Value::I64(v) => v,
            ref other => panic!("{other:?}"),
        })
        .collect();
    weights.sort_unstable();
    assert_eq!(weights, vec![2, 3, 100]);
}

/// FMT-6: once a pair went parallel its ordinals are never handed out again,
/// even after every extra relationship was deleted.
#[tokio::test]
async fn ordinals_are_not_reused_after_the_extras_are_deleted() {
    let _g = parallel_on();
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let mut w = open(store.clone(), "rvfmt-ordinal").await;
    let (a, b) = pair(&mut w).await;
    w.create_edge("R", a, b, &record(&[]), false).await.unwrap();
    let (_, one) = w.create_edge("R", a, b, &record(&[]), false).await.unwrap();
    assert_eq!(one, 1);
    w.commit_batch().await.unwrap();
    assert!(w.delete_edge_instance("R", a, b, 1).await.unwrap());
    w.commit_batch().await.unwrap();
    assert_eq!(w.snapshot().count_edge_type("R").await.unwrap(), 1);
    let (_, next) = w.create_edge("R", a, b, &record(&[]), false).await.unwrap();
    assert_eq!(next, 2);
}

/// FMT-3: `NAMIDB_REL_INDEX_DDL=0` refuses relationship-index DDL, so an
/// operator can keep namespaces readable by 3.5.5.
#[tokio::test]
async fn relationship_index_ddl_can_be_refused() {
    let _g = env_lock();
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let mut w = open(store.clone(), "rvfmt-rix-ddl").await;
    std::env::set_var("NAMIDB_REL_INDEX_DDL", "0");
    let refused = w
        .create_relationship_index_named(None, "R", "w", true)
        .await;
    std::env::remove_var("NAMIDB_REL_INDEX_DDL");
    assert!(refused.is_err());
    assert_eq!(stamp(&w), 2);
    assert!(w
        .snapshot()
        .manifest()
        .manifest
        .relationship_indexes
        .is_empty());
    w.create_relationship_index_named(None, "R", "w", true)
        .await
        .unwrap();
    assert_eq!(stamp(&w), 3);
}

/// FMT-8: an in-place restore removes the old lineage's resumable build
/// objects and their leases.
#[tokio::test]
async fn overwrite_restore_drops_build_checkpoints() {
    let _g = env_lock();
    let src_store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let dst_store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    {
        let mut w = open(src_store.clone(), "rvfmt-restore-src").await;
        w.upsert_node("A", NodeId::new(), &NodeWriteRecord::default())
            .unwrap();
        w.commit_batch().await.unwrap();
    }
    {
        let mut w = open(dst_store.clone(), "rvfmt-restore-dst").await;
        w.upsert_node("A", NodeId::new(), &NodeWriteRecord::default())
            .unwrap();
        w.commit_batch().await.unwrap();
    }
    let dst = paths("rvfmt-restore-dst");
    let chunk = dst.build_chunk("job1", "x.run");
    let ckpt = dst.build_checkpoint("job1", 3);
    let lease = dst.build_pin_object("job1");
    let other_pin = dst.pin_object("reader-1");
    for p in [&chunk, &ckpt, &lease, &other_pin] {
        dst_store
            .put(p, PutPayload::from_static(b"{}"))
            .await
            .unwrap();
    }
    namidb_storage::copy_namespace_snapshot(
        src_store,
        paths("rvfmt-restore-src"),
        dst_store.clone(),
        dst.clone(),
        None,
        true,
        false,
    )
    .await
    .unwrap();
    let gone = |p: Path| {
        let store = dst_store.clone();
        async move { store.head(&p).await.is_err() }
    };
    assert!(gone(chunk).await);
    assert!(gone(ckpt).await);
    assert!(gone(lease).await);
    assert!(
        !gone(other_pin).await,
        "non-build pins are not ours to drop"
    );
}

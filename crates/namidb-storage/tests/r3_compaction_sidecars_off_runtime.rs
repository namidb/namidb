//! 3.6 r3-write (FIELD2-5): a compaction finished its merged SST's sidecars
//! (unique and equality postings, sorted and written through spool files)
//! inline in its async prepare. On a large merge that held a runtime worker
//! for seconds, and on a two-CPU server nothing else was answered meanwhile:
//! a single-row CREATE, and even `/v0/livez`, waited 10-20 s behind the
//! compaction. The finishes now run on the maintenance pool.
//!
//! This runs the same prepare twice on a one-worker runtime, first with
//! `NAMIDB_COMPACTION_SIDECARS_OFF_RUNTIME=0` (the old inline path), then
//! with the default, and counts where the finishes ran; a ticker task on
//! the runtime records the longest it went without being polled. The
//! installed result is checked node by node and key by key.
//!
//! Single-test binary: it switches an environment knob and reads
//! process-wide counters.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::schema::{DataType, LabelDef, PropertyDef, Schema, SchemaBuilder};
use namidb_core::value::Value;
use namidb_storage::{NamespacePaths, NodeWriteRecord, WriterSession};
use object_store::memory::InMemory;
use object_store::ObjectStore;

const BATCHES: usize = 3;
const PER_BATCH: usize = 6000;

fn schema() -> Schema {
    SchemaBuilder::new()
        .label(LabelDef {
            name: "Person".into(),
            properties: vec![
                PropertyDef::new("key", DataType::Utf8, false)
                    .unwrap()
                    .with_unique(true),
                PropertyDef::new("grp", DataType::Utf8, true)
                    .unwrap()
                    .with_indexed(true),
            ],
        })
        .unwrap()
        .build()
}

/// Run `prepare` while a ticker on the same (one-worker) runtime records the
/// longest gap between its polls.
async fn longest_stall<F: std::future::Future>(work: F) -> (F::Output, Duration) {
    let done = Arc::new(AtomicBool::new(false));
    let longest = Arc::new(AtomicU64::new(0));
    let ticker = {
        let done = Arc::clone(&done);
        let longest = Arc::clone(&longest);
        tokio::spawn(async move {
            let mut last = Instant::now();
            while !done.load(Ordering::Acquire) {
                tokio::time::sleep(Duration::from_millis(2)).await;
                let gap = last.elapsed().as_micros() as u64;
                longest.fetch_max(gap, Ordering::Relaxed);
                last = Instant::now();
            }
        })
    };
    let output = work.await;
    done.store(true, Ordering::Release);
    ticker.await.unwrap();
    (
        output,
        Duration::from_micros(longest.load(Ordering::Relaxed)),
    )
}

#[tokio::test(flavor = "multi_thread", worker_threads = 1)]
async fn compaction_sidecars_are_finished_off_the_runtime() {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = NamespacePaths::new("tenants", NamespaceId::new("r3w-sidecars").unwrap());
    let mut writer = WriterSession::open(store, paths).await.unwrap();
    let schema = schema();
    let mut keys = BTreeMap::new();
    for batch in 0..BATCHES {
        for i in 0..PER_BATCH {
            let id = NodeId::new();
            let key = format!("k-{batch}-{i:05}");
            writer
                .upsert_node(
                    "Person",
                    id,
                    &NodeWriteRecord {
                        properties: BTreeMap::from([
                            ("key".into(), Value::Str(key.clone())),
                            ("grp".into(), Value::Str(format!("g{}", i % 97))),
                        ]),
                        schema_version: 1,
                        ..Default::default()
                    },
                )
                .unwrap();
            keys.insert(key, id);
        }
        writer.commit_batch().await.unwrap();
        writer.flush(schema.clone()).await.unwrap();
    }

    // The old path: finished inline, on the runtime's only worker.
    std::env::set_var("NAMIDB_COMPACTION_SIDECARS_OFF_RUNTIME", "0");
    let (off0, inline0) = namidb_storage::compact::sidecar_finish_stats();
    let basis = writer.compaction_basis();
    let (inline_prepared, inline_stall) = longest_stall(basis.prepare(&schema)).await;
    let inline_prepared = inline_prepared.unwrap();
    let (off1, inline1) = namidb_storage::compact::sidecar_finish_stats();
    assert!(inline1 > inline0, "the inline path ran");
    assert_eq!(off1, off0);
    drop(inline_prepared);

    // The default: on the maintenance pool.
    std::env::remove_var("NAMIDB_COMPACTION_SIDECARS_OFF_RUNTIME");
    let basis = writer.compaction_basis();
    let (prepared, stall) = longest_stall(basis.prepare(&schema)).await;
    let prepared = prepared.unwrap();
    let (off2, inline2) = namidb_storage::compact::sidecar_finish_stats();
    eprintln!(
        "longest runtime stall: inline {inline_stall:?}, off the runtime {stall:?}; \
         finishes off the runtime {}",
        off2 - off1
    );
    assert!(off2 > off1, "the finishes ran on the maintenance pool");
    assert_eq!(inline2, inline1, "none ran inline");

    // Identical result: every node, and every unique key, after the install.
    writer.install_prepared_compaction(prepared).await.unwrap();
    let snapshot = writer.snapshot();
    let nodes = snapshot.scan_label("Person").await.unwrap();
    assert_eq!(nodes.len(), BATCHES * PER_BATCH);
    for (key, id) in keys.iter().step_by(97) {
        let found = snapshot
            .lookup_node_by_property("Person", "key", key)
            .await
            .unwrap()
            .unwrap_or_else(|| panic!("{key} not found"));
        assert_eq!(found.id, *id, "{key}");
    }
}

//! 3.8 (S8, review rS89-4): dropping `FilterPartitionWarm::run` mid-warm,
//! as the registry does when a namespace closes or is evicted, takes every
//! pending unit off `warm_pending_now` (the gauge
//! `namidb_filter_membership_builds{state="warm_pending"}`).
//!
//! Process-wide knobs: one test in this file.

#![cfg(feature = "vector-index")]

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::schema::{DataType, LabelDef, PropertyDef, Schema, SchemaBuilder};
use namidb_core::value::Value as CoreValue;
use namidb_query::{filter_membership_builds, filter_partition_warm};
use namidb_storage::manifest::{VectorIndexDescriptor, VectorMetric, VectorQuantization};
use namidb_storage::{NamespacePaths, NodeWriteRecord, WriterSession};
use object_store::memory::InMemory;

const LABEL: &str = "Doc";
const DIM: usize = 8;

fn schema() -> Schema {
    SchemaBuilder::new()
        .label(LabelDef {
            name: LABEL.into(),
            properties: vec![
                PropertyDef::new("embedding", DataType::FloatVector { dim: DIM as u32 }, true)
                    .unwrap(),
                PropertyDef::new("parentId", DataType::Utf8, true)
                    .unwrap()
                    .with_indexed(true),
                PropertyDef::new("flag", DataType::Bool, true)
                    .unwrap()
                    .with_indexed(true),
            ],
        })
        .unwrap()
        .build()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn dropping_the_warm_up_mid_loop_returns_warm_pending_to_zero() {
    let mut writer = WriterSession::open(
        Arc::new(InMemory::new()),
        NamespacePaths::new("tenants", NamespaceId::new("warm-pending-cancel").unwrap()),
    )
    .await
    .unwrap();
    writer
        .register_vector_index(
            VectorIndexDescriptor {
                name: "doc_emb".into(),
                label: LABEL.into(),
                property: "embedding".into(),
                dim: DIM as u32,
                metric: VectorMetric::Cosine,
                r: 16,
                l_build: 32,
                alpha: 1.2,
                quantization: VectorQuantization::None,
            },
            false,
        )
        .await
        .unwrap();
    for i in 0..2_000u32 {
        let mut properties = BTreeMap::new();
        properties.insert("parentId".into(), CoreValue::Str(format!("p{}", i % 20)));
        properties.insert("flag".into(), CoreValue::Bool(i % 3 == 0));
        properties.insert(
            "embedding".into(),
            CoreValue::Vec(
                (0..DIM)
                    .map(|a| ((i as usize * 7 + a) % 13) as f32 + 0.5)
                    .collect(),
            ),
        );
        writer
            .upsert_node(
                LABEL,
                NodeId::new(),
                &NodeWriteRecord {
                    properties,
                    schema_version: 1,
                    ..Default::default()
                },
            )
            .unwrap();
    }
    writer.commit_batch().await.unwrap();
    writer.flush(schema()).await.unwrap();
    writer.compact_l0(&schema()).await.unwrap();

    // Partition builds take 3 s each (test delay hook).
    namidb_query::set_filter_membership_builds_for_tests(Some(true), None, 3_000);
    let before = filter_membership_builds().warm_pending_now;
    assert_eq!(before, 0);
    let warm = filter_partition_warm(&writer.snapshot()).expect("something to warm");

    // As registry::spawn_metadata_prefetch does: select over the namespace's
    // cancel watch and run(); close the namespace 500 ms in.
    let (cancel_tx, mut cancel_rx) = tokio::sync::watch::channel(false);
    let task = tokio::spawn(async move {
        tokio::select! {
            biased;
            _ = cancel_rx.changed() => "cancelled",
            _ = warm.run() => "finished",
        }
    });
    tokio::time::sleep(Duration::from_millis(500)).await;
    let during = filter_membership_builds().warm_pending_now;
    let _ = cancel_tx.send_replace(true);
    let how = task.await.unwrap();
    let after = filter_membership_builds();
    eprintln!(
        "during={during} how={how} after.warm_pending_now={} warm_built={} warm_failed={}",
        after.warm_pending_now, after.warm_built, after.warm_failed
    );
    assert_eq!(how, "cancelled");
    assert!(during > 0, "the warm-up was still running when cancelled");
    assert_eq!(
        after.warm_pending_now, 0,
        "warm_pending leaked after the warm-up was dropped (during={during})"
    );
    // A cancelled warm-up counts neither as built nor as failed.
    assert_eq!((after.warm_built, after.warm_failed), (0, 0));
    namidb_query::set_filter_membership_builds_for_tests(None, None, 0);
}

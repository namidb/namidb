//! 3.8 (W8, review rW89-2): a read replica's open-time count reconciliation
//! runs under a memory account of its own.
//!
//! The reconciliation keeps every node's id and labels while it runs. It
//! used to run on a detached task with no memory account in scope, so
//! nothing charged or stopped it. Now, with a byte budget too small for the
//! namespace, it stops, records the `count_seeds` phase as skipped, and
//! installs no count; with room it counts exactly, as before.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use object_store::memory::InMemory;
use object_store::ObjectStore;

use namidb_core::schema::{DataType, LabelDef, PropertyDef, SchemaBuilder};
use namidb_core::{NamespaceId, NodeId, Value};
use namidb_storage::follower::{Follower, FollowerOptions};
use namidb_storage::warm_status::{
    warm_count_seeds, CountSeedBudget, PhaseState, WarmStatus, PHASE_COUNT_SEEDS,
};
use namidb_storage::{NamespacePaths, NodeWriteRecord, WriterSession};

const PER_FLUSH: usize = 4_000;

fn node(k: usize) -> NodeWriteRecord {
    let mut properties = BTreeMap::new();
    properties.insert("k".to_string(), Value::I64(k as i64));
    NodeWriteRecord {
        properties,
        schema_version: 0,
        labels: vec![],
    }
}

fn budget(max_reconcile_bytes: u64) -> CountSeedBudget {
    CountSeedBudget {
        max_rows: 50_000_000,
        max_bytes: 8 << 30,
        max_wait: Duration::from_secs(20),
        max_reconcile_rows: 5_000_000,
        max_reconcile_bytes,
    }
}

async fn count_phase(follower: &Follower, budget: CountSeedBudget) -> (PhaseState, Option<String>) {
    let status = WarmStatus::started(Duration::from_secs(60));
    let cell = follower.snapshot_cell();
    warm_count_seeds(move || Some(cell.load()), &status, budget).await;
    // The reconciliation records the phase from its own task.
    for _ in 0..2_000 {
        let report = status.report();
        let phase = report
            .phases
            .iter()
            .find(|phase| phase.name == PHASE_COUNT_SEEDS)
            .unwrap()
            .clone();
        if !matches!(phase.state, PhaseState::Pending | PhaseState::Running) {
            return (phase.state, phase.reason);
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    panic!("the count phase never ended");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_replica_reconciliation_stops_at_its_memory_account() {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = NamespacePaths::new("tenants", NamespaceId::new("reconcile-memory").unwrap());
    let schema = || {
        SchemaBuilder::new()
            .label(LabelDef {
                name: "Doc".into(),
                properties: vec![PropertyDef::new("k", DataType::Int64, true).unwrap()],
            })
            .unwrap()
            .build()
    };
    {
        // Two overlapping flushes: the manifest cannot count the label.
        let mut writer = WriterSession::open(Arc::clone(&store), paths.clone())
            .await
            .unwrap();
        let first = NodeId::new();
        for k in 0..PER_FLUSH {
            let id = if k == 0 { first } else { NodeId::new() };
            writer
                .upsert_node_with_labels(["Doc".to_string()], id, &node(k))
                .unwrap();
        }
        writer.commit_batch().await.unwrap();
        writer.flush(schema()).await.unwrap();
        writer
            .upsert_node_with_labels(["Doc".to_string()], first, &node(1_000_000))
            .unwrap();
        for k in PER_FLUSH..2 * PER_FLUSH {
            writer
                .upsert_node_with_labels(["Doc".to_string()], NodeId::new(), &node(k))
                .unwrap();
        }
        writer.commit_batch().await.unwrap();
        writer.flush(schema()).await.unwrap();
    }
    let options = FollowerOptions {
        read_caches: true,
        ..FollowerOptions::default()
    };
    let follower = Follower::open(Arc::clone(&store), paths.clone(), options.clone())
        .await
        .unwrap();
    assert_eq!(
        follower.snapshot().borrow().cached_node_count(Some("Doc")),
        None,
        "nothing can count the label before the reconciliation"
    );

    // 1. A byte budget far below the rows it keeps: it stops, the phase is
    //    skipped with the reason, and no count is installed.
    let (state, reason) = count_phase(&follower, budget(64 << 10)).await;
    assert_eq!(state, PhaseState::Skipped, "{reason:?}");
    assert!(
        reason
            .as_deref()
            .is_some_and(|reason| reason.contains("NAMIDB_WARM_COUNT_RECONCILE_MAX_BYTES")),
        "{reason:?}"
    );
    assert_eq!(
        follower.snapshot().borrow().cached_node_count(Some("Doc")),
        None,
        "a stopped reconciliation installs nothing"
    );

    // 2. With room it counts exactly, as before.
    let (state, reason) = count_phase(&follower, budget(512 << 20)).await;
    assert_eq!(state, PhaseState::Done, "{reason:?}");
    assert_eq!(
        follower.snapshot().borrow().cached_node_count(Some("Doc")),
        Some(2 * PER_FLUSH as u64)
    );
}

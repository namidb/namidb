//! Endpoint existence proofs on a wide schema.
//!
//! `Snapshot::try_batch_nodes_exist` proves that ids name live nodes from
//! the `(LabelId, NodeId)` sidecar, ORing across the labels each node SST
//! holds. 3.5.4 declined the proof outright (and so hydrated every endpoint)
//! once one SST held more than 8 labels. The proof now probes labels by
//! population and drops each id at its first posting, and only a very wide
//! schema whose big labels leave many ids unproved settles the rest with
//! one batched point read. The answer must equal hydration in every case:
//! ids from the rarest label, a tombstoned id, absent ids, duplicates.
//! (An id outside every SST's key range still declines the proof, as it
//! did in 3.5.4: absent ids here fall inside the range.)
//!
//! One test function: the 3.5.4 cap override is process-wide.

use std::collections::BTreeMap;
use std::sync::Arc;

use object_store::memory::InMemory;
use object_store::ObjectStore;
use uuid::Uuid;

use namidb_core::{NamespaceId, NodeId, Schema, Value};
use namidb_storage::cache::SstCache;
use namidb_storage::read::{existence_proof_counters, set_existence_probe_max_labels_for_tests};
use namidb_storage::{NamespacePaths, NodeWriteRecord, WriterSession};

fn store() -> Arc<dyn ObjectStore> {
    Arc::new(InMemory::new())
}

fn paths(ns: &str) -> NamespacePaths {
    NamespacePaths::new("tenants", NamespaceId::new(ns).unwrap())
}

fn nid(n: u32) -> NodeId {
    let mut bytes = [0u8; 16];
    bytes[12..].copy_from_slice(&n.to_be_bytes());
    NodeId::from_uuid(Uuid::from_bytes(bytes))
}

fn rec(n: u32) -> NodeWriteRecord {
    let mut props = BTreeMap::new();
    props.insert("n".to_string(), Value::I64(n as i64));
    NodeWriteRecord {
        properties: props,
        schema_version: 0,
        ..Default::default()
    }
}

/// `label_count` labels `L0..`, label `Li` holding `population(i)` nodes;
/// one node is tombstoned before the flush. Returns the session and the
/// ids written per label.
async fn wide_store(
    ns: &str,
    label_count: u32,
    population: impl Fn(u32) -> u32,
) -> (WriterSession, Vec<Vec<NodeId>>) {
    let mut s = WriterSession::open(store(), paths(ns)).await.unwrap();
    let mut next = 1u32;
    let mut by_label = Vec::new();
    for label in 0..label_count {
        let mut ids = Vec::new();
        for _ in 0..population(label) {
            // Even ids only: odd ids inside the key range are absent.
            let id = nid(next * 2);
            s.upsert_node_with_labels(vec![format!("L{label}")], id, &rec(next))
                .unwrap();
            ids.push(id);
            next += 1;
        }
        by_label.push(ids);
    }
    s.commit_batch().await.unwrap();
    // A tombstone of a node of the most populated label.
    s.tombstone_node("L0", by_label[0][3]).unwrap();
    s.commit_batch().await.unwrap();
    s.flush(Schema::empty()).await.unwrap();
    (s, by_label)
}

async fn hydrated(s: &WriterSession, ids: &[NodeId]) -> Vec<bool> {
    s.snapshot()
        .batch_lookup_nodes("", ids)
        .await
        .unwrap()
        .into_iter()
        .map(|view| view.is_some())
        .collect()
}

#[tokio::test]
async fn wide_schema_existence_matches_hydration_without_fallback() {
    set_existence_probe_max_labels_for_tests(None);

    // 12 labels, populations 400, 200, ... down to a handful.
    let (s, by_label) = wide_store("exist-wide-12", 12, |i| (400 >> i.min(7)).max(3)).await;
    let rarest = by_label.last().unwrap().clone();
    let mut probe: Vec<NodeId> = Vec::new();
    probe.extend(rarest.iter().copied());
    probe.push(by_label[0][3]); // tombstoned
    probe.push(nid(7)); // never written, inside the key range
    probe.push(nid(1_001)); // never written, inside the key range
    probe.extend(by_label[5].iter().copied().take(4));
    probe.push(rarest[0]); // duplicate
    probe.extend(by_label[0].iter().copied().take(10));

    let cache = SstCache::new(8 * 1024 * 1024);
    let snap = s.snapshot().with_cache(cache.clone());
    assert!(
        snap.metadata_node_count(None).is_some(),
        "one flushed node SST and no memtable nodes: the disjoint layout"
    );
    let (wide_before, _) = existence_proof_counters();
    let proved = snap
        .try_batch_nodes_exist(&probe)
        .await
        .unwrap()
        .expect("a 12-label schema is answered, not declined");
    assert_eq!(proved, hydrated(&s, &probe).await);
    assert_eq!(cache.label_membership_fallbacks(), 0);
    let (wide_after, _) = existence_proof_counters();
    assert!(wide_after > wide_before, "the wide-schema route is counted");
    // Absent/tombstoned ids are false, every written live id is true.
    assert!(!proved[rarest.len()]);
    assert!(!proved[rarest.len() + 1]);
    assert!(!proved[rarest.len() + 2]);
    assert!(proved[..rarest.len()].iter().all(|live| *live));

    // The 3.5.4 hard cap of 8 labels declines the same proof.
    set_existence_probe_max_labels_for_tests(Some(8));
    let declined = snap.try_batch_nodes_exist(&probe).await.unwrap();
    set_existence_probe_max_labels_for_tests(None);
    assert_eq!(
        declined, None,
        "the escape hatch restores the 3.5.4 decline"
    );

    // A very wide schema (70 labels, all small) whose first labels leave
    // most ids unproved: the remainder is settled by one point read, and
    // the answer is still exactly hydration's.
    let (s, by_label) = wide_store("exist-wide-70", 70, |i| if i == 0 { 40 } else { 6 }).await;
    let mut probe: Vec<NodeId> = by_label
        .iter()
        .skip(30)
        .flat_map(|ids| ids.iter().copied().take(2))
        .collect();
    probe.push(by_label[0][3]); // tombstoned
    probe.push(nid(801)); // absent, inside the key range
    let cache = SstCache::new(8 * 1024 * 1024);
    let snap = s.snapshot().with_cache(cache.clone());
    let (_, points_before) = existence_proof_counters();
    let proved = snap
        .try_batch_nodes_exist(&probe)
        .await
        .unwrap()
        .expect("a 70-label schema is answered");
    assert_eq!(proved, hydrated(&s, &probe).await);
    assert_eq!(cache.label_membership_fallbacks(), 0);
    let (_, points_after) = existence_proof_counters();
    assert!(
        points_after > points_before,
        "the long tail of labels went to one batched point read"
    );
    assert!(proved[..probe.len() - 2].iter().all(|live| *live));
    assert!(!proved[probe.len() - 2] && !proved[probe.len() - 1]);
}

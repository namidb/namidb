//! 3.7: the CSR adjacency route that is on by default, against the paged SST
//! route and against an in-memory model of the graph.
//!
//! The CSR is keyed by the edge SST set of an `(edge type, direction)`, not by
//! the manifest version, and memtable edges and tombstones are overlaid at
//! read time. A random sequence of edge upserts, deletes, commits, flushes and
//! L0 compactions must therefore leave every topology read identical on both
//! routes and equal to the model, whether the CSR in use was built in full,
//! incrementally from a resident subset, or in the background.

use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::Duration;

use object_store::memory::InMemory;
use object_store::ObjectStore;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use uuid::Uuid;

use namidb_core::{
    DataType, EdgeTypeDef, LabelDef, NamespaceId, NodeId, PropertyDef, Schema, SchemaBuilder,
};
use namidb_storage::{
    AdjacencyCache, EdgeDirection, EdgeWriteRecord, NamespacePaths, SessionCaches, Snapshot,
    WriterSession,
};

const EDGE_TYPES: [&str; 2] = ["LINKS", "TAGS"];

fn schema() -> Schema {
    let mut builder = SchemaBuilder::new()
        .label(LabelDef {
            name: "Item".into(),
            properties: vec![PropertyDef::new("name", DataType::Utf8, true).unwrap()],
        })
        .unwrap();
    for et in EDGE_TYPES {
        builder = builder
            .edge_type(EdgeTypeDef {
                name: et.into(),
                src_label: "Item".into(),
                dst_label: "Item".into(),
                properties: vec![],
            })
            .unwrap();
    }
    builder.build()
}

fn node(i: usize) -> NodeId {
    let mut bytes = [0u8; 16];
    bytes[0] = (i * 7 % 251) as u8;
    bytes[1] = i as u8;
    bytes[15] = 1;
    NodeId::from_uuid(Uuid::from_bytes(bytes))
}

type Model = BTreeSet<(usize, NodeId, NodeId)>;

fn expected(model: &Model, et: usize, key: NodeId, direction: EdgeDirection) -> Vec<NodeId> {
    let mut out: Vec<NodeId> = model
        .iter()
        .filter(|(t, _, _)| *t == et)
        .filter_map(|(_, src, dst)| match direction {
            EdgeDirection::Forward => (*src == key).then_some(*dst),
            EdgeDirection::Inverse => (*dst == key).then_some(*src),
        })
        .collect();
    out.sort();
    out
}

async fn check_snapshot(snap: &Snapshot<'_>, model: &Model, nodes: &[NodeId], step: usize) {
    for (et_idx, et) in EDGE_TYPES.iter().enumerate() {
        for direction in [EdgeDirection::Forward, EdgeDirection::Inverse] {
            for &key in nodes {
                let want = expected(model, et_idx, key, direction);
                let paged = snap
                    .sorted_partners_via_sst(et, key, direction)
                    .await
                    .unwrap();
                let routed = snap.sorted_partners(et, key, direction).await.unwrap();
                let topology: Vec<NodeId> = snap
                    .edge_lookup_topology(et, key, direction)
                    .await
                    .unwrap()
                    .edges
                    .iter()
                    .map(|e| match direction {
                        EdgeDirection::Forward => e.dst,
                        EdgeDirection::Inverse => e.src,
                    })
                    .collect();
                assert_eq!(paged, want, "paged route, step {step} {et} {direction:?}");
                assert_eq!(
                    routed, want,
                    "default route, step {step} {et} {direction:?}"
                );
                assert_eq!(
                    topology, want,
                    "topology route, step {step} {et} {direction:?}"
                );
            }
        }
    }
    // The batched reads answer every key exactly like the per-key reads,
    // in any key order and with repeated keys.
    let mut batch_keys: Vec<NodeId> = nodes.iter().rev().copied().collect();
    batch_keys.extend(nodes.iter().step_by(3).copied());
    for et in EDGE_TYPES {
        for direction in [EdgeDirection::Forward, EdgeDirection::Inverse] {
            let partners = snap
                .batch_sorted_partners_via_sst(et, &batch_keys, direction)
                .await
                .unwrap();
            let views = snap
                .batch_edge_lookup_topology(et, &batch_keys, direction)
                .await
                .unwrap();
            assert_eq!(partners.len(), batch_keys.len());
            assert_eq!(views.len(), batch_keys.len());
            for ((key, partners), view) in batch_keys.iter().zip(partners).zip(views) {
                let one = snap
                    .sorted_partners_via_sst(et, *key, direction)
                    .await
                    .unwrap();
                assert_eq!(
                    partners, one,
                    "batched paged route, step {step} {et} {direction:?}"
                );
                let one = snap
                    .edge_lookup_topology(et, *key, direction)
                    .await
                    .unwrap();
                assert_eq!(
                    view.edges, one.edges,
                    "batched topology route, step {step} {et} {direction:?}"
                );
            }
        }
    }
    // The full-view API keeps its property maps on the default route: it
    // must agree with the paged route view for view.
    for et in EDGE_TYPES {
        for &key in nodes.iter().take(8) {
            let full = snap.out_edges(et, key).await.unwrap();
            let paged = snap.out_edges_via_sst(et, key).await.unwrap();
            assert_eq!(full.edges, paged.edges, "out_edges, step {step} {et}");
        }
    }
}

/// Build the CSR of every `(edge type, direction)` inline, so the default
/// route of this snapshot reads it.
async fn warm_csr(snap: &Snapshot<'_>, probe: NodeId) {
    for et in EDGE_TYPES {
        snap.out_edges_via_csr(et, probe).await.unwrap();
        snap.in_edges_via_csr(et, probe).await.unwrap();
    }
}

async fn run_random_history(seed: u64) {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = NamespacePaths::new(
        "tenants",
        NamespaceId::new(format!("csr-default-route-{seed}")).unwrap(),
    );
    let cache = Arc::new(AdjacencyCache::new(64 * 1024 * 1024));
    let caches = SessionCaches {
        sst_cache: None,
        node_cache: None,
        adjacency_cache: Some(cache.clone()),
    };
    let mut writer = WriterSession::open_with_caches(store, paths, caches)
        .await
        .unwrap();
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let nodes: Vec<NodeId> = (0..24).map(node).collect();
    let mut model = Model::new();
    let record = EdgeWriteRecord::default();

    for step in 0..240 {
        let et = rng.gen_range(0..EDGE_TYPES.len());
        let src = nodes[rng.gen_range(0..nodes.len())];
        let dst = nodes[rng.gen_range(0..nodes.len())];
        if rng.gen_bool(0.7) {
            writer
                .upsert_edge(EDGE_TYPES[et], src, dst, &record)
                .unwrap();
            model.insert((et, src, dst));
        } else {
            // Delete an existing edge when there is one, else a missing one.
            let existing: Vec<_> = model.iter().filter(|(t, _, _)| *t == et).cloned().collect();
            let (t, s, d) = if existing.is_empty() {
                (et, src, dst)
            } else {
                existing[rng.gen_range(0..existing.len())]
            };
            writer.tombstone_edge(EDGE_TYPES[t], s, d).unwrap();
            model.remove(&(t, s, d));
        }
        if step % 6 == 5 {
            writer.commit_batch().await.unwrap();
            if rng.gen_bool(0.35) {
                writer.flush(schema()).await.unwrap();
            }
            if step % 60 == 59 {
                writer.flush(schema()).await.unwrap();
                writer.compact_l0(&schema()).await.unwrap();
            }
            let snap = writer.snapshot();
            if rng.gen_bool(0.5) {
                warm_csr(&snap, nodes[0]).await;
            }
            check_snapshot(&snap, &model, &nodes, step).await;
        }
    }
    writer.commit_batch().await.unwrap();
    writer.flush(schema()).await.unwrap();
    let snap = writer.snapshot();
    warm_csr(&snap, nodes[0]).await;
    check_snapshot(&snap, &model, &nodes, usize::MAX).await;
    assert!(cache.builds() > 0, "the CSR route was exercised");
}

#[tokio::test]
async fn random_history_csr_matches_paged_and_model() {
    for seed in [1u64, 7, 42, 1234] {
        run_random_history(seed).await;
    }
}

#[tokio::test]
async fn commit_without_flush_keeps_the_csr_and_overlays_the_memtable() {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = NamespacePaths::new("tenants", NamespaceId::new("csr-commit-keeps").unwrap());
    let cache = Arc::new(AdjacencyCache::new(64 * 1024 * 1024));
    let caches = SessionCaches {
        sst_cache: None,
        node_cache: None,
        adjacency_cache: Some(cache.clone()),
    };
    let mut writer = WriterSession::open_with_caches(store, paths, caches)
        .await
        .unwrap();
    let record = EdgeWriteRecord::default();
    let (a, b, c, d) = (node(1), node(2), node(3), node(4));
    writer.upsert_edge("LINKS", a, b, &record).unwrap();
    writer.upsert_edge("LINKS", a, c, &record).unwrap();
    writer.commit_batch().await.unwrap();
    writer.flush(schema()).await.unwrap();
    {
        let snap = writer.snapshot();
        snap.out_edges_via_csr("LINKS", a).await.unwrap();
    }
    let builds = cache.builds();

    // WAL commits that leave the edge SSTs alone: same CSR, memtable overlay.
    writer.tombstone_edge("LINKS", a, b).unwrap();
    writer.upsert_edge("LINKS", a, d, &record).unwrap();
    writer.commit_batch().await.unwrap();
    let snap = writer.snapshot();
    let partners = snap
        .sorted_partners("LINKS", a, EdgeDirection::Forward)
        .await
        .unwrap();
    assert_eq!(partners, vec![c, d]);
    let inverse = snap
        .sorted_partners("LINKS", b, EdgeDirection::Inverse)
        .await
        .unwrap();
    assert!(
        inverse.is_empty(),
        "a memtable tombstone hides the CSR edge"
    );
    assert_eq!(
        cache.builds(),
        builds,
        "a commit without flush reuses the CSR"
    );
    assert!(cache.hits() > 0);
    drop(snap);

    // A flush adds an SST: the next CSR merges the resident one with it.
    writer.flush(schema()).await.unwrap();
    let snap = writer.snapshot();
    snap.out_edges_via_csr("LINKS", a).await.unwrap();
    assert_eq!(cache.incremental_builds(), 1);
    assert_eq!(
        snap.sorted_partners("LINKS", a, EdgeDirection::Forward)
            .await
            .unwrap(),
        vec![c, d]
    );
    assert_eq!(cache.namespace_entries("tenants/csr-commit-keeps"), 1);
}

#[tokio::test]
async fn default_route_builds_in_the_background_and_serves_paged_meanwhile() {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = NamespacePaths::new("tenants", NamespaceId::new("csr-background").unwrap());
    let cache = Arc::new(AdjacencyCache::new(64 * 1024 * 1024));
    let caches = SessionCaches {
        sst_cache: None,
        node_cache: None,
        adjacency_cache: Some(cache.clone()),
    };
    let mut writer = WriterSession::open_with_caches(store, paths, caches)
        .await
        .unwrap();
    let record = EdgeWriteRecord::default();
    let nodes: Vec<NodeId> = (0..100).map(node).collect();
    let mut model = Model::new();
    for (i, &src) in nodes.iter().enumerate() {
        for step in [1usize, 3, 7] {
            let dst = nodes[(i + step) % nodes.len()];
            writer.upsert_edge("LINKS", src, dst, &record).unwrap();
            model.insert((0, src, dst));
        }
    }
    writer.commit_batch().await.unwrap();
    writer.flush(schema()).await.unwrap();

    {
        // One snapshot that expands many nodes asks for a build and keeps
        // answering from the paged path.
        let snap = writer.snapshot();
        for &key in &nodes {
            assert_eq!(
                snap.sorted_partners("LINKS", key, EdgeDirection::Forward)
                    .await
                    .unwrap(),
                expected(&model, 0, key, EdgeDirection::Forward)
            );
        }
    }
    assert_eq!(cache.background_builds(), 1);
    for _ in 0..200 {
        if cache.entries() > 0 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(cache.entries(), 1, "the background build landed");
    let hits = cache.hits();
    let snap = writer.snapshot();
    for &key in &nodes {
        assert_eq!(
            snap.sorted_partners("LINKS", key, EdgeDirection::Forward)
                .await
                .unwrap(),
            expected(&model, 0, key, EdgeDirection::Forward)
        );
    }
    assert_eq!(
        cache.hits(),
        hits + 1,
        "one shared-cache probe per snapshot and type"
    );
}

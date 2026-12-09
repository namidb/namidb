//! 3.7: CSR partner lists read straight from the slice (no per-partner
//! reconcile) when nothing is buffered for the key, and the id-only batched
//! read [`Snapshot::batch_neighbour_ids`].
//!
//! Differential: on random graphs written over several flushes (upserts,
//! deletions, re-inserts, a CSR built incrementally from a resident subset),
//! with an unflushed memtable and a staged overlay on top, every topology
//! read with the fast path on equals the same read with it off
//! (`NAMIDB_CSR_FAST_PARTNERS=0`, here the per-thread test override), and
//! the partner ids equal the files' partner lists.

use std::sync::Arc;

use object_store::memory::InMemory;
use object_store::ObjectStore;
use uuid::Uuid;

use namidb_core::{
    DataType, EdgeTypeDef, LabelDef, NamespaceId, NodeId, PropertyDef, SchemaBuilder,
};
use namidb_storage::{
    csr_fast_partner_reads_on_this_thread, flush, set_csr_fast_partners_for_tests, AdjacencyCache,
    EdgeDirection, EdgeView, EdgeWriteRecord, ManifestStore, MemKey, MemOp, Memtable,
    NamespacePaths, Snapshot, WriterFence,
};

fn person_label() -> LabelDef {
    LabelDef {
        name: "Person".into(),
        properties: vec![PropertyDef::new("name", DataType::Utf8, true).unwrap()],
    }
}

fn edge_type(name: &str) -> EdgeTypeDef {
    EdgeTypeDef {
        name: name.into(),
        src_label: "Person".into(),
        dst_label: "Person".into(),
        properties: vec![],
    }
}

fn node(i: u16) -> NodeId {
    let mut b = [0u8; 16];
    b[..2].copy_from_slice(&i.to_be_bytes());
    b[15] = 7;
    NodeId::from_uuid(Uuid::from_bytes(b))
}

fn upsert() -> MemOp {
    MemOp::Upsert(EdgeWriteRecord::default().encode().unwrap())
}

struct Rng(u64);

impl Rng {
    fn next(&mut self, bound: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % bound
    }
}

const TYPES: [&str; 2] = ["KNOWS", "LIKES"];
const NODES: u16 = 48;

/// Random relationship writes into `mt`: upserts, deletions and re-inserts
/// over a small id space, so keys collect several versions across flushes.
fn random_writes(rng: &mut Rng, mt: &mut Memtable, lsn: &mut u64, count: usize, hub: bool) {
    for _ in 0..count {
        *lsn += 1;
        let et = TYPES[rng.next(2) as usize];
        // A hub key gets many partners, the rest few.
        let src = if hub && rng.next(4) == 0 {
            node(3)
        } else {
            node(rng.next(NODES as u64) as u16)
        };
        let dst = node(rng.next(NODES as u64) as u16);
        let op = if rng.next(5) == 0 {
            MemOp::Tombstone
        } else {
            upsert()
        };
        mt.apply(
            MemKey::Edge {
                edge_type: et.into(),
                src,
                dst,
            },
            *lsn,
            op,
        );
    }
}

fn partners(views: &[EdgeView], direction: EdgeDirection) -> Vec<NodeId> {
    views
        .iter()
        .map(|v| match direction {
            EdgeDirection::Forward => v.dst,
            EdgeDirection::Inverse => v.src,
        })
        .collect()
}

/// Every topology read of `snap`, fast path on against off; returns how many
/// partner lists the fast path answered.
async fn compare_reads(snap: &Snapshot<'_>, label: &str) -> u64 {
    let mut keys: Vec<NodeId> = (0..NODES + 4).rev().map(node).collect();
    keys.extend((0..10).map(node));
    let fast_before = csr_fast_partner_reads_on_this_thread();
    for et in TYPES {
        for direction in [EdgeDirection::Forward, EdgeDirection::Inverse] {
            // Make the CSR resident (an inline build, incremental when a
            // subset of these SSTs already has one).
            set_csr_fast_partners_for_tests(Some(false));
            let mut slow_one = Vec::new();
            for key in &keys {
                let view = match direction {
                    EdgeDirection::Forward => snap.out_edges_via_csr(et, *key).await.unwrap(),
                    EdgeDirection::Inverse => snap.in_edges_via_csr(et, *key).await.unwrap(),
                };
                slow_one.push(view.edges);
            }
            let slow_batch = snap
                .batch_edge_lookup_topology(et, &keys, direction)
                .await
                .unwrap();
            let slow_ids = snap
                .batch_neighbour_ids(et, &keys, direction)
                .await
                .unwrap();
            let files = snap
                .batch_sorted_partners_via_sst(et, &keys, direction)
                .await
                .unwrap();

            set_csr_fast_partners_for_tests(Some(true));
            let fast_batch = snap
                .batch_edge_lookup_topology(et, &keys, direction)
                .await
                .unwrap();
            let fast_ids = snap
                .batch_neighbour_ids(et, &keys, direction)
                .await
                .unwrap();
            assert_eq!(fast_ids.keys(), keys.len());
            for (i, key) in keys.iter().enumerate() {
                let fast_one = match direction {
                    EdgeDirection::Forward => snap.out_edges_via_csr(et, *key).await.unwrap(),
                    EdgeDirection::Inverse => snap.in_edges_via_csr(et, *key).await.unwrap(),
                };
                let ctx = format!("{label} {et} {direction:?} key {i}");
                assert_eq!(fast_one.edges, slow_one[i], "{ctx}: one key");
                assert_eq!(fast_batch[i].edges, slow_one[i], "{ctx}: batch on");
                assert_eq!(slow_batch[i].edges, slow_one[i], "{ctx}: batch off");
                let want = partners(&slow_one[i], direction);
                assert_eq!(fast_ids.of(i), want.as_slice(), "{ctx}: ids on");
                assert_eq!(slow_ids.of(i), want.as_slice(), "{ctx}: ids off");
                assert_eq!(files[i], want, "{ctx}: files");
            }
        }
    }
    set_csr_fast_partners_for_tests(None);
    csr_fast_partner_reads_on_this_thread() - fast_before
}

#[tokio::test]
async fn fast_partner_lists_equal_the_reconcile_on_random_graphs() {
    for seed in 1..=6u64 {
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let paths = NamespacePaths::new(
            "tenants",
            NamespaceId::new(format!("csr-fast-{seed}")).unwrap(),
        );
        let ms = ManifestStore::new(store.clone(), paths.clone());
        let base = ms.bootstrap(Uuid::now_v7()).await.unwrap();
        let fence = WriterFence::new(base.manifest.epoch);
        let mut schema = SchemaBuilder::new().label(person_label()).unwrap();
        for et in TYPES {
            schema = schema.edge_type(edge_type(et)).unwrap();
        }
        let schema = schema.build();
        let cache = Arc::new(AdjacencyCache::new(64 * 1024 * 1024));
        let mut rng = Rng(0x2545_f491_4f6c_dd1d ^ seed.wrapping_mul(0x9e37_79b9));
        let mut lsn = 100u64;
        let mut committed = base;
        let mut fast_total = 0u64;
        for round in 0..4 {
            let mut mt = Memtable::new();
            random_writes(&mut rng, &mut mt, &mut lsn, 120, round % 2 == 0);
            let outcome = flush(&ms, &fence, &committed, &mt.freeze(), schema.clone())
                .await
                .unwrap();
            committed = outcome.committed;

            // Files only.
            let empty = Memtable::new();
            let empty_view = empty.snapshot_view();
            let snap = Snapshot::new(committed.clone(), &empty_view, store.clone(), paths.clone())
                .with_adjacency_cache(cache.clone());
            fast_total += compare_reads(&snap, &format!("seed {seed} round {round} files")).await;

            // An unflushed memtable on top: updates, deletions, new edges.
            let mut live = Memtable::new();
            random_writes(&mut rng, &mut live, &mut lsn, 30, false);
            let live_view = live.snapshot_view();
            let snap = Snapshot::new(committed.clone(), &live_view, store.clone(), paths.clone())
                .with_adjacency_cache(cache.clone());
            compare_reads(&snap, &format!("seed {seed} round {round} memtable")).await;

            // And a writer's staged overlay above that (higher LSNs).
            let mut staged = Memtable::new();
            random_writes(&mut rng, &mut staged, &mut lsn, 12, false);
            let snap = Snapshot::new(committed.clone(), &live_view, store.clone(), paths.clone())
                .with_adjacency_cache(cache.clone())
                .with_overlay(staged.snapshot_view());
            compare_reads(&snap, &format!("seed {seed} round {round} overlay")).await;
        }
        assert!(fast_total > 0, "seed {seed}: the fast path never ran");
        assert!(
            cache.incremental_builds() > 0,
            "seed {seed}: a CSR must have been built from a resident subset"
        );
    }
}

/// A key with anything buffered in the memtable (or the staged overlay)
/// is reconciled, in either direction; a key with nothing buffered is read
/// from the slice even while other keys of the type are buffered.
#[tokio::test]
async fn fast_path_is_not_taken_for_a_key_the_memtable_holds() {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = NamespacePaths::new("tenants", NamespaceId::new("csr-fast-guard").unwrap());
    let ms = ManifestStore::new(store.clone(), paths.clone());
    let base = ms.bootstrap(Uuid::now_v7()).await.unwrap();
    let fence = WriterFence::new(base.manifest.epoch);
    let schema = SchemaBuilder::new()
        .label(person_label())
        .unwrap()
        .edge_type(edge_type("KNOWS"))
        .unwrap()
        .build();
    let edge = |src: u16, dst: u16| MemKey::Edge {
        edge_type: "KNOWS".into(),
        src: node(src),
        dst: node(dst),
    };
    let mut mt = Memtable::new();
    for (lsn, (src, dst)) in [(1, 2), (1, 3), (1, 4), (5, 2), (5, 6)]
        .into_iter()
        .enumerate()
    {
        mt.apply(edge(src, dst), 10 + lsn as u64, upsert());
    }
    let committed = flush(&ms, &fence, &base, &mt.freeze(), schema)
        .await
        .unwrap()
        .committed;
    let cache = Arc::new(AdjacencyCache::new(16 * 1024 * 1024));

    // Buffered: a deletion of 1 -> 3 (key 1 forward, key 3 inverse).
    let mut live = Memtable::new();
    live.apply(edge(1, 3), 100, MemOp::Tombstone);
    let live_view = live.snapshot_view();
    let snap = Snapshot::new(committed.clone(), &live_view, store.clone(), paths.clone())
        .with_adjacency_cache(cache.clone());
    set_csr_fast_partners_for_tests(Some(true));

    let reads = |before: u64| csr_fast_partner_reads_on_this_thread() - before;
    let before = csr_fast_partner_reads_on_this_thread();
    let out = snap.out_edges_via_csr("KNOWS", node(1)).await.unwrap();
    assert_eq!(
        partners(&out.edges, EdgeDirection::Forward),
        vec![node(2), node(4)]
    );
    assert_eq!(reads(before), 0, "key 1 forward is buffered");

    let before = csr_fast_partner_reads_on_this_thread();
    let inn = snap.in_edges_via_csr("KNOWS", node(3)).await.unwrap();
    assert!(inn.edges.is_empty());
    assert_eq!(reads(before), 0, "key 3 inverse is buffered");

    let before = csr_fast_partner_reads_on_this_thread();
    let out = snap.out_edges_via_csr("KNOWS", node(5)).await.unwrap();
    assert_eq!(
        partners(&out.edges, EdgeDirection::Forward),
        vec![node(2), node(6)]
    );
    let inn = snap.in_edges_via_csr("KNOWS", node(2)).await.unwrap();
    assert_eq!(
        partners(&inn.edges, EdgeDirection::Inverse),
        vec![node(1), node(5)]
    );
    assert_eq!(
        reads(before),
        2,
        "keys 5 forward and 2 inverse are not buffered"
    );

    let keys = [node(1), node(5), node(9)];
    let before = csr_fast_partner_reads_on_this_thread();
    let ids = snap
        .batch_neighbour_ids("KNOWS", &keys, EdgeDirection::Forward)
        .await
        .unwrap();
    assert_eq!(ids.of(0), &[node(2), node(4)]);
    assert_eq!(ids.of(1), &[node(2), node(6)]);
    assert!(ids.of(2).is_empty());
    assert_eq!(
        reads(before),
        2,
        "keys 5 and 9 from the slice, key 1 reconciled"
    );

    // Only the staged overlay holds key 5: reconciled too.
    let mut staged = Memtable::new();
    staged.apply(edge(5, 7), 200, upsert());
    let snap = Snapshot::new(committed, &live_view, store, paths)
        .with_adjacency_cache(cache)
        .with_overlay(staged.snapshot_view());
    let before = csr_fast_partner_reads_on_this_thread();
    let ids = snap
        .batch_neighbour_ids("KNOWS", &keys, EdgeDirection::Forward)
        .await
        .unwrap();
    assert_eq!(ids.of(1), &[node(2), node(6), node(7)]);
    let inn = snap.in_edges_via_csr("KNOWS", node(7)).await.unwrap();
    assert_eq!(partners(&inn.edges, EdgeDirection::Inverse), vec![node(5)]);
    assert_eq!(reads(before), 1, "only key 9 is unbuffered");
    set_csr_fast_partners_for_tests(None);
}

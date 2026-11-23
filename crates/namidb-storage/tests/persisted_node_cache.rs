//! The cross-snapshot node cache on a flushed-corpus-only snapshot
//! (`Snapshot::persisted_only`): its own key domain, keyed by what the
//! flushed node data is, never sharing a slot with a writer snapshot.

use std::collections::BTreeMap;
use std::sync::Arc;

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::schema::Schema;
use namidb_core::value::Value as CoreValue;
use namidb_storage::memtable::Memtable;
use namidb_storage::read::{NodeView, Snapshot};
use namidb_storage::{NamespacePaths, NodeViewCache, NodeWriteRecord, WriterSession};
use object_store::memory::InMemory;
use object_store::ObjectStore;

fn record(key: &str, revision: u64) -> NodeWriteRecord {
    let mut properties = BTreeMap::new();
    properties.insert("key".to_string(), CoreValue::Str(key.to_string()));
    properties.insert("rev".to_string(), CoreValue::I64(revision as i64));
    NodeWriteRecord {
        properties,
        schema_version: 1,
        ..Default::default()
    }
}

fn paths(name: &str) -> NamespacePaths {
    NamespacePaths::new("tenants", NamespaceId::new(name).unwrap())
}

/// The same lookups on a fresh flushed-only snapshot with no shared cache.
async fn uncached(
    writer: &WriterSession,
    store: &Arc<dyn ObjectStore>,
    ns: &NamespacePaths,
    ids: &[NodeId],
) -> Vec<Option<NodeView>> {
    let empty = Memtable::new();
    let view = empty.snapshot_view();
    let snapshot = Snapshot::new(
        writer.snapshot().manifest().clone(),
        &view,
        store.clone(),
        ns.clone(),
    );
    snapshot.batch_lookup_nodes("Doc", ids).await.unwrap()
}

#[tokio::test]
async fn flushed_only_lookups_reuse_the_cache_across_wal_commits() {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let ns = paths("persisted-l2-wal");
    let mut writer = WriterSession::open(store.clone(), ns.clone())
        .await
        .unwrap();
    let ids = (0..16).map(|_| NodeId::new()).collect::<Vec<_>>();
    for (i, id) in ids.iter().enumerate() {
        writer
            .upsert_node("Doc", *id, &record(&format!("k{i}"), 0))
            .unwrap();
    }
    writer.commit_batch().await.unwrap();
    writer.flush(Schema::empty()).await.unwrap();

    let cache = Arc::new(NodeViewCache::new(64 << 20));
    let first = {
        let snapshot = writer.snapshot().with_shared_node_cache(cache.clone());
        snapshot
            .persisted_only()
            .batch_lookup_nodes("Doc", &ids)
            .await
            .unwrap()
    };
    assert!(first.iter().all(Option::is_some));
    assert_eq!(first, uncached(&writer, &store, &ns, &ids).await);
    let hits = cache.hits();

    // A WAL commit (no flush) moves the manifest version, not the flushed
    // node data: the next statement's flushed-only lookups hit.
    writer
        .upsert_node("Doc", NodeId::new(), &record("other", 0))
        .unwrap();
    writer.commit_batch().await.unwrap();
    let second = {
        let snapshot = writer.snapshot().with_shared_node_cache(cache.clone());
        snapshot
            .persisted_only()
            .batch_lookup_nodes("Doc", &ids)
            .await
            .unwrap()
    };
    assert_eq!(second, first);
    assert!(
        cache.hits() >= hits + ids.len() as u64,
        "WAL commit keeps the slots"
    );

    // A flush changes the node SSTs: new identity, the old slots only miss.
    writer.upsert_node("Doc", ids[0], &record("k0", 1)).unwrap();
    writer.commit_batch().await.unwrap();
    writer.flush(Schema::empty()).await.unwrap();
    let hits = cache.hits();
    let third = {
        let snapshot = writer.snapshot().with_shared_node_cache(cache.clone());
        snapshot
            .persisted_only()
            .batch_lookup_nodes("Doc", &ids)
            .await
            .unwrap()
    };
    assert_eq!(cache.hits(), hits, "a flush starts a new identity");
    assert_eq!(third, uncached(&writer, &store, &ns, &ids).await);
    assert_eq!(
        third[0].as_ref().unwrap().properties.get("rev"),
        Some(&namidb_core::Value::I64(1))
    );

    // A compaction rewrites the node SSTs: again a new identity, the same
    // rows.
    let node_ssts = |writer: &WriterSession| {
        writer
            .snapshot()
            .manifest()
            .manifest
            .ssts
            .iter()
            .filter(|sst| sst.kind == namidb_storage::manifest::SstKind::Nodes)
            .map(|sst| sst.id)
            .collect::<std::collections::BTreeSet<_>>()
    };
    let before = node_ssts(&writer);
    writer.compact_l0(&Schema::empty()).await.unwrap();
    assert_ne!(node_ssts(&writer), before, "the flushed runs are rewritten");
    let hits = cache.hits();
    let fourth = {
        let snapshot = writer.snapshot().with_shared_node_cache(cache.clone());
        snapshot
            .persisted_only()
            .batch_lookup_nodes("Doc", &ids)
            .await
            .unwrap()
    };
    assert_eq!(cache.hits(), hits, "a compaction starts a new identity");
    assert_eq!(fourth, third);

    // Eviction or restore prunes the namespace as before.
    let prefix = ns.namespace_prefix().as_ref().to_string();
    assert!(cache.namespace_entries(&prefix) > 0);
    cache.prune_namespace(&prefix);
    assert_eq!(cache.namespace_entries(&prefix), 0);
}

#[tokio::test]
async fn flushed_only_and_writer_snapshots_never_share_a_slot() {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let ns = paths("persisted-l2-domain");
    let mut writer = WriterSession::open(store.clone(), ns.clone())
        .await
        .unwrap();
    let ids = (0..8).map(|_| NodeId::new()).collect::<Vec<_>>();
    for (i, id) in ids.iter().enumerate() {
        writer
            .upsert_node("Doc", *id, &record(&format!("k{i}"), 0))
            .unwrap();
    }
    writer.commit_batch().await.unwrap();
    writer.flush(Schema::empty()).await.unwrap();
    // Unflushed rewrites of every node and a deletion.
    for (i, id) in ids.iter().enumerate().skip(1) {
        writer
            .upsert_node("Doc", *id, &record(&format!("k{i}"), 7))
            .unwrap();
    }
    writer.tombstone_node("Doc", ids[0]).unwrap();
    writer.commit_batch().await.unwrap();

    let cache = Arc::new(NodeViewCache::new(64 << 20));
    // Both orders: whichever fills the cache first, the other still reads
    // its own data.
    for writer_first in [true, false] {
        cache.clear();
        let snapshot = writer.snapshot().with_shared_node_cache(cache.clone());
        let persisted = snapshot.persisted_only();
        let (live, flushed) = if writer_first {
            let live = snapshot.batch_lookup_nodes("Doc", &ids).await.unwrap();
            (
                live,
                persisted.batch_lookup_nodes("Doc", &ids).await.unwrap(),
            )
        } else {
            let flushed = persisted.batch_lookup_nodes("Doc", &ids).await.unwrap();
            (
                snapshot.batch_lookup_nodes("Doc", &ids).await.unwrap(),
                flushed,
            )
        };
        assert!(live[0].is_none(), "the writer sees the unflushed deletion");
        assert!(
            flushed[0].is_some(),
            "the flushed corpus still has the node"
        );
        for (view, flushed) in live.iter().zip(&flushed).skip(1) {
            let rev = |view: &Option<NodeView>| view.as_ref().unwrap().properties["rev"].clone();
            assert_eq!(rev(view), namidb_core::Value::I64(7));
            assert_eq!(rev(flushed), namidb_core::Value::I64(0));
        }
        assert_eq!(flushed, uncached(&writer, &store, &ns, &ids).await);
        // Single lookups go through the same slots.
        for id in &ids {
            assert_eq!(
                persisted.lookup_node("Doc", *id).await.unwrap(),
                Snapshot::new(
                    writer.snapshot().manifest().clone(),
                    &Memtable::new().snapshot_view(),
                    store.clone(),
                    ns.clone()
                )
                .lookup_node("Doc", *id)
                .await
                .unwrap()
            );
        }
    }
}

/// Random writes, deletions, commits and flushes: after every step the
/// flushed-only lookups through the shared cache equal an uncached
/// flushed-only snapshot's.
#[tokio::test]
async fn model_flushed_only_lookups_match_an_uncached_snapshot() {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let ns = paths("persisted-l2-model");
    let mut writer = WriterSession::open(store.clone(), ns.clone())
        .await
        .unwrap();
    let ids = (0..24).map(|_| NodeId::new()).collect::<Vec<_>>();
    let cache = Arc::new(NodeViewCache::new(64 << 20));
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let mut probes = 0usize;
    for step in 0..60u64 {
        let ops = 1 + next() % 4;
        for _ in 0..ops {
            let id = ids[(next() % ids.len() as u64) as usize];
            if next() % 5 == 0 {
                let _ = writer.tombstone_node("Doc", id);
            } else {
                writer
                    .upsert_node("Doc", id, &record("model", step))
                    .unwrap();
            }
        }
        writer.commit_batch().await.unwrap();
        if next() % 3 == 0 {
            writer.flush(Schema::empty()).await.unwrap();
        }
        if next() % 7 == 0 {
            writer.compact_l0(&Schema::empty()).await.unwrap();
        }
        let snapshot = writer.snapshot().with_shared_node_cache(cache.clone());
        let cached = snapshot
            .persisted_only()
            .batch_lookup_nodes("Doc", &ids)
            .await
            .unwrap();
        assert_eq!(
            cached,
            uncached(&writer, &store, &ns, &ids).await,
            "step {step}"
        );
        probes += 1;
    }
    assert_eq!(probes, 60);
    assert!(cache.hits() > 0, "unflushed steps reuse the flushed slots");
}

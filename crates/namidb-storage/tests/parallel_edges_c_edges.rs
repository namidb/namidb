//! Parallel relationships on by default, and cheap (3.6 c-edges).
//!
//! One sequential test: the steps toggle process-wide knobs
//! (`NAMIDB_PARALLEL_EDGES`, `NAMIDB_EDGE_ROW_BATCH`, the per-pair and
//! staged-bytes caps, `NAMIDB_PARALLEL_EDGE_META`), so no other test may
//! live in this binary. Performance is proven by counting work (snapshots,
//! probes, point reads, staged rows), never by wall clock.

use std::collections::BTreeMap;
use std::sync::Arc;

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::value::Value;
use namidb_storage::sst::edges::EdgeDirection;
use namidb_storage::{
    EdgeRowPreload, EdgeRowStats, EdgeWriteRecord, ForkOutcome, NamespacePaths, NodeWriteRecord,
    WriterSession,
};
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

/// `n` committed nodes.
async fn nodes(writer: &mut WriterSession, n: usize) -> Vec<NodeId> {
    let ids: Vec<NodeId> = (0..n).map(|_| NodeId::new()).collect();
    for id in &ids {
        writer
            .upsert_node("A", *id, &NodeWriteRecord::default())
            .unwrap();
    }
    writer.commit_batch().await.unwrap();
    ids
}

fn delta(after: EdgeRowStats, before: EdgeRowStats) -> EdgeRowStats {
    EdgeRowStats {
        snapshots: after.snapshots - before.snapshots,
        probe_batches: after.probe_batches - before.probe_batches,
        probed_pairs: after.probed_pairs - before.probed_pairs,
        hydrated_rows: after.hydrated_rows - before.hydrated_rows,
        point_reads: after.point_reads - before.point_reads,
        cache_hits: after.cache_hits - before.cache_hits,
        staged_hits: after.staged_hits - before.staged_hits,
        rows_staged: after.rows_staged - before.rows_staged,
    }
}

fn stamp(writer: &WriterSession) -> (u32, u32, u32) {
    let format = writer
        .snapshot()
        .manifest()
        .manifest
        .storage_format
        .clone()
        .unwrap();
    (
        format.version,
        format.min_reader_version,
        format.min_writer_version,
    )
}

fn flagged(writer: &WriterSession, edge_type: &str) -> bool {
    writer
        .snapshot()
        .manifest()
        .manifest
        .has_parallel_edges(edge_type)
}

async fn flush(writer: &mut WriterSession) {
    let schema = writer.snapshot().manifest().manifest.schema.clone();
    writer.flush(schema).await.unwrap();
}

async fn compact(writer: &mut WriterSession) {
    let schema = writer.snapshot().manifest().manifest.schema.clone();
    writer.compact_l0(&schema).await.unwrap();
}

fn check(fails: &mut Vec<String>, ok: bool, what: impl Into<String>) {
    if !ok {
        fails.push(what.into());
    }
}

/// Item 1: creating relationships on pairs that hold none costs what the
/// 3.5.5 blind upsert costs, per relationship: no point read, no snapshot;
/// a statement's probes are one batched pass.
async fn create_cost(store: Arc<dyn ObjectStore>, fails: &mut Vec<String>) {
    std::env::remove_var("NAMIDB_PARALLEL_EDGES");
    let mut w = open(store, "c-edges-cost").await;
    let ids = nodes(&mut w, 400).await;
    let pairs: Vec<(NodeId, NodeId)> = (0..200).map(|i| (ids[i], ids[i + 200])).collect();

    // ON (the default), bound endpoints, one operator scope + one preload:
    // one snapshot and one probe batch for the 200 relationships.
    let before = w.edge_row_stats();
    w.begin_edge_row_scope();
    w.preload_edge_rows(
        &[("R".to_string(), pairs.clone())],
        EdgeRowPreload::Existence,
    )
    .await
    .unwrap();
    for (i, (a, b)) in pairs.iter().enumerate() {
        let (_, ordinal) = w
            .create_edge("R", *a, *b, &record(i as i64), false)
            .await
            .unwrap();
        check(
            fails,
            ordinal == 0,
            "first relationship of a pair is ordinal 0",
        );
    }
    w.end_edge_row_scope().unwrap();
    w.commit_batch().await.unwrap();
    let on = delta(w.edge_row_stats(), before);
    check(
        fails,
        on.snapshots == 1,
        format!("on: one snapshot for 200 creates, got {on:?}"),
    );
    check(
        fails,
        on.probe_batches == 1,
        format!("on: one probe batch, got {on:?}"),
    );
    check(
        fails,
        on.point_reads == 0,
        format!("on: no point read, got {on:?}"),
    );
    check(
        fails,
        on.hydrated_rows == 0,
        format!("on: nothing hydrated, got {on:?}"),
    );
    check(
        fails,
        on.rows_staged == 0,
        format!("on: new pairs are blind upserts, got {on:?}"),
    );
    check(
        fails,
        !flagged(&w, "R"),
        "single relationships do not flag the type",
    );
    check(
        fails,
        stamp(&w) == (2, 2, 2),
        "single relationships keep format 2",
    );

    // ON, endpoints created by the statement (`committed_absent`): no probe.
    let fresh = nodes(&mut w, 2).await;
    let before = w.edge_row_stats();
    for i in 0..50 {
        w.create_edge("F", fresh[0], NodeId::new(), &record(i), true)
            .await
            .unwrap();
    }
    w.commit_batch().await.unwrap();
    let proven = delta(w.edge_row_stats(), before);
    check(
        fails,
        proven.snapshots == 0 && proven.point_reads == 0 && proven.probed_pairs == 0,
        format!("proven-new pairs read nothing, got {proven:?}"),
    );

    // OFF on a type that never held parallel rows: the 3.5.5 blind upsert,
    // nothing read at all (even without a preload).
    std::env::set_var("NAMIDB_PARALLEL_EDGES", "0");
    let before = w.edge_row_stats();
    for (i, (a, b)) in pairs.iter().enumerate() {
        w.create_edge("S", *a, *b, &record(i as i64), false)
            .await
            .unwrap();
    }
    w.commit_batch().await.unwrap();
    let off = delta(w.edge_row_stats(), before);
    check(
        fails,
        off == EdgeRowStats::default(),
        format!("off: no edge-row work, got {off:?}"),
    );
    std::env::remove_var("NAMIDB_PARALLEL_EDGES");

    // Without a preload (per-row route, NAMIDB_EDGE_ROW_BATCH=0) the same
    // creates cost one point read and one snapshot each: what the batch
    // removes.
    std::env::set_var("NAMIDB_EDGE_ROW_BATCH", "0");
    let before = w.edge_row_stats();
    for (i, (a, b)) in pairs.iter().take(20).enumerate() {
        w.create_edge("T", *a, *b, &record(i as i64), false)
            .await
            .unwrap();
    }
    w.commit_batch().await.unwrap();
    let per_row = delta(w.edge_row_stats(), before);
    check(
        fails,
        per_row.point_reads == 20 && per_row.snapshots == 20,
        format!("per-row route: one read per create, got {per_row:?}"),
    );
    std::env::remove_var("NAMIDB_EDGE_ROW_BATCH");

    // A duplicate CREATE in a scope reads the row once from the preload.
    let before = w.edge_row_stats();
    w.begin_edge_row_scope();
    w.preload_edge_rows(
        &[("R".to_string(), pairs[..10].to_vec())],
        EdgeRowPreload::Existence,
    )
    .await
    .unwrap();
    for (a, b) in &pairs[..10] {
        let (_, ordinal) = w.create_edge("R", *a, *b, &record(7), false).await.unwrap();
        check(
            fails,
            ordinal == 1,
            "second relationship of a pair is ordinal 1",
        );
    }
    w.end_edge_row_scope().unwrap();
    w.commit_batch().await.unwrap();
    let dup = delta(w.edge_row_stats(), before);
    check(
        fails,
        dup.snapshots == 1
            && dup.point_reads == 0
            && dup.hydrated_rows == 10
            && dup.rows_staged == 10,
        format!("duplicates: one snapshot, ten rows hydrated and staged, got {dup:?}"),
    );
    check(
        fails,
        flagged(&w, "R"),
        "the first parallel row flags the type",
    );
    check(
        fails,
        stamp(&w) == (3, 3, 3),
        "the first parallel row raises the format to 3",
    );
    check(
        fails,
        w.snapshot()
            .manifest()
            .manifest
            .parallel_edge_meta
            .contains_key("R"),
        "a type flagged by this build is maintained",
    );
}

/// Item 2 (FMT-2): many parallel CREATEs on one pair stage linearly, keep
/// the per-pair cap and fail typed at it.
async fn many_on_one_pair(store: Arc<dyn ObjectStore>, fails: &mut Vec<String>) {
    std::env::remove_var("NAMIDB_PARALLEL_EDGES");
    let mut w = open(store, "c-edges-fmt2").await;
    let ids = nodes(&mut w, 2).await;
    let (a, b) = (ids[0], ids[1]);
    // 1000 relationships end in a ~40 KiB row; staging every intermediate
    // version would cost ~20 MiB, far over this 1 MiB cap.
    std::env::set_var("NAMIDB_PARALLEL_EDGES_MAX_STAGED_BYTES", "1048576");
    std::env::set_var("NAMIDB_PARALLEL_EDGES_MAX_PER_PAIR", "1000");
    let before = w.edge_row_stats();
    w.begin_edge_row_scope();
    w.preload_edge_rows(
        &[("R".to_string(), vec![(a, b)])],
        EdgeRowPreload::Existence,
    )
    .await
    .unwrap();
    let mut ordinals = Vec::new();
    for i in 0..1000 {
        ordinals.push(w.create_edge("R", a, b, &record(i), false).await.unwrap().1);
    }
    let capped = w.create_edge("R", a, b, &record(1000), false).await;
    w.end_edge_row_scope().unwrap();
    let staged = delta(w.edge_row_stats(), before);
    check(
        fails,
        ordinals == (0..1000).collect::<Vec<u32>>(),
        "ordinals are distinct and ascending",
    );
    check(
        fails,
        staged.rows_staged == 1,
        format!("the pair's row is staged once, got {staged:?}"),
    );
    match capped {
        Err(error) => check(
            fails,
            error.to_string().contains("relationship limit reached")
                && matches!(
                    error,
                    namidb_storage::Error::RelationshipLimit { cap: 1000, .. }
                ),
            format!("cap error is typed: {error}"),
        ),
        Ok(_) => fails.push("the 1001st relationship of a pair must be refused".into()),
    }
    w.commit_batch().await.unwrap();
    let live = w
        .snapshot()
        .lookup_edge_instances_via_sst("R", a, b)
        .await
        .unwrap()
        .len();
    check(
        fails,
        live == 1000,
        format!("1000 relationships live, got {live}"),
    );

    // The per-row route (NAMIDB_EDGE_ROW_BATCH=0) restages the whole row on
    // every create and hits the staged-bytes cap: the quadratic the scope
    // removes.
    std::env::set_var("NAMIDB_EDGE_ROW_BATCH", "0");
    let ids = nodes(&mut w, 2).await;
    let mut refused = false;
    for i in 0..1000 {
        if let Err(error) = w.create_edge("R", ids[0], ids[1], &record(i), false).await {
            refused = error
                .to_string()
                .contains("NAMIDB_PARALLEL_EDGES_MAX_STAGED_BYTES");
            break;
        }
    }
    check(
        fails,
        refused,
        "per-row restaging hits the staged-bytes cap",
    );
    let _ = w.discard_batch();
    std::env::remove_var("NAMIDB_EDGE_ROW_BATCH");
    std::env::remove_var("NAMIDB_PARALLEL_EDGES_MAX_STAGED_BYTES");
    std::env::remove_var("NAMIDB_PARALLEL_EDGES_MAX_PER_PAIR");
}

/// Item 4 (DMS-5): SET / DELETE of relationships of a flagged type take one
/// snapshot per operator and batched lookups.
async fn set_delete_batched(store: Arc<dyn ObjectStore>, fails: &mut Vec<String>) {
    std::env::remove_var("NAMIDB_PARALLEL_EDGES");
    let mut w = open(store, "c-edges-dms5").await;
    let ids = nodes(&mut w, 100).await;
    let pairs: Vec<(NodeId, NodeId)> = (0..50).map(|i| (ids[i], ids[i + 50])).collect();
    for (a, b) in &pairs {
        for k in 0..2 {
            w.create_edge("R", *a, *b, &record(k), false).await.unwrap();
        }
    }
    w.commit_batch().await.unwrap();
    flush(&mut w).await;

    let before = w.edge_row_stats();
    w.begin_edge_row_scope();
    w.preload_edge_rows(&[("R".to_string(), pairs.clone())], EdgeRowPreload::Rows)
        .await
        .unwrap();
    for (a, b) in &pairs {
        w.update_edge_instance("R", *a, *b, 1, &record(99))
            .await
            .unwrap();
        w.delete_edge_instance("R", *a, *b, 0).await.unwrap();
    }
    w.end_edge_row_scope().unwrap();
    w.commit_batch().await.unwrap();
    let work = delta(w.edge_row_stats(), before);
    check(
        fails,
        work.snapshots == 1 && work.point_reads == 0 && work.rows_staged == 50,
        format!("SET + DELETE: one snapshot, no point read, one row per pair, got {work:?}"),
    );
    let snap = w.snapshot();
    for (a, b) in &pairs {
        let live = snap
            .lookup_edge_instances_via_sst("R", *a, *b)
            .await
            .unwrap();
        let ok = live.len() == 1
            && live[0].ordinal == 1
            && live[0].properties.get("w") == Some(&Value::I64(99));
        check(
            fails,
            ok,
            format!("pair keeps ordinal 1 with w=99, got {live:?}"),
        );
    }
    // DETACH-style counts without a decode per row.
    let counts = snap.batch_edge_instance_counts("R", &pairs).await.unwrap();
    check(
        fails,
        counts.iter().all(|c| *c == 1),
        format!("counts {counts:?}"),
    );
}

/// Item 3 (DMS-4): counts, live pairs and topology expansion carry
/// multiplicity from the maintained metadata at every stage, and the type
/// returns to plain once its last parallel row is deleted and compacted.
async fn multiplicity(store: Arc<dyn ObjectStore>, fails: &mut Vec<String>) {
    std::env::remove_var("NAMIDB_PARALLEL_EDGES");
    let mut w = open(store.clone(), "c-edges-dms4").await;
    let ids = nodes(&mut w, 8).await;
    let p3 = (ids[0], ids[1]); // three relationships
    let p1 = (ids[0], ids[2]); // one
    let p2 = (ids[3], ids[0]); // two, ordinal 0 deleted later
    let p6 = (ids[4], ids[5]); // two, ordinal 1 deleted later (FMT-6 row)
    for (pair, n) in [(p3, 3), (p1, 1), (p2, 2), (p6, 2)] {
        for k in 0..n {
            w.create_edge("R", pair.0, pair.1, &record(k), false)
                .await
                .unwrap();
        }
    }
    w.commit_batch().await.unwrap();
    w.delete_edge_instance("R", p2.0, p2.1, 0).await.unwrap();
    w.delete_edge_instance("R", p6.0, p6.1, 1).await.unwrap();
    w.commit_batch().await.unwrap();

    async fn agree(w: &WriterSession, stage: &str, fails: &mut Vec<String>) {
        let snap = w.snapshot();
        let scanned = snap.scan_edge_type("R").await.unwrap();
        let reroutes = namidb_storage::parallel_edges::stats().2;
        let count = snap.count_edge_type("R").await.unwrap();
        let mut pairs = snap.live_edge_pairs("R").await.unwrap();
        let mut scanned_pairs: Vec<_> = scanned.iter().map(|e| (e.src, e.dst)).collect();
        pairs.sort();
        scanned_pairs.sort();
        check(
            fails,
            count == scanned.len() as u64,
            format!("{stage}: count {count} vs scan {}", scanned.len()),
        );
        check(
            fails,
            pairs == scanned_pairs,
            format!("{stage}: live pairs keep multiplicity"),
        );
        let mut nodes: Vec<NodeId> = scanned.iter().flat_map(|e| [e.src, e.dst]).collect();
        nodes.sort();
        nodes.dedup();
        for node in nodes {
            for direction in [EdgeDirection::Forward, EdgeDirection::Inverse] {
                let mut topo: Vec<_> = snap
                    .edge_lookup_topology("R", node, direction)
                    .await
                    .unwrap()
                    .edges
                    .into_iter()
                    .map(|e| (e.src, e.dst, e.ordinal))
                    .collect();
                let mut want: Vec<_> = scanned
                    .iter()
                    .filter(|e| match direction {
                        EdgeDirection::Forward => e.src == node,
                        EdgeDirection::Inverse => e.dst == node,
                    })
                    .map(|e| (e.src, e.dst, e.ordinal))
                    .collect();
                topo.sort();
                want.sort();
                check(
                    fails,
                    topo == want,
                    format!("{stage}: topology of {node:?} {direction:?}"),
                );
                let mut identity: Vec<_> = snap
                    .identity_edge_instances_via_sst("R", node, direction)
                    .await
                    .unwrap()
                    .into_iter()
                    .map(|e| (e.src, e.dst, e.ordinal))
                    .collect();
                identity.sort();
                check(
                    fails,
                    identity == want,
                    format!("{stage}: identity of {node:?} {direction:?}"),
                );
            }
        }
        for e in &scanned {
            let exact: Vec<u32> = snap
                .lookup_edge_instances_topology("R", e.src, e.dst)
                .await
                .unwrap()
                .into_iter()
                .map(|v| v.ordinal)
                .collect();
            check(
                fails,
                exact.contains(&e.ordinal),
                format!("{stage}: exact pair sees {}", e.ordinal),
            );
        }
        check(
            fails,
            namidb_storage::parallel_edges::stats().2 == reroutes,
            format!("{stage}: no topology read took the property path"),
        );
    }

    // 3 + 1 + 1 + 1 relationships.
    agree(&w, "memtable", fails).await;
    check(
        fails,
        w.snapshot().count_edge_type("R").await.unwrap() == 6,
        "six relationships",
    );
    flush(&mut w).await;
    let meta = namidb_storage::parallel_meta::stats().sidecars_written;
    check(
        fails,
        meta >= 2,
        "the flush wrote forward and inverse sidecars",
    );
    agree(&w, "flushed", fails).await;
    // A second flush on top: the newer SST shadows a row the older lists.
    w.create_edge("R", p1.0, p1.1, &record(5), false)
        .await
        .unwrap();
    w.delete_edge_instance("R", p3.0, p3.1, 2).await.unwrap();
    w.commit_batch().await.unwrap();
    agree(&w, "memtable over SSTs", fails).await;
    flush(&mut w).await;
    agree(&w, "two SSTs", fails).await;
    compact(&mut w).await;
    agree(&w, "compacted", fails).await;

    // Restart: the metadata is durable.
    drop(w);
    let mut w = open(store.clone(), "c-edges-dms4").await;
    agree(&w, "reopened", fails).await;

    // Delete every parallel row: p3 and p1 entirely, p2's last one; p6 keeps
    // a reserved row (ordinal 0 live, ordinal 1 spent), so the type stays
    // flagged until it is gone too.
    for (pair, ordinals) in [(p3, vec![0, 1]), (p1, vec![0, 1]), (p2, vec![1])] {
        for ordinal in ordinals {
            w.delete_edge_instance("R", pair.0, pair.1, ordinal)
                .await
                .unwrap();
        }
    }
    w.commit_batch().await.unwrap();
    flush(&mut w).await;
    compact(&mut w).await;
    agree(&w, "after deletes", fails).await;
    check(
        fails,
        flagged(&w, "R"),
        "a reserved row keeps the type flagged",
    );
    let unflagged_before = namidb_storage::parallel_meta::stats().types_unflagged;
    w.delete_edge_instance("R", p6.0, p6.1, 0).await.unwrap();
    // A plain relationship of the type survives.
    w.create_edge("R", ids[6], ids[7], &record(1), false)
        .await
        .unwrap();
    w.commit_batch().await.unwrap();
    flush(&mut w).await;
    compact(&mut w).await;
    check(
        fails,
        !flagged(&w, "R"),
        "the last parallel row compacted away unflags the type",
    );
    check(
        fails,
        namidb_storage::parallel_meta::stats().types_unflagged > unflagged_before,
        "unflag counted",
    );
    check(
        fails,
        !w.snapshot()
            .manifest()
            .manifest
            .parallel_edge_meta
            .contains_key("R"),
        "metadata entry removed with the flag",
    );
    let count = w.snapshot().count_edge_type("R").await.unwrap();
    check(
        fails,
        count == 1,
        format!("one plain relationship left, got {count}"),
    );
    // A new duplicate flags it again.
    w.create_edge("R", ids[6], ids[7], &record(2), false)
        .await
        .unwrap();
    w.commit_batch().await.unwrap();
    check(
        fails,
        flagged(&w, "R"),
        "a new parallel row flags the type again",
    );
    check(
        fails,
        w.snapshot().count_edge_type("R").await.unwrap() == 2,
        "two again",
    );
}

/// A type flagged without metadata (an older 3.6 build, simulated with
/// `NAMIDB_PARALLEL_EDGE_META=0`) keeps the property path until compaction
/// backfills its sidecars, then is adopted.
async fn backfill_adoption(store: Arc<dyn ObjectStore>, fails: &mut Vec<String>) {
    std::env::remove_var("NAMIDB_PARALLEL_EDGES");
    std::env::set_var("NAMIDB_PARALLEL_EDGE_META", "0");
    let mut w = open(store.clone(), "c-edges-backfill").await;
    let ids = nodes(&mut w, 4).await;
    for k in 0..3 {
        w.create_edge("R", ids[0], ids[1], &record(k), false)
            .await
            .unwrap();
    }
    w.create_edge("R", ids[2], ids[3], &record(0), false)
        .await
        .unwrap();
    w.commit_batch().await.unwrap();
    flush(&mut w).await;
    check(
        fails,
        !w.snapshot()
            .manifest()
            .manifest
            .parallel_edge_meta
            .contains_key("R"),
        "meta off: no metadata entry",
    );
    std::env::remove_var("NAMIDB_PARALLEL_EDGE_META");
    let fallbacks = namidb_storage::parallel_meta::stats().meta_fallbacks;
    let count = w.snapshot().count_edge_type("R").await.unwrap();
    check(fails, count == 4, format!("legacy count {count}"));
    check(
        fails,
        namidb_storage::parallel_meta::stats().meta_fallbacks > fallbacks,
        "a legacy type falls back to the property path",
    );
    let adopted = namidb_storage::parallel_meta::stats().types_adopted;
    compact(&mut w).await;
    check(
        fails,
        w.snapshot()
            .manifest()
            .manifest
            .parallel_edge_meta
            .contains_key("R"),
        "compaction backfilled the sidecars and adopted the type",
    );
    check(
        fails,
        namidb_storage::parallel_meta::stats().types_adopted > adopted,
        "adoption counted",
    );
    let answers = namidb_storage::parallel_meta::stats().meta_answers;
    let count = w.snapshot().count_edge_type("R").await.unwrap();
    check(fails, count == 4, format!("adopted count {count}"));
    check(
        fails,
        namidb_storage::parallel_meta::stats().meta_answers > answers,
        "the adopted type is answered from the metadata",
    );
}

/// Item 5: the format marker lands only with the first committed parallel
/// row, atomically, through group commit, forks and rolled-back requests.
async fn format_marker(store: Arc<dyn ObjectStore>, fails: &mut Vec<String>) {
    std::env::remove_var("NAMIDB_PARALLEL_EDGES");
    let mut w = open(store.clone(), "c-edges-fmt5").await;
    let ids = nodes(&mut w, 2).await;
    let (a, b) = (ids[0], ids[1]);
    w.create_edge("R", a, b, &record(0), false).await.unwrap();
    w.commit_batch().await.unwrap();

    // A rolled-back request's duplicate leaves nothing behind.
    let mark = w.begin_staged_request();
    w.create_edge("R", a, b, &record(1), false).await.unwrap();
    w.rollback_staged_request(mark);
    w.create_edge("Q", a, b, &record(1), false).await.unwrap();
    w.commit_batch().await.unwrap();
    check(
        fails,
        stamp(&w) == (2, 2, 2),
        "rolled-back duplicate: still format 2",
    );
    check(
        fails,
        !flagged(&w, "R"),
        "rolled-back duplicate: type not flagged",
    );

    // A rolled-back request inside an open operator scope (the scope's
    // rows are abandoned, never staged later).
    let mark = w.begin_staged_request();
    w.begin_edge_row_scope();
    w.create_edge("R", a, b, &record(2), false).await.unwrap();
    w.rollback_staged_request(mark);
    w.end_edge_row_scope().unwrap();
    w.commit_batch().await.unwrap();
    check(
        fails,
        stamp(&w) == (2, 2, 2),
        "rolled-back scoped duplicate: still format 2",
    );

    // A fork's duplicate: flagged by the commit that applies it.
    let mut fork = w.fork_for_concurrent_write().unwrap();
    fork.begin_edge_row_scope();
    fork.create_edge("R", a, b, &record(3), false)
        .await
        .unwrap();
    // Left open: into_concurrent_write_set stages it.
    let set = match fork.into_concurrent_write_set().unwrap() {
        ForkOutcome::Ready(set) => set,
        ForkOutcome::Unsupported(reason) => {
            fails.push(format!("fork unsupported: {reason}"));
            return;
        }
    };
    check(
        fails,
        stamp(&w) == (2, 2, 2),
        "an unapplied fork changes nothing",
    );
    w.apply_concurrent_write_set(&set).unwrap().unwrap();
    w.commit_batch().await.unwrap();
    check(
        fails,
        stamp(&w) == (3, 3, 3),
        "the applied fork's commit raises the format",
    );
    check(fails, flagged(&w, "R"), "and flags the type");
    let live = w
        .snapshot()
        .lookup_edge_instances_via_sst("R", a, b)
        .await
        .unwrap();
    check(
        fails,
        live.len() == 2,
        format!("fork added one relationship, got {}", live.len()),
    );

    // Two forks creating on the same pair: the second conflicts.
    let mut f1 = w.fork_for_concurrent_write().unwrap();
    let mut f2 = w.fork_for_concurrent_write().unwrap();
    f1.create_edge("R", a, b, &record(4), false).await.unwrap();
    f2.create_edge("R", a, b, &record(5), false).await.unwrap();
    let (ForkOutcome::Ready(s1), ForkOutcome::Ready(s2)) = (
        f1.into_concurrent_write_set().unwrap(),
        f2.into_concurrent_write_set().unwrap(),
    ) else {
        fails.push("forks unsupported".into());
        return;
    };
    w.apply_concurrent_write_set(&s1).unwrap().unwrap();
    check(
        fails,
        w.apply_concurrent_write_set(&s2).unwrap().is_err(),
        "concurrent creates on one pair conflict",
    );
    w.commit_batch().await.unwrap();
    let live = w
        .snapshot()
        .lookup_edge_instances_via_sst("R", a, b)
        .await
        .unwrap();
    let mut ordinals: Vec<u32> = live.iter().map(|e| e.ordinal).collect();
    ordinals.sort();
    check(
        fails,
        ordinals == vec![0, 1, 2],
        format!("distinct ordinals {ordinals:?}"),
    );

    // A store that never issues a duplicate stays at format 2 through
    // flush and compaction, with no new manifest key.
    let mut plain = open(store.clone(), "c-edges-never").await;
    let ids = nodes(&mut plain, 3).await;
    plain
        .create_edge("R", ids[0], ids[1], &record(0), false)
        .await
        .unwrap();
    plain
        .create_edge("R", ids[1], ids[2], &record(0), false)
        .await
        .unwrap();
    plain.commit_batch().await.unwrap();
    flush(&mut plain).await;
    compact(&mut plain).await;
    check(
        fails,
        stamp(&plain) == (2, 2, 2),
        "never-duplicate store: format 2",
    );
    let json = serde_json::to_string(&*plain.snapshot().manifest().manifest).unwrap();
    check(
        fails,
        !json.contains("parallel_edge") && !json.contains("__namidb_par"),
        "never-duplicate store: no parallel keys or sidecars",
    );
    check(
        fails,
        namidb_storage::format::ensure_writable_by(&plain.snapshot().manifest().manifest, 2)
            .is_ok(),
        "never-duplicate store: a format-2 build (3.5.5) opens it",
    );
    check(
        fails,
        matches!(
            namidb_storage::format::ensure_readable_by(&w.snapshot().manifest().manifest, 2),
            Err(namidb_storage::Error::NewerStorageFormat { .. })
        ),
        "a store with parallel rows is refused by a format-2 build (3.5.5)",
    );
}

/// Item 5 (FMT-7): a crash between the manifest body and its pointer, in
/// the commit that wrote the first parallel relationship. 3.6 adopts the
/// body (stamp and rows together), counted; a format-2 build (3.5.5, whose
/// stalled-commit repair runs the same `ensure_writable` check against
/// format 2) refuses it, neither publishing nor deleting it.
async fn interrupted_first_parallel_commit(fails: &mut Vec<String>) {
    use namidb_storage::manifest::ManifestStore;
    use object_store::{PutMode, PutOptions, PutPayload};
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = NamespacePaths::new("tenants", NamespaceId::new("c-edges-fmt7").unwrap());
    let ms = ManifestStore::new(store.clone(), paths.clone());
    let base = ms.bootstrap(uuid::Uuid::now_v7()).await.unwrap();
    let mut orphan = base.manifest.next_version(uuid::Uuid::now_v7());
    orphan.mark_parallel_edges("R");
    check(
        fails,
        matches!(
            namidb_storage::format::ensure_writable_by(&orphan, 2),
            Err(namidb_storage::Error::NewerStorageFormat { .. })
        ),
        "FMT-7: a format-2 build refuses the interrupted body",
    );
    store
        .put_opts(
            &paths.manifest_version(orphan.version),
            PutPayload::from(serde_json::to_vec(&orphan).unwrap()),
            PutOptions::from(PutMode::Create),
        )
        .await
        .unwrap();
    let before = namidb_storage::parallel_meta::stats().feature_orphans_adopted;
    let claimed = tokio::time::timeout(std::time::Duration::from_secs(20), ms.claim_writer()).await;
    let (loaded, _fence) = match claimed {
        Ok(Ok(claimed)) => claimed,
        Ok(Err(error)) => {
            fails.push(format!("FMT-7: claim failed: {error}"));
            return;
        }
        Err(_) => {
            fails.push("FMT-7: claim timed out on the interrupted body".into());
            return;
        }
    };
    let format = loaded.manifest.storage_format.clone().unwrap();
    check(
        fails,
        loaded.manifest.has_parallel_edges("R") && format.min_reader_version == 3,
        "FMT-7: the adopted commit keeps its flag and raised format",
    );
    check(
        fails,
        namidb_storage::parallel_meta::stats().feature_orphans_adopted > before,
        "FMT-7: the adoption of a format-raising body is counted",
    );
}

#[tokio::test]
async fn parallel_edges_default_on_cheap_and_maintained() {
    // Node key columns (format 4) have their own gate, tested in
    // node_key_columns.rs; the stamps here are the relationship features'.
    namidb_storage::sst::nodes::property_pages::set_node_key_columns_for_tests(Some(false));
    let mut fails = Vec::new();
    create_cost(Arc::new(InMemory::new()), &mut fails).await;
    many_on_one_pair(Arc::new(InMemory::new()), &mut fails).await;
    set_delete_batched(Arc::new(InMemory::new()), &mut fails).await;
    multiplicity(Arc::new(InMemory::new()), &mut fails).await;
    backfill_adoption(Arc::new(InMemory::new()), &mut fails).await;
    format_marker(Arc::new(InMemory::new()), &mut fails).await;
    interrupted_first_parallel_commit(&mut fails).await;
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

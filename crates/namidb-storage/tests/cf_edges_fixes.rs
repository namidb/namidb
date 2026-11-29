//! Parallel relationships on by default: the 3.6 cf-edges fixes.
//!
//! * PE-1: a parallel row staged behind a sealed batch keeps its type
//!   pending, so its own commit advances `last_seq` and re-flags the type a
//!   compaction unflagged meanwhile.
//! * PE-2: a manifest written with `NAMIDB_PARALLEL_EDGE_META=0` stops
//!   claiming that the type's SSTs carry sidecars.
//! * PE-3: a single-node read does not fetch sidecars over its budget.
//! * PE-4: a scope's decoded rows are bounded in bytes.
//! * PE-5: the rewritten-bytes cap is charged per request.
//! * PE-6: a pair made parallel and deleted in the same batch flags nothing.
//!
//! One sequential test: the steps toggle process-wide knobs.

use std::collections::BTreeMap;
use std::sync::Arc;

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::value::Value;
use namidb_storage::sst::edges::EdgeDirection;
use namidb_storage::{
    EdgeRowPreload, EdgeWriteRecord, NamespacePaths, NodeWriteRecord, WriterSession,
};
use object_store::memory::InMemory;
use object_store::ObjectStore;

fn record(w: i64) -> EdgeWriteRecord {
    EdgeWriteRecord {
        properties: BTreeMap::from([("w".to_string(), Value::I64(w))]),
        schema_version: 1,
    }
}

fn blob(w: i64, bytes: usize) -> EdgeWriteRecord {
    let mut rec = record(w);
    rec.properties
        .insert("blob".to_string(), Value::Str("x".repeat(bytes)));
    rec
}

async fn open(store: Arc<dyn ObjectStore>, name: &str) -> WriterSession {
    let paths = NamespacePaths::new("tenants", NamespaceId::new(name).unwrap());
    WriterSession::open(store, paths).await.unwrap()
}

async fn nodes(writer: &mut WriterSession, n: usize) -> Vec<NodeId> {
    let mut ids: Vec<NodeId> = (0..n).map(|_| NodeId::new()).collect();
    ids.sort();
    for id in &ids {
        writer
            .upsert_node("A", *id, &NodeWriteRecord::default())
            .unwrap();
    }
    writer.commit_batch().await.unwrap();
    ids
}

fn flagged(writer: &WriterSession, edge_type: &str) -> bool {
    writer
        .snapshot()
        .manifest()
        .manifest
        .has_parallel_edges(edge_type)
}

fn min_reader(writer: &WriterSession) -> u32 {
    writer
        .snapshot()
        .manifest()
        .manifest
        .storage_format
        .as_ref()
        .map_or(0, |format| format.min_reader_version)
}

fn last_wal_seq(writer: &WriterSession) -> u64 {
    writer
        .snapshot()
        .manifest()
        .manifest
        .wal_segments
        .iter()
        .map(|segment| segment.seq)
        .max()
        .unwrap_or(0)
}

fn last_seq(writer: &WriterSession, edge_type: &str) -> Option<u64> {
    writer
        .snapshot()
        .manifest()
        .manifest
        .parallel_edge_meta
        .get(edge_type)
        .map(|meta| meta.last_seq)
}

async fn live(writer: &WriterSession, edge_type: &str, a: NodeId, b: NodeId) -> Vec<(u32, i64)> {
    let mut out: Vec<(u32, i64)> = writer
        .snapshot()
        .lookup_edge_instances_via_sst(edge_type, a, b)
        .await
        .unwrap()
        .into_iter()
        .map(|view| {
            let w = match view.properties.get("w") {
                Some(Value::I64(w)) => *w,
                _ => -1,
            };
            (view.ordinal, w)
        })
        .collect();
    out.sort();
    out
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

/// PE-1: rows staged behind a sealed batch.
async fn staged_behind_seal(store: Arc<dyn ObjectStore>, fails: &mut Vec<String>) {
    let mut w = open(store, "cf-edges-pe1").await;
    let ids = nodes(&mut w, 4).await;
    let (a, b, c, d) = (ids[0], ids[1], ids[2], ids[3]);
    // (a, b) holds two R: the type is flagged and maintained, in an SST.
    w.create_edge("R", a, b, &record(0), false).await.unwrap();
    w.create_edge("R", a, b, &record(1), false).await.unwrap();
    w.commit_batch().await.unwrap();
    flush(&mut w).await;
    check(fails, flagged(&w, "R"), "PE-1: the duplicate flags R");
    // Its relationships are deleted and flushed (a tombstone SST).
    for ordinal in [0, 1] {
        assert!(w.delete_edge_instance("R", a, b, ordinal).await.unwrap());
    }
    w.commit_batch().await.unwrap();
    flush(&mut w).await;

    // A batch is sealed; (c, d) gets two R behind it.
    w.upsert_node("X", NodeId::new(), &NodeWriteRecord::default())
        .unwrap();
    assert!(w.seal_commit().await.unwrap().is_some());
    w.create_edge("R", c, d, &record(0), false).await.unwrap();
    let (_, ordinal) = w.create_edge("R", c, d, &record(1), false).await.unwrap();
    check(fails, ordinal == 1, "PE-1: the second R is ordinal 1");
    w.settle_in_flight().await.unwrap();
    check(
        fails,
        w.edge_type_has_parallel_rows("R"),
        "PE-1: staged parallel row keeps R pending",
    );
    // Every committed SST of R is clean now and no unflushed segment wrote a
    // parallel row: the compaction unflags R (correct for committed state).
    compact(&mut w).await;
    let unflagged_by_compaction = !flagged(&w, "R");
    check(
        fails,
        w.edge_type_has_parallel_rows("R"),
        "PE-1: the staged row keeps R parallel for the writer after the unflag",
    );
    // The staged row's commit flags R again and moves last_seq to it.
    w.commit_batch().await.unwrap();
    let seq = last_wal_seq(&w);
    check(
        fails,
        flagged(&w, "R"),
        format!("PE-1: commit of the staged parallel row flags R (compaction unflagged: {unflagged_by_compaction})"),
    );
    check(
        fails,
        last_seq(&w, "R").is_some_and(|s| s >= seq),
        format!(
            "PE-1: last_seq {:?} must reach the commit's segment {seq}",
            last_seq(&w, "R")
        ),
    );
    check(
        fails,
        w.snapshot().count_edge_type("R").await.unwrap() == 2,
        "PE-1: count(r) is 2",
    );
    // SET of ordinal 0 keeps ordinal 1.
    w.update_edge_instance("R", c, d, 0, &record(7))
        .await
        .unwrap();
    w.commit_batch().await.unwrap();
    flush(&mut w).await;
    compact(&mut w).await;
    let got = live(&w, "R", c, d).await;
    check(
        fails,
        got == vec![(0, 7), (1, 1)],
        format!("PE-1: (c, d) holds {got:?}"),
    );
    check(
        fails,
        flagged(&w, "R"),
        "PE-1: still flagged after flush + compaction",
    );

    // Staged behind a seal without any unflag in between: last_seq moves to
    // the later commit even though the manifest already flags R.
    w.upsert_node("X", NodeId::new(), &NodeWriteRecord::default())
        .unwrap();
    assert!(w.seal_commit().await.unwrap().is_some());
    w.create_edge("R", a, b, &record(0), false).await.unwrap();
    w.create_edge("R", a, b, &record(1), false).await.unwrap();
    w.settle_in_flight().await.unwrap();
    w.commit_batch().await.unwrap();
    let seq = last_wal_seq(&w);
    check(
        fails,
        last_seq(&w, "R") == Some(seq),
        format!("PE-1: last_seq {:?} != {seq}", last_seq(&w, "R")),
    );
}

/// PE-6: made parallel and deleted again in one batch.
async fn parallel_then_deleted(store: Arc<dyn ObjectStore>, fails: &mut Vec<String>) {
    let mut w = open(store, "cf-edges-pe6").await;
    let ids = nodes(&mut w, 2).await;
    let (a, b) = (ids[0], ids[1]);
    w.create_edge("R", a, b, &record(0), false).await.unwrap();
    w.commit_batch().await.unwrap();
    let (_, ordinal) = w.create_edge("R", a, b, &record(1), false).await.unwrap();
    check(fails, ordinal == 1, "PE-6: second R is ordinal 1");
    for ordinal in [0, 1] {
        assert!(w.delete_edge_instance("R", a, b, ordinal).await.unwrap());
    }
    w.commit_batch().await.unwrap();
    check(
        fails,
        !flagged(&w, "R"),
        "PE-6: a batch ending with no parallel row flags nothing",
    );
    check(
        fails,
        min_reader(&w) == 2,
        format!("PE-6: min reader {}", min_reader(&w)),
    );
    check(
        fails,
        live(&w, "R", a, b).await.is_empty(),
        "PE-6: the pair holds nothing",
    );
    // A batch that ends parallel still flags.
    w.create_edge("R", a, b, &record(0), false).await.unwrap();
    w.create_edge("R", a, b, &record(1), false).await.unwrap();
    w.commit_batch().await.unwrap();
    check(
        fails,
        flagged(&w, "R"),
        "PE-6: a parallel final row flags R",
    );
}

/// PE-5: one request is not blamed for another's bytes.
async fn per_request_bytes(store: Arc<dyn ObjectStore>, fails: &mut Vec<String>) {
    std::env::set_var("NAMIDB_PARALLEL_EDGES_MAX_STAGED_BYTES", "100000");
    std::env::remove_var("NAMIDB_PARALLEL_EDGES_MAX_BATCH_STAGED_BYTES");
    let mut w = open(store, "cf-edges-pe5").await;
    let ids = nodes(&mut w, 40).await;
    let pairs: Vec<(NodeId, NodeId)> = (0..20).map(|i| (ids[i], ids[i + 20])).collect();
    for (i, (a, b)) in pairs.iter().enumerate() {
        w.create_edge("R", *a, *b, &blob(i as i64, 8000), false)
            .await
            .unwrap();
    }
    w.commit_batch().await.unwrap();

    // Request 1: five ~16 KB rows (~80 KB).
    let _r1 = w.begin_staged_request();
    for (a, b) in &pairs[0..5] {
        w.create_edge("R", *a, *b, &blob(100, 8000), false)
            .await
            .unwrap();
    }
    w.commit_staged_request();
    // Request 2: two more rows; the batch passes 100 KB, the request does not.
    let r2 = w.begin_staged_request();
    let mut second = Ok(());
    for (a, b) in &pairs[5..7] {
        if let Err(error) = w.create_edge("R", *a, *b, &blob(100, 8000), false).await {
            second = Err(error);
            break;
        }
    }
    match &second {
        Ok(()) => w.commit_staged_request(),
        Err(error) => {
            fails.push(format!(
                "PE-5: a small request failed for the batch's bytes: {error}"
            ));
            w.rollback_staged_request(r2);
        }
    }
    // Request 3 alone passes the cap: refused, typed, and rolled back (the
    // batch guard is raised so the request cap is what refuses it).
    std::env::set_var("NAMIDB_PARALLEL_EDGES_MAX_BATCH_STAGED_BYTES", "400000");
    let r3 = w.begin_staged_request();
    let mut refused = None;
    for (a, b) in &pairs[7..14] {
        if let Err(error) = w.create_edge("R", *a, *b, &blob(100, 8000), false).await {
            refused = Some(error);
            break;
        }
    }
    match refused {
        Some(error) => check(
            fails,
            matches!(error, namidb_storage::Error::Precondition(_))
                && error
                    .to_string()
                    .contains("NAMIDB_PARALLEL_EDGES_MAX_STAGED_BYTES"),
            format!("PE-5: over-cap request refusal {error:?}"),
        ),
        None => fails.push("PE-5: a request over the cap must be refused".into()),
    }
    w.rollback_staged_request(r3);
    // The batch-wide guard is retryable.
    std::env::set_var("NAMIDB_PARALLEL_EDGES_MAX_BATCH_STAGED_BYTES", "150000");
    let r4 = w.begin_staged_request();
    let mut backlog = None;
    for (a, b) in &pairs[14..20] {
        if let Err(error) = w.create_edge("R", *a, *b, &blob(100, 8000), false).await {
            backlog = Some(error);
            break;
        }
    }
    check(
        fails,
        matches!(backlog, Some(namidb_storage::Error::StagingBacklog { .. })),
        format!("PE-5: batch guard refusal {backlog:?}"),
    );
    w.rollback_staged_request(r4);
    std::env::remove_var("NAMIDB_PARALLEL_EDGES_MAX_BATCH_STAGED_BYTES");
    w.commit_batch().await.unwrap();
    let mut doubled = 0;
    for (a, b) in &pairs {
        if live(&w, "R", *a, *b).await.len() == 2 {
            doubled += 1;
        }
    }
    let expected = if second.is_ok() { 7 } else { 5 };
    check(
        fails,
        doubled == expected,
        format!("PE-5: {doubled} pairs doubled, want {expected}"),
    );
    // A fresh batch has the whole cap again.
    for (a, b) in &pairs[7..12] {
        w.create_edge("R", *a, *b, &blob(100, 8000), false)
            .await
            .unwrap();
    }
    w.commit_batch().await.unwrap();
    std::env::remove_var("NAMIDB_PARALLEL_EDGES_MAX_STAGED_BYTES");
}

/// PE-2: the metadata knob off and on again.
async fn meta_knob_round_trip(store: Arc<dyn ObjectStore>, fails: &mut Vec<String>) {
    let mut w = open(store, "cf-edges-pe2").await;
    let ids = nodes(&mut w, 4).await;
    let (a, b, c, d) = (ids[0], ids[1], ids[2], ids[3]);
    w.create_edge("R", a, b, &record(0), false).await.unwrap();
    w.create_edge("R", a, b, &record(1), false).await.unwrap();
    w.commit_batch().await.unwrap();
    flush(&mut w).await;
    check(fails, last_seq(&w, "R").is_some(), "PE-2: R is maintained");

    std::env::set_var("NAMIDB_PARALLEL_EDGE_META", "0");
    w.create_edge("R", c, d, &record(0), false).await.unwrap();
    w.create_edge("R", c, d, &record(1), false).await.unwrap();
    w.commit_batch().await.unwrap();
    flush(&mut w).await;
    check(
        fails,
        w.snapshot()
            .manifest()
            .manifest
            .parallel_edge_meta
            .is_empty(),
        "PE-2: a manifest written with the knob off claims no maintenance",
    );
    std::env::remove_var("NAMIDB_PARALLEL_EDGE_META");

    let count = w.snapshot().count_edge_type("R").await.unwrap();
    check(
        fails,
        count == 4,
        format!("PE-2: count after the knob round trip {count}"),
    );
    let topo = w
        .snapshot()
        .identity_edge_instances_via_sst("R", c, EdgeDirection::Forward)
        .await
        .unwrap()
        .len();
    check(
        fails,
        topo == 2,
        format!("PE-2: identity expansion of c {topo}"),
    );
    compact(&mut w).await;
    check(
        fails,
        flagged(&w, "R"),
        "PE-2: still flagged after compaction",
    );
    check(
        fails,
        last_seq(&w, "R").is_some(),
        "PE-2: adopted again after the backfill",
    );
    let count = w.snapshot().count_edge_type("R").await.unwrap();
    check(
        fails,
        count == 4,
        format!("PE-2: count after adoption {count}"),
    );
    w.update_edge_instance("R", c, d, 0, &record(9))
        .await
        .unwrap();
    w.commit_batch().await.unwrap();
    let got = live(&w, "R", c, d).await;
    check(
        fails,
        got == vec![(0, 9), (1, 1)],
        format!("PE-2: (c, d) holds {got:?}"),
    );
}

async fn expand(w: &WriterSession, a: NodeId) -> usize {
    w.snapshot()
        .identity_edge_instances_via_sst("R", a, EdgeDirection::Forward)
        .await
        .unwrap()
        .len()
}

/// PE-3: single-node reads and the sidecar fetch budget.
async fn narrow_budget(store: Arc<dyn ObjectStore>, fails: &mut Vec<String>) {
    let mut w = open(store, "cf-edges-pe3").await;
    let ids = nodes(&mut w, 2).await;
    let (a, b) = (ids[0], ids[1]);
    w.create_edge("R", a, b, &record(0), false).await.unwrap();
    w.create_edge("R", a, b, &record(1), false).await.unwrap();
    w.commit_batch().await.unwrap();
    flush(&mut w).await;
    std::env::set_var("NAMIDB_PARALLEL_EDGE_META_NARROW_MAX_BYTES", "1");
    let before = namidb_storage::parallel_meta::stats();
    let n = expand(&w, a).await;
    let after = namidb_storage::parallel_meta::stats();
    check(fails, n == 2, format!("PE-3: over budget expansion {n}"));
    check(
        fails,
        after.narrow_fallbacks == before.narrow_fallbacks + 1,
        "PE-3: a sidecar over the budget is not fetched for one node",
    );
    std::env::remove_var("NAMIDB_PARALLEL_EDGE_META_NARROW_MAX_BYTES");
    let before = namidb_storage::parallel_meta::stats();
    let n = expand(&w, a).await;
    let after = namidb_storage::parallel_meta::stats();
    check(fails, n == 2, format!("PE-3: within budget expansion {n}"));
    check(
        fails,
        after.meta_answers > before.meta_answers
            && after.narrow_fallbacks == before.narrow_fallbacks,
        "PE-3: a small sidecar answers from the metadata",
    );
    // Once cached it costs no fetch, whatever the budget.
    std::env::set_var("NAMIDB_PARALLEL_EDGE_META_NARROW_MAX_BYTES", "1");
    let before = namidb_storage::parallel_meta::stats();
    let n = expand(&w, a).await;
    let after = namidb_storage::parallel_meta::stats();
    check(fails, n == 2, format!("PE-3: cached expansion {n}"));
    check(
        fails,
        after.narrow_fallbacks == before.narrow_fallbacks
            && after.meta_answers > before.meta_answers,
        "PE-3: cached sidecars answer",
    );
    std::env::remove_var("NAMIDB_PARALLEL_EDGE_META_NARROW_MAX_BYTES");
}

/// PE-4: a preload stops at the scope's byte bound and the writes stay exact.
async fn scope_byte_bound(store: Arc<dyn ObjectStore>, fails: &mut Vec<String>) {
    let mut w = open(store, "cf-edges-pe4").await;
    let ids = nodes(&mut w, 100).await;
    let pairs: Vec<(NodeId, NodeId)> = (0..50).map(|i| (ids[i], ids[i + 50])).collect();
    for (a, b) in &pairs {
        w.create_edge("R", *a, *b, &blob(0, 2000), false)
            .await
            .unwrap();
        w.create_edge("R", *a, *b, &blob(1, 2000), false)
            .await
            .unwrap();
    }
    w.commit_batch().await.unwrap();
    flush(&mut w).await;

    std::env::set_var("NAMIDB_EDGE_ROW_SCOPE_MAX_BYTES", "40000");
    let (stops, _) = namidb_storage::edge_row_byte_bound_stats();
    let before = w.edge_row_stats();
    w.begin_edge_row_scope();
    w.preload_edge_rows(&[("R".to_string(), pairs.clone())], EdgeRowPreload::Rows)
        .await
        .unwrap();
    let hydrated = w.edge_row_stats().hydrated_rows - before.hydrated_rows;
    for (a, b) in &pairs {
        w.update_edge_instance("R", *a, *b, 1, &record(5))
            .await
            .unwrap();
    }
    w.end_edge_row_scope().unwrap();
    w.commit_batch().await.unwrap();
    std::env::remove_var("NAMIDB_EDGE_ROW_SCOPE_MAX_BYTES");
    check(
        fails,
        hydrated < pairs.len() as u64,
        format!("PE-4: the preload stops at the byte bound, hydrated {hydrated}"),
    );
    check(
        fails,
        namidb_storage::edge_row_byte_bound_stats().0 > stops,
        "PE-4: the stop is counted",
    );
    let mut exact = 0;
    for (a, b) in &pairs {
        if live(&w, "R", *a, *b).await == vec![(0, 0), (1, 5)] {
            exact += 1;
        }
    }
    check(
        fails,
        exact == pairs.len(),
        format!("PE-4: {exact} of 50 pairs exact"),
    );
}

#[tokio::test]
async fn cf_edges_fixes() {
    std::env::remove_var("NAMIDB_PARALLEL_EDGES");
    std::env::remove_var("NAMIDB_PARALLEL_EDGE_META");
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let mut fails = Vec::new();
    staged_behind_seal(store.clone(), &mut fails).await;
    parallel_then_deleted(store.clone(), &mut fails).await;
    per_request_bytes(store.clone(), &mut fails).await;
    meta_knob_round_trip(store.clone(), &mut fails).await;
    narrow_budget(store.clone(), &mut fails).await;
    scope_byte_bound(store.clone(), &mut fails).await;
    assert!(
        fails.is_empty(),
        "{} failures:\n{}",
        fails.len(),
        fails.join("\n")
    );
}

//! Relationship rows a write-operator scope still holds, at the writer's
//! boundaries (3.6 c-int2).
//!
//! * Seal / commit: the rows are settled into the batch first. When that
//!   settle fails part-way (a row over its cap), the batch must not keep the
//!   prefix that was staged: the whole uncommitted batch is dropped and the
//!   error returned, so no retry can make part of a statement durable.
//! * Applying a concurrent write set: rows of a statement that finished are
//!   in the batch and stay; only rows an unfinished (dropped) statement left
//!   in an open scope are dropped, and the parallel types only those rows
//!   introduced do not stamp the next commit.
//!
//! One sequential test: the steps toggle process-wide knobs
//! (`NAMIDB_PARALLEL_EDGES_MAX_ROW_BYTES`, `NAMIDB_EDGE_ROW_SETTLE_DROP_BATCH`).

use std::collections::BTreeMap;
use std::sync::Arc;

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::value::Value;
use namidb_storage::{
    EdgeWriteRecord, ForkOutcome, NamespacePaths, NodeWriteRecord, WriterSession,
};
use object_store::memory::InMemory;
use object_store::ObjectStore;

fn record(w: i64) -> EdgeWriteRecord {
    EdgeWriteRecord {
        properties: BTreeMap::from([("w".to_string(), Value::I64(w))]),
        schema_version: 1,
    }
}

fn big(bytes: usize) -> EdgeWriteRecord {
    EdgeWriteRecord {
        properties: BTreeMap::from([("blob".to_string(), Value::Str("x".repeat(bytes)))]),
        schema_version: 1,
    }
}

async fn open(store: Arc<dyn ObjectStore>, name: &str) -> WriterSession {
    let paths = NamespacePaths::new("tenants", NamespaceId::new(name).unwrap());
    WriterSession::open(store, paths).await.unwrap()
}

/// `n` committed nodes, sorted by id (the scope settles rows in key order).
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

async fn live(writer: &WriterSession, edge_type: &str, a: NodeId, b: NodeId) -> usize {
    writer
        .snapshot()
        .lookup_edge_instances_via_sst(edge_type, a, b)
        .await
        .unwrap()
        .len()
}

async fn node_exists(writer: &WriterSession, id: NodeId) -> bool {
    writer
        .snapshot()
        .lookup_node("X", id)
        .await
        .unwrap()
        .is_some()
}

fn format_version(writer: &WriterSession) -> u32 {
    writer
        .snapshot()
        .manifest()
        .manifest
        .storage_format
        .as_ref()
        .map_or(0, |format| format.version)
}

fn check(fails: &mut Vec<String>, ok: bool, what: impl Into<String>) {
    if !ok {
        fails.push(what.into());
    }
}

/// Stage, on `w`, an unrelated row of an earlier request (`x`) and then an
/// operator scope that is never closed (a dropped statement) holding one
/// in-cap row (`a->b`, settled first) and one over the row cap (`a->c`).
async fn stage_unfinished_scope(w: &mut WriterSession, x: NodeId, a: NodeId, b: NodeId, c: NodeId) {
    w.upsert_node("X", x, &NodeWriteRecord::default()).unwrap();
    w.begin_edge_row_scope();
    w.create_edge("R", a, b, &record(1), false).await.unwrap();
    w.create_edge("R", a, c, &big(8192), false).await.unwrap();
}

/// Item 4: a seal/commit whose settle fails part-way commits nothing of it.
async fn settle_failure_at_commit(store: Arc<dyn ObjectStore>, fails: &mut Vec<String>) {
    std::env::remove_var("NAMIDB_EDGE_ROW_SETTLE_DROP_BATCH");
    std::env::set_var("NAMIDB_PARALLEL_EDGES_MAX_ROW_BYTES", "4096");
    let mut w = open(store.clone(), "c-int2-settle").await;
    let ids = nodes(&mut w, 3).await;
    let (a, b, c) = (ids[0], ids[1], ids[2]);
    w.create_edge("R", a, b, &record(0), false).await.unwrap();
    w.create_edge("R", a, c, &record(0), false).await.unwrap();
    w.commit_batch().await.unwrap();
    let (dropped_before, _) = namidb_storage::edge_row_settle_stats();

    // commit_batch.
    let x = NodeId::new();
    stage_unfinished_scope(&mut w, x, a, b, c).await;
    check(
        fails,
        w.pending_len() == 1,
        format!("only x staged before the commit, got {}", w.pending_len()),
    );
    let error = w.commit_batch().await;
    check(
        fails,
        error.is_err(),
        "commit: the over-cap row fails the settle",
    );
    check(
        fails,
        w.pending_len() == 0,
        format!(
            "commit: no settled prefix left staged, got {} records",
            w.pending_len()
        ),
    );
    let (dropped_after, _) = namidb_storage::edge_row_settle_stats();
    check(
        fails,
        dropped_after == dropped_before + 1,
        "commit: dropped_batch counted",
    );
    // A retry (or the next statement's commit) makes nothing of it durable.
    let retried = w.commit_batch().await.unwrap();
    check(
        fails,
        matches!(retried, namidb_storage::CommitOutcome::Empty),
        "commit: the retry commits nothing",
    );
    check(
        fails,
        live(&w, "R", a, b).await == 1,
        "commit: a->b keeps its one relationship",
    );
    check(
        fails,
        live(&w, "R", a, c).await == 1,
        "commit: a->c keeps its one relationship",
    );
    check(
        fails,
        !node_exists(&w, x).await,
        "commit: the batch's other rows are not durable",
    );

    // seal_commit (the group committer's pipelined path).
    let x = NodeId::new();
    stage_unfinished_scope(&mut w, x, a, b, c).await;
    let sealed = w.seal_commit().await;
    check(
        fails,
        sealed.is_err(),
        "seal: the over-cap row fails the settle",
    );
    check(
        fails,
        w.pending_len() == 0,
        format!(
            "seal: no settled prefix left staged, got {} records",
            w.pending_len()
        ),
    );
    check(
        fails,
        w.in_flight_last_lsn().is_none(),
        "seal: nothing was sent",
    );
    let retried = w.commit_batch().await.unwrap();
    check(
        fails,
        matches!(retried, namidb_storage::CommitOutcome::Empty),
        "seal: the next commit commits nothing",
    );
    check(
        fails,
        live(&w, "R", a, b).await == 1,
        "seal: a->b keeps its one relationship",
    );
    check(
        fails,
        !node_exists(&w, x).await,
        "seal: the batch's other rows are not durable",
    );

    // The writer is healthy: an in-cap statement commits.
    w.begin_edge_row_scope();
    w.create_edge("R", a, b, &record(2), false).await.unwrap();
    w.end_edge_row_scope().unwrap();
    w.commit_batch().await.unwrap();
    check(
        fails,
        live(&w, "R", a, b).await == 2,
        "a later statement commits its relationship",
    );

    // Knob off: the earlier behaviour keeps the settled prefix staged (what
    // the fix prevents); the caller then discards it.
    std::env::set_var("NAMIDB_EDGE_ROW_SETTLE_DROP_BATCH", "0");
    let x = NodeId::new();
    stage_unfinished_scope(&mut w, x, a, b, c).await;
    check(
        fails,
        w.commit_batch().await.is_err(),
        "knob off: the settle still fails",
    );
    check(
        fails,
        w.pending_len() == 2,
        format!(
            "knob off: x and the a->b prefix stay staged, got {}",
            w.pending_len()
        ),
    );
    w.discard_batch();
    std::env::remove_var("NAMIDB_EDGE_ROW_SETTLE_DROP_BATCH");
    std::env::remove_var("NAMIDB_PARALLEL_EDGES_MAX_ROW_BYTES");
}

/// Item 5: applying a concurrent write set never drops rows of a statement
/// that finished; it drops only an unfinished statement's unstaged rows,
/// and their parallel types do not stamp the format.
async fn apply_keeps_finished_rows(store: Arc<dyn ObjectStore>, fails: &mut Vec<String>) {
    let mut w = open(store.clone(), "c-int2-apply").await;
    let ids = nodes(&mut w, 4).await;
    let (a, b, c, d) = (ids[0], ids[1], ids[2], ids[3]);
    w.create_edge("R", a, c, &record(0), false).await.unwrap();
    w.create_edge("R", b, c, &record(0), false).await.unwrap();
    w.commit_batch().await.unwrap();

    // Statement B runs on a fork: one more relationship on b->c.
    let mut fork = w.fork_for_concurrent_write().unwrap();
    fork.begin_edge_row_scope();
    fork.create_edge("R", b, c, &record(10), false)
        .await
        .unwrap();
    fork.end_edge_row_scope().unwrap();
    let set = match fork.into_concurrent_write_set().unwrap() {
        ForkOutcome::Ready(set) => set,
        ForkOutcome::Unsupported(reason) => {
            fails.push(format!("fork unsupported: {reason}"));
            return;
        }
    };

    // Statement A runs on the writer meanwhile (same group): three parallel
    // relationships on a->c, its scope closed at operator end.
    let mark_a = w.begin_staged_request();
    w.begin_edge_row_scope();
    for i in 1..=3 {
        w.create_edge("R", a, c, &record(i), false).await.unwrap();
    }
    w.end_edge_row_scope().unwrap();
    w.commit_staged_request();
    let _ = mark_a;
    let staged_a = w.pending_len();
    check(fails, staged_a >= 1, "statement A staged its row");

    // Statement B's set is applied in its own request.
    let _mark_b = w.begin_staged_request();
    let applied = w.apply_concurrent_write_set(&set).unwrap();
    check(fails, applied.is_ok(), "B's set validates (another pair)");
    w.commit_staged_request();
    check(
        fails,
        w.pending_len() > staged_a,
        "A's rows are still staged after B's apply",
    );
    w.commit_batch().await.unwrap();
    check(
        fails,
        live(&w, "R", a, c).await == 4,
        format!(
            "a->c holds A's three plus one, got {}",
            live(&w, "R", a, c).await
        ),
    );
    check(
        fails,
        live(&w, "R", b, c).await == 2,
        format!(
            "b->c holds B's one plus one, got {}",
            live(&w, "R", b, c).await
        ),
    );

    // An unfinished statement (scope left open, never staged) before an
    // apply: its rows are dropped and counted; the apply's own rows land.
    let (_, abandoned_before) = namidb_storage::edge_row_settle_stats();
    let mut fork = w.fork_for_concurrent_write().unwrap();
    fork.create_edge("R", b, d, &record(20), false)
        .await
        .unwrap();
    let ForkOutcome::Ready(set) = fork.into_concurrent_write_set().unwrap() else {
        fails.push("second fork unsupported".into());
        return;
    };
    w.begin_edge_row_scope();
    w.create_edge("R", a, c, &record(30), false).await.unwrap();
    // (dropped here: no end_edge_row_scope)
    let applied = w.apply_concurrent_write_set(&set).unwrap();
    check(fails, applied.is_ok(), "the second set validates");
    let (_, abandoned_after) = namidb_storage::edge_row_settle_stats();
    check(
        fails,
        abandoned_after == abandoned_before + 1,
        "the unfinished statement is counted",
    );
    w.commit_batch().await.unwrap();
    check(
        fails,
        live(&w, "R", a, c).await == 4,
        "the unfinished statement added nothing",
    );
    check(
        fails,
        live(&w, "R", b, d).await == 1,
        "the applied set's relationship landed",
    );

    // The unfinished statement's parallel type does not stamp the format.
    let mut plain = open(store, "c-int2-apply-format").await;
    let ids = nodes(&mut plain, 3).await;
    let (p, q, r) = (ids[0], ids[1], ids[2]);
    plain
        .create_edge("P", p, q, &record(0), false)
        .await
        .unwrap();
    plain.commit_batch().await.unwrap();
    let before = format_version(&plain);
    let mut fork = plain.fork_for_concurrent_write().unwrap();
    fork.create_edge("Q", q, r, &record(0), false)
        .await
        .unwrap();
    let ForkOutcome::Ready(set) = fork.into_concurrent_write_set().unwrap() else {
        fails.push("format fork unsupported".into());
        return;
    };
    plain.begin_edge_row_scope();
    // A duplicate on p->q: the first parallel row of type P, never staged.
    plain
        .create_edge("P", p, q, &record(1), false)
        .await
        .unwrap();
    plain.apply_concurrent_write_set(&set).unwrap().unwrap();
    plain.commit_batch().await.unwrap();
    check(
        fails,
        live(&plain, "P", p, q).await == 1,
        "p->q keeps one relationship",
    );
    check(fails, live(&plain, "Q", q, r).await == 1, "q->r landed");
    check(
        fails,
        !plain.snapshot().manifest().manifest.has_parallel_edges("P"),
        "P is not flagged by rows that were never staged",
    );
    check(
        fails,
        format_version(&plain) == before,
        format!("format unchanged ({before} -> {})", format_version(&plain)),
    );
}

#[tokio::test]
async fn unstaged_relationship_rows_at_the_writer_boundaries() {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let mut fails = Vec::new();
    settle_failure_at_commit(store.clone(), &mut fails).await;
    apply_keeps_finished_rows(store, &mut fails).await;
    assert!(fails.is_empty(), "failures:\n{}", fails.join("\n"));
}

//! Parallel relationships on by default, and cheap (3.6 c-edges), through
//! Cypher.
//!
//! One sequential test: steps toggle process-wide knobs
//! (`NAMIDB_PARALLEL_EDGES`, `NAMIDB_PARALLEL_EDGES_MAX_PER_PAIR`), so no
//! other test lives in this binary. Work is counted (snapshots, probes,
//! point reads, staged rows), never timed.

use std::collections::BTreeSet;
use std::sync::Arc;

use namidb_core::id::NamespaceId;
use namidb_query::cost::StatsCatalog;
use namidb_query::{execute, execute_write, lower, optimize, parse, Params, RuntimeValue};
use namidb_storage::{EdgeRowStats, NamespacePaths, WriterSession};
use object_store::memory::InMemory;
use object_store::ObjectStore;

async fn open(store: Arc<dyn ObjectStore>, name: &str) -> WriterSession {
    let paths = NamespacePaths::new("tenants", NamespaceId::new(name).unwrap());
    WriterSession::open(store, paths).await.unwrap()
}

async fn write(writer: &mut WriterSession, text: &str) -> namidb_query::WriteOutcome {
    let plan = lower(&parse(text).unwrap()).unwrap();
    let outcome = execute_write(&plan, writer, &Params::new())
        .await
        .unwrap_or_else(|e| panic!("{text}: {e}"));
    writer.commit_batch().await.unwrap();
    outcome
}

async fn write_err(writer: &mut WriterSession, text: &str) -> String {
    let plan = lower(&parse(text).unwrap()).unwrap();
    let error = match execute_write(&plan, writer, &Params::new()).await {
        Ok(_) => panic!("{text}: expected an error"),
        Err(error) => error.to_string(),
    };
    let _ = writer.discard_batch();
    error
}

/// `column` of every row on the unoptimized and the optimized plan; they
/// must agree as multisets.
async fn read(writer: &WriterSession, text: &str, column: &str) -> Vec<String> {
    let snap = writer.snapshot();
    let catalog = StatsCatalog::from_manifest(&snap.manifest().manifest);
    let lowered = lower(&parse(text).unwrap()).unwrap();
    let optimized = optimize(lowered.clone(), &catalog);
    let collect = |rows: Vec<namidb_query::Row>| {
        let mut out: Vec<String> = rows
            .into_iter()
            .map(|row| {
                format!(
                    "{:?}",
                    row.get(column).cloned().unwrap_or(RuntimeValue::Null)
                )
            })
            .collect();
        out.sort();
        out
    };
    let plain = collect(execute(&lowered, &snap, &Params::new()).await.unwrap());
    let fast = collect(execute(&optimized, &snap, &Params::new()).await.unwrap());
    assert_eq!(plain, fast, "{text}: plans disagree");
    fast
}

async fn count(writer: &WriterSession, text: &str) -> i64 {
    let rows = read(writer, text, "c").await;
    assert_eq!(rows.len(), 1, "{text}: {rows:?}");
    rows[0]
        .trim_start_matches("Integer(")
        .trim_end_matches(')')
        .parse()
        .unwrap_or_else(|_| panic!("{text}: {rows:?}"))
}

async fn flush(writer: &mut WriterSession) {
    let schema = writer.snapshot().manifest().manifest.schema.clone();
    writer.flush(schema).await.unwrap();
}

async fn compact(writer: &mut WriterSession) {
    let schema = writer.snapshot().manifest().manifest.schema.clone();
    writer.compact_l0(&schema).await.unwrap();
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

/// Item 1, through Cypher: a CREATE between bound, committed nodes takes one
/// batched probe per chunk; between nodes the statement creates, none; with
/// the knob off, nothing at all.
async fn create_cost(fails: &mut Vec<String>) {
    let mut w = open(Arc::new(InMemory::new()), "q-c-edges-cost").await;
    write(
        &mut w,
        "UNWIND range(1, 300) AS i CREATE (:A {k: i}), (:B {k: i})",
    )
    .await;

    let before = w.edge_row_stats();
    let out = write(
        &mut w,
        "MATCH (a:A), (b:B) WHERE a.k = b.k CREATE (a)-[:R {w: a.k}]->(b)",
    )
    .await;
    let on = delta(w.edge_row_stats(), before);
    if out.edges_created != 300 {
        fails.push(format!("created {}", out.edges_created));
    }
    if !(on.snapshots == 1 && on.probe_batches == 1 && on.probed_pairs == 300) {
        fails.push(format!("bound endpoints: one batched probe, got {on:?}"));
    }
    if on.point_reads != 0 || on.hydrated_rows != 0 {
        fails.push(format!(
            "bound endpoints: no point read, nothing hydrated, got {on:?}"
        ));
    }

    let before = w.edge_row_stats();
    let out = write(
        &mut w,
        "UNWIND range(1, 300) AS i CREATE (:X {k: i})-[:R]->(:Y {k: i})",
    )
    .await;
    let fresh = delta(w.edge_row_stats(), before);
    if out.edges_created != 300 || fresh != EdgeRowStats::default() {
        fails.push(format!("fresh endpoints: no edge-row work, got {fresh:?}"));
    }

    std::env::set_var("NAMIDB_PARALLEL_EDGES", "0");
    let before = w.edge_row_stats();
    write(
        &mut w,
        "MATCH (a:A), (b:B) WHERE a.k = b.k CREATE (a)-[:S]->(b)",
    )
    .await;
    let off = delta(w.edge_row_stats(), before);
    if off != EdgeRowStats::default() {
        fails.push(format!(
            "knob off: the 3.5.5 blind upsert reads nothing, got {off:?}"
        ));
    }
    std::env::remove_var("NAMIDB_PARALLEL_EDGES");
    if w.snapshot().manifest().manifest.has_parallel_edges("R") {
        fails.push("no duplicate yet: R must not be flagged".into());
    }

    // DMS-5: SET r and DELETE r on a flagged type: one snapshot per chunk.
    write(
        &mut w,
        "MATCH (a:A), (b:B) WHERE a.k = b.k AND a.k <= 100 CREATE (a)-[:R {w: 0}]->(b)",
    )
    .await;
    flush(&mut w).await;
    let before = w.edge_row_stats();
    let out = write(&mut w, "MATCH (:A)-[r:R]->(:B) SET r.w = 7").await;
    let set = delta(w.edge_row_stats(), before);
    if out.properties_set != 400 {
        fails.push(format!("SET touched {}", out.properties_set));
    }
    // 100 parallel pairs restaged once each; the 200 single ones are
    // written as plain rows directly.
    if !(set.snapshots == 1 && set.point_reads == 0 && set.rows_staged == 100) {
        fails.push(format!(
            "SET r: one snapshot, one row per parallel pair, got {set:?}"
        ));
    }
    let before = w.edge_row_stats();
    let out = write(&mut w, "MATCH (a:A)-[r:R]->(:B) WHERE a.k <= 50 DELETE r").await;
    let del = delta(w.edge_row_stats(), before);
    if out.edges_deleted != 100 {
        fails.push(format!("DELETE removed {}", out.edges_deleted));
    }
    if !(del.snapshots == 1 && del.point_reads == 0 && del.rows_staged == 50) {
        fails.push(format!(
            "DELETE r: one snapshot, one row per pair, got {del:?}"
        ));
    }
    let c = count(&w, "MATCH (:A)-[r:R]->(:B) RETURN count(r) AS c").await;
    if c != 300 {
        fails.push(format!("after DELETE: {c}"));
    }
    let out = write(&mut w, "MATCH (a:A) WHERE a.k = 60 DETACH DELETE a").await;
    if out.edges_deleted != 3 {
        // 2 x R (60 <= 100) + 1 x S.
        fails.push(format!("DETACH DELETE removed {}", out.edges_deleted));
    }
}

/// Item 2 through Cypher: many parallel CREATEs on one pair in one
/// statement stage the row once, and the per-pair cap is a typed error.
async fn one_pair(fails: &mut Vec<String>) {
    let mut w = open(Arc::new(InMemory::new()), "q-c-edges-fmt2").await;
    write(&mut w, "CREATE (:A {k: 1}), (:B {k: 1})").await;
    let before = w.edge_row_stats();
    let out = write(
        &mut w,
        "MATCH (a:A), (b:B) UNWIND range(1, 2000) AS i CREATE (a)-[:R {i: i}]->(b)",
    )
    .await;
    let staged = delta(w.edge_row_stats(), before);
    if out.edges_created != 2000 || staged.rows_staged != 1 {
        fails.push(format!(
            "2000 on one pair: created {}, staged {staged:?}",
            out.edges_created
        ));
    }
    let ids = read(&w, "MATCH (:A)-[r:R]->(:B) RETURN id(r) AS c", "c").await;
    let distinct: BTreeSet<&String> = ids.iter().collect();
    if ids.len() != 2000 || distinct.len() != 2000 {
        fails.push(format!(
            "ids: {} rows, {} distinct",
            ids.len(),
            distinct.len()
        ));
    }
    std::env::set_var("NAMIDB_PARALLEL_EDGES_MAX_PER_PAIR", "2010");
    let error = write_err(
        &mut w,
        "MATCH (a:A), (b:B) UNWIND range(1, 20) AS i CREATE (a)-[:R]->(b)",
    )
    .await;
    std::env::remove_var("NAMIDB_PARALLEL_EDGES_MAX_PER_PAIR");
    if !error.contains("relationship limit reached") {
        fails.push(format!("cap error: {error}"));
    }
    let c = count(&w, "MATCH (:A)-[r:R]->(:B) RETURN count(r) AS c").await;
    if c != 2000 {
        fails.push(format!("the refused statement left {c} relationships"));
    }
}

/// Item 6: semantics through restart, flush and compaction.
async fn semantics(fails: &mut Vec<String>) {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let mut w = open(store.clone(), "q-c-edges-sem").await;
    write(&mut w, "CREATE (:A {k: 1}), (:B {k: 1}), (:C {k: 1})").await;
    for weight in [1, 2, 3] {
        write(
            &mut w,
            &format!("MATCH (a:A), (b:B) CREATE (a)-[:R {{w: {weight}}}]->(b)"),
        )
        .await;
    }
    write(&mut w, "MATCH (b:B), (c:C) CREATE (b)-[:R {w: 10}]->(c)").await;

    async fn check_all(
        w: &WriterSession,
        stage: &str,
        fails: &mut Vec<String>,
        ids: &mut Option<Vec<String>>,
    ) {
        let checks: [(&str, i64); 7] = [
            ("MATCH ()-[r:R]->() RETURN count(r) AS c", 4),
            ("MATCH (:A)-[r:R]->(:B) RETURN count(*) AS c", 3),
            ("MATCH (:B)<-[r:R]-(:A) RETURN count(r) AS c", 3),
            ("MATCH (a:A)-[:R*1..2]->(x) RETURN count(*) AS c", 6),
            ("MATCH (a:A)-[:R]->(b)-[:R]->(c) RETURN count(*) AS c", 3),
            (
                "MATCH (a:A)-[r:R]->() WITH a, count(r) AS n RETURN n AS c",
                3,
            ),
            (
                "MATCH (a:A) WHERE exists((a)-[:R]->(:B)) RETURN count(a) AS c",
                1,
            ),
        ];
        for (query, want) in checks {
            let got = count(w, query).await;
            if got != want {
                fails.push(format!("{stage}: {query} = {got}, want {want}"));
            }
        }
        let scanned = read(w, "MATCH ()-[r:R]->() RETURN r.w AS c", "c")
            .await
            .len();
        if scanned != 4 {
            fails.push(format!("{stage}: full scan sees {scanned}"));
        }
        let got = read(w, "MATCH (:A)-[r:R]->(:B) RETURN elementId(r) AS c", "c").await;
        match ids {
            Some(previous) if *previous != got => {
                fails.push(format!("{stage}: ids changed {previous:?} -> {got:?}"))
            }
            Some(_) => {}
            None => {
                let distinct: BTreeSet<&String> = got.iter().collect();
                if distinct.len() != 3 {
                    fails.push(format!("{stage}: ids not distinct {got:?}"));
                }
                *ids = Some(got);
            }
        }
    }
    let mut ids = None;
    check_all(&w, "memtable", fails, &mut ids).await;
    flush(&mut w).await;
    check_all(&w, "flushed", fails, &mut ids).await;
    compact(&mut w).await;
    check_all(&w, "compacted", fails, &mut ids).await;
    drop(w);
    let mut w = open(store.clone(), "q-c-edges-sem").await;
    check_all(&w, "reopened", fails, &mut ids).await;

    // MERGE matches every parallel relationship, creates when none fits.
    let out = write(&mut w, "MATCH (a:A), (b:B) MERGE (a)-[r:R]->(b) RETURN r").await;
    if (out.edges_created, out.rows.len()) != (0, 3) {
        fails.push(format!(
            "MERGE: created {}, rows {}",
            out.edges_created,
            out.rows.len()
        ));
    }
    let out = write(
        &mut w,
        "MATCH (a:A), (b:B) MERGE (a)-[r:R {w: 9}]->(b) RETURN r",
    )
    .await;
    if out.edges_created != 1 {
        fails.push(format!("MERGE w=9 created {}", out.edges_created));
    }
    // SET and DELETE touch exactly one relationship.
    let out = write(&mut w, "MATCH (:A)-[r:R]->(:B) WHERE r.w = 2 SET r.w = 20").await;
    if out.properties_set != 1 {
        fails.push(format!("SET touched {}", out.properties_set));
    }
    let out = write(&mut w, "MATCH (:A)-[r:R {w: 1}]->(:B) DELETE r").await;
    if out.edges_deleted != 1 {
        fails.push(format!("DELETE removed {}", out.edges_deleted));
    }
    let weights = read(&w, "MATCH (:A)-[r:R]->(:B) RETURN r.w AS c", "c").await;
    if weights != ["Integer(20)", "Integer(3)", "Integer(9)"] {
        fails.push(format!("weights {weights:?}"));
    }
    flush(&mut w).await;
    compact(&mut w).await;
    let c = count(&w, "MATCH (:A)-[r:R]->(:B) RETURN count(r) AS c").await;
    if c != 3 {
        fails.push(format!("after compaction {c}"));
    }
    // DETACH DELETE removes (and counts) every relationship of the node.
    let out = write(&mut w, "MATCH (b:B) DETACH DELETE b").await;
    if (out.nodes_deleted, out.edges_deleted) != (1, 4) {
        fails.push(format!(
            "DETACH DELETE: {} nodes, {} relationships",
            out.nodes_deleted, out.edges_deleted
        ));
    }
    let c = count(&w, "MATCH ()-[r:R]->() RETURN count(r) AS c").await;
    if c != 0 {
        fails.push(format!("after DETACH DELETE {c}"));
    }
}

/// Run `plan` on `fork` and take its write set (the server's optimistic
/// phase: the fork stages, the writer applies).
async fn fork_set(
    plan: &namidb_query::LogicalPlan,
    fork: WriterSession,
) -> Result<namidb_storage::ConcurrentWriteSet, String> {
    use namidb_query::exec::concurrent::{run_in_fork, ConcurrentRun};
    match run_in_fork(plan, fork, &Params::new(), None).await {
        ConcurrentRun::Ready { set, .. } => Ok(set),
        ConcurrentRun::Fallback { reason } => Err(format!("fallback: {reason}")),
        ConcurrentRun::Failed { error, .. } => Err(format!("failed: {error}")),
    }
}

/// Item 6: concurrent writers on one pair. Two forks create next to the
/// same relationship; the second conflicts and is re-run on a fresh fork.
async fn concurrent(fails: &mut Vec<String>) {
    let mut w = open(Arc::new(InMemory::new()), "q-c-edges-fork").await;
    write(&mut w, "CREATE (:A {k: 1})-[:R {w: 0}]->(:B {k: 1})").await;
    let stmt = "MATCH (a:A), (b:B) CREATE (a)-[:R {w: 1}]->(b)";
    let plan = lower(&parse(stmt).unwrap()).unwrap();
    // A fork stages only (it can never commit): run the statement through
    // the concurrent-write path, as the server does.
    let mut sets = Vec::new();
    for _ in 0..2 {
        let fork = w.fork_for_concurrent_write().unwrap();
        match fork_set(&plan, fork).await {
            Ok(set) => sets.push(set),
            Err(reason) => {
                fails.push(format!("fork: {reason}"));
                return;
            }
        }
    }
    let first = w.apply_concurrent_write_set(&sets[0]).unwrap();
    let second = w.apply_concurrent_write_set(&sets[1]).unwrap();
    if first.is_err() || second.is_ok() {
        fails.push(format!("first {first:?}, second {second:?}"));
    }
    w.commit_batch().await.unwrap();
    // The conflicting statement re-runs on a fresh fork.
    let fork = w.fork_for_concurrent_write().unwrap();
    match fork_set(&plan, fork).await {
        Ok(set) => {
            if w.apply_concurrent_write_set(&set).unwrap().is_err() {
                fails.push("re-run conflicted".into());
            }
        }
        Err(reason) => fails.push(format!("re-run fork: {reason}")),
    }
    w.commit_batch().await.unwrap();
    let ids = read(&w, "MATCH (:A)-[r:R]->(:B) RETURN elementId(r) AS c", "c").await;
    let distinct: BTreeSet<&String> = ids.iter().collect();
    if ids.len() != 3 || distinct.len() != 3 {
        fails.push(format!("concurrent: {ids:?}"));
    }
}

#[tokio::test]
async fn parallel_relationships_default_on_through_cypher() {
    std::env::remove_var("NAMIDB_PARALLEL_EDGES");
    let mut fails = Vec::new();
    create_cost(&mut fails).await;
    one_pair(&mut fails).await;
    semantics(&mut fails).await;
    concurrent(&mut fails).await;
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

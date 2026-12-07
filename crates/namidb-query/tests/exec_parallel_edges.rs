//! Parallel relationships (several of one type between the same two nodes)
//! and relationship-property indexes.
//!
//! Every read is checked on the unoptimized plan (plain scan + expand) and on
//! the optimized plan with the store's own catalog, before a flush (memtable),
//! after a flush (SSTs) and after a compaction.

use std::collections::BTreeSet;
use std::sync::Arc;

use namidb_core::id::NamespaceId;
use namidb_query::cost::StatsCatalog;
use namidb_query::{execute, execute_write, lower, optimize, parse, Params, RuntimeValue};
use namidb_storage::{NamespacePaths, WriterSession};
use object_store::memory::InMemory;
use object_store::ObjectStore;

/// Parallel relationships are on by default (`NAMIDB_PARALLEL_EDGES`, 3.6
/// c-edges). Every test in this binary wants them on whatever the
/// environment says, so the process-wide knob is set once before any writer
/// opens.
fn parallel_edges_on() {
    static ON: std::sync::Once = std::sync::Once::new();
    ON.call_once(|| std::env::set_var("NAMIDB_PARALLEL_EDGES", "1"));
}

async fn open(name: &str) -> WriterSession {
    parallel_edges_on();
    // Node key columns (format 4) have their own gate; the stamps checked
    // here are the relationship features'.
    namidb_storage::sst::nodes::property_pages::set_node_key_columns_for_tests(Some(false));
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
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

/// Rows of `text` as `column` values, on both plans; asserts they agree
/// (as multisets) and returns the optimized plan's.
async fn read(writer: &WriterSession, text: &str, column: &str) -> Vec<RuntimeValue> {
    let snap = writer.snapshot();
    let catalog = StatsCatalog::from_manifest(&snap.manifest().manifest);
    let lowered = lower(&parse(text).unwrap()).unwrap();
    let optimized = optimize(lowered.clone(), &catalog);
    let collect = |rows: Vec<namidb_query::Row>| {
        rows.into_iter()
            .map(|row| row.get(column).cloned().unwrap_or(RuntimeValue::Null))
            .collect::<Vec<_>>()
    };
    let plain = collect(execute(&lowered, &snap, &Params::new()).await.unwrap());
    let fast = collect(execute(&optimized, &snap, &Params::new()).await.unwrap());
    let key = |v: &Vec<RuntimeValue>| {
        let mut k: Vec<String> = v.iter().map(|x| format!("{x:?}")).collect();
        k.sort();
        k
    };
    assert_eq!(key(&plain), key(&fast), "{text}: plans disagree");
    fast
}

async fn count(writer: &WriterSession, text: &str) -> i64 {
    match read(writer, text, "c").await.as_slice() {
        [RuntimeValue::Integer(n)] => *n,
        other => panic!("{text}: {other:?}"),
    }
}

async fn flush(writer: &mut WriterSession) {
    let schema = writer.snapshot().manifest().manifest.schema.clone();
    writer.flush(schema).await.unwrap();
}

async fn compact(writer: &mut WriterSession) {
    let schema = writer.snapshot().manifest().manifest.schema.clone();
    writer.compact_l0(&schema).await.unwrap();
}

async fn two_parallel(name: &str) -> WriterSession {
    let mut w = open(name).await;
    write(&mut w, "CREATE (:A {k: 1}), (:B {k: 2})").await;
    for weight in [1, 2] {
        let out = write(
            &mut w,
            &format!("MATCH (a:A), (b:B) CREATE (a)-[:R {{w: {weight}}}]->(b)"),
        )
        .await;
        assert_eq!(out.edges_created, 1);
    }
    w
}

async fn assert_two_parallel(w: &WriterSession) {
    assert_eq!(
        count(w, "MATCH (:A)-[r:R]->(:B) RETURN count(r) AS c").await,
        2
    );
    assert_eq!(count(w, "MATCH ()-[r:R]->() RETURN count(*) AS c").await, 2);
    assert_eq!(
        count(w, "MATCH (:B)<-[r:R]-(:A) RETURN count(*) AS c").await,
        2
    );
    let ids = read(w, "MATCH (:A)-[r:R]->(:B) RETURN id(r) AS c", "c").await;
    let ids: BTreeSet<String> = ids.iter().map(|v| format!("{v:?}")).collect();
    assert_eq!(ids.len(), 2, "id(r) must tell parallel relationships apart");
    let eids = read(w, "MATCH (:A)-[r:R]->(:B) RETURN elementId(r) AS c", "c").await;
    let eids: BTreeSet<String> = eids.iter().map(|v| format!("{v:?}")).collect();
    assert_eq!(eids.len(), 2);
    let weights = read(w, "MATCH (:A)-[r:R]->(:B) RETURN r.w AS c", "c").await;
    let mut weights: Vec<String> = weights.iter().map(|v| format!("{v:?}")).collect();
    weights.sort();
    assert_eq!(weights, ["Integer(1)", "Integer(2)"]);
    // Existence is still one answer per anchor.
    assert_eq!(
        count(
            w,
            "MATCH (a:A) WHERE exists((a)-[:R]->(:B)) RETURN count(a) AS c"
        )
        .await,
        1
    );
    // Trails over two parallel relationships: a-r1-b, a-r2-b, a-r1-b-r2-a,
    // a-r2-b-r1-a. A relationship never repeats on one path.
    assert_eq!(
        count(w, "MATCH (a:A)-[:R*1..3]-(x) RETURN count(*) AS c").await,
        4
    );
    // Two hops may not reuse a relationship, but may use both.
    assert_eq!(
        count(
            w,
            "MATCH (a:A)-[r1:R]->(b:B)<-[r2:R]-(a2:A) RETURN count(*) AS c"
        )
        .await,
        2
    );
}

#[tokio::test]
async fn second_create_adds_a_parallel_relationship() {
    let mut w = two_parallel("fedge-create").await;
    assert_two_parallel(&w).await;
    // An inline map on an OPTIONAL relationship filters it, keeping the row.
    assert_eq!(
        count(
            &w,
            "MATCH (a:A) OPTIONAL MATCH (a)-[r:R {w: 99}]->(b) RETURN count(r) AS c"
        )
        .await,
        0
    );
    assert_eq!(
        count(
            &w,
            "MATCH (a:A) OPTIONAL MATCH (a)-[r:R {w: 2}]->(b) RETURN count(r) AS c"
        )
        .await,
        1
    );
    assert_eq!(
        count(
            &w,
            "MATCH (a:A) OPTIONAL MATCH (a)-[r:R {w: 99}]->(b) RETURN count(*) AS c"
        )
        .await,
        1
    );
    let manifest = w.snapshot().manifest().manifest.clone();
    assert!(manifest.has_parallel_edges("R"));
    assert_eq!(
        manifest.storage_format.as_ref().unwrap().min_reader_version,
        3
    );
    flush(&mut w).await;
    assert_two_parallel(&w).await;
    // A third, after a flush, lands next to the persisted pair.
    write(&mut w, "MATCH (a:A), (b:B) CREATE (a)-[:R {w: 3}]->(b)").await;
    assert_eq!(
        count(&w, "MATCH (:A)-[r:R]->(:B) RETURN count(r) AS c").await,
        3
    );
    flush(&mut w).await;
    compact(&mut w).await;
    assert_eq!(
        count(&w, "MATCH (:A)-[r:R]->(:B) RETURN count(r) AS c").await,
        3
    );
}

#[tokio::test]
async fn delete_and_set_touch_exactly_one_relationship() {
    let mut w = two_parallel("fedge-delete").await;
    flush(&mut w).await;
    let out = write(&mut w, "MATCH (:A)-[r:R]->(:B) WHERE r.w = 2 SET r.w = 5").await;
    assert_eq!(out.properties_set, 1);
    let weights = read(&w, "MATCH (:A)-[r:R]->(:B) RETURN r.w AS c", "c").await;
    let mut weights: Vec<String> = weights.iter().map(|v| format!("{v:?}")).collect();
    weights.sort();
    assert_eq!(weights, ["Integer(1)", "Integer(5)"]);
    // Inline relationship properties filter the match.
    let out = write(&mut w, "MATCH (:A)-[r:R {w: 1}]->(:B) DELETE r").await;
    assert_eq!(out.edges_deleted, 1);
    let left = read(&w, "MATCH (:A)-[r:R]->(:B) RETURN r.w AS c", "c").await;
    assert_eq!(left, vec![RuntimeValue::Integer(5)]);
    flush(&mut w).await;
    compact(&mut w).await;
    let left = read(&w, "MATCH (:A)-[r:R]->(:B) RETURN r.w AS c", "c").await;
    assert_eq!(left, vec![RuntimeValue::Integer(5)]);
    // Deleting the last one leaves no relationship behind.
    let out = write(&mut w, "MATCH (:A)-[r:R]->(:B) DELETE r").await;
    assert_eq!(out.edges_deleted, 1);
    assert_eq!(
        count(&w, "MATCH ()-[r:R]->() RETURN count(*) AS c").await,
        0
    );
}

#[tokio::test]
async fn merge_matches_and_detach_delete_removes_all() {
    let mut w = two_parallel("fedge-merge").await;
    let out = write(&mut w, "MATCH (a:A), (b:B) MERGE (a)-[r:R]->(b) RETURN r").await;
    assert_eq!(
        out.edges_created, 0,
        "MERGE matches an existing relationship"
    );
    assert_eq!(out.rows.len(), 2, "one row per matching relationship");
    let out = write(
        &mut w,
        "MATCH (a:A), (b:B) MERGE (a)-[r:R {w: 2}]->(b) RETURN r",
    )
    .await;
    assert_eq!((out.edges_created, out.rows.len()), (0, 1));
    let out = write(
        &mut w,
        "MATCH (a:A), (b:B) MERGE (a)-[r:R {w: 9}]->(b) RETURN r",
    )
    .await;
    assert_eq!(
        out.edges_created, 1,
        "no relationship with w = 9: MERGE creates"
    );
    assert_eq!(
        count(&w, "MATCH (:A)-[r:R]->(:B) RETURN count(r) AS c").await,
        3
    );
    flush(&mut w).await;
    let out = write(&mut w, "MATCH (b:B) DETACH DELETE b").await;
    assert_eq!(out.nodes_deleted, 1);
    assert_eq!(
        count(&w, "MATCH ()-[r:R]->() RETURN count(*) AS c").await,
        0
    );
    assert_eq!(count(&w, "MATCH (a:A)-[]-() RETURN count(*) AS c").await, 0);
}

#[tokio::test]
async fn a_single_relationship_per_pair_keeps_the_old_layout() {
    let mut w = open("fedge-single").await;
    write(&mut w, "CREATE (:A {k: 1})-[:R {w: 1}]->(:B {k: 2})").await;
    flush(&mut w).await;
    let manifest = w.snapshot().manifest().manifest.clone();
    assert!(!manifest.has_parallel_edges("R"));
    let format = manifest.storage_format.clone().unwrap();
    assert_eq!((format.version, format.min_reader_version), (2, 2));
    let json = serde_json::to_string(&*manifest).unwrap();
    assert!(!json.contains("parallel_edge_types"), "{json}");
    assert!(!json.contains("relationship_indexes"), "{json}");
    let ids = read(&w, "MATCH ()-[r:R]->() RETURN elementId(r) AS c", "c").await;
    match ids.as_slice() {
        [RuntimeValue::String(id)] => assert!(!id.contains('#'), "{id}"),
        other => panic!("{other:?}"),
    }
}

// ── Relationship-property indexes ──────────────────────────────────────

const NODES: i64 = 12;

/// `NODES` A-nodes and B-nodes; A_i -[:R {w: i % 4}]-> B_j for j in i..i+3,
/// plus a parallel second relationship with `w: 100 + i` on (A_i, B_i).
async fn indexed_graph(w: &mut WriterSession) {
    write(
        w,
        &format!(
            "UNWIND range(0, {}) AS i CREATE (:A {{k: i}}), (:B {{k: i}})",
            NODES - 1
        ),
    )
    .await;
    write(
        w,
        "MATCH (a:A), (b:B) WHERE b.k >= a.k AND b.k < a.k + 3 \
         CREATE (a)-[:R {w: a.k % 4, tag: 'x' + toString(a.k)}]->(b)",
    )
    .await;
    write(
        w,
        "MATCH (a:A), (b:B) WHERE a.k = b.k CREATE (a)-[:R {w: 100 + a.k}]->(b)",
    )
    .await;
}

const INDEXED_QUERIES: &[&str] = &[
    "MATCH (a)-[r:R]->(b) WHERE r.w = 2 RETURN a.k * 100 + b.k AS c",
    "MATCH (a)-[r:R {w: 3}]->(b) RETURN a.k * 100 + b.k AS c",
    "MATCH (a:A)-[:R {w: 1}]->(b:B) RETURN a.k * 100 + b.k AS c",
    "MATCH (b)<-[r:R]-(a) WHERE r.w IN [0, 105, 999] RETURN a.k * 100 + b.k AS c",
    "MATCH (a)-[r:R]-(b) WHERE r.w >= 103 AND r.w < 106 RETURN a.k * 100 + b.k AS c",
    "MATCH (a)-[r:R]->(b) WHERE r.w > 1 RETURN a.k * 100 + b.k AS c",
    "MATCH (a)-[r:R]->(b) WHERE r.tag = 'x5' RETURN a.k * 100 + b.k AS c",
    "MATCH (a)-[r:R]->(b) WHERE r.w = 'nope' RETURN a.k * 100 + b.k AS c",
    "MATCH (a)-[r:R]->(b) WHERE r.w = null RETURN a.k * 100 + b.k AS c",
];

async fn check_indexed_queries(w: &WriterSession) {
    for q in INDEXED_QUERIES {
        // `read` asserts index plan == scan plan.
        read(w, q, "c").await;
    }
    let hits = read(w, INDEXED_QUERIES[0], "c").await.len();
    assert!(hits > 0);
}

fn uses_index(w: &WriterSession, q: &str) -> bool {
    let snap = w.snapshot();
    let catalog = StatsCatalog::from_manifest(&snap.manifest().manifest);
    let plan = optimize(lower(&parse(q).unwrap()).unwrap(), &catalog);
    format!("{plan:?}").contains("rel_index_endpoints")
}

#[tokio::test]
async fn relationship_index_answers_like_the_scan() {
    let mut w = open("fedge-rix").await;
    w.create_relationship_index_named(None, "R", "w", false)
        .await
        .unwrap();
    w.create_relationship_index_named(Some("rix_tag"), "R", "tag", false)
        .await
        .unwrap();
    assert!(w
        .create_relationship_index_named(None, "R", "w", false)
        .await
        .is_err());
    w.create_relationship_index_named(None, "R", "w", true)
        .await
        .unwrap();
    let manifest = w.snapshot().manifest().manifest.clone();
    assert_eq!(
        manifest.storage_format.as_ref().unwrap().min_reader_version,
        3
    );
    indexed_graph(&mut w).await;
    assert!(uses_index(&w, INDEXED_QUERIES[0]));
    check_indexed_queries(&w).await;
    flush(&mut w).await;
    let (served_before, _, _) = namidb_storage::rel_index::stats();
    check_indexed_queries(&w).await;
    let (served_after, _, _) = namidb_storage::rel_index::stats();
    assert!(
        served_after > served_before,
        "the index must serve after a flush"
    );
    // Maintained on write and delete.
    write(
        &mut w,
        "MATCH (:A {k: 2})-[r:R {w: 2}]->(:B {k: 3}) SET r.w = 7",
    )
    .await;
    write(&mut w, "MATCH (:A {k: 6})-[r:R]->(:B {k: 6}) DELETE r").await;
    write(
        &mut w,
        "MATCH (a:A {k: 0}), (b:B {k: 11}) CREATE (a)-[:R {w: 2}]->(b)",
    )
    .await;
    check_indexed_queries(&w).await;
    assert_eq!(
        count(&w, "MATCH ()-[r:R]->() WHERE r.w = 7 RETURN count(*) AS c").await,
        1
    );
    flush(&mut w).await;
    check_indexed_queries(&w).await;
    compact(&mut w).await;
    check_indexed_queries(&w).await;
    // Dropped: the planner scans again.
    assert!(w
        .drop_relationship_index("rix_tag")
        .await
        .unwrap()
        .is_some());
    assert!(w
        .drop_relationship_index("rix_tag")
        .await
        .unwrap()
        .is_none());
    assert!(!uses_index(&w, INDEXED_QUERIES[6]));
    check_indexed_queries(&w).await;
}

#[tokio::test]
async fn relationship_index_over_existing_data_is_backfilled_by_compaction() {
    let mut w = open("fedge-rix-backfill").await;
    indexed_graph(&mut w).await;
    flush(&mut w).await;
    w.create_relationship_index_named(None, "R", "w", false)
        .await
        .unwrap();
    // Older SSTs have no sidecar: the lookup declines, results stay exact.
    check_indexed_queries(&w).await;
    let has_sidecars = |w: &WriterSession| {
        let manifest = w.snapshot().manifest().manifest.clone();
        manifest
            .ssts
            .iter()
            .filter(|d| d.kind == namidb_storage::manifest::SstKind::EdgesFwd)
            .all(|d| {
                d.equality_property_indices
                    .iter()
                    .any(|i| i.property == namidb_storage::rel_index::descriptor_property("w"))
            })
    };
    assert!(!has_sidecars(&w));
    // A building index is not planned: its lookups would all decline to
    // the slower seek fallback.
    assert!(!uses_index(&w, INDEXED_QUERIES[0]));
    compact(&mut w).await;
    assert!(
        has_sidecars(&w),
        "compaction must build the missing sidecars"
    );
    assert!(uses_index(&w, INDEXED_QUERIES[0]));
    let (served_before, _, _) = namidb_storage::rel_index::stats();
    check_indexed_queries(&w).await;
    assert!(namidb_storage::rel_index::stats().0 > served_before);
}

#[test]
fn relationship_index_ddl_parses() {
    for text in [
        "CREATE INDEX rix FOR ()-[r:R]-() ON (r.w)",
        "CREATE INDEX rix IF NOT EXISTS FOR ()-[r:R]->() ON (r.w)",
        "CREATE INDEX FOR ()<-[r:R]-() ON (r.w)",
    ] {
        let q = parse(text).unwrap();
        let c = q.as_create_index().unwrap_or_else(|| panic!("{text}"));
        assert!(c.relationship, "{text}");
        assert_eq!(c.label.name, "R");
        assert_eq!(c.properties[0].name, "w");
        let round = parse(&c.to_string()).unwrap();
        assert!(round.as_create_index().unwrap().relationship);
    }
    let node = parse("CREATE INDEX FOR (n:A) ON (n.k)").unwrap();
    assert!(!node.as_create_index().unwrap().relationship);
    assert!(parse("CREATE INDEX FOR ()-[r:R]-() ON (r.a, r.b)").is_err());
}

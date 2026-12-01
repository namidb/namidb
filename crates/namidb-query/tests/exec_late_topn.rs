//! Late-hydrated `TopN` over a label scan (3.6 batch R, item 1e):
//! `MATCH (d:Doc) [WHERE ...] RETURN d ORDER BY <key over d> SKIP s LIMIT l`
//! reads only the key columns, keeps a heap bounded by `s + l` and hydrates
//! only the window.
//!
//! Every shape runs with the path on and off (`NAMIDB_LATE_TOPN=legacy`,
//! flipped per thread) on the flat and factorised executors, and the rows
//! must be identical, tie order included, over disjoint, overlapping
//! (two L0 flushes + memtable) and compacted generations, with another label
//! sharing the property names in the same SSTs, missing keys, ties, deletes,
//! label moves and pushed predicates. Plus the routes taken / not taken, a
//! deep page of whole nodes under a small memory budget, and the deadline.

// Tests serialise on a process-wide std mutex (they share env knobs and
// counters) and each runs on its own current-thread runtime, so holding
// the guard across awaits only orders whole tests.
#![allow(clippy::await_holding_lock)]

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard};

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::schema::{DataType, LabelDef, PropertyDef, Schema, SchemaBuilder};
use namidb_core::value::Value as CoreValue;
use namidb_query::exec::late_topn::set_late_topn_for_tests;
use namidb_query::{
    execute, execute_factor_path, execute_with_limits, lower, optimize, parse, with_query_memory,
    ExecError, Params, QueryMemoryBudget, Row, RuntimeValue, StatsCatalog,
};
use namidb_storage::row_route::{row, RowRoute};
use namidb_storage::{NamespacePaths, NodeWriteRecord, WriterSession};
use object_store::memory::InMemory;

static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> MutexGuard<'static, ()> {
    SERIAL
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Restores the process setting when dropped, even on panic.
struct Late;

impl Late {
    fn set(on: bool) -> Self {
        set_late_topn_for_tests(Some(on));
        Late
    }
}

impl Drop for Late {
    fn drop(&mut self) {
        set_late_topn_for_tests(None);
    }
}

fn label(name: &str) -> LabelDef {
    LabelDef {
        name: name.into(),
        properties: vec![
            PropertyDef::new("id", DataType::Utf8, true)
                .unwrap()
                .with_indexed(true),
            PropertyDef::new("k", DataType::Int64, true).unwrap(),
            PropertyDef::new("text", DataType::Utf8, true).unwrap(),
        ],
    }
}

fn schema() -> Schema {
    SchemaBuilder::new()
        .label(label("Doc"))
        .unwrap()
        .label(label("Item"))
        .unwrap()
        .build()
}

fn record(id: &str, k: Option<i64>, text_bytes: usize) -> NodeWriteRecord {
    let mut properties = BTreeMap::new();
    properties.insert("id".into(), CoreValue::Str(id.into()));
    if let Some(k) = k {
        properties.insert("k".into(), CoreValue::I64(k));
    }
    if text_bytes > 0 {
        properties.insert("text".into(), CoreValue::Str("t".repeat(text_bytes)));
    }
    NodeWriteRecord {
        properties,
        schema_version: 1,
        ..Default::default()
    }
}

fn plan_of(cypher: &str) -> namidb_query::LogicalPlan {
    optimize(
        lower(&parse(cypher).unwrap()).unwrap(),
        &StatsCatalog::empty(),
    )
}

fn params() -> Params {
    let mut params = Params::new();
    params.insert("p".into(), RuntimeValue::Integer(20));
    params.insert("s".into(), RuntimeValue::String("doc-003".into()));
    params
}

async fn run(writer: &WriterSession, cypher: &str, factor: bool) -> Result<Vec<Row>, String> {
    let plan = plan_of(cypher);
    let snap = writer.snapshot();
    let got = if factor {
        execute_factor_path(&plan, &snap, &params()).await
    } else {
        execute(&plan, &snap, &params()).await
    };
    got.map_err(|e| e.to_string())
}

/// Docs with keys that tie (`k = i % 97`), some without `k`, and Items
/// interleaved in the same SSTs with the same property names.
async fn seed(name: &str, docs: usize, text_bytes: usize) -> (WriterSession, Vec<NodeId>) {
    let mut writer = WriterSession::open(
        Arc::new(InMemory::new()),
        NamespacePaths::new("tenants", NamespaceId::new(name).unwrap()),
    )
    .await
    .unwrap();
    let mut ids = Vec::with_capacity(docs);
    for i in 0..docs {
        let id = NodeId::new();
        let k = (i % 41 != 40).then_some((i % 97) as i64);
        writer
            .upsert_node("Doc", id, &record(&format!("doc-{i:05}"), k, text_bytes))
            .unwrap();
        ids.push(id);
        if i % 3 == 0 {
            writer
                .upsert_node(
                    "Item",
                    NodeId::new(),
                    &record(&format!("item-{i:05}"), Some(-(i as i64)), 0),
                )
                .unwrap();
        }
    }
    writer.commit_batch().await.unwrap();
    writer.flush(schema()).await.unwrap();
    (writer, ids)
}

/// Rewrite some keys, delete some Docs, move some to another label and add
/// new Docs; flush them to a second L0 or leave them in the memtable.
async fn churn(writer: &mut WriterSession, ids: &[NodeId], flush: bool, salt: usize) {
    for (n, id) in ids.iter().enumerate().skip(salt).step_by(11) {
        match n % 4 {
            0 => {
                writer
                    .upsert_node(
                        "Doc",
                        *id,
                        &record(&format!("doc-{n:05}"), Some((n % 13) as i64), 0),
                    )
                    .unwrap();
            }
            1 => {
                writer.tombstone_node("Doc", *id).unwrap();
            }
            2 => {
                writer
                    .upsert_node_with_labels(
                        ["Other".to_string()],
                        *id,
                        &record(&format!("doc-{n:05}"), Some(1), 0),
                    )
                    .unwrap();
            }
            _ => {
                writer
                    .upsert_node(
                        "Doc",
                        NodeId::new(),
                        &record(&format!("new-{n:05}-{salt}"), Some((n % 7) as i64), 0),
                    )
                    .unwrap();
            }
        }
    }
    writer.commit_batch().await.unwrap();
    if flush {
        writer.flush(schema()).await.unwrap();
    }
}

fn shapes(total: usize) -> Vec<String> {
    let mut out = Vec::new();
    for skip in [
        0,
        1,
        255,
        256,
        257,
        total.saturating_sub(1),
        total,
        total + 5,
    ] {
        for limit in [1usize, 10] {
            for body in [
                "RETURN d ORDER BY d.k",
                "RETURN d ORDER BY d.k DESC",
                "RETURN d.k AS k ORDER BY d.k",
                "RETURN d.k AS k ORDER BY d.k DESC",
                "RETURN d.id AS id, d.k AS k ORDER BY d.k DESC, d.id",
                "RETURN d.id AS id, d.text AS t ORDER BY d.k, d.id DESC",
                "RETURN d ORDER BY toLower(d.id) DESC",
                "RETURN d.id AS id ORDER BY d.k * -1, d.id",
                "WHERE d.k > 20 RETURN d ORDER BY d.k DESC",
                "WHERE d.k >= 5 AND d.k < 60 RETURN d.k AS k, d.id AS id ORDER BY d.k",
                "WHERE d.id STARTS WITH 'doc-0' RETURN d ORDER BY d.k",
                "WHERE d.k > $p RETURN d.id AS id ORDER BY d.k DESC, d.id",
                "WHERE d.id >= $s AND d.k <> 3 RETURN d ORDER BY d.id",
                "WHERE d.k IS NULL OR d.k < $p RETURN d ORDER BY d.k",
                "WITH d ORDER BY d.k SKIP 0 LIMIT 100000 RETURN d.id AS id",
            ] {
                out.push(format!("MATCH (d:Doc) {body} SKIP {skip} LIMIT {limit}"));
            }
        }
    }
    out
}

async fn doc_count(writer: &WriterSession) -> usize {
    match run(writer, "MATCH (d:Doc) RETURN count(d) AS n", false)
        .await
        .unwrap()[0]
        .get("n")
    {
        Some(RuntimeValue::Integer(n)) => *n as usize,
        other => panic!("count: {other:?}"),
    }
}

async fn assert_late_matches_plain(writer: &WriterSession, state: &str) {
    let total = doc_count(writer).await;
    let before = row(RowRoute::LateTopN);
    for query in shapes(total) {
        for factor in [false, true] {
            let want = {
                let _late = Late::set(false);
                run(writer, &query, factor).await
            };
            let got = {
                let _late = Late::set(true);
                run(writer, &query, factor).await
            };
            assert_eq!(got, want, "{state} factor={factor}: {query}");
        }
    }
    assert!(
        row(RowRoute::LateTopN) > before,
        "{state}: the late TopN served"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn disjoint_generation_matches_the_plain_topn() {
    let _serial = serial();
    let (writer, _) = seed("r-late-disjoint", 700, 0).await;
    assert!(writer.snapshot().node_scan_is_disjoint());
    assert_late_matches_plain(&writer, "disjoint").await;
}

#[tokio::test(flavor = "current_thread")]
async fn overlapping_memtable_and_compacted_generations_match() {
    let _serial = serial();
    let (mut writer, ids) = seed("r-late-overlap", 700, 0).await;
    churn(&mut writer, &ids, true, 2).await;
    assert!(!writer.snapshot().node_scan_is_disjoint());
    assert_late_matches_plain(&writer, "two L0").await;
    churn(&mut writer, &ids, false, 5).await;
    assert_late_matches_plain(&writer, "two L0 + memtable").await;
    writer.flush(schema()).await.unwrap();
    writer.compact_l0(&schema()).await.unwrap();
    assert_late_matches_plain(&writer, "compacted").await;
}

#[tokio::test(flavor = "current_thread")]
async fn ineligible_shapes_keep_the_plain_path() {
    let _serial = serial();
    let (writer, _) = seed("r-late-ineligible", 300, 0).await;
    let _late = Late::set(true);
    for query in [
        // The key reads the node whole.
        "MATCH (d:Doc) RETURN d ORDER BY labels(d) SKIP 3 LIMIT 5",
        "MATCH (d:Doc) RETURN d ORDER BY d SKIP 3 LIMIT 5",
        // No LIMIT.
        "MATCH (d:Doc) RETURN d.k AS k ORDER BY d.k SKIP 3",
        // Not a bare label scan.
        "MATCH (d:Doc), (i:Item) WHERE d.k = i.k RETURN d.id AS id ORDER BY d.k LIMIT 5",
    ] {
        let before = row(RowRoute::LateTopN);
        run(&writer, query, false).await.unwrap();
        assert_eq!(row(RowRoute::LateTopN), before, "{query}");
    }
}

#[tokio::test(flavor = "current_thread")]
async fn hydrates_only_the_window_and_fits_a_small_budget() {
    let _serial = serial();
    // 3,000 Docs of ~4 KiB: the plain path materialises every node (~12 MiB
    // of text alone) before keeping 2,510 of them; the late path keeps 2,510
    // small heap items and hydrates 10 nodes.
    let (writer, _) = seed("r-late-budget", 3000, 4096).await;
    let snap = writer.snapshot();
    let query = "MATCH (d:Doc) RETURN d ORDER BY d.k DESC SKIP 2500 LIMIT 10";
    let plan = plan_of(query);
    let want = {
        let _late = Late::set(false);
        execute(&plan, &snap, &Params::new()).await.unwrap()
    };
    let _late = Late::set(true);
    let budget = Arc::new(QueryMemoryBudget::new(4 * 1024 * 1024));
    let got = with_query_memory(
        Some(Arc::clone(&budget)),
        execute(&plan, &snap, &Params::new()),
    )
    .await
    .expect("the late TopN answers under a 4 MiB budget");
    assert_eq!(got, want);
    assert!(
        budget.peak_bytes() < 2 * 1024 * 1024,
        "peak {} B",
        budget.peak_bytes()
    );
    drop(_late);
    let _plain = Late::set(false);
    let plain = with_query_memory(
        Some(Arc::new(QueryMemoryBudget::new(4 * 1024 * 1024))),
        execute(&plan, &snap, &Params::new()),
    )
    .await;
    assert!(
        matches!(plain, Err(ExecError::MemoryLimit(_))),
        "the materialising path exceeds the budget"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn expired_deadline_stops_the_scan() {
    let _serial = serial();
    let (writer, _) = seed("r-late-deadline", 3000, 0).await;
    let _late = Late::set(true);
    let plan = plan_of("MATCH (d:Doc) RETURN d ORDER BY d.k SKIP 100 LIMIT 10");
    let err = execute_with_limits(
        &plan,
        &writer.snapshot(),
        &Params::new(),
        Some(std::time::Instant::now()),
        None,
    )
    .await
    .unwrap_err();
    assert!(matches!(err, ExecError::Timeout), "{err:?}");
}

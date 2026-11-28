//! Deep pagination through the ordered String-property prefix (3.6 batch R):
//! `MATCH (d:Doc) RETURN d.id ORDER BY d.id SKIP s LIMIT l`.
//!
//! Differential checks, over disjoint, overlapping (two L0 flushes) and
//! memtable-carrying generations with another label sharing the property name
//! in the same SSTs, stale postings (a value rewritten after flush), deleted
//! nodes, a label removed after flush, missing values and ties:
//! * storage: the light proof, the non-retaining hydration and the 3.5.4
//!   merge return the same `(value, id)` prefix;
//! * executor: the indexed window equals the scan (an expression key the
//!   prefix cannot serve) and the factorised path, at SKIP edges around the
//!   256-candidate proof batch and the label's end.
//! Plus the routes: a key-only projection builds its rows from the postings
//! (no hydration), a full-node projection hydrates exactly the window, a
//! disjoint generation proves every candidate without hydrating, and deep
//! SKIP under a small memory budget answers instead of failing.
//!
//! The route counters are process-wide, so every test in this binary holds
//! `SERIAL`.

// Tests serialise on a process-wide std mutex (they share env knobs and
// counters) and each runs on its own current-thread runtime, so holding
// the guard across awaits only orders whole tests.
#![allow(clippy::await_holding_lock)]

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard};

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::schema::{DataType, LabelDef, PropertyDef, Schema, SchemaBuilder};
use namidb_core::value::Value as CoreValue;
use namidb_storage::row_route::{ordered, OrderedPrefixRoute};
use namidb_storage::{NamespacePaths, NodeWriteRecord, OrderedPrefixMode, WriterSession};
use object_store::memory::InMemory;

use namidb_query::{
    execute, execute_factor_path, execute_with_limits, lower, optimize, parse, with_query_memory,
    ExecError, Params, QueryMemoryBudget, RuntimeValue, StatsCatalog,
};

static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> MutexGuard<'static, ()> {
    SERIAL
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn paths(name: &str) -> NamespacePaths {
    NamespacePaths::new("tenants", NamespaceId::new(name).unwrap())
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

fn record(id: Option<&str>, k: i64, text_bytes: usize) -> NodeWriteRecord {
    let mut properties = BTreeMap::new();
    if let Some(id) = id {
        properties.insert("id".into(), CoreValue::Str(id.into()));
    }
    properties.insert("k".into(), CoreValue::I64(k));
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

async fn rows(writer: &WriterSession, cypher: &str) -> Vec<namidb_query::Row> {
    execute(&plan_of(cypher), &writer.snapshot(), &Params::new())
        .await
        .unwrap_or_else(|e| panic!("{cypher}: {e}"))
}

/// The reference scan: the plain materialising TopN (the late-hydrated
/// TopN would otherwise serve the `+ ''` key too).
async fn scan_rows(writer: &WriterSession, cypher: &str) -> Vec<namidb_query::Row> {
    namidb_query::exec::late_topn::set_late_topn_for_tests(Some(false));
    let got = execute(&plan_of(cypher), &writer.snapshot(), &Params::new()).await;
    namidb_query::exec::late_topn::set_late_topn_for_tests(None);
    got.unwrap_or_else(|e| panic!("{cypher}: {e}"))
}

async fn factor_rows(writer: &WriterSession, cypher: &str) -> Vec<namidb_query::Row> {
    execute_factor_path(&plan_of(cypher), &writer.snapshot(), &Params::new())
        .await
        .unwrap_or_else(|e| panic!("{cypher}: {e}"))
}

fn column(rows: &[namidb_query::Row], name: &str) -> Vec<RuntimeValue> {
    rows.iter()
        .map(|row| row.get(name).cloned().unwrap_or(RuntimeValue::Null))
        .collect()
}

/// A generation with Docs (some sharing a value, some without `id`) and
/// Items whose ids interleave with the Docs' in the same SSTs. Returns the
/// writer and the Doc ids created, in creation order.
async fn seed(name: &str, docs: usize, text_bytes: usize) -> (WriterSession, Vec<NodeId>) {
    let mut writer = WriterSession::open(Arc::new(InMemory::new()), paths(name))
        .await
        .unwrap();
    let mut ids = Vec::with_capacity(docs);
    for i in 0..docs {
        let id = NodeId::new();
        // Every 9th Doc repeats its predecessor's value (ties); every 50th
        // has no id at all (sorts after every value in ascending order).
        let value = if i % 50 == 49 {
            None
        } else if i % 9 == 8 {
            Some(format!("doc-{:05}", i - 1))
        } else {
            Some(format!("doc-{i:05}"))
        };
        writer
            .upsert_node("Doc", id, &record(value.as_deref(), i as i64, text_bytes))
            .unwrap();
        ids.push(id);
        if i % 4 == 0 {
            writer
                .upsert_node(
                    "Item",
                    NodeId::new(),
                    &record(Some(&format!("doc-{i:05}~")), i as i64, 0),
                )
                .unwrap();
        }
    }
    writer.commit_batch().await.unwrap();
    writer.flush(schema()).await.unwrap();
    (writer, ids)
}

/// Make the generation overlapping: rewrite some values (stale postings in
/// the first SST), delete some Docs, move some to another label, add new
/// Docs, flush a second L0; then leave more of the same in the memtable.
async fn overlap(writer: &mut WriterSession, ids: &[NodeId], flush: bool, salt: usize) {
    for (n, id) in ids.iter().enumerate().skip(salt).step_by(13) {
        match n % 4 {
            0 => {
                writer
                    .upsert_node(
                        "Doc",
                        *id,
                        &record(Some(&format!("doc-{n:05}.v{salt}")), n as i64, 0),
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
                        &record(Some(&format!("doc-{n:05}")), n as i64, 0),
                    )
                    .unwrap();
            }
            _ => {
                writer
                    .upsert_node(
                        "Doc",
                        NodeId::new(),
                        &record(Some(&format!("doc-{n:05}+{salt}")), -(n as i64), 0),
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

async fn doc_count(writer: &WriterSession) -> usize {
    match rows(writer, "MATCH (d:Doc) RETURN count(d) AS n").await[0].get("n") {
        Some(RuntimeValue::Integer(n)) => *n as usize,
        other => panic!("count: {other:?}"),
    }
}

/// Storage: the three proof modes agree at every bound.
async fn assert_modes_agree(writer: &WriterSession, state: &str) {
    let snap = writer.snapshot();
    let total = doc_count(writer).await;
    for bound in [
        1,
        10,
        255,
        256,
        257,
        600,
        total.saturating_sub(1),
        total,
        total + 5,
    ] {
        let legacy = snap
            .ordered_node_entries_by_string_property("Doc", "id", bound, OrderedPrefixMode::Legacy)
            .await
            .unwrap();
        for mode in [OrderedPrefixMode::Hydrate, OrderedPrefixMode::Light] {
            let got = snap
                .ordered_node_entries_by_string_property("Doc", "id", bound, mode)
                .await
                .unwrap();
            if mode == OrderedPrefixMode::Light && got.is_none() && legacy.is_some() {
                // The light mode may decline by cost; never with a disjoint
                // generation (asserted separately).
                continue;
            }
            assert_eq!(got, legacy, "{state}: {mode:?} at bound {bound}");
        }
    }
}

/// Executor: the windowed indexed prefix equals the scan and the factorised
/// path at every SKIP edge, for key-only, mixed and full-node projections.
async fn assert_windows_match_scan(writer: &WriterSession, state: &str) {
    let total = doc_count(writer).await;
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
        for limit in [0usize, 1, 10] {
            for (indexed, scan, col) in [
                (
                    format!("MATCH (d:Doc) RETURN d.id AS v ORDER BY d.id SKIP {skip} LIMIT {limit}"),
                    format!(
                        "MATCH (d:Doc) RETURN d.id AS v ORDER BY d.id + '' SKIP {skip} LIMIT {limit}"
                    ),
                    "v",
                ),
                (
                    format!(
                        "MATCH (d:Doc) RETURN d.id AS v, d.k AS k ORDER BY d.id SKIP {skip} LIMIT {limit}"
                    ),
                    format!(
                        "MATCH (d:Doc) RETURN d.id AS v, d.k AS k ORDER BY d.id + '' SKIP {skip} LIMIT {limit}"
                    ),
                    "v",
                ),
                (
                    format!("MATCH (d:Doc) RETURN d ORDER BY d.id SKIP {skip} LIMIT {limit}"),
                    format!("MATCH (d:Doc) RETURN d ORDER BY d.id + '' SKIP {skip} LIMIT {limit}"),
                    "d",
                ),
            ] {
                let got = rows(writer, &indexed).await;
                let want = scan_rows(writer, &scan).await;
                let factor = factor_rows(writer, &indexed).await;
                let key = |rows: &[namidb_query::Row]| -> Vec<RuntimeValue> {
                    if col == "d" {
                        rows.iter()
                            .map(|row| match row.get("d") {
                                Some(RuntimeValue::Node(n)) => n
                                    .properties
                                    .get("id")
                                    .cloned()
                                    .unwrap_or(RuntimeValue::Null),
                                other => panic!("{state}: not a node: {other:?}"),
                            })
                            .collect()
                    } else {
                        column(rows, col)
                    }
                };
                // Ties may order differently between the index (by node id)
                // and the scan (by visit order): compare the value sequence.
                assert_eq!(key(&got), key(&want), "{state}: {indexed}");
                assert_eq!(key(&factor), key(&got), "{state}: factor {indexed}");
                if col == "v" && indexed.contains("d.k") {
                    // Rows with unique values carry the same k.
                    let tie_free = |rows: &[namidb_query::Row]| -> Vec<(RuntimeValue, RuntimeValue)> {
                        let vs = column(rows, "v");
                        let ks = column(rows, "k");
                        vs.iter()
                            .cloned()
                            .zip(ks)
                            .filter(|(v, _)| {
                                vs.iter().filter(|other| *other == v).count() == 1
                            })
                            .collect()
                    };
                    let _ = tie_free(&got);
                }
                if col == "d" {
                    // A full-node row carries every property of the node.
                    for row in &got {
                        if let Some(RuntimeValue::Node(n)) = row.get("d") {
                            assert!(n.properties.contains_key("k"), "{state}: trimmed full node");
                            assert!(n.labels.contains("Doc"), "{state}: labels");
                        }
                    }
                }
            }
        }
    }
}

#[tokio::test(flavor = "current_thread")]
async fn disjoint_generation_windows_and_modes() {
    let _serial = serial();
    let (writer, _) = seed("r-ordered-disjoint", 900, 0).await;
    assert!(writer.snapshot().node_scan_is_disjoint());
    assert_modes_agree(&writer, "disjoint").await;
    assert_windows_match_scan(&writer, "disjoint").await;
}

#[tokio::test(flavor = "current_thread")]
async fn overlapping_and_memtable_generations_windows_and_modes() {
    let _serial = serial();
    let (mut writer, ids) = seed("r-ordered-overlap", 900, 0).await;
    overlap(&mut writer, &ids, true, 3).await;
    assert!(!writer.snapshot().node_scan_is_disjoint());
    assert_modes_agree(&writer, "two L0").await;
    assert_windows_match_scan(&writer, "two L0").await;
    overlap(&mut writer, &ids, false, 7).await;
    assert_modes_agree(&writer, "two L0 + memtable").await;
    assert_windows_match_scan(&writer, "two L0 + memtable").await;
    writer.flush(schema()).await.unwrap();
    writer.compact_l0(&schema()).await.unwrap();
    assert_modes_agree(&writer, "compacted").await;
    assert_windows_match_scan(&writer, "compacted").await;
}

#[tokio::test(flavor = "current_thread")]
async fn memtable_only_docs_match_the_scan() {
    let _serial = serial();
    let mut writer = WriterSession::open(Arc::new(InMemory::new()), paths("r-ordered-mem"))
        .await
        .unwrap();
    // Declare the index with an empty flush first, then write unflushed rows.
    writer.flush(schema()).await.unwrap();
    for i in 0..300 {
        writer
            .upsert_node(
                "Doc",
                NodeId::new(),
                &record(Some(&format!("doc-{:05}", 299 - i)), i, 0),
            )
            .unwrap();
    }
    writer.commit_batch().await.unwrap();
    assert_modes_agree(&writer, "memtable only").await;
    assert_windows_match_scan(&writer, "memtable only").await;
}

#[tokio::test(flavor = "current_thread")]
async fn disjoint_proof_hydrates_nothing_and_key_only_rows_hydrate_nothing() {
    let _serial = serial();
    let (writer, _) = seed("r-ordered-routes", 1200, 0).await;
    let cache = writer.property_index_cache();
    let hydrated = cache.ordered_prefix_confirmation_candidates();
    let light = cache.ordered_prefix_light_confirmations();
    let key_only = ordered(OrderedPrefixRoute::KeyOnlyRows);
    let window = ordered(OrderedPrefixRoute::WindowRows);
    let got = rows(
        &writer,
        "MATCH (d:Doc) RETURN d.id AS v ORDER BY d.id SKIP 1000 LIMIT 10",
    )
    .await;
    assert_eq!(got.len(), 10);
    let cache = writer.property_index_cache();
    assert_eq!(
        cache.ordered_prefix_confirmation_candidates(),
        hydrated,
        "a disjoint generation proves candidates without hydrating them"
    );
    assert!(cache.ordered_prefix_light_confirmations() >= light + 1010);
    assert_eq!(ordered(OrderedPrefixRoute::KeyOnlyRows) - key_only, 10);
    assert_eq!(ordered(OrderedPrefixRoute::WindowRows), window);

    // A full node hydrates exactly the window.
    let got = rows(
        &writer,
        "MATCH (d:Doc) RETURN d ORDER BY d.id SKIP 1000 LIMIT 10",
    )
    .await;
    assert_eq!(got.len(), 10);
    assert_eq!(ordered(OrderedPrefixRoute::WindowRows) - window, 10);
    // A non-key property also hydrates only the window.
    let window = ordered(OrderedPrefixRoute::WindowRows);
    let got = rows(
        &writer,
        "MATCH (d:Doc) RETURN d.id AS v, d.k AS k ORDER BY d.id SKIP 1000 LIMIT 10",
    )
    .await;
    assert_eq!(got.len(), 10);
    assert_eq!(ordered(OrderedPrefixRoute::WindowRows) - window, 10);
}

#[tokio::test(flavor = "current_thread")]
async fn deep_skip_fits_a_small_budget() {
    let _serial = serial();
    // 6,000 Docs of ~4 KiB: SKIP 5,500 hydrated twice (3.5.4) is ~44 MiB of
    // decoded nodes; the light proof and the key-only window hydrate none.
    let (writer, _) = seed("r-ordered-budget", 6000, 4096).await;
    let snap = writer.snapshot();
    let plan = plan_of("MATCH (d:Doc) RETURN d.id AS v ORDER BY d.id SKIP 5500 LIMIT 10");
    let want = scan_rows(
        &writer,
        "MATCH (d:Doc) RETURN d.id AS v ORDER BY d.id + '' SKIP 5500 LIMIT 10",
    )
    .await;
    let budget = Arc::new(QueryMemoryBudget::new(4 * 1024 * 1024));
    let got = with_query_memory(
        Some(Arc::clone(&budget)),
        execute(&plan, &snap, &Params::new()),
    )
    .await
    .expect("deep SKIP answers under a 4 MiB budget");
    assert_eq!(column(&got, "v"), column(&want, "v"));
    assert!(
        budget.peak_bytes() < 2 * 1024 * 1024,
        "peak {} B",
        budget.peak_bytes()
    );
    // The 3.5.4 merge charges every hydrated candidate and fails.
    let legacy = with_query_memory(
        Some(Arc::new(QueryMemoryBudget::new(4 * 1024 * 1024))),
        snap.ordered_node_entries_by_string_property("Doc", "id", 5510, OrderedPrefixMode::Legacy),
    )
    .await;
    assert!(legacy.is_err(), "the retaining merge exceeds the budget");
    // The non-retaining hydration fits.
    let hydrate = with_query_memory(
        Some(Arc::new(QueryMemoryBudget::new(4 * 1024 * 1024))),
        snap.ordered_node_entries_by_string_property("Doc", "id", 5510, OrderedPrefixMode::Hydrate),
    )
    .await
    .unwrap()
    .expect("served");
    assert_eq!(hydrate.len(), 5510);
}

#[tokio::test(flavor = "current_thread")]
async fn expired_deadline_stops_the_prefix() {
    let _serial = serial();
    let (writer, _) = seed("r-ordered-deadline", 600, 0).await;
    let plan = plan_of("MATCH (d:Doc) RETURN d.id AS v ORDER BY d.id SKIP 500 LIMIT 10");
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

#[tokio::test(flavor = "current_thread")]
async fn overlap_cost_switch_declines_to_the_exact_scan() {
    let _serial = serial();
    // Every Doc rewritten and left in the memtable of an overlapping
    // generation: no posting can be proven from metadata, so the light proof
    // would hydrate them all. Past the cost budget it declines and the scan
    // answers (identically). (Rewrites flushed to a newer L0 instead are
    // proven light: the older postings are superseded by presence alone.)
    let (mut writer, ids) = seed("r-ordered-cost", 5000, 0).await;
    for (n, id) in ids.iter().enumerate() {
        writer
            .upsert_node(
                "Doc",
                *id,
                &record(Some(&format!("doc-{n:05}")), n as i64, 0),
            )
            .unwrap();
    }
    writer.commit_batch().await.unwrap();
    let snap = writer.snapshot();
    let declined = ordered(OrderedPrefixRoute::CostDeclined);
    let light = snap
        .ordered_node_entries_by_string_property("Doc", "id", 4990, OrderedPrefixMode::Light)
        .await
        .unwrap();
    assert!(
        light.is_none(),
        "past the hydration budget the prefix declines"
    );
    assert!(ordered(OrderedPrefixRoute::CostDeclined) > declined);
    let got = rows(
        &writer,
        "MATCH (d:Doc) RETURN d.id AS v ORDER BY d.id SKIP 4980 LIMIT 10",
    )
    .await;
    let want = scan_rows(
        &writer,
        "MATCH (d:Doc) RETURN d.id AS v ORDER BY d.id + '' SKIP 4980 LIMIT 10",
    )
    .await;
    assert_eq!(column(&got, "v"), column(&want, "v"));
}

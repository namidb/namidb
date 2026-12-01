//! An unbounded `search.bm25` (no `k`) whose result exceeds the materialised
//! result cap fails with the typed 413 as soon as that is provable, instead
//! of after ranking the whole union. The outcome (rows, or the 413) must be
//! exactly the one the late check gives, on every route: the flat scan, a
//! lone FT4 base, FT4 segments, and an index merging unflushed documents.
//!
//! An unbounded search with a `filter` is answered through the full-text
//! index when one serves the label (native groups, a selective filter, a
//! membership set, or the filter checked on the ranked hits), and must give
//! exactly the exact scan's outcome.
//!
//! The cap is lowered to 100 hits for the whole binary
//! (`NAMIDB_SEARCH_MAX_RESULT_BYTES` = 100 x 320 bytes); every test holds
//! one lock because the early-limit switch is a process-wide variable.

// Tests serialise on a process-wide std mutex (they share env knobs and
// counters); holding the guard across awaits only orders whole tests.
#![allow(clippy::await_holding_lock)]
#![cfg(all(feature = "text-index", feature = "vector-index"))]

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard};

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::schema::{DataType, LabelDef, PropertyDef, Schema, SchemaBuilder};
use namidb_core::value::Value as CoreValue;
use namidb_query::{
    execute, lower, optimize, parse, ExecError, Params, RuntimeValue, StatsCatalog,
};
use namidb_storage::manifest::TextIndexDescriptor;
use namidb_storage::search_query_telemetry::{self as telemetry, EarlyLimitRoute};
use namidb_storage::{NamespacePaths, NodeWriteRecord, Snapshot, WriterSession};
use object_store::memory::InMemory;
use object_store::ObjectStore;

const LABEL: &str = "Doc";
const INDEX: &str = "doc_body";
const CAP: usize = 100;
const DOCS: usize = 300;

static ENV: Mutex<()> = Mutex::new(());

fn lock() -> MutexGuard<'static, ()> {
    let guard = ENV.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    // Every test of this binary holds `ENV` while it touches the process
    // environment.
    std::env::set_var("NAMIDB_SEARCH_MAX_RESULT_BYTES", (CAP * 320).to_string());
    std::env::remove_var(telemetry::EARLY_RESULT_LIMIT_ENV);
    for name in UNBOUNDED_FILTER_SWITCHES {
        std::env::remove_var(name);
    }
    guard
}

/// The switches the unbounded filtered routes read.
const UNBOUNDED_FILTER_SWITCHES: [&str; 3] = [
    telemetry::UNBOUNDED_FILTER_INDEX_ENV,
    telemetry::UNBOUNDED_FILTER_MEMBERSHIP_ENV,
    "NAMIDB_HYBRID_TEXT_FILTER_SELECTIVE_CAP",
];

fn set_early(enabled: bool) {
    // Called with `ENV` held.
    if enabled {
        std::env::remove_var(telemetry::EARLY_RESULT_LIMIT_ENV);
    } else {
        std::env::set_var(telemetry::EARLY_RESULT_LIMIT_ENV, "0");
    }
}

fn schema() -> Schema {
    SchemaBuilder::new()
        .label(LabelDef {
            name: LABEL.into(),
            properties: vec![
                PropertyDef::new("body", DataType::Utf8, true).unwrap(),
                PropertyDef::new("flag", DataType::Bool, true).unwrap(),
                PropertyDef::new("n", DataType::Int64, true).unwrap(),
            ],
        })
        .unwrap()
        .build()
}

/// Document `i`'s text. Every document holds `common`; `alpha` covers
/// 0..60, `beta` 60..101 (so `alpha beta` matches 101 documents with no
/// term above 60), `gamma` 60..100 (`alpha gamma` matches exactly 100), and
/// the phrase `"common zeta"` matches 0..150.
fn body(i: usize) -> String {
    let mut words = vec!["common".to_string()];
    if i < 150 {
        words.push("zeta".into());
    } else {
        words.push(format!("w{}", i % 7));
    }
    if i < 60 {
        words.push("alpha".into());
    }
    if (60..101).contains(&i) {
        words.push("beta".into());
    }
    if (60..100).contains(&i) {
        words.push("gamma".into());
    }
    words.push(format!("filler{}", i % 13));
    words.join(" ")
}

fn record(i: usize) -> NodeWriteRecord {
    let mut properties = BTreeMap::new();
    properties.insert("body".into(), CoreValue::Str(body(i)));
    properties.insert("flag".into(), CoreValue::Bool(i.is_multiple_of(6)));
    properties.insert("n".into(), CoreValue::I64(i as i64));
    NodeWriteRecord {
        properties,
        schema_version: 1,
        ..Default::default()
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Layout {
    /// No index: the exact two-pass scan.
    Flat,
    /// One FT4 base.
    Ft4Base,
    /// An FT4 base plus FT4 deltas.
    Ft4Segments,
    /// A lone FT4 base with unflushed rewrites merged in.
    Merging,
}

async fn writer(name: &str, layout: Layout) -> WriterSession {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = NamespacePaths::new("tenants", NamespaceId::new(name).unwrap());
    let mut writer = WriterSession::open(store, paths).await.unwrap();
    if layout != Layout::Flat {
        writer
            .register_text_index(
                TextIndexDescriptor::new(INDEX.into(), LABEL.into(), vec!["body".into()]),
                false,
            )
            .await
            .unwrap();
    }
    let ids: Vec<NodeId> = (0..DOCS).map(|_| NodeId::new()).collect();
    let first = if layout == Layout::Ft4Segments {
        200
    } else {
        DOCS
    };
    for (i, id) in ids.iter().enumerate().take(first) {
        writer.upsert_node(LABEL, *id, &record(i)).unwrap();
    }
    writer.commit_batch().await.unwrap();
    writer.flush(schema()).await.unwrap();
    writer.compact_l0(&schema()).await.unwrap();
    if layout == Layout::Ft4Segments {
        for (i, id) in ids.iter().enumerate().skip(first) {
            writer.upsert_node(LABEL, *id, &record(i)).unwrap();
        }
        writer.commit_batch().await.unwrap();
        writer.flush(schema()).await.unwrap();
    }
    if layout == Layout::Merging {
        // Rewrite a few documents with the same text, and one with new text,
        // so the index merges them from the memtable.
        for (i, id) in ids.iter().enumerate().skip(10).take(5) {
            writer.upsert_node(LABEL, *id, &record(i)).unwrap();
        }
        let mut changed = record(250);
        changed
            .properties
            .insert("body".into(), CoreValue::Str("common fresh".into()));
        writer.upsert_node(LABEL, ids[250], &changed).unwrap();
        writer.commit_batch().await.unwrap();
    }
    writer
}

#[derive(Debug, PartialEq)]
enum Outcome {
    Rows(Vec<(NodeId, u64)>),
    ResultLimit,
}

async fn run(snapshot: &Snapshot<'_>, query: &str, filter: Option<&str>) -> (Outcome, String) {
    let filter = filter.map_or(String::new(), |filter| format!(", filter: {filter}"));
    let cypher = format!(
        "CALL search.bm25({{label: '{LABEL}', text_properties: ['body'], query: $q{filter}}}) \
         YIELD node, score RETURN node, score"
    );
    let mut params = Params::new();
    params.insert("q".into(), RuntimeValue::String(query.into()));
    let plan = optimize(
        lower(&parse(&cypher).unwrap()).unwrap(),
        &StatsCatalog::empty(),
    );
    match execute(&plan, snapshot, &params).await {
        Ok(rows) => (
            Outcome::Rows(
                rows.iter()
                    .map(|row| {
                        let id = match row.get("node") {
                            Some(RuntimeValue::Node(node)) => node.id,
                            other => panic!("node: {other:?}"),
                        };
                        let score = match row.get("score") {
                            Some(RuntimeValue::Float(score)) => score.to_bits(),
                            other => panic!("score: {other:?}"),
                        };
                        (id, score)
                    })
                    .collect(),
            ),
            String::new(),
        ),
        Err(ExecError::Storage(
            error @ namidb_storage::Error::SearchResultLimitExceeded { .. },
        )) => (Outcome::ResultLimit, error.to_string()),
        Err(other) => panic!("{query:?}: {other}"),
    }
}

/// (query, filter, rows expected or None for the 413).
const CASES: [(&str, Option<&str>, Option<usize>); 9] = [
    // df(common) = 300 > cap.
    ("common", None, None),
    ("common alpha", None, None),
    // No term above the cap, the union one past it / exactly at it.
    ("alpha beta", None, None),
    ("alpha gamma", None, Some(100)),
    ("alpha", None, Some(60)),
    // Phrases are never refused from document frequencies.
    ("\"zeta alpha\"", None, Some(60)),
    ("\"common zeta\"", None, None),
    // A filter admitting few documents out of many matches is exact.
    ("common", Some("{flag: true}"), Some(50)),
    ("common", Some("{flag: false}"), None),
];

async fn assert_layout(layout: Layout) {
    let _guard = lock();
    let writer = writer(&format!("unbounded-{layout:?}").to_lowercase(), layout).await;
    let snapshot = writer.snapshot();
    for (query, filter, expected) in CASES {
        set_early(false);
        let (late, _) = run(&snapshot, query, filter).await;
        set_early(true);
        let before = telemetry::snapshot();
        let (early, message) = run(&snapshot, query, filter).await;
        let after = telemetry::snapshot();
        assert_eq!(early, late, "{layout:?} {query:?} {filter:?}");
        match (expected, &early) {
            (Some(rows), Outcome::Rows(hits)) => {
                assert_eq!(hits.len(), rows, "{layout:?} {query:?} {filter:?}");
            }
            (None, Outcome::ResultLimit) => {
                assert!(
                    message.contains("pass `k` or add `LIMIT`")
                        && message.contains(&format!("at most {CAP} documents")),
                    "{message}"
                );
            }
            (expected, outcome) => {
                panic!("{layout:?} {query:?} {filter:?}: {outcome:?}, wanted {expected:?}")
            }
        }
        let moved = |route| after.early_limit(route) - before.early_limit(route);
        let any_early: u64 = EarlyLimitRoute::ALL.iter().map(|r| moved(*r)).sum();
        if expected.is_some() {
            assert_eq!(
                any_early, 0,
                "{layout:?} {query:?}: refused a result within the cap"
            );
        }
        // The plain over-cap term is refused from document frequencies alone,
        // before any posting is decoded, on every route.
        if query == "common" && filter.is_none() {
            let route = if layout == Layout::Flat {
                EarlyLimitRoute::ScanDocumentFrequency
            } else {
                EarlyLimitRoute::IndexDocumentFrequency
            };
            assert_eq!(moved(route), 1, "{layout:?}: {after:?}");
        }
        // A union past the cap with no single term past it stops at the
        // first extra hit where the hits are final.
        if query == "alpha beta" {
            match layout {
                Layout::Flat => assert_eq!(moved(EarlyLimitRoute::ScanOverflow), 1),
                Layout::Ft4Base => assert_eq!(moved(EarlyLimitRoute::IndexScorer), 1),
                Layout::Ft4Segments | Layout::Merging => {}
            }
        }
        // A filtered search is decided by its survivors, never by the
        // unfiltered document frequencies.
        if filter.is_some() {
            assert_eq!(moved(EarlyLimitRoute::ScanDocumentFrequency), 0);
            assert_eq!(moved(EarlyLimitRoute::IndexDocumentFrequency), 0);
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn flat_scan_refuses_early_and_exactly() {
    assert_layout(Layout::Flat).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn ft4_base_refuses_early_and_exactly() {
    assert_layout(Layout::Ft4Base).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn ft4_segments_refuse_exactly() {
    assert_layout(Layout::Ft4Segments).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn merging_index_refuses_early_and_exactly() {
    assert_layout(Layout::Merging).await;
}

/// Which index route an unbounded filtered search may take; the oracle is
/// the exact scan (`NAMIDB_SEARCH_UNBOUNDED_FILTER_INDEX=0`).
#[derive(Clone, Copy, Debug)]
enum FilterMode {
    /// Every route allowed (native groups, selective, membership).
    Default,
    /// No selective route: the ranking is intersected with the membership.
    NoSelective,
    /// Neither selective nor membership: the filter is checked on the hits.
    Residual,
}

fn set_filter_mode(mode: Option<FilterMode>) {
    // Called with `ENV` held.
    for name in UNBOUNDED_FILTER_SWITCHES {
        std::env::remove_var(name);
    }
    match mode {
        None => std::env::set_var(telemetry::UNBOUNDED_FILTER_INDEX_ENV, "0"),
        Some(FilterMode::Default) => {}
        Some(FilterMode::NoSelective) => {
            std::env::set_var("NAMIDB_HYBRID_TEXT_FILTER_SELECTIVE_CAP", "0");
        }
        Some(FilterMode::Residual) => {
            std::env::set_var("NAMIDB_HYBRID_TEXT_FILTER_SELECTIVE_CAP", "0");
            std::env::set_var(telemetry::UNBOUNDED_FILTER_MEMBERSHIP_ENV, "0");
        }
    }
}

const FILTERED_QUERIES: [&str; 6] = [
    "common",
    "alpha",
    "alpha gamma",
    "\"common zeta\"",
    "zeta w3",
    "fresh",
];

const FILTERS: [&str; 7] = [
    "{flag: true}",
    "{flag: false}",
    "{n: {lt: 40}}",
    "{n: {gte: 20}, flag: false}",
    "{n: {gte: 55, lt: 140}}",
    "{n: 7}",
    "{n: {lt: 0}}",
];

/// Every index route of an unbounded filtered search gives the exact scan's
/// rows (ids, bit-exact scores, order) or its 413, on every layout.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn unbounded_filtered_index_routes_match_the_scan() {
    use telemetry::UnboundedFilterRoute as Route;
    let _guard = lock();
    for layout in [
        Layout::Flat,
        Layout::Ft4Base,
        Layout::Ft4Segments,
        Layout::Merging,
    ] {
        let writer = writer(&format!("filtered-{layout:?}").to_lowercase(), layout).await;
        let snapshot = writer.snapshot();
        let before = telemetry::snapshot();
        let mut outcomes = [0usize; 2];
        for mode in [
            FilterMode::Default,
            FilterMode::NoSelective,
            FilterMode::Residual,
        ] {
            for query in FILTERED_QUERIES {
                for filter in FILTERS {
                    set_filter_mode(None);
                    let (scan, _) = run(&snapshot, query, Some(filter)).await;
                    set_filter_mode(Some(mode));
                    let (index, _) = run(&snapshot, query, Some(filter)).await;
                    assert_eq!(index, scan, "{layout:?} {mode:?} {query:?} {filter}");
                    match index {
                        Outcome::Rows(_) => outcomes[0] += 1,
                        Outcome::ResultLimit => outcomes[1] += 1,
                    }
                }
            }
        }
        set_filter_mode(Some(FilterMode::Default));
        let after = telemetry::snapshot();
        let moved = |route| after.unbounded_filter(route) - before.unbounded_filter(route);
        // Both outcomes are exercised.
        assert!(
            outcomes[0] > 0 && outcomes[1] > 0,
            "{layout:?}: {outcomes:?}"
        );
        if layout == Layout::Flat {
            for route in [
                Route::NativeGroups,
                Route::Selective,
                Route::Membership,
                Route::Residual,
            ] {
                assert_eq!(moved(route), 0, "{layout:?} {route:?}");
            }
        } else {
            for route in [Route::Selective, Route::Membership, Route::Residual] {
                assert!(moved(route) > 0, "{layout:?} {route:?}: {after:?}");
            }
        }
        // The oracle runs and the over-cap unfiltered rankings take the scan.
        assert!(moved(Route::Scan) > 0, "{layout:?}");
    }
}

/// The index route of an unbounded filtered search binds only the filter's
/// properties to check it, and the switch restores the scan.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn unbounded_filtered_switch_restores_the_scan() {
    use telemetry::UnboundedFilterRoute as Route;
    let _guard = lock();
    let writer = writer("filtered-switch", Layout::Ft4Base).await;
    let snapshot = writer.snapshot();
    set_filter_mode(None);
    let before = telemetry::snapshot();
    let (scan, _) = run(&snapshot, "alpha", Some("{n: {lt: 40}}")).await;
    let after = telemetry::snapshot();
    assert_eq!(
        after.unbounded_filter(Route::Scan) - before.unbounded_filter(Route::Scan),
        1
    );
    set_filter_mode(Some(FilterMode::Residual));
    let before = telemetry::snapshot();
    let (index, _) = run(&snapshot, "alpha", Some("{n: {lt: 40}}")).await;
    let after = telemetry::snapshot();
    set_filter_mode(Some(FilterMode::Default));
    assert_eq!(index, scan);
    assert_eq!(
        after.unbounded_filter(Route::Residual) - before.unbounded_filter(Route::Residual),
        1
    );
    assert_eq!(
        after.unbounded_filter(Route::Scan) - before.unbounded_filter(Route::Scan),
        0
    );
    match index {
        Outcome::Rows(rows) => assert_eq!(rows.len(), 40),
        Outcome::ResultLimit => panic!("40 survivors are within the cap"),
    }
}

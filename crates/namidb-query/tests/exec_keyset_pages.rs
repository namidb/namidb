//! Keyset pagination over an indexed String key (3.6 batch R, item 1f):
//! `MATCH (d:Doc) WHERE d.id > $last ORDER BY d.id LIMIT l` enters every
//! ordered sidecar at the bound instead of scanning the label.
//!
//! Every shape runs with the keyset route on and with the 3.5.4 path
//! (keyset and late TopN off, flipped per thread), flat and factorised, and
//! the rows must be identical, over disjoint, overlapping (two L0 flushes +
//! memtable) and compacted generations with another label sharing the
//! property name, ties, missing values, stale postings, deletes and label
//! moves. Plus: paging through the label by keyset visits every row once, a
//! deep page reads about its own postings, and bounds the route cannot serve
//! (NULL, a number, `<>`) keep the exact path.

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
use namidb_query::exec::pipeline::set_keyset_for_tests;
use namidb_query::{
    execute, execute_factor_path, lower, optimize, parse, Params, Row, RuntimeValue, StatsCatalog,
};
use namidb_storage::row_route::{ordered, OrderedPrefixRoute};
use namidb_storage::{
    NamespacePaths, NodeWriteRecord, OrderedKeyRange, OrderedPrefixMode, WriterSession,
};
use object_store::memory::InMemory;

static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> MutexGuard<'static, ()> {
    SERIAL
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Flips both 3.6 routes for the calling thread; restores on drop.
struct Routes;

impl Routes {
    fn set(on: bool) -> Self {
        set_keyset_for_tests(Some(on));
        set_late_topn_for_tests(Some(on));
        Routes
    }
}

impl Drop for Routes {
    fn drop(&mut self) {
        set_keyset_for_tests(None);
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

fn record(id: Option<&str>, k: i64) -> NodeWriteRecord {
    let mut properties = BTreeMap::new();
    if let Some(id) = id {
        properties.insert("id".into(), CoreValue::Str(id.into()));
    }
    properties.insert("k".into(), CoreValue::I64(k));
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

async fn run(
    writer: &WriterSession,
    cypher: &str,
    params: &Params,
    factor: bool,
) -> Result<Vec<Row>, String> {
    let plan = plan_of(cypher);
    let snap = writer.snapshot();
    let got = if factor {
        execute_factor_path(&plan, &snap, params).await
    } else {
        execute(&plan, &snap, params).await
    };
    got.map_err(|e| e.to_string())
}

fn last(value: RuntimeValue) -> Params {
    let mut params = Params::new();
    params.insert("last".into(), value);
    params.insert("hi".into(), RuntimeValue::String("doc-00600".into()));
    params
}

/// Docs (every 9th repeats its predecessor's value, every 50th has none) and
/// Items whose values interleave in the same SSTs.
async fn seed(name: &str, docs: usize) -> (WriterSession, Vec<NodeId>) {
    let mut writer = WriterSession::open(
        Arc::new(InMemory::new()),
        NamespacePaths::new("tenants", NamespaceId::new(name).unwrap()),
    )
    .await
    .unwrap();
    let mut ids = Vec::with_capacity(docs);
    for i in 0..docs {
        let id = NodeId::new();
        let value = if i % 50 == 49 {
            None
        } else if i % 9 == 8 {
            Some(format!("doc-{:05}", i - 1))
        } else {
            Some(format!("doc-{i:05}"))
        };
        writer
            .upsert_node("Doc", id, &record(value.as_deref(), i as i64))
            .unwrap();
        ids.push(id);
        if i % 4 == 0 {
            writer
                .upsert_node(
                    "Item",
                    NodeId::new(),
                    &record(Some(&format!("doc-{i:05}~")), 0),
                )
                .unwrap();
        }
    }
    writer.commit_batch().await.unwrap();
    writer.flush(schema()).await.unwrap();
    (writer, ids)
}

async fn churn(writer: &mut WriterSession, ids: &[NodeId], flush: bool, salt: usize) {
    for (n, id) in ids.iter().enumerate().skip(salt).step_by(13) {
        match n % 4 {
            0 => {
                writer
                    .upsert_node("Doc", *id, &record(Some(&format!("doc-{n:05}.v{salt}")), 1))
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
                        &record(Some(&format!("doc-{n:05}")), 2),
                    )
                    .unwrap();
            }
            _ => {
                writer
                    .upsert_node(
                        "Doc",
                        NodeId::new(),
                        &record(Some(&format!("doc-{n:05}+{salt}")), 3),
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

fn shapes() -> Vec<(String, Params)> {
    let mut out = Vec::new();
    let bounds = [
        RuntimeValue::String(String::new()),
        RuntimeValue::String("doc-00000".into()),
        RuntimeValue::String("doc-00007".into()),
        RuntimeValue::String("doc-00255".into()),
        RuntimeValue::String("doc-00256~".into()),
        RuntimeValue::String("doc-00598".into()),
        RuntimeValue::String("doc-00899".into()),
        RuntimeValue::String("e".into()),
        RuntimeValue::Null,
        RuntimeValue::Integer(3),
    ];
    for bound in bounds {
        for limit in [1usize, 10, 300] {
            for body in [
                "WHERE d.id > $last RETURN d.id AS v",
                "WHERE d.id >= $last RETURN d.id AS v, d.k AS k",
                "WHERE $last < d.id RETURN d",
                "WHERE d.id > $last AND d.id <= $hi RETURN d.id AS v",
                "WHERE d.id >= $last AND d.id < $hi AND d.id > 'doc-00100' RETURN d.id AS v",
                "WHERE d.id > $last AND d.k > 5 RETURN d.id AS v",
                "WHERE d.id <> $last RETURN d.id AS v",
            ] {
                for skip in [0usize, 3] {
                    out.push((
                        format!("MATCH (d:Doc) {body} ORDER BY d.id SKIP {skip} LIMIT {limit}"),
                        last(bound.clone()),
                    ));
                }
            }
        }
    }
    for body in [
        "WHERE d.id > 'doc-00400' RETURN d.id AS v",
        "WHERE d.id >= 'doc-00100' AND d.id < 'doc-00300' RETURN d",
        "WHERE d.id < 'doc-00050' RETURN d.id AS v",
        "WHERE d.id > 'doc-00300' AND d.id < 'doc-00200' RETURN d.id AS v",
    ] {
        for (skip, limit) in [(0, 10), (5, 10), (0, 1000)] {
            out.push((
                format!("MATCH (d:Doc) {body} ORDER BY d.id SKIP {skip} LIMIT {limit}"),
                last(RuntimeValue::Null),
            ));
        }
    }
    out
}

async fn assert_keyset_matches(writer: &WriterSession, state: &str) {
    let before = ordered(OrderedPrefixRoute::KeysetPage);
    for (query, params) in shapes() {
        for factor in [false, true] {
            let want = {
                let _routes = Routes::set(false);
                run(writer, &query, &params, factor).await
            };
            let got = {
                let _routes = Routes::set(true);
                run(writer, &query, &params, factor).await
            };
            assert_eq!(
                got,
                want,
                "{state} factor={factor}: {query} with {:?}",
                params.get("last")
            );
        }
    }
    assert!(
        ordered(OrderedPrefixRoute::KeysetPage) > before,
        "{state}: the keyset route served"
    );
}

/// Walk the label a page at a time with `WHERE d.id > $last` and compare
/// the distinct values seen with one ordered read (a `>` cursor skips the
/// tie partners of a page's last value: that is keyset paging itself).
async fn assert_walk(writer: &WriterSession, state: &str) {
    let _routes = Routes::set(true);
    let all = run(
        writer,
        "MATCH (d:Doc) WHERE d.id IS NOT NULL RETURN DISTINCT d.id AS v ORDER BY v",
        &Params::new(),
        false,
    )
    .await
    .unwrap();
    let mut walked = Vec::new();
    let mut cursor = RuntimeValue::String(String::new());
    loop {
        let page = run(
            writer,
            "MATCH (d:Doc) WHERE d.id > $last RETURN d.id AS v ORDER BY d.id LIMIT 37",
            &last(cursor.clone()),
            false,
        )
        .await
        .unwrap();
        let Some(tail) = page.last() else {
            break;
        };
        cursor = tail.get("v").cloned().unwrap();
        for row in page {
            if walked.last() != Some(&row) {
                walked.push(row);
            }
        }
    }
    assert_eq!(walked, all, "{state}: keyset walk");
}

#[tokio::test(flavor = "current_thread")]
async fn disjoint_generation_keyset_pages_match() {
    let _serial = serial();
    let (writer, _) = seed("r-keyset-disjoint", 900).await;
    assert!(writer.snapshot().node_scan_is_disjoint());
    assert_keyset_matches(&writer, "disjoint").await;
    assert_walk(&writer, "disjoint").await;
}

#[tokio::test(flavor = "current_thread")]
async fn overlapping_memtable_and_compacted_keyset_pages_match() {
    let _serial = serial();
    let (mut writer, ids) = seed("r-keyset-overlap", 900).await;
    churn(&mut writer, &ids, true, 3).await;
    assert!(!writer.snapshot().node_scan_is_disjoint());
    assert_keyset_matches(&writer, "two L0").await;
    churn(&mut writer, &ids, false, 7).await;
    assert_keyset_matches(&writer, "two L0 + memtable").await;
    assert_walk(&writer, "two L0 + memtable").await;
    writer.flush(schema()).await.unwrap();
    writer.compact_l0(&schema()).await.unwrap();
    assert_keyset_matches(&writer, "compacted").await;
}

#[tokio::test(flavor = "current_thread")]
async fn storage_range_equals_the_filtered_prefix() {
    let _serial = serial();
    let (mut writer, ids) = seed("r-keyset-storage", 900).await;
    churn(&mut writer, &ids, true, 1).await;
    let snap = writer.snapshot();
    let full = snap
        .ordered_node_entries_by_string_property("Doc", "id", 10_000, OrderedPrefixMode::Hydrate)
        .await
        .unwrap();
    // The unbounded prefix is shorter than 10k (NULLs), so it declines.
    assert!(full.is_none());
    let everything = OrderedKeyRange {
        lower: Some((String::new(), true)),
        upper: None,
    };
    let full = snap
        .ordered_node_entries_by_string_property_in_range(
            "Doc",
            "id",
            &everything,
            10_000,
            OrderedPrefixMode::Hydrate,
        )
        .await
        .unwrap()
        .expect("a range answer is complete when short");
    for (lower, upper) in [
        (Some(("doc-00100", false)), None),
        (Some(("doc-00100", true)), Some(("doc-00200", false))),
        (None, Some(("doc-00030", true))),
        (Some(("doc-00007", false)), Some(("doc-00007", true))),
        (Some(("doc-00500", true)), Some(("doc-00400", true))),
    ] {
        let range = OrderedKeyRange {
            lower: lower.map(|(v, inc): (&str, bool)| (v.to_string(), inc)),
            upper: upper.map(|(v, inc): (&str, bool)| (v.to_string(), inc)),
        };
        let want: Vec<(String, NodeId)> = full
            .iter()
            .filter(|(value, _)| {
                lower.is_none_or(|(lo, inc)| value.as_str() > lo || (inc && value == lo))
                    && upper.is_none_or(|(hi, inc)| value.as_str() < hi || (inc && value == hi))
            })
            .cloned()
            .collect();
        for limit in [1usize, 7, 256, 257, 5000] {
            for mode in [OrderedPrefixMode::Light, OrderedPrefixMode::Hydrate] {
                let got = snap
                    .ordered_node_entries_by_string_property_in_range(
                        "Doc", "id", &range, limit, mode,
                    )
                    .await
                    .unwrap();
                let Some(got) = got else {
                    assert_eq!(
                        mode,
                        OrderedPrefixMode::Light,
                        "only the cost switch declines"
                    );
                    continue;
                };
                let expect: Vec<_> = want.iter().take(limit).cloned().collect();
                assert_eq!(got, expect, "{range:?} limit {limit} {mode:?}");
            }
        }
        // 3.5.4 had no keyset route.
        assert!(snap
            .ordered_node_entries_by_string_property_in_range(
                "Doc",
                "id",
                &range,
                10,
                OrderedPrefixMode::Legacy,
            )
            .await
            .unwrap()
            .is_none());
    }
}

#[tokio::test(flavor = "current_thread")]
async fn a_deep_page_reads_about_its_own_postings() {
    let _serial = serial();
    let (writer, _) = seed("r-keyset-deep", 6000).await;
    let _routes = Routes::set(true);
    let cache = writer.property_index_cache();
    let iterated = cache.ordered_prefix_candidates_iterated();
    let page = run(
        &writer,
        "MATCH (d:Doc) WHERE d.id > $last RETURN d.id AS v ORDER BY d.id LIMIT 10",
        &last(RuntimeValue::String("doc-05000".into())),
        false,
    )
    .await
    .unwrap();
    assert_eq!(page.len(), 10);
    assert_eq!(
        page[0].get("v"),
        Some(&RuntimeValue::String("doc-05001".into()))
    );
    let cache = writer.property_index_cache();
    assert!(
        cache.ordered_prefix_candidates_iterated() - iterated < 64,
        "a keyset page iterates its own candidates, not the depth: {}",
        cache.ordered_prefix_candidates_iterated() - iterated
    );
}

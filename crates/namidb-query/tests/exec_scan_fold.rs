//! Label scan -> WHERE / WITH chain -> streamed aggregate (3.6 batch R, item
//! 2c-i): each scanned node runs through the chain and is folded into the
//! aggregate at once. `count`, `sum`, `avg`, `min`, `max` and `collect`
//! (DISTINCT or not) fold exactly; `stdev` / `percentile` keep the
//! row-retaining path.
//!
//! Every shape runs with the row pipeline on and with the 3.5.4
//! operator-at-a-time path (`NAMIDB_ROW_PIPELINE=legacy`, flipped per
//! thread), flat and factorised, over disjoint, overlapping and memtable
//! generations, and the answers (errors included) must be identical. Plus
//! the route, the row cap, the deadline and a WITH over wide nodes under a
//! small memory budget.

// Tests serialise on a process-wide std mutex (they share env knobs and
// counters) and each runs on its own current-thread runtime, so holding
// the guard across awaits only orders whole tests.
#![allow(clippy::await_holding_lock)]

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard};

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::schema::{DataType, LabelDef, PropertyDef, Schema, SchemaBuilder};
use namidb_core::value::Value as CoreValue;
use namidb_query::exec::pipeline::set_row_pipeline_for_tests;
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

struct Pipeline;

impl Pipeline {
    fn set(on: bool) -> Self {
        set_row_pipeline_for_tests(Some(on));
        Pipeline
    }
}

impl Drop for Pipeline {
    fn drop(&mut self) {
        set_row_pipeline_for_tests(None);
    }
}

fn label(name: &str) -> LabelDef {
    LabelDef {
        name: name.into(),
        properties: vec![
            PropertyDef::new("id", DataType::Utf8, true).unwrap(),
            PropertyDef::new("k", DataType::Int64, true).unwrap(),
            PropertyDef::new("f", DataType::Float64, true).unwrap(),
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

fn record(i: usize, text_bytes: usize) -> NodeWriteRecord {
    let mut properties = BTreeMap::new();
    properties.insert("id".into(), CoreValue::Str(format!("doc-{i:05}")));
    if i % 17 != 16 {
        properties.insert("k".into(), CoreValue::I64((i % 101) as i64));
    }
    if i.is_multiple_of(3) {
        properties.insert("f".into(), CoreValue::F64(i as f64 / 7.0));
    }
    properties.insert(
        "text".into(),
        CoreValue::Str(format!("{}{}", "t".repeat(text_bytes), i % 13)),
    );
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
    params.insert("p".into(), RuntimeValue::Integer(40));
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

async fn seed(name: &str, docs: usize, text_bytes: usize) -> (WriterSession, Vec<NodeId>) {
    let mut writer = WriterSession::open(
        Arc::new(InMemory::new()),
        NamespacePaths::new("tenants", NamespaceId::new(name).unwrap()),
    )
    .await
    .unwrap();
    let mut ids = Vec::new();
    for i in 0..docs {
        let id = NodeId::new();
        writer
            .upsert_node("Doc", id, &record(i, text_bytes))
            .unwrap();
        ids.push(id);
        if i % 5 == 0 {
            writer
                .upsert_node("Item", NodeId::new(), &record(i + 7, 0))
                .unwrap();
        }
    }
    writer.commit_batch().await.unwrap();
    writer.flush(schema()).await.unwrap();
    (writer, ids)
}

async fn churn(writer: &mut WriterSession, ids: &[NodeId], flush: bool) {
    for (n, id) in ids.iter().enumerate().step_by(9) {
        match n % 3 {
            0 => {
                writer
                    .upsert_node("Doc", *id, &record(n + 1000, 0))
                    .unwrap();
            }
            1 => {
                writer.tombstone_node("Doc", *id).unwrap();
            }
            _ => {
                writer
                    .upsert_node_with_labels(["Other".to_string()], *id, &record(n, 0))
                    .unwrap();
            }
        }
    }
    writer.commit_batch().await.unwrap();
    if flush {
        writer.flush(schema()).await.unwrap();
    }
}

const SHAPES: &[&str] = &[
    "MATCH (d:Doc) RETURN count(d.k) AS c, sum(d.k) AS s",
    "MATCH (d:Doc) RETURN sum(d.f) AS s, count(*) AS n",
    "MATCH (d:Doc) WITH d.text AS t RETURN sum(size(toUpper(t))) AS n",
    "MATCH (d:Doc) WITH d.text AS t, d.k AS k RETURN k % 7 AS g, sum(size(t)) AS n, count(k) AS c",
    "MATCH (d:Doc) WHERE d.k > 10 WITH d.k AS k, d.id AS id WHERE k % 2 = 0 RETURN k % 5 AS g, count(*) AS c, sum(k) AS s",
    "MATCH (d:Doc) WHERE d.k >= $p RETURN sum(d.k) AS s",
    "MATCH (d:Doc) WITH d.k AS k, d.k + 1 AS k1 WITH k1 * 2 AS k2 RETURN sum(k2) AS s, count(k2) AS c",
    "MATCH (d:Doc) RETURN d.k AS k, count(d.id) AS c",
    "MATCH (d:Doc) RETURN sum(d.id) AS s",
    "MATCH (d:Doc) WITH d.k AS k RETURN sum(k / (k - 50)) AS s",
    "MATCH (d:Nope) RETURN count(d.k) AS c, sum(d.k) AS s",
    "MATCH (d:Doc) WITH DISTINCT d.k AS k RETURN count(k) AS c",
    "MATCH (d:Doc) RETURN count(DISTINCT d.k) AS c",
    "MATCH (d:Doc) WITH d.text AS t, d.k AS k, d.f AS f RETURN min(k) AS lo, max(k) AS hi, count(DISTINCT f) AS nf, sum(size(t)) AS n",
    "MATCH (d:Doc) RETURN d.k % 4 AS g, min(d.f) AS lo, max(d.f) AS hi, avg(d.k) AS a, avg(DISTINCT d.k) AS ad",
    "MATCH (d:Doc) RETURN sum(DISTINCT d.k) AS s, sum(DISTINCT d.f) AS sf, avg(d.f) AS af",
    "MATCH (d:Doc) WITH d.k AS k WHERE k < 5 RETURN collect(k) AS ks, collect(DISTINCT k) AS ds",
    "MATCH (d:Doc) RETURN min(d.text) AS lo, max(d.text) AS hi, min(coalesce(d.k, d.text)) AS mixed",
    "MATCH (d:Doc) RETURN max(CASE WHEN d.k IS NULL THEN 'x' ELSE d.k END) AS m",
    "MATCH (d:Doc) RETURN avg(d.id) AS a",
    "MATCH (d:Doc) RETURN stdev(d.k) AS s, percentileCont(d.k, 0.5) AS p",
    "MATCH (d:Nope) RETURN min(d.k) AS lo, avg(d.k) AS a, collect(d.k) AS c, sum(DISTINCT d.k) AS s",
];

async fn assert_fold_matches(writer: &WriterSession, state: &str) {
    let before = row(RowRoute::FusedScanAggregate);
    for query in SHAPES {
        for factor in [false, true] {
            let want = {
                let _p = Pipeline::set(false);
                run(writer, query, factor).await
            };
            let got = {
                let _p = Pipeline::set(true);
                run(writer, query, factor).await
            };
            assert_eq!(got, want, "{state} factor={factor}: {query}");
        }
    }
    assert!(row(RowRoute::FusedScanAggregate) > before, "{state}: fused");
}

#[tokio::test(flavor = "current_thread")]
async fn fused_scan_aggregate_matches_over_generations() {
    let _serial = serial();
    let (mut writer, ids) = seed("r-fold-gen", 800, 0).await;
    assert_fold_matches(&writer, "disjoint").await;
    churn(&mut writer, &ids, true).await;
    assert_fold_matches(&writer, "two L0").await;
    churn(&mut writer, &ids, false).await;
    assert_fold_matches(&writer, "two L0 + memtable").await;
}

#[tokio::test(flavor = "current_thread")]
async fn distinct_projection_stdev_percentile_and_whole_node_shapes_do_not_fuse() {
    let _serial = serial();
    let (writer, _) = seed("r-fold-ineligible", 100, 0).await;
    let _p = Pipeline::set(true);
    for query in [
        "MATCH (d:Doc) WITH DISTINCT d.k AS k RETURN count(k) AS c",
        "MATCH (d:Doc) RETURN stdev(d.k) AS s",
        "MATCH (d:Doc) RETURN percentileDisc(d.k, 0.3) AS p",
        "MATCH (d:Doc) WITH d RETURN sum(d.k) AS s",
    ] {
        let before = row(RowRoute::FusedScanAggregate);
        run(&writer, query, false).await.unwrap();
        assert_eq!(row(RowRoute::FusedScanAggregate), before, "{query}");
    }
}

#[tokio::test(flavor = "current_thread")]
async fn row_cap_and_deadline_hold() {
    let _serial = serial();
    let (writer, _) = seed("r-fold-limits", 3000, 0).await;
    let plan = plan_of("MATCH (d:Doc) WITH d.text AS t RETURN sum(size(t)) AS n");
    for on in [false, true] {
        let _p = Pipeline::set(on);
        let err = execute_with_limits(&plan, &writer.snapshot(), &Params::new(), None, Some(100))
            .await
            .unwrap_err();
        assert!(
            matches!(err, ExecError::RowCap(100)),
            "pipeline={on}: {err:?}"
        );
        let err = execute_with_limits(
            &plan,
            &writer.snapshot(),
            &Params::new(),
            Some(std::time::Instant::now()),
            None,
        )
        .await
        .unwrap_err();
        assert!(matches!(err, ExecError::Timeout), "pipeline={on}: {err:?}");
    }
}

#[tokio::test(flavor = "current_thread")]
async fn with_over_wide_nodes_streams_under_a_small_budget() {
    let _serial = serial();
    // 3,000 Docs with ~4 KiB of text (~12 MiB of projected texts, in one
    // flushed SST). The fused fold keeps one row of its own, but storage
    // decodes an SST's projected columns before the fold sees a row: those
    // decoded rows are charged to the query while they wait (3.6), so the
    // budget bounds the real heap. Under a budget smaller than one SST's
    // decoded texts the statement stops with a typed memory error (as the
    // operator-at-a-time path does); under one that fits it, the fold
    // answers exactly, and the peak is the SST's decoded rows, not the label.
    let (writer, _) = seed("r-fold-budget", 3000, 4096).await;
    let snap = writer.snapshot();
    let plan = plan_of("MATCH (d:Doc) WITH d.text AS t RETURN sum(size(toUpper(t))) AS n");
    let want = {
        let _p = Pipeline::set(false);
        execute(&plan, &snap, &Params::new()).await.unwrap()
    };
    let _p = Pipeline::set(true);
    let small = Arc::new(QueryMemoryBudget::new(4 * 1024 * 1024));
    let err = with_query_memory(
        Some(Arc::clone(&small)),
        execute(&plan, &snap, &Params::new()),
    )
    .await
    .expect_err("an SST's decoded texts do not fit 4 MiB");
    assert!(
        matches!(&err, ExecError::MemoryLimit(e) if e.limit_bytes == 4 * 1024 * 1024),
        "{err:?}"
    );
    assert!(small.peak_bytes() <= 4 * 1024 * 1024 + 512 * 1024);
    let budget = Arc::new(QueryMemoryBudget::new(64 * 1024 * 1024));
    let before = row(RowRoute::FusedScanAggregate);
    let got = with_query_memory(
        Some(Arc::clone(&budget)),
        execute(&plan, &snap, &Params::new()),
    )
    .await
    .expect("the fused fold answers under a 64 MiB budget");
    assert_eq!(got, want);
    assert!(row(RowRoute::FusedScanAggregate) > before, "fused route");
    assert!(
        budget.peak_bytes() < 48 * 1024 * 1024,
        "peak {} B",
        budget.peak_bytes()
    );
}

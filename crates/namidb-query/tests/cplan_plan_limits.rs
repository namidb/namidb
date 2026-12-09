//! 3.6 c-plan: routes that bound work and memory before doing it.
//!
//! * A `LIMIT` above one-row subqueries (`COUNT { }`, `COLLECT { }`,
//!   pattern comprehensions) moves below them: same rows, and the
//!   subqueries only read the neighbours of the rows the limit keeps.
//! * An aggregate over a single-hop Expand folds each expanded row as it is
//!   produced: same rows and errors, a lower memory peak.
//! * A read whose result provably exceeds the row cap is refused before it
//!   reads anything, with the error it would have reached.
//! * An `UNWIND` below a per-row lookup no longer copies the unwound list
//!   onto every element's row.
//! * A large single hop that has resolved a big share of its target label
//!   batch by batch reads the label's projected columns once instead.
//!
//! Every route is compared against its switch turned off (the previous
//! path) and its work is counted: endpoint hydrations, bytes charged to the
//! query's memory budget, and route counters.

// Tests serialise on a process-wide mutex (they share process counters),
// and each runs on its own current-thread runtime.
#![allow(clippy::await_holding_lock)]

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard};

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::schema::{DataType, EdgeTypeDef, LabelDef, PropertyDef, Schema, SchemaBuilder};
use namidb_core::value::Value as CoreValue;
use namidb_query::exec::graph_routes::thread_expand_hydrated_ids;
use namidb_query::exec::plan_limits::{self, Switch};
use namidb_query::{
    execute_with_limits, execute_write, lower, optimize, parse, with_query_memory, LogicalPlan,
    Params, QueryMemoryBudget, Row, RuntimeValue, StatsCatalog,
};
use namidb_storage::{EdgeWriteRecord, NamespacePaths, NodeWriteRecord, WriterSession};
use object_store::memory::InMemory;

const MIB: usize = 1024 * 1024;

static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> MutexGuard<'static, ()> {
    SERIAL
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Switches turned off for the guard's lifetime (on this thread).
struct Off;

impl Off {
    fn set(off: &[Switch]) -> Self {
        plan_limits::set_for_tests(Some(off));
        Off
    }
}

impl Drop for Off {
    fn drop(&mut self) {
        plan_limits::set_for_tests(None);
        plan_limits::set_aggregate_expand_wave_for_tests(None);
        plan_limits::set_expand_scan_max_bytes_for_tests(None);
    }
}

fn label(name: &str, unique_id: bool) -> LabelDef {
    let id = PropertyDef::new("id", DataType::Utf8, true).unwrap();
    LabelDef {
        name: name.into(),
        properties: vec![
            if unique_id { id.with_unique(true) } else { id },
            PropertyDef::new("k", DataType::Int64, true).unwrap(),
            PropertyDef::new("body", DataType::Utf8, true).unwrap(),
            PropertyDef::new("blob", DataType::Utf8, true).unwrap(),
        ],
    }
}

fn schema() -> Schema {
    let mut builder = SchemaBuilder::new();
    for (name, unique) in [("A", false), ("B", false), ("Doc", true), ("Hub", false)] {
        builder = builder.label(label(name, unique)).unwrap();
    }
    for (name, src, dst) in [("R", "A", "B"), ("HAS", "Hub", "Doc")] {
        builder = builder
            .edge_type(EdgeTypeDef {
                name: name.into(),
                src_label: src.into(),
                dst_label: dst.into(),
                properties: vec![],
            })
            .unwrap();
    }
    builder.build()
}

fn node(id: &str, k: i64, body: usize, blob: usize) -> NodeWriteRecord {
    let mut properties = BTreeMap::new();
    properties.insert("id".into(), CoreValue::Str(id.to_string()));
    properties.insert("k".into(), CoreValue::I64(k));
    if body > 0 {
        properties.insert(
            "body".into(),
            CoreValue::Str(format!("{id}-{}", "x".repeat(body))),
        );
    }
    if blob > 0 {
        properties.insert("blob".into(), CoreValue::Str("b".repeat(blob)));
    }
    NodeWriteRecord {
        properties,
        schema_version: 1,
        ..Default::default()
    }
}

fn edge() -> EdgeWriteRecord {
    EdgeWriteRecord {
        properties: BTreeMap::new(),
        schema_version: 1,
    }
}

async fn open(name: &str) -> WriterSession {
    WriterSession::open(
        Arc::new(InMemory::new()),
        NamespacePaths::new("tenants", NamespaceId::new(name).unwrap()),
    )
    .await
    .unwrap()
}

async fn settle(writer: &mut WriterSession) {
    writer.commit_batch().await.unwrap();
    writer.flush(schema()).await.unwrap();
    writer.compact_l0(&schema()).await.unwrap();
}

fn plan_of(writer: &WriterSession, cypher: &str) -> LogicalPlan {
    let snapshot = writer.snapshot();
    let catalog = StatsCatalog::from_manifest(&snapshot.manifest().manifest);
    optimize(
        lower(&parse(cypher).unwrap_or_else(|e| panic!("{cypher}: {e:?}"))).unwrap(),
        &catalog,
    )
}

struct Run {
    result: Result<Vec<Row>, String>,
    peak: usize,
    hydrated: u64,
}

/// Plan and run `cypher` with `off` switches off, under a fresh budget.
async fn run(
    writer: &WriterSession,
    cypher: &str,
    params: &Params,
    off: &[Switch],
    budget: usize,
    row_cap: Option<usize>,
) -> Run {
    let _off = Off::set(off);
    let plan = plan_of(writer, cypher);
    let snapshot = writer.snapshot();
    let budget = Arc::new(QueryMemoryBudget::new(budget));
    let before = thread_expand_hydrated_ids();
    let result = with_query_memory(
        Some(Arc::clone(&budget)),
        execute_with_limits(&plan, &snapshot, params, None, row_cap),
    )
    .await
    .map_err(|e| e.to_string());
    Run {
        result,
        peak: budget.peak_bytes(),
        hydrated: thread_expand_hydrated_ids() - before,
    }
}

fn sorted(rows: &[Row]) -> Vec<String> {
    let mut out: Vec<String> = rows
        .iter()
        .map(|row| format!("{:?}", row.bindings))
        .collect();
    out.sort();
    out
}

fn plan_has(plan: &LogicalPlan, want: &dyn Fn(&LogicalPlan) -> bool) -> bool {
    want(plan)
        || plan
            .children()
            .into_iter()
            .any(|child| plan_has(child, want))
}

// ---------------------------------------------------------------- ab-05

/// 300 `A` nodes, each with 4 edges to its own `B` nodes.
async fn subquery_corpus(name: &str) -> WriterSession {
    let mut writer = open(name).await;
    for i in 0..300i64 {
        let a = NodeId::new();
        writer
            .upsert_node("A", a, &node(&format!("a{i:04}"), (i * 37) % 300, 0, 0))
            .unwrap();
        for j in 0..4i64 {
            let b = NodeId::new();
            writer
                .upsert_node("B", b, &node(&format!("b{i:04}-{j}"), i * 10 + j, 0, 0))
                .unwrap();
            writer.upsert_edge("R", a, b, &edge()).unwrap();
        }
    }
    settle(&mut writer).await;
    writer
}

#[tokio::test]
async fn a_limit_moves_below_one_row_subqueries_with_the_same_rows() {
    let _serial = serial();
    let writer = subquery_corpus("cplan-subquery-rows").await;
    let mut params = Params::new();
    params.insert("lim".into(), RuntimeValue::Integer(6));
    let shapes = [
        "MATCH (n:A) RETURN n.k AS k, COUNT { MATCH (n)-[:R]->() } AS c LIMIT 5",
        "MATCH (n:A) RETURN n.k AS k, COUNT { MATCH (n)-[:R]->() } AS c ORDER BY k LIMIT 7",
        "MATCH (n:A) RETURN n.k AS k, COUNT { MATCH (n)-[:R]->() } AS c ORDER BY k DESC SKIP 3 LIMIT 4",
        "MATCH (n:A) RETURN n.k AS k, COUNT { MATCH (n)-[:R]->() } AS c ORDER BY c DESC, k LIMIT 5",
        "MATCH (n:A) RETURN n.k AS k, COLLECT { MATCH (n)-[:R]->(m) RETURN m.k } AS ks, \
         COUNT { MATCH (n)-[:R]->() } AS c ORDER BY k LIMIT $lim",
        "MATCH (n:A) RETURN n.k AS k, [(n)-[:R]->(m) | m.k] AS ks ORDER BY k LIMIT 3",
        "MATCH (n:A) WITH n, COUNT { MATCH (n)-[:R]->() } AS c RETURN n.k AS k, c LIMIT 4",
        "MATCH (n:A) RETURN n.k AS k, COUNT { MATCH (n)-[:R]->(m) WHERE m.k % 2 = 0 } AS c \
         ORDER BY k SKIP 290 LIMIT 50",
    ];
    for shape in shapes {
        let on = run(&writer, shape, &params, &[], 256 * MIB, None).await;
        let off = run(
            &writer,
            shape,
            &params,
            &[Switch::SubqueryLimit],
            256 * MIB,
            None,
        )
        .await;
        let on_rows = on.result.unwrap_or_else(|e| panic!("{shape}: {e}"));
        assert_eq!(Ok(on_rows.clone()), off.result, "{shape}");
        assert!(!on_rows.is_empty(), "{shape}");
    }
}

#[tokio::test]
async fn subqueries_under_a_limit_read_only_the_kept_rows() {
    let _serial = serial();
    let writer = subquery_corpus("cplan-subquery-work").await;
    let shape = "MATCH (n:A) RETURN n.id AS id, COLLECT { MATCH (n)-[:R]->(m) RETURN m.k } AS ks \
                 LIMIT 5";
    let pushed = plan_limits::counters().subquery_limit_pushed;
    let on = run(&writer, shape, &Params::new(), &[], 256 * MIB, None).await;
    assert!(plan_limits::counters().subquery_limit_pushed > pushed);
    let off = run(
        &writer,
        shape,
        &Params::new(),
        &[Switch::SubqueryLimit],
        256 * MIB,
        None,
    )
    .await;
    assert_eq!(on.result, off.result);
    assert_eq!(on.result.as_ref().unwrap().len(), 5);
    // 5 kept rows x 4 neighbours, against all 300 x 4.
    assert!(
        on.hydrated <= 5 * 4,
        "on {} off {}",
        on.hydrated,
        off.hydrated
    );
    assert!(off.hydrated >= 300 * 4, "off {}", off.hydrated);
}

/// PCSB-1: a subquery that writes runs for every outer row whatever the
/// `LIMIT`; the pushdown must not cut its side effects short. Each shape is
/// run with the switch on and off on twin stores and must end the same way:
/// the same error (the write executor refuses a `RETURN` in a writing
/// subquery body today), or the same rows and one write per outer row.
#[tokio::test]
async fn a_limit_does_not_cut_the_writes_of_a_subquery() {
    let _serial = serial();
    let shapes = [
        (
            "MATCH (n:A) CALL { WITH n CREATE (:B {k: -1 - n.k}) RETURN count(*) AS c } \
             RETURN n.k AS k, c LIMIT 5",
            "MATCH (b:B) WHERE b.k < 0 RETURN count(b) AS c",
        ),
        (
            "MATCH (n:A) CALL { WITH n SET n.body = 'done' RETURN count(*) AS c } \
             RETURN n.k AS k, c LIMIT 1",
            "MATCH (n:A) WHERE n.body = 'done' RETURN count(n) AS c",
        ),
        (
            "MATCH (n:A) WITH n, n.k AS k \
             CALL { WITH n MERGE (:B {k: -1000 - n.k}) RETURN count(*) AS c } \
             RETURN k, c ORDER BY k SKIP 2 LIMIT 5",
            "MATCH (b:B) WHERE b.k <= -1000 RETURN count(b) AS c",
        ),
    ];
    for (index, (write, check)) in shapes.into_iter().enumerate() {
        let mut outcomes = Vec::new();
        for off in [&[][..], &[Switch::SubqueryLimit][..]] {
            let name = format!("cplan-subquery-write-{index}-{}", off.len());
            let mut writer = subquery_corpus(&name).await;
            let _off = Off::set(off);
            let plan = plan_of(&writer, write);
            let pushed = plan_has(&plan, &|node| {
                matches!(node, LogicalPlan::Apply { input, .. }
                    if matches!(&**input, LogicalPlan::TopN { .. }))
            });
            assert!(!pushed, "{write}: the LIMIT moved below a writing subquery");
            let result = execute_write(&plan, &mut writer, &Params::new())
                .await
                .map(|outcome| outcome.rows.len())
                .map_err(|e| e.to_string());
            if result.is_ok() {
                writer.commit_batch().await.unwrap();
            } else {
                writer.discard_batch();
            }
            let rows = run(&writer, check, &Params::new(), off, 256 * MIB, None)
                .await
                .result
                .unwrap_or_else(|e| panic!("{check}: {e}"));
            let written = format!("{:?}", rows[0].bindings);
            if result.is_ok() {
                assert!(written.contains("300"), "{write}: {written}");
            }
            outcomes.push((result, written));
        }
        assert_eq!(outcomes[0], outcomes[1], "{write}");
    }
}

// ------------------------------------------------------------ FIELD-6

const HUB_DOCS: usize = 5000;

/// 3 hubs; 5000 docs (500 B read, 3 KB never read): 4600 on the first hub
/// (above a seed window's endpoint batch, so it resolves its own endpoints,
/// like a real hub), 200 on each of the others.
async fn hub_corpus(name: &str) -> WriterSession {
    let mut writer = open(name).await;
    let hubs: Vec<NodeId> = (0..3).map(|_| NodeId::new()).collect();
    for (h, id) in hubs.iter().enumerate() {
        writer
            .upsert_node("Hub", *id, &node(&format!("h{h}"), h as i64, 0, 0))
            .unwrap();
    }
    for i in 0..HUB_DOCS {
        let id = NodeId::new();
        writer
            .upsert_node("Doc", id, &node(&format!("d{i:05}"), i as i64, 500, 3000))
            .unwrap();
        let hub = match i % 25 {
            0 => 1,
            1 => 2,
            _ => 0,
        };
        writer.upsert_edge("HAS", hubs[hub], id, &edge()).unwrap();
    }
    settle(&mut writer).await;
    writer
}

const COLLECT: &str = "MATCH (h:Hub)-[:HAS]->(d:Doc) RETURN h.id AS hub, collect(d.body) AS bodies";

#[tokio::test]
async fn a_streamed_expand_aggregate_returns_the_same_rows_and_errors() {
    let _serial = serial();
    let writer = hub_corpus("cplan-stream-rows").await;
    let shapes = [
        COLLECT,
        "MATCH (h:Hub)-[:HAS]->(d:Doc) WHERE d.k % 3 = 0 RETURN h.id AS hub, count(*) AS c, \
         sum(d.k) AS s, collect(DISTINCT d.k % 7) AS r, min(d.id) AS lo, max(d.k) AS hi",
        "MATCH (h:Hub)-[:HAS]->(d) RETURN count(d) AS c, avg(d.k) AS a",
        "MATCH (d:Doc)<-[:HAS]-(h:Hub) RETURN d.k % 5 AS g, count(h) AS c, collect(h.id) AS hs",
        "MATCH (h:Hub)-[r:HAS]->(d:Doc) WHERE d.k < 40 RETURN h.id AS hub, count(r) AS c, \
         collect(d.id) AS ids",
        "MATCH (h:Hub) OPTIONAL MATCH (h)-[:HAS]->(d:Doc) WHERE d.k < 10 \
         RETURN h.id AS hub, collect(d.k) AS ks",
        "MATCH (h:Hub)-[:HAS]->(d:Hub) RETURN count(*) AS c, collect(d.id) AS none",
        "MATCH (h:Hub)-[:HAS]->(d:Doc) WHERE d.k % 2 = 0 WITH h, d WHERE d.k % 3 = 0 \
         RETURN h.id AS hub, sum(d.k) AS s",
    ];
    let streamed = plan_limits::counters().expand_aggregate_streamed;
    for shape in shapes {
        // 3.7: the columnar route (`exec::col_agg`) takes these shapes
        // first; with it off, the streamed hop answers them.
        let columnar = run(&writer, shape, &Params::new(), &[], 256 * MIB, None).await;
        namidb_query::exec::col_agg::set_columnar_aggregate_for_tests(Some(false));
        let on = {
            plan_limits::set_aggregate_expand_wave_for_tests(Some(64));
            run(&writer, shape, &Params::new(), &[], 256 * MIB, None).await
        };
        namidb_query::exec::col_agg::set_columnar_aggregate_for_tests(None);
        let off = run(
            &writer,
            shape,
            &Params::new(),
            &[Switch::ExpandAggregateStream],
            256 * MIB,
            None,
        )
        .await;
        let on_rows = on.result.unwrap_or_else(|e| panic!("{shape}: {e}"));
        let off_rows = off.result.unwrap_or_else(|e| panic!("{shape}: {e}"));
        // Same groups, each with its values in the same order.
        assert_eq!(sorted(&on_rows), sorted(&off_rows), "{shape}");
        assert_eq!(columnar.result.as_ref(), Ok(&on_rows), "{shape}");
    }
    assert!(plan_limits::counters().expand_aggregate_streamed > streamed);
}

/// 3.7: the streamed aggregate counts the groups it holds against the row
/// cap, not the 5000 rows streaming through it; the materialised path (and
/// `NAMIDB_AGGREGATE_HELD_ROW_CAP=0`) still counts the expanded rows, more
/// groups than the cap are still refused, and so is a fold over the memory
/// budget.
#[tokio::test]
async fn a_streamed_expand_aggregate_counts_the_groups_it_holds_against_the_row_cap() {
    let _serial = serial();
    let writer = hub_corpus("cplan-stream-held-cap").await;
    let uncapped = run(&writer, COLLECT, &Params::new(), &[], 256 * MIB, None)
        .await
        .result
        .unwrap();
    let on = run(&writer, COLLECT, &Params::new(), &[], 256 * MIB, Some(1000)).await;
    assert_eq!(sorted(on.result.as_ref().unwrap()), sorted(&uncapped));
    for legacy in [
        vec![Switch::ExpandAggregateStream],
        vec![Switch::AggregateHeldRowCap],
    ] {
        let off = run(
            &writer,
            COLLECT,
            &Params::new(),
            &legacy,
            256 * MIB,
            Some(1000),
        )
        .await;
        let text = off.result.unwrap_err();
        assert!(text.contains("row cap"), "{legacy:?}: {text}");
    }
    // 5000 groups over a 1000-row cap.
    let groups = "MATCH (h:Hub)-[:HAS]->(d:Doc) RETURN d.id AS id, count(*) AS c";
    let text = run(&writer, groups, &Params::new(), &[], 256 * MIB, Some(1000))
        .await
        .result
        .unwrap_err();
    assert!(text.contains("row cap"), "{text}");
    let fits = run(&writer, groups, &Params::new(), &[], 256 * MIB, Some(5000)).await;
    assert_eq!(fits.result.unwrap().len(), HUB_DOCS);
    // The memory budget still stops the fold.
    let tight = streamed(&writer, 2 * MIB, Some(1000)).await;
    let text = tight.result.unwrap_err();
    assert!(text.contains("NAMIDB_QUERY_MEMORY_MAX_BYTES"), "{text}");
}

/// [`COLLECT`] streamed in waves of 256 edges.
async fn streamed(writer: &WriterSession, budget: usize, row_cap: Option<usize>) -> Run {
    plan_limits::set_aggregate_expand_wave_for_tests(Some(256));
    run(writer, COLLECT, &Params::new(), &[], budget, row_cap).await
}

#[tokio::test]
async fn a_streamed_collect_holds_what_it_gathers_plus_a_wave() {
    let _serial = serial();
    let writer = hub_corpus("cplan-stream-peak").await;
    let on = streamed(&writer, 256 * MIB, None).await;
    let off = run(
        &writer,
        COLLECT,
        &Params::new(),
        &[Switch::ExpandAggregateStream],
        256 * MIB,
        None,
    )
    .await;
    assert_eq!(on.result, off.result);
    assert_eq!(on.result.as_ref().unwrap().len(), 3);
    // The gathered bodies alone are ~2.5 MiB. (3.7: node values without
    // per-node maps shrank the materialised rows more than the gathered
    // bodies, so the bound is a half rather than 0.4.)
    assert!(on.peak > 2 * MIB, "peak {}", on.peak);
    assert!(
        (on.peak as f64) < 0.5 * off.peak as f64,
        "streamed peak {} must be well under the materialised {}",
        on.peak,
        off.peak
    );
    // A budget between the two fits only when streamed; the stop names the
    // aggregate and the rows it had read.
    let between = (on.peak + off.peak) / 2;
    assert!(streamed(&writer, between, None).await.result.is_ok());
    let off = run(
        &writer,
        COLLECT,
        &Params::new(),
        &[Switch::ExpandAggregateStream],
        between,
        None,
    )
    .await;
    assert!(off.result.is_err());
    let tight = streamed(&writer, 2 * MIB, None).await;
    let text = tight.result.unwrap_err();
    assert!(text.contains("in Aggregate (after reading "), "{text}");
    assert!(text.contains("input rows"), "{text}");
    assert!(text.contains("NAMIDB_QUERY_MEMORY_MAX_BYTES"), "{text}");
}

// ------------------------------------------------------------- ab-07

async fn doc_corpus(name: &str, docs: usize) -> WriterSession {
    let mut writer = open(name).await;
    for i in 0..docs {
        writer
            .upsert_node(
                "Doc",
                NodeId::new(),
                &node(&format!("d{i:05}"), i as i64, 200, 0),
            )
            .unwrap();
    }
    settle(&mut writer).await;
    writer
}

#[tokio::test]
async fn a_result_over_the_row_cap_is_refused_before_reading() {
    let _serial = serial();
    let writer = doc_corpus("cplan-early-cap", 3000).await;
    let cases: [(&str, usize, bool); 7] = [
        ("MATCH (n:Doc) RETURN n.id AS id", 1000, true),
        ("MATCH (n:Doc) RETURN n", 1000, true),
        (
            "MATCH (n:Doc) RETURN n.id AS id UNION ALL MATCH (m:Doc) RETURN m.id AS id",
            4000,
            true,
        ),
        ("MATCH (n) RETURN n.id AS id SKIP 1500", 1000, true),
        ("MATCH (n:Doc) RETURN n.id AS id LIMIT 10", 1000, false),
        ("MATCH (n:Doc) WHERE n.k > 5 RETURN n.id AS id", 1000, false),
        ("MATCH (n:Doc) RETURN count(*) AS c", 1000, false),
    ];
    for (shape, cap, early) in cases {
        let refused = plan_limits::counters().early_row_cap_refused;
        let on = run(&writer, shape, &Params::new(), &[], 256 * MIB, Some(cap)).await;
        let delta = plan_limits::counters().early_row_cap_refused - refused;
        let off = run(
            &writer,
            shape,
            &Params::new(),
            &[Switch::EarlyRowCap],
            256 * MIB,
            Some(cap),
        )
        .await;
        assert_eq!(on.result, off.result, "{shape}");
        if early {
            assert_eq!(delta, 1, "{shape}");
            assert!(on.result.is_err(), "{shape}");
            // Nothing was read: nothing was charged.
            assert_eq!(on.peak, 0, "{shape}");
            assert!(off.peak > 0, "{shape}");
        } else {
            assert_eq!(delta, 0, "{shape}");
        }
    }
    // Without a row cap nothing is refused.
    let refused = plan_limits::counters().early_row_cap_refused;
    let free = run(
        &writer,
        "MATCH (n:Doc) RETURN n.id AS id",
        &Params::new(),
        &[],
        256 * MIB,
        None,
    )
    .await;
    assert_eq!(free.result.unwrap().len(), 3000);
    assert_eq!(plan_limits::counters().early_row_cap_refused, refused);
}

#[tokio::test]
async fn the_bound_holds_over_an_unflushed_write() {
    let _serial = serial();
    let mut writer = doc_corpus("cplan-early-cap-memtable", 1200).await;
    for i in 0..5 {
        writer
            .upsert_node("Doc", NodeId::new(), &node(&format!("m{i}"), i, 0, 0))
            .unwrap();
    }
    writer.commit_batch().await.unwrap();
    for cap in [1000usize, 1202, 1205, 1210] {
        let shape = "MATCH (n:Doc) RETURN n.id AS id";
        let on = run(&writer, shape, &Params::new(), &[], 256 * MIB, Some(cap)).await;
        let off = run(
            &writer,
            shape,
            &Params::new(),
            &[Switch::EarlyRowCap],
            256 * MIB,
            Some(cap),
        )
        .await;
        assert_eq!(on.result, off.result, "cap {cap}");
        assert_eq!(on.result.is_ok(), cap >= 1205, "cap {cap}");
    }
}

#[tokio::test]
async fn an_unwind_below_a_lookup_does_not_copy_its_list_per_row() {
    let _serial = serial();
    let writer = doc_corpus("cplan-unwind-lookup", 800).await;
    // A sliced list is copied onto each element's row (a bare `UNWIND ids`
    // moves its list instead).
    let shape = "MATCH (d:Doc) WITH collect(d.id) AS ids WITH ids, size(ids) AS n \
                 UNWIND ids[0..800] AS x MATCH (b:Doc {id: x}) RETURN n, b.k AS k";
    let plan = plan_of(&writer, shape);
    assert!(
        plan_has(&plan, &|p| matches!(
            p,
            LogicalPlan::NodeByPropertyValue { .. }
        )),
        "{plan:#?}"
    );
    let on = run(&writer, shape, &Params::new(), &[], 1024 * MIB, None).await;
    let off = run(
        &writer,
        shape,
        &Params::new(),
        &[Switch::UnwindThroughLookups],
        1024 * MIB,
        None,
    )
    .await;
    let on_rows = on.result.unwrap();
    assert_eq!(on_rows.len(), 800);
    assert_eq!(Ok(on_rows), off.result);
    // 800 rows x an 800-id list against 800 rows x one id.
    assert!(
        (on.peak as f64) < 0.25 * off.peak as f64,
        "on {} off {}",
        on.peak,
        off.peak
    );
    // A lookup whose key reads the list itself keeps it.
    let keeps = "MATCH (d:Doc) WITH collect(d.id) AS ids UNWIND range(0, 3) AS i \
                 MATCH (b:Doc {id: ids[i]}) RETURN b.k AS k, size(ids) AS n";
    let on = run(&writer, keeps, &Params::new(), &[], 1024 * MIB, None).await;
    let off = run(
        &writer,
        keeps,
        &Params::new(),
        &[Switch::UnwindThroughLookups],
        1024 * MIB,
        None,
    )
    .await;
    assert_eq!(on.result, off.result);
    assert_eq!(on.result.unwrap().len(), 4);
}

// ------------------------------------------------------------- ab-06

const SEEDS: usize = 8192;
const TARGETS: usize = 20_000;

/// 8192 `A` seeds over 20000 `B` endpoints (each reached once), every `B`
/// with a 2 KB property the hop never reads; plus 1000 `A` -> `A` edges the
/// `B` label rejects.
async fn scan_corpus(name: &str) -> WriterSession {
    let mut writer = open(name).await;
    let seeds: Vec<NodeId> = (0..SEEDS).map(|_| NodeId::new()).collect();
    for (i, id) in seeds.iter().enumerate() {
        writer
            .upsert_node("A", *id, &node(&format!("a{i:05}"), (i % 50) as i64, 0, 0))
            .unwrap();
    }
    for t in 0..TARGETS {
        let b = NodeId::new();
        writer
            .upsert_node("B", b, &node(&format!("b{t:05}"), (t % 70) as i64, 0, 2000))
            .unwrap();
        writer
            .upsert_edge("R", seeds[t % SEEDS], b, &edge())
            .unwrap();
    }
    for i in 0..1000 {
        writer
            .upsert_edge("R", seeds[i], seeds[(i * 7 + 1) % SEEDS], &edge())
            .unwrap();
    }
    settle(&mut writer).await;
    writer
}

#[tokio::test]
async fn a_large_hop_resolves_its_label_from_one_projected_scan() {
    let _serial = serial();
    let writer = scan_corpus("cplan-scan-targets").await;
    let shapes = [
        "MATCH (a:A)-[:R]->(b:B) WHERE b.k = a.k RETURN count(*) AS c",
        "MATCH (a:A)-[:R]->(b:B) RETURN b.k AS k, count(*) AS c, min(b.id) AS lo",
        "MATCH (a:A)-[:R]->(b:B) WHERE b.k % 9 = 0 RETURN a.id AS a, b.id AS b",
    ];
    for shape in shapes {
        let scans = plan_limits::counters().expand_scan_targets;
        let on = run(&writer, shape, &Params::new(), &[], 1024 * MIB, None).await;
        let scanned = plan_limits::counters().expand_scan_targets - scans;
        let off = run(
            &writer,
            shape,
            &Params::new(),
            &[Switch::ExpandScanTargets],
            1024 * MIB,
            None,
        )
        .await;
        let on_rows = on.result.unwrap_or_else(|e| panic!("{shape}: {e}"));
        let off_rows = off.result.unwrap_or_else(|e| panic!("{shape}: {e}"));
        assert_eq!(sorted(&on_rows), sorted(&off_rows), "{shape}");
        assert_eq!(scanned, 1, "{shape}");
        // About the first seed window's endpoints, against all of them.
        assert!(
            off.hydrated >= TARGETS as u64,
            "{shape}: off {}",
            off.hydrated
        );
        assert!(
            (on.hydrated as f64) < 0.7 * off.hydrated as f64,
            "{shape}: on {} off {}",
            on.hydrated,
            off.hydrated
        );
    }
}

#[tokio::test]
async fn a_label_scan_over_its_allowance_is_abandoned() {
    let _serial = serial();
    let writer = scan_corpus("cplan-scan-targets-abandon").await;
    let shape = "MATCH (a:A)-[:R]->(b:B) WHERE b.k = a.k RETURN count(*) AS c";
    let full = run(
        &writer,
        shape,
        &Params::new(),
        &[Switch::ExpandScanTargets],
        1024 * MIB,
        None,
    )
    .await;
    // An allowance far under the label's projected size: dropped before the
    // scan reads anything, and the hop goes on batch by batch.
    let before = plan_limits::counters();
    let on = {
        plan_limits::set_expand_scan_max_bytes_for_tests(Some(64 * 1024));
        run(&writer, shape, &Params::new(), &[], 1024 * MIB, None).await
    };
    let after = plan_limits::counters();
    assert!(full.result.is_ok(), "{:?}", full.result);
    assert_eq!(on.result, full.result);
    assert_eq!(
        after.expand_scan_targets_abandoned,
        before.expand_scan_targets_abandoned + 1
    );
    assert_eq!(after.expand_scan_targets, before.expand_scan_targets);
    assert_eq!(on.hydrated, full.hydrated);
}

/// PCSB-3: on a store being written to (a node in the memtable) the label
/// scan would materialise the whole label before its cap could stop it, so
/// the route is not taken there; the hop resolves its endpoints batch by
/// batch under its meter, with the same rows.
#[tokio::test]
async fn a_label_scan_is_not_taken_over_an_unflushed_write() {
    let _serial = serial();
    let mut writer = scan_corpus("cplan-scan-targets-memtable").await;
    writer
        .upsert_node("B", NodeId::new(), &node("b-late", 3, 0, 2000))
        .unwrap();
    writer.commit_batch().await.unwrap();
    // The label's exact size is still known, so only the streaming check
    // keeps the route off.
    assert!(writer.snapshot().cached_node_count(Some("B")).is_some());
    assert!(!writer.snapshot().label_projection_streams());
    let shape = "MATCH (a:A)-[:R]->(b:B) WHERE b.k = a.k RETURN count(*) AS c";
    let before = plan_limits::counters();
    let on = run(&writer, shape, &Params::new(), &[], 1024 * MIB, None).await;
    let after = plan_limits::counters();
    let off = run(
        &writer,
        shape,
        &Params::new(),
        &[Switch::ExpandScanTargets],
        1024 * MIB,
        None,
    )
    .await;
    assert!(off.result.is_ok(), "{:?}", off.result);
    assert_eq!(on.result, off.result);
    assert_eq!(after.expand_scan_targets, before.expand_scan_targets);
    assert_eq!(
        after.expand_scan_targets_abandoned,
        before.expand_scan_targets_abandoned
    );
    assert_eq!(on.hydrated, off.hydrated);
}

// ------------------------------------------------------- ab-06 (IN)

#[tokio::test]
async fn a_long_in_list_probes_a_set_with_the_same_answers() {
    let _serial = serial();
    let writer = doc_corpus("cplan-in-sets", 1500).await;
    let ids: Vec<RuntimeValue> = (0..4000)
        .map(|i| RuntimeValue::String(format!("d{:05}", i * 3)))
        .collect();
    let mut with_null = ids.clone();
    with_null.push(RuntimeValue::Null);
    let ks: Vec<RuntimeValue> = (0..200).map(|i| RuntimeValue::Integer(i * 2)).collect();
    let literal: String = (0..100)
        .map(|i| format!("'d{:05}'", i * 7))
        .collect::<Vec<_>>()
        .join(", ");
    let literal_ints: String = (0..60)
        .map(|i| (i * 5).to_string())
        .collect::<Vec<_>>()
        .join(", ");
    let mut params = Params::new();
    params.insert("ids".into(), RuntimeValue::List(ids));
    params.insert("nulls".into(), RuntimeValue::List(with_null));
    params.insert("ks".into(), RuntimeValue::List(ks));
    let shapes = [
        "MATCH (n:Doc) WHERE n.id IN $ids RETURN count(*) AS c".to_string(),
        "MATCH (n:Doc) WHERE NOT n.id IN $nulls RETURN count(*) AS c".to_string(),
        "MATCH (n:Doc) RETURN n.id IN $nulls AS t, count(*) AS c".to_string(),
        "MATCH (n:Doc) WHERE n.k IN $ks RETURN sum(n.k) AS s".to_string(),
        "MATCH (n:Doc) WHERE toFloat(n.k) IN $ks RETURN count(*) AS c".to_string(),
        "MATCH (n:Doc) WHERE n.k IN $ids RETURN count(*) AS c".to_string(),
        format!("MATCH (n:Doc) WHERE n.id IN [{literal}] RETURN count(*) AS c"),
        format!("MATCH (n:Doc) RETURN n.id IN [{literal}, null] AS t, count(*) AS c"),
        format!("MATCH (n:Doc) WHERE toFloat(n.k) IN [{literal_ints}] RETURN count(*) AS c"),
        format!("MATCH (n:Doc) WHERE n.k IN [{literal_ints}, 2.0] RETURN count(*) AS c"),
    ];
    let probes = plan_limits::counters().in_param_set_probes;
    for shape in &shapes {
        let on = run(&writer, shape, &params, &[], 256 * MIB, None).await;
        let off = run(
            &writer,
            shape,
            &params,
            &[Switch::InParamSets],
            256 * MIB,
            None,
        )
        .await;
        let on_rows = on.result.unwrap_or_else(|e| panic!("{shape}: {e}"));
        assert_eq!(sorted(&on_rows), sorted(&off.result.unwrap()), "{shape}");
    }
    // Each of the 1500 nodes of the first shapes probed the set instead of
    // walking 4000 ids.
    assert!(plan_limits::counters().in_param_set_probes >= probes + 1500);
}

//! `[NOT] EXISTS` over whole labels and over anchored rows.
//!
//! * A whole-label EXISTS is decorrelated into a hash semi-join whose build
//!   side now emits at most one row per seed (first surviving row, the
//!   subquery's WHERE evaluated inside the expansion), so it no longer
//!   holds one row per matching edge and cannot meet the row cap on a big
//!   label.
//! * An anchored or small outer side stays a correlated SemiApply, whose
//!   probes stop at the first match and run concurrently.
//!
//! EXISTS + NOT EXISTS must add up to the label; every query must return
//! what the 3.5.4 paths return.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::schema::{DataType, LabelDef, PropertyDef, Schema, SchemaBuilder};
use namidb_core::value::Value as CoreValue;
use namidb_query::exec::graph_routes::{self, set_switches_for_tests};
use namidb_query::{
    execute_with_limits, explain, lower, optimize, parse, ExecError, LogicalPlan, Params,
    RuntimeValue, StatsCatalog,
};
use namidb_storage::{EdgeWriteRecord, NamespacePaths, NodeWriteRecord, WriterSession};
use object_store::memory::InMemory;
use object_store::ObjectStore;

const SEEDS: usize = 3_000;

fn schema() -> Schema {
    let mut uid = PropertyDef::new("uid", DataType::Utf8, true).unwrap();
    uid.unique = true;
    SchemaBuilder::new()
        .label(LabelDef {
            name: "A".into(),
            properties: vec![uid, PropertyDef::new("p", DataType::Int64, true).unwrap()],
        })
        .unwrap()
        .label(LabelDef {
            name: "B".into(),
            properties: vec![PropertyDef::new("p", DataType::Int64, true).unwrap()],
        })
        .unwrap()
        .build()
}

fn rec(uid: Option<String>, p: i64) -> NodeWriteRecord {
    let mut properties = BTreeMap::new();
    if let Some(uid) = uid {
        properties.insert("uid".to_string(), CoreValue::Str(uid));
    }
    properties.insert("p".to_string(), CoreValue::I64(p));
    NodeWriteRecord {
        properties,
        schema_version: 0,
        ..Default::default()
    }
}

/// `SEEDS` `A` nodes: a third with 1..14 `R` edges to `B`s, a third with
/// `R` edges to other `A`s only, a third with none. 400 `B`s with `p` in
/// 0..10. Flushed, plus a memtable tail.
async fn fixture() -> WriterSession {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = NamespacePaths::new("tenants", NamespaceId::new("exists-semi").unwrap());
    let mut w = WriterSession::open(store, paths).await.unwrap();
    let b: Vec<NodeId> = (0..400).map(|_| NodeId::new()).collect();
    for (i, id) in b.iter().enumerate() {
        w.upsert_node("B", *id, &rec(None, (i % 10) as i64))
            .unwrap();
    }
    let a: Vec<NodeId> = (0..SEEDS).map(|_| NodeId::new()).collect();
    for (i, id) in a.iter().enumerate() {
        w.upsert_node("A", *id, &rec(Some(format!("u{i}")), i as i64))
            .unwrap();
    }
    for (i, id) in a.iter().enumerate() {
        match i % 3 {
            0 => {
                for k in 0..(1 + i % 14) {
                    w.upsert_edge(
                        "R",
                        *id,
                        b[(i * 7 + k) % b.len()],
                        &EdgeWriteRecord::default(),
                    )
                    .unwrap();
                }
            }
            1 => {
                for k in 0..3 {
                    w.upsert_edge(
                        "R",
                        *id,
                        a[(i + 1 + k) % a.len()],
                        &EdgeWriteRecord::default(),
                    )
                    .unwrap();
                }
            }
            _ => {}
        }
        if i == SEEDS * 2 / 3 {
            w.commit_batch().await.unwrap();
            w.flush(schema()).await.unwrap();
        }
    }
    w.commit_batch().await.unwrap();
    w
}

fn plan_for(w: &WriterSession, q: &str) -> LogicalPlan {
    let snap = w.snapshot();
    let catalog = StatsCatalog::from_manifest(&snap.manifest().manifest);
    optimize(lower(&parse(q).unwrap()).unwrap(), &catalog)
}

async fn run(
    w: &WriterSession,
    q: &str,
    mask: u16,
    row_cap: Option<usize>,
) -> Result<Vec<String>, ExecError> {
    set_switches_for_tests(Some(mask));
    let plan = plan_for(w, q);
    let snap = w.snapshot();
    let mut params = Params::new();
    params.insert("x".into(), RuntimeValue::String("u9".into()));
    let rows = execute_with_limits(&plan, &snap, &params, None, row_cap).await;
    set_switches_for_tests(None);
    Ok(rows?
        .into_iter()
        .map(|row| format!("{:?}", row.bindings))
        .collect())
}

fn count_of(rows: &[String]) -> i64 {
    assert_eq!(rows.len(), 1, "{rows:?}");
    let digits: String = rows[0]
        .split("Integer(")
        .nth(1)
        .unwrap()
        .chars()
        .take_while(|c| c.is_ascii_digit())
        .collect();
    digits.parse().unwrap()
}

#[tokio::test]
async fn whole_label_exists_partitions_the_label_and_matches_3_5_4() {
    let w = fixture().await;
    let shapes = [
        "MATCH (n)-[:R]->(:B)",
        "MATCH (n)-[:R]->()",
        "MATCH (n)-[:R]->(m:B) WHERE m.p > 6",
        "MATCH (n)-[:R]->(m:A) WHERE m.p % 2 = 0",
        "MATCH (n)-[:R*1..2]->(m:B) WHERE m.p = 3",
    ];
    let total = count_of(
        &run(
            &w,
            "MATCH (n:A) RETURN count(n) AS c",
            graph_routes::ALL_ON,
            None,
        )
        .await
        .unwrap(),
    );
    assert_eq!(total, SEEDS as i64);
    for shape in shapes {
        let yes = format!("MATCH (n:A) WHERE EXISTS {{ {shape} }} RETURN count(n) AS c");
        let no = format!("MATCH (n:A) WHERE NOT EXISTS {{ {shape} }} RETURN count(n) AS c");
        let rows = format!("MATCH (n:A) WHERE EXISTS {{ {shape} }} RETURN n.uid AS u");
        set_switches_for_tests(Some(graph_routes::ALL_ON));
        let text = explain(&plan_for(&w, &yes));
        set_switches_for_tests(None);
        assert!(
            text.contains("HashSemiJoin"),
            "a whole-label EXISTS stays decorrelated:\n{text}"
        );
        let y = count_of(&run(&w, &yes, graph_routes::ALL_ON, None).await.unwrap());
        let n = count_of(&run(&w, &no, graph_routes::ALL_ON, None).await.unwrap());
        assert_eq!(y + n, total, "{shape}: yes {y} + no {n}");
        assert!(y > 0 && n > 0, "{shape} must split the label");
        for q in [&yes, &no, &rows] {
            let old = run(&w, q, graph_routes::ALL_OFF, None).await.unwrap();
            let mut new = run(&w, q, graph_routes::ALL_ON, None).await.unwrap();
            let mut old_sorted = old.clone();
            old_sorted.sort();
            new.sort();
            assert_eq!(old_sorted, new, "{q}");
        }
    }
}

#[tokio::test]
async fn whole_label_exists_stays_under_the_row_cap() {
    let w = fixture().await;
    // About 7,500 matching edges against a cap of 5,000 rows: the build
    // side holds one row per seed (1,000 seeds have a B neighbour).
    let q = "MATCH (n:A) WHERE EXISTS { MATCH (n)-[:R]->(:B) } RETURN count(n) AS c";
    let uncapped = run(&w, q, graph_routes::ALL_ON, None).await.unwrap();
    let before = graph_routes::counters().semi_join_semi_builds;
    let capped = run(&w, q, graph_routes::ALL_ON, Some(5_000)).await.unwrap();
    assert_eq!(capped, uncapped);
    assert!(graph_routes::counters().semi_join_semi_builds > before);
    let old = run(&w, q, graph_routes::ALL_OFF, Some(5_000)).await;
    assert!(
        matches!(old, Err(ExecError::RowCap(5_000))),
        "3.5.4 held one build row per edge: {old:?}"
    );
}

#[tokio::test]
async fn anchored_exists_stays_correlated() {
    let w = fixture().await;
    let q = "MATCH (n:A {uid: $x}) WHERE EXISTS { MATCH (n)-[:R]->() } RETURN n.uid AS u";
    set_switches_for_tests(Some(graph_routes::ALL_ON));
    let new_text = explain(&plan_for(&w, q));
    set_switches_for_tests(Some(graph_routes::ALL_OFF));
    let old_text = explain(&plan_for(&w, q));
    set_switches_for_tests(None);
    assert!(
        new_text.contains("SemiApply") && !new_text.contains("HashSemiJoin"),
        "anchored EXISTS keeps the correlated probe:\n{new_text}"
    );
    assert!(
        old_text.contains("HashSemiJoin"),
        "3.5.4 decorrelated it:\n{old_text}"
    );
    let old = run(&w, q, graph_routes::ALL_OFF, None).await.unwrap();
    let new = run(&w, q, graph_routes::ALL_ON, None).await.unwrap();
    assert_eq!(old, new);
    assert_eq!(new.len(), 1, "u9 has R edges");
    // Small outer sides stay correlated; their rows still agree.
    for q in [
        "MATCH (n:A) WHERE n.p < 40 AND EXISTS { MATCH (n)-[:R]->(m:B) WHERE m.p > 4 } RETURN n.uid AS u",
        "MATCH (n:A) WHERE n.p < 40 AND NOT EXISTS { MATCH (n)-[:R]->() } RETURN n.uid AS u",
        "MATCH (n:A) WHERE n.p < 40 AND EXISTS { MATCH (n)-[:R*2..3]->(m:B) } RETURN n.uid AS u",
    ] {
        let mut old = run(&w, q, graph_routes::ALL_OFF, None).await.unwrap();
        let mut new = run(&w, q, graph_routes::ALL_ON, None).await.unwrap();
        old.sort();
        new.sort();
        assert_eq!(old, new, "{q}");
        assert!(!new.is_empty(), "{q}");
    }
}

#[tokio::test]
async fn correlated_exists_honours_the_deadline() {
    let w = fixture().await;
    // An unlabelled outer keeps the SemiApply; no `m.p = -1` exists, so
    // every probe walks its whole neighbourhood.
    let q = "MATCH (n) WHERE n.p >= 0 AND EXISTS { MATCH (n)-[:R*1..8]-(m) WHERE m.p = -1 } RETURN count(n) AS c";
    set_switches_for_tests(Some(graph_routes::ALL_ON));
    let plan = plan_for(&w, q);
    let snap = w.snapshot();
    let started = Instant::now();
    let result = execute_with_limits(
        &plan,
        &snap,
        &Params::new(),
        Some(Instant::now() + Duration::from_millis(50)),
        None,
    )
    .await;
    set_switches_for_tests(None);
    assert!(matches!(result, Err(ExecError::Timeout)), "{result:?}");
    assert!(
        started.elapsed() < Duration::from_secs(5),
        "the deadline fired late: {:?}",
        started.elapsed()
    );
}

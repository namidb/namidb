//! A stored NaN satisfies no comparison, whichever plan evaluates it.
//!
//! openCypher compares NaN with nothing: `NaN = 1.0`, `NaN < 1.0` and
//! `NaN >= 1.0` are all false, and the expression evaluator agrees. A
//! comparison folded into a scan as a storage predicate used to compare NaN as
//! equal to every float, so `WHERE p.x = 1.0`, `<= 1.0` and `>= 1.0` returned
//! the NaN-valued nodes when the predicate ran in the scan and not when the
//! same comparison ran as a filter (a chain walked from a bound node applies
//! it as a filter): the answer depended on the plan chosen. A NaN can only be
//! stored through the storage API (Cypher stores a NaN result as null), so the
//! corpus here is written through it, partly flushed and partly in the
//! memtable.

use std::collections::BTreeMap;
use std::sync::Arc;

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::schema::{DataType, EdgeTypeDef, LabelDef, PropertyDef, Schema, SchemaBuilder};
use namidb_core::value::Value as CoreValue;
use namidb_query::exec::plan_routes::{self, Route};
use namidb_query::{execute, explain, lower, optimize, parse, LogicalPlan, Params, StatsCatalog};
use namidb_storage::{EdgeWriteRecord, NamespacePaths, NodeWriteRecord, WriterSession};
use object_store::memory::InMemory;

const PEOPLE: usize = 40;

fn schema() -> Schema {
    SchemaBuilder::new()
        .label(LabelDef {
            name: "P".into(),
            properties: vec![
                PropertyDef::new("k", DataType::Int64, false).unwrap(),
                PropertyDef::new("x", DataType::Float64, true).unwrap(),
            ],
        })
        .unwrap()
        .edge_type(EdgeTypeDef {
            name: "R".into(),
            src_label: "P".into(),
            dst_label: "P".into(),
            properties: vec![],
        })
        .unwrap()
        .build()
}

/// `x` of person `k`: NaN for every fourth person, else `k / 2`.
fn x_of(k: usize) -> f64 {
    if k.is_multiple_of(4) {
        f64::NAN
    } else {
        k as f64 / 2.0
    }
}

async fn corpus(name: &str) -> WriterSession {
    let paths = NamespacePaths::new("tenants", NamespaceId::new(name).unwrap());
    let mut writer = WriterSession::open(Arc::new(InMemory::new()), paths)
        .await
        .unwrap();
    let people: Vec<NodeId> = (0..PEOPLE).map(|_| NodeId::new()).collect();
    let write = |writer: &mut WriterSession, range: std::ops::Range<usize>| {
        for k in range.clone() {
            let mut properties = BTreeMap::new();
            properties.insert("k".to_string(), CoreValue::I64(k as i64));
            properties.insert("x".to_string(), CoreValue::F64(x_of(k)));
            writer
                .upsert_node(
                    "P",
                    people[k],
                    &NodeWriteRecord {
                        properties,
                        schema_version: 1,
                        ..Default::default()
                    },
                )
                .unwrap();
        }
        for k in range {
            for step in [1, 5] {
                writer
                    .upsert_edge(
                        "R",
                        people[k],
                        people[(k + step) % PEOPLE],
                        &EdgeWriteRecord {
                            properties: BTreeMap::new(),
                            schema_version: 1,
                        },
                    )
                    .unwrap();
            }
        }
    };
    write(&mut writer, 0..PEOPLE - 6);
    writer.commit_batch().await.unwrap();
    writer.flush(schema()).await.unwrap();
    write(&mut writer, PEOPLE - 6..PEOPLE);
    writer.commit_batch().await.unwrap();
    writer
}

fn plan_of(writer: &WriterSession, query: &str) -> LogicalPlan {
    let snapshot = writer.snapshot();
    let catalog = StatsCatalog::from_manifest(&snapshot.manifest().manifest);
    optimize(lower(&parse(query).unwrap()).unwrap(), &catalog)
}

/// Sorted rows of `query` with the listed plan routes off.
async fn rows(writer: &WriterSession, query: &str, off: &[Route]) -> (Vec<String>, LogicalPlan) {
    plan_routes::set_for_tests(Some(off));
    let plan = plan_of(writer, query);
    let result = execute(&plan, &writer.snapshot(), &Params::new()).await;
    plan_routes::set_for_tests(None);
    let mut out: Vec<String> = result
        .unwrap_or_else(|e| panic!("{query}: {e}"))
        .iter()
        .map(|row| {
            row.bindings
                .iter()
                .map(|(column, value)| format!("{column}={value:?}"))
                .collect::<Vec<_>>()
                .join("|")
        })
        .collect();
    out.sort();
    (out, plan)
}

fn has_scan_predicates(plan: &LogicalPlan) -> bool {
    matches!(plan, LogicalPlan::NodeScan { predicates, .. } if !predicates.is_empty())
        || plan.children().into_iter().any(has_scan_predicates)
}

/// The comparisons pushdown folds into the scan, with the Rust answer for a
/// value (`None` never matches: NaN).
type Case = (&'static str, fn(f64) -> bool);
const CASES: [Case; 8] = [
    ("= 1.5", |x| x == 1.5),
    (">= 1.0", |x| x >= 1.0),
    ("<= 10.0", |x| x <= 10.0),
    ("> 3.0", |x| x > 3.0),
    ("< 7.5", |x| x < 7.5),
    ("= 3", |x| x == 3.0),
    (">= 4", |x| x >= 4.0),
    ("IN [1.5, 2.5, 3.0]", |x| x == 1.5 || x == 2.5 || x == 3.0),
];

/// The scan's storage predicate and the same comparison evaluated as an
/// expression return the same people, and no NaN-valued one.
#[tokio::test]
async fn a_folded_comparison_never_matches_a_stored_nan() {
    let writer = corpus("nan-scan-predicates").await;
    for (comparison, holds) in CASES {
        let folded = format!("MATCH (p:P) WHERE p.x {comparison} RETURN p.k AS k");
        let (got, plan) = rows(&writer, &folded, &[]).await;
        assert!(
            has_scan_predicates(&plan),
            "{folded} was not folded into the scan:\n{}",
            explain(&plan)
        );
        // `coalesce` keeps the comparison out of the scan: the executor's
        // own comparison decides.
        let filtered =
            format!("MATCH (p:P) WHERE coalesce(p.x {comparison}, false) RETURN p.k AS k");
        let (want, filtered_plan) = rows(&writer, &filtered, &[]).await;
        assert!(!has_scan_predicates(&filtered_plan), "{filtered}");
        assert_eq!(got, want, "{comparison}");
        let mut expected: Vec<String> = (0..PEOPLE)
            .filter(|k| holds(x_of(*k)))
            .map(|k| format!("k=Integer({k})"))
            .collect();
        expected.sort();
        assert_eq!(got, expected, "{comparison}");
        assert!(!got.is_empty(), "{comparison}");
    }
}

/// A chain toward a bound node whose first node carries a folded comparison
/// gives the same rows walked from the bound end (the comparison applied as
/// a filter) as scanned from the first node (the comparison in the scan).
#[tokio::test]
async fn a_chain_from_a_filtered_first_node_gives_one_answer_over_nan() {
    use namidb_query::optimize::bound_chain::set_scan_predicates_for_tests;
    let writer = corpus("nan-bound-chain").await;
    for (comparison, _) in CASES {
        for anchor in [3, 8, 21, 37] {
            let query = format!(
                "MATCH (a:P {{k: {anchor}}}) WITH a \
                 MATCH (x:P)-[:R]-(y:P)-[:R]-(a) WHERE x.x {comparison} RETURN x.k, y.k"
            );
            let (walked, _) = rows(&writer, &query, &[]).await;
            set_scan_predicates_for_tests(Some(false));
            let (scanned, scanned_plan) = rows(&writer, &query, &[]).await;
            set_scan_predicates_for_tests(None);
            assert!(
                has_scan_predicates(&scanned_plan),
                "{query}\n{}",
                explain(&scanned_plan)
            );
            let (written, _) = rows(&writer, &query, &[Route::AnchorSelectivity]).await;
            assert_eq!(walked, scanned, "{query}");
            assert_eq!(walked, written, "{query}");
            assert!(
                walked.iter().all(|row| {
                    let k: usize = row
                        .split('|')
                        .next()
                        .and_then(|c| c.strip_prefix("x.k=Integer("))
                        .and_then(|c| c.strip_suffix(')'))
                        .unwrap()
                        .parse()
                        .unwrap();
                    !x_of(k).is_nan()
                }),
                "{query}: {walked:?}"
            );
        }
    }
}

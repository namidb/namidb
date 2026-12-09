//! 3.7: a chain of hops from a new labelled node to a node an earlier clause
//! bound walks from the bound node.
//!
//! Every check is differential: the same statement planned and executed
//! with the anchor routes switched off (the left-to-right plan) is the
//! oracle, on a flushed store with an unflushed delta on top. The new plan
//! must also have dropped the scan of the chain's first node.

use std::collections::BTreeMap;
use std::sync::Arc;

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::schema::{DataType, EdgeTypeDef, LabelDef, PropertyDef, Schema, SchemaBuilder};
use namidb_core::value::Value as CoreValue;
use namidb_query::exec::plan_routes::{self, Route};
use namidb_query::{execute, explain, lower, optimize, parse, LogicalPlan, Params, StatsCatalog};
use namidb_storage::{EdgeWriteRecord, NamespacePaths, NodeWriteRecord, WriterSession};
use object_store::memory::InMemory;
use object_store::ObjectStore;

const PEOPLE: usize = 60;
const MESSAGES: usize = 240;

fn schema() -> Schema {
    SchemaBuilder::new()
        .label(LabelDef {
            name: "P".into(),
            properties: vec![PropertyDef::new("k", DataType::Int64, false).unwrap()],
        })
        .unwrap()
        .label(LabelDef {
            name: "M".into(),
            properties: vec![PropertyDef::new("k", DataType::Int64, false).unwrap()],
        })
        .unwrap()
        .edge_type(EdgeTypeDef {
            name: "R".into(),
            src_label: "P".into(),
            dst_label: "P".into(),
            properties: vec![],
        })
        .unwrap()
        .edge_type(EdgeTypeDef {
            name: "S".into(),
            src_label: "M".into(),
            dst_label: "P".into(),
            properties: vec![],
        })
        .unwrap()
        .build()
}

fn node(k: i64) -> NodeWriteRecord {
    let mut properties = BTreeMap::new();
    properties.insert("k".to_string(), CoreValue::I64(k));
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

/// People in a ring with chords (`R`, directed, no parallel edges), and
/// messages each created by one person (`S`). The last people, their edges
/// and the last messages stay in the memtable.
async fn corpus(name: &str) -> WriterSession {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = NamespacePaths::new("tenants", NamespaceId::new(name).unwrap());
    let mut writer = WriterSession::open(store, paths).await.unwrap();
    let people: Vec<NodeId> = (0..PEOPLE).map(|_| NodeId::new()).collect();
    let messages: Vec<NodeId> = (0..MESSAGES).map(|_| NodeId::new()).collect();
    let write = |writer: &mut WriterSession,
                 persons: std::ops::Range<usize>,
                 msgs: std::ops::Range<usize>| {
        for p in persons.clone() {
            writer.upsert_node("P", people[p], &node(p as i64)).unwrap();
        }
        for p in persons {
            for step in [1, 7] {
                let q = (p + step) % PEOPLE;
                writer
                    .upsert_edge("R", people[p], people[q], &edge())
                    .unwrap();
            }
            if p % 5 == 0 {
                let q = (p * 13 + 3) % PEOPLE;
                if q != p && q != (p + 1) % PEOPLE && q != (p + 7) % PEOPLE {
                    writer
                        .upsert_edge("R", people[p], people[q], &edge())
                        .unwrap();
                }
            }
        }
        for m in msgs {
            writer
                .upsert_node("M", messages[m], &node(m as i64))
                .unwrap();
            writer
                .upsert_edge("S", messages[m], people[(m * 7) % PEOPLE], &edge())
                .unwrap();
        }
    };
    write(&mut writer, 0..PEOPLE - 4, 0..MESSAGES - 10);
    writer.commit_batch().await.unwrap();
    writer.flush(schema()).await.unwrap();
    writer.compact_l0(&schema()).await.unwrap();
    write(&mut writer, PEOPLE - 4..PEOPLE, MESSAGES - 10..MESSAGES);
    writer.commit_batch().await.unwrap();
    writer
}

fn plan_of(writer: &WriterSession, query: &str) -> LogicalPlan {
    let snapshot = writer.snapshot();
    let catalog = StatsCatalog::from_manifest(&snapshot.manifest().manifest);
    optimize(lower(&parse(query).unwrap()).unwrap(), &catalog)
}

/// Rows of `query` with the listed routes off (`None`: all on), sorted.
async fn rows(writer: &WriterSession, query: &str, off: &[Route]) -> (Vec<String>, LogicalPlan) {
    plan_routes::set_for_tests(Some(off));
    let plan = plan_of(writer, query);
    let snapshot = writer.snapshot();
    let result = execute(&plan, &snapshot, &Params::new()).await;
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

fn scans_alias(plan: &LogicalPlan, wanted: &str) -> bool {
    matches!(plan, LogicalPlan::NodeScan { alias, .. } if alias == wanted)
        || plan.children().into_iter().any(|c| scans_alias(c, wanted))
}

/// (statement, the chain's first node: no longer scanned, expected rows > 0)
const CASES: [(&str, &str, bool); 16] = [
    (
        "MATCH (a:P {k: 3}) WITH a MATCH (x:P)-[:R]-(y:P)-[:R]-(a) RETURN x.k, y.k",
        "x",
        true,
    ),
    (
        "MATCH (a:P) WHERE a.k < 4 WITH a MATCH (x:P)-[:R]->(y:P)-[:R]->(a) RETURN a.k, x.k, y.k",
        "x",
        true,
    ),
    (
        "MATCH (a:P {k: 5}) WITH a MATCH (m:M)-[:S]->(y:P)-[:R]-(a) WHERE m.k % 3 = y.k % 3 \
         RETURN m.k, y.k",
        "m",
        true,
    ),
    (
        "MATCH (a:P {k: 7}) WITH a MATCH (x:P)-[r1:R]-(y:P)-[r2:R]-(z:P)-[r3:R]-(a) \
         RETURN x.k, y.k, z.k, startNode(r1).k, endNode(r3).k",
        "x",
        true,
    ),
    (
        "MATCH (a:P {k: 2}) WITH a MATCH p = (x:P)-[:R]-(y:P)-[:R]-(a) \
         RETURN [n IN nodes(p) | n.k] AS ns, [r IN relationships(p) | startNode(r).k] AS rs",
        "x",
        true,
    ),
    (
        "UNWIND [1, 1, 58] AS u MATCH (a:P {k: u}) WITH a, u \
         MATCH (x:P)-[:R]->(y)-[:R]->(a) RETURN u, x.k, y.k",
        "x",
        true,
    ),
    (
        "MATCH (a:P {k: 4}), (b:P {k: 57}) WITH a, b \
         MATCH (x:P)-[:R]-(y:P)-[:R]-(a) WHERE x <> b AND y.k <> b.k RETURN x.k, y.k",
        "x",
        true,
    ),
    (
        "MATCH (a {k: 3}) WITH a MATCH (x:P)-[:R]-(y:P)-[:R]-(a:M) RETURN x.k",
        "x",
        false,
    ),
    (
        "MATCH (a:P {k: 1}) WITH a MATCH (x:P)-[:R]-(:P)-[:R]-(a) RETURN x.k, count(*) AS c",
        "x",
        true,
    ),
    (
        "MATCH (a:P {k: 9}) WITH a MATCH (x:P)<-[:R]-(y:P)<-[:S]-(m:M), (y)-[:R]-(a) \
         RETURN x.k, y.k, m.k",
        "",
        true,
    ),
    // `WHERE z IN <collected list>`: walk back from the list's nodes.
    (
        "MATCH (a:P {k: 3})-[:R]-(f:P) WITH collect(f) AS fs \
         MATCH (x:P)-[:R]->(z) WHERE z IN fs RETURN x.k, z.k",
        "x",
        true,
    ),
    // Duplicates in the list (1 is a neighbour of both 0 and 2).
    (
        "MATCH (a:P) WHERE a.k < 3 MATCH (a)-[:R]-(f:P) WITH collect(f) AS fs \
         MATCH (x:P)-[r:R]-(z:P) WHERE z IN fs AND x.k > z.k RETURN x.k, z.k, startNode(r).k",
        "x",
        true,
    ),
    // One list per group, a two-hop chain.
    (
        "MATCH (a:P) WHERE a.k < 4 MATCH (a)-[:R]->(f:P) WITH a, collect(f) AS fs \
         MATCH (x:P)-[:R]->(y:P)-[:R]->(z:P) WHERE z IN fs RETURN a.k, x.k, y.k, z.k",
        "x",
        true,
    ),
    (
        "MATCH (a:P) WHERE a.k < 10 MATCH (a)-[:R]->(f:P) WITH collect(f) AS fs \
         MATCH (m:M)-[:S]->(z:P) WHERE z IN fs RETURN m.k, z.k",
        "m",
        true,
    ),
    // A list of messages: no `R` hop ends on one.
    (
        "MATCH (a:P {k: 3})<-[:S]-(m:M) WITH collect(m) AS ms \
         MATCH (x:P)-[:R]->(z) WHERE z IN ms RETURN x.k",
        "",
        false,
    ),
    // The last node's label must still hold.
    (
        "MATCH (a:P {k: 3})<-[:S]-(m:M) WITH collect(m) + collect(a) AS ms, a \
         MATCH (x:P)-[:R]->(z:P) WHERE z IN ms RETURN x.k",
        "",
        true,
    ),
];

#[tokio::test]
async fn a_chain_into_a_bound_node_keeps_its_rows_and_drops_the_scan() {
    let writer = corpus("bound-chain").await;
    for (query, first, nonempty) in CASES {
        let (want, _) = rows(&writer, query, &[Route::AnchorSelectivity]).await;
        let (got, plan) = rows(&writer, query, &[]).await;
        assert_eq!(got, want, "{query}\n{}", explain(&plan));
        assert_eq!(!want.is_empty(), nonempty, "{query}: {want:?}");
        if !first.is_empty() {
            assert!(
                !scans_alias(&plan, first),
                "{query} still scans `{first}`:\n{}",
                explain(&plan)
            );
        }
    }
}

/// Answers checked by hand on the ring: `a` = 3 has in-neighbours 2 and
/// 59 (3 - 1, 3 - 7 mod 60) and out-neighbours 4 and 10.
#[tokio::test]
async fn known_answers_on_the_ring() {
    let writer = corpus("bound-chain-known").await;
    let (got, plan) = rows(
        &writer,
        "MATCH (a:P {k: 3}) WITH a MATCH (x:P)-[:R]->(y:P)-[:R]->(a) \
         WHERE y.k = 2 RETURN x.k",
        &[],
    )
    .await;
    // Into 2: from 1 (2 - 1) and 55 (2 - 7 mod 60); chord sources p % 5 == 0
    // with (13p + 3) % 60 == 2 do not exist (13p == 59 mod 60 has none
    // with p a multiple of 5).
    assert_eq!(
        got,
        vec!["x.k=Integer(1)", "x.k=Integer(55)"],
        "{}",
        explain(&plan)
    );
    assert!(!scans_alias(&plan, "x"), "{}", explain(&plan));
}

/// A filter on the chain's first node that pushdown folded into its scan
/// (`(x:P {k: ...})`, a range, an IN list of literals, IS NOT NULL) no
/// longer keeps the written plan: the walk from the bound end applies it as
/// a filter. Rows equal the left-to-right plan's; with
/// NAMIDB_ANCHOR_SCAN_PREDICATES off the scan stays.
#[tokio::test]
async fn a_filtered_first_node_still_walks_from_the_bound_end() {
    use namidb_query::optimize::bound_chain::set_scan_predicates_for_tests;
    let writer = corpus("bound-chain-filtered").await;
    let cases = [
        "MATCH (a:P {k: 3}) WITH a MATCH (x:P)-[:R]-(y:P)-[:R]-(a) WHERE x.k < 50 RETURN x.k, y.k",
        "MATCH (a:P {k: 3}) WITH a MATCH (x:P)-[:R]->(y:P)-[:R]->(a) \
         WHERE x.k IS NOT NULL AND x.k >= 1 RETURN x.k, y.k",
        "MATCH (a:P {k: 8}) WITH a MATCH (x:P)-[:R]-(y:P)-[:R]-(a) \
         WHERE x.k IN [1, 2, 7, 14, 15, 9, 0, 58, 3] RETURN x.k, y.k",
        "MATCH (a:P {k: 5}) WITH a MATCH (m:M)-[:S]->(y:P)-[:R]-(a) WHERE m.k > 20 \
         RETURN m.k, y.k",
        "MATCH (a:P {k: 3})-[:R]-(f:P) WITH collect(f) AS fs \
         MATCH (x:P)-[:R]->(z) WHERE z IN fs AND x.k <= 40 RETURN x.k, z.k",
        "MATCH (a:P) WHERE a.k < 10 MATCH (a)-[:R]->(f:P) WITH collect(f) AS fs \
         MATCH (m:M)-[:S]->(z:P) WHERE z IN fs AND m.k <> 3 AND m.k > 0 RETURN m.k, z.k",
    ];
    for query in cases {
        let (want, _) = rows(&writer, query, &[Route::AnchorSelectivity]).await;
        let (got, plan) = rows(&writer, query, &[]).await;
        assert_eq!(got, want, "{query}\n{}", explain(&plan));
        assert!(!want.is_empty(), "{query}");
        let first = if query.contains("(m:M)") { "m" } else { "x" };
        assert!(
            !scans_alias(&plan, first),
            "{query} still scans `{first}`:\n{}",
            explain(&plan)
        );
        set_scan_predicates_for_tests(Some(false));
        let (off, off_plan) = rows(&writer, query, &[]).await;
        set_scan_predicates_for_tests(None);
        assert_eq!(off, want, "{query}");
        assert!(
            scans_alias(&off_plan, first),
            "{query}\n{}",
            explain(&off_plan)
        );
    }
}

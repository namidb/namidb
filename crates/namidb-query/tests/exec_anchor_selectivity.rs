//! 3.6: a pattern starts at its most selective node wherever it is
//! written, and a node pinned by an indexed property of an already-bound
//! node is looked up per bound row.
//!
//! Every check is differential: the same statement planned and executed
//! with the 3.6 routes switched off (the 3.5.5 plans) is the oracle, on a
//! flushed store with an unflushed delta on top (so the lookups see both
//! the indexed files and the memtable). The new plans must also hold the
//! lookup the route promises, and no scan of the label it replaces.

use std::sync::Arc;

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::schema::{DataType, EdgeTypeDef, LabelDef, PropertyDef, Schema, SchemaBuilder};
use namidb_core::value::Value as CoreValue;
use namidb_query::exec::plan_routes::{self, Route};
use namidb_query::{execute, explain, lower, optimize, parse, LogicalPlan, Params, StatsCatalog};
use namidb_storage::{EdgeWriteRecord, NamespacePaths, NodeWriteRecord, WriterSession};
use object_store::memory::InMemory;
use object_store::ObjectStore;

const PEOPLE: usize = 48;
const CITIES: usize = 4;

fn schema() -> Schema {
    SchemaBuilder::new()
        .label(LabelDef {
            name: "Person".into(),
            properties: vec![
                PropertyDef::new("name", DataType::Utf8, false).unwrap(),
                PropertyDef::new("kind", DataType::Utf8, true).unwrap(),
                PropertyDef::new("ref", DataType::Utf8, true).unwrap(),
                PropertyDef::new("nref", DataType::Int64, true).unwrap(),
                PropertyDef::new("fref", DataType::Float64, true).unwrap(),
            ],
        })
        .unwrap()
        .label(LabelDef {
            name: "Identifier".into(),
            properties: vec![
                PropertyDef::new("uid", DataType::Utf8, false)
                    .unwrap()
                    .with_unique(true),
                PropertyDef::new("num", DataType::Int64, false)
                    .unwrap()
                    .with_unique(true),
                PropertyDef::new("kind", DataType::Utf8, true).unwrap(),
            ],
        })
        .unwrap()
        .label(LabelDef {
            name: "City".into(),
            properties: vec![PropertyDef::new("code", DataType::Utf8, false).unwrap()],
        })
        .unwrap()
        .edge_type(EdgeTypeDef {
            name: "HAS_ID".into(),
            src_label: "Person".into(),
            dst_label: "Identifier".into(),
            properties: vec![PropertyDef::new("since", DataType::Int64, true).unwrap()],
        })
        .unwrap()
        .edge_type(EdgeTypeDef {
            name: "ALT_ID".into(),
            src_label: "Person".into(),
            dst_label: "Identifier".into(),
            properties: vec![PropertyDef::new("since", DataType::Int64, true).unwrap()],
        })
        .unwrap()
        .edge_type(EdgeTypeDef {
            name: "LIVES_IN".into(),
            src_label: "Person".into(),
            dst_label: "City".into(),
            properties: vec![],
        })
        .unwrap()
        .build()
}

fn node(props: Vec<(&str, CoreValue)>) -> NodeWriteRecord {
    NodeWriteRecord {
        properties: props.into_iter().map(|(k, v)| (k.to_string(), v)).collect(),
        schema_version: 1,
        ..Default::default()
    }
}

fn edge(props: Vec<(&str, CoreValue)>) -> EdgeWriteRecord {
    EdgeWriteRecord {
        properties: props.into_iter().map(|(k, v)| (k.to_string(), v)).collect(),
        schema_version: 1,
    }
}

/// People `p<i>` in `range`, each with a main identifier `u<2i>` (num `2i`,
/// over `HAS_ID`), an alternate one `u<2i+1>` (over `ALT_ID`) and a city;
/// `ref` / `nref` point at another person's main identifier, `fref` at its
/// alternate one.
fn write_people(writer: &mut WriterSession, cities: &[NodeId], range: std::ops::Range<usize>) {
    for ordinal in range {
        let person = NodeId::new();
        let target = (ordinal * 7 + 3) % PEOPLE;
        writer
            .upsert_node(
                "Person",
                person,
                &node(vec![
                    ("name", CoreValue::Str(format!("p{ordinal:02}"))),
                    ("kind", CoreValue::Str(format!("k{}", ordinal % 3))),
                    ("ref", CoreValue::Str(format!("u{}", target * 2))),
                    ("nref", CoreValue::I64((target * 2) as i64)),
                    ("fref", CoreValue::F64((target * 2 + 1) as f64)),
                ]),
            )
            .unwrap();
        for slot in 0..2 {
            let id = NodeId::new();
            let n = ordinal * 2 + slot;
            writer
                .upsert_node(
                    "Identifier",
                    id,
                    &node(vec![
                        ("uid", CoreValue::Str(format!("u{n}"))),
                        ("num", CoreValue::I64(n as i64)),
                        (
                            "kind",
                            CoreValue::Str(if slot == 0 { "main" } else { "alt" }.into()),
                        ),
                    ]),
                )
                .unwrap();
            writer
                .upsert_edge(
                    if slot == 0 { "HAS_ID" } else { "ALT_ID" },
                    person,
                    id,
                    &edge(vec![("since", CoreValue::I64((n % 4) as i64))]),
                )
                .unwrap();
        }
        writer
            .upsert_edge("LIVES_IN", person, cities[ordinal % CITIES], &edge(vec![]))
            .unwrap();
    }
}

async fn corpus(name: &str) -> WriterSession {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = NamespacePaths::new("tenants", NamespaceId::new(name).unwrap());
    let mut writer = WriterSession::open(store, paths).await.unwrap();
    let mut cities = Vec::new();
    for c in 0..CITIES {
        let id = NodeId::new();
        cities.push(id);
        writer
            .upsert_node(
                "City",
                id,
                &node(vec![("code", CoreValue::Str(format!("c{c}")))]),
            )
            .unwrap();
    }
    write_people(&mut writer, &cities, 0..PEOPLE - 6);
    writer.commit_batch().await.unwrap();
    writer.flush(schema()).await.unwrap();
    writer.compact_l0(&schema()).await.unwrap();
    // An unflushed delta on top of the indexed files.
    write_people(&mut writer, &cities, PEOPLE - 6..PEOPLE);
    writer.commit_batch().await.unwrap();
    writer
}

fn plan_of(writer: &WriterSession, query: &str) -> LogicalPlan {
    let snapshot = writer.snapshot();
    let catalog = StatsCatalog::from_manifest(&snapshot.manifest().manifest);
    optimize(lower(&parse(query).unwrap()).unwrap(), &catalog)
}

/// Rows of `query` with the listed routes off (`None`: all on), sorted.
async fn rows(writer: &WriterSession, query: &str, off: &[Route]) -> Vec<String> {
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
    out
}

const OFF: [Route; 2] = [Route::AnchorSelectivity, Route::CorrelatedLookup];

fn scans(plan: &LogicalPlan, label: &str) -> bool {
    matches!(plan, LogicalPlan::NodeScan { label: Some(l), .. } if l == label)
        || plan.children().into_iter().any(|c| scans(c, label))
}

fn hash_joins(plan: &LogicalPlan) -> bool {
    matches!(plan, LogicalPlan::HashJoin { .. }) || plan.children().into_iter().any(hash_joins)
}

/// A `NodeByPropertyValue` (or `NodeById`) binding `alias`; `correlated`
/// asks for one fed by bound rows.
fn looks_up(plan: &LogicalPlan, alias: &str, correlated: bool) -> bool {
    let here = match plan {
        LogicalPlan::NodeByPropertyValue {
            alias: a, input, ..
        }
        | LogicalPlan::NodeById {
            alias: a, input, ..
        } => a == alias && (matches!(input.as_ref(), LogicalPlan::Empty) != correlated),
        _ => false,
    };
    here || plan
        .children()
        .into_iter()
        .any(|c| looks_up(c, alias, correlated))
}

async fn assert_parity(writer: &WriterSession, query: &str) -> Vec<String> {
    let new = rows(writer, query, &[]).await;
    let old = rows(writer, query, &OFF).await;
    assert!(!new.is_empty(), "{query}: the fixture must match something");
    assert_eq!(new, old, "{query}: rows must equal the 3.5.5 plan's");
    new
}

/// P11: the uniquely keyed end anchors the pattern whatever its position,
/// direction, the root's filter or a branch next to it.
#[tokio::test]
async fn the_unique_end_anchors_every_spelling() {
    let writer = corpus("fpl-anchor").await;
    let anchored = [
        // Root filtered by WHERE, by an inline map, in either direction.
        "MATCH (p:Person)-[r:HAS_ID]->(i:Identifier {uid: 'u14'}) WHERE p.kind = 'k1' \
         RETURN p.name AS name, r.since AS since, i.uid AS uid",
        "MATCH (p:Person {kind: 'k1'})-[r:HAS_ID]->(i:Identifier) WHERE i.uid = 'u14' \
         RETURN p.name AS name, r.since AS since, i.uid AS uid",
        "MATCH (p:Person)-[:HAS_ID]-(i:Identifier {uid: 'u14'}) WHERE p.kind <> 'zz' \
         RETURN p, i",
        // A branch next to the pinned hop.
        "MATCH (p:Person)-[:LIVES_IN]->(c:City), (p)-[:HAS_ID]->(i:Identifier {uid: 'u14'}) \
         RETURN p.name AS name, c.code AS code",
        // Relationship uniqueness across the branch: `r1` never is `r2`.
        "MATCH (p:Person)-[r1:HAS_ID|ALT_ID]->(j:Identifier), \
               (p)-[r2:HAS_ID]->(i:Identifier {uid: 'u14'}) \
         RETURN p.name AS name, j.uid AS other, r1.since AS s1, r2.since AS s2",
        "MATCH (p:Person)-[:ALT_ID]->(j:Identifier), (p)-[:HAS_ID]->(i:Identifier {uid: 'u14'}) \
         RETURN p.name AS name, j.uid AS other",
        // A longer chain whose first node is filtered.
        "MATCH (c:City)<-[:LIVES_IN]-(p:Person)-[:HAS_ID]->(i:Identifier {uid: 'u30'}) \
         WHERE c.code <> 'zz' RETURN c.code AS code, p.name AS name",
        // Numeric unique key, delta row (in the memtable only).
        "MATCH (p:Person)-[:ALT_ID]->(i:Identifier {num: 91}) WHERE p.kind <> 'zz' \
         RETURN p.name AS name, i.uid AS uid",
        // Two disconnected patterns, both anchored (the second one lowers
        // over the cross product with the first).
        "MATCH (p:Person)-[:HAS_ID]->(i:Identifier {uid: 'u14'}), \
               (q:Person)-[:ALT_ID]->(j:Identifier {uid: 'u41'}) \
         WHERE p.kind <> 'zz' AND q.kind <> 'zz' RETURN p.name AS a, q.name AS b",
        "MATCH (p:Person)-[:HAS_ID]->(i:Identifier {uid: 'u14'}), \
               (q:Person)-[:HAS_ID]->(j:Identifier {uid: 'u40'}) \
         RETURN p.name AS a, q.name AS b",
        "MATCH (p:Person)-[:HAS_ID]->(i:Identifier {uid: 'u14'}) WHERE p.kind = 'k1' \
         RETURN count(*) AS n",
    ];
    for query in anchored {
        assert_parity(&writer, query).await;
        let plan = plan_of(&writer, query);
        assert!(
            !scans(&plan, "Person"),
            "{query}: the Person scan must be gone:\n{}",
            explain(&plan)
        );
        let text = explain(&plan);
        assert!(
            text.contains("NodeByPropertyValue label=Identifier"),
            "{query}: EXPLAIN must show the anchor:\n{text}"
        );
    }
    // Without the route a root filtered by its inline map keeps its scan
    // (the oracle above really is the 3.5.5 plan).
    plan_routes::set_for_tests(Some(&OFF));
    let old = plan_of(&writer, anchored[1]);
    plan_routes::set_for_tests(None);
    assert!(scans(&old, "Person"), "{}", explain(&old));
    // A miss stays a miss.
    let none = rows(
        &writer,
        "MATCH (p:Person)-[:HAS_ID]->(i:Identifier {uid: 'nope'}) WHERE p.kind = 'k1' RETURN p",
        &[],
    )
    .await;
    assert!(none.is_empty());
}

/// P12: a node pinned by an indexed property of an already-bound node is
/// looked up per bound row, never scanned into a hash join.
#[tokio::test]
async fn a_property_of_a_bound_node_is_looked_up_per_row() {
    let writer = corpus("fpl-correlated").await;
    let correlated = [
        // WHERE over a longer pattern: reaches the cross product only after
        // pushdown.
        "MATCH (p:Person) WHERE p.kind = 'k1' \
         MATCH (i:Identifier)<-[:HAS_ID]-(q:Person) WHERE i.uid = p.ref \
         RETURN p.name AS p, q.name AS q, i.uid AS uid",
        // Inline map with an extra literal (pushed into the scan).
        "MATCH (p:Person) WHERE p.kind = 'k2' \
         MATCH (i:Identifier {uid: p.ref, kind: 'main'}) RETURN p.name AS p, i.uid AS uid",
        // Comma pattern with WHERE.
        "MATCH (p:Person), (i:Identifier) WHERE p.kind = 'k0' AND i.uid = p.ref \
         AND i.kind = 'main' RETURN p.name AS p, i.uid AS uid",
        // Numeric keys: integer and integral float, flushed and delta rows.
        "MATCH (p:Person) MATCH (i:Identifier) WHERE i.num = p.nref \
         RETURN p.name AS p, i.uid AS uid",
        "MATCH (p:Person) MATCH (i:Identifier) WHERE i.num = p.fref \
         RETURN p.name AS p, i.uid AS uid",
    ];
    for query in correlated {
        assert_parity(&writer, query).await;
        let plan = plan_of(&writer, query);
        assert!(
            looks_up(&plan, "i", true),
            "{query}: `i` must be a per-row lookup:\n{}",
            explain(&plan)
        );
        assert!(
            !hash_joins(&plan) && !scans(&plan, "Identifier"),
            "{query}: no Identifier scan / hash join:\n{}",
            explain(&plan)
        );
    }
    plan_routes::set_for_tests(Some(&OFF));
    let old = plan_of(&writer, correlated[0]);
    plan_routes::set_for_tests(None);
    assert!(scans(&old, "Identifier"), "{}", explain(&old));
}

/// P12: `y.key IN x.list` unwinds the distinct non-null elements and keeps
/// the IN on top, so duplicates and NULLs in the list change nothing.
#[tokio::test]
async fn an_in_list_of_a_bound_node_is_looked_up_per_element() {
    let writer = corpus("fpl-in-list").await;
    let queries = [
        "MATCH (p:Person) WHERE p.kind = 'k1' WITH p, [p.ref, p.ref, null, 'u3'] AS refs \
         MATCH (i:Identifier) WHERE i.uid IN refs RETURN p.name AS p, i.uid AS uid",
        "UNWIND [[1, 1.0, 2], [], [7.5, 9], null] AS keys \
         MATCH (i:Identifier) WHERE i.num IN keys RETURN keys, i.uid AS uid",
        "UNWIND [['u0', 'u0'], ['u4', 'nope']] AS keys \
         MATCH (i:Identifier)<-[:HAS_ID]-(p:Person) WHERE i.uid IN keys \
         RETURN keys, p.name AS p",
    ];
    for query in queries {
        let new = assert_parity(&writer, query).await;
        let plan = plan_of(&writer, query);
        assert!(
            looks_up(&plan, "i", true),
            "{query}: `i` must be a per-row lookup:\n{}",
            explain(&plan)
        );
        assert!(!scans(&plan, "Identifier"), "{}", explain(&plan));
        // Each (bound row, identifier) pair once.
        let mut dedup = new.clone();
        dedup.dedup();
        assert_eq!(dedup.len(), new.len(), "{query}: duplicated rows");
    }
}

/// Rows of `query` against the 3.5.5 plan: equal row sets, empty allowed.
async fn assert_parity_any(writer: &WriterSession, query: &str) -> Vec<String> {
    let new = rows(writer, query, &[]).await;
    let old = rows(writer, query, &OFF).await;
    assert_eq!(new, old, "{query}: rows must equal the 3.5.5 plan's");
    new
}

/// QR-1: an unnamed variable-length hop whose uniqueness pairs it with an
/// EARLIER named hop of the same MATCH cannot be moved before that hop (the
/// later hop cannot name it), so re-anchoring there must keep the check.
#[tokio::test]
async fn an_unnamed_var_length_hop_keeps_its_uniqueness_when_reanchored() {
    let writer = corpus("fpl-varlen-unique").await;
    // Each person has exactly one HAS_ID edge: the path to its main id must
    // use an edge other than `r`, so nothing matches (flushed and delta).
    for uid in ["u14", "u90"] {
        let query = format!(
            "MATCH (p:Person)-[r:HAS_ID]->(j), (p)-[:HAS_ID*1..3]->(i:Identifier {{uid: '{uid}'}}) \
             RETURN p.name AS name, j.uid AS other"
        );
        let new = assert_parity_any(&writer, &query).await;
        assert!(new.is_empty(), "{query}: {new:?}");
        let count = format!(
            "MATCH (p:Person)-[r:HAS_ID]->(j), (p)-[:HAS_ID*1..3]->(i:Identifier {{uid: '{uid}'}}) \
             RETURN count(*) AS n"
        );
        assert_parity_any(&writer, &count).await;
    }
    // Two candidate edges: `r` must be the other one (one row, not two).
    for uid in ["u14", "u90"] {
        let query = format!(
            "MATCH (p:Person)-[r:HAS_ID|ALT_ID]->(j), \
                   (p)-[:HAS_ID|ALT_ID*1..1]->(i:Identifier {{uid: '{uid}'}}) \
             RETURN p.name AS name, j.uid AS other"
        );
        let new = assert_parity_any(&writer, &query).await;
        assert_eq!(new.len(), 1, "{query}: {new:?}");
    }
}

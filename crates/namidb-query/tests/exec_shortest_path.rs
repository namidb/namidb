//! RFC-023: end-to-end execution tests for `shortestPath` and
//! `allShortestPaths`.
//!
//! The graph used here is the same 5-person KNOWS chain
//! `exec_match_expand` builds, deliberately shaped so several paths
//! exist between the same pair of endpoints:
//!
//! ```text
//!   Alice ──▶ Bob ──▶ Carol ──▶ Dave ──▶ Eve ──▶ Alice
//!     │                                        ▲
//!     └──────────────▶ Carol ──────────────────┘   (via Carol—shorter)
//! ```
//!
//! - Alice→Carol direct edge: 1 hop.
//! - Alice→Bob→Carol: 2 hops.
//! - Alice→Carol→Dave: 2 hops; Alice→Bob→Carol→Dave: 3 hops.

use std::collections::BTreeMap;
use std::sync::Arc;

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::value::Value as CoreValue;
use namidb_storage::{EdgeWriteRecord, NamespacePaths, NodeWriteRecord, WriterSession};
use object_store::memory::InMemory;
use object_store::ObjectStore;

use namidb_query::{execute, lower, parse, Params, RuntimeValue};

fn store() -> Arc<dyn ObjectStore> {
    Arc::new(InMemory::new())
}

fn paths(name: &str) -> NamespacePaths {
    NamespacePaths::new("tenants", NamespaceId::new(name).unwrap())
}

fn person(name: &str) -> NodeWriteRecord {
    let mut props: BTreeMap<String, CoreValue> = BTreeMap::new();
    props.insert("name".into(), CoreValue::Str(name.into()));
    NodeWriteRecord {
        properties: props,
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

async fn build_graph(writer: &mut WriterSession) -> [NodeId; 5] {
    let names = ["Alice", "Bob", "Carol", "Dave", "Eve"];
    let ids: [NodeId; 5] = std::array::from_fn(|_| NodeId::new());
    for (id, name) in ids.iter().zip(names.iter()) {
        writer.upsert_node("Person", *id, &person(name)).unwrap();
    }
    let edges = [
        (ids[0], ids[1]), // Alice -> Bob
        (ids[0], ids[2]), // Alice -> Carol (direct shortcut)
        (ids[1], ids[2]), // Bob   -> Carol
        (ids[2], ids[3]), // Carol -> Dave
        (ids[3], ids[4]), // Dave  -> Eve
        (ids[4], ids[0]), // Eve   -> Alice (back-edge for variety)
    ];
    for (src, dst) in edges {
        writer.upsert_edge("KNOWS", src, dst, &edge()).unwrap();
    }
    writer.commit_batch().await.unwrap();
    ids
}

#[tokio::test]
async fn shortest_path_alice_to_carol_is_one_hop() {
    let mut writer = WriterSession::open(store(), paths("sp-1hop"))
        .await
        .unwrap();
    let _ = build_graph(&mut writer).await;
    let snapshot = writer.snapshot();

    let q = parse(
        "MATCH (a:Person {name: 'Alice'}), (b:Person {name: 'Carol'}) \
         MATCH p = shortestPath((a)-[:KNOWS*..5]-(b)) \
         RETURN length(p) AS hops",
    )
    .unwrap();
    let plan = lower(&q).unwrap();
    let rows = execute(&plan, &snapshot, &Params::new()).await.unwrap();
    assert_eq!(
        rows.len(),
        1,
        "exactly one shortestPath row, got {}",
        rows.len()
    );
    match rows[0].get("hops") {
        Some(RuntimeValue::Integer(n)) => assert_eq!(*n, 1, "Alice -> Carol direct"),
        other => panic!("hops not integer: {:?}", other),
    }
}

#[tokio::test]
async fn shortest_path_alice_to_dave_is_two_hops() {
    let mut writer = WriterSession::open(store(), paths("sp-2hop"))
        .await
        .unwrap();
    let _ = build_graph(&mut writer).await;
    let snapshot = writer.snapshot();

    let q = parse(
        "MATCH (a:Person {name: 'Alice'}), (b:Person {name: 'Dave'}) \
         MATCH p = shortestPath((a)-[:KNOWS*..5]-(b)) \
         RETURN length(p) AS hops",
    )
    .unwrap();
    let plan = lower(&q).unwrap();
    let rows = execute(&plan, &snapshot, &Params::new()).await.unwrap();
    assert_eq!(rows.len(), 1);
    match rows[0].get("hops") {
        Some(RuntimeValue::Integer(n)) => assert_eq!(*n, 2),
        other => panic!("hops not integer: {:?}", other),
    }
}

#[tokio::test]
async fn all_shortest_paths_alice_to_dave_returns_minimum_length_only() {
    let mut writer = WriterSession::open(store(), paths("sp-all")).await.unwrap();
    let _ = build_graph(&mut writer).await;
    let snapshot = writer.snapshot();

    let q = parse(
        "MATCH (a:Person {name: 'Alice'}), (b:Person {name: 'Dave'}) \
         MATCH p = allShortestPaths((a)-[:KNOWS*..5]-(b)) \
         RETURN length(p) AS hops",
    )
    .unwrap();
    let plan = lower(&q).unwrap();
    let rows = execute(&plan, &snapshot, &Params::new()).await.unwrap();

    // Two paths of length 2:
    //   Alice -> Carol -> Dave
    //   Alice -> Bob -> Carol -> Dave   (this is length 3 — must NOT be emitted)
    // So only the 2-hop ones survive.
    assert!(
        !rows.is_empty(),
        "allShortestPaths must return at least one row"
    );
    for r in &rows {
        match r.get("hops") {
            Some(RuntimeValue::Integer(n)) => assert_eq!(
                *n, 2,
                "allShortestPaths must only emit minimum-length paths"
            ),
            other => panic!("hops not integer: {:?}", other),
        }
    }
}

#[tokio::test]
async fn shortest_path_with_an_open_upper_bound() {
    // An open `*` searches breadth-first until the target is reached (it
    // used to be refused).
    let mut writer = WriterSession::open(store(), paths("sp-open"))
        .await
        .unwrap();
    let _ = build_graph(&mut writer).await;
    let snapshot = writer.snapshot();
    for (q, hops) in [
        (
            "MATCH (a:Person {name: 'Alice'}), (b:Person {name: 'Dave'}) \
             MATCH p = shortestPath((a)-[:KNOWS*]-(b)) RETURN length(p) AS hops",
            2,
        ),
        (
            "MATCH (a:Person {name: 'Alice'}), (b:Person {name: 'Eve'}) \
             MATCH p = shortestPath((a)-[:KNOWS*1..]->(b)) RETURN length(p) AS hops",
            3,
        ),
    ] {
        let plan = lower(&parse(q).unwrap()).unwrap();
        let rows = execute(&plan, &snapshot, &Params::new()).await.unwrap();
        assert_eq!(rows.len(), 1, "{q}");
        assert_eq!(
            rows[0].get("hops"),
            Some(&RuntimeValue::Integer(hops)),
            "{q}"
        );
    }
}

#[tokio::test]
async fn shortest_path_to_a_new_endpoint_is_one_row_per_pair() {
    // `b` is not bound by a preceding MATCH. Until 2.2.0 this lowered
    // silently and `First` mode returned ONE arbitrary reachable node per
    // seed instead of one row per (src, dst) pair (NDB-09), and it was then
    // refused. The endpoint is now matched first, as its own pattern part,
    // so the answer is one shortest path per pair.
    let mut writer = WriterSession::open(store(), paths("sp-unbound"))
        .await
        .unwrap();
    let _ = build_graph(&mut writer).await;
    let snapshot = writer.snapshot();
    let q = "MATCH (a:Person {name: 'Alice'}) \
             MATCH p = shortestPath((a)-[:KNOWS*..5]-(b:Person)) WHERE b <> a \
             RETURN b.name AS name, length(p) AS hops";
    let plan = lower(&parse(q).unwrap()).unwrap();
    let rows = execute(&plan, &snapshot, &Params::new()).await.unwrap();
    let mut got: Vec<(String, i64)> = rows
        .iter()
        .map(|r| match (r.get("name"), r.get("hops")) {
            (Some(RuntimeValue::String(n)), Some(RuntimeValue::Integer(h))) => (n.clone(), *h),
            other => panic!("unexpected row {other:?}"),
        })
        .collect();
    got.sort();
    assert_eq!(
        got,
        vec![
            ("Bob".to_string(), 1),
            ("Carol".to_string(), 1),
            ("Dave".to_string(), 2),
            ("Eve".to_string(), 1),
        ]
    );
}

#[tokio::test]
async fn shortest_path_trail_carries_intermediate_nodes() {
    let mut writer = WriterSession::open(store(), paths("sp-trail"))
        .await
        .unwrap();
    let ids: Vec<NodeId> = (0..3).map(|_| NodeId::new()).collect();
    for (i, &id) in ids.iter().enumerate() {
        writer
            .upsert_node("Person", id, &person(&format!("n{i}")))
            .unwrap();
    }
    for pair in ids.windows(2) {
        writer
            .upsert_edge("KNOWS", pair[0], pair[1], &edge())
            .unwrap();
    }
    writer.commit_batch().await.unwrap();
    let snapshot = writer.snapshot();
    let q = parse(
        "MATCH (a:Person {name: 'n0'}), (b:Person {name: 'n2'}) \
         MATCH p = shortestPath((a)-[:KNOWS*..4]->(b)) \
         RETURN [n IN nodes(p) | n.name] AS names",
    )
    .unwrap();
    let rows = execute(&lower(&q).unwrap(), &snapshot, &Params::new())
        .await
        .unwrap();
    assert_eq!(rows.len(), 1);
    match rows[0].get("names") {
        Some(RuntimeValue::List(items)) => {
            let names: Vec<&str> = items
                .iter()
                .map(|v| match v {
                    RuntimeValue::String(s) => s.as_str(),
                    other => panic!("non-string name: {other:?}"),
                })
                .collect();
            assert_eq!(names, ["n0", "n1", "n2"]);
        }
        other => panic!("names not a list: {other:?}"),
    }
}

/// NDB-09 follow-up: many (src, dst) pairs sharing a source run ONE
/// multi-target BFS. 40 bound targets over the layered graph — the per-seed
/// executor redid the whole BFS 40 times; the grouped run answers each pair
/// exactly once with its shortest length.
#[tokio::test]
async fn multi_pair_shortest_paths_answer_every_bound_target() {
    let mut writer = WriterSession::open(store(), paths("sp-multipair"))
        .await
        .unwrap();
    const WIDTH: usize = 20;
    let s = NodeId::new();
    writer.upsert_node("Person", s, &person("s")).unwrap();
    let l0: Vec<NodeId> = (0..WIDTH).map(|_| NodeId::new()).collect();
    let l1: Vec<NodeId> = (0..WIDTH).map(|_| NodeId::new()).collect();
    for (ni, &id) in l0.iter().enumerate() {
        writer
            .upsert_node("Person", id, &person(&format!("a{ni}")))
            .unwrap();
    }
    for (ni, &id) in l1.iter().enumerate() {
        writer
            .upsert_node("Person", id, &person(&format!("b{ni}")))
            .unwrap();
    }
    for &a in &l0 {
        writer.upsert_edge("KNOWS", s, a, &edge()).unwrap();
        for &b in &l1 {
            writer.upsert_edge("KNOWS", a, b, &edge()).unwrap();
        }
    }
    writer.commit_batch().await.unwrap();
    let snapshot = writer.snapshot();

    // First mode: one row per (s, b*) pair, each at its shortest length (2).
    let q = parse(
        "MATCH (a:Person {name: 's'}) MATCH (b:Person) WHERE b.name STARTS WITH 'b' \
         MATCH p = shortestPath((a)-[:KNOWS*..5]->(b)) \
         RETURN b.name AS name, length(p) AS hops",
    )
    .unwrap();
    let rows = execute(&lower(&q).unwrap(), &snapshot, &Params::new())
        .await
        .unwrap();
    assert_eq!(rows.len(), WIDTH, "one row per bound target");
    for row in &rows {
        assert_eq!(
            row.get("hops"),
            Some(&RuntimeValue::Integer(2)),
            "{:?}",
            row.get("name")
        );
    }

    // All mode: every same-length arrival, per target — WIDTH distinct
    // 2-hop paths reach each b* (one through each a*).
    let q = parse(
        "MATCH (a:Person {name: 's'}) MATCH (b:Person {name: 'b0'}) \
         MATCH p = allShortestPaths((a)-[:KNOWS*..5]->(b)) \
         RETURN count(p) AS n",
    )
    .unwrap();
    let rows = execute(&lower(&q).unwrap(), &snapshot, &Params::new())
        .await
        .unwrap();
    assert_eq!(
        rows[0].get("n"),
        Some(&RuntimeValue::Integer(WIDTH as i64)),
        "allShortestPaths must keep every same-level arrival"
    );
}

/// The bidirectional route is ACTUALLY taken for single bound pairs — the
/// reachability discipline: result parity alone would pass identically on
/// the unidirectional route — and stays exact on odd lengths, undirected
/// patterns, and unreachable pairs.
#[tokio::test]
async fn single_pair_shortest_path_takes_the_bidirectional_route() {
    let mut writer = WriterSession::open(store(), paths("sp-bidi"))
        .await
        .unwrap();
    let _ = build_graph(&mut writer).await;
    // An isolated node: reachable by nothing.
    writer
        .upsert_node("Person", NodeId::new(), &person("Zoe"))
        .unwrap();
    writer.commit_batch().await.unwrap();
    let snapshot = writer.snapshot();
    let before = namidb_storage::route_telemetry::snapshot().shortest_bidirectional;

    // Odd length, directed: Bob -> Carol -> Dave -> Eve.
    let q = parse(
        "MATCH (a:Person {name: 'Bob'}), (b:Person {name: 'Eve'}) \
         MATCH p = shortestPath((a)-[:KNOWS*..5]->(b)) \
         RETURN length(p) AS hops",
    )
    .unwrap();
    let rows = execute(&lower(&q).unwrap(), &snapshot, &Params::new())
        .await
        .unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].get("hops"), Some(&RuntimeValue::Integer(3)));

    // Undirected: Eve -- Alice -- Bob is 2 against the edge directions.
    let q = parse(
        "MATCH (a:Person {name: 'Eve'}), (b:Person {name: 'Bob'}) \
         MATCH p = shortestPath((a)-[:KNOWS*..5]-(b)) \
         RETURN length(p) AS hops",
    )
    .unwrap();
    let rows = execute(&lower(&q).unwrap(), &snapshot, &Params::new())
        .await
        .unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].get("hops"), Some(&RuntimeValue::Integer(2)));

    // Unreachable: no rows, no error.
    let q = parse(
        "MATCH (a:Person {name: 'Alice'}), (b:Person {name: 'Zoe'}) \
         MATCH p = shortestPath((a)-[:KNOWS*..5]->(b)) \
         RETURN length(p) AS hops",
    )
    .unwrap();
    let rows = execute(&lower(&q).unwrap(), &snapshot, &Params::new())
        .await
        .unwrap();
    assert!(rows.is_empty(), "{rows:?}");

    let after = namidb_storage::route_telemetry::snapshot().shortest_bidirectional;
    assert!(
        after >= before + 3,
        "all three single-pair queries must take the bidirectional route \
         (before {before}, after {after})"
    );
}

/// Dense layered graph: s → L1(40) → L2(40) → L3(40) → L4(40) → L5(40) → t,
/// complete bipartite between consecutive layers. The walk-enumerating
/// frontier holds 40^k entries at hop k (~102M Row clones by hop 5 — an
/// effective hang); the BFS visited-set frontier holds at most 40. The test
/// completing at all is the regression assertion.
#[tokio::test]
async fn shortest_path_survives_dense_layered_blowup() {
    let mut writer = WriterSession::open(store(), paths("sp-blowup"))
        .await
        .unwrap();
    const WIDTH: usize = 40;
    const DEPTH: usize = 5;
    let s = NodeId::new();
    let t = NodeId::new();
    writer.upsert_node("Person", s, &person("s")).unwrap();
    writer.upsert_node("Person", t, &person("t")).unwrap();
    let layers: Vec<Vec<NodeId>> = (0..DEPTH)
        .map(|_| (0..WIDTH).map(|_| NodeId::new()).collect())
        .collect();
    for (li, layer) in layers.iter().enumerate() {
        for &id in layer {
            writer
                .upsert_node("Person", id, &person(&format!("l{li}")))
                .unwrap();
        }
    }
    for &first in &layers[0] {
        writer.upsert_edge("KNOWS", s, first, &edge()).unwrap();
    }
    for w in layers.windows(2) {
        for &a in &w[0] {
            for &b in &w[1] {
                writer.upsert_edge("KNOWS", a, b, &edge()).unwrap();
            }
        }
    }
    for &last in &layers[DEPTH - 1] {
        writer.upsert_edge("KNOWS", last, t, &edge()).unwrap();
    }
    writer.commit_batch().await.unwrap();
    let snapshot = writer.snapshot();

    let q = parse(
        "MATCH (a:Person {name: 's'}), (b:Person {name: 't'}) \
         MATCH p = shortestPath((a)-[:KNOWS*..8]->(b)) \
         RETURN length(p) AS hops",
    )
    .unwrap();
    let plan = lower(&q).unwrap();
    let rows = execute(&plan, &snapshot, &Params::new()).await.unwrap();
    assert_eq!(rows.len(), 1);
    match rows[0].get("hops") {
        Some(RuntimeValue::Integer(n)) => assert_eq!(*n, (DEPTH + 1) as i64),
        other => panic!("hops not integer: {:?}", other),
    }

    // NDB-09: `min >= 2` used to disable pruning entirely, reviving the
    // 40^hop frontier (an effective hang). The (node, hop) frontier dedup
    // bounds it at O(V) per level; completing at all is the regression
    // assertion, and the shortest length is unchanged (already >= 2).
    let q = parse(
        "MATCH (a:Person {name: 's'}), (b:Person {name: 't'}) \
         MATCH p = shortestPath((a)-[:KNOWS*2..8]->(b)) \
         RETURN length(p) AS hops",
    )
    .unwrap();
    let plan = lower(&q).unwrap();
    let rows = execute(&plan, &snapshot, &Params::new()).await.unwrap();
    assert_eq!(rows.len(), 1);
    match rows[0].get("hops") {
        Some(RuntimeValue::Integer(n)) => assert_eq!(*n, (DEPTH + 1) as i64),
        other => panic!("hops not integer: {:?}", other),
    }
}

/// Diamond a→{b,c}→d plus a longer a→e→f→d detour: allShortestPaths must
/// return exactly the two 2-hop paths — the visited-set pruning may not
/// collapse same-level arrivals (each is a distinct shortest path), and the
/// 3-hop detour may not leak in.
#[tokio::test]
async fn all_shortest_paths_keeps_every_same_level_arrival() {
    let mut writer = WriterSession::open(store(), paths("sp-diamond"))
        .await
        .unwrap();
    let names = ["a", "b", "c", "d", "e", "f"];
    let ids: [NodeId; 6] = std::array::from_fn(|_| NodeId::new());
    for (id, name) in ids.iter().zip(names.iter()) {
        writer.upsert_node("Person", *id, &person(name)).unwrap();
    }
    for (src, dst) in [
        (ids[0], ids[1]), // a→b
        (ids[0], ids[2]), // a→c
        (ids[1], ids[3]), // b→d
        (ids[2], ids[3]), // c→d
        (ids[0], ids[4]), // a→e
        (ids[4], ids[5]), // e→f
        (ids[5], ids[3]), // f→d
    ] {
        writer.upsert_edge("KNOWS", src, dst, &edge()).unwrap();
    }
    writer.commit_batch().await.unwrap();
    let snapshot = writer.snapshot();

    let q = parse(
        "MATCH (a:Person {name: 'a'}), (b:Person {name: 'd'}) \
         MATCH p = allShortestPaths((a)-[:KNOWS*..5]->(b)) \
         RETURN length(p) AS hops",
    )
    .unwrap();
    let plan = lower(&q).unwrap();
    let rows = execute(&plan, &snapshot, &Params::new()).await.unwrap();
    assert_eq!(rows.len(), 2, "both 2-hop shortest paths, not the detour");
    for r in &rows {
        match r.get("hops") {
            Some(RuntimeValue::Integer(n)) => assert_eq!(*n, 2),
            other => panic!("hops not integer: {:?}", other),
        }
    }
}

/// 3.6.1: with both ends bound by an earlier MATCH, the single-pair
/// (bidirectional) route ended `nodes(p)` on the target's row value, which
/// projection pushdown had cut to the properties the statement reads
/// elsewhere (here only `name`, for the seek), so the last node came back
/// without its properties. Run through the optimizer, as the server does,
/// on unflushed and on flushed rows.
#[tokio::test]
async fn a_bound_target_ends_the_path_with_all_its_properties() {
    use namidb_core::schema::{DataType, LabelDef, PropertyDef, SchemaBuilder};
    use namidb_query::{optimize, StatsCatalog};

    let schema = SchemaBuilder::new()
        .label(LabelDef {
            name: "Person".into(),
            properties: vec![
                PropertyDef::new("name", DataType::Utf8, true).unwrap(),
                PropertyDef::new("age", DataType::Int64, true).unwrap(),
            ],
        })
        .unwrap()
        .build();
    let mut writer = WriterSession::open(store(), paths("sp-bound-target"))
        .await
        .unwrap();
    let ids: Vec<NodeId> = (0..4).map(|_| NodeId::new()).collect();
    for (i, &id) in ids.iter().enumerate() {
        let mut record = person(&format!("n{i}"));
        record
            .properties
            .insert("age".into(), CoreValue::I64(30 + i as i64));
        writer.upsert_node("Person", id, &record).unwrap();
    }
    for pair in ids.windows(2) {
        writer
            .upsert_edge("KNOWS", pair[0], pair[1], &edge())
            .unwrap();
    }
    writer.commit_batch().await.unwrap();

    let cases = [
        ("n3", vec![30, 31, 32, 33]),
        // One hop: no interior at all.
        ("n1", vec![30, 31]),
    ];
    for flushed in [false, true] {
        if flushed {
            writer.flush(schema.clone()).await.unwrap();
        }
        let snapshot = writer.snapshot();
        for (target, expected) in &cases {
            let before = namidb_storage::route_telemetry::snapshot().shortest_bidirectional;
            let q = parse(&format!(
                "MATCH (a:Person {{name: 'n0'}}), (b:Person {{name: '{target}'}}) \
                 MATCH p = shortestPath((a)-[:KNOWS*..5]->(b)) \
                 RETURN [n IN nodes(p) | n.age] AS ages, last(nodes(p)) AS end"
            ))
            .unwrap();
            let plan = optimize(lower(&q).unwrap(), &StatsCatalog::empty());
            let rows = execute(&plan, &snapshot, &Params::new()).await.unwrap();
            assert_eq!(rows.len(), 1, "flushed={flushed} target={target}");
            let ages: Vec<i64> = match rows[0].get("ages") {
                Some(RuntimeValue::List(items)) => items
                    .iter()
                    .map(|v| match v {
                        RuntimeValue::Integer(age) => *age,
                        other => panic!("flushed={flushed} target={target}: age {other:?}"),
                    })
                    .collect(),
                other => panic!("ages not a list: {other:?}"),
            };
            assert_eq!(&ages, expected, "flushed={flushed} target={target}");
            match rows[0].get("end") {
                Some(RuntimeValue::Node(node)) => {
                    assert_eq!(
                        node.properties.get("name"),
                        Some(&RuntimeValue::String((*target).into())),
                        "flushed={flushed}"
                    );
                }
                other => panic!("end not a node: {other:?}"),
            }
            let after = namidb_storage::route_telemetry::snapshot().shortest_bidirectional;
            assert!(
                after > before,
                "the single pair takes the bidirectional route"
            );
        }
    }
}

/// A source with many bound targets runs one grouped search, and every
/// returned path carries the nodes it actually passes with all their
/// properties, before and after a flush. The graph is a tree below the
/// source (`s -> m{i} -> t{i}{j}`), so each target has exactly one shortest
/// path and its node sequence is known.
#[tokio::test]
async fn many_targets_of_one_source_return_their_paths_whole() {
    use namidb_core::schema::{DataType, LabelDef, PropertyDef, SchemaBuilder};
    use namidb_query::{optimize, StatsCatalog};

    let schema = SchemaBuilder::new()
        .label(LabelDef {
            name: "Person".into(),
            properties: vec![
                PropertyDef::new("name", DataType::Utf8, true).unwrap(),
                PropertyDef::new("age", DataType::Int64, true).unwrap(),
            ],
        })
        .unwrap()
        .build();
    let mut writer = WriterSession::open(store(), paths("sp-many-targets"))
        .await
        .unwrap();
    let with_age = |name: String, age: i64| {
        let mut record = person(&name);
        record.properties.insert("age".into(), CoreValue::I64(age));
        record
    };
    const MID: usize = 6;
    const LEAVES: usize = 5;
    let s = NodeId::new();
    writer
        .upsert_node("Person", s, &with_age("s".into(), 0))
        .unwrap();
    let mut expected: BTreeMap<String, Vec<i64>> = BTreeMap::new();
    for i in 0..MID {
        let m = NodeId::new();
        let m_age = 100 + i as i64;
        writer
            .upsert_node("Person", m, &with_age(format!("m{i}"), m_age))
            .unwrap();
        writer.upsert_edge("KNOWS", s, m, &edge()).unwrap();
        expected.insert(format!("m{i}"), vec![0, m_age]);
        for j in 0..LEAVES {
            let t = NodeId::new();
            let t_age = 1000 + (i * LEAVES + j) as i64;
            writer
                .upsert_node("Person", t, &with_age(format!("t{i}_{j}"), t_age))
                .unwrap();
            // Undirected pattern below: the leaf points back at its parent.
            writer.upsert_edge("KNOWS", t, m, &edge()).unwrap();
            expected.insert(format!("t{i}_{j}"), vec![0, m_age, t_age]);
        }
    }
    // An unreachable target answers no row.
    let lone = NodeId::new();
    writer
        .upsert_node("Person", lone, &with_age("t_lone".into(), -1))
        .unwrap();
    writer.commit_batch().await.unwrap();

    for flushed in [false, true] {
        if flushed {
            writer.flush(schema.clone()).await.unwrap();
        }
        let snapshot = writer.snapshot();
        for (filter, mode) in [
            ("b.name <> 's'", "shortestPath"),
            ("b.name STARTS WITH 't'", "shortestPath"),
            ("b.name STARTS WITH 't'", "allShortestPaths"),
        ] {
            let q = parse(&format!(
                "MATCH (a:Person {{name: 's'}}), (b:Person) WHERE {filter} \
                 MATCH p = {mode}((a)-[:KNOWS*1..3]-(b)) \
                 RETURN b.name AS name, [n IN nodes(p) | n.age] AS ages, length(p) AS hops"
            ))
            .unwrap();
            let plan = optimize(lower(&q).unwrap(), &StatsCatalog::empty());
            let rows = execute(&plan, &snapshot, &Params::new()).await.unwrap();
            let mut got: BTreeMap<String, Vec<i64>> = BTreeMap::new();
            for row in &rows {
                let name = match row.get("name") {
                    Some(RuntimeValue::String(name)) => name.clone(),
                    other => panic!("name {other:?}"),
                };
                let ages: Vec<i64> = match row.get("ages") {
                    Some(RuntimeValue::List(items)) => items
                        .iter()
                        .map(|v| match v {
                            RuntimeValue::Integer(age) => *age,
                            other => panic!("flushed={flushed} {name}: age {other:?}"),
                        })
                        .collect(),
                    other => panic!("ages not a list: {other:?}"),
                };
                assert_eq!(
                    row.get("hops"),
                    Some(&RuntimeValue::Integer(ages.len() as i64 - 1)),
                    "flushed={flushed} {mode} {name}"
                );
                assert!(
                    got.insert(name.clone(), ages).is_none(),
                    "flushed={flushed} {mode}: one path per target, {name} twice"
                );
            }
            let want: BTreeMap<String, Vec<i64>> = expected
                .iter()
                .filter(|(name, _)| !filter.contains("'t'") || name.starts_with('t'))
                .map(|(name, ages)| (name.clone(), ages.clone()))
                .collect();
            assert_eq!(got, want, "flushed={flushed} {mode} where {filter}");
        }
    }
}

/// A source that is also one of its own row targets (a cross product of a
/// node with a set that holds it) has no shortest path of length 1 or more:
/// the search never steps back onto the source. The last level of a bounded
/// search, read from the targets' side when they are fewer than the
/// frontier, keeps that rule: no `s -> m -> s` path comes back.
#[tokio::test]
async fn the_source_among_its_own_targets_gets_no_path_back_to_itself() {
    use namidb_query::{optimize, StatsCatalog};

    let mut writer = WriterSession::open(store(), paths("sp-self-target"))
        .await
        .unwrap();
    let s = NodeId::new();
    writer.upsert_node("Person", s, &person("s")).unwrap();
    let far = NodeId::new();
    writer.upsert_node("Person", far, &person("far")).unwrap();
    for i in 0..5 {
        let m = NodeId::new();
        writer
            .upsert_node("Person", m, &person(&format!("m{i}")))
            .unwrap();
        writer.upsert_edge("KNOWS", s, m, &edge()).unwrap();
        if i == 0 {
            writer.upsert_edge("KNOWS", m, far, &edge()).unwrap();
        }
    }
    writer.commit_batch().await.unwrap();
    let snapshot = writer.snapshot();
    for (mode, range) in [
        ("shortestPath", "*1..2"),
        ("shortestPath", "*..2"),
        ("allShortestPaths", "*..2"),
        ("allShortestPaths", "*1..2"),
    ] {
        let q = parse(&format!(
            "MATCH (a:Person {{name: 's'}}), (b:Person) WHERE b.name IN ['s', 'far'] \
             MATCH p = {mode}((a)-[:KNOWS{range}]-(b)) \
             RETURN b.name AS name, length(p) AS hops"
        ))
        .unwrap();
        let plan = optimize(lower(&q).unwrap(), &StatsCatalog::empty());
        let rows = execute(&plan, &snapshot, &Params::new()).await.unwrap();
        let got: Vec<(Option<RuntimeValue>, Option<RuntimeValue>)> = rows
            .iter()
            .map(|row| (row.get("name").cloned(), row.get("hops").cloned()))
            .collect();
        assert_eq!(
            got,
            vec![(
                Some(RuntimeValue::String("far".into())),
                Some(RuntimeValue::Integer(2))
            )],
            "{mode} {range}"
        );
    }
}

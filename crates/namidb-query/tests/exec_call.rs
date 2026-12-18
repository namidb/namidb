//! End-to-end integration tests for `CALL algo.<name>() YIELD …` (RFC-008
//! PR1): parse → lower → execute against an in-memory storage namespace.
//!
//! `algo.wcc` and `algo.pagerank` run over the full snapshot via the
//! Snapshot→`algo::Graph` bridge in the executor. The graph below has two
//! connected pairs plus one isolated node, so WCC must report three
//! components (exercising the isolate-handling fix) and PageRank must score
//! every node.

use std::collections::BTreeMap;
use std::sync::Arc;

use namidb_core::id::{NamespaceId, NodeId};
use namidb_storage::{EdgeWriteRecord, NamespacePaths, NodeWriteRecord, WriterSession};
use object_store::memory::InMemory;
use object_store::ObjectStore;

use namidb_query::{execute, lower, optimize, parse, Params, RuntimeValue, StatsCatalog};

fn store() -> Arc<dyn ObjectStore> {
    Arc::new(InMemory::new())
}

fn paths(name: &str) -> NamespacePaths {
    NamespacePaths::new("tenants", NamespaceId::new(name).unwrap())
}

fn node() -> NodeWriteRecord {
    NodeWriteRecord {
        properties: BTreeMap::new(),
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

/// Two disjoint pairs (a-b, c-d) plus one isolated node (e) → 3 WCC
/// components; 5 nodes for PageRank.
async fn build(writer: &mut WriterSession) -> [NodeId; 5] {
    let ids: [NodeId; 5] = std::array::from_fn(|_| NodeId::new());
    for id in &ids {
        writer.upsert_node("N", *id, &node()).unwrap();
    }
    writer.upsert_edge("E", ids[0], ids[1], &edge()).unwrap();
    writer.upsert_edge("E", ids[2], ids[3], &edge()).unwrap();
    // ids[4] is intentionally isolated.
    writer.commit_batch().await.unwrap();
    ids
}

async fn run(snapshot: &namidb_storage::Snapshot<'_>, cypher: &str) -> Vec<namidb_query::Row> {
    let q = parse(cypher).unwrap_or_else(|e| panic!("parse {cypher}: {e:?}"));
    let plan = lower(&q).unwrap_or_else(|e| panic!("lower: {e:?}"));
    let plan = optimize(plan, &StatsCatalog::empty());
    execute(&plan, snapshot, &Params::new())
        .await
        .unwrap_or_else(|e| panic!("execute: {e}"))
}

#[tokio::test]
async fn call_wcc_yields_three_components_including_isolate() {
    let mut writer = WriterSession::open(store(), paths("call-wcc"))
        .await
        .unwrap();
    let ids = build(&mut writer).await;
    let snapshot = writer.snapshot();

    let rows = run(&snapshot, "CALL algo.wcc() YIELD node_id, component").await;
    assert_eq!(rows.len(), 5, "one row per node, including the isolate");

    // Map each node id → its component id.
    let mut by_node: BTreeMap<[u8; 16], i64> = BTreeMap::new();
    for r in &rows {
        let nid = match r.get("node_id") {
            Some(RuntimeValue::Node(n)) => *n.id.as_bytes(),
            other => panic!("node_id not a node: {other:?}"),
        };
        let comp = match r.get("component") {
            Some(RuntimeValue::Integer(c)) => *c,
            other => panic!("component not an int: {other:?}"),
        };
        by_node.insert(nid, comp);
    }
    let distinct: BTreeMap<i64, ()> = by_node.values().map(|c| (*c, ())).collect();
    assert_eq!(distinct.len(), 3, "two pairs + one isolate = 3 components");

    // Each pair's two members share a component.
    assert_eq!(
        by_node.get(ids[0].as_bytes()),
        by_node.get(ids[1].as_bytes()),
        "pair a-b shares a component"
    );
    assert_eq!(
        by_node.get(ids[2].as_bytes()),
        by_node.get(ids[3].as_bytes()),
        "pair c-d shares a component"
    );
    // The isolate's component differs from both pairs.
    let iso = by_node.get(ids[4].as_bytes()).copied().unwrap();
    assert_ne!(iso, *by_node.get(ids[0].as_bytes()).unwrap());
    assert_ne!(iso, *by_node.get(ids[2].as_bytes()).unwrap());
}

#[tokio::test]
async fn call_fastrp_yields_structural_embeddings() {
    let mut writer = WriterSession::open(store(), paths("call-fastrp"))
        .await
        .unwrap();
    let ids = build(&mut writer).await;
    let snapshot = writer.snapshot();

    let rows = run(
        &snapshot,
        "CALL algo.fastRP({dimension: 16, seed: 7}) YIELD node_id, embedding",
    )
    .await;
    assert_eq!(rows.len(), 5, "one embedding per node");

    let mut emb: BTreeMap<[u8; 16], Vec<f32>> = BTreeMap::new();
    for r in &rows {
        let nid = match r.get("node_id") {
            Some(RuntimeValue::Node(n)) => *n.id.as_bytes(),
            other => panic!("node_id not a node: {other:?}"),
        };
        let v = match r.get("embedding") {
            Some(RuntimeValue::Vector(v)) => v.clone(),
            other => panic!("embedding not a vector: {other:?}"),
        };
        assert_eq!(v.len(), 16, "embedding has the requested dimension");
        emb.insert(nid, v);
    }

    let cos = |x: &[f32], y: &[f32]| -> f32 {
        let dot: f32 = x.iter().zip(y).map(|(p, q)| p * q).sum();
        let nx = x.iter().map(|p| p * p).sum::<f32>().sqrt();
        let ny = y.iter().map(|p| p * p).sum::<f32>().sqrt();
        if nx == 0.0 || ny == 0.0 {
            0.0
        } else {
            dot / (nx * ny)
        }
    };
    // The connected pair a-b is more similar than a vs the isolate e.
    let connected = cos(
        emb[ids[0].as_bytes()].as_slice(),
        emb[ids[1].as_bytes()].as_slice(),
    );
    let isolate = cos(
        emb[ids[0].as_bytes()].as_slice(),
        emb[ids[4].as_bytes()].as_slice(),
    );
    assert!(
        connected > isolate,
        "connected pair ({connected}) should embed closer than the isolate ({isolate})"
    );
}

#[tokio::test]
async fn call_pagerank_scores_sum_to_one_and_cover_all_nodes() {
    let mut writer = WriterSession::open(store(), paths("call-pr"))
        .await
        .unwrap();
    build(&mut writer).await;
    let snapshot = writer.snapshot();

    let rows = run(&snapshot, "CALL algo.pagerank() YIELD node_id, score").await;
    assert_eq!(rows.len(), 5, "one row per node");

    let sum: f64 = rows
        .iter()
        .map(|r| match r.get("score") {
            Some(RuntimeValue::Float(s)) => *s,
            other => panic!("score not a float: {other:?}"),
        })
        .sum();
    assert!(
        (sum - 1.0).abs() < 1e-6,
        "PageRank scores conserve mass (sum ≈ 1.0), got {sum}"
    );
    assert!(rows.iter().all(|r| matches!(
        r.get("score"),
        Some(RuntimeValue::Float(s)) if *s >= 0.0
    )));
}

#[tokio::test]
async fn call_unknown_procedure_is_unsupported() {
    let mut writer = WriterSession::open(store(), paths("call-unknown"))
        .await
        .unwrap();
    build(&mut writer).await;
    let snapshot = writer.snapshot();

    let q = parse("CALL algo.bogus() YIELD x").unwrap();
    let plan = lower(&q).unwrap();
    let plan = optimize(plan, &StatsCatalog::empty());
    let err = execute(&plan, &snapshot, &Params::new()).await.unwrap_err();
    assert!(
        err.is_unsupported(),
        "unknown procedure should surface as an unsupported error, got {err}"
    );
}

#[tokio::test]
async fn call_pagerank_accepts_options_map() {
    let mut writer = WriterSession::open(store(), paths("call-pr-opts"))
        .await
        .unwrap();
    build(&mut writer).await;
    let snapshot = writer.snapshot();

    // A map argument overrides defaults; omitted keys keep them.
    let rows = run(
        &snapshot,
        "CALL algo.pagerank({damping: 0.9, max_iterations: 50, tolerance: 1e-6}) YIELD node_id, score",
    )
    .await;
    assert_eq!(rows.len(), 5, "one row per node");
    let sum: f64 = rows
        .iter()
        .map(|r| match r.get("score") {
            Some(RuntimeValue::Float(s)) => *s,
            _ => 0.0,
        })
        .sum();
    assert!(
        (sum - 1.0).abs() < 1e-6,
        "scores still sum to ~1.0, got {sum}"
    );
}

#[tokio::test]
async fn call_wcc_rejects_non_projection_arguments() {
    let mut writer = WriterSession::open(store(), paths("call-wcc-args"))
        .await
        .unwrap();
    build(&mut writer).await;
    let snapshot = writer.snapshot();

    // An empty map is a valid (no-op) projection…
    let rows = run(&snapshot, "CALL algo.wcc({}) YIELD node_id, component").await;
    assert_eq!(rows.len(), 5);

    // …but algorithm options wcc doesn't have, or a non-map argument, error.
    for bad in [
        "CALL algo.wcc({damping: 0.9}) YIELD node_id, component",
        "CALL algo.wcc(1) YIELD node_id, component",
    ] {
        let q = parse(bad).unwrap();
        let plan = lower(&q).unwrap();
        let plan = optimize(plan, &StatsCatalog::empty());
        let err = execute(&plan, &snapshot, &Params::new()).await.unwrap_err();
        assert!(
            err.is_unsupported(),
            "{bad} should be unsupported, got {err}"
        );
    }
}

/// Every `algo.*` option map rejects keys the procedure does not read, so a
/// typo fails loudly instead of running with the default.
#[tokio::test]
async fn call_algo_rejects_unknown_option_keys() {
    let mut writer = WriterSession::open(store(), paths("call-unknown-keys"))
        .await
        .unwrap();
    let ids = build(&mut writer).await;
    let snapshot = writer.snapshot();

    for bad in [
        "CALL algo.pagerank({dampng: 0.9}) YIELD node_id, score".to_string(),
        "CALL algo.louvain({max_level: 5}) YIELD node_id, community".to_string(),
        "CALL algo.label_propagation({iterations: 5}) YIELD node_id, community".to_string(),
        "CALL algo.fastRP({dim: 8}) YIELD node_id, embedding".to_string(),
        format!(
            "CALL algo.shortest_path({{source: \"{}\", tgt: \"{}\"}}) YIELD node_id",
            ids[0], ids[1]
        ),
    ] {
        let q = parse(&bad).unwrap();
        let plan = lower(&q).unwrap();
        let plan = optimize(plan, &StatsCatalog::empty());
        let err = execute(&plan, &snapshot, &Params::new()).await.unwrap_err();
        assert!(
            err.is_unsupported() && err.to_string().contains("does not recognise the option"),
            "{bad} should reject the key, got {err}"
        );
    }
}

/// A directed triangle a→b→c→a (one SCC, one undirected triangle) plus a node
/// d→a that is its own SCC and a pendant off the triangle. Returns [a, b, c, d].
async fn build_directed(writer: &mut WriterSession) -> [NodeId; 4] {
    let ids: [NodeId; 4] = std::array::from_fn(|_| NodeId::new());
    for id in &ids {
        writer.upsert_node("N", *id, &node()).unwrap();
    }
    writer.upsert_edge("E", ids[0], ids[1], &edge()).unwrap(); // a→b
    writer.upsert_edge("E", ids[1], ids[2], &edge()).unwrap(); // b→c
    writer.upsert_edge("E", ids[2], ids[0], &edge()).unwrap(); // c→a
    writer.upsert_edge("E", ids[3], ids[0], &edge()).unwrap(); // d→a
    writer.commit_batch().await.unwrap();
    ids
}

fn node_of(r: &namidb_query::Row) -> [u8; 16] {
    match r.get("node_id") {
        Some(RuntimeValue::Node(n)) => *n.id.as_bytes(),
        other => panic!("node_id not a node: {other:?}"),
    }
}

fn int_col(r: &namidb_query::Row, col: &str) -> i64 {
    match r.get(col) {
        Some(RuntimeValue::Integer(v)) => *v,
        other => panic!("{col} not an int: {other:?}"),
    }
}

#[tokio::test]
async fn call_degree_reports_in_out_total() {
    let mut writer = WriterSession::open(store(), paths("call-degree"))
        .await
        .unwrap();
    let ids = build(&mut writer).await; // a→b, c→d, isolate e
    let snapshot = writer.snapshot();

    let rows = run(
        &snapshot,
        "CALL algo.degree() YIELD node_id, in_degree, out_degree, degree",
    )
    .await;
    assert_eq!(rows.len(), 5, "one row per node");

    let find = |id: &NodeId| {
        rows.iter()
            .find(|r| node_of(r) == *id.as_bytes())
            .expect("node present")
    };
    let a = find(&ids[0]);
    assert_eq!(int_col(a, "out_degree"), 1);
    assert_eq!(int_col(a, "in_degree"), 0);
    assert_eq!(int_col(a, "degree"), 1);
    let b = find(&ids[1]);
    assert_eq!(int_col(b, "in_degree"), 1);
    assert_eq!(int_col(b, "out_degree"), 0);
    // The isolate e has degree 0 on every axis.
    let e = find(&ids[4]);
    assert_eq!(int_col(e, "degree"), 0);
    assert_eq!(int_col(e, "in_degree"), 0);
    assert_eq!(int_col(e, "out_degree"), 0);
}

#[tokio::test]
async fn call_scc_separates_cycle_from_bridge_node() {
    let mut writer = WriterSession::open(store(), paths("call-scc"))
        .await
        .unwrap();
    let ids = build_directed(&mut writer).await;
    let snapshot = writer.snapshot();

    let rows = run(&snapshot, "CALL algo.scc() YIELD node_id, component").await;
    assert_eq!(rows.len(), 4);

    let mut by_node: BTreeMap<[u8; 16], i64> = BTreeMap::new();
    for r in &rows {
        by_node.insert(node_of(r), int_col(r, "component"));
    }
    // a, b, c are one strongly connected component; d is its own.
    assert_eq!(by_node[ids[0].as_bytes()], by_node[ids[1].as_bytes()]);
    assert_eq!(by_node[ids[1].as_bytes()], by_node[ids[2].as_bytes()]);
    assert_ne!(by_node[ids[0].as_bytes()], by_node[ids[3].as_bytes()]);
    let distinct: BTreeMap<i64, ()> = by_node.values().map(|c| (*c, ())).collect();
    assert_eq!(distinct.len(), 2);
}

#[tokio::test]
async fn call_triangle_count_finds_the_triangle() {
    let mut writer = WriterSession::open(store(), paths("call-tri"))
        .await
        .unwrap();
    let ids = build_directed(&mut writer).await; // a-b-c triangle + d pendant
    let snapshot = writer.snapshot();

    let rows = run(
        &snapshot,
        "CALL algo.triangle_count() YIELD node_id, triangles, coefficient",
    )
    .await;
    assert_eq!(rows.len(), 4);

    let mut tri: BTreeMap<[u8; 16], i64> = BTreeMap::new();
    for r in &rows {
        tri.insert(node_of(r), int_col(r, "triangles"));
    }
    assert_eq!(tri[ids[0].as_bytes()], 1);
    assert_eq!(tri[ids[1].as_bytes()], 1);
    assert_eq!(tri[ids[2].as_bytes()], 1);
    assert_eq!(tri[ids[3].as_bytes()], 0, "d is a pendant, in no triangle");
}

#[tokio::test]
async fn call_label_propagation_groups_each_pair() {
    let mut writer = WriterSession::open(store(), paths("call-lpa"))
        .await
        .unwrap();
    let ids = build(&mut writer).await; // a-b, c-d, isolate e
    let snapshot = writer.snapshot();

    let rows = run(
        &snapshot,
        "CALL algo.label_propagation() YIELD node_id, community",
    )
    .await;
    assert_eq!(rows.len(), 5);

    let mut comm: BTreeMap<[u8; 16], i64> = BTreeMap::new();
    for r in &rows {
        comm.insert(node_of(r), int_col(r, "community"));
    }
    // Each connected pair is one community; the isolate is its own.
    assert_eq!(comm[ids[0].as_bytes()], comm[ids[1].as_bytes()]);
    assert_eq!(comm[ids[2].as_bytes()], comm[ids[3].as_bytes()]);
    let distinct: BTreeMap<i64, ()> = comm.values().map(|c| (*c, ())).collect();
    assert_eq!(distinct.len(), 3);
}

#[tokio::test]
async fn call_shortest_path_from_source() {
    let mut writer = WriterSession::open(store(), paths("call-sp"))
        .await
        .unwrap();
    let ids = build_directed(&mut writer).await; // a→b→c→a, d→a
    let snapshot = writer.snapshot();

    // From a: a=0, b=1, c=2 hops (a→b→c); d is unreachable (only d→a exists).
    let cypher = format!(
        "CALL algo.shortest_path({{source: \"{}\"}}) YIELD node_id, distance, hops",
        ids[0]
    );
    let rows = run(&snapshot, &cypher).await;

    let mut hops: BTreeMap<[u8; 16], i64> = BTreeMap::new();
    for r in &rows {
        hops.insert(node_of(r), int_col(r, "hops"));
    }
    assert_eq!(hops[ids[0].as_bytes()], 0, "source is 0 hops");
    assert_eq!(hops[ids[1].as_bytes()], 1, "b is one hop");
    assert_eq!(hops[ids[2].as_bytes()], 2, "c is two hops");
    assert!(
        !hops.contains_key(ids[3].as_bytes()),
        "d is unreachable from a"
    );
}

#[tokio::test]
async fn call_shortest_path_to_target_returns_the_path() {
    let mut writer = WriterSession::open(store(), paths("call-sp-target"))
        .await
        .unwrap();
    let ids = build_directed(&mut writer).await; // a→b→c→a, d→a
    let snapshot = writer.snapshot();

    let cypher = format!(
        "CALL algo.shortest_path({{source: \"{}\", target: \"{}\"}}) \
         YIELD node_id, distance, hops, path",
        ids[0], ids[2]
    );
    let rows = run(&snapshot, &cypher).await;
    assert_eq!(rows.len(), 1);
    assert_eq!(node_of(&rows[0]), *ids[2].as_bytes());
    assert_eq!(int_col(&rows[0], "hops"), 2);
    assert_eq!(rows[0].get("distance"), Some(&RuntimeValue::Float(2.0)));
    let path: Vec<[u8; 16]> = match rows[0].get("path") {
        Some(RuntimeValue::List(items)) => items
            .iter()
            .map(|v| match v {
                RuntimeValue::Node(n) => *n.id.as_bytes(),
                other => panic!("path entry not a node: {other:?}"),
            })
            .collect(),
        other => panic!("path not a list: {other:?}"),
    };
    assert_eq!(
        path,
        vec![*ids[0].as_bytes(), *ids[1].as_bytes(), *ids[2].as_bytes()]
    );

    // d is unreachable from a (only d→a exists): no row, not an error.
    let cypher = format!(
        "CALL algo.shortest_path({{source: \"{}\", target: \"{}\"}}) YIELD node_id",
        ids[0], ids[3]
    );
    assert!(run(&snapshot, &cypher).await.is_empty());

    // Undirected projection makes d reachable through a.
    let cypher = format!(
        "CALL algo.shortest_path({{source: \"{}\", target: \"{}\", direction: 'undirected'}}) \
         YIELD hops",
        ids[0], ids[3]
    );
    let rows = run(&snapshot, &cypher).await;
    assert_eq!(int_col(&rows[0], "hops"), 1);
}

fn path_col(r: &namidb_query::Row) -> Vec<[u8; 16]> {
    match r.get("path") {
        Some(RuntimeValue::List(items)) => items
            .iter()
            .map(|v| match v {
                RuntimeValue::Node(n) => *n.id.as_bytes(),
                other => panic!("path entry not a node: {other:?}"),
            })
            .collect(),
        other => panic!("path not a list: {other:?}"),
    }
}

async fn run_with(
    snapshot: &namidb_storage::Snapshot<'_>,
    cypher: &str,
    params: &Params,
) -> Result<Vec<namidb_query::Row>, namidb_query::ExecError> {
    let plan = optimize(
        lower(&parse(cypher).unwrap()).unwrap(),
        &StatsCatalog::empty(),
    );
    execute(&plan, snapshot, params).await
}

/// The targeted search reads edges straight from the snapshot, so cover the
/// cases the unweighted string-target test does not: Dijkstra with weights
/// that live in an SST, a node value as target, source == target, a null
/// target, a target outside the label projection and a negative weight.
#[tokio::test]
async fn call_shortest_path_to_target_weighted_and_edge_cases() {
    let mut writer = WriterSession::open(store(), paths("call-sp-target-w"))
        .await
        .unwrap();
    // a ->(10) d and a ->(1) b ->(1) c ->(1) d; x is labelled Other.
    let [a, b, c, d, x] = std::array::from_fn(|_| NodeId::new());
    for id in [a, b, c, d] {
        writer.upsert_node("N", id, &node()).unwrap();
    }
    writer.upsert_node("Other", x, &node()).unwrap();
    let weighted = |w: f64| EdgeWriteRecord {
        properties: BTreeMap::from([("weight".to_string(), namidb_core::Value::F64(w))]),
        schema_version: 1,
    };
    writer.upsert_edge("E", a, d, &weighted(10.0)).unwrap();
    writer.upsert_edge("E", a, b, &weighted(1.0)).unwrap();
    writer.upsert_edge("E", b, c, &weighted(1.0)).unwrap();
    writer.upsert_edge("E", c, d, &weighted(1.0)).unwrap();
    writer.upsert_edge("E", a, x, &weighted(1.0)).unwrap();
    writer.commit_batch().await.unwrap();
    writer
        .flush(namidb_core::schema::SchemaBuilder::new().build())
        .await
        .unwrap();
    let snapshot = writer.snapshot();

    // Weighted: the cheaper three-hop route wins over the direct edge.
    let rows = run(
        &snapshot,
        &format!(
            "CALL algo.shortest_path({{source: \"{a}\", target: \"{d}\", weighted: true}}) \
             YIELD distance, hops, path"
        ),
    )
    .await;
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].get("distance"), Some(&RuntimeValue::Float(3.0)));
    assert_eq!(int_col(&rows[0], "hops"), 3);
    let ids = |ns: &[NodeId]| ns.iter().map(|n| *n.as_bytes()).collect::<Vec<_>>();
    assert_eq!(path_col(&rows[0]), ids(&[a, b, c, d]));
    // Unweighted: the direct edge is one hop.
    let rows = run(
        &snapshot,
        &format!("CALL algo.shortest_path({{source: \"{a}\", target: \"{d}\"}}) YIELD path"),
    )
    .await;
    assert_eq!(path_col(&rows[0]), ids(&[a, d]));

    // Source == target: zero hops, the path is just the node.
    let rows = run(
        &snapshot,
        &format!("CALL algo.shortest_path({{source: \"{a}\", target: \"{a}\"}}) YIELD hops, path"),
    )
    .await;
    assert_eq!(int_col(&rows[0], "hops"), 0);
    assert_eq!(path_col(&rows[0]), ids(&[a]));

    // A node value works as target; a null target means no target.
    let lookup = format!("MATCH (n:N) WHERE id(n) = \"{c}\" RETURN n");
    let target_node = run(&snapshot, &lookup).await[0].get("n").cloned().unwrap();
    let q = format!("CALL algo.shortest_path({{source: \"{a}\", target: $t}}) YIELD node_id, path");
    let rows = run_with(
        &snapshot,
        &q,
        &Params::from([("t".to_string(), target_node)]),
    )
    .await
    .unwrap();
    assert_eq!(path_col(&rows[0]), ids(&[a, b, c]));
    let rows = run_with(
        &snapshot,
        &q,
        &Params::from([("t".to_string(), RuntimeValue::Null)]),
    )
    .await
    .unwrap();
    assert_eq!(rows.len(), 5, "null target lists every reachable node");

    // x is outside a labels:['N'] projection, so it is unreachable there.
    let rows = run(
        &snapshot,
        &format!(
            "CALL algo.shortest_path({{source: \"{a}\", target: \"{x}\", labels: ['N']}}) \
             YIELD node_id"
        ),
    )
    .await;
    assert!(rows.is_empty());

    // A negative weight on the way is rejected, not skipped.
    writer.upsert_edge("E", b, c, &weighted(-1.0)).unwrap();
    writer.commit_batch().await.unwrap();
    let snapshot = writer.snapshot();
    let err = run_with(
        &snapshot,
        &format!(
            "CALL algo.shortest_path({{source: \"{a}\", target: \"{d}\", weighted: true}}) \
             YIELD node_id"
        ),
        &Params::new(),
    )
    .await
    .unwrap_err();
    assert!(err.to_string().contains("negative"), "got {err}");
}

/// A negative edge that leaves the label projection is not part of the
/// graph, so it must not fail the targeted search (the graph-build route
/// already ignored it). The path carries hydrated nodes, and the reverse
/// direction works on unflushed edges.
#[tokio::test]
async fn call_shortest_path_to_target_projection_reverse_and_hydration() {
    let mut writer = WriterSession::open(store(), paths("call-sp-target-proj"))
        .await
        .unwrap();
    let [s, t, x] = std::array::from_fn(|_| NodeId::new());
    let named = |name: &str| NodeWriteRecord {
        properties: BTreeMap::from([(
            "name".to_string(),
            namidb_core::Value::Str(name.to_string()),
        )]),
        schema_version: 1,
        ..Default::default()
    };
    writer.upsert_node("N", s, &named("s")).unwrap();
    writer.upsert_node("N", t, &named("t")).unwrap();
    writer.upsert_node("Other", x, &named("x")).unwrap();
    let weighted = |w: f64| EdgeWriteRecord {
        properties: BTreeMap::from([("weight".to_string(), namidb_core::Value::F64(w))]),
        schema_version: 1,
    };
    writer.upsert_edge("E", s, x, &weighted(-1.0)).unwrap();
    writer.upsert_edge("E", s, t, &weighted(2.0)).unwrap();
    writer.commit_batch().await.unwrap();
    let snapshot = writer.snapshot();
    let ids = |ns: &[NodeId]| ns.iter().map(|n| *n.as_bytes()).collect::<Vec<_>>();

    for target in ["", &format!(", target: \"{t}\"")] {
        let rows = run(
            &snapshot,
            &format!(
                "CALL algo.shortest_path({{source: \"{s}\"{target}, weighted: true, \
                 labels: ['N']}}) YIELD node_id, distance \
                 WITH node_id, distance WHERE id(node_id) = \"{t}\" \
                 RETURN distance"
            ),
        )
        .await;
        assert_eq!(rows.len(), 1, "target {target:?}");
        assert_eq!(rows[0].get("distance"), Some(&RuntimeValue::Float(2.0)));
    }

    let rows = run(
        &snapshot,
        &format!(
            "CALL algo.shortest_path({{source: \"{s}\", target: \"{t}\"}}) YIELD path \
             RETURN path, [n IN path | n.name] AS names"
        ),
    )
    .await;
    assert_eq!(path_col(&rows[0]), ids(&[s, t]));
    assert_eq!(
        rows[0].get("names"),
        Some(&RuntimeValue::List(vec![
            RuntimeValue::String("s".into()),
            RuntimeValue::String("t".into()),
        ]))
    );

    let rows = run(
        &snapshot,
        &format!(
            "CALL algo.shortest_path({{source: \"{t}\", target: \"{s}\", direction: 'reverse'}}) \
             YIELD path"
        ),
    )
    .await;
    assert_eq!(path_col(&rows[0]), ids(&[t, s]));
}

fn node_with_body(text: &str) -> NodeWriteRecord {
    let mut props = BTreeMap::new();
    props.insert(
        "body".to_string(),
        namidb_core::Value::Str(text.to_string()),
    );
    NodeWriteRecord {
        properties: props,
        schema_version: 1,
        ..Default::default()
    }
}

/// Five `:Note` docs. "fox" appears in exactly one (rare → high IDF); "common"
/// appears in four (low IDF). Returns the ids in body order.
async fn build_text_corpus(writer: &mut WriterSession) -> [NodeId; 5] {
    let ids: [NodeId; 5] = std::array::from_fn(|_| NodeId::new());
    let bodies = [
        "fox the cat",
        "common the cat",
        "common the dog",
        "common the bird",
        "common the lizard",
    ];
    for (id, body) in ids.iter().zip(bodies) {
        writer
            .upsert_node("Note", *id, &node_with_body(body))
            .unwrap();
    }
    writer.commit_batch().await.unwrap();
    ids
}

#[tokio::test]
async fn call_search_bm25_ranks_rare_terms_higher() {
    let mut writer = WriterSession::open(store(), paths("call-bm25"))
        .await
        .unwrap();
    let ids = build_text_corpus(&mut writer).await;
    let snapshot = writer.snapshot();

    let rows = run(
        &snapshot,
        "CALL search.bm25({label: 'Note', text_property: 'body', query: 'fox common'}) \
         YIELD node, score RETURN node, score",
    )
    .await;

    // All five docs match at least one query term.
    assert_eq!(rows.len(), 5);

    let score = |r: &namidb_query::Row| match r.get("score") {
        Some(RuntimeValue::Float(s)) => *s,
        other => panic!("score not a float: {other:?}"),
    };
    let id_of = |r: &namidb_query::Row| match r.get("node") {
        Some(RuntimeValue::Node(n)) => n.id,
        other => panic!("node not a node: {other:?}"),
    };

    // The doc with the rare term "fox" (df=1, high IDF) must outscore the four
    // that only share the common term (df=4, low IDF). With IDF=1.0 they would
    // tie; real IDF is what separates them.
    let top = rows
        .iter()
        .max_by(|a, b| score(a).partial_cmp(&score(b)).unwrap())
        .unwrap();
    assert_eq!(id_of(top), ids[0], "the rare-term doc should rank first");
    assert!(score(top) > 0.0);
}

#[tokio::test]
async fn call_search_bm25_filter_is_applied_before_top_k() {
    let mut writer = WriterSession::open(store(), paths("call-bm25-filter"))
        .await
        .unwrap();
    let obsolete = NodeId::new();
    let vigente = NodeId::new();
    let mut obsolete_record = node_with_body("fox fox fox fox fox fox");
    obsolete_record
        .properties
        .insert("vigente".into(), namidb_core::Value::Bool(false));
    let mut vigente_record = node_with_body("fox");
    vigente_record
        .properties
        .insert("vigente".into(), namidb_core::Value::Bool(true));
    writer
        .upsert_node("Note", obsolete, &obsolete_record)
        .unwrap();
    writer
        .upsert_node("Note", vigente, &vigente_record)
        .unwrap();
    writer.commit_batch().await.unwrap();

    let rows = run(
        &writer.snapshot(),
        "CALL search.bm25({label: 'Note', text_property: 'body', query: 'fox', \
         k: 1, filter: {vigente: true}}) YIELD node, score RETURN node, score",
    )
    .await;
    assert_eq!(
        rows.len(),
        1,
        "a selective filter must refill the sparse result to k"
    );
    let result = match rows[0].get("node") {
        Some(RuntimeValue::Node(node)) => node.id,
        other => panic!("node not a node: {other:?}"),
    };
    assert_eq!(
        result, vigente,
        "filtering must happen before top-k instead of discarding the stronger obsolete hit"
    );
}

#[tokio::test]
async fn call_search_bm25_mcp_query_shape_executes() {
    // Exactly the query shape the MCP lexical channel generates: a map arg with
    // a list value + a `$param`, then `id(node)` / property access in RETURN and
    // an ORDER BY on the yielded score. Guards the MCP wiring from query-shape
    // regressions without needing an embedder.
    let mut writer = WriterSession::open(store(), paths("call-bm25-shape"))
        .await
        .unwrap();
    let ids = build_text_corpus(&mut writer).await;
    let snapshot = writer.snapshot();

    let cypher =
        "CALL search.bm25({label: 'Note', text_properties: ['body', 'title'], query: $text}) \
                  YIELD node, score \
                  RETURN id(node) AS id, node.path AS path, score \
                  ORDER BY score DESC";
    let parsed = parse(cypher).unwrap_or_else(|e| panic!("parse: {e:?}"));
    let plan = lower(&parsed).unwrap_or_else(|e| panic!("lower: {e:?}"));
    let plan = optimize(plan, &StatsCatalog::empty());
    let mut params = Params::new();
    params.insert("text".into(), RuntimeValue::String("fox common".into()));
    let rows = execute(&plan, &snapshot, &params)
        .await
        .unwrap_or_else(|e| panic!("execute: {e}"));

    assert_eq!(rows.len(), 5);
    // ORDER BY score DESC puts the rare-term doc first; id() yields its uuid.
    let top_id = rows[0].get("id").and_then(|v| match v {
        RuntimeValue::String(s) => Some(s.clone()),
        _ => None,
    });
    assert_eq!(
        top_id,
        Some(ids[0].to_string()),
        "rare-term doc id should be first"
    );
}

#[cfg(feature = "text-index")]
#[tokio::test]
async fn call_search_bm25_uses_the_index() {
    use namidb_core::schema::{DataType, LabelDef, PropertyDef, SchemaBuilder};
    use namidb_storage::manifest::{ManifestStore, TextIndexDescriptor};
    use namidb_storage::memtable::{MemKey, MemOp, Memtable};
    use namidb_storage::{compact_l0_to_l1, flush, WriterFence};

    let store = store();
    let p = paths("bm25-index");
    let ms = ManifestStore::new(store.clone(), p.clone());
    let mut base = ms.bootstrap(uuid::Uuid::now_v7()).await.unwrap();
    let note_id = base.manifest_mut().label_dict.intern("Note");
    base.manifest_mut()
        .text_indexes
        .push(TextIndexDescriptor::new(
            "note_ft".into(),
            "Note".into(),
            vec!["body".into()],
        ));
    let schema = SchemaBuilder::new()
        .label(LabelDef {
            name: "Note".into(),
            properties: vec![PropertyDef::new("body", DataType::Utf8, true).unwrap()],
        })
        .unwrap()
        .build();
    let fence = WriterFence::new(base.manifest.epoch);

    // "fox" is rare (one doc); "common" is in the rest. Two L0 SSTs.
    let bodies = [
        "fox the cat",
        "common the cat",
        "common the dog",
        "common the bird",
    ];
    let mut ids: Vec<NodeId> = Vec::new();
    let mut cur = base;
    let mut i: u64 = 0;
    for chunk in bodies.chunks(2) {
        let mut mt = Memtable::new();
        for b in chunk {
            let id = NodeId::new();
            ids.push(id);
            let mut props = BTreeMap::new();
            props.insert("body".to_string(), namidb_core::Value::Str(b.to_string()));
            let rec = NodeWriteRecord {
                properties: props,
                schema_version: 1,
                labels: vec![note_id.0],
            };
            mt.apply(
                MemKey::Node { id },
                i + 1,
                MemOp::Upsert(rec.encode().unwrap()),
            );
            i += 1;
        }
        cur = flush(&ms, &fence, &cur, &mt.freeze(), schema.clone())
            .await
            .unwrap()
            .committed;
    }
    compact_l0_to_l1(&ms, &fence, &cur, &schema).await.unwrap();

    // Reopen so the snapshot reflects the compacted TextIndex SST, then the
    // procedure answers from the index (feature on).
    let writer = WriterSession::open(store.clone(), p.clone()).await.unwrap();
    let snapshot = writer.snapshot();
    let rows = run(
        &snapshot,
        "CALL search.bm25({label: 'Note', text_property: 'body', query: 'fox common'}) \
         YIELD node, score RETURN node, score",
    )
    .await;

    assert_eq!(rows.len(), bodies.len(), "every doc matches a query term");
    let score = |r: &namidb_query::Row| match r.get("score") {
        Some(RuntimeValue::Float(s)) => *s,
        other => panic!("score not a float: {other:?}"),
    };
    let id_of = |r: &namidb_query::Row| match r.get("node") {
        Some(RuntimeValue::Node(n)) => n.id,
        other => panic!("node not a node: {other:?}"),
    };
    let top = rows
        .iter()
        .max_by(|a, b| score(a).partial_cmp(&score(b)).unwrap())
        .unwrap();
    assert_eq!(
        id_of(top),
        ids[0],
        "the rare-term doc ranks first via the index"
    );

    // Freshness: write a NEW doc (now in the memtable, un-compacted) and search
    // for its unique term. The index does not contain it, but the procedure must
    // still find it — `text_search` detects the delta and falls back to the flat
    // scan, so a fresh write is never silently hidden by the index.
    let mut writer = writer;
    let fresh = NodeId::new();
    writer
        .upsert_node("Note", fresh, &node_with_body("zebra"))
        .unwrap();
    writer.commit_batch().await.unwrap();
    let snap2 = writer.snapshot();
    let fresh_rows = run(
        &snap2,
        "CALL search.bm25({label: 'Note', text_property: 'body', query: 'zebra'}) \
         YIELD node, score RETURN node, score",
    )
    .await;
    assert_eq!(fresh_rows.len(), 1, "the just-written doc must be visible");
    assert_eq!(
        id_of(&fresh_rows[0]),
        fresh,
        "fresh write found via flat fallback"
    );
}

/// Phrase (`"..."`) and prefix (`foo*`) query syntax must behave identically
/// on the index path and the flat scan. Two namespaces share one corpus with
/// the same deterministic node ids: one flushed + compacted (the `.ft` index
/// serves — asserted at the storage layer, where `Some` IS the index-vs-
/// fallback decision) and one memtable-only (the exact flat scan serves).
/// Every query must yield the same ranked `(id, score)` rows on both.
#[cfg(feature = "text-index")]
#[tokio::test]
async fn bm25_phrase_and_prefix_parity_between_index_and_flat() {
    use namidb_core::schema::{DataType, LabelDef, PropertyDef, SchemaBuilder};
    use namidb_storage::manifest::{ManifestStore, TextIndexDescriptor};
    use namidb_storage::memtable::{MemKey, MemOp, Memtable};
    use namidb_storage::text::parse_query;
    use namidb_storage::{compact_l0_to_l1, flush, WriterFence};

    fn det_id(i: u64) -> NodeId {
        let mut bytes = [0u8; 16];
        bytes[8..16].copy_from_slice(&i.to_be_bytes());
        NodeId::from_uuid(uuid::Uuid::from_bytes(bytes))
    }

    // Docs 1 and 2 both contain "graph" AND "database" — only doc 1 has them
    // adjacent. `data*` expands to {database, dataset} → docs 1, 2, 3.
    let bodies = [
        "graph database systems",
        "a database of graph paper",
        "dataset curation",
        "plain cat text",
    ];
    let ids: Vec<NodeId> = (1..=bodies.len() as u64).map(det_id).collect();

    // Namespace 1: flushed + compacted → the index is authoritative.
    let store_idx = store();
    let p_idx = paths("bm25-syntax-idx");
    let ms = ManifestStore::new(store_idx.clone(), p_idx.clone());
    let mut base = ms.bootstrap(uuid::Uuid::now_v7()).await.unwrap();
    let note_id = base.manifest_mut().label_dict.intern("Note");
    base.manifest_mut()
        .text_indexes
        .push(TextIndexDescriptor::new(
            "note_ft".into(),
            "Note".into(),
            vec!["body".into()],
        ));
    let schema = SchemaBuilder::new()
        .label(LabelDef {
            name: "Note".into(),
            properties: vec![PropertyDef::new("body", DataType::Utf8, true).unwrap()],
        })
        .unwrap()
        .build();
    let fence = WriterFence::new(base.manifest.epoch);
    let mut cur = base;
    for (chunk_i, chunk) in bodies.chunks(2).enumerate() {
        let mut mt = Memtable::new();
        for (j, b) in chunk.iter().enumerate() {
            let i = chunk_i * 2 + j;
            let mut props = BTreeMap::new();
            props.insert("body".to_string(), namidb_core::Value::Str(b.to_string()));
            let rec = NodeWriteRecord {
                properties: props,
                schema_version: 1,
                labels: vec![note_id.0],
            };
            mt.apply(
                MemKey::Node { id: ids[i] },
                i as u64 + 1,
                MemOp::Upsert(rec.encode().unwrap()),
            );
        }
        cur = flush(&ms, &fence, &cur, &mt.freeze(), schema.clone())
            .await
            .unwrap()
            .committed;
    }
    compact_l0_to_l1(&ms, &fence, &cur, &schema).await.unwrap();
    let writer_idx = WriterSession::open(store_idx, p_idx).await.unwrap();
    let snap_idx = writer_idx.snapshot();

    // Namespace 2: memtable-only, same ids → the flat scan serves.
    let mut writer_flat = WriterSession::open(store(), paths("bm25-syntax-flat"))
        .await
        .unwrap();
    for (id, b) in ids.iter().zip(bodies) {
        writer_flat
            .upsert_node("Note", *id, &node_with_body(b))
            .unwrap();
    }
    writer_flat.commit_batch().await.unwrap();
    let snap_flat = writer_flat.snapshot();

    let extract = |rows: &[namidb_query::Row]| -> Vec<(NodeId, f64)> {
        rows.iter()
            .map(|r| {
                let id = match r.get("node") {
                    Some(RuntimeValue::Node(n)) => n.id,
                    other => panic!("node not a node: {other:?}"),
                };
                let s = match r.get("score") {
                    Some(RuntimeValue::Float(s)) => *s,
                    other => panic!("score not a float: {other:?}"),
                };
                (id, s)
            })
            .collect()
    };

    for query in ["\"graph database\"", "data*", "\"graph database\" data*"] {
        // The index path must actually be taken: storage-level `Some` IS the
        // decision (equal results alone would be trivially satisfied by the
        // flat fallback).
        let via_index = snap_idx
            .text_search("note_ft", "Note", &parse_query(query), Some(10))
            .await
            .unwrap()
            .unwrap_or_else(|| panic!("the index must serve `{query}`"));
        assert!(!via_index.is_empty(), "`{query}` must match something");

        let cypher = format!(
            "CALL search.bm25({{label: 'Note', text_property: 'body', query: '{query}'}}) \
             YIELD node, score RETURN node, score"
        );
        let got_idx = extract(&run(&snap_idx, &cypher).await);
        let got_flat = extract(&run(&snap_flat, &cypher).await);

        assert_eq!(
            got_idx, via_index,
            "the procedure must surface the index hits verbatim for `{query}`"
        );
        assert_eq!(
            got_idx.len(),
            got_flat.len(),
            "index/flat row-count parity for `{query}`"
        );
        for (a, b) in got_idx.iter().zip(got_flat.iter()) {
            assert_eq!(a.0, b.0, "index/flat rank parity for `{query}`");
            assert!(
                (a.1 - b.1).abs() < 1e-12,
                "index/flat score parity for `{query}`: {} vs {}",
                a.1,
                b.1
            );
        }
    }

    // Phrase semantics: doc 2 has both words in the wrong order → excluded on
    // BOTH paths, even though it matches every bag-of-words term.
    for snap in [&snap_idx, &snap_flat] {
        let rows = run(
            snap,
            "CALL search.bm25({label: 'Note', text_property: 'body', \
             query: '\"graph database\"'}) YIELD node, score RETURN node, score",
        )
        .await;
        let got = extract(&rows);
        assert_eq!(got.len(), 1, "adjacency must exclude doc 2: {got:?}");
        assert_eq!(got[0].0, ids[0]);
    }

    // Prefix semantics: `data*` reaches database (docs 1, 2) and dataset
    // (doc 3) but not the term-free doc 4 — identically on both paths.
    for snap in [&snap_idx, &snap_flat] {
        let rows = run(
            snap,
            "CALL search.bm25({label: 'Note', text_property: 'body', query: 'data*'}) \
             YIELD node, score RETURN node, score",
        )
        .await;
        let got: Vec<NodeId> = extract(&rows).into_iter().map(|(id, _)| id).collect();
        assert_eq!(got.len(), 3, "{got:?}");
        for expect in &ids[..3] {
            assert!(got.contains(expect), "missing {expect} in {got:?}");
        }
    }
}

#[cfg(feature = "text-index")]
#[tokio::test]
async fn bm25_property_order_is_stable_across_index_fallback() {
    use namidb_core::schema::{DataType, LabelDef, PropertyDef, SchemaBuilder};
    use namidb_storage::manifest::TextIndexDescriptor;

    fn note(title: &str, body: &str) -> NodeWriteRecord {
        let mut props = BTreeMap::new();
        props.insert(
            "title".to_string(),
            namidb_core::Value::Str(title.to_string()),
        );
        props.insert(
            "body".to_string(),
            namidb_core::Value::Str(body.to_string()),
        );
        NodeWriteRecord {
            properties: props,
            schema_version: 1,
            ..Default::default()
        }
    }

    // TextIndexDescriptor canonicalises property sets to lexical order:
    // ['body', 'title']. A reversed request must use that same order even when
    // a fresh write makes search.bm25 switch from the index to the flat scan;
    // otherwise the cross-field phrase "alpha beta" changes semantics.
    let mut writer = WriterSession::open(store(), paths("bm25-prop-order"))
        .await
        .unwrap();
    writer
        .register_text_index(
            TextIndexDescriptor::new(
                "note_ft".into(),
                "Note".into(),
                vec!["title".into(), "body".into()],
            ),
            false,
        )
        .await
        .unwrap();
    let schema = SchemaBuilder::new()
        .label(LabelDef {
            name: "Note".into(),
            properties: vec![
                PropertyDef::new("title", DataType::Utf8, true).unwrap(),
                PropertyDef::new("body", DataType::Utf8, true).unwrap(),
            ],
        })
        .unwrap()
        .build();
    let target = NodeId::new();
    writer
        .upsert_node("Note", target, &note("beta", "alpha"))
        .unwrap();
    writer.flush(schema.clone()).await.unwrap();
    writer
        .upsert_node("Note", NodeId::new(), &note("words", "noise"))
        .unwrap();
    writer.flush(schema.clone()).await.unwrap();
    writer.compact_l0(&schema).await.unwrap();

    let cypher = "CALL search.bm25({label: 'Note', text_properties: ['title', 'body'], \
         query: '\"alpha beta\"'}) YIELD node, score RETURN node";
    let indexed = run(&writer.snapshot(), cypher).await;
    assert_eq!(
        indexed.len(),
        1,
        "authoritative index must match the phrase"
    );
    assert!(matches!(
        indexed[0].get("node"),
        Some(RuntimeValue::Node(n)) if n.id == target
    ));

    // This same-label delta deliberately disables the exact BM25 index path.
    // Results must not change solely because execution falls back to scanning.
    writer
        .upsert_node("Note", NodeId::new(), &note("fresh", "unrelated"))
        .unwrap();
    writer.commit_batch().await.unwrap();
    let fallback = run(&writer.snapshot(), cypher).await;
    assert_eq!(
        fallback.len(),
        1,
        "flat fallback must preserve canonical field order"
    );
    assert!(matches!(
        fallback[0].get("node"),
        Some(RuntimeValue::Node(n)) if n.id == target
    ));
}

#[tokio::test]
async fn call_search_bm25_requires_text_property() {
    let mut writer = WriterSession::open(store(), paths("call-bm25-noprop"))
        .await
        .unwrap();
    build_text_corpus(&mut writer).await;
    let snapshot = writer.snapshot();

    let q = parse("CALL search.bm25({label: 'Note', query: 'fox'}) YIELD node").unwrap();
    let plan = lower(&q).unwrap();
    let plan = optimize(plan, &StatsCatalog::empty());
    let err = execute(&plan, &snapshot, &Params::new()).await.unwrap_err();
    assert!(
        err.is_unsupported(),
        "search.bm25 without a text property should be unsupported, got {err}"
    );
}

#[tokio::test]
async fn call_unknown_search_procedure_is_unsupported() {
    let mut writer = WriterSession::open(store(), paths("call-search-unknown"))
        .await
        .unwrap();
    build_text_corpus(&mut writer).await;
    let snapshot = writer.snapshot();

    let q = parse("CALL search.bogus({label: 'Note'}) YIELD x").unwrap();
    let plan = lower(&q).unwrap();
    let plan = optimize(plan, &StatsCatalog::empty());
    let err = execute(&plan, &snapshot, &Params::new()).await.unwrap_err();
    assert!(
        err.is_unsupported(),
        "unknown search proc should be unsupported, got {err}"
    );
}

#[tokio::test]
async fn call_shortest_path_requires_source() {
    let mut writer = WriterSession::open(store(), paths("call-sp-nosrc"))
        .await
        .unwrap();
    build_directed(&mut writer).await;
    let snapshot = writer.snapshot();

    let q = parse("CALL algo.shortest_path({weighted: true}) YIELD node_id, distance").unwrap();
    let plan = lower(&q).unwrap();
    let plan = optimize(plan, &StatsCatalog::empty());
    let err = execute(&plan, &snapshot, &Params::new()).await.unwrap_err();
    assert!(
        err.is_unsupported(),
        "shortest_path without a source should be unsupported, got {err}"
    );
}

/// Two "domains" in one namespace: Person nodes p0→p1→p2 chained by KNOWS,
/// Post nodes q0, q1, and cross-domain LIKES edges p0→q0, p1→q1. Used by the
/// projection tests: filtering to {Person, KNOWS} must hide the posts and the
/// LIKES edges entirely. Returns ([p0, p1, p2], [q0, q1]).
async fn build_two_domains(writer: &mut WriterSession) -> ([NodeId; 3], [NodeId; 2]) {
    let people: [NodeId; 3] = std::array::from_fn(|_| NodeId::new());
    let posts: [NodeId; 2] = std::array::from_fn(|_| NodeId::new());
    for id in &people {
        writer.upsert_node("Person", *id, &node()).unwrap();
    }
    for id in &posts {
        writer.upsert_node("Post", *id, &node()).unwrap();
    }
    writer
        .upsert_edge("KNOWS", people[0], people[1], &edge())
        .unwrap();
    writer
        .upsert_edge("KNOWS", people[1], people[2], &edge())
        .unwrap();
    writer
        .upsert_edge("LIKES", people[0], posts[0], &edge())
        .unwrap();
    writer
        .upsert_edge("LIKES", people[1], posts[1], &edge())
        .unwrap();
    writer.commit_batch().await.unwrap();
    (people, posts)
}

#[tokio::test]
async fn call_wcc_projection_filters_labels_and_edge_types() {
    let mut writer = WriterSession::open(store(), paths("call-wcc-proj"))
        .await
        .unwrap();
    let (people, _posts) = build_two_domains(&mut writer).await;
    let snapshot = writer.snapshot();

    // Whole graph: everything is connected through LIKES → 1 component, 5 rows.
    let rows = run(&snapshot, "CALL algo.wcc() YIELD node_id, component").await;
    assert_eq!(rows.len(), 5);
    let comps: std::collections::BTreeSet<i64> =
        rows.iter().map(|r| int_col(r, "component")).collect();
    assert_eq!(comps.len(), 1, "LIKES bridges people and posts");

    // Projected to Person/KNOWS: only the 3 people, still 1 chain component.
    let rows = run(
        &snapshot,
        "CALL algo.wcc({labels: ['Person'], edge_types: ['KNOWS']}) \
         YIELD node_id, component",
    )
    .await;
    assert_eq!(rows.len(), 3, "posts are projected out");
    let ids: std::collections::BTreeSet<[u8; 16]> = rows.iter().map(node_of).collect();
    for p in &people {
        assert!(ids.contains(p.as_bytes()), "person missing from projection");
    }

    // Label filter alone induces the subgraph: LIKES edges to projected-out
    // posts must not smuggle the posts back in.
    let rows = run(
        &snapshot,
        "CALL algo.wcc({labels: ['Person']}) YIELD node_id, component",
    )
    .await;
    assert_eq!(rows.len(), 3);
}

#[tokio::test]
async fn call_degree_projection_direction_reverse_and_undirected() {
    let mut writer = WriterSession::open(store(), paths("call-degree-proj"))
        .await
        .unwrap();
    let (people, _posts) = build_two_domains(&mut writer).await;
    let snapshot = writer.snapshot();
    let proj = "labels: ['Person'], edge_types: ['KNOWS']";

    // Natural: p0 →1 out, p1 1 in/1 out, p2 1 in.
    let rows = run(
        &snapshot,
        &format!("CALL algo.degree({{{proj}}}) YIELD node_id, in_degree, out_degree, degree"),
    )
    .await;
    let by_node: BTreeMap<[u8; 16], (i64, i64)> = rows
        .iter()
        .map(|r| {
            (
                node_of(r),
                (int_col(r, "in_degree"), int_col(r, "out_degree")),
            )
        })
        .collect();
    assert_eq!(by_node[people[0].as_bytes()], (0, 1));
    assert_eq!(by_node[people[2].as_bytes()], (1, 0));

    // Reverse: in/out swap.
    let rows = run(
        &snapshot,
        &format!(
            "CALL algo.degree({{{proj}, direction: 'reverse'}}) \
             YIELD node_id, in_degree, out_degree, degree"
        ),
    )
    .await;
    let by_node: BTreeMap<[u8; 16], (i64, i64)> = rows
        .iter()
        .map(|r| {
            (
                node_of(r),
                (int_col(r, "in_degree"), int_col(r, "out_degree")),
            )
        })
        .collect();
    assert_eq!(by_node[people[0].as_bytes()], (1, 0));
    assert_eq!(by_node[people[2].as_bytes()], (0, 1));

    // Undirected: every incident edge counts both ways.
    let rows = run(
        &snapshot,
        &format!(
            "CALL algo.degree({{{proj}, direction: 'undirected'}}) \
             YIELD node_id, in_degree, out_degree, degree"
        ),
    )
    .await;
    let by_node: BTreeMap<[u8; 16], (i64, i64)> = rows
        .iter()
        .map(|r| {
            (
                node_of(r),
                (int_col(r, "in_degree"), int_col(r, "out_degree")),
            )
        })
        .collect();
    assert_eq!(by_node[people[1].as_bytes()], (2, 2));
}

#[tokio::test]
async fn call_projection_bad_shape_errors() {
    let mut writer = WriterSession::open(store(), paths("call-proj-unknown"))
        .await
        .unwrap();
    build_two_domains(&mut writer).await;
    let snapshot = writer.snapshot();

    for bad in [
        "CALL algo.wcc({direction: 'sideways'}) YIELD node_id, component",
        "CALL algo.wcc({labels: []}) YIELD node_id, component",
    ] {
        let q = parse(bad).unwrap();
        let plan = lower(&q).unwrap();
        let plan = optimize(plan, &StatsCatalog::empty());
        let err = execute(&plan, &snapshot, &Params::new()).await.unwrap_err();
        assert!(err.is_unsupported(), "{bad} should error, got {err}");
    }
}

/// Labels and edge types with no data yet (never written, never declared)
/// project nothing instead of failing the call, so a pipeline can name them
/// before ingest reaches them.
#[tokio::test]
async fn call_projection_skips_labels_and_edge_types_without_data() {
    let mut writer = WriterSession::open(store(), paths("call-proj-missing"))
        .await
        .unwrap();
    let (people, _posts) = build_two_domains(&mut writer).await;
    let snapshot = writer.snapshot();

    let rows = run(
        &snapshot,
        "CALL algo.pagerank({labels: ['Person', 'NotYet'], edge_types: ['KNOWS', 'NOT_YET']}) \
         YIELD node_id, score",
    )
    .await;
    assert_eq!(rows.len(), 3, "only people are ranked");
    assert_eq!(node_of(&rows[0]), *people[2].as_bytes());

    // The projection-only path (wcc) behaves the same.
    let rows = run(
        &snapshot,
        "CALL algo.wcc({labels: ['Person'], edge_types: ['NOT_YET']}) YIELD node_id, component",
    )
    .await;
    assert_eq!(rows.len(), 3, "people stay, as isolates");
    let comps: std::collections::BTreeSet<i64> =
        rows.iter().map(|r| int_col(r, "component")).collect();
    assert_eq!(comps.len(), 3, "no edges were projected");

    let rows = run(
        &snapshot,
        "CALL algo.wcc({labels: ['Nope']}) YIELD node_id, component",
    )
    .await;
    assert!(rows.is_empty());
}

#[tokio::test]
async fn call_pagerank_accepts_projection_keys() {
    let mut writer = WriterSession::open(store(), paths("call-pr-proj"))
        .await
        .unwrap();
    let (people, _posts) = build_two_domains(&mut writer).await;
    let snapshot = writer.snapshot();

    let rows = run(
        &snapshot,
        "CALL algo.pagerank({labels: ['Person'], edge_types: ['KNOWS'], damping: 0.85}) \
         YIELD node_id, score",
    )
    .await;
    assert_eq!(rows.len(), 3, "only people are ranked");
    // End of the p0→p1→p2 chain accumulates the most rank.
    assert_eq!(node_of(&rows[0]), *people[2].as_bytes());
}

/// Two triangles of Person/KNOWS joined by one bridge edge → Louvain finds the
/// two triangle communities.
#[tokio::test]
async fn call_louvain_separates_bridged_triangles() {
    let mut writer = WriterSession::open(store(), paths("call-louvain"))
        .await
        .unwrap();
    let t1: [NodeId; 3] = std::array::from_fn(|_| NodeId::new());
    let t2: [NodeId; 3] = std::array::from_fn(|_| NodeId::new());
    for id in t1.iter().chain(t2.iter()) {
        writer.upsert_node("N", *id, &node()).unwrap();
    }
    for tri in [&t1, &t2] {
        writer.upsert_edge("E", tri[0], tri[1], &edge()).unwrap();
        writer.upsert_edge("E", tri[1], tri[2], &edge()).unwrap();
        writer.upsert_edge("E", tri[2], tri[0], &edge()).unwrap();
    }
    writer.upsert_edge("E", t1[0], t2[0], &edge()).unwrap();
    writer.commit_batch().await.unwrap();
    let snapshot = writer.snapshot();

    let rows = run(&snapshot, "CALL algo.louvain() YIELD node_id, community").await;
    assert_eq!(rows.len(), 6);
    let by_node: BTreeMap<[u8; 16], i64> = rows
        .iter()
        .map(|r| (node_of(r), int_col(r, "community")))
        .collect();
    let c1 = by_node[t1[0].as_bytes()];
    let c2 = by_node[t2[0].as_bytes()];
    assert_ne!(c1, c2, "the two triangles are distinct communities");
    assert!(t1.iter().all(|n| by_node[n.as_bytes()] == c1));
    assert!(t2.iter().all(|n| by_node[n.as_bytes()] == c2));
}

/// Directed path a→b→c→d→e: Brandes betweenness has exact known values
/// (b=3, c=4, d=3, endpoints 0), and the rows come back score-descending.
#[tokio::test]
async fn call_betweenness_directed_path() {
    let mut writer = WriterSession::open(store(), paths("call-betweenness"))
        .await
        .unwrap();
    let ids: [NodeId; 5] = std::array::from_fn(|_| NodeId::new());
    for id in &ids {
        writer.upsert_node("N", *id, &node()).unwrap();
    }
    for w in ids.windows(2) {
        writer.upsert_edge("E", w[0], w[1], &edge()).unwrap();
    }
    writer.commit_batch().await.unwrap();
    let snapshot = writer.snapshot();

    let rows = run(&snapshot, "CALL algo.betweenness() YIELD node_id, score").await;
    assert_eq!(rows.len(), 5);
    let by_node: BTreeMap<[u8; 16], f64> = rows
        .iter()
        .map(|r| {
            let s = match r.get("score") {
                Some(RuntimeValue::Float(v)) => *v,
                other => panic!("score not a float: {other:?}"),
            };
            (node_of(r), s)
        })
        .collect();
    assert_eq!(by_node[ids[0].as_bytes()], 0.0);
    assert_eq!(by_node[ids[1].as_bytes()], 3.0);
    assert_eq!(by_node[ids[2].as_bytes()], 4.0);
    assert_eq!(by_node[ids[3].as_bytes()], 3.0);
    assert_eq!(by_node[ids[4].as_bytes()], 0.0);
    // Highest-scoring row first.
    assert_eq!(node_of(&rows[0]), *ids[2].as_bytes());

    // Undirected projection halves the doubled raw scores: c carries the
    // same 4 pass-through pairs in the undirected P5.
    let rows = run(
        &snapshot,
        "CALL algo.betweenness({direction: 'undirected'}) YIELD node_id, score",
    )
    .await;
    let c_score = rows
        .iter()
        .find(|r| node_of(r) == *ids[2].as_bytes())
        .map(|r| match r.get("score") {
            Some(RuntimeValue::Float(v)) => *v,
            other => panic!("score not a float: {other:?}"),
        })
        .unwrap();
    assert_eq!(c_score, 4.0);
}

/// The text-index freshness gate is label-scoped: an unflushed write to an
/// UNRELATED label (or a tombstone of a never-indexed id) must not disable the
/// index, while any delta that touches the indexed corpus — a live :Note
/// upsert, or a relabel/delete of an indexed document — still forces the exact
/// flat scan. Asserted at the storage layer, where `Some` vs `None` IS the
/// index-vs-fallback decision.
#[cfg(feature = "text-index")]
#[tokio::test]
async fn text_index_gate_is_label_scoped() {
    use namidb_core::schema::{DataType, LabelDef, PropertyDef, SchemaBuilder};
    use namidb_storage::manifest::{ManifestStore, TextIndexDescriptor};
    use namidb_storage::memtable::{MemKey, MemOp, Memtable};
    use namidb_storage::{compact_l0_to_l1, flush, WriterFence};

    let store = store();
    let p = paths("bm25-gate");
    let ms = ManifestStore::new(store.clone(), p.clone());
    let mut base = ms.bootstrap(uuid::Uuid::now_v7()).await.unwrap();
    let note_id = base.manifest_mut().label_dict.intern("Note");
    base.manifest_mut()
        .text_indexes
        .push(TextIndexDescriptor::new(
            "note_ft".into(),
            "Note".into(),
            vec!["body".into()],
        ));
    let schema = SchemaBuilder::new()
        .label(LabelDef {
            name: "Note".into(),
            properties: vec![PropertyDef::new("body", DataType::Utf8, true).unwrap()],
        })
        .unwrap()
        .build();
    let fence = WriterFence::new(base.manifest.epoch);

    let bodies = ["fox the cat", "common the dog", "common the bird"];
    let mut ids: Vec<NodeId> = Vec::new();
    let mut cur = base;
    let mut lsn: u64 = 0;
    for chunk in bodies.chunks(2) {
        let mut mt = Memtable::new();
        for b in chunk {
            let id = NodeId::new();
            ids.push(id);
            let mut props = BTreeMap::new();
            props.insert("body".to_string(), namidb_core::Value::Str(b.to_string()));
            let rec = NodeWriteRecord {
                properties: props,
                schema_version: 1,
                labels: vec![note_id.0],
            };
            lsn += 1;
            mt.apply(
                MemKey::Node { id },
                lsn,
                MemOp::Upsert(rec.encode().unwrap()),
            );
        }
        cur = flush(&ms, &fence, &cur, &mt.freeze(), schema.clone())
            .await
            .unwrap()
            .committed;
    }
    compact_l0_to_l1(&ms, &fence, &cur, &schema).await.unwrap();

    let mut writer = WriterSession::open(store.clone(), p.clone()).await.unwrap();
    let fox = namidb_storage::text::parse_query("fox");

    // Baseline: compacted, no delta → the index serves.
    assert!(
        writer
            .snapshot()
            .text_search("note_ft", "Note", &fox, Some(5))
            .await
            .unwrap()
            .is_some(),
        "compacted index must serve"
    );

    // Unrelated-label write (fresh id): the index must KEEP serving — this was
    // the O(corpus)-scan-per-query regression under live mixed traffic.
    writer
        .upsert_node("Other", NodeId::new(), &node_with_body("noise"))
        .unwrap();
    writer.commit_batch().await.unwrap();
    let hits = writer
        .snapshot()
        .text_search("note_ft", "Note", &fox, Some(5))
        .await
        .unwrap()
        .expect("unrelated-label delta must not disable the index");
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].0, ids[0], "the fox doc still ranks");

    // Tombstone of a never-indexed id: still clean for this corpus.
    writer.tombstone_node("Other", NodeId::new()).unwrap();
    writer.commit_batch().await.unwrap();
    assert!(
        writer
            .snapshot()
            .text_search("note_ft", "Note", &fox, Some(5))
            .await
            .unwrap()
            .is_some(),
        "tombstone of a non-corpus id must not disable the index"
    );

    // Relabel of an INDEXED document (upsert without :Note): the index still
    // serves, without the stale doc, its removal reflected in the corpus stats.
    writer
        .upsert_node("Other", ids[0], &node_with_body("fox the cat"))
        .unwrap();
    writer.commit_batch().await.unwrap();
    let snap = writer.snapshot();
    let merged = snap
        .text_search("note_ft", "Note", &fox, Some(5))
        .await
        .unwrap()
        .expect("a relabeled corpus document is merged, not scanned");
    assert!(
        merged.iter().all(|(id, _)| *id != ids[0]),
        "the relabeled doc must not be served"
    );
    // End-to-end: search.bm25 no longer finds the relabeled doc.
    let rows = run(
        &snap,
        "CALL search.bm25({label: 'Note', text_property: 'body', query: 'fox'}) \
         YIELD node, score RETURN node",
    )
    .await;
    assert!(
        rows.is_empty(),
        "relabeled doc must not be served: {rows:?}"
    );
}

/// Plan item 5 (25 TB readiness): Cypher DELETE → flush → the NATIVE text
/// route must both exclude the deleted document and shrink the corpus
/// statistics it scores with. The route is asserted at the storage boundary
/// (`text_search` returning `Some`), never inferred from result parity.
#[cfg(feature = "text-index")]
#[tokio::test]
async fn cypher_delete_shrinks_the_native_text_corpus() {
    use namidb_core::schema::{DataType, LabelDef, PropertyDef, SchemaBuilder};
    use namidb_query::execute_write;
    use namidb_storage::manifest::TextIndexDescriptor;

    let mut writer = WriterSession::open(store(), paths("call-delete-shrink"))
        .await
        .unwrap();
    writer
        .register_text_index(
            TextIndexDescriptor::new("note_ft".into(), "Note".into(), vec!["body".into()]),
            false,
        )
        .await
        .unwrap();
    let schema = SchemaBuilder::new()
        .label(LabelDef {
            name: "Note".into(),
            properties: vec![
                PropertyDef::new("title", DataType::Utf8, true).unwrap(),
                PropertyDef::new("body", DataType::Utf8, true).unwrap(),
            ],
        })
        .unwrap()
        .build();

    // "unicorn" lives ONLY in the doomed document; "common" in every other.
    let write = lower(
        &parse(
            "CREATE (:Note {title: 'doomed', body: 'unicorn common words'}), \
             (:Note {title: 'a', body: 'common words here'}), \
             (:Note {title: 'b', body: 'common words there'}), \
             (:Note {title: 'c', body: 'common words everywhere'})",
        )
        .unwrap(),
    )
    .unwrap();
    execute_write(&write, &mut writer, &Params::new())
        .await
        .unwrap();
    writer.flush(schema.clone()).await.unwrap();

    // Served natively before the delete: the unique term finds its document.
    let hits = writer
        .snapshot()
        .text_search(
            "note_ft",
            "Note",
            &namidb_storage::text::parse_query("unicorn"),
            None,
        )
        .await
        .unwrap()
        .expect("the flushed FT4 generation must serve, not fall back");
    assert_eq!(
        hits.len(),
        1,
        "the unique term matches exactly its document"
    );

    // DELETE pre-flush: the dirty overlay must already exclude it.
    let delete = lower(&parse("MATCH (n:Note {title: 'doomed'}) DELETE n").unwrap()).unwrap();
    execute_write(&delete, &mut writer, &Params::new())
        .await
        .unwrap();
    let snapshot = writer.snapshot();
    let rows = run(
        &snapshot,
        "CALL search.bm25({label: 'Note', text_property: 'body', \
         query: 'unicorn', k: 10}) YIELD node, score \
         RETURN node.title AS title",
    )
    .await;
    assert!(
        rows.is_empty(),
        "the un-flushed tombstone must already hide the document: {rows:?}"
    );
    drop(snapshot);

    // Flush the tombstone: the native route itself must now prove the corpus
    // shrank — zero postings for the dead term, not a stale hit.
    writer.flush(schema).await.unwrap();
    let hits = writer
        .snapshot()
        .text_search(
            "note_ft",
            "Note",
            &namidb_storage::text::parse_query("unicorn"),
            None,
        )
        .await
        .unwrap()
        .expect("the post-delete generation must still serve natively");
    assert!(
        hits.is_empty(),
        "flushed tombstone must remove the document and its term stats: {hits:?}"
    );
    let hits = writer
        .snapshot()
        .text_search(
            "note_ft",
            "Note",
            &namidb_storage::text::parse_query("common"),
            None,
        )
        .await
        .unwrap()
        .expect("surviving corpus must serve natively");
    assert_eq!(hits.len(), 3, "the three survivors keep matching");
}

/// A typoed option key (`filtre`, `Filter`) must be a hard error, never a
/// silently unfiltered result — with a tenant filter that is a data-exposure
/// hazard.
#[cfg(all(feature = "vector-index", feature = "text-index"))]
#[tokio::test]
async fn unknown_procedure_map_keys_error_instead_of_running_unfiltered() {
    let writer = WriterSession::open(store(), paths("exec-unknown-proc-keys"))
        .await
        .unwrap();
    let snapshot = writer.snapshot();

    for query in [
        "CALL search.vector({ label: 'Doc', property: 'embedding', \
          query: [0.1, 0.2], filtre: { tenant: 'acme' } }) YIELD node RETURN node",
        "CALL search.hybrid({ label: 'Doc', query_text: 'alpha', \
          text_property: 'body', Filter: { tenant: 'acme' } }) \
          YIELD node RETURN node",
        "CALL search.bm25({ label: 'Doc', text_property: 'body', \
          qurey: 'alpha' }) YIELD node RETURN node",
        "CALL search.bm25({ label: 'Doc', text_property: 'body', \
          query: 'alpha', filtre: { tenant: 'acme' } }) YIELD node RETURN node",
        "CALL db.index.vector.queryNodes('doc_emb', 3, [0.1, 0.2], \
          { ef: 10, filtre: { tenant: 'acme' } }) YIELD node RETURN node",
    ] {
        let parsed = parse(query).unwrap();
        let plan = lower(&parsed).unwrap();
        let error = execute(&plan, &snapshot, &Params::new())
            .await
            .expect_err("an unknown option key must fail the call");
        let message = format!("{error:?}");
        assert!(
            message.contains("does not recognise the option"),
            "error must name the rejected key, got: {message}"
        );
    }
}

/// A present option of the wrong type, or two spellings of the same option,
/// is an error naming the option, never a silent default.
#[cfg(all(feature = "vector-index", feature = "text-index"))]
#[tokio::test]
async fn mistyped_procedure_options_error_with_the_option_name() {
    let writer = WriterSession::open(store(), paths("exec-mistyped-proc-keys"))
        .await
        .unwrap();
    let snapshot = writer.snapshot();
    for (query, needle) in [
        (
            "CALL search.bm25({ label: 'Doc', text_property: 'body', query: 'a', k: 'ten' }) \
             YIELD node RETURN node",
            "`k`",
        ),
        (
            "CALL search.bm25({ label: 'Doc', text_property: 'body', \
             text_properties: ['body'], query: 'a' }) YIELD node RETURN node",
            "not both",
        ),
        (
            "CALL search.hybrid({ label: 'Doc', query_text: 'a', text_property: 'body', \
             fusion: 1 }) YIELD node RETURN node",
            "`fusion` must be the string",
        ),
        (
            "CALL search.hybrid({ label: 'Doc', query_text: 'a', text_property: 'body', \
             text_properties: ['body'] }) YIELD node RETURN node",
            "not both",
        ),
        (
            "CALL search.vector({ label: 'Doc', property: 'embedding', query: [0.1, 0.2], \
             k: -1 }) YIELD node RETURN node",
            "`k`",
        ),
    ] {
        let parsed = parse(query).unwrap();
        let plan = lower(&parsed).unwrap();
        let error = execute(&plan, &snapshot, &Params::new())
            .await
            .expect_err(query);
        let message = format!("{error:?}");
        assert!(message.contains(needle), "{query}: {message}");
    }
}

/// Plan item 22: prefix expansion beyond the 64-term cap
/// (`PREFIX_EXPANSION_LIMIT`) on both routes. With 100 distinct `tokNNN`
/// terms, a `tok*` query must expand to exactly the 64 lexicographically
/// first terms — identically on the flat overlay route (memtable dirty),
/// the single-base native route, and the multi-segment native route whose
/// per-segment expansions must reconcile globally.
#[cfg(feature = "text-index")]
#[tokio::test]
async fn prefix_expansion_beyond_the_cap_is_identical_on_every_route() {
    use namidb_core::schema::{DataType, LabelDef, PropertyDef, SchemaBuilder};
    use namidb_storage::manifest::TextIndexDescriptor;

    let mut writer = WriterSession::open(store(), paths("bm25-prefix-cap"))
        .await
        .unwrap();
    writer
        .register_text_index(
            TextIndexDescriptor::new("note_ft".into(), "Note".into(), vec!["body".into()]),
            false,
        )
        .await
        .unwrap();
    let schema = SchemaBuilder::new()
        .label(LabelDef {
            name: "Note".into(),
            properties: vec![PropertyDef::new("body", DataType::Utf8, true).unwrap()],
        })
        .unwrap()
        .build();

    let doc = |token: &str| {
        let mut props = BTreeMap::new();
        props.insert(
            "body".to_string(),
            namidb_core::Value::Str(format!("{token} filler")),
        );
        NodeWriteRecord {
            properties: props,
            schema_version: 1,
            ..Default::default()
        }
    };
    // 100 distinct terms, one document each: tok000 .. tok099.
    for ordinal in 0..100 {
        writer
            .upsert_node("Note", NodeId::new(), &doc(&format!("tok{ordinal:03}")))
            .unwrap();
    }
    writer.commit_batch().await.unwrap();

    let cypher = "CALL search.bm25({label: 'Note', text_properties: ['body'], \
                  query: 'tok*'}) YIELD node, score RETURN node";
    let bodies = |rows: &[namidb_query::Row]| -> Vec<String> {
        let mut out: Vec<String> = rows
            .iter()
            .map(|row| match row.get("node") {
                Some(RuntimeValue::Node(node)) => match node.properties.get("body") {
                    Some(RuntimeValue::String(text)) => {
                        text.split_whitespace().next().unwrap().to_string()
                    }
                    other => panic!("body must hydrate: {other:?}"),
                },
                other => panic!("unexpected: {other:?}"),
            })
            .collect();
        out.sort();
        out
    };
    let expected: Vec<String> = (0..64).map(|o| format!("tok{o:03}")).collect();

    // 1. Flat overlay route (nothing flushed yet).
    let rows = run(&writer.snapshot(), cypher).await;
    assert_eq!(
        bodies(&rows),
        expected,
        "the flat route must expand to exactly the 64 lexicographically \
         first terms"
    );

    // 2. Single-base native route.
    writer.flush(schema.clone()).await.unwrap();
    writer.compact_l0(&schema).await.unwrap();
    let rows = run(&writer.snapshot(), cypher).await;
    assert_eq!(bodies(&rows), expected, "single-base native route parity");

    // 3. Multi-segment native route: a second flush adds tok100..tok119
    // (all lexicographically AFTER the cap) as a delta segment. The global
    // expansion must still settle on the same first 64.
    for ordinal in 100..120 {
        writer
            .upsert_node("Note", NodeId::new(), &doc(&format!("tok{ordinal:03}")))
            .unwrap();
    }
    writer.flush(schema.clone()).await.unwrap();
    let rows = run(&writer.snapshot(), cypher).await;
    assert_eq!(
        bodies(&rows),
        expected,
        "multi-segment global expansion must reconcile to the same 64 terms"
    );

    // 4. And a delta whose terms sort BEFORE the whole existing vocabulary
    // must displace the tail of the expansion set.
    for ordinal in 0..4 {
        writer
            .upsert_node("Note", NodeId::new(), &doc(&format!("aaa{ordinal:03}")))
            .unwrap();
    }
    writer.flush(schema.clone()).await.unwrap();
    let rows = run(
        &writer.snapshot(),
        "CALL search.bm25({label: 'Note', \
        text_properties: ['body'], query: 'tok*'}) YIELD node, score RETURN node",
    )
    .await;
    assert_eq!(
        bodies(&rows),
        expected,
        "an unrelated-prefix delta must not disturb the tok* expansion"
    );
    let rows = run(
        &writer.snapshot(),
        "CALL search.bm25({label: 'Note', \
        text_properties: ['body'], query: 'a*'}) YIELD node, score RETURN node",
    )
    .await;
    let expected_a: Vec<String> = (0..4).map(|o| format!("aaa{o:03}")).collect();
    assert_eq!(
        bodies(&rows),
        expected_a,
        "a prefix under the cap returns every matching term"
    );
}

/// Fourth field report, item 66: schema introspection must work through the
/// ENGINE dispatch (every surface), not only the Bolt pre-parse shim.
#[tokio::test]
async fn db_introspection_procedures_serve_from_the_engine() {
    let mut writer = WriterSession::open(store(), paths("call-db"))
        .await
        .unwrap();
    let mut props: BTreeMap<String, namidb_core::value::Value> = BTreeMap::new();
    props.insert("name".into(), namidb_core::value::Value::Str("ana".into()));
    let a = NodeId::new();
    let b = NodeId::new();
    writer
        .upsert_node(
            "Person",
            a,
            &NodeWriteRecord {
                properties: props,
                schema_version: 1,
                ..Default::default()
            },
        )
        .unwrap();
    writer.upsert_node("City", b, &node()).unwrap();
    writer.upsert_edge("LIVES_IN", a, b, &edge()).unwrap();
    writer.commit_batch().await.unwrap();
    let snapshot = writer.snapshot();

    let rows = run(&snapshot, "CALL db.labels() YIELD label").await;
    let labels: Vec<String> = rows
        .iter()
        .map(|r| match r.get("label") {
            Some(RuntimeValue::String(s)) => s.clone(),
            other => panic!("label must be a string, got {other:?}"),
        })
        .collect();
    assert!(labels.contains(&"Person".to_string()), "{labels:?}");
    assert!(labels.contains(&"City".to_string()), "{labels:?}");

    let rows = run(&snapshot, "CALL db.relationshipTypes()").await;
    assert!(rows.iter().any(|r| matches!(
        r.get("relationshipType"),
        Some(RuntimeValue::String(t)) if t == "LIVES_IN"
    )));

    let rows = run(&snapshot, "CALL db.propertyKeys() YIELD propertyKey AS key").await;
    assert!(
        rows.iter().any(|r| matches!(
            r.get("key"),
            Some(RuntimeValue::String(k)) if k == "name"
        )),
        "YIELD aliasing must project the canonical column"
    );

    // visualization: one row, virtual nodes carry the label + stable ids,
    // rels connect the endpoint labels' virtual nodes.
    let rows = run(&snapshot, "CALL db.schema.visualization()").await;
    assert_eq!(rows.len(), 1);
    let nodes = match rows[0].get("nodes") {
        Some(RuntimeValue::List(nodes)) => nodes.clone(),
        other => panic!("nodes must be a list, got {other:?}"),
    };
    let mut label_to_id: BTreeMap<String, namidb_core::id::NodeId> = BTreeMap::new();
    for n in &nodes {
        match n {
            RuntimeValue::Node(node) => {
                let label = node.labels.iter().next().unwrap().clone();
                label_to_id.insert(label, node.id);
            }
            other => panic!("virtual node expected, got {other:?}"),
        }
    }
    assert!(label_to_id.contains_key("Person") && label_to_id.contains_key("City"));
    match rows[0].get("relationships") {
        Some(RuntimeValue::List(rels)) => {
            let rel = rels
                .iter()
                .find_map(|r| match r {
                    RuntimeValue::Rel(rel) if rel.edge_type == "LIVES_IN" => Some(rel),
                    _ => None,
                })
                .expect("LIVES_IN must appear");
            assert_eq!(rel.src, label_to_id["Person"]);
            assert_eq!(rel.dst, label_to_id["City"]);
        }
        other => panic!("relationships must be a list, got {other:?}"),
    }

    // Stable ids across calls (tooling diffs successive draws).
    let again = run(&snapshot, "CALL db.schema.visualization()").await;
    assert_eq!(rows[0].get("nodes"), again[0].get("nodes"));
}

/// Item 67c: a database whose only declarations are unique constraints must
/// not report `SHOW INDEXES` as `[]` — the unique property IS index-backed
/// (one equality sidecar) and tooling discovers keys through this surface.
/// Composite unique constraints stay absent: tuple-scan enforced, no
/// backing lookup structure to advertise.
#[tokio::test]
async fn show_indexes_lists_constraint_backed_entries() {
    let mut writer = WriterSession::open(store(), paths("show-cx"))
        .await
        .unwrap();
    let mut props: BTreeMap<String, namidb_core::value::Value> = BTreeMap::new();
    props.insert("email".into(), namidb_core::value::Value::Str("a@x".into()));
    props.insert("a".into(), namidb_core::value::Value::Str("1".into()));
    props.insert("b".into(), namidb_core::value::Value::Str("2".into()));
    writer
        .upsert_node(
            "Person",
            NodeId::new(),
            &NodeWriteRecord {
                properties: props,
                schema_version: 1,
                ..Default::default()
            },
        )
        .unwrap();
    writer.commit_batch().await.unwrap();
    writer
        .create_unique_constraint_named(Some("person_email"), "Person", &["email".into()], false)
        .await
        .unwrap();
    writer
        .create_unique_constraint_named(
            Some("person_pair"),
            "Person",
            &["a".into(), "b".into()],
            false,
        )
        .await
        .unwrap();

    let snap = writer.snapshot();
    let rows = namidb_query::show_indexes_rows(&snap.manifest().manifest);
    let names: Vec<String> = rows
        .iter()
        .map(|r| match r.get("name") {
            Some(RuntimeValue::String(n)) => n.clone(),
            other => panic!("name must be a string: {other:?}"),
        })
        .collect();
    assert!(
        names.contains(&"person_email".to_string()),
        "the unique constraint's backing index must be listed: {names:?}"
    );
    assert!(
        !names.contains(&"person_pair".to_string()),
        "composite unique constraints have no backing structure: {names:?}"
    );
    let email_row = rows
        .iter()
        .find(|r| matches!(r.get("name"), Some(RuntimeValue::String(n)) if n == "person_email"))
        .unwrap();
    assert!(matches!(
        email_row.get("type"),
        Some(RuntimeValue::String(t)) if t == "RANGE"
    ));
    // 3.8: every row carries the analyzer columns; they are null for a
    // RANGE index, whose `options` name its provider.
    assert_eq!(
        namidb_query::show_indexes_columns()[8..],
        ["analyzer", "analyzerState", "options"]
    );
    for row in &rows {
        assert_eq!(row.get("analyzer"), Some(&RuntimeValue::Null));
        assert_eq!(row.get("analyzerState"), Some(&RuntimeValue::Null));
        let Some(RuntimeValue::Map(options)) = row.get("options") else {
            panic!("options must be a map: {row:?}");
        };
        assert_eq!(
            options.get("indexProvider"),
            Some(&RuntimeValue::String("range-1.0".into()))
        );
    }
}

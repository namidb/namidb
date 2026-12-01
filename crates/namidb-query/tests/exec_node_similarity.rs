//! `CALL algo.nodeSimilarity`: Jaccard / overlap over projected neighbour
//! sets, checked against a brute-force reference on a pseudo-random
//! bipartite graph, plus the pairwise form, the cutoffs, `topN`, option
//! errors, the memory budget and the deadline.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use namidb_core::id::{NamespaceId, NodeId};
use namidb_storage::{EdgeWriteRecord, NamespacePaths, NodeWriteRecord, WriterSession};
use object_store::memory::InMemory;

use namidb_query::{
    execute_with_limits, lower, parse, with_query_memory, ExecError, Params, QueryMemoryBudget,
    QueryMemoryScope, Row, RuntimeValue,
};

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

async fn writer(name: &str) -> WriterSession {
    let paths = NamespacePaths::new("tenants", NamespaceId::new(name).unwrap());
    WriterSession::open(Arc::new(InMemory::new()), paths)
        .await
        .unwrap()
}

async fn run(
    writer: &WriterSession,
    cypher: &str,
    params: &Params,
    budget: Option<Arc<QueryMemoryBudget>>,
    deadline: Option<std::time::Instant>,
) -> Result<Vec<Row>, ExecError> {
    let snap = writer.snapshot();
    let plan = lower(&parse(cypher).unwrap()).unwrap();
    with_query_memory(
        budget,
        execute_with_limits(&plan, &snap, params, deadline, None),
    )
    .await
}

async fn ok(writer: &WriterSession, cypher: &str) -> Vec<(NodeId, NodeId, f64)> {
    triples(
        run(writer, cypher, &Params::new(), None, None)
            .await
            .unwrap_or_else(|e| panic!("{cypher}: {e}")),
    )
}

fn triples(rows: Vec<Row>) -> Vec<(NodeId, NodeId, f64)> {
    rows.iter()
        .map(|row| {
            let id = |col: &str| match row.get(col) {
                Some(RuntimeValue::Node(n)) => n.id,
                other => panic!("{col} is not a node: {other:?}"),
            };
            let similarity = match row.get("similarity") {
                Some(RuntimeValue::Float(s)) => *s,
                other => panic!("similarity is not a float: {other:?}"),
            };
            (id("node1"), id("node2"), similarity)
        })
        .collect()
}

/// `count` ids in ascending order, so expectations can name them by index.
fn sorted_ids(count: usize) -> Vec<NodeId> {
    let mut ids: Vec<NodeId> = (0..count).map(|_| NodeId::new()).collect();
    ids.sort();
    ids
}

/// a0 → {b0, b1, b2}, a1 → {b0, b1}, a2 → {b3}, a3 → {b0, b1, b2},
/// a4 → nothing; one `S` edge a0 → a2 that the projection must ignore.
async fn small_graph(name: &str) -> (WriterSession, Vec<NodeId>, Vec<NodeId>) {
    let mut w = writer(name).await;
    let a = sorted_ids(5);
    let b = sorted_ids(4);
    for id in &a {
        w.upsert_node("A", *id, &node()).unwrap();
    }
    for id in &b {
        w.upsert_node("B", *id, &node()).unwrap();
    }
    for (from, tos) in [
        (0, &[0, 1, 2][..]),
        (1, &[0, 1][..]),
        (2, &[3][..]),
        (3, &[0, 1, 2][..]),
    ] {
        for &to in tos {
            w.upsert_edge("R", a[from], b[to], &edge()).unwrap();
        }
    }
    w.upsert_edge("S", a[0], a[2], &edge()).unwrap();
    w.commit_batch().await.unwrap();
    (w, a, b)
}

#[tokio::test]
async fn jaccard_and_overlap_on_a_small_graph() {
    let (w, a, _b) = small_graph("sim-small").await;
    let rows = ok(
        &w,
        "CALL algo.nodeSimilarity({edge_types: ['R']}) YIELD node1, node2, similarity",
    )
    .await;
    let two_thirds = 2.0 / 3.0;
    assert_eq!(
        rows,
        vec![
            (a[0], a[3], 1.0),
            (a[0], a[1], two_thirds),
            (a[1], a[0], two_thirds),
            (a[1], a[3], two_thirds),
            (a[3], a[0], 1.0),
            (a[3], a[1], two_thirds),
        ]
    );
    // topK 1 keeps each node's best match; topN 2 the two best pairs overall.
    let rows = ok(
        &w,
        "CALL algo.nodeSimilarity({edge_types: ['R'], topK: 1}) YIELD node1, node2, similarity",
    )
    .await;
    assert_eq!(
        rows,
        vec![
            (a[0], a[3], 1.0),
            (a[1], a[0], two_thirds),
            (a[3], a[0], 1.0)
        ]
    );
    let rows = ok(
        &w,
        "CALL algo.nodeSimilarity({edge_types: ['R'], topN: 2}) YIELD node1, node2, similarity",
    )
    .await;
    assert_eq!(rows, vec![(a[0], a[3], 1.0), (a[3], a[0], 1.0)]);
    // Overlap: a1's neighbours are a subset of a0's.
    let rows = ok(
        &w,
        "CALL algo.nodeSimilarity({edge_types: ['R'], similarityMetric: 'OVERLAP', topN: 10, \
         similarityCutoff: 1.0}) YIELD node1, node2, similarity",
    )
    .await;
    assert_eq!(rows.len(), 6, "{rows:?}");
    assert!(rows.iter().all(|r| r.2 == 1.0));
    // degreeCutoff 3 leaves a0 and a3 only.
    let rows = ok(
        &w,
        "CALL algo.nodeSimilarity({edge_types: ['R'], degreeCutoff: 3}) \
         YIELD node1, node2, similarity",
    )
    .await;
    assert_eq!(rows, vec![(a[0], a[3], 1.0), (a[3], a[0], 1.0)]);
    // Reverse: B nodes compared by the A nodes pointing at them.
    let rows = ok(
        &w,
        "CALL algo.nodeSimilarity({edge_types: ['R'], direction: 'reverse', topN: 1}) \
         YIELD node1, node2, similarity",
    )
    .await;
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].2, 1.0, "b0 and b1 have the same in-neighbours");
    // sourceLabel restricts the compared nodes; untyped projection adds `S`,
    // whose a0 → a2 edge changes a0's set unless neighborLabel drops it.
    let rows = ok(
        &w,
        "CALL algo.nodeSimilarity({sourceLabel: 'A', neighborLabel: 'B', topN: 1}) \
         YIELD node1, node2, similarity",
    )
    .await;
    assert_eq!(rows, vec![(a[0], a[3], 1.0)]);
    let rows = ok(
        &w,
        "CALL algo.nodeSimilarity({sourceLabel: 'A', topN: 1}) YIELD node1, node2, similarity",
    )
    .await;
    assert_eq!(rows, vec![(a[0], a[3], 0.75)], "a0 also reaches a2 over S");
}

#[tokio::test]
async fn pairwise_form_reads_only_the_listed_nodes() {
    let (w, a, _b) = small_graph("sim-pairwise").await;
    let mut params = Params::new();
    params.insert(
        "nodes".into(),
        RuntimeValue::List(
            [a[1], a[0], a[2], a[4]]
                .iter()
                .map(|id| RuntimeValue::String(id.to_string()))
                .collect(),
        ),
    );
    let rows = triples(
        run(
            &w,
            "CALL algo.nodeSimilarity({edge_types: ['R'], nodes: $nodes, similarityCutoff: 0}) \
             YIELD node1, node2, similarity",
            &params,
            None,
            None,
        )
        .await
        .unwrap(),
    );
    // Every pair once, in list order; a4 has no neighbours (degreeCutoff 1).
    assert_eq!(
        rows,
        vec![
            (a[1], a[0], 2.0 / 3.0),
            (a[1], a[2], 0.0),
            (a[0], a[2], 0.0)
        ]
    );
    let rows = triples(
        run(
            &w,
            "CALL algo.nodeSimilarity({edge_types: ['R'], nodes: $nodes}) \
             YIELD node1, node2, similarity",
            &params,
            None,
            None,
        )
        .await
        .unwrap(),
    );
    assert_eq!(
        rows,
        vec![(a[1], a[0], 2.0 / 3.0)],
        "default cutoff drops zeros"
    );
}

/// Brute force over the same projection.
fn reference(
    sets: &BTreeMap<NodeId, BTreeSet<NodeId>>,
    top_k: usize,
    overlap: bool,
) -> Vec<(NodeId, NodeId, f64)> {
    let mut out = Vec::new();
    for (a, left) in sets {
        let mut scored: Vec<(NodeId, f64)> = sets
            .iter()
            .filter(|(b, _)| *b != a)
            .filter_map(|(b, right)| {
                let shared = left.intersection(right).count();
                if shared == 0 {
                    return None;
                }
                let s = if overlap {
                    shared as f64 / left.len().min(right.len()) as f64
                } else {
                    shared as f64 / (left.len() + right.len() - shared) as f64
                };
                Some((*b, s))
            })
            .collect();
        scored.sort_by(|x, y| y.1.total_cmp(&x.1).then(x.0.cmp(&y.0)));
        scored.truncate(top_k);
        out.extend(scored.into_iter().map(|(b, s)| (*a, b, s)));
    }
    out
}

#[tokio::test]
async fn matches_brute_force_on_a_random_bipartite_graph() {
    let mut w = writer("sim-random").await;
    let a = sorted_ids(60);
    let b = sorted_ids(25);
    for id in a.iter().chain(&b) {
        w.upsert_node(if a.contains(id) { "A" } else { "B" }, *id, &node())
            .unwrap();
    }
    let mut seed: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let mut sets: BTreeMap<NodeId, BTreeSet<NodeId>> = BTreeMap::new();
    for _ in 0..240 {
        let from = a[(next() % a.len() as u64) as usize];
        // Skewed: low B indices are hubs.
        let to =
            b[((next() % b.len() as u64) * (next() % b.len() as u64) / b.len() as u64) as usize];
        w.upsert_edge("R", from, to, &edge()).unwrap();
        sets.entry(from).or_default().insert(to);
    }
    w.commit_batch().await.unwrap();

    for (top_k, metric, overlap) in [
        (3, "JACCARD", false),
        (5, "OVERLAP", true),
        (100, "jaccard", false),
    ] {
        let rows = ok(
            &w,
            &format!(
                "CALL algo.nodeSimilarity({{edge_types: ['R'], topK: {top_k}, \
                 similarityMetric: '{metric}'}}) YIELD node1, node2, similarity"
            ),
        )
        .await;
        assert_eq!(
            rows,
            reference(&sets, top_k, overlap),
            "topK {top_k} {metric}"
        );
    }
}

#[tokio::test]
async fn bounded_by_memory_and_deadline_and_validates_options() {
    let mut w = writer("sim-bounds").await;
    let hub = NodeId::new();
    w.upsert_node("B", hub, &node()).unwrap();
    for _ in 0..250 {
        let id = NodeId::new();
        w.upsert_node("A", id, &node()).unwrap();
        w.upsert_edge("R", id, hub, &edge()).unwrap();
    }
    w.commit_batch().await.unwrap();
    let cypher = "CALL algo.nodeSimilarity({edge_types: ['R'], topK: 1000}) \
                  YIELD node1, node2, similarity RETURN count(*) AS n";

    // 250 × 249 rows fit without a budget ...
    let rows = run(&w, cypher, &Params::new(), None, None).await.unwrap();
    assert_eq!(rows[0].get("n"), Some(&RuntimeValue::Integer(250 * 249)));
    // ... and stop, typed, under a small one.
    let limit = 2 * 1024 * 1024;
    let err = run(
        &w,
        cypher,
        &Params::new(),
        Some(Arc::new(QueryMemoryBudget::new(limit))),
        None,
    )
    .await
    .unwrap_err();
    match err {
        ExecError::MemoryLimit(exceeded) => {
            assert_eq!(exceeded.scope, QueryMemoryScope::Query);
            assert_eq!(exceeded.limit_bytes, limit);
        }
        other => panic!("expected MemoryLimit, got {other:?}"),
    }
    // A passed deadline stops it.
    let err = run(
        &w,
        cypher,
        &Params::new(),
        None,
        Some(std::time::Instant::now()),
    )
    .await
    .unwrap_err();
    assert!(matches!(err, ExecError::Timeout), "{err:?}");

    for bad in [
        "CALL algo.nodeSimilarity({topK: 0})",
        "CALL algo.nodeSimilarity({similarityCutoff: 2})",
        "CALL algo.nodeSimilarity({similarityMetric: 'cosine'})",
        "CALL algo.nodeSimilarity({degreeCutoff: 3, upperDegreeCutoff: 2})",
        "CALL algo.nodeSimilarity({topk_typo: 1})",
        "CALL algo.nodeSimilarity({nodes: ['x']})",
        "CALL algo.nodeSimilarity({nodes: [], topK: 3})",
        "CALL algo.nodeSimilarity(1)",
    ] {
        let cypher = format!("{bad} YIELD node1");
        assert!(
            run(&w, &cypher, &Params::new(), None, None).await.is_err(),
            "{bad} must fail"
        );
    }
}

/// The pairwise form honours the deadline inside its pair loop even when
/// no pair does any intersection work (every listed node isolated,
/// `degreeCutoff: 0`) and no pair passes the cutoff (no row is emitted).
#[tokio::test]
async fn pairwise_form_of_isolated_nodes_stops_at_the_deadline() {
    let w = writer("sim-isolated").await;
    let count = 60_000;
    let mut params = Params::new();
    params.insert(
        "nodes".into(),
        RuntimeValue::List(
            (0..count)
                .map(|_| RuntimeValue::String(NodeId::new().to_string()))
                .collect(),
        ),
    );
    let cypher = "CALL algo.nodeSimilarity({edge_types: ['R'], nodes: $nodes, \
                  degreeCutoff: 0, similarityCutoff: 0.5}) YIELD node1 RETURN count(*) AS n";
    let budget = std::time::Duration::from_millis(1_500);
    let started = std::time::Instant::now();
    let result = run(&w, cypher, &params, None, Some(started + budget)).await;
    let took = started.elapsed();
    eprintln!("isolated pairwise: {took:?} {result:?}");
    assert!(
        matches!(result, Err(ExecError::Timeout)),
        "{result:?} after {took:?}"
    );
    assert!(
        took < budget + std::time::Duration::from_secs(3),
        "the pair loop ran {took:?} past a {budget:?} deadline"
    );
}

/// The yielded nodes are the stored nodes: their properties and labels are
/// readable, in the memtable and after a flush, in both forms.
#[tokio::test]
async fn yielded_nodes_carry_their_properties() {
    let mut w = writer("sim-hydrate").await;
    let a = sorted_ids(3);
    let b = sorted_ids(4);
    for (n, id) in a.iter().enumerate() {
        let mut record = node();
        record
            .properties
            .insert("n".to_string(), namidb_core::Value::I64(n as i64 + 1));
        w.upsert_node("SA", *id, &record).unwrap();
    }
    for id in &b {
        w.upsert_node("SB", *id, &node()).unwrap();
    }
    for (from, tos) in [(0, &[0, 1, 2][..]), (1, &[1, 2, 3][..]), (2, &[3][..])] {
        for &to in tos {
            w.upsert_edge("SR", a[from], b[to], &edge()).unwrap();
        }
    }
    w.commit_batch().await.unwrap();
    let want = vec![
        (1, 2, "0.500".to_string()),
        (2, 1, "0.500".to_string()),
        (2, 3, "0.333".to_string()),
        (3, 2, "0.333".to_string()),
    ];
    const ALL: &str = "CALL algo.nodeSimilarity({edge_types:['SR']}) \
        YIELD node1, node2, similarity RETURN node1.n AS x, node2.n AS y, similarity AS s";
    assert_eq!(pair_props(&w, ALL).await, want);
    w.flush(namidb_core::schema::Schema::default())
        .await
        .unwrap();
    assert_eq!(pair_props(&w, ALL).await, want);
    let snap = w.snapshot();
    let plan = lower(
        &parse(
            "CALL algo.nodeSimilarity({edge_types:['SR']}) YIELD node1 \
             RETURN DISTINCT labels(node1) AS l",
        )
        .unwrap(),
    )
    .unwrap();
    let rows = execute_with_limits(&plan, &snap, &Params::new(), None, None)
        .await
        .unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(
        rows[0].get("l"),
        Some(&RuntimeValue::List(vec![RuntimeValue::String("SA".into())]))
    );
}

async fn pair_props(w: &WriterSession, cypher: &str) -> Vec<(i64, i64, String)> {
    let snap = w.snapshot();
    let plan = lower(&parse(cypher).unwrap()).unwrap();
    let rows = execute_with_limits(&plan, &snap, &Params::new(), None, None)
        .await
        .unwrap();
    let mut out: Vec<(i64, i64, String)> = rows
        .iter()
        .map(|row| {
            let int = |col: &str| match row.get(col) {
                Some(RuntimeValue::Integer(v)) => *v,
                other => panic!("{col}: {other:?}"),
            };
            let similarity = match row.get("s") {
                Some(RuntimeValue::Float(s)) => format!("{s:.3}"),
                other => panic!("s: {other:?}"),
            };
            (int("x"), int("y"), similarity)
        })
        .collect();
    out.sort();
    out
}

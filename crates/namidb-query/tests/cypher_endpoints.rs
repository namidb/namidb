//! `startNode(r)` and `endNode(r)`.

mod cypher_support;

#[allow(unused_imports)]
use cypher_support::*;

/// `startNode(r)` / `endNode(r)` (refused before; IC14 compares them with
/// the nodes of a pattern comprehension).
#[tokio::test]
async fn start_and_end_nodes_of_a_relationship() {
    let writer = graph("endpoints").await;
    let v = value(
        &writer,
        "MATCH (a:T {id: 1})-[r:R]->(b) RETURN collect(startNode(r).id * 10 + endNode(r).id) AS v",
    )
    .await;
    assert_eq!(ids(&v), vec![12, 15]);
    // Undirected: the stored direction, whatever way the pattern walked it.
    let v = value(
        &writer,
        "MATCH (a:T {id: 3})-[r:R]-(b) RETURN collect(startNode(r).id) AS v",
    )
    .await;
    assert_eq!(ids(&v), vec![2, 3, 5]);
    let v = value(
        &writer,
        "MATCH (:T {id: 2})-[r:R]->() \
         RETURN size([(x:T)-[:R]->(y:T) WHERE x.id = startNode(r).id AND y = endNode(r) | 1]) AS v",
    )
    .await;
    assert_eq!(v, i(1));
    let v = value(
        &writer,
        "MATCH p = (:T {id: 1})-[:R]->()-[:R]->(:T {id: 3}) \
         WITH [r IN relationships(p) | startNode(r).id] AS s RETURN collect(s[1]) AS v",
    )
    .await;
    assert_eq!(ids(&v), vec![2, 5]);
    let v = value(
        &writer,
        "MATCH (n:T {id: 6}) OPTIONAL MATCH (n)-[r:R]->() RETURN startNode(r) AS v",
    )
    .await;
    assert_eq!(v, NULL);
}

/// The node a `WHERE` reads through `startNode(r)` of a relationship bound
/// before the `MATCH` is looked up once per input row, in a column of its
/// own that `WITH *` / `RETURN *` must not show.
#[tokio::test]
async fn a_hoisted_endpoint_is_not_a_visible_column() {
    let writer = graph("endpoints_star").await;
    let out = rows(
        &writer,
        "MATCH (:T {id: 1})-[r:R]->(:T {id: 2}) MATCH (x:T) WHERE x = startNode(r) \
         WITH * RETURN *",
    )
    .await;
    assert_eq!(out.len(), 1);
    let mut columns: Vec<&str> = out[0].bindings.keys().map(String::as_str).collect();
    columns.sort_unstable();
    assert_eq!(columns, vec!["r", "x"]);
    let v = value(
        &writer,
        "MATCH (:T {id: 1})-[r:R]->(:T {id: 2}) MATCH (x:T) WHERE x = startNode(r) \
         RETURN x.id AS v",
    )
    .await;
    assert_eq!(v, i(1));
}

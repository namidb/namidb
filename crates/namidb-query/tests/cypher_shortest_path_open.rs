//! `shortestPath` / `allShortestPaths` without an upper bound and with
//! endpoints declared inline (the LDBC interactive queries IC13 and IC14).

mod cypher_support;

#[allow(unused_imports)]
use cypher_support::*;

/// `shortestPath` / `allShortestPaths` with an open upper bound (IC13, IC14)
/// and with the endpoints declared inline (IC14).
#[tokio::test]
async fn shortest_paths_without_an_upper_bound() {
    let writer = graph("shortest-open").await;
    let v = value(
        &writer,
        "MATCH (a:T {id: 1}), (b:T {id: 4}), p = shortestPath((a)-[:R*]-(b)) \
         RETURN length(p) AS v",
    )
    .await;
    assert_eq!(v, i(3));
    let v = value(
        &writer,
        "MATCH (a:T {id: 1}), (b:T {id: 6}) OPTIONAL MATCH p = shortestPath((a)-[:R*]-(b)) \
         RETURN CASE p IS NULL WHEN true THEN -1 ELSE length(p) END AS v",
    )
    .await;
    assert_eq!(v, i(-1));
    let out = rows(
        &writer,
        "MATCH p = allShortestPaths((a:T {id: 1})-[:R*0..]-(b:T {id: 4})) \
         RETURN length(p) AS l",
    )
    .await;
    assert_eq!(out.len(), 2);
    assert!(out.iter().all(|r| r.bindings["l"] == i(3)));
    let v = value(
        &writer,
        "MATCH p = allShortestPaths((a:T {id: 1})-[:R*0..]-(b:T {id: 1})) \
         RETURN length(p) AS v",
    )
    .await;
    assert_eq!(v, i(0));
    let v = value(
        &writer,
        "MATCH p = shortestPath((a:T {id: 1})-[:R*1..]->(b:T {id: 4})) RETURN length(p) AS v",
    )
    .await;
    assert_eq!(v, i(3));
    // A lower bound of two or more keeps the open-pattern hop cap.
    let v = value(
        &writer,
        "MATCH (a:T {id: 1}), (b:T {id: 4}), p = shortestPath((a)-[:R*2..]-(b)) \
         RETURN length(p) AS v",
    )
    .await;
    assert_eq!(v, i(3));
}

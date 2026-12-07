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

/// `startNode(r).id` / `endNode(r).id` in a `WHERE` hoist the value, not the
/// node, and the same call on the same variable is looked up once: the
/// IC14-shaped OR of endpoint comparisons reads two nodes, not eight. Answers
/// equal the node-hoisting plan's, the hoisted values stay out of `WITH *`,
/// and a null relationship still compares as null.
#[tokio::test]
async fn hoisted_endpoint_values_are_shared() {
    use namidb_query::plan::set_endpoint_value_hoist_for_tests;
    let writer = graph("endpoints_shared").await;
    let comprehension = "MATCH (:T)-[r:R]->() \
         RETURN startNode(r).id AS s, endNode(r).id AS e, \
         size([(x:T)-[:R]->(:T)-[:R]->(y:T) WHERE (x.id = startNode(r).id AND y.id = endNode(r).id) \
         OR (x.id = endNode(r).id AND y.id = startNode(r).id) | 1]) AS n, \
         size([(x:T)-[:R]->(y:T) WHERE x = startNode(r) AND y.id = endNode(r).id \
         AND x.id = startNode(r).id | 1]) AS m ORDER BY s, e";
    let cases = [
        comprehension,
        "MATCH (:T {id: 1})-[r:R]->() MATCH (x:T) WHERE x.id > startNode(r).id \
         AND x.id <> endNode(r).id WITH * RETURN * ORDER BY x.id, r",
        "MATCH (n:T) OPTIONAL MATCH (n)-[r:R]->(:T {id: 4}) WITH n, r \
         MATCH (x:T) WHERE x.id = startNode(r).id OR n.id = 6 \
         RETURN n.id AS n, x.id AS x ORDER BY n, x",
    ];
    for q in cases {
        set_endpoint_value_hoist_for_tests(Some(false));
        let old = rows(&writer, q).await;
        let old_plan = plan_of(&writer, q);
        set_endpoint_value_hoist_for_tests(Some(true));
        let new = rows(&writer, q).await;
        let new_plan = plan_of(&writer, q);
        set_endpoint_value_hoist_for_tests(None);
        assert_eq!(new, old, "{q}");
        assert!(!new.is_empty(), "{q}");
        assert!(
            new_plan.matches("NodeById").count() <= old_plan.matches("NodeById").count(),
            "{q}"
        );
    }
    let or_of_ends = "MATCH (:T)-[r:R]->() \
         RETURN size([(x:T)-[:R]->(:T)-[:R]->(y:T) WHERE (x.id = startNode(r).id AND y.id = endNode(r).id) \
         OR (x.id = endNode(r).id AND y.id = startNode(r).id) | 1]) AS v";
    set_endpoint_value_hoist_for_tests(Some(false));
    let old_plan = plan_of(&writer, or_of_ends);
    set_endpoint_value_hoist_for_tests(Some(true));
    let new_plan = plan_of(&writer, or_of_ends);
    set_endpoint_value_hoist_for_tests(None);
    assert!(old_plan.matches("NodeById").count() >= 4, "{old_plan}");
    assert_eq!(new_plan.matches("NodeById").count(), 2, "{new_plan}");
    let star = rows(&writer, cases[1]).await;
    let mut columns: Vec<&str> = star[0].bindings.keys().map(String::as_str).collect();
    columns.sort_unstable();
    assert_eq!(columns, vec!["r", "x"]);
    // The comprehension's counts: 1->2 is the start of 1->2->3, 2->3 of
    // nothing, and so on; checked by hand once so the shared plan is pinned.
    let v = value(
        &writer,
        "MATCH (:T {id: 1})-[r:R]->(:T {id: 2}) RETURN size([(x:T)-[:R]->(y:T) \
         WHERE x.id = startNode(r).id AND y.id = endNode(r).id | 1]) AS v",
    )
    .await;
    assert_eq!(v, i(1));
}

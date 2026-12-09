//! A pattern written from a new unlabelled node toward a bound one walks from
//! the bound node.

mod cypher_support;

#[allow(unused_imports)]
use cypher_support::*;

/// A pattern written from a new node toward a bound one (`OPTIONAL MATCH
/// (friend)<-[:HAS_CREATOR]-(post)<-[:CONTAINER_OF]-(forum)` with `forum`
/// bound, in IC5) walks from the bound node instead of crossing every outer
/// row with a scan of the first node's label.
#[tokio::test]
async fn a_pattern_starts_at_its_bound_node() {
    let writer = graph("bound-anchor").await;
    let cases: [(&str, Vec<i64>); 4] = [
        (
            "MATCH (g:T {id: 3}) OPTIONAL MATCH (x)-[:R]->(y)-[:R]->(g) RETURN collect(x.id) AS v",
            vec![1, 1],
        ),
        (
            "MATCH (g:T) WHERE g.id IN [3, 6] WITH g OPTIONAL MATCH (x)-[:R]->()-[:R]->(g) \
             WHERE x.id > 0 RETURN collect(coalesce(x.id, -g.id)) AS v",
            vec![-6, 1, 1],
        ),
        (
            "MATCH (m:T {id: 2}) MATCH (x)-[:R]->(m)-[:R]->(y) RETURN collect(x.id * 10 + y.id) AS v",
            vec![13],
        ),
        (
            "MATCH (m:T) WITH collect(m) AS ms MATCH (g:T {id: 3}) \
             MATCH (x)-[r:R]-(g) WHERE x IN ms RETURN collect(x.id) AS v",
            vec![2, 4, 5],
        ),
    ];
    for (query, want) in cases {
        let v = value(&writer, query).await;
        assert_eq!(ids(&v), want, "{query}");
        let plan = plan_of(&writer, query);
        assert!(
            !plan.contains("NodeScan { label: None"),
            "{query} still scans every node:\n{plan}"
        );
    }
}

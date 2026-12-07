//! A pattern predicate whose two ends are bound outside it (the shape of the
//! LDBC interactive query IC10) carries both ends into its subplan.

mod cypher_support;

#[allow(unused_imports)]
use cypher_support::*;

/// A pattern predicate whose two ends are both bound outside it failed with
/// "Expand back-reference target is not a Node" (the interactive query IC10
/// has this shape).
#[tokio::test]
async fn pattern_predicates_with_both_ends_bound() {
    let writer = graph("both-ends").await;
    let v = value(
        &writer,
        "MATCH (n:T {id: 1}), (f:T) WHERE NOT (f)-[:R]-(n) RETURN collect(f.id) AS v",
    )
    .await;
    assert_eq!(ids(&v), vec![1, 3, 4, 6]);
    let v = value(
        &writer,
        "MATCH (n:T {id: 1}), (f:T) WHERE (f)-[:R]-(n) RETURN collect(f.id) AS v",
    )
    .await;
    assert_eq!(ids(&v), vec![2, 5]);
    let v = value(
        &writer,
        "MATCH (n:T {id: 1})-[:R*2..2]-(f) WHERE NOT f = n AND NOT (f)-[:R]-(n) \
         RETURN collect(DISTINCT f.id) AS v",
    )
    .await;
    assert_eq!(ids(&v), vec![3]);
    // An EXISTS block whose WHERE reads another outer variable.
    let v = value(
        &writer,
        "MATCH (a:T), (b:T {id: 3}) WHERE EXISTS { MATCH (a)-[:R]->(x) WHERE x = b } \
         RETURN collect(a.id) AS v",
    )
    .await;
    assert_eq!(ids(&v), vec![2, 5]);
}

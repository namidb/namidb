//! `WHERE (x.id = $a AND y.id = $b) OR (x.id = $b AND y.id = $a)` implies
//! `x.id IN [$a, $b]`; the implied list is added so a lookup can anchor `x`
//! (the pattern comprehensions of the LDBC interactive query IC14), and the
//! answers are those of the `OR` alone.

mod cypher_support;

#[allow(unused_imports)]
use cypher_support::*;

#[tokio::test]
async fn an_or_of_equalities_adds_the_implied_in_list() {
    let writer = graph("implied-in").await;
    for (query, want) in [
        (
            "MATCH (s:T {id: 2}), (e:T {id: 3}) \
             RETURN size([(x:T)-[:R]->(y:T) WHERE (x.id = s.id AND y.id = e.id) \
             OR (x.id = e.id AND y.id = s.id) | 1]) AS v",
            1,
        ),
        (
            "MATCH (x:T)-[:R]->(y:T) WHERE (x.id = 1 AND y.id = 5) OR (x.id = 3 AND y.id = 4) \
             OR (x.id = 6 AND y.id = 1) RETURN count(*) AS v",
            2,
        ),
        // A disjunct without the equality: nothing is implied, same answer.
        (
            "MATCH (x:T)-[:R]->(y:T) WHERE x.id = 1 OR y.id = 4 RETURN count(*) AS v",
            3,
        ),
        // Nulls: `x.id = null` is never true, so neither is the implied list.
        (
            "MATCH (x:T)-[:R]->(y:T) WHERE (x.id = null AND y.id = 2) OR (x.id = 2 AND y.id = 3) \
             RETURN count(*) AS v",
            1,
        ),
    ] {
        assert_eq!(value(&writer, query).await, i(want), "{query}");
    }
    let plan = plan_of(
        &writer,
        "MATCH (x:T)-[:R]->(y:T) WHERE (x.id = 1 AND y.id = 5) OR (x.id = 3 AND y.id = 4) \
         RETURN count(*) AS v",
    );
    assert!(plan.contains("In {") || plan.contains("In("), "{plan}");
}

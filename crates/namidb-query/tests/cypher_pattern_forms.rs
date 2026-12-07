//! Pattern forms in any expression position: `exists()`, `EXISTS { }`,
//! pattern predicates and pattern comprehensions inside `RETURN` items,
//! `CASE`, list comprehensions and quantifiers, nested in one another; and
//! aggregates inside a list or a comprehension's list.

mod cypher_support;

#[allow(unused_imports)]
use cypher_support::*;

#[tokio::test]
async fn exists_and_pattern_comprehensions_in_any_position() {
    let writer = graph("graph-forms").await;
    let out = rows(
        &writer,
        "MATCH (n:T) RETURN n.id AS id, exists((n)-->()) AS e, \
         size([(n)-->(m) | m.id]) AS d ORDER BY id",
    )
    .await;
    let got: Vec<(RuntimeValue, RuntimeValue)> = out
        .iter()
        .map(|r| (r.bindings["e"].clone(), r.bindings["d"].clone()))
        .collect();
    assert_eq!(
        got,
        vec![
            (b(true), i(2)),
            (b(true), i(1)),
            (b(true), i(1)),
            (b(false), i(0)),
            (b(true), i(1)),
            (b(false), i(0)),
        ]
    );
    // `not((a)-[:R]-(b)) AS isNew` (the shape of IC7), with both ends bound.
    let out = rows(
        &writer,
        "MATCH (n:T), (m:T {id: 3}) RETURN n.id AS id, NOT (n)-[:R]-(m) AS e ORDER BY id",
    )
    .await;
    let got: Vec<RuntimeValue> = out.iter().map(|r| r.bindings["e"].clone()).collect();
    assert_eq!(
        got,
        vec![b(true), b(false), b(true), b(false), b(false), b(true)]
    );
    let v = value(
        &writer,
        "MATCH (n:T) WHERE n.id = 6 OR EXISTS { MATCH (n)-[:R]->(:T {id: 4}) } \
         RETURN collect(n.id) AS v",
    )
    .await;
    assert_eq!(ids(&v), vec![3, 6]);
}

/// A pattern predicate on a comprehension's own variable (the shape of
/// IC10's `[p IN posts WHERE (p)-[:HAS_TAG]->()<-[:HAS_INTEREST]-(person)]`).
#[tokio::test]
async fn pattern_predicates_inside_comprehensions() {
    let writer = graph("comprehensions").await;
    let v = value(
        &writer,
        "MATCH (n:T) WITH collect(n) AS ns MATCH (x:T {id: 3}) \
         RETURN [y IN ns WHERE (y)-->(x) | y.id] AS v",
    )
    .await;
    assert_eq!(ids(&v), vec![2, 5]);
    let v = value(
        &writer,
        "MATCH (n:T) WITH collect(n) AS ns \
         RETURN size([x IN ns WHERE all(y IN ns WHERE NOT (x)-->(y))]) AS v",
    )
    .await;
    assert_eq!(v, i(2));
    let v = value(
        &writer,
        "MATCH (n:T {id: 1}) WITH n, [1, 2] AS ks \
         RETURN [k IN ks | size([(n)-->(m) WHERE m.id > k | m.id])] AS v",
    )
    .await;
    assert_eq!(v, list(vec![i(2), i(1)]));
    // A comprehension variable that shadows an outer one.
    let v = value(
        &writer,
        "MATCH (x:T {id: 1}) MATCH (n:T) WITH x, collect(n) AS ns \
         RETURN size([x IN ns WHERE (x)-->()]) AS v",
    )
    .await;
    assert_eq!(v, i(4));
    // A null list stays null.
    let v = value(
        &writer,
        "MATCH (x:T {id: 1}) WITH x, null AS ns RETURN [y IN ns WHERE (y)-->(x)] AS v",
    )
    .await;
    assert_eq!(v, NULL);
}

#[tokio::test]
async fn aggregates_in_a_comprehension_list() {
    let writer = graph("agg-in-list").await;
    let v = value(
        &writer,
        "MATCH (n:T) RETURN [x IN collect(n.id) WHERE 2 <= x < 5] AS v",
    )
    .await;
    assert_eq!(ids(&v), vec![2, 3, 4]);
    let v = value(&writer, "MATCH (n:T) RETURN {c: count(*)} AS v").await;
    assert_eq!(
        v,
        RuntimeValue::Map(BTreeMap::from([("c".to_string(), i(6))]))
    );
}

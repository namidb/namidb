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

/// A pattern form whose first node is new but which names an outer variable
/// further on, or whose `WHERE` / projection reads one, starts from the
/// outer row; these failed with an internal error ("back-reference target
/// is not a Node", "binding not bound").
#[tokio::test]
async fn pattern_forms_that_start_at_a_new_node_read_the_outer_row() {
    let writer = graph("forms-new-head").await;
    // R: 1->2, 2->3, 3->4, 1->5, 5->3
    let v = value(
        &writer,
        "MATCH (b:T {id: 3}) RETURN [(m)-->(b) | m.id] AS v",
    )
    .await;
    assert_eq!(ids(&v), vec![2, 5]);
    let v = value(
        &writer,
        "MATCH (b:T {id: 3}) RETURN [(m:T)-[:R]->(b) WHERE m.id > 2 | m.id * 10] AS v",
    )
    .await;
    assert_eq!(v, list(vec![i(50)]));
    let out = rows(
        &writer,
        "MATCH (b:T) RETURN b.id AS id, exists((:T)-->(b)) AS e ORDER BY id",
    )
    .await;
    let got: Vec<RuntimeValue> = out.iter().map(|r| r.bindings["e"].clone()).collect();
    assert_eq!(
        got,
        vec![b(false), b(true), b(true), b(true), b(true), b(false)]
    );
    let v = value(
        &writer,
        "MATCH (b:T), (c:T {id: 2}) WHERE b.id = 1 \
         RETURN [(c)-->(x) WHERE x.id > b.id | x.id + b.id] AS v",
    )
    .await;
    assert_eq!(v, list(vec![i(4)]));
    let v = value(
        &writer,
        "MATCH (b:T) WHERE EXISTS { MATCH (m)-->(x) WHERE m.id = b.id } \
         RETURN collect(b.id) AS v",
    )
    .await;
    assert_eq!(ids(&v), vec![1, 2, 3, 5]);
    let v = value(
        &writer,
        "MATCH (b:T) WHERE NOT EXISTS { MATCH (m:T)-[:R]->(b) } RETURN collect(b.id) AS v",
    )
    .await;
    assert_eq!(ids(&v), vec![1, 6]);
}

/// A whole `RETURN` item comprehension whose `WHERE` or projection reads
/// the graph itself was refused ("not supported in this position").
#[tokio::test]
async fn comprehension_items_whose_body_reads_the_graph() {
    let writer = graph("forms-graph-body").await;
    // R: 1->2, 2->3, 3->4, 1->5, 5->3
    for (query, want) in [
        (
            "MATCH (a:T {id: 2}) RETURN [(a)-->(m) WHERE count { (m)-->() } > 0 | m.id] AS v",
            list(vec![i(3)]),
        ),
        (
            "MATCH (a:T {id: 1}) \
             RETURN [(a)-[q]->(m) WHERE endNode(q).id > 2 | startNode(q).id] AS v",
            list(vec![i(1)]),
        ),
        (
            "MATCH (a:T {id: 1}) RETURN [(a)-->(m) WHERE exists((m)-->()) | m.nope] AS v",
            list(vec![NULL, NULL]),
        ),
    ] {
        assert_eq!(value(&writer, query).await, want, "{query}");
    }
    let v = value(
        &writer,
        "MATCH (a:T {id: 1}) RETURN [(a)-->(m) WHERE (m)-->(:T {id: 3}) | m.id] AS v",
    )
    .await;
    assert_eq!(ids(&v), vec![2, 5]);
    let v = value(
        &writer,
        "MATCH (a:T {id: 1}) RETURN [(a)-->(m) | size([(m)-->(x) | x])] AS v",
    )
    .await;
    assert_eq!(v, list(vec![i(1), i(1)]));
}

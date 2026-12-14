//! rQ13-2 (already in 3.7.0): a correlated writing CALL subquery whose body
//! MATCHes, filters, projects or RETURNs before or after it writes failed
//! with "operator `…` is not allowed in a FOREACH body". The body now runs
//! once per outer row through the general write executor, seeded with that
//! row, and its reads see the statement's own earlier writes. Each case runs
//! with the plan as lowered and as optimized (the server optimizes).

use std::sync::Arc;

use namidb_core::id::NamespaceId;
use namidb_query::{
    execute, execute_write, lower, optimize, parse, Params, Row, RuntimeValue, StatsCatalog,
    WriteOutcome,
};
use namidb_storage::{NamespacePaths, WriterSession};
use object_store::memory::InMemory;

async fn setup(name: &str) -> WriterSession {
    let mut w = WriterSession::open(
        Arc::new(InMemory::new()),
        NamespacePaths::new("tenants", NamespaceId::new(name).unwrap()),
    )
    .await
    .unwrap();
    let p = lower(
        &parse("UNWIND [1, 2] AS i CREATE (:P {i: i}) CREATE (:L {name: 'L' + toString(i)})")
            .unwrap(),
    )
    .unwrap();
    execute_write(&p, &mut w, &Params::new()).await.unwrap();
    w
}

async fn run(w: &mut WriterSession, q: &str, optimized: bool) -> WriteOutcome {
    let mut p = lower(&parse(q).unwrap()).unwrap_or_else(|e| panic!("{q}: {e:?}"));
    if optimized {
        p = optimize(p, &StatsCatalog::empty());
    }
    execute_write(&p, w, &Params::new())
        .await
        .unwrap_or_else(|e| panic!("{q} (optimized: {optimized}): {e}"))
}

async fn read(w: &WriterSession, q: &str) -> Vec<Row> {
    let p = optimize(lower(&parse(q).unwrap()).unwrap(), &StatsCatalog::empty());
    execute(&p, &w.snapshot(), &Params::new()).await.unwrap()
}

fn int(r: &Row, k: &str) -> i64 {
    match r.get(k) {
        Some(RuntimeValue::Integer(i)) => *i,
        other => panic!("{k}: {other:?}"),
    }
}

async fn sorted_ints(w: &WriterSession, q: &str) -> Vec<i64> {
    let mut v: Vec<i64> = read(w, q).await.iter().map(|r| int(r, "v")).collect();
    v.sort();
    v
}

#[tokio::test]
async fn a_body_that_matches_before_it_writes_runs_per_outer_row() {
    for optimized in [false, true] {
        for (k, q) in [
            "UNWIND [1, 2] AS x CALL { WITH x MATCH (p:P {i: x}) CREATE (:IT {i: p.i * 10}) }",
            "UNWIND [1, 2] AS x CALL (x) { MATCH (p:P {i: x}) CREATE (:IT {i: p.i * 10}) }",
            "UNWIND [1, 2] AS x CALL (x) { MATCH (p:P) WHERE p.i = x CREATE (:IT {i: p.i * 10}) }",
            "UNWIND [1, 2] AS x CALL (*) { MATCH (p:P) WHERE p.i = x CREATE (:IT {i: p.i * 10}) }",
            "UNWIND [1, 2] AS x CALL (x) { MATCH (p:P) WHERE p.i >= x WITH p ORDER BY p.i \
             LIMIT 1 CREATE (:IT {i: p.i * 10}) }",
        ]
        .iter()
        .enumerate()
        {
            let mut w = setup(&format!("rq132-m{k}-{optimized}")).await;
            let o = run(&mut w, q, optimized).await;
            assert_eq!(o.nodes_created, 2, "{q}");
            assert_eq!(
                sorted_ints(&w, "MATCH (n:IT) RETURN n.i AS v").await,
                vec![10, 20],
                "{q}"
            );
        }
    }
}

#[tokio::test]
async fn a_body_that_returns_merges_its_rows_into_the_outer_row() {
    for optimized in [false, true] {
        for (k, q) in [
            "MATCH (l:L) CALL (l) { CREATE (m:SW {n: l.name}) RETURN m } RETURN count(m) AS c",
            "MATCH (l:L) CALL (l) { MERGE (m:SW {n: l.name}) RETURN m } RETURN count(m) AS c",
            "MATCH (l:L) CALL (*) { CREATE (m:SW {n: l.name}) RETURN m } RETURN count(m) AS c",
            "MATCH (l:L) CALL { WITH l CREATE (m:SW {n: l.name}) RETURN m } RETURN count(m) AS c",
        ]
        .iter()
        .enumerate()
        {
            let mut w = setup(&format!("rq132-r{k}-{optimized}")).await;
            let o = run(&mut w, q, optimized).await;
            assert_eq!(o.nodes_created, 2, "{q}");
            assert_eq!(o.rows.len(), 1, "{q}");
            assert_eq!(int(&o.rows[0], "c"), 2, "{q}");
        }
        // Body rows multiply the outer row; each keeps its outer values.
        let mut w = setup(&format!("rq132-mul-{optimized}")).await;
        let o = run(
            &mut w,
            "MATCH (l:L) CALL (l) { UNWIND [1, 2, 3] AS k CREATE (m:SW {n: l.name, k: k}) \
             RETURN m.k AS k } RETURN l.name AS name, k ORDER BY name, k",
            optimized,
        )
        .await;
        assert_eq!(o.nodes_created, 6);
        let got: Vec<(String, i64)> = o
            .rows
            .iter()
            .map(|r| {
                let RuntimeValue::String(n) = r.get("name").unwrap() else {
                    panic!("{r:?}")
                };
                (n.clone(), int(r, "k"))
            })
            .collect();
        let want: Vec<(String, i64)> = ["L1", "L2"]
            .iter()
            .flat_map(|n| (1..=3).map(move |k| (n.to_string(), k)))
            .collect();
        assert_eq!(got, want);
    }
}

#[tokio::test]
async fn a_body_reads_the_writes_of_earlier_outer_rows() {
    for optimized in [false, true] {
        let mut w = setup(&format!("rq132-ryow-{optimized}")).await;
        // The second and third row see the node the first created.
        let o = run(
            &mut w,
            "UNWIND [7, 7, 7] AS x CALL (x) { OPTIONAL MATCH (c:C {k: x}) WITH c, x \
             WHERE c IS NULL CREATE (:C {k: x}) }",
            optimized,
        )
        .await;
        assert_eq!(o.nodes_created, 1, "optimized: {optimized}");
        // A count read inside the body sees every earlier row's write.
        let o = run(
            &mut w,
            "UNWIND [1, 2, 3] AS x CALL (x) { MATCH (c:C) WITH x, count(c) AS n \
             CREATE (:D {x: x, seen: n}) }",
            optimized,
        )
        .await;
        assert_eq!(o.nodes_created, 3);
        assert_eq!(
            sorted_ints(&w, "MATCH (d:D) RETURN d.seen AS v").await,
            vec![1, 1, 1]
        );
        // OPTIONAL: grouping by `x` over no rows gives no row, so a plain
        // MATCH would create nothing on the first row (nor after it).
        let o = run(
            &mut w,
            "UNWIND [1, 2, 3] AS x CALL (x) { OPTIONAL MATCH (e:E) WITH x, count(e) AS n \
             CREATE (:E {seen: n}) }",
            optimized,
        )
        .await;
        assert_eq!(o.nodes_created, 3);
        assert_eq!(
            sorted_ints(&w, "MATCH (e:E) RETURN e.seen AS v").await,
            vec![0, 1, 2]
        );
    }
}

#[tokio::test]
async fn a_failing_body_fails_the_statement() {
    let mut w = setup("rq132-fail").await;
    let p = lower(
        &parse(
            "UNWIND [1, 0] AS x CALL (x) { MATCH (p:P {i: 1}) CREATE (:F {v: p.i / x}) \
             RETURN 1 AS one } RETURN count(*) AS c",
        )
        .unwrap(),
    )
    .unwrap();
    let r = execute_write(&p, &mut w, &Params::new()).await;
    assert!(r.is_err(), "{r:?}");
}

#[tokio::test]
async fn an_updating_only_body_still_works() {
    for optimized in [false, true] {
        let mut w = setup(&format!("rq132-unit-{optimized}")).await;
        let o = run(
            &mut w,
            "UNWIND [1, 2] AS x MATCH (p:P {i: x}) CALL (p) { CREATE (:IT {i: p.i}) }",
            optimized,
        )
        .await;
        assert_eq!(o.nodes_created, 2);
    }
}

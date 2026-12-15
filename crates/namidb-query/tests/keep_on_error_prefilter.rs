//! rQ46-2: the optimizer's tolerant filter copy is a call the evaluator
//! recognises by name (`__keep_on_error`). Written by a user it turned any
//! error into `true` (`RETURN __keep_on_error(1 / 0)` answered `true`); 3.7.0
//! had no such function. User text naming it is now refused, quoted or not,
//! in any case, while the optimizer's own copies keep working.

use std::sync::Arc;

use namidb_core::id::NamespaceId;
use namidb_query::{execute, execute_write, lower, optimize, parse, Params, StatsCatalog};
use namidb_storage::{NamespacePaths, WriterSession};
use object_store::memory::InMemory;

#[test]
fn user_text_cannot_call_the_tolerant_wrapper() {
    for q in [
        "RETURN __keep_on_error(1 / 0) AS x",
        "RETURN __KEEP_ON_ERROR(1 / 0) AS x",
        "RETURN `__keep_on_error`(1 / 0) AS x",
        "MATCH (n) WHERE __keep_on_error(1 / 0 > 1) RETURN n",
        "MATCH (n) WHERE `__keep_on_error`(n.x / 0 > 1) RETURN n",
        "UNWIND [1] AS x WITH x WHERE __keep_on_error(x / 0 = 1) RETURN x",
    ] {
        let err = parse(q).expect_err(q);
        let text = format!("{err:?}");
        assert!(
            text.contains("__keep_on_error") || text.contains("__KEEP_ON_ERROR"),
            "{q}: {text}"
        );
    }
}

#[tokio::test]
async fn the_optimizers_copy_still_drops_rows_and_keeps_errors() {
    let mut w = WriterSession::open(
        Arc::new(InMemory::new()),
        NamespacePaths::new("tenants", NamespaceId::new("rq46-koe").unwrap()),
    )
    .await
    .unwrap();
    let plan =
        lower(&parse("UNWIND range(0, 9) AS i CREATE (:P {i: i, d: i % 3})").unwrap()).unwrap();
    execute_write(&plan, &mut w, &Params::new()).await.unwrap();
    let run = |q: &'static str| {
        let snap = w.snapshot();
        async move {
            let before = namidb_query::optimize::pushdown::tolerant_copies_planned();
            let plan = optimize(lower(&parse(q).unwrap()).unwrap(), &StatsCatalog::empty());
            let planned = namidb_query::optimize::pushdown::tolerant_copies_planned() > before;
            (execute(&plan, &snap, &Params::new()).await, planned)
        }
    };
    // A filter on a computed alias: the copy is placed and the answer holds.
    let (rows, planned) =
        run("MATCH (p:P) WITH p, p.i * 2 AS t WHERE t > 10 RETURN p.i AS i").await;
    assert!(planned, "the tolerant copy is planned");
    let mut got: Vec<String> = rows
        .unwrap()
        .iter()
        .map(|r| format!("{:?}", r.get("i")))
        .collect();
    got.sort();
    assert_eq!(got.len(), 4, "{got:?}");
    // An error in the filter still surfaces (the original stays above).
    let (rows, _) = run("MATCH (p:P) WITH p, 10 / p.d AS t WHERE t > 1 RETURN p.i AS i").await;
    assert!(rows.is_err(), "{rows:?}");
}

/// A filter on an alias computed from an `UNWIND` element gets no copy: the
/// copy would stop right above the `UNWIND`, filter no operator's input and
/// evaluate the conjunct twice per row (about 20% slower than 3.7.0 on
/// `UNWIND range(...) AS i WITH i * 2 + 1 AS x WHERE x % 3 = 0`), when the
/// projection computes nothing but what the filter reads. When it computes
/// other values too, or over a scan, the copy is still placed, and all
/// answer as before.
#[tokio::test]
async fn no_copy_stops_right_above_an_unwind() {
    let mut w = WriterSession::open(
        Arc::new(InMemory::new()),
        NamespacePaths::new("tenants", NamespaceId::new("rq46-unwind").unwrap()),
    )
    .await
    .unwrap();
    let plan =
        lower(&parse("UNWIND range(0, 9) AS i CREATE (:P {i: i, d: i % 3})").unwrap()).unwrap();
    execute_write(&plan, &mut w, &Params::new()).await.unwrap();
    let explain = |q: &str| {
        let plan = optimize(lower(&parse(q).unwrap()).unwrap(), &StatsCatalog::empty());
        namidb_query::plan::explain::explain(&plan)
    };
    let count = |q: &'static str| {
        let snap = w.snapshot();
        async move {
            let plan = optimize(lower(&parse(q).unwrap()).unwrap(), &StatsCatalog::empty());
            let rows = execute(&plan, &snap, &Params::new()).await.unwrap();
            format!("{:?}", rows[0].get("n"))
        }
    };
    for q in [
        "UNWIND range(1, 1000) AS i WITH i * 2 + 1 AS x WHERE x % 3 = 0 RETURN count(*) AS n",
        "UNWIND range(1, 1000) AS i WITH i, i * 2 + 1 AS x WHERE x % 3 = 0 AND i > 0 \
         RETURN count(*) AS n",
    ] {
        let text = explain(q);
        assert!(!text.contains("prefilter"), "{q}\n{text}");
        assert_eq!(count(q).await, "Some(Integer(334))", "{q}");
    }
    // The projection also computes a value the filter does not read: the
    // copy spares computing it on the rows it drops, so it is placed.
    let wider = "UNWIND range(1, 1000) AS i WITH i % 10 AS x, [i, toString(i)] AS l \
                 WHERE x = 0 RETURN count(l) AS n";
    let text = explain(wider);
    assert!(text.contains("prefilter"), "{text}");
    assert_eq!(count(wider).await, "Some(Integer(100))");
    let scan = "MATCH (p:P) WITH p, p.i * 2 AS t WHERE t > 10 RETURN count(*) AS n";
    let text = explain(scan);
    assert!(text.contains("prefilter"), "{text}");
    assert_eq!(count(scan).await, "Some(Integer(4))");
}

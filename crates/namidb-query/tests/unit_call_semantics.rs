//! rQ13-2 (second pass) and the "CREATE after a writing CALL" finding
//! (already in 3.7.0): openCypher semantics of a writing CALL subquery.
//!
//! - A unit subquery (no RETURN) runs once per outer row and keeps that row
//!   exactly once and unchanged, whether its body yields 0, 1 or many rows;
//!   none of the body's variables reach the outer row.
//! - A subquery with RETURN emits one row per body row, merging only the
//!   RETURN columns.
//! - An updating clause right after a writing CALL runs once per row the
//!   CALL yields (3.7.0 silently dropped a trailing CREATE / MERGE: the
//!   body's anonymous element leaked into the outer row under the same
//!   internal name as the trailing CREATE's, which then saw it bound).
//!
//! Every case runs with the plan as lowered and as optimized, in the
//! CALL (x), importing-WITH and CALL (*) forms where they apply. Data:
//! :P {i: 1}, :P {i: 2}, :L {name: 'L1'}, :L {name: 'L2'}.

use std::sync::Arc;

use namidb_core::id::NamespaceId;
use namidb_query::cost::StatsCatalog;
use namidb_query::{
    execute, execute_write, lower, optimize, parse, Params, Row, RuntimeValue, WriteOutcome,
};
use namidb_storage::{NamespacePaths, WriterSession};
use object_store::memory::InMemory;

async fn store(name: &str) -> WriterSession {
    WriterSession::open(
        Arc::new(InMemory::new()),
        NamespacePaths::new("tenants", NamespaceId::new(name).unwrap()),
    )
    .await
    .unwrap()
}

async fn w_run(w: &mut WriterSession, q: &str, optimized: bool) -> Result<WriteOutcome, String> {
    let mut p = lower(&parse(q).map_err(|e| format!("parse {e:?}"))?)
        .map_err(|e| format!("lower {e:?}"))?;
    if optimized {
        p = optimize(p, &StatsCatalog::empty());
    }
    execute_write(&p, w, &Params::new())
        .await
        .map_err(|e| format!("{e}"))
}

async fn count(w: &WriterSession, q: &str) -> i64 {
    let snap = w.snapshot();
    let catalog = StatsCatalog::from_manifest(&snap.manifest().manifest);
    let p = optimize(lower(&parse(q).unwrap()).unwrap(), &catalog);
    let rows = execute(&p, &snap, &Params::new()).await.unwrap();
    ints(&rows, "c")[0]
}

fn ints(rows: &[Row], k: &str) -> Vec<i64> {
    rows.iter()
        .map(|r| match r.get(k) {
            Some(RuntimeValue::Integer(i)) => *i,
            other => panic!("{k}: {other:?} in {r:?}"),
        })
        .collect()
}

fn strs(rows: &[Row], k: &str) -> Vec<String> {
    let mut v: Vec<String> = rows
        .iter()
        .map(|r| match r.get(k) {
            Some(RuntimeValue::String(s)) => s.clone(),
            Some(v) if v.is_null() => "<null>".to_string(),
            other => format!("{other:?}"),
        })
        .collect();
    v.sort();
    v
}

async fn setup(name: &str) -> WriterSession {
    let mut w = store(name).await;
    w_run(
        &mut w,
        "UNWIND [1, 2] AS i CREATE (:P {i: i}) CREATE (:L {name: 'L' + toString(i)})",
        false,
    )
    .await
    .unwrap();
    w
}

/// The three correlated forms of one body that imports `x`.
fn forms(body: &str) -> [String; 3] {
    [
        format!("CALL (x) {{ {body} }}"),
        format!("CALL {{ WITH x {body} }}"),
        format!("CALL (*) {{ {body} }}"),
    ]
}

/// The three correlated forms of one body that imports `l`.
fn forms_l(body: &str) -> [String; 3] {
    [
        format!("CALL (l) {{ {body} }}"),
        format!("CALL {{ WITH l {body} }}"),
        format!("CALL (*) {{ {body} }}"),
    ]
}

#[tokio::test]
async fn a_unit_body_keeps_each_outer_row_once() {
    let mut bad = Vec::new();
    let cases: &[(&str, &str, u64, i64)] = &[
        // x = 3 matches no P: the body yields no row, the outer row stays.
        (
            "UNWIND [1, 2, 3] AS x",
            "MATCH (p:P {i: x}) CREATE (:IT {i: p.i})",
            2,
            3,
        ),
        // The body yields two rows for the one outer row: it stays once.
        (
            "UNWIND [1] AS x",
            "MATCH (p:P) CREATE (:IT {i: p.i, x: x})",
            2,
            1,
        ),
        // UNWIND inside the body: three writes per outer row, row kept once.
        (
            "UNWIND [1, 2] AS x",
            "UNWIND [1, 2, 3] AS k CREATE (:IT {k: k, x: x})",
            6,
            2,
        ),
        // Updating-only body (the FOREACH route): one row per outer row.
        ("UNWIND [1, 2, 3] AS x", "CREATE (:IT {x: x})", 3, 3),
        // MERGE that matches two existing nodes yields two body rows.
        ("UNWIND [1, 2] AS x", "MERGE (p:P) SET p.seen = x", 0, 2),
    ];
    for optimized in [false, true] {
        for (k, (head, body, want_created, want_c)) in cases.iter().enumerate() {
            for (f, call) in forms(body).iter().enumerate() {
                let q = format!("{head} {call} RETURN count(*) AS c");
                let mut w = setup(&format!("u-{k}-{f}-{optimized}")).await;
                let got = w_run(&mut w, &q, optimized)
                    .await
                    .map(|o| (o.nodes_created, ints(&o.rows, "c")));
                if got != Ok((*want_created, vec![*want_c])) {
                    bad.push(format!(
                        "{q} opt={optimized}: {got:?}, want ({want_created}, [{want_c}])"
                    ));
                }
            }
        }
    }
    assert!(
        bad.is_empty(),
        "unit CALL cardinality wrong:\n{}",
        bad.join("\n")
    );
}

#[tokio::test]
async fn a_unit_body_with_no_preceding_clause_answers_one_row() {
    let mut bad = Vec::new();
    for optimized in [false, true] {
        for (q, want_created) in [
            (
                "CALL { UNWIND [1, 2, 3] AS k CREATE (:IT {k: k}) } RETURN count(*) AS c",
                3u64,
            ),
            (
                "CALL { MATCH (p:P) CREATE (:IT {i: p.i}) } RETURN count(*) AS c",
                2,
            ),
            ("CALL { CREATE (:IT) } RETURN count(*) AS c", 1),
        ] {
            let mut w = setup(&format!("u0-{want_created}-{optimized}")).await;
            let got = w_run(&mut w, q, optimized)
                .await
                .map(|o| (o.nodes_created, ints(&o.rows, "c")));
            if got != Ok((want_created, vec![1])) {
                bad.push(format!("{q} opt={optimized}: {got:?}"));
            }
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

/// openCypher runs a CALL subquery for each incoming row, imported
/// variables or not: an uncorrelated writing body writes once per row.
#[tokio::test]
async fn an_uncorrelated_writing_body_runs_for_each_outer_row() {
    let mut bad = Vec::new();
    for optimized in [false, true] {
        for (q, want_created, want_c, want_it) in [
            (
                "UNWIND [1, 2, 3] AS x CALL { CREATE (:IT) } RETURN count(*) AS c",
                3u64,
                3i64,
                3i64,
            ),
            (
                "UNWIND [1, 2, 3] AS x CALL { MATCH (p:P) CREATE (:IT {i: p.i}) } \
                 RETURN count(*) AS c",
                6,
                3,
                6,
            ),
            (
                "UNWIND [1, 2, 3] AS x CALL { CREATE (n:IT) RETURN n } RETURN count(*) AS c",
                3,
                3,
                3,
            ),
            (
                "UNWIND [1, 2] AS x CALL { UNWIND [1, 2, 3] AS k CREATE (:IT {k: k}) RETURN k } \
                 RETURN count(*) AS c",
                6,
                6,
                6,
            ),
        ] {
            let mut w = setup(&format!("unc-{want_created}-{want_c}-{optimized}")).await;
            let got = w_run(&mut w, q, optimized)
                .await
                .map(|o| (o.nodes_created, ints(&o.rows, "c")));
            let it = count(&w, "MATCH (n:IT) RETURN count(n) AS c").await;
            if got != Ok((want_created, vec![want_c])) || it != want_it {
                bad.push(format!("{q} opt={optimized}: {got:?}, :IT {it}"));
            }
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

#[tokio::test]
async fn body_variables_do_not_reach_the_outer_row() {
    let mut bad = Vec::new();
    for optimized in [false, true] {
        for body in [
            // `p` inside the body is a new variable, not the outer :L node.
            "MATCH (p:P {i: x}) CREATE (:IT {i: p.i})",
            "MATCH (p:P {i: x}) CREATE (m:IT {i: p.i}) RETURN m",
            // Updating-only body (the FOREACH route) naming an outer variable
            // it did not import.
            "CREATE (p:IT {i: x})",
        ] {
            for (f, call) in forms(body).iter().enumerate() {
                let q = format!("MATCH (p:L) WITH p, 1 AS x {call} RETURN p.name AS n");
                if f == 2 {
                    // CALL (*) imports `p` too: the body's p is the outer one
                    // there, which MATCH / CREATE would rebind (refused).
                    continue;
                }
                let mut w = setup(&format!("leak-{f}-{optimized}")).await;
                let got = w_run(&mut w, &q, optimized)
                    .await
                    .map(|o| strs(&o.rows, "n"));
                let it = count(&w, "MATCH (n:IT) RETURN count(n) AS c").await;
                if got != Ok(vec!["L1".to_string(), "L2".to_string()]) || it != 2 {
                    bad.push(format!("{q} opt={optimized}: {got:?}, :IT {it}"));
                }
            }
        }
        // A leaked binding would steer a later write to the wrong node.
        for (f, call) in forms("MATCH (p:P {i: x}) CREATE (:IT {i: p.i})")
            .iter()
            .enumerate()
            .take(2)
        {
            let mut w = setup(&format!("leak-set-{f}-{optimized}")).await;
            let q = format!("MATCH (p:L) WITH p, 1 AS x {call} SET p.touched = true");
            let r = w_run(&mut w, &q, optimized).await;
            let l = count(
                &w,
                "MATCH (n:L) WHERE n.touched = true RETURN count(n) AS c",
            )
            .await;
            let p = count(
                &w,
                "MATCH (n:P) WHERE n.touched = true RETURN count(n) AS c",
            )
            .await;
            if r.is_err() || l != 2 || p != 0 {
                bad.push(format!("{q} opt={optimized}: {r:?} touched L {l} P {p}"));
            }
        }
    }
    assert!(bad.is_empty(), "body locals leak:\n{}", bad.join("\n"));
}

/// An anonymous element created before the CALL and one created inside the
/// body share an internal name: the body must still create its own.
#[tokio::test]
async fn an_outer_anonymous_element_does_not_bind_the_bodys() {
    let mut bad = Vec::new();
    for optimized in [false, true] {
        for (f, call) in forms("CREATE (:IT {x: x})").iter().enumerate() {
            let q = format!("UNWIND [1, 2] AS x CREATE (:X {{x: x}}) {call} RETURN count(*) AS c");
            let mut w = setup(&format!("anon-{f}-{optimized}")).await;
            let got = w_run(&mut w, &q, optimized)
                .await
                .map(|o| (o.nodes_created, ints(&o.rows, "c")));
            let it = count(&w, "MATCH (n:IT) RETURN count(n) AS c").await;
            if got != Ok((4, vec![2])) || it != 2 {
                bad.push(format!("{q} opt={optimized}: {got:?}, :IT {it}"));
            }
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

#[tokio::test]
async fn a_body_with_return_emits_one_row_per_body_row() {
    let mut bad = Vec::new();
    for optimized in [false, true] {
        for (f, call) in forms("UNWIND [1, 2, 3] AS k CREATE (n:IT {k: k, x: x}) RETURN k")
            .iter()
            .enumerate()
        {
            let q = format!("UNWIND [1, 2] AS x {call} RETURN x, k ORDER BY x, k");
            let mut w = setup(&format!("ret-{f}-{optimized}")).await;
            let got = w_run(&mut w, &q, optimized)
                .await
                .map(|o| (ints(&o.rows, "x"), ints(&o.rows, "k")));
            if got != Ok((vec![1, 1, 1, 2, 2, 2], vec![1, 2, 3, 1, 2, 3])) {
                bad.push(format!("{q} opt={optimized}: {got:?}"));
            }
            // A body-local variable is not a column of the outer row.
            let q = format!("UNWIND [1, 2] AS x {call} RETURN n");
            if lower(&parse(&q).unwrap()).is_ok() {
                bad.push(format!("{q}: the body's `n` must not be visible outside"));
            }
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

/// An updating clause directly after a writing CALL runs once per row the
/// CALL yields (3.7.0 answered success and wrote nothing for CREATE/MERGE).
#[tokio::test]
async fn an_updating_clause_after_a_writing_call_runs_for_each_row() {
    let mut bad = Vec::new();
    for optimized in [false, true] {
        for body in [
            "CREATE (:IT {x: x})",
            "MATCH (p:P) CREATE (:IT {i: p.i})",
            "MATCH (p:P {i: x}) CREATE (:IT {i: p.i})",
        ] {
            for (f, call) in forms(body).iter().enumerate() {
                for (tail, check, want) in [
                    (
                        "CREATE (:After {x: x})",
                        "MATCH (a:After) RETURN count(a) AS c",
                        3,
                    ),
                    (
                        "MERGE (:After {x: x})",
                        "MATCH (a:After) RETURN count(a) AS c",
                        3,
                    ),
                    (
                        "FOREACH (i IN [x] | CREATE (:After {x: i}))",
                        "MATCH (a:After) RETURN count(a) AS c",
                        3,
                    ),
                    (
                        "WITH x CREATE (:After {x: x})",
                        "MATCH (a:After) RETURN count(a) AS c",
                        3,
                    ),
                ] {
                    let q = format!("UNWIND [1, 2, 3] AS x {call} {tail}");
                    let mut w = setup(&format!("after-{f}-{optimized}")).await;
                    let r = w_run(&mut w, &q, optimized).await;
                    let got = count(&w, check).await;
                    if r.is_err() || got != want {
                        bad.push(format!("{q} opt={optimized}: {r:?} -> {got}, want {want}"));
                    }
                }
            }
        }
        // SET, REMOVE and DELETE of an outer node after the CALL.
        for (f, call) in forms_l("CREATE (:IT {n: l.name})").iter().enumerate() {
            for (tail, check, want) in [
                (
                    "SET l.t = 1",
                    "MATCH (l:L) WHERE l.t = 1 RETURN count(l) AS c",
                    2,
                ),
                (
                    "REMOVE l.name",
                    "MATCH (l:L) WHERE l.name IS NULL RETURN count(l) AS c",
                    2,
                ),
                ("DETACH DELETE l", "MATCH (l:L) RETURN count(l) AS c", 0),
                (
                    "CREATE (:After {n: l.name})",
                    "MATCH (a:After) WHERE a.n STARTS WITH 'L' RETURN count(a) AS c",
                    2,
                ),
            ] {
                let q = format!("MATCH (l:L) {call} {tail}");
                let mut w = setup(&format!("after-l-{f}-{optimized}")).await;
                let r = w_run(&mut w, &q, optimized).await;
                let got = count(&w, check).await;
                let it = count(&w, "MATCH (n:IT) RETURN count(n) AS c").await;
                if r.is_err() || got != want || it != 2 {
                    bad.push(format!(
                        "{q} opt={optimized}: {r:?} -> {got}, want {want}, :IT {it}"
                    ));
                }
            }
        }
        // Uncorrelated body.
        let q = "UNWIND [1, 2, 3] AS x CALL { CREATE (:IT) } CREATE (:After {x: x})";
        let mut w = setup(&format!("after-unc-{optimized}")).await;
        let r = w_run(&mut w, q, optimized).await;
        let after = count(&w, "MATCH (a:After) RETURN count(a) AS c").await;
        let it = count(&w, "MATCH (n:IT) RETURN count(n) AS c").await;
        if r.is_err() || after != 3 || it != 3 {
            bad.push(format!(
                "{q} opt={optimized}: {r:?} :After {after} :IT {it}"
            ));
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

/// A unit CALL as the first clause whose body only updates (CREATE, SET,
/// REMOVE, DELETE, FOREACH) followed by an updating clause: the trailing
/// clause runs once. Before the fix such a body was lowered to its bare
/// plan, its bindings stayed on the row (its named variables and the
/// anonymous names its own scope gave its elements), and a following
/// CREATE / MERGE / FOREACH found its name already bound and created
/// nothing while the reply said success. Also in 3.7.0.
#[tokio::test]
async fn a_first_clause_updating_only_unit_call_lets_a_following_update_run() {
    let mut bad = Vec::new();
    for optimized in [false, true] {
        for (k, (q, want_after, want_it)) in [
            ("CALL { CREATE (:IT) } CREATE (:After)", 1i64, 1i64),
            ("CALL { CREATE (:IT {k: 1}) } MERGE (:After {k: 1})", 1, 1),
            ("CALL { CREATE (a:IT) } CREATE (a:After)", 1, 1),
            ("CALL { CREATE (a:IT) } CREATE (b:After)", 1, 1),
            (
                "CALL { CREATE (:IT) } FOREACH (i IN [1, 2] | CREATE (:After {i: i}))",
                2,
                1,
            ),
            (
                "CALL { CREATE (:IT)-[:R]->(:IT) } CREATE (:After)-[:R]->(:After)",
                2,
                2,
            ),
            // a body that reads (already the Apply route before the fix)
            ("CALL { MATCH (p:P) CREATE (:IT) } CREATE (:After)", 1, 2),
        ]
        .into_iter()
        .enumerate()
        {
            let mut w = setup(&format!("u1-{k}-{optimized}")).await;
            let r = w_run(&mut w, q, optimized).await;
            let after = count(&w, "MATCH (a:After) RETURN count(a) AS c").await;
            let it = count(&w, "MATCH (n:IT) RETURN count(n) AS c").await;
            if r.is_err() || after != want_after || it != want_it {
                bad.push(format!(
                    "{q} opt={optimized}: {:?} :After {after} (want {want_after}) :IT {it} (want {want_it})",
                    r.map(|o| o.nodes_created)
                ));
            }
        }
    }
    assert!(bad.is_empty(), "\n{}", bad.join("\n"));
}

/// A first-clause unit CALL exposes none of its body's variables.
#[tokio::test]
async fn a_first_clause_unit_call_exposes_no_body_variable() {
    for q in [
        "CALL { CREATE (a:IT) } RETURN a",
        "CALL { CREATE (a:IT) } SET a.x = 1",
    ] {
        let lowered = parse(q)
            .map_err(|e| format!("{e:?}"))
            .and_then(|ast| lower(&ast).map_err(|e| format!("{e:?}")));
        assert!(lowered.is_err(), "{q} lowered: {lowered:?}");
    }
}

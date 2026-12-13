//! xCompat-3 (already in 3.7.0): after an aggregating projection, or a
//! DISTINCT one before SKIP / LIMIT, ORDER BY sees only the projected
//! columns. A key that names a projected expression (`RETURN b.id,
//! count(r) ORDER BY b.id`) failed at run time with "binding `b` not bound";
//! Cypher orders by that column. Each form is compared with the same query
//! written with aliases (which always worked), on the memtable and on a
//! flushed store, with the plan as lowered and as optimized.

use std::sync::Arc;

use namidb_core::id::NamespaceId;
use namidb_core::schema::{EdgeTypeDef, LabelDef, SchemaBuilder};
use namidb_query::{execute, execute_write, lower, optimize, parse, Params, StatsCatalog};
use namidb_storage::{NamespacePaths, WriterSession};
use object_store::memory::InMemory;
use object_store::ObjectStore;

/// Docs 0..=5 (`t` = 'g0' / 'g1' by parity), `a -> b` for a < b of odd sum:
/// in-degrees 1:1, 2:1, 3:2, 4:2, 5:3.
async fn graph(flush: bool) -> WriterSession {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = NamespacePaths::new("tenants", NamespaceId::new("xc3").unwrap());
    let mut w = WriterSession::open(store, paths).await.unwrap();
    for q in [
        "UNWIND range(0, 5) AS i CREATE (:Doc {id: i, t: 'g' + toString(i % 2)})",
        "MATCH (a:Doc), (b:Doc) WHERE a.id < b.id AND (a.id + b.id) % 2 = 1 \
         CREATE (a)-[:CITES]->(b)",
    ] {
        let plan = lower(&parse(q).unwrap()).unwrap();
        execute_write(&plan, &mut w, &Params::new()).await.unwrap();
        w.commit_batch().await.unwrap();
    }
    if flush {
        let schema = SchemaBuilder::new()
            .label(LabelDef {
                name: "Doc".into(),
                properties: vec![],
            })
            .unwrap()
            .edge_type(EdgeTypeDef {
                name: "CITES".into(),
                src_label: "Doc".into(),
                dst_label: "Doc".into(),
                properties: vec![],
            })
            .unwrap()
            .build();
        w.flush(schema).await.unwrap();
    }
    w
}

/// The rows' values, column by column in `columns` order.
async fn run(
    w: &WriterSession,
    q: &str,
    columns: &[&str],
    optimized: bool,
) -> Result<Vec<Vec<String>>, String> {
    let snap = w.snapshot();
    let mut plan = lower(&parse(q).map_err(|e| format!("parse: {e:?}"))?)
        .map_err(|e| format!("lower: {e}"))?;
    if optimized {
        plan = optimize(
            plan,
            &StatsCatalog::from_manifest(&snap.manifest().manifest),
        );
    }
    let rows = execute(&plan, &snap, &Params::new())
        .await
        .map_err(|e| e.to_string())?;
    Ok(rows
        .iter()
        .map(|r| {
            columns
                .iter()
                .map(|c| match r.get(c) {
                    Some(v) => format!("{v:?}"),
                    None => panic!("{q}: no column `{c}` in {r:?}"),
                })
                .collect()
        })
        .collect())
}

const M: &str = "MATCH (b:Doc)<-[r:CITES]-(a:Doc)";

/// (query, its columns, the alias form, its columns).
fn cases() -> Vec<(String, Vec<&'static str>, String, Vec<&'static str>)> {
    vec![
        // The reviewer's form.
        (
            format!("{M} RETURN b.id, count(r) ORDER BY b.id"),
            vec!["b.id", "count(r)"],
            format!("{M} RETURN b.id AS k, count(r) AS c ORDER BY k"),
            vec!["k", "c"],
        ),
        // The item has an alias; DESC.
        (
            format!("{M} RETURN b.id AS bid, count(r) AS c ORDER BY b.id DESC"),
            vec!["bid", "c"],
            format!("{M} RETURN b.id AS bid, count(r) AS c ORDER BY bid DESC"),
            vec!["bid", "c"],
        ),
        // Composite: an aggregate alias, then projected properties.
        (
            format!("{M} RETURN b.t, b.id, count(r) AS c ORDER BY c DESC, b.t, b.id"),
            vec!["b.t", "b.id", "c"],
            format!("{M} RETURN b.t AS t, b.id AS i, count(r) AS c ORDER BY c DESC, t, i"),
            vec!["t", "i", "c"],
        ),
        // The projected aggregate itself, and a key built on a column.
        (
            format!("{M} RETURN b.id, count(r) ORDER BY count(r) DESC, b.id LIMIT 3"),
            vec!["b.id", "count(r)"],
            format!("{M} RETURN b.id AS k, count(r) AS c ORDER BY c DESC, k LIMIT 3"),
            vec!["k", "c"],
        ),
        (
            format!("{M} RETURN b.id AS bid, count(r) AS c ORDER BY -b.id SKIP 1 LIMIT 3"),
            vec!["bid", "c"],
            format!("{M} RETURN b.id AS bid, count(r) AS c ORDER BY -bid SKIP 1 LIMIT 3"),
            vec!["bid", "c"],
        ),
        // DISTINCT before SKIP / LIMIT: the same columns-only row.
        (
            format!("{M} RETURN DISTINCT b.t ORDER BY b.t LIMIT 5"),
            vec!["b.t"],
            format!("{M} RETURN DISTINCT b.t AS t ORDER BY t LIMIT 5"),
            vec!["t"],
        ),
        (
            format!("{M} RETURN DISTINCT b.id AS i ORDER BY b.id DESC SKIP 1 LIMIT 2"),
            vec!["i"],
            format!("{M} RETURN DISTINCT b.id AS i ORDER BY i DESC SKIP 1 LIMIT 2"),
            vec!["i"],
        ),
        // The WITH form.
        (
            format!("{M} WITH b.id AS k, count(r) AS c ORDER BY b.id DESC LIMIT 2 RETURN k, c"),
            vec!["k", "c"],
            format!("{M} WITH b.id AS k, count(r) AS c ORDER BY k DESC LIMIT 2 RETURN k, c"),
            vec!["k", "c"],
        ),
        // Forms that already worked keep working: no aggregate (`b` is
        // still bound), DISTINCT without SKIP / LIMIT.
        (
            "MATCH (b:Doc) RETURN b.id AS i ORDER BY b.t, b.id DESC".into(),
            vec!["i"],
            "MATCH (b:Doc) WITH b, b.id AS i ORDER BY b.t, i DESC RETURN i".into(),
            vec!["i"],
        ),
        (
            format!("{M} RETURN DISTINCT b.t AS t ORDER BY b.t DESC"),
            vec!["t"],
            format!("{M} RETURN DISTINCT b.t AS t ORDER BY t DESC"),
            vec!["t"],
        ),
    ]
}

#[tokio::test]
async fn order_by_a_projected_expression_reads_its_column() {
    for flush in [false, true] {
        let w = graph(flush).await;
        for optimized in [false, true] {
            for (q, cols, reference, ref_cols) in cases() {
                let got = run(&w, &q, &cols, optimized).await;
                let want = run(&w, &reference, &ref_cols, optimized).await;
                assert!(want.is_ok(), "reference {reference}: {want:?}");
                assert!(
                    !want.as_ref().unwrap().is_empty(),
                    "reference {reference} is empty"
                );
                assert_eq!(got, want, "{q} (flush {flush}, optimized {optimized})");
            }
            // The reviewer's form, spelled out.
            let got = run(
                &w,
                &format!("{M} RETURN b.id, count(r) ORDER BY b.id DESC"),
                &["b.id", "count(r)"],
                optimized,
            )
            .await
            .unwrap();
            let want: Vec<Vec<String>> = [(5, 3), (4, 2), (3, 2), (2, 1), (1, 1)]
                .iter()
                .map(|(k, c)| vec![format!("Integer({k})"), format!("Integer({c})")])
                .collect();
            assert_eq!(got, want, "flush {flush}, optimized {optimized}");
        }
    }
}

/// A key that names a variable the aggregation did not keep is still an
/// error, never an order made up from nothing.
#[tokio::test]
async fn order_by_a_variable_the_aggregation_dropped_is_still_refused() {
    let w = graph(false).await;
    for optimized in [false, true] {
        let r = run(
            &w,
            &format!("{M} RETURN b.id, count(r) ORDER BY a.id"),
            &["b.id"],
            optimized,
        )
        .await;
        assert!(r.is_err(), "optimized {optimized}: {r:?}");
    }
}

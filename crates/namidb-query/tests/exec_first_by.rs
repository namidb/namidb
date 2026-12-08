//! 3.7: `ORDER BY ... WITH g, head(collect(x))` folds as a per-group
//! arg-min (`optimize::first_by`).
//!
//! Every check is differential: the same statement planned with the rewrite
//! switched off (the sort followed by the collected list) is the oracle, on a
//! store with a flushed batch and an unflushed batch on top, with ties on the
//! sort keys, null sort keys, null collected values and groups whose values
//! are all null. The rows must be equal in order, and the plan must (or must
//! not) carry the rewrite.

use std::collections::BTreeMap;
use std::sync::Arc;

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::schema::{DataType, LabelDef, PropertyDef, Schema, SchemaBuilder};
use namidb_core::value::Value as CoreValue;
use namidb_query::optimize::first_by;
use namidb_query::{execute, explain, lower, optimize, parse, Params, StatsCatalog};
use namidb_storage::{EdgeWriteRecord, NamespacePaths, NodeWriteRecord, WriterSession};
use object_store::memory::InMemory;
use object_store::ObjectStore;

const PEOPLE: i64 = 24;
const MESSAGES: i64 = 90;

fn schema() -> Schema {
    let props = |names: &[(&str, DataType)]| {
        names
            .iter()
            .map(|(n, t)| PropertyDef::new(*n, t.clone(), true).unwrap())
            .collect()
    };
    SchemaBuilder::new()
        .label(LabelDef {
            name: "P".into(),
            properties: props(&[("k", DataType::Int64)]),
        })
        .unwrap()
        .label(LabelDef {
            name: "M".into(),
            properties: props(&[
                ("k", DataType::Int64),
                ("d", DataType::Int64),
                ("o", DataType::Utf8),
            ]),
        })
        .unwrap()
        .build()
}

fn props(pairs: Vec<(&str, CoreValue)>) -> BTreeMap<String, CoreValue> {
    pairs.into_iter().map(|(k, v)| (k.to_string(), v)).collect()
}

/// A deterministic pseudo-random stream (xorshift).
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// People `P {k}`, messages `M {k, d, o}` (`d` a coarse date with many ties,
/// `o` null on a third of them), `(:P)-[:C]->(:M)` creators and
/// `(:P)-[:L {t}]->(:M)` likes whose `t` has ties and is sometimes null.
async fn fixture(seed: u64) -> WriterSession {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = NamespacePaths::new("tenants", NamespaceId::new("first-by").unwrap());
    let mut w = WriterSession::open(store, paths).await.unwrap();
    let mut rng = Rng(seed);
    let people: Vec<NodeId> = (0..PEOPLE).map(|_| NodeId::new()).collect();
    let messages: Vec<NodeId> = (0..MESSAGES).map(|_| NodeId::new()).collect();
    for (k, id) in people.iter().enumerate() {
        let rec = NodeWriteRecord {
            properties: props(vec![("k", CoreValue::I64(k as i64))]),
            schema_version: 1,
            ..Default::default()
        };
        w.upsert_node("P", *id, &rec).unwrap();
    }
    for (k, id) in messages.iter().enumerate() {
        let mut p = vec![
            ("k", CoreValue::I64(k as i64)),
            ("d", CoreValue::I64(rng.below(12) as i64)),
        ];
        if rng.below(3) != 0 {
            p.push(("o", CoreValue::Str(format!("o{}", rng.below(40)))));
        }
        let rec = NodeWriteRecord {
            properties: props(p),
            schema_version: 1,
            ..Default::default()
        };
        w.upsert_node("M", *id, &rec).unwrap();
        let creator = people[rng.below(PEOPLE as u64) as usize];
        w.upsert_edge(
            "C",
            creator,
            *id,
            &EdgeWriteRecord {
                properties: BTreeMap::new(),
                schema_version: 1,
            },
        )
        .unwrap();
    }
    w.commit_batch().await.unwrap();
    // Likes, in two batches.
    for batch in 0..2 {
        for _ in 0..160 {
            let p = people[rng.below(PEOPLE as u64) as usize];
            let m = messages[rng.below(MESSAGES as u64) as usize];
            let t = if rng.below(9) == 0 {
                vec![]
            } else {
                vec![("t", CoreValue::I64((rng.below(30) + batch * 5) as i64))]
            };
            w.upsert_edge(
                "L",
                p,
                m,
                &EdgeWriteRecord {
                    properties: props(t),
                    schema_version: 1,
                },
            )
            .unwrap();
        }
        w.commit_batch().await.unwrap();
        if batch == 0 {
            w.flush(schema()).await.unwrap();
        }
    }
    w
}

fn plan(w: &WriterSession, query: &str) -> namidb_query::LogicalPlan {
    let snapshot = w.snapshot();
    let catalog = StatsCatalog::from_manifest(&snapshot.manifest().manifest);
    optimize(lower(&parse(query).unwrap()).unwrap(), &catalog)
}

/// Rows (or the error text) with the rewrite on and off, and whether the
/// plan with the rewrite on carries it.
async fn both(w: &WriterSession, query: &str) -> (String, String, bool) {
    let snapshot = w.snapshot();
    let run = |on: bool| {
        first_by::set_enabled_for_tests(Some(on));
        let p = plan(w, query);
        first_by::set_enabled_for_tests(None);
        p
    };
    let on = run(true);
    let off = run(false);
    let rewritten = explain(&on).contains("firstBy(");
    assert!(
        !explain(&off).contains("firstBy("),
        "switch off still rewrites `{query}`"
    );
    let params = Params::new();
    let got = match execute(&on, &snapshot, &params).await {
        Ok(rows) => format!("{rows:?}"),
        Err(e) => format!("error: {e}"),
    };
    let want = match execute(&off, &snapshot, &params).await {
        Ok(rows) => format!("{rows:?}"),
        Err(e) => format!("error: {e}"),
    };
    (got, want, rewritten)
}

/// Statements the rewrite must take.
const REWRITTEN: &[&str] = &[
    // The latest like per liker, with the message carried in a map.
    "MATCH (a:P)-[:C]->(m:M)<-[l:L]-(b:P) \
     WITH b, m, l.t AS t, a ORDER BY t DESC, toInteger(m.k) ASC \
     WITH b, head(collect({msg: m, t: t})) AS last, a \
     RETURN b.k AS b, a.k AS a, last.t AS t, last.msg.k AS mk ORDER BY b, a",
    // Ties on the only key: the earliest input row of the tie wins.
    "MATCH (b:P)-[l:L]->(m:M) WITH b, m ORDER BY m.d \
     WITH b, head(collect(m.k)) AS first RETURN b.k AS b, first ORDER BY b",
    // Null collected values are skipped; all-null groups give null.
    "MATCH (b:P)-[l:L]->(m:M) WITH b, m, l ORDER BY l.t DESC \
     WITH b, head(collect(m.o)) AS o, count(*) AS n RETURN b.k AS b, o, n ORDER BY b",
    // Null sort keys (missing `t`) sort as the sort put them.
    "MATCH (b:P)-[l:L]->(m:M) WITH b, l.t AS t, m ORDER BY t ASC, m.k DESC \
     WITH b, head(collect([t, m.k])) AS x RETURN b.k AS b, x ORDER BY b",
    // DISTINCT inside the collect, and a count(DISTINCT) beside it.
    "MATCH (b:P)-[l:L]->(m:M) WITH b, m ORDER BY m.d DESC, m.k \
     WITH b, head(collect(DISTINCT m.d)) AS d, count(DISTINCT m) AS n \
     RETURN b.k AS b, d, n ORDER BY b",
    // No grouping key.
    "MATCH (m:M) WITH m ORDER BY m.d DESC, m.k DESC RETURN head(collect(m.k)) AS v",
    // No grouping key over no rows.
    "MATCH (m:M) WHERE m.k < 0 WITH m ORDER BY m.d RETURN head(collect(m.k)) AS v",
    // A WHERE between the sort and the grouping.
    "MATCH (b:P)-[l:L]->(m:M) WITH b, m, l.t AS t ORDER BY t DESC WHERE m.k % 3 <> 0 \
     WITH b, head(collect(m.k)) AS k RETURN b.k AS b, k ORDER BY b",
    // An argument that can fail is evaluated for every row: same error.
    "MATCH (b:P)-[l:L]->(m:M) WITH b, m ORDER BY m.d \
     WITH b, head(collect(10 / (m.k - 7))) AS x RETURN b.k AS b, x ORDER BY b",
    // `[0]` reads the first element as head() does.
    "MATCH (b:P)-[l:L]->(m:M) WITH b, m, l ORDER BY l.t DESC, m.k \
     WITH b, collect(m.o)[0] AS o RETURN b.k AS b, o ORDER BY b",
    // Two collected lists, both read through head().
    "MATCH (b:P)-[l:L]->(m:M) WITH b, m, l ORDER BY l.t, m.k DESC \
     WITH b, head(collect(m.k)) AS k, head(collect(l.t)) AS t \
     RETURN b.k AS b, k, t ORDER BY b",
];

/// Statements the rewrite must leave alone (the order matters to them).
const KEPT: &[&str] = &[
    // The whole list is read.
    "MATCH (b:P)-[l:L]->(m:M) WITH b, m ORDER BY m.k \
     WITH b, collect(m.k) AS ks RETURN b.k AS b, ks ORDER BY b",
    // The list is read through head() and whole.
    "MATCH (b:P)-[l:L]->(m:M) WITH b, m ORDER BY m.k \
     WITH b, head(collect(m.k)) AS h, collect(m.k) AS ks RETURN b.k AS b, h, ks ORDER BY b",
    // A LIMIT on the sort removes rows.
    "MATCH (b:P)-[l:L]->(m:M) WITH b, m ORDER BY m.k LIMIT 40 \
     WITH b, head(collect(m.k)) AS h RETURN b.k AS b, h ORDER BY b",
    // An order-sensitive aggregate beside it.
    "MATCH (b:P)-[l:L]->(m:M) WITH b, m ORDER BY m.k \
     WITH b, head(collect(m.k)) AS h, min(m.d) AS d RETURN b.k AS b, h, d ORDER BY b",
    // [1] is not the first element.
    "MATCH (b:P)-[l:L]->(m:M) WITH b, m ORDER BY m.k \
     WITH b, collect(m.k)[1] AS h RETURN b.k AS b, h ORDER BY b",
    // last() is not head().
    "MATCH (b:P)-[l:L]->(m:M) WITH b, m ORDER BY m.k \
     WITH b, last(collect(m.k)) AS h RETURN b.k AS b, h ORDER BY b",
    // A WHERE between the sort and the grouping, under a key that can fail:
    // the sort evaluated it on the rows the WHERE drops too (same error).
    "MATCH (b:P)-[l:L]->(m:M) WITH b, m ORDER BY 10 / (m.k - 7) WHERE m.k <> 7 \
     WITH b, head(collect(m.k)) AS h RETURN b.k AS b, h ORDER BY b",
    "MATCH (m:M) WITH m ORDER BY m.k / 0 WHERE m.k < 0 RETURN head(collect(m.k)) AS v",
];

#[tokio::test]
async fn head_of_sorted_collect_matches_the_sort() {
    for seed in [3u64, 17, 101, 9001] {
        let w = fixture(seed).await;
        for query in REWRITTEN {
            let (got, want, rewritten) = both(&w, query).await;
            assert!(rewritten, "not rewritten: `{query}`");
            assert_eq!(got, want, "seed {seed}: `{query}`");
        }
        for query in KEPT {
            let (got, want, rewritten) = both(&w, query).await;
            assert!(!rewritten, "rewritten: `{query}`");
            assert_eq!(got, want, "seed {seed}: `{query}`");
        }
    }
}

#[tokio::test]
async fn the_sort_is_gone_from_the_plan() {
    let w = fixture(5).await;
    let p = explain(&plan(
        &w,
        "MATCH (b:P)-[l:L]->(m:M) WITH b, m, l.t AS t ORDER BY t DESC \
         WITH b, head(collect(m)) AS last RETURN b.k AS b, last.k AS k",
    ));
    assert!(p.contains("firstBy("), "{p}");
    assert!(!p.contains("TopN"), "{p}");
}

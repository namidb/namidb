//! 3.6 c-call: `CALL <procedure>(...)` after a write clause, and inside
//! `CALL { }` after writes.
//!
//! The procedure must see the statement's own staged writes exactly as a
//! `MATCH` after the write does. Every shape is checked against the same
//! write and the same CALL run as two statements (the write committed
//! first), on a twin store, with and without full-text / vector indexes.
//! The concurrent-write fork records each procedure as a scan read, so a
//! concurrent write over the scanned label conflicts and one elsewhere does
//! not.
#![cfg(all(feature = "text-index", feature = "vector-index"))]

use std::collections::BTreeMap;
use std::sync::Arc;

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::schema::{DataType, LabelDef, PropertyDef, Schema, SchemaBuilder};
use namidb_core::value::Value as CoreValue;
use namidb_query::exec::concurrent::{
    concurrent_ineligibility, run_in_fork, stage_write_prepared, ConcurrentRun, Prepared,
};
use namidb_query::exec::plan_routes::{self, Route};
use namidb_query::{
    execute, execute_write, lower, optimize, parse, LogicalPlan, Params, StatsCatalog,
};
use namidb_storage::manifest::{
    TextIndexDescriptor, VectorIndexDescriptor, VectorMetric, VectorQuantization,
};
use namidb_storage::{
    ConcurrentConflict, EdgeWriteRecord, NamespacePaths, NodeWriteRecord, WriterSession,
};
use object_store::memory::InMemory;

/// `(key, body, embedding)`: distinct term statistics and distinct cosines
/// to `[1, 0, 0]`, so no ranking depends on a node-id tie-break.
const DOCS: [(&str, &str, [f32; 3]); 5] = [
    ("t1", "alpha beta", [1.0, 0.0, 0.0]),
    ("t2", "alpha alpha gamma", [0.9, 0.1, 0.0]),
    ("t3", "beta delta", [0.0, 1.0, 0.0]),
    ("t4", "gamma", [0.1, 0.0, 1.0]),
    ("t5", "alpha delta delta omega", [0.5, 0.5, 0.0]),
];

fn schema() -> Schema {
    SchemaBuilder::new()
        .label(LabelDef {
            name: "Doc".into(),
            properties: vec![
                PropertyDef::new("key", DataType::Utf8, false)
                    .unwrap()
                    .with_unique(true),
                PropertyDef::new("title", DataType::Utf8, true).unwrap(),
                PropertyDef::new("body", DataType::Utf8, true).unwrap(),
            ],
        })
        .unwrap()
        .build()
}

fn doc(key: &str, body: &str, emb: [f32; 3]) -> NodeWriteRecord {
    NodeWriteRecord {
        properties: BTreeMap::from([
            ("key".into(), CoreValue::Str(key.into())),
            ("title".into(), CoreValue::Str(key.into())),
            ("body".into(), CoreValue::Str(body.into())),
            ("emb".into(), CoreValue::Vec(emb.to_vec())),
        ]),
        schema_version: 1,
        ..Default::default()
    }
}

/// Five flushed documents (with a full-text index on `Doc.body` and a
/// vector index on `Doc.emb` when `indexed`), one `LINK` relationship, and
/// one more document committed in the memtable on top.
async fn fixture(name: &str, indexed: bool) -> WriterSession {
    let paths = NamespacePaths::new("tenants", NamespaceId::new(name).unwrap());
    let mut writer = WriterSession::open(Arc::new(InMemory::new()), paths)
        .await
        .unwrap();
    if indexed {
        writer
            .register_text_index(
                TextIndexDescriptor::new("doc_ft".into(), "Doc".into(), vec!["body".into()]),
                false,
            )
            .await
            .unwrap();
        writer
            .register_vector_index(
                VectorIndexDescriptor {
                    name: "doc_emb".into(),
                    label: "Doc".into(),
                    property: "emb".into(),
                    dim: 3,
                    metric: VectorMetric::Cosine,
                    r: 32,
                    l_build: 64,
                    alpha: 1.2,
                    quantization: VectorQuantization::None,
                },
                false,
            )
            .await
            .unwrap();
    }
    let mut ids = Vec::new();
    for (key, body, emb) in DOCS {
        let id = NodeId::new();
        ids.push(id);
        writer.upsert_node("Doc", id, &doc(key, body, emb)).unwrap();
    }
    writer
        .upsert_edge(
            "LINK",
            ids[0],
            ids[1],
            &EdgeWriteRecord {
                properties: BTreeMap::new(),
                schema_version: 1,
            },
        )
        .unwrap();
    writer.commit_batch().await.unwrap();
    writer.flush(schema()).await.unwrap();
    if indexed {
        writer.compact_l0(&schema()).await.unwrap();
    }
    writer
        .upsert_node("Doc", NodeId::new(), &doc("t6", "omega", [0.3, 0.9, 0.1]))
        .unwrap();
    writer.commit_batch().await.unwrap();
    writer
}

fn plan(writer: &WriterSession, text: &str) -> LogicalPlan {
    let snapshot = writer.snapshot();
    let catalog = StatsCatalog::from_manifest(&snapshot.manifest().manifest);
    drop(snapshot);
    let query = parse(text).unwrap_or_else(|e| panic!("parse {text}: {e:?}"));
    let lowered = lower(&query).unwrap_or_else(|e| panic!("lower {text}: {e:?}"));
    optimize(lowered, &catalog)
}

/// Rows as sorted `k=v` strings, order-insensitive.
fn render(rows: &[namidb_query::Row]) -> Vec<String> {
    let mut out: Vec<String> = rows
        .iter()
        .map(|row| {
            row.bindings
                .iter()
                .map(|(k, v)| format!("{k}={v:?}"))
                .collect::<Vec<_>>()
                .join("|")
        })
        .collect();
    out.sort();
    out
}

async fn write(writer: &mut WriterSession, text: &str) -> Vec<String> {
    let plan = plan(writer, text);
    let outcome = execute_write(&plan, writer, &Params::new())
        .await
        .unwrap_or_else(|e| panic!("execute {text}: {e}"));
    render(&outcome.rows)
}

async fn read(writer: &WriterSession, text: &str) -> Vec<String> {
    let plan = plan(writer, text);
    let snapshot = writer.snapshot();
    let rows = execute(&plan, &snapshot, &Params::new())
        .await
        .unwrap_or_else(|e| panic!("execute {text}: {e}"));
    render(&rows)
}

/// `(single statement, write, read)`: the single statement against the
/// write committed first and the read run after it, on twin stores.
async fn differential(name: &str, indexed: bool, single: &str, write_part: &str, read_part: &str) {
    let mut one = fixture(&format!("{name}-one"), indexed).await;
    let mut two = fixture(&format!("{name}-two"), indexed).await;
    let got = write(&mut one, single).await;
    write(&mut two, write_part).await;
    let expected = read(&two, read_part).await;
    assert!(!expected.is_empty(), "{single}: empty oracle");
    assert_eq!(got, expected, "{single}");
    // The committed state is the same too.
    let state = "MATCH (d:Doc) RETURN d.key AS k, d.body AS b";
    assert_eq!(read(&one, state).await, read(&two, state).await, "{single}");
}

const BM25: &str = "search.bm25({label: 'Doc', text_property: 'body', query: 'alpha omega'})";

fn shapes() -> Vec<(String, String, String)> {
    vec![
        // CREATE, then a CALL that must find the created document.
        (
            format!(
                "CREATE (d:Doc {{key: 'n1', title: 'n1', body: 'omega alpha omega'}}) WITH d \
                 CALL {BM25} YIELD node, score RETURN d.title AS src, node.title AS t, score"
            ),
            "CREATE (d:Doc {key: 'n1', title: 'n1', body: 'omega alpha omega'})".into(),
            format!(
                "MATCH (d:Doc {{key: 'n1'}}) CALL {BM25} YIELD node, score \
                 RETURN d.title AS src, node.title AS t, score"
            ),
        ),
        // Arguments read from the created rows, a repeated argument.
        (
            "UNWIND [{k: 'n1', b: 'alpha omega'}, {k: 'n2', b: 'delta omega omega'}, \
                     {k: 'n3', b: 'alpha omega'}] AS r \
             CREATE (d:Doc {key: r.k, title: r.k, body: r.b}) WITH d \
             CALL search.bm25({label: 'Doc', text_property: 'body', query: d.body}) \
             YIELD node, score RETURN d.title AS src, node.title AS t, score"
                .into(),
            "UNWIND [{k: 'n1', b: 'alpha omega'}, {k: 'n2', b: 'delta omega omega'}, \
                     {k: 'n3', b: 'alpha omega'}] AS r \
             CREATE (d:Doc {key: r.k, title: r.k, body: r.b})"
                .into(),
            "MATCH (d:Doc) WHERE d.key IN ['n1', 'n2', 'n3'] \
             CALL search.bm25({label: 'Doc', text_property: 'body', query: d.body}) \
             YIELD node, score RETURN d.title AS src, node.title AS t, score"
                .into(),
        ),
        // SET of a flushed document's text.
        (
            format!(
                "MATCH (d:Doc {{key: 't4'}}) SET d.body = 'omega gamma omega' WITH d \
                 CALL {BM25} YIELD node, score RETURN node.title AS t, score"
            ),
            "MATCH (d:Doc {key: 't4'}) SET d.body = 'omega gamma omega'".into(),
            format!("CALL {BM25} YIELD node, score RETURN node.title AS t, score"),
        ),
        // DELETE: the deleted document is gone and the statistics follow.
        (
            format!(
                "MATCH (d:Doc {{key: 't2'}}) DETACH DELETE d WITH count(*) AS gone \
                 CALL {BM25} YIELD node, score RETURN gone, node.title AS t, score"
            ),
            "MATCH (d:Doc {key: 't2'}) DETACH DELETE d".into(),
            format!("CALL {BM25} YIELD node, score RETURN 1 AS gone, node.title AS t, score"),
        ),
        // REMOVE of the label: the document leaves the searched corpus.
        (
            format!(
                "MATCH (d:Doc {{key: 't1'}}) REMOVE d:Doc WITH count(*) AS n \
                 CALL {BM25} YIELD node, score RETURN n, node.title AS t, score"
            ),
            "MATCH (d:Doc {key: 't1'}) REMOVE d:Doc".into(),
            format!("CALL {BM25} YIELD node, score RETURN 1 AS n, node.title AS t, score"),
        ),
        // CALL inside a correlated CALL { } after the write.
        (
            "CREATE (d:Doc {key: 'n1', title: 'n1', body: 'omega alpha'}) WITH d \
             CALL { WITH d \
                    CALL search.bm25({label: 'Doc', text_property: 'body', query: d.body}) \
                    YIELD node, score RETURN node.title AS t, score } \
             RETURN d.title AS src, t, score"
                .into(),
            "CREATE (d:Doc {key: 'n1', title: 'n1', body: 'omega alpha'})".into(),
            "MATCH (d:Doc {key: 'n1'}) \
             CALL { WITH d \
                    CALL search.bm25({label: 'Doc', text_property: 'body', query: d.body}) \
                    YIELD node, score RETURN node.title AS t, score } \
             RETURN d.title AS src, t, score"
                .into(),
        ),
        // CALL inside an uncorrelated CALL { } after the write.
        (
            format!(
                "CREATE (:Doc {{key: 'n1', title: 'n1', body: 'omega'}}) WITH 1 AS one \
                 CALL {{ CALL {BM25} YIELD node, score RETURN node.title AS t, score }} \
                 RETURN one, t, score"
            ),
            "CREATE (:Doc {key: 'n1', title: 'n1', body: 'omega'})".into(),
            format!("CALL {BM25} YIELD node, score RETURN 1 AS one, node.title AS t, score"),
        ),
        // The write and the CALL both inside one CALL { }.
        (
            format!(
                "CALL {{ CREATE (d:Doc {{key: 'n1', title: 'n1', body: 'omega omega'}}) WITH d \
                 CALL {BM25} YIELD node, score RETURN node.title AS t, score }} RETURN t, score"
            ),
            "CREATE (d:Doc {key: 'n1', title: 'n1', body: 'omega omega'})".into(),
            format!("CALL {BM25} YIELD node, score RETURN node.title AS t, score"),
        ),
        // Vector search over the created embedding.
        (
            "CREATE (d:Doc {key: 'n1', title: 'n1', body: 'x', emb: [0.8, 0.6, 0.0]}) WITH d \
             CALL search.vector({label: 'Doc', property: 'emb', query: [1.0, 0.0, 0.0], k: 20}) \
             YIELD node, score RETURN node.title AS t, score"
                .into(),
            "CREATE (d:Doc {key: 'n1', title: 'n1', body: 'x', emb: [0.8, 0.6, 0.0]})".into(),
            "CALL search.vector({label: 'Doc', property: 'emb', query: [1.0, 0.0, 0.0], k: 20}) \
             YIELD node, score RETURN node.title AS t, score"
                .into(),
        ),
        // Hybrid search over a changed document.
        (
            "MATCH (d:Doc {key: 't3'}) SET d.body = 'omega beta', d.emb = [0.95, 0.2, 0.0] \
             WITH d CALL search.hybrid({label: 'Doc', query_text: 'omega', \
               text_property: 'body', query_vector: [1.0, 0.0, 0.0], vector_property: 'emb', \
               k: 20}) YIELD node, score RETURN node.title AS t, score"
                .into(),
            "MATCH (d:Doc {key: 't3'}) SET d.body = 'omega beta', d.emb = [0.95, 0.2, 0.0]".into(),
            "CALL search.hybrid({label: 'Doc', query_text: 'omega', text_property: 'body', \
               query_vector: [1.0, 0.0, 0.0], vector_property: 'emb', k: 20}) \
             YIELD node, score RETURN node.title AS t, score"
                .into(),
        ),
        // A graph algorithm over a created relationship.
        (
            "MATCH (a:Doc {key: 't3'}), (b:Doc {key: 't4'}) CREATE (a)-[:LINK]->(b) \
             WITH count(*) AS made CALL algo.wcc() YIELD node_id, component \
             WITH made, component, count(*) AS size RETURN made, size"
                .into(),
            "MATCH (a:Doc {key: 't3'}), (b:Doc {key: 't4'}) CREATE (a)-[:LINK]->(b)".into(),
            "CALL algo.wcc() YIELD node_id, component \
             WITH component, count(*) AS size RETURN 1 AS made, size"
                .into(),
        ),
        // 3.6 gatefix2 (FIELD2-1): a relationship type the statement
        // creates for the first time is projected by an unfiltered algorithm.
        (
            "MATCH (a:Doc {key: 't3'}), (b:Doc {key: 't4'}) CREATE (a)-[:FRESH]->(b) \
             WITH count(*) AS made CALL algo.wcc() YIELD node_id, component \
             WITH made, component, count(*) AS size RETURN made, size"
                .into(),
            "MATCH (a:Doc {key: 't3'}), (b:Doc {key: 't4'}) CREATE (a)-[:FRESH]->(b)".into(),
            "CALL algo.wcc() YIELD node_id, component \
             WITH component, count(*) AS size RETURN 1 AS made, size"
                .into(),
        ),
        // ... and over created nodes and relationships.
        (
            "CREATE (:Doc {key: 'n1', title: 'n1'})-[:LINK]->(:Doc {key: 'n2', title: 'n2'}) \
             WITH 1 AS one CALL algo.degree({edge_types: ['LINK']}) YIELD node_id, degree \
             WITH degree, count(*) AS c RETURN degree, c"
                .into(),
            "CREATE (:Doc {key: 'n1', title: 'n1'})-[:LINK]->(:Doc {key: 'n2', title: 'n2'})"
                .into(),
            "CALL algo.degree({edge_types: ['LINK']}) YIELD node_id, degree \
             WITH degree, count(*) AS c RETURN degree, c"
                .into(),
        ),
    ]
}

#[tokio::test]
async fn a_call_after_a_write_reads_the_statement_s_own_writes() {
    let before = namidb_query::exec::procedure_writes::counters();
    for (i, (single, write_part, read_part)) in shapes().iter().enumerate() {
        differential(
            &format!("ccall-flat-{i}"),
            false,
            single,
            write_part,
            read_part,
        )
        .await;
    }
    let after = namidb_query::exec::procedure_writes::counters();
    assert!(after.after_write >= before.after_write + shapes().len() as u64);
}

#[tokio::test]
async fn indexed_searches_merge_the_staged_rows() {
    let before = namidb_storage::route_telemetry::snapshot();
    for (i, (single, write_part, read_part)) in shapes().iter().enumerate() {
        differential(
            &format!("ccall-idx-{i}"),
            true,
            single,
            write_part,
            read_part,
        )
        .await;
    }
    // The full-text index served reads with unflushed documents merged in.
    let after = namidb_storage::route_telemetry::snapshot();
    assert!(after.text_fresh_merged > before.text_fresh_merged);
    // The index route of search.vector (by index name) too.
    differential(
        "ccall-idx-vindex",
        true,
        "CREATE (d:Doc {key: 'n1', title: 'n1', body: 'x', emb: [0.8, 0.6, 0.0]}) WITH d \
         CALL search.vector({index: 'doc_emb', query: [1.0, 0.0, 0.0], k: 20}) \
         YIELD node, score RETURN node.title AS t, score",
        "CREATE (d:Doc {key: 'n1', title: 'n1', body: 'x', emb: [0.8, 0.6, 0.0]})",
        "CALL search.vector({index: 'doc_emb', query: [1.0, 0.0, 0.0], k: 20}) \
         YIELD node, score RETURN node.title AS t, score",
    )
    .await;
}

#[tokio::test]
async fn the_created_document_is_found() {
    let mut writer = fixture("ccall-found", false).await;
    let rows = write(
        &mut writer,
        "CREATE (d:Doc {key: 'n1', title: 'n1', body: 'zeta'}) WITH d \
         CALL search.bm25({label: 'Doc', text_property: 'body', query: 'zeta'}) \
         YIELD node, score RETURN node.title AS t",
    )
    .await;
    assert_eq!(rows, vec!["t=String(\"n1\")".to_string()]);
}

#[test]
fn schema_procedures_do_not_follow_a_write() {
    let query =
        parse("CREATE (:Doc {key: 'n1'}) WITH 1 AS one CALL db.labels() YIELD label RETURN label")
            .unwrap();
    let err = lower(&query).unwrap_err();
    assert!(err.to_string().contains("own statement"), "{err}");
}

#[test]
fn the_switch_refuses_a_call_after_a_write_again() {
    let query = parse(
        "CREATE (d:Doc {key: 'n1'}) WITH d \
         CALL search.bm25({label: 'Doc', text_property: 'body', query: 'x'}) YIELD node \
         RETURN node",
    )
    .unwrap();
    assert!(lower(&query).is_ok());
    plan_routes::set_for_tests(Some(&[Route::CallAfterWrite]));
    let err = lower(&query).unwrap_err();
    // A CALL after a read clause is unaffected.
    let read_only = parse(
        "MATCH (d:Doc) CALL search.bm25({label: 'Doc', text_property: 'body', query: d.body}) \
         YIELD node RETURN node",
    )
    .unwrap();
    let still = lower(&read_only).is_ok();
    plan_routes::set_for_tests(None);
    assert!(err.to_string().contains("first clause"), "{err}");
    assert!(still);
}

// ─── Concurrent-write forks ─────────────────────────────────────────────

async fn on_fork(writer: &WriterSession, text: &str) -> (LogicalPlan, Prepared) {
    let plan = plan(writer, text);
    assert_eq!(concurrent_ineligibility(&plan), None, "{text}: {plan:?}");
    let fork = writer.fork_for_concurrent_write().unwrap();
    match run_in_fork(&plan, fork, &Params::new(), None).await {
        ConcurrentRun::Ready { outcome, set } => (plan, Prepared { outcome, set }),
        ConcurrentRun::Fallback { reason } => panic!("{text}: fell back ({reason})"),
        ConcurrentRun::Failed { error, .. } => panic!("{text}: failed ({error})"),
    }
}

async fn apply(
    writer: &mut WriterSession,
    plan: &LogicalPlan,
    prepared: Prepared,
) -> Result<namidb_query::WriteOutcome, ConcurrentConflict> {
    writer.validate_concurrent_write_set(&prepared.set)?;
    let outcome = stage_write_prepared(Some(prepared), plan, writer, &Params::new(), None)
        .await
        .map_err(|(e, _)| e)
        .unwrap();
    writer.commit_batch().await.unwrap();
    Ok(outcome)
}

const FORK_SEARCH: &str = "CREATE (:Doc {key: 'n1', title: 'n1', body: 'omega'}) WITH 1 AS one \
     CALL search.bm25({label: 'Doc', text_property: 'body', query: 'omega'}) \
     YIELD node, score RETURN node.title AS t, score";

const FORK_ALGO: &str = "MATCH (a:Doc {key: 't3'}) CREATE (a)-[:LINK]->(:Doc {key: 'n1'}) \
     WITH 1 AS one CALL algo.wcc({edge_types: ['LINK']}) YIELD node_id, component \
     WITH component, count(*) AS size RETURN size";

#[tokio::test]
async fn procedure_statements_are_eligible_for_forks() {
    let writer = fixture("ccall-eligible", false).await;
    for text in [
        FORK_SEARCH,
        FORK_ALGO,
        "CALL search.bm25({label: 'Doc', text_property: 'body', query: 'omega'}) \
         YIELD node SET node.seen = true",
        "CREATE (d:Doc {key: 'n1', body: 'omega'}) WITH d \
         CALL { WITH d CALL search.bm25({label: 'Doc', text_property: 'body', query: d.body}) \
                YIELD node RETURN node.title AS t } RETURN t",
    ] {
        assert_eq!(
            concurrent_ineligibility(&plan(&writer, text)),
            None,
            "{text}"
        );
    }
    // Schema introspection and other reads inside the subquery stay
    // pessimistic.
    for text in [
        "CREATE (d:Doc {key: 'n1'}) WITH d CALL { MATCH (x:Doc) RETURN x.key AS k } RETURN k",
        "CREATE (d:Doc {key: 'n1'}) WITH d \
         CALL { WITH d CALL db.labels() YIELD label RETURN label } RETURN label",
    ] {
        assert!(
            concurrent_ineligibility(&plan(&writer, text)).is_some(),
            "{text}"
        );
    }
    plan_routes::set_for_tests(Some(&[Route::ConcurrentProcedures]));
    let off = concurrent_ineligibility(&plan(&writer, FORK_SEARCH));
    plan_routes::set_for_tests(None);
    assert!(off.is_some());
}

/// The fork's answer and committed state equal the pessimistic run's.
#[tokio::test]
async fn a_fork_runs_the_statement_like_the_writer() {
    for (i, text) in [FORK_SEARCH, FORK_ALGO].into_iter().enumerate() {
        let mut forked = fixture(&format!("ccall-forkeq-a{i}"), false).await;
        let mut direct = fixture(&format!("ccall-forkeq-b{i}"), false).await;
        let before = namidb_query::exec::procedure_writes::counters();
        let (plan, prepared) = on_fork(&forked, text).await;
        let outcome = apply(&mut forked, &plan, prepared).await.unwrap();
        assert!(namidb_query::exec::procedure_writes::counters().fork_reads > before.fork_reads);
        let expected = write(&mut direct, text).await;
        assert_eq!(render(&outcome.rows), expected, "{text}");
        let state = "MATCH (d:Doc) RETURN d.key AS k, d.body AS b";
        assert_eq!(read(&forked, state).await, read(&direct, state).await);
    }
}

/// Whether `concurrent`, committed on the writer while a fork of `text` is
/// in flight, invalidates the fork.
async fn conflicts(name: &str, text: &str, concurrent: &str) -> bool {
    let mut writer = fixture(name, false).await;
    let (_, prepared) = on_fork(&writer, text).await;
    write(&mut writer, concurrent).await;
    match writer.validate_concurrent_write_set(&prepared.set) {
        Ok(()) => false,
        Err(conflict) => {
            assert_eq!(conflict, ConcurrentConflict::Key, "{concurrent}");
            true
        }
    }
}

#[tokio::test]
async fn a_search_conflicts_with_writes_to_its_label_only() {
    for (i, (concurrent, expected)) in [
        (
            "CREATE (:Doc {key: 'c1', title: 'c1', body: 'omega'})",
            true,
        ),
        ("MATCH (d:Doc {key: 't3'}) SET d.body = 'omega'", true),
        ("MATCH (d:Doc {key: 't3'}) DETACH DELETE d", true),
        ("MATCH (d:Doc {key: 't3'}) REMOVE d:Doc", true),
        ("CREATE (:Other {x: 1})", false),
        (
            "MATCH (a:Doc {key: 't1'}), (b:Doc {key: 't2'}) CREATE (a)-[:OTHER]->(b)",
            false,
        ),
    ]
    .into_iter()
    .enumerate()
    {
        assert_eq!(
            conflicts(&format!("ccall-sconf-{i}"), FORK_SEARCH, concurrent).await,
            expected,
            "{concurrent}"
        );
    }
}

#[tokio::test]
async fn an_algorithm_conflicts_with_its_projection_only() {
    for (i, (concurrent, expected)) in [
        (
            "MATCH (a:Doc {key: 't1'}), (b:Doc {key: 't4'}) CREATE (a)-[:LINK]->(b)",
            true,
        ),
        // No label projection: every node is read.
        ("CREATE (:Other {x: 1})", true),
        (
            "MATCH (a:Doc {key: 't1'}), (b:Doc {key: 't2'}) CREATE (a)-[:OTHER]->(b)",
            false,
        ),
    ]
    .into_iter()
    .enumerate()
    {
        assert_eq!(
            conflicts(&format!("ccall-aconf-{i}"), FORK_ALGO, concurrent).await,
            expected,
            "{concurrent}"
        );
    }
}

/// A fork's `REMOVE n:L` reaches the forks still in flight through its
/// write set (its staged row no longer shows the label), and the retry
/// sees the serial state.
#[tokio::test]
async fn a_label_removed_by_another_fork_conflicts() {
    let mut writer = fixture("ccall-fork-remove", false).await;
    let (search_plan, search) = on_fork(&writer, FORK_SEARCH).await;
    let (remove_plan, remove) = on_fork(&writer, "MATCH (d:Doc {key: 't5'}) REMOVE d:Doc").await;
    apply(&mut writer, &remove_plan, remove).await.unwrap();
    assert_eq!(
        apply(&mut writer, &search_plan, search).await.unwrap_err(),
        ConcurrentConflict::Key
    );
    let (search_plan, search) = on_fork(&writer, FORK_SEARCH).await;
    let outcome = apply(&mut writer, &search_plan, search).await.unwrap();
    let titles = render(&outcome.rows);
    assert!(
        titles.iter().any(|row| row.contains("\"n1\"")),
        "{titles:?}"
    );
    assert!(
        titles.iter().all(|row| !row.contains("\"t5\"")),
        "{titles:?}"
    );
}

#[tokio::test]
async fn the_switch_keeps_procedures_off_forks() {
    let writer = fixture("ccall-fork-switch", false).await;
    let plan = plan(&writer, FORK_SEARCH);
    plan_routes::set_for_tests(Some(&[Route::ConcurrentProcedures]));
    let fork = writer.fork_for_concurrent_write().unwrap();
    let run = run_in_fork(&plan, fork, &Params::new(), None).await;
    plan_routes::set_for_tests(None);
    match run {
        ConcurrentRun::Fallback { reason } => assert_eq!(reason, "procedure"),
        _ => panic!("expected a fallback"),
    }
}

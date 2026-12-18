//! The newest analysis of unflushed full-text documents a writer holds for
//! reads whose own chain of analyses has none (3.8): what it keeps alive is
//! charged and released, and a read pinned to a memtable reached by a commit
//! that did not record its text changes carries its own chain's analysis
//! over that commit's rows, not the writer's newest one over every row a
//! later flush released.
//!
//! Every answer is also compared with the exact flat scan of the same corpus
//! (a twin namespace without the index), ids and score bits. Its own test
//! binary: the fresh-document bound is lowered for the process
//! (`NAMIDB_SEARCH_FRESH_TEXT_MAX_DOCS`) and the tests read process-wide
//! counters and the shared analyses' byte gauge.
#![cfg(feature = "text-index")]

use std::collections::BTreeMap;
use std::sync::Arc;

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::schema::{DataType, LabelDef, PropertyDef, Schema, SchemaBuilder};
use namidb_core::value::Value as CoreValue;
use namidb_query::{execute, lower, optimize, parse, Params, RuntimeValue, StatsCatalog};
use namidb_storage::manifest::TextIndexDescriptor;
use namidb_storage::{NamespacePaths, NodeWriteRecord, Snapshot, WriterSession};
use object_store::memory::InMemory;
use object_store::ObjectStore;

const LABEL: &str = "Doc";
const INDEX: &str = "doc_ft";
const FRESH_BOUND: usize = 40;

/// The tests compare process-wide read counters before and after: one at a
/// time, so a plain `cargo test` run (one process, several threads) does not
/// count the other test's reads.
static ONE_AT_A_TIME: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

fn lower_the_fresh_bound() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        std::env::set_var("NAMIDB_SEARCH_FRESH_TEXT_MAX_DOCS", FRESH_BOUND.to_string());
    });
    assert_eq!(
        namidb_storage::search_freshness::fresh_text_max_docs(),
        FRESH_BOUND,
        "the bound must be read after it is lowered"
    );
}

fn schema() -> Schema {
    SchemaBuilder::new()
        .label(LabelDef {
            name: LABEL.into(),
            properties: vec![
                PropertyDef::new("title", DataType::Utf8, true).unwrap(),
                PropertyDef::new("body", DataType::Utf8, true).unwrap(),
                PropertyDef::new("n", DataType::Int64, true).unwrap(),
            ],
        })
        .unwrap()
        .build()
}

/// Deterministic draws.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 33
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    fn word(&mut self) -> String {
        const TOPICAL: [&str; 6] = ["graph", "storage", "engine", "search", "index", "vector"];
        let pick = self.below(70);
        match pick {
            0..=5 => TOPICAL[pick].to_string(),
            6..=9 => format!("zq1{}", self.below(30)),
            _ => format!("w{}", pick - 10),
        }
    }

    fn text(&mut self, words: usize) -> String {
        (0..words)
            .map(|_| self.word())
            .collect::<Vec<_>>()
            .join(" ")
    }
}

#[derive(Clone, Debug)]
struct Doc {
    label: &'static str,
    title: String,
    body: Option<String>,
    n: i64,
}

impl Doc {
    fn record(&self) -> NodeWriteRecord {
        let mut properties = BTreeMap::new();
        properties.insert("title".into(), CoreValue::Str(self.title.clone()));
        if let Some(body) = &self.body {
            properties.insert("body".into(), CoreValue::Str(body.clone()));
        }
        properties.insert("n".into(), CoreValue::I64(self.n));
        NodeWriteRecord {
            properties,
            schema_version: 1,
            ..Default::default()
        }
    }
}

/// The logical corpus, written to the indexed namespace and replayed into
/// the flat oracle.
struct Model {
    docs: BTreeMap<NodeId, Doc>,
    rng: Rng,
    oracles: usize,
    /// Ids written since the last flush (the memtable's node rows).
    unflushed: std::collections::BTreeSet<NodeId>,
}

impl Model {
    fn write(&mut self, writer: &mut WriterSession, id: NodeId, doc: Doc) {
        writer.upsert_node(doc.label, id, &doc.record()).unwrap();
        self.docs.insert(id, doc);
        self.unflushed.insert(id);
    }

    fn delete(&mut self, writer: &mut WriterSession, id: NodeId) {
        let doc = self.docs.remove(&id).expect("deleting a known doc");
        writer.tombstone_node(doc.label, id).unwrap();
        self.unflushed.insert(id);
    }

    fn new_doc(&mut self, ordinal: usize) -> Doc {
        let body = match ordinal % 5 {
            0 => format!("graph engine {}", self.rng.text(10)),
            1 => format!("fresh joins the corpus {}", self.rng.text(6)),
            2 => format!("{} search index {}", self.rng.text(4), self.rng.text(4)),
            _ => self.rng.text(14),
        };
        Doc {
            label: LABEL,
            title: self.rng.text(3),
            body: Some(body),
            n: ordinal as i64,
        }
    }

    /// A random id of the corpus carrying `label`.
    fn pick(&mut self, label: &str) -> Option<NodeId> {
        let ids = self
            .docs
            .iter()
            .filter(|(_, doc)| doc.label == label)
            .map(|(id, _)| *id)
            .collect::<Vec<_>>();
        (!ids.is_empty()).then(|| ids[self.rng.below(ids.len())])
    }

    async fn oracle(&mut self) -> WriterSession {
        self.oracles += 1;
        let name = format!("carried-oracle-{}", self.oracles);
        let mut writer = WriterSession::open(store(), paths(&name)).await.unwrap();
        for (id, doc) in &self.docs {
            writer.upsert_node(doc.label, *id, &doc.record()).unwrap();
        }
        writer.commit_batch().await.unwrap();
        writer
    }
}

fn store() -> Arc<dyn ObjectStore> {
    Arc::new(InMemory::new())
}

fn paths(name: &str) -> NamespacePaths {
    NamespacePaths::new("tenants", NamespaceId::new(name).unwrap())
}

fn text_index() -> TextIndexDescriptor {
    TextIndexDescriptor::new(
        INDEX.into(),
        LABEL.into(),
        vec!["title".into(), "body".into()],
    )
}

/// Plain terms, quoted phrases, prefixes and mixes of them.
const QUERIES: [&str; 12] = [
    "graph",
    "graph storage engine",
    "search index",
    "w1 w2 w3",
    "fresh joins",
    "\"graph engine\"",
    "\"search index\" w1",
    "\"joins the corpus\"",
    "zq1*",
    "zq*",
    "w4*",
    "\"graph engine\" zq1*",
];

async fn run(snapshot: &Snapshot<'_>, cypher: &str, params: &Params) -> Vec<namidb_query::Row> {
    let query = parse(cypher).unwrap_or_else(|error| panic!("parse {cypher}: {error:?}"));
    let plan = optimize(lower(&query).unwrap(), &StatsCatalog::empty());
    execute(&plan, snapshot, params)
        .await
        .unwrap_or_else(|error| panic!("execute {cypher}: {error}"))
}

fn hits(rows: &[namidb_query::Row]) -> Vec<(NodeId, u64)> {
    rows.iter()
        .map(|row| {
            let id = match row.get("node") {
                Some(RuntimeValue::Node(node)) => node.id,
                other => panic!("node: {other:?}"),
            };
            let score = match row.get("score") {
                Some(RuntimeValue::Float(score)) => score.to_bits(),
                other => panic!("score: {other:?}"),
            };
            (id, score)
        })
        .collect()
}

fn bm25(query: &str, k: Option<usize>) -> (String, Params) {
    let mut params = Params::new();
    params.insert("q".into(), RuntimeValue::String(query.into()));
    let k = k.map_or(String::new(), |k| format!(", k: {k}"));
    (
        format!(
            "CALL search.bm25({{label: '{LABEL}', text_properties: ['title', 'body'], \
             query: $q{k}}}) YIELD node, score RETURN node, score"
        ),
        params,
    )
}

/// Every query and k, as the flat oracle answers them.
async fn answers(oracle: &Snapshot<'_>) -> Vec<Vec<(NodeId, u64)>> {
    let mut out = Vec::new();
    for query in QUERIES {
        for k in [Some(1), Some(10), None] {
            let (cypher, params) = bm25(query, k);
            out.push(hits(&run(oracle, &cypher, &params).await));
        }
    }
    out
}

/// `indexed` answers every query and k exactly as `expected` (the flat
/// oracle's answers), and the index serves every query.
async fn assert_exact(indexed: &Snapshot<'_>, expected: &[Vec<(NodeId, u64)>], context: &str) {
    let mut expected = expected.iter();
    for query in QUERIES {
        for k in [Some(1), Some(10), None] {
            let (cypher, params) = bm25(query, k);
            assert_eq!(
                &hits(&run(indexed, &cypher, &params).await),
                expected.next().unwrap(),
                "{context}: {query:?} k={k:?}"
            );
        }
        let parsed = namidb_storage::text::parse_query(query);
        assert!(
            indexed
                .text_search(INDEX, LABEL, &parsed, Some(10))
                .await
                .unwrap()
                .is_some(),
            "{context}: {query:?} fell back to the exact scan"
        );
    }
}

/// One commit's worth of every kind of write, drawn at random.
fn mutate(writer: &mut WriterSession, model: &mut Model, ordinal: usize) {
    let inserts = 3 + model.rng.below(8);
    for offset in 0..inserts {
        let doc = model.new_doc(ordinal * 100 + offset);
        model.write(writer, NodeId::new(), doc);
    }
    // Rewrites of indexed text (flushed documents and unflushed ones alike).
    for _ in 0..3 {
        if let Some(id) = model.pick(LABEL) {
            let mut doc = model.docs[&id].clone();
            doc.body = Some(match model.rng.below(3) {
                0 => format!("graph engine rewritten {}", model.rng.text(5)),
                1 => format!("search index {}", model.rng.text(7)),
                _ => model.rng.text(9),
            });
            model.write(writer, id, doc);
        }
    }
    // Deletes.
    for _ in 0..2 {
        if let Some(id) = model.pick(LABEL) {
            model.delete(writer, id);
        }
    }
    // A change that leaves the indexed text alone.
    if let Some(id) = model.pick(LABEL) {
        let mut doc = model.docs[&id].clone();
        doc.n += 1_000;
        model.write(writer, id, doc);
    }
    // An indexed property removed.
    if let Some(id) = model.pick(LABEL) {
        let mut doc = model.docs[&id].clone();
        doc.body = None;
        model.write(writer, id, doc);
    }
    // Relabels, both ways.
    if ordinal.is_multiple_of(2) {
        if let Some(id) = model.pick(LABEL) {
            let mut doc = model.docs[&id].clone();
            doc.label = "Other";
            model.write(writer, id, doc);
        }
    } else if let Some(id) = model.pick("Other") {
        let mut doc = model.docs[&id].clone();
        doc.label = LABEL;
        doc.body = Some(format!("graph engine back {}", model.rng.text(4)));
        model.write(writer, id, doc);
    }
}

async fn indexed(name: &str, model: &mut Model) -> WriterSession {
    let mut writer = WriterSession::open(store(), paths(name)).await.unwrap();
    writer
        .register_text_index(text_index(), false)
        .await
        .unwrap();
    for ordinal in 0..200 {
        let doc = model.new_doc(ordinal);
        model.write(&mut writer, NodeId::new(), doc);
    }
    writer.commit_batch().await.unwrap();
    writer.flush(schema()).await.unwrap();
    writer.compact_l0(&schema()).await.unwrap();
    model.unflushed.clear();
    writer
}

/// Analyses built from a whole memtable, carried ones, and reads that took
/// the exact scan past the bound since `before`.
fn counted(before: &namidb_storage::route_telemetry::RouteTelemetrySnapshot) -> (u64, u64, u64) {
    let after = namidb_storage::route_telemetry::snapshot();
    (
        after.text_fresh_analysis_full - before.text_fresh_analysis_full,
        after.text_fresh_analysis_carried - before.text_fresh_analysis_carried,
        after.text_fresh_overflow - before.text_fresh_overflow,
    )
}

/// Commit `commits` random batches.
async fn commit_some(writer: &mut WriterSession, model: &mut Model, from: usize, commits: usize) {
    for ordinal in from..from + commits {
        mutate(writer, model, ordinal);
        writer.commit_batch().await.unwrap();
    }
}

/// The flat oracle's answers for the model as it is now.
async fn expected_now(model: &mut Model) -> Vec<Vec<(NodeId, u64)>> {
    let oracle = model.oracle().await;
    answers(&oracle.snapshot()).await
}

/// A background flush cut now, built while more batches commit, and
/// installed: the rows committed meanwhile stay unflushed.
async fn background_flush_with_commits(
    writer: &mut WriterSession,
    model: &mut Model,
    from: usize,
    commits: usize,
) {
    let flush = writer.begin_background_flush().await.unwrap().unwrap();
    let flushed = model.unflushed.clone();
    let built = flush.build().await.unwrap();
    // Rows written while the flush is built: the memtable keeps them.
    let before = model.unflushed.clone();
    commit_some(writer, model, from, commits).await;
    let written: std::collections::BTreeSet<NodeId> =
        model.unflushed.difference(&before).copied().collect();
    match writer.install_background_flush(built).await.unwrap() {
        namidb_storage::BackgroundFlushInstall::Installed(_) => {}
        namidb_storage::BackgroundFlushInstall::Superseded => panic!("flush superseded"),
    }
    // Ids written again after the cut stay; the rest are flushed.
    let rewritten = model
        .unflushed
        .iter()
        .filter(|id| flushed.contains(id) && written.contains(id))
        .copied()
        .collect::<Vec<_>>();
    model.unflushed = written;
    model.unflushed.extend(rewritten);
}

/// Rows the carried analyses were carried over since `before`.
fn carried_rows(before: &namidb_storage::route_telemetry::RouteTelemetrySnapshot) -> u64 {
    namidb_storage::route_telemetry::snapshot().text_fresh_carried_rows
        - before.text_fresh_carried_rows
}

fn model(seed: u64) -> Model {
    Model {
        docs: BTreeMap::new(),
        rng: Rng(seed),
        oracles: 0,
        unflushed: Default::default(),
    }
}

/// A background flush that leaves many rows unflushed keeps the newest
/// analysis for the next read, and with it the memtable it was built over,
/// flushed rows included: those rows are charged to the analyses' byte
/// gauge while it is held. A memory-pressure pass then drops the held
/// analysis even though a pinned snapshot still shares the holder, and the
/// gauge returns to zero.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_held_analysis_charges_flushed_rows_and_pressure_drops_it() {
    let _one = ONE_AT_A_TIME.lock().await;
    lower_the_fresh_bound();
    let mut model = model(31);
    let mut writer = indexed("holder-charge", &mut model).await;
    commit_some(&mut writer, &mut model, 0, 6).await;
    // A snapshot pinned now (never read) shares the writer's holder.
    let pinned = writer.owned_snapshot();
    commit_some(&mut writer, &mut model, 10, 2).await;
    let expected = expected_now(&mut model).await;
    assert_exact(&writer.snapshot(), &expected, "before the flush").await;
    let held = namidb_storage::search_freshness::fresh_text_shared_bytes();
    assert!(held > 0, "an analysis is held");
    background_flush_with_commits(&mut writer, &mut model, 20, 4).await;
    assert!(
        model.unflushed.len() > FRESH_BOUND / 2,
        "{} rows left unflushed",
        model.unflushed.len()
    );
    let after_flush = namidb_storage::search_freshness::fresh_text_shared_bytes();
    assert!(
        after_flush > held,
        "the flushed rows the held analysis keeps alive are charged ({after_flush} <= {held})"
    );
    // Memory pressure: the held analysis goes, the pinned snapshot's cell
    // shares the holder but no longer keeps it alive.
    namidb_storage::clear_shared_caches();
    assert_eq!(
        namidb_storage::search_freshness::fresh_text_shared_bytes(),
        0,
        "a memory-pressure pass drops the analysis the holder kept"
    );
    // Reads stay exact afterwards (the next one builds its analysis again).
    let expected = expected_now(&mut model).await;
    assert_exact(&writer.snapshot(), &expected, "after the pressure pass").await;
    drop(pinned);
    writer.flush(schema()).await.unwrap();
    model.unflushed.clear();
    let expected = expected_now(&mut model).await;
    assert_exact(&writer.snapshot(), &expected, "flushed").await;
    assert_eq!(
        namidb_storage::search_freshness::fresh_text_shared_bytes(),
        0,
        "nothing held after the flush"
    );
}

/// A full-text index redefined: the analysis held for the old definition
/// does not outlive it for a snapshot pinned before.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_text_index_reset_drops_the_held_analysis() {
    let _one = ONE_AT_A_TIME.lock().await;
    lower_the_fresh_bound();
    let mut model = model(37);
    let mut writer = indexed("holder-ddl", &mut model).await;
    commit_some(&mut writer, &mut model, 0, 6).await;
    let pinned = writer.owned_snapshot();
    commit_some(&mut writer, &mut model, 10, 2).await;
    let expected = expected_now(&mut model).await;
    assert_exact(&writer.snapshot(), &expected, "before the reset").await;
    assert!(namidb_storage::search_freshness::fresh_text_shared_bytes() > 0);
    writer.drop_text_index(INDEX, false).await.unwrap();
    assert_eq!(
        namidb_storage::search_freshness::fresh_text_shared_bytes(),
        0,
        "dropping the index drops the analysis the holder kept"
    );
    drop(pinned);
}

/// A read pinned to a memtable that a commit reached without recording its
/// text changes (the commit was prepared on a claimant cell that tracked
/// none, as the cell a background flush installs) carries its own chain's
/// analysis over that commit's rows, even after the writer built a newer
/// analysis past a later flush; it does not carry that newer one back over
/// every row the later flush released.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_commit_that_recorded_no_text_changes_keeps_the_chain() {
    let _one = ONE_AT_A_TIME.lock().await;
    lower_the_fresh_bound();
    let mut model = model(41);
    let mut writer = indexed("links-no-record", &mut model).await;
    let before = namidb_storage::route_telemetry::snapshot();
    commit_some(&mut writer, &mut model, 0, 6).await;
    let expected = expected_now(&mut model).await;
    assert_exact(&writer.snapshot(), &expected, "first analysis").await;
    // A background flush that leaves rows: the cell it installs tracks no
    // text changes, so the commits after it record none.
    background_flush_with_commits(&mut writer, &mut model, 10, 4).await;
    commit_some(&mut writer, &mut model, 20, 4).await;
    let expected = expected_now(&mut model).await;
    assert_exact(&writer.snapshot(), &expected, "after the first flush").await;
    // One commit that records no text changes, then a snapshot pinned on it.
    let rows_before = model.unflushed.len();
    commit_some(&mut writer, &mut model, 30, 1).await;
    let commit_rows = (model.unflushed.len() - rows_before) as u64 + 16;
    let pinned = (writer.owned_snapshot(), expected_now(&mut model).await);
    // More commits, a second background flush and a read of the newest
    // memtable: the writer's newest analysis is now past that flush.
    commit_some(&mut writer, &mut model, 40, 4).await;
    background_flush_with_commits(&mut writer, &mut model, 50, 4).await;
    let expected = expected_now(&mut model).await;
    assert_exact(&writer.snapshot(), &expected, "after the second flush").await;
    let (full, _, overflow) = counted(&before);
    assert_eq!(full, 1, "one analysis of a whole memtable");
    assert_eq!(overflow, 0);
    // The pinned read: carried over the one commit, not back over the
    // second flush's rows.
    let rows = namidb_storage::route_telemetry::snapshot();
    assert_exact(
        &pinned.0.borrow(),
        &pinned.1,
        "pinned on the unrecorded commit",
    )
    .await;
    let carried = carried_rows(&rows);
    assert!(
        carried > 0 && carried <= commit_rows,
        "the pinned read carried {carried} rows (the commit wrote at most {commit_rows})"
    );
    let (full, _, overflow) = counted(&before);
    assert_eq!(full, 1, "still one analysis of a whole memtable");
    assert_eq!(overflow, 0);
}

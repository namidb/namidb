//! Full-text reads while a bulk load commits, across the events that used
//! to break the chain of carried analyses of unflushed documents: a
//! background flush installed between commits (it starts a new claimant
//! cell for the rows that stay unflushed), and reads pinned to a memtable
//! whose cell no later commit carried a link from. Past the fresh-document
//! bound, a read whose own chain has no analysis carries the newest one the
//! writer built over the rows that differ between the two memtables
//! (released rows forgotten), instead of analysing every unflushed document
//! again or taking the exact scan of the whole label.
//!
//! Exactness is the bar: every answer equals the exact flat scan of the same
//! corpus (a twin namespace without the index), ids and score bits, and the
//! index serves every query. Its own test binary: the fresh-document bound
//! is lowered for the process (`NAMIDB_SEARCH_FRESH_TEXT_MAX_DOCS`).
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

/// A bulk load keeps committing past the bound while background flushes
/// install between its commits: the reads after each install carry the
/// analysis built before it (released rows forgotten, the rows written
/// during the flush added) instead of analysing every remaining document
/// again, answers stay exact, pinned snapshots from before an install still
/// answer as of their own commit, and no read takes the exact scan.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn background_flushes_during_a_load_keep_reads_carried() {
    let _one = ONE_AT_A_TIME.lock().await;
    lower_the_fresh_bound();
    let mut model = Model {
        docs: BTreeMap::new(),
        rng: Rng(23),
        oracles: 0,
        unflushed: Default::default(),
    };
    let mut writer = indexed("load-bg-flush", &mut model).await;
    let before = namidb_storage::route_telemetry::snapshot();
    commit_some(&mut writer, &mut model, 0, 5).await;
    assert!(
        model.unflushed.len() > FRESH_BOUND,
        "{}",
        model.unflushed.len()
    );
    let expected = expected_now(&mut model).await;
    assert_exact(&writer.snapshot(), &expected, "before the first flush").await;
    assert_eq!(counted(&before).0, 1, "one analysis of the whole memtable");
    let mut ordinal = 100;
    for round in 0..3usize {
        let pinned = (writer.owned_snapshot(), expected_now(&mut model).await);
        background_flush_with_commits(&mut writer, &mut model, ordinal, 5).await;
        ordinal += 5;
        assert!(
            model.unflushed.len() > FRESH_BOUND / 2,
            "round {round}: {} rows left unflushed",
            model.unflushed.len()
        );
        let expected = expected_now(&mut model).await;
        assert_exact(
            &writer.snapshot(),
            &expected,
            &format!("round {round}: after the install"),
        )
        .await;
        assert_exact(
            &pinned.0.borrow(),
            &pinned.1,
            &format!("round {round}: pinned before the install"),
        )
        .await;
        commit_some(&mut writer, &mut model, ordinal, 2).await;
        ordinal += 2;
        let expected = expected_now(&mut model).await;
        assert_exact(
            &writer.snapshot(),
            &expected,
            &format!("round {round}: commits after the install"),
        )
        .await;
    }
    let (full, carried, overflow) = counted(&before);
    assert_eq!(
        full, 1,
        "a background flush must not send reads to a full analysis ({carried} carried)"
    );
    assert!(carried >= 6, "{carried} carried analyses");
    assert_eq!(overflow, 0, "no read past the bound took the exact scan");
    writer.flush(schema()).await.unwrap();
    model.unflushed.clear();
    let expected = expected_now(&mut model).await;
    assert_exact(&writer.snapshot(), &expected, "flushed").await;
}

/// A read pinned to an older memtable builds its analysis after later
/// commits carried that memtable's cell without a link; a read of the
/// newest memtable then carries that analysis over the rows the two
/// memtables differ in, and a read pinned to a memtable older than the
/// newest analysis (no link of its own, right after a background flush)
/// carries the newer one back over the same kind of difference. Every
/// answer exact, one analysis of a whole memtable in all.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn reads_with_no_chain_carry_the_newest_analysis_both_ways() {
    let _one = ONE_AT_A_TIME.lock().await;
    lower_the_fresh_bound();
    let mut model = Model {
        docs: BTreeMap::new(),
        rng: Rng(29),
        oracles: 0,
        unflushed: Default::default(),
    };
    let mut writer = indexed("load-no-chain", &mut model).await;
    let before = namidb_storage::route_telemetry::snapshot();
    commit_some(&mut writer, &mut model, 0, 5).await;
    let old = (writer.owned_snapshot(), expected_now(&mut model).await);
    commit_some(&mut writer, &mut model, 10, 3).await;
    // The older memtable first: its cell gets the link, the newer ones none.
    assert_exact(&old.0.borrow(), &old.1, "pinned older memtable").await;
    let expected = expected_now(&mut model).await;
    assert_exact(&writer.snapshot(), &expected, "newest memtable").await;
    let (full, carried, overflow) = counted(&before);
    assert_eq!(full, 1, "the newest memtable carried the older analysis");
    assert!(carried >= 1);
    assert_eq!(overflow, 0);

    // Right after a background flush (a new cell, no link), pin a snapshot
    // nobody reads yet; a newer memtable is read first.
    background_flush_with_commits(&mut writer, &mut model, 20, 5).await;
    let after_flush = (writer.owned_snapshot(), expected_now(&mut model).await);
    commit_some(&mut writer, &mut model, 30, 3).await;
    let expected = expected_now(&mut model).await;
    assert_exact(&writer.snapshot(), &expected, "newest after the flush").await;
    assert_exact(
        &after_flush.0.borrow(),
        &after_flush.1,
        "pinned right after the flush, read after a newer analysis",
    )
    .await;
    assert_exact(&old.0.borrow(), &old.1, "pinned before the flush, again").await;
    let (full, carried, overflow) = counted(&before);
    assert_eq!(full, 1, "{carried} carried");
    assert_eq!(overflow, 0);
}

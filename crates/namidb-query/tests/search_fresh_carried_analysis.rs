//! Full-text reads while writes keep committing: past the fresh-document
//! bound, each committed memtable's analysis of its unflushed documents is
//! carried from the previous memtable's over the ids each commit changed
//! (superseded documents masked, new versions appended), instead of every
//! commit sending reads to a full re-analysis or to the exact scan.
//!
//! Exactness is the bar: after every commit of a long interleaving of
//! inserts, rewrites, deletes, relabels and removed indexed properties,
//! across flushes, plain, phrase and prefix BM25 reads must return the ids
//! and score bits of the exact flat scan of the same corpus (a twin
//! namespace without the index, analysed from scratch by every read), and
//! the index must serve them.
//!
//! The fresh-document bound is lowered for this test binary
//! (`NAMIDB_SEARCH_FRESH_TEXT_MAX_DOCS`), so a few hundred documents take
//! the path a bulk load takes.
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

/// A snapshot kept from an earlier commit and the hits it answered.
type PinnedRead = (Arc<namidb_storage::OwnedSnapshot>, Vec<Vec<(NodeId, u64)>>);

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

/// Many commits, each read after (or, every third one, only after the
/// next), across two flushes: every answer is the flat scan's, the index
/// serves every query, the analyses are carried from commit to commit (one
/// full analysis per memtable at most), and a snapshot pinned before a
/// commit still answers as of its own commit.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn reads_between_many_commits_match_a_from_scratch_scan() {
    let _one = ONE_AT_A_TIME.lock().await;
    lower_the_fresh_bound();
    let mut model = Model {
        docs: BTreeMap::new(),
        rng: Rng(7),
        oracles: 0,
        unflushed: Default::default(),
    };
    let mut writer = indexed("carried-many", &mut model).await;
    let before = namidb_storage::route_telemetry::snapshot();
    let mut checked = 0u64;
    for round in 0..3usize {
        let mut pinned: Option<PinnedRead> = None;
        for commit in 0..12usize {
            mutate(&mut writer, &mut model, round * 1_000 + commit);
            writer.commit_batch().await.unwrap();
            if commit % 3 == 2 {
                // No read: the next read's analysis is carried over two
                // commits.
                continue;
            }
            let oracle = model.oracle().await;
            let expected = answers(&oracle.snapshot()).await;
            let context = format!("round {round} commit {commit}");
            if model.unflushed.len() > FRESH_BOUND {
                checked += 1;
            }
            assert_exact(&writer.snapshot(), &expected, &context).await;
            if let Some((snapshot, expected)) = pinned.take() {
                assert_exact(
                    &snapshot.borrow(),
                    &expected,
                    &format!("{context}: pinned one commit back"),
                )
                .await;
            }
            pinned = Some((writer.owned_snapshot(), expected));
        }
        writer.flush(schema()).await.unwrap();
        model.unflushed.clear();
        let oracle = model.oracle().await;
        let expected = answers(&oracle.snapshot()).await;
        assert_exact(
            &writer.snapshot(),
            &expected,
            &format!("round {round} flushed"),
        )
        .await;
    }
    let after = namidb_storage::route_telemetry::snapshot();
    let full = after.text_fresh_analysis_full - before.text_fresh_analysis_full;
    let carried = after.text_fresh_analysis_carried - before.text_fresh_analysis_carried;
    assert!(checked >= 12, "only {checked} reads past the bound");
    // One full analysis per memtable (three memtables); every other one is
    // carried from the analysis before it.
    assert!(
        full <= 3,
        "{full} full analyses for {checked} reads past the bound"
    );
    assert!(
        carried + full >= checked,
        "{carried} carried + {full} full analyses for {checked} reads past the bound"
    );
    assert_eq!(
        after.text_fresh_overflow, before.text_fresh_overflow,
        "no read past the bound took the exact scan"
    );
}

/// Right after a flush, one statement rewrites the indexed text of more
/// flushed documents than one read merges and another deletes more: the
/// reads stay on the index, exact, instead of each re-reading and
/// re-analysing every shadowed document's persisted version (or, past the
/// bound, taking the exact scan of the whole label).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rewriting_many_flushed_documents_keeps_reads_on_the_index() {
    let _one = ONE_AT_A_TIME.lock().await;
    lower_the_fresh_bound();
    let mut model = Model {
        docs: BTreeMap::new(),
        rng: Rng(19),
        oracles: 0,
        unflushed: Default::default(),
    };
    let mut writer = indexed("carried-rewrites", &mut model).await;
    let ids = model.ids_with(LABEL);
    for id in ids.iter().take(FRESH_BOUND * 4 / 5) {
        let mut doc = model.docs[id].clone();
        doc.body = Some(format!("graph engine rewritten {}", model.rng.text(6)));
        model.write(&mut writer, *id, doc);
    }
    writer.commit_batch().await.unwrap();
    for id in ids.iter().skip(FRESH_BOUND).take(FRESH_BOUND / 2) {
        model.delete(&mut writer, *id);
    }
    writer.commit_batch().await.unwrap();
    let oracle = model.oracle().await;
    let expected = answers(&oracle.snapshot()).await;
    assert_exact(&writer.snapshot(), &expected, "rewritten and deleted").await;
    // More rewrites of documents already rewritten, and of new ones.
    for id in ids.iter().take(FRESH_BOUND / 2) {
        let mut doc = model.docs[id].clone();
        doc.body = Some(format!("search index again {}", model.rng.text(5)));
        model.write(&mut writer, *id, doc);
    }
    writer.commit_batch().await.unwrap();
    let oracle = model.oracle().await;
    let expected = answers(&oracle.snapshot()).await;
    assert_exact(&writer.snapshot(), &expected, "rewritten again").await;
    writer.flush(schema()).await.unwrap();
    assert_exact(&writer.snapshot(), &expected, "flushed").await;
}

impl Model {
    fn ids_with(&self, label: &str) -> Vec<NodeId> {
        self.docs
            .iter()
            .filter(|(_, doc)| doc.label == label)
            .map(|(id, _)| *id)
            .collect()
    }
}

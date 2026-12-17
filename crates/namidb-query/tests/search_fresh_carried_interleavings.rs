//! Full-text reads past the fresh-document bound while writes keep
//! committing, attacked with interleavings the carried analysis of unflushed
//! documents must get exactly right: one document written and deleted (and
//! deleted and written again) inside one commit, rewritten flushed documents
//! restored to the text the index holds, an indexed property turned into a
//! number and back, two indexes on one label, a commit that fails and one
//! that is discarded, snapshots pinned at many commits and read out of order
//! and concurrently, a flush and a search compaction between reads of the
//! same memtable, and a background flush that lands while commits continue.
//!
//! Every read must return the ids and score bits of the exact flat scan of
//! the same corpus (a twin namespace without the index).
#![cfg(feature = "text-index")]

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use futures::stream::BoxStream;
use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::schema::{DataType, LabelDef, PropertyDef, Schema, SchemaBuilder};
use namidb_core::value::Value as CoreValue;
use namidb_query::{execute, lower, optimize, parse, Params, RuntimeValue, StatsCatalog};
use namidb_storage::manifest::TextIndexDescriptor;
use namidb_storage::{
    BackgroundFlushInstall, NamespacePaths, NodeWriteRecord, OwnedSnapshot, Snapshot, WriterSession,
};
use object_store::memory::InMemory;
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    PutMultipartOptions, PutOptions, PutPayload, PutResult,
};

const LABEL: &str = "Doc";
const INDEX: &str = "doc_ft";
const BODY_INDEX: &str = "doc_body_ft";
const FRESH_BOUND: usize = 40;

static ONE_AT_A_TIME: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

fn lower_the_fresh_bound() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        std::env::set_var("NAMIDB_SEARCH_FRESH_TEXT_MAX_DOCS", FRESH_BOUND.to_string());
    });
    assert_eq!(
        namidb_storage::search_freshness::fresh_text_max_docs(),
        FRESH_BOUND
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

#[derive(Clone, Debug, PartialEq)]
enum Body {
    Text(String),
    Number(i64),
    Absent,
}

#[derive(Clone, Debug)]
struct Doc {
    label: &'static str,
    title: String,
    body: Body,
    n: i64,
}

impl Doc {
    fn record(&self) -> NodeWriteRecord {
        let mut properties = BTreeMap::new();
        properties.insert("title".into(), CoreValue::Str(self.title.clone()));
        match &self.body {
            Body::Text(body) => {
                properties.insert("body".into(), CoreValue::Str(body.clone()));
            }
            Body::Number(number) => {
                properties.insert("body".into(), CoreValue::I64(*number));
            }
            Body::Absent => {}
        }
        properties.insert("n".into(), CoreValue::I64(self.n));
        NodeWriteRecord {
            properties,
            schema_version: 1,
            ..Default::default()
        }
    }
}

struct Model {
    docs: BTreeMap<NodeId, Doc>,
    /// The documents as of the last flush (what the index holds).
    flushed: BTreeMap<NodeId, Doc>,
    rng: Rng,
    oracles: usize,
    name: String,
}

impl Model {
    fn new(seed: u64, name: &str) -> Self {
        Self {
            docs: BTreeMap::new(),
            flushed: BTreeMap::new(),
            rng: Rng(seed),
            oracles: 0,
            name: name.to_string(),
        }
    }

    /// Stage a write in the writer; the model is changed by the caller
    /// only once the commit succeeds (see `Staged`).
    fn stage_write(writer: &mut WriterSession, staged: &mut Staged, id: NodeId, doc: Doc) {
        writer.upsert_node(doc.label, id, &doc.record()).unwrap();
        staged.push((id, Some(doc)));
    }

    fn stage_delete(writer: &mut WriterSession, staged: &mut Staged, id: NodeId, label: &str) {
        writer.tombstone_node(label.to_string(), id).unwrap();
        staged.push((id, None));
    }

    fn apply(&mut self, staged: Staged) {
        for (id, doc) in staged {
            match doc {
                Some(doc) => {
                    self.docs.insert(id, doc);
                }
                None => {
                    self.docs.remove(&id);
                }
            }
        }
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
            body: Body::Text(body),
            n: ordinal as i64,
        }
    }

    fn ids_with(&self, label: &str) -> Vec<NodeId> {
        self.docs
            .iter()
            .filter(|(_, doc)| doc.label == label)
            .map(|(id, _)| *id)
            .collect()
    }

    fn pick(&mut self, label: &str) -> Option<NodeId> {
        let ids = self.ids_with(label);
        (!ids.is_empty()).then(|| ids[self.rng.below(ids.len())])
    }

    fn pick_flushed(&mut self) -> Option<NodeId> {
        let ids = self
            .flushed
            .iter()
            .filter(|(id, doc)| doc.label == LABEL && self.docs.contains_key(id))
            .map(|(id, _)| *id)
            .collect::<Vec<_>>();
        (!ids.is_empty()).then(|| ids[self.rng.below(ids.len())])
    }

    async fn oracle(&mut self) -> WriterSession {
        self.oracles += 1;
        let name = format!("{}-oracle-{}", self.name, self.oracles);
        let mut writer = WriterSession::open(Arc::new(InMemory::new()), paths(&name))
            .await
            .unwrap();
        for (id, doc) in &self.docs {
            writer.upsert_node(doc.label, *id, &doc.record()).unwrap();
        }
        writer.commit_batch().await.unwrap();
        writer
    }

    fn mark_flushed(&mut self) {
        self.flushed = self.docs.clone();
    }
}

type Staged = Vec<(NodeId, Option<Doc>)>;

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

fn body_index() -> TextIndexDescriptor {
    TextIndexDescriptor::new(BODY_INDEX.into(), LABEL.into(), vec!["body".into()])
}

const QUERIES: [&str; 10] = [
    "graph",
    "graph storage engine",
    "search index",
    "w1 w2 w3",
    "fresh joins",
    "\"graph engine\"",
    "\"joins the corpus\"",
    "zq1*",
    "w4*",
    "\"graph engine\" zq1*",
];

/// The property sets a read names, and the index that serves each.
const TARGETS: [(&str, &[&str]); 2] = [(INDEX, &["title", "body"]), (BODY_INDEX, &["body"])];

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

fn bm25(properties: &[&str], query: &str, k: Option<usize>) -> (String, Params) {
    let mut params = Params::new();
    params.insert("q".into(), RuntimeValue::String(query.into()));
    let k = k.map_or(String::new(), |k| format!(", k: {k}"));
    let properties = properties
        .iter()
        .map(|property| format!("'{property}'"))
        .collect::<Vec<_>>()
        .join(", ");
    (
        format!(
            "CALL search.bm25({{label: '{LABEL}', text_properties: [{properties}], \
             query: $q{k}}}) YIELD node, score RETURN node, score"
        ),
        params,
    )
}

type Answers = Vec<Vec<(NodeId, u64)>>;

async fn answers(oracle: &Snapshot<'_>, targets: usize) -> Answers {
    let mut out = Vec::new();
    for (_, properties) in TARGETS.iter().take(targets) {
        for query in QUERIES {
            for k in [Some(1), Some(10), None] {
                let (cypher, params) = bm25(properties, query, k);
                out.push(hits(&run(oracle, &cypher, &params).await));
            }
        }
    }
    out
}

/// `indexed` answers exactly as `expected`; with `served`, the index must
/// serve every query (no exact-scan fallback).
async fn assert_exact(
    indexed: &Snapshot<'_>,
    expected: &Answers,
    targets: usize,
    served: bool,
    context: &str,
) {
    let mut expected = expected.iter();
    for (index, properties) in TARGETS.iter().take(targets) {
        for query in QUERIES {
            for k in [Some(1), Some(10), None] {
                let (cypher, params) = bm25(properties, query, k);
                let got = hits(&run(indexed, &cypher, &params).await);
                let want = expected.next().unwrap();
                assert_eq!(
                    &got,
                    want,
                    "{context}: index {index} {query:?} k={k:?}: got {} hits, want {}",
                    got.len(),
                    want.len()
                );
            }
            if served {
                let parsed = namidb_storage::text::parse_query(query);
                assert!(
                    indexed
                        .text_search(index, LABEL, &parsed, Some(10))
                        .await
                        .unwrap()
                        .is_some(),
                    "{context}: index {index} {query:?} fell back to the exact scan"
                );
            }
        }
    }
}

/// Fails WAL segment puts while `fail` is set.
#[derive(Debug)]
struct FailingWal {
    inner: Arc<InMemory>,
    fail: AtomicBool,
}

impl std::fmt::Display for FailingWal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "FailingWal")
    }
}

#[async_trait::async_trait]
impl ObjectStore for FailingWal {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> object_store::Result<PutResult> {
        if self.fail.load(Ordering::SeqCst) && location.as_ref().contains("/wal/") {
            return Err(object_store::Error::Generic {
                store: "failing-wal",
                source: "WAL segment put failed".into(),
            });
        }
        self.inner.put_opts(location, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &Path,
        opts: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        self.inner.put_multipart_opts(location, opts).await
    }

    async fn get_opts(
        &self,
        location: &Path,
        options: GetOptions,
    ) -> object_store::Result<GetResult> {
        self.inner.get_opts(location, options).await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        self.inner.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.inner.list(prefix)
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> object_store::Result<ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(
        &self,
        from: &Path,
        to: &Path,
        options: CopyOptions,
    ) -> object_store::Result<()> {
        self.inner.copy_opts(from, to, options).await
    }
}

/// An indexed namespace with 200 flushed documents and both indexes.
async fn indexed(store: Arc<dyn ObjectStore>, model: &mut Model, two: bool) -> WriterSession {
    let mut writer = WriterSession::open(store, paths(&model.name.clone()))
        .await
        .unwrap();
    writer
        .register_text_index(text_index(), false)
        .await
        .unwrap();
    if two {
        writer
            .register_text_index(body_index(), false)
            .await
            .unwrap();
    }
    let mut staged = Staged::new();
    for ordinal in 0..200 {
        let doc = model.new_doc(ordinal);
        Model::stage_write(&mut writer, &mut staged, NodeId::new(), doc);
    }
    writer.commit_batch().await.unwrap();
    model.apply(staged);
    writer.flush(schema()).await.unwrap();
    writer.compact_l0(&schema()).await.unwrap();
    model.mark_flushed();
    writer
}

/// One commit of adversarial writes. `numbers` allows an indexed property
/// to hold a number (never left in place across a flush).
fn adversarial(
    writer: &mut WriterSession,
    model: &mut Model,
    ordinal: usize,
    numbers: bool,
) -> Staged {
    let mut staged = Staged::new();
    let mut touched = BTreeSet::new();
    // New documents.
    for offset in 0..(4 + model.rng.below(6)) {
        let doc = model.new_doc(ordinal * 100 + offset);
        let id = NodeId::new();
        touched.insert(id);
        Model::stage_write(writer, &mut staged, id, doc);
    }
    // A new document written and deleted in the same commit.
    {
        let id = NodeId::new();
        let doc = model.new_doc(ordinal * 100 + 50);
        Model::stage_write(writer, &mut staged, id, doc);
        Model::stage_delete(writer, &mut staged, id, LABEL);
    }
    // A document rewritten, then deleted, in the same commit.
    if let Some(id) = model.pick(LABEL).filter(|id| !touched.contains(id)) {
        touched.insert(id);
        let mut doc = model.docs[&id].clone();
        doc.body = Body::Text(format!("graph engine doomed {}", model.rng.text(4)));
        Model::stage_write(writer, &mut staged, id, doc);
        Model::stage_delete(writer, &mut staged, id, LABEL);
    }
    // A document deleted, then written again with other text, in the same
    // commit.
    if let Some(id) = model.pick(LABEL).filter(|id| !touched.contains(id)) {
        touched.insert(id);
        Model::stage_delete(writer, &mut staged, id, LABEL);
        let mut doc = model.docs[&id].clone();
        doc.body = Body::Text(format!("search index reborn {}", model.rng.text(5)));
        Model::stage_write(writer, &mut staged, id, doc);
    }
    // A document rewritten twice in the same commit.
    if let Some(id) = model.pick(LABEL).filter(|id| !touched.contains(id)) {
        touched.insert(id);
        let mut doc = model.docs[&id].clone();
        doc.body = Body::Text(format!("first {}", model.rng.text(3)));
        Model::stage_write(writer, &mut staged, id, doc.clone());
        doc.body = Body::Text(format!("graph second {}", model.rng.text(6)));
        Model::stage_write(writer, &mut staged, id, doc);
    }
    // A flushed document restored to the text the index holds (after an
    // earlier commit may have rewritten it).
    if let Some(id) = model.pick_flushed().filter(|id| !touched.contains(id)) {
        touched.insert(id);
        let doc = model.flushed[&id].clone();
        Model::stage_write(writer, &mut staged, id, doc);
    }
    // A flushed document rewritten (so a later commit may restore it).
    if let Some(id) = model.pick_flushed().filter(|id| !touched.contains(id)) {
        touched.insert(id);
        let mut doc = model.docs[&id].clone();
        doc.body = Body::Text(format!("w1 w2 rewritten {}", model.rng.text(8)));
        Model::stage_write(writer, &mut staged, id, doc);
    }
    // An indexed property turned into a number, or a number back into text.
    if numbers {
        let numbered = model
            .docs
            .iter()
            .filter(|(id, doc)| matches!(doc.body, Body::Number(_)) && !touched.contains(*id))
            .map(|(id, _)| *id)
            .next();
        if let Some(id) = numbered.filter(|_| model.rng.below(2) == 0) {
            touched.insert(id);
            let mut doc = model.docs[&id].clone();
            doc.body = Body::Text(format!("graph back from a number {}", model.rng.text(3)));
            Model::stage_write(writer, &mut staged, id, doc);
        } else if let Some(id) = model.pick(LABEL).filter(|id| !touched.contains(id)) {
            touched.insert(id);
            let mut doc = model.docs[&id].clone();
            doc.body = Body::Number(ordinal as i64);
            Model::stage_write(writer, &mut staged, id, doc);
        }
    }
    // An indexed property removed, and a title-only document.
    if let Some(id) = model.pick(LABEL).filter(|id| !touched.contains(id)) {
        touched.insert(id);
        let mut doc = model.docs[&id].clone();
        doc.body = Body::Absent;
        Model::stage_write(writer, &mut staged, id, doc);
    }
    // A relabel away and back inside one commit (net: same label, new text),
    // and a relabel away.
    if let Some(id) = model.pick(LABEL).filter(|id| !touched.contains(id)) {
        touched.insert(id);
        let mut doc = model.docs[&id].clone();
        doc.label = "Other";
        Model::stage_write(writer, &mut staged, id, doc.clone());
        doc.label = LABEL;
        doc.body = Body::Text(format!("engine relabelled back {}", model.rng.text(4)));
        Model::stage_write(writer, &mut staged, id, doc);
    }
    if let Some(id) = model.pick(LABEL).filter(|id| !touched.contains(id)) {
        touched.insert(id);
        let mut doc = model.docs[&id].clone();
        doc.label = "Other";
        Model::stage_write(writer, &mut staged, id, doc);
    }
    // A change that leaves the indexed text alone.
    if let Some(id) = model.pick(LABEL).filter(|id| !touched.contains(id)) {
        let mut doc = model.docs[&id].clone();
        doc.n += 1_000;
        Model::stage_write(writer, &mut staged, id, doc);
    }
    staged
}

/// Turn every number back into text (before a flush: the schema says text).
fn clear_numbers(writer: &mut WriterSession, model: &mut Model) -> Staged {
    let mut staged = Staged::new();
    let numbered = model
        .docs
        .iter()
        .filter(|(_, doc)| matches!(doc.body, Body::Number(_)))
        .map(|(id, doc)| (*id, doc.clone()))
        .collect::<Vec<_>>();
    for (id, mut doc) in numbered {
        doc.body = Body::Text(format!("search text again {}", model.rng.text(3)));
        Model::stage_write(writer, &mut staged, id, doc);
    }
    staged
}

async fn commit(writer: &mut WriterSession, model: &mut Model, staged: Staged) {
    writer.commit_batch().await.unwrap();
    model.apply(staged);
}

/// Same-commit interleavings, numbers in indexed properties, restored
/// flushed text, two indexes on one label; reads after every commit, and
/// snapshots pinned at every commit read afterwards newest-first, then
/// oldest-first, then all at once from many tasks.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn same_commit_interleavings_and_pinned_reads_match_the_flat_scan() {
    let _one = ONE_AT_A_TIME.lock().await;
    lower_the_fresh_bound();
    let mut model = Model::new(41, "carried-interleave");
    let mut writer = indexed(Arc::new(InMemory::new()), &mut model, true).await;
    let before = namidb_storage::route_telemetry::snapshot();
    for round in 0..2usize {
        let mut pinned: Vec<(Arc<OwnedSnapshot>, Answers, String)> = Vec::new();
        for commit_no in 0..14usize {
            let staged = adversarial(&mut writer, &mut model, round * 1_000 + commit_no, true);
            commit(&mut writer, &mut model, staged).await;
            let oracle = model.oracle().await;
            let expected = answers(&oracle.snapshot(), 2).await;
            let context = format!("round {round} commit {commit_no}");
            if commit_no % 4 == 1 {
                // Read now.
                assert_exact(&writer.snapshot(), &expected, 2, true, &context).await;
            }
            // Pin without reading: these memtables' analyses are built later,
            // out of order.
            pinned.push((writer.owned_snapshot(), expected, context));
        }
        // Newest first, then oldest first.
        for (snapshot, expected, context) in pinned.iter().rev() {
            assert_exact(
                &snapshot.borrow(),
                expected,
                2,
                true,
                &format!("{context}: pinned, newest first"),
            )
            .await;
        }
        for (snapshot, expected, context) in pinned.iter() {
            assert_exact(
                &snapshot.borrow(),
                expected,
                2,
                true,
                &format!("{context}: pinned, oldest first"),
            )
            .await;
        }
        let staged = clear_numbers(&mut writer, &mut model);
        commit(&mut writer, &mut model, staged).await;
        writer.flush(schema()).await.unwrap();
        model.mark_flushed();
    }
    let sequential = namidb_storage::route_telemetry::snapshot();
    assert_eq!(
        sequential.text_fresh_overflow, before.text_fresh_overflow,
        "no sequential read took the exact scan"
    );
    // Commits no read follows have no analysis on their chain: the first
    // reads build one from scratch (two at a time), the others wait for a
    // build slot and carry the newest analysis over the rows their memtable
    // differs in. None takes the exact scan.
    let pinned = pin_commits(&mut writer, &mut model, 9_000, false).await;
    read_concurrently(&pinned).await;
    let unchained = namidb_storage::route_telemetry::snapshot();
    assert_eq!(
        unchained.text_fresh_overflow, sequential.text_fresh_overflow,
        "a read of memtables with no chain took the exact scan"
    );
    let staged = clear_numbers(&mut writer, &mut model);
    commit(&mut writer, &mut model, staged).await;
    writer.flush(schema()).await.unwrap();
    model.mark_flushed();
    // A read after the fourth commit starts the chain: the later memtables'
    // analyses are carried, built concurrently by many readers at once
    // (each waits for the one before it), and none falls back.
    let rootless = namidb_storage::route_telemetry::snapshot();
    let pinned = pin_commits(&mut writer, &mut model, 9_500, true).await;
    read_concurrently(&pinned[3..]).await;
    let after = namidb_storage::route_telemetry::snapshot();
    eprintln!(
        "rootless phase: {} overflow reads, {} full analyses; chained phase: {} overflow, {} full, {} carried",
        rootless.text_fresh_overflow - sequential.text_fresh_overflow,
        rootless.text_fresh_analysis_full - sequential.text_fresh_analysis_full,
        after.text_fresh_overflow - rootless.text_fresh_overflow,
        after.text_fresh_analysis_full - rootless.text_fresh_analysis_full,
        after.text_fresh_analysis_carried - rootless.text_fresh_analysis_carried,
    );
    assert_eq!(
        after.text_fresh_overflow, rootless.text_fresh_overflow,
        "a read of the chained memtables took the exact scan"
    );
    assert!(
        after.text_fresh_analysis_carried > rootless.text_fresh_analysis_carried,
        "no analysis was carried"
    );
}

type Pinned = Vec<(Arc<OwnedSnapshot>, Arc<Answers>, String)>;

/// Ten commits, each pinned with its flat-scan answers; with `first_read`,
/// the fourth commit is read right away.
async fn pin_commits(
    writer: &mut WriterSession,
    model: &mut Model,
    ordinal: usize,
    first_read: bool,
) -> Pinned {
    let mut pinned = Pinned::new();
    for commit_no in 0..10usize {
        let staged = adversarial(writer, model, ordinal + commit_no, false);
        commit(writer, model, staged).await;
        let oracle = model.oracle().await;
        let expected = Arc::new(answers(&oracle.snapshot(), 2).await);
        // A read starts the chain once the memtable is past half the bound
        // (a read below it merges on its own and leaves no analysis).
        if first_read && commit_no == 3 {
            assert_exact(&writer.snapshot(), &expected, 2, true, "first read").await;
        }
        pinned.push((
            writer.owned_snapshot(),
            expected,
            format!("concurrent {ordinal} commit {commit_no}"),
        ));
    }
    pinned
}

/// Every pinned snapshot read by three tasks at once, newest first.
async fn read_concurrently(pinned: &[(Arc<OwnedSnapshot>, Arc<Answers>, String)]) {
    let mut tasks = Vec::new();
    for copy in 0..3usize {
        for (position, (snapshot, expected, context)) in pinned.iter().enumerate().rev() {
            let snapshot = Arc::clone(snapshot);
            let expected = Arc::clone(expected);
            let context = format!("{context} (task {copy}/{position})");
            tasks.push(tokio::spawn(async move {
                assert_exact(&snapshot.borrow(), &expected, 2, false, &context).await;
            }));
        }
    }
    for task in tasks {
        task.await.unwrap();
    }
}

/// A commit that fails (its WAL segment never lands) and one discarded
/// before commit change nothing: the next commit's analysis is carried from
/// the last committed one, exactly.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn failed_and_discarded_commits_leave_the_carried_analysis_exact() {
    let _one = ONE_AT_A_TIME.lock().await;
    lower_the_fresh_bound();
    let store = Arc::new(FailingWal {
        inner: Arc::new(InMemory::new()),
        fail: AtomicBool::new(false),
    });
    let mut model = Model::new(43, "carried-failed");
    let mut writer = indexed(store.clone(), &mut model, false).await;
    let mut failed = 0;
    let mut reopened = 0;
    for commit_no in 0..24usize {
        let staged = adversarial(&mut writer, &mut model, commit_no, false);
        match commit_no % 6 {
            2 => {
                // Fails: nothing of it may show.
                store.fail.store(true, Ordering::SeqCst);
                let outcome = writer.commit_batch().await;
                store.fail.store(false, Ordering::SeqCst);
                assert!(outcome.is_err(), "the commit was meant to fail");
                failed += 1;
                drop(staged);
                if writer.is_poisoned() {
                    // The session is poisoned: a new one replays the store.
                    drop(writer);
                    writer = WriterSession::open(store.clone(), paths(&model.name.clone()))
                        .await
                        .unwrap();
                    reopened += 1;
                } else {
                    // Rows the failed commit may have left staged go too.
                    writer.discard_batch();
                }
            }
            4 => {
                let discarded = writer.discard_batch();
                assert!(discarded > 0);
                drop(staged);
            }
            _ => commit(&mut writer, &mut model, staged).await,
        }
        let oracle = model.oracle().await;
        let expected = answers(&oracle.snapshot(), 1).await;
        assert_exact(
            &writer.snapshot(),
            &expected,
            1,
            true,
            &format!("commit {commit_no} (failed {failed}, reopened {reopened})"),
        )
        .await;
    }
}

/// A flush and a search compaction between reads of the same memtable, a
/// read running while the flush lands, a snapshot pinned before a search
/// compaction read after it, and a background flush that lands while
/// commits continue: every read stays exact.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn flushes_and_search_compactions_between_reads_stay_exact() {
    let _one = ONE_AT_A_TIME.lock().await;
    lower_the_fresh_bound();
    let mut model = Model::new(47, "carried-flushes");
    let mut writer = indexed(Arc::new(InMemory::new()), &mut model, false).await;
    // A few flushes so the index has deltas to compact.
    for round in 0..3usize {
        for commit_no in 0..4usize {
            let staged = adversarial(&mut writer, &mut model, round * 100 + commit_no, false);
            commit(&mut writer, &mut model, staged).await;
        }
        writer.flush(schema()).await.unwrap();
        model.mark_flushed();
    }
    for commit_no in 0..6usize {
        let staged = adversarial(&mut writer, &mut model, 500 + commit_no, false);
        commit(&mut writer, &mut model, staged).await;
    }
    let oracle = model.oracle().await;
    let expected = answers(&oracle.snapshot(), 1).await;
    assert_exact(&writer.snapshot(), &expected, 1, true, "before compaction").await;
    let pinned = writer.owned_snapshot();
    // Search compaction: same memtable, another index generation.
    writer.compact_search_deltas().await.unwrap();
    assert_exact(
        &writer.snapshot(),
        &expected,
        1,
        true,
        "after delta compaction",
    )
    .await;
    assert_exact(
        &pinned.borrow(),
        &expected,
        1,
        true,
        "pinned before delta compaction",
    )
    .await;
    writer.compact_search_segments().await.unwrap();
    assert_exact(
        &writer.snapshot(),
        &expected,
        1,
        true,
        "after segment compaction",
    )
    .await;
    assert_exact(
        &pinned.borrow(),
        &expected,
        1,
        true,
        "pinned before segment compaction",
    )
    .await;
    // More commits on the same memtable, read across the new generation.
    for commit_no in 0..3usize {
        let staged = adversarial(&mut writer, &mut model, 600 + commit_no, false);
        commit(&mut writer, &mut model, staged).await;
        let oracle = model.oracle().await;
        let expected = answers(&oracle.snapshot(), 1).await;
        assert_exact(
            &writer.snapshot(),
            &expected,
            1,
            true,
            &format!("after compaction, commit {commit_no}"),
        )
        .await;
    }
    // A read running while the flush lands.
    let oracle = model.oracle().await;
    let expected = Arc::new(answers(&oracle.snapshot(), 1).await);
    let running = writer.owned_snapshot();
    let read = {
        let expected = Arc::clone(&expected);
        tokio::spawn(async move {
            for pass in 0..3 {
                assert_exact(
                    &running.borrow(),
                    &expected,
                    1,
                    true,
                    &format!("read during flush, pass {pass}"),
                )
                .await;
            }
        })
    };
    writer.flush(schema()).await.unwrap();
    model.mark_flushed();
    read.await.unwrap();
    assert_exact(&writer.snapshot(), &expected, 1, true, "after the flush").await;
    // A background flush cut now, commits (and reads) while it is built,
    // then installed: the memtable keeps the later rows only.
    for commit_no in 0..4usize {
        let staged = adversarial(&mut writer, &mut model, 700 + commit_no, false);
        commit(&mut writer, &mut model, staged).await;
    }
    let oracle = model.oracle().await;
    let expected = answers(&oracle.snapshot(), 1).await;
    assert_exact(
        &writer.snapshot(),
        &expected,
        1,
        true,
        "before background flush",
    )
    .await;
    let flushed_at_cut = model.docs.clone();
    let ticket = writer
        .begin_background_flush()
        .await
        .unwrap()
        .expect("rows to flush");
    let mut after_cut = Vec::new();
    for commit_no in 0..4usize {
        let staged = adversarial(&mut writer, &mut model, 800 + commit_no, false);
        commit(&mut writer, &mut model, staged).await;
        let oracle = model.oracle().await;
        let expected = answers(&oracle.snapshot(), 1).await;
        assert_exact(
            &writer.snapshot(),
            &expected,
            1,
            true,
            &format!("while the background flush is built, commit {commit_no}"),
        )
        .await;
        after_cut.push((writer.owned_snapshot(), expected));
    }
    let built = ticket.build().await.unwrap();
    match writer.install_background_flush(built).await.unwrap() {
        BackgroundFlushInstall::Installed(_) => model.flushed = flushed_at_cut,
        BackgroundFlushInstall::Superseded => {}
    }
    let oracle = model.oracle().await;
    let expected = answers(&oracle.snapshot(), 1).await;
    assert_exact(
        &writer.snapshot(),
        &expected,
        1,
        true,
        "after the background flush",
    )
    .await;
    for (position, (snapshot, expected)) in after_cut.iter().enumerate() {
        assert_exact(
            &snapshot.borrow(),
            expected,
            1,
            true,
            &format!("pinned while the background flush was built ({position})"),
        )
        .await;
    }
    for commit_no in 0..4usize {
        let staged = adversarial(&mut writer, &mut model, 900 + commit_no, false);
        commit(&mut writer, &mut model, staged).await;
        let oracle = model.oracle().await;
        let expected = answers(&oracle.snapshot(), 1).await;
        assert_exact(
            &writer.snapshot(),
            &expected,
            1,
            true,
            &format!("after the background flush, commit {commit_no}"),
        )
        .await;
    }
}

/// The index dropped and created again over other properties, and its
/// analyzer changed, while unflushed documents are read.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn index_redefined_between_reads_stays_exact() {
    let _one = ONE_AT_A_TIME.lock().await;
    lower_the_fresh_bound();
    let mut model = Model::new(53, "carried-redefine");
    let mut writer = indexed(Arc::new(InMemory::new()), &mut model, false).await;
    for commit_no in 0..5usize {
        let staged = adversarial(&mut writer, &mut model, commit_no, false);
        commit(&mut writer, &mut model, staged).await;
    }
    let oracle = model.oracle().await;
    let expected = answers(&oracle.snapshot(), 1).await;
    assert_exact(
        &writer.snapshot(),
        &expected,
        1,
        true,
        "before the redefinition",
    )
    .await;
    // Same name, body only: reads over title+body have no index now; reads
    // over body must not reuse the analysis of title+body.
    writer.drop_text_index(INDEX, false).await.unwrap();
    writer
        .register_text_index(
            TextIndexDescriptor::new(INDEX.into(), LABEL.into(), vec!["body".into()]),
            false,
        )
        .await
        .unwrap();
    for commit_no in 0..4usize {
        let staged = adversarial(&mut writer, &mut model, 100 + commit_no, false);
        commit(&mut writer, &mut model, staged).await;
        let oracle = model.oracle().await;
        let snapshot = oracle.snapshot();
        let mut expected = Vec::new();
        for query in QUERIES {
            for k in [Some(1), Some(10), None] {
                let (cypher, params) = bm25(&["body"], query, k);
                expected.push(hits(&run(&snapshot, &cypher, &params).await));
            }
        }
        let indexed_snapshot = writer.snapshot();
        let mut expected = expected.iter();
        for query in QUERIES {
            for k in [Some(1), Some(10), None] {
                let (cypher, params) = bm25(&["body"], query, k);
                assert_eq!(
                    &hits(&run(&indexed_snapshot, &cypher, &params).await),
                    expected.next().unwrap(),
                    "redefined index, commit {commit_no}: {query:?} k={k:?}"
                );
            }
        }
    }
}

//! The carried analysis of unflushed full-text documents over its memory
//! bound (`NAMIDB_SEARCH_FRESH_TEXT_SHARED_MAX_BYTES`, lowered for this test
//! binary): analyses that fit are built and carried, the first that does not
//! is not built and its reads fall back, every answer stays the flat scan's,
//! and the memory charged returns to zero once the memtable is flushed and
//! its snapshots are gone. Its own binary: the bound is read once per
//! process.
#![cfg(feature = "text-index")]
#![allow(dead_code, unused_imports)]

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
const SHARED_MAX_BYTES: usize = 96 << 10;

static ONE_AT_A_TIME: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

fn lower_the_fresh_bound() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        std::env::set_var("NAMIDB_SEARCH_FRESH_TEXT_MAX_DOCS", FRESH_BOUND.to_string());
        std::env::set_var(
            "NAMIDB_SEARCH_FRESH_TEXT_SHARED_MAX_BYTES",
            SHARED_MAX_BYTES.to_string(),
        );
    });
    assert_eq!(
        namidb_storage::search_freshness::fresh_text_shared_max_bytes(),
        SHARED_MAX_BYTES
    );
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

/// Commits until the analysis no longer fits its bound, reading after
/// each: exact throughout; some analyses built (and carried) below the
/// bound, reads past it fall back; after the flush and with every snapshot
/// gone, nothing stays charged.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_carried_analysis_over_its_byte_bound_falls_back_exactly_and_releases_its_memory() {
    let _one = ONE_AT_A_TIME.lock().await;
    lower_the_fresh_bound();
    let mut model = Model::new(59, "carried-bound");
    let mut writer = indexed(Arc::new(InMemory::new()), &mut model, false).await;
    let before = namidb_storage::route_telemetry::snapshot();
    let mut over = false;
    let mut peak = 0usize;
    let mut pinned = Vec::new();
    for commit_no in 0..60usize {
        let staged = adversarial(&mut writer, &mut model, commit_no, false);
        commit(&mut writer, &mut model, staged).await;
        let oracle = model.oracle().await;
        let expected = answers(&oracle.snapshot(), 1).await;
        assert_exact(
            &writer.snapshot(),
            &expected,
            1,
            false,
            &format!("commit {commit_no}"),
        )
        .await;
        let held = namidb_storage::search_freshness::fresh_text_shared_bytes();
        assert!(held <= SHARED_MAX_BYTES, "{held} bytes held past the bound");
        peak = peak.max(held);
        let now = namidb_storage::route_telemetry::snapshot();
        if now.text_fresh_overflow > before.text_fresh_overflow {
            over = true;
        }
        if commit_no % 7 == 0 {
            pinned.push((writer.owned_snapshot(), expected));
        }
        if over && commit_no >= 30 {
            break;
        }
    }
    let after = namidb_storage::route_telemetry::snapshot();
    let built = (after.text_fresh_analysis_full - before.text_fresh_analysis_full)
        + (after.text_fresh_analysis_carried - before.text_fresh_analysis_carried);
    eprintln!(
        "built {built} (carried {}), overflow reads {}, peak held {peak} bytes",
        after.text_fresh_analysis_carried - before.text_fresh_analysis_carried,
        after.text_fresh_overflow - before.text_fresh_overflow
    );
    assert!(built > 0, "no analysis fit the bound");
    assert!(over, "the analysis never passed its bound");
    // Pinned snapshots still answer as of their commit.
    for (position, (snapshot, expected)) in pinned.iter().enumerate() {
        assert_exact(
            &snapshot.borrow(),
            expected,
            1,
            false,
            &format!("pinned {position}"),
        )
        .await;
    }
    drop(pinned);
    writer.flush(schema()).await.unwrap();
    model.mark_flushed();
    let oracle = model.oracle().await;
    let expected = answers(&oracle.snapshot(), 1).await;
    assert_exact(&writer.snapshot(), &expected, 1, true, "flushed").await;
    assert_eq!(
        namidb_storage::search_freshness::fresh_text_shared_bytes(),
        0,
        "memory still charged after the flush with no snapshot of the old memtable"
    );
}

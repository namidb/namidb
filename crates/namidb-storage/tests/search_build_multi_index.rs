//! C2 (3.6 gate 3): a vector and a full-text index created back to back over
//! the same label used to share one corpus scan, and a shared scan wrote no
//! durable checkpoint, so a stop during it lost the whole build. Over a large
//! corpus a pass now builds one scanned base, which checkpoints and resumes;
//! the other is built (and checkpointed) by the next pass. Answers equal
//! those of the shared, uninterrupted build. `u64::MAX` as the split
//! threshold (`NAMIDB_SEARCH_BUILD_ONE_BASE_PER_PASS=0`) keeps the shared
//! scan.
#![cfg(all(feature = "vector-index", feature = "text-index"))]

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::schema::{DataType, LabelDef, PropertyDef, Schema, SchemaBuilder};
use namidb_core::value::Value as CoreValue;
use namidb_storage::manifest::{
    TextIndexDescriptor, VectorIndexDescriptor, VectorMetric, VectorQuantization,
};
use namidb_storage::search_build::{self, BuildCheckpointConfig, BuildKind};
use namidb_storage::search_build_split;
use namidb_storage::search_lsm::{SearchLsmKind, SearchLsmStatus};
use namidb_storage::text::{parse_query_with, TextAnalyzer};
use namidb_storage::{Error, NamespacePaths, NodeWriteRecord, WriterSession};
use object_store::memory::InMemory;
use object_store::ObjectStore;
use uuid::Uuid;

const DIM: usize = 8;
const DOCS: u64 = 600;
const WORDS: &[&str] = &[
    "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india", "juliet",
    "kilo",
];
const QUERIES: &[&str] = &["alpha", "delta echo", "kilo", "common", "golf hotel"];

fn schema() -> Schema {
    SchemaBuilder::new()
        .label(LabelDef {
            name: "Doc".into(),
            properties: vec![
                PropertyDef::new("embedding", DataType::FloatVector { dim: DIM as u32 }, true)
                    .unwrap(),
                PropertyDef::new("body", DataType::Utf8, true).unwrap(),
            ],
        })
        .unwrap()
        .build()
}

fn embedding(ordinal: u64) -> Vec<f32> {
    (0..DIM as u64)
        .map(|axis| {
            let mixed = ordinal
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .rotate_left((axis * 7) as u32)
                ^ axis.wrapping_mul(0xD1B5_4A32_D192_ED03);
            ((mixed % 2001) as f32 / 1000.0) - 1.0
                + if axis == ordinal % DIM as u64 {
                    2.0
                } else {
                    0.0
                }
        })
        .collect()
}

fn text(ordinal: u64) -> String {
    let words = 2 + ordinal % 5;
    let mut out = vec!["common".to_string()];
    for slot in 0..words {
        out.push(WORDS[((ordinal * 7 + slot * 5) % WORDS.len() as u64) as usize].to_string());
    }
    out.push(format!("n{ordinal}"));
    out.join(" ")
}

/// `vectors`: whether this document carries an embedding.
fn doc(ordinal: u64, vectors: bool) -> NodeWriteRecord {
    let mut properties = BTreeMap::new();
    if vectors {
        properties.insert("embedding".into(), CoreValue::Vec(embedding(ordinal)));
    }
    properties.insert("body".into(), CoreValue::Str(text(ordinal)));
    NodeWriteRecord {
        properties,
        schema_version: 1,
        ..Default::default()
    }
}

fn id(ordinal: u64) -> NodeId {
    NodeId::from_uuid(Uuid::from_u128(
        0x0190_0000_0000_7000_8000_0000_0000_0000 + u128::from(ordinal),
    ))
}

fn vector_index() -> VectorIndexDescriptor {
    VectorIndexDescriptor {
        name: "doc_emb".into(),
        label: "Doc".into(),
        property: "embedding".into(),
        dim: DIM as u32,
        metric: VectorMetric::Cosine,
        r: 16,
        l_build: 32,
        alpha: 1.2,
        quantization: VectorQuantization::None,
    }
}

fn text_index() -> TextIndexDescriptor {
    TextIndexDescriptor::new("body_ft".into(), "Doc".into(), vec!["body".into()])
}

fn checkpoints(every_ids: u64, stop_after: Option<u32>) -> BuildCheckpointConfig {
    BuildCheckpointConfig {
        interval: Duration::from_secs(3600),
        bytes: u64::MAX,
        ttl: Duration::from_secs(3600),
        max_resumes: 3,
        remote_runs: true,
        min_member_bytes: 0,
        every_ids: Some(every_ids),
        stop_after,
    }
}

struct Namespace {
    store: Arc<dyn ObjectStore>,
    paths: NamespacePaths,
    name: String,
}

impl Namespace {
    fn new(name: &str) -> Self {
        Self {
            store: Arc::new(InMemory::new()),
            paths: NamespacePaths::new("tenants", NamespaceId::new(name).unwrap()),
            name: name.into(),
        }
    }

    async fn open(&self) -> WriterSession {
        WriterSession::open(self.store.clone(), self.paths.clone())
            .await
            .unwrap()
    }

    fn checkpoint(&self, config: Option<BuildCheckpointConfig>) {
        search_build::set_config_override(&self.name, config);
    }

    async fn jobs(&self) -> Vec<String> {
        search_build::list_jobs(self.store.as_ref(), &self.paths)
            .await
            .unwrap()
    }

    async fn wait_no_jobs(&self) {
        for _ in 0..200 {
            if self.jobs().await.is_empty() {
                return;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        panic!(
            "installed build jobs were not deleted: {:?}",
            self.jobs().await
        );
    }

    fn reset(&self) {
        self.checkpoint(None);
        search_build_split::set_min_rows_override(&self.name, None);
    }
}

fn status(writer: &WriterSession, kind: SearchLsmKind, index: &str) -> Option<SearchLsmStatus> {
    writer
        .current_manifest()
        .search_lsm
        .iter()
        .find(|state| state.kind == kind && state.index_name == index)
        .map(|state| state.status)
}

fn statuses(writer: &WriterSession) -> (Option<SearchLsmStatus>, Option<SearchLsmStatus>) {
    (
        status(writer, SearchLsmKind::Vector, "doc_emb"),
        status(writer, SearchLsmKind::Text, "body_ft"),
    )
}

/// `DOCS` documents flushed in batches and merged, then both indexes
/// registered over them: two Building generations whose bases are node
/// scans, pending in the same pass. `vectors(ordinal)`: which documents
/// carry an embedding.
async fn building(namespace: &Namespace, vectors: impl Fn(u64) -> bool) -> WriterSession {
    let mut writer = namespace.open().await;
    for ordinal in 0..DOCS {
        writer
            .upsert_node("Doc", id(ordinal), &doc(ordinal, vectors(ordinal)))
            .unwrap();
        if ordinal % 100 == 99 {
            writer.commit_batch().await.unwrap();
            writer.flush(schema()).await.unwrap();
        }
    }
    writer.commit_batch().await.unwrap();
    writer.flush(schema()).await.unwrap();
    writer.compact_l0(&schema()).await.unwrap();
    writer
        .register_vector_index(vector_index(), false)
        .await
        .unwrap();
    writer
        .register_text_index(text_index(), false)
        .await
        .unwrap();
    writer.flush(schema()).await.unwrap();
    assert_eq!(
        statuses(&writer),
        (
            Some(SearchLsmStatus::Building),
            Some(SearchLsmStatus::Building)
        )
    );
    writer
}

async fn writes_during_the_stop(writer: &mut WriterSession) {
    writer
        .upsert_node("Doc", id(DOCS + 1), &doc(DOCS + 1, true))
        .unwrap();
    writer
        .upsert_node("Doc", id(3), &doc(DOCS + 2, true))
        .unwrap();
    writer.tombstone_node("Doc", id(5)).unwrap();
    writer.commit_batch().await.unwrap();
    writer.flush(schema()).await.unwrap();
}

/// Every neighbour of a few vector queries (k over the corpus) and every hit
/// of `QUERIES`.
async fn answers(
    writer: &WriterSession,
) -> (Vec<(u64, NodeId, String)>, Vec<(String, NodeId, String)>) {
    let mut vectors = Vec::new();
    for query in 0..4u64 {
        let found = writer
            .snapshot()
            .vector_search("doc_emb", &embedding(query * 37 + 1), 2_000, 2_000)
            .await
            .unwrap();
        assert!(!found.is_empty());
        for (node, score) in found {
            vectors.push((query, node, format!("{score:.5}")));
        }
    }
    vectors.sort();
    let mut texts = Vec::new();
    for query in QUERIES {
        let found = writer
            .snapshot()
            .text_search(
                "body_ft",
                "Doc",
                &parse_query_with(TextAnalyzer::Folded, query),
                Some(10_000),
            )
            .await
            .unwrap()
            .expect("body_ft serves natively");
        for (node, score) in found {
            texts.push(((*query).to_string(), node, format!("{score:.9}")));
        }
    }
    texts.sort();
    (vectors, texts)
}

/// The shared, uninterrupted build (checkpoints off) with the same writes
/// landing between its prepare and its install.
async fn reference(name: &str) -> (Vec<(u64, NodeId, String)>, Vec<(String, NodeId, String)>) {
    let namespace = Namespace::new(name);
    search_build::disable_for(&namespace.name);
    let mut writer = building(&namespace, |_| true).await;
    let prepared = writer
        .compaction_basis()
        .prepare_search_bases(&schema())
        .await
        .unwrap();
    writes_during_the_stop(&mut writer).await;
    writer.install_prepared_compaction(prepared).await.unwrap();
    assert_eq!(
        statuses(&writer),
        (Some(SearchLsmStatus::Active), Some(SearchLsmStatus::Active))
    );
    let out = answers(&writer).await;
    namespace.reset();
    out
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn two_pending_bases_each_checkpoint_and_resume() {
    let expected = reference("c2-reference").await;
    let namespace = Namespace::new("c2-split");
    // The corpus of a test is small; the split applies from one row here.
    search_build_split::set_min_rows_override(&namespace.name, Some(1));
    let before_vector = search_build::counters(BuildKind::VectorBase);
    let before_text = search_build::counters(BuildKind::TextBase);
    let mut writer = building(&namespace, |_| true).await;

    // First pass: stops after its second checkpoint. On the shared scan no
    // checkpoint was written and the pass ran to its end.
    namespace.checkpoint(Some(checkpoints(50, Some(2))));
    let stopped = writer
        .compaction_basis()
        .prepare_search_bases(&schema())
        .await;
    assert!(
        matches!(stopped, Err(Error::Cancelled)),
        "a pass with two pending bases checkpoints: {stopped:?}"
    );
    assert_eq!(namespace.jobs().await.len(), 1, "one durable job");
    writes_during_the_stop(&mut writer).await;
    drop(writer);

    // Restart: the job resumes and installs its base; the other index is
    // still Building.
    let mut writer = namespace.open().await;
    namespace.checkpoint(Some(checkpoints(50, None)));
    let prepared = writer
        .compaction_basis()
        .prepare_search_bases(&schema())
        .await
        .unwrap();
    writer.install_prepared_compaction(prepared).await.unwrap();
    let first = statuses(&writer);
    assert!(
        first
            == (
                Some(SearchLsmStatus::Active),
                Some(SearchLsmStatus::Building)
            )
            || first
                == (
                    Some(SearchLsmStatus::Building),
                    Some(SearchLsmStatus::Active)
                ),
        "one base per pass: {first:?}"
    );
    namespace.wait_no_jobs().await;

    // The next pass builds the other one, also checkpointed: stop it and
    // resume it too.
    namespace.checkpoint(Some(checkpoints(50, Some(2))));
    let stopped = writer
        .compaction_basis()
        .prepare_search_bases(&schema())
        .await;
    assert!(matches!(stopped, Err(Error::Cancelled)), "{stopped:?}");
    assert_eq!(namespace.jobs().await.len(), 1);
    drop(writer);
    let mut writer = namespace.open().await;
    namespace.checkpoint(Some(checkpoints(50, None)));
    let prepared = writer
        .compaction_basis()
        .prepare_search_bases(&schema())
        .await
        .unwrap();
    writer.install_prepared_compaction(prepared).await.unwrap();
    assert_eq!(
        statuses(&writer),
        (Some(SearchLsmStatus::Active), Some(SearchLsmStatus::Active))
    );
    namespace.wait_no_jobs().await;

    let after_vector = search_build::counters(BuildKind::VectorBase);
    let after_text = search_build::counters(BuildKind::TextBase);
    assert!(
        after_vector.resumed > before_vector.resumed,
        "vector resumed"
    );
    assert!(after_text.resumed > before_text.resumed, "text resumed");
    assert!(after_vector.completed > before_vector.completed);
    assert!(after_text.completed > before_text.completed);
    assert_eq!(
        answers(&writer).await,
        expected,
        "same answers as the shared build"
    );
    namespace.reset();
}

/// Differential: with the split off the two bases share one scan, write no
/// checkpoint and install together, with the same answers.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn split_off_keeps_the_shared_scan() {
    let expected = reference("c2-reference-off").await;
    let namespace = Namespace::new("c2-off");
    search_build_split::set_min_rows_override(&namespace.name, Some(u64::MAX));
    let mut writer = building(&namespace, |_| true).await;
    namespace.checkpoint(Some(checkpoints(50, None)));
    let prepared = writer
        .compaction_basis()
        .prepare_search_bases(&schema())
        .await
        .unwrap();
    assert!(
        namespace.jobs().await.is_empty(),
        "a shared scan checkpoints nothing"
    );
    writes_during_the_stop(&mut writer).await;
    writer.install_prepared_compaction(prepared).await.unwrap();
    assert_eq!(
        statuses(&writer),
        (Some(SearchLsmStatus::Active), Some(SearchLsmStatus::Active))
    );
    assert_eq!(answers(&writer).await, expected);
    namespace.reset();
}

/// A base that ends without output on every pass (a vector index with a
/// single live point) does not hold back the other pending base: the split
/// takes the pending bases in turn.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_base_without_output_does_not_starve_the_other() {
    let namespace = Namespace::new("c2-turns");
    search_build_split::set_min_rows_override(&namespace.name, Some(1));
    let mut writer = building(&namespace, |ordinal| ordinal == 7).await;
    namespace.checkpoint(Some(checkpoints(50, None)));
    for _ in 0..2 {
        let prepared = writer
            .compaction_basis()
            .prepare_search_bases(&schema())
            .await
            .unwrap();
        writer.install_prepared_compaction(prepared).await.unwrap();
    }
    assert_eq!(
        status(&writer, SearchLsmKind::Text, "body_ft"),
        Some(SearchLsmStatus::Active),
        "the full-text base was built within two passes"
    );
    namespace.reset();
}

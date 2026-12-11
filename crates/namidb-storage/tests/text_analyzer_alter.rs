//! `ALTER FULLTEXT INDEX … SET OPTIONS {analyzer: …}` (3.8): a full-text index
//! changes analyzer without being dropped. An index that serves natively keeps
//! serving with its old analyzer while the background re-analysis (the
//! machinery of the legacy migration, generalised to any target) rebuilds it,
//! and switches in one commit; the rebuilt index answers exactly like one
//! created with the new analyzer. The requested analyzer is recorded in the
//! manifest (`pending_analyzer`), so a restart resumes it. An index that does
//! not serve natively yet switches at once. A legacy index asked to stay
//! `exact` stops its migration with a metadata-only commit.
#![cfg(feature = "text-index")]

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::schema::{DataType, LabelDef, PropertyDef, Schema, SchemaBuilder};
use namidb_core::value::Value as CoreValue;
use namidb_storage::format::{required_feature_format, TEXT_LANGUAGE_ANALYZER_FORMAT};
use namidb_storage::manifest::TextIndexDescriptor;
use namidb_storage::search_lsm::{text_catalog_signature, SearchLsmKind};
use namidb_storage::text::{parse_query_with, TextAnalyzer};
use namidb_storage::{Error, NamespacePaths, NodeWriteRecord, TextAnalyzerChange, WriterSession};
use object_store::memory::InMemory;
use object_store::ObjectStore;

const BODIES: &[&str] = &[
    "La pensión jubilar se calcula sobre el último sueldo",
    "Las pensiones de viudez y orfandad",
    "plain ascii text about pension rules",
    "Ação judicial sobre a indenização",
    "the workers were working on the pensions",
];

const QUERIES: &[&str] = &[
    "pension",
    "pensión",
    "pensiones",
    "PENSIONES",
    "jubilar",
    "indenizacao",
    "working",
    "workers",
    "\"de viudez\"",
    "sobre",
];

fn schema() -> Schema {
    SchemaBuilder::new()
        .label(LabelDef {
            name: "Doc".into(),
            properties: vec![PropertyDef::new("body", DataType::Utf8, true).unwrap()],
        })
        .unwrap()
        .build()
}

fn doc(body: &str) -> NodeWriteRecord {
    let mut properties = BTreeMap::new();
    properties.insert("body".to_string(), CoreValue::Str(body.to_string()));
    NodeWriteRecord {
        properties,
        schema_version: 1,
        ..Default::default()
    }
}

async fn open(name: &str) -> WriterSession {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = NamespacePaths::new("tenants", NamespaceId::new(name).unwrap());
    WriterSession::open(store, paths).await.unwrap()
}

fn descriptor(writer: &WriterSession) -> TextIndexDescriptor {
    writer
        .current_manifest()
        .text_indexes
        .iter()
        .find(|descriptor| descriptor.name == "doc_ft")
        .expect("index registered")
        .clone()
}

fn generation(writer: &WriterSession) -> Option<namidb_storage::search_lsm::SearchLsmState> {
    writer
        .current_manifest()
        .search_lsm
        .iter()
        .find(|state| state.kind == SearchLsmKind::Text && state.index_name == "doc_ft")
        .cloned()
}

fn min_reader(writer: &WriterSession) -> u32 {
    writer
        .current_manifest()
        .storage_format
        .as_ref()
        .map_or(0, |stamp| stamp.min_reader_version)
}

async fn search(
    writer: &WriterSession,
    analyzer: TextAnalyzer,
    query: &str,
) -> Option<Vec<(NodeId, f64)>> {
    writer
        .snapshot()
        .text_search(
            "doc_ft",
            "Doc",
            &parse_query_with(analyzer, query),
            Some(1_000),
        )
        .await
        .unwrap()
}

/// A namespace with `doc_ft` (`descriptor`) over `BODIES` repeated `rounds`
/// times, serving natively (an Active generation with a base). Returns the
/// writer and each document's text.
async fn namespace(
    name: &str,
    descriptor: TextIndexDescriptor,
    rounds: usize,
) -> (WriterSession, HashMap<NodeId, String>) {
    let mut writer = open(name).await;
    writer.register_text_index(descriptor, false).await.unwrap();
    let mut texts = HashMap::new();
    for round in 0..rounds {
        for body in BODIES {
            let id = NodeId::new();
            let text = format!("{body} r{round}");
            writer.upsert_node("Doc", id, &doc(&text)).unwrap();
            texts.insert(id, text);
        }
    }
    writer.commit_batch().await.unwrap();
    writer.flush(schema()).await.unwrap();
    writer.compact_l0(&schema()).await.unwrap();
    assert!(generation(&writer).is_some_and(|state| !state.segments.is_empty()));
    (writer, texts)
}

fn exact_index() -> TextIndexDescriptor {
    TextIndexDescriptor::with_analyzer(
        "doc_ft".into(),
        "Doc".into(),
        vec!["body".into()],
        TextAnalyzer::Exact,
    )
}

/// Every hit of `QUERIES` under `analyzer`, as `(query, text, score)`, so
/// two namespaces with the same documents under different ids compare
/// equal exactly when their postings and BM25 statistics agree.
async fn scored(
    writer: &WriterSession,
    texts: &HashMap<NodeId, String>,
    analyzer: TextAnalyzer,
) -> Vec<(String, String, String)> {
    let mut out = Vec::new();
    for query in QUERIES {
        let hits = search(writer, analyzer, query)
            .await
            .unwrap_or_else(|| panic!("{analyzer:?} index serves {query}"));
        for (id, score) in hits {
            out.push((
                (*query).to_string(),
                texts.get(&id).cloned().unwrap_or_default(),
                format!("{score:.9}"),
            ));
        }
    }
    out.sort();
    out
}

/// The same texts indexed from scratch with `analyzer`.
async fn reference(
    name: &str,
    texts: &HashMap<NodeId, String>,
    analyzer: TextAnalyzer,
) -> Vec<(String, String, String)> {
    let mut writer = open(name).await;
    writer
        .register_text_index(
            TextIndexDescriptor::with_analyzer(
                "doc_ft".into(),
                "Doc".into(),
                vec!["body".into()],
                analyzer,
            ),
            false,
        )
        .await
        .unwrap();
    let mut reference_texts = HashMap::new();
    for text in texts.values() {
        let id = NodeId::new();
        writer.upsert_node("Doc", id, &doc(text)).unwrap();
        reference_texts.insert(id, text.clone());
    }
    writer.commit_batch().await.unwrap();
    writer.flush(schema()).await.unwrap();
    writer.compact_l0(&schema()).await.unwrap();
    scored(&writer, &reference_texts, analyzer).await
}

#[tokio::test]
async fn alter_to_spanish_serves_the_old_analyzer_until_the_rebuild_installs() {
    let (mut writer, mut texts) = namespace("alter-spanish", exact_index(), 6).await;
    let spanish = TextAnalyzer::Spanish
        .with_stopwords_and_gaps(true, true)
        .unwrap();
    assert_eq!(
        search(&writer, TextAnalyzer::Exact, "pensión")
            .await
            .expect("exact index serves")
            .len(),
        6
    );
    let signature_before = generation(&writer).unwrap().catalog_signature;
    let descriptor_signature_before = text_catalog_signature(&descriptor(&writer));
    let format_before = min_reader(&writer);
    let required_before = required_feature_format(writer.current_manifest());

    let (version, change) = writer
        .alter_text_index_analyzer("doc_ft", spanish)
        .await
        .unwrap();
    assert_eq!(change, TextAnalyzerChange::Pending);
    assert_eq!(version, writer.current_manifest().version);
    let pending = descriptor(&writer);
    assert_eq!(pending.analyzer, Some(TextAnalyzer::Exact));
    assert_eq!(pending.pending_analyzer, Some(spanish));
    assert_eq!(pending.reanalysis_target(), Some(spanish));
    // Pending only: the generation, its signature and the storage format
    // are untouched, and the index keeps serving `exact`.
    assert_eq!(
        generation(&writer).unwrap().catalog_signature,
        signature_before
    );
    assert_eq!(
        text_catalog_signature(&pending),
        descriptor_signature_before
    );
    assert_eq!(
        required_feature_format(writer.current_manifest()),
        required_before
    );
    assert_eq!(min_reader(&writer), format_before);
    assert!(search(&writer, TextAnalyzer::Exact, "pensión")
        .await
        .is_some());
    assert_eq!(search(&writer, spanish, "pensiones").await, None);
    // Asking again changes nothing.
    let (again, change) = writer
        .alter_text_index_analyzer("doc_ft", spanish)
        .await
        .unwrap();
    assert_eq!((again, change), (version, TextAnalyzerChange::Pending));

    // The rebuild targets the pending analyzer; writes during it are caught up.
    assert_eq!(
        writer.compaction_basis().reanalysis_text_indexes(),
        vec!["doc_ft".to_string()]
    );
    let mut prepared = writer
        .compaction_basis()
        .prepare_text_reanalysis("doc_ft")
        .await
        .unwrap()
        .expect("a pending ALTER is a candidate");
    assert_eq!(prepared.target(), spanish);
    let fresh = NodeId::new();
    writer
        .upsert_node("Doc", fresh, &doc("Pensionados y jubilados"))
        .unwrap();
    texts.insert(fresh, "Pensionados y jubilados".into());
    writer.commit_batch().await.unwrap();
    writer.flush(schema()).await.unwrap();
    writer
        .compaction_basis()
        .catch_up_text_reanalysis(&mut prepared)
        .await
        .unwrap();
    writer.install_text_reanalysis(prepared).await.unwrap();

    let switched = descriptor(&writer);
    assert_eq!(switched.analyzer, Some(spanish));
    assert_eq!(switched.pending_analyzer, None);
    assert!(writer
        .compaction_basis()
        .reanalysis_text_indexes()
        .is_empty());
    // The install raised the storage format for the language analyzer.
    assert!(min_reader(&writer) >= TEXT_LANGUAGE_ANALYZER_FORMAT);
    assert_eq!(search(&writer, TextAnalyzer::Exact, "pensión").await, None);
    // pensión, pension, pensiones, PENSIONES share one stem now (three
    // bodies per round), and so does the catch-up's "Pensionados".
    assert_eq!(
        search(&writer, spanish, "pensiones")
            .await
            .expect("spanish index serves")
            .len(),
        6 * 3 + 1
    );
    // Exactly what CREATE with the Spanish analyzer gives.
    assert_eq!(
        scored(&writer, &texts, spanish).await,
        reference("alter-spanish-ref", &texts, spanish).await
    );

    // The swapped manifest reopens as is.
    let store = writer.manifest_store().store().clone();
    let paths = writer.manifest_store().paths().clone();
    drop(writer);
    let reopened = WriterSession::open(store, paths).await.unwrap();
    assert_eq!(descriptor(&reopened).analyzer, Some(spanish));
}

#[tokio::test]
async fn alter_to_folded_matches_create_folded() {
    let (mut writer, texts) = namespace("alter-folded", exact_index(), 4).await;
    assert_eq!(
        search(&writer, TextAnalyzer::Exact, "pension")
            .await
            .unwrap()
            .len(),
        4
    );
    let (_, change) = writer
        .alter_text_index_analyzer("doc_ft", TextAnalyzer::Folded)
        .await
        .unwrap();
    assert_eq!(change, TextAnalyzerChange::Pending);
    // The embedded path: rebuild in the caller.
    assert!(writer.reanalyze_text_index_now("doc_ft").await.unwrap());
    assert_eq!(descriptor(&writer).analyzer, Some(TextAnalyzer::Folded));
    assert_eq!(descriptor(&writer).pending_analyzer, None);
    // "pensión" and "pension" are one term now.
    assert_eq!(
        search(&writer, TextAnalyzer::Folded, "pension")
            .await
            .unwrap()
            .len(),
        8
    );
    assert_eq!(
        scored(&writer, &texts, TextAnalyzer::Folded).await,
        reference("alter-folded-ref", &texts, TextAnalyzer::Folded).await
    );
    // Nothing is due any more.
    assert!(!writer.reanalyze_text_index_now("doc_ft").await.unwrap());
}

#[tokio::test]
async fn alter_exact_on_a_legacy_index_records_it_and_stops_the_migration() {
    let legacy = TextIndexDescriptor {
        analyzer: None,
        ..TextIndexDescriptor::new("doc_ft".into(), "Doc".into(), vec!["body".into()])
    };
    let (mut writer, _) = namespace("alter-legacy-exact", legacy, 3).await;
    assert_eq!(
        writer.compaction_basis().reanalysis_text_indexes(),
        vec!["doc_ft".to_string()]
    );
    // The background migration to `folded` is in flight.
    let in_flight = writer
        .compaction_basis()
        .prepare_text_reanalysis("doc_ft")
        .await
        .unwrap()
        .expect("legacy index is a candidate");
    assert_eq!(in_flight.target(), TextAnalyzer::Folded);
    let before = generation(&writer).unwrap();

    let (version, change) = writer
        .alter_text_index_analyzer("doc_ft", TextAnalyzer::Exact)
        .await
        .unwrap();
    assert_eq!(change, TextAnalyzerChange::Recorded);
    assert_eq!(descriptor(&writer).analyzer, Some(TextAnalyzer::Exact));
    assert!(!descriptor(&writer).needs_reanalysis());
    // Metadata only: the same generation, segments and signature serve.
    assert_eq!(generation(&writer).unwrap(), before);
    assert!(writer
        .compaction_basis()
        .reanalysis_text_indexes()
        .is_empty());
    assert!(writer
        .compaction_basis()
        .prepare_text_reanalysis("doc_ft")
        .await
        .unwrap()
        .is_none());
    // The migration that was in flight cannot install over the choice.
    let error = writer.install_text_reanalysis(in_flight).await.unwrap_err();
    assert!(matches!(error, Error::Precondition(_)), "{error}");
    assert_eq!(descriptor(&writer).analyzer, Some(TextAnalyzer::Exact));
    assert_eq!(
        search(&writer, TextAnalyzer::Exact, "pensión")
            .await
            .expect("still serves")
            .len(),
        3
    );
    // Asking again: no commit.
    let (again, change) = writer
        .alter_text_index_analyzer("doc_ft", TextAnalyzer::Exact)
        .await
        .unwrap();
    assert_eq!((again, change), (version, TextAnalyzerChange::Unchanged));
}

#[tokio::test]
async fn altering_back_to_the_serving_analyzer_cancels_a_pending_change() {
    let (mut writer, _) = namespace("alter-cancel", exact_index(), 2).await;
    writer
        .alter_text_index_analyzer("doc_ft", TextAnalyzer::English)
        .await
        .unwrap();
    let prepared = writer
        .compaction_basis()
        .prepare_text_reanalysis("doc_ft")
        .await
        .unwrap()
        .expect("candidate");
    // A second ALTER to another analyzer replaces the pending one ...
    let (_, change) = writer
        .alter_text_index_analyzer("doc_ft", TextAnalyzer::Folded)
        .await
        .unwrap();
    assert_eq!(change, TextAnalyzerChange::Pending);
    assert_eq!(
        descriptor(&writer).pending_analyzer,
        Some(TextAnalyzer::Folded)
    );
    // ... and the rebuild for the first one cannot install.
    let error = writer.install_text_reanalysis(prepared).await.unwrap_err();
    assert!(matches!(error, Error::Precondition(_)), "{error}");
    // Back to what it serves: the pending change is cancelled.
    let (_, change) = writer
        .alter_text_index_analyzer("doc_ft", TextAnalyzer::Exact)
        .await
        .unwrap();
    assert_eq!(change, TextAnalyzerChange::Recorded);
    assert_eq!(descriptor(&writer).pending_analyzer, None);
    assert_eq!(descriptor(&writer).analyzer, Some(TextAnalyzer::Exact));
    assert!(writer
        .compaction_basis()
        .reanalysis_text_indexes()
        .is_empty());
}

#[tokio::test]
async fn an_index_not_serving_yet_switches_at_once() {
    // Data first, then the index: it stays BUILDING until a base is built.
    let mut writer = open("alter-building").await;
    for body in BODIES {
        writer
            .upsert_node("Doc", NodeId::new(), &doc(body))
            .unwrap();
    }
    writer.commit_batch().await.unwrap();
    writer.flush(schema()).await.unwrap();
    writer
        .register_text_index(exact_index(), false)
        .await
        .unwrap();
    writer.flush(schema()).await.unwrap();
    let active = generation(&writer).is_some_and(|state| {
        !state.segments.is_empty()
            && state.status == namidb_storage::search_lsm::SearchLsmStatus::Active
    });
    assert!(!active, "{:?}", generation(&writer));
    let (_, change) = writer
        .alter_text_index_analyzer("doc_ft", TextAnalyzer::English)
        .await
        .unwrap();
    assert_eq!(change, TextAnalyzerChange::Switched);
    assert_eq!(descriptor(&writer).analyzer, Some(TextAnalyzer::English));
    assert_eq!(descriptor(&writer).pending_analyzer, None);
    assert!(generation(&writer).is_none());
    // The language analyzer is in use: the format is raised in that commit.
    assert!(min_reader(&writer) >= TEXT_LANGUAGE_ANALYZER_FORMAT);
    // The build starts over with the new analyzer.
    writer.compact_l0(&schema()).await.unwrap();
    assert_eq!(
        search(&writer, TextAnalyzer::English, "work")
            .await
            .expect("built with the new analyzer")
            .len(),
        1
    );
    // Back to `folded` before it serves again relaxes the format.
    let mut writer2 = open("alter-building-relax").await;
    writer2
        .register_text_index(
            TextIndexDescriptor::with_analyzer(
                "doc_ft".into(),
                "Doc".into(),
                vec!["body".into()],
                TextAnalyzer::Spanish,
            ),
            false,
        )
        .await
        .unwrap();
    assert!(min_reader(&writer2) >= TEXT_LANGUAGE_ANALYZER_FORMAT);
    let (_, change) = writer2
        .alter_text_index_analyzer("doc_ft", TextAnalyzer::Folded)
        .await
        .unwrap();
    assert_eq!(change, TextAnalyzerChange::Switched);
    assert!(min_reader(&writer2) < TEXT_LANGUAGE_ANALYZER_FORMAT);
}

#[tokio::test]
async fn a_pending_alter_survives_a_reopen() {
    let (mut writer, texts) = namespace("alter-reopen", exact_index(), 3).await;
    writer
        .alter_text_index_analyzer("doc_ft", TextAnalyzer::Folded)
        .await
        .unwrap();
    let store = writer.manifest_store().store().clone();
    let paths = writer.manifest_store().paths().clone();
    drop(writer);
    let mut writer = WriterSession::open(store, paths).await.unwrap();
    assert_eq!(
        descriptor(&writer).pending_analyzer,
        Some(TextAnalyzer::Folded)
    );
    assert!(search(&writer, TextAnalyzer::Exact, "pensión")
        .await
        .is_some());
    let prepared = writer
        .compaction_basis()
        .prepare_text_reanalysis("doc_ft")
        .await
        .unwrap()
        .expect("still a candidate after the reopen");
    assert_eq!(prepared.target(), TextAnalyzer::Folded);
    writer.install_text_reanalysis(prepared).await.unwrap();
    assert_eq!(
        scored(&writer, &texts, TextAnalyzer::Folded).await,
        reference("alter-reopen-ref", &texts, TextAnalyzer::Folded).await
    );
}

#[tokio::test]
async fn altering_a_missing_index_fails_like_drop() {
    let mut writer = open("alter-missing").await;
    let error = writer
        .alter_text_index_analyzer("nope", TextAnalyzer::Folded)
        .await
        .unwrap_err();
    let drop_error = writer.drop_text_index("nope", false).await.unwrap_err();
    assert!(matches!(error, Error::Precondition(_)), "{error}");
    assert_eq!(error.to_string(), drop_error.to_string());
}

/// The 3.7.0 shape of a full-text descriptor on disk: what that release
/// reads and writes back (it has no `pending_analyzer`).
#[derive(serde::Deserialize, serde::Serialize)]
struct Descriptor37 {
    name: String,
    label: String,
    properties: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    analyzer: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    language: Option<String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    stopwords: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    stopword_gaps: bool,
}

#[test]
fn a_manifest_rewritten_by_37_drops_the_pending_change_cleanly() {
    let spanish = TextAnalyzer::SpanishStopwordGaps;
    for serving in [None, Some(TextAnalyzer::Exact), Some(TextAnalyzer::English)] {
        let descriptor = TextIndexDescriptor {
            analyzer: serving,
            pending_analyzer: Some(spanish),
            ..TextIndexDescriptor::new("doc_ft".into(), "Doc".into(), vec!["body".into()])
        };
        let json = serde_json::to_value(&descriptor).unwrap();
        assert_eq!(json["pending_analyzer"], "spanish_stopword_gaps");
        // 3.8 reads its own output back.
        let back: TextIndexDescriptor = serde_json::from_value(json.clone()).unwrap();
        assert_eq!(back, descriptor);
        // 3.7.0 parses it (the field is unknown to it, not an error) and
        // drops the field when it rewrites the manifest ...
        let old: Descriptor37 = serde_json::from_value(json).unwrap();
        let rewritten = serde_json::to_value(&old).unwrap();
        assert!(rewritten.get("pending_analyzer").is_none());
        // ... which only cancels the pending change: the serving analyzer
        // is intact.
        let after: TextIndexDescriptor = serde_json::from_value(rewritten).unwrap();
        assert_eq!(after.analyzer, serving);
        assert_eq!(after.pending_analyzer, None);
        assert_eq!(after.needs_reanalysis(), serving.is_none());
    }
    // No pending change: the field is not written at all.
    let plain = TextIndexDescriptor::new("doc_ft".into(), "Doc".into(), vec!["body".into()]);
    assert!(serde_json::to_value(&plain)
        .unwrap()
        .get("pending_analyzer")
        .is_none());
}

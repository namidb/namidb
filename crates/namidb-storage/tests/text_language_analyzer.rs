//! Full-text indexes with a language (stemming) analyzer: inflected and
//! accent-free queries find the documents through the compacted index (and
//! a fresh, unflushed document through the freshness merge when the index
//! answers); the analyzer survives a reopen; and only a namespace that
//! created such an index is raised to the storage format a 3.5.x release
//! refuses, while the stored descriptor stays parseable by that release.
#![cfg(feature = "text-index")]

use std::collections::BTreeMap;
use std::sync::Arc;

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::schema::{DataType, LabelDef, PropertyDef, Schema, SchemaBuilder};
use namidb_core::value::Value as CoreValue;
use namidb_storage::format::{ensure_readable, NEWEST_STORAGE_FORMAT_VERSION};
use namidb_storage::manifest::TextIndexDescriptor;
use namidb_storage::text::{parse_query_with, TextAnalyzer};
use namidb_storage::{NamespacePaths, NodeWriteRecord, WriterSession, STORAGE_FORMAT_VERSION};
use object_store::memory::InMemory;
use object_store::{ObjectStore, ObjectStoreExt};
use serde::Deserialize;

const BODIES: &[&str] = &[
    "Requisitos de las jubilaciones anticipadas de los trabajadores",
    "La pensión de vejez se calcula sobre el último sueldo",
    "Derechos del beneficiario y de las beneficiarias",
    "Plazos procesales y recursos",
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
            Some(50),
        )
        .await
        .unwrap()
}

fn hits(found: &Option<Vec<(NodeId, f64)>>) -> Vec<NodeId> {
    let mut ids: Vec<NodeId> = found
        .as_ref()
        .expect("the index serves its own analyzer")
        .iter()
        .map(|(id, _)| *id)
        .collect();
    ids.sort();
    ids
}

async fn namespace(
    name: &str,
    analyzer: TextAnalyzer,
) -> (
    Arc<dyn ObjectStore>,
    NamespacePaths,
    WriterSession,
    Vec<NodeId>,
) {
    // Node key columns (format 4) have their own gate, tested in
    // node_key_columns.rs; the stamps checked here are the analyzer's.
    namidb_storage::sst::nodes::property_pages::set_node_key_columns_for_tests(Some(false));
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = NamespacePaths::new("tenants", NamespaceId::new(name).unwrap());
    let mut writer = WriterSession::open(store.clone(), paths.clone())
        .await
        .unwrap();
    let descriptor = TextIndexDescriptor::with_analyzer(
        "doc_ft".into(),
        "Doc".into(),
        vec!["body".into()],
        analyzer,
    );
    writer.register_text_index(descriptor, false).await.unwrap();
    let mut ids = Vec::new();
    for body in BODIES {
        let id = NodeId::new();
        writer.upsert_node("Doc", id, &doc(body)).unwrap();
        ids.push(id);
    }
    writer.commit_batch().await.unwrap();
    // The persistent index answers once the corpus is in a compacted base.
    writer.flush(schema()).await.unwrap();
    writer.compact_l0(&schema()).await.unwrap();
    (store, paths, writer, ids)
}

/// The 3.5.5 shape of a full-text descriptor: what that release parses.
#[derive(Deserialize)]
#[allow(dead_code)]
struct Descriptor355 {
    name: String,
    label: String,
    properties: Vec<String>,
    #[serde(default)]
    analyzer: Option<Analyzer355>,
}

#[derive(Deserialize, Debug, PartialEq)]
#[serde(rename_all = "snake_case")]
enum Analyzer355 {
    Exact,
    Folded,
}

async fn head_json(
    store: &Arc<dyn ObjectStore>,
    paths: &NamespacePaths,
    writer: &WriterSession,
) -> serde_json::Value {
    let path = paths.manifest_version(writer.current_manifest().version);
    let body = store.get(&path).await.unwrap().bytes().await.unwrap();
    serde_json::from_slice(&body).unwrap()
}

#[tokio::test]
async fn spanish_index_matches_inflections_accents_and_prefixes() {
    let (store, paths, mut writer, ids) = namespace("doc-ns", TextAnalyzer::Spanish).await;

    let check = |found: Option<Vec<(NodeId, f64)>>, expected: &[usize], what: &str| {
        let mut want: Vec<NodeId> = expected.iter().map(|&i| ids[i]).collect();
        want.sort();
        assert_eq!(hits(&found), want, "{what}");
    };
    // Singular / plural / accents / case.
    check(
        search(&writer, TextAnalyzer::Spanish, "jubilación").await,
        &[0],
        "singular",
    );
    check(
        search(&writer, TextAnalyzer::Spanish, "JUBILACION").await,
        &[0],
        "no accent",
    );
    check(
        search(&writer, TextAnalyzer::Spanish, "pensiones").await,
        &[1],
        "plural",
    );
    check(
        search(&writer, TextAnalyzer::Spanish, "trabajador").await,
        &[0],
        "noun",
    );
    check(
        search(&writer, TextAnalyzer::Spanish, "beneficiaria").await,
        &[2],
        "gender",
    );
    check(
        search(&writer, TextAnalyzer::Spanish, "derecho").await,
        &[2],
        "plural doc",
    );
    // Prefixes keep working, stemmed like the words they start.
    check(
        search(&writer, TextAnalyzer::Spanish, "jubila*").await,
        &[0],
        "prefix",
    );
    check(
        search(&writer, TextAnalyzer::Spanish, "pensio*").await,
        &[1],
        "prefix 2",
    );
    // An inflected phrase.
    check(
        search(&writer, TextAnalyzer::Spanish, "\"jubilación anticipada\"").await,
        &[0],
        "phrase",
    );
    // The folded analyzer does not answer from a Spanish index.
    assert_eq!(search(&writer, TextAnalyzer::Folded, "pension").await, None);

    // A fresh, unflushed document: when the index answers, it is analysed
    // with the same rules (otherwise the caller falls back to the exact scan).
    let fresh = NodeId::new();
    writer
        .upsert_node("Doc", fresh, &doc("Solicitó la jubilación"))
        .unwrap();
    writer.commit_batch().await.unwrap();
    if let Some(rows) = search(&writer, TextAnalyzer::Spanish, "jubilaciones").await {
        let mut got: Vec<NodeId> = rows.iter().map(|(id, _)| *id).collect();
        got.sort();
        let mut want = vec![ids[0], fresh];
        want.sort();
        assert_eq!(got, want, "fresh document");
    }

    // Only this namespace needs a 3.6 reader; the descriptor still parses as
    // 3.5.5 parsed it, so 3.5.5 refuses the namespace by its stamp.
    let stamp = writer
        .current_manifest()
        .storage_format
        .clone()
        .expect("stamped");
    assert_eq!(stamp.min_reader_version, 3);
    assert_eq!(stamp.min_writer_version, 3);
    assert!(stamp.min_reader_version > STORAGE_FORMAT_VERSION);
    assert!(stamp.min_reader_version <= NEWEST_STORAGE_FORMAT_VERSION);
    ensure_readable(writer.current_manifest()).unwrap();
    let json = head_json(&store, &paths, &writer).await;
    let stored = &json["text_indexes"][0];
    assert_eq!(stored["analyzer"], "folded");
    assert_eq!(stored["language"], "spanish");
    assert!(stored.get("stopwords").is_none());
    let old: Descriptor355 = serde_json::from_value(stored.clone()).unwrap();
    assert_eq!(old.analyzer, Some(Analyzer355::Folded));
    assert_eq!(json["storage_format"]["min_reader_version"], 3);

    // A reopen keeps the analyzer and keeps serving.
    drop(writer);
    let reopened = WriterSession::open(store, paths).await.unwrap();
    assert_eq!(
        reopened.current_manifest().text_indexes[0].analyzer,
        Some(TextAnalyzer::Spanish)
    );
    let after = search(&reopened, TextAnalyzer::Spanish, "jubilacion").await;
    if let Some(rows) = after {
        assert!(rows.iter().any(|(id, _)| *id == ids[0]), "reopen");
    }
}

#[tokio::test]
async fn folded_and_stopword_indexes() {
    // A folded index leaves the namespace on the 3.5.x format.
    let (_store, _paths, writer, _ids) = namespace("folded-ns", TextAnalyzer::Folded).await;
    let stamp = writer.current_manifest().storage_format.clone().unwrap();
    assert_eq!(stamp.min_reader_version, STORAGE_FORMAT_VERSION);
    assert_eq!(stamp.version, STORAGE_FORMAT_VERSION);
    let json = serde_json::to_value(&writer.current_manifest().text_indexes[0]).unwrap();
    assert!(json.get("language").is_none());
    // Stemming is not applied there.
    let found = search(&writer, TextAnalyzer::Folded, "jubilacion").await;
    assert!(hits(&found).is_empty());

    // Stop words: a query of stop words alone matches nothing; the rest
    // still matches, and the descriptor records the choice.
    let (_store, _paths, writer, ids) = namespace("stop-ns", TextAnalyzer::SpanishStopwords).await;
    let json = serde_json::to_value(&writer.current_manifest().text_indexes[0]).unwrap();
    assert_eq!(json["stopwords"], true);
    let back: TextIndexDescriptor = serde_json::from_value(json).unwrap();
    assert_eq!(back.analyzer, Some(TextAnalyzer::SpanishStopwords));
    let none = search(&writer, TextAnalyzer::SpanishStopwords, "de las").await;
    assert!(none.as_ref().is_none_or(|rows| rows.is_empty()));
    let found = search(
        &writer,
        TextAnalyzer::SpanishStopwords,
        "\"pensión de vejez\"",
    )
    .await;
    assert_eq!(hits(&found), vec![ids[1]]);
}

/// Dropping the last language-analyzer index returns the namespace to the
/// 3.5.x format in the same commit, so a rollback to 3.5.5 can serve it
/// again; a folded index left behind does not hold the raise.
#[tokio::test]
async fn dropping_the_last_language_index_lowers_the_format_again() {
    let (store, paths, mut writer, _ids) = namespace("drop-ns", TextAnalyzer::Spanish).await;
    let folded = TextIndexDescriptor::with_analyzer(
        "note_folded".into(),
        "Note".into(),
        vec!["body".into()],
        TextAnalyzer::Folded,
    );
    writer.register_text_index(folded, false).await.unwrap();
    let stamp = writer.current_manifest().storage_format.clone().unwrap();
    assert_eq!(stamp.min_reader_version, 3);

    writer.drop_text_index("doc_ft", false).await.unwrap();
    let manifest = writer.current_manifest();
    assert_eq!(namidb_storage::format::required_feature_format(manifest), 0);
    let stamp = manifest.storage_format.clone().unwrap();
    assert_eq!(
        stamp.min_reader_version, STORAGE_FORMAT_VERSION,
        "{stamp:?}"
    );
    assert_eq!(
        stamp.min_writer_version, STORAGE_FORMAT_VERSION,
        "{stamp:?}"
    );
    assert_eq!(stamp.version, STORAGE_FORMAT_VERSION, "{stamp:?}");
    let json = head_json(&store, &paths, &writer).await;
    assert_eq!(json["storage_format"]["min_reader_version"], 2);
    assert_eq!(json["storage_format"]["min_writer_version"], 2);

    // Later commits keep the base format, and the namespace still works.
    writer
        .upsert_node("Doc", NodeId::new(), &doc("Otro documento"))
        .unwrap();
    writer.commit_batch().await.unwrap();
    let stamp = writer.current_manifest().storage_format.clone().unwrap();
    assert_eq!(stamp.min_reader_version, STORAGE_FORMAT_VERSION);

    // A new language index raises it again.
    let again = TextIndexDescriptor::with_analyzer(
        "note_en".into(),
        "Note".into(),
        vec!["text".into()],
        TextAnalyzer::English,
    );
    writer.register_text_index(again, false).await.unwrap();
    let stamp = writer.current_manifest().storage_format.clone().unwrap();
    assert_eq!(stamp.min_reader_version, 3);
}

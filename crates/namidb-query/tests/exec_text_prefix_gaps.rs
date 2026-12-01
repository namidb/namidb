//! `CALL search.bm25` under the language analyzers (3.6 c-text):
//!
//! - a trailing-`*` prefix whose own stem is longer than the stems of the
//!   words it starts (`jubilacio*` → `jubilaci`, indexed `jubil`; `runn*`,
//!   `connecti*`) still finds those words;
//! - with `stopwords: true`, a quoted phrase keeps the distance of a removed
//!   stop word, so `"pensión de vejez"` no longer matches `pensión vejez`.
//!
//! Every query is answered three ways and must agree exactly (ids and
//! scores): the flat scan over an unflushed corpus, the compacted index, and
//! the index plus the freshness merge of an unflushed document (against a
//! flat scan of the same corpus).
#![cfg(feature = "text-index")]

use std::collections::BTreeMap;
use std::sync::Arc;

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::schema::{DataType, LabelDef, PropertyDef, Schema, SchemaBuilder};
use namidb_storage::manifest::TextIndexDescriptor;
use namidb_storage::text::{parse_query_with, TextAnalyzer};
use namidb_storage::{NamespacePaths, NodeWriteRecord, WriterSession};
use object_store::memory::InMemory;

use namidb_query::{execute, lower, parse, Params, RuntimeValue};

const SPANISH: &[&str] = &[
    "Requisitos de las jubilaciones anticipadas de los trabajadores",
    "La pensión de vejez se calcula sobre el último sueldo",
    "pensión vejez y otros beneficios",
    "Pensión, de la vejez, y de la invalidez",
    "El trabajador solicitó su jubilación",
    "Plazos procesales y recursos de apelación",
];
const SPANISH_FRESH: &str = "Jubilaciones y pensión de vejez anticipada";
const SPANISH_QUERIES: &[&str] = &[
    "jubilacio*",
    "jubila*",
    "trabajad*",
    "apelacio*",
    "\"pensión de vejez\"",
    "\"pensión de la vejez\"",
    "pensión vejez",
    "\"jubilaciones anticipadas\" pensio*",
];

const ENGLISH: &[&str] = &[
    "The runners were running in the park",
    "A connection between the connecting nodes",
    "State of the art connections",
    "state art",
    "I run every day",
];
const ENGLISH_FRESH: &str = "Running connections in the state of the art";
const ENGLISH_QUERIES: &[&str] = &[
    "runn*",
    "connecti*",
    "\"state of the art\"",
    "\"the state\" art",
    "happi* run",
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

async fn search(writer: &WriterSession, query: &str) -> Vec<(NodeId, f64)> {
    let snap = writer.snapshot();
    let mut params = Params::new();
    params.insert("q".into(), RuntimeValue::String(query.into()));
    let plan = lower(
        &parse(
            "CALL search.bm25({label: 'Doc', text_property: 'body', query: $q, k: 50}) \
             YIELD node, score RETURN node, score",
        )
        .unwrap(),
    )
    .unwrap();
    let mut rows: Vec<(NodeId, f64)> = execute(&plan, &snap, &params)
        .await
        .unwrap()
        .iter()
        .map(|row| {
            let id = match row.get("node") {
                Some(RuntimeValue::Node(n)) => n.id,
                other => panic!("node: {other:?}"),
            };
            let score = match row.get("score") {
                Some(RuntimeValue::Float(s)) => *s,
                other => panic!("score: {other:?}"),
            };
            (id, score)
        })
        .collect();
    rows.sort_by_key(|a| a.0);
    rows
}

fn record(body: &str) -> NodeWriteRecord {
    let mut properties = BTreeMap::new();
    properties.insert(
        "body".to_string(),
        namidb_core::Value::Str(body.to_string()),
    );
    NodeWriteRecord {
        properties,
        schema_version: 1,
        ..Default::default()
    }
}

async fn namespace(name: &str, analyzer: TextAnalyzer) -> WriterSession {
    let paths = NamespacePaths::new("tenants", NamespaceId::new(name).unwrap());
    let mut writer = WriterSession::open(Arc::new(InMemory::new()), paths)
        .await
        .unwrap();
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
    writer
}

async fn insert(writer: &mut WriterSession, bodies: &[&str], ids: &[NodeId]) {
    for (body, id) in bodies.iter().zip(ids) {
        writer.upsert_node("Doc", *id, &record(body)).unwrap();
    }
    writer.commit_batch().await.unwrap();
}

fn assert_same(what: &str, query: &str, got: &[(NodeId, f64)], want: &[(NodeId, f64)]) {
    let got_ids: Vec<NodeId> = got.iter().map(|(id, _)| *id).collect();
    let want_ids: Vec<NodeId> = want.iter().map(|(id, _)| *id).collect();
    assert_eq!(got_ids, want_ids, "{what}: {query}");
    for ((_, a), (_, b)) in got.iter().zip(want) {
        assert!((a - b).abs() < 1e-9, "{what}: {query}: {a} vs {b}");
    }
}

/// Runs `queries` over `bodies` with `analyzer` through the flat scan, the
/// compacted index and the index plus a fresh document, asserting they
/// agree, and returns the flat answers (as indexes into `bodies`).
async fn differential(
    name: &str,
    analyzer: TextAnalyzer,
    bodies: &[&str],
    fresh: &str,
    queries: &[&str],
) -> Vec<Vec<usize>> {
    let ids: Vec<NodeId> = bodies.iter().map(|_| NodeId::new()).collect();
    let fresh_id = NodeId::new();
    let mut writer = namespace(name, analyzer).await;
    insert(&mut writer, bodies, &ids).await;

    let mut flat = Vec::new();
    for query in queries {
        flat.push(search(&writer, query).await);
    }

    writer.flush(schema()).await.unwrap();
    writer.compact_l0(&schema()).await.unwrap();
    for query in queries {
        assert!(
            writer
                .snapshot()
                .text_search(
                    "doc_ft",
                    "Doc",
                    &parse_query_with(analyzer, query),
                    Some(50)
                )
                .await
                .unwrap()
                .is_some(),
            "{analyzer:?}: the compacted index serves {query}"
        );
    }
    for (query, flat) in queries.iter().zip(&flat) {
        assert_same("index vs flat", query, &search(&writer, query).await, flat);
    }

    // An unflushed document on top of the index, against a flat scan of the
    // same corpus in a namespace that never compacted.
    insert(&mut writer, &[fresh], &[fresh_id]).await;
    let mut reference = namespace(&format!("{name}-flat"), analyzer).await;
    insert(&mut reference, bodies, &ids).await;
    insert(&mut reference, &[fresh], &[fresh_id]).await;
    for query in queries {
        assert_same(
            "index+fresh vs flat",
            query,
            &search(&writer, query).await,
            &search(&reference, query).await,
        );
    }

    flat.iter()
        .map(|rows| {
            let mut found: Vec<usize> = rows
                .iter()
                .map(|(id, _)| ids.iter().position(|i| i == id).unwrap())
                .collect();
            found.sort();
            found
        })
        .collect()
}

#[tokio::test]
async fn spanish_prefixes_and_stopword_gaps_agree_on_every_path() {
    let plain = differential(
        "c-text-es",
        TextAnalyzer::Spanish,
        SPANISH,
        SPANISH_FRESH,
        SPANISH_QUERIES,
    )
    .await;
    // VHT-5: the stem of `jubilacio` is `jubilaci`, the indexed one `jubil`.
    assert_eq!(plain[0], vec![0, 4], "jubilacio*");
    assert_eq!(plain[1], vec![0, 4], "jubila*");
    assert_eq!(plain[2], vec![0, 4], "trabajad*");
    assert_eq!(plain[3], vec![5], "apelacio*");
    // Without stop-word removal the phrase is literal.
    assert_eq!(plain[4], vec![1], "\"pensión de vejez\"");
    assert_eq!(plain[5], vec![3], "\"pensión de la vejez\"");
    assert_eq!(plain[6], vec![1, 2, 3], "pensión vejez");

    let gaps = TextAnalyzer::Spanish
        .with_stopwords_and_gaps(true, true)
        .unwrap();
    assert_eq!(gaps, TextAnalyzer::SpanishStopwordGaps);
    let gapped = differential(
        "c-text-es-gaps",
        gaps,
        SPANISH,
        SPANISH_FRESH,
        SPANISH_QUERIES,
    )
    .await;
    assert_eq!(gapped[0], vec![0, 4], "jubilacio* (stop words)");
    // VHT-7: one stop word between `pensión` and `vejez`, as typed. Not doc
    // 2 (no stop word) nor doc 3 (two of them).
    assert_eq!(gapped[4], vec![1], "\"pensión de vejez\" (stop words)");
    // Any one stop word fills a gap, like Lucene's position gaps; two need two.
    assert_eq!(gapped[5], vec![3], "\"pensión de la vejez\" (stop words)");
    assert_eq!(gapped[6], vec![1, 2, 3], "pensión vejez (stop words)");

    // The 3.6-rc stop-word analyzer, which an index created with it keeps:
    // the phrase still matches across a removed stop word there.
    let legacy = differential(
        "c-text-es-legacy",
        TextAnalyzer::SpanishStopwords,
        SPANISH,
        SPANISH_FRESH,
        SPANISH_QUERIES,
    )
    .await;
    assert_eq!(legacy[4], vec![1, 2, 3], "legacy renumbered positions");
}

#[tokio::test]
async fn english_prefixes_and_stopword_gaps_agree_on_every_path() {
    let plain = differential(
        "c-text-en",
        TextAnalyzer::English,
        ENGLISH,
        ENGLISH_FRESH,
        ENGLISH_QUERIES,
    )
    .await;
    // `runn` stems to itself; `running` is indexed as `run`.
    assert_eq!(plain[0], vec![0, 4], "runn*");
    assert_eq!(plain[1], vec![1, 2], "connecti*");
    assert_eq!(plain[2], vec![2], "\"state of the art\"");

    let gaps = TextAnalyzer::English
        .with_stopwords_and_gaps(true, true)
        .unwrap();
    assert_eq!(gaps, TextAnalyzer::EnglishStopwordGaps);
    let gapped = differential(
        "c-text-en-gaps",
        gaps,
        ENGLISH,
        ENGLISH_FRESH,
        ENGLISH_QUERIES,
    )
    .await;
    assert_eq!(gapped[0], vec![0, 4], "runn* (stop words)");
    assert_eq!(gapped[1], vec![1, 2], "connecti* (stop words)");
    // Not `state art`.
    assert_eq!(gapped[2], vec![2], "\"state of the art\" (stop words)");

    let legacy = differential(
        "c-text-en-legacy",
        TextAnalyzer::EnglishStopwords,
        ENGLISH,
        ENGLISH_FRESH,
        ENGLISH_QUERIES,
    )
    .await;
    assert_eq!(legacy[2], vec![2, 3], "legacy renumbered positions");
}

#[test]
fn stopword_gap_descriptor_round_trips_and_old_descriptors_keep_their_analyzer() {
    let descriptor = TextIndexDescriptor::with_analyzer(
        "doc_ft".into(),
        "Doc".into(),
        vec!["body".into()],
        TextAnalyzer::SpanishStopwordGaps,
    );
    let json = serde_json::to_value(&descriptor).unwrap();
    // Only `exact` / `folded` ever reach the field older releases parse.
    assert_eq!(json["analyzer"], "folded");
    assert_eq!(json["language"], "spanish");
    assert_eq!(json["stopwords"], true);
    assert_eq!(json["stopword_gaps"], true);
    let back: TextIndexDescriptor = serde_json::from_value(json.clone()).unwrap();
    assert_eq!(back.analyzer, Some(TextAnalyzer::SpanishStopwordGaps));

    // A descriptor written before the gaps existed keeps its analyzer.
    let mut old = json;
    old.as_object_mut().unwrap().remove("stopword_gaps");
    let back: TextIndexDescriptor = serde_json::from_value(old).unwrap();
    assert_eq!(back.analyzer, Some(TextAnalyzer::SpanishStopwords));
    let legacy = serde_json::to_value(&back).unwrap();
    assert!(legacy.get("stopword_gaps").is_none());

    // The other analyzers never write the field.
    for analyzer in [
        TextAnalyzer::Folded,
        TextAnalyzer::English,
        TextAnalyzer::EnglishStopwords,
    ] {
        let json = serde_json::to_value(TextIndexDescriptor::with_analyzer(
            "ix".into(),
            "Doc".into(),
            vec!["body".into()],
            analyzer,
        ))
        .unwrap();
        assert!(json.get("stopword_gaps").is_none(), "{analyzer:?}");
    }
}

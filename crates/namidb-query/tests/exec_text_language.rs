//! `CALL search.bm25` over a full-text index with the Spanish analyzer:
//! inflected, accent-free and prefix queries find the same documents with
//! the same scores whether the exact flat scan (unflushed corpus) or the
//! persistent index (flushed and compacted) answers.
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

const BODIES: &[&str] = &[
    "Requisitos de las jubilaciones anticipadas de los trabajadores",
    "La pensión de vejez se calcula sobre el último sueldo",
    "Derechos del beneficiario y de las beneficiarias",
    "Plazos procesales y recursos de apelación",
    "El trabajador solicitó su jubilación",
];

const QUERIES: &[&str] = &[
    "jubilación",
    "JUBILACIONES",
    "pensiones vejez",
    "trabajadores",
    "beneficiaria derecho",
    "jubila*",
    "\"jubilaciones anticipadas\"",
    "apelaciones",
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
    rows.sort_by(|a, b| a.0.cmp(&b.0));
    rows
}

#[tokio::test]
async fn spanish_index_and_flat_scan_agree() {
    let paths = NamespacePaths::new("tenants", NamespaceId::new("text-es").unwrap());
    let mut writer = WriterSession::open(Arc::new(InMemory::new()), paths)
        .await
        .unwrap();
    writer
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
    let mut ids = Vec::new();
    for body in BODIES {
        let id = NodeId::new();
        let mut properties = BTreeMap::new();
        properties.insert(
            "body".to_string(),
            namidb_core::Value::Str(body.to_string()),
        );
        let record = NodeWriteRecord {
            properties,
            schema_version: 1,
            ..Default::default()
        };
        writer.upsert_node("Doc", id, &record).unwrap();
        ids.push(id);
    }
    writer.commit_batch().await.unwrap();

    let mut flat = Vec::new();
    for query in QUERIES {
        flat.push(search(&writer, query).await);
    }
    let expect = |found: &[(NodeId, f64)], docs: &[usize], query: &str| {
        let mut want: Vec<NodeId> = docs.iter().map(|&i| ids[i]).collect();
        want.sort();
        let got: Vec<NodeId> = found.iter().map(|(id, _)| *id).collect();
        assert_eq!(got, want, "{query}");
    };
    expect(&flat[0], &[0, 4], "jubilación");
    expect(&flat[1], &[0, 4], "JUBILACIONES");
    expect(&flat[2], &[1], "pensiones vejez");
    expect(&flat[3], &[0, 4], "trabajadores");
    expect(&flat[4], &[2], "beneficiaria derecho");
    expect(&flat[5], &[0, 4], "jubila*");
    expect(&flat[6], &[0], "phrase");
    expect(&flat[7], &[3], "apelaciones");

    writer.flush(schema()).await.unwrap();
    writer.compact_l0(&schema()).await.unwrap();
    assert!(
        writer
            .snapshot()
            .text_search(
                "doc_ft",
                "Doc",
                &parse_query_with(TextAnalyzer::Spanish, "jubilación"),
                Some(50)
            )
            .await
            .unwrap()
            .is_some(),
        "the compacted index serves Spanish queries"
    );
    for (query, flat) in QUERIES.iter().zip(&flat) {
        let indexed = search(&writer, query).await;
        assert_eq!(indexed.len(), flat.len(), "{query}");
        for ((a, sa), (b, sb)) in indexed.iter().zip(flat) {
            assert_eq!(a, b, "{query}");
            assert!((sa - sb).abs() < 1e-9, "{query}: {sa} vs {sb}");
        }
    }
}

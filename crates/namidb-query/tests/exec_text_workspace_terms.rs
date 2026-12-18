//! 3.8: a full-text search whose term statistics do not fit the search
//! workspace answers from the exact flat scan, as 3.7 did (an earlier 3.8
//! build refused it with `query_too_expensive`), with the flat scan's
//! scores on every layout.
//!
//! This file holds one test so the process-wide workspace is its own: a
//! 1 MiB workspace holds the statistics of about 5,400 terms (192 bytes
//! each), and the query names 6,000; documents are capped at 4 KiB so the
//! exact scan's own reservation fits it.

#![cfg(all(feature = "text-index", feature = "vector-index"))]

use std::collections::BTreeMap;
use std::sync::Arc;

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::schema::{DataType, LabelDef, PropertyDef, Schema, SchemaBuilder};
use namidb_core::value::Value as CoreValue;
use namidb_query::{
    execute, lower, optimize, parse, ExecError, Params, RuntimeValue, StatsCatalog,
};
use namidb_storage::manifest::TextIndexDescriptor;
use namidb_storage::{NamespacePaths, NodeWriteRecord, Snapshot, WriterSession};
use object_store::memory::InMemory;
use object_store::ObjectStore;

const LABEL: &str = "Passage";
const INDEX: &str = "passage_text";
const DOCS: u64 = 1_200;
const COMMON: u64 = 40;
const VOCABULARY: u64 = 500;

fn schema() -> Schema {
    SchemaBuilder::new()
        .label(LabelDef {
            name: LABEL.into(),
            properties: vec![PropertyDef::new("body", DataType::Utf8, true).unwrap()],
        })
        .unwrap()
        .build()
}

fn mix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// About half common words (`c<i>`), the rest content words (`w<i>`) whose
/// frequency falls with `i`.
fn text(doc: u64) -> String {
    let len = 20 + mix(doc) % 40;
    (0..len)
        .map(|position| {
            let seed = doc * 1_000 + position;
            if mix(seed ^ 1) % 100 < 45 {
                format!("c{}", mix(seed ^ 2) % COMMON)
            } else {
                let a = mix(seed ^ 3) % VOCABULARY;
                let b = mix(seed ^ 4) % VOCABULARY;
                format!("w{}", a * b / VOCABULARY)
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn record(doc: u64) -> NodeWriteRecord {
    record_with(text(doc))
}

fn record_with(body: String) -> NodeWriteRecord {
    let mut properties = BTreeMap::new();
    properties.insert("body".into(), CoreValue::Str(body));
    NodeWriteRecord {
        properties,
        schema_version: 1,
        ..Default::default()
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Layout {
    Flat,
    Ft4Base,
    Ft4Segments,
}

async fn writer(name: &str, layout: Layout) -> WriterSession {
    writer_of(name, layout, record).await
}

async fn writer_of(
    name: &str,
    layout: Layout,
    record: fn(u64) -> NodeWriteRecord,
) -> WriterSession {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = NamespacePaths::new("tenants", NamespaceId::new(name).unwrap());
    let mut writer = WriterSession::open(store, paths).await.unwrap();
    if layout != Layout::Flat {
        writer
            .register_text_index(
                TextIndexDescriptor::new(INDEX.into(), LABEL.into(), vec!["body".into()]),
                false,
            )
            .await
            .unwrap();
    }
    let first = if layout == Layout::Ft4Segments {
        DOCS * 2 / 3
    } else {
        DOCS
    };
    for doc in 0..first {
        writer
            .upsert_node(LABEL, NodeId::new(), &record(doc))
            .unwrap();
    }
    writer.commit_batch().await.unwrap();
    writer.flush(schema()).await.unwrap();
    writer.compact_l0(&schema()).await.unwrap();
    if layout == Layout::Ft4Segments {
        for doc in first..DOCS {
            writer
                .upsert_node(LABEL, NodeId::new(), &record(doc))
                .unwrap();
        }
        writer.commit_batch().await.unwrap();
        writer.flush(schema()).await.unwrap();
    }
    writer
}

/// `(node, score bits)` of the top `k`, or the error.
async fn search(
    snapshot: &Snapshot<'_>,
    query: &str,
    k: usize,
) -> Result<Vec<(NodeId, u64)>, ExecError> {
    let cypher = format!(
        "CALL search.bm25({{label: '{LABEL}', text_properties: ['body'], query: $q, k: {k}}}) \
         YIELD node, score RETURN node, score"
    );
    let mut params = Params::new();
    params.insert("q".into(), RuntimeValue::String(query.into()));
    let plan = optimize(
        lower(&parse(&cypher).unwrap()).unwrap(),
        &StatsCatalog::empty(),
    );
    let rows = execute(&plan, snapshot, &params).await?;
    Ok(rows
        .iter()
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
        .collect())
}

/// `terms` distinct words: every common word, then content words drawn
/// from `w0..w<range>` (the corpus holds about `w0..w500`).
fn query(terms: usize, seed: u64, range: u64) -> String {
    let mut words = (0..COMMON.min(terms as u64))
        .map(|i| format!("c{i}"))
        .collect::<Vec<_>>();
    let mut content = std::collections::BTreeSet::new();
    let mut draw = seed;
    while words.len() + content.len() < terms {
        draw = mix(draw);
        content.insert(draw % range);
    }
    words.extend(content.into_iter().map(|i| format!("w{i}")));
    words.join(" ")
}

#[tokio::test]
async fn a_query_over_the_workspace_term_capacity_answers_from_the_exact_scan() {
    std::env::set_var("NAMIDB_SEARCH_WORKSPACE_MAX_BYTES", (1 << 20).to_string());
    // The exact scan reserves 160 times its largest document: 4 KiB
    // documents (these are under 400 bytes) fit the 1 MiB workspace.
    std::env::set_var("NAMIDB_BM25_MAX_DOCUMENT_BYTES", "4096");
    std::env::remove_var("NAMIDB_SEARCH_TEXT_MAX_TERMS");
    let text = query(6_000, 17, 20_000);
    let flat = writer("workspace-terms-flat", Layout::Flat).await;
    let expected = search(&flat.snapshot(), &text, 10)
        .await
        .unwrap_or_else(|error| panic!("flat: {error}"));
    assert_eq!(expected.len(), 10);
    let scores = |rows: &[(NodeId, u64)]| rows.iter().map(|(_, s)| *s).collect::<Vec<_>>();
    for (layout, name) in [
        (Layout::Ft4Base, "workspace-terms-base"),
        (Layout::Ft4Segments, "workspace-terms-segments"),
    ] {
        let indexed = writer(name, layout).await;
        let got = search(&indexed.snapshot(), &text, 10)
            .await
            .unwrap_or_else(|error| panic!("{layout:?}: {error}"));
        assert_eq!(scores(&got), scores(&expected), "{layout:?}");
    }
}

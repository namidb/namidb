//! 3.8: full-text searches with many terms.
//!
//! - A query with more than 64 distinct terms (3.7's MaxScore limit) answers
//!   from the full-text index with exactly the exact scan's hits and scores,
//!   on a lone FT4 base and on FT4 segments.
//! - By default there is no term limit (3.7 answered every such query):
//!   1,025 and 5,000 distinct terms answer on every route with the flat
//!   scan's scores.
//! - With the opt-in `NAMIDB_SEARCH_TEXT_MAX_TERMS=1024`, a query with more
//!   distinct terms fails with the typed `SearchQueryTooExpensive` on every
//!   route, the flat scan included; 1,024 terms still answer.
//! - The limit counts what the query names, each prefix (`foo*`) once
//!   (the index routes counted its up-to-64 expansions, the
//!   flat scan did not, so 17 prefixes answered without the index and failed
//!   with it). 17 prefixes of 64 expansions each answer on every route with
//!   identical scores; 1,009 words plus 16 prefixes fail typed on every
//!   route, 1,008 plus 16 answer.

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

const LABEL: &str = "Fragmento";
const INDEX: &str = "frag_text";
const DOCS: u64 = 1_200;
const COMMON: u64 = 40;
const VOCABULARY: u64 = 500;

fn schema() -> Schema {
    SchemaBuilder::new()
        .label(LabelDef {
            name: LABEL.into(),
            properties: vec![PropertyDef::new("texto", DataType::Utf8, true).unwrap()],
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
    properties.insert("texto".into(), CoreValue::Str(body));
    NodeWriteRecord {
        properties,
        schema_version: 1,
        ..Default::default()
    }
}

/// 17 word groups `pfa..pfq` of 70 words each (`pfa000`..`pfq069`, more
/// than the 64 expansions of a prefix), ten per document, on every second
/// document; the others hold [`text`].
fn prefix_record(doc: u64) -> NodeWriteRecord {
    if doc % 2 == 1 {
        return record(doc);
    }
    let body = (0..10u64)
        .map(|n| {
            let word = (doc / 2 * 7 + n * 131) % 1_190;
            let group = (b'a' + (word / 70) as u8) as char;
            format!("pf{group}{:03}", word % 70)
        })
        .collect::<Vec<_>>()
        .join(" ");
    record_with(body)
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
                TextIndexDescriptor::new(INDEX.into(), LABEL.into(), vec!["texto".into()]),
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
        "CALL search.bm25({{label: '{LABEL}', text_properties: ['texto'], query: $q, k: {k}}}) \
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
async fn many_term_searches_match_the_exact_scan_on_every_layout() {
    let flat = writer("many-terms-flat", Layout::Flat).await;
    let flat_snapshot = flat.snapshot();
    let mut expected = Vec::new();
    for (case, terms) in [12usize, 65, 121, 200].into_iter().enumerate() {
        let text = query(terms, case as u64 + 11, VOCABULARY);
        for k in [1usize, 10, 40] {
            let rows = search(&flat_snapshot, &text, k).await.unwrap();
            assert!(!rows.is_empty(), "{terms} terms k={k}");
            expected.push((text.clone(), k, rows));
        }
    }
    for (layout, name) in [
        (Layout::Ft4Base, "many-terms-base"),
        (Layout::Ft4Segments, "many-terms-segments"),
    ] {
        let indexed = writer(name, layout).await;
        let snapshot = indexed.snapshot();
        for (text, k, rows) in &expected {
            let got = search(&snapshot, text, *k).await.unwrap();
            // Node ids differ between the namespaces (each writer mints its
            // own): compare the score sequences, which identify the ranking.
            let scores = |rows: &[(NodeId, u64)]| rows.iter().map(|(_, s)| *s).collect::<Vec<_>>();
            assert_eq!(
                scores(&got),
                scores(rows),
                "{layout:?} {} terms k={k}",
                text.split(' ').count()
            );
        }
    }
}

/// One test owns the process environment's term limit: first unset (the
/// default), then the opt-in limit of 1,024 (tests of one binary may share a
/// process, so no other test here reads or sets it).
#[tokio::test]
async fn the_term_limit_is_opt_in_and_typed_on_every_route() {
    std::env::remove_var("NAMIDB_SEARCH_TEXT_MAX_TERMS");
    more_terms_than_1024_answer_by_default_on_every_route().await;
    std::env::set_var("NAMIDB_SEARCH_TEXT_MAX_TERMS", "1024");
    more_terms_than_the_limit_fail_typed_on_every_route().await;
    prefixes_count_once_against_the_term_limit_on_every_route().await;
    std::env::remove_var("NAMIDB_SEARCH_TEXT_MAX_TERMS");
}

async fn more_terms_than_1024_answer_by_default_on_every_route() {
    let flat = writer("default-limit-flat", Layout::Flat).await;
    let flat_snapshot = flat.snapshot();
    let mut expected = Vec::new();
    for terms in [1_025usize, 5_000] {
        let text = query(terms, 13, 10_000);
        let rows = search(&flat_snapshot, &text, 10)
            .await
            .unwrap_or_else(|error| panic!("flat: {terms} terms must answer: {error}"));
        assert_eq!(rows.len(), 10, "flat {terms} terms");
        expected.push((terms, text, rows));
    }
    for (layout, name) in [
        (Layout::Ft4Base, "default-limit-base"),
        (Layout::Ft4Segments, "default-limit-segments"),
    ] {
        let indexed = writer(name, layout).await;
        let snapshot = indexed.snapshot();
        for (terms, text, rows) in &expected {
            let got = search(&snapshot, text, 10)
                .await
                .unwrap_or_else(|error| panic!("{layout:?}: {terms} terms must answer: {error}"));
            let scores = |rows: &[(NodeId, u64)]| rows.iter().map(|(_, s)| *s).collect::<Vec<_>>();
            assert_eq!(scores(&got), scores(rows), "{layout:?} {terms} terms");
        }
    }
}

async fn more_terms_than_the_limit_fail_typed_on_every_route() {
    for (layout, name) in [
        (Layout::Flat, "term-limit-flat"),
        (Layout::Ft4Base, "term-limit-base"),
        (Layout::Ft4Segments, "term-limit-segments"),
    ] {
        let writer = writer(name, layout).await;
        let snapshot = writer.snapshot();
        let at_limit = query(1_024, 5, 10_000);
        search(&snapshot, &at_limit, 10)
            .await
            .unwrap_or_else(|error| panic!("{layout:?}: 1,024 terms must answer: {error}"));
        let over = query(1_025, 5, 10_000);
        match search(&snapshot, &over, 10).await {
            Err(ExecError::Storage(namidb_storage::Error::SearchQueryTooExpensive {
                measure: "terms",
                value: 1_025,
                limit: 1_024,
                setting: "NAMIDB_SEARCH_TEXT_MAX_TERMS",
                ..
            })) => {}
            other => panic!("{layout:?}: {other:?}"),
        }
    }
}

async fn prefixes_count_once_against_the_term_limit_on_every_route() {
    let prefixes = |n: u8| {
        (b'a'..b'a' + n)
            .map(|group| format!("pf{}*", group as char))
            .collect::<Vec<_>>()
            .join(" ")
    };
    let seventeen = prefixes(17);
    let at_limit = format!("{} {}", query(1_008, 7, 10_000), prefixes(16));
    let over = format!("{} {}", query(1_009, 7, 10_000), prefixes(16));
    let mut answers = Vec::new();
    for (layout, name) in [
        (Layout::Flat, "prefix-limit-flat"),
        (Layout::Ft4Base, "prefix-limit-base"),
        (Layout::Ft4Segments, "prefix-limit-segments"),
    ] {
        let writer = writer_of(name, layout, prefix_record).await;
        let snapshot = writer.snapshot();
        // 17 typed words, 17 x 64 = 1,088 terms once expanded.
        let rows = search(&snapshot, &seventeen, 10)
            .await
            .unwrap_or_else(|error| panic!("{layout:?}: 17 prefixes must answer: {error}"));
        assert_eq!(rows.len(), 10, "{layout:?}");
        answers.push((layout, rows));
        search(&snapshot, &at_limit, 10)
            .await
            .unwrap_or_else(|error| panic!("{layout:?}: 1,024 typed terms must answer: {error}"));
        match search(&snapshot, &over, 10).await {
            Err(ExecError::Storage(namidb_storage::Error::SearchQueryTooExpensive {
                measure: "terms",
                value: 1_025,
                limit: 1_024,
                setting: "NAMIDB_SEARCH_TEXT_MAX_TERMS",
                ..
            })) => {}
            other => panic!("{layout:?}: {other:?}"),
        }
    }
    // Node ids differ between the namespaces (each writer mints its own):
    // the score sequences identify the ranking.
    let scores = |rows: &[(NodeId, u64)]| rows.iter().map(|(_, s)| *s).collect::<Vec<_>>();
    for (layout, rows) in &answers[1..] {
        assert_eq!(scores(rows), scores(&answers[0].1), "{layout:?} vs Flat");
    }
}

//! A shared analysis of unflushed full-text documents refused by the
//! analyses' byte bound is remembered for its memtable, so the reads that
//! follow do not decode every unflushed row again before taking the exact
//! scan; once other analyses are dropped and the bound has room, the next
//! read of the same memtable builds it instead of taking the exact scan
//! until the next commit or flush (3.8).
//!
//! Its own test binary: the fresh-document bound and the analyses' byte
//! bound are set for the process.
#![cfg(feature = "text-index")]

use std::collections::BTreeMap;
use std::sync::Arc;

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::schema::{DataType, LabelDef, PropertyDef, Schema, SchemaBuilder};
use namidb_core::value::Value as CoreValue;
use namidb_storage::manifest::TextIndexDescriptor;
use namidb_storage::{NamespacePaths, NodeWriteRecord, WriterSession};
use object_store::memory::InMemory;

const LABEL: &str = "Doc";
const INDEX: &str = "doc_ft";
const FRESH_BOUND: usize = 40;
/// Room for one analysis of [`DOCS`] documents of [`WORDS`] words, not two.
const SHARED_BOUND: usize = 6 << 20;
const DOCS: usize = 300;
const WORDS: usize = 1_000;

fn set_bounds() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        std::env::set_var("NAMIDB_SEARCH_FRESH_TEXT_MAX_DOCS", FRESH_BOUND.to_string());
        std::env::set_var(
            namidb_storage::search_freshness::FRESH_TEXT_SHARED_MAX_BYTES_ENV,
            SHARED_BOUND.to_string(),
        );
    });
    assert_eq!(
        namidb_storage::search_freshness::fresh_text_max_docs(),
        FRESH_BOUND
    );
    assert_eq!(
        namidb_storage::search_freshness::fresh_text_shared_max_bytes(),
        SHARED_BOUND
    );
}

fn schema() -> Schema {
    SchemaBuilder::new()
        .label(LabelDef {
            name: LABEL.into(),
            properties: vec![PropertyDef::new("body", DataType::Utf8, true).unwrap()],
        })
        .unwrap()
        .build()
}

fn record(body: String) -> NodeWriteRecord {
    let mut properties = BTreeMap::new();
    properties.insert("body".into(), CoreValue::Str(body));
    NodeWriteRecord {
        properties,
        schema_version: 1,
        ..Default::default()
    }
}

/// `words` words drawn from a 2,000-word vocabulary.
fn text(seed: &mut u64, words: usize) -> String {
    (0..words)
        .map(|_| {
            *seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            format!("w{}", (*seed >> 33) % 2_000)
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// A namespace with an active full-text index over flushed documents and
/// [`DOCS`] large documents committed and left unflushed.
async fn loaded(name: &str, seed: u64) -> WriterSession {
    let paths = NamespacePaths::new("tenants", NamespaceId::new(name).unwrap());
    let mut writer = WriterSession::open(Arc::new(InMemory::new()), paths)
        .await
        .unwrap();
    writer
        .register_text_index(
            TextIndexDescriptor::new(INDEX.into(), LABEL.into(), vec!["body".into()]),
            false,
        )
        .await
        .unwrap();
    let mut seed = seed;
    for _ in 0..50 {
        writer
            .upsert_node(LABEL, NodeId::new(), &record(text(&mut seed, 20)))
            .unwrap();
    }
    writer.commit_batch().await.unwrap();
    writer.flush(schema()).await.unwrap();
    writer.compact_l0(&schema()).await.unwrap();
    for _ in 0..DOCS {
        writer
            .upsert_node(LABEL, NodeId::new(), &record(text(&mut seed, WORDS)))
            .unwrap();
    }
    writer.commit_batch().await.unwrap();
    writer
}

/// Whether the index served the read (`false`: the exact scan).
async fn served(writer: &WriterSession) -> bool {
    let query = namidb_storage::text::parse_query("w1 w2 w3");
    writer
        .snapshot()
        .text_search(INDEX, LABEL, &query, Some(10))
        .await
        .unwrap()
        .is_some()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_refused_analysis_is_built_once_the_bound_has_room() {
    set_bounds();
    let mut first = loaded("refused-first", 1).await;
    let second = loaded("refused-second", 2).await;
    assert!(served(&first).await, "the first analysis fits the bound");
    let held = namidb_storage::search_freshness::fresh_text_shared_bytes();
    assert!(
        held > SHARED_BOUND / 3 && held <= SHARED_BOUND,
        "one analysis holds {held} of {SHARED_BOUND} bytes"
    );
    // The second namespace's analysis does not fit beside the first one:
    // its reads take the exact scan, the refusal remembered.
    assert!(!served(&second).await, "refused while the first is held");
    assert!(!served(&second).await, "still refused");
    // The first namespace flushes: its analysis is dropped.
    first.flush(schema()).await.unwrap();
    assert!(
        namidb_storage::search_freshness::fresh_text_shared_bytes() < held,
        "the first analysis was dropped"
    );
    // Same memtable, nothing committed since: now the analysis fits.
    let before = namidb_storage::route_telemetry::snapshot();
    assert!(
        served(&second).await,
        "the refusal outlived the memory it was refused for"
    );
    let after = namidb_storage::route_telemetry::snapshot();
    assert_eq!(
        after.text_fresh_analysis_full - before.text_fresh_analysis_full,
        1,
        "built from the memtable"
    );
    assert_eq!(after.text_fresh_overflow, before.text_fresh_overflow);
}

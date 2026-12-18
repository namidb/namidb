//! A full-text read whose memtable holds a few unflushed documents (more
//! than half the fresh-document bound, not more than the bound) must not
//! wait behind the analyses of other namespaces' large memtables: before the
//! build slots existed it merged its few documents by itself, and when both
//! slots are taken it can still do that instead of waiting seconds for one.
//!
//! Two namespaces each hold many unflushed documents; a read of each builds
//! the analysis of its whole memtable (one build slot each). While both are
//! building, a read of a third namespace with a handful of unflushed
//! documents must answer before either build ends.
#![cfg(feature = "text-index")]

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::schema::{DataType, LabelDef, PropertyDef, Schema, SchemaBuilder};
use namidb_core::value::Value as CoreValue;
use namidb_storage::manifest::TextIndexDescriptor;
use namidb_storage::{NamespacePaths, NodeWriteRecord, WriterSession};
use object_store::memory::InMemory;
use object_store::ObjectStore;

const LABEL: &str = "Doc";
const INDEX: &str = "doc_ft";
const FRESH_BOUND: usize = 40;
const LARGE: usize = 120_000;

fn schema() -> Schema {
    SchemaBuilder::new()
        .label(LabelDef {
            name: LABEL.into(),
            properties: vec![PropertyDef::new("body", DataType::Utf8, true).unwrap()],
        })
        .unwrap()
        .build()
}

fn record(i: usize) -> NodeWriteRecord {
    let mut properties = BTreeMap::new();
    let words = (0..16)
        .map(|w| format!("w{}", (i * 31 + w * 7) % 997))
        .collect::<Vec<_>>()
        .join(" ");
    properties.insert(
        "body".into(),
        CoreValue::Str(format!("graph engine {words}")),
    );
    NodeWriteRecord {
        properties,
        schema_version: 1,
        ..Default::default()
    }
}

/// A namespace with 200 flushed documents and `fresh` unflushed ones.
async fn namespace(name: &str, fresh: usize) -> WriterSession {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = NamespacePaths::new("tenants", NamespaceId::new(name).unwrap());
    let mut writer = WriterSession::open(store, paths).await.unwrap();
    writer
        .register_text_index(
            TextIndexDescriptor::new(INDEX.into(), LABEL.into(), vec!["body".into()]),
            false,
        )
        .await
        .unwrap();
    for i in 0..200 {
        writer
            .upsert_node(LABEL, NodeId::new(), &record(i))
            .unwrap();
    }
    writer.commit_batch().await.unwrap();
    writer.flush(schema()).await.unwrap();
    writer.compact_l0(&schema()).await.unwrap();
    for i in 0..fresh {
        writer
            .upsert_node(LABEL, NodeId::new(), &record(1_000 + i))
            .unwrap();
    }
    writer.commit_batch().await.unwrap();
    writer
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_small_memtable_does_not_wait_behind_other_namespaces_builds() {
    std::env::set_var("NAMIDB_SEARCH_FRESH_TEXT_MAX_DOCS", FRESH_BOUND.to_string());
    assert_eq!(
        namidb_storage::search_freshness::fresh_text_max_docs(),
        FRESH_BOUND
    );
    let small = namespace("small", 30).await;
    let large_a = namespace("large-a", LARGE).await;
    let large_b = namespace("large-b", LARGE).await;
    let query = namidb_storage::text::parse_query("graph engine");

    let started = Instant::now();
    let mut builds = Vec::new();
    for writer in [&large_a, &large_b] {
        let owned = writer.owned_snapshot();
        let query = query.clone();
        builds.push(tokio::spawn(async move {
            let snapshot = owned.borrow();
            let served = snapshot
                .text_search(INDEX, LABEL, &query, Some(10))
                .await
                .unwrap()
                .is_some();
            (served, started.elapsed())
        }));
    }
    // Let both large reads take their build slots.
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert!(
        builds.iter().all(|build| !build.is_finished()),
        "the large builds ended within 300 ms: raise LARGE"
    );

    let owned = small.owned_snapshot();
    let small_started = started.elapsed();
    let served = owned
        .borrow()
        .text_search(INDEX, LABEL, &query, Some(10))
        .await
        .unwrap()
        .is_some();
    let small_ended = started.elapsed();
    let mut large = Vec::new();
    for build in builds {
        large.push(build.await.unwrap());
    }
    eprintln!(
        "small read {:?} -> {:?} ({:?}); large reads ended at {:?}",
        small_started,
        small_ended,
        small_ended - small_started,
        large
    );
    assert!(served, "the small read is served by the index");
    assert!(large.iter().all(|(served, _)| *served));
    // The large reads end when their builds (and their scoring) end; the
    // small read must not have waited for a slot one of them released.
    let first_large_end = large.iter().map(|(_, ended)| *ended).min().unwrap();
    let small_took = small_ended - small_started;
    assert!(
        small_took * 4 < first_large_end - small_started,
        "the read of 30 unflushed documents took {small_took:?}, waiting for a build slot \
         held by other namespaces (the first large read ended {:?} after it started)",
        first_large_end - small_started
    );
}

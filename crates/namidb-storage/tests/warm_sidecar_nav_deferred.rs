//! FIELD2-8 (3.6 gate 3): the open-time warm-up read the navigation of every
//! paged node sidecar (a HEAD and two or three reads per tree: on a deep L0,
//! hundreds of requests) in its first phase, at full speed beside the search
//! and node metadata the first statement after a start waits for. The first
//! search after a restart paid about twice the requests of 3.5.5 and was
//! barely faster. The navigation now runs in the second phase, each tree
//! waiting for running statements first, and is still complete when the
//! warm-up ends.
#![cfg(feature = "text-index")]

use std::collections::BTreeMap;
use std::fmt;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use futures::stream::BoxStream;
use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::schema::{DataType, LabelDef, PropertyDef, Schema, SchemaBuilder};
use namidb_core::value::Value as CoreValue;
use namidb_storage::manifest::TextIndexDescriptor;
use namidb_storage::read::SnapshotCell;
use namidb_storage::{NamespacePaths, NodeWriteRecord, SessionCaches, WriterSession};
use object_store::memory::InMemory;
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    PutMultipartOptions, PutOptions, PutPayload, PutResult,
};

/// Every GET (HEADs included: `GetOptions::head`) the store served.
#[derive(Debug, Default)]
struct CountingStore {
    inner: InMemory,
    gets: Mutex<Vec<(String, bool)>>,
}

impl fmt::Display for CountingStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "CountingStore")
    }
}

impl CountingStore {
    fn requests(&self) -> Vec<(String, bool)> {
        self.gets.lock().unwrap().clone()
    }
    fn clear(&self) {
        self.gets.lock().unwrap().clear();
    }
}

#[async_trait::async_trait]
impl ObjectStore for CountingStore {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> object_store::Result<PutResult> {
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
        self.gets
            .lock()
            .unwrap()
            .push((location.as_ref().to_string(), options.head));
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

fn schema() -> Schema {
    SchemaBuilder::new()
        .label(LabelDef {
            name: "Doc".into(),
            properties: vec![
                PropertyDef::new("key", DataType::Utf8, false)
                    .unwrap()
                    .with_unique(true),
                PropertyDef::new("body", DataType::Utf8, true).unwrap(),
            ],
        })
        .unwrap()
        .build()
}

fn doc(n: usize) -> NodeWriteRecord {
    let mut properties = BTreeMap::new();
    properties.insert("key".to_string(), CoreValue::Str(format!("d-{n}")));
    properties.insert(
        "body".to_string(),
        CoreValue::Str(format!("alpha beta w{} gamma t{}", n % 97, n % 13)),
    );
    NodeWriteRecord {
        properties,
        schema_version: 1,
        ..Default::default()
    }
}

/// Paged sidecars (property and label trees), not node records.
fn is_sidecar(path: &str) -> bool {
    path.ends_with(".pidx")
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn sidecar_navigation_waits_for_the_first_statement() {
    let counting = Arc::new(CountingStore::default());
    let store: Arc<dyn ObjectStore> = counting.clone();
    let paths = NamespacePaths::new("tenants", NamespaceId::new("field2-8").unwrap());
    {
        let mut writer = WriterSession::open(store.clone(), paths.clone())
            .await
            .unwrap();
        writer
            .register_text_index(
                TextIndexDescriptor::new("doc_ft".into(), "Doc".into(), vec!["body".into()]),
                false,
            )
            .await
            .unwrap();
        // A deep L0: one node SST (and its sidecars) per flush.
        for flush in 0..6 {
            for i in 0..300 {
                writer
                    .upsert_node("Doc", NodeId::new(), &doc(flush * 300 + i))
                    .unwrap();
            }
            writer.commit_batch().await.unwrap();
            writer.flush(schema()).await.unwrap();
        }
    }
    // Restart: empty caches, a fresh session.
    namidb_storage::clear_shared_caches();
    namidb_storage::prune_shared_caches(&paths);
    let writer =
        WriterSession::open_if_exists(store.clone(), paths.clone(), SessionCaches::shared())
            .await
            .unwrap()
            .unwrap();
    let cell = SnapshotCell::new(writer.owned_snapshot());
    namidb_storage::warm::set_yield_enabled_for_tests(Some(true));
    namidb_storage::warm::set_max_defer_for_tests(Some(Duration::from_secs(30)));
    counting.clear();

    // The first statement after the start is running while the warm-up
    // goes.
    let statement = namidb_storage::load::AdmittedRead::enter();
    let owned = cell.load().arc();
    let warm = tokio::spawn(async move {
        let snapshot = owned.borrow();
        snapshot.prefetch_read_metadata().await.map(|_| ())
    });
    // Wait until the warm-up has nothing more to read while it runs.
    let mut seen = 0usize;
    let mut quiet_since = Instant::now();
    let started = Instant::now();
    while quiet_since.elapsed() < Duration::from_millis(600) {
        assert!(
            started.elapsed() < Duration::from_secs(20),
            "warm-up never settled"
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
        let now = counting.requests().len();
        if now != seen {
            seen = now;
            quiet_since = Instant::now();
        }
    }
    let during = counting.requests();
    let sidecar_during = during.iter().filter(|(path, _)| is_sidecar(path)).count();
    let heads_during = during.iter().filter(|(_, head)| *head).count();
    eprintln!(
        "while the statement runs: {} requests ({heads_during} HEADs), {sidecar_during} on sidecars",
        during.len()
    );
    // 3.6 rc3: every sidecar's HEAD, header and navigation pages here.
    assert_eq!(
        sidecar_during, 0,
        "no sidecar request while a statement runs: {during:?}"
    );
    assert!(!warm.is_finished(), "the warm-up waits for the statement");

    drop(statement);
    warm.await.unwrap().unwrap();
    let all = counting.requests();
    let sidecar_after = all.iter().filter(|(path, _)| is_sidecar(path)).count();
    eprintln!(
        "after it: {} requests, {sidecar_after} on sidecars",
        all.len()
    );
    assert!(
        sidecar_after >= 6,
        "the navigation is still warmed once the statement ends: {sidecar_after}"
    );
    namidb_storage::warm::set_yield_enabled_for_tests(None);
    namidb_storage::warm::set_max_defer_for_tests(None);
}
